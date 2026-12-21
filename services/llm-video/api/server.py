"""HTTP API of the Multi camera mode (apps/gui/MODES_API.md, mode "multi").

Run from services/llm-video/:

    python -m api.server --port 8103          # the real pipeline
    python -m api.server --port 8103 --fake   # made-up results, for trying

Standard library only. Endpoints and extras are listed in ../API.md.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import shutil
import signal
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar
from urllib.parse import parse_qs, urlsplit

from . import VERSION
from .config import VIDEO_EXTENSIONS, Settings, env, secret
from .health import Checks
from .jobs import JobManager
from .store import META_DIRNAME, Store, now_iso, probe_has_video


if TYPE_CHECKING:
    from collections.abc import Callable


CHUNK = 1024 * 1024
MAX_JSON_BODY = 64 * 1024
PREFIX = "api/multi/"
MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".webm": "video/webm",
}
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
QUIET_PATHS = ("health", "videos", "job")


class HttpError(Exception):
    """An error answer: status and a message for a person."""

    def __init__(self, status: int, message: str) -> None:
        """Keep the status with the message."""
        super().__init__(message)
        self.status = status


class App:
    """The service's state shared by every request."""

    def __init__(self, settings: Settings) -> None:
        """Open the store, the checks and the job queue."""
        self.settings = settings
        self.store = Store(
            settings.media_dir, settings.runs_dir, settings.ffprobe
        )
        self.checks = Checks(settings)
        self.jobs = JobManager(settings)

    # -- core answers ---------------------------------------------------------

    def video_doc(self, vid: str, path: Path) -> dict:
        """The contract's Video."""
        meta = self.store.meta(path)
        job = self.jobs.job_dict(vid)
        res = self.store.results(vid, meta.get("duration_s"))
        count = None
        status = "uploaded"
        if res is not None:
            summ = res["summary"]
            count = summ["n_throws"]
            done = summ["batch_status"] in (None, "done") and not (
                summ["n_pending"] or summ["n_errors"]
            )
            status = "analysed" if done else "partly analysed"
        elif self.store.reusable_run(vid) is not None:
            status = "clips ready"
        if job is not None:
            if job["state"] == "queued":
                status = "queued"
            elif job["state"] == "running":
                status = "analysing"
            elif job["state"] == "error" and res is None:
                status = "failed"
        return {
            "id": vid,
            "name": meta.get("name") or path.name,
            "size": meta.get("size"),
            "duration_s": meta.get("duration_s"),
            "status": status,
            "count": count,
            "job": job,
        }

    def videos(self) -> dict:
        """GET videos."""
        return {
            "videos": [
                self.video_doc(vid, p)
                for vid, p in self.store.video_files().items()
            ]
        }

    def need_video(self, q: dict) -> tuple[str, Path]:
        """The video named by ?v=, or 404."""
        vid = q.get("v", "")
        path = self.store.video_path(vid) if vid else None
        if path is None:
            raise HttpError(404, f"no video {vid!r} on the service")
        return vid, path

    def options(self, body: dict) -> tuple[dict, dict]:
        """Validate analyze options; (options, secrets for the env)."""
        d = self.settings.defaults
        backend = str(body.get("backend") or d["backend"]).lower()
        if backend not in ("openai", "gemini"):
            raise HttpError(400, "backend must be openai or gemini")
        endpoint = str(body.get("endpoint") or "").strip()
        if backend == "gemini" and endpoint in ("", d["endpoint"]):
            endpoint = str(d["gemini_endpoint"])
        endpoint = endpoint or str(d["endpoint"])
        if not re.match(r"^https?://[^\s]+$", endpoint) or len(endpoint) > 500:
            raise HttpError(400, "the endpoint must be an http(s) URL")
        model = str(body.get("model") or "").strip()
        if not model:
            model = str(
                d["gemini_model"] if backend == "gemini" else d["model"]
            )
        if len(model) > 200 or any(c in model for c in "\r\n\t"):
            raise HttpError(400, "the model name is not valid")
        mode = str(body.get("mode") or d["mode"]).lower()
        if mode == "video":
            raise HttpError(
                400,
                "video input is not available here: the clip set is made "
                "of frames (use sheet or frames)",
            )
        if mode not in ("sheet", "frames"):
            raise HttpError(400, "mode must be sheet or frames")
        try:
            fps = float(body.get("fps", d["fps"]))
            concurrency = int(body.get("concurrency", d["concurrency"]))
        except (TypeError, ValueError):
            msg = "fps and concurrency must be numbers"
            raise HttpError(400, msg) from None
        if not 0.1 <= fps <= 30:
            raise HttpError(400, "fps must be between 0.1 and 30")
        if not 1 <= concurrency <= 32:
            raise HttpError(400, "concurrency must be between 1 and 32")
        thinking = str(body.get("thinking") or d["thinking"]).lower()
        if thinking not in ("on", "off"):
            raise HttpError(400, "thinking must be on or off")
        key = body.get("api_key")
        if key is not None and not isinstance(key, str):
            raise HttpError(400, "api_key must be text")
        key = (key or "").strip()
        if len(key) > 500 or any(c in key for c in "\r\n"):
            raise HttpError(400, "the API key is not valid")
        opts = {
            "backend": backend,
            "endpoint": endpoint,
            "model": model,
            "mode": mode,
            "fps": fps,
            "concurrency": concurrency,
            "thinking": thinking,
            "timeout": d["timeout"],
            "retries": d["retries"],
            "reuse": body.get("reuse", True) is not False,
            "resume": body.get("resume", True) is not False,
            "api_key_given": bool(key),
        }
        name = "GEMINI_API_KEY" if backend == "gemini" else "OPENAI_API_KEY"
        return opts, ({name: key} if key else {})

    def analyze(self, q: dict, body: dict) -> dict:
        """POST analyze: queue a job (409 when it cannot run now)."""
        vid, path = self.need_video(q)
        opts, secrets = self.options(body)
        reuse = self.store.reusable_run(vid) if opts["reuse"] else None
        problems = self.checks.pipeline_problems(preprocess=reuse is None)
        llm = self.checks.llm_problem(
            opts["backend"],
            opts["endpoint"],
            secrets.get("GEMINI_API_KEY") or secrets.get("OPENAI_API_KEY"),
        )
        if llm:
            problems.append(llm)
        if problems:
            raise HttpError(409, " ".join(problems))
        job = self.jobs.submit(vid, path, opts, secrets, reuse)
        if job is None:
            raise HttpError(409, f"{vid} is already being analysed")
        return self.jobs.job_dict(vid) or {"state": "none"}

    def results(self, q: dict) -> dict:
        """GET results."""
        vid, path = self.need_video(q)
        res = self.store.results(vid, self.store.meta(path).get("duration_s"))
        if res is None:
            raise HttpError(404, f"{vid} has no results yet: analyse it first")
        return res

    def delete(self, q: dict) -> dict:
        """POST delete: move a video, its metadata and its runs to the trash.

        The trash is media/.trash/<id>-<time>/ (media/ and runs/ inside, as
        they were); nothing is erased, so putting the files back restores
        the video. 409 while it is queued or being analysed.
        """
        vid, path = self.need_video(q)
        if not self.jobs.forget(vid):
            raise HttpError(
                409,
                f"{vid} is being analysed: cancel the analysis or wait for "
                "it to finish, then delete it",
            )
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        trash = self.settings.media_dir / ".trash" / f"{vid}-{stamp}"
        items = [
            ("media", path),
            ("media", self.store.meta_path(path)),
            *(("runs", d) for d in self.store.runs_of(vid)),
        ]
        moved = []
        for where, p in items:
            if not p.exists():
                continue
            meta = p.parent.name == META_DIRNAME
            rel = f"{META_DIRNAME}/{p.name}" if meta else p.name
            dst = trash / where / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dst))
            moved.append(f"{where}/{rel}")
        return {"id": vid, "trash": f".trash/{trash.name}", "moved": moved}

    def label(self, q: dict, body: dict) -> dict:
        """POST label: override (or restore) the verdict of one clip."""
        vid, _path = self.need_video(q)
        clip = body.get("clip")
        verdict = body.get("verdict")
        if not isinstance(clip, str) or verdict not in (True, False, None):
            raise HttpError(
                400, 'send {"clip": "c_001", "verdict": true|false|null}'
            )
        res = self.results(q)
        if not any(e["detail"]["clip"] == clip for e in res["events"]):
            raise HttpError(404, f"{vid} has no clip {clip!r}")
        self.store.set_override(vid, clip, verdict)
        return self.results(q)


class Handler(BaseHTTPRequestHandler):
    """Routes requests to the App."""

    protocol_version = "HTTP/1.1"
    server_version = f"csd-llm-video/{VERSION}"
    app: ClassVar[App]
    quiet: ClassVar[bool] = False

    # -- plumbing -------------------------------------------------------------

    def _route(self) -> tuple[str, dict]:
        parts = urlsplit(self.path)
        path = parts.path.lstrip("/")
        path = path.removeprefix(PREFIX)
        q = {k: v[0] for k, v in parse_qs(parts.query).items()}
        return path, q

    def _send(
        self,
        status: int,
        body: bytes,
        ctype: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, doc: object) -> None:
        self._send(
            status,
            json.dumps(doc).encode(),
            "application/json; charset=utf-8",
        )

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Quiet polling; everything else on stderr."""
        if self.quiet:
            return
        path, _q = self._route()
        if self.command == "GET" and path in QUIET_PATHS:
            return
        sys.stderr.write(f"{self.address_string()} {format % args}\n")

    def _read_json(self) -> dict:
        length = self.headers.get("Content-Length")
        if not length:
            return {}
        try:
            n = int(length)
        except ValueError:
            raise HttpError(400, "bad Content-Length") from None
        if n > MAX_JSON_BODY:
            self.close_connection = True
            raise HttpError(413, "the request body is too large")
        raw = self.rfile.read(n) if n else b""
        if not raw.strip():
            return {}
        try:
            doc = json.loads(raw)
        except ValueError:
            raise HttpError(400, "the body is not JSON") from None
        if not isinstance(doc, dict):
            raise HttpError(400, "the body must be a JSON object")
        return doc

    def _guard_post(self) -> None:
        if self.headers.get("X-CSD") != "1":
            self.close_connection = True
            raise HttpError(403, "missing X-CSD header")
        site = self.headers.get("Sec-Fetch-Site")
        if site and site not in ("same-origin", "none"):
            self.close_connection = True
            raise HttpError(403, "cross-site requests are refused")

    def _dispatch(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except HttpError as e:
            self._error(e.status, str(e))
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001
            # Request boundary: answer in words instead of dropping it.
            sys.stderr.write(f"error on {self.path}: {e!r}\n")
            with contextlib.suppress(OSError):
                self._error(500, f"internal error: {type(e).__name__}")

    # -- methods ------------------------------------------------------------

    def do_GET(self) -> None:
        """GET routes."""
        self._dispatch(self._get)

    def do_HEAD(self) -> None:
        """HEAD routes (video only)."""
        self._dispatch(self._get)

    def do_POST(self) -> None:
        """POST routes."""
        self._dispatch(self._post)

    def _get(self) -> None:
        app = self.app
        path, q = self._route()
        if path == "video":
            self._video(q)
            return
        if self.command == "HEAD":
            raise HttpError(405, "HEAD is only answered for video")
        if path == "health":
            ep = q.get("endpoint") or None
            self._json(200, app.checks.health(ep))
        elif path == "videos":
            self._json(200, app.videos())
        elif path == "job":
            vid, _p = app.need_video(q)
            self._json(200, app.jobs.job_dict(vid) or {"state": "none"})
        elif path == "results":
            self._json(200, app.results(q))
        elif path == "sheet":
            self._sheet(q)
        elif path == "raw":
            vid, _p = app.need_video(q)
            doc = app.store.raw_results(vid)
            if doc is None:
                raise HttpError(404, f"{vid} has no results yet")
            self._send(
                200,
                json.dumps(doc, indent=1).encode(),
                "application/json; charset=utf-8",
                {
                    "Content-Disposition": (
                        f'attachment; filename="{vid}_model_answers.json"'
                    )
                },
            )
        else:
            raise HttpError(404, f"no such endpoint: {path or '/'}")

    def _post(self) -> None:
        app = self.app
        path, q = self._route()
        self._guard_post()
        if path == "upload":
            self._upload(q)
        elif path == "analyze":
            self._json(200, app.analyze(q, self._read_json()))
        elif path == "cancel":
            vid, _p = app.need_video(q)
            app.jobs.cancel(vid)
            self._json(200, app.jobs.job_dict(vid) or {"state": "none"})
        elif path == "label":
            self._json(200, app.label(q, self._read_json()))
        elif path == "delete":
            self._json(200, app.delete(q))
        else:
            self.close_connection = True
            raise HttpError(404, f"no such endpoint: {path or '/'}")

    # -- files --------------------------------------------------------------

    def _upload(self, q: dict) -> None:
        app = self.app
        name = Path(q.get("name", "")).name
        ext = Path(name).suffix.lower()
        if not name or ext not in VIDEO_EXTENSIONS:
            self.close_connection = True
            raise HttpError(
                415,
                f"{name or 'the file'} is not a video type this service "
                f"takes ({', '.join(VIDEO_EXTENSIONS)})",
            )
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            self.close_connection = True
            raise HttpError(411, "the upload needs a Content-Length") from None
        if length <= 0:
            raise HttpError(400, "the file is empty")
        if length > app.settings.max_upload:
            self.close_connection = True
            raise HttpError(
                413,
                f"the file is larger than {app.settings.max_upload} bytes "
                "(CSD_MAX_UPLOAD_BYTES); copy it into the service's media "
                "folder instead",
            )
        free = shutil.disk_usage(app.settings.media_dir).free
        if length > free:
            self.close_connection = True
            raise HttpError(507, "not enough disk space for this video")
        vid = app.store.reserve_id(name)
        part = app.settings.media_dir / f".{vid}{ext}.part"
        final = app.settings.media_dir / f"{vid}{ext}"
        try:
            got = 0
            with part.open("wb") as f:
                while got < length:
                    chunk = self.rfile.read(min(CHUNK, length - got))
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
            if got < length:
                self.close_connection = True
                raise HttpError(
                    400,
                    f"the upload was interrupted ({got} of {length} bytes)",
                )
            if probe_has_video(app.settings.ffprobe, part) is False:
                raise HttpError(415, f"{name} is not a readable video")
            part.replace(final)
            meta = {
                "name": name,
                "size": length,
                "uploaded_at": now_iso(),
            }
            app.store.save_meta(final, meta)
            app.store.meta(final)  # probes the duration once
        finally:
            with contextlib.suppress(OSError):
                part.unlink()
            app.store.release_id(vid)
        self._json(200, {"id": vid, "name": name, "size": length})

    def _video(self, q: dict) -> None:
        _vid, path = self.app.need_video(q)
        size = path.stat().st_size
        ctype = MIME.get(path.suffix.lower(), "application/octet-stream")
        start, end = 0, size - 1
        status = 200
        rng = self.headers.get("Range")
        if rng:
            m = RANGE_RE.match(rng.strip())
            if m is None or not (m.group(1) or m.group(2)):
                rng = None
            elif m.group(1):
                start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
            else:
                start = max(0, size - int(m.group(2)))
            if rng is not None:
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-cache")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(CHUNK, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _sheet(self, q: dict) -> None:
        vid, _p = self.app.need_video(q)
        clip = q.get("clip", "")
        path = self.app.store.sheet_path(vid, clip)
        if path is None:
            raise HttpError(404, f"{vid} has no contact sheet for {clip!r}")
        body = path.read_bytes()
        self._send(200, body, "image/jpeg", {"Cache-Control": "no-cache"})


def make_server(
    settings: Settings, host: str, port: int, *, quiet: bool = False
) -> tuple[ThreadingHTTPServer, App]:
    """Build the HTTP server (not started) and its App."""
    app = App(settings)
    handler = type(
        "BoundHandler", (Handler,), {"app": app, "quiet": quiet}
    )
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server, app


def main(argv: list[str] | None = None) -> None:
    """Command line: serve until interrupted."""
    ap = argparse.ArgumentParser(description="Multi camera (LLM video) API")
    ap.add_argument("--host", default=env("CSD_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(env("CSD_PORT", "8103")))
    ap.add_argument(
        "--fake",
        action="store_true",
        help="made-up results without YOLO or a model (tests, demos)",
    )
    ap.add_argument("--quiet", action="store_true", help="no request log")
    args = ap.parse_args(argv)
    settings = Settings.from_env(fake=True if args.fake else None)
    server, app = make_server(settings, args.host, args.port, quiet=args.quiet)
    print(
        f"llm-video API on http://{args.host}:{args.port}/ "
        f"(media {settings.media_dir}, runs {settings.runs_dir})"
    )
    if settings.fake:
        print("FAKE pipeline: results are made up (CSD_FAKE_PIPELINE/--fake)")
    else:
        print(f"pipeline Python: {settings.python}")
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        print(f"{name}: {'set' if secret(name) else 'not set'}")

    def stop(_sig: int, _frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.jobs.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
