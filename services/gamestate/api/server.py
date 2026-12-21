"""HTTP server for the single-camera mode (standard library only).

    cd services/gamestate
    python -m api.server --port 8102 --data workbench-data [--fake] [--web ../../apps/gui/web]

Paths are the GUI's camera-mode API (apps/gui/MODES_API.md) without the gateway's
`/api/single/` prefix; a request that still carries it is accepted too, so with `--web` the
GUI pages can be opened straight from this server for development. Extra endpoints for the
calibration step are in ../API.md.
"""
import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import signal
import sys
import threading
from urllib.parse import parse_qs, quote, unquote, urlsplit

from api import __version__
from api.service import ApiError, GameStateService

PREFIX = "/api/single"
CHUNK = 1024 * 1024
MAX_JSON = 1024 * 1024
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("text/javascript", ".js")


class Handler(BaseHTTPRequestHandler):
    server_version = "csd-gamestate/" + __version__
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, service, web=None, **kwargs):
        self.service = service
        self.web = web
        super().__init__(*args, **kwargs)

    def log_message(self, fmt, *args):  # one line per request on stderr, without the noise of 206s
        if os.environ.get("CSD_QUIET"):
            return
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    # ---------- answers ----------

    def send_json(self, status, obj, head=False):
        body = json.dumps(obj, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def send_error_json(self, status, message):
        self.send_json(status, {"error": message})

    def send_file(self, path, head=False, content_type=None, cache="no-cache", body=None):
        """A file (or bytes in `body`), answering Range with 206."""
        size = len(body) if body is not None else path.stat().st_size
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        start, end, status = 0, size - 1, 200
        value = self.headers.get("Range")
        if value:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", value.strip())
            ok = bool(m and any(m.groups()))
            if ok:
                a, b = m.groups()
                if a:
                    start, end = int(a), (min(int(b), size - 1) if b else size - 1)
                else:
                    start, end = max(0, size - int(b)), size - 1
                ok = start < size and start <= end
            if not ok:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", cache)
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head or not length:
            return
        try:
            if body is not None:
                self.wfile.write(body[start:end + 1])
                return
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining:
                    chunk = f.read(min(CHUNK, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ---------- routing ----------

    def route(self):
        parts = urlsplit(self.path)
        path = unquote(parts.path)
        if path == PREFIX or path.startswith(PREFIX + "/"):
            path = path[len(PREFIX):]
        elif self.web is not None and not path.startswith("/api/"):
            return "web", path, {}
        query = {k: v[-1] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
        return "api", path.strip("/"), query

    def handle_errors(self, fn):
        try:
            fn()
        except ApiError as exc:
            self.send_error_json(exc.status, str(exc))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001 - a person reads it in the GUI
            import traceback
            traceback.print_exc()
            self.send_error_json(500, f"The static camera service failed: {type(exc).__name__}: {exc}")

    def do_HEAD(self):
        self.handle_errors(lambda: self.get(head=True))

    def do_GET(self):
        self.handle_errors(lambda: self.get(head=False))

    def do_POST(self):
        self.handle_errors(self.post)

    def get(self, head):
        kind, path, q = self.route()
        s = self.service
        if kind == "web":
            return self.serve_web(path, head)
        if path == "health":
            return self.send_json(200, s.health(), head)
        if path == "videos":
            return self.send_json(200, s.videos(), head)
        if path == "job":
            return self.send_json(200, s.job(q.get("v")), head)
        if path == "results":
            return self.send_json(200, s.results(q.get("v")), head)
        if path == "video":
            return self.send_file(s.video_file(q.get("v")), head)
        if path == "calib":
            return self.send_json(200, s.calib_info(q.get("v")), head)
        if path == "calib/frame-image":
            return self.send_file(s.frame_image(q.get("v"), q.get("id")), head, "image/png", "private, max-age=3600")
        if path == "calib/template.js":
            return self.send_file(s.template_script(), head, "text/javascript; charset=utf-8")
        m = re.fullmatch(r"result-files/([A-Za-z0-9_-]{1,64})/(.+)", path)
        if m:
            return self.serve_result_file(m[1], m[2], head)
        raise ApiError(404, f"Unknown endpoint: {path or '/'}")

    def serve_result_file(self, v, rel, head):
        target, row = self.service.result_file(v, rel)
        if target.suffix.lower() in (".html", ".js"):
            # The workbench's pages load the recording from its own /media/<id> route; point them at
            # this API's video endpoint, relative to the page so the gateway prefix keeps working.
            depth = rel.count("/") + 2  # result-files/<v>/<rel>
            video = "../" * depth + "video?v=" + quote(v)
            text = target.read_text(errors="replace")
            text = re.sub(r"/media/[a-f0-9]{12}", video, text)
            ctype = "text/html; charset=utf-8" if target.suffix.lower() == ".html" else "text/javascript; charset=utf-8"
            return self.send_file(target, head, ctype, body=text.encode())
        return self.send_file(target, head)

    def serve_web(self, path, head):
        rel = path.lstrip("/") or "index.html"
        base = Path(self.web).resolve()
        target = (base / rel).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            raise ApiError(404, "Not found")
        return self.send_file(target, head)

    def read_json(self):
        length = self.headers.get("Content-Length")
        if length is None:
            return {}
        try:
            n = int(length)
        except ValueError:
            raise ApiError(400, "Invalid Content-Length") from None
        if n > MAX_JSON:
            self.close_connection = True
            raise ApiError(413, "Request too large")
        raw = self.rfile.read(n) if n else b""
        if not raw.strip():
            return {}
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ApiError(400, "The request body is not JSON") from None
        if not isinstance(body, dict):
            raise ApiError(400, "The request body must be a JSON object")
        return body

    def post(self):
        kind, path, q = self.route()
        if kind == "web":
            raise ApiError(405, "Method not allowed")
        if self.headers.get("X-CSD") != "1":
            self.close_connection = True
            raise ApiError(403, "Requests that change something must come from the GUI (X-CSD header missing)")
        s = self.service
        if path == "upload":
            return self.upload(q.get("name") or "video.mp4")
        body = self.read_json()
        if path == "analyze":
            return self.send_json(202, s.analyze(q.get("v"), body))
        if path == "cancel":
            return self.send_json(200, s.cancel(q.get("v")))
        if path == "delete":
            return self.send_json(200, s.delete(q.get("v")))
        if path == "calib/frame":
            return self.send_json(201, s.calib_frame(q.get("v"), body))
        if path == "calib/preview":
            return self.send_json(200, s.calib_preview(q.get("v"), body))
        if path == "calib/confirm":
            return self.send_json(201, s.calib_confirm(q.get("v"), body))
        if path == "calib/hog-edit":
            return self.send_json(200, s.hog_edit(body))
        raise ApiError(404, f"Unknown endpoint: {path or '/'}")

    def upload(self, name):
        s = self.service
        length = self.headers.get("Content-Length")
        if self.headers.get("Transfer-Encoding") or length is None:
            self.close_connection = True
            raise ApiError(411, "Send the file as the request body with a Content-Length")
        try:
            size = int(length)
        except ValueError:
            self.close_connection = True
            raise ApiError(400, "Invalid Content-Length") from None
        try:
            s.check_upload_name(name)
            if size <= 0:
                raise ApiError(400, "The file is empty")
            if size > s.max_upload_bytes():
                raise ApiError(413, f"The file is larger than this service accepts ({s.max_upload_bytes()} bytes)")
        except ApiError:
            self.close_connection = True  # the body was not read
            raise
        target = s.upload_target(name)
        partial_path = target.with_name(target.name + ".part")
        try:
            remaining = size
            with partial_path.open("wb") as out:
                while remaining:
                    chunk = self.rfile.read(min(CHUNK, remaining))
                    if not chunk:
                        raise ApiError(400, "The upload was interrupted")
                    out.write(chunk)
                    remaining -= len(chunk)
            partial_path.replace(target)
        except BaseException:
            partial_path.unlink(missing_ok=True)
            self.close_connection = True
            raise
        self.send_json(200, s.ingest(name, target, size))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Static camera (game state) service for the curling GUI.")
    parser.add_argument("--host", default=os.environ.get("CSD_HOST_BIND", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CSD_PORT_SINGLE", "8102")))
    parser.add_argument("--data", type=Path, default=os.environ.get("CSD_DATA_DIR") or None,
                        help="data directory (default: CSD_DATA_DIR, else services/gamestate/workbench-data)")
    parser.add_argument("--profile", type=Path, default=os.environ.get("CSD_GAMESTATE_PROFILE") or None,
                        help="workbench profile JSON (default: CSD_GAMESTATE_PROFILE, else prototype/config/workbench.json)")
    parser.add_argument("--fake", action="store_true", default=os.environ.get("CSD_FAKE_PIPELINE") == "1",
                        help="run a fake pipeline that writes a built-in example (also CSD_FAKE_PIPELINE=1)")
    parser.add_argument("--fake-stage-seconds", type=float, default=float(os.environ.get("CSD_FAKE_STAGE_S", "1.5")))
    parser.add_argument("--web", type=Path, default=os.environ.get("CSD_WEB_DIR") or None,
                        help="also serve the GUI's web/ folder at / (development only)")
    args = parser.parse_args(argv)
    from prototype.workbench import own_data_directory
    root = Path(__file__).resolve().parents[1]
    data = (args.data or root / "workbench-data").resolve()
    try:
        with own_data_directory(data):
            with ThreadingHTTPServer((args.host, args.port), Handler) as server:
                service = GameStateService(data=data, profile=args.profile, fake=args.fake,
                                           fake_stage_s=args.fake_stage_seconds)
                server.RequestHandlerClass = partial(Handler, service=service, web=args.web)
                server.daemon_threads = True
                mode = " (FAKE pipeline)" if args.fake else ""
                print(f"Static camera service{mode}: http://{args.host}:{server.server_port}/health · data {data}",
                      flush=True)

                def stop(signum, frame):
                    threading.Thread(target=server.shutdown, daemon=True).start()

                signal.signal(signal.SIGTERM, stop)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
                finally:
                    service.app.terminate_active_processes()
                    service.app.pool.shutdown(wait=False, cancel_futures=True)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
