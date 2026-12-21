"""Local product workbench for the shared left/right curling pipeline.

Launch: feasibility/scripts/python.sh -m prototype.workbench
Jobs and reviews persist; existing research artifacts are imported read-only.
"""

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

from prototype.detection_cache import digest

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).with_name("workbench.html")


MEDIA_SUFFIXES = {
    ".mp4",
    ".m4v",
    ".webm",
    ".mov",
    ".mkv",
    ".avi",
    ".ts",
    ".mts",
    ".m2ts",
    ".mpeg",
    ".mpg",
    ".ogv",
    ".flv",
    ".wmv",
    ".3gp",
}
UNSAFE_UPLOAD_SUFFIXES = {
    ".html",
    ".htm",
    ".xhtml",
    ".svg",
    ".js",
    ".mjs",
    ".cjs",
    ".css",
    ".xml",
}


def _sanitize_upload_name(raw_name):
    """Sanitize uploaded filenames and neutralize active web-document extensions."""
    name = Path(str(raw_name or "video.mp4")).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).lstrip(".")[:120]
    if not name:
        return "video.bin"
    if Path(name).suffix.lower() in UNSAFE_UPLOAD_SUFFIXES:
        stem = name
        while Path(stem).suffix.lower() in UNSAFE_UPLOAD_SUFFIXES:
            stem = Path(stem).stem
        stem = stem.strip("._-") or "video"
        return stem[:116] + ".bin"
    return name


def _terminate_process(process, timeout=5.0):
    """Terminate a child process group cleanly, falling back to SIGKILL."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.terminate()
        except OSError:
            return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.kill()
            except OSError:
                pass
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def fragmented_mp4(path):
    """True when media is stored in ``moof`` fragments instead of ``moov`` sample tables.

    Firefox seeks a fragmented MP4 by reading forward from its current position, so a
    multi-gigabyte recording appears to buffer forever after a jump. Chromium jumps
    directly, which is why the same file seeks in one browser and not the other.
    """
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        offset = 0
        while offset < size:
            stream.seek(offset)
            header = stream.read(16)
            if len(header) < 8:
                return False
            box = int.from_bytes(header[:4], "big")
            kind = header[4:8]
            if box == 1:
                box = int.from_bytes(header[8:16], "big")
            elif box == 0:
                box = size - offset
            if kind == b"moof":
                return True
            if box < 8:
                return False
            offset += box
    return False


class VideoHandler(SimpleHTTPRequestHandler):
    """Minimal JSON + byte-range handler so large local videos seek cleanly in the browser."""

    def respond(self, code, obj):
        payload = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def end_headers(self):
        if getattr(self, "_advertise_ranges", False):
            self.send_header("Accept-Ranges", "bytes")
            self._advertise_ranges = False
        super().end_headers()

    def list_directory(self, path):
        self.send_error(403, "Directory listing is disabled")
        return None

    def send_head(self):
        self._range = None
        self._advertise_ranges = False
        req_path = urlsplit(self.path).path
        path = Path(self.translate_path(self.path))
        value = self.headers.get("Range")
        if not (
            path.is_file()
            and (req_path.startswith("/media/") or path.suffix.lower() in MEDIA_SUFFIXES)
        ):
            return super().send_head()
        self._advertise_ranges = True
        if not value:
            return super().send_head()
        size = path.stat().st_size

        def unsatisfiable():
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()

        m = re.fullmatch(r"bytes=(\d*)-(\d*)", value)
        if not m or not any(m.groups()):
            unsatisfiable()
            return None
        a, b = m.groups()
        if a:
            start = int(a)
            end = min(int(b), size - 1) if b else size - 1
        else:
            start = max(0, size - int(b))
            end = size - 1
        if start >= size or start > end:
            unsatisfiable()
            return None
        f = path.open("rb")
        f.seek(start)
        self._range = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(self._range))
        self.end_headers()
        return f

    def copyfile(self, source, outputfile):
        try:
            if self._range is None:
                return shutil.copyfileobj(source, outputfile)
            remaining = self._range
            while remaining:
                chunk = source.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _clip_segment_x(p0, p1, x_lo, x_hi):
    """Clip a 2D line segment to [x_lo, x_hi] in x and [0, 1] in y."""
    x0, y0 = p0
    x1, y1 = p1
    if x0 > x1:
        x0, y0, x1, y1 = x1, y1, x0, y0
    if x1 < x_lo or x0 > x_hi:
        return None
    dx = x1 - x0
    if dx > 1e-12:
        if x0 < x_lo:
            y0 = y0 + (x_lo - x0) * (y1 - y0) / dx
            x0 = x_lo
        if x1 > x_hi:
            y1 = y0 + (x_hi - x0) * (y1 - y0) / (x1 - x0)
            x1 = x_hi
    pts = [
        [float(min(x_hi, max(x_lo, x0))), float(min(1.0, max(0.0, y0)))],
        [float(min(x_hi, max(x_lo, x1))), float(min(1.0, max(0.0, y1)))],
    ]
    return pts if pts[0] != pts[1] else None


def _calibrated_hog_line_normalized(calibration_assets, panel="left", hog_y_m=-6.401, half_width_m=2.375):
    """Project the calibrated hog line endpoints into [0, 1] source-image fractions, clipped to panel."""
    import numpy as np
    x_lo, x_hi = (0.0, 0.5) if panel == "left" else (0.5, 1.0)
    for asset in calibration_assets or []:
        rec = (asset.get("panels") or {}).get(panel)
        if not rec or not rec.get("H_normalized_source_to_local_m"):
            continue
        try:
            H = np.asarray(rec["H_normalized_source_to_local_m"], dtype=float)
            Hinv = np.linalg.inv(H)
            raw_pts = []
            for x_m in (-half_width_m, half_width_m):
                v = Hinv @ np.array([x_m, hog_y_m, 1.0], dtype=float)
                if abs(v[2]) < 1e-12:
                    raise ValueError("singular")
                raw_pts.append(((v[0] / v[2]) / 640.0, (v[1] / v[2]) / 360.0))
            pts = _clip_segment_x(raw_pts[0], raw_pts[1], x_lo, x_hi)
            if pts is not None:
                return pts
        except Exception:
            continue
    return None


def finite(value, name, low=None):
    value = float(value)
    if not math.isfinite(value) or (low is not None and value < low):
        raise ValueError("Invalid " + name)
    return value


@contextmanager
def own_data_directory(data):
    """Only one server may recover and mutate a job store at a time."""
    import fcntl
    data=Path(data).resolve();data.mkdir(parents=True,exist_ok=True)
    with (data/'.server.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another workbench server owns this data directory; use its existing URL') from None
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)


class Workbench:
    def __init__(self, root=ROOT, data=None, profile=None, external_jobs=()):
        self.root = Path(root).resolve()
        self.data = Path(data or self.root / "workbench-data").resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        for name in ["videos", "jobs", "uploads"]:
            (self.data / name).mkdir(exist_ok=True)
        self.profile_path = Path(profile or self.root / "prototype/config/workbench.json").resolve()
        self.profile = json.loads(self.profile_path.read_text())
        from prototype.calibration_store import CalibrationStore
        self.calibrations = CalibrationStore(self)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.RLock()
        self.processes = {}
        self.cancelled = set()
        self.history_lock = threading.Lock()
        self.history_cache = {}
        self.runtime_failures = {}
        self._job_list_cache = {}
        self.external_jobs = {self.identifier(job) for job in external_jobs}
        self.playback_lock = threading.Lock()
        for p in (self.data / "jobs").glob("*/job.json"):
            row = json.loads(p.read_text())
            if row["state"] in ["running", "queued"] and row["id"] not in self.external_jobs:
                row.update(
                    state="interrupted",
                    message="Application restarted. Existing outputs preserved; create a new run to process again.",
                )
                write(p, row)

    def path(self, value):
        if isinstance(value, Path):
            s = str(value)
        else:
            s = str(value).strip()
            while len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"', "`"):
                s = s[1:-1].strip()
            if s.startswith("file://"):
                s = unquote(urlsplit(s).path)
        p = Path(s).expanduser()
        return (self.root / p).resolve() if not p.is_absolute() else p.resolve()

    def identifier(self, value):
        if not re.fullmatch(r"[a-f0-9]{12}", value):
            raise ValueError("Invalid identifier")
        return value

    def video(self, identifier):
        return json.loads(
            (self.data / "videos" / (self.identifier(identifier) + ".json")).read_text()
        )

    def playback_path(self, video):
        """Browser playback copy; the analysis always reads the original recording.

        Recordings are fragmented MP4s. Chromium jumps straight to a seek target, but
        Firefox reads forward from the current position through the whole file, so a jump
        in a multi-gigabyte recording never appears to finish. A stream copy with the index
        at the front (no re-encode, identical frames and timestamps) lets both browsers
        seek immediately. The copy is created once per recording and reused.
        """
        source = Path(video["path"])
        try:
            if not fragmented_mp4(source):
                return source
        except OSError:
            return source
        cache_key = video.get("source_sha256")
        if not (isinstance(cache_key, str) and re.fullmatch(r"[a-f0-9]{12,64}", cache_key)):
            try:
                cache_key = digest(source)
            except OSError:
                return source
        cached = self.data / "playback" / (cache_key + "-faststart.mp4")
        if cached.is_file() and cached.stat().st_mtime >= source.stat().st_mtime:
            return cached
        with self.playback_lock:
            if cached.is_file() and cached.stat().st_mtime >= source.stat().st_mtime:
                return cached
            cached.parent.mkdir(exist_ok=True)
            partial = cached.with_name(cached.stem + ".partial.mp4")
            try:
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-map", "0",
                     "-c", "copy", "-movflags", "+faststart", str(partial)],
                    check=True,
                )
                partial.replace(cached)
            except (OSError, subprocess.CalledProcessError):
                partial.unlink(missing_ok=True)
                return source
        return cached

    def job(self, identifier):
        result = json.loads(
            (self.data / "jobs" / self.identifier(identifier) / "job.json").read_text()
        )
        with self.lock:
            failure = self.runtime_failures.get(identifier)
            if failure:
                result.update(failure)
                try:
                    self.update(identifier, **failure)
                    self.runtime_failures.pop(identifier, None)
                except OSError:
                    pass  # Keep the live API truthful while storage is unavailable.
        result["externally_managed"] = identifier in self.external_jobs and result["state"] in ("queued", "running")
        result["reviews"] = self.reviews(identifier)
        from prototype.review_presentation import focused_views
        result=focused_views(self,result)
        # Viewer HTML can be repaired without rerunning immutable observations.
        # Give the browser a new URL when that presentation changes.
        throws = self.data / "jobs" / identifier / "result/throws/index.html"
        if throws.exists():
            result["throw_url"] = self.file_url(throws)
        result["viewer_revisions"] = {}
        for key in ("board_url", "trajectory_url", "throw_url"):
            url = result.get(key)
            path = self.resolve_file_url(url) if url else None
            if path and path.is_file():
                assets = [path, path.with_name("states.js"), path.with_name("rink-data.js"), path.with_name("effects.js")]
                fingerprint = "".join(digest(asset) for asset in assets if asset.is_file())
                result["viewer_revisions"][key] = hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
        events_path = self.data / "jobs" / identifier / "observations/events.json"
        result['has_completed_detector_scan'] = False
        if events_path.exists():
            try:result['has_completed_detector_scan'] = json.loads(events_path.read_text()).get('status') == 'development_complete_event_stage'
            except json.JSONDecodeError:pass
        result['committed_detector_prefix'] = None
        if result['state'] in ['failed','interrupted','cancelled'] and not result['has_completed_detector_scan']:
            try:
                from prototype.detection_cache import verify_committed_prefix
                result['committed_detector_prefix']=verify_committed_prefix(events_path.parent)
            except (OSError,ValueError,KeyError,TypeError):pass
        result["can_retry"] = (
            result["state"] in ["failed", "interrupted", "cancelled"] and events_path.exists()
        )
        result['can_rebuild_outputs'] = result['state']=='done' and result['has_completed_detector_scan'] and not result.get('imported')
        progress = self.data / "jobs" / identifier / "observations/progress.json"
        if result["state"] == "running" and progress.exists():
            try:
                result["observation_progress"] = json.loads(progress.read_text())
            except json.JSONDecodeError:
                pass
        return result

    def job_list(self):
        """Lightweight sidebar rows; avoids rebuilding viewer presentations per job."""
        rows = []
        for p in (self.data / "jobs").glob("*/job.json"):
            identifier = p.parent.name
            events_path = p.parent / "observations/events.json"
            try:
                stat = p.stat()
                events_stat = events_path.stat() if events_path.exists() else None
            except OSError:
                continue
            key = (stat.st_mtime_ns, stat.st_size,
                   events_stat and (events_stat.st_mtime_ns, events_stat.st_size))
            with self.lock:
                cached = self._job_list_cache.get(identifier)
            if cached and cached[0] == key:
                row = dict(cached[1])
            else:
                try:
                    full = json.loads(p.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                summary = full.get("summary") or {}
                row = {k: full.get(k) for k in (
                    "id", "name", "state", "message", "imported", "created_at",
                    "start_s", "end_s", "source_sha256", "video_id")}
                row["summary"] = {
                    "calibration": {"status": (summary.get("calibration") or {}).get("status")},
                    "trajectory_status": summary.get("trajectory_status"),
                }
                complete = False
                if events_stat is not None:
                    try:
                        complete = json.loads(events_path.read_text()).get("status") == "development_complete_event_stage"
                    except (OSError, json.JSONDecodeError):
                        pass
                row["has_completed_detector_scan"] = complete
                row["committed_detector_prefix"] = None
                if row["state"] in ("failed", "interrupted", "cancelled") and not complete and events_stat is not None:
                    try:
                        from prototype.detection_cache import verify_committed_prefix
                        row["committed_detector_prefix"] = verify_committed_prefix(events_path.parent)
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                with self.lock:
                    self._job_list_cache[identifier] = (key, dict(row))
            with self.lock:
                failure = self.runtime_failures.get(identifier)
            if failure:
                row.update(failure)
            rows.append(row)
        return sorted(rows, key=lambda x: x.get("created_at") or 0, reverse=True)

    def jobs(self):
        return sorted(
            [self.job(p.parent.name) for p in (self.data / "jobs").glob("*/job.json")],
            key=lambda x: x["created_at"],
            reverse=True,
        )

    def viewer_html(self, path):
        """Serve coherent HTML/data versions without mutating saved experiments."""
        path = Path(path)
        def version(match):
            asset = path.with_name(match[2])
            if not asset.is_file():
                return match[0]
            return 'src=' + match[1] + match[2] + '?data=' + digest(asset)[:16] + match[1]
        text = re.sub(r'''src=(["'])(states\.js|rink-data\.js|effects\.js)(?:\?[^"']*)?\1''',
                      version, path.read_text())
        text = re.sub(r'(<video\b[^>]*\bpreload=)(["\'])metadata\2', r'\1\2auto\2', text)
        if "window.frameElement?.dataset?.tab" not in text:
            text = text.replace(
                "video.addEventListener('loadedmetadata',()=>show());",
                "video.addEventListener('seeked',()=>draw(video.currentTime));video.addEventListener('loadedmetadata',()=>show(!window.frameElement?.dataset?.tab));",
            )
            text = text.replace(
                "function initializeVideo(){if(initialized)return;initialized=true;overlay.width=video.videoWidth;overlay.height=video.videoHeight;show()}",
                "function initializeVideo(){if(initialized)return;initialized=true;overlay.width=video.videoWidth;overlay.height=video.videoHeight;show(!window.frameElement?.dataset?.tab)}",
            )
            text = text.replace(
                "video.addEventListener('seeked',()=>{if(hasDecodedFrame)renderAt(presentedTime)});",
                "video.addEventListener('seeked',()=>{if(!hasDecodedFrame&&video.readyState>=2){presentedTime=video.currentTime;hasDecodedFrame=true}if(hasDecodedFrame)renderAt(presentedTime)});",
            )
            if "window.showBoard=" not in text:
                text = text.replace(
                    "video.addEventListener('loadedmetadata',initializeVideo);clear('Waiting for source video…');show(false);",
                    "video.addEventListener('loadedmetadata',initializeVideo);clear('Waiting for source video…');show(false);window.showBoard=show;",
                )
            text = text.replace(
                "video.addEventListener('loadedmetadata',choose);if(video.readyState>=1)choose();",
                "video.addEventListener('seeking',()=>{if(Math.abs(video.currentTime-(presentedTime??-1))>1e-3)presentedTime=null});video.addEventListener('seeked',()=>{if(video.readyState>=2)presentedTime=video.currentTime});if(!window.frameElement?.dataset?.tab){video.addEventListener('loadedmetadata',choose);if(video.readyState>=1)choose();}",
            )
        return text.encode()

    def update(self, identifier, **values):
        with self.lock:
            p = self.data / "jobs" / identifier / "job.json"
            row = json.loads(p.read_text())
            row.update(values)
            write(p, row)

    def file_url(self, path):
        from urllib.parse import quote

        resolved = Path(path).resolve()
        if resolved.is_relative_to(self.data):
            relative = resolved.relative_to(self.data)
            return "/data-files/" + quote(str(relative), safe="/")
        if resolved.is_relative_to(self.root):
            relative = resolved.relative_to(self.root)
            return "/files/" + quote(str(relative), safe="/")
        raise ValueError("Path is outside allowed workspace and data directories")

    def resolve_file_url(self, url):
        parsed_path = unquote(urlsplit(url).path)
        if parsed_path.startswith("/data-files/"):
            rel = parsed_path.removeprefix("/data-files/")
            base = self.data
        elif parsed_path.startswith("/files/"):
            rel = parsed_path.removeprefix("/files/")
            base = self.root
        else:
            return None
        candidate = (base / rel).resolve()
        if not candidate.is_relative_to(base):
            return None
        return candidate

    def check_static_access(self, url_path):
        """Return (status_code, resolved_path_or_None) for /files/ and /data-files/."""
        parsed_path = unquote(urlsplit(url_path).path)
        if parsed_path.startswith("/data-files/"):
            rel = parsed_path.removeprefix("/data-files/")
            base = self.data
        elif parsed_path.startswith("/files/"):
            rel = parsed_path.removeprefix("/files/")
            base = self.root
        else:
            return (404, None)
        candidate = (base / rel).resolve()
        if not candidate.is_relative_to(base):
            return (404, None)
        rel_parts = candidate.relative_to(base).parts
        if any(part.startswith(".") for part in rel_parts):
            return (403, None)
        uploads_dir = (self.data / "uploads").resolve()
        if candidate == uploads_dir or candidate.is_relative_to(uploads_dir):
            return (403, None)
        if candidate.is_dir():
            return (403, None)
        return (200, candidate)

    def register_video(self, path):
        import cv2

        if isinstance(path, str) and not path.strip().strip("'\"`"):
            raise ValueError("Enter a video path")
        path = self.path(path)
        if path.is_dir():
            preferred = path / "source-1080p.mp4"
            if preferred.is_file():
                path = preferred.resolve()
            else:
                candidates = [
                    p for p in path.iterdir()
                    if p.is_file() and p.suffix.lower() in MEDIA_SUFFIXES
                ]
                if len(candidates) == 1:
                    path = candidates[0].resolve()
        if not path.is_file():
            raise ValueError("Video file does not exist")
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not cap.isOpened() or fps <= 0 or frames <= 0:
                raise ValueError("Cannot decode this video")
            result = {
                "id": uuid.uuid4().hex[:12],
                "path": str(path),
                "name": path.name,
                "source_sha256": digest(path),
                "fps": fps,
                "duration_s": frames / fps,
                "size_px": [
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                ],
            }
        finally:
            cap.release()
        # The project holdout is reserved by the user's explicit development order.
        reservation = (
            self.root / "validation/next-match-frozen-evaluation-2026-10-26/selected-source.json"
        )
        if reservation.exists():
            saved = json.loads(reservation.read_text())
            if result["source_sha256"] == saved.get("full_source_sha256"):
                raise ValueError(
                    "This recording is reserved for the frozen evaluation; development processing is disabled."
                )
        with self.lock:
            for existing_file in sorted(
                (self.data / "videos").glob("*.json"),
                key=lambda x: x.stat().st_mtime,
            ):
                try:
                    existing = json.loads(existing_file.read_text())
                    existing_path = Path(existing["path"]).resolve()
                except (OSError, KeyError, TypeError, json.JSONDecodeError):
                    continue
                if (
                    existing_path == path
                    and existing.get("source_sha256") == result["source_sha256"]
                    and existing.get("id")
                ):
                    result["id"] = existing["id"]
                    write(self.data / "videos" / (result["id"] + ".json"), result)
                    return result
            write(self.data / "videos" / (result["id"] + ".json"), result)
            return result

    def videos(self):
        job_names = {}
        job_rows = []
        for p in (self.data / "jobs").glob("*/job.json"):
            try:
                job_rows.append(json.loads(p.read_text()))
            except (OSError, json.JSONDecodeError):
                continue
        for row in sorted(job_rows, key=lambda r: r.get("created_at", 0)):
            sha = row.get("source_sha256")
            if sha and row.get("name"):
                job_names[sha] = row["name"]
        uploads_dir = (self.data / "uploads").resolve()
        by_sha = {}
        for p in sorted((self.data / "videos").glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                v = json.loads(p.read_text())
                fpath = Path(v["path"]).resolve()
                if not fpath.is_file():
                    continue
            except (OSError, KeyError, json.JSONDecodeError):
                continue
            sha = v.get("source_sha256") or str(fpath)
            is_upload = fpath.is_relative_to(uploads_dir)
            prev = by_sha.get(sha)
            if prev is not None and (is_upload or not prev[0]):
                continue
            parent_name = fpath.parent.name
            fallback = f"{parent_name}/{fpath.name}" if parent_name else fpath.name
            label = f"{job_names[sha]} · {fallback}" if sha in job_names else fallback
            by_sha[sha] = (is_upload, {**v, "path": str(fpath), "label": label})
        return [item[1] for item in by_sha.values()]

    def defaults(self):
        line_path = self.path(self.profile["line_config"])
        match_path = self.path(self.profile["match_config"])
        line = json.loads(line_path.read_text())
        match = json.loads(match_path.read_text())
        return {
            "line": line["lines"][0]["endpoints_normalized"],
            "heights": match["feature_heights_m"],
            "dimensions": self.profile["state_config"],
            "teams": match["scoreboard_team_labels"],
            "profile_sha256": digest(self.profile_path),
            "rotation_status": "Experimental: handle localization tested; physical angular tracking and revolution counts unavailable.",
            "calibration_required": bool(self.profile.get("calibration_required", False)),
            "calibration": self.calibrations.options(),
            "videos": self.videos(),
        }

    def prepare(self, request):
        video = self.video(request["video_id"])
        identifier = uuid.uuid4().hex[:12]
        start = finite(request.get("start_s", 0), "start", 0)
        end = finite(request.get("end_s", video["duration_s"]), "end", 0)
        if not start < end <= video["duration_s"]:
            raise ValueError("Select an interval inside the video")
        if round(start*video['fps']) >= round(end*video['fps']):
            raise ValueError('Analysis interval must contain at least one source frame')
        requested_calibrations = request.get("calibration_ids", [])
        calibration_assets = None
        if self.profile.get("calibration_required") or requested_calibrations:
            calibration_assets = self.calibrations.selected(
                requested_calibrations, video["source_sha256"], [start, end])
            if digest(video['path']) != video['source_sha256']:
                raise ValueError('Recording changed after loading; reload and calibrate the source')
        defaults = self.defaults()
        detection_cache = None
        cache_job = request.get('detection_cache_job_id')
        if cache_job:
            from prototype.public_event_audit import verify_scan
            previous = self.data/'jobs'/self.identifier(cache_job)
            previous_spec = json.loads((previous/'spec.json').read_text())
            old_job=self.job(cache_job)
            partial=not old_job['has_completed_detector_scan']
            if partial and not old_job['committed_detector_prefix']:
                raise ValueError('Saved detector scan has no verified committed prefix')
            metadata='protocol.json' if partial else 'events.json'
            events = json.loads((previous/'observations'/metadata).read_text())
            if previous_spec['source_sha256'] != video['source_sha256'] or events['source_sha256'] != video['source_sha256']:
                raise ValueError('Saved detections must match this recording')
            if not partial and events['source_interval_s'] != [start,end]:
                raise ValueError('Saved detections must match the exact analysis interval')
            if partial and (round(events['source_interval_s'][0]*video['fps'])!=round(start*video['fps']) or
                            end<=old_job['committed_detector_prefix']['last_source_time_s']):
                raise ValueError('Resumed analysis must start on the saved grid and extend beyond its committed prefix')
            line_config = json.loads(self.path(self.profile['line_config']).read_text())
            if events['source_fps'] != video['fps']:
                raise ValueError('Saved detector scan uses a different source frame rate')
            if events['sample_step_frames'] != max(1, round(video['fps']/line_config['sample_hz'])):
                raise ValueError('Saved detector scan uses a different sampling grid')
            if partial:
                verified=old_job['committed_detector_prefix']
            else:
                with (previous/'observations/observations.jsonl').open() as stream:
                    verified = verify_scan(events, (json.loads(line) for line in stream))
            detection_cache = {'job_id': cache_job, 'path': str((previous/'observations').resolve()),
                               'scan_verification': verified,
                               'sha256': {name: digest(previous/'observations'/name) for name in
                                          ['observations.jsonl','protocol.json','config.json', 'progress.json' if partial else 'events.json']},
                               'scope': 'Detector observations only. Tracker, calibration, associations and downstream stages rerun. Exact model/runtime/decoder/adapter checks occur before replay.'}
            if partial:detection_cache['prefix_samples']=verified['verified_sampled_frames']
        raw_line = request.get("line")
        if not raw_line and calibration_assets:
            line = _calibrated_hog_line_normalized(calibration_assets) or defaults["line"]
        else:
            line = defaults["line"] if raw_line is None else raw_line
        if len(line) != 2 or any(len(p) != 2 for p in line):
            raise ValueError("Choose two event-line points")
        line = [[finite(v, "line coordinate", 0) for v in p] for p in line]
        if any(v > 1 for p in line for v in p) or line[0] == line[1]:
            raise ValueError("Invalid event line")
        teams = request.get("teams", defaults["teams"])
        if (
            len(teams) != 2
            or any(not isinstance(t, str) or not t.strip() or len(t) > 30 for t in teams)
            or teams[0] == teams[1]
        ):
            raise ValueError("Enter two distinct team names: red, then yellow")
        heights = {
            k: finite(request.get("heights", {}).get(k, v), k, 0)
            for k, v in defaults["heights"].items()
        }
        dimensions = {
            k: finite(request.get("dimensions", {}).get(k, v), k, 0.000001)
            for k, v in defaults["dimensions"].items()
            if k.endswith("_m")
        }
        if calibration_assets and abs(dimensions.get('house_radius_m', 1.829)-1.829)>1e-8:
            raise ValueError('Saved calibration uses the nominal 1.829 m outer house radius; incompatible dimensions cannot be applied')
        output = self.data / "jobs" / identifier
        output.mkdir()
        code_root = output / "code"
        code_root.mkdir()
        code_hashes = {}
        skip_dirs = {
            "tests", "runs", "vision", "rectification", "cross-view",
            "throw-analysis", "throw-segments", "stone-accuracy",
            "trajectory-accuracy", "pre-gate-audit", "body-localization",
            "continuous", "gate-study", "spin", "spin-feasibility",
            "reasoning", "release-audit", "evidence", "sources", "demo",
            "uploads", "__pycache__",
        }
        proto_root = self.root / "prototype"
        for source in proto_root.rglob("*"):
            if not source.is_file() or source.suffix not in {
                ".py",
                ".js",
                ".html",
                ".css",
                ".yaml",
                ".yml",
            }:
                continue
            rel_proto = source.relative_to(proto_root)
            if any(part in skip_dirs or part.startswith("full-match-") for part in rel_proto.parts[:-1]):
                continue
            relative = source.relative_to(self.root)
            target = code_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            code_hashes[str(relative)] = digest(target)
        # Shared assets remain inputs; the observation stage hashes its actual
        # weights/references. Executable Python is frozen for every new run.
        for name in ["validation", "models", "research"]:
            if (self.root / name).exists():
                (code_root / name).symlink_to(self.root / name, target_is_directory=True)
        line_path = self.path(self.profile["line_config"])
        line_config = json.loads(line_path.read_text())
        tracker_source = (line_path.parent / line_config["tracker_config"]).resolve()
        if tracker_source.is_relative_to(self.root):
            snapshotted_tracker = code_root / tracker_source.relative_to(self.root)
            if snapshotted_tracker.is_file():
                tracker_source = snapshotted_tracker.resolve()
        line_config["tracker_config"] = str(tracker_source)
        line_config["lines"] = [{**line_config["lines"][0], "endpoints_normalized": line}]
        match_path = self.path(self.profile["match_config"])
        match = json.loads(match_path.read_text())
        for key in ["calibration", "reference_annotations", "reference_frames", "ocr_model_dir"]:
            if match.get(key):
                match[key] = str((match_path.parent / match[key]).resolve())
        if match.get('camera_foreground_checkpoint'):
            match['camera_foreground_checkpoint']=str((match_path.parent/match['camera_foreground_checkpoint']).resolve())
        match.update(feature_heights_m=heights, scoreboard_team_labels=teams)
        calibration_path = None
        if calibration_assets:
            calibration_path = self.calibrations.snapshot(calibration_assets, output, video['source_sha256'], [start, end])
            match.update(geometry_mode='explicit_source_calibration_v1',
                         source_calibration_bundle=str(calibration_path.resolve()))
        colour = json.loads(self.path(self.profile["colour_config"]).read_text())
        colour["cache_dir"] = self.profile["colour_cache"]
        state = {
            **self.profile["state_config"],
            **dimensions,
            "group_to_team": dict(zip(["red", "yellow"], teams)),
            "team_mapping_provenance": "User-supplied team/handle-colour metadata",
        }
        for name, value in [
            ("line.json", line_config),
            ("match.json", match),
            ("colour.json", colour),
            ("state.json", state),
        ]:
            write(output / name, value)
        spec = {
            "schema_version": "curling-product-job-v1",
            "video": video["path"],
            "source_sha256": video["source_sha256"],
            "video_url": "/media/" + video["id"],
            "video_id": video["id"],
            "output": str(output),
            "start_s": start,
            "end_s": end,
            "line_config": str(output / "line.json"),
            "match_config": str(output / "match.json"),
            "state_config": str(output / "state.json"),
            "colour_config": str(output / "colour.json"),
            "profile": self.profile,
            "profile_sha256": digest(self.profile_path),
            "code_root": str(code_root),
            "code_sha256": code_hashes,
            "evaluation_scope": "Development run; not independent transfer validation.",
            "calibration_ids": requested_calibrations,
            "calibration_bundle_sha256": digest(calibration_path) if calibration_path else None,
            "detection_cache": detection_cache,
        }
        write(output / "spec.json", spec)
        write(
            output / "job.json",
            {
                "id": identifier,
                "name": request.get("name") or video["name"],
                "created_at": time.time(),
                "state": "queued",
                "message": "Queued",
                "stage": None,
                "stages": [],
                "video_id": video["id"],
                "source_sha256": video["source_sha256"],
                "start_s": start,
                "end_s": end,
                "result_url": None,
                "rotation_status": defaults["rotation_status"],
                "imported": False,
                "calibration_origin": "explicit_operator_markings" if calibration_assets else "legacy_experimental_geometry",
                "detection_cache_job_id": cache_job,
            },
        )
        return identifier

    def submit(self, request):
        identifier = self.prepare(request)
        self.schedule(identifier)
        return self.job(identifier)

    def schedule(self,identifier):
        future=self.pool.submit(self.execute,identifier)
        def finished(result):
            if result.cancelled():return
            error=result.exception()
            if error is None:return
            import traceback
            traceback.print_exception(error)
            failure={'state':'failed','stage':None,'message':f'Worker failed: {type(error).__name__}: {error}'}
            with self.lock:
                self.runtime_failures[identifier]=failure
                try:
                    self.update(identifier,**failure)
                    self.runtime_failures.pop(identifier,None)
                except OSError:pass
        future.add_done_callback(finished)
        return future

    def retry(self, identifier):
        """Reprocess a verified completed scan, preserving the failed run intact."""
        return self._rebuild_outputs(identifier,allow_completed=False)

    def rebuild_outputs(self,identifier):
        """Use current downstream code on frozen observations in a new job."""
        return self._rebuild_outputs(identifier,allow_completed=True)

    def _rebuild_outputs(self,identifier,*,allow_completed):
        from prototype.public_event_audit import verify_scan

        previous = self.data / "jobs" / self.identifier(identifier)
        old = json.loads((previous / "spec.json").read_text())
        allowed=['failed','interrupted','cancelled']+(['done'] if allow_completed else [])
        if self.job(identifier)["state"] not in allowed:
            raise ValueError("Only an unfinished run can be retried")
        events = json.loads((previous / "observations/events.json").read_text())

        def rows(name):
            with (previous / "observations" / name).open() as stream:
                for line in stream:
                    yield json.loads(line)

        scan = verify_scan(events, rows("observations.jsonl"))
        verify_scan(events, rows("match-observations.jsonl"))
        if events["source_sha256"] != old["source_sha256"]:
            raise ValueError("Saved observations do not match the source")
        match = json.loads((previous / "match.json").read_text())
        line = json.loads((previous / "line.json").read_text())
        state = json.loads((previous / "state.json").read_text())
        new = self.prepare(
            {
                "video_id": old["video_id"],
                "start_s": old["start_s"],
                "end_s": old["end_s"],
                "name": self.job(identifier)["name"] + (" · rebuilt outputs" if allow_completed else " · retry"),
                "teams": match["scoreboard_team_labels"],
                "line": line["lines"][0]["endpoints_normalized"],
                "heights": match["feature_heights_m"],
                "dimensions": state,
                "calibration_ids": old.get("calibration_ids", []),
            }
        )
        output = self.data / "jobs" / new
        try:
            for name in ["line.json", "match.json", "state.json", "colour.json"]:
                shutil.copyfile(previous / name, output / name)
            new_match = json.loads((output / "match.json").read_text())
            if new_match.get("source_calibration_bundle"):
                new_cal = output / "camera-calibration.json"
                if not new_cal.is_file() and (previous / "camera-calibration.json").is_file():
                    shutil.copyfile(previous / "camera-calibration.json", new_cal)
                if new_cal.is_file():
                    new_match["source_calibration_bundle"] = str(new_cal.resolve())
                    write(output / "match.json", new_match)
            shutil.copytree(previous / "observations", output / "observations",symlinks=True)
            spec = json.loads((output / "spec.json").read_text())
            spec["reused_observations_from"] = identifier
            spec['observation_reuse_scope']='Frozen detections, tracking and geometry copied with input hashes; current downstream code reruns in a separate development job. Original outputs remain unchanged.'
            spec["reused_scan_verification"] = scan
            spec["reused_input_sha256"] = {
                name: digest(previous / "observations" / name)
                for name in [
                    "events.json",
                    "observations.jsonl",
                    "match-observations.jsonl",
                    "score-observations.jsonl",
                ]
            }
            # Also reuse verified track colours when observations and colour config are unchanged.
            prev_tc = previous / "track-colours.json"
            if prev_tc.is_file():
                try:
                    tc_doc = json.loads(prev_tc.read_text())
                    eff_hz = float(events.get("effective_sample_hz") or 10.0)
                    min_obs = tc_doc.get("provenance", {}).get("settings", {}).get("minimum_track_observations", 999)
                    if (tc_doc.get("source_sha256") == old["source_sha256"]
                            and tc_doc.get("provenance", {}).get("observations_sha256")
                            == spec["reused_input_sha256"]["match-observations.jsonl"]
                            and tc_doc.get("provenance", {}).get("model", {}).get("config_sha256")
                            == digest(output / "colour.json")
                            and min_obs <= max(3, round(0.6 * eff_hz))):
                        shutil.copyfile(prev_tc, output / "track-colours.json")
                        spec["reused_colours_from"] = identifier
                        spec["reused_input_sha256"]["track-colours.json"] = digest(output / "track-colours.json")
                except Exception:
                    pass
            write(output / "spec.json", spec)
            self.update(
                new,
                reused_observations_from=identifier,
                message="Verified completed observations reused; rebuilding remaining outputs",
            )
            self.schedule(new)
        except Exception as exc:
            self.update(new, state="failed", message=str(exc))
            raise
        return self.job(new)

    def execute(self, identifier):
        with self.lock:
            if identifier in self.cancelled:
                self.update(identifier, state="cancelled", message="Cancelled before processing")
                return
        output = self.data / "jobs" / identifier
        spec = json.loads((output / "spec.json").read_text())
        if digest(spec["video"]) != spec["source_sha256"]:
            self.update(
                identifier,
                state="failed",
                message="Source video changed since loading; load the recording again.",
            )
            return
        p = spec["profile"]
        code_root = Path(spec["code_root"])
        # Preserve the venv executable path: resolving its symlink loses the venv.
        inference = (self.root / p["inference_python"]).absolute()
        required = [inference, self.path(p["detector_checkpoint"])]
        if p["detector_backend"] == "openvino_gpu":
            required.append(self.path(p["detector_export"]))
        for path in required:
            if not path.exists():
                self.update(
                    identifier, state="failed", message="Missing runtime dependency: " + str(path)
                )
                return
        runtime_env = dict(p.get("runtime_environment", {}))
        existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
        configured_ld = runtime_env.pop("LD_LIBRARY_PATH", "")
        env = {
            **os.environ,
            **runtime_env,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        ld_parts = [part for part in (configured_ld, existing_ld) if part]
        if ld_parts:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)
        wrapper = str(self.root / "feasibility/scripts/python.sh")
        spec_path = str(output / "spec.json")
        observation = [
            wrapper,
            "-m",
            "prototype.learned_event_pipeline",
            "--video",
            spec["video"],
            "--source-id",
            identifier,
            "--start",
            str(spec["start_s"]),
            "--end",
            str(spec["end_s"]),
            "--event-line-config",
            spec["line_config"],
            "--match-state-config",
            spec["match_config"],
            "--stone-detector-checkpoint",
            str(self.path(p["detector_checkpoint"])),
            "--stone-detector-backend",
            p["detector_backend"],
            "--output-dir",
            str(output / "observations"),
        ]
        if p["detector_backend"] == "openvino_gpu":
            observation += ["--stone-detector-export", str(self.path(p["detector_export"]))]
        elif p.get("detector_device"):
            observation += ["--stone-detector-device", str(p["detector_device"])]
        if spec.get('detection_cache'):
            cache = spec['detection_cache']
            for name, expected in cache['sha256'].items():
                if digest(Path(cache['path'])/name) != expected:
                    self.update(identifier, state='failed', message='Saved detector scan changed after analysis was queued')
                    return
            observation += ['--detection-cache', cache['path']]
            if cache.get('prefix_samples'):
                observation += ['--detection-cache-prefix-samples',str(cache['prefix_samples'])]
        stages = [
            ("observations", inference, [], observation),
            (
                "stone_colours",
                inference,
                [p["colour_dependencies"]],
                [
                    wrapper,
                    "-m",
                    "prototype.track_colours",
                    "--public-run",
                    str(output / "observations"),
                    "--video",
                    spec["video"],
                    "--output",
                    str(output / "track-colours.json"),
                    "--config",
                    spec["colour_config"],
                ],
            ),
            (
                "trajectories",
                inference,
                [],
                [
                    wrapper,
                    "-m",
                    "prototype.product_pipeline",
                    "--stage",
                    "assemble",
                    "--spec",
                    spec_path,
                ],
            ),
            (
                "boards",
                inference,
                [],
                [
                    wrapper,
                    "-m",
                    "prototype.product_pipeline",
                    "--stage",
                    "boards",
                    "--spec",
                    spec_path,
                ],
            ),
            (
                "report",
                inference,
                [],
                [
                    wrapper,
                    "-m",
                    "prototype.product_pipeline",
                    "--stage",
                    "finish",
                    "--spec",
                    spec_path,
                ],
            ),
        ]
        if spec.get("reused_observations_from"):
            stages = [s for s in stages if s[0] != "observations"]
        if spec.get("reused_colours_from"):
            stages = [s for s in stages if s[0] != "stone_colours"]
        started = time.time()
        record = []
        try:
            for name, python, extra, command in stages:
                with self.lock:
                    if identifier in self.cancelled:
                        raise InterruptedError("Cancelled")
                self.update(
                    identifier,
                    state="running",
                    stage=name,
                    message={
                        "observations": "Detecting and tracking stones",
                        "observation_view": "Reusing verified observations and rebuilding views",
                        "colour": "Classifying stone colours",
                        "trajectories": "Building trajectory views",
                        "stone_colours": "Classifying colours of all tracked stones",
                        "boards": "Building synchronized board state",
                        "report": "Preparing report",
                    }[name],
                    started_at=started,
                    stages=record,
                )
                stage_start = time.time()
                stage = {
                    "stage": name,
                    "command": command,
                    "started_at": stage_start,
                    "state": "running",
                }
                record.append(stage)
                write(output / "stages.json", record)
                stage_env = {
                    **env,
                    "CURLING_PYTHON": str(python),
                    "PYTHONPATH": os.pathsep.join(
                        [str(code_root), str(code_root / "prototype"), *extra]
                    ),
                }
                if name in ("colour", "stone_colours"):
                    stage_env["HF_HUB_OFFLINE"] = "1"
                with (output / (name + ".log")).open("w") as log:
                    with self.lock:
                        if identifier in self.cancelled:
                            raise InterruptedError("Cancelled")
                        process = subprocess.Popen(
                            command,
                            cwd=code_root,
                            env=stage_env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        self.processes[identifier] = process
                    try:
                        code = process.wait()
                    finally:
                        with self.lock:
                            self.processes.pop(identifier, None)
                stage.update(
                    state="done" if code == 0 else "failed",
                    exit_code=code,
                    wall_s=time.time() - stage_start,
                )
                write(output / "stages.json", record)
                with self.lock:
                    cancelled = identifier in self.cancelled
                if cancelled:
                    raise InterruptedError("Cancelled")
                if code:
                    raise RuntimeError(name + " failed; see " + name + ".log")
            summary = json.loads((output / "result/summary.json").read_text())
            frozen_panels = summary.get("frozen_panels") or {}
            frozen_intervals = sum(len(panel.get("frozen_intervals") or [])
                                   for panel in (frozen_panels.get("panels") or {}).values())
            findings = []
            if summary.get("calibration", {}).get("status") == "gaps_present":
                findings.append("calibration gaps")
            if summary.get("trajectory_status") == "incomplete":
                findings.append("metric trajectories are incomplete")
            if frozen_intervals:
                findings.append(f"{frozen_intervals} static camera-panel interval(s) flagged (diagnostic only)")
            self.update(
                identifier,
                state="done",
                stage=None,
                message=("Processing finished: " + "; ".join(findings) if findings
                         else "Processing finished; accuracy and identity require review"),
                stages=record,
                wall_s=time.time() - started,
                result_url=self.file_url(output / "result/index.html"),
                board_url=self.file_url(output / "result/boards/index.html"),
                trajectory_url=self.file_url(output / "result/trajectories/index.html"),
                summary=summary,
                calibration_url=(self.file_url(output/'result/calibration/index.html') if (output/'result/calibration/index.html').exists() else None),
            )
        except Exception as exc:
            self.update(
                identifier,
                state="cancelled" if isinstance(exc, InterruptedError) else "failed",
                message=str(exc),
                stages=record,
                wall_s=time.time() - started,
            )

    def cancel(self, identifier):
        self.identifier(identifier)
        current = self.job(identifier)
        if current["externally_managed"]:
            raise ValueError("This run is managed by another worker")
        with self.lock:
            self.cancelled.add(identifier)
            process = self.processes.get(identifier)
            if process is None and current["state"] == "queued":
                self.update(identifier, state="cancelled", message="Cancelled before processing")
        if process is not None:
            _terminate_process(process)
        return {"status": "cancellation_requested"}

    def terminate_active_processes(self):
        with self.lock:
            active = list(self.processes.items())
            for identifier, _ in active:
                self.cancelled.add(identifier)
        for _, process in active:
            _terminate_process(process)

    def import_result(self, viewer, video, trajectory=None, name=None):
        viewer = self.path(viewer)
        self.file_url(viewer / "index.html")
        manifest = json.loads((viewer / "manifest.json").read_text())
        asset = self.register_video(video)
        if manifest["source_sha256"] != asset["source_sha256"]:
            raise ValueError("Result belongs to a different video")
        states = json.loads((viewer / "states.json").read_text())
        trajectory_url = self.file_url(trajectory) if trajectory else None
        evidence = {
            "board_states_sha256": digest(viewer / "states.json"),
            "source_sha256": asset["source_sha256"],
        }
        if trajectory:
            data_path = self.path(trajectory).parent / "rink-data.js"
            text = data_path.read_text()
            assignment = re.fullmatch(r"\s*window\.RINK_DATA\s*=\s*(.*);\s*", text, flags=re.DOTALL)
            if not assignment:
                raise ValueError("Expected a shared-rink trajectory viewer")
            data = json.loads(assignment[1])
            if (data.get("provenance") or {}).get("source_sha256") != asset["source_sha256"]:
                raise ValueError("Trajectory viewer belongs to a different video")
            board_events = {e["event_id"]: e["crossing_time_s"] for e in states["events"]}
            trajectory_events = {e["id"]: e["time_s"] for e in data["events"]}
            if board_events != trajectory_events:
                raise ValueError("Trajectory and board candidate IDs/timestamps do not match")
            evidence.update(trajectory_data_sha256=digest(data_path), candidate_id_times_match=True)
        for existing in self.jobs():
            if (
                existing.get("imported")
                and existing.get("board_url") == self.file_url(viewer / "index.html")
                and existing["source_sha256"] == asset["source_sha256"]
            ):
                if trajectory_url and existing.get("trajectory_url") not in [None, trajectory_url]:
                    continue
                self.update(
                    existing["id"],
                    trajectory_url=trajectory_url or existing.get("trajectory_url"),
                    import_evidence={**existing.get("import_evidence", {}), **evidence},
                )
                return self.job(existing["id"])
        identifier = uuid.uuid4().hex[:12]
        out = self.data / "jobs" / identifier
        out.mkdir()
        result = {
            "id": identifier,
            "name": name or asset["name"],
            "created_at": time.time(),
            "state": "done",
            "stage": None,
            "message": "Imported existing development output; no inference rerun",
            "imported": True,
            "stages": [],
            "video_id": asset["id"],
            "source_sha256": asset["source_sha256"],
            "result_url": self.file_url(viewer / "index.html"),
            "board_url": self.file_url(viewer / "index.html"),
            "trajectory_url": trajectory_url,
            "import_evidence": evidence,
            "events_path": str(viewer / "states.json"),
            "summary": {
                **states["summary"],
                "observed_board_frames": len(states.get("timeline", {}).get("times", [])),
                "measurement_scope": "Availability, not independent accuracy.",
                "physical_revolutions": None,
            },
            "rotation_status": self.defaults()["rotation_status"],
        }
        write(out / "job.json", result)
        return result

    def events(self, identifier):
        row = self.job(identifier)
        effects_path = self.data / "jobs" / identifier / "result/throws/effects.json"
        if not row.get("events_path") and effects_path.is_file():
            eff_doc = json.loads(effects_path.read_text())
            g2t = eff_doc.get("group_to_team") or {}
            out = []
            for e in eff_doc.get("events", []):
                quiet = e.get("settle_interval_s")
                clip = None
                if quiet and e.get("arrival_time_s") is not None:
                    start = min(e["crossing_time_s"], e["arrival_time_s"]) - 2
                    clip = [max(row.get("start_s") or 0, start), *quiet]
                pts_obj = e.get("points_lying_after") or {}
                by_group = pts_obj.get("conditional_points_by_group")
                team_pts = ({g2t.get(g, g): v for g, v in by_group.items()}
                            if isinstance(by_group, dict) else None)
                out.append({
                    "event_id": e["event_id"],
                    "time_s": e["crossing_time_s"],
                    "review_clip_s": clip,
                    "proposal_time_s": quiet[0] if quiet else None,
                    "post_throw_points": team_pts,
                    "post_throw_point_status": pts_obj.get("status", "unavailable"),
                    "status": e.get("status", "unresolved"),
                    "physical_revolutions": None,
                })
            return out
        path = (
            Path(row["events_path"])
            if row.get("events_path")
            else self.data / "jobs" / identifier / "result/boards/states.json"
        )
        if not path.exists():
            return []
        doc = json.loads(path.read_text())
        scores = {entry['event_id']: entry
                  for entry in doc.get('detected_throw_scoring', {}).get('history', [])}
        return [
            {
                "event_id": e["event_id"],
                "time_s": e["crossing_time_s"],
                "review_clip_s": None,
                "proposal_time_s": e["proposal"].get("time_s"),
                "post_throw_points": scores.get(e['event_id'], {}).get('estimated_points'),
                "post_throw_point_status": scores.get(e['event_id'], {}).get('status', 'unavailable'),
                "status": e["proposal"]["status"],
                "physical_revolutions": e.get("physical_revolutions"),
            }
            for e in doc["events"]
        ]

    def stone_histories(self, identifier):
        from prototype.stone_history import from_job
        job = self.data/'jobs'/self.identifier(identifier)
        if json.loads((job/'job.json').read_text())['state'] != 'done':
            raise ValueError('Stone history requires a completed run')
        with self.history_lock:
            if identifier not in self.history_cache:
                data = from_job(job)
                if len(self.history_cache) >= 8:
                    self.history_cache.pop(next(iter(self.history_cache)))
                self.history_cache[identifier] = data
            return self.history_cache[identifier]

    def reviews(self, identifier):
        path = self.data / "jobs" / self.identifier(identifier) / "reviews.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def review(self, identifier, request):
        if request["event_id"] not in {e["event_id"] for e in self.events(identifier)}:
            raise ValueError("Unknown candidate")
        if request["label"] not in ["throw", "false_detection", "uncertain"]:
            raise ValueError("Choose a review label")
        with self.lock:
            rows = self.reviews(identifier)
            visible = request.get("prediction_visible")
            if visible is not None and not isinstance(visible, bool):
                raise ValueError("prediction_visible must be true, false or absent")
            rows[request["event_id"]] = {
                "label": request["label"],
                "note": str(request.get("note", "")),
                "reviewer": str(request.get("reviewer", "user")),
                # Recorded only when the reviewer states it. The application cannot know
                # whether predictions were on screen, so it must not assert it.
                "prediction_visible": visible,
                "independent_ground_truth": False,
                "reviewed_at": time.time(),
            }
            write(self.data / "jobs" / identifier / "reviews.json", rows)
        return rows

    def score_and_rocks(self, identifier):
        folder = self.data / "jobs" / self.identifier(identifier)
        saved = folder / "result/score-and-rocks.json"
        if saved.exists():
            return json.loads(saved.read_text())
        agg = folder / "result/aggregate-rink.json"
        eff = folder / "result/throws/effects.json"
        state_cfg = folder / "state.json"
        if not (agg.exists() and eff.exists() and state_cfg.exists()):
            return {"ends": [], "throws": [], "rock_pair_summary": [], "summary": {}}
        from prototype.match_score_and_rocks import build as build_score_and_rocks
        rev = folder / "result/throws/revolutions.json"
        score_obs = folder / "observations/score-observations.jsonl"
        return build_score_and_rocks(
            aggregate=agg,
            effects=eff,
            state_config=state_cfg,
            score_observations=score_obs if score_obs.exists() else None,
            revolutions=rev if rev.exists() else None,
        )

    def report(self, identifier):
        job = self.job(identifier)
        reviews = job.pop("reviews")
        tp = sum(r["label"] == "throw" for r in reviews.values())
        fp = sum(r["label"] == "false_detection" for r in reviews.values())
        folder = self.data / "jobs" / identifier
        evidence = {}
        for key, path in {
            "specification": folder / "spec.json",
            "observation_protocol": folder / "observations/protocol.json",
            "source_calibration": folder / "camera-calibration.json",
            "geometry_coverage": folder / "observations/match-observation-summary.json",
        }.items():
            if path.exists():
                evidence[key] = json.loads(path.read_text())
        if job.get("events_path"):
            manifest = Path(job["events_path"]).parent / "manifest.json"
            if manifest.exists():
                evidence["imported_result_manifest"] = json.loads(manifest.read_text())
        states_path = (Path(job["events_path"]) if job.get("events_path")
                       else folder / "result/boards/states.json")
        score_tracking = None
        detected_throw_scoring = None
        if states_path.exists():
            state_payload = json.loads(states_path.read_text())
            score_tracking = state_payload.get("score_tracking")
            detected_throw_scoring = state_payload.get("detected_throw_scoring")
            if score_tracking is not None:
                score_tracking = {key: value for key, value in score_tracking.items()
                                  if key != "timeline"}
        return {
            "job": job,
            "pipeline_evidence": evidence,
            "score_tracking": score_tracking,
            "detected_throw_scoring": detected_throw_scoring,
            "candidate_reviews": reviews,
            "review_summary": {
                "reviewed_throws": tp,
                "reviewed_false_detections": fp,
                "uncertain": sum(r["label"] == "uncertain" for r in reviews.values()),
                "precision_on_reviewed_decidable_candidates": tp / (tp + fp) if tp + fp else None,
                "recall": None,
                "scope": "User reviews with predictions visible; subset precision only. Missed throws have not been exhaustively labelled.",
            },
            "physical_revolutions": None,
            "rotation_status": job["rotation_status"],
        }


class Handler(VideoHandler):
    def __init__(self, *args, app, **kwargs):
        self.app = app
        SimpleHTTPRequestHandler.__init__(self, *args, directory=str(app.root), **kwargs)

    def _origin_allowed(self):
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        parsed_origin = urlsplit(origin)
        if parsed_origin.scheme not in ("http", "https"):
            return False
        if parsed_origin.hostname not in ("127.0.0.1", "localhost"):
            return False
        origin_port = parsed_origin.port or (443 if parsed_origin.scheme == "https" else 80)
        host_header = (self.headers.get("Host") or "").strip()
        if host_header:
            parsed_host = urlsplit("//" + host_header)
            host_port = parsed_host.port or self.server.server_port
            return (
                parsed_origin.hostname == parsed_host.hostname
                and origin_port == host_port
            )
        return origin_port == self.server.server_port

    def translate_path(self, path):
        cache = getattr(self, "_resolved_paths", None)
        if cache is not None and path in cache:
            return cache[path]
        clean = unquote(urlsplit(path).path)
        result = str(self.app.data / "missing")
        if clean.startswith("/media/"):
            try:
                parts = clean.split("/")
                if len(parts) >= 3:
                    result = str(self.app.playback_path(self.app.video(parts[2])))
            except (ValueError, FileNotFoundError):
                result = str(self.app.data / "missing")
        elif clean.startswith(("/files/", "/data-files/")):
            status, candidate = self.app.check_static_access(clean)
            if status == 200 and candidate is not None:
                result = str(candidate)
        if cache is not None:
            cache[path] = result
        return result

    def end_headers(self):
        path = urlsplit(self.path).path
        if path == "/" or path.startswith("/api/") or path in ("/files/prototype/calibration_ui.js","/files/prototype/calibration_template.js"):
            self.send_header("Cache-Control", "no-store")
        elif path.endswith((".html", "/states.js", "/rink-data.js")):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_HEAD(self):
        self._resolved_paths = {}
        path = urlsplit(self.path).path
        if path.startswith(("/files/", "/data-files/")):
            status, _ = self.app.check_static_access(path)
            if status == 403:
                self.send_error(403, "Forbidden")
                return
            if status == 404:
                self.send_error(404, "File not found")
                return
            return SimpleHTTPRequestHandler.do_HEAD(self)
        if path.startswith("/media/"):
            return SimpleHTTPRequestHandler.do_HEAD(self)
        self.send_error(404, "Unknown endpoint")

    def do_GET(self):
        self._resolved_paths = {}
        path = urlsplit(self.path).path
        try:
            if path == "/":
                content = WEB.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            if path == "/api/defaults":
                return self.respond(200, self.app.defaults())
            if path == "/api/videos":
                return self.respond(200, self.app.videos())
            if path == "/api/jobs":
                return self.respond(200, self.app.job_list())
            if path == "/api/calibrations":
                video_id = parse_qs(urlsplit(self.path).query).get('video_id', [''])[0]
                return self.respond(200, self.app.calibrations.list(video_id))
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{12})(?:/(events|report|logs|stone-histories|score-and-rocks))?", path)
            if match:
                identifier, action = match.groups()
                if action == "stone-histories":
                    return self.respond(200, self.app.stone_histories(identifier))
                if action == "score-and-rocks":
                    return self.respond(200, self.app.score_and_rocks(identifier))
                if action == "events":
                    return self.respond(200, self.app.events(identifier))
                if action == "report":
                    return self.respond(200, self.app.report(identifier))
                if action == "logs":
                    logs = {
                        p.stem: p.read_text(errors="replace")[-20000:]
                        for p in (self.app.data / "jobs" / identifier).glob("*.log")
                    }
                    return self.respond(200, logs)
                return self.respond(200, self.app.job(identifier))
            if path.startswith(("/files/", "/data-files/")):
                status, target = self.app.check_static_access(path)
                if status == 403:
                    return self.send_error(403, "Forbidden")
                if status == 404 or target is None:
                    return self.send_error(404, "File not found")
                if target.suffix == ".html" and target.is_file():
                    content = self.app.viewer_html(target)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                    return
                return SimpleHTTPRequestHandler.do_GET(self)
            if path.startswith("/media/"):
                return SimpleHTTPRequestHandler.do_GET(self)
            return self.respond(404, {"error": "Unknown endpoint"})
        except (ValueError, KeyError, FileNotFoundError) as exc:
            return self.respond(400, {"error": str(exc)})

    def do_POST(self):
        if not self._origin_allowed():
            return self.respond(403, {"error": "Cross-origin POST rejected"})
        parsed = urlsplit(self.path)
        path = parsed.path
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if path == "/api/upload":
                if not 0 < size <= self.app.profile["max_upload_bytes"]:
                    raise ValueError("Empty video or upload exceeds configured limit")
                raw_name = parse_qs(parsed.query).get("name", ["video.mp4"])[0]
                name = _sanitize_upload_name(raw_name)
                target = self.app.data / "uploads" / (uuid.uuid4().hex + "-" + name)
                try:
                    remaining = size
                    with target.open("wb") as stream:
                        while remaining:
                            chunk = self.rfile.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise ValueError("Incomplete upload")
                            stream.write(chunk)
                            remaining -= len(chunk)
                    registered = self.app.register_video(target)
                except Exception:
                    target.unlink(missing_ok=True)
                    raise
                return self.respond(201, registered)
            if not 0 < size <= 1024 * 1024:
                raise ValueError("Invalid request size")
            request = json.loads(self.rfile.read(size))
            if path == "/api/videos":
                return self.respond(201, self.app.register_video(request["path"]))
            if path == "/api/calibrations/frames":
                return self.respond(201, self.app.calibrations.frame(request))
            if path == "/api/calibrations/preview":
                return self.respond(200, self.app.calibrations.preview(request))
            if path == "/api/calibrations/template-hog-edit":
                from prototype.rink_template import edit_hog_handle
                return self.respond(200,edit_hog_handle(request['parameters'],request['panel'],
                    request['target_native_px'],request['maximum_house_drift_px'],request.get('house_parameters')))
            if path == "/api/calibrations":
                return self.respond(201, self.app.calibrations.confirm(request))
            if path == "/api/jobs":
                return self.respond(202, self.app.submit(request))
            if path == "/api/import":
                return self.respond(
                    201,
                    self.app.import_result(
                        request["viewer"],
                        request["video"],
                        request.get("trajectory"),
                        request.get("name"),
                    ),
                )
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{12})/(review|cancel|retry|rebuild)", path)
            if match:
                identifier, action = match.groups()
                if action == "retry":
                    return self.respond(202, self.app.retry(identifier))
                if action=='rebuild':
                    return self.respond(202,self.app.rebuild_outputs(identifier))
                return self.respond(
                    200,
                    self.app.review(identifier, request)
                    if action == "review"
                    else self.app.cancel(identifier),
                )
            return self.respond(404, {"error": "Unknown endpoint"})
        except (ValueError, KeyError, FileNotFoundError, TypeError) as exc:
            return self.respond(400, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-job", action="append", default=[], help="Active job managed by a separate worker; preserve it during startup recovery")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--import-result", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--trajectory", type=Path)
    args = parser.parse_args()
    try:
        with own_data_directory(args.data or ROOT/'workbench-data'):
            # Bind before startup recovery: a second server on an occupied port
            # must not mark existing jobs interrupted as a side effect.
            with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
                app = Workbench(data=args.data, profile=args.profile, external_jobs=args.external_job)
                server.RequestHandlerClass=partial(Handler,app=app)
                if args.import_result:
                    if not args.video:parser.error("--import-result requires --video")
                    app.import_result(args.import_result,args.video,args.trajectory)
                print(f"Curling workbench: http://127.0.0.1:{server.server_port}", flush=True)

                def _handle_sigterm(signum, frame):
                    threading.Thread(target=server.shutdown, daemon=True).start()

                previous_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
                finally:
                    signal.signal(signal.SIGTERM, previous_sigterm)
                    app.terminate_active_processes()
                    app.pool.shutdown(wait=False, cancel_futures=True)
    except ValueError as exc:parser.error(str(exc))


if __name__ == "__main__":
    main()
