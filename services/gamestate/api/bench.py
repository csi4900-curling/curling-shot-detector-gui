"""The workbench as the service runs it.

`ServiceWorkbench` is `prototype.workbench.Workbench` with three changes, so the API can list,
upload, calibrate and show results on a machine without the pipeline's heavy packages:

* the calibration store is chosen when it is first needed: the workbench's own
  `CalibrationStore` (OpenCV, NumPy, SciPy) when those import, otherwise `LiteCalibrationStore`
  (ffmpeg frames, no fitting; previews only in fake mode);
* `register_video` falls back to ffprobe when OpenCV is missing;
* in fake mode `execute` runs `api.fake` instead of the five pipeline subprocesses.

Everything else (job preparation and code snapshot, the stage runner, cancellation, startup
recovery of interrupted jobs, playback copies) is the workbench's own code.
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import threading
import time
import uuid

from prototype.detection_cache import digest
from prototype.workbench import Workbench, write

ROOT = Path(__file__).resolve().parents[1]


class Unavailable(Exception):
    """Something the request needs is not installed here (answered as 503)."""


def module_available(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def calibration_packages_missing():
    """Packages the workbench's calibration fitter needs in the service's own Python."""
    return [label for module, label in [("cv2", "OpenCV (cv2)"), ("numpy", "NumPy"), ("scipy", "SciPy")]
            if not module_available(module)]


def probe(path):
    """{fps, duration_s, size_px} from ffprobe; ValueError when it is not a readable video."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60, check=False)
    except FileNotFoundError:
        raise Unavailable("ffprobe is not installed, so uploaded videos cannot be read") from None
    except subprocess.TimeoutExpired:
        raise ValueError("Cannot decode this video") from None
    try:
        info = json.loads(out.stdout or "{}")
    except json.JSONDecodeError:
        info = {}
    streams = info.get("streams") or []
    if out.returncode or not streams:
        raise ValueError("Cannot decode this video")
    s = streams[0]

    def rate(text):
        try:
            a, b = str(text).split("/")
            return float(a) / float(b) if float(b) else 0.0
        except (ValueError, ZeroDivisionError):
            return 0.0

    fps = rate(s.get("avg_frame_rate")) or rate(s.get("r_frame_rate"))
    duration = None
    for value in (s.get("duration"), (info.get("format") or {}).get("duration")):
        try:
            duration = float(value)
            break
        except (TypeError, ValueError):
            continue
    if not duration and s.get("nb_frames") and fps:
        duration = int(s["nb_frames"]) / fps
    if not (fps and fps > 0 and duration and duration > 0 and math.isfinite(duration)):
        raise ValueError("Cannot decode this video")
    return {"fps": fps, "duration_s": duration, "size_px": [int(s.get("width") or 0), int(s.get("height") or 0)]}


class ServiceWorkbench(Workbench):
    def __init__(self, root=ROOT, data=None, profile=None, fake=False, fake_stage_s=0.4):
        # Same as Workbench.__init__, except that the calibration store is created lazily
        # (the workbench's own store imports OpenCV at module level).
        self.root = Path(root).resolve()
        self.data = Path(data or self.root / "workbench-data").resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        for name in ["videos", "jobs", "uploads"]:
            (self.data / name).mkdir(exist_ok=True)
        self.profile_path = Path(profile or self.root / "prototype/config/workbench.json").resolve()
        self.profile = json.loads(self.profile_path.read_text())
        self.fake = bool(fake)
        self.fake_stage_s = float(fake_stage_s)
        self._calibrations = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.RLock()
        self.processes = {}
        self.cancelled = set()
        self.history_lock = threading.Lock()
        self.history_cache = {}
        self.runtime_failures = {}
        self._job_list_cache = {}
        self.external_jobs = set()
        self.playback_lock = threading.Lock()
        for p in (self.data / "jobs").glob("*/job.json"):
            try:
                row = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if row.get("state") in ["running", "queued"]:
                row.update(state="interrupted",
                           message="Application restarted. Existing outputs preserved; create a new run to process again.")
                write(p, row)

    @property
    def calibrations(self):
        with self.lock:
            if self._calibrations is None:
                if not self.fake and not calibration_packages_missing():
                    from prototype.calibration_store import CalibrationStore
                    self._calibrations = CalibrationStore(self)
                else:
                    self._calibrations = LiteCalibrationStore(self)
            return self._calibrations

    @property
    def full_calibration(self):
        """True when the workbench's own calibration fitter and checks are in use."""
        return not isinstance(self.calibrations, LiteCalibrationStore)

    def register_video(self, path):
        if module_available("cv2"):
            return super().register_video(path)
        path = self.path(path)
        if not path.is_file():
            raise ValueError("Video file does not exist")
        info = probe(path)
        result = {"id": uuid.uuid4().hex[:12], "path": str(path), "name": path.name,
                  "source_sha256": digest(path), "probed_with": "ffprobe", **info}
        with self.lock:
            for existing_file in sorted((self.data / "videos").glob("*.json"), key=lambda x: x.stat().st_mtime):
                try:
                    existing = json.loads(existing_file.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                if (Path(existing.get("path", "")).resolve() == path
                        and existing.get("source_sha256") == result["source_sha256"] and existing.get("id")):
                    result["id"] = existing["id"]
                    break
            write(self.data / "videos" / (result["id"] + ".json"), result)
        return result

    def execute(self, identifier):
        if not self.fake:
            return super().execute(identifier)
        from api import fake
        return fake.execute(self, identifier)


class LiteCalibrationStore:
    """The workbench's calibration records without its fitter (no OpenCV/SciPy here).

    Frames come from ffmpeg, in the same records and folders as `CalibrationStore`. Previews
    need the fitter, so they are only made in fake mode, where they say so; records it confirms
    are marked `fake` and are not sealed. Real records found in the store are listed but cannot
    be used for an analysis here (the analysis would fail without the packages anyway).
    """

    def __init__(self, app):
        self.app = app
        self.root = app.data / "calibrations"
        for folder in ["frames", "previews", "confirmed"]:
            (self.root / folder).mkdir(parents=True, exist_ok=True)

    def options(self):
        try:
            from prototype.rink_calibration import SCHEMA, POLICY  # noqa: F401  (needs cv2)
        except ImportError:
            pass
        else:  # pragma: no cover - only with the packages installed
            from prototype.calibration_store import CalibrationStore
            return CalibrationStore.options(self)
        return {"schema_version": "lite", "policy": None, "landmarks": {}, "marking_types": {},
                "learned_rink_model_available": False,
                "origin": "Explicit operator calibration required; the fitter is not installed in this service."}

    def frame(self, request):
        video = self.app.video(request["video_id"])
        requested = float(request["time_s"])
        if not math.isfinite(requested) or not 0 <= requested < video["duration_s"]:
            raise ValueError("Choose a calibration frame inside the source video")
        index = round(requested * video["fps"])
        if index >= round(video["duration_s"] * video["fps"]):
            index = max(0, round(video["duration_s"] * video["fps"]) - 1)
        identifier = uuid.uuid4().hex[:12]
        path = self.root / "frames" / (identifier + ".png")
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{index / video['fps']:.6f}",
                            "-i", video["path"], "-frames:v", "1", str(path)],
                           check=True, capture_output=True, timeout=120)
        except FileNotFoundError:
            raise Unavailable("ffmpeg is not installed, so calibration frames cannot be extracted") from None
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            path.unlink(missing_ok=True)
            raise ValueError("Source frame could not be decoded at the requested timestamp") from None
        if not path.is_file() or not path.stat().st_size:
            path.unlink(missing_ok=True)
            raise ValueError("Source frame could not be decoded at the requested timestamp")
        size = _png_size(path) or video.get("size_px")
        record = {"id": identifier, "source_sha256": video["source_sha256"], "video_id": video["id"],
                  "frame_index": index, "time_s": index / video["fps"], "requested_time_s": requested,
                  "size_px": size, "image_path": str(path.resolve()),
                  "image_url": self.app.file_url(path), "image_sha256": digest(path),
                  "extracted_with": "ffmpeg"}
        write(path.with_suffix(".json"), record)
        return record

    def preview(self, request):
        if not self.app.fake:
            raise Unavailable("Checking a calibration needs " + ", ".join(calibration_packages_missing())
                              + " in the service's Python environment (pip install -r requirements.txt)")
        video = self.app.video(request["video_id"])
        interval = [float(x) for x in request["valid_interval_s"]]
        if (len(interval) != 2 or not all(math.isfinite(x) for x in interval)
                or not 0 <= interval[0] < interval[1] <= video["duration_s"] + 1e-6):
            raise ValueError("Invalid camera-pose interval")
        if set(request.get("panels", {})) != {"left", "right"}:
            raise ValueError("Calibrate both cameras")
        result = {"id": uuid.uuid4().hex[:12], "schema_version": "fake-calibration-v0", "status": "checks_passed",
                  "created_at": time.time(), "source_sha256": video["source_sha256"], "video_id": video["id"],
                  "valid_interval_s": interval, "panels": {}, "absolute_accuracy_verified": False, "fake": True,
                  "prediction_visible_during_annotation": True}
        for panel, spec in request["panels"].items():
            frame_id = self.app.identifier(spec["frame_id"])
            frame = json.loads((self.root / "frames" / (frame_id + ".json")).read_text())
            if frame["source_sha256"] != video["source_sha256"]:
                raise ValueError("Calibration frame belongs to another recording")
            params = spec.get("template_parameters")
            ok = isinstance(params, dict) and params and all(
                isinstance(v, (int, float)) and math.isfinite(v) for v in params.values())
            result["panels"][panel] = {
                "panel": panel, "status": "checks_passed" if ok else "rejected",
                "reasons": [] if ok else ["Align the rink template on this camera"],
                "calibration_method": "fake_template_preview",
                "template_parameters": params if ok else None,
                "check_status": "fake mode: no camera fit or registration check was made",
                "frame": frame}
            if not ok:
                result["status"] = "rejected"
        write(self.root / "previews" / (result["id"] + ".json"), result)
        return result

    def confirm(self, request):
        if request.get("confirmed") is not True:
            raise ValueError("Inspect the projected markings and confirm the calibration")
        reviewer = str(request.get("reviewer", "")).strip()
        if not reviewer or len(reviewer) > 100:
            raise ValueError("Record the calibration operator name")
        kind = request.get("operator_kind", "human")
        if kind not in ["human", "agent"]:
            raise ValueError("Operator kind must be human or agent")
        preview_id = self.app.identifier(request["preview_id"])
        preview = json.loads((self.root / "previews" / (preview_id + ".json")).read_text())
        if not preview.get("fake"):
            raise Unavailable("This preview needs the workbench's calibration fitter to be saved")
        if preview["status"] != "checks_passed":
            raise ValueError("Calibration failed its checks; correct the alignment before saving")
        identifier = uuid.uuid4().hex[:12]
        record = {**preview, "id": identifier, "preview_id": preview_id, "status": "confirmed",
                  "confirmed_at": time.time(), "reviewer": reviewer, "operator_kind": kind,
                  "confirmation_scope": "Fake mode: operator alignment saved without fitting or checks."}
        record["record_sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        write(self.root / "confirmed" / (identifier + ".json"), record)
        return record

    def list(self, video_id):
        source = self.app.video(video_id)["source_sha256"]
        rows = []
        for p in (self.root / "confirmed").glob("*.json"):
            try:
                row = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if row.get("source_sha256") == source:
                row["evidence_integrity"] = "fake" if row.get("fake") else "unverified_without_fitter"
                rows.append(row)
        return sorted(rows, key=lambda r: r.get("confirmed_at", 0), reverse=True)

    def selected(self, identifiers, source_sha256, interval):
        if not identifiers:
            raise ValueError("Calibration required: check and save both camera mappings before analysis")
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Select each calibration only once")
        assets = [json.loads((self.root / "confirmed" / (self.app.identifier(i) + ".json")).read_text())
                  for i in identifiers]
        start, end = map(float, interval)
        spans = []
        for asset in assets:
            if asset.get("source_sha256") != source_sha256 or asset.get("status") != "confirmed":
                raise ValueError("Calibration belongs to another recording or is not confirmed")
            if not asset.get("fake"):
                raise Unavailable("Using a saved calibration needs " + ", ".join(calibration_packages_missing()))
            a, b = map(float, asset["valid_interval_s"])
            if a < end and b > start:
                spans.append((max(a, start), min(b, end)))
        cursor = start
        for a, b in sorted(spans):
            if a > cursor + 1e-8:
                raise ValueError(f"Calibration required at source time {cursor:.3f} s")
            cursor = max(cursor, b)
        if cursor < end - 1e-8:
            raise ValueError(f"Calibration required at source time {cursor:.3f} s")
        return assets

    def snapshot(self, assets, output, source_sha256, interval):
        # As CalibrationStore.snapshot.
        saved = copy.deepcopy(assets)
        folder = Path(output) / "calibration-frames"
        folder.mkdir()
        for asset in saved:
            for name, panel in asset["panels"].items():
                target = folder / (asset["id"] + "-" + name + ".png")
                shutil.copyfile(panel["frame"]["image_path"], target)
                panel["frame"]["image_path"] = str(target.relative_to(output))
                panel["frame"].pop("image_url", None)
        path = Path(output) / "camera-calibration.json"
        write(path, {"schema_version": "source-calibration-bundle-v1", "source_sha256": source_sha256,
                     "source_interval_s": interval, "calibrations": saved,
                     "manual_calibration_explicit": True, "physical_accuracy_verified": False,
                     "fake": all(a.get("fake") for a in saved)})
        return path


def _png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        return [int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")]
    return None
