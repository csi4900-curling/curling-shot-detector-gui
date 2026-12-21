"""Background jobs: proxy -> pipeline input -> calibration bundle -> the five pipeline stages
-> shots and positions for the GUI.

The five stages are the commands the gamestate-explorations workbench ran
(prototype/workbench.py, Workbench.execute), with the same per-run configuration files
(Workbench.prepare): observations, stone_colours, trajectories, boards, report. The modules
they run are in prototype/ unchanged; this file only prepares their inputs and reads their outputs.
"""
import collections
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from api import gui_calibration as gc
from api import results

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data" / "videos"
UPLOADS = VIDEOS / "uploads"
PROXIES = ROOT / "data" / "proxies"
WORK = ROOT / "data" / "work"
CACHE = ROOT / "data" / "app"
CALIB = ROOT / "calib"
SHOTS = ROOT / "shots"
RUNS = ROOT / "runs"
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}

STEPS = [("proxy", "Make the 640x360 proxy"),
         ("source", "Prepare the video for the detector"),
         ("calibration", "Build the camera calibration from the houses"),
         ("observations", "Detect and track stones, register the cameras"),
         ("stone_colours", "Classify stone colours"),
         ("trajectories", "Build throws and trajectories"),
         ("boards", "Read the board after each throw"),
         ("report", "Write the pipeline summary"),
         ("shots", "Collect the shots and stone positions")]
PIPELINE_STEPS = ["observations", "stone_colours", "trajectories", "boards", "report"]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


# ---------------------------------------------------------------- profile

def load_profile():
    path = Path(os.environ.get("CSD_PROFILE") or ROOT / "api" / "profile.json")
    p = json.loads(path.read_text(encoding="utf-8"))
    for key, env in (("detector_backend", "CSD_DETECTOR_BACKEND"), ("detector_export", "CSD_DETECTOR_EXPORT"),
                     ("detector_device", "CSD_DETECTOR_DEVICE"), ("detector_checkpoint", "CSD_DETECTOR_CHECKPOINT")):
        if os.environ.get(env):
            p[key] = os.environ[env]
    p["python"] = p.get("python") or os.environ.get("CSD_PIPELINE_PYTHON") or sys.executable
    p["_path"] = str(path)
    return p


def rpath(value):
    p = Path(value)
    return p if p.is_absolute() else (ROOT / p)


def missing_assets(profile):
    """Files the pipeline needs that are not there (scripts/fetch_models.py puts them in models/)."""
    need = [("stone detector weights", rpath(profile["detector_checkpoint"]))]
    if profile["detector_backend"] == "openvino_gpu":
        need.append(("OpenVINO export of the stone detector", rpath(profile["detector_export"] or "missing")))
    match = json.loads(rpath(profile["match_config"]).read_text(encoding="utf-8"))
    if match.get("camera_foreground_checkpoint"):
        need.append(("person segmentation weights (YOLOv8n-seg)",
                     (rpath(profile["match_config"]).parent / match["camera_foreground_checkpoint"]).resolve()))
    ocr = rpath(profile["ocr_model_dir"])
    out = [f"{what}: {rel(p)}" for what, p in need if not p.exists()]
    if not ocr.is_dir() or not any(ocr.rglob("*.onnx")):
        out.append(f"scoreboard OCR models: {rel(ocr)}")
    return out


# ---------------------------------------------------------------- video registry

def _stem(p: Path) -> str:
    return p.name[: -len(p.suffix)] if p.suffix else p.name


def scan() -> dict:
    """id -> {"source": Path|None, "proxy": Path|None}; the id is the file name without extension."""
    vids = {}
    if VIDEOS.exists():
        for p in sorted(VIDEOS.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."):
                vids.setdefault(_stem(p), {"source": p, "proxy": None})
    if PROXIES.exists():
        for p in sorted(PROXIES.glob("*.mp4")):
            if p.name.endswith(".tmp.mp4") or p.stat().st_size == 0:
                continue
            vids.setdefault(p.stem, {"source": None, "proxy": None})["proxy"] = p
    return vids


_durations = {}


def duration_s(path: Path):
    st = path.stat()
    key = (str(path), st.st_mtime, st.st_size)
    if key not in _durations:
        d = None
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                  str(path)], capture_output=True, text=True, timeout=30)
            d = float(out.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            d = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps > 0 else None
            cap.release()
        _durations[key] = d if d is not None and math.isfinite(d) and d > 0 else None
    return _durations[key]


def video_duration(v):
    for p in (v["proxy"], v["source"]):
        if p is not None:
            d = duration_s(p)
            if d:
                return d
    return None


# ---------------------------------------------------------------- jobs

class Job:
    def __init__(self, vid, full):
        self.vid, self.full = vid, full
        self.state = "queued"
        self.step = None
        self.steps = {s: {"state": "pending", "progress": 0.0} for s, _ in STEPS}
        self.log = collections.deque(maxlen=300)
        self.error = None
        self.result = None
        self.rerun = False
        self.created = time.time()
        self.finished = None
        self.run_dir = None

    def public(self, position=None):
        steps = [{"name": s, "label": lab, **self.steps[s]} for s, lab in STEPS if self.full or s == "proxy"]
        return {"video": self.vid, "state": self.state, "full": self.full, "step": self.step, "rerun": self.rerun,
                "steps": steps, "log": list(self.log)[-40:], "error": self.error, "result": self.result,
                "queue_position": position, "run": rel(self.run_dir) if self.run_dir else None}


class Jobs:
    """One worker, one job at a time: the pipeline uses the whole CPU."""

    def __init__(self):
        self.lock = threading.Lock()
        self.q = queue.Queue()
        self.jobs = {}
        self.order = []
        self.worker = None

    def start(self):
        if self.worker is None:
            self.worker = threading.Thread(target=self._run, name="csd-jobs", daemon=True)
            self.worker.start()

    def state(self, vid):
        with self.lock:
            j = self.jobs.get(vid)
            if j is None:
                return None
            return j.public(self.order.index(vid) + 1 if vid in self.order else None)

    def calib_changed(self, vid):
        with self.lock:
            j = self.jobs.get(vid)
            if j and j.state == "running" and j.full and j.step not in (None, "proxy"):
                j.rerun = True

    def submit(self, vid, full):
        with self.lock:
            j = self.jobs.get(vid)
            if j and j.state == "queued" or (j and j.state == "running" and not j.full):
                if full:
                    j.full = True
                return j.public(self.order.index(vid) + 1 if vid in self.order else None)
            if j and j.state == "running":
                if full:
                    j.rerun = True
                return j.public()
            j = Job(vid, full)
            self.jobs[vid] = j
            self.order.append(vid)
            self.q.put(j)
            return j.public(len(self.order))

    def _run(self):
        while True:
            j = self.q.get()
            with self.lock:
                if j.vid in self.order:
                    self.order.remove(j.vid)
                j.state = "running"
            try:
                make_proxy(j)
                with self.lock:
                    full = j.full
                    if not full:
                        j.state = "done"
                if full:
                    run_detection(j)
                    j.state = "done"
            except Exception as e:  # noqa: BLE001 - shown to the person with the log tail
                j.error = str(e) or type(e).__name__
                j.state = "error"
                if j.step:
                    j.steps[j.step]["state"] = "error"
            finally:
                j.finished = time.time()
                with self.lock:
                    if j.rerun:
                        j2 = Job(j.vid, True)
                        self.jobs[j.vid] = j2
                        self.order.append(j.vid)
                        self.q.put(j2)


JOBS = Jobs()


def _begin(j, step):
    j.step = step
    j.steps[step].update(state="running")


def _done(j, step, note=None):
    j.steps[step].update(state="done", progress=1.0)
    if note:
        j.steps[step]["note"] = note


def _cmd(j, step, args, *, parse=None, env=None, cwd=ROOT, log_path=None, frac=(0.0, 1.0)):
    """Run a command; its output goes to the job log (and log_path), progress from parse(line)."""
    j.log.append("$ " + " ".join(str(a) for a in args))
    a, b = frac
    log = open(log_path, "w", encoding="utf-8", newline="\n") if log_path else None
    try:
        with subprocess.Popen([str(x) for x in args], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", bufsize=1,
                              env={**os.environ, **(env or {})}) as p:
            for line in p.stdout:
                if log:
                    log.write(line)
                line = line.rstrip()
                f = parse(line) if parse else None
                if f is False:
                    continue
                if f is not None:
                    j.steps[step]["progress"] = a + (b - a) * max(0.0, min(1.0, f))
                elif line:
                    j.log.append(line)
    finally:
        if log:
            log.close()
    if p.returncode != 0:
        raise RuntimeError(f"{step} failed (exit {p.returncode})" + (f"; see {rel(log_path)}" if log_path else ""))


# ---------------------------------------------------------------- proxy and pipeline input

def make_proxy(j):
    _begin(j, "proxy")
    v = scan().get(j.vid)
    if v is None:
        raise RuntimeError("the video file is gone")
    if v["proxy"] is not None:
        return _done(j, "proxy", "already there")
    dur = video_duration(v) or 0
    PROXIES.mkdir(parents=True, exist_ok=True)
    dst = PROXIES / f"{j.vid}.mp4"
    tmp = PROXIES / f"{j.vid}.tmp.mp4"

    def parse(line):
        m = re.match(r"out_time_us=(\d+)", line)
        if m:
            return int(m.group(1)) / 1e6 / dur if dur else None
        return False if re.match(r"^[a-z_]+=", line) else None   # ffmpeg -progress keys
    # Same proxy as the GUI's reference backend: 10 fps, 640x360, H.264, keyframe every 2 s.
    _cmd(j, "proxy", ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-progress", "pipe:1",
                      "-nostats", "-i", v["source"], "-vf", "fps=10,scale=640:360", "-an", "-c:v", "libx264",
                      "-preset", "veryfast", "-crf", "28", "-g", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                      tmp], parse=parse)
    os.replace(tmp, dst)
    _done(j, "proxy")


def pipeline_input(j, v, swap):
    """The video the pipeline reads: the original, or a copy with its two halves swapped."""
    _begin(j, "source")
    src = v["source"] or v["proxy"]
    note = None if v["source"] else "no original on the backend: the detector reads the 640x360 proxy"
    if not swap:
        _done(j, "source", note or "the original, as uploaded")
        return src
    work = WORK / j.vid
    work.mkdir(parents=True, exist_ok=True)
    st = src.stat()
    key = hashlib.sha256(f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:12]
    dst = work / f"halves-swapped-{key}.mp4"
    if not dst.exists():
        for old in work.glob("halves-swapped-*.mp4"):
            old.unlink()
        dur = duration_s(src) or 0

        def parse(line):
            m = re.match(r"out_time_us=(\d+)", line)
            if m:
                return int(m.group(1)) / 1e6 / dur if dur else None
            return False if re.match(r"^[a-z_]+=", line) else None   # ffmpeg -progress keys
        tmp = work / "halves-swapped.tmp.mp4"
        # Each half keeps its pixels; only their places change. Near-lossless re-encode (CRF 10),
        # every frame kept with its timestamp so frame numbers and times match the original.
        half = "trunc(iw/4)*2"
        _cmd(j, "source", ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-progress", "pipe:1",
                           "-nostats", "-i", src, "-filter_complex",
                           f"[0:v:0]crop={half}:ih:0:0[l];[0:v:0]crop={half}:ih:iw-{half}:0[r];[r][l]hstack[v]",
                           "-map", "[v]", "-an", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "medium",
                           "-crf", "10", "-pix_fmt", "yuv420p", tmp], parse=parse)
        os.replace(tmp, dst)
        a, b = _frames(src), _frames(dst)
        if a[0] != b[0] or abs(a[1] - b[1]) > 1e-6:
            dst.unlink()
            raise RuntimeError(f"the half-swapped copy has {b[0]} frames at {b[1]} fps, the original {a[0]} at {a[1]}")
    _done(j, "source", "halves swapped: the detector expects the camera behind a house on the left"
                       + (f"; {note}" if note else ""))
    return dst


def _frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()


def clean_frame(video, a, b, n=15):
    """Median of n frames spread over [a, b] at the video's own size: a picture of the static
    scene (people and moving stones removed) for the pipeline's camera registration."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    end = min(b, count / fps)
    edge = min(30.0, (end - a) * 0.05)
    idx = sorted({int(round(t * fps)) for t in np.linspace(a + edge, max(a + edge, end - edge), n)})
    idx = [i for i in idx if 0 <= i < count]
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError("could not read frames for the calibration picture")
    return np.median(np.stack(frames), axis=0).astype(np.uint8), idx


# ---------------------------------------------------------------- one detection run

def run_detection(j):
    profile = load_profile()
    missing = missing_assets(profile)
    if missing:
        raise RuntimeError("the detector's model files are missing (run scripts/fetch_models.py): " + "; ".join(missing))
    calib_path = CALIB / f"{j.vid}.json"
    if not calib_path.exists():
        raise RuntimeError("no calibration saved for this video")
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    v = scan().get(j.vid)
    if v is None:
        raise RuntimeError("the video file is gone")
    sheets = gc.pick_sheets(calib["segments"])
    if not sheets:
        raise RuntimeError("this detector needs, for at least one sheet, a house in each half of the picture "
                           "(left and right camera) in every camera segment; add them in Calibrate")
    first = next(h for h in calib["segments"][0]["houses"] if h["sheet"] == sheets[0])
    swap = gc.needs_swap(first)
    video = pipeline_input(j, v, swap)
    frames, fps = _frames(video)
    if frames <= 0 or fps <= 0:
        raise RuntimeError("cannot read the video's frame count")
    start, end = 0.0, frames / fps     # the whole video: same bounds learned_event_pipeline checks
    source_sha = digest(video)
    run = RUNS / j.vid / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    j.run_dir = run
    write_json(run / "gui-calibration.json", calib)

    # Calibration: one bundle per sheet; the same clean picture per camera segment.
    _begin(j, "calibration")
    pictures = {}

    def frame_for(i, a, b):
        if i not in pictures:
            img, idx = clean_frame(video, a, b)
            pictures[i] = (img, idx, (a + b) / 2)
        return pictures[i]
    plans = []
    for sheet in sheets:
        job_dir = run / f"sheet-{re.sub(r'[^A-Za-z0-9_-]+', '_', sheet)}"
        (job_dir / "calibration-frames").mkdir(parents=True)

        def frames_cb(i, a, b, job_dir=job_dir):
            img, idx, mid = frame_for(i, a, b)
            path = job_dir / "calibration-frames" / f"segment-{i + 1}.png"
            cv2.imwrite(str(path), img)
            return {"image_path": path.relative_to(job_dir).as_posix(), "image_sha256": digest(path),
                    "time_s": mid, "frame_index": None, "size_px": [img.shape[1], img.shape[0]],
                    "kind": f"per-pixel median of {len(idx)} source frames spread over the camera segment",
                    "source_frame_indices": idx}
        try:
            assets, _, fits = gc.build_assets(calib, sheet, source_sha256=source_sha, video_id=j.vid,
                                              interval=[start, end], frames=frames_cb, swap=swap)
        except gc.CalibrationError as e:
            raise RuntimeError(f"sheet {sheet}: {e}") from None
        for asset in assets:
            for panel, rec in asset["panels"].items():
                ok, pose = gc.check_reference_frame(cv2.imread(str(job_dir / rec["frame"]["image_path"])), panel)
                rec["reference_pose_support"] = pose
                if not ok:
                    raise RuntimeError(f"sheet {sheet}, camera segment {asset['gui_segment'] + 1}: the {panel} camera's "
                                       "picture has too little static texture for the detector's camera tracking")
        bundle = {"schema_version": "source-calibration-bundle-v1", "source_sha256": source_sha,
                  "source_interval_s": [start, end], "calibrations": assets,
                  "manual_calibration_explicit": True, "physical_accuracy_verified": False}
        write_json(job_dir / "camera-calibration.json", bundle)
        plans.append((sheet, job_dir, assets, fits))
        j.steps["calibration"]["progress"] = len(plans) / len(sheets)
    _done(j, "calibration", f"sheet{'s' if len(sheets) > 1 else ''} {', '.join(sheets)}"
                            + ("; halves swapped" if swap else ""))

    # The pipeline, once per sheet. Later sheets replay the first sheet's detector output
    # (the workbench's verified detection reuse); tracking and everything after rerun.
    per_sheet = []
    for k, (sheet, job_dir, assets, fits) in enumerate(plans):
        spec = prepare(job_dir, profile, video=video, vid=j.vid, source_sha=source_sha, start=start, end=end,
                       assets=assets, reuse=plans[0][1] / "observations" if k else None)
        execute(j, job_dir, spec, profile, part=(k, len(plans)), sheet=sheet)
        per_sheet.append((sheet, job_dir, fits, assets))

    _begin(j, "shots")
    shots, positions = results.collect(j.vid, calib, per_sheet, duration_s=video_duration(v) or end)
    SHOTS.mkdir(exist_ok=True)
    write_json(SHOTS / f"{j.vid}.json", shots)
    write_json(SHOTS / f"{j.vid}_positions.json", positions)
    write_json(run / "shots.json", shots)
    write_json(run / "positions.json", positions)
    settled = sum(s["status"] == "settled" for s in positions["shots"])
    _done(j, "shots", f"{len(shots['shots'])} shots, {settled} with a settled board")
    j.result = {"shots": len(shots["shots"])}


def prepare(job_dir, profile, *, video, vid, source_sha, start, end, assets, reuse):
    """Per-run configuration files, as Workbench.prepare wrote them."""
    line_path = rpath(profile["line_config"])
    line_config = json.loads(line_path.read_text(encoding="utf-8"))
    match_path = rpath(profile["match_config"])
    match = json.loads(match_path.read_text(encoding="utf-8"))
    line = gc._calibrated_hog_line_normalized(assets) or line_config["lines"][0]["endpoints_normalized"]
    line_config["tracker_config"] = str((line_path.parent / line_config["tracker_config"]).resolve())
    line_config["lines"] = [{**line_config["lines"][0], "endpoints_normalized": line}]
    for key in ["calibration", "reference_annotations", "reference_frames", "ocr_model_dir"]:
        if match.get(key):
            match[key] = str((match_path.parent / match[key]).resolve())
    if match.get("camera_foreground_checkpoint"):
        match["camera_foreground_checkpoint"] = str((match_path.parent / match["camera_foreground_checkpoint"]).resolve())
    match["ocr_model_dir"] = str(rpath(profile["ocr_model_dir"]).resolve())
    teams = match["scoreboard_team_labels"]          # the workbench's defaults; the GUI has no team names
    match.update(geometry_mode="explicit_source_calibration_v1",
                 source_calibration_bundle=str((job_dir / "camera-calibration.json").resolve()))
    colour = json.loads(rpath(profile["colour_config"]).read_text(encoding="utf-8"))
    colour["cache_dir"] = str(rpath(profile["colour_cache"]).resolve())
    dimensions = {k: v for k, v in profile["state_config"].items() if k.endswith("_m")}
    state = {**profile["state_config"], **dimensions, "group_to_team": dict(zip(["red", "yellow"], teams)),
             "team_mapping_provenance": "User-supplied team/handle-colour metadata"}
    for name, value in [("line.json", line_config), ("match.json", match), ("colour.json", colour),
                        ("state.json", state)]:
        write_json(job_dir / name, value)
    detection_cache = None
    if reuse is not None:
        detection_cache = {"path": str(reuse.resolve()),
                           "sha256": {n: digest(reuse / n) for n in
                                      ["observations.jsonl", "protocol.json", "config.json", "events.json"]},
                           "scope": "Detector observations only (another sheet of the same run). Tracker, calibration, "
                                    "associations and downstream stages rerun."}
    spec = {"schema_version": "curling-product-job-v1", "video": str(Path(video).resolve()),
            "source_sha256": source_sha, "video_url": f"/api/video?v={vid}&kind=source", "video_id": vid,
            "output": str(job_dir.resolve()), "start_s": start, "end_s": end,
            "line_config": str(job_dir / "line.json"), "match_config": str(job_dir / "match.json"),
            "state_config": str(job_dir / "state.json"), "colour_config": str(job_dir / "colour.json"),
            "profile": {k: v for k, v in profile.items() if not k.startswith("_")},
            "profile_sha256": digest(profile["_path"]), "code_root": str(ROOT),
            "code_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted((ROOT / "prototype").rglob("*"))
                            if p.is_file() and p.suffix in {".py", ".json", ".yaml"} and "tests" not in p.parts
                            and "__pycache__" not in p.parts},
            "evaluation_scope": "Development run; not independent transfer validation.",
            "calibration_ids": [a["id"] for a in assets],
            "calibration_bundle_sha256": digest(job_dir / "camera-calibration.json"),
            "calibration_origin": "curling-shot-detector-gui houses and hog lines (api/gui_calibration.py)",
            "detection_cache": detection_cache}
    write_json(job_dir / "spec.json", spec)
    return spec


def execute(j, job_dir, spec, p, *, part, sheet):
    """The five stages, with the commands and environment of Workbench.execute."""
    py = p["python"]
    # PYTHONUTF8: the pipeline writes its UTF-8 viewers with the platform default encoding (UTF-8 on
    # Linux, where it was developed; cp1252 on Windows, where it would fail).
    env = {**p.get("runtime_environment", {}), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1",
           "PYTHONIOENCODING": "utf-8"}
    observation = [py, "-m", "prototype.learned_event_pipeline", "--video", spec["video"], "--source-id",
                   job_dir.parent.name + "-" + job_dir.name, "--start", str(spec["start_s"]), "--end", str(spec["end_s"]),
                   "--event-line-config", spec["line_config"], "--match-state-config", spec["match_config"],
                   "--stone-detector-checkpoint", str(rpath(p["detector_checkpoint"]).resolve()),
                   "--stone-detector-backend", p["detector_backend"], "--output-dir", str(job_dir / "observations")]
    if p["detector_backend"] == "openvino_gpu":
        observation += ["--stone-detector-export", str(rpath(p["detector_export"]).resolve())]
    elif p.get("detector_device"):
        observation += ["--stone-detector-device", str(p["detector_device"])]
    if spec.get("detection_cache"):
        cache = spec["detection_cache"]
        for name, expected in cache["sha256"].items():
            if digest(Path(cache["path"]) / name) != expected:
                raise RuntimeError("saved detector scan changed after the run was prepared")
        observation += ["--detection-cache", cache["path"]]
    spec_path = str(job_dir / "spec.json")
    stages = [("observations", [], observation),
              ("stone_colours", [p["colour_dependencies"]] if p.get("colour_dependencies") else [],
               [py, "-m", "prototype.track_colours", "--public-run", str(job_dir / "observations"), "--video",
                spec["video"], "--output", str(job_dir / "track-colours.json"), "--config", spec["colour_config"]]),
              ("trajectories", [], [py, "-m", "prototype.product_pipeline", "--stage", "assemble", "--spec", spec_path]),
              ("boards", [], [py, "-m", "prototype.product_pipeline", "--stage", "boards", "--spec", spec_path]),
              ("report", [], [py, "-m", "prototype.product_pipeline", "--stage", "finish", "--spec", spec_path])]
    k, n = part
    frac = (k / n, (k + 1) / n)
    record = []
    for name, extra, command in stages:
        _begin(j, name)
        if n > 1:
            j.steps[name]["note"] = f"sheet {sheet} ({k + 1} of {n})"
        stage = {"stage": name, "command": command, "started_at": time.time(), "state": "running"}
        record.append(stage)
        write_json(job_dir / "stages.json", record)
        stage_env = {**env, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "prototype"), *extra])}
        if name == "stone_colours":
            stage_env["HF_HUB_OFFLINE"] = "1"
        parse = _observation_progress(spec, j, name) if name == "observations" else None
        try:
            _cmd(j, name, command, parse=parse, env=stage_env, cwd=ROOT, log_path=job_dir / f"{name}.log", frac=frac)
        except RuntimeError:
            stage.update(state="failed", wall_s=time.time() - stage["started_at"])
            write_json(job_dir / "stages.json", record)
            raise
        stage.update(state="done", exit_code=0, wall_s=time.time() - stage["started_at"])
        write_json(job_dir / "stages.json", record)
        j.steps[name]["progress"] = frac[1]
        if k + 1 == n:
            j.steps[name]["state"] = "done"
        else:
            j.steps[name]["state"] = "pending"


def clock(seconds):
    s = int(round(max(0.0, seconds)))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def eta(seconds):
    """Rough time left, for a person: '40 min', '3 h 20 min'."""
    m = max(1, int(round(seconds / 60)))
    return f"{m} min" if m < 60 else f"{m // 60} h" + (f" {m % 60} min" if m % 60 else "")


def _observation_progress(spec, j=None, step=None):
    """Progress of the observations stage from the JSON lines it prints, and (with j) a note on the
    step: how much of the video the detector has read, and roughly how long the current phase has
    left at the speed so far. The detector is slow on a CPU, so the bar alone can look stuck."""
    span = max(1e-9, spec["end_s"] - spec["start_s"])
    prefix = (j.steps[step].get("note") + " · ") if j is not None and j.steps[step].get("note") else ""
    phase = {"name": None, "t0": 0.0, "f0": 0.0}

    def note(name, f, text):
        """f: fraction of this phase done. ETA once a minute has passed and some work is done."""
        if j is None:
            return
        now = time.monotonic()
        if phase["name"] != name:
            phase.update(name=name, t0=now, f0=f)
        spent, done = now - phase["t0"], f - phase["f0"]
        left = f" · about {eta(spent * (1 - f) / done)} left" if spent >= 60 and done > 0 else ""
        j.steps[step]["note"] = prefix + text + left

    def parse(line):
        if not line.startswith("{"):
            return None
        try:
            d = json.loads(line)
        except ValueError:
            return None
        if d.get("phase") == "detection" and d.get("source_time_s") is not None:
            f = max(0.0, min(1.0, (d["source_time_s"] - spec["start_s"]) / span))
            note("detection", f, f"detecting stones: {clock(d['source_time_s'] - spec['start_s'])} of {clock(span)}")
            return 0.6 * f
        if d.get("phase") == "geometry" and d.get("total_samples"):
            f = d["samples"] / d["total_samples"]
            note("geometry", f, f"registering the cameras: {d['samples']:,} of {d['total_samples']:,} frames")
            return 0.6 + 0.4 * f
        return None
    return parse


# ---------------------------------------------------------------- re-convert a finished run

def reconvert(vid, run=None):
    """Write shots/<vid>.json and _positions.json again from a finished run, without rerunning
    the pipeline (after a change to api/results.py). The run's own saved GUI calibration and
    calibration bundles give the same house fits as when it ran."""
    runs = sorted(p for p in (RUNS / vid).iterdir() if p.is_dir()) if (RUNS / vid).is_dir() else []
    run = Path(run) if run else (runs[-1] if runs else None)
    if run is None:
        raise SystemExit(f"no runs for {vid}")
    calib = json.loads((run / "gui-calibration.json").read_text(encoding="utf-8"))
    per_sheet = []
    for job_dir in sorted(run.glob("sheet-*")):
        if not (job_dir / "result" / "aggregate-rink.json").exists():
            raise SystemExit(f"{job_dir} did not finish")
        assets = json.loads((job_dir / "camera-calibration.json").read_text(encoding="utf-8"))["calibrations"]
        fits = []
        for asset in assets:
            seg = calib["segments"][asset["gui_segment"]]
            by_id = {h["id"]: h for h in seg.get("houses", [])}
            fits.append({panel: gc.fit_house(by_id[rec["gui_calibration"]["house_id"]], seg.get("gates"),
                                             asset["halves_swapped"])
                         for panel, rec in asset["panels"].items()})
        per_sheet.append((assets[0]["panels"]["left"]["gui_calibration"]["sheet"], job_dir, fits, assets))
    v = scan().get(vid) or {"source": None, "proxy": None}
    spec = json.loads((per_sheet[0][1] / "spec.json").read_text(encoding="utf-8"))
    shots, positions = results.collect(vid, calib, per_sheet, duration_s=video_duration(v) or spec["end_s"])
    SHOTS.mkdir(exist_ok=True)
    write_json(SHOTS / f"{vid}.json", shots)
    write_json(SHOTS / f"{vid}_positions.json", positions)
    print(f"{vid}: {len(shots['shots'])} shots from {rel(run)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="python -m api.runner reconvert VIDEO [--run DIR]")
    ap.add_argument("command", choices=["reconvert"])
    ap.add_argument("video")
    ap.add_argument("--run")
    a = ap.parse_args()
    reconvert(a.video, a.run)
