#!/usr/bin/env python3
"""Backend HTTP API: videos, uploads, frames for calibration, calibrations, detection jobs, shots.

  python api/server.py [--port 8001] [--bind 0.0.0.0]        (Docker: docker compose up -d api)

The GUI lives in the frontend (a separate folder / repository). It reaches this API through
its gateway, which forwards /api/ here; ../frontend/API.md is the contract both sides follow.

Endpoints (JSON unless noted; POST needs the header X-CSD: 1)
  GET  /api/videos                     every video found in data/videos, data/proxies
  POST /api/upload?name=<file name>    raw file body -> data/videos/uploads/<id>.<ext>, starts its proxy
  GET  /api/video?v=&kind=proxy|source the video file itself (Range requests; HEAD too)
  GET  /api/frame?v=&mode=&t=          JPEG, 1280x720 = 2x the proxy frame the gates live in;
                                       mode frame (at t) | median (people-free) | trail (motion t..t+10 s)
  GET  /api/calib?v=                   calib/<id>.json (null if none) + what the editor needs
  POST /api/calib?v=                   {"gates": [...], "notes": "..."} -> calib/<id>.json
  POST /api/process?v=                 queue: proxy (if missing) -> detect -> per-end summary
  GET  /api/job?v=                     state, per-step progress, log tail
  GET  /api/shots[?v=]                 detected deliveries of one video, or of every video that has some

The engine steps are the existing scripts, run unchanged as subprocesses:
scripts/make_proxies.sh, scripts/detect.py, scripts/analyze.py.
"""
import argparse
import collections
import csv
import ipaddress
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from csd.calib import SHEET_W_M, STONE_D_M, Gate  # noqa: E402
from serve import Handler  # noqa: E402
from tools.grid import median_frame  # noqa: E402
from tools.trail import read_window, trail  # noqa: E402

VIDEOS = ROOT / "data" / "videos"
UPLOADS = VIDEOS / "uploads"
PROXIES = ROOT / "data" / "proxies"
CALIB = ROOT / "calib"
SHOTS = ROOT / "shots"
CACHE = ROOT / "data" / "app"
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}   # same list as make_proxies.sh
PROXY_W, PROXY_H = 640, 360
FRAME_W, FRAME_H = 1280, 720
DEFAULTS = {"back_px": 8, "fwd_px": 25, "squash": 0.55}   # new sheets: what the five hand calibrations use
GATE_DEFAULTS = {k: Gate.__dataclass_fields__[k].default for k in DEFAULTS}   # keys a calib file leaves out
TRAIL_S = 10.0
LABEL_RE = re.compile(r"^[A-Za-z0-9_-](?:[A-Za-z0-9 _-]{0,14}[A-Za-z0-9_-])?$")   # spaces inside only
GATE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,24}$")


# ---------------------------------------------------------------- video registry

def rel(p: Path) -> str:
    """Path relative to the backend folder, as shown in the video list."""
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _stem(p: Path) -> str:
    return p.name[: -len(p.suffix)] if p.suffix else p.name


def scan() -> dict:
    """id -> {"source": Path|None, "proxy": Path|None}.  The id is the file name without
    extension, which is also how make_proxies.sh, detect.py and calib/ name things."""
    vids = {}
    if VIDEOS.exists():
        for p in sorted(VIDEOS.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."):
                vids.setdefault(_stem(p), {"source": p, "proxy": None})   # first one wins, like make_proxies.sh
    if PROXIES.exists():
        for p in sorted(PROXIES.glob("*.mp4")):
            if p.name.endswith(".tmp.mp4") or p.stat().st_size == 0:
                continue
            vids.setdefault(p.stem, {"source": None, "proxy": None})["proxy"] = p
    return vids


def lookup(vid: str):
    v = scan().get(vid or "")
    if v is None:
        raise ApiError(404, f"unknown video {vid!r}")
    return v


_durations = {}


def duration_s(path: Path) -> float:
    st = path.stat()
    key = (str(path), st.st_mtime, st.st_size)
    if key not in _durations:
        d = None
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                  "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=30)
            d = float(out.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            d = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps > 0 else None
            cap.release()
        _durations[key] = d if d is not None and math.isfinite(d) and d > 0 else None   # e.g. streamed WebM
    return _durations[key]


def video_duration(v: dict) -> float | None:
    for p in (v["proxy"], v["source"]):
        if p is not None:
            d = duration_s(p)
            if d:
                return d
    return None


def shots_info(vid: str) -> dict:
    f = SHOTS / f"{vid}.csv"
    if not f.exists():
        return {"shots": None, "stale": False}
    n = max(0, sum(1 for _ in open(f)) - 1)
    c = CALIB / f"{vid}.json"
    stale = c.exists() and c.stat().st_mtime > f.stat().st_mtime + 1
    return {"shots": n, "stale": stale}


def calib_gates(vid: str):
    c = CALIB / f"{vid}.json"
    if not c.exists():
        return None
    try:
        d = json.loads(c.read_text())
        return sum(len(s.get("gates", [])) for s in d.get("segments", []))
    except (ValueError, AttributeError):
        return 0


def video_list() -> list:
    out = []
    for vid, v in scan().items():
        src = v["source"]
        out.append({
            "id": vid,
            "source": rel(src) if src else None,
            "source_name": src.name if src else None,
            "size": src.stat().st_size if src else None,
            "proxy": v["proxy"] is not None,
            "gates": calib_gates(vid),
            "duration_s": video_duration(v),
            **shots_info(vid),
            "job": JOBS.state(vid),
        })
    return out


# ---------------------------------------------------------------- frames for the editor

def _open(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ApiError(500, f"cannot open {path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    return cap, fps, (n / fps if n > 0 else None)


class _Small:
    """A VideoCapture whose frames come out at most 1280x720 (the size shown in the editor),
    so the median and trail of a 4K original do not need gigabytes of memory."""

    def __init__(self, cap):
        self.cap = cap

    def get(self, prop):
        return self.cap.get(prop)

    def set(self, prop, value):
        return self.cap.set(prop, value)

    def read(self):
        ok, f = self.cap.read()
        if ok and (f.shape[1] > FRAME_W or f.shape[0] > FRAME_H):
            f = cv2.resize(f, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
        return ok, f


RENDER = threading.BoundedSemaphore(2)    # frame renders are CPU-heavy; the job runner needs CPU too


def frame_image(v: dict, mode: str, t: float) -> bytes:
    with RENDER:
        return _frame_image(v, mode, t)


def _frame_image(v: dict, mode: str, t: float) -> bytes:
    # the original looks sharper; the proxy is faster to read and has the same geometry
    src = v["source"] or v["proxy"]
    if mode == "median":
        key = f"{src.stat().st_mtime:.0f}-{src.stat().st_size}"
        cached = CACHE / "median" / f"{_stem(src)}-{key}.jpg"
        if cached.exists():
            return cached.read_bytes()
        cap, fps, dur = _open(src)
        dur = dur or video_duration(v) or 60.0
        edge = min(60.0, dur * 0.05)
        img = median_frame(_Small(cap), edge, max(edge, dur - edge), n=15, fps=fps)
        cap.release()
        data = _jpeg(img)
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
        return data
    if mode == "trail":
        path = v["proxy"] or src
        cap, fps, dur = _open(path)
        t = max(0.0, min(t, (dur or t + TRAIL_S) - TRAIL_S))
        step = max(1, round(fps * TRAIL_S / 50))
        frames = read_window(_Small(cap), t, t + TRAIL_S, step=step, fps=fps)
        cap.release()
        if len(frames) < 3:
            raise ApiError(400, "no frames at that time")
        mid = cv2.resize(frames[len(frames) // 2], (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
        tr = trail(frames, gain=4)
        moved = cv2.morphologyEx((tr.max(axis=2) >= 110).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        tr[moved == 0] = 0               # drop compression noise and line jitter, keep what really moved
        tr = cv2.resize(tr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_NEAREST)
        return _jpeg(cv2.add((mid * 0.5).astype(np.uint8), tr))
    cap, fps, dur = _open(src)
    if dur:
        t = max(0.0, min(t, dur - 1.0 / fps))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ApiError(400, "no frame at that time")
    return _jpeg(img)


def _jpeg(img) -> bytes:
    if img.shape[1] != FRAME_W or img.shape[0] != FRAME_H:
        img = cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


# ---------------------------------------------------------------- calibration files

def _num(x, nd):
    x = round(float(x), nd)
    return int(x) if x == int(x) else x


def _point(p, what):
    try:
        x, y = float(p[0]), float(p[1])
    except (TypeError, ValueError, IndexError, KeyError):
        raise ValueError(f"{what}: needs two numbers")
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{what}: not a number")
    if not (-40 <= x <= PROXY_W + 40 and -40 <= y <= PROXY_H + 40):
        raise ValueError(f"{what}: outside the frame")
    return [_num(x, 1), _num(y, 1)]


def _range(g, key, lo, hi, nd, label):
    v = g.get(key, GATE_DEFAULTS.get(key))
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: not a number")
    if not (math.isfinite(v) and lo <= v <= hi):
        raise ValueError(f"{label} must be between {lo} and {hi}")
    return _num(v, nd)


def clean_gates(raw) -> list:
    """Validate the editor's gates and return them in the calib file layout."""
    if not isinstance(raw, list) or not raw:
        raise ApiError(400, "add at least one sheet")
    out, errors, ids = [], [], set()
    for i, g in enumerate(raw):
        if not isinstance(g, dict):
            raise ApiError(400, f"gate {i + 1}: not an object")
        sheet = str(g.get("sheet", "")).strip()
        name = f"sheet {sheet or i + 1}"
        try:
            if not LABEL_RE.match(sheet):
                raise ValueError("name must be 1-16 letters, digits, spaces, - or _")
            gid = str(g.get("id") or sheet.replace(" ", "_")).strip()
            if not GATE_ID_RE.match(gid):
                raise ValueError(f"gate id {gid!r} must be 1-24 letters, digits, '.', '-' or '_'")
            if gid in ids:
                raise ValueError(f"two sheets share the id {gid!r}; give them different labels")
            ids.add(gid)
            hog = [_point(p, "hog line end") for p in (g.get("hog") or [None, None])[:2]]
            if len(hog) != 2:
                raise ValueError("hog line needs two end points")
            toward = _point(g.get("toward"), "direction")
            p1, p2, tw = (np.array(p, float) for p in (*hog, toward))
            d, u = p2 - p1, tw - (p1 + p2) / 2
            if np.linalg.norm(d) < 8:
                raise ValueError("hog line is shorter than 8 px; click both sheet edges")
            if np.linalg.norm(u) < 3:
                raise ValueError("direction arrow is too short")
            if abs(d[0] * u[1] - d[1] * u[0]) / (np.linalg.norm(d) * np.linalg.norm(u)) < 0.25:
                raise ValueError("direction arrow runs almost along the hog line; point it down the sheet")
            end = str(g.get("end") or "A")
            if end not in ("A", "B"):
                raise ValueError("end must be A or B")
            gate = {"id": gid, "sheet": sheet, "end": end, "hog": hog, "toward": toward,
                    "back_px": _range(g, "back_px", 0, 100, 1, "band before the line (px)"),
                    "fwd_px": _range(g, "fwd_px", 1, 200, 1, "band after the line (px)"),
                    "squash": _range(g, "squash", 0.1, 1.5, 2, "stone height/width")}
            if g.get("stone_px") not in (None, ""):
                gate["stone_px"] = _range(g, "stone_px", 2, 80, 1, "stone diameter (px)")
            built = Gate(**gate)   # the detector's own geometry: fails on degenerate input
            if not built.mask.any():
                raise ValueError("the gate band is outside the frame")
            out.append(gate)
        except ValueError as e:
            errors.append(f"{name}: {e}")
        except (np.linalg.LinAlgError, ZeroDivisionError):
            errors.append(f"{name}: degenerate geometry")
    if errors:
        raise ApiError(400, "; ".join(errors))
    return out


def save_calib(vid: str, v: dict, body: dict) -> dict:
    gates = clean_gates(body.get("gates"))
    path = CALIB / f"{vid}.json"
    old = json.loads(path.read_text()) if path.exists() else None
    notes = body.get("notes")
    old_segs = (old or {}).get("segments") or []
    dur = video_duration(v)
    if old_segs:   # the editor shows the first camera segment: replace its gates, keep the rest
        segs = [dict(x) for x in old_segs]
        segs[0]["gates"] = gates
        last = segs[-1]
        if dur is not None and float(last.get("end_s", 0)) < dur:   # e.g. copied from a shorter video
            last["end_s"] = _num(dur + 1, 1)
    else:   # length unknown (streamed WebM before its proxy exists): frames past the end are never read
        segs = [{"start_s": 0, "end_s": _num(dur + 1, 1) if dur is not None else 86400,
                 "note": "one camera position for the whole video (set in the calibration app)", "gates": gates}]
    if old:   # same key order as before, extra keys kept
        d = dict(old)
        d["video"] = vid
        if notes is not None:
            d["notes"] = str(notes)
    else:
        d = {"video": vid, "proxy_size": [PROXY_W, PROXY_H], "notes": str(notes or "")}
    d["segments"] = segs
    text = json.dumps(d, indent=1)
    changed = not path.exists() or path.read_text() != text
    if changed:
        CALIB.mkdir(exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(text)
        os.replace(tmp, path)
    preview = []
    for g in gates:
        gg = Gate(**g)
        preview.append({"id": g["id"], "poly": gg.poly.round(2).tolist(), "stone_d": round(gg.stone_d, 2)})
    return {"ok": True, "changed": changed, "path": rel(path), "calib": d,
            "gates": preview}


def calib_payload(vid: str, v: dict | None) -> dict:
    """What the calibration editor needs.  v is None for a calibration whose video files are not
    here (the editor reads those only to copy their gates)."""
    v = v or {"source": None, "proxy": None}
    path = CALIB / f"{vid}.json"
    others = sorted(p.stem for p in CALIB.glob("*.json") if p.stem != vid)
    return {"id": vid, "calib": json.loads(path.read_text()) if path.exists() else None,
            "duration_s": video_duration(v), "has_source": v["source"] is not None,
            "has_proxy": v["proxy"] is not None, "proxy_size": [PROXY_W, PROXY_H],
            "frame_size": [FRAME_W, FRAME_H], "defaults": DEFAULTS, "gate_defaults": GATE_DEFAULTS,
            "stone_per_sheet_width": STONE_D_M / SHEET_W_M, "others": others,
            **shots_info(vid), "job": JOBS.state(vid)}


# ---------------------------------------------------------------- detected shots

SHOT_FIELDS = {"shot_idx": int, "time_s": float, "confidence": float, "sheet": str, "direction": str,
               "t_cross": float}


def shot_list(vid: str) -> dict | None:
    """shots/<id>_detail.csv as JSON, with the video length the detector saw (for timelines)."""
    det = SHOTS / f"{vid}_detail.csv"
    if not safe_id(vid) or not det.exists():
        return None
    with open(det, newline="") as f:
        rows = [{k: conv(r[k]) for k, conv in SHOT_FIELDS.items() if r.get(k) not in (None, "")}
                for r in csv.DictReader(f)]
    dur = None
    rt = SHOTS / "runtime.json"
    if rt.exists():
        try:
            dur = json.loads(rt.read_text()).get(vid, {}).get("duration_s")
        except ValueError:
            dur = None
    if dur is None and vid in (vids := scan()):
        dur = video_duration(vids[vid])
    return {"id": vid, "duration_s": dur, "shots": rows}


def all_shots() -> list:
    out = []
    for det in sorted(SHOTS.glob("*_detail.csv")):
        s = shot_list(det.name[: -len("_detail.csv")])
        if s is not None:
            out.append(s)
    return out


# ---------------------------------------------------------------- background jobs

STEPS = [("proxy", "Make the 640x360 proxy"), ("detect", "Detect deliveries"), ("summary", "Summarize the ends")]


class Job:
    def __init__(self, vid: str, full: bool):
        self.vid, self.full = vid, full
        self.state = "queued"       # queued | running | done | error
        self.step = None
        self.steps = {s: {"state": "pending", "progress": 0.0} for s, _ in STEPS}
        self.log = collections.deque(maxlen=200)
        self.error = None
        self.result = None
        self.rerun = False          # calibration saved again while this job was running
        self.created = time.time()
        self.finished = None

    def public(self, position=None) -> dict:
        steps = [{"name": s, "label": lab, **self.steps[s]} for s, lab in STEPS
                 if self.full or s == "proxy"]
        return {"video": self.vid, "state": self.state, "full": self.full, "step": self.step, "rerun": self.rerun,
                "steps": steps, "log": list(self.log)[-40:], "error": self.error, "result": self.result,
                "queue_position": position}


class Jobs:
    """One worker, one job at a time: the steps share runtime.json, ends.csv and the CPU."""

    def __init__(self):
        self.lock = threading.Lock()
        self.q = queue.Queue()
        self.jobs = {}              # video -> latest Job
        self.order = []             # queued videos
        self.worker = None

    def start(self):
        if self.worker is None:
            self.worker = threading.Thread(target=self._run, name="csd-jobs", daemon=True)
            self.worker.start()

    def state(self, vid: str):
        with self.lock:
            j = self.jobs.get(vid)
            if j is None:
                return None
            pos = self.order.index(vid) + 1 if vid in self.order else None
            return j.public(pos)

    def calib_changed(self, vid: str):
        """A running detection read the old calibration: run again when it is done."""
        with self.lock:
            j = self.jobs.get(vid)
            if j and j.state == "running" and j.full and j.step in ("detect", "summary"):
                j.rerun = True

    def submit(self, vid: str, full: bool) -> dict:
        with self.lock:
            j = self.jobs.get(vid)
            if j and j.state == "queued" or (j and j.state == "running" and not j.full):
                if full:
                    j.full = True       # a waiting or proxy-only job turns into the full run
                return j.public(self.order.index(vid) + 1 if vid in self.order else None)
            if j and j.state == "running":   # detection may already have read the old calibration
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
                self._proxy(j)
                with self.lock:   # submit() may turn this into a full run until here
                    full = j.full
                    if not full:
                        j.state = "done"
                if full:
                    self._detect(j)
                    self._summary(j)
                    j.result = {"shots": shots_info(j.vid)["shots"]}
                    j.state = "done"
            except Exception as e:   # noqa: BLE001 - shown to the user with the log tail
                j.error = str(e)
                j.state = "error"
                if j.step:
                    j.steps[j.step]["state"] = "error"
            finally:
                j.finished = time.time()
                with self.lock:
                    if j.rerun:   # the calibration changed during the run: run it again
                        j2 = Job(j.vid, True)
                        self.jobs[j.vid] = j2
                        self.order.append(j.vid)
                        self.q.put(j2)

    def _cmd(self, j: Job, step: str, args: list, parse=None, env=None):
        j.step = step
        j.steps[step]["state"] = "running"
        j.log.append("$ " + " ".join(str(a) for a in args))
        with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              bufsize=1, env={**os.environ, **(env or {})}) as p:
            for line in p.stdout:
                line = line.rstrip()
                frac = parse(line) if parse else None
                if frac is False:     # progress noise
                    continue
                if frac is not None:
                    j.steps[step]["progress"] = max(0.0, min(1.0, frac))
                elif line:
                    j.log.append(line)
        if p.returncode != 0:
            raise RuntimeError(f"{step} failed (exit {p.returncode})")

    def _done(self, j: Job, step: str, note=None):
        j.steps[step].update(state="done", progress=1.0)
        if note:
            j.steps[step]["note"] = note

    def _proxy(self, j: Job):
        v = scan().get(j.vid)
        if v is None:
            raise RuntimeError("the video file is gone")
        if v["proxy"] is not None:
            self._done(j, "proxy", "already there")
            return
        dur = video_duration(v) or 0

        def parse(line):
            m = re.match(r"out_time_us=(\d+)", line)
            if m:
                return int(m.group(1)) / 1e6 / dur if dur else None
            return False if "=" in line and " " not in line else None   # other progress keys

        self._cmd(j, "proxy", ["bash", "scripts/make_proxies.sh", v["source"], PROXIES], parse,
                  env={"PROXY_PROGRESS": "1"})
        self._done(j, "proxy")

    def _detect(self, j: Job):
        if not (CALIB / f"{j.vid}.json").exists():
            raise RuntimeError("no calibration saved for this video")

        def parse(line):
            m = re.search(r": (\d+)/(\d+) frames", line)
            return int(m.group(1)) / int(m.group(2)) if m else None

        self._cmd(j, "detect", [sys.executable, "scripts/detect.py", j.vid], parse)
        self._done(j, "detect", f"{shots_info(j.vid)['shots']} deliveries")

    def _summary(self, j: Job):
        try:   # shots/ends.csv and the timeline figures: useful, but the shot list does not need them
            self._cmd(j, "summary", [sys.executable, "scripts/analyze.py"])
            self._done(j, "summary")
        except RuntimeError:
            self._done(j, "summary", "per-end summary (scripts/analyze.py) failed; see the log")


JOBS = Jobs()


# ---------------------------------------------------------------- uploads

def upload_id(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem).strip("_-")[:60] or "video"
    taken = set(scan()) | {p.stem for p in CALIB.glob("*.json")} | {p.stem for p in SHOTS.glob("*.csv")}
    if UPLOADS.exists():   # uploads still arriving: ".<id><ext>.part"
        taken |= {_stem(Path(p.name[1:-5])) for p in UPLOADS.glob(".*.part")}
    taken = {x.lower() for x in taken}      # macOS / Windows file systems ignore case
    vid, k = stem, 2
    while vid.lower() in taken:
        vid, k = f"{stem}_{k}", k + 1
    return vid


def receive_upload(handler, name: str) -> dict:
    ext = Path(name).suffix.lower()
    if ext not in VIDEO_EXTS:
        raise ApiError(415, f"not a video file type this tool reads ({', '.join(sorted(VIDEO_EXTS))})")
    try:
        left = int(handler.headers.get("Content-Length", ""))
    except ValueError:
        raise ApiError(411, "Content-Length required")
    if left <= 0:
        raise ApiError(400, "empty file")
    with UPLOAD_LOCK:
        vid = upload_id(name)
        UPLOADS.mkdir(parents=True, exist_ok=True)
        dst = UPLOADS / f"{vid}{ext}"
        part = UPLOADS / f".{vid}{ext}.part"
        part.touch()     # reserves the id while the body arrives
    try:
        with open(part, "wb") as f:
            while left > 0:
                buf = handler.rfile.read(min(left, 1 << 20))
                if not buf:
                    raise ApiError(400, "upload interrupted")
                f.write(buf)
                left -= len(buf)
        cap = cv2.VideoCapture(str(part))
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if not ok:
            raise ApiError(415, "the file could not be read as a video")
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)
    JOBS.submit(vid, full=False)    # start the proxy while the user calibrates
    return {"id": vid, "source": rel(dst)}


UPLOAD_LOCK = threading.Lock()


# ---------------------------------------------------------------- HTTP

class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _allowed_host(host: str) -> bool:
    """Refuse API calls through other host names (DNS rebinding); IP literals and localhost are fine."""
    if not host:
        return False
    h = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    h = h.strip("[]").lower()
    if h == "localhost":
        return True
    extra = {x.strip().lower() for x in os.environ.get("CSD_ALLOWED_HOSTS", "").split(",") if x.strip()}
    if h in extra:
        return True
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        return False


def safe_id(vid: str) -> bool:
    """A video id that names a file inside one folder (ids come from file names)."""
    return bool(vid) and Path(vid).name == vid and not vid.startswith(".")


class ApiHandler(Handler):
    """/api/ only; every other path is 404 (the pages belong to the frontend).
    serve.Handler supplies HTTP Range for /api/video, which the player needs to seek."""
    _file = None    # the file /api/video sends

    def log_request(self, code="-", size="-"):
        if self.command not in ("GET", "HEAD") or str(code)[:1] not in ("2", "3"):
            super().log_request(code, size)

    def translate_path(self, path):
        return str(self._file) if self._file else ""

    def _host_ok(self) -> bool:
        """Every request must be addressed to this machine by a known name (DNS rebinding).
        Through the frontend's gateway this is the name the browser used."""
        if _allowed_host(self.headers.get("Host", "")):
            return True
        self._json({"error": "unexpected Host header; add the host name to CSD_ALLOWED_HOSTS"}, 403)
        return False

    def _json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _api(self, method: str):
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            # other web sites may not drive the API, not even with <img> GETs (Fetch Metadata)
            if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
                raise ApiError(403, "cross-site request refused")
            if method == "POST" and self.headers.get("X-CSD") != "1":
                raise ApiError(403, "missing X-CSD header")
            route = (method, url.path)
            if route == ("GET", "/api/videos"):
                return self._json({"videos": video_list()})
            if route == ("POST", "/api/upload"):
                return self._json(receive_upload(self, q.get("name", "")))
            if route == ("GET", "/api/job"):
                return self._json(JOBS.state(q.get("v", "")) or {"state": "none"})
            if route == ("GET", "/api/shots"):
                if "v" not in q:
                    return self._json({"videos": all_shots()})
                s = shot_list(q["v"]) if safe_id(q["v"]) else None
                if s is None:
                    raise ApiError(404, f"no shots for {q['v']!r} yet")
                return self._json(s)
            vid = q.get("v", "")
            if route == ("GET", "/api/calib"):   # also for calibrations without their video (copy from)
                v = scan().get(vid)
                if v is None and not (safe_id(vid) and (CALIB / f"{vid}.json").exists()):
                    raise ApiError(404, f"unknown video {vid!r}")
                return self._json(calib_payload(vid, v))
            v = lookup(vid)
            if route in (("GET", "/api/video"), ("HEAD", "/api/video")):
                kind = q.get("kind", "proxy")
                if kind not in ("proxy", "source"):
                    raise ApiError(400, "kind must be proxy or source")
                if v[kind] is None:
                    raise ApiError(404, f"{vid} has no {kind} file")
                self._file = v[kind]
                f = self.send_head()
                if f:
                    try:
                        if method == "GET":
                            self.copyfile(f, self.wfile)
                    finally:
                        f.close()
                return None
            if route == ("GET", "/api/frame"):
                try:
                    t = float(q.get("t", 0))
                except ValueError:
                    t = 0.0
                mode = q.get("mode", "frame")
                if mode not in ("frame", "median", "trail"):
                    raise ApiError(400, "mode must be frame, median or trail")
                data = frame_image(v, mode, t if math.isfinite(t) else 0.0)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store" if mode != "median" else "max-age=600")
                self.end_headers()
                return self.wfile.write(data)
            if route == ("POST", "/api/calib"):
                r = save_calib(vid, v, self._body())
                if r["changed"]:
                    JOBS.calib_changed(vid)
                return self._json(r)
            if route == ("POST", "/api/process"):
                if not (CALIB / f"{vid}.json").exists():
                    raise ApiError(409, "save a calibration first")
                if v["source"] is None and v["proxy"] is None:
                    raise ApiError(404, "no video file")
                return self._json(JOBS.submit(vid, full=True))
            raise ApiError(404, "no such API route")
        except (BrokenPipeError, ConnectionResetError):
            raise   # the browser dropped a video range it no longer needs: serve.Handler.handle ends quietly
        except Exception as e:   # noqa: BLE001 - always answer, with a JSON error
            status, message = (e.status, e.message) if isinstance(e, ApiError) else (500, f"server error: {e}")
            if status == 500:
                traceback.print_exc()
            if method == "POST":
                self.close_connection = True   # the request body may not have been read
            return self._json({"error": message}, status)

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if not 0 < n <= 1 << 20:
            raise ApiError(400, "expected a JSON body")
        try:
            body = json.loads(self.rfile.read(n))
        except ValueError:
            raise ApiError(400, "invalid JSON")
        if not isinstance(body, dict):
            raise ApiError(400, "expected a JSON object")
        return body

    def _not_api(self):
        self._json({"error": "this is the backend API (/api/...); the pages are served by the frontend"}, 404)

    def do_GET(self):
        if not self._host_ok():
            return
        if urlsplit(self.path).path.startswith("/api/"):
            return self._api("GET")
        self._not_api()

    def do_HEAD(self):
        if not self._host_ok():
            return
        if urlsplit(self.path).path == "/api/video":
            return self._api("HEAD")
        self._not_api()

    def do_POST(self):
        if not self._host_ok():
            self.close_connection = True
            return
        if urlsplit(self.path).path.startswith("/api/"):
            return self._api("POST")
        self.close_connection = True
        self._not_api()


def make_server(bind: str, port: int) -> ThreadingHTTPServer:
    JOBS.start()
    return ThreadingHTTPServer((bind, port), ApiHandler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("CSD_PORT", 8001)))
    ap.add_argument("--bind", default=os.environ.get("CSD_BIND", "127.0.0.1"),
                    help="address to listen on (default 127.0.0.1; the Docker image sets CSD_BIND=0.0.0.0 and "
                         "docker-compose.yml publishes the port on CSD_HOST, 127.0.0.1 by default)")
    a = ap.parse_args()
    srv = make_server(a.bind, a.port)
    print(f"shot detector API on port {a.port}: http://localhost:{a.port}/api/videos", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
