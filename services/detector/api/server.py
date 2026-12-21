#!/usr/bin/env python3
"""Backend HTTP API for curling-shot-detector-gui, running the left/right pipeline in prototype/.

  python api/server.py [--port 8001] [--bind 0.0.0.0]        (Docker: docker compose up -d)

The GUI (a separate repository) reaches this API through its gateway, which forwards /api/
here; the GUI's API.md is the contract. Endpoints (JSON unless noted; POST needs X-CSD: 1):

  GET  /api/videos                     every video in data/videos and data/proxies
  POST /api/upload?name=<file name>    raw file body -> data/videos/uploads/<id>.<ext>, starts its proxy
  GET  /api/video?v=&kind=proxy|source the video file (Range requests; HEAD too)
  GET  /api/frame?v=&mode=&t=          JPEG 1280x720: frame (at t) | median (people-free) | trail (motion t..t+10 s)
  GET  /api/calib?v=                   calib/<id>.json (null if none) + what the editor needs
  POST /api/calib?v=                   gates and houses (first camera segment) or all segments -> calib/<id>.json
  POST /api/process?v=                 queue: proxy -> pipeline input -> calibration -> 5 pipeline stages -> shots
  GET  /api/job?v=                     state, per-step progress, log tail
  GET  /api/shots[?v=]                 detected throws of one video, or of every video that has some
  GET  /api/positions?v=               stones on the board after each throw (metres from the tee)
  POST /api/delete?v=                  move the video and everything made from it to data/trash/<id>-<time>/
"""
import argparse
import ipaddress
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from api import gui_calibration as gc  # noqa: E402
from api.runner import (CACHE, CALIB, JOBS, PROXIES, ROOT as DATA_ROOT, RUNS, SHOTS, UPLOADS,  # noqa: E402
                        VIDEO_EXTS, WORK, rel, scan, video_duration, write_json)

PROXY_W, PROXY_H = gc.PROXY_W, gc.PROXY_H
FRAME_W, FRAME_H = 1280, 720
DEFAULTS = {"back_px": 8, "fwd_px": 25, "squash": 0.55}     # the GUI's reference backend's values
GATE_DEFAULTS = dict(DEFAULTS)
HOUSE_DEFAULTS = {"squash": 0.55}
STONE_D_M, SHEET_W_M = 0.29, 4.75
TRAIL_S = 10.0
LABEL_RE = re.compile(r"^[A-Za-z0-9_-](?:[A-Za-z0-9 _-]{0,14}[A-Za-z0-9_-])?$")
GATE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,24}$")
MAX_SEGMENTS = 50


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


def safe_id(vid):
    return bool(vid) and Path(vid).name == vid and not vid.startswith(".")


def lookup(vid):
    v = scan().get(vid or "")
    if v is None:
        raise ApiError(404, f"unknown video {vid!r}")
    return v


# ---------------------------------------------------------------- video list

def shots_info(vid):
    f = SHOTS / f"{vid}.json"
    if not safe_id(vid) or not f.exists():
        return {"shots": None, "stale": False}
    try:
        n = len(json.loads(f.read_text(encoding="utf-8"))["shots"])
    except (ValueError, KeyError):
        return {"shots": None, "stale": False}
    c = CALIB / f"{vid}.json"
    return {"shots": n, "stale": c.exists() and c.stat().st_mtime > f.stat().st_mtime + 1}


def calib_gates(vid):
    c = CALIB / f"{vid}.json"
    if not c.exists():
        return None
    try:
        return sum(len(s.get("gates", [])) for s in json.loads(c.read_text(encoding="utf-8")).get("segments", []))
    except (ValueError, AttributeError):
        return 0


def video_list():
    out = []
    for vid, v in scan().items():
        src = v["source"]
        out.append({"id": vid, "source": rel(src) if src else None, "source_name": src.name if src else None,
                    "size": src.stat().st_size if src else None, "proxy": v["proxy"] is not None,
                    "gates": calib_gates(vid), "duration_s": video_duration(v), **shots_info(vid),
                    "job": JOBS.state(vid)})
    return out


# ---------------------------------------------------------------- frames for the editor

def _open(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ApiError(500, f"cannot open {Path(path).name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    return cap, fps, (n / fps if n > 0 else None)


def _small(img):
    if img.shape[1] > FRAME_W or img.shape[0] > FRAME_H:
        img = cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    return img


def _read_at(cap, fps, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, img = cap.read()
    return _small(img) if ok else None


def _jpeg(img):
    if img.shape[1] != FRAME_W or img.shape[0] != FRAME_H:
        img = cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


RENDER = threading.BoundedSemaphore(2)


def frame_image(v, mode, t):
    with RENDER:
        src = v["source"] or v["proxy"]
        if mode == "median":
            st = src.stat()
            cached = CACHE / "median" / f"{src.stem}-{st.st_mtime:.0f}-{st.st_size}.jpg"
            if cached.exists():
                return cached.read_bytes()
            cap, fps, dur = _open(src)
            dur = dur or video_duration(v) or 60.0
            edge = min(60.0, dur * 0.05)
            imgs = [f for f in (_read_at(cap, fps, x) for x in np.linspace(edge, max(edge, dur - edge), 15))
                    if f is not None]
            cap.release()
            if not imgs:
                raise ApiError(400, "no frames could be read from this video")
            data = _jpeg(np.median(np.stack(imgs), axis=0).astype(np.uint8))
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(data)
            return data
        if mode == "trail":
            path = v["proxy"] or src
            cap, fps, dur = _open(path)
            t = max(0.0, min(t, (dur or t + TRAIL_S) - TRAIL_S))
            frames = [f for f in (_read_at(cap, fps, x) for x in np.linspace(t, t + TRAIL_S, 50)) if f is not None]
            cap.release()
            if len(frames) < 3:
                raise ApiError(400, "no frames at that time")
            stack = np.stack(frames).astype(np.int16)
            base = np.median(stack, axis=0)
            tr = np.clip(np.abs(stack - base).max(axis=0) * 4, 0, 255).astype(np.uint8)
            moved = cv2.morphologyEx((tr.max(axis=2) >= 110).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            tr[moved == 0] = 0
            mid = cv2.resize(frames[len(frames) // 2], (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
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


_FITS = {}
_FITS_LOCK = threading.Lock()


def fit_house(house, gates):
    """gc.fit_house, remembered: a save validates every house and then draws its rings."""
    key = json.dumps([house, gates], sort_keys=True)
    with _FITS_LOCK:
        if key in _FITS:
            return _FITS[key]
    fit = gc.fit_house(house, gates)
    with _FITS_LOCK:
        if len(_FITS) > 200:
            _FITS.clear()
        _FITS[key] = fit
    return fit


def gate_band(g):
    """The gate's band polygon as the editor draws it, and its stone diameter in proxy px."""
    p1, p2, tw = (np.array(p, float) for p in (*g["hog"], g["toward"]))
    u = tw - (p1 + p2) / 2
    u /= np.linalg.norm(u)
    back, fwd = float(g.get("back_px", GATE_DEFAULTS["back_px"])), float(g.get("fwd_px", GATE_DEFAULTS["fwd_px"]))
    poly = np.array([p1 - back * u, p2 - back * u, p2 + fwd * u, p1 + fwd * u])
    stone = float(g["stone_px"]) if g.get("stone_px") is not None else np.linalg.norm(p2 - p1) * STONE_D_M / SHEET_W_M
    return poly, stone


def clean_gates(raw):
    if not isinstance(raw, list) or not raw:
        raise ApiError(400, "add at least one sheet")
    out, errors, ids = [], [], set()
    for i, g in enumerate(raw):
        if not isinstance(g, dict):
            raise ApiError(400, f"gate {i + 1}: not an object")
        sheet = str(g.get("sheet", "")).strip()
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
            out.append(gate)
        except ValueError as e:
            errors.append(f"sheet {sheet or i + 1}: {e}")
    if errors:
        raise ApiError(400, "; ".join(errors))
    return out


def clean_houses(raw, gates):
    """Validate the editor's houses (tee + 4 points on the 12-ft ring). Each must fit the
    pipeline's camera model (api/gui_calibration.py) to within 3 px."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ApiError(400, "houses must be a list")
    out, errors, ids = [], [], set()
    for i, h in enumerate(raw):
        if not isinstance(h, dict):
            raise ApiError(400, f"house {i + 1}: not an object")
        sheet = str(h.get("sheet", "")).strip()
        name = f"house {i + 1}" + (f" (sheet {sheet})" if sheet else "")
        try:
            if not LABEL_RE.match(sheet):
                raise ValueError("sheet name must be 1-16 letters, digits, spaces, - or _")
            end = str(h.get("end") or "")
            if end not in ("A", "B"):
                raise ValueError("end must be A or B")
            tee = _point(h.get("tee"), "tee")
            panel = str(h.get("panel") or ("L" if tee[0] < PROXY_W / 2 else "R"))
            if panel not in ("L", "R"):
                raise ValueError("panel must be L or R")
            pts = h.get("pts")
            if not isinstance(pts, list) or len(pts) != 4:
                raise ValueError("needs the 12-ft ring's back, front, left and right points")
            pts = [_point(q, w) for q, w in zip(pts, ("back point", "front point", "left point", "right point"))]
            hid = str(h.get("id") or f"{panel}-{sheet.replace(' ', '_')}-{end}").strip()
            if not GATE_ID_RE.match(hid):
                raise ValueError(f"house id {hid!r} must be 1-24 letters, digits, '.', '-' or '_'")
            if hid in ids:
                raise ValueError(f"two houses share the id {hid!r}")
            ids.add(hid)
            house = {"id": hid, "sheet": sheet, "end": end, "panel": panel, "tee": tee, "pts": pts,
                     "squash": _range({"squash": h.get("squash", HOUSE_DEFAULTS["squash"])}, "squash",
                                      0.1, 1.5, 2, "stone height/width")}
            if h.get("sheet_w_m") not in (None, ""):
                house["sheet_w_m"] = _range(h, "sheet_w_m", 2, 6, 2, "sheet width (m)")
            gc.check_fit(fit_house(house, gates))
            out.append(house)
        except gc.CalibrationError as e:
            errors.append(str(e))
        except ValueError as e:
            errors.append(f"{name}: {e}")
        except (np.linalg.LinAlgError, ZeroDivisionError, cv2.error):
            errors.append(f"{name}: degenerate geometry")
    if errors:
        raise ApiError(400, "; ".join(errors))
    return out


def clean_segments(raw, dur):
    if not isinstance(raw, list) or not raw:
        raise ApiError(400, "segments must be a non-empty list")
    if len(raw) > MAX_SEGMENTS:
        raise ApiError(400, f"at most {MAX_SEGMENTS} camera segments")
    out = []
    for i, sg in enumerate(raw):
        if not isinstance(sg, dict):
            raise ApiError(400, f"segment {i + 1}: not an object")
        try:
            a, b = float(sg.get("start_s")), float(sg.get("end_s"))
        except (TypeError, ValueError):
            raise ApiError(400, f"segment {i + 1}: start_s and end_s must be numbers")
        if not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b):
            raise ApiError(400, f"segment {i + 1}: needs 0 <= start_s < end_s")
        if out and abs(a - out[-1]["end_s"]) > 1e-6:
            raise ApiError(400, f"segment {i + 1}: must start where segment {i} ends ({out[-1]['end_s']} s)")
        try:
            gates = clean_gates(sg.get("gates"))
            houses = clean_houses(sg.get("houses"), gates)
        except ApiError as e:
            raise ApiError(400, f"segment {i + 1}: {e.message}")
        seg = {"start_s": _num(a, 2), "end_s": _num(b, 2), "note": str(sg.get("note") or ""), "gates": gates}
        if houses:
            seg["houses"] = houses
        out.append(seg)
    if out[0]["start_s"] != 0:
        raise ApiError(400, "the first segment must start at 0 s")
    if dur is not None and out[-1]["end_s"] < dur:
        out[-1]["end_s"] = _num(dur + 1, 1)
    return out


def save_calib(vid, v, body):
    path = CALIB / f"{vid}.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    notes = body.get("notes")
    old_segs = (old or {}).get("segments") or []
    dur = video_duration(v)
    if body.get("segments") is not None:
        segs = clean_segments(body["segments"], dur)
    else:
        gates = clean_gates(body.get("gates"))
        houses = clean_houses(body["houses"], gates) if "houses" in body else None
        if old_segs:
            segs = [dict(x) for x in old_segs]
            segs[0]["gates"] = gates
            if houses:
                segs[0]["houses"] = houses
            elif houses is not None:
                segs[0].pop("houses", None)
            elif segs[0].get("houses"):   # kept houses must still fit with the new hog lines
                clean_houses(segs[0]["houses"], gates)
            last = segs[-1]
            if dur is not None and float(last.get("end_s", 0)) < dur:
                last["end_s"] = _num(dur + 1, 1)
        else:
            segs = [{"start_s": 0, "end_s": _num(dur + 1, 1) if dur is not None else 86400,
                     "note": "one camera position for the whole video (set in the calibration app)", "gates": gates}]
            if houses:
                segs[0]["houses"] = houses
    if old:
        d = dict(old)
        d["video"] = vid
        if notes is not None:
            d["notes"] = str(notes)
    else:
        d = {"video": vid, "proxy_size": [PROXY_W, PROXY_H], "notes": str(notes or "")}
    d["segments"] = segs
    text = json.dumps(d, indent=1)
    changed = not path.exists() or path.read_text(encoding="utf-8") != text
    if changed:
        CALIB.mkdir(exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    preview = []
    for g in segs[0]["gates"]:
        poly, stone = gate_band(g)
        preview.append({"id": g["id"], "poly": poly.round(2).tolist(), "stone_d": round(stone, 2)})
    hp = []
    for si, sg in enumerate(segs):
        for h in sg.get("houses", []):
            fit = fit_house(h, sg.get("gates"))
            hp.append({"segment": si, "id": h["id"], "err_px": round(fit.house_err_px, 2),
                       "hog_err_px": None if fit.hog_err_px is None else round(fit.hog_err_px, 2),
                       "pipeline_panel": fit.panel, "rings": fit.rings()})
    sheets = gc.pick_sheets(segs)
    return {"ok": True, "changed": changed, "path": rel(path), "calib": d, "gates": preview, "houses": hp,
            "detector_sheets": sheets,
            "detector_note": None if sheets else
            "Saved. To run detection, this detector needs a house in each half of the picture for a sheet."}


def calib_payload(vid, v):
    v = v or {"source": None, "proxy": None}
    path = CALIB / f"{vid}.json"
    others = sorted(p.stem for p in CALIB.glob("*.json") if p.stem != vid) if CALIB.exists() else []
    return {"id": vid, "calib": json.loads(path.read_text(encoding="utf-8")) if path.exists() else None,
            "duration_s": video_duration(v) if (v["source"] or v["proxy"]) else None,
            "has_source": v["source"] is not None, "has_proxy": v["proxy"] is not None,
            "proxy_size": [PROXY_W, PROXY_H], "frame_size": [FRAME_W, FRAME_H], "defaults": DEFAULTS,
            "gate_defaults": GATE_DEFAULTS, "house_defaults": HOUSE_DEFAULTS, "rings_m": list(gc.RING_M),
            "stone_per_sheet_width": STONE_D_M / SHEET_W_M, "others": others, **shots_info(vid),
            "job": JOBS.state(vid)}


# ---------------------------------------------------------------- results

def shot_list(vid):
    f = SHOTS / f"{vid}.json"
    if not safe_id(vid) or not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return None


def positions(vid):
    f = SHOTS / f"{vid}_positions.json"
    if not safe_id(vid) or not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return None


def all_shots():
    out = []
    if SHOTS.exists():
        for f in sorted(SHOTS.glob("*.json")):
            if f.name.endswith("_positions.json"):
                continue
            s = shot_list(f.stem)
            if s is not None:
                out.append(s)
    return out


# ---------------------------------------------------------------- uploads

UPLOAD_LOCK = threading.Lock()


def upload_id(name):
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem).strip("_-")[:60] or "video"
    taken = set(scan())
    if CALIB.exists():
        taken |= {p.stem for p in CALIB.glob("*.json")}
    if SHOTS.exists():
        taken |= {p.stem for p in SHOTS.glob("*.json")}
    if UPLOADS.exists():
        taken |= {Path(p.name[1:-5]).stem for p in UPLOADS.glob(".*.part")}
    taken = {x.lower() for x in taken}
    vid, k = stem, 2
    while vid.lower() in taken:
        vid, k = f"{stem}_{k}", k + 1
    return vid


def receive_upload(handler, name):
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
        part.touch()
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
    JOBS.submit(vid, full=False)
    return {"id": vid, "source": rel(dst)}


# ---------------------------------------------------------------- deleting a video

def delete_video(vid):
    """Moves the video's files and everything made from it (proxy, calibration, shots, stone positions,
    runs, work files, cached frames) to data/trash/<id>-<time>/, keeping their paths. Nothing is erased:
    putting the files back restores the video; deleting the folder frees the space."""
    if not safe_id(vid):
        raise ApiError(400, "invalid video id")
    v = lookup(vid)
    with JOBS.lock:
        j = JOBS.jobs.get(vid)
        if j is not None and j.state in ("queued", "running"):
            raise ApiError(409, f"{vid} is being processed: wait for the job to finish, then delete it")
        JOBS.jobs.pop(vid, None)
    items = [v["source"], v["proxy"], CALIB / f"{vid}.json", SHOTS / f"{vid}.json",
             SHOTS / f"{vid}_positions.json", RUNS / vid, WORK / vid]
    if (CACHE / "median").is_dir():
        items += [p for p in (CACHE / "median").iterdir() if re.fullmatch(re.escape(vid) + r"-\d+-\d+\.jpg", p.name)]
    trash = DATA_ROOT / "data" / "trash" / f"{vid}-{time.strftime('%Y%m%d-%H%M%S')}"
    moved = []
    for p in items:
        if p is None or not p.exists():
            continue
        dst = trash / p.relative_to(DATA_ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dst))
        moved.append(rel(p))
    return {"id": vid, "trash": rel(trash), "moved": moved}


# ---------------------------------------------------------------- HTTP

def _allowed_host(host):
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


VIDEO_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
               ".avi": "video/x-msvideo", ".webm": "video/webm"}


class ApiHandler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if self.command not in ("GET", "HEAD") or str(code)[:1] not in ("2", "3"):
            super().log_request(code, size)

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_file(self, path, method):
        """The video for the player's <video>: whole file, or the byte range asked for (206)."""
        size = path.stat().st_size
        rng = self.headers.get("Range")
        start, end, status = 0, size - 1, 200
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if not m or not any(m.groups()):
                start = None
            else:
                a, b = m.groups()
                if a:
                    start, end = int(a), (min(int(b), size - 1) if b else size - 1)
                else:
                    start, end = max(0, size - int(b)), size - 1
            if start is None or start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", VIDEO_TYPES.get(path.suffix.lower(), "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if method != "GET":
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 18, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _body(self):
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

    def _api(self, method):
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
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
                s = shot_list(q["v"])
                if s is None:
                    raise ApiError(404, f"no shots for {q['v']!r} yet")
                return self._json(s)
            if route == ("GET", "/api/positions"):
                p = positions(q.get("v", ""))
                if p is None:
                    raise ApiError(404, f"no stone positions for {q.get('v', '')!r} yet")
                return self._json(p)
            vid = q.get("v", "")
            if route == ("GET", "/api/calib"):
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
                return self._send_file(v[kind], method)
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
            if route == ("POST", "/api/delete"):
                return self._json(delete_video(vid))
            if route == ("POST", "/api/calib"):
                r = save_calib(vid, v, self._body())
                if r["changed"]:
                    JOBS.calib_changed(vid)
                return self._json(r)
            if route == ("POST", "/api/process"):
                if not (CALIB / f"{vid}.json").exists():
                    raise ApiError(409, "save a calibration first")
                calib = json.loads((CALIB / f"{vid}.json").read_text(encoding="utf-8"))
                if not gc.pick_sheets(calib.get("segments") or []):
                    raise ApiError(409, "this detector needs, for at least one sheet, a house in each half of the "
                                        "picture (left and right camera) in every camera segment: add them, save, "
                                        "and run again")
                if v["source"] is None and v["proxy"] is None:
                    raise ApiError(404, "no video file")
                return self._json(JOBS.submit(vid, full=True))
            raise ApiError(404, "no such API route")
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as e:  # noqa: BLE001 - always answer, with a JSON error
            status, message = (e.status, e.message) if isinstance(e, ApiError) else (500, f"server error: {e}")
            if status == 500:
                traceback.print_exc()
            if method == "POST":
                self.close_connection = True
            return self._json({"error": message}, status)

    def _not_api(self):
        self._json({"error": "this is the backend API (/api/...); the pages are served by the frontend"}, 404)

    def do_GET(self):
        if not _allowed_host(self.headers.get("Host", "")):
            return self._json({"error": "unexpected Host header; add the host name to CSD_ALLOWED_HOSTS"}, 403)
        if urlsplit(self.path).path.startswith("/api/"):
            return self._api("GET")
        self._not_api()

    def do_HEAD(self):
        if not _allowed_host(self.headers.get("Host", "")):
            return self._json({"error": "unexpected Host header; add the host name to CSD_ALLOWED_HOSTS"}, 403)
        if urlsplit(self.path).path == "/api/video":
            return self._api("HEAD")
        self._not_api()

    def do_POST(self):
        if not _allowed_host(self.headers.get("Host", "")):
            self.close_connection = True
            return self._json({"error": "unexpected Host header; add the host name to CSD_ALLOWED_HOSTS"}, 403)
        if urlsplit(self.path).path.startswith("/api/"):
            return self._api("POST")
        self.close_connection = True
        self._not_api()


def make_server(bind, port):
    JOBS.start()
    return ThreadingHTTPServer((bind, port), ApiHandler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("CSD_PORT", 8001)))
    ap.add_argument("--bind", default=os.environ.get("CSD_BIND", "127.0.0.1"))
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        print("warning: ffmpeg not found; proxies cannot be made", flush=True)
    srv = make_server(a.bind, a.port)
    print(f"curling cv detector API on port {a.port}: http://localhost:{a.port}/api/videos", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
