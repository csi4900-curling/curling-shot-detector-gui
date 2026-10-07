#!/usr/bin/env python3
"""Detect stone deliveries in proxy videos.

  python scripts/detect.py [VIDEO ...] [--jobs N]   # default: every calib/*.json
  python scripts/detect.py proxy_01 --reuse          # reuse cached features

Writes
  shots/<video>.csv         shot_idx,time_s,confidence
  shots/<video>_detail.csv  every accepted event with direction, crossing time, fit stats
  shots/runtime.json        per-video timings
Caches per-frame gate features in data/signals/<video>.npz (gitignored).
"""
import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from csd.calib import load_calib  # noqa: E402
from csd.events import detect, to_rows  # noqa: E402
from csd.features import extract  # noqa: E402


def run(video: str, reuse: bool) -> dict:
    cal = load_calib(ROOT / "calib" / f"{video}.json")
    proxy = ROOT / "data" / "proxies" / f"{video}.mp4"
    cache = ROOT / "data" / "signals" / f"{video}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    if reuse and cache.exists():
        z = np.load(cache, allow_pickle=False)
        feats = {k.replace("__", ":"): z[k] for k in z.files if k not in ("t0", "elapsed")}
        t0, extract_s = float(z["t0"]), float(z["elapsed"])
    else:
        r = extract(str(proxy), cal, progress=True)
        feats, t0, extract_s = r["feats"], r["t0"], r["elapsed_s"]
        np.savez_compressed(cache, t0=t0, elapsed=extract_s,
                            **{k.replace(":", "__"): v for k, v in feats.items()})
    sheets = {}
    for si, seg in enumerate(cal.segments):
        for g in seg.gates:
            sheets[f"{si}:{g.id}"] = (g.sheet, g.stone_d)
    t1 = time.time()
    events, cands = detect(feats, t0, sheets)
    detect_s = time.time() - t1

    out = ROOT / "shots"
    out.mkdir(exist_ok=True)
    with open(out / f"{video}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shot_idx", "time_s", "confidence"])
        for i, e in enumerate(events):
            w.writerow([i, f"{e.time_s:.1f}", f"{e.confidence:.2f}"])
    rows = to_rows(events)
    with open(out / f"{video}_detail.csv", "w", newline="") as f:
        cols = ["shot_idx"] + list(rows[0].keys()) if rows else ["shot_idx"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"shot_idx": i, **r})
    crow = to_rows(sorted(cands, key=lambda e: e.t_cross))
    with open(cache.with_name(f"{video}_cands.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["shot_idx"] + (list(crow[0].keys()) if crow else []))
        w.writeheader()
        for i, r in enumerate(crow):
            w.writerow({"shot_idx": i, **r})
    n_frames = next(iter(feats.values())).shape[0]
    info = {"video": video, "frames": int(n_frames), "duration_s": round(n_frames / 10.0, 1),
            "extract_s": round(extract_s, 1), "detect_s": round(detect_s, 2),
            "wall_s": round(time.time() - t_start, 1), "candidates": len(cands), "shots": len(events),
            "out": sum(e.direction == "out" for e in events), "in": sum(e.direction == "in" for e in events)}
    print(json.dumps(info), flush=True)
    return info


def _run(args):
    return run(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--reuse", action="store_true", help="reuse cached features in data/signals")
    ap.add_argument("--jobs", type=int, default=1, help="videos processed in parallel")
    a = ap.parse_args()
    vids = a.videos or sorted(p.stem for p in (ROOT / "calib").glob("*.json"))
    if a.jobs > 1:
        with Pool(a.jobs) as pool:
            infos = pool.map(_run, [(v, a.reuse) for v in vids])
    else:
        infos = [run(v, a.reuse) for v in vids]
    rt_path = ROOT / "shots" / "runtime.json"
    rt = json.loads(rt_path.read_text()) if rt_path.exists() else {}
    for info in infos:
        v = info["video"]
        if a.reuse and v in rt:   # keep the measured extraction time from the full run
            rt[v].update({k: info[k] for k in ("detect_s", "candidates", "shots", "out", "in")})
        else:
            rt[v] = {**info, "parallel_jobs": a.jobs}
    rt_path.write_text(json.dumps(rt, indent=1))


if __name__ == "__main__":
    main()
