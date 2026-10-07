#!/usr/bin/env python3
"""Build review.html: every detection with thumbnails at -2 s, 0 s, +3 s and
correct / wrong buttons, plus random non-detection moments for spotting misses.
Verdicts are kept in the browser (localStorage) and exported as CSV.

  python scripts/make_review.py [--random-per-video 20] [--seed 7]

Thumbnails go to review/thumbs/<video>/ (WebP, full frame, 448x252).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OFFSETS = (-2.0, 0.0, 3.0)
TW, TH = 448, 252
FPS = 10.0


def grab(cap, t):
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    k = int(np.clip(round(t * FPS), 0, n - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    return f if ok else None


def save_thumbs(cap, t, stem, outdir):
    paths = []
    for j, dt in enumerate(OFFSETS):
        f = grab(cap, t + dt)
        p = outdir / f"{stem}_{j}.webp"
        if f is not None:
            th = cv2.resize(f, (TW, TH), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(p), th, [cv2.IMWRITE_WEBP_QUALITY, 55])
        paths.append(p.relative_to(ROOT).as_posix())
    return paths


def random_moments(dur, busy, n, rng, clear_s=20.0, edge_s=60.0):
    out = []
    tries = 0
    while len(out) < n and tries < 10000:
        tries += 1
        t = float(rng.uniform(edge_s, dur - edge_s))
        if busy.size and np.min(np.abs(busy - t)) < clear_s:
            continue
        if out and min(abs(t - o) for o in out) < clear_s:
            continue
        out.append(round(t, 1))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-per-video", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    videos = sorted(p.stem for p in (ROOT / "calib").glob("*.json"))
    items = []
    for vi, v in enumerate(videos):
        proxy, det = ROOT / "data" / "proxies" / f"{v}.mp4", ROOT / "shots" / f"{v}_detail.csv"
        missing = [x.relative_to(ROOT).as_posix() for x in (proxy, det) if not x.exists()]
        if missing:
            print(f"skip {v}: missing {', '.join(missing)}", flush=True)
            continue
        rows = list(csv.DictReader(open(det)))
        cap = cv2.VideoCapture(str(proxy))
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / FPS
        outdir = ROOT / "review" / "thumbs" / v
        outdir.mkdir(parents=True, exist_ok=True)
        for old in outdir.glob("*.webp"):
            old.unlink()
        for r in rows:
            t = float(r["time_s"])
            items.append({
                "id": f"{v}:d{r['shot_idx']}", "video": v, "kind": "detection",
                "shot_idx": int(r["shot_idx"]), "time_s": t, "confidence": float(r["confidence"]),
                "sheet": r["sheet"], "direction": r["direction"], "t_cross": float(r["t_cross"]),
                "thumbs": save_thumbs(cap, t, f"d{int(r['shot_idx']):03d}", outdir),
            })
        busy = np.array([float(r["time_s"]) for r in rows] + [float(r["t_cross"]) for r in rows])
        rng = np.random.default_rng(a.seed + vi)
        for j, t in enumerate(random_moments(dur, busy, a.random_per_video, rng)):
            items.append({
                "id": f"{v}:r{j}", "video": v, "kind": "random", "shot_idx": None, "time_s": t,
                "confidence": None, "sheet": "", "direction": "", "t_cross": None,
                "thumbs": save_thumbs(cap, t, f"r{j:02d}", outdir),
            })
        print(v, len(rows), "detections", flush=True)
    html = (ROOT / "scripts" / "review_template.html").read_text()
    html = html.replace("/*__DATA__*/null", json.dumps({"items": items, "offsets": OFFSETS}, separators=(",", ":")))
    (ROOT / "review.html").write_text(html)
    print("wrote review.html with", len(items), "items")


if __name__ == "__main__":
    sys.exit(main())
