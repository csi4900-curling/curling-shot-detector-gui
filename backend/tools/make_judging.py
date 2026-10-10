"""Blind judging material for an independent accuracy check.

For each video writes data/judging/<video>/:
  det_1.jpg, det_2.jpg   24 random detections (12 tiles per sheet), tiles labelled D01..D24
                         left = frame at the hog-line crossing with gates drawn,
                         right = motion trail over crossing +-2.5 s (red early -> violet late)
  win_1.jpg .. win_3.jpg a random 10-minute window cut into 60 consecutive 10 s tiles
                         W00..W59: motion trail with the gates drawn on it
  key.json               tile id -> detection / time window (kept away from the judges)

Detector output (confidence, direction) is not shown on the tiles.

  python tools/make_judging.py [--seed 3]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from csd.calib import draw_gates, load_calib  # noqa: E402
from tools.trail import read_window, trail  # noqa: E402


def crop_box(seg, pad=40):
    pts = np.vstack([g.poly for g in seg.gates])
    x0, y0 = np.maximum(pts.min(0).astype(int) - pad, 0)
    x1, y1 = np.minimum(pts.max(0).astype(int) + pad, [320, 360])
    return int(x0), int(max(0, y0 - pad)), int(x1), int(y1)


def label(im, text):
    cv2.rectangle(im, (0, 0), (8 + 11 * len(text), 22), (0, 0, 0), -1)
    cv2.putText(im, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return im


def sheet(tiles, cols):
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    tiles = [cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--n-det", type=int, default=24)
    ap.add_argument("--win-min", type=float, default=10.0)
    a = ap.parse_args()
    for vi, cpath in enumerate(sorted((ROOT / "calib").glob("*.json"))):
        v = cpath.stem
        cal = load_calib(cpath)
        seg = cal.segments[0]
        x0, y0, x1, y1 = crop_box(seg)
        cap = cv2.VideoCapture(str(ROOT / "data" / "proxies" / f"{v}.mp4"))
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / 10.0
        out = ROOT / "data" / "judging" / v
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(a.seed + vi)
        rows = list(csv.DictReader(open(ROOT / "shots" / f"{v}_detail.csv")))
        pick = rng.choice(len(rows), size=min(a.n_det, len(rows)), replace=False)
        rng.shuffle(pick)
        key = {"video": v, "detections": {}, "windows": {}}
        tiles = []
        for j, i in enumerate(pick):
            r = rows[i]
            t = float(r["t_cross"])
            fr = read_window(cap, max(0, t - 2.5), t + 2.5, step=1)
            mid = draw_gates(fr[len(fr) // 2], seg)[y0:y1, x0:x1]
            tr = trail(fr, gain=4)[y0:y1, x0:x1]
            im = np.hstack([mid, np.full((mid.shape[0], 3, 3), 255, np.uint8), tr])
            im = cv2.resize(im, None, fx=560 / im.shape[1], fy=560 / im.shape[1])
            tid = f"D{j + 1:02d}"
            tiles.append(label(im, tid))
            key["detections"][tid] = {"shot_idx": int(r["shot_idx"]), "t_cross": t, "sheet": r["sheet"],
                                      "direction": r["direction"], "confidence": float(r["confidence"])}
        for k in range(0, len(tiles), 12):
            cv2.imwrite(str(out / f"det_{k // 12 + 1}.jpg"), sheet(tiles[k:k + 12], 3), [cv2.IMWRITE_JPEG_QUALITY, 88])
        # recall window: 60 consecutive 10 s trail tiles with gates drawn
        w0 = float(np.round(rng.uniform(600, dur - 600 - a.win_min * 60)))
        n = int(a.win_min * 6)
        tiles = []
        for j in range(n):
            t = w0 + 10 * j
            fr = read_window(cap, t, t + 10, step=1)
            tr = draw_gates(trail(fr, gain=4), seg)[y0:y1, x0:x1]
            tr = cv2.resize(tr, None, fx=420 / tr.shape[1], fy=420 / tr.shape[1])
            tid = f"W{j:02d}"
            tiles.append(label(tr, tid))
            key["windows"][tid] = [t, t + 10]
        for k in range(0, n, 20):
            cv2.imwrite(str(out / f"win_{k // 20 + 1}.jpg"), sheet(tiles[k:k + 20], 4), [cv2.IMWRITE_JPEG_QUALITY, 88])
        key["gates"] = [{"id": g.id, "sheet": g.sheet} for g in seg.gates]
        (out / "key.json").write_text(json.dumps(key, indent=1))
        print(v, "window", w0, "-", w0 + a.win_min * 60)


if __name__ == "__main__":
    main()
