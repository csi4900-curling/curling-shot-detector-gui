"""Contact sheet of detections for visual checking.

Each tile: left = frame at the hog-line crossing (gate drawn), right = motion
trail over crossing +-2.5 s (red = earlier, violet = later), both cropped
around the gate.

  python tools/event_sheet.py proxy_01 OUT.jpg [--n 24] [--seed 0] [--times t1,t2,...]
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from csd.calib import draw_gates, load_calib  # noqa: E402
from tools.trail import read_window, trail  # noqa: E402


def tile(cap, seg, t, label, half=2.5, pad=40):
    fr = read_window(cap, max(0, t - half), t + half, step=1)
    if not fr:
        return None
    mid = fr[len(fr) // 2]
    tr = trail(fr, gain=4)
    pts = np.vstack([g.poly for g in seg.gates])
    x0, y0 = np.maximum(pts.min(0).astype(int) - pad, 0)
    x1, y1 = np.minimum(pts.max(0).astype(int) + pad, [640, 360])
    y0 = max(0, y0 - pad)
    a = draw_gates(mid, seg)[y0:y1, x0:x1]
    b = tr[y0:y1, x0:x1]
    im = np.hstack([a, np.full((a.shape[0], 3, 3), 255, np.uint8), b])
    scale = 640 / im.shape[1]
    im = cv2.resize(im, None, fx=scale, fy=scale)
    cv2.putText(im, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--times", default="")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--cands", action="store_true", help="sample rejected candidates instead")
    ap.add_argument("--cmin", type=float, default=0.0)
    ap.add_argument("--cmax", type=float, default=1.0)
    a = ap.parse_args()
    cal = load_calib(ROOT / "calib" / f"{a.video}.json")
    cap = cv2.VideoCapture(str(ROOT / "data" / "proxies" / f"{a.video}.mp4"))
    if a.times:
        items = [(float(t), f"t={float(t):.1f}") for t in a.times.split(",")]
    else:
        src = (ROOT / "data" / "signals" / f"{a.video}_cands.csv") if a.cands else (ROOT / "shots" / f"{a.video}_detail.csv")
        rows = [r for r in csv.DictReader(open(src)) if a.cmin <= float(r["confidence"]) <= a.cmax]
        if a.cands:
            acc = [float(r["t_cross"]) for r in csv.DictReader(open(ROOT / "shots" / f"{a.video}_detail.csv"))]
            rows = [r for r in rows if min((abs(float(r["t_cross"]) - x) for x in acc), default=99) > 8]
        rng = np.random.default_rng(a.seed)
        pick = sorted(rng.choice(len(rows), size=min(a.n, len(rows)), replace=False))
        items = [(float(rows[i]["t_cross"]),
                  f"#{rows[i]['shot_idx']} {rows[i]['sheet']} {rows[i]['direction']} x={float(rows[i]['t_cross']):.1f} c={rows[i]['confidence']}")
                 for i in pick]
    tiles = []
    for t, label in items:
        seg = cal.segment_at(t)
        im = tile(cap, seg, t, label) if seg else None
        if im is not None:
            tiles.append(im)
    h = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((h - t.shape[0], t.shape[1], 3), np.uint8)]) for t in tiles]
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]
    cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
