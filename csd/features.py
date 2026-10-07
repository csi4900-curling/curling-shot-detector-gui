"""Per-frame motion features inside each hog-line gate.

For every proxy frame we difference against the frame LAG frames earlier
(0.2 s at 10 fps), threshold, and split the changed pixels around each gate
(gate box grown by a margin, so a person straddling the gate is measured
whole) into connected components.  Components touching the gate are classed
by their full area relative to the expected stone area at that gate:

  stone-like : MIN_REL..MAX_REL x stone area and compact (a moving stone
               gives one or two such blobs: leading and trailing edge;
               delivery sticks and swinging ropes give thin, elongated ones)
  big        : > MAX_REL x stone area          (people, wheelchairs, sticks)

Per gate and frame we store:
  0 stone_rel   summed stone-like area / stone area
  1 big_rel     summed big area / stone area
  2 n_stone     number of stone-like components
  3 along       area-weighted position of stone-like blobs along the
                direction of play (px, 0 = hog line, + = past it), NaN if none
  4 across      area-weighted position across the sheet (0..1), NaN if none
  5 ctx_rel     all changed pixels in the grown box / stone area (crowds)
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .calib import Calib

LAG = 2              # frames between differenced frames (0.2 s at 10 fps)
DIFF_T = 22          # grey-level change threshold
MIN_REL = 0.15       # min component area (x stone area) to count as stone-like
MAX_REL = 3.0        # above this a component is "big" (person / chair)
MAX_ELONG = 4.0      # stone blobs are compact: bbox long side / short side
MIN_FILL = 0.25      # ... and fill their bbox (thin sticks / ropes do not)
NFEAT = 6
MARGIN_D = 4.0      # grow the gate box by this many stone diameters
_KERNEL = np.ones((2, 2), np.uint8)


def extract(proxy_path: str, calib: Calib, t0: float = 0.0, t1: float | None = None,
            fps: float = 10.0, progress: bool = False) -> dict:
    """Run over the proxy and return {gate_key: (N, NFEAT) array} plus timing.

    gate_key is "<segment index>:<gate id>"; frames outside a segment are NaN.
    """
    cap = cv2.VideoCapture(proxy_path)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(round(t0 * fps))
    f1 = n_total if t1 is None else min(n_total, int(round(t1 * fps)))
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    n = f1 - f0
    feats = {}
    for si, seg in enumerate(calib.segments):
        for g in seg.gates:
            a = np.full((n, NFEAT), np.nan, np.float32)
            feats[f"{si}:{g.id}"] = a
    boxes = {}
    for seg in calib.segments:
        for g in seg.gates:
            m = int(round(MARGIN_D * g.stone_d))
            x0, y0, x1, y1 = g.bbox
            X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(640, x1 + m), min(360, y1 + m)
            gm = np.zeros((Y1 - Y0, X1 - X0), bool)
            gm[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = g.mask
            boxes[id(g)] = (X0, Y0, X1, Y1, gm)
    hist = []
    start = time.time()
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            n = k
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hist.append(gray)
        if len(hist) > LAG + 1:
            hist.pop(0)
        if len(hist) <= LAG:
            continue
        prev = hist[0]
        t = (f0 + k) / fps
        si = next((i for i, s in enumerate(calib.segments) if s.start_s <= t < s.end_s), None)
        if si is None:
            continue
        seg = calib.segments[si]
        # skip the first seconds of a segment (camera may still be settling)
        if t - seg.start_s < LAG / fps:
            continue
        for g in seg.gates:
            X0, Y0, X1, Y1, gm = boxes[id(g)]
            d = cv2.absdiff(gray[Y0:Y1, X0:X1], prev[Y0:Y1, X0:X1])
            m = (d > DIFF_T).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _KERNEL)
            row = feats[f"{si}:{g.id}"][k]
            row[:3] = 0.0
            row[5] = m.sum() / g.stone_area
            nl, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
            if nl <= 1:
                continue
            inside = np.bincount(labels[gm], minlength=nl)[1:] > 0
            if not inside.any():
                continue
            areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32) / g.stone_area
            cs = cents[1:] + [X0, Y0]
            bw = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float32)
            bh = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float32)
            elong = np.maximum(bw, bh) / np.maximum(1.0, np.minimum(bw, bh))
            fill = stats[1:, cv2.CC_STAT_AREA] / np.maximum(1.0, bw * bh)
            compact = (elong <= MAX_ELONG) & (fill >= MIN_FILL)
            stone = inside & (areas >= MIN_REL) & (areas <= MAX_REL) & compact
            big = inside & (areas > MAX_REL)
            row[1] = areas[big].sum()
            if stone.any():
                w = areas[stone]
                row[0] = w.sum()
                row[2] = stone.sum()
                sa = g.coords(cs[stone])
                row[3] = float((sa[:, 1] * w).sum() / w.sum())
                row[4] = float((sa[:, 0] * w).sum() / w.sum())
        if progress and k and k % 6000 == 0:
            el = time.time() - start
            print(f"  {proxy_path}: {k}/{n} frames, {el:.0f} s, {k / el:.0f} fps", flush=True)
    cap.release()
    for key in feats:
        feats[key] = feats[key][:n]
    return {"feats": feats, "t0": f0 / fps, "fps": fps, "n": n,
            "elapsed_s": time.time() - start}
