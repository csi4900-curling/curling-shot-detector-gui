"""Render time-coloured motion trails: what moved during [t0, t1] and when.

Hue encodes when each pixel deviated most from the window median
(red = start of window ... violet = end), brightness the size of the change.
A sliding stone shows up as a dotted track whose colour gives its direction.

  python tools/trail.py PROXY OUT.png t0 t1 [x0 y0 x1 y1] [--scale S]
"""
import argparse

import cv2
import numpy as np


def read_window(cap, t0, t1, step=2, fps=10):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    frames = []
    for i in range(int((t1 - t0) * fps)):
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
    return frames


def trail(frames, gain=4):
    g = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.int16)
    med = np.median(g, axis=0)
    dev = np.abs(g - med)
    mx = dev.max(axis=0)
    arg = dev.argmax(axis=0)
    hue = (arg / max(1, len(g) - 1) * 150).astype(np.uint8)
    val = np.clip(mx * gain, 0, 255).astype(np.uint8)
    hsv = np.dstack([hue, np.full_like(hue, 255), val])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("proxy"); ap.add_argument("out")
    ap.add_argument("t0", type=float); ap.add_argument("t1", type=float)
    ap.add_argument("box", type=int, nargs="*", default=[0, 0, 640, 360])
    ap.add_argument("--scale", type=float, default=2.0)
    a = ap.parse_args()
    x0, y0, x1, y1 = a.box
    cap = cv2.VideoCapture(a.proxy)
    fr = read_window(cap, a.t0, a.t1)
    tr = trail(fr)[y0:y1, x0:x1]
    mid = fr[len(fr) // 2][y0:y1, x0:x1]
    img = np.vstack([mid, tr])
    img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(a.out, img)


if __name__ == "__main__":
    main()
