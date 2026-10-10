"""Median frame of a time window with a pixel grid, for calibrating gates.

  python tools/grid.py PROXY OUT.png t0 t1 [x0 y0 x1 y1] [--scale S] [--step N]
"""
import argparse

import cv2
import numpy as np


def median_frame(cap, t0, t1, n=15, fps=10):
    fr = []
    for t in np.linspace(t0, t1, n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if ok:
            fr.append(f)
    return np.median(np.array(fr), axis=0).astype(np.uint8)


def gridded(img, box, scale, step):
    x0, y0, x1, y1 = box
    c = cv2.resize(img[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for y in range((y0 // step + 1) * step, y1, step):
        Y = int((y - y0) * scale)
        cv2.line(c, (0, Y), (c.shape[1], Y), (0, 160, 255) if y % (5 * step) else (0, 0, 255), 1)
        cv2.putText(c, str(y), (2, Y - 2), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 0, 255), 1)
    for x in range((x0 // step + 1) * step, x1, step):
        X = int((x - x0) * scale)
        cv2.line(c, (X, 0), (X, c.shape[0]), (255, 120, 0) if x % (5 * step) else (255, 0, 0), 1)
        cv2.putText(c, str(x), (X + 2, c.shape[0] - 3), cv2.FONT_HERSHEY_PLAIN, 0.9, (255, 0, 0), 1)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("proxy"); ap.add_argument("out")
    ap.add_argument("t0", type=float); ap.add_argument("t1", type=float)
    ap.add_argument("box", type=int, nargs="*", default=[0, 0, 640, 360])
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--step", type=int, default=10)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.proxy)
    cv2.imwrite(a.out, gridded(median_frame(cap, a.t0, a.t1), a.box, a.scale, a.step))


if __name__ == "__main__":
    main()
