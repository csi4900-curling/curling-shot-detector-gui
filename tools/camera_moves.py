"""Find camera moves in one panel from 1 fps thumbnails (data/explore/*_thumbs.npy).

A move is a persistent change of the static scene: the median of the 60 s
before a boundary differs from the median of the 60 s after it.

  python tools/camera_moves.py data/explore/v01_thumbs.npy [L|R]
"""
import sys

import numpy as np


def moves(thumbs, panel="L", block=20, span=3, k=4.0):
    th = thumbs[:, :, :80] if panel == "L" else thumbs[:, :, 80:]
    nb = len(th) // block
    meds = np.array([np.median(th[i * block:(i + 1) * block], axis=0) for i in range(nb)]).astype(np.float32)
    score = np.zeros(nb)
    for b in range(span, nb - span):
        pre = np.median(meds[b - span:b], axis=0)
        post = np.median(meds[b:b + span], axis=0)
        score[b] = np.abs(pre - post).mean()
    base = np.median(score[span:nb - span])
    thr = max(3.0, base * k)
    out = []
    for b in range(span, nb - span):
        if score[b] > thr and score[b] == score[max(0, b - span):b + span + 1].max():
            out.append((b * block, float(score[b])))
    return out, base, thr


if __name__ == "__main__":
    th = np.load(sys.argv[1])
    res, base, thr = moves(th, sys.argv[2] if len(sys.argv) > 2 else "L")
    print(f"baseline {base:.2f} threshold {thr:.2f}")
    for t, s in res:
        print(f"  move near t={t} s  score={s:.1f}")
