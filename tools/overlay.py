"""Draw a video's calibrated gates on its whole-video median frame (left panel).

  python tools/overlay.py calib/proxy_01.json data/proxies/proxy_01.mp4 OUT.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csd.calib import draw_gates, load_calib  # noqa: E402
from tools.grid import median_frame  # noqa: E402

if __name__ == "__main__":
    cal = load_calib(sys.argv[1])
    cap = cv2.VideoCapture(sys.argv[2])
    seg = cal.segments[0]
    med = median_frame(cap, seg.start_s + 60, min(seg.end_s, cap.get(cv2.CAP_PROP_FRAME_COUNT) / 10) - 60, 31)
    img = draw_gates(cv2.resize(med, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), seg, 2.0)
    cv2.imwrite(sys.argv[3], img[:, :640])
