"""Calibration files: camera segments and hog-line gates per video.

A calib file (calib/<video>.json) splits a video into camera segments (the
phone cameras get bumped/re-aimed during a session) and lists, for each
segment, the "gates" where deliveries are counted.  A gate is the hog line of
one sheet at the delivering end, seen in one panel of the side-by-side frame:

    {
      "id": "L-S1",            unique within the segment
      "sheet": "S1",           sheet label (used for per-end grouping)
      "end": "A",              which end of that sheet delivers through this gate
      "hog": [[x1, y1], [x2, y2]],  hog-line endpoints at the sheet edges
      "toward": [x, y],        a point further down the sheet: the direction
                               a delivered stone travels after the hog line
      "back_px": 10,           band extent before the hog line (house side)
      "fwd_px": 25,            band extent after the hog line
      "squash": 0.55,          stone height/width ratio on screen
      "stone_px": 10           optional: stone diameter (px) at the hog line;
                               default derives it from the hog-line length,
                               which is wrong when the sheet is cut by the
                               frame edge
    }

Coordinates are pixels of the 640x360 proxy (full frame, both panels).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

STONE_D_M = 0.29      # stone diameter (m)
SHEET_W_M = 4.75      # sheet width (m)


@dataclass
class Gate:
    id: str
    sheet: str
    end: str
    hog: np.ndarray            # (2, 2) float
    toward: np.ndarray         # (2,) float
    back_px: float = 10.0
    fwd_px: float = 25.0
    squash: float = 0.55
    stone_px: float | None = None
    # derived
    u: np.ndarray = field(init=False)          # unit vector, direction of play
    poly: np.ndarray = field(init=False)       # (4, 2) gate band polygon
    bbox: tuple = field(init=False)            # x0, y0, x1, y1 (exclusive)
    mask: np.ndarray = field(init=False)       # bool mask inside bbox
    stone_d: float = field(init=False)         # stone diameter (px, across)
    stone_area: float = field(init=False)      # expected stone area (px^2)
    _inv: np.ndarray = field(init=False)

    def __post_init__(self):
        self.hog = np.asarray(self.hog, float)
        self.toward = np.asarray(self.toward, float)
        p1, p2 = self.hog
        mid = (p1 + p2) / 2
        u = self.toward - mid
        self.u = u / np.linalg.norm(u)
        b, f = self.back_px, self.fwd_px
        self.poly = np.array([p1 - b * self.u, p2 - b * self.u,
                              p2 + f * self.u, p1 + f * self.u])
        x0, y0 = np.floor(self.poly.min(0)).astype(int)
        x1, y1 = np.ceil(self.poly.max(0)).astype(int) + 1
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, 640), min(y1, 360)
        self.bbox = (int(x0), int(y0), int(x1), int(y1))
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round(self.poly - [x0, y0]).astype(np.int32)], 1)
        self.mask = m.astype(bool)
        width = np.linalg.norm(p2 - p1)
        self.stone_d = float(self.stone_px) if self.stone_px else width * STONE_D_M / SHEET_W_M
        self.stone_area = np.pi / 4 * self.stone_d ** 2 * self.squash
        # oblique coordinates: p = p1 + s*(p2-p1) + a*u  ->  (s, a)
        self._inv = np.linalg.inv(np.column_stack([p2 - p1, self.u]))

    def coords(self, pts: np.ndarray) -> np.ndarray:
        """Map image points (N, 2) to (s, a): s in [0, 1] across the sheet,
        a = px along the direction of play, 0 on the hog line."""
        return (np.asarray(pts, float) - self.hog[0]) @ self._inv.T


@dataclass
class Segment:
    start_s: float
    end_s: float
    gates: list[Gate]
    note: str = ""


@dataclass
class Calib:
    video: str
    segments: list[Segment]
    notes: str = ""

    def segment_at(self, t: float) -> Segment | None:
        for s in self.segments:
            if s.start_s <= t < s.end_s:
                return s
        return None


def load_calib(path: str | Path) -> Calib:
    d = json.loads(Path(path).read_text())
    segs = []
    for s in d["segments"]:
        gates = [Gate(**{k: v for k, v in g.items() if k in Gate.__dataclass_fields__})
                 for g in s.get("gates", [])]
        segs.append(Segment(float(s["start_s"]), float(s["end_s"]), gates, s.get("note", "")))
    return Calib(d.get("video", Path(path).stem), segs, d.get("notes", ""))


def draw_gates(img: np.ndarray, seg: Segment, scale: float = 1.0) -> np.ndarray:
    """Draw a segment's gates on a BGR frame (for calibration review)."""
    out = img.copy()
    for g in seg.gates:
        poly = np.round(g.poly * scale).astype(np.int32)
        cv2.polylines(out, [poly], True, (0, 255, 255), 1)
        p1, p2 = np.round(g.hog * scale).astype(int)
        cv2.line(out, tuple(p1), tuple(p2), (0, 0, 255), 2)
        mid = (g.hog.mean(0) * scale)
        tip = mid + g.u * 30 * scale
        cv2.arrowedLine(out, tuple(np.round(mid).astype(int)), tuple(np.round(tip).astype(int)),
                        (0, 255, 0), 2, tipLength=0.3)
        r = max(1, int(round(g.stone_d * scale / 2)))
        c = tuple(np.round(mid).astype(int))
        cv2.ellipse(out, c, (r, max(1, int(round(r * g.squash)))), 0, 0, 360, (255, 0, 255), 1)
        cv2.putText(out, g.id, (int(p1[0]), int(p1[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * scale, (0, 0, 255), 1)
    return out
