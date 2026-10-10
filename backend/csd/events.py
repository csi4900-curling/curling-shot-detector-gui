"""Turn per-gate motion features into delivery events.

Pipeline per gate (one sheet's hog line):
  1. candidate peaks in the smoothed stone-like motion signal
  2. for each candidate, fit a line to the along-the-sheet position of the
     stone-like blobs in a +-1.5 s window: slope sign = direction of travel,
     zero crossing = hog-line crossing time, R^2 = how stone-like (straight,
     steady) the motion is
  3. score = (peak strength + linearity) x speed plausibility
             x absence of people touching the gate x absence of crowds nearby
  4. keep candidates above MIN_CONF, then non-maximum suppression with a
     minimum gap per sheet (two stones cannot be delivered on the same sheet
     a few seconds apart)
  5. outward crossings (away from the watched house) are deliveries from that
     end: time = crossing time.  Inward crossings are stones arriving from the
     other end: time = crossing time - TRAVEL_S (release-to-far-hog travel)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import find_peaks

FPS = 10.0
PEAK_MIN = 0.8        # min smoothed stone-like area (x stone area) for a candidate
WIN = 15              # half window (frames) for the direction fit
BIG_SKIP = 2.0        # frames with more "big" area than this are ignored in the fit
V_REL_LO = 0.4       # stone diameters/s along the sheet: below = not a sliding stone
V_REL_HI = 0.8       # full speed credit from here
V_REL_MAX = 40.0     # faster than this is noise / camera shake
BIG_PEOPLE = 1.5     # a component touching the gate bigger than this x stone area = person
CTX_LO, CTX_SPAN = 4.0, 12.0   # crowd penalty ramps from 4 to 16 stone areas of motion
MIN_CONF = 0.45
MIN_GAP_S = 15.0      # per sheet
TRAVEL_S = 13.0       # release at far end -> crossing this hog line (inward stones)


@dataclass
class Event:
    gate: str
    sheet: str
    t_peak: float
    t_cross: float
    time_s: float          # estimated delivery time
    direction: str         # "out" (delivered from the watched end) / "in" (from the far end)
    speed_px_s: float
    r2: float
    n_pts: int
    strength: float
    people: float
    crowd: float
    confidence: float


def _fit(t, a):
    """Least squares a = c0 + c1 t with one round of outlier rejection."""
    if len(t) < 4:
        return None
    for _ in range(2):
        A = np.column_stack([np.ones_like(t), t])
        coef, *_ = np.linalg.lstsq(A, a, rcond=None)
        res = a - A @ coef
        mad = np.median(np.abs(res)) + 1e-6
        keep = np.abs(res) <= max(3 * 1.4826 * mad, 2.0)
        if keep.all() or keep.sum() < 4:
            break
        t, a = t[keep], a[keep]
    ss_res = float(((a - (coef[0] + coef[1] * t)) ** 2).sum())
    ss_tot = float(((a - a.mean()) ** 2).sum()) + 1e-6
    return coef[0], coef[1], 1.0 - ss_res / ss_tot, len(t)


def gate_candidates(feat: np.ndarray, t0: float, gate_key: str, sheet: str, stone_d: float) -> list[Event]:
    s = np.nan_to_num(feat[:, 0])
    b = np.nan_to_num(feat[:, 1])
    n = np.nan_to_num(feat[:, 2])
    along = feat[:, 3]
    ctx = np.nan_to_num(feat[:, 5]) if feat.shape[1] > 5 else np.zeros(len(s))
    s3 = np.convolve(s, np.ones(3) / 3, mode="same")
    peaks, _ = find_peaks(s3, height=PEAK_MIN, distance=10)
    out = []
    for k in peaks:
        lo, hi = max(0, k - WIN), min(len(s), k + WIN + 1)
        idx = np.arange(lo, hi)
        ok = (n[idx] > 0) & (b[idx] < BIG_SKIP) & ~np.isnan(along[idx])
        tt = idx[ok] / FPS
        fit = _fit(tt - k / FPS, along[idx][ok])
        people = float((b[idx] > BIG_PEOPLE).mean())
        crowd = float(np.clip((np.median(ctx[idx]) - CTX_LO) / CTX_SPAN, 0, 1))
        strength = float(min(1.0, s3[k] / 2.0))
        if fit is None:
            c0, v, r2, npts = 0.0, 0.0, 0.0, int(ok.sum())
        else:
            c0, v, r2, npts = fit
            r2 = max(0.0, r2)
        t_peak = t0 + k / FPS
        if abs(v) > 1e-6 and abs(c0 / v) <= WIN / FPS:
            t_cross = t_peak - c0 / v
        else:
            t_cross = t_peak
        v_rel = abs(v) / stone_d
        speed_ok = float(np.clip((v_rel - V_REL_LO) / (V_REL_HI - V_REL_LO), 0, 1)) if v_rel <= V_REL_MAX else 0.0
        cover = min(1.0, npts / 8.0)
        conf = ((0.35 * strength + 0.65 * r2 * cover) * speed_ok
                * (1.0 - 0.8 * people) * (1.0 - 0.2 * crowd))
        direction = "out" if v > 0 else "in"
        time_s = t_cross if direction == "out" else t_cross - TRAVEL_S
        out.append(Event(gate_key, sheet, round(t_peak, 2), round(t_cross, 2), round(max(0.0, time_s), 2),
                         direction, round(float(v), 1), round(float(r2), 3), int(npts),
                         round(strength, 3), round(people, 3), round(crowd, 3), round(float(conf), 3)))
    return out


def nms(events: list[Event], gap_s: float = MIN_GAP_S) -> list[Event]:
    """Per sheet: keep the most confident event, drop others within gap_s."""
    kept: list[Event] = []
    for e in sorted(events, key=lambda e: -e.confidence):
        if all(not (k.sheet == e.sheet and abs(k.time_s - e.time_s) < gap_s) for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: e.time_s)


def direction_consistency(events: list[Event], window_s: float = 240.0, penalty: float = 0.7) -> None:
    """Within an end all stones on a sheet travel the same way.  Down-weight an
    event whose direction disagrees with most of its neighbours on that sheet."""
    for e in events:
        nb = [o for o in events if o is not e and o.sheet == e.sheet and abs(o.time_s - e.time_s) <= window_s]
        if len(nb) >= 3:
            same = sum(o.direction == e.direction for o in nb) / len(nb)
            if same < 0.34:
                e.confidence = round(e.confidence * penalty, 3)


def detect(feats: dict, t0: float, gates: dict) -> tuple[list[Event], list[Event]]:
    """gates: {gate_key: (sheet, stone_d)}.  Return (accepted events, all candidates)."""
    cands = []
    for key, f in feats.items():
        sheet, stone_d = gates[key]
        cands += gate_candidates(f, t0, key, sheet, stone_d)
    good = [c for c in cands if c.confidence >= MIN_CONF]
    kept = nms(good)
    direction_consistency(kept)
    kept = [e for e in kept if e.confidence >= MIN_CONF]
    return kept, cands


def to_rows(events: list[Event]) -> list[dict]:
    return [asdict(e) for e in events]
