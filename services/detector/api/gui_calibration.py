"""The GUI's calibration -> the pipeline's explicit source-calibration bundle.

The GUI (curling-shot-detector-gui) saves, per camera segment, gates (hog lines) and houses
(tee + four points on the 12-ft ring) in pixels of the 640x360 proxy. The pipeline in
prototype/ wants, per segment and per camera panel, a sealed calibration record that it
verifies on load (prototype/rink_calibration.py: load_bundle / verify_sealed_panel).

Nothing here is a new geometry model. Each record is made by the pipeline's own
prototype.rink_template.template_panel, the same physical camera template its workbench UI
lets an operator position by hand. Here the template's seven camera controls are placed by
least squares on the operator's GUI clicks instead of by dragging. The record is therefore the
same kind of record the workbench saves (projection_scope operator_template_alignment).

Conventions the pipeline fixes (prototype/rink_template.py, rink_coordinates.py):
* panel-local metres, origin at the tee, +x camera-right, +y toward the camera;
* the left half of the frame shows a house with its hog line beyond it (hog at y = -6.401),
  the right half a house with its hog line in front of it (hog at y = +6.401).
Footage filmed the other way round (the GUI's training videos: left camera looking at a far
house past its hog line, right camera behind a house) is handled by swapping the two halves
of the video before the pipeline reads it (see api/runner.py). Whether to swap follows from
the houses: each house says which side its hog line is on (its "front" point).
"""
import math
import uuid
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from prototype.rink_calibration import POLICY, SCHEMA, project, verify_sealed_panel
from prototype.rink_template import LIMITS, _matrix, template_panel

PROXY_W, PROXY_H = 640, 360
NATIVE = 3.0                       # the pipeline's canonical frame is 1920x1080 = 3x the proxy
OUTER_M = 1.829                    # 12-ft ring radius (the GUI's house points lie on it)
RING_M = (1.829, 1.219, 0.61, 0.152)
HOG_M = 6.401                      # tee to the house-facing hog line edge (rink_calibration.landmarks)
SHEET_HALF_W_M = 2.375
MAX_HOUSE_ERR_PX = 3.0             # proxy px; the GUI's own limit for a house
MAX_HOG_ERR_PX = 6.0               # proxy px; gate hog line ends vs the fitted hog line
KEYS = list(LIMITS)


class CalibrationError(ValueError):
    """Shown to the person as is."""


def pipeline_panel_of(house):
    """'left' if the house's hog line lies beyond it in the picture (its front point is above
    the tee), else 'right': the pipeline panel this house's camera can be."""
    tee, front = house["tee"], house["pts"][1]
    if abs(front[1] - tee[1]) < 0.5:
        raise CalibrationError(f"house {house['id']}: the front point (toward the hog line) must be "
                               "above or below the tee, not beside it")
    return "left" if front[1] < tee[1] else "right"


def needs_swap(house):
    """Whether this house's camera half must move to the other half for the pipeline."""
    return (house["panel"] == "L") != (pipeline_panel_of(house) == "left")


def to_native(pt, gui_panel, swap):
    """Proxy pixel of the original video -> canonical 1920x1080 pixel of the video the pipeline
    reads (halves swapped when swap is set)."""
    x, y = float(pt[0]), float(pt[1])
    if swap:
        x += PROXY_W / 2 if gui_panel == "L" else -PROXY_W / 2
    return np.array([x * NATIVE, y * NATIVE])


def to_proxy(native_xy, pipeline_panel, swap):
    """Inverse of to_native, for points of a pipeline panel."""
    x, y = float(native_xy[0]) / NATIVE, float(native_xy[1]) / NATIVE
    if swap:
        x += -PROXY_W / 2 if pipeline_panel == "right" else PROXY_W / 2
    return [x, y]


@dataclass
class HouseFit:
    house: dict
    panel: str                     # pipeline panel: left | right
    swap: bool
    params: dict                   # the seven template controls
    record: dict                   # template_panel(params, panel): the sealed pipeline record
    house_err_px: float            # max reprojection error of the five house points, proxy px
    hog_err_px: float | None       # max distance of the gate's hog line ends to the fitted hog line
    hog_gate: str | None

    @property
    def plane(self):
        P, _, _, _ = _matrix(self.params, self.panel)
        return P[:, [0, 1, 3]]

    def rings(self, n=48):
        """Fitted rings in proxy pixels of the original video, outermost first."""
        out = []
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        for r in RING_M:
            px = project(self.plane, r * np.c_[np.cos(a), np.sin(a)])
            out.append([[round(v, 1) for v in to_proxy(p, self.panel, self.swap)] for p in px])
        return out

    def gui_from_local(self, xy):
        """Pipeline panel-local metres -> the GUI's house frame: x across (+ = thrower's right),
        y along (+ = toward the back line).

        Seen from above, the local frame (+x camera-right, +y toward the camera) is left-handed.
        Left panel (s = -1): the camera is behind the house and the thrower faces it, so the
        thrower's right is camera-left (-x) and the back line is toward the camera (+y). Right
        panel (s = +1): camera and thrower look the same way, thrower's right is +x and the back
        line is away from the camera (-y). Hence (s*x, -s*y): a mirror, not a rotation."""
        s = -1.0 if self.panel == "left" else 1.0
        return [s * float(xy[0]), -s * float(xy[1])]

    def proxy_from_local(self, xy):
        p = project(self.plane, [[float(xy[0]), float(xy[1])]])[0]
        return to_proxy(p, self.panel, self.swap)


def _world_points(house, panel, swap):
    """The five house points: their pipeline pixels and panel-local metres."""
    s = -1.0 if panel == "left" else 1.0
    tee = to_native(house["tee"], house["panel"], swap)
    back, front, p_left, p_right = (to_native(p, house["panel"], swap) for p in house["pts"])
    pixels = [tee, back, front]
    world = [(0.0, 0.0), (0.0, -s * OUTER_M), (0.0, s * OUTER_M)]
    # Which tee-line point is camera-right (+x) follows from the picture's orientation (the turn
    # from "front" to a side point), not from the GUI's left/right labels: a camera image has one
    # handedness, so this cannot come out mirrored even if the two labels were swapped.
    f = front - tee
    signs = []
    for p in (p_left, p_right):
        q = p - tee
        cross = f[0] * q[1] - f[1] * q[0]
        if abs(cross) < 1e-6:
            raise CalibrationError(f"house {house['id']}: the left/right points lie on the centre line")
        signs.append(-s * math.copysign(1.0, cross))
    if signs[0] == signs[1]:
        raise CalibrationError(f"house {house['id']}: the left and right points are on the same side "
                               "of the centre line")
    for p, sign in zip((p_left, p_right), signs):
        pixels.append(p)
        world.append((sign * OUTER_M, 0.0))
    return np.array(pixels, float), np.array(world, float)


def _hog_points(house, gates, swap):
    """Ends of the gate drawn on this house's own hog line (same sheet, end and camera half)."""
    for g in gates or []:
        if g.get("sheet") != house["sheet"] or g.get("end") != house["end"]:
            continue
        hx = [p[0] for p in g["hog"]]
        side = "L" if sum(hx) / 2 < PROXY_W / 2 else "R"
        if side != house["panel"]:
            continue
        return g["id"], np.array([to_native(p, house["panel"], swap) for p in g["hog"]], float)
    return None, None


def _residuals(params, panel, pixels, world, hog_pts, s):
    P, _, _, _ = _matrix(params, panel)
    plane = P[:, [0, 1, 3]]
    try:
        r = (project(plane, world) - pixels).ravel()
        if hog_pts is not None:
            a, b = project(plane, [[-SHEET_HALF_W_M, s * HOG_M], [SHEET_HALF_W_M, s * HOG_M]])
            d = b - a
            n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
            r = np.r_[r, (hog_pts - a) @ n]
        return r
    except ValueError:
        return np.full(2 * len(world) + (0 if hog_pts is None else len(hog_pts)), 1e6)


def _inside(v, key):
    lo, hi = LIMITS[key]
    eps = (hi - lo) * 1e-6
    return float(min(hi - eps, max(lo + eps, v)))


def _starts(pixels, world, panel):
    """Initial template controls from OpenCV's planar pose solver (IPPE) over a focal grid."""
    cx = 480.0 if panel == "left" else 1440.0
    obj = np.c_[world, np.zeros(len(world))].astype(np.float64)
    img = pixels.astype(np.float64)
    for f in (700., 1000., 1500., 2200., 3200., 4600., 6500., 9500., 14000., 20000.):
        K = np.array([[f, 0, cx], [0, f, 540.], [0, 0, 1.]])
        try:
            n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            continue
        for rvec, tvec in zip(rvecs[:n], tvecs[:n]):
            R = cv2.Rodrigues(rvec)[0]
            C = -R.T @ tvec.ravel()
            # The template's world (x camera-right, y toward the camera, z up) is left-handed;
            # OpenCV's object frame is right-handed, so its z axis points down here.
            flip = np.diag([1.0, 1.0, -1.0])
            R, C = R @ flip, flip @ C
            if C[2] <= 0 or C[1] <= 0:
                continue
            base = {"camera_x_m": _inside(C[0], "camera_x_m"), "distance_m": _inside(C[1], "distance_m"),
                    "height_m": _inside(C[2], "height_m"), "focal_px": _inside(f, "focal_px")}

            def rot(a):
                p = {**base, "yaw_deg": a[0], "pitch_deg": a[1], "roll_deg": a[2]}
                return (_matrix(p, panel)[2] - R).ravel()
            a = least_squares(rot, np.zeros(3), bounds=([-45, -45, -60], [45, 45, 60])).x
            yield {**base, "yaw_deg": _inside(a[0], "yaw_deg"), "pitch_deg": _inside(a[1], "pitch_deg"),
                   "roll_deg": _inside(a[2], "roll_deg")}


def fit_house(house, gates, swap=None):
    """Place the pipeline's camera template on one house (and its gate's hog line, if drawn).

    swap: None = whatever makes this house fit its half (used when saving, before the other
    half is known); True/False = the video's decision (used when building a run)."""
    panel = pipeline_panel_of(house)
    if swap is None:
        swap = needs_swap(house)
    elif needs_swap(house) != swap:
        raise CalibrationError(
            f"house {house['id']}: its camera looks the same way as the other half's. The detector "
            "needs one half showing a house with its hog line beyond it and the other half showing "
            "a house with its hog line in front of it")
    s = -1.0 if panel == "left" else 1.0
    pixels, world = _world_points(house, panel, swap)
    gate_id, hog = _hog_points(house, gates, swap)
    scale = np.array([max(abs(lo), abs(hi), 1.0) for lo, hi in LIMITS.values()])
    lo = np.array([v[0] for v in LIMITS.values()]) / scale
    hi = np.array([v[1] for v in LIMITS.values()]) / scale
    best = None
    for start in _starts(pixels, world, panel):
        x0 = np.array([start[k] for k in KEYS]) / scale

        def fun(x):
            return _residuals(dict(zip(KEYS, x * scale)), panel, pixels, world, hog, s)
        try:
            opt = least_squares(fun, x0, bounds=(lo, hi), x_scale="jac", max_nfev=400)
        except (ValueError, np.linalg.LinAlgError):
            continue
        cost = float(opt.fun @ opt.fun)
        if best is None or cost < best[0]:
            best = (cost, opt.x)
    if best is None:
        raise CalibrationError(f"house {house['id']}: no camera fits these five points; check that they "
                               "are on the 12-ft ring and that back/front and left/right are not swapped")
    params = {k: float(v) for k, v in zip(KEYS, best[1] * scale)}
    try:
        record = template_panel(params, panel)
    except ValueError as e:
        raise CalibrationError(f"house {house['id']}: {e}") from None
    r = _residuals(params, panel, pixels, world, hog, s)
    house_err = float(np.max(np.linalg.norm(r[:10].reshape(-1, 2), axis=1))) / NATIVE
    hog_err = float(np.max(np.abs(r[10:]))) / NATIVE if hog is not None else None
    return HouseFit(house, panel, swap, params, record, house_err, hog_err, gate_id)


def check_fit(fit):
    """Refuse a fit the pipeline should not run on, with a message for the person."""
    h = fit.house
    name = f"house {h['id']} (sheet {h['sheet']}, end {h['end']})"
    if fit.house_err_px > MAX_HOUSE_ERR_PX:
        raise CalibrationError(
            f"{name}: the detector's camera model fits the five points only to {fit.house_err_px:.1f} px "
            f"(at most {MAX_HOUSE_ERR_PX:g}); drag them onto the painted 12-ft ring")
    if fit.hog_err_px is not None and fit.hog_err_px > MAX_HOG_ERR_PX:
        raise CalibrationError(
            f"{name}: the hog line of sheet {h['sheet']} is {fit.hog_err_px:.1f} px from where the house puts "
            f"it (at most {MAX_HOG_ERR_PX:g}); check the house points and the hog line ends")


def pick_sheets(segments):
    """Sheets that have a house in both camera halves in every segment, in calibration order."""
    order = []
    for g in segments[0].get("gates", []):
        if g["sheet"] not in order:
            order.append(g["sheet"])
    for h in segments[0].get("houses", []):
        if h["sheet"] not in order:
            order.append(h["sheet"])
    ok = []
    for sheet in order:
        if all({h["panel"] for h in sg.get("houses", []) if h["sheet"] == sheet} == {"L", "R"} for sg in segments):
            ok.append(sheet)
    return ok


def build_assets(calib, sheet, *, source_sha256, video_id, interval, frames, swap=None):
    """One sealed calibration asset per camera segment for one sheet.

    frames: callable(segment_index, start_s, end_s) -> a frame record for the segment's clean
    frame {'image_path', 'image_sha256', 'time_s', 'frame_index', ...}; the caller writes it.
    Returns (assets, swap, fits)."""
    assets, fits = [], []
    start, end = interval
    for i, sg in enumerate(calib["segments"]):
        a, b = float(sg["start_s"]), float(sg["end_s"])
        if b <= start or a >= end:
            continue
        houses = {h["panel"]: h for h in sg.get("houses", []) if h["sheet"] == sheet}
        if set(houses) != {"L", "R"}:
            raise CalibrationError(f"camera segment {i + 1}: sheet {sheet} needs a house in each half of the "
                                   "picture (left and right camera)")
        if swap is None:
            swap = needs_swap(houses["L"])
        seg_fits = {}
        for gp, house in houses.items():
            fit = fit_house(house, sg.get("gates"), swap)
            check_fit(fit)
            seg_fits[fit.panel] = fit
        if set(seg_fits) != {"left", "right"}:
            raise CalibrationError(
                f"camera segment {i + 1}, sheet {sheet}: both houses look the same way. The detector needs "
                "one half showing a house with its hog line beyond it and the other a house with its hog "
                "line in front of it")
        frame = frames(i, max(a, start), min(b, end))
        panels = {}
        for panel, fit in seg_fits.items():
            rec = dict(fit.record)
            rec["frame"] = dict(frame)
            rec["gui_calibration"] = {
                "house_id": fit.house["id"], "sheet": sheet, "end": fit.house["end"],
                "gui_panel": fit.house["panel"], "gate_id": fit.hog_gate,
                "house_max_error_px_at_proxy": fit.house_err_px,
                "hog_line_max_error_px_at_proxy": fit.hog_err_px,
                "method": "least-squares placement of prototype.rink_template on the GUI's five house points "
                          "(and the gate's hog line ends when drawn on the same hog line)",
                "absolute_accuracy_verified": False}
            verify_sealed_panel(rec)
            panels[panel] = rec
        assets.append({
            "id": uuid.uuid4().hex[:12], "schema_version": SCHEMA, "status": "confirmed",
            "source_sha256": source_sha256, "video_id": video_id,
            "valid_interval_s": [a, b], "panels": panels, "policy": POLICY,
            "absolute_accuracy_verified": False,
            "reviewer": "curling-shot-detector-gui calibration editor", "operator_kind": "human",
            "confirmation_scope": "Houses and hog lines clicked in the GUI's calibration editor; the camera "
                                  "template was placed on them by least squares. Not independent ground truth.",
            "gui_segment": i, "halves_swapped": swap})
        fits.append(seg_fits)
    if not assets:
        raise CalibrationError("the calibration covers none of the video")
    return assets, swap, fits


def check_reference_frame(image, panel):
    """The pipeline tracks camera motion by registering every frame to the calibration frame
    (prototype.calibrated_camera_geometry). Same check as the workbench's template preview."""
    from prototype.calibrated_camera_geometry import panel_features, register
    features = panel_features(cv2.resize(image, (1920, 1080)), panel)
    matrix, pose = register(features, features)
    return matrix is not None, pose


# Ported verbatim from the workbench (gamestate-explorations prototype/workbench.py), which this
# repository no longer has: the primary event line the workbench gives the observation stage.
def _clip_segment_x(p0, p1, x_lo, x_hi):
    """Clip a 2D line segment to [x_lo, x_hi] in x and [0, 1] in y."""
    x0, y0 = p0
    x1, y1 = p1
    if x0 > x1:
        x0, y0, x1, y1 = x1, y1, x0, y0
    if x1 < x_lo or x0 > x_hi:
        return None
    dx = x1 - x0
    if dx > 1e-12:
        if x0 < x_lo:
            y0 = y0 + (x_lo - x0) * (y1 - y0) / dx
            x0 = x_lo
        if x1 > x_hi:
            y1 = y0 + (x_hi - x0) * (y1 - y0) / (x1 - x0)
            x1 = x_hi
    pts = [
        [float(min(x_hi, max(x_lo, x0))), float(min(1.0, max(0.0, y0)))],
        [float(min(x_hi, max(x_lo, x1))), float(min(1.0, max(0.0, y1)))],
    ]
    return pts if pts[0] != pts[1] else None


def _calibrated_hog_line_normalized(calibration_assets, panel="left", hog_y_m=-6.401, half_width_m=2.375):
    """Project the calibrated hog line endpoints into [0, 1] source-image fractions, clipped to panel."""
    import numpy as np
    x_lo, x_hi = (0.0, 0.5) if panel == "left" else (0.5, 1.0)
    for asset in calibration_assets or []:
        rec = (asset.get("panels") or {}).get(panel)
        if not rec or not rec.get("H_normalized_source_to_local_m"):
            continue
        try:
            H = np.asarray(rec["H_normalized_source_to_local_m"], dtype=float)
            Hinv = np.linalg.inv(H)
            raw_pts = []
            for x_m in (-half_width_m, half_width_m):
                v = Hinv @ np.array([x_m, hog_y_m, 1.0], dtype=float)
                if abs(v[2]) < 1e-12:
                    raise ValueError("singular")
                raw_pts.append(((v[0] / v[2]) / 640.0, (v[1] / v[2]) / 360.0))
            pts = _clip_segment_x(raw_pts[0], raw_pts[1], x_lo, x_hi)
            if pts is not None:
                return pts
        except Exception:
            continue
    return None
