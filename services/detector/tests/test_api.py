"""Tests of the GUI adapter (api/). The pipeline's own tests are in prototype/tests.

  python -m pytest -q tests prototype/tests
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from api import gui_calibration as gc
from api import results
from prototype.rink_calibration import load_bundle, project
from prototype.rink_template import _matrix

LEFT_CAM = {"camera_x_m": 0.4, "distance_m": 14, "height_m": 5.5, "focal_px": 2600,
            "yaw_deg": 3, "pitch_deg": -4, "roll_deg": 1.5}     # behind a house, hog line beyond it
RIGHT_CAM = {"camera_x_m": -1.2, "distance_m": 40, "height_m": 6.0, "focal_px": 5200,
             "yaw_deg": -2, "pitch_deg": 2, "roll_deg": -1}     # far end, hog line in front of the house


def plane(params, panel):
    return _matrix(params, panel)[0][:, [0, 1, 3]]


def gui_house(params, panel, gui_panel, *, sheet="S1", end="B", noise=0.0, seed=0):
    """A house as the GUI saves it, clicked on a picture made by a known camera. The thrower's
    left/right follow the physical reasoning in HouseFit.gui_from_local."""
    s = -1 if panel == "left" else 1
    r = gc.OUTER_M
    # tee, back, front, thrower's left, thrower's right (panel-local metres)
    world = [[0, 0], [0, -s * r], [0, s * r], [-s * r, 0], [s * r, 0]]
    px = project(plane(params, panel), world) / 3.0
    if (gui_panel == "L") != (panel == "left"):
        px[:, 0] += -320 if panel == "right" else 320
    px += np.random.default_rng(seed).normal(0, noise, px.shape)
    return {"id": f"{gui_panel}-{sheet}-{end}", "sheet": sheet, "end": end, "panel": gui_panel,
            "tee": px[0].tolist(), "pts": px[1:].tolist()}


def gui_gate(params, panel, gui_panel, *, sheet="S1", end="B"):
    s = -1 if panel == "left" else 1
    h = project(plane(params, panel), [[-2.0, s * 6.401], [2.2, s * 6.401]]) / 3.0
    if (gui_panel == "L") != (panel == "left"):
        h[:, 0] += -320 if panel == "right" else 320
    return {"id": f"g-{gui_panel}", "sheet": sheet, "end": end, "hog": h.tolist(), "toward": [0, 0]}


@pytest.mark.parametrize("params,panel,gui_panel", [
    (LEFT_CAM, "left", "L"), (RIGHT_CAM, "right", "R"),     # the pipeline's own layout
    (LEFT_CAM, "left", "R"), (RIGHT_CAM, "right", "L"),     # the GUI training videos' layout (halves swapped)
])
def test_fit_recovers_the_camera(params, panel, gui_panel):
    house = gui_house(params, panel, gui_panel)
    fit = gc.fit_house(house, [gui_gate(params, panel, gui_panel)])
    assert fit.panel == panel and fit.swap == ((gui_panel == "L") != (panel == "left"))
    assert fit.house_err_px < 1e-3 and fit.hog_err_px < 1e-3
    for k, v in params.items():
        assert fit.params[k] == pytest.approx(v, abs=1e-3)
    assert fit.proxy_from_local([0, 0]) == pytest.approx(house["tee"], abs=1e-3)


def test_noisy_clicks_still_fit():
    house = gui_house(RIGHT_CAM, "right", "L", noise=0.7)
    fit = gc.fit_house(house, [gui_gate(RIGHT_CAM, "right", "L")])
    gc.check_fit(fit)
    assert fit.house_err_px < 3


def test_points_off_a_flat_ring_are_refused():
    house = gui_house(LEFT_CAM, "left", "L")
    house["pts"][2][0] += 12     # thrower's left point dragged 12 px sideways
    with pytest.raises(gc.CalibrationError, match="fits the five points only"):
        gc.check_fit(gc.fit_house(house, []))


def test_gui_frame_is_the_thrower_view():
    left = gc.fit_house(gui_house(LEFT_CAM, "left", "L"), [])
    right = gc.fit_house(gui_house(RIGHT_CAM, "right", "R"), [])
    # left panel: the thrower faces the camera; camera-right is the thrower's left, the back line is near
    assert left.gui_from_local([1, 0]) == [-1, 0] and left.gui_from_local([0, 1]) == [0, 1]
    # right panel: camera and thrower look the same way; the back line is far
    assert right.gui_from_local([1, 0]) == [1, 0] and right.gui_from_local([0, -1]) == [0, 1]


@pytest.mark.parametrize("params,panel,gui_panel", [(LEFT_CAM, "left", "R"), (RIGHT_CAM, "right", "L")])
def test_positions_match_the_guis_own_house_homography(params, panel, gui_panel):
    """Where the GUI's 5-point homography (from correctly labelled clicks) puts an ice point is
    where gui_from_local puts the pipeline's local coordinates of the same point."""
    house = gui_house(params, panel, gui_panel)
    fit = gc.fit_house(house, [])
    r = gc.OUTER_M
    G, _ = cv2.findHomography(np.array([house["tee"], *house["pts"]]),
                              np.array([[0, 0], [0, r], [0, -r], [-r, 0], [r, 0]], float))
    for local in ([0.5, 0.3], [-1.1, 0.8], [0.2, -1.5]):
        px = fit.proxy_from_local(local)
        assert project(G, [px])[0] == pytest.approx(fit.gui_from_local(local), abs=1e-3)


def test_same_direction_houses_are_refused():
    calib = {"segments": [{"start_s": 0, "end_s": 100, "gates": [], "houses": [
        gui_house(LEFT_CAM, "left", "L"), gui_house(LEFT_CAM, "left", "R")]}]}
    with pytest.raises(gc.CalibrationError, match="looks the same way|look the same way"):
        gc.build_assets(calib, "S1", source_sha256="x" * 64, video_id="v", interval=[0, 50],
                        frames=lambda *a: {})


def _bundle(tmp_path, gui_left, gui_right):
    """Two camera segments, written as the runner writes them, loaded by the pipeline."""
    left_p, right_p = (LEFT_CAM, "left"), (RIGHT_CAM, "right")
    hl = gui_house(*(left_p if gui_left == "left" else right_p), "L", end="A")
    hr = gui_house(*(left_p if gui_right == "left" else right_p), "R", end="B")
    gates = [gui_gate(*(left_p if gui_left == "left" else right_p), "L", end="A")]
    seg = {"gates": gates, "houses": [hl, hr]}
    calib = {"segments": [{"start_s": 0, "end_s": 30, **seg}, {"start_s": 30, "end_s": 61, **seg}]}
    img = np.zeros((360, 640, 3), np.uint8)
    path = tmp_path / "calibration-frames" / "f.png"
    path.parent.mkdir()
    cv2.imwrite(str(path), img)
    from api.runner import digest
    frame = {"image_path": "calibration-frames/f.png", "image_sha256": digest(path), "time_s": 1.0, "frame_index": None}
    assets, swap, fits = gc.build_assets(calib, "S1", source_sha256="a" * 64, video_id="v", interval=[0, 60],
                                         frames=lambda *a: frame)
    bundle = {"schema_version": "source-calibration-bundle-v1", "source_sha256": "a" * 64,
              "source_interval_s": [0, 60], "calibrations": assets,
              "manual_calibration_explicit": True, "physical_accuracy_verified": False}
    (tmp_path / "camera-calibration.json").write_text(json.dumps(bundle))
    return calib, assets, swap, fits


@pytest.mark.parametrize("gui_left,gui_right,swap", [("left", "right", False), ("right", "left", True)])
def test_bundle_loads_in_the_pipeline(tmp_path, gui_left, gui_right, swap):
    calib, assets, got_swap, fits = _bundle(tmp_path, gui_left, gui_right)
    assert got_swap is swap
    loaded = load_bundle(tmp_path / "camera-calibration.json", "a" * 64, [0, 60])
    assert len(loaded["calibrations"]) == 2
    for asset in loaded["calibrations"]:
        assert set(asset["panels"]) == {"left", "right"}
        assert all(p["projection_scope"] == "operator_template_alignment" for p in asset["panels"].values())
    line = gc._calibrated_hog_line_normalized(assets)
    assert line is not None and all(0 <= p[0] <= 0.5 for p in line)


def test_results_from_pipeline_outputs(tmp_path):
    calib, assets, swap, fits = _bundle(tmp_path, "right", "left")     # the GUI videos' layout
    res = tmp_path / "result"
    (res / "throws").mkdir(parents=True)
    agg = {"events": [
        {"candidate_id": "L00001", "event_prediction": {"crossing_time_s": 12.0},
         "segments": [{"role": "departure", "rink_panel": "right", "camera": "right_split"},
                      {"role": "receiving", "rink_panel": "left", "camera": "left_split",
                       "hog_crossing_evidence": {"crossing_time_s": 22.0}}],
         "cross_view_links": [{}], "colour": "red"},
        {"candidate_id": "M00002", "event_prediction": {"crossing_time_s": 45.0},
         "segments": [{"role": "receiving", "rink_panel": "right", "camera": "right_split"}], "cross_view_links": []}]}
    eff = {"events": [
        {"event_id": "L00001", "status": "review_proposal", "panel": "left", "settle_interval_s": [30.5, 32.5],
         "delivered_tracker_id": 7, "delivered_colour": "red",
         "paths": {"7": [[20.0, 0.1, -5.0], [21.0, None, None], [30.5, 0.3, 0.2]], "9": [[25.0, 4.0, 1.0]]},
         "stones": [{"in_play_after": True, "after_m": [0.3, 0.2], "touches_house_after": True, "colour": "red",
                     "change": "delivered", "after_tracker_id": 7},
                    {"in_play_after": True, "after_m": [0.0, -4.0], "touches_house_after": False},
                    {"in_play_after": False, "after_m": [0.1, 0.1]}]},
        {"event_id": "M00002", "status": "unresolved", "reason": "no_quiet_board_interval_before_next_candidate"}]}
    (res / "aggregate-rink.json").write_text(json.dumps(agg))
    (res / "throws" / "effects.json").write_text(json.dumps(eff))
    shots, pos = results.collect("v", calib, [("S1", tmp_path, fits, assets)], duration_s=60)
    a, b = shots["shots"]
    # GUI left half (gate end A) is the pipeline's right panel after the swap: departing there = from A = "out"
    assert (a["shot_idx"], a["t_cross"], a["direction"], a["delivered_from"]) == (0, 12.0, "out", "A")
    # arriving in the pipeline's right panel (GUI left, end A) = delivered from B = "in"
    assert (b["shot_idx"], b["t_cross"], b["direction"], b["delivered_from"]) == (1, 45.0, "in", "B")
    p0, p1 = pos["shots"]
    assert p0["status"] == "settled" and p0["house"] == "R-S1-B" and p0["t_settle"] == 30.5
    assert len(p0["stones"]) == 1     # the stone 4 m from the tee and the one out of play are not read
    assert [(x["x_m"], x["y_m"]) for x in p0["sheet_stones"]] == [(-0.3, 0.2), (0.0, -4.0)]   # the guard is
    st = p0["stones"][0]
    assert [st["x_m"], st["y_m"]] == [-0.3, 0.2] and st["in_house"] and st["r_m"] == pytest.approx(math.hypot(.3, .2), abs=1e-3)
    # the delivered stone's path, in the same frame; a gap stays a gap; paths of unrelated tracks are left out
    assert p0["paths"] == [{"kind": "delivered", "colour": "red",
                            "points": [[20.0, -0.1, -5.0], [21.0, None, None], [30.5, -0.3, 0.2]]}]
    assert p1["status"] == "unsettled" and p1["stones"] == []
