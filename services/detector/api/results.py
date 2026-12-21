"""The pipeline's outputs -> the GUI's Shots and Positions (curling-shot-detector-gui API.md).

Read-only: it reads result/aggregate-rink.json (one event per detected throw candidate) and
result/throws/effects.json (the board before and after each throw) of each sheet's run, and
changes neither. What it reports and what it cannot:

* A shot is one event candidate of the pipeline. time_s / t_cross is the pipeline's hog-line
  crossing: the departure-side crossing when the pipeline observed it, else the event's own
  crossing. No release offset is added (the pipeline does not estimate the release moment).
* confidence: the pipeline gives no calibrated probability for an event, so every shot gets 1.0
  and the GUI's "hide shots below" filter has nothing to act on. pipeline_status says what the
  pipeline found for the shot instead.
* direction: "out" if the stone was delivered from the end of the sheet's gate (end A in the
  GUI's terms), else "in". The end comes from the house of the panel the pipeline says the stone
  departed from (or, failing that, the other panel than the one it arrived in).
* positions: the stones in play on the receiving panel's settled board ("review_proposal" in
  effects.json), in the GUI's house frame: "stones" within 2.5 m of the tee (the API's rule),
  "sheet_stones" all of them, guards included, and "paths" the observed paths of the delivered
  stone and the stones it moved (both extra fields, for the GUI's gamesheets). px is where the calibration
  puts that ice position in the proxy picture (not the detector's box).
"""
import json
import math
from pathlib import Path

PANEL_OF_CAMERA = {"left_split": "left", "right_split": "right"}
READ_RADIUS_M = 2.5


def _panel(seg):
    return seg.get("rink_panel") or PANEL_OF_CAMERA.get(seg.get("camera"))


def _fit_at(fits, assets, panel, t):
    """The house fit of a pipeline panel for the camera segment containing time t."""
    for seg_fits, asset in zip(fits, assets):
        a, b = asset["valid_interval_s"]
        if a <= t < b and panel in seg_fits:
            return seg_fits[panel], asset
    for seg_fits, asset in zip(fits, assets):   # t outside every segment (rounding at the ends)
        if panel in seg_fits:
            last = (seg_fits[panel], asset)
    return last


def _round(x, nd=3):
    return None if x is None else round(float(x), nd)


def _paths(eff, fit):
    """Observed paths of the delivered stone and of the in-play stones it moved, as the pipeline
    kept them (effects.json "paths": [time, x, y] in the receiving panel, from shortly before
    the stone arrived until the board settled), in the GUI's house frame. Gaps stay null."""
    kinds = {eff.get("delivered_tracker_id"): "delivered"}
    for st in eff.get("stones", []):
        if st.get("change") == "moved" and (st.get("in_play_before") or st.get("in_play_after")):
            for tid in (st.get("before_tracker_id"), st.get("after_tracker_id")):
                if tid is not None:
                    kinds.setdefault(tid, "moved")
    colours = {st.get("after_tracker_id"): st.get("colour") for st in eff.get("stones", [])}
    out = []
    for tid, pts in (eff.get("paths") or {}).items():
        tid = int(tid)
        if tid not in kinds:
            continue
        points = []
        for t, x, y in pts:
            if x is None or y is None:
                points.append([_round(t, 2), None, None])
            else:
                gx, gy = fit.gui_from_local([x, y])
                points.append([_round(t, 2), round(gx, 3), round(gy, 3)])
        out.append({"kind": kinds[tid], "colour": colours.get(tid) or (eff.get("delivered_colour") if kinds[tid] == "delivered" else None),
                    "points": points})
    out.sort(key=lambda p: p["kind"] != "delivered")
    return out


def collect(vid, calib, per_sheet, *, duration_s):
    seg0 = calib["segments"][0]
    shots, pos_shots, houses = [], [], []
    for sheet, job_dir, fits, assets in per_sheet:
        job_dir = Path(job_dir)
        agg = json.loads((job_dir / "result" / "aggregate-rink.json").read_text(encoding="utf-8"))
        effects_path = job_dir / "result" / "throws" / "effects.json"
        effects = json.loads(effects_path.read_text(encoding="utf-8")) if effects_path.exists() else {"events": []}
        by_id = {e["event_id"]: e for e in effects.get("events", [])}
        gate_end = next((g["end"] for g in seg0.get("gates", []) if g["sheet"] == sheet), "A")
        for seg_fits, asset in zip(fits, assets):
            for panel, fit in seg_fits.items():
                houses.append({"segment": asset["gui_segment"], "id": fit.house["id"], "sheet": sheet,
                               "end": fit.house["end"], "panel": fit.house["panel"],
                               "start_s": asset["valid_interval_s"][0], "end_s": asset["valid_interval_s"][1],
                               "err_px": round(fit.house_err_px, 2), "rings_m": [1.829, 1.219, 0.61, 0.152],
                               "pipeline_panel": panel})
        for e in agg.get("events", []):
            t_event = float(e["event_prediction"]["crossing_time_s"])
            segs = e.get("segments", [])
            dep = [s for s in segs if s.get("role") == "departure"]
            rec = [s for s in segs if s.get("role") == "receiving"]
            t_dep = None
            if segs and segs[0].get("role") == "departure":
                t_dep = t_event
            elif dep and (dep[0].get("hog_crossing_evidence") or {}).get("crossing_time_s") is not None:
                t_dep = float(dep[0]["hog_crossing_evidence"]["crossing_time_s"])
            t_cross = t_dep if t_dep is not None else t_event
            dep_panel = _panel(dep[0]) if dep else None
            rec_panel = _panel(rec[0]) if rec else None
            if dep_panel is None and rec_panel is not None:
                dep_panel = "left" if rec_panel == "right" else "right"
            from_end, direction_basis = None, "unknown"
            if dep_panel is not None:
                fit, _ = _fit_at(fits, assets, dep_panel, t_cross)
                from_end = fit.house["end"]
                direction_basis = "departure panel" if dep else "opposite of the receiving panel"
            eff = by_id.get(e["candidate_id"]) or {}
            status = ("board_after_throw" if eff.get("status") == "review_proposal" else
                      "linked_across_cameras" if e.get("cross_view_links") else "single_camera")
            shots.append({
                "time_s": round(t_cross, 3), "t_cross": round(t_cross, 3), "confidence": 1.0, "sheet": sheet,
                "direction": "out" if from_end in (None, gate_end) else "in",
                "event_id": e["candidate_id"], "t_event": round(t_event, 3),
                "delivered_from": from_end, "direction_basis": direction_basis,
                "pipeline_status": status, "colour": e.get("colour") if isinstance(e.get("colour"), str) else None,
                "_eff": eff, "_fits": (fits, assets)})
    shots.sort(key=lambda s: (s["time_s"], s["sheet"]))
    for i, s in enumerate(shots):
        s["shot_idx"] = i
        eff, (fits, assets) = s.pop("_eff"), s.pop("_fits")
        if eff.get("status") == "review_proposal":
            settle = eff["settle_interval_s"]
            fit, _ = _fit_at(fits, assets, eff["panel"], settle[0])
            sheet_stones = []     # every stone in play, hog line to back of the house (gamesheets)
            for st in eff.get("stones", []):
                if not st.get("in_play_after") or st.get("after_m") is None:
                    continue
                x, y = fit.gui_from_local(st["after_m"])
                r = math.hypot(x, y)
                try:
                    px = [round(v, 1) for v in fit.proxy_from_local(st["after_m"])]
                except ValueError:
                    px = None
                sheet_stones.append({"x_m": round(x, 3), "y_m": round(y, 3), "r_m": round(r, 3),
                                     "in_house": bool(st.get("touches_house_after")), "conf": None,
                                     "colour": st.get("colour"), "change": st.get("change"), "px": px})
            sheet_stones.sort(key=lambda st: st["r_m"])
            stones = [st for st in sheet_stones if st["r_m"] <= READ_RADIUS_M]
            pos_shots.append({"shot_idx": i, "sheet": s["sheet"], "direction": s["direction"],
                              "t_cross": s["t_cross"], "t_release": s["time_s"], "house": fit.house["id"],
                              "end": fit.house["end"], "status": "settled", "t_settle": _round(settle[0]),
                              "settle_interval_s": [_round(settle[0]), _round(settle[1])], "samples": None,
                              "stones": stones, "sheet_stones": sheet_stones, "paths": _paths(eff, fit),
                              "event_id": s["event_id"]})
        else:
            fit = None
            rec_panel = eff.get("panel")
            if rec_panel:
                fit, _ = _fit_at(fits, assets, rec_panel, s["t_cross"])
            pos_shots.append({"shot_idx": i, "sheet": s["sheet"], "direction": s["direction"], "t_cross": s["t_cross"],
                              "t_release": s["time_s"], "house": fit.house["id"] if fit else None,
                              "end": fit.house["end"] if fit else None, "status": "unsettled", "t_settle": None,
                              "samples": None, "stones": [], "event_id": s["event_id"],
                              "reason": eff.get("reason") or "no board reading for this throw"})
    shots_doc = {"id": vid, "duration_s": duration_s, "shots": shots,
                 "detector": "gamestate-explorations left/right pipeline (prototype/), development",
                 "notes": "confidence is a placeholder (1.0): the pipeline gives no calibrated probability. time_s is "
                          "the observed hog-line crossing, not an estimated release."}
    positions_doc = {"video": vid, "houses": houses, "shots": pos_shots, "ends": []}
    return shots_doc, positions_doc
