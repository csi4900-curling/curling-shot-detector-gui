"""Workbench result files -> the GUI's Results (apps/gui/MODES_API.md).

Reads what the pipeline's `boards` and `report` stages write in a job's `result/` folder:
`throws/effects.json` (per-throw before/after boards, observed paths, points lying, match
context), `score-and-rocks.json` (inferred ends and provisional board scores) and
`summary.json`. Older or imported results with only `boards/states.json` give events without
board detail. Nothing here computes or validates anything: values are passed on with their
status, and `confidence` is null because the pipeline reports no calibrated probability.
"""
import json
from pathlib import Path

MAX_PATH_POINTS = 160


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def has_results(job_dir):
    result = Path(job_dir) / "result"
    return (result / "throws/effects.json").is_file() or (result / "boards/states.json").is_file()


def _thin(points):
    if len(points) <= MAX_PATH_POINTS:
        return points
    step = (len(points) - 1) / (MAX_PATH_POINTS - 1)
    return [points[round(i * step)] for i in range(MAX_PATH_POINTS)]


def _xy(value):
    if isinstance(value, (list, tuple)) and len(value) >= 2 and all(isinstance(v, (int, float)) for v in value[:2]):
        return [round(float(value[0]), 3), round(float(value[1]), 3)]
    return None


def _event_from_effect(e, g2t, dims, start_floor):
    ctx = e.get("match_context") or {}
    colour = ctx.get("colour") or e.get("delivered_colour")
    team = ctx.get("team") or g2t.get(colour)
    crossing = e["crossing_time_s"]
    arrival = e.get("arrival_time_s")
    settle = e.get("settle_interval_s")
    points = (e.get("points_lying_after") or {})
    by_group = points.get("conditional_points_by_group")
    stones = e.get("stones") or []
    paths = []
    for key, rows in (e.get("paths") or {}).items():
        pts = [[round(r[0], 3), round(r[1], 3), round(r[2], 3)] for r in rows
               if isinstance(r, (list, tuple)) and len(r) >= 3 and r[1] is not None and r[2] is not None]
        paths.append({"id": str(key), "delivered": str(key) == str(e.get("delivered_tracker_id")),
                      "points": _thin(pts), "gaps": sum(1 for r in rows if r[1] is None)})
    hog = (dims.get("hog_y_by_panel_m") or {}).get(e.get("panel"))
    detail = {
        "event_id": e["event_id"],
        "status": e.get("status", "unresolved"),
        "reason": e.get("reason"),
        "crossing_time_s": crossing,
        "arrival_time_s": arrival,
        "settle_interval_s": settle,
        "panel": e.get("panel"),
        "hog_y_m": hog,
        "dimensions": {k: dims.get(k) for k in ("house_radius_m", "stone_radius_m", "sheet_half_width_m")},
        "delivered": {"tracker_id": e.get("delivered_tracker_id"), "colour": colour, "team": team},
        "paths": paths,
        "before": [{"id": s.get("before_tracker_id"), "x": p[0], "y": p[1], "colour": s.get("colour")}
                   for s in stones if s.get("in_play_before") and (p := _xy(s.get("before_m")))],
        "after": [{"id": s.get("after_tracker_id"), "x": p[0], "y": p[1], "colour": s.get("colour"),
                   "change": s.get("change")}
                  for s in stones if s.get("in_play_after") and (p := _xy(s.get("after_m")))],
        "changes": e.get("counts"),
        "points_lying": ({g2t.get(g, g): v for g, v in by_group.items()} if isinstance(by_group, dict) else None),
        "points_status": points.get("status", "unavailable"),
        "end_index": ctx.get("end_index"),
        "throw_in_end": ctx.get("throw_in_end"),
        "direction": ctx.get("direction"),
        "rock_pair": ctx.get("rock_pair"),
        "kinematics": ctx.get("kinematics"),
        "limitations": e.get("limitations") or [],
    }
    rev = e.get("revolutions")
    if isinstance(rev, dict):
        detail["revolutions"] = {k: rev[k] for k in ("status", "estimate", "spin_rate_hz", "revolutions") if k in rev}
    start = min(crossing, arrival if arrival is not None else crossing) - 2.0
    return {
        "time_s": round(max(start_floor, start), 3),
        "end_s": round(settle[1], 3) if settle else (round(arrival + 4.0, 3) if arrival is not None else None),
        "colour": colour, "team": team, "detail": detail,
    }


def _label(n, item):
    who = item["colour"] or ""
    if item["team"] and item["team"] != item["colour"]:
        who = f"{who} ({item['team']})" if who else item["team"]
    label = f"Throw {n}" + (f" · {who}" if who else "")
    if item["detail"]["status"] == "unresolved":
        label += " · board unresolved"
    return label


def build(v, duration_s, job, job_dir, link_prefix):
    """Results for video id `v` from a finished job; None when the job has no result files."""
    job_dir = Path(job_dir)
    result = job_dir / "result"
    effects = _read(result / "throws/effects.json")
    floor = max(0.0, float(job.get("start_s") or 0.0))
    items = []
    if effects and isinstance(effects.get("events"), list):
        g2t = effects.get("group_to_team") or {}
        dims = effects.get("dimensions") or {}
        for e in sorted(effects["events"], key=lambda x: x["crossing_time_s"]):
            items.append(_event_from_effect(e, g2t, dims, floor))
    else:
        states = _read(result / "boards/states.json")
        if not states or not isinstance(states.get("events"), list):
            return None
        scores = {s.get("event_id"): s for s in (states.get("detected_throw_scoring") or {}).get("history", [])}
        for e in sorted(states["events"], key=lambda x: x["crossing_time_s"]):
            proposal = e.get("proposal") or {}
            items.append({"time_s": round(max(floor, e["crossing_time_s"] - 2.0), 3), "end_s": None,
                          "colour": None, "team": None,
                          "detail": {"event_id": e.get("event_id"), "status": proposal.get("status", "unresolved"),
                                     "crossing_time_s": e["crossing_time_s"], "paths": [], "before": [], "after": [],
                                     "points_lying": (scores.get(e.get("event_id")) or {}).get("estimated_points"),
                                     "points_status": (scores.get(e.get("event_id")) or {}).get("status", "unavailable"),
                                     "limitations": []}})
    events = [{"idx": i, "time_s": it["time_s"], "end_s": it["end_s"], "label": _label(i + 1, it),
               "confidence": None, "kind": "throw", "detail": it["detail"]} for i, it in enumerate(items)]

    summary_file = _read(result / "summary.json") or {}
    score = _read(result / "score-and-rocks.json") or {}
    ss = score.get("summary") or summary_file.get("score_and_rocks_summary") or {}
    summary = {
        "job_id": job.get("id"),
        "interval_s": [job.get("start_s"), job.get("end_s")],
        "fake": bool(summary_file.get("fake") or job.get("fake")),
        "development": True,
        "teams": score.get("teams"),
        "group_to_team": score.get("group_to_team") or (effects or {}).get("group_to_team"),
        "ends": [{"end_index": e.get("end_index"), "direction": e.get("direction"),
                  "throws": e.get("detected_throws"), "event_ids": e.get("event_ids"),
                  "end_score": e.get("provisional_end_score_from_board"),
                  "running_total": e.get("provisional_running_total_from_board"),
                  "score_status": e.get("score_status")} for e in score.get("ends") or []],
        "final_total": ss.get("provisional_final_total_from_board"),
        "score_status": ss.get("score_status"),
        "detected_throws": len(events),
        "post_throw_proposals": summary_file.get("post_throw_proposals"),
        "unresolved": summary_file.get("throws_without_board_change"),
        "trajectory_status": summary_file.get("trajectory_status"),
        "calibration_status": (summary_file.get("calibration") or {}).get("status"),
        "message": job.get("message"),
        "scope": "Development pipeline: counts describe available outputs, not verified accuracy. "
                 "Scores are provisional board readings, not official totals; stone identity is provisional.",
    }
    links = []
    for rel, label in [("index.html", "Workbench result pages"), ("throws/index.html", "Workbench throws viewer"),
                       ("summary.json", "Result summary (JSON)"), ("score-and-rocks.json", "Ends and scores (JSON)")]:
        if (result / rel).is_file():
            links.append({"label": label, "href": f"{link_prefix}{rel}"})
    return {"id": v, "mode": "single", "duration_s": duration_s, "events": events, "summary": summary, "links": links}
