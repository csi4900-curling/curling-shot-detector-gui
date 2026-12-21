"""Build an explicit observed/inferred/unknown state timeline from saved evidence.

The scoreboard's active-end marker is often unreadable. This module does not
pretend otherwise: it carries a recent past observed marker when available.
Event counts supply only a relative hypothesis; they do not identify the first
end of a partial recording. House stone counts are detections, not a score, and team/colour is
unknown.

No later observation is used as an earlier state. No state is filled across a
missing board sample.
"""

import argparse
import json
import math
from bisect import bisect_left, bisect_right
from pathlib import Path

HOUSE_RADIUS_M = 1.829
STONE_RADIUS_M = 0.139
END_SIZE = 16
DEFAULT_END_TOLERANCE_S = 25.0

UNREGISTERED_STATUSES = {
    "alignment_unverified",
    "geometry_skipped_inactive_interval",
    "calibration_required",
    "panel_frozen",
    "calibration_pose_unverified",
}
REGISTERED_STATUSES = {
    "source_calibration_registered",
    "source_calibration_pose_supported",
    "registered",
    "fixture",
}


def infer_end(event_times, time_s, end_size=END_SIZE):
    """End containing the latest detected delivery at ``time_s``.

    Assumes a fixed 16-delivery end and that the event list has no misses or
    extras. This is an inference, not an observed game state.
    """
    if not isinstance(end_size, int) or end_size <= 0:
        raise ValueError('Positive integer deliveries per end required')
    before = bisect_left(event_times, time_s)
    return {
        "current_end": max(bisect_right(event_times, time_s) - 1, 0) // end_size + 1,
        "deliveries_before": before,
        "status": "inferred_from_delivery_sequence",
        "assumptions": [
            f"{end_size} deliveries per end",
            "no missing or extra line-crossing events",
            "the event list is chronological",
            "sequence index is relative; the first event need not be in game end 1",
        ],
    }


def _row_end_marker(row, evidence_by_time=None):
    if row.get("current_end") is not None:
        return row["current_end"], row.get("current_end_status")
    if row.get("displayed_end") is not None:
        return (
            row["displayed_end"],
            row.get("displayed_end_status") or row.get("current_end_status"),
        )
    if evidence_by_time and row["time_s"] in evidence_by_time:
        ev = evidence_by_time[row["time_s"]]
        if ev.get("current_end") is not None:
            return ev["current_end"], ev.get("current_end_status")
    return None, None


def observed_end(score_rows, time_s, tolerance_s=DEFAULT_END_TOLERANCE_S, *, end_evidence=None):
    evidence_by_time = (
        {
            ev["time_s"]: ev
            for ev in end_evidence
            if ev.get("current_end") is not None
        }
        if end_evidence
        else {}
    )
    seen_times = {row["time_s"] for row in score_rows}
    candidates = list(score_rows)
    if end_evidence:
        for ev in end_evidence:
            if ev["time_s"] not in seen_times:
                candidates.append(ev)
    past = [row for row in candidates if row["time_s"] <= time_s]
    if not past:
        return None
    best = max(past, key=lambda row: row["time_s"])
    if abs(best["time_s"] - time_s) > tolerance_s:
        return None
    end_value, marker_status = _row_end_marker(best, evidence_by_time)
    if end_value is None:
        return None
    return {
        "current_end": end_value,
        "status": "observed_scoreboard_active_end_marker",
        "observation_time_s": best["time_s"],
        "age_s": time_s - best["time_s"],
        "marker_status": marker_status,
    }


def parse_end_evidence(score_rows, team_labels=("CAN", "SWE")):
    """Parse readable per-end cells once; empty results stay unknown."""
    try:
        from prototype.score_grid import parse_end_cells
    except ImportError:
        return []
    evidence = []
    for row in score_rows:
        parsed = parse_end_cells(row.get("tokens") or [], list(team_labels))
        readable = {end: cells for end, cells in parsed["end_score_cells"].items()
                    if any((cells.get(team) or {}).get("value") is not None
                           for team in team_labels)}
        if parsed.get("current_end") is not None or readable:
            evidence.append({
                "time_s": row["time_s"],
                "current_end": parsed.get("current_end"),
                "current_end_status": parsed.get("current_end_status"),
                "readable_end_cells": readable,
            })
    return evidence


def _append_role(history, t, role):
    if history and history[-1][0] == t:
        history.pop()
    if history and history[-1][1] == role:
        return
    history.append((t, role))


def role_timeline(events):
    rows = []
    for event in events:
        t = event["event_prediction"]["crossing_time_s"]
        directions = set()
        for segment in event["segments"]:
            role = segment.get("role")
            panel = segment.get("rink_panel") or (
                "left" if str(segment.get("camera", "")).startswith("left") else "right"
            )
            if role in ("departure", "receiving") and panel in ("left", "right"):
                left_role = role if panel == "left" else (
                    "receiving" if role == "departure" else "departure"
                )
                directions.add(left_role)
        if len(directions) == 1:
            left_role = next(iter(directions))
            right_role = "receiving" if left_role == "departure" else "departure"
            rows.append((t, left_role, right_role))
    rows.sort(key=lambda item: item[0])
    by_panel = {"left": [], "right": []}
    for t, left_role, right_role in rows:
        _append_role(by_panel["left"], t, left_role)
        _append_role(by_panel["right"], t, right_role)
    return by_panel


def role_at(timeline, panel, time_s):
    history = timeline.get(panel) or []
    if not history:
        return None
    chosen = None
    for t, role in history:
        if t <= time_s:
            chosen = role
        else:
            break
    return chosen


def house_count(row, panel, *, house_radius_m=HOUSE_RADIUS_M, stone_radius_m=STONE_RADIUS_M):
    board = (row.get("boards") or {}).get(panel) or {}
    reg = board.get("registration") or {}
    reg_status = reg.get("status")
    has_h = board.get("homography_normalized_pixels_to_local_metres") is not None
    is_registered = (
        has_h
        and reg_status not in UNREGISTERED_STATUSES
        and (
            reg_status is None
            or reg_status in REGISTERED_STATUSES
            or "registered" in str(reg_status)
            or "supported" in str(reg_status)
        )
    )
    if not is_registered:
        return {
            "panel": panel,
            "projected_stones": None,
            "detected_stones_in_house": None,
            "team_breakdown": None,
            "colour_breakdown": None,
            "status": "registration_unavailable",
            "registration_status": reg_status,
            "limitations": [
                "Board registration or homography is unavailable at this frame; stone count is unknown rather than zero.",
            ],
        }
    positions = [stone.get("height_adjusted_local_m")
                 for stone in board.get("stones", [])]
    positions = [p for p in positions if p is not None]
    in_house = [
        p for p in positions
        if math.hypot(p[0], p[1]) <= house_radius_m + stone_radius_m
    ]
    return {
        "panel": panel,
        "projected_stones": len(positions),
        "detected_stones_in_house": len(in_house),
        "team_breakdown": None,
        "colour_breakdown": None,
        "status": "detected_stones_not_a_score",
        "house_radius_m": house_radius_m,
        "stone_radius_m": stone_radius_m,
        "limitations": [
            "Body-box centres, not verified stone centres.",
            "Occluded or missed stones are absent.",
            "Team and colour are not inferred.",
        ],
    }


def build(events_path, match_observations_path, score_observations_path,
          *, aggregate_rink_path=None, sample_hz=1.0, end_size=END_SIZE,
          team_labels=("CAN", "SWE"), tolerance_s=DEFAULT_END_TOLERANCE_S,
          house_radius_m=HOUSE_RADIUS_M, stone_radius_m=STONE_RADIUS_M):
    events = json.loads(Path(events_path).read_text())
    event_list = events.get("events") or []
    if aggregate_rink_path is not None:
        aggregate = json.loads(Path(aggregate_rink_path).read_text())
        agg_events = aggregate.get("events") or []
        event_times = sorted(
            e["event_prediction"]["crossing_time_s"]
            for e in agg_events
            if isinstance(e.get("event_prediction"), dict)
            and e["event_prediction"].get("crossing_time_s") is not None
        )
        timeline = role_timeline(agg_events)
    else:
        event_times = sorted(event["crossing_time_s"] for event in event_list)
        # Fallback only: direction is a line-crossing direction, not a
        # verified camera role. Prefer the enriched aggregate.
        fallback = []
        for event in event_list:
            fallback.append({
                "event_prediction": event,
                "segments": [{
                    "role": "departure" if event.get("direction") == "negative" else "receiving",
                    "rink_panel": "left" if event["crossing_point_normalized"][0] < 0.5 else "right",
                    "camera": "left_split" if event["crossing_point_normalized"][0] < 0.5 else "right_split",
                }],
            })
        timeline = role_timeline(fallback)
    score_rows = []
    with Path(score_observations_path).open() as stream:
        for line in stream:
            try:
                score_rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    end_evidence = parse_end_evidence(score_rows, team_labels)
    evidence_by_time = {
        ev["time_s"]: ev for ev in end_evidence if ev.get("current_end") is not None
    }
    observed_markers = [
        row for row in score_rows
        if _row_end_marker(row, evidence_by_time)[0] is not None
    ]
    samples = []
    last_t = None
    last_known_end = None
    transitions = []
    with Path(match_observations_path).open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = row["time_s"]
            if last_t is not None and t - last_t < 1.0 / sample_hz - 1e-9:
                continue
            last_t = t
            inferred = infer_end(event_times, t, end_size=end_size)
            observed = observed_end(
                score_rows, t, tolerance_s=tolerance_s, end_evidence=end_evidence
            )
            receiving_panel = None
            for panel in ("left", "right"):
                if role_at(timeline, panel, t) == "receiving":
                    receiving_panel = panel
            houses = {
                panel: house_count(
                    row, panel, house_radius_m=house_radius_m, stone_radius_m=stone_radius_m
                )
                for panel in ("left", "right")
            }
            house = houses[receiving_panel] if receiving_panel else {
                "panel": None, "projected_stones": None,
                "detected_stones_in_house": None, "team_breakdown": None,
                "colour_breakdown": None, "status": "no_receiving_role_at_time",
            }
            totals = row.get("last_observed_totals") or {}
            sample = {
                "t": t,
                "current_end": observed["current_end"] if observed else None,
                "current_end_status": observed["status"] if observed else 'unknown_absolute_end',
                "relative_end_hypothesis": inferred,
                "observed_marker": observed,
                "deliveries_before": inferred["deliveries_before"],
                "house": house,
                "houses": houses,
                "last_observed_totals": {
                    team: {"value": payload.get("value"),
                           "age_s": payload.get("age_s"),
                           "observed_at_s": payload.get("observed_at_s")}
                    for team, payload in totals.items()},
                "confirmed_end_score": None,
                "current_points_score": None,
                "provenance": {
                    "end": "observed_marker" if observed else "unknown_sequence_origin_and_unverified_delivery_completeness",
                    "house": house.get("status"),
                    "totals": "raw OCR totals with age" if totals else "unknown",
                    "end_score": "unreadable_or_not_extracted",
                },
            }
            if sample["current_end"] is not None:
                if last_known_end is not None and sample["current_end"] != last_known_end:
                    transitions.append({"time_s": t,
                                        "from_end": last_known_end,
                                        "to_end": sample["current_end"],
                                        "status": sample["current_end_status"]})
                last_known_end = sample["current_end"]
            samples.append(sample)
    summary = {
        "samples": len(samples),
        "sample_hz": sample_hz,
        "observed_marker_samples": sum(
            1 for sample in samples
            if sample["current_end_status"].startswith("observed")),
        "inferred_end_samples": sum(
            1 for sample in samples
            if sample["current_end_status"].startswith("inferred")
            or (
                sample["current_end"] is None
                and (sample.get("relative_end_hypothesis") or {})
                .get("status", "")
                .startswith("inferred")
            )),
        "unknown_absolute_end_samples": sum(sample['current_end'] is None for sample in samples),
        "end_transitions": transitions,
        "interpretable_end_evidence_rows": len(end_evidence),
        "observed_markers_in_score_stream": len(observed_markers),
        "house_count_min": min(
            (sample["house"]["detected_stones_in_house"] for sample in samples
             if sample["house"].get("detected_stones_in_house") is not None),
            default=None),
        "house_count_max": max(
            (sample["house"]["detected_stones_in_house"] for sample in samples
             if sample["house"].get("detected_stones_in_house") is not None),
            default=None),
        "end_size_assumption": end_size,
        "confirmed_end_scores_available": 0,
        "current_points_score_available": 0,
        "notes": [
            "Absolute game end stays unknown without a recent past readable scoreboard marker.",
            "Relative end hypotheses assume complete delivery counts and are not promoted to absolute game state.",
            "House counts are detections, not a score; team and colour are unknown.",
        ],
    }
    return {
        "schema_version": "state-evidence-development-v1",
        "team_labels": list(team_labels),
        "source_interval_s": events.get("source_interval_s"),
        "samples": samples,
        "summary": summary,
        "provenance": {
            "events": str(Path(events_path).resolve()),
            "match_observations": str(Path(match_observations_path).resolve()),
            "score_observations": str(Path(score_observations_path).resolve()),
            "end_evidence": end_evidence,
            "physical_identity_verified": False,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--match-observations", type=Path, required=True)
    parser.add_argument("--score-observations", type=Path, required=True)
    parser.add_argument("--aggregate-rink", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-hz", type=float, default=1.0)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists; preserve the previous run")
    result = build(args.events, args.match_observations,
                   args.score_observations,
                   aggregate_rink_path=args.aggregate_rink,
                   sample_hz=args.sample_hz)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
