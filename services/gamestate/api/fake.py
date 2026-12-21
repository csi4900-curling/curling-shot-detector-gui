"""Fake pipeline: the workbench's five stages without models, for demos and tests.

It runs in place of `Workbench.execute` when the service starts with `--fake` (or
CSD_FAKE_PIPELINE=1). Each stage takes a moment, can be cancelled, and writes a log; the
last one writes result files in the real pipeline's layout (`result/throws/effects.json`,
`result/score-and-rocks.json`, `result/summary.json`, `result/index.html`) from a small
built-in example spread over the analysed interval. Nothing is computed from the video,
and every file says so (`"fake": true`).
"""
import json
import math
from pathlib import Path
import random
import time

from prototype.workbench import write

STAGES = [
    ("observations", "Detecting and tracking stones"),
    ("stone_colours", "Classifying colours of all tracked stones"),
    ("trajectories", "Building trajectory views"),
    ("boards", "Building synchronized board state"),
    ("report", "Preparing report"),
]
HOUSE_R, STONE_R, HALF_WIDTH, HOG = 1.829, 0.139, 2.375, 6.401
NOTE = "FAKE PIPELINE: built-in example, not computed from this video."


def execute(app, identifier):
    output = app.data / "jobs" / identifier
    spec = json.loads((output / "spec.json").read_text())
    with app.lock:
        if identifier in app.cancelled:
            app.update(identifier, state="cancelled", message="Cancelled before processing")
            return
    started = time.time()
    record = []
    try:
        for name, message in STAGES:
            _check(app, identifier)
            app.update(identifier, state="running", stage=name, message=message, started_at=started, stages=record)
            stage = {"stage": name, "command": ["fake", name], "started_at": time.time(), "state": "running"}
            record.append(stage)
            write(output / "stages.json", record)
            with (output / (name + ".log")).open("w") as log:
                log.write(f"{NOTE}\n{name}: started\n")
                steps = 8
                for i in range(steps):
                    _check(app, identifier)
                    time.sleep(app.fake_stage_s / steps)
                    write(output / "fake-progress.json", {"stage": name, "fraction": (i + 1) / steps})
                    if name == "observations":
                        (output / "observations").mkdir(exist_ok=True)
                        now = spec["start_s"] + (spec["end_s"] - spec["start_s"]) * (i + 1) / steps
                        write(output / "observations/progress.json",
                              {"status": "running", "phase": "detection", "source_time_s": now, "fake": True})
                    log.write(f"{name}: {100 * (i + 1) // steps}%\n")
                    log.flush()
                if name == "observations":
                    write(output / "observations/events.json",
                          {"status": "development_complete_event_stage", "fake": True, "events": [],
                           "source_sha256": spec["source_sha256"], "source_interval_s": [spec["start_s"], spec["end_s"]]})
                if name == "report":
                    summary = write_results(output, spec)
                log.write(f"{name}: done\n")
            stage.update(state="done", exit_code=0, wall_s=time.time() - stage["started_at"])
            write(output / "stages.json", record)
        app.update(identifier, state="done", stage=None, stages=record, wall_s=time.time() - started,
                   message="Processing finished (fake pipeline: built-in example, not results from this video)",
                   result_url=app.file_url(output / "result/index.html"), summary=summary, fake=True)
    except InterruptedError as exc:
        _end(app, identifier, output, record, started, "cancelled", str(exc))
    except Exception as exc:  # noqa: BLE001 - the job records any failure, as Workbench.execute does
        _end(app, identifier, output, record, started, "failed", f"{type(exc).__name__}: {exc}")


def _check(app, identifier):
    with app.lock:
        if identifier in app.cancelled:
            raise InterruptedError("Cancelled")


def _end(app, identifier, output, record, started, state, message):
    for stage in record:
        if stage["state"] == "running":
            stage.update(state="failed", exit_code=None, wall_s=time.time() - stage["started_at"])
    write(output / "stages.json", record)
    app.update(identifier, state=state, message=message, stages=record, wall_s=time.time() - started)


def _points(board, groups):
    """Points lying: stones of the closest colour nearer the tee than any of the other colour."""
    inside = sorted((math.hypot(*s["position_m"]), s["group"]) for s in board
                    if math.hypot(*s["position_m"]) - STONE_R <= HOUSE_R)
    points = {g: 0 for g in groups}
    if inside:
        lead = inside[0][1]
        for _, group in inside:
            if group != lead:
                break
            points[lead] += 1
    return points


def example(start, end, teams, seed):
    """Six throws over two ends, with paths, before/after boards, points and one unresolved throw."""
    rng = random.Random(seed)
    group_to_team = {"red": teams[0], "yellow": teams[1]}
    n = 6
    gap = (end - start) / (n + 1)
    events, ends, throws = [], [], []
    boards = {1: [], 2: []}
    running = {t: 0 for t in teams}
    tracker = 100
    for i in range(n):
        end_index = 1 if i < 4 else 2
        panel = "right" if end_index == 1 else "left"
        sign = 1 if panel == "right" else -1
        colour = "red" if i % 2 == 0 else "yellow"
        crossing = start + gap * (i + 1)
        arrival = crossing + 0.15 * gap
        settle = [crossing + 0.5 * gap, crossing + 0.7 * gap]
        board = boards[end_index]
        before = [dict(s) for s in board]
        final = [rng.uniform(-0.9, 0.9), sign * rng.uniform(-1.2, 2.5)]
        knocked = None
        if i == 3 and board:  # a take-out: the delivered stone removes the nearest stone of the other colour
            target = min((s for s in board if s["group"] != colour), default=None,
                         key=lambda s: math.hypot(*s["position_m"]))
            if target:
                final = [target["position_m"][0] * 0.6, target["position_m"][1] * 0.6]
                knocked = target
        tracker += 1
        curl = rng.choice([-1, 1]) * rng.uniform(0.3, 0.7)
        t0, t1 = crossing - 0.05 * gap, settle[0]
        path = []
        for k in range(41):
            u = k / 40
            s = 1 - (1 - u) ** 2  # decelerating
            y0 = sign * (HOG + 0.5)
            x = final[0] + curl * (1 - s) ** 1.5
            path.append([round(t0 + (t1 - t0) * u, 3), round(x, 3), round(y0 + (final[1] - y0) * s, 3)])
        path[-1][1:] = [round(final[0], 3), round(final[1], 3)]
        paths = {str(tracker): path}
        stones = [{"before_tracker_id": s["id"], "after_tracker_id": s["id"], "change": "unchanged",
                   "before_m": s["position_m"], "after_m": s["position_m"], "in_play_before": True,
                   "in_play_after": True, "touches_house_after": math.hypot(*s["position_m"]) - STONE_R <= HOUSE_R,
                   "colour": s["group"]} for s in board if s is not knocked]
        if knocked:
            out = [knocked["position_m"][0] + 1.2, -sign * 3.2]
            paths[str(knocked["id"])] = [[round(t0 + (t1 - t0) * (0.6 + 0.4 * u / 10), 3),
                                          round(knocked["position_m"][0] + (out[0] - knocked["position_m"][0]) * u / 10, 3),
                                          round(knocked["position_m"][1] + (out[1] - knocked["position_m"][1]) * u / 10, 3)]
                                         for u in range(11)]
            stones.append({"before_tracker_id": knocked["id"], "after_tracker_id": None, "change": "left_view_or_lost",
                           "before_m": knocked["position_m"], "after_m": None, "in_play_before": True,
                           "in_play_after": False, "colour": knocked["group"]})
            board.remove(knocked)
        new = {"id": tracker, "position_m": [round(final[0], 3), round(final[1], 3)], "group": colour}
        board.append(new)
        stones.append({"before_tracker_id": None, "after_tracker_id": tracker, "change": "delivered",
                       "before_m": None, "after_m": new["position_m"], "in_play_before": None, "in_play_after": True,
                       "touches_house_after": math.hypot(*final) - STONE_R <= HOUSE_R, "colour": colour})
        points = _points(board, ["red", "yellow"])
        context = {"end_index": end_index, "throw_in_end": i + 1 if end_index == 1 else i - 3,
                   "direction": "toward_right_house" if panel == "right" else "toward_left_house",
                   "team": group_to_team[colour], "colour": colour,
                   "rock_pair": "1-2" if (i % 4) < 2 else "3-4",
                   "kinematics": {"receiving_mean_speed_m_s": round(rng.uniform(1.2, 2.4), 2),
                                  "lateral_curl_m": round(curl, 3)}}
        event = {"event_id": f"L{i + 1:05d}", "crossing_time_s": round(crossing, 3)}
        if i == 1:  # like the development run's throw 2: two receiving candidates, no board result
            event.update(status="unresolved", reason="missing_or_ambiguous_receiving_segment", match_context=context)
        else:
            event.update(
                status="review_proposal", panel=panel, delivered_tracker_id=tracker, delivered_colour=colour,
                arrival_time_s=round(arrival, 3), settle_interval_s=[round(x, 3) for x in settle],
                before_window_s=[round(arrival - 3, 3), round(arrival - 0.5, 3)], stones=stones, paths=paths,
                counts={k: sum(s["change"] == k for s in stones)
                        for k in ["delivered", "moved", "unchanged", "left_view_or_lost", "appeared_unexplained"]},
                in_play={"before": len(before), "after": len(board)},
                points_lying_after={"conditional_points_by_group": points,
                                    "status": "conditional_on_supplied_observations",
                                    "unresolved_observations": [], "overlapping_button_projection": False},
                match_context=context,
                limitations=[NOTE, "Quiet-window proposal is not a verified settled board."])
        events.append(event)
        throws.append({"event_id": event["event_id"], "crossing_time_s": event["crossing_time_s"], **context})
    for end_index in (1, 2):
        members = [e for e, t in zip(events, throws) if t["end_index"] == end_index]
        ids = [e["event_id"] for e in members]
        last = members[-1]
        source = next((e for e in reversed(events) if e["event_id"] in ids and e["status"] == "review_proposal"), None)
        pts = source and source["points_lying_after"]["conditional_points_by_group"]
        end_score = {group_to_team[g]: v for g, v in pts.items()} if pts else None
        for team, v in (end_score or {}).items():
            running[team] += v
        ends.append({"end_index": end_index, "direction": throws[events.index(last)]["direction"],
                     "detected_throws": len(ids), "event_ids": ids,
                     "time_span_s": [members[0]["crossing_time_s"], last["crossing_time_s"]],
                     "provisional_end_score_from_board": end_score,
                     "provisional_board_source_event": source and source["event_id"],
                     "provisional_running_total_from_board": dict(running),
                     "score_status": "provisional_board_and_unverified_ocr"})
    return events, throws, ends, running, group_to_team


def write_results(output, spec):
    output = Path(output)
    result = output / "result"
    (result / "throws").mkdir(parents=True, exist_ok=True)
    teams = json.loads((output / "match.json").read_text()).get("scoreboard_team_labels") or ["Red", "Yellow"]
    events, throws, ends, running, group_to_team = example(
        spec["start_s"], spec["end_s"], teams, spec["source_sha256"])
    resolved = [e for e in events if e["status"] == "review_proposal"]
    effects = {"schema_version": "curling-throw-effect-v1", "development": True, "fake": True, "note": NOTE,
               "source_sha256": spec["source_sha256"], "events": events,
               "dimensions": {"house_radius_m": HOUSE_R, "stone_radius_m": STONE_R, "sheet_half_width_m": HALF_WIDTH,
                              "hog_y_by_panel_m": {"left": -HOG, "right": HOG}},
               "group_to_team": group_to_team,
               "summary": {"candidates": len(events), "with_board_change": len(resolved),
                           "unresolved": [e["event_id"] for e in events if e["status"] == "unresolved"],
                           "physical_identity_verified": False}}
    write(result / "throws/effects.json", effects)
    (result / "throws/effects.js").write_text("window.THROW_EFFECTS=" + json.dumps(effects) + ";\n")
    score = {"schema_version": "curling-match-score-and-rocks-development-v1", "development": True, "fake": True,
             "source_sha256": spec["source_sha256"], "teams": teams, "group_to_team": group_to_team,
             "ends": ends, "throws": throws, "rock_pair_summary": [],
             "summary": {"inferred_ends": len(ends), "total_throws": len(throws),
                         "provisional_final_total_from_board": running, "provisional_final_total_complete": True,
                         "unknown_ends": [], "score_status": "provisional_board_and_unverified_ocr",
                         "official_scoring_verified": False}}
    write(result / "score-and-rocks.json", score)
    summary = {"schema_version": "curling-product-result-v1", "development": True, "fake": True, "note": NOTE,
               "source_sha256": spec["source_sha256"], "event_candidates": len(events),
               "post_throw_proposals": len(resolved),
               "unresolved_post_throw_candidates": len(events) - len(resolved),
               "throws_with_board_change": len(resolved), "throws_without_board_change": effects["summary"]["unresolved"],
               "trajectory_status": "available_with_provisional_identity",
               "calibration": {"status": "registered_observations_available", "origin": "explicit_operator_markings"},
               "score_and_rocks_summary": score["summary"], "physical_identity_verified": False,
               "metric_geometry_accuracy_verified": False, "official_scoring_verified": False,
               "measurement_scope": "Availability counts; accuracy requires timestamped source reviews."}
    write(result / "summary.json", summary)
    rows = "".join(f"<li>{e['event_id']} at {e['crossing_time_s']:.1f} s: {e['status']}</li>" for e in events)
    (result / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Curling results (fake)</title>'
        '<style>body{font:15px system-ui;margin:20px}</style><h1>Match review (fake pipeline)</h1>'
        f"<p>{NOTE}</p><ul>{rows}</ul><p><a href=\"summary.json\">Result summary</a> · "
        '<a href="throws/effects.json">Throw effects (JSON)</a></p>\n')
    return summary
