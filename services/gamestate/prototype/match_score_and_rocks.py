"""End segmentation, running score comparison, and rule-based rock-slot analytics.

Groups throws into ends using sustained direction reversals (left->right vs
right->left), compares provisional end-of-end house points against OCR scoreboard
readings (keeping missing OCR explicitly unknown), and summarizes trajectory
kinematics by Team + Rule-Based Rock Pair (1-2 Lead, 3-4 Second, 5-6 Third,
7-8 Fourth/Skip). Handle numbers are not readable at 1080p split-screen scale;
rock-slot provenance is explicitly recorded as rule-based delivery order.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from prototype.detection_cache import digest

ROCK_PAIRS = (
    (1, 2, '1-2 (Lead)'),
    (3, 4, '3-4 (Second)'),
    (5, 6, '5-6 (Third)'),
    (7, 8, '7-8 (Fourth/Skip)'),
)


def rock_pair_label(team_slot):
    if team_slot is None or team_slot < 1:
        return None
    for lo, hi, label in ROCK_PAIRS:
        if lo <= team_slot <= hi:
            return label
    return f'{team_slot}+ (Extra/Overflow)'


def throw_direction(agg_event, eff_event):
    """Return 'left_to_right', 'right_to_left', or None from observed camera roles."""
    dep_panels = {
        s.get('rink_panel') or {'left_split': 'left', 'right_split': 'right'}[s['camera']]
        for s in agg_event.get('segments', [])
        if s.get('role') == 'departure'
    }
    rec_panels = {
        s.get('rink_panel') or {'left_split': 'left', 'right_split': 'right'}[s['camera']]
        for s in agg_event.get('segments', [])
        if s.get('role') == 'receiving'
    }
    if not rec_panels and eff_event and eff_event.get('panel') in ('left', 'right'):
        rec_panels = {eff_event['panel']}
    if len(dep_panels) > 1 or len(rec_panels) > 1:
        return None
    dep_dir = 'left_to_right' if dep_panels == {'left'} else ('right_to_left' if dep_panels == {'right'} else None)
    rec_dir = 'left_to_right' if rec_panels == {'right'} else ('right_to_left' if rec_panels == {'left'} else None)
    if dep_dir and rec_dir and dep_dir != rec_dir:
        return None
    return dep_dir or rec_dir


def segment_ends(throws, max_throws_per_end=16):
    """Segment chronologically ordered throws into ends using sustained direction reversals."""
    if not throws:
        return []
    # Smooth isolated single-throw direction glitches: a real end reversal
    # persists for at least 2 throws (or is the final throw of the clip).
    dirs = [t['direction'] for t in throws]
    end_idx = 1
    current_dir = next((d for d in dirs if d is not None), None)
    count_in_end = 0
    assigned = []
    for i, item in enumerate(throws):
        d = item['direction']
        if d is not None and current_dir is not None and d != current_dir:
            # Confirm reversal if next known direction also matches d, at end of clip, or end reached max throws.
            future = [x for x in dirs[i + 1:i + 4] if x is not None]
            confirmed = (
                (bool(future) and future[0] == d)
                or (not future and count_in_end >= 4)
                or count_in_end >= max_throws_per_end
            )
            if confirmed:
                end_idx += 1
                current_dir = d
                count_in_end = 0
        elif count_in_end >= max_throws_per_end and item.get('board_status') != 'unresolved':
            end_idx += 1
            count_in_end = 0
            if d is not None:
                current_dir = d
        if item.get('board_status') != 'unresolved':
            count_in_end += 1
        assigned.append(end_idx)
    return assigned


def _throw_kinematics_with_status(agg_event, eff_event):
    """Compute receiving-view speed and lateral curl on continuous bounded calibrated samples."""
    rec_segs = [s for s in agg_event.get('segments', []) if s.get('role') == 'receiving']
    if len(rec_segs) != 1:
        return None, 'missing_or_ambiguous_receiving_segment'
    rec_seg = rec_segs[0]
    pts = [p for p in rec_seg.get('geometry_samples', []) if p.get('rink_position_m') is not None]
    if len(pts) < 4:
        return None, 'insufficient_mapped_samples'

    # Require an explicit bounded travel window (resolved settle interval or quiet board extent).
    stop_t = None
    if eff_event and eff_event.get('status') != 'unresolved' and eff_event.get('settle_interval_s'):
        stop_t = float(eff_event['settle_interval_s'][0])
    elif (agg_event.get('throw_extent') or {}).get('status') == 'quiet_board_proposal':
        ext = agg_event['throw_extent']
        if ext.get('quiet_interval_s'):
            stop_t = float(ext['quiet_interval_s'][0])
        elif ext.get('end_time_s') is not None:
            stop_t = float(ext['end_time_s'])
    if stop_t is None:
        return None, 'unbounded_or_unresolved_throw'

    # Trim lower bound at arrival_time_s to prevent reused tracker IDs from spanning earlier stones.
    if eff_event and eff_event.get('arrival_time_s') is not None:
        start_t = float(eff_event['arrival_time_s'])
        pts = [p for p in pts if p['time_s'] >= start_t - 1e-6]
    pts = [p for p in pts if p['time_s'] <= stop_t + 1e-6]

    # Truncate strictly before any collision-swap timestamp involving this track so derivatives
    # never cross an identity swap.
    truncated_swap = False
    if eff_event and eff_event.get('collision_swaps_repaired'):
        rec_tid = rec_seg.get('tracker_id')
        del_tid = eff_event.get('delivered_tracker_id')
        swap_cut = None
        for sw in eff_event.get('collision_swaps_repaired') or []:
            if sw.get('swap_time_s') is None:
                continue
            tids = sw.get('tracker_ids') or []
            if (rec_tid is None and del_tid is None) or not tids or rec_tid in tids or del_tid in tids:
                st = float(sw['swap_time_s'])
                swap_cut = st if swap_cut is None else min(swap_cut, st)
        if swap_cut is not None:
            before_swap = [p for p in pts if p['time_s'] < swap_cut - 1e-6]
            if len(before_swap) < len(pts):
                truncated_swap = True
            pts = before_swap

    if len(pts) < 4:
        return None, 'insufficient_samples_before_swap_or_settle' if truncated_swap else 'insufficient_bounded_samples'

    # Sort chronologically and enforce continuity: refuse/truncate across sample gaps > 1.0 s.
    pts = sorted(pts, key=lambda p: p['time_s'])
    dedup = [pts[0]]
    for p in pts[1:]:
        if p['time_s'] > dedup[-1]['time_s'] + 1e-9:
            dedup.append(p)
    runs = []
    cur = [dedup[0]]
    for p in dedup[1:]:
        if p['time_s'] - cur[-1]['time_s'] > 1.0 + 1e-6:
            runs.append(cur)
            cur = [p]
        else:
            cur.append(p)
    runs.append(cur)
    truncated_gap = len(runs) > 1
    pts = max(runs, key=len)
    if len(pts) < 4:
        return None, 'sample_gap_exceeds_limit' if truncated_gap else 'insufficient_continuous_samples'

    t0, p0 = pts[0]['time_s'], pts[0]['rink_position_m']
    t1, p1 = pts[-1]['time_s'], pts[-1]['rink_position_m']
    dt = t1 - t0
    if dt <= 0.3:
        return None, 'duration_too_short'
    steps = [pts[i + 1]['time_s'] - pts[i]['time_s'] for i in range(len(pts) - 1)]
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    # Lateral curl: deviation from initial heading vector (first 1.0s) to final position.
    early = [p for p in pts if p['time_s'] <= t0 + 1.0]
    if len(early) < 2:
        early = pts[:2]
    pe = early[-1]['rink_position_m']
    vx, vy = pe[0] - p0[0], pe[1] - p0[1]
    vnorm = math.hypot(vx, vy)
    lateral_m = None
    if vnorm >= 0.3:
        # Signed perpendicular distance from initial velocity ray to final point (metres).
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        lateral_m = (vx * dy - vy * dx) / vnorm
    kin_status = (
        'truncated_before_gap_or_swap'
        if (truncated_gap or truncated_swap)
        else 'computed_on_continuous_calibrated_samples'
    )
    return {
        'receiving_observed_duration_s': round(dt, 2),
        'receiving_path_chord_m': round(dist, 2),
        'receiving_mean_speed_m_s': round(dist / dt, 2),
        'lateral_curl_m': round(lateral_m, 3) if lateral_m is not None else None,
        'mapped_samples': len(pts),
        'sampling_interval_s': round(float(median(steps)), 4),
        'max_sample_step_s': round(float(max(steps)), 4),
        'units': {
            'duration': 's',
            'distance': 'm',
            'speed': 'm/s',
            'lateral_curl': 'm',
            'sampling_interval': 's',
        },
        'position_uncertainty_m': None,
        'position_uncertainty_status': 'unmeasured_inherits_unverified_calibration',
        'truncated_before_collision_swap': truncated_swap,
        'truncated_at_sample_gap': truncated_gap,
        'kinematics_status': kin_status,
    }, kin_status


def throw_kinematics(agg_event, eff_event):
    """Compute receiving-view speed and lateral curl displacement on mapped samples."""
    kin, _ = _throw_kinematics_with_status(agg_event, eff_event)
    return kin


def _ocr_readings(score_obs_path):
    path = Path(score_obs_path)
    if not path.exists():
        return []
    rows = []
    with path.open() as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _ocr_snapshot_after(ocr_rows, after_t, before_t, team_labels):
    """Return latest complete OCR reading (or latest partial if no complete) between after_t and before_t."""
    candidates = [r for r in ocr_rows if after_t <= r['time_s'] <= before_t]
    latest_partial = None
    for r in reversed(candidates):
        totals = {team: (r.get('totals') or {}).get(team, {}).get('value') for team in team_labels}
        if all(v is not None for v in totals.values()):
            return {
                'time_s': r['time_s'],
                'totals': totals,
                'displayed_end': r.get('displayed_end'),
                'status': 'ocr_observed_unverified',
            }
        if latest_partial is None and any(v is not None for v in totals.values()):
            latest_partial = {
                'time_s': r['time_s'],
                'totals': totals,
                'displayed_end': r.get('displayed_end'),
                'status': 'ocr_observed_partial_unverified',
            }
    return latest_partial


def build(*, aggregate, effects, state_config, score_observations=None, revolutions=None, output=None):
    agg = json.loads(Path(aggregate).read_text())
    eff = json.loads(Path(effects).read_text())
    state_cfg = json.loads(Path(state_config).read_text())
    group_to_team = state_cfg.get('group_to_team', {'red': 'RED', 'yellow': 'YELLOW'})
    team_labels = [group_to_team.get('red', 'RED'), group_to_team.get('yellow', 'YELLOW')]

    agg_by_id = {e['candidate_id']: e for e in agg['events']}
    eff_by_id = {e['event_id']: e for e in eff['events']}
    rev_by_id = {}
    if revolutions and Path(revolutions).exists():
        rev_by_id = {e['event_id']: e for e in json.loads(Path(revolutions).read_text()).get('events', [])}
    ocr_rows = _ocr_readings(score_observations) if score_observations else []

    ordered_ids = [e['event_id'] for e in sorted(eff['events'], key=lambda x: x['crossing_time_s'])]
    raw_throws = []
    for eid in ordered_ids:
        ae = agg_by_id.get(eid, {})
        ee = eff_by_id[eid]
        # Prefer delivered stone's unanimous track colour; check ee['delivered_colour'] when the
        # stone exited play; never silently treat a non-unanimous track or fallback as unanimous.
        delivered_colour = None
        colour_provenance = None
        delivered_stone = next((st for st in ee.get('stones', []) if st.get('change') == 'delivered'), None)
        delivered_tid = ee.get('delivered_tracker_id')
        inconsistent_tids = set(ee.get('tracks_with_inconsistent_colour') or [])
        delivered_track_inconsistent = bool(
            (delivered_stone and delivered_stone.get('colour_differs_along_track'))
            or (delivered_tid is not None and delivered_tid in inconsistent_tids)
        )
        if delivered_stone is not None:
            if not delivered_stone.get('colour_differs_along_track') and delivered_stone.get('colour') in ('red', 'yellow'):
                delivered_colour = delivered_stone['colour']
                colour_provenance = 'unanimous_delivered_track'
            elif delivered_stone.get('colour_differs_along_track'):
                if ae.get('colour') in ('red', 'yellow'):
                    delivered_colour = ae['colour']
                    colour_provenance = 'event_colour_fallback_track_non_unanimous'
                elif delivered_stone.get('colour') in ('red', 'yellow'):
                    delivered_colour = delivered_stone['colour']
                    colour_provenance = 'delivered_track_non_unanimous'
                else:
                    colour_provenance = 'non_unanimous_delivered_track_unknown'
            elif ee.get('delivered_colour') in ('red', 'yellow'):
                delivered_colour = ee['delivered_colour']
                colour_provenance = (
                    'effects_delivered_colour_non_unanimous'
                    if delivered_track_inconsistent
                    else 'effects_delivered_colour'
                )
            elif ae.get('colour') in ('red', 'yellow'):
                delivered_colour = ae['colour']
                colour_provenance = 'aggregate_event_colour_fallback'
        else:
            if ee.get('delivered_colour') in ('red', 'yellow'):
                delivered_colour = ee['delivered_colour']
                colour_provenance = (
                    'effects_delivered_colour_non_unanimous'
                    if delivered_track_inconsistent
                    else 'effects_delivered_colour'
                )
            elif ae.get('colour') in ('red', 'yellow'):
                delivered_colour = ae['colour']
                colour_provenance = (
                    'event_colour_fallback_track_non_unanimous'
                    if delivered_track_inconsistent
                    else 'aggregate_event_colour_fallback'
                )
        colour_unanimous = bool(
            delivered_colour is not None
            and not delivered_track_inconsistent
            and colour_provenance in ('unanimous_delivered_track', 'effects_delivered_colour')
        )
        kin, kin_status = _throw_kinematics_with_status(ae, ee)
        raw_throws.append({
            'event_id': eid,
            'crossing_time_s': ee['crossing_time_s'],
            'direction': throw_direction(ae, ee),
            'colour': delivered_colour,
            'colour_unanimous': colour_unanimous,
            'colour_provenance': colour_provenance,
            'team': group_to_team.get(delivered_colour) if delivered_colour else None,
            'board_status': ee['status'],
            'points_lying_after': ee.get('points_lying_after'),
            'kinematics': kin,
            'kinematics_status': kin_status,
            'spin_rate_hz': ((rev_by_id.get(eid, {}).get('sending') or {}).get('rate_hz')
                             or (rev_by_id.get(eid, {}).get('receiving') or {}).get('rate_hz')),
        })

    end_numbers = segment_ends(raw_throws)
    ends_map = {}
    for item, end_num in zip(raw_throws, end_numbers):
        end_entry = ends_map.setdefault(end_num, {
            'end_index': end_num,
            'direction': item['direction'],
            'throws': [],
            'team_counts': {'red': 0, 'yellow': 0},
        })
        if end_entry['direction'] is None and item['direction'] is not None:
            end_entry['direction'] = item['direction']
        team_slot = None
        if item.get('board_status') != 'unresolved' and item['colour'] in ('red', 'yellow'):
            end_entry['team_counts'][item['colour']] += 1
            team_slot = end_entry['team_counts'][item['colour']]
        item['end_index'] = end_num
        item['throw_in_end'] = len(end_entry['throws']) + 1
        item['team_slot'] = team_slot
        item['rock_pair'] = rock_pair_label(team_slot)
        item['rock_slot_provenance'] = (
            'Rule-based rock-pair assignment from delivery order within inferred end; '
            'engraved handle numbers are not readable at 1080p.'
        )
        end_entry['throws'].append(item)

    # Assemble per-end board score vs OCR score and running totals.
    ends_list = []
    running_board = {team: 0 for team in team_labels}
    unknown_ends = []
    end_keys = sorted(ends_map)
    for pos, end_num in enumerate(end_keys):
        ed = ends_map[end_num]
        last_t = ed['throws'][-1]['crossing_time_s']
        if pos + 1 < len(end_keys):
            next_ed = ends_map[end_keys[pos + 1]]
            next_t = next_ed['throws'][0]['crossing_time_s']
            next_end_last_t = next_ed['throws'][-1]['crossing_time_s'] if next_ed['throws'] else None
            ocr_before_t = min(next_t + 180.0, next_end_last_t) if next_end_last_t is not None else next_t + 60.0
        else:
            ocr_before_t = last_t + 300.0
        # Use ONLY the end's final throw for provisional end score; never substitute an earlier throw.
        final_throw = ed['throws'][-1]
        board_pts = None
        board_source_event = None
        if final_throw.get('board_status') != 'unresolved':
            pts = (final_throw.get('points_lying_after') or {}).get('conditional_points_by_group')
            if pts is not None:
                board_pts = {group_to_team.get(g, g): int(v) for g, v in pts.items()}
                board_source_event = final_throw['event_id']
        if board_pts is not None:
            for team in team_labels:
                running_board[team] += board_pts.get(team, 0)
            end_score_status = 'partial_unknown_ends' if unknown_ends else 'provisional_board_and_unverified_ocr'
        else:
            unknown_ends.append(end_num)
            end_score_status = 'incomplete_final_throw_unresolved'
        ocr_snap = _ocr_snapshot_after(ocr_rows, last_t, ocr_before_t, team_labels)
        ends_list.append({
            'end_index': end_num,
            'direction': ed['direction'],
            'detected_throws': len(ed['throws']),
            'event_ids': [t['event_id'] for t in ed['throws']],
            'time_span_s': [round(ed['throws'][0]['crossing_time_s'], 1), round(last_t, 1)],
            'provisional_end_score_from_board': board_pts,
            'provisional_board_source_event': board_source_event,
            'provisional_running_total_from_board': dict(running_board),
            'provisional_running_total_complete': len(unknown_ends) == 0,
            'unknown_ends': list(unknown_ends),
            'ocr_running_total_observation': ocr_snap,
            'score_status': end_score_status,
        })

    # Aggregate cross-end rock-pair behavior (for Canada team rock comparison).
    rock_groups = {}
    for th in raw_throws:
        if not th['team'] or not th['rock_pair']:
            continue
        key = (th['colour'], th['team'], th['rock_pair'])
        g = rock_groups.setdefault(key, {
            'colour': th['colour'],
            'team': th['team'],
            'rock_pair': th['rock_pair'],
            'throws': 0,
            'ends_seen': [],
            'speeds': [],
            'abs_curls': [],
            'signed_curls': [],
            'spin_rates': [],
            'event_ids': [],
        })
        g['throws'] += 1
        if th['end_index'] not in g['ends_seen']:
            g['ends_seen'].append(th['end_index'])
        g['event_ids'].append(th['event_id'])
        kin = th.get('kinematics') or {}
        if kin.get('receiving_mean_speed_m_s') is not None:
            g['speeds'].append(kin['receiving_mean_speed_m_s'])
        if kin.get('lateral_curl_m') is not None:
            g['signed_curls'].append(kin['lateral_curl_m'])
            g['abs_curls'].append(abs(kin['lateral_curl_m']))
        if th.get('spin_rate_hz') is not None:
            g['spin_rates'].append(th['spin_rate_hz'])

    rock_summary = []
    for key in sorted(rock_groups):
        g = rock_groups[key]
        rock_summary.append({
            'colour': g['colour'],
            'team': g['team'],
            'rock_pair': g['rock_pair'],
            'throws_observed': g['throws'],
            'ends_seen': g['ends_seen'],
            'event_ids': g['event_ids'],
            'median_receiving_speed_m_s': round(median(g['speeds']), 2) if g['speeds'] else None,
            'median_abs_curl_m': round(median(g['abs_curls']), 3) if g['abs_curls'] else None,
            'median_signed_curl_m': round(median(g['signed_curls']), 3) if g['signed_curls'] else None,
            'median_spin_rate_hz': round(median(g['spin_rates']), 3) if g['spin_rates'] else None,
            'provenance': 'Rule-based rock-pair grouping by delivery order within inferred end; physical rock numbers not visually verified.',
        })

    payload = {
        'schema_version': 'curling-match-score-and-rocks-development-v1',
        'development': True,
        'source_sha256': eff['source_sha256'],
        'teams': team_labels,
        'group_to_team': group_to_team,
        'ends': ends_list,
        'throws': raw_throws,
        'rock_pair_summary': rock_summary,
        'summary': {
            'inferred_ends': len(ends_list),
            'total_throws': len(raw_throws),
            'provisional_final_total_from_board': running_board,
            'provisional_final_total_complete': len(unknown_ends) == 0,
            'unknown_ends': list(unknown_ends),
            'score_status': 'partial_unknown_ends' if unknown_ends else 'provisional_board_and_unverified_ocr',
            'official_scoring_verified': False,
            'physical_rock_identity_verified': False,
        },
        'provenance': {
            'code_sha256': digest(__file__),
            'limitations': [
                'End boundaries are inferred from sustained throw direction reversals; missed throws can shift within-end slot numbers.',
                'Provisional board scores come from each end\'s final resolved throw and are not official match totals.',
                'Rock pairs (1-2, 3-4, 5-6, 7-8) follow World Curling player-pair assignment rules; handle numbers are unreadable at 1080p.',
            ],
        },
    }
    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aggregate', 'effects', 'state-config', 'output'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--score-observations')
    parser.add_argument('--revolutions')
    args = parser.parse_args()
    print(json.dumps(build(
        aggregate=args.aggregate,
        effects=args.effects,
        state_config=args.state_config,
        score_observations=args.score_observations,
        revolutions=args.revolutions,
        output=args.output,
    )['summary']))
