"""Per-throw board change from saved public-pipeline observations.

Replays existing tracker observations and post-throw proposals; it does not
rerun detection, tracking or geometry. For each event candidate it compares the
receiving-panel stones before the delivered stone arrives with those in the
first interval where no in-play stone moves, and keeps the observed paths of
the delivered stone and of stones that moved.
Positions inherit unverified calibration. A tracker ID is not physical identity;
only stationary stones are re-linked, by the physical exclusion of two stone
centres within one radius. Collision identity through an ID change stays open.
"""
from bisect import bisect_left, bisect_right
import html
import json
import math
import os
from pathlib import Path
from statistics import median

from prototype.detection_cache import digest
from prototype.house_points import points_lying
from prototype.scripts.enrich_rink_aggregate import rink_endpoints

DEFAULTS = {
    'before_window_s': 2.0,
    'before_guard_s': 0.1,
    'minimum_window_samples': 3,
    'moved_minimum_m': 0.05,
    'moved_scatter_factor': 3.0,
    'sheet_half_width_m': 2.375,
    'quiet_window_s': 2.0,
    'quiet_search_step_s': 0.5,
    'quiet_tail_s': 3.0,
    # How far before its own hog crossing a delivered stone may legitimately be first seen in
    # the receiving panel. Across the saved runs the largest such lead is 14.8 s; the only
    # longer one was a reused tracker ID first seen 551 s earlier, so the bound separates a
    # real arrival from a reused ID rather than tuning per recording.
    'arrival_anchor_max_lead_s': 30.0,
    'provenance': 'Engineering defaults for a development replay; not validated thresholds.',
}


def load_tracks_and_registration(path):
    """Receiving observations by panel/tracker and registered frame timestamps per panel."""
    tracks = {}
    registered = {'left': [], 'right': []}
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            t = row['time_s']
            for panel, board in row['boards'].items():
                if board.get('homography_normalized_pixels_to_local_metres') is not None:
                    registered.setdefault(panel, []).append(t)
                for stone in board['stones']:
                    if stone.get('tracker_id') is None:
                        continue
                    tracks.setdefault(panel, {}).setdefault(stone['tracker_id'], []).append(
                        (t, stone.get('height_adjusted_local_m')))
    return tracks, registered


def load_tracks(path):
    """Receiving observations by panel and tracker: [(time_s, position or None)]."""
    tracks, _ = load_tracks_and_registration(path)
    return tracks


def window(samples, start, end, minimum):
    """Median position and scatter in a closed interval; None if unsupported."""
    points = [p for t, p in samples if start <= t <= end and p is not None]
    if len(points) < minimum:
        return None
    centre = [median(p[0] for p in points), median(p[1] for p in points)]
    return {'position_m': centre, 'samples': len(points),
            'scatter_m': median(math.dist(p, centre) for p in points)}


def path(samples, start, end):
    """Observed samples only; missing geometry stays an explicit gap."""
    return [[t, *(p or [None, None])] for t, p in samples if start <= t <= end]


def colour_at(evidence, tracker_id, time_s, *, not_after=False, return_fallback=False):
    """Colour of the sample nearest in time; a track whose samples differ may have switched stones.

    With not_after, samples up to time_s are preferred: a stone already resting
    on the board is identified before the delivered stone reaches it, and a later
    sample can come from a collision crop or a tracker that changed stones.
    """
    samples = [r for r in (evidence or {}).get(str(tracker_id), {}).get('samples', []) if r.get('prediction')]
    if not samples:
        return (None, None, False) if return_fallback else (None, None)
    earlier = [r for r in samples if r['time_s'] <= time_s] if not_after else []
    used_fallback = bool(not_after and not earlier)
    nearest = min(earlier or samples, key=lambda r: abs(r['time_s']-time_s))
    switched = len({r['prediction'] for r in samples}) > 1
    if return_fallback:
        return nearest['prediction'], switched, used_fallback
    return nearest['prediction'], switched


def in_play(position, hog_y_m, *, half_width_m, house_radius_m, stone_radius_m):
    # Centre between the hog line and a stone fully past the back line; stored
    # stones and far projections stay in the record but outside the board.
    along = position[1]*math.copysign(1., hog_y_m)
    return abs(position[0]) <= half_width_m and -(house_radius_m+stone_radius_m) <= along <= abs(hog_y_m)


def quiet_interval(panel_tracks, delivered, start, end, region, settings, *, registered_times=None):
    """Earliest window in which no in-play stone shows net displacement.

    The saved motion posterior alternates on pixel jitter for resting stones, and
    the longest low-motion run can fall during later handling. Here each track's
    half-window medians are compared; later clearing cannot move the choice
    earlier. An unobserved delivered stone that reappears in play later blocks
    the window instead of being assumed at rest. An empty house after the
    delivered stone exits is still accepted when camera registration supports
    both halves of the window.
    """
    span, minimum = settings['quiet_window_s'], settings['minimum_window_samples']
    last_delivered = max(
        (t for t, p in panel_tracks[delivered] if start <= t <= end and p is not None and region(p)),
        default=None,
    )
    t = start
    while t+span <= end:
        quiet = True
        supported = False
        for tracker_id, samples in panel_tracks.items():
            a = window(samples, t, t+span/2, minimum)
            b = window(samples, t+span/2, t+span, minimum)
            if a is None or b is None:
                if tracker_id == delivered and last_delivered is not None and last_delivered > t:
                    quiet = False; break
                present = a or b
                if present is not None and (tracker_id == delivered or region(present['position_m'])):
                    h0, h1 = (t, t+span/2) if a is not None else (t+span/2, t+span)
                    pts = [p for ts, p in samples if h0 <= ts <= h1 and p is not None]
                    mid = len(pts)//2
                    if mid >= 1 and math.dist(
                        [median(p[0] for p in pts[:mid]), median(p[1] for p in pts[:mid])],
                        [median(p[0] for p in pts[mid:]), median(p[1] for p in pts[mid:])],
                    ) > settings['moved_minimum_m']:
                        quiet = False; break
                continue
            # The delivered stone counts wherever it is: it arrives from outside the region.
            supported |= tracker_id == delivered or region(a['position_m']) or region(b['position_m'])
            if ((tracker_id == delivered or region(a['position_m']) or region(b['position_m'])) and
                    math.dist(a['position_m'], b['position_m']) > settings['moved_minimum_m']):
                quiet = False; break
        if quiet and not supported and registered_times is not None and (last_delivered is None or t > last_delivered):
            mid_t = t + span / 2
            n_first = bisect_right(registered_times, mid_t) - bisect_left(registered_times, t)
            n_second = bisect_right(registered_times, t + span) - bisect_left(registered_times, mid_t)
            if n_first >= minimum and n_second >= minimum:
                supported = True
        if quiet and supported:
            return [t, t+span]
        t += settings['quiet_search_step_s']
    return None


def throw_extents(aggregate, observations, *, house_radius_m, stone_radius_m, hog_y_by_panel, settings=None):
    """End each event's receiving trajectory at its first quiet board.

    A receiving track otherwise continues until the tracker loses the stone or the
    next candidate arrives, so later sweeping, clearing or repositioning is drawn as
    part of the throw. Returns the aggregate annotated with every event's extent
    (all samples retained) and a display copy whose receiving segments stop at that
    extent. Events without one receiving segment or without a quiet interval are
    left whole and marked unresolved; nothing is trimmed by hand.
    """
    settings = {**DEFAULTS, **(settings or {})}
    tracks, registered = load_tracks_and_registration(observations)
    crossings = sorted(e['event_prediction']['crossing_time_s'] for e in aggregate['events'])

    def extent_of(receiver, search_end, crossing):
        panel = receiver.get('rink_panel') or {'left_split': 'left', 'right_split': 'right'}[receiver['camera']]
        samples = tracks.get(panel, {}).get(receiver.get('tracker_id'))
        if not samples:
            return {'status': 'unresolved', 'reason': 'receiving_track_missing_from_observations'}

        def region(position):
            return in_play(position, hog_y_by_panel[panel], half_width_m=settings['sheet_half_width_m'],
                           house_radius_m=house_radius_m, stone_radius_m=stone_radius_m)

        # Same bounded anchor as effect(): a reused tracker ID must not start this event's
        # search at an earlier stone's first observation.
        max_lead = settings['arrival_anchor_max_lead_s']
        arrival = samples[0][0]
        if crossing - arrival > max_lead:
            arrival = next((t for t, _ in samples if t >= crossing - settings['before_guard_s']), None)
            if arrival is None:
                return {'status': 'unresolved', 'reason': 'delivered_track_ends_before_event'}
        quiet = quiet_interval(tracks[panel], receiver['tracker_id'], arrival, search_end, region, settings,
                               registered_times=registered.get(panel))
        if quiet is None:
            return {'status': 'unresolved', 'reason': 'no_quiet_board_interval_before_next_candidate'}
        end_time_s = round(min(quiet[1]+settings['quiet_tail_s'], search_end), 3)
        return {'status': 'quiet_board_proposal', 'end_time_s': end_time_s, 'quiet_interval_s': quiet,
                'tail_s': round(end_time_s-quiet[1], 3),
                'basis': 'Earliest window with no net in-play stone displacement after arrival, plus a trailing tail bounded by the next candidate.',
                # False when the tracker lost the stone first: the board is quiet, the stone's rest is unseen.
                'stone_observed_in_quiet_interval': any(quiet[0] <= t <= quiet[1] and pos is not None
                                                       for t, pos in samples),
                'verified_settled_board': False}

    annotated = []; display = []
    for event in aggregate['events']:
        crossing = event['event_prediction']['crossing_time_s']
        search_end = next((t for t in crossings if t > crossing), aggregate['source_interval_s'][1])
        extents = {s['segment_id']: extent_of(s, search_end, crossing) for s in event['segments']
                   if s.get('role') == 'receiving' and s.get('pixel_points')}
        # Competing receiving hypotheses are each limited by their own stone; none is chosen here.
        summary = (next(iter(extents.values())) if len(extents) == 1 else
                   {'status': 'unresolved', 'reason': 'missing_or_ambiguous_receiving_segment',
                    'receiving_segments': extents})
        annotated.append({**event, 'throw_extent': summary})
        segments = []
        for segment in event['segments']:
            extent = extents.get(segment['segment_id'])
            if not extent or extent['status'] != 'quiet_board_proposal':
                segments.append(segment); continue
            kept = {key: [p for p in segment.get(key, []) if p['time_s'] <= extent['end_time_s']]
                    for key in ('pixel_points', 'geometry_samples')}
            segments.append({**segment, **kept, **rink_endpoints(kept['geometry_samples']), 'samples_after_throw_end_not_displayed':
                             len(segment.get('pixel_points', []))-len(kept['pixel_points'])})
        display.append({**annotated[-1], 'segments': segments})
    scope = 'Receiving trajectories are displayed up to each event\'s proposed throw end; the full aggregate retains every sample.'
    return {**aggregate, 'events': annotated}, {**aggregate, 'events': display, 'throw_extent_display': scope}


def _clone_colours(colours):
    if not colours:
        return None
    return {
        k: {**v, 'samples': [dict(s) for s in v.get('samples', [])]}
        for k, v in colours.items()
    }


def repair_collision_swaps(panel_tracks, colours, delivered, window_start, window_end,
                           stone_radius_m, region, *, delivered_colour_hint=None):
    """Repair tracker ID swaps at hard-sphere stone collisions within one throw window.

    At lower frame rates (e.g. 5 Hz) a constant-velocity tracker can swap IDs
    when an incoming stone transfers momentum to a resting stone: the struck
    stone shoots along the incoming velocity vector while the incoming stone
    stops or deflects near the impact point. Because physical stones cannot
    pass through each other, the true assignment has a strictly smaller step
    sum than the swapped assignment, and opposite-colour collisions also invert
    track colours across the impact timestamp.

    Operates on the provided mutable dicts (callers should pass throw-local or
    panel-local copies) and returns a list of explicit repair provenance records.
    """
    applied = []
    seen = set()
    max_swaps = 16

    def colour_before(tid, t_cutoff, tol):
        if colours:
            samps = [r for r in colours.get(str(tid), {}).get('samples', [])
                     if r.get('prediction') and r['time_s'] <= t_cutoff + tol]
            if samps:
                return max(samps, key=lambda r: r['time_s'])['prediction']
        if tid == delivered and delivered_colour_hint:
            return delivered_colour_hint
        return None

    def colour_after(tid, t_cutoff, tol):
        if not colours:
            return None
        samps = sorted(
            [r for r in colours.get(str(tid), {}).get('samples', [])
             if r.get('prediction') and r['time_s'] >= t_cutoff - tol],
            key=lambda r: r['time_s'],
        )
        if not samps:
            return None
        # Immediate post-impact sample within this throw window is always relevant.
        if samps[0]['time_s'] <= window_end + 2.0:
            return samps[0]['prediction']
        # A later sample (e.g. from sparse track-wide sampling) is only trusted
        # if the track remained in play at the end of this throw; stones that
        # exited behind the backboards can overlap parked stones much later.
        post_pts = [p for t, p in panel_tracks.get(tid, [])
                    if t_cutoff <= t <= window_end + 0.5 and p is not None]
        if post_pts and region(post_pts[-1]):
            return samps[0]['prediction']
        return None

    for _ in range(max_swaps):
        active = {}
        for tid, samples in panel_tracks.items():
            sub = {t: p for t, p in samples if window_start <= t <= window_end and p is not None}
            if len(sub) >= 2:
                active[tid] = sub
        tids = sorted(active)
        best = None
        for i, a in enumerate(tids):
            da = active[a]
            for b in tids[i+1:]:
                db = active[b]
                common = sorted(set(da) & set(db))
                if len(common) < 2:
                    continue
                for k in range(len(common) - 1):
                    t_prev, t_cur = common[k], common[k+1]
                    if t_cur - t_prev <= 0 or t_cur - t_prev > 0.65:
                        continue
                    if (a, b, t_cur) in seen:
                        continue
                    ap, ac = da[t_prev], da[t_cur]
                    bp, bc = db[t_prev], db[t_cur]
                    if min(math.dist(ap, bp), math.dist(ac, bc)) > 5.0 * stone_radius_m:
                        continue
                    d_unswapped = math.dist(ap, ac) + math.dist(bp, bc)
                    d_swapped = math.dist(ap, bc) + math.dist(bp, ac)
                    saving = d_unswapped - d_swapped
                    if d_unswapped <= 0 or d_swapped >= 0.75 * d_unswapped or saving < 0.15:
                        continue
                    dt = t_cur - t_prev
                    tol = min(0.05, 0.4 * dt)
                    ba, bb = colour_before(a, t_prev, tol), colour_before(b, t_prev, tol)
                    aa, ab = colour_after(a, t_cur, tol), colour_after(b, t_cur, tol)
                    opposite_before = ba is not None and bb is not None and ba != bb
                    a_flipped = opposite_before and aa == bb
                    b_flipped = opposite_before and ab == ba
                    a_kept = opposite_before and aa == ba
                    b_kept = opposite_before and ab == bb
                    basis = None
                    if opposite_before and (a_flipped or b_flipped) and not (a_kept or b_kept):
                        basis = 'opposite_colour_and_kinematic_collision_swap'
                    elif (not (a_kept or b_kept)
                          and d_swapped < 0.50 * d_unswapped
                          and saving >= 0.30
                          and max(math.dist(ap, ac), math.dist(bp, bc)) >= 2.0 * stone_radius_m):
                        basis = 'kinematic_collision_swap_unverified'
                    if basis is None:
                        continue
                    cand = (t_cur, -saving, a, b, t_prev, t_cur, d_unswapped, d_swapped, basis, ba, aa, bb, ab)
                    if best is None or cand[:2] < best[:2]:
                        best = cand
        if best is None:
            break
        _, _, a, b, t_prev, t_cur, d_unswapped, d_swapped, basis, ba, aa, bb, ab = best
        seen.add((a, b, t_cur))
        # Swap trajectory tails from t_cur onwards.
        sa, sb = panel_tracks[a], panel_tracks[b]
        panel_tracks[a] = [x for x in sa if x[0] < t_cur] + [x for x in sb if x[0] >= t_cur]
        panel_tracks[b] = [x for x in sb if x[0] < t_cur] + [x for x in sa if x[0] >= t_cur]
        # Swap post-impact colour samples from t_cur onwards so colour consistency follows physical stones.
        if colours is not None:
            ka, kb = str(a), str(b)
            ea = colours.setdefault(ka, {'samples': []})
            eb = colours.setdefault(kb, {'samples': []})
            ca, cb = ea.get('samples', []), eb.get('samples', [])
            ea['samples'] = [r for r in ca if r['time_s'] < t_cur] + [r for r in cb if r['time_s'] >= t_cur]
            eb['samples'] = [r for r in cb if r['time_s'] < t_cur] + [r for r in ca if r['time_s'] >= t_cur]
        applied.append({
            'tracker_ids': [a, b],
            'prev_time_s': t_prev,
            'swap_time_s': t_cur,
            'unswapped_step_sum_m': round(d_unswapped, 4),
            'swapped_step_sum_m': round(d_swapped, 4),
            'basis': basis,
            'colour_before': {str(a): ba, str(b): bb},
            'colour_after_raw': {str(a): aa, str(b): ab},
            'physical_identity_verified': False,
        })
    return applied


def _deduplicate_window_tracks(window_map, stone_radius_m, *, delivered=None, priority_ids=(),
                               colours=None, ref_time_s=0.0, label='after'):
    """Drop duplicate overlapping tracker boxes within one stone radius in a single window.

    Two distinct physical stones cannot have centres closer than one stone radius
    (their minimum touching separation is 2 * stone_radius_m). Short-lived
    duplicate detector/tracker boxes right on top of a resting stone otherwise
    appear as phantom stones with missing colour and block house scoring.
    """
    priority = set(priority_ids)
    ranked = sorted(
        window_map,
        key=lambda tid: (
            1 if tid == delivered else 0,
            1 if tid in priority else 0,
            1 if colour_at(colours, tid, ref_time_s)[0] is not None else 0,
            window_map[tid]['samples'],
            -window_map[tid]['scatter_m'],
            -tid,
        ),
        reverse=True,
    )
    kept = {}
    merged = []
    for tid in ranked:
        pos = window_map[tid]['position_m']
        clash = None
        for ktid, kdata in kept.items():
            d = math.dist(pos, kdata['position_m'])
            if d < stone_radius_m:
                clash = (ktid, d)
                break
        if clash is not None:
            merged.append({
                'window': label,
                'dropped_tracker_id': tid,
                'kept_tracker_id': clash[0],
                'separation_m': round(clash[1], 4),
            })
        else:
            kept[tid] = window_map[tid]
    return kept, merged


def _resolve_raw_to_logical(panel_swaps, raw_tid, ref_t):
    """Map a raw tracker ID at ref_t to its logical ID after earlier in-place swaps."""
    if not panel_swaps:
        return raw_tid
    l2r = {}
    for swap_t, a, b in panel_swaps:
        if swap_t <= ref_t + 1e-9:
            ra, rb = l2r.get(a, a), l2r.get(b, b)
            l2r[a], l2r[b] = rb, ra
    r2l = {raw: log for log, raw in l2r.items()}
    return r2l.get(raw_tid, raw_tid)


def effect(record, tracks, *, house_radius_m, stone_radius_m, hog_y_by_panel, settings, search_end_s,
           colours=None, groups=None, registered_times=None, delivered_colour_hint=None,
           mutate_state=False, swap_history=None):
    proposal = record['proposal']
    base = {'event_id': record['event_id'], 'crossing_time_s': record['crossing_time_s']}
    if 'time_s' not in proposal:
        return {**base, 'status': 'unresolved', 'reason': proposal.get('reason')}
    panel = proposal['panel']
    raw_delivered = proposal['receiving_tracker_id']
    delivered = (
        _resolve_raw_to_logical(swap_history.get(panel, []), raw_delivered, record['crossing_time_s'])
        if mutate_state and swap_history is not None
        else raw_delivered
    )
    raw_panel_tracks = tracks.get(panel, {})
    if delivered not in raw_panel_tracks:
        return {**base, 'status': 'unresolved', 'reason': 'delivered_track_missing_from_observations'}
    panel_tracks = raw_panel_tracks if mutate_state else {k: list(v) for k, v in raw_panel_tracks.items()}
    working_colours = colours if mutate_state else _clone_colours(colours)

    def region(position):
        return in_play(position, hog_y_by_panel[panel], half_width_m=settings['sheet_half_width_m'],
                       house_radius_m=house_radius_m, stone_radius_m=stone_radius_m)

    samples = panel_tracks[delivered]
    crossing = record['crossing_time_s']
    max_lead = settings['arrival_anchor_max_lead_s']
    # A delivered stone crosses the receiving hog line into play, so it cannot already have
    # been lying at rest in play immediately before that crossing. A tracker that shows a
    # quiet window of in-play rest just before this event is a stone that was struck, not a
    # delivery, and must not be scored as one. Being in play at all is not enough: a sample
    # just before the interpolated crossing can already map past the hog line.
    rest_anchor = rest_start = None
    longest_rest = 0.0
    for t, p in samples:
        if not (crossing - max_lead <= t < crossing - settings['before_guard_s']):
            continue
        if p is None or not region(p):
            continue
        if rest_anchor is not None and math.dist(p, rest_anchor) <= settings['moved_minimum_m']:
            longest_rest = max(longest_rest, t - rest_start)
        else:
            rest_anchor, rest_start = p, t
    if longest_rest >= settings['quiet_window_s']:
        return {**base, 'status': 'unresolved',
                'reason': 'delivered_stone_already_in_play_before_event',
                'panel': panel, 'delivered_tracker_id': delivered}
    # Anchor the throw window at this event's arrival. Tracker IDs are reused, so the first
    # time an ID was ever seen can belong to a different stone minutes earlier and would drag
    # the whole before/settle window away from this throw. A genuine delivery is first seen at
    # most 14.8 s before its own crossing, so only a longer lead is re-anchored.
    arrival = samples[0][0]
    if crossing - arrival > max_lead:
        arrival = next((t for t, _ in samples if t >= crossing - settings['before_guard_s']), None)
        if arrival is None:
            return {**base, 'status': 'unresolved', 'reason': 'delivered_track_ends_before_event',
                    'panel': panel, 'delivered_tracker_id': delivered}

    settle = quiet_interval(panel_tracks, delivered, arrival, search_end_s, region, settings,
                            registered_times=registered_times)
    if settle is None:
        return {**base, 'status': 'unresolved', 'reason': 'no_quiet_board_interval_before_next_candidate',
                'panel': panel, 'delivered_tracker_id': delivered, 'arrival_time_s': arrival}
    swaps_repaired = repair_collision_swaps(
        panel_tracks, working_colours, delivered, arrival - 0.5, settle[1],
        stone_radius_m, region, delivered_colour_hint=delivered_colour_hint,
    )
    if swaps_repaired:
        if mutate_state and swap_history is not None:
            panel_swaps = swap_history.setdefault(panel, [])
            for sw in swaps_repaired:
                panel_swaps.append((float(sw['swap_time_s']), sw['tracker_ids'][0], sw['tracker_ids'][1]))
        settle = quiet_interval(panel_tracks, delivered, arrival, search_end_s, region, settings,
                                registered_times=registered_times) or settle
    minimum = settings['minimum_window_samples']
    before_start = arrival - settings['before_window_s']
    before_end = arrival - settings['before_guard_s']
    before_basis = 'pre_arrival'
    before_raw = {}; after_raw = {}
    for tracker_id, samples in panel_tracks.items():
        if tracker_id != delivered:
            found = window(samples, before_start, before_end, minimum)
            if found: before_raw[tracker_id] = found
        found = window(samples, settle[0], settle[1], minimum)
        if found: after_raw[tracker_id] = found
    # When scheduled geometry opened after far-ice arrival (so pre-arrival had no
    # registered frames), fall back to the earliest registered pre-hog window
    # while the delivered stone is still beyond the hog line and cannot disturb
    # any in-play stone.
    if not before_raw and registered_times is not None:
        reg_pre = bisect_right(registered_times, before_end) - bisect_left(registered_times, before_start)
        if reg_pre < minimum:
            hog_abs = abs(hog_y_by_panel[panel])
            first_near_hog = next(
                (t for t, p in panel_tracks[delivered]
                 if t >= arrival - 1e-6 and p is not None and abs(p[1]) <= hog_abs + 0.5),
                None,
            )
            limit_end = (first_near_hog - settings['before_guard_s']
                         if first_near_hog is not None else settle[0] - settings['before_guard_s'])
            if limit_end > arrival:
                idx0 = bisect_left(registered_times, arrival)
                if idx0 < len(registered_times) and registered_times[idx0] < limit_end:
                    cand_start = registered_times[idx0]
                    cand_end = min(limit_end, cand_start + settings['before_window_s'])
                    reg_cand = bisect_right(registered_times, cand_end) - bisect_left(registered_times, cand_start)
                    if reg_cand >= minimum:
                        before_start, before_end = cand_start, cand_end
                        before_basis = 'registered_pre_hog_fallback'
                        for tracker_id, samples in panel_tracks.items():
                            if tracker_id != delivered:
                                found = window(samples, before_start, before_end, minimum)
                                if found: before_raw[tracker_id] = found
    middle_t = (settle[0] + settle[1]) / 2
    before, merged_before = _deduplicate_window_tracks(
        before_raw, stone_radius_m, delivered=None, priority_ids=set(after_raw),
        colours=working_colours, ref_time_s=before_end, label='before',
    )
    after, merged_after = _deduplicate_window_tracks(
        after_raw, stone_radius_m, delivered=delivered, priority_ids=set(before),
        colours=working_colours, ref_time_s=middle_t, label='after',
    )
    duplicates_merged = merged_before + merged_after
    links = {k: (k, 'same_tracker') for k in before if k in after}
    # Two distinct stone centres cannot lie within one stone radius of each other.
    # Require mutual one-to-one uniqueness rather than order-dependent greedy claiming.
    unlinked_before = sorted(set(before) - set(links))
    free_after = [k for k in after if k not in before and k != delivered]
    before_to_after = {
        old: [k for k in free_after if math.dist(before[old]['position_m'], after[k]['position_m']) < stone_radius_m]
        for old in unlinked_before
    }
    after_to_before = {
        k: [old for old in unlinked_before if k in before_to_after[old]]
        for k in free_after
    }
    ambiguous_stationary_links = []
    for old in unlinked_before:
        cands = before_to_after[old]
        if len(cands) == 1 and len(after_to_before[cands[0]]) == 1:
            links[old] = (cands[0], 'stationary_position')
        elif cands:
            ambiguous_stationary_links.append({
                'before_tracker_id': old,
                'candidate_after_tracker_ids': cands,
                'competing_before_tracker_ids': sorted({b_id for k in cands for b_id in after_to_before[k]}),
                'reason': 'ambiguous_non_unique_stationary_link',
            })

    # Recover resting in-play stones temporarily occluded by a player/sweeper during
    # the 2 s settle window when directly re-observed stationary at the exact same
    # position (< 0.10 m) shortly after settle and strictly before the next throw.
    # Enforce mutual one-to-one uniqueness across unlinked before-stones.
    occluded_recovered = []
    reappear_limit = min(settle[1] + 15.0, search_end_s)
    if reappear_limit > settle[1] + 0.4:
        occ_candidates = {}
        occ_all_tids = {}
        for old in sorted(set(before) - set(links)):
            p0 = before[old]['position_m']
            if not region(p0):
                continue
            if any(math.dist(p0, a_val['position_m']) < stone_radius_m for a_val in after.values()):
                continue
            old_col, _ = colour_at(working_colours, old, before_end, not_after=True)
            best = None
            matched_tids = []
            for re_tid, samps in panel_tracks.items():
                if re_tid in after or re_tid == delivered:
                    continue
                near_pts = [(t, p) for t, p in samps
                            if p is not None and settle[1] <= t <= reappear_limit and math.dist(p, p0) <= 0.10]
                if len(near_pts) < minimum:
                    continue
                span = near_pts[-1][0] - near_pts[0][0]
                if span < 0.4:
                    continue
                centre = [median(p[0] for _, p in near_pts), median(p[1] for _, p in near_pts)]
                if math.dist(centre, p0) > 0.10:
                    continue
                scat = median(math.dist(p, centre) for _, p in near_pts)
                if scat > 0.04:
                    continue
                re_mid = (near_pts[0][0] + near_pts[-1][0]) / 2.0
                re_col, _ = colour_at(working_colours, re_tid, re_mid)
                if old_col and re_col and old_col != re_col:
                    continue
                matched_tids.append(re_tid)
                cand = (near_pts[0][0], re_tid, centre, len(near_pts), scat, near_pts[-1][0])
                if best is None or cand[0] < best[0]:
                    best = cand
            if best is not None:
                occ_candidates[old] = best
                occ_all_tids[old] = matched_tids
        re_tid_claimants = {}
        for old, tids in occ_all_tids.items():
            for re_tid in tids:
                re_tid_claimants.setdefault(re_tid, []).append(old)
        for old in sorted(occ_candidates):
            t0, re_tid, centre, n_pts, scat, t1 = occ_candidates[old]
            claimants = re_tid_claimants.get(re_tid, [])
            if len(claimants) != 1:
                ambiguous_stationary_links.append({
                    'before_tracker_id': old,
                    'candidate_after_tracker_ids': [re_tid],
                    'competing_before_tracker_ids': sorted(claimants),
                    'reason': 'ambiguous_occlusion_recovery',
                })
                continue
            p0 = before[old]['position_m']
            after[re_tid] = {'position_m': centre, 'samples': n_pts, 'scatter_m': scat}
            links[old] = (re_tid, 'reappeared_after_settle_occlusion')
            occluded_recovered.append({
                'before_tracker_id': old, 'after_tracker_id': re_tid,
                'position_before_m': p0, 'position_reappeared_m': centre,
                'distance_m': round(math.dist(p0, centre), 4),
                'reappeared_window_s': [round(t0, 3), round(t1, 3)],
                'samples': n_pts, 'scatter_m': round(scat, 4),
            })

    def house(position):
        return max(0., math.hypot(*position)-stone_radius_m) <= house_radius_m

    def row(old, new, link):
        b, a = before.get(old), after.get(new)
        distance = math.dist(b['position_m'], a['position_m']) if b and a else None
        noise = max(b['scatter_m'], a['scatter_m']) if b and a else None
        middle = (settle[0]+settle[1])/2
        if b:
            colour, switched, used_fallback = colour_at(
                working_colours, old, before_end, not_after=True, return_fallback=True
            )
            later, later_switched = colour_at(working_colours, new, middle) if a else (None, None)
            colour_basis = (
                'first_track_sample_after_arrival_fallback'
                if used_fallback
                else 'last_track_sample_before_arrival'
            )
            if colour is None and later is not None:
                colour, switched = later, later_switched
                colour_basis = 'linked_after_track_sample_nearest_settled_board'
        else:
            colour, switched = colour_at(working_colours, new, middle)
            colour_basis = 'track_sample_nearest_settled_board'
            if new == delivered and colour is None and delivered_colour_hint:
                colour = delivered_colour_hint
                colour_basis = 'event_crossing_colour_hint'
            later = None
        change = ('delivered' if new == delivered and old is None else
                  'left_view_or_lost' if a is None else 'appeared_unexplained' if b is None else
                  'moved' if distance > max(settings['moved_minimum_m'], settings['moved_scatter_factor']*noise)
                  else 'unchanged')
        return {'before_tracker_id': old, 'after_tracker_id': new, 'link': link, 'change': change,
                'before_m': b and b['position_m'], 'after_m': a and a['position_m'],
                'displacement_m': distance, 'window_scatter_m': noise,
                'touches_house_before': b and house(b['position_m']),
                'touches_house_after': a and house(a['position_m']),
                'in_play_before': b and region(b['position_m']),
                'in_play_after': a and region(a['position_m']),
                'colour': colour,
                'colour_basis': colour_basis,
                'colour_differs_after_throw': bool(colour and later and later != colour),
                'colour_differs_along_track': switched,
                'physical_identity_verified': False}

    stones = [row(old, *links.get(old, (None, None))) for old in sorted(before)]
    stones += [row(None, new, None) for new in sorted(set(after)-{v[0] for v in links.values()})]
    delivered_row = next((s for s in stones if s['after_tracker_id'] == delivered), None)
    delivered_colour = (delivered_row['colour'] if delivered_row and delivered_row['colour']
                        else colour_at(working_colours, delivered, arrival)[0] or delivered_colour_hint)
    # The delivered stone's path is kept even when it leaves play and has no board row.
    moving = {delivered} | {s['before_tracker_id'] if s['before_tracker_id'] is not None else s['after_tracker_id']
                            for s in stones if s['change'] != 'unchanged'}
    board = [{'observation_id': s['after_tracker_id'], 'position_m': s['after_m'], 'group': s['colour']}
             for s in stones if s['in_play_after']]
    points = points_lying(board, house_radius_m=house_radius_m, stone_radius_m=stone_radius_m,
                          groups=groups) if groups else None
    in_house_colour_warnings = [
        {
            'tracker_id': s['after_tracker_id'],
            'colour_used': s['colour'],
            'colour_basis': s['colour_basis'],
            'colour_differs_after_throw': bool(s['colour_differs_after_throw']),
            'colour_differs_along_track': bool(s['colour_differs_along_track']),
        }
        for s in stones
        if s['in_play_after'] and s['touches_house_after']
        and (s['colour_differs_after_throw'] or s['colour_differs_along_track'])
    ]
    for s in stones:
        if s['change'] == 'moved' and s['after_tracker_id'] != s['before_tracker_id']:
            moving.add(s['after_tracker_id'])
    points_summary = None
    if points is not None:
        points_summary = {
            k: points[k]
            for k in ['conditional_points_by_group', 'unresolved_observations', 'status', 'overlapping_button_projection']
        }
        points_summary['in_house_colour_warnings'] = in_house_colour_warnings
    return {**base, 'status': 'review_proposal', 'panel': panel, 'delivered_tracker_id': delivered,
            **({'raw_delivered_tracker_id': raw_delivered} if delivered != raw_delivered else {}),
            'delivered_colour': delivered_colour,
            'arrival_time_s': arrival,
            'before_window_s': [round(before_start, 3), round(before_end, 3)],
            'before_window_basis': before_basis,
            'settle_interval_s': settle, 'stones': stones,
            'paths': {str(k): path(panel_tracks[k], arrival-settings['before_window_s'], settle[1])
                      for k in sorted(moving)},
            'counts': {k: sum(s['change'] == k for s in stones) for k in
                       ['delivered', 'moved', 'unchanged', 'left_view_or_lost', 'appeared_unexplained']},
            'in_play': {'before': sum(bool(s['in_play_before']) for s in stones),
                        'after': sum(bool(s['in_play_after']) for s in stones),
                        'changed': sum(s['change'] != 'unchanged' and bool(s['in_play_before'] or s['in_play_after'])
                                       for s in stones)},
            'points_lying_after': points_summary,
            'settle_selection': 'Earliest window with no net in-play stone displacement after arrival.',
            'superseded_motion_proposal_interval_s': proposal.get('stationary_interval_s'),
            'collision_swaps_repaired': swaps_repaired,
            'duplicate_tracks_merged': duplicates_merged,
            'occluded_stones_recovered': occluded_recovered,
            'ambiguous_stationary_links': ambiguous_stationary_links,
            'tracks_with_inconsistent_colour': [s['after_tracker_id'] if s['after_tracker_id'] is not None
                                           else s['before_tracker_id'] for s in stones
                                           if s['colour_differs_along_track']
                                           and (s['in_play_before'] or s['in_play_after'] or s['change'] == 'delivered')],
            'limitations': ['Quiet-window proposal is not a verified settled board.',
                            'A stone whose tracker ID changes while moving appears as lost plus appeared.',
                            'A moving stone without observations in a window cannot block that window.',
                            'Positions inherit unverified calibration; displacement is not a validated measurement.']}


VIEWER = '''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Throws</title>
<style>body{font:16px system-ui;margin:24px;color:#233746}select,button{font:inherit;padding:8px}
video{width:100%;display:block}main{max-width:1440px}.views{display:grid;grid-template-columns:2fr 1fr;gap:16px}
canvas{width:100%;background:#f4f8fa}.note{background:#fff5d9;padding:12px}table{border-collapse:collapse;font-size:14px}
td,th{padding:3px 8px;text-align:left;border-bottom:1px solid #d5e1e4}#points{font-size:20px;font-weight:600}
#context{font-size:14px;color:#3d5c66;margin:6px 0}#spinBox{margin-top:12px;padding:10px 12px;background:#f4f8fa;border:1px solid #d5e1e4;border-radius:6px;font-size:14px}
#spinStrip{display:block;max-width:100%;margin-top:8px;border-radius:4px;image-rendering:auto}#spinStrip[hidden]{display:none}</style><main>
<h1>Throws</h1>
<p class="note">Each throw: receiving-house stones before the delivered stone arrives, observed paths of stones that moved, and the board in the first quiet interval afterwards. Positions depend on calibration; tracker IDs are provisional and the quiet interval is a proposal.</p>
<select id="pick" aria-label="Throw"></select> <button id="play">Play throw</button> <button id="after">Go to board after</button>
<div class="views"><div><video id="video" controls preload="auto" src="VIDEO_URL"></video>
<p id="context"></p><p id="status"></p><p id="points"></p><table id="changes"></table>
<div id="spinBox" hidden><div id="spinObs"></div><div id="spinModel" style="color:#5c6f77;margin-top:4px"></div><img id="spinStrip" alt="Stabilized stone crop strip" hidden></div></div>
<div><canvas id="rink" width="420" height="720"></canvas>
<p>Hollow dashed = position before · filled = after · line = observed path · faded = out of play · grey = colour unavailable</p></div></div>
</main><script src="effects.js"></script><script>
const D=window.THROW_EFFECTS,pick=document.querySelector('#pick'),video=document.querySelector('#video');
const canvas=document.querySelector('#rink'),ctx=canvas.getContext('2d'),S=64,dim=D.dimensions;
const fill={red:'#c23e40',yellow:'#caa820'};let stopAt=null;
for(const e of D.events){const o=document.createElement('option');o.value=pick.length;
 o.textContent=e.event_id+' · '+e.crossing_time_s.toFixed(1)+' s'+(e.status==='unresolved'?' · unresolved':'');pick.append(o)}
const current=()=>D.events[Number(pick.value)];
function frame(e){const hog=dim.hog_y_by_panel_m[e.panel],lo=Math.min(hog,-Math.sign(hog)*(dim.house_radius_m+0.6));
 const top=Math.min(lo,hog)-0.3;return{hog,px:p=>[canvas.width/2+p[0]*S,30+(p[1]-top)*S]}}
function stone(f,p,colour,style){const [x,y]=f.px(p);ctx.beginPath();ctx.arc(x,y,dim.stone_radius_m*S,0,Math.PI*2);
 ctx.globalAlpha=style.alpha??1;ctx.setLineDash(style.dash||[]);ctx.lineWidth=2;ctx.strokeStyle=fill[colour]||'#777';ctx.fillStyle=ctx.strokeStyle;
 if(style.hollow)ctx.stroke();else ctx.fill();ctx.setLineDash([]);ctx.globalAlpha=1}
function draw(t){const e=current();ctx.clearRect(0,0,canvas.width,canvas.height);if(e.status==='unresolved')return;
 const f=frame(e),w=dim.sheet_half_width_m,back=-Math.sign(f.hog)*dim.house_radius_m;ctx.lineWidth=1;ctx.strokeStyle='#9bb7c2';
 const [x0,y0]=f.px([-w,Math.min(f.hog,back)]),[x1,y1]=f.px([w,Math.max(f.hog,back)]);ctx.strokeRect(x0,y0,x1-x0,y1-y0);
 for(const k of [1,2/3,1/3]){const [x,y]=f.px([0,0]);ctx.beginPath();ctx.arc(x,y,dim.house_radius_m*k*S,0,Math.PI*2);ctx.stroke()}
 for(const y of [0,f.hog]){const a=f.px([-w,y]),b=f.px([w,y]);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke()}
 ctx.fillStyle='#233746';ctx.font='13px system-ui';ctx.fillText('hog line',f.px([-w,f.hog])[0]+4,f.px([-w,f.hog])[1]-4);
 const colourOf={};for(const s of e.stones){for(const k of [s.before_tracker_id,s.after_tracker_id])if(k!==null)colourOf[k]=s.colour}
 if(e.delivered_colour&&!colourOf[e.delivered_tracker_id])colourOf[e.delivered_tracker_id]=e.delivered_colour;
 const stepGap=dim.sample_step_s?Math.max(0.25,1.5*dim.sample_step_s):0.35;
 const syncTol=dim.sample_step_s?Math.max(0.15,0.85*dim.sample_step_s):0.2;
 for(const [id,rows] of Object.entries(e.paths)){ctx.strokeStyle=fill[colourOf[id]]||'#777';ctx.lineWidth=2;let last=null;ctx.beginPath();
  for(const [time,x,y] of rows){if(x===null){last=null;continue}const p=f.px([x,y]);
   if(last!==null&&time-last<stepGap)ctx.lineTo(...p);else ctx.moveTo(...p);last=time}ctx.stroke()}
 for(const s of e.stones){if(s.change!=='unchanged'&&s.before_m)stone(f,s.before_m,s.colour,{hollow:true,dash:[4,3]});
  if(s.after_m)stone(f,s.after_m,s.colour,{alpha:s.in_play_after?1:0.3})}
 if(t!==null&&t>=e.arrival_time_s-2.1&&t<=e.settle_interval_s[1])for(const [id,rows] of Object.entries(e.paths)){
  let best=null;for(const r of rows)if(r[1]!==null&&Math.abs(r[0]-t)<syncTol&&(!best||Math.abs(r[0]-t)<Math.abs(best[0]-t)))best=r;
  if(best){const [x,y]=f.px([best[1],best[2]]);ctx.beginPath();ctx.arc(x,y,dim.stone_radius_m*S+4,0,Math.PI*2);ctx.lineWidth=3;ctx.strokeStyle='#0a84a8';ctx.stroke()}}}
function showSpin(e){const box=document.querySelector('#spinBox'),obs=document.querySelector('#spinObs'),mod=document.querySelector('#spinModel'),img=document.querySelector('#spinStrip');
 const r=e.revolutions;if(!r){box.hidden=true;return}box.hidden=false;const s=r.sending||{},rc=r.receiving||{};
 const useRec=!s.period_s&&rc.period_s;const v=useRec?rc:s;const viewLabel=useRec?'receiving-view':'sending-view';
 if(v.period_s){const sense=v.sense?.screen_loop_sense?' · screen loop: '+v.sense.screen_loop_sense+' (unverified)':'';
  obs.textContent='Observed '+viewLabel+' spin (development): '+v.period_s.toFixed(2)+' s/turn ('+v.rate_hz.toFixed(2)+' rev/s) · '+v.observed_turns_in_interval+' turns over '+v.duration_s.toFixed(1)+' s ['+v.basis+']'+sense;
 }else obs.textContent='Observed sending-view spin: unavailable ('+(s.basis||s.reason||s.status||'no clear peak')+').';
 const m=r.modeled_whole_throw_estimate;
 mod.textContent=m?'Modeled whole-throw extrapolation (not observed): ~'+m.estimated_turns+' turns over '+m.travel_duration_s.toFixed(1)+' s travel (constant-rate assumption).':'Whole-throw extrapolation unavailable.';
 const strip=useRec?(rc.filmstrip||null):(s.filmstrip||rc.filmstrip);if(strip){img.src='spin/'+encodeURIComponent(strip);img.hidden=false}else{img.removeAttribute('src');img.hidden=true}}
function show(seek=true){const e=current(),status=document.querySelector('#status'),points=document.querySelector('#points'),table=document.querySelector('#changes'),ctxEl=document.querySelector('#context');
 table.innerHTML='';points.textContent='';stopAt=null;
 const mc=e.match_context;ctxEl.textContent=mc?('Inferred End '+mc.end_index+' · Throw #'+mc.throw_in_end+(mc.team?' · '+mc.team:'')+(mc.rock_pair?' · Rule-based Rock Pair '+mc.rock_pair:'')+(mc.kinematics&&mc.kinematics.receiving_mean_speed_m_s!=null?' · Rec speed '+mc.kinematics.receiving_mean_speed_m_s+' m/s'+(mc.kinematics.lateral_curl_m!==null?' · Curl '+mc.kinematics.lateral_curl_m.toFixed(2)+' m':''):'')):'';
 showSpin(e);
 if(e.status==='unresolved'){status.textContent='No board change available: '+e.reason+'.';if(seek)video.currentTime=e.crossing_time_s;draw(null);return}
 status.textContent='Arrives '+e.arrival_time_s.toFixed(1)+' s · board after '+e.settle_interval_s[0].toFixed(1)+'–'+e.settle_interval_s[1].toFixed(1)+' s · in play '+e.in_play.before+' → '+e.in_play.after+
  (e.collision_swaps_repaired?.length?' · repaired '+e.collision_swaps_repaired.length+' collision ID swap'+(e.collision_swaps_repaired.length>1?'s':'')+' ('+e.collision_swaps_repaired.map(s=>s.tracker_ids.join('↔')+' @ '+s.swap_time_s.toFixed(1)+'s').join(', ')+')':'')+
  (e.occluded_stones_recovered?.length?' · recovered '+e.occluded_stones_recovered.length+' occluded resting stone'+(e.occluded_stones_recovered.length>1?'s':'')+' ('+e.occluded_stones_recovered.map(o=>o.before_tracker_id+'→'+o.after_tracker_id).join(', ')+')':'')+
  (e.tracks_with_inconsistent_colour.length?' · colour not consistent along track '+e.tracks_with_inconsistent_colour.join(', ')+' (identity may switch at some point)':'');
 const p=e.points_lying_after;if(p)points.textContent=p.conditional_points_by_group?Object.entries(p.conditional_points_by_group).map(([g,v])=>(D.group_to_team[g]||g)+' lying '+v).join(' · ')+' (estimated from this board)':'Points lying unavailable: an in-house stone has no colour';
 table.innerHTML='<tr><th>Stone</th><th>Colour</th><th>Change</th><th>Moved (m)</th><th>After</th></tr>'+e.stones.filter(s=>s.change!=='unchanged'&&(s.in_play_before||s.in_play_after)).map(s=>
  '<tr><td>'+(s.after_tracker_id??s.before_tracker_id)+'</td><td>'+(s.colour||'unknown')+'</td><td>'+s.change.replaceAll('_',' ')+'</td><td>'+(s.displacement_m===null?'':s.displacement_m.toFixed(2))+'</td><td>'+(s.after_m?(s.in_play_after?'in play':'out of play'):'not observed')+'</td></tr>').join('');
 if(seek)video.currentTime=e.settle_interval_s[0];draw(video.currentTime)}
pick.onchange=()=>show();
document.querySelector('#play').onclick=()=>{const e=current();if(e.status==='unresolved'){video.currentTime=e.crossing_time_s;video.play();return}
 video.currentTime=Math.max(0,e.arrival_time_s-2);stopAt=e.settle_interval_s[1];video.play()};
document.querySelector('#after').onclick=()=>show();
video.addEventListener('pause',()=>{stopAt=null});
video.addEventListener('seeked',()=>draw(video.currentTime));
function tick(t){if(stopAt!==null&&t>=stopAt){video.pause();stopAt=null}draw(t)}
if(video.requestVideoFrameCallback){const f=(_,m)=>{tick(m.mediaTime);video.requestVideoFrameCallback(f)};video.requestVideoFrameCallback(f)}
else video.addEventListener('timeupdate',()=>tick(video.currentTime));
video.addEventListener('loadedmetadata',()=>show(!window.frameElement?.dataset?.tab));show(false);window.showThrow=show;
window.throwAudit=()=>({event:current().event_id,time:video.currentTime,status:document.querySelector('#status').textContent,points:document.querySelector('#points').textContent});
</script></html>'''


def _fallback_record(record, event_by_id):
    proposal = record['proposal']
    if 'time_s' in proposal or proposal.get('reason') not in (
            'no_observed_moving_to_stationary_transition', 'no_receiving_motion_observations'):
        return record
    event = event_by_id.get(record['event_id'])
    if not event:
        return record
    receivers = [s for s in event.get('segments', []) if s.get('role') == 'receiving' and s.get('pixel_points')]
    if len(receivers) != 1:
        return record
    receiver = receivers[0]
    panel = receiver.get('rink_panel') or {'left_split': 'left', 'right_split': 'right'}[receiver['camera']]
    return {**record, 'proposal': {'time_s': receiver['pixel_points'][0]['time_s'], 'panel': panel,
                                    'receiving_tracker_id': receiver['tracker_id'],
                                    'stationary_interval_s': None,
                                    'fallback': 'aggregate_receiving_segment'}}


def _records_from_aggregate(aggregate_doc):
    """Build throw-effect candidate records directly from aggregate-rink.json."""
    records = []
    ordered = sorted(aggregate_doc.get('events', []),
                     key=lambda e: e['event_prediction']['crossing_time_s'])
    for event in ordered:
        eid = event['candidate_id']
        t_cross = event['event_prediction']['crossing_time_s']
        receivers = [s for s in event.get('segments', [])
                     if s.get('role') == 'receiving' and s.get('pixel_points')]
        if len(receivers) == 1:
            rec = receivers[0]
            panel = rec.get('rink_panel') or {'left_split': 'left', 'right_split': 'right'}[rec['camera']]
            proposal = {
                'time_s': rec['pixel_points'][0]['time_s'],
                'panel': panel,
                'receiving_tracker_id': rec['tracker_id'],
                'stationary_interval_s': None,
            }
        else:
            proposal = {'status': 'unresolved', 'reason': 'missing_or_ambiguous_receiving_segment'}
        records.append({'event_id': eid, 'crossing_time_s': t_cross, 'proposal': proposal})
    return records


def run(*, public_run, states=None, config_path, match_config, output, video=None, track_colours=None,
        aggregate=None, settings=None):
    public_run, output = Path(public_run), Path(output)
    if output.exists():
        raise ValueError('Preserve previous throw-effect output; choose a new directory')
    if states is None and aggregate is None:
        raise ValueError('Either aggregate or states must be provided')
    settings = {**DEFAULTS, **(settings or {})}
    config = json.loads(Path(config_path).read_text())
    hog = json.loads(Path(match_config).read_text())['local_hog_y_m']
    protocol = json.loads((public_run/'protocol.json').read_text())
    aggregate_doc = json.loads(Path(aggregate).read_text()) if aggregate else None
    event_by_id = ({e['candidate_id']: e for e in aggregate_doc['events']} if aggregate_doc else {})
    if states is not None:
        payload = json.loads(Path(states).read_text())
        if payload['source_sha256'] != protocol['source_sha256']:
            raise ValueError('Post-throw states do not match public run')
        records = [_fallback_record(r, event_by_id) for r in payload['events']]
    else:
        agg_source = (aggregate_doc.get('context') or {}).get('source_sha256') or aggregate_doc.get('source_sha256')
        if agg_source and agg_source != protocol['source_sha256']:
            raise ValueError('Aggregate does not match public run')
        records = _records_from_aggregate(aggregate_doc)
    colours = json.loads(Path(track_colours).read_text())['evidence'] if track_colours else None
    tracks, registered = load_tracks_and_registration(public_run/'match-observations.jsonl')
    repaired_tracks = {panel: {tid: list(s) for tid, s in ptracks.items()} for panel, ptracks in tracks.items()}
    repaired_colours = ({panel: _clone_colours(c) for panel, c in colours.items()}
                        if colours else None)
    ends = [r['crossing_time_s'] for r in records[1:]]+[protocol['source_interval_s'][1]]
    swap_history = {}
    events = []
    for r, end in zip(records, ends):
        panel = r['proposal'].get('panel')
        agg_ev = event_by_id.get(r['event_id']) or {}
        hint = agg_ev.get('colour') if isinstance(agg_ev.get('colour'), str) else None
        events.append(effect(
            r, repaired_tracks, house_radius_m=config['house_radius_m'],
            stone_radius_m=config['stone_radius_m'], hog_y_by_panel=hog, settings=settings,
            search_end_s=end, groups=list(config.get('group_to_team', {})) or None,
            colours=(repaired_colours or {}).get(panel),
            registered_times=registered.get(panel),
            delivered_colour_hint=hint,
            mutate_state=True,
            swap_history=swap_history,
        ))
    step_s = (protocol['sample_step_frames'] / protocol['source_fps']
              if protocol.get('sample_step_frames') and protocol.get('source_fps') else None)
    result = {'schema_version': 'curling-throw-effect-v1', 'development': True,
              'source_sha256': protocol['source_sha256'], 'events': events,
              'dimensions': {**{k: config[k] for k in ['house_radius_m', 'stone_radius_m']},
                             'sheet_half_width_m': settings['sheet_half_width_m'], 'hog_y_by_panel_m': hog,
                             **({'sample_step_s': round(step_s, 4)} if step_s is not None else {})},
              'group_to_team': config.get('group_to_team', {}),
              'summary': {'candidates': len(events),
                          'with_board_change': sum(e['status'] == 'review_proposal' for e in events),
                          'unresolved': [e['event_id'] for e in events if e['status'] == 'unresolved'],
                          'collision_swaps_repaired': sum(len(e.get('collision_swaps_repaired', [])) for e in events),
                          'stone_colours': 'per_track_samples' if colours else 'unavailable',
                          'verified_settled_boards': 0, 'physical_identity_verified': False},
              'provenance': {'settings': settings, 'code_sha256': digest(__file__),
                             'input_sha256': {'observations': digest(public_run/'match-observations.jsonl'),
                                              'config': digest(config_path),
                                              'match_config': digest(match_config),
                                              **({'states': digest(states)} if states else {}),
                                              **({'aggregate': digest(aggregate)} if aggregate else {}),
                                              **({'track_colours': digest(track_colours)} if track_colours else {})},
                             'mode': 'Postprocessing replay; saved detection, tracking and geometry unchanged.'}}
    output.mkdir(parents=True)
    (output/'effects.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (output/'effects.js').write_text('window.THROW_EFFECTS='+json.dumps(result, allow_nan=False)+';\n')
    video_url = html.escape(os.path.relpath(Path(video).resolve(), output.resolve()), quote=True) if video else ''
    (output/'index.html').write_text(VIEWER.replace('VIDEO_URL', video_url))
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('public-run', 'states', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--config', dest='config_path', required=True)
    parser.add_argument('--match-config', required=True)
    parser.add_argument('--track-colours')
    parser.add_argument('--aggregate')
    parser.add_argument('--video')
    args = parser.parse_args()
    print(json.dumps(run(**vars(args))['summary']))
