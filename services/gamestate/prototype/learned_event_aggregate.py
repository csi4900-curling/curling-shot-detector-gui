"""Join saved event crossings with per-frame detector and board observations."""
from itertools import zip_longest

EPISODE_MAX_GAP_S = 30.0


def _select_episode(items, crossing_time_s, max_gap_s=EPISODE_MAX_GAP_S):
    """Select the contiguous observation episode containing or nearest ``crossing_time_s``."""
    if not items or crossing_time_s is None:
        return items
    ordered = sorted(items, key=lambda item: item['time_s'])
    episodes = [[ordered[0]]]
    for item in ordered[1:]:
        if item['time_s'] - episodes[-1][-1]['time_s'] > max_gap_s:
            episodes.append([item])
        else:
            episodes[-1].append(item)
    for ep in episodes:
        if ep[0]['time_s'] <= crossing_time_s <= ep[-1]['time_s']:
            return ep
    best = min(
        episodes,
        key=lambda ep: min(
            abs(crossing_time_s - ep[0]['time_s']),
            abs(crossing_time_s - ep[-1]['time_s']),
        ),
    )
    dist = min(
        abs(crossing_time_s - best[0]['time_s']),
        abs(crossing_time_s - best[-1]['time_s']),
    )
    return best if dist <= max_gap_s else []


def make_segment(segment_id, track_id, panel, points, foreign, roles, sample_step_frames, sample_step_s=None):
    geometry = []
    for s in points:
        entry = {
            'time_s': s['time_s'], 'pixel': s['pixel'],
            'top_view_m': s['stone']['ice_plane_local_m'],
            'conditional_height_adjusted_position_m': s['stone']['height_adjusted_local_m'],
            'homography_source_pixels_to_local_metres': s['geometry']['homography_normalized_pixels_to_local_metres'],
            'status': s['geometry']['registration']['status'], 'calibration': s['geometry']['registration'],
            'body_point_support': s['stone'].get('body_point_support'),
            'localization': s['stone'].get('height_correction'),
            'rink_position_m': None,
        }
        if (
            s['stone'].get('geometry_backfilled')
            or (s['stone'].get('height_correction') or {}).get('geometry_backfilled')
            or (s['geometry'].get('registration') or {}).get('geometry_backfilled')
        ):
            entry['geometry_backfilled'] = True
        geometry.append(entry)
    pixel_points = [{k: s[k] for k in ('time_s', 'frame_index', 'pixel', 'confidence')} for s in points]
    return {'segment_id': segment_id, 'camera': panel + '_split', 'role': roles.get(panel, 'unassigned'), 'colour': None,
            'point_kind': 'body_box_center', 'pixel_points': pixel_points, 'geometry_samples': geometry,
            'associated': False, 'physical_identity_verified': False, 'camera_cut_times_s': [],
            'tracker_id': track_id, 'point_coordinate_system': 'normalized full-source 640x360',
            'sample_step_s': sample_step_s,
            'detection_gaps': [{'after_s': a['time_s'], 'before_s': b['time_s']}
                               for a, b in zip(points, points[1:]) if b['frame_index'] - a['frame_index'] > sample_step_frames],
            'foreign_panel_observations': foreign,
            'role_status': 'Configured broadcast camera role, not physical-end identity' if panel in roles else 'Unassigned camera role; physical throwing end unverified'}


def assemble(events, observations, boards, source_size, *, camera_roles=None):
    width, height = source_size
    sample_step_s = events['sample_step_frames'] / events['source_fps'] if events.get('source_fps') else None
    roles = camera_roles or {}
    if set(roles) - {'left', 'right'} or any(v not in ('departure', 'receiving', 'unassigned') for v in roles.values()):
        raise ValueError('Invalid configured camera roles')
    wanted = {e['track_id'] for e in events['events']}
    samples = {k: [] for k in wanted}
    frozen_excluded = {k: [] for k in wanted}
    for raw, state in zip_longest(observations, boards):
        if raw is None or state is None or raw['frame_index'] != state['frame_index'] or raw['time_s'] != state['time_s']:
            raise ValueError('Detector/board streams do not share source frames')
        for obs in raw['tracked_observations']:
            key = obs['track_id']
            if key not in wanted:
                continue
            panel = 'left' if obs['point_normalized'][0] < .5 else 'right'
            board = state['boards'][panel]
            registration = board.get('registration') or {}
            matching = [s for s in board['stones'] if s['tracker_id'] == key and s['pixel'] == obs['pixel']]
            if not matching and registration.get('status') == 'panel_frozen':
                # The observation stage writes no stones for a frozen panel: the picture is not
                # updating, so the frame carries no location for the stone to join against.
                # Exclude the point and keep the exclusion visible on the segment instead of
                # aborting an aggregate that spans the whole match.
                frozen_excluded[key].append({'time_s': raw['time_s'], 'panel': panel,
                                             'frozen_interval_s': registration.get('frozen_interval_s')})
                continue
            if len(matching) != 1:
                raise ValueError('Tracker observation has no unique matching board observation')
            stone = matching[0]
            samples[key].append({'time_s': raw['time_s'], 'frame_index': raw['frame_index'], 'panel': panel,
                                 'pixel': [obs['pixel'][0] * 640 / width, obs['pixel'][1] * 360 / height],
                                 'confidence': obs['confidence'], 'geometry': board, 'stone': stone})
    result = []
    for e in events['events']:
        panel = 'left' if e['crossing_point_normalized'][0] < .5 else 'right'
        panel_points = [s for s in samples[e['track_id']] if s['panel'] == panel]
        panel_excluded = [f for f in frozen_excluded[e['track_id']] if f['panel'] == panel]
        crossing_time_s = e.get('crossing_time_s')
        if crossing_time_s is not None:
            combined = (
                [{'time_s': s['time_s'], '_kind': 'point', '_item': s} for s in panel_points]
                + [{'time_s': f['time_s'], '_kind': 'excluded', '_item': f} for f in panel_excluded]
            )
            episode = _select_episode(combined, crossing_time_s)
            points = [row['_item'] for row in episode if row['_kind'] == 'point']
            excluded = [row['_item'] for row in episode if row['_kind'] == 'excluded']
        else:
            points = panel_points
            excluded = panel_excluded
        foreign = sum(s['panel'] != panel for s in samples[e['track_id']])
        segment = make_segment(e['id'] + ':primary', e['track_id'], panel, points, foreign, roles,
                               events['sample_step_frames'], sample_step_s)
        if excluded:
            intervals = sorted({tuple(f['frozen_interval_s']) for f in excluded if f['frozen_interval_s']})
            segment['frozen_panel_excluded_points'] = len(excluded)
            segment['frozen_panel_excluded_interval_s'] = [list(iv) for iv in intervals]
            segment['frozen_panel_excluded_status'] = (
                'Source panel picture did not change across these intervals; no stone position '
                'is observable there, so the points are excluded rather than bridged'
            )
        pixel_points = segment['pixel_points']
        result.append({'candidate_id': e['id'], 'event_prediction': {**e, 'observed_track_points': pixel_points},
                       'segments': [segment], 'cross_view_links': [],
                       'failure_reasons': ['cross_view_identity_unresolved'] + (
                           ['tracker_label_observed_in_both_panels'] if foreign else []),
                       'other_camera_evidence': 'Retained in match-observations.jsonl, not assigned to this stone'})
    return {'schema_version': 'learned-primary-track-bridge-v1', 'source_interval_s': events['source_interval_s'],
            'context': {'source_sha256': events['source_sha256']}, 'events': result,
            'scope': 'Typed primary crossing tracks; physical identity and metric accuracy remain unverified',
            'physical_identity_verified': False, 'handoff_development_enabled': False}
