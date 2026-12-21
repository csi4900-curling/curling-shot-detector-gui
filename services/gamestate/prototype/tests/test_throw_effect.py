import json

from prototype.throw_effect import DEFAULTS, VIEWER, colour_at, effect, repair_collision_swaps, run, throw_extents

GEOMETRY = dict(house_radius_m=1.829, stone_radius_m=0.139, hog_y_by_panel={'right': 6.401},
                settings=DEFAULTS)


def still(position, start, end):
    return [(round(start+i*0.1, 1), position) for i in range(round((end-start)*10)+1)]


def record(tracker_id=9):
    return {'event_id': 'L1', 'crossing_time_s': 8.0,
            'proposal': {'time_s': 30.0, 'panel': 'right', 'receiving_tracker_id': tracker_id,
                         'stationary_interval_s': [29.0, 31.0]}}


def delivered():
    # Enters beyond the hog line, travels to the tee by 15 s, then rests.
    moving = [(round(10+i*0.1, 1), [0.0, 8.0-8.0*i/50]) for i in range(51)]
    return moving+still([0.0, 0.0], 15.1, 40.0)


def test_struck_stone_in_play_before_the_event_is_not_scored_as_a_delivery():
    """A stone already lying in play just before the event was struck; it is not this delivery."""
    resting = still([0.0, 5.0], 0.0, 99.0)
    struck = resting + [(round(99.1 + i * 0.1, 1), [0.0, 5.0 + i * 0.2]) for i in range(20)]
    struck += still([0.0, 9.0], 101.1, 140.0)
    later = dict(record(), crossing_time_s=100.0)
    result = effect(later, {'right': {9: struck}}, search_end_s=140.0, **GEOMETRY)
    assert result['status'] == 'unresolved'
    assert result['reason'] == 'delivered_stone_already_in_play_before_event'
    assert result['delivered_tracker_id'] == 9


def test_reused_tracker_id_anchors_the_window_at_this_event():
    """A tracker ID first seen long before the event must not drag the window back to it."""
    far = still([0.0, 9.0], 0.0, 99.0)  # beyond the hog line, never in play
    moving = [(round(99.1 + i * 0.1, 1), [0.0, 9.0 - 9.0 * i / 50]) for i in range(51)]
    track = far + moving + still([0.0, 0.0], 104.2, 140.0)
    later = dict(record(), crossing_time_s=100.0)
    result = effect(later, {'right': {9: track}}, search_end_s=140.0, **GEOMETRY)
    assert result['status'] == 'review_proposal'
    assert result['arrival_time_s'] >= 99.9  # anchored at this event, not at the earlier stone
    # Half-window medians can accept a window starting up to half a window before rest.
    assert result['settle_interval_s'][0] >= 103.0


def test_moving_stone_already_past_the_hog_line_is_still_a_delivery():
    """A sample just before the interpolated crossing can already map past the hog line."""
    track = [(round(90.0 + i * 0.2, 1), [0.0, 8.0 - 0.1 * i]) for i in range(31)]
    track += still([0.0, 5.0], 96.2, 140.0)
    later = dict(record(), crossing_time_s=93.32)
    result = effect(later, {'right': {9: track}}, search_end_s=140.0, **GEOMETRY)
    assert result['status'] == 'review_proposal'
    assert result.get('reason') is None


def test_board_is_taken_at_first_quiet_window_not_later_handling():
    guard = still([1.0, 3.0], 0.0, 25.0)+[(round(25.1+i*0.1, 1), [1.0+i*0.05, 3.0]) for i in range(50)]
    result = effect(record(), {'right': {9: delivered(), 1: guard}}, search_end_s=40.0, **GEOMETRY)
    assert result['status'] == 'review_proposal'
    # Half-window medians can accept a window starting up to half a window before rest.
    assert 14.0 <= result['settle_interval_s'][0] <= 16.0
    assert result['counts'] == {'delivered': 1, 'moved': 0, 'unchanged': 1,
                                'left_view_or_lost': 0, 'appeared_unexplained': 0}


def test_struck_stone_is_reported_with_path_and_out_of_play_status():
    struck = still([0.0, 0.5], 0.0, 14.0)+[(round(14.1+i*0.1, 1), [0.0, 0.5-i*0.15]) for i in range(20)]
    struck += still([0.0, -2.5], 16.1, 40.0)
    result = effect(record(), {'right': {9: delivered(), 2: struck}}, search_end_s=40.0, **GEOMETRY)
    row = next(s for s in result['stones'] if s['before_tracker_id'] == 2)
    assert row['change'] == 'moved' and row['in_play_before'] and not row['in_play_after']
    assert abs(row['displacement_m']-3.0) < 0.05
    assert '2' in result['paths'] and result['in_play'] == {'before': 1, 'after': 1, 'changed': 2}


def test_resting_stone_with_new_tracker_id_is_relinked_by_position_only_when_close():
    tracks = {'right': {9: delivered(), 3: still([1.0, 1.0], 0.0, 12.0), 4: still([1.03, 1.0], 12.5, 40.0),
                        5: still([-1.0, 1.0], 0.0, 12.0), 6: still([-1.5, 1.0], 12.5, 40.0)}}
    result = effect(record(), tracks, search_end_s=40.0, **GEOMETRY)
    links = {s['before_tracker_id']: (s['after_tracker_id'], s['link'], s['change']) for s in result['stones']}
    assert links[3] == (4, 'stationary_position', 'unchanged')
    assert links[5] == (None, None, 'left_view_or_lost')
    assert result['counts']['appeared_unexplained'] == 1


def test_unobserved_delivered_stone_that_returns_blocks_the_quiet_window():
    samples = [s for s in delivered() if not 12.0 <= s[0] <= 14.0]
    result = effect(record(), {'right': {9: samples}}, search_end_s=40.0, **GEOMETRY)
    assert result['settle_interval_s'][0] >= 14.0


def test_missing_receiver_and_never_quiet_board_stay_unresolved():
    missing = {'event_id': 'L2', 'crossing_time_s': 1.0, 'proposal': {'status': 'unresolved', 'reason': 'x'}}
    assert effect(missing, {}, search_end_s=40.0, **GEOMETRY)['status'] == 'unresolved'
    result = effect(record(), {'right': {9: delivered()}}, search_end_s=14.0, **GEOMETRY)
    assert result['reason'] == 'no_quiet_board_interval_before_next_candidate'


def test_missing_metric_observations_do_not_establish_a_quiet_board():
    missing = [(time, None) for time, _ in delivered()]
    result = effect(record(), {'right': {9: missing}}, search_end_s=40, **GEOMETRY)
    assert result['reason'] == 'no_quiet_board_interval_before_next_candidate'


def test_delivered_stone_that_leaves_play_keeps_its_path_and_is_not_on_the_board():
    through = [(round(10+i*0.1, 1), [0.0, 8.0-12.0*i/50]) for i in range(51)]
    result = effect(record(), {'right': {9: through, 1: still([1.0, 1.0], 0.0, 40.0)}}, search_end_s=40.0, **GEOMETRY)
    assert result['status'] == 'review_proposal' and result['in_play'] == {'before': 1, 'after': 1, 'changed': 0}
    assert not any(s['in_play_after'] for s in result['stones'] if s['after_tracker_id'] == 9)
    assert len(result['paths']['9']) == 51


def aggregate_event(candidate, crossing, tracker_id, samples):
    points = [{'time_s': t} for t, _ in samples]
    return {'candidate_id': candidate, 'event_prediction': {'crossing_time_s': crossing},
            'segments': [{'segment_id': candidate+':primary', 'role': 'departure', 'pixel_points': [{'time_s': crossing}]},
                         {'segment_id': candidate+':receiving', 'role': 'receiving', 'rink_panel': 'right',
                          'tracker_id': tracker_id, 'pixel_points': points, 'geometry_samples': list(points)}]}


def test_receiving_trajectory_display_ends_at_quiet_board_and_aggregate_keeps_all_samples(tmp_path):
    # The delivered stone rests at 15 s and is carried away from 25 s; a second event never rests.
    handled = delivered()[:150]+[(round(25+i*0.1, 1), [i*0.1, 0.0]) for i in range(150)]
    restless = [(round(50+i*0.1, 1), [0.0, 6.0-i*0.05]) for i in range(100)]
    with (tmp_path/'observations.jsonl').open('w') as stream:
        for t in sorted({t for rows in (handled, restless) for t, _ in rows}):
            stones = [{'tracker_id': k, 'height_adjusted_local_m': dict(rows)[t]}
                      for k, rows in ((9, handled), (7, restless)) if t in dict(rows)]
            stream.write(json.dumps({'time_s': t, 'boards': {'right': {'stones': stones}}})+'\n')
    aggregate = {'source_interval_s': [0, 60], 'events': [aggregate_event('L1', 8.0, 9, handled),
                                                          aggregate_event('L2', 48.0, 7, restless)]}
    receiver = aggregate['events'][0]['segments'][1]
    receiver['geometry_samples'] = [{'time_s': time, 'rink_position_m': position} for time, position in handled]
    receiver['rink_last_time_s'] = handled[-1][0]
    full, view = throw_extents(aggregate, tmp_path/'observations.jsonl', house_radius_m=1.829,
                               stone_radius_m=0.139, hog_y_by_panel={'right': 6.401})
    extent = full['events'][0]['throw_extent']
    assert extent['status'] == 'quiet_board_proposal'
    assert 16.0 <= extent['quiet_interval_s'][1] <= 18.0
    assert extent['end_time_s'] == round(extent['quiet_interval_s'][1] + DEFAULTS['quiet_tail_s'], 3) < 25
    assert len(full['events'][0]['segments'][1]['pixel_points']) == len(handled)
    shown = view['events'][0]['segments'][1]
    assert shown['rink_last_time_s'] == shown['geometry_samples'][-1]['time_s']
    assert shown['rink_last_m'] == shown['geometry_samples'][-1]['rink_position_m']
    assert shown['rink_sample_count'] == len(shown['geometry_samples'])
    assert full['events'][0]['segments'][1]['rink_last_time_s'] == handled[-1][0]
    assert shown['pixel_points'][-1]['time_s'] <= extent['end_time_s'] < 25
    assert len(shown['geometry_samples']) == len(shown['pixel_points'])
    assert shown['samples_after_throw_end_not_displayed'] == len(handled)-len(shown['pixel_points'])
    assert view['events'][0]['segments'][0] == aggregate['events'][0]['segments'][0]
    assert full['events'][1]['throw_extent']['reason'] == 'no_quiet_board_interval_before_next_candidate'
    assert len(view['events'][1]['segments'][1]['pixel_points']) == len(restless)


def test_colour_uses_sample_nearest_in_time_and_flags_inconsistency():
    evidence = {'7': {'samples': [{'time_s': 10, 'prediction': 'red'}, {'time_s': 90, 'prediction': 'yellow'}]}}
    assert colour_at(evidence, 7, 20) == ('red', True)
    assert colour_at(evidence, 7, 80) == ('yellow', True)
    assert colour_at(evidence, 8, 20) == (None, None)
    # A stone already on the board keeps its colour from before the throw arrived.
    assert colour_at(evidence, 7, 80, not_after=True) == ('red', True)
    assert colour_at(evidence, 7, 5, not_after=True) == ('red', True)


def test_moving_stone_that_vanishes_mid_window_does_not_settle_in_play():
    struck = still([0.0, 0.5], 0.0, 14.0)+[(round(14.1+i*0.1, 1), [-0.14*i, 0.5-0.05*i]) for i in range(17)]
    result = effect(record(), {'right': {9: delivered(), 2: struck}}, search_end_s=40.0, **GEOMETRY)
    assert result['settle_interval_s'][0] >= 16.0
    row = next(s for s in result['stones'] if s['before_tracker_id'] == 2)
    assert row['change'] == 'left_view_or_lost'


def test_run_uses_aggregate_receiver_when_motion_model_saw_no_stop(tmp_path):
    public = tmp_path/'run'; public.mkdir()
    (public/'protocol.json').write_text(json.dumps({'source_sha256': 'h', 'source_interval_s': [0, 40]}))
    through = [(round(10+i*0.1, 1), [0.0, 8.0-12.0*i/50]) for i in range(51)]
    tracks = {9: through, 1: still([1.0, 1.0], 0.0, 40.0)}
    times = sorted({t for rows in tracks.values() for t, _ in rows})
    with (public/'match-observations.jsonl').open('w') as stream:
        for t in times:
            stones = [{'tracker_id': k, 'height_adjusted_local_m': dict(rows).get(t)}
                      for k, rows in tracks.items() if t in dict(rows)]
            stream.write(json.dumps({'time_s': t, 'boards': {'right': {'stones': stones}}})+'\n')
    states = {'source_sha256': 'h', 'events': [{'event_id': 'L1', 'crossing_time_s': 8.0,
              'proposal': {'status': 'unresolved', 'reason': 'no_observed_moving_to_stationary_transition'}}]}
    aggregate = {'events': [aggregate_event('L1', 8.0, 9, through)]}
    for name, value in [('states.json', states), ('aggregate.json', aggregate),
                        ('state.json', {'house_radius_m': 1.829, 'stone_radius_m': 0.139,
                                        'group_to_team': {'red': 'A', 'yellow': 'B'}}),
                        ('match.json', {'local_hog_y_m': {'right': 6.401}})]:
        (tmp_path/name).write_text(json.dumps(value))
    result = run(public_run=public, states=tmp_path/'states.json', config_path=tmp_path/'state.json',
                 match_config=tmp_path/'match.json', output=tmp_path/'throws', aggregate=tmp_path/'aggregate.json')
    assert result['summary']['with_board_change'] == 1
    assert result['events'][0]['status'] == 'review_proposal'
    assert not any(s['in_play_after'] for s in result['events'][0]['stones'] if s['after_tracker_id'] == 9)


def test_run_writes_viewer_and_refuses_to_overwrite(tmp_path):
    public = tmp_path/'run'; public.mkdir()
    (public/'protocol.json').write_text(json.dumps({'source_sha256': 'h', 'source_interval_s': [0, 40]}))
    tracks = {9: delivered(), 1: still([1.0, 1.0], 0.0, 40.0)}
    times = sorted({t for rows in tracks.values() for t, _ in rows})
    with (public/'match-observations.jsonl').open('w') as stream:
        for t in times:
            stones = [{'tracker_id': k, 'height_adjusted_local_m': dict(rows).get(t)}
                      for k, rows in tracks.items() if t in dict(rows)]
            stream.write(json.dumps({'time_s': t, 'boards': {'right': {'stones': stones}}})+'\n')
    for name, value in [('states.json', {'source_sha256': 'h', 'events': [record()]}),
                        ('state.json', {'house_radius_m': 1.829, 'stone_radius_m': 0.139,
                                        'group_to_team': {'red': 'A', 'yellow': 'B'}}),
                        ('match.json', {'local_hog_y_m': {'right': 6.401}})]:
        (tmp_path/name).write_text(json.dumps(value))
    arguments = dict(public_run=public, states=tmp_path/'states.json', config_path=tmp_path/'state.json',
                     match_config=tmp_path/'match.json', output=tmp_path/'throws')
    result = run(**arguments)
    assert result['summary']['with_board_change'] == 1
    assert result['events'][0]['points_lying_after']['status'] == 'unresolved'
    assert 'effects.js' in (tmp_path/'throws/index.html').read_text()
    try:
        run(**arguments)
    except ValueError:
        pass
    else:
        raise AssertionError('existing output must be preserved')


def test_mutate_state_swap_history_resolves_later_swapped_receiving_tracker_id():
    # Throw 1 repairs collision swap 4 <-> 104 at t=16.0 with mutate_state=True.
    # After swap, raw ID 4 at t>=16 lives under logical key 104.
    # Throw 2 at crossing=60.0 references raw receiving_tracker_id=4 (reused ID);
    # swap_history must resolve it to logical 104!
    t_pre = [round(10.0 + i * 0.2, 1) for i in range(30)]   # 10.0 .. 15.8
    t_post = [round(16.0 + i * 0.2, 1) for i in range(45)]  # 16.0 .. 24.8
    t_th2 = [round(60.0 + i * 0.2, 1) for i in range(40)]   # 60.0 .. 67.8

    t4_raw = [(t, [0.73, 0.72]) for t in t_pre]
    for i, t in enumerate(t_post):
        frac = min(1.0, i / 10.0)
        t4_raw.append((t, [0.76 + 0.71 * frac, 1.05 - 0.13 * frac]))
    # Raw tracker 4 is later reused as the delivered stone in Throw 2 (60..67.8s):
    for t in t_th2:
        t4_raw.append((t, [0.0, max(0.0, 7.0 - (t - 60.0) * 1.4)]))

    t104_raw = [(t, [0.66, 1.13 + (15.8 - t) * 1.4]) for t in t_pre if t >= 12.0]
    for i, t in enumerate(t_post):
        frac = min(1.0, i / 10.0)
        t104_raw.append((t, [0.71 - 0.08 * frac, 0.66 - 3.12 * frac]))

    tracks = {'right': {4: t4_raw, 104: t104_raw}}
    colours = {
        '4': {'samples': [{'time_s': 11.0, 'prediction': 'red'}, {'time_s': 24.0, 'prediction': 'yellow'}]},
        '104': {'samples': [{'time_s': 13.0, 'prediction': 'yellow'}, {'time_s': 20.0, 'prediction': 'red'}]},
    }
    swap_history = {}
    rec1 = {'event_id': 'T1', 'crossing_time_s': 11.0,
            'proposal': {'time_s': 20.0, 'panel': 'right', 'receiving_tracker_id': 104}}
    res1 = effect(rec1, tracks, search_end_s=55.0, colours=colours, groups=['red', 'yellow'],
                  mutate_state=True, swap_history=swap_history, **GEOMETRY)
    assert len(res1['collision_swaps_repaired']) == 1

    rec2 = {'event_id': 'T2', 'crossing_time_s': 60.0,
            'proposal': {'time_s': 66.0, 'panel': 'right', 'receiving_tracker_id': 4}}
    res2 = effect(rec2, tracks, search_end_s=70.0, colours=colours, groups=['red', 'yellow'],
                  mutate_state=True, swap_history=swap_history, **GEOMETRY)
    assert res2['status'] == 'review_proposal'
    assert res2['delivered_tracker_id'] == 104
    assert res2['raw_delivered_tracker_id'] == 4


def test_colour_at_not_after_fallback_explicitly_labeled():
    evidence = {'7': {'samples': [{'time_s': 20.0, 'prediction': 'red'}]}}
    assert colour_at(evidence, 7, 5.0, not_after=True, return_fallback=True) == ('red', False, True)
    assert colour_at(evidence, 7, 25.0, not_after=True, return_fallback=True) == ('red', False, False)

    # Resting stone 1 has only a post-arrival sample at t=25s -> fallback basis must be explicit.
    colours = {
        '1': {'samples': [{'time_s': 25.0, 'prediction': 'red'}]},
        '9': {'samples': [{'time_s': 14.0, 'prediction': 'yellow'}]},
    }
    res = effect(record(), {'right': {9: delivered(), 1: still([0.8, 0.8], 0.0, 40.0)}},
                 search_end_s=40.0, colours=colours, groups=['red', 'yellow'], **GEOMETRY)
    row1 = next(s for s in res['stones'] if s['before_tracker_id'] == 1)
    assert row1['colour'] == 'red'
    assert row1['colour_basis'] == 'first_track_sample_after_arrival_fallback'


def test_points_lying_keeps_pre_arrival_colour_and_emits_in_house_colour_warnings():
    # Resting red stone at (0.1, 0.1) has a late clearing sample predicted yellow at t=25s.
    # It must still count as red for points_lying while emitting an explicit warning.
    colours = {
        '1': {'samples': [{'time_s': 5.0, 'prediction': 'red'}, {'time_s': 25.0, 'prediction': 'yellow'}]},
        '9': {'samples': [{'time_s': 14.0, 'prediction': 'yellow'}]},
    }
    res = effect(record(), {'right': {9: delivered(), 1: still([0.1, 0.1], 0.0, 40.0)}},
                 search_end_s=40.0, colours=colours, groups=['red', 'yellow'], **GEOMETRY)
    pts = res['points_lying_after']
    assert pts['conditional_points_by_group'] == {'red': 0, 'yellow': 1}
    assert len(pts['in_house_colour_warnings']) == 1
    w = pts['in_house_colour_warnings'][0]
    assert w['tracker_id'] == 1
    assert w['colour_used'] == 'red'
    assert w['colour_differs_after_throw'] is True
    assert w['colour_differs_along_track'] is True


def test_quiet_interval_and_pre_hog_fallback_ignore_reused_tracker_id_outside_window():
    # Delivered stone 9 exits play by t=15s, then ID 9 is reused in play at t=200s (beyond search_end_s=40s).
    through = [(round(10 + i * 0.1, 1), [0.0, 8.0 - 12.0 * i / 50]) for i in range(51)]
    reused_later = still([0.0, 0.0], 200.0, 210.0)
    res = effect(record(), {'right': {9: through + reused_later, 1: still([1.0, 1.0], 0.0, 40.0)}},
                 search_end_s=40.0, **GEOMETRY)
    assert res['status'] == 'review_proposal'
    assert res['settle_interval_s'][0] <= 17.0

    # Reused ID 20 appeared near hog at t=0..2s, then arrives far beyond hog at t=105s with unregistered pre-arrival.
    t_reg = [round(105.4 + i * 0.2, 1) for i in range(65)]
    t_del = (
        [(round(i * 0.2, 1), [0.0, 6.0]) for i in range(10)]
        + [(round(104.8 + i * 0.2, 1), None) for i in range(3)]
        + [(t, [0.5, max(0.5, 12.0 - (t - 105.4) * 1.4)]) for t in t_reg]
    )
    t10 = [(t, [0.1, 0.1]) for t in t_reg]
    rec = {'event_id': 'M2', 'crossing_time_s': 105.0,
           'proposal': {'time_s': 114.0, 'panel': 'right', 'receiving_tracker_id': 20}}
    res2 = effect(rec, {'right': {10: t10, 20: t_del}}, search_end_s=118.0,
                  registered_times=t_reg, **GEOMETRY)
    assert res2['before_window_basis'] == 'registered_pre_hog_fallback'
    assert res2['in_play']['before'] == 1


def test_throw_extents_returns_unresolved_when_reused_track_ends_before_crossing(tmp_path):
    old_track = still([0.0, 1.0], 0.0, 10.0)
    with (tmp_path / 'obs.jsonl').open('w') as stream:
        for t, p in old_track:
            stream.write(json.dumps({'time_s': t, 'boards': {'right': {'stones': [
                {'tracker_id': 9, 'height_adjusted_local_m': p}
            ]}}}) + '\n')
    agg = {'source_interval_s': [0.0, 140.0], 'events': [aggregate_event('L1', 100.0, 9, old_track)]}
    full, _ = throw_extents(agg, tmp_path / 'obs.jsonl', house_radius_m=1.829,
                            stone_radius_m=0.139, hog_y_by_panel={'right': 6.401})
    assert full['events'][0]['throw_extent']['status'] == 'unresolved'
    assert full['events'][0]['throw_extent']['reason'] == 'delivered_track_ends_before_event'


def test_repair_collision_swaps_disjoint_colour_cutoffs_at_30hz():
    # At 30 Hz (dt = 1/30 s < 0.05 s), colour samples right at t_prev and t_cur must not cross cutoffs.
    t_prev = 10.0
    t_cur = round(10.0 + 1.0 / 30.0, 6)
    panel_tracks = {
        4: [(t_prev, [0.0, 0.0]), (t_cur, [0.0, 0.50])],
        104: [(t_prev, [0.0, 0.45]), (t_cur, [0.0, 0.02])],
    }
    colours = {
        '4': {'samples': [{'time_s': t_prev, 'prediction': 'red'}, {'time_s': t_cur, 'prediction': 'yellow'}]},
        '104': {'samples': [{'time_s': t_prev, 'prediction': 'yellow'}, {'time_s': t_cur, 'prediction': 'red'}]},
    }
    swaps = repair_collision_swaps(
        panel_tracks, colours, 104, 9.5, 10.5, 0.139, lambda p: True,
    )
    assert len(swaps) == 1
    assert swaps[0]['basis'] == 'opposite_colour_and_kinematic_collision_swap'


def test_stationary_linking_and_occlusion_recovery_mark_many_to_one_ambiguous():
    # Two before-stones (3 and 4, separated by 0.16m) are both within stone_radius_m (0.139m)
    # of one free after-stone (10 at midpoint [1.0, 1.0]). Neither may greedily claim 10!
    tracks = {'right': {
        9: delivered(),
        3: still([0.92, 1.0], 0.0, 12.0),
        4: still([1.08, 1.0], 0.0, 12.0),
        10: still([1.00, 1.0], 12.5, 40.0),
    }}
    res = effect(record(), tracks, search_end_s=40.0, **GEOMETRY)
    by_before = {s['before_tracker_id']: s for s in res['stones'] if s['before_tracker_id'] is not None}
    assert by_before[3]['after_tracker_id'] is None
    assert by_before[4]['after_tracker_id'] is None
    assert len(res['ambiguous_stationary_links']) == 2

    # Same for post-settle occlusion recovery: two unlinked before-stones (separated by 0.16m > stone_radius_m)
    # both within 0.10m of one reappearing track.
    tracks_occ = {'right': {
        9: delivered(),
        3: still([0.92, 1.0], 0.0, 12.0),
        4: still([1.08, 1.0], 0.0, 12.0),
        11: still([1.00, 1.0], 22.0, 26.0),
    }}
    res_occ = effect(record(), tracks_occ, search_end_s=40.0, **GEOMETRY)
    assert res_occ['occluded_stones_recovered'] == []
    assert any(a['reason'] == 'ambiguous_occlusion_recovery' for a in res_occ['ambiguous_stationary_links'])


def test_viewer_html_selects_active_spin_view_filmstrip():
    assert 'const strip=useRec?(rc.filmstrip||null):(s.filmstrip||rc.filmstrip);' in VIEWER
