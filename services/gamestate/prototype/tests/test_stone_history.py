import pytest

from prototype.stone_history import histories


def event(id, arrival, settled, change):
    stone = dict(in_play_before=change!='delivered', in_play_after=True, before_m=[0,0], after_m=[0,0],
                 before_tracker_id=4, after_tracker_id=4, change=change, colour='red',
                 colour_differs_along_track=False)
    return dict(event_id=id, crossing_time_s=arrival, arrival_time_s=arrival, settle_interval_s=settled,
                panel='right', stones=[stone])


def observations():
    return [dict(time_s=i, frame_index=i, current_end=1, boards={'right':{'stones':[
        dict(tracker_id=4, height_adjusted_local_m=[0,0])]}}) for i in range(4,11)]


def build(frames):
    events=[event('A',1,[3,4],'delivered'),event('B',7,[9,10],'unchanged')]
    return histories({'events':events},frames,.139,1,1)


def test_uninterrupted_track_across_boards():
    result=build(observations())
    assert result['membership']['B/0']=='A/0'
    assert [r['event'] for r in result['groups']['A/0']]==['A','B']
    assert not result['physical_identity_verified']


@pytest.mark.parametrize('failure', ['missing','rival','end','gap','short'])
def test_same_id_at_endpoints_does_not_bridge_conflict(failure):
    frames=observations()
    if failure=='missing':
        frames[2]['boards']['right']['stones']=[]
    elif failure=='rival':
        frames[2]['boards']['right']['stones'].append(dict(tracker_id=9,height_adjusted_local_m=[.01,.01]))
    elif failure=='end':
        frames[2]['current_end']=2
    elif failure=='gap':
        del frames[2]
    else:
        frames.pop()
    result=build(frames)
    assert result['membership']['B/0']=='B/0'
    assert result['next_events']['A/0']=='B'
    assert result['stops']['A/0']


def test_collision_swap_repair_preserves_cross_throw_stone_history():
    # Throw A repairs 3 <-> 38 at t=2.0; in raw observations, stone 38 sits at [0,0] under raw ID 3.
    a = event('A', 1, [3, 4], 'delivered')
    a['stones'][0].update(before_tracker_id=None, after_tracker_id=38)
    a['collision_swaps_repaired'] = [{'tracker_ids': [3, 38], 'swap_time_s': 2.0}]
    b = event('B', 7, [9, 10], 'unchanged')
    b['stones'][0].update(before_tracker_id=38, after_tracker_id=38)
    frames = [dict(time_s=i, frame_index=i, current_end=1, boards={'right': {'stones': [
        dict(tracker_id=3, height_adjusted_local_m=[0, 0]),
        dict(tracker_id=38, height_adjusted_local_m=[0, -3.0]),
    ]}}) for i in range(4, 11)]
    result = histories({'events': [a, b]}, frames, .139, 1, 1)
    assert result['membership']['B/0'] == 'A/0'
    assert [r['event'] for r in result['groups']['A/0']] == ['A', 'B']
    assert 'A/0' not in result['stops']


def test_inactive_interval_checks_track_presence_initial_gap_and_displayed_end():
    events = [event('A', 1, [3, 4], 'delivered'), event('B', 7, [9, 10], 'unchanged')]

    def make_frames(*, missing_track=False, drop_first=False, change_displayed_end=False):
        rows = []
        for i in range(4, 11):
            if drop_first and i == 4:
                continue
            if i in (4, 5, 6):
                stones = [] if (missing_track and i == 5) else [
                    dict(tracker_id=4, height_adjusted_local_m=None),
                    dict(height_adjusted_local_m=None),  # untracked stone without tracker_id key
                ]
                board = {'registration': {'status': 'geometry_skipped_inactive_interval'}, 'stones': stones}
            else:
                board = {'registration': {'status': 'source_calibration_registered'},
                         'stones': [dict(tracker_id=4, height_adjusted_local_m=[0, 0]),
                                    dict(height_adjusted_local_m=[2.0, 2.0])]}
            disp_end = 2 if (change_displayed_end and i == 5) else 1
            rows.append(dict(time_s=i, frame_index=i, current_end=None,
                             score_observation={'displayed_end': disp_end},
                             boards={'right': board}))
        return rows

    ok = histories({'events': events}, make_frames(), .139, 1, 1)
    assert ok['membership']['B/0'] == 'A/0' and not ok['stops']

    missing = histories({'events': events}, make_frames(missing_track=True), .139, 1, 1)
    assert missing['membership']['B/0'] == 'B/0' and 'missing' in missing['stops']['A/0'].lower()

    init_gap = histories({'events': events}, make_frames(drop_first=True), .139, 1, 1)
    assert init_gap['membership']['B/0'] == 'B/0' and 'gap' in init_gap['stops']['A/0'].lower()

    end_chg = histories({'events': events}, make_frames(change_displayed_end=True), .139, 1, 1)
    assert end_chg['membership']['B/0'] == 'B/0' and 'end changed' in end_chg['stops']['A/0'].lower()


def test_fast_takeout_up_to_5ms_allowed_during_throw():
    # Step = 1 frame at 5 fps (dt = 0.2s). Speed 4.2 m/s -> 0.84 m/step (< 5.0 * 0.2 = 1.0 m).
    a = event('A', 1.0, [3.0, 4.0], 'delivered')
    b = event('B', 5.0, [5.8, 6.0], 'moved')
    b['stones'][0]['after_m'] = [0.0, 0.84]
    frames = []
    for k in range(20, 31):  # t = 4.0 .. 6.0 at 5 fps
        t = round(k * 0.2, 2)
        pos = [0.0, 0.0] if t < 5.2 else [0.0, 0.84]
        frames.append(dict(time_s=t, frame_index=k, current_end=1,
                           boards={'right': {'stones': [dict(tracker_id=4, height_adjusted_local_m=pos)]}}))
    res = histories({'events': [a, b]}, frames, .139, 1, 5)
    assert res['membership']['B/0'] == 'A/0' and not res['stops']

    # Speed 6.0 m/s -> 1.20 m/step (> 5.0 * 0.2 = 1.0 m) still rejected.
    b['stones'][0]['after_m'] = [0.0, 1.20]
    for f in frames:
        if f['time_s'] >= 5.2:
            f['boards']['right']['stones'][0]['height_adjusted_local_m'] = [0.0, 1.20]
    res_fast = histories({'events': [a, b]}, frames, .139, 1, 5)
    assert res_fast['membership']['B/0'] == 'B/0' and 'Abrupt position change' in res_fast['stops']['A/0']


def test_swaps_replayed_in_event_chronological_order():
    # Event 1 swaps (1, 2) at t=3.0; Event 2 swaps (2, 3) at t=2.0 (non-monotonic swap_time_s).
    # In throw_effect.run() order, at t>=3.0: first (1,2) -> l2r={1:2, 2:1}; then (2,3) -> l2r={1:2, 2:3, 3:1}.
    a = event('A', 1, [3, 4], 'delivered')
    a['stones'][0].update(before_tracker_id=None, after_tracker_id=2)
    a['collision_swaps_repaired'] = [{'tracker_ids': [1, 2], 'swap_time_s': 3.0}]
    b = event('B', 7, [9, 10], 'unchanged')
    b['stones'][0].update(before_tracker_id=2, after_tracker_id=2)
    b['collision_swaps_repaired'] = [{'tracker_ids': [2, 3], 'swap_time_s': 2.0}]
    # Under event-order replay, logical 2 maps to raw 3 at t>=4.
    frames = [dict(time_s=i, frame_index=i, current_end=1, boards={'right': {'stones': [
        dict(tracker_id=3, height_adjusted_local_m=[0, 0]),
    ]}}) for i in range(4, 11)]
    res = histories({'events': [a, b]}, frames, .139, 1, 1)
    assert res['membership']['B/0'] == 'A/0' and not res['stops']
