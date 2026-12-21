import json
import numpy as np
import pytest

from prototype.detection_cache import digest
from prototype.match_score_and_rocks import (
    _ocr_snapshot_after,
    build,
    rock_pair_label,
    segment_ends,
    throw_direction,
    throw_kinematics,
)
from prototype.throw_revolutions import estimate_period, fixed_rate_loop_sense, frame_boxes, lag_curve, registered_crops


def test_segment_ends_detects_direction_reversals_and_ignores_single_glitch():
    throws = (
        [{'direction': 'left_to_right'}] * 6
        + [{'direction': 'right_to_left'}]  # isolated single-throw glitch
        + [{'direction': 'left_to_right'}] * 4
        + [{'direction': 'right_to_left'}] * 8
    )
    ends = segment_ends(throws)
    assert ends[:11] == [1] * 11
    assert ends[11:] == [2] * 8
    assert rock_pair_label(1) == '1-2 (Lead)'
    assert rock_pair_label(4) == '3-4 (Second)'
    assert rock_pair_label(7) == '7-8 (Fourth/Skip)'
    # An unresolved false-positive candidate inside a 16-throw end must not overflow into a fake end.
    with_fp = (
        [{'direction': 'left_to_right', 'board_status': 'review_proposal'}] * 8
        + [{'direction': 'left_to_right', 'board_status': 'unresolved'}]
        + [{'direction': 'left_to_right', 'board_status': 'review_proposal'}] * 8
        + [{'direction': 'right_to_left', 'board_status': 'review_proposal'}] * 6
    )
    ends_fp = segment_ends(with_fp)
    assert ends_fp[:17] == [1] * 17
    assert ends_fp[17:] == [2] * 6


def test_match_score_and_rocks_separates_provisional_board_and_ocr_unknown(tmp_path):
    agg = {
        'events': [
            {'candidate_id': 'E1', 'colour': 'red', 'segments': [{'role': 'departure', 'rink_panel': 'left'}, {'role': 'receiving', 'rink_panel': 'right', 'geometry_samples': [{'time_s': 10.0, 'rink_position_m': [0.0, 6.0]}, {'time_s': 11.0, 'rink_position_m': [0.0, 4.0]}, {'time_s': 12.0, 'rink_position_m': [0.1, 2.0]}, {'time_s': 13.0, 'rink_position_m': [0.2, 0.5]}]}]},
            {'candidate_id': 'E2', 'colour': 'yellow', 'segments': [{'role': 'departure', 'rink_panel': 'left'}, {'role': 'receiving', 'rink_panel': 'right', 'geometry_samples': []}]},
            {'candidate_id': 'E3', 'colour': 'red', 'segments': [{'role': 'departure', 'rink_panel': 'right'}, {'role': 'receiving', 'rink_panel': 'left', 'geometry_samples': []}]},
            {'candidate_id': 'E4', 'colour': 'yellow', 'segments': [{'role': 'departure', 'rink_panel': 'right'}, {'role': 'receiving', 'rink_panel': 'left', 'geometry_samples': []}]},
        ]
    }
    eff = {
        'source_sha256': 'abc',
        'events': [
            {'event_id': 'E1', 'crossing_time_s': 10.0, 'status': 'review_proposal', 'panel': 'right', 'settle_interval_s': [14.0, 16.0], 'stones': [{'change': 'delivered', 'colour': 'red', 'colour_differs_along_track': False}], 'points_lying_after': {'conditional_points_by_group': {'red': 1, 'yellow': 0}}},
            {'event_id': 'E2', 'crossing_time_s': 40.0, 'status': 'review_proposal', 'panel': 'right', 'settle_interval_s': [50.0, 52.0], 'stones': [{'change': 'delivered', 'colour': 'yellow', 'colour_differs_along_track': False}], 'points_lying_after': {'conditional_points_by_group': {'red': 0, 'yellow': 2}}},
            {'event_id': 'E3', 'crossing_time_s': 120.0, 'status': 'review_proposal', 'panel': 'left', 'settle_interval_s': [130.0, 132.0], 'stones': [{'change': 'delivered', 'colour': 'red', 'colour_differs_along_track': False}], 'points_lying_after': {'conditional_points_by_group': {'red': 1, 'yellow': 0}}},
            {'event_id': 'E4', 'crossing_time_s': 160.0, 'status': 'review_proposal', 'panel': 'left', 'settle_interval_s': [170.0, 172.0], 'stones': [{'change': 'delivered', 'colour': 'yellow', 'colour_differs_along_track': False}], 'points_lying_after': {'conditional_points_by_group': {'red': 1, 'yellow': 0}}},
        ],
    }
    state = {'group_to_team': {'red': 'CAN', 'yellow': 'SWE'}}
    agg_p = tmp_path / 'agg.json'; agg_p.write_text(json.dumps(agg))
    eff_p = tmp_path / 'eff.json'; eff_p.write_text(json.dumps(eff))
    st_p = tmp_path / 'state.json'; st_p.write_text(json.dumps(state))
    out_p = tmp_path / 'sr.json'

    res = build(aggregate=agg_p, effects=eff_p, state_config=st_p, output=out_p)
    assert res['summary']['inferred_ends'] == 2
    assert res['summary']['provisional_final_total_from_board'] == {'CAN': 1, 'SWE': 2}
    assert res['ends'][0]['ocr_running_total_observation'] is None
    assert not res['summary']['official_scoring_verified']
    assert not res['summary']['physical_rock_identity_verified']
    assert len(res['rock_pair_summary']) == 2


def test_revolutions_lag_curve_and_fixed_rate_sense_on_synthetic_rotating_blob():
    # Create 150 frames (5 seconds @ 30 fps) with a coloured blob rotating at period T=2.0s (0.5 Hz).
    fps = 30.0
    t = np.arange(150) / fps
    period_s = 2.0
    images = []
    yy, xx = np.mgrid[0:40, 0:64]
    for ti in t:
        img = np.full((40, 64, 3), 180, dtype=np.uint8)
        ang = 2 * np.pi * ti / period_s
        cx = 32 + 12 * np.cos(ang)
        cy = 14 + 5 * np.sin(ang)
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 25
        img[mask] = (20, 20, 220)  # bright red handle marker
        images.append(img)
    images = np.asarray(images)
    curve = lag_curve(t, images, min_overlap_s=1.2)
    est = estimate_period(curve)
    assert est is not None and est['basis'] == 'full_turn_peak'
    assert abs(est['period_s'] - period_s) < 0.15
    sense = fixed_rate_loop_sense(t, images, est['rate_hz'])
    assert sense['screen_loop_sense'] == 'clockwise'
    assert sense['explained_fraction'] > 0.8


def test_right_to_left_departure_uses_own_hog_crossing_for_spin_window(tmp_path):
    # Right-to-left throw: primary crossing_time_s is on the LEFT receiving panel (t=100s),
    # while the RIGHT departure segment crossed its own hog line at t=82s and ended at t=88s.
    import cv2
    from prototype.throw_revolutions import run as run_revolutions

    fps = 30.0
    video_path = tmp_path / 'clip.mp4'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (160, 120))
    yy, xx = np.mgrid[0:120, 0:160]
    for fi in range(300):  # 0..10s
        frame = np.full((120, 160, 3), 180, dtype=np.uint8)
        ti = fi / fps
        ang = 2 * np.pi * ti / 2.0  # 2.0s period
        cx = 80 + 10 * np.cos(ang)
        cy = 50 + 4 * np.sin(ang)
        frame[((xx - cx) ** 2 + (yy - cy) ** 2) <= 20] = (20, 20, 220)
        writer.write(frame)
    writer.release()

    pub = tmp_path / 'obs'; pub.mkdir()
    (pub / 'protocol.json').write_text(json.dumps({'source_sha256': digest(video_path), 'source_fps': fps, 'sample_step_frames': 3}))
    with (pub / 'match-observations.jsonl').open('w') as f:
        for fi in range(0, 300, 3):
            f.write(json.dumps({
                'frame_index': fi, 'time_s': fi / fps,
                'boards': {'left': {'stones': []}, 'right': {'stones': [{
                    'tracker_id': 7, 'bbox_xyxy': [50.0, 30.0, 110.0, 90.0],
                    'body_point_support': {'status': 'full_body_box'},
                }]}},
            }) + '\n')

    # Primary crossing is at 25.0s (receiving left panel), way past the right departure (0..9.9s)!
    agg = {'events': [{
        'candidate_id': 'R1',
        'event_prediction': {'crossing_time_s': 25.0},
        'segments': [{
            'role': 'departure', 'rink_panel': 'right', 'camera': 'right_split', 'tracker_id': 7,
            'pixel_points': [{'time_s': 0.0}, {'time_s': 9.9}],
            'hog_crossing_evidence': {'crossing_time_s': 4.5},
        }],
    }]}
    eff = {'events': [{'event_id': 'R1', 'status': 'review_proposal', 'panel': 'left',
                       'delivered_tracker_id': 99, 'arrival_time_s': 22.0, 'settle_interval_s': [28.0, 30.0]}]}
    (tmp_path / 'agg.json').write_text(json.dumps(agg))
    (tmp_path / 'eff.json').write_text(json.dumps(eff))
    out = run_revolutions(public_run=pub, aggregate=tmp_path / 'agg.json', effects=tmp_path / 'eff.json',
                          video=video_path, output=tmp_path / 'rev.json')
    ev = out['events'][0]
    assert ev['sending']['status'] == 'observed_period_estimate'
    assert abs(ev['sending']['period_s'] - 2.0) < 0.2
    # Travel time should start at sending interval start (~4.0s, near hog release), not parked time (0.0s).
    assert ev['modeled_whole_throw_estimate'] is not None
    assert ev['modeled_whole_throw_estimate']['travel_interval_s'][0] >= 3.9


def test_estimate_period_5hz_uses_time_based_smoothing_window():
    # At 5 Hz (step=0.2s), a narrow peak around 2.6s must not be flattened by a 1.0s boxcar.
    lags = np.arange(0.2, 6.0, 0.2)
    vals = np.exp(-0.5 * ((lags - 2.6) / 0.25) ** 2) * 0.45 + 0.05 * np.cos(2 * np.pi * lags / 2.6)
    curve = np.column_stack([lags, vals])
    est = estimate_period(curve)
    assert est is not None and est['period_s'] is not None
    assert abs(est['period_s'] - 2.6) <= 0.21


def test_estimate_period_twice_half_turn_guards_noise_and_observed_doubled_lag():
    lags = np.arange(0.1, 4.0, 0.1)
    # Negative/low peak with smooth[-1] >= 2*smooth[best] must NOT fabricate twice_half_turn_peak!
    neg_vals = np.full_like(lags, -0.25)
    neg_vals[15] = -0.05  # negative local peak at 1.6s
    neg_vals[-5:] = 0.05  # smooth[-1] >= 2*(-0.05) = -0.10
    est_neg = estimate_period(np.column_stack([lags, neg_vals]))
    assert est_neg is not None and est_neg['period_s'] is None and est_neg['basis'] == 'no_clear_full_turn_peak'

    # Low positive peak (< 0.15) with monotonically rising tail rejected.
    low_vals = np.full_like(lags, 0.02)
    low_vals[22:26] = 0.12  # lag=2.4s (< 0.15)
    low_vals[-7:] = np.linspace(0.05, 0.45, 7)
    est_low = estimate_period(np.column_stack([lags, low_vals]))
    assert est_low is not None and est_low['period_s'] is None

    # Doubled lag already observed (2*1.5 = 3.0 <= 3.9*0.85 = 3.315) rejected.
    obs_vals = np.full_like(lags, 0.05)
    obs_vals[13:17] = 0.20  # peak around 1.5s, 2*1.5 = 3.0s well inside 3.9s
    obs_vals[-7:] = np.linspace(0.10, 0.55, 7)
    est_obs = estimate_period(np.column_stack([lags, obs_vals]))
    assert est_obs is not None and est_obs['period_s'] is None

    # Genuine half-turn peak near end of lag range (lag=2.1s, 2*2.1=4.2 > 3.9*0.85) accepted.
    good_vals = np.full_like(lags, 0.05)
    good_vals[18:24] = 0.20  # peak around 2.1s
    good_vals[-7:] = np.linspace(0.10, 0.55, 7)  # rising toward unseen full turn
    est_good = estimate_period(np.column_stack([lags, good_vals]))
    assert est_good is not None and est_good['basis'] == 'twice_half_turn_peak'
    assert 3.8 <= est_good['period_s'] <= 4.6


def test_frame_boxes_preserves_gap_start_and_lag_curve_handles_time_gaps():
    rows = np.array([
        [0.0, 10.0, 10.0, 50.0, 50.0],
        [3.0, 13.0, 10.0, 53.0, 50.0],
        [30.0, 40.0, 10.0, 80.0, 50.0],  # gap = 27 > max_gap_frames=6
        [33.0, 43.0, 10.0, 83.0, 50.0],
    ])
    boxes = frame_boxes(rows, max_gap_frames=6)
    assert 3 in boxes  # start of gap preserved!
    assert 15 not in boxes  # gap not interpolated
    assert 30 in boxes and 33 in boxes

    # Synthetic 2.0s rotating blob with a 0.6s dropped-frame gap (18 frames missing) in the middle.
    fps = 30.0
    t_full = np.arange(180) / fps
    keep = (t_full < 2.2) | (t_full >= 2.8)
    t = t_full[keep]
    images = []
    yy, xx = np.mgrid[0:40, 0:64]
    for ti in t:
        img = np.full((40, 64, 3), 180, dtype=np.uint8)
        ang = 2 * np.pi * ti / 2.0
        cx = 32 + 12 * np.cos(ang)
        cy = 14 + 5 * np.sin(ang)
        img[((xx - cx) ** 2 + (yy - cy) ** 2) <= 25] = (20, 20, 220)
        images.append(img)
    curve = lag_curve(t, np.asarray(images), min_overlap_s=1.2)
    est = estimate_period(curve)
    assert est is not None and est['basis'] == 'full_turn_peak'
    assert abs(est['period_s'] - 2.0) < 0.15


def test_registered_crops_piecewise_smoothing_across_large_gap(tmp_path):
    import cv2

    fps = 30.0
    video_path = tmp_path / 'gap.mp4'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (200, 120))
    for _ in range(90):
        writer.write(np.full((120, 200, 3), 150, dtype=np.uint8))
    writer.release()

    # Two clusters separated by a 50-frame gap; a single degree-4 poly would oscillate wildly.
    boxes = {}
    for f in range(0, 15):
        boxes[f] = np.array([20.0 + f, 20.0, 60.0 + f, 60.0])
    for f in range(65, 85):
        boxes[f] = np.array([100.0, 20.0, 140.0, 60.0])
    cap = cv2.VideoCapture(str(video_path))
    try:
        times, imgs = registered_crops(cap, fps, boxes, 0, 89)
    finally:
        cap.release()
    assert len(times) == 35
    assert imgs.shape == (35, 40, 64, 3)


def test_run_revolutions_applies_collision_swaps_checks_sha_and_rec_filmstrip(tmp_path):
    import cv2
    from prototype.throw_revolutions import run as run_revolutions

    fps = 30.0
    video_path = tmp_path / 'swap.mp4'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (160, 120))
    yy, xx = np.mgrid[0:120, 0:160]
    for fi in range(180):  # 0..6s
        frame = np.full((120, 160, 3), 180, dtype=np.uint8)
        ti = fi / fps
        ang = 2 * np.pi * ti / 2.0
        # Stone A (logical delivered 104) has a static rim in the registration band + rotating handle in top band.
        cx = 115 + 10 * np.cos(ang)
        cy = 34 + 3 * np.sin(ang)
        frame[((xx - 115) ** 2 + (yy - 56) ** 2) <= 100] = (110, 110, 110)
        frame[((xx - cx) ** 2 + (yy - cy) ** 2) <= 20] = (20, 20, 220)
        # Stone B (distractor) sits static on left half around x=35 (no rotation).
        frame[((xx - 35) ** 2 + (yy - 50) ** 2) <= 15] = (30, 180, 30)
        writer.write(frame)
    writer.release()

    sha = digest(video_path)
    pub = tmp_path / 'obs'; pub.mkdir()
    (pub / 'protocol.json').write_text(json.dumps({'source_sha256': sha, 'source_fps': fps, 'sample_step_frames': 3}))
    # At t=3.0s (fi=90), raw tracker IDs 104 and 4 swap boxes!
    with (pub / 'match-observations.jsonl').open('w') as f:
        for fi in range(0, 180, 3):
            ti = fi / fps
            box_rot = [85.0, 25.0, 145.0, 85.0]
            box_static = [10.0, 25.0, 65.0, 85.0]
            if ti < 3.0:
                stones = [
                    {'tracker_id': 104, 'bbox_xyxy': box_rot, 'body_point_support': {'status': 'full_body_box'}},
                    {'tracker_id': 4, 'bbox_xyxy': box_static, 'body_point_support': {'status': 'full_body_box'}},
                ]
            else:
                stones = [
                    {'tracker_id': 4, 'bbox_xyxy': box_rot, 'body_point_support': {'status': 'full_body_box'}},
                    {'tracker_id': 104, 'bbox_xyxy': box_static, 'body_point_support': {'status': 'full_body_box'}},
                ]
            f.write(json.dumps({'frame_index': fi, 'time_s': ti,
                                'boards': {'left': {'stones': [{'tracker_id': 1, 'bbox_xyxy': box_static,
                                                                'body_point_support': {'status': 'full_body_box'}}]},
                                           'right': {'stones': stones}}}) + '\n')

    # Departure segment on left panel shows static stone (no_clear_peak); receiving on right panel swaps 4 <-> 104 at 3.0s.
    agg = {'source_sha256': sha, 'events': [{
        'candidate_id': 'S1', 'event_prediction': {'crossing_time_s': 0.5},
        'segments': [{'role': 'departure', 'rink_panel': 'left', 'camera': 'left_split', 'tracker_id': 1,
                      'pixel_points': [{'time_s': 0.0}, {'time_s': 5.5}]}],
    }]}
    eff = {'source_sha256': sha, 'events': [{
        'event_id': 'S1', 'status': 'review_proposal', 'panel': 'right',
        'delivered_tracker_id': 104, 'arrival_time_s': 0.0, 'settle_interval_s': [6.5, 8.5],
        'collision_swaps_repaired': [{'tracker_ids': [4, 104], 'swap_time_s': 3.0}],
    }]}
    agg_p = tmp_path / 'agg.json'; agg_p.write_text(json.dumps(agg))
    eff_p = tmp_path / 'eff.json'; eff_p.write_text(json.dumps(eff))

    # Mismatched source_sha256 raises ValueError.
    bad_eff_p = tmp_path / 'bad_eff.json'
    bad_eff_p.write_text(json.dumps({**eff, 'source_sha256': 'wrong'}))
    with pytest.raises(ValueError):
        run_revolutions(public_run=pub, aggregate=agg_p, effects=bad_eff_p, video=video_path, output=tmp_path / 'bad.json')

    out = run_revolutions(public_run=pub, aggregate=agg_p, effects=eff_p, video=video_path, output=tmp_path / 'rev.json')
    ev = out['events'][0]
    assert ev['sending'].get('period_s') is None
    assert ev['receiving']['status'] == 'observed_period_estimate'
    assert abs(ev['receiving']['period_s'] - 2.0) < 0.2
    # Receiving filmstrip must be generated when sending failed even though dep_info existed!
    assert ev['receiving']['filmstrip'] == 'S1-receiving.png'
    assert (tmp_path / 'spin' / 'S1-receiving.png').exists()


def test_throw_kinematics_trims_arrival_truncates_swaps_and_gaps_and_abstains_unresolved():
    # Unresolved throw must abstain (return None).
    samples = [{'time_s': 10.0 + i * 0.2, 'rink_position_m': [0.0, 6.0 - 0.3 * i]} for i in range(10)]
    agg_ev = {'segments': [{'role': 'receiving', 'tracker_id': 7, 'geometry_samples': samples}]}
    assert throw_kinematics(agg_ev, {'status': 'unresolved'}) is None

    # Reused ID samples before arrival_time_s are trimmed.
    old_samples = [{'time_s': 1.0 + i * 0.2, 'rink_position_m': [0.0, 1.0]} for i in range(10)]
    agg_reused = {'segments': [{'role': 'receiving', 'tracker_id': 7, 'geometry_samples': old_samples + samples}]}
    eff_ok = {'status': 'review_proposal', 'delivered_tracker_id': 7, 'arrival_time_s': 10.0, 'settle_interval_s': [12.0, 14.0]}
    kin = throw_kinematics(agg_reused, eff_ok)
    assert kin is not None
    assert kin['mapped_samples'] == 10
    assert abs(kin['receiving_observed_duration_s'] - 1.8) < 0.05
    assert kin['sampling_interval_s'] == 0.2
    assert kin['position_uncertainty_m'] is None
    assert kin['units']['speed'] == 'm/s'

    # Collision swap truncates samples strictly before swap_time_s.
    eff_swap = {**eff_ok, 'collision_swaps_repaired': [{'tracker_ids': [4, 7], 'swap_time_s': 11.0}]}
    kin_sw = throw_kinematics(agg_ev, eff_swap)
    assert kin_sw is not None and kin_sw['mapped_samples'] == 5
    assert kin_sw['truncated_before_collision_swap'] is True

    # Large sample gap (> 1.0 s) truncates/refuses bridging across gap.
    sparse = [{'time_s': 10.0 + i * 1.5, 'rink_position_m': [0.0, 6.0 - i]} for i in range(5)]
    assert throw_kinematics({'segments': [{'role': 'receiving', 'tracker_id': 7, 'geometry_samples': sparse}]}, eff_ok) is None


def test_end_scoring_never_substitutes_mid_end_throw_and_marks_unknown_ends(tmp_path):
    agg = {'events': [
        {'candidate_id': 'E1', 'colour': 'red', 'segments': [{'role': 'departure', 'rink_panel': 'left'}, {'role': 'receiving', 'rink_panel': 'right', 'geometry_samples': []}]},
        {'candidate_id': 'E2', 'colour': 'yellow', 'segments': [{'role': 'departure', 'rink_panel': 'left'}, {'role': 'receiving', 'rink_panel': 'right', 'geometry_samples': []}]},
        {'candidate_id': 'E3', 'colour': 'red', 'segments': [{'role': 'departure', 'rink_panel': 'right'}, {'role': 'receiving', 'rink_panel': 'left', 'geometry_samples': []}]},
        {'candidate_id': 'E4', 'colour': 'yellow', 'segments': [{'role': 'departure', 'rink_panel': 'right'}, {'role': 'receiving', 'rink_panel': 'left', 'geometry_samples': []}]},
    ]}
    # End 1's final throw E2 is unresolved, even though E1 had points!
    eff = {'source_sha256': 'abc', 'events': [
        {'event_id': 'E1', 'crossing_time_s': 10.0, 'status': 'review_proposal', 'panel': 'right', 'settle_interval_s': [14.0, 16.0],
         'stones': [{'change': 'delivered', 'colour': 'red', 'colour_differs_along_track': False}],
         'points_lying_after': {'conditional_points_by_group': {'red': 2, 'yellow': 0}}},
        {'event_id': 'E2', 'crossing_time_s': 40.0, 'status': 'unresolved', 'panel': 'right', 'stones': []},
        {'event_id': 'E3', 'crossing_time_s': 120.0, 'status': 'review_proposal', 'panel': 'left', 'settle_interval_s': [130.0, 132.0],
         'stones': [{'change': 'delivered', 'colour': 'red', 'colour_differs_along_track': False}],
         'points_lying_after': {'conditional_points_by_group': {'red': 1, 'yellow': 0}}},
        {'event_id': 'E4', 'crossing_time_s': 160.0, 'status': 'review_proposal', 'panel': 'left', 'settle_interval_s': [170.0, 172.0],
         'stones': [{'change': 'delivered', 'colour': 'yellow', 'colour_differs_along_track': False}],
         'points_lying_after': {'conditional_points_by_group': {'red': 0, 'yellow': 1}}},
    ]}
    agg_p = tmp_path / 'agg.json'; agg_p.write_text(json.dumps(agg))
    eff_p = tmp_path / 'eff.json'; eff_p.write_text(json.dumps(eff))
    st_p = tmp_path / 'st.json'; st_p.write_text(json.dumps({'group_to_team': {'red': 'CAN', 'yellow': 'SWE'}}))
    res = build(aggregate=agg_p, effects=eff_p, state_config=st_p)
    assert res['ends'][0]['provisional_end_score_from_board'] is None
    assert res['ends'][0]['score_status'] == 'incomplete_final_throw_unresolved'
    assert res['ends'][0]['provisional_running_total_complete'] is False
    assert res['ends'][1]['provisional_end_score_from_board'] == {'CAN': 0, 'SWE': 1}
    assert res['ends'][1]['provisional_running_total_complete'] is False
    assert res['ends'][1]['score_status'] == 'partial_unknown_ends'
    assert res['summary']['unknown_ends'] == [1]
    assert res['summary']['provisional_final_total_complete'] is False
    assert res['summary']['score_status'] == 'partial_unknown_ends'


def test_segment_ends_late_glitch_does_not_split_16_throw_end():
    throws = (
        [{'direction': 'left_to_right', 'board_status': 'review_proposal'}] * 12
        + [{'direction': 'right_to_left', 'board_status': 'review_proposal'}]  # late single glitch at throw 13
        + [{'direction': 'left_to_right', 'board_status': 'review_proposal'}] * 3
        + [{'direction': 'right_to_left', 'board_status': 'review_proposal'}] * 6
    )
    ends = segment_ends(throws)
    assert ends[:16] == [1] * 16
    assert ends[16:] == [2] * 6


def test_ocr_snapshot_prefers_complete_and_bounds_at_next_end(tmp_path):
    ocr_rows = [
        {'time_s': 100.0, 'totals': {'CAN': {'value': 1}, 'SWE': {'value': 0}}, 'displayed_end': 2},
        {'time_s': 110.0, 'totals': {'CAN': {'value': 1}, 'SWE': {'value': None}}, 'displayed_end': 2},
    ]
    snap = _ocr_snapshot_after(ocr_rows, 90.0, 120.0, ['CAN', 'SWE'])
    assert snap['time_s'] == 100.0
    assert snap['totals'] == {'CAN': 1, 'SWE': 0}

    # Verify build() bounds End 1 OCR snapshot at next_end_last_t (160s), NOT next_t + 180s (300s).
    score_p = tmp_path / 'score.jsonl'
    score_p.write_text('\n'.join(json.dumps(r) for r in [
        {'time_s': 100.0, 'totals': {'CAN': {'value': 1}, 'SWE': {'value': 0}}, 'displayed_end': 2},
        {'time_s': 190.0, 'totals': {'CAN': {'value': 3}, 'SWE': {'value': 0}}, 'displayed_end': 3},
    ]) + '\n')
    agg = {'events': [
        {'candidate_id': 'E1', 'colour': 'red', 'segments': [{'role': 'departure', 'rink_panel': 'left'}, {'role': 'receiving', 'rink_panel': 'right', 'geometry_samples': []}]},
        {'candidate_id': 'E2', 'colour': 'yellow', 'segments': [{'role': 'departure', 'rink_panel': 'left'}, {'role': 'receiving', 'rink_panel': 'right', 'geometry_samples': []}]},
        {'candidate_id': 'E3', 'colour': 'red', 'segments': [{'role': 'departure', 'rink_panel': 'right'}, {'role': 'receiving', 'rink_panel': 'left', 'geometry_samples': []}]},
        {'candidate_id': 'E4', 'colour': 'yellow', 'segments': [{'role': 'departure', 'rink_panel': 'right'}, {'role': 'receiving', 'rink_panel': 'left', 'geometry_samples': []}]},
    ]}
    eff = {'source_sha256': 'abc', 'events': [
        {'event_id': 'E1', 'crossing_time_s': 10.0, 'status': 'review_proposal', 'panel': 'right', 'settle_interval_s': [14.0, 16.0], 'stones': [], 'delivered_colour': 'red', 'points_lying_after': {'conditional_points_by_group': {'red': 1, 'yellow': 0}}},
        {'event_id': 'E2', 'crossing_time_s': 40.0, 'status': 'review_proposal', 'panel': 'right', 'settle_interval_s': [50.0, 52.0], 'stones': [{'change': 'delivered', 'colour': 'yellow', 'colour_differs_along_track': True}], 'points_lying_after': {'conditional_points_by_group': {'red': 1, 'yellow': 0}}},
        {'event_id': 'E3', 'crossing_time_s': 120.0, 'status': 'review_proposal', 'panel': 'left', 'settle_interval_s': [130.0, 132.0], 'stones': [], 'delivered_colour': 'red', 'points_lying_after': {'conditional_points_by_group': {'red': 2, 'yellow': 0}}},
        {'event_id': 'E4', 'crossing_time_s': 160.0, 'status': 'review_proposal', 'panel': 'left', 'settle_interval_s': [170.0, 172.0], 'stones': [], 'delivered_colour': 'yellow', 'points_lying_after': {'conditional_points_by_group': {'red': 2, 'yellow': 0}}},
    ]}
    agg_p = tmp_path / 'agg.json'; agg_p.write_text(json.dumps(agg))
    eff_p = tmp_path / 'eff.json'; eff_p.write_text(json.dumps(eff))
    st_p = tmp_path / 'st.json'; st_p.write_text(json.dumps({'group_to_team': {'red': 'CAN', 'yellow': 'SWE'}}))
    res = build(aggregate=agg_p, effects=eff_p, state_config=st_p, score_observations=score_p)
    assert res['ends'][0]['ocr_running_total_observation']['time_s'] == 100.0
    assert res['ends'][1]['ocr_running_total_observation']['time_s'] == 190.0
    # E1 exited play -> uses ee['delivered_colour'] ('red') unanimously.
    assert res['throws'][0]['colour'] == 'red' and res['throws'][0]['colour_unanimous'] is True
    # E2 had colour_differs_along_track=True -> must NOT be marked unanimous!
    assert res['throws'][1]['colour_unanimous'] is False


def test_throw_direction_contradiction_returns_none():
    contradiction = {'segments': [
        {'role': 'departure', 'rink_panel': 'left'},
        {'role': 'receiving', 'rink_panel': 'left'},
    ]}
    assert throw_direction(contradiction, {}) is None
    consistent = {'segments': [
        {'role': 'departure', 'rink_panel': 'left'},
        {'role': 'receiving', 'rink_panel': 'right'},
    ]}
    assert throw_direction(consistent, {}) == 'left_to_right'
