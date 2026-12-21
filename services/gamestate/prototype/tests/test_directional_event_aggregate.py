import json
from prototype.detection_cache import digest
from prototype.directional_event_aggregate import (
    build, promote_calibrated_receiving_crossings, promote_unclaimed_departure_crossings,
)


def metric_crossing(cid, panel, role, tid, t):
    return {
        'id': cid, 'panel': panel, 'role': role, 'track_id': tid, 'crossing_time_s': t,
        'observed_bracket_s': [t - 0.1, t + 0.1], 'confirmed_at_s': t + 0.1,
        'crossing_point_normalized': [0.5, 1.0], 'direction': 'negative' if role == 'receiving' else 'positive',
        'hog_y_m': 6.401 if panel == 'right' else -6.401,
        'observations': [
            {'time_s': t - 0.1, 'pixel': [1400.0 if panel == 'right' else 400.0, 600.0]},
            {'time_s': t + 0.1, 'pixel': [1400.0 if panel == 'right' else 400.0, 580.0]},
        ],
    }


def test_receiving_primary_links_to_earlier_opposite_panel_departure(tmp_path):
    video=tmp_path/'fixture.bin';video.write_bytes(b'source identity fixture; no video decoding in bridge')
    run=tmp_path/'run';run.mkdir();observations=[];boards=[]
    for t in range(6):
        raw={'time_s':t,'frame_index':t,'tracked_observations':[]}
        state={'time_s':t,'frame_index':t,'boards':{p:{'stones':[],
            'registration':{'status':'fixture'},'homography_normalized_pixels_to_local_metres':[[1,0,0],[0,1,0],[0,0,1]]}
            for p in ['left','right']}}
        if t in [1,2,4,5]:
            panel='right' if t<3 else 'left';track=2 if t<3 else 1
            pixel=[500,200+20*t] if t<3 else [100,20+10*(t-4)]
            xy=[0,5+t] if t<3 else [0,t-14]
            raw['tracked_observations'].append({'track_id':track,'point_normalized':[pixel[0]/640,pixel[1]/360],
                'pixel':pixel,'bbox_xyxy':[0,0,1,1],'confidence':.9})
            state['boards'][panel]['stones'].append({'tracker_id':track,'pixel':pixel,'confidence':.9,
                'ice_plane_local_m':xy,'height_adjusted_local_m':xy})
        observations.append(raw);boards.append(state)
    event={'id':'A','track_id':1,'crossing_time_s':4.5,'crossing_point_normalized':[100/640,25/360],
        'observations':[{'time_s':t,'pixel':observations[t]['tracked_observations'][0]['pixel']} for t in [4,5]]}
    (run/'events.json').write_text(json.dumps({'source_sha256':digest(video),'source_size_px':[640,360],
        'source_interval_s':[0,6],'sample_step_frames':1,'events':[event]}))
    for name,rows in [('observations.jsonl',observations),('match-observations.jsonl',boards)]:
        (run/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result=build(video,run,tmp_path/'aggregate.json',hog_y_by_panel={'left':-6.401,'right':6.401})
    event=result['events'][0]
    assert [(s['camera'],s['role']) for s in event['segments']]==[('left_split','receiving'),('right_split','departure')]
    link=event['cross_view_links'][0]
    assert link['departure_segment']=='A:departure:2'
    assert link['receiving_segment']=='A:primary' and link['gap_s']==2
    assert not link['physical_identity_verified']


def test_unclaimed_calibrated_receiving_crossing_is_promoted_without_duplicating_paired_throws():
    primary = [
        # Left departure at t=10s whose receiving counterpart arrives on right at t=22s.
        {'id': 'L00001', 'track_id': 1, 'crossing_time_s': 10.0, 'crossing_point_normalized': [0.2, 0.4]},
        # Left receiving at t=90s (same track_id 3 on left).
        {'id': 'L00002', 'track_id': 3, 'crossing_time_s': 90.0, 'crossing_point_normalized': [0.2, 0.4]},
    ]
    roles = {
        'L00001': {'role': 'departure', 'panel': 'left', 'status': 'observed'},
        'L00002': {'role': 'receiving', 'panel': 'left', 'status': 'observed'},
    }
    def mc(cid, panel, role, tid, t):
        return {
            'id': cid, 'panel': panel, 'role': role, 'track_id': tid, 'crossing_time_s': t,
            'observed_bracket_s': [t - 0.1, t + 0.1], 'confirmed_at_s': t + 0.1,
            'crossing_point_normalized': [0.5, 1.0], 'direction': 'negative', 'hog_y_m': 6.401 if panel == 'right' else -6.401,
            'observations': [
                {'time_s': t - 0.1, 'pixel': [1400.0 if panel == 'right' else 400.0, 600.0]},
                {'time_s': t + 0.1, 'pixel': [1400.0 if panel == 'right' else 400.0, 580.0]},
            ],
        }
    metric = [
        mc('m1', 'right', 'receiving', 10, 22.0),   # paired with L00001 (dt=12s <= 30s) -> MUST NOT promote
        mc('m2', 'right', 'receiving', 20, 55.0),   # missed left departure! -> MUST promote as M00001
        mc('m3', 'left',  'receiving', 3,  90.1),   # same panel & track as L00002 -> MUST NOT promote
        mc('m4', 'right', 'departure', 30, 75.0),   # departure crossing -> not promoted by itself
    ]
    promoted, updated_roles = promote_calibrated_receiving_crossings(primary, roles, metric, 1920, 1080)
    assert [e['id'] for e in promoted] == ['M00001']
    assert promoted[0]['track_id'] == 20
    assert promoted[0]['crossing_time_s'] == 55.0
    assert promoted[0]['source'] == 'calibrated_metric_hog_crossing'
    assert updated_roles['M00001']['panel'] == 'right'
    assert updated_roles['M00001']['role'] == 'receiving'


def test_reused_tracker_id_later_does_not_claim_an_earlier_crossing():
    primary = [{'id': 'L00001', 'track_id': 3, 'crossing_time_s': 7835.98,
                'crossing_point_normalized': [0.24, 0.36]}]
    roles = {'L00001': {'role': 'receiving', 'panel': 'left', 'status': 'observed'}}
    metric = [metric_crossing('m1', 'left', 'receiving', 3, 7299.55)]
    promoted, updated_roles = promote_calibrated_receiving_crossings(primary, roles, metric, 1920, 1080)
    assert [e['id'] for e in promoted] == ['M00001']
    assert promoted[0]['crossing_time_s'] == 7299.55
    assert promoted[0]['source'] == 'calibrated_metric_hog_crossing'
    assert updated_roles['M00001']['role'] == 'receiving'


def test_same_crossing_measured_by_both_lines_is_not_promoted_again():
    """A slow stone crosses the static pixel line and the calibrated hog line seconds apart.

    The pixel line is static in the image and uses the raw box centre, while the calibrated
    engine follows the per-frame registration and a height-adjusted position, so the two
    observations of one crossing are a few seconds apart. They must stay one event: promoting
    the calibrated one would count the same throw twice.
    """
    primary = [{'id': 'L00001', 'track_id': 5596, 'crossing_time_s': 3191.97,
                'crossing_point_normalized': [0.24, 0.36]}]
    roles = {'L00001': {'role': 'receiving', 'panel': 'left', 'status': 'observed'}}
    metric = [metric_crossing('m1', 'left', 'receiving', 5596, 3194.20)]
    promoted, updated_roles = promote_calibrated_receiving_crossings(primary, roles, metric, 1920, 1080)
    assert promoted == []
    assert updated_roles == roles


def test_departure_crossing_measured_by_both_lines_is_not_promoted_again():
    events = [{'id': 'L00001', 'track_id': 1120, 'crossing_time_s': 636.68,
               'crossing_point_normalized': [0.2, 0.4]}]
    roles = {'L00001': {'role': 'departure', 'panel': 'left', 'status': 'observed'}}
    metric = [metric_crossing('d1', 'left', 'departure', 1120, 634.45)]
    promoted, updated_roles = promote_unclaimed_departure_crossings(events, roles, metric, 1920, 1080)
    assert promoted == []
    assert updated_roles == roles


def test_receiving_crossing_inside_the_association_window_is_not_promoted():
    """A flight inside the 35 s association window must not become a second event."""
    primary = [{'id': 'L00001', 'track_id': 1, 'crossing_time_s': 10.0,
                'crossing_point_normalized': [0.2, 0.4]}]
    roles = {'L00001': {'role': 'departure', 'panel': 'left', 'status': 'observed'}}
    metric = [metric_crossing('m1', 'right', 'receiving', 20, 42.0)]  # flight 32 s
    promoted, updated_roles = promote_calibrated_receiving_crossings(primary, roles, metric, 1920, 1080)
    assert promoted == []
    assert updated_roles == roles


def test_departure_crossing_inside_the_association_window_is_not_promoted():
    events = [{'id': 'M00001', 'track_id': 20, 'crossing_time_s': 42.0,
               'crossing_point_normalized': [0.9, 0.5]}]
    roles = {'M00001': {'role': 'receiving', 'panel': 'right',
                        'status': 'calibrated_metric_hog_crossing'}}
    metric = [metric_crossing('d1', 'left', 'departure', 10, 10.0)]  # flight 32 s
    promoted, updated_roles = promote_unclaimed_departure_crossings(events, roles, metric, 1920, 1080)
    assert promoted == []
    assert updated_roles == roles


def test_unclaimed_departure_crossing_is_promoted_but_paired_departures_are_not():
    events = [{'id': 'M00001', 'track_id': 20, 'crossing_time_s': 55.0,
               'crossing_point_normalized': [0.9, 0.5]}]
    roles = {'M00001': {'role': 'receiving', 'panel': 'right',
                        'status': 'calibrated_metric_hog_crossing'}}
    metric = [
        metric_crossing('d1', 'left', 'departure', 10, 43.0),    # pairs with M00001 -> stays a candidate
        metric_crossing('d2', 'right', 'departure', 30, 500.0),  # no receiving event -> promoted
        metric_crossing('d3', 'right', 'departure', 20, 55.1),   # already M00001's own crossing
    ]
    promoted, updated_roles = promote_unclaimed_departure_crossings(events, roles, metric, 1920, 1080)
    assert [e['id'] for e in promoted] == ['D00001']
    assert promoted[0]['track_id'] == 30 and promoted[0]['crossing_time_s'] == 500.0
    assert promoted[0]['source'] == 'calibrated_metric_hog_crossing'
    assert updated_roles['D00001']['role'] == 'departure'
    assert updated_roles['D00001']['panel'] == 'right'


def test_receiving_counterpart_not_truncated_at_35s_flight_window(tmp_path):
    """Slow draws that cross the receiving hog within 35s must not be cut off before settling."""
    video = tmp_path / 'fixture.bin'
    video.write_bytes(b'slow draw fixture')
    run = tmp_path / 'run'
    run.mkdir()
    observations, boards = [], []
    # Left departure track 1 crosses at t=10.5s (y=-6..-7); right receiving track 2 crosses
    # hog (y=+6.401) at t=40.5s (dt=30s <= 35s) and continues settling until t=52.0s!
    # Next event does not happen until t=80.0s (source_interval=[0, 80]).
    for t in range(0, 60):
        raw = {'time_s': float(t), 'frame_index': t, 'tracked_observations': []}
        state = {
            'time_s': float(t), 'frame_index': t,
            'boards': {
                p: {
                    'stones': [],
                    'registration': {'status': 'fixture'},
                    'homography_normalized_pixels_to_local_metres': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                }
                for p in ('left', 'right')
            },
        }
        if 9 <= t <= 12:
            px = [100.0, 200.0 - 10.0 * (t - 9)]
            xy = [0.0, -5.0 - 1.5 * (t - 9)]  # -5.0, -6.5, -8.0, -9.5 -> crosses -6.401
            raw['tracked_observations'].append({
                'track_id': 1, 'point_normalized': [px[0] / 640, px[1] / 360],
                'pixel': px, 'bbox_xyxy': [90, 180, 110, 210], 'confidence': 0.9,
            })
            state['boards']['left']['stones'].append({
                'tracker_id': 1, 'pixel': px, 'confidence': 0.9,
                'ice_plane_local_m': xy, 'height_adjusted_local_m': xy,
            })
        if 39 <= t <= 52:
            px = [500.0, 100.0 + 10.0 * (t - 39)]
            xy = [0.0, 7.5 - 0.6 * (t - 39)]  # 7.5 down to -0.3 -> crosses +6.401 around 40.8s, settles at 52s
            raw['tracked_observations'].append({
                'track_id': 2, 'point_normalized': [px[0] / 640, px[1] / 360],
                'pixel': px, 'bbox_xyxy': [490, 90, 510, 110], 'confidence': 0.9,
            })
            state['boards']['right']['stones'].append({
                'tracker_id': 2, 'pixel': px, 'confidence': 0.9,
                'ice_plane_local_m': xy, 'height_adjusted_local_m': xy,
            })
        observations.append(raw)
        boards.append(state)
    dep_event = {
        'id': 'L00001', 'track_id': 1, 'crossing_time_s': 10.0,
        'crossing_point_normalized': [100 / 640, 190 / 360],
        'observations': [
            {'time_s': 9.0, 'pixel': [100.0, 200.0]},
            {'time_s': 10.0, 'pixel': [100.0, 190.0]},
        ],
    }
    (run / 'events.json').write_text(json.dumps({
        'source_sha256': digest(video), 'source_size_px': [640, 360],
        'source_interval_s': [0.0, 80.0], 'sample_step_frames': 1, 'source_fps': 1.0,
        'events': [dep_event],
    }))
    for name, rows in (('observations.jsonl', observations), ('match-observations.jsonl', boards)):
        (run / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    out = build(video, run, tmp_path / 'agg.json', hog_y_by_panel={'left': -6.401, 'right': 6.401})
    ev = out['events'][0]
    rec_seg = next(s for s in ev['segments'] if s['role'] == 'receiving')
    assert rec_seg['pixel_points'][-1]['time_s'] == 52.0
    assert out['provenance']['promoted_calibrated_receiving_crossings'] == 0
    assert out['provenance']['promoted_calibrated_departure_crossings'] == 0


def test_retain_camera_crossings_preserves_exact_link_basis_labels():
    from prototype.directional_event_aggregate import retain_camera_crossings

    events = [
        {'id': 'E1', 'track_id': 1, 'crossing_time_s': 10.0, 'crossing_point_normalized': [0.2, 0.5]},
        {'id': 'E2', 'track_id': 2, 'crossing_time_s': 50.0, 'crossing_point_normalized': [0.8, 0.5]},
    ]
    c1 = {'id': 'approach:right:10', 'panel': 'right', 'role': 'receiving', 'track_id': 10, 'crossing_time_s': 20.0}
    c2 = {'id': 'post_hog_dep:left:20', 'panel': 'left', 'role': 'departure', 'track_id': 20, 'crossing_time_s': 40.0}
    hyps = {
        'E1': {'status': 'provisional_unique_receiving_approach_short_of_hog', 'candidates': [c1]},
        'E2': {'status': 'provisional_unique_post_hog_departure', 'candidates': [c2]},
    }
    output_events = [
        {'candidate_id': 'E1', 'cross_view_links': [{'departure_segment': 'E1:primary', 'receiving_segment': 'E1:receiving:10'}]},
        {'candidate_id': 'E2', 'cross_view_links': [{'departure_segment': 'E2:departure:20', 'receiving_segment': 'E2:primary'}]},
    ]
    retained = retain_camera_crossings([c1, c2], events, hyps, output_events)
    assert retained[0]['association_status'] == 'provisional_unique_receiving_approach_short_of_hog'
    assert retained[1]['association_status'] == 'provisional_unique_post_hog_departure'
