import pytest
from prototype.learned_event_aggregate import assemble


def inputs():
    e={'events':[{'id':'L1','track_id':7,'crossing_point_normalized':[.25,.2]}],
       'sample_step_frames':3,'source_interval_s':[0,1],'source_sha256':'source'}
    raw=[];boards=[]
    for frame in [0,3,9]:
        point=[160.,72.];obs={'track_id':7,'pixel':point,'point_normalized':[.25,.2],'confidence':.9}
        raw.append({'frame_index':frame,'time_s':frame/30,'tracked_observations':[obs]})
        b={'stones':[{'tracker_id':7,'pixel':point,'ice_plane_local_m':[0,1],'height_adjusted_local_m':[0,1]}],
           'registration':{'status':'fixture'},'homography_normalized_pixels_to_local_metres':[[1,0,0],[0,1,0],[0,0,1]]}
        boards.append({'frame_index':frame,'time_s':frame/30,'boards':{'left':b,'right':{'stones':[]}}})
    return e,raw,boards


def test_bridge_retains_typed_points_gaps_and_unknown_handoff():
    e,raw,boards=inputs();r=assemble(e,raw,boards,[640,360],camera_roles={'left':'departure'})
    event=r['events'][0];s=event['segments'][0]
    assert s['point_kind']=='body_box_center'
    assert len(s['pixel_points'])==3
    assert s['detection_gaps']==[{'after_s':.1,'before_s':.3}]
    assert s['role']=='departure' and s['colour'] is None
    assert event['cross_view_links']==[] and not s['physical_identity_verified']


def test_timestamp_mismatch_cannot_project_wrong_frame():
    e,raw,boards=inputs();boards[1]['frame_index']=4
    with pytest.raises(ValueError,match='share source frames'):assemble(e,raw,boards,[640,360])


def test_missing_primary_is_preserved_as_empty_candidate():
    e,raw,boards=inputs();e['events'][0]['track_id']=99
    r=assemble(e,raw,boards,[640,360])
    assert len(r['events'])==1 and r['events'][0]['segments'][0]['pixel_points']==[]


def test_frozen_panel_row_is_excluded_not_raised():
    """A frozen panel carries no stones by design; the aggregate must not abort on it."""
    e,raw,boards=inputs()
    boards[1]['boards']['left']={'stones':[],
        'registration':{'status':'panel_frozen','frozen_interval_s':[.05,.15]},
        'homography_normalized_pixels_to_local_metres':None}
    r=assemble(e,raw,boards,[640,360])
    s=r['events'][0]['segments'][0]
    assert len(s['pixel_points'])==2
    assert s['frozen_panel_excluded_points']==1
    assert s['frozen_panel_excluded_interval_s']==[[.05,.15]]
    assert 'did not change' in s['frozen_panel_excluded_status']
    assert s['detection_gaps']==[{'after_s':0.0,'before_s':0.3}]


def test_a_registered_row_missing_the_stone_still_raises():
    """Only the frozen exclusion is tolerated: a live board that lacks the stone is a defect."""
    e,raw,boards=inputs()
    boards[1]['boards']['left']['stones']=[]
    with pytest.raises(ValueError,match='no unique matching board observation'):
        assemble(e,raw,boards,[640,360])


def test_reused_tracker_id_is_clipped_to_contiguous_episode_and_filters_frozen():
    """Reused tracker IDs separated by >30s stay in separate episodes with scoped frozen intervals."""
    point=[160.,72.]
    events={'events':[
        {'id':'E1','track_id':7,'crossing_time_s':10.5,'crossing_point_normalized':[.25,.2]},
        {'id':'E2','track_id':7,'crossing_time_s':500.5,'crossing_point_normalized':[.25,.2]},
    ],'sample_step_frames':1,'source_interval_s':[0.,600.],'source_sha256':'source'}
    raw=[];boards=[]
    # Episode 1: t=10.0, 11.0 (frozen), 12.0. Episode 2: t=500.0, 501.0 (frozen), 502.0.
    schedule=[
        (10.0, False, None),
        (11.0, True, [10.5, 11.5]),
        (12.0, False, None),
        (500.0, False, None),
        (501.0, True, [500.5, 501.5]),
        (502.0, False, None),
    ]
    for idx,(t,frozen,iv) in enumerate(schedule):
        obs={'track_id':7,'pixel':point,'point_normalized':[.25,.2],'confidence':.9}
        raw.append({'frame_index':idx,'time_s':t,'tracked_observations':[obs]})
        if frozen:
            left={'stones':[],'registration':{'status':'panel_frozen','frozen_interval_s':iv},
                  'homography_normalized_pixels_to_local_metres':None}
        else:
            left={'stones':[{'tracker_id':7,'pixel':point,'ice_plane_local_m':[0,1],'height_adjusted_local_m':[0,1]}],
                  'registration':{'status':'fixture'},'homography_normalized_pixels_to_local_metres':[[1,0,0],[0,1,0],[0,0,1]]}
        boards.append({'frame_index':idx,'time_s':t,'boards':{'left':left,'right':{'stones':[]}}})
    r=assemble(events,raw,boards,[640,360])
    s1=r['events'][0]['segments'][0]
    s2=r['events'][1]['segments'][0]
    assert [p['time_s'] for p in s1['pixel_points']]==[10.0,12.0]
    assert s1['frozen_panel_excluded_points']==1
    assert s1['frozen_panel_excluded_interval_s']==[[10.5,11.5]]
    assert [p['time_s'] for p in s2['pixel_points']]==[500.0,502.0]
    assert s2['frozen_panel_excluded_points']==1
    assert s2['frozen_panel_excluded_interval_s']==[[500.5,501.5]]

