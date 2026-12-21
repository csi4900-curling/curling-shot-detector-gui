import json
from prototype.scripts.build_state_timeline import (
    HOUSE_RADIUS_M,
    STONE_RADIUS_M,
    build,
    house_count,
    observed_end,
    role_at,
    role_timeline,
)


def test_observed_end_never_uses_future_marker_or_negative_age():
    rows=[{'time_s':10,'current_end':2},{'time_s':20,'current_end':3}]
    assert observed_end(rows,9) is None
    assert observed_end(rows,19,tolerance_s=6.0) is None  # The closer future marker is unavailable.
    assert observed_end(rows,19)['current_end']==2  # Within default 25s tolerance, uses past marker only.
    assert observed_end([{'time_s':10,'current_end':2},{'time_s':41,'current_end':3}],40) is None
    assert observed_end(rows,12)['age_s']==2
    assert observed_end(rows,20)['current_end']==3
    assert observed_end([{'time_s':10,'current_end':2},{'time_s':11,'current_end':None}],12) is None


def test_observed_end_uses_displayed_end_and_parsed_end_evidence(tmp_path):
    rows=[{'time_s':20.0,'current_end':None,'displayed_end':4,'displayed_end_status':'scoreboard_marker_observed_unverified'}]
    obs=observed_end(rows,38.0)
    assert obs is not None and obs['current_end']==4 and obs['age_s']==18.0

    # End evidence parsed separately also populates observed_end when raw row has None.
    raw_rows=[{'time_s':20.0,'current_end':None,'displayed_end':None}]
    evidence=[{'time_s':20.0,'current_end':5,'current_end_status':'scoreboard_marker_observed_unverified'}]
    obs_ev=observed_end(raw_rows,35.0,end_evidence=evidence)
    assert obs_ev is not None and obs_ev['current_end']==5

    # End-to-end build records observed markers, inferred_end_samples, and ignores transient None dips.
    events=tmp_path/'events.json';boards=tmp_path/'boards.jsonl';scores=tmp_path/'scores.jsonl'
    events.write_text(json.dumps({'source_interval_s':[0,100],'events':[{'id':'E1','crossing_time_s':5.0,'direction':'negative','crossing_point_normalized':[.25,.2]}]}))
    reg={'status':'source_calibration_registered'}
    H=[[1,0,0],[0,1,0],[0,0,1]]
    boards.write_text(''.join(json.dumps({
        'time_s':t,
        'boards':{
            'left':{'stones':[],'registration':reg,'homography_normalized_pixels_to_local_metres':H},
            'right':{'stones':[],'registration':reg,'homography_normalized_pixels_to_local_metres':H},
        },
    })+'\n' for t in [10.0, 20.0, 60.0, 80.0]))
    scores.write_text(''.join(json.dumps(r)+'\n' for r in [
        {'time_s':10.0,'current_end':None,'displayed_end':2,'displayed_end_status':'scoreboard_marker_observed_unverified'},
        {'time_s':60.0,'current_end':None,'displayed_end':None},
        {'time_s':80.0,'current_end':None,'displayed_end':3,'displayed_end_status':'scoreboard_marker_observed_unverified'},
    ]))
    result=build(events,boards,scores)
    assert result['summary']['observed_markers_in_score_stream']==2
    assert result['summary']['observed_marker_samples']==3  # t=10, t=20 (age 10<=25), t=80
    assert result['summary']['inferred_end_samples']==1     # t=60 (unknown absolute, inferred relative)
    assert result['summary']['unknown_absolute_end_samples']==1
    # Transient None at t=60 must not produce a 2->None transition; records 2->3 directly.
    assert len(result['summary']['end_transitions'])==1
    assert result['summary']['end_transitions'][0]['from_end']==2
    assert result['summary']['end_transitions'][0]['to_end']==3


def test_house_count_unregistered_biter_and_both_physical_houses(tmp_path):
    H=[[1,0,0],[0,1,0],[0,0,1]]
    for bad_status in ('alignment_unverified','geometry_skipped_inactive_interval','calibration_required','panel_frozen'):
        row={'boards':{'right':{'stones':[],'registration':{'status':bad_status},'homography_normalized_pixels_to_local_metres':None}}}
        hc=house_count(row,'right')
        assert hc['detected_stones_in_house'] is None
        assert hc['status']=='registration_unavailable'
    # Missing homography even without bad status -> unavailable.
    hc_no_h=house_count({'boards':{'right':{'stones':[],'registration':{'status':'source_calibration_registered'},'homography_normalized_pixels_to_local_metres':None}}},'right')
    assert hc_no_h['detected_stones_in_house'] is None and hc_no_h['status']=='registration_unavailable'

    # Biter at radius 1.90 m (HOUSE_RADIUS_M < 1.90 <= HOUSE_RADIUS_M + STONE_RADIUS_M) is counted; 2.05 m is outside.
    row_reg={'boards':{'right':{
        'registration':{'status':'source_calibration_registered'},
        'homography_normalized_pixels_to_local_metres':H,
        'stones':[
            {'height_adjusted_local_m':[0.0, 0.5]},
            {'height_adjusted_local_m':[0.0, HOUSE_RADIUS_M + STONE_RADIUS_M - 0.01]},
            {'height_adjusted_local_m':[0.0, HOUSE_RADIUS_M + STONE_RADIUS_M + 0.05]},
        ],
    }}}
    hc_reg=house_count(row_reg,'right')
    assert hc_reg['status']=='detected_stones_not_a_score'
    assert hc_reg['projected_stones']==3
    assert hc_reg['detected_stones_in_house']==2

    # Build records both physical houses in sample['houses'].
    events=tmp_path/'events.json';boards=tmp_path/'boards.jsonl';scores=tmp_path/'scores.jsonl'
    events.write_text(json.dumps({'source_interval_s':[0,20],'events':[{'id':'E1','crossing_time_s':5.0,'direction':'negative','crossing_point_normalized':[.25,.2]}]}))
    boards.write_text(json.dumps({
        'time_s':10.0,
        'boards':{
            'left':{'registration':{'status':'source_calibration_registered'},'homography_normalized_pixels_to_local_metres':H,'stones':[{'height_adjusted_local_m':[0.0,0.2]}]},
            'right':{'registration':{'status':'alignment_unverified'},'homography_normalized_pixels_to_local_metres':None,'stones':[]},
        },
    })+'\n')
    scores.write_text('')
    res=build(events,boards,scores)
    sample=res['samples'][0]
    assert set(sample['houses'])=={'left','right'}
    assert sample['houses']['left']['detected_stones_in_house']==1
    assert sample['houses']['right']['status']=='registration_unavailable'


def test_role_timeline_keeps_panels_complementary_opposites():
    events=[
        {'event_prediction':{'crossing_time_s':10.0},'segments':[{'rink_panel':'left','role':'receiving'}]},
        {'event_prediction':{'crossing_time_s':50.0},'segments':[{'rink_panel':'right','role':'receiving'}]},
    ]
    tl=role_timeline(events)
    assert role_at(tl,'left',15.0)=='receiving' and role_at(tl,'right',15.0)=='departure'
    assert role_at(tl,'left',55.0)=='departure' and role_at(tl,'right',55.0)=='receiving'


def test_role_timeline_does_not_backfill_before_first_evidence():
    timeline={'left':[(10,'departure'),(20,'receiving')]}
    assert role_at(timeline,'left',9) is None
    assert role_at(timeline,'left',10)=='departure'
    assert role_at(timeline,'left',20)=='receiving'


def test_partial_recording_event_count_cannot_identify_absolute_game_end(tmp_path):
    events=tmp_path/'events.json';boards=tmp_path/'boards.jsonl';scores=tmp_path/'scores.jsonl'
    events.write_text(json.dumps({'source_interval_s':[600,610],'events':[{'id':'candidate','crossing_time_s':605,'direction':'negative','crossing_point_normalized':[.25,.2]}]}))
    boards.write_text(''.join(json.dumps({'time_s':t,'boards':{'left':{'stones':[]},'right':{'stones':[]}}})+'\n' for t in [600,604,605,610]))
    scores.write_text('')
    result=build(events,boards,scores)
    assert all(r['current_end'] is None for r in result['samples'])
    assert all(r['current_end_status']=='unknown_absolute_end' for r in result['samples'])
    assert result['samples'][-1]['relative_end_hypothesis']['current_end']==1
    assert result['samples'][-1]['deliveries_before']==1
    assert result['summary']['unknown_absolute_end_samples']==4
    assert result['summary']['inferred_end_samples']==4
