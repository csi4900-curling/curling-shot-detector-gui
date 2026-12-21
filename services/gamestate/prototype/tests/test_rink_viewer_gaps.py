from prototype.scripts.render_rink_viewer import compact_event


def test_inferred_direction_is_separate_from_identity_and_crossing_sign():
    def segment(panel, role):
        return {'segment_id': panel+role, 'rink_panel': panel, 'role': role,
                'pixel_points': [{'time_s': 1., 'pixel': [10, 10]}], 'associated': False}

    event = {'candidate_id': 'candidate', 'event_prediction': {'crossing_time_s': 1., 'direction': 'negative'},
             'segments': [segment('left', 'receiving')]}
    assert compact_event(event)['inferred_throw_direction'] == 'right_to_left'
    event['segments'] = [segment('left', 'departure'), segment('right', 'receiving')]
    assert compact_event(event)['inferred_throw_direction'] == 'left_to_right'
    assert not compact_event(event)['physical_identity_verified']
    assert compact_event({**event, 'observation_only': True})['inferred_throw_direction'] == 'unknown'
    event['segments'].append(segment('right', 'departure'))
    assert compact_event(event)['inferred_throw_direction'] == 'unknown'
    assert compact_event({**event, 'segments': []})['inferred_throw_direction'] == 'unknown'


def test_viewer_keeps_calibration_failure_and_detection_gaps_visible():
    event = {'candidate_id': 'candidate', 'event_prediction': {'crossing_time_s': 1.},
             'segments': [{'segment_id': 'track', 'geometry_samples': [
                 {'time_s': 1., 'rink_position_m': [0., 1.]},
                 {'time_s': 1.1, 'rink_position_m': None},
                 {'time_s': 1.2, 'rink_position_m': [0., 1.2]},
                 {'time_s': 1.3, 'rink_position_m': [0., 1.3]},
                 {'time_s': 2., 'rink_position_m': [0., 2.]},
             ], 'pixel_points': [{'time_s': t, 'pixel': [10., 10.]} for t in [1., 1.1, 1.2, 1.3, 2.]]}]}
    segment = compact_event(event)['segments'][0]
    assert segment['times'] == [1., 1.2, 1.3, 2.]
    assert segment['missing_geometry_times'] == [1.1]
    assert segment['break_before'] == [True, True, False, True]
    assert abs(segment['sample_step_s'] - .1) < 1e-8


def test_overlapping_endpoints_are_not_presented_as_an_unobserved_gap():
    event = {'candidate_id': 'candidate', 'event_prediction': {'crossing_time_s': 1.},
             'segments': [], 'cross_view_links': [{'gap_s': -1.6, 'gap_m': 2.81}]}
    link = compact_event(event)['links'][0]
    assert link['gap_m'] == 2.81  # Preserve the raw endpoint calculation.
    assert link['temporal_relation'] == 'overlap'
    assert link['overlap_s'] == 1.6
    event['cross_view_links'][0]['gap_s'] = 2.
    assert compact_event(event)['links'][0]['temporal_relation'] == 'unobserved_gap'


def test_configured_team_labels_are_used_in_compact_state():
    from prototype.scripts.render_rink_viewer import compact_state
    result=compact_state({'team_labels':['NOR','CZE'],'samples':[{'t':1.,'last_observed_totals':{'NOR':{'value':2},'CZE':{'value':3}}}]})
    assert result['team_labels']==['NOR','CZE']
    assert result['samples'][0][5:7]==[2,3]


def test_unknown_absolute_end_is_not_presented_as_an_inferred_end_number():
    from prototype.scripts.render_rink_viewer import compact_state
    result=compact_state({'samples':[{'t':600.,'current_end':None,'current_end_status':'unknown_absolute_end'}]})
    assert result['samples'][0][1:3]==[None,'unknown']


def test_short_fragment_keeps_declared_sampling_stride_instead_of_treating_gap_as_stride():
    event={'candidate_id':'short','event_prediction':{'crossing_time_s':1.},'segments':[
        {'segment_id':'s','sample_step_s':.1,'pixel_points':[{'time_s':t,'pixel':[0,0]} for t in [1.,1.2]],
         'geometry_samples':[{'time_s':t,'rink_position_m':[0,t]} for t in [1.,1.2]]}]}
    s=compact_event(event)['segments'][0]
    assert s['sample_step_s']==.1 and s['break_before']==[True,True]


def test_board_role_is_unknown_before_first_motion_evidence():
    from prototype.scripts.render_rink_viewer import role_at
    history={'right':[(10.,'receiving')]}
    assert role_at(history,'right',9.) is None
    assert role_at(history,'right',10.)=='receiving'


def test_uncorrected_fallback_cannot_make_a_false_metric_line():
    event={'candidate_id':'e','event_prediction':{'crossing_time_s':1.},'segments':[
        {'segment_id':'e:primary','sample_step_s':.1,'geometry_samples':[
            {'time_s':1.,'rink_position_m':[0,19],'rink_position_kind':'height_adjusted_estimate'},
            {'time_s':1.1,'rink_position_m':[4,-22],'rink_position_kind':'ice_plane_unadjusted'},
            {'time_s':1.2,'rink_position_m':[0,20],'rink_position_kind':'height_adjusted_estimate'}]}]}
    s=compact_event(event)['segments'][0]
    assert s['xy']==[[0,19],[0,20]]
    assert s['missing_geometry_times']==[1.1]
    assert s['break_before']==[True,True]


def test_ambiguous_counterparts_remain_separate_from_the_event():
    event={'candidate_id':'e','event_prediction':{'crossing_time_s':1.},
           'association_issues':['multiple_or_shared_counterpart_crossings'],
           'segments':[{'segment_id':name,'associated':False,'geometry_samples':[]}
                       for name in ['e:primary','e:receiving:1','e:receiving:2']]}
    result=compact_event(event)
    assert [s['id'] for s in result['segments']]==['e:primary']
    assert result['unassigned_segment_ids']==['e:receiving:1','e:receiving:2']
    event['observation_only']=True
    assert len(compact_event(event)['segments'])==3


def test_enrichment_preserves_raw_projection_without_promoting_it_to_trajectory():
    from prototype.scripts.enrich_rink_aggregate import map_sample
    result=map_sample({'top_view_m':[4,-22]},panel='right',role='receiving',
                      hog_y_m={"right":6.401},lateral_sign=1,tee_distance=34.747)
    assert result['rink_ice_plane_m'] is not None
    assert result['rink_position_m'] is None
    assert result['rink_position_kind']=='unavailable'


def test_display_selects_only_first_receiving_crossing_strictly_after_departure():
    event={'candidate_id':'e','event_prediction':{'crossing_time_s':100.},
           'association_issues':['multiple_or_shared_counterpart_crossings'],
           'segments':[{'segment_id':'e:primary','role':'departure','geometry_samples':[]}]}
    for label,t in [('later',240.),('before',99.),('equal',100.),('first',107.)]:
        event['segments'].append({'segment_id':label,'role':'receiving','associated':False,
            'hog_crossing_evidence':{'crossing_time_s':t},'geometry_samples':[]})
    result=compact_event(event)
    assert [s['id'] for s in result['segments']]==['e:primary','first']
    assert result['display_receiving_candidate']=='first'
    assert result['links']==[]  # A display choice must never manufacture identity.
    assert event['association_issues']==['multiple_or_shared_counterpart_crossings']
    event['segments'].append({'segment_id':'tied','role':'receiving','associated':False,
        'hog_crossing_evidence':{'crossing_time_s':107.},'geometry_samples':[]})
    assert compact_event(event)['display_receiving_candidate'] is None


def test_compact_event_preserves_throw_extent():
    event={'candidate_id':'e','event_prediction':{'crossing_time_s':1.},'segments':[],
           'throw_extent':{'status':'quiet_board_proposal','end_time_s':15.5}}
    assert compact_event(event)['throw_extent']=={'status':'quiet_board_proposal','end_time_s':15.5}


def test_enrich_rink_aggregate_median_overlap_missing_links_status_and_provenance():
    from prototype.scripts.enrich_rink_aggregate import enrich

    agg = {
        'schema_version': 'learned-directional-event-track-bridge-development-v1',
        'context': {'source_sha256': 'abc'},
        'provenance': {
            'local_hog_y_m': {'left': -6.401, 'right': 6.401},
            'promoted_calibrated_receiving_crossings': 3,
            'promoted_calibrated_departure_crossings': 1,
        },
        'events': [
            # Event 1: positive gap (dt=2.0, gap=4.0 -> speed=2.0) + backfilled sample
            {
                'candidate_id': 'E1',
                'event_prediction': {'crossing_time_s': 10.0},
                'segments': [
                    {'segment_id': 'E1:dep', 'camera': 'left_split', 'role': 'departure', 'geometry_samples': [
                        {'time_s': 10.0, 'top_view_m': [0.0, -10.0], 'conditional_height_adjusted_position_m': [0.0, -10.0], 'geometry_backfilled': True},
                    ]},
                    {'segment_id': 'E1:rec', 'camera': 'right_split', 'role': 'receiving', 'geometry_samples': [
                        {'time_s': 12.0, 'top_view_m': [0.0, 20.747], 'conditional_height_adjusted_position_m': [0.0, 20.747]},
                    ]},
                ],
                'cross_view_links': [{'departure_segment': 'E1:dep', 'receiving_segment': 'E1:rec'}],
            },
            # Event 2: positive gap (dt=2.0, gap=6.0 -> speed=3.0)
            {
                'candidate_id': 'E2',
                'event_prediction': {'crossing_time_s': 20.0},
                'segments': [
                    {'segment_id': 'E2:dep', 'camera': 'left_split', 'role': 'departure', 'geometry_samples': [
                        {'time_s': 20.0, 'top_view_m': [0.0, -10.0], 'conditional_height_adjusted_position_m': [0.0, -10.0]},
                    ]},
                    {'segment_id': 'E2:rec', 'camera': 'right_split', 'role': 'receiving', 'geometry_samples': [
                        {'time_s': 22.0, 'top_view_m': [0.0, 18.747], 'conditional_height_adjusted_position_m': [0.0, 18.747]},
                    ]},
                ],
                'cross_view_links': [{'departure_segment': 'E2:dep', 'receiving_segment': 'E2:rec'}],
            },
            # Event 3: simultaneous temporal overlap (rb[0] <= da[-1]) -> 'simultaneous_overlap', excluded from gap stats
            {
                'candidate_id': 'E3',
                'event_prediction': {'crossing_time_s': 30.0},
                'segments': [
                    {'segment_id': 'E3:dep', 'camera': 'left_split', 'role': 'departure', 'geometry_samples': [
                        {'time_s': 35.0, 'top_view_m': [0.0, -18.0], 'conditional_height_adjusted_position_m': [0.0, -18.0]},
                    ]},
                    {'segment_id': 'E3:rec', 'camera': 'right_split', 'role': 'receiving', 'geometry_samples': [
                        {'time_s': 34.0, 'top_view_m': [0.0, 16.0], 'conditional_height_adjusted_position_m': [0.0, 16.0]},
                    ]},
                ],
                'cross_view_links': [{'departure_segment': 'E3:dep', 'receiving_segment': 'E3:rec'}],
            },
            # Event 4: ice-plane-only segment (rink_sample_count == 0) + missing_rink_position + missing_segment links
            {
                'candidate_id': 'E4',
                'event_prediction': {'crossing_time_s': 40.0},
                'segments': [
                    {'segment_id': 'E4:dep', 'camera': 'left_split', 'role': 'departure', 'geometry_samples': [
                        {'time_s': 40.0, 'top_view_m': [0.0, -10.0], 'conditional_height_adjusted_position_m': None},
                    ]},
                    {'segment_id': 'E4:rec', 'camera': 'right_split', 'role': 'receiving', 'geometry_samples': []},
                ],
                'cross_view_links': [
                    {'departure_segment': 'E4:dep', 'receiving_segment': 'E4:rec'},
                    {'departure_segment': 'E4:dep', 'receiving_segment': 'E4:does_not_exist'},
                ],
            },
        ],
    }
    res = enrich(agg)
    # 1. Exact statistics.median on even count [4.0, 6.0] -> 5.0 (not 6.0!)
    assert abs(res['summary']['gap_m_median'] - 5.0) < 1e-6
    assert abs(res['summary']['implied_speed_m_s_median'] - 2.5) < 1e-6
    # 2. Overlap labelled simultaneous_overlap and excluded from positive gap stats
    assert res['events'][2]['cross_view_links'][0]['spatial_consistency'] == 'simultaneous_overlap'
    assert res['summary']['gap_m_max'] == 6.0
    # 3. Missing segment / missing rink position included in cross_view_links and link_status_counts
    assert res['summary']['cross_view_links'] == 5
    assert res['summary']['link_status_counts']['simultaneous_overlap'] == 1
    assert res['summary']['link_status_counts']['missing_rink_position'] == 1
    assert res['summary']['link_status_counts']['missing_segment'] == 1
    # 4. rink_coordinate_status == 'unavailable' when rink_sample_count == 0
    assert res['events'][3]['segments'][0]['rink_sample_count'] == 0
    assert res['events'][3]['segments'][0]['rink_coordinate_status'] == 'unavailable'
    # 5. Upstream provenance preserved and geometry_backfilled preserved on enriched sample
    assert res['provenance']['promoted_calibrated_receiving_crossings'] == 3
    assert res['provenance']['promoted_calibrated_departure_crossings'] == 1
    assert res['events'][0]['segments'][0]['geometry_samples'][0]['geometry_backfilled'] is True


def test_viewer_role_timeline_associated_flag_and_template_fixes(tmp_path):
    from prototype.scripts.render_rink_viewer import TEMPLATE, role_at, role_timeline

    # Complementary opposite roles
    tl = role_timeline([
        {'event_prediction': {'crossing_time_s': 10.0}, 'segments': [{'rink_panel': 'left', 'role': 'receiving'}]},
        {'event_prediction': {'crossing_time_s': 40.0}, 'segments': [{'rink_panel': 'right', 'role': 'receiving'}]},
    ])
    assert role_at(tl, 'left', 15.0) == 'receiving' and role_at(tl, 'right', 15.0) == 'departure'
    assert role_at(tl, 'left', 45.0) == 'departure' and role_at(tl, 'right', 45.0) == 'receiving'

    # compact_event passes associated boolean on segments
    ev = compact_event({
        'candidate_id': 'E1', 'event_prediction': {'crossing_time_s': 10.0},
        'segments': [
            {'segment_id': 'E1:primary', 'role': 'departure', 'associated': False, 'geometry_samples': []},
            {'segment_id': 'E1:receiving:5', 'role': 'receiving', 'associated': True, 'geometry_samples': []},
        ],
    })
    assert [s['associated'] for s in ev['segments']] == [False, True]

    # Template checks: no double lateral_sign flip, null gap_m guarded, state HUD rendered, 60s chunk fallback
    assert 'Math.sign(D.transform?.lateral_sign)' not in TEMPLATE
    assert 'link.gap_m==null' in TEMPLATE
    assert 'renderStateHud(t)' in TEMPLATE
    assert 'loadBoardChunk(k-1)' in TEMPLATE
    assert 'isUnassociatedCand' in TEMPLATE
