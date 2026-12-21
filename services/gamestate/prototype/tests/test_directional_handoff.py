from prototype.directional_handoff import metric_crossings,hypotheses


def row(t,left,right):
    return {'time_s':t,'boards':{panel:{'stones':[] if y is None else [{'tracker_id':k,
        'height_adjusted_local_m':[0,y],'pixel':[100*k,200],'confidence':.9}]}
        for panel,y,k in [('left',left,1),('right',right,2)]}}


def test_signed_coordinate_conventions_and_observation_gaps():
    values=metric_crossings([row(0,-7,6),row(1,-6,7)],hog_y_by_panel={'left':-6.401,'right':6.401})
    assert {(e['panel'],e['role']) for e in values}=={('left','receiving'),('right','departure')}
    assert metric_crossings([row(0,-7,6),row(1,None,None),row(2,-6,7)],hog_y_by_panel={'left':-6.401,'right':6.401})==[]


def test_arrival_primary_looks_back_for_departure():
    events=[{'id':'A','crossing_time_s':10}]
    roles={'A':{'role':'receiving','panel':'left'}}
    c=[{'id':'right-out','crossing_time_s':7,'panel':'right','role':'departure'},
       {'id':'right-in','crossing_time_s':8,'panel':'right','role':'receiving'},
       {'id':'too-late','crossing_time_s':11,'panel':'right','role':'departure'}]
    h=hypotheses(events,roles,c,[0,20])['A']
    assert h['status']=='provisional_unique_temporal_hog_crossing'
    assert [e['id'] for e in h['candidates']]==['right-out']


def test_multiple_candidates_and_unknown_roles_are_retained():
    events=[{'id':'A','crossing_time_s':10},{'id':'B','crossing_time_s':20}]
    roles={'A':{'role':'departure','panel':'left'},'B':{'role':'unassigned'}}
    c=[{'id':str(i),'crossing_time_s':i,'panel':'right','role':'receiving'} for i in [12,13]]
    h=hypotheses(events,roles,c,[0,25])
    assert h['A']['status']=='ambiguous' and len(h['A']['candidates'])==2
    assert h['B']['status']=='unresolved' and not h['B']['candidates']


def test_unmatched_and_ambiguous_receiving_observations_are_not_dropped():
    from prototype.directional_event_aggregate import retain_camera_crossings
    events=[{'id':'departure','track_id':1,'crossing_time_s':10.0,'crossing_point_normalized':[.25,.2]}]
    crossings=[{'id':'out','panel':'left','role':'departure','track_id':1,'crossing_time_s':10.1},
               {'id':'incoming-A','panel':'right','role':'receiving','track_id':2,'crossing_time_s':22.0},
               {'id':'incoming-B','panel':'right','role':'receiving','track_id':3,'crossing_time_s':23.0},
               {'id':'unmatched','panel':'right','role':'receiving','track_id':4,'crossing_time_s':40.0},
               {'id':'reused-id-later','panel':'left','role':'receiving','track_id':1,'crossing_time_s':510.0}]
    h={'departure':{'candidates':crossings[1:3]}}
    r=retain_camera_crossings(crossings,events,h,[{'candidate_id':'departure','cross_view_links':[]}])
    assert len(r)==5
    assert r[0]['association_status']=='primary_track_observation'
    assert all(x['association_status']=='unresolved_or_ambiguous' for x in r[1:])
    assert r[1]['candidate_event_ids']==['departure'] and r[3]['candidate_event_ids']==[]
    # A tracker ID reused 500 s later must not inherit the earlier event's association.
    assert r[4]['primary_track_event_ids']==[]
    assert all(not x['physical_delivery_verified'] for x in r)


def test_rink_enrichment_preserves_unassigned_crossings_with_no_primary_event():
    from prototype.scripts.enrich_rink_aggregate import enrich
    crossings=[{'id':'incoming','panel':'right','role':'receiving','crossing_time_s':10.,
                'association_status':'unresolved_or_ambiguous'}]
    a={'schema_version':'learned-directional-event-track-bridge-development-v1',
       'events':[],'camera_crossings':crossings,'provenance':{'local_hog_y_m':{'left':-6.401,'right':6.401}}}
    result=enrich(a)
    assert result['camera_crossings']==crossings
    assert result['events']==[] and result['summary']['events']==0


def test_unresolved_camera_track_uses_same_rink_mapping_without_an_event_link():
    import copy
    from prototype.directional_event_aggregate import camera_fragment_events
    from prototype.scripts.enrich_rink_aggregate import enrich
    crossing={'id':'incoming','panel':'right','role':'receiving','association_status':'unresolved_or_ambiguous'}
    raw={'candidate_id':'incoming','event_prediction':{'crossing_time_s':10.},'failure_reasons':['cross_view_identity_unresolved'],
         'cross_view_links':[],'segments':[{'segment_id':'incoming:primary','camera':'right_split','role':'unassigned',
             'geometry_samples':[{'time_s':10.,'top_view_m':[.3,6.5],'conditional_height_adjusted_position_m':[.3,6.4]}]}]}
    before=copy.deepcopy(raw);fragments=camera_fragment_events([crossing],{'incoming':raw})
    a={'schema_version':'learned-directional-event-track-bridge-development-v1','events':[],
       'unresolved_camera_fragments':fragments,'provenance':{'local_hog_y_m':{'left':-6.401,'right':6.401}}}
    result=enrich(a);f=result['unresolved_camera_fragments'][0]
    assert raw==before and result['events']==[]
    assert f['observation_only'] and f['cross_view_links']==[]
    assert f['segments'][0]['geometry_samples'][0]['rink_position_m'][0]==.3
    assert not f['segments'][0]['physical_identity_verified']
    assert f['segments'][0]['geometry_samples'][0]['rink_position_m'][1]==34.747-6.4


def test_colour_ties_require_known_opposite_rivals_and_no_shared_crossings():
    from prototype.directional_handoff import resolve_colour_ties

    cases = [
        ('red', 'yellow', {}, 'r1'),
        ('yellow', 'red', {}, 'r2'),
        ('red', 'red', {}, None),
        ('red', None, {}, None),
        ('yellow', 'yellow', {}, None),
        ('red', 'yellow', {'r1': ['A', 'B']}, None),
    ]
    for first, second, shared, expected in cases:
        candidates = [{'id': 'r1', 'track_id': 1, 'panel': 'right'},
                      {'id': 'r2', 'track_id': 2, 'panel': 'right'}]
        hypothesis = {'status': 'ambiguous', 'candidates': candidates,
                      'role_evidence': {'role': 'departure', 'panel': 'left'},
                      'shared_counterpart_candidates': shared}
        resolve_colour_ties([{'id': 'A', 'track_id': 3}], {'A': hypothesis},
                            {'left': {'3': 'red'}, 'right': {'1': first, '2': second}})
        assert hypothesis.get('selected_counterpart_id') == expected
        assert hypothesis['status'] == ('ambiguous' if expected is None else 'provisional_unique_colour_match')
        assert hypothesis['candidates'] == candidates


def test_metric_crossings_rejects_same_sign_hog_coordinates():
    import pytest

    for bad in ({'left': 6.401, 'right': 6.401}, {'left': -6.401, 'right': -6.401}):
        with pytest.raises(ValueError, match='opposite signs'):
            metric_crossings([], hog_y_by_panel=bad)


def test_hypotheses_primary_by_track_handles_reused_ids_and_compares_candidate_time():
    # Primary event L1 uses (left, 10) at t=100; L2 reuses (left, 10) at t=1000.
    # M1 at t=115 must NOT link to L1's own crossing at t=100.4 (within 15s of L1).
    # M2 at t=615 MUST still be allowed to link to a non-primary crossing of (left, 10) at t=600.
    events = [
        {'id': 'L1', 'crossing_time_s': 100.0, 'track_id': 10},
        {'id': 'M1', 'crossing_time_s': 115.0, 'track_id': 20},
        {'id': 'M2', 'crossing_time_s': 615.0, 'track_id': 30},
        {'id': 'L2', 'crossing_time_s': 1000.0, 'track_id': 10},
    ]
    roles = {
        'L1': {'role': 'departure', 'panel': 'left'},
        'M1': {'role': 'receiving', 'panel': 'right'},
        'M2': {'role': 'receiving', 'panel': 'right'},
        'L2': {'role': 'departure', 'panel': 'left'},
    }
    crossings = [
        {'id': 'c1', 'panel': 'left', 'track_id': 10, 'role': 'departure', 'crossing_time_s': 100.4},
        {'id': 'c2', 'panel': 'left', 'track_id': 10, 'role': 'departure', 'crossing_time_s': 600.0},
    ]
    h = hypotheses(events, roles, crossings, [0.0, 1200.0])
    assert h['M1']['status'] == 'unresolved' and h['M1']['candidates'] == []
    assert h['M2']['status'] == 'provisional_unique_temporal_hog_crossing'
    assert [c['id'] for c in h['M2']['candidates']] == ['c2']


def test_short_receiving_approach_signed_y_short_of_hog_used_tracks_and_conflicts():
    from prototype.directional_handoff import resolve_short_receiving_approaches

    def make_rows(spec):
        by_t = {}
        for tid, pts in spec:
            for t, y in pts:
                by_t.setdefault(t, []).append({
                    'tracker_id': tid, 'height_adjusted_local_m': [0.1, y],
                    'pixel': [1400.0, 600.0], 'confidence': 0.9,
                })
        return [{'time_s': t, 'boards': {'left': {'stones': []}, 'right': {'stones': stones}}}
                for t, stones in sorted(by_t.items())]

    hog = {'left': -6.401, 'right': 6.401}

    # 1. Stone behind tee (negative y on positive-hog panel) must NOT look like a far-ice approach.
    behind_tee = [(12.0 + i, -16.0 + 1.8 * i) for i in range(6)]  # -16..-7
    # 2. Stone that crossed past hog into house (y=16 -> 3.0) must NOT match short-of-hog approach.
    crossed_hog = [(12.0 + i, 16.0 - 2.6 * i) for i in range(6)]  # 16..3.0
    events = [{'id': 'L1', 'crossing_time_s': 10.0, 'track_id': 1}]
    handoffs = {'L1': {'status': 'unresolved', 'role_evidence': {'role': 'departure', 'panel': 'left'},
                       'interval_s': [10.0, 40.0], 'candidates': []}}
    assert resolve_short_receiving_approaches(
        events, handoffs, make_rows([(50, behind_tee), (51, crossed_hog)]), hog_y_by_panel=hog
    ) == []
    assert handoffs['L1']['status'] == 'unresolved'

    # 3. Already-used track on receiving panel is skipped.
    valid_short = [(12.0 + i, 16.0 - 1.8 * i) for i in range(6)]  # 16.0 .. 7.0 (short of 6.401)
    events_used = [
        {'id': 'L1', 'crossing_time_s': 10.0, 'track_id': 1},
        {'id': 'R1', 'crossing_time_s': 5.0, 'track_id': 42},
    ]
    handoffs_used = {
        'L1': {'status': 'unresolved', 'role_evidence': {'role': 'departure', 'panel': 'left'},
               'interval_s': [10.0, 40.0], 'candidates': []},
        'R1': {'status': 'unresolved', 'role_evidence': {'role': 'receiving', 'panel': 'right'},
               'interval_s': [0.0, 5.0], 'candidates': []},
    }
    assert resolve_short_receiving_approaches(
        events_used, handoffs_used, make_rows([(42, valid_short)]), hog_y_by_panel=hog
    ) == []

    # 4. Multi-event conflict marks both ambiguous and emits no duplicate approach IDs.
    events_conflict = [
        {'id': 'L1', 'crossing_time_s': 10.0, 'track_id': 1},
        {'id': 'L2', 'crossing_time_s': 11.0, 'track_id': 2},
    ]
    handoffs_conflict = {
        'L1': {'status': 'unresolved', 'role_evidence': {'role': 'departure', 'panel': 'left'},
               'interval_s': [10.0, 40.0], 'candidates': []},
        'L2': {'status': 'unresolved', 'role_evidence': {'role': 'departure', 'panel': 'left'},
               'interval_s': [11.0, 41.0], 'candidates': []},
    }
    added = resolve_short_receiving_approaches(
        events_conflict, handoffs_conflict, make_rows([(42, valid_short)]), hog_y_by_panel=hog
    )
    assert [c['id'] for c in added] == ['approach:right:42']  # Deduplicated!
    assert handoffs_conflict['L1']['status'] == 'ambiguous'
    assert handoffs_conflict['L2']['status'] == 'ambiguous'
    assert handoffs_conflict['L1']['shared_counterpart_candidates'] == {'approach:right:42': ['L1', 'L2']}


def test_post_hog_departures_keeps_unknown_colour_rival_and_detects_shared_conflict():
    from prototype.directional_handoff import resolve_post_hog_departures

    def make_rows(spec):
        by_t = {}
        for tid, pts in spec:
            for t, y in pts:
                by_t.setdefault(t, []).append({
                    'tracker_id': tid, 'height_adjusted_local_m': [0.1, y],
                    'pixel': [200.0, 300.0], 'confidence': 0.9,
                })
        return [{'time_s': t, 'boards': {'left': {'stones': stones}, 'right': {'stones': []}}}
                for t, stones in sorted(by_t.items())]

    hog = {'left': -6.401, 'right': 6.401}
    p1 = [(808.0 + i, -7.8 - i * 4.0) for i in range(5)]
    p2 = [(809.0 + i, -8.0 - i * 4.0) for i in range(5)]

    # 1. Rival with unknown (None) colour must NOT be silently discarded.
    events = [{'id': 'M1', 'crossing_time_s': 819.0, 'track_id': 200}]
    handoffs = {'M1': {'status': 'unresolved', 'role_evidence': {'role': 'receiving', 'panel': 'right'},
                       'interval_s': [780.0, 819.0], 'candidates': []}}
    assert resolve_post_hog_departures(
        events, handoffs, make_rows([(1421, p1), (1422, p2)]),
        hog_y_by_panel=hog,
        track_colours={'right': {'200': 'red'}, 'left': {'1421': 'red', '1422': None}},
    ) == []
    assert handoffs['M1']['status'] == 'unresolved'

    # 2. Shared post-hog departure across two unresolved receiving events marks both ambiguous.
    events_two = [
        {'id': 'M1', 'crossing_time_s': 819.0, 'track_id': 200},
        {'id': 'M2', 'crossing_time_s': 820.0, 'track_id': 201},
    ]
    handoffs_two = {
        'M1': {'status': 'unresolved', 'role_evidence': {'role': 'receiving', 'panel': 'right'},
               'interval_s': [780.0, 819.0], 'candidates': []},
        'M2': {'status': 'unresolved', 'role_evidence': {'role': 'receiving', 'panel': 'right'},
               'interval_s': [781.0, 820.0], 'candidates': []},
    }
    added = resolve_post_hog_departures(
        events_two, handoffs_two, make_rows([(1421, p1)]), hog_y_by_panel=hog
    )
    assert [c['id'] for c in added] == ['post_hog_dep:left:1421']
    assert handoffs_two['M1']['status'] == 'ambiguous'
    assert handoffs_two['M2']['status'] == 'ambiguous'
    assert handoffs_two['M1']['shared_counterpart_candidates'] == {'post_hog_dep:left:1421': ['M1', 'M2']}
