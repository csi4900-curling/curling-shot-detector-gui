import json
import pytest

from prototype.board_timeline import BoardTimeline
from prototype.detection_cache import digest
from prototype.post_throw_state import build_board_viewer, suppress_duplicates


def test_upstream_suppression_preserves_evidence_and_separate_stones():
    stones = [{'tracker_id': i, 'bbox_xyxy': box, 'confidence': c}
              for i, box, c in [(1, [0, 0, 10, 10], .9), (2, [.1, 0, 10.1, 10], .8), (3, [30, 0, 40, 10], .7)]]
    board, suppressed = suppress_duplicates({'stones': stones}, .7)
    assert [s['tracker_id'] for s in board['stones']] == [1, 3]
    assert [s['tracker_id'] for s in suppressed] == [2]
    assert len(stones) == 3


def test_build_board_viewer_uses_effects_and_track_colours_without_hmm(tmp_path):
    video = tmp_path / 'v.mp4'
    video.write_bytes(b'board viewer fixture')
    sha = digest(video)
    pub = tmp_path / 'observations'
    pub.mkdir()
    (pub / 'protocol.json').write_text(json.dumps({
        'source_sha256': sha, 'source_size_px': [640, 360],
        'source_fps': 5.0, 'sample_step_frames': 1, 'source_interval_s': [0.0, 1.0],
    }))
    (pub / 'match-observations.jsonl').write_text(json.dumps({
        'time_s': 0.2, 'frame_index': 1,
        'boards': {
            'left': {'stones': [{'tracker_id': 7, 'pixel': [100.0, 150.0], 'bbox_xyxy': [90, 140, 110, 160],
                                 'confidence': 0.9, 'height_adjusted_local_m': [0.1, 0.2], 'ice_plane_local_m': [0.1, 0.2]}]},
            'right': {'stones': []},
        },
        'last_observed_totals': {},
    }) + '\n')
    eff = tmp_path / 'effects.json'
    eff.write_text(json.dumps({
        'source_sha256': sha,
        'events': [{'event_id': 'M00001', 'crossing_time_s': 0.2, 'status': 'review_proposal',
                    'panel': 'left', 'delivered_tracker_id': 7, 'settle_interval_s': [0.4, 0.8],
                    'points_lying_after': {'conditional_points_by_group': {'red': 1, 'yellow': 0},
                                           'status': 'conditional_on_supplied_observations'}}],
    }))
    tc = tmp_path / 'track-colours.json'
    tc.write_text(json.dumps({'tracks': {'left': {'7': 'red'}, 'right': {}}, 'evidence': {'left': {}, 'right': {}}}))
    cfg = tmp_path / 'state.json'
    cfg.write_text(json.dumps({'house_radius_m': 1.829, 'stone_radius_m': 0.139, 'duplicate_nms_iou': 0.7}))
    out = tmp_path / 'boards'
    payload = build_board_viewer(public_run=pub, effects=eff, config_path=cfg, video=video, output=out, track_colours=tc)
    assert payload['summary']['review_proposals'] == 1
    assert (out / 'index.html').exists() and (out / 'states.json').exists() and (out / 'board-timeline/0.js').exists()
    chunk_text = (out / 'board-timeline/0.js').read_text()
    assert '"red"' in chunk_text


def test_build_board_viewer_preserves_disagreement_as_none_and_checks_tc_sha256(tmp_path):
    video = tmp_path / 'v.mp4'
    video.write_bytes(b'board viewer disagreement fixture')
    sha = digest(video)
    pub = tmp_path / 'observations'
    pub.mkdir()
    (pub / 'protocol.json').write_text(json.dumps({
        'source_sha256': sha, 'source_size_px': [640, 360],
        'source_fps': 5.0, 'sample_step_frames': 1, 'source_interval_s': [0.0, 1.0],
    }))
    (pub / 'match-observations.jsonl').write_text(json.dumps({
        'time_s': 0.2, 'frame_index': 1,
        'boards': {
            'left': {'stones': [
                {'tracker_id': 7, 'pixel': [100.0, 150.0], 'bbox_xyxy': [90, 140, 110, 160],
                 'confidence': 0.9, 'height_adjusted_local_m': [0.1, 0.2], 'ice_plane_local_m': [0.1, 0.2]},
                {'tracker_id': 8, 'pixel': [200.0, 150.0], 'bbox_xyxy': [190, 140, 210, 160],
                 'confidence': 0.9, 'height_adjusted_local_m': [0.5, 0.6], 'ice_plane_local_m': [0.5, 0.6]},
            ]},
            'right': {'stones': []},
        },
        'last_observed_totals': {},
    }) + '\n')
    eff = tmp_path / 'effects.json'
    eff.write_text(json.dumps({'source_sha256': sha, 'events': []}))
    cfg = tmp_path / 'state.json'
    cfg.write_text(json.dumps({'house_radius_m': 1.829, 'stone_radius_m': 0.139, 'duplicate_nms_iou': 0.7}))

    # Mismatched track_colours source_sha256 must be rejected.
    bad_tc = tmp_path / 'bad-tc.json'
    bad_tc.write_text(json.dumps({'source_sha256': 'wrong', 'tracks': {'left': {}, 'right': {}}}))
    with pytest.raises(ValueError):
        build_board_viewer(public_run=pub, effects=eff, config_path=cfg, video=video,
                           output=tmp_path / 'bad_out', track_colours=bad_tc)

    # Track 8 has sample_disagreement (None) and must stay null rather than majority-voted.
    tc = tmp_path / 'tc.json'
    tc.write_text(json.dumps({
        'source_sha256': sha,
        'tracks': {'left': {'7': 'red', '8': None}, 'right': {}},
        'evidence': {'left': {'8': {'samples': [
            {'time_s': 0.1, 'prediction': 'red'},
            {'time_s': 0.2, 'prediction': 'red'},
            {'time_s': 0.3, 'prediction': 'yellow'},
        ]}}, 'right': {}},
    }))
    out = tmp_path / 'boards'
    build_board_viewer(public_run=pub, effects=eff, config_path=cfg, video=video, output=out, track_colours=tc)
    chunk_text = (out / 'board-timeline/0.js').read_text()
    rows = json.loads(chunk_text.split('window.receiveBoardState(0,', 1)[1].rsplit(');', 1)[0])
    by_tid = {s[0]: s[5] for s in rows[0]['boards']['left']['stones']}
    assert by_tid[7] == 'red'
    assert by_tid[8] is None


def test_board_timeline_append_preserves_multiple_untracked_stones(tmp_path):
    tl = BoardTimeline(tmp_path / 'bt')
    raw = {
        'time_s': 1.0, 'frame_index': 5,
        'boards': {
            'left': {'stones': [
                {'tracker_id': None, 'pixel': [10.0, 20.0], 'ice_plane_local_m': [0.1, 0.2]},
                {'tracker_id': None, 'pixel': [50.0, 60.0], 'ice_plane_local_m': [1.5, 2.5]},
            ]},
            'right': {'stones': []},
        },
    }
    state = {
        'time_s': 1.0, 'frame_index': 5, 'end_context': {}, 'last_observed_totals': {},
        'boards': {
            'left': {
                'stones': [
                    {'tracker_id': None, 'pixel': [10.0, 20.0], 'position_m': [0.11, 0.22], 'group': None},
                    {'tracker_id': None, 'pixel': [50.0, 60.0], 'position_m': [1.51, 2.52], 'group': None},
                ],
                'conditional_visible_board_points': None,
                'unobserved_previously_received_tracker_ids': [],
                'observed_but_not_retained_received_tracker_ids': [],
                'last_observed_unretained_receiving_tracks': [],
            },
            'right': {
                'stones': [], 'conditional_visible_board_points': None,
                'unobserved_previously_received_tracker_ids': [],
                'observed_but_not_retained_received_tracker_ids': [],
                'last_observed_unretained_receiving_tracks': [],
            },
        },
    }
    tl.append(state, raw)
    tl.finish({'sample_step_frames': 1, 'source_fps': 5.0, 'source_interval_s': [0.0, 2.0]})
    chunk_text = (tmp_path / 'bt/0.js').read_text()
    rows = json.loads(chunk_text.split('window.receiveBoardState(0,', 1)[1].rsplit(');', 1)[0])
    stones = rows[0]['boards']['left']['stones']
    assert stones[0][6:8] == [0.1, 0.2]
    assert stones[1][6:8] == [1.5, 2.5]
