import json
from types import SimpleNamespace
import numpy as np
from prototype.match_observation import MatchObserver, project_body
from prototype.score_grid import derive


def test_projection_at_infinity_retains_explicit_failure():
    H=np.array([[1.,0,0],[0,1,0],[0,1,-10]])
    raw,adjusted,diag=project_body(H,[5,10],(0,0,320,360),None,None)
    assert raw is None and adjusted is None
    assert diag['status']=='undefined_projection'


def test_missing_height_model_does_not_discard_available_raw_projection():
    raw,adjusted,diag=project_body(np.eye(3),[5,10],(0,0,320,360),None,None)
    assert raw==[5,10] and adjusted is None
    assert diag['status']=='unavailable'


def test_record_ocr_attaches_frame_index_for_score_grid_derive(tmp_path):
    obs = object.__new__(MatchObserver)
    obs.next_score = None
    obs.interval = 5.0
    obs.ocr_s = 0.0
    obs.last_score = {}
    score_path = tmp_path / 'score-observations.jsonl'
    obs.score_stream = score_path.open('w')
    obs.ocr = SimpleNamespace(observe=lambda frame, now: {
        'time_s': now,
        'totals': {'CAN': {'value': 3}, 'SWE': {'value': 1}},
        'tokens': [
            {'text': 'END', 'normalized': 'END', 'bounds': [0, 0, 10, 10], 'confidence': 0.99},
            {'text': '1', 'normalized': '1', 'bounds': [20, 0, 30, 10], 'confidence': 0.99},
            {'text': '2', 'normalized': '2', 'bounds': [40, 0, 50, 10], 'confidence': 0.99},
            {'text': 'CAN', 'normalized': 'CAN', 'bounds': [0, 20, 10, 30], 'confidence': 0.99},
            {'text': '3', 'normalized': '3', 'bounds': [20, 20, 30, 30], 'confidence': 0.99},
        ],
        'wall_seconds': 0.01,
    })
    try:
        recorded = obs._record_ocr(np.zeros((10, 10, 3), dtype=np.uint8), 10.0, frame_index=300)
    finally:
        obs.score_stream.close()
    assert recorded['frame_index'] == 300
    saved = json.loads(score_path.read_text().splitlines()[0])
    assert saved['frame_index'] == 300
    derived = derive(score_path, tmp_path / 'derived', ['CAN', 'SWE'])
    assert derived['samples'] == 1
    assert derived['non_null_team_cells'] == 1


def test_skipped_inactive_frames_do_not_fragment_open_calibration_gaps():
    obs = object.__new__(MatchObserver)
    obs.calibration_coverage = {
        panel: {'frames': 0, 'registered_frames': 0, 'unsupported_stone_points': 0, 'unregistered_stone_points': 0}
        for panel in ('left', 'right')
    }
    obs.calibration_gaps = {panel: [] for panel in ('left', 'right')}
    obs.open_calibration_gaps = {panel: None for panel in ('left', 'right')}

    def make_state(frame_index, time_s, status, H=None):
        return {
            'frame_index': frame_index,
            'time_s': time_s,
            'boards': {
                'left': {'stones': [], 'registration': {'status': status}, 'homography_normalized_pixels_to_local_metres': H},
                'right': {'stones': [], 'registration': {'status': 'source_calibration_registered'}, 'homography_normalized_pixels_to_local_metres': [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
            },
        }

    # Unregistered at t=1.0 -> skipped frames at t=1.1, 1.2 -> still unregistered at t=2.0 -> registered at t=3.0
    obs._record_coverage(make_state(10, 1.0, 'alignment_unverified', None))
    obs._record_coverage(make_state(11, 1.1, 'geometry_skipped_inactive_interval', None))
    obs._record_coverage(make_state(12, 1.2, 'geometry_skipped_inactive_interval', None))
    obs._record_coverage(make_state(20, 2.0, 'alignment_unverified', None))
    obs._record_coverage(make_state(30, 3.0, 'source_calibration_registered', [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))

    assert len(obs.calibration_gaps['left']) == 1
    gap = obs.calibration_gaps['left'][0]
    assert gap['start_s'] == 1.0 and gap['end_s'] == 2.0
    assert gap['first_frame'] == 10 and gap['last_frame'] == 20
    assert gap['sampled_frames'] == 2
    assert obs.open_calibration_gaps['left'] is None
