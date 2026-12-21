import numpy as np
import pytest

from prototype.calibrated_camera_geometry import CalibratedCameraGeometry, panel_features
from prototype.tests.test_rink_calibration import bundle


def test_fast_half_scale_registration_skips_foreground_when_accepted(tmp_path, monkeypatch):
    from prototype import camera_foreground

    class FakeForeground:
        def __init__(self, *args, **kwargs):
            self.frames = 0
            self.seconds = 0.0
            self.provenance = {'backend': 'synthetic test stub'}

        def mask(self, image):
            self.frames += 1
            return np.zeros(image.shape[:2], np.uint8)

    monkeypatch.setattr(camera_foreground, 'CameraForeground', FakeForeground)
    path, _, image = bundle(tmp_path)
    g = CalibratedCameraGeometry(
        path,
        alignment='static_feature_similarity',
        foreground_checkpoint='test-stub',
        foreground_sha256='stub',
        fast_scale=0.5,
        fast_nfeatures=1200,
        parallel_panels=True,
    )
    try:
        # Reference frame still runs foreground once during init.
        assert g.foreground.frames == 1
        result = g.observe(image, 1.0)
        assert all(v[0] is not None for v in result.values())
        assert all(v[1].get('registration_tier') == 'fast_scale_0.5' for v in result.values())
        # Accepted on fast path: no current-frame foreground mask needed.
        assert g.foreground.frames == 1
        prov = g.provenance()
        assert prov['fast_accepted'] == 2
        assert prov['fallback_attempts'] == 0
        assert prov['fast_scale'] == 0.5
        assert prov['parallel_panels'] is True
    finally:
        g.close()


def test_fast_half_scale_falls_back_to_full_res_and_abstains_on_blank_frame(tmp_path, monkeypatch):
    from prototype import camera_foreground

    class FakeForeground:
        def __init__(self, *args, **kwargs):
            self.frames = 0
            self.seconds = 0.0
            self.provenance = {'backend': 'synthetic test stub'}

        def mask(self, image):
            self.frames += 1
            return np.zeros(image.shape[:2], np.uint8)

    monkeypatch.setattr(camera_foreground, 'CameraForeground', FakeForeground)
    path, _, _ = bundle(tmp_path)
    g = CalibratedCameraGeometry(
        path,
        alignment='static_feature_similarity',
        foreground_checkpoint='test-stub',
        foreground_sha256='stub',
        fast_scale=0.5,
        fast_nfeatures=1200,
        parallel_panels=True,
    )
    try:
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = g.observe(blank, 1.0)
        assert all(v[0] is None for v in result.values())
        assert all(v[1].get('registration_tier') == 'full_res_fallback' for v in result.values())
        # Blank frame triggers one shared foreground mask during fallback, not two.
        assert g.foreground.frames == 2
        assert g.provenance()['fallback_attempts'] == 2
        assert g.provenance()['fast_accepted'] == 0
    finally:
        g.close()


def test_panel_features_scaled_maps_keypoints_back_to_1080p():
    rng = np.random.default_rng(7)
    image = rng.integers(120, 255, (1080, 1920, 3), np.uint8)
    pts_left, desc_left = panel_features(image, 'left', scale=0.5, nfeatures=400)
    pts_right, desc_right = panel_features(image, 'right', scale=0.5, nfeatures=400)
    assert len(pts_left) > 0 and desc_left is not None
    assert len(pts_right) > 0 and desc_right is not None
    assert float(pts_left[:, 0].max()) <= 960.5
    assert float(pts_right[:, 0].min()) >= 959.5
    assert float(pts_right[:, 0].max()) <= 1920.5


def test_fast_scale_rejects_invalid_values(tmp_path):
    path, _, _ = bundle(tmp_path)
    with pytest.raises(ValueError, match='fast_scale'):
        CalibratedCameraGeometry(path, alignment='static_feature_similarity', fast_scale=1.0)
    with pytest.raises(ValueError, match='fast_scale'):
        CalibratedCameraGeometry(path, alignment='static_feature_similarity', fast_scale=0.05)


def test_batched_track_colours_matches_single_frame_calls(tmp_path, monkeypatch):
    import json
    from prototype import track_colours
    from prototype.detection_cache import digest

    video = tmp_path / 'clip.mp4'
    import cv2

    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (160, 120))
    for i in range(25):
        frame = np.full((120, 160, 3), 40 + i * 3, dtype=np.uint8)
        frame[20:60, 20:60] = (0, 0, 220)  # red-ish
        frame[20:60, 100:140] = (0, 220, 220)  # yellow-ish
        writer.write(frame)
    writer.release()

    run_dir = tmp_path / 'obs'
    run_dir.mkdir()
    (run_dir / 'protocol.json').write_text(json.dumps({'source_sha256': digest(video)}))
    with (run_dir / 'match-observations.jsonl').open('w') as f:
        for idx in range(25):
            row = {
                'frame_index': idx,
                'time_s': idx / 10.0,
                'boards': {
                    'left': {
                        'stones': [{
                            'tracker_id': 1,
                            'body_point_support': {'status': 'full_body_box'},
                            'bbox_xyxy': [20.0, 20.0, 60.0, 60.0],
                        }]
                    },
                    'right': {
                        'stones': [{
                            'tracker_id': 2,
                            'body_point_support': {'status': 'full_body_box'},
                            'bbox_xyxy': [100.0, 20.0, 140.0, 60.0],
                        }]
                    },
                },
            }
            f.write(json.dumps(row) + '\n')

    calls = []

    class FakeBatchedColourModel:
        def __init__(self, _cfg):
            self.provenance = {'backend': 'fake-batched'}

        def classify_crops(self, crops_bgr, *, batch_size=64):
            calls.append(len(crops_bgr))
            out = []
            for idx, crop in enumerate(crops_bgr):
                if crop is None or crop.size == 0:
                    out.append({'detection_index': idx, 'status': 'unavailable_invalid_crop', 'prediction': None})
                else:
                    mean_g = float(crop[:, :, 1].mean())
                    pred = 'yellow' if mean_g > 100 else 'red'
                    out.append({'detection_index': idx, 'status': 'unverified_colour_ranking',
                                'prediction': pred, 'cosine_similarity': {'red': 0.1, 'yellow': 0.9}})
            return out

    from prototype import stone_colour_model
    monkeypatch.setattr(stone_colour_model, 'StoneColourModel', FakeBatchedColourModel)
    out_path = tmp_path / 'track-colours.json'
    result = track_colours.run(
        public_run=run_dir,
        video=video,
        config_path=tmp_path / 'unused.json',
        output=out_path,
        settings={'samples_per_track': 5, 'minimum_track_observations': 20, 'batch_size': 64},
    )
    assert result['tracks'] == {'left': {'1': 'red'}, 'right': {'2': 'yellow'}}
    # 10 crops across 5 frames flushed in a single batch call!
    assert calls == [10]


def test_stone_history_allows_scheduled_inactive_skips_between_throws_but_not_real_gaps():
    from prototype.stone_history import histories

    def make_event(eid, arrival, settled, change):
        stone = dict(in_play_before=change != 'delivered', in_play_after=True, before_m=[0, 0], after_m=[0, 0],
                     before_tracker_id=4, after_tracker_id=4, change=change, colour='red',
                     colour_differs_along_track=False)
        return dict(event_id=eid, crossing_time_s=arrival, arrival_time_s=arrival, settle_interval_s=settled,
                    panel='right', stones=[stone])

    events = [make_event('A', 1, [3, 4], 'delivered'), make_event('B', 7, [9, 10], 'unchanged')]
    frames = []
    for i in range(4, 11):
        if i in (5, 6):
            # Inactive interval between throws: scheduled skip is allowed.
            board = {'registration': {'status': 'geometry_skipped_inactive_interval'},
                     'stones': [dict(tracker_id=4, height_adjusted_local_m=None)]}
        else:
            board = {'registration': {'status': 'source_calibration_registered'},
                     'stones': [dict(tracker_id=4, height_adjusted_local_m=[0, 0])]}
        frames.append(dict(time_s=i, frame_index=i, current_end=1, boards={'right': board}))

    res = histories({'events': events}, frames, 0.139, 1, 1)
    assert res['membership']['B/0'] == 'A/0'
    assert not res['stops']

    # Real alignment_unverified gap between throws MUST still break continuity!
    frames[1]['boards']['right']['registration']['status'] = 'alignment_unverified'
    res_gap = histories({'events': events}, frames, 0.139, 1, 1)
    assert res_gap['membership']['B/0'] == 'B/0'
    assert 'A/0' in res_gap['stops']


def test_window_merging_and_membership():
    from prototype.learned_event_pipeline import _merge_windows, _in_windows

    w = _merge_windows([(-5, 10), (8, 20), (30, 50), (45, 70)], 0.0, 60.0)
    assert w == [(0.0, 20.0), (30.0, 60.0)]
    assert _in_windows(0.0, w)
    assert _in_windows(15.0, w)
    assert not _in_windows(25.0, w)
    assert _in_windows(60.0, w)


def test_aux_line_liang_barsky_clipping_and_behind_camera_rejection():
    from prototype.learned_event_pipeline import _clip_segment_2d, _project_aux_hog_line

    # Diagonal line from (0.1, -0.5) to (0.4, 0.5) crosses y=0 at x=0.25 (NOT clamped to x=0.1!).
    clipped = _clip_segment_2d((0.1, -0.5), (0.4, 0.5), 0.0, 0.0, 0.5, 1.0)
    assert clipped is not None
    assert clipped[0] == pytest.approx([0.25, 0.0])
    assert clipped[1] == pytest.approx([0.4, 0.5])

    # Segment completely outside y bounds returns None instead of clamping to y=0.
    assert _clip_segment_2d((0.1, -0.5), (0.4, -0.2), 0.0, 0.0, 0.5, 1.0) is None

    # Projection with v[2] <= 0 (behind camera) must return None.
    Hinv_behind = np.array([[100.0, 0.0, 160.0], [0.0, 100.0, 180.0], [0.0, -1.0, 1.0]])
    H_behind = np.linalg.inv(Hinv_behind)
    assert _project_aux_hog_line(H_behind, 6.401, 'left') is None


def test_seek_capture_steps_forward_from_keyframe_and_rejects_closed_or_shifted():
    from prototype.learned_event_pipeline import _seek_capture

    class FakeCap:
        def __init__(self, opened=True, land=0, fail_grab=False):
            self._opened = opened
            self._land = land
            self._fail_grab = fail_grab
            self.pos = 0
            self.grabs = 0

        def isOpened(self):
            return self._opened

        def set(self, _prop, _target):
            self.pos = self._land

        def get(self, _prop):
            return self.pos

        def grab(self):
            if self._fail_grab:
                return False
            self.pos += 1
            self.grabs += 1
            return True

    with pytest.raises(RuntimeError, match='Cannot open'):
        _seek_capture(FakeCap(opened=False), 10, 'probe')

    cap_ok = FakeCap(opened=True, land=6)
    _seek_capture(cap_ok, 10, 'probe')
    assert cap_ok.pos == 10 and cap_ok.grabs == 4

    with pytest.raises(RuntimeError, match='seek mismatch'):
        _seek_capture(FakeCap(opened=True, land=12), 10, 'probe')


def test_pipeline_progress_separation_code_hashes_cache_miss_and_failure_json(tmp_path, monkeypatch):
    import json
    import sys
    import types
    import cv2
    from prototype import detection_cache, frozen_panel, learned_event_pipeline, match_observation

    video = tmp_path / 'match.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (160, 120))
    for i in range(10):
        writer.write(np.full((120, 160, 3), 30 + i * 5, dtype=np.uint8))
    writer.release()

    tracker_yaml = tmp_path / 'bytetrack.yaml'
    tracker_yaml.write_text('tracker_type: bytetrack\ntrack_low_thresh: 0.2\n')
    line_cfg = tmp_path / 'lines.json'
    line_cfg.write_text(json.dumps({
        'schema_version': 'stone-line-events-v1',
        'sample_hz': 10.0,
        'detector_confidence': 0.1,
        'tracker_config': 'bytetrack.yaml',
        'lines': [{'id': 'gate', 'endpoints_normalized': [[0.1, 0.5], [0.4, 0.5]],
                   'direction': 'both', 'deadband_normalized': 0}],
    }))
    match_cfg = tmp_path / 'match.json'
    match_cfg.write_text(json.dumps({'geometry_mode': 'test_stub'}))

    fake_ultralytics = types.ModuleType('ultralytics')
    fake_ultralytics.__version__ = '0.0-fake'
    fake_trackers = types.ModuleType('ultralytics.trackers')
    fake_bt = types.ModuleType('ultralytics.trackers.byte_tracker')
    fake_engine = types.ModuleType('ultralytics.engine')
    fake_results = types.ModuleType('ultralytics.engine.results')
    fake_utils = types.ModuleType('ultralytics.utils')

    class FakeTracker:
        def __init__(self, _ns):
            pass

        def update(self, _boxes):
            return []

    class FakeBoxes:
        def __init__(self, boxes, shape):
            self.boxes = boxes

    class FakeYAML:
        @staticmethod
        def load(_path):
            return {'tracker_type': 'bytetrack', 'track_low_thresh': 0.2}

    fake_bt.BYTETracker = FakeTracker
    fake_results.Boxes = FakeBoxes
    fake_utils.YAML = FakeYAML

    class FakeDetector:
        def __init__(self, *args, **kwargs):
            self.provenance = {'backend': 'fake', 'classes': {0: 'stone'}}

        def detect(self, frame, *, confidence=0.25):
            return {'detections': [], 'wall_seconds': 0.001, 'upstream_speed_ms': {}}

    class FakeObserver:
        def __init__(self, _cfg, out_dir):
            self.config = {}
            self.geometry = None
            self.next_score = None
            self.geometry_s = 0.0
            self.closed = False

        def observe(self, frame, row, *, write_stream=True, run_ocr=True):
            return {'time_s': row['time_s'], 'frame_index': row['frame_index']}

        def close(self):
            self.closed = True

    monkeypatch.setattr(learned_event_pipeline, 'StoneDetector', FakeDetector)
    monkeypatch.setattr(frozen_panel, 'scan', lambda _v: {'samples': 1, 'panels': {'left': {'frozen_intervals': []}, 'right': {'frozen_intervals': []}}})
    monkeypatch.setattr(match_observation, 'MatchObserver', FakeObserver)

    modules_patch = {
        'ultralytics': fake_ultralytics,
        'ultralytics.trackers': fake_trackers,
        'ultralytics.trackers.byte_tracker': fake_bt,
        'ultralytics.engine': fake_engine,
        'ultralytics.engine.results': fake_results,
        'ultralytics.utils': fake_utils,
    }
    monkeypatch.setitem(sys.modules, 'ultralytics', fake_ultralytics)
    for k, v in modules_patch.items():
        monkeypatch.setitem(sys.modules, k, v)

    out1 = tmp_path / 'run1'
    learned_event_pipeline.run(
        video, out1, line_cfg, tmp_path / 'ckpt.pt',
        start=0.0, end=0.5, source_id='test', match_state_config=match_cfg,
    )
    protocol = json.loads((out1 / 'protocol.json').read_text())
    assert 'frozen_panel.py' in protocol['code_sha256']
    assert 'directional_handoff.py' in protocol['code_sha256']
    progress = json.loads((out1 / 'progress.json').read_text())
    assert progress['phase'] == 'detection'
    assert progress['detection_complete'] is True
    assert progress['samples'] == 5
    geo_progress = json.loads((out1 / 'geometry_progress.json').read_text())
    assert geo_progress['phase'] == 'geometry'
    assert geo_progress['samples'] == 5
    # Committed prefix verification succeeds cleanly on finalized progress.json.
    verified = detection_cache.verify_committed_prefix(out1)
    assert verified['verified_sampled_frames'] == 5

    # Full (non-prefix) cache miss raises ValueError and records failure.json.
    out_miss = tmp_path / 'run_cache_miss'
    with pytest.raises(ValueError, match='Full detection cache missed requested frame'):
        learned_event_pipeline.run(
            video, out_miss, line_cfg, tmp_path / 'ckpt.pt',
            start=0.0, end=0.8, source_id='test', detection_cache=out1,
        )
    failure = json.loads((out_miss / 'failure.json').read_text())
    assert failure['status'] == 'failed'
    assert 'Full detection cache missed' in failure['error']

    # Startup failure inside MatchObserver writes failure.json and does not get masked by cache.close().
    class FailingObserver:
        def __init__(self, _cfg, _out):
            raise RuntimeError('observer startup boom')

    monkeypatch.setattr(match_observation, 'MatchObserver', FailingObserver)
    orig_close = detection_cache.DetectionCache.close
    monkeypatch.setattr(detection_cache.DetectionCache, 'close', lambda self: (_ for _ in ()).throw(ValueError('close boom')))
    out_fail = tmp_path / 'run_startup_fail'
    with pytest.raises(RuntimeError, match='observer startup boom'):
        learned_event_pipeline.run(
            video, out_fail, line_cfg, tmp_path / 'ckpt.pt',
            start=0.0, end=0.5, source_id='test', match_state_config=match_cfg, detection_cache=out1,
        )
    monkeypatch.setattr(detection_cache.DetectionCache, 'close', orig_close)
    fail_json = json.loads((out_fail / 'failure.json').read_text())
    assert 'observer startup boom' in fail_json['error']

