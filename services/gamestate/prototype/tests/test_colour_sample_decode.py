import hashlib
import json
import sys
import types
from contextlib import nullcontext
from unittest import mock

import cv2
import numpy as np
import pytest

from prototype import track_colours
from prototype.detection_cache import digest
from prototype.track_colours import candidates, read_sample


class Capture:
    def __init__(self, position, fail_grab=False, wrong_seek=False, keyframe_offset=0):
        self.position = position
        self.fail_grab = fail_grab
        self.wrong_seek = wrong_seek
        self.keyframe_offset = keyframe_offset
        self.seeks = []

    def get(self, _):
        return self.position

    def set(self, _, target):
        self.seeks.append(target)
        if self.wrong_seek:
            self.position = target + 1
        elif self.keyframe_offset:
            self.position = max(0, target - self.keyframe_offset)
        else:
            self.position = target

    def grab(self):
        if self.fail_grab:
            return False
        self.position += 1
        return True

    def read(self):
        index = self.position
        self.position += 1
        return True, index


def test_adjacent_samples_decode_in_order_and_recover_by_exact_seek():
    capture = Capture(5)
    assert read_sample(capture, 8) == 8 and not capture.seeks
    capture.fail_grab = True
    assert read_sample(capture, 11) == 11 and capture.seeks == [11]
    assert read_sample(capture, 2) == 2 and capture.seeks == [11, 2]
    capture.wrong_seek = True
    assert read_sample(capture, 60) is None


def test_seek_landing_on_earlier_keyframe_steps_forward_with_grab():
    capture = Capture(0, keyframe_offset=6)
    # Jump > 180 frames so read_sample takes the seek path, lands at 294, and grabs 6 frames to 300.
    assert read_sample(capture, 300) == 300
    assert capture.seeks == [300]
    assert capture.position == 301


def test_candidates_rejects_non_positive_samples_per_track(tmp_path):
    obs = tmp_path / 'match-observations.jsonl'
    obs.write_text('')
    for bad in (0, -1, False):
        with pytest.raises(ValueError, match='samples_per_track'):
            candidates(obs, {'samples_per_track': bad, 'minimum_track_observations': 1})


def test_run_handles_malformed_bbox_length_without_unpack_crash(tmp_path, monkeypatch):
    video = tmp_path / 'clip.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (100, 100))
    for _ in range(5):
        writer.write(np.full((100, 100, 3), 120, dtype=np.uint8))
    writer.release()
    run_dir = tmp_path / 'obs'
    run_dir.mkdir()
    (run_dir / 'protocol.json').write_text(json.dumps({'source_sha256': digest(video)}))
    with (run_dir / 'match-observations.jsonl').open('w') as f:
        for i in range(5):
            f.write(json.dumps({
                'frame_index': i, 'time_s': i / 10.0,
                'boards': {'left': {'stones': [{
                    'tracker_id': 1,
                    'body_point_support': {'status': 'full_body_box'},
                    'bbox_xyxy': [10.0, 20.0],  # malformed length != 4
                }]}, 'right': {'stones': []}},
            }) + '\n')

    class FakeModel:
        def __init__(self, _cfg):
            self.provenance = {'backend': 'fake'}

        def classify_crops(self, crops, *, batch_size=64):
            assert all(c is None for c in crops)
            return [{'status': 'unavailable_invalid_crop', 'prediction': None} for _ in crops]

    from prototype import stone_colour_model
    monkeypatch.setattr(stone_colour_model, 'StoneColourModel', FakeModel)
    res = track_colours.run(
        public_run=run_dir, video=video, config_path=tmp_path / 'unused.json',
        output=tmp_path / 'out.json',
        settings={'samples_per_track': 2, 'minimum_track_observations': 3},
    )
    assert res['tracks'] == {'left': {'1': None}}
    assert res['evidence']['left']['1']['status'] == 'unavailable'


def test_stone_colour_model_verifies_expected_weights_sha256(tmp_path):
    weights_file = tmp_path / 'weights.bin'
    weights_file.write_bytes(b'fake-openclip-weights')
    actual_sha = hashlib.sha256(b'fake-openclip-weights').hexdigest()

    class _FakeTensor:
        def norm(self, dim=-1, keepdim=True):
            return 1.0

        def __truediv__(self, other):
            return self

    class _FakeModel:
        def eval(self):
            pass

        def encode_text(self, _tokens):
            return _FakeTensor()

    fake_torch = types.ModuleType('torch')
    fake_torch.__version__ = '0.0-fake'
    fake_torch.get_num_threads = lambda: 4
    fake_torch.set_num_threads = lambda n: None
    fake_torch.inference_mode = lambda: nullcontext()

    fake_open_clip = types.ModuleType('open_clip')
    fake_open_clip.__version__ = '0.0-fake'
    fake_open_clip.get_pretrained_cfg = lambda model, pretrained: {'url': 'fake'}
    fake_open_clip.download_pretrained = lambda pretrained, cache_dir=None: str(weights_file)
    fake_open_clip.create_model_and_transforms = lambda *a, **kw: (_FakeModel(), None, None)
    fake_open_clip.get_tokenizer = lambda model: (lambda texts: texts)

    cfg = {
        'model': 'ViT-B-32', 'pretrained': 'laion2b', 'cache_dir': str(tmp_path),
        'threads': 2, 'prompts': {'red': 'a red curling stone', 'yellow': 'a yellow curling stone'},
        'expected_weights_sha256': '0' * 64,
    }
    cfg_path = tmp_path / 'colour_cfg.json'
    cfg_path.write_text(json.dumps(cfg))

    from prototype.stone_colour_model import StoneColourModel
    with mock.patch.dict(sys.modules, {'torch': fake_torch, 'open_clip': fake_open_clip}):
        with pytest.raises(ValueError, match='weights SHA256 mismatch'):
            StoneColourModel(cfg_path)
        cfg['expected_weights_sha256'] = actual_sha
        cfg_path.write_text(json.dumps(cfg))
        model = StoneColourModel(cfg_path)
        assert model.provenance['weights_sha256'] == actual_sha
        assert model.provenance['expected_weights_sha256_verified'] is True
