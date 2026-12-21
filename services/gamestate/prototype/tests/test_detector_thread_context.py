import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest

try:
    import torch
except ImportError:
    torch = None

from prototype.stone_detector import StoneDetector


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def tolist(self):
        return self._data


def _fake_torch_module():
    state = {'threads': 4}
    mod = types.ModuleType('torch')
    mod.__version__ = '0.0-fake'
    mod.get_num_threads = lambda: state['threads']
    mod.set_num_threads = lambda n: state.__setitem__('threads', int(n))
    return mod


def _empty_prediction():
    boxes = SimpleNamespace(xyxy=_FakeTensor([]), conf=_FakeTensor([]), cls=_FakeTensor([]))
    return SimpleNamespace(boxes=boxes, speed={'inference': 1.0})


@unittest.skipIf(torch is None, 'Requires detector/tracking torch environment')
class ThreadContextTest(unittest.TestCase):
    def test_upstream_exception_restores_callers_thread_setting(self):
        original = torch.get_num_threads()
        detector = object.__new__(StoneDetector)
        detector.threads = 1
        detector.imgsz = 1280
        detector.device = 'cpu'

        def fail(*args, **kwargs):
            torch.set_num_threads(8)  # upstream CPU setup
            detector._configure_prediction_threads(None)
            self.assertEqual(torch.get_num_threads(), 1)
            raise RuntimeError('inference failed')

        detector.model = SimpleNamespace(predict=fail)
        try:
            torch.set_num_threads(4)
            with self.assertRaisesRegex(RuntimeError, 'inference failed'):
                detector.detect(None)
            self.assertEqual(torch.get_num_threads(), 4)
        finally:
            torch.set_num_threads(original)


def test_pytorch_backend_rejects_empty_or_none_device():
    for bad_device in (None, '', '   '):
        with pytest.raises(ValueError, match='explicit non-empty device'):
            StoneDetector('unused.pt', backend='pytorch', device=bad_device)


def test_pytorch_detect_rejects_silent_device_fallback():
    fake_torch = _fake_torch_module()
    detector = object.__new__(StoneDetector)
    detector.backend = 'pytorch'
    detector.threads = 2
    detector.imgsz = 640
    detector.device = 'cuda:0'
    detector.requested_head = None
    detector.requested_execution_device = None
    detector._checkpoint_names = None

    def make_model(actual_device):
        predictor = SimpleNamespace(device=actual_device, model=SimpleNamespace(end2end=False))

        def predict(*args, **kwargs):
            detector._configure_prediction_threads(predictor)
            return [_empty_prediction()]

        return SimpleNamespace(predict=predict, predictor=predictor, names={0: 'stone'})

    with mock.patch.dict(sys.modules, {'torch': fake_torch}):
        detector.model = make_model(SimpleNamespace(type='cpu', index=None))
        with pytest.raises(RuntimeError, match='actual execution device'):
            detector.detect(None)

        detector.model = make_model(SimpleNamespace(type='cuda', index=1))
        with pytest.raises(RuntimeError, match='actual execution device'):
            detector.detect(None)

        detector.model = make_model(SimpleNamespace(type='cuda', index=0))
        out = detector.detect(None)
        assert out['detections'] == []
        assert fake_torch.get_num_threads() == 4


def test_openvino_rejects_partial_cpu_fallback_and_class_name_mismatch(tmp_path):
    fake_torch = _fake_torch_module()
    detector = object.__new__(StoneDetector)
    detector.backend = 'openvino_gpu'
    detector.threads = 2
    detector.imgsz = [640, 640]
    detector.device = 'intel:gpu'
    detector.requested_head = None
    detector.requested_execution_device = 'GPU'
    detector._checkpoint_names = {0: 'stone'}

    def make_ov_model(exec_devices, names):
        ov_compiled = SimpleNamespace(get_property=lambda prop: exec_devices)
        predictor = SimpleNamespace(model=SimpleNamespace(backend=SimpleNamespace(ov_compiled_model=ov_compiled)))

        def predict(*args, **kwargs):
            detector._configure_prediction_threads(predictor)
            return [_empty_prediction()]

        return SimpleNamespace(predict=predict, predictor=predictor, names=names)

    with mock.patch.dict(sys.modules, {'torch': fake_torch}):
        detector.model = make_ov_model(['GPU.0', 'CPU'], {0: 'stone'})
        with pytest.raises(RuntimeError, match='execution devices'):
            detector.detect(None)

        detector.model = make_ov_model([], {0: 'stone'})
        with pytest.raises(RuntimeError, match='execution devices'):
            detector.detect(None)

        detector.model = make_ov_model(['GPU.0'], {0: 'wrong_class'})
        with pytest.raises(RuntimeError, match='class names'):
            detector.detect(None)

        detector.model = make_ov_model(['GPU.0'], {0: 'stone'})
        assert detector.detect(None)['detections'] == []

    # Also verify init-time cross-check of OpenVINO export names vs checkpoint names.
    ckpt = tmp_path / 'model.pt'
    ckpt.write_bytes(b'ckpt')
    export_dir = tmp_path / 'ov_export'
    export_dir.mkdir()
    (export_dir / 'model.xml').write_text('<net/>')

    fake_ultralytics = types.ModuleType('ultralytics')
    fake_ultralytics.__version__ = '0.0-fake'

    class FakeYOLO:
        def __init__(self, path, task=None):
            if str(path).endswith('.pt'):
                self.ckpt = {'train_args': {'imgsz': 640}}
                self.names = {0: 'stone'}
                self.model = SimpleNamespace(end2end=False)
                self.overrides = {}
            else:
                self.names = {0: 'mismatch'}
                self.overrides = {}

        def add_callback(self, *args, **kwargs):
            pass

    fake_ultralytics.YOLO = FakeYOLO

    fake_ov = types.ModuleType('openvino')
    fake_ov.__version__ = '0.0-fake'

    class FakeCore:
        available_devices = ['GPU']

        def read_model(self, _):
            return SimpleNamespace(input=lambda: SimpleNamespace(shape=[1, 3, 640, 640]))

        def get_property(self, dev, prop):
            return 'Fake Intel GPU'

    fake_ov.Core = FakeCore

    with mock.patch.dict(sys.modules, {'torch': fake_torch, 'ultralytics': fake_ultralytics, 'openvino': fake_ov}):
        with pytest.raises(ValueError, match='class names'):
            StoneDetector(ckpt, backend='openvino_gpu', export=export_dir)


if __name__ == '__main__':
    unittest.main()
