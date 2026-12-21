import numpy as np
import pytest
from prototype.calibrated_camera_geometry import panel_features,CalibratedCameraGeometry
from prototype.tests.test_rink_calibration import bundle


def test_foreground_mask_excludes_descriptor_centres_without_replacing_source_pixels():
    rng=np.random.default_rng(23)
    image=rng.integers(120,255,(1080,1920,3),np.uint8);original=image.copy()
    mask=np.zeros((1080,1920),np.uint8);mask[:,100:800]=255
    points,descriptors=panel_features(image,'left',mask)
    assert len(points)>0
    # OpenCV tests its integer mask at the rounded keypoint location; SIFT
    # retains the subpixel location (which can lie <0.5 px across an edge).
    assert all(mask[round(float(y)),round(float(x))]==0 for x,y in points)
    assert np.array_equal(image,original)
    with pytest.raises(ValueError,match='canonical source pixels'):
        panel_features(image,'left',np.zeros((10,10),np.uint8))


def test_one_current_foreground_prediction_is_shared_by_both_cameras(tmp_path,monkeypatch):
    from prototype import camera_foreground
    class FakeForeground:
        def __init__(self,*args,**kwargs):
            self.frames=0;self.seconds=0.;self.provenance={'backend':'synthetic test stub'}
        def mask(self,image):
            self.frames+=1
            return np.zeros(image.shape[:2],np.uint8)
    monkeypatch.setattr(camera_foreground,'CameraForeground',FakeForeground)
    path,_,image=bundle(tmp_path)
    g=CalibratedCameraGeometry(path,alignment='static_feature_similarity',
                               foreground_checkpoint='test-stub',foreground_sha256='stub')
    assert g.foreground.frames==1  # Both source panels use the same source PNG.
    result=g.observe(image,1.)
    assert all(v[0] is not None for v in result.values())
    assert g.foreground.frames==2  # One full-frame mask, not one per panel.
    assert g.provenance()['foreground_mask_frames']==2
    assert all(v[1]['foreground_mask_applied'] is True for v in result.values())


def test_camera_foreground_skips_degenerate_polygons(monkeypatch):
    import sys
    from types import SimpleNamespace
    from prototype.camera_foreground import CameraForeground

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        get_num_threads=lambda: 1, set_num_threads=lambda n: None,
    ))
    fg = object.__new__(CameraForeground)
    fg.threads = 1
    fg.seconds = 0.0
    fg.frames = 0
    polys = [
        np.empty((0, 2), dtype=np.float32),
        np.array([[10.0, 10.0]], dtype=np.float32),
        np.array([[10.0, 10.0], [20.0, 20.0]], dtype=np.float32),
        np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]], dtype=np.float32),
    ]
    fg.model = SimpleNamespace(
        predict=lambda *a, **kw: [SimpleNamespace(masks=SimpleNamespace(xy=polys))]
    )
    mask = fg.mask(np.zeros((64, 64, 3), dtype=np.uint8))
    assert mask.shape == (64, 64)
    assert mask[20, 20] == 255
    assert mask[0, 0] == 0
    assert fg.frames == 1


def test_register_rejects_current_inlier_collapse_and_extreme_scale():
    from prototype.calibrated_camera_geometry import register
    # Construct 30 synthetic correspondences with unique descriptors:
    # reference points span widely, but current-frame points collapse to a tiny 20x20 patch (scale ~ 0.04, det ~ 0.0016).
    rng = np.random.default_rng(99)
    n = 30
    xs = np.linspace(50.0, 850.0, n)
    ys = np.linspace(100.0, 950.0, n)
    ref_pts = np.column_stack([xs, ys]).astype(np.float32)
    cur_pts = (ref_pts * 0.04 + np.array([400.0, 400.0])).astype(np.float32)
    # Distinct well-separated unit-norm SIFT-like descriptors so BFMatcher ratio test passes 100%.
    desc = rng.standard_normal((n, 128)).astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    A, info = register((ref_pts, desc), (cur_pts, desc))
    assert A is None
    assert info['status'] == 'alignment_unverified'

    # Also test extreme magnification (scale = 3.0 -> det = 9.0 > 4.0) with large spans on both sides.
    cur_big = (ref_pts * 3.0).astype(np.float32)
    A2, info2 = register((ref_pts, desc), (cur_big, desc))
    assert A2 is None
    assert info2['reason'] == 'Invalid camera motion'


def test_locked_alignment_skips_yolo_and_reports_foreground_mask_applied(tmp_path, monkeypatch):
    from prototype import camera_foreground
    called = []

    class ForbiddenForeground:
        def __init__(self, *args, **kwargs):
            called.append('init')

    monkeypatch.setattr(camera_foreground, 'CameraForeground', ForbiddenForeground)
    path, _, image = bundle(tmp_path)
    g = CalibratedCameraGeometry(path, alignment='locked',
                                 foreground_checkpoint='unused', foreground_sha256='unused')
    assert called == []
    assert g.foreground is None
    res = g.observe(image, 1.0)
    assert all(v[0] is not None and v[1]['foreground_mask_applied'] is False for v in res.values())


def test_fast_scale_honest_mask_flag_exact_rescaling_and_interval_boundary(tmp_path, monkeypatch):
    from prototype import camera_foreground
    import cv2

    class CountingForeground:
        def __init__(self, *args, **kwargs):
            self.frames = 0; self.seconds = 0.0; self.provenance = {'backend': 'stub'}
        def mask(self, image):
            self.frames += 1
            return np.zeros(image.shape[:2], np.uint8)

    monkeypatch.setattr(camera_foreground, 'CameraForeground', CountingForeground)
    path, _, image = bundle(tmp_path)

    # Check exact rescaling in panel_features for non-integer scale divisor (e.g. 0.333 -> nw=320, nh=360).
    pts, desc = panel_features(image, 'right', scale=0.333)
    assert len(pts) > 0
    assert float(pts[:, 0].min()) >= 960.0 and float(pts[:, 0].max()) <= 1920.0
    assert float(pts[:, 1].min()) >= 0.0 and float(pts[:, 1].max()) <= 1080.0

    # Fast-scale accept does not apply foreground mask on the current frame, so foreground_mask_applied must be False.
    g = CalibratedCameraGeometry(path, alignment='static_feature_similarity',
                                 foreground_checkpoint='stub', foreground_sha256='stub',
                                 fast_scale=0.5)
    res_fast = g.observe(image, 1.0)
    assert all(v[0] is not None and v[1]['foreground_mask_applied'] is False for v in res_fast.values())

    # Interval boundary tolerance (1e-8 s) matches validate_interval:
    # bundle covers [0.0, 10.0], so 10.0 and 10.0 + 5e-9 and -5e-9 must NOT trigger calibration_required.
    for t_edge in (-5e-9, 0.0, 10.0, 10.0 + 5e-9):
        res_edge = g.observe(image, t_edge)
        assert all(v[0] is not None for v in res_edge.values()), (t_edge, res_edge)
    # Well outside tolerance still triggers calibration_required.
    res_out = g.observe(image, 10.01)
    assert all(v[0] is None and v[1]['status'] == 'calibration_required' for v in res_out.values())
    assert cv2.mean(image) is not None
