import numpy as np

from prototype.calibrated_camera_geometry import CalibratedCameraGeometry


def geometry_without_alignment():
    """A geometry instance with no accepted alignment for any panel."""
    instance = object.__new__(CalibratedCameraGeometry)
    instance._current = {}
    return instance


def test_missing_alignment_is_not_reported_as_outside_the_calibrated_region():
    supported, status = geometry_without_alignment().point_support('left', [0.3, 0.4])
    assert supported is False
    assert status == 'alignment_unavailable'
    assert geometry_without_alignment().point_supported('left', [0.3, 0.4]) is False


def test_point_inside_and_outside_the_calibrated_hull_are_distinguished():
    instance = object.__new__(CalibratedCameraGeometry)
    anchor = {'record': {'projection_scope': 'local_marked_region',
                         'image_hull_normalized': [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]}}
    instance._current = {'left': (anchor, np.eye(3))}
    # Points are given in the 640x360 working frame the caller projects from.
    assert instance.point_support('left', [320., 180.]) == (True, 'supported')
    assert instance.point_support('left', [608., 342.]) == (False, 'outside_calibrated_region')


def test_above_horizon_pixels_rejected_in_point_support_and_body_localization():
    import pytest
    from prototype.rink_template import template_panel
    from prototype.body_localization import height_correct, localize

    # Camera at (0, 15, 5) with focal=1000 has horizon at y_1080 ~ 206.7 -> y_360 ~ 68.9.
    rec = template_panel(
        {'camera_x_m': 0, 'distance_m': 15, 'height_m': 5, 'focal_px': 1000,
         'yaw_deg': 0, 'pitch_deg': 0, 'roll_deg': 0},
        'left',
    )
    H = np.asarray(rec['H_normalized_source_to_local_m'], float)
    P = np.asarray(rec['camera_model']['projection_xyz_up_to_normalized_source'], float)
    prior = {'camera': {'plane': P[:, [0, 1, 3]], 'vertical': P[:, 2]},
             'alternatives': [], 'diagnostic': {'status': 'fitted_physical_camera'}}
    instance = object.__new__(CalibratedCameraGeometry)
    instance._current = {'left': ({'record': rec, 'H': H}, np.eye(3))}

    # Below horizon (near tee at y_360 = 180): supported and valid finite coords.
    assert instance.point_support('left', [160.0, 180.0]) == (True, 'supported')
    xy, diag = localize(H, [160.0, 180.0], (0, 0, 320, 360), 'body_box_center', camera_prior=prior)
    assert xy is not None and diag['status'] == 'conditional_height_corrected'
    assert abs(xy[1]) < 1.0

    # Above horizon (y_360 = 50.0 projects behind camera): rejected everywhere.
    assert instance.point_support('left', [160.0, 50.0]) == (False, 'behind_camera')
    xy_bad, diag_bad = localize(H, [160.0, 50.0], (0, 0, 320, 360), 'body_box_center', camera_prior=prior)
    assert xy_bad is None
    assert diag_bad['status'] == 'unavailable'
    with pytest.raises(ValueError, match='behind the camera'):
        height_correct(prior['camera'], [160.0, 50.0], 0.068)


def test_conditional_camera_supports_both_standard_and_oblique_cameras():
    from prototype.rink_template import template_panel, direct_homography_panel
    from prototype.body_localization import conditional_camera

    # Standard Y > 0 camera
    std = template_panel(
        {'camera_x_m': 0, 'distance_m': 15, 'height_m': 5, 'focal_px': 2000,
         'yaw_deg': 0, 'pitch_deg': 0, 'roll_deg': 0},
        'left',
    )
    cam_std, diag_std = conditional_camera(np.asarray(std['H_normalized_source_to_local_m'], float), (0, 0, 320, 360))
    assert cam_std is not None
    assert diag_std['camera_centre_m'][2] > 0

    # Oblique Y < 0 camera
    oblique = direct_homography_panel({
        'left': [1390.0, 740.0], 'right': [1918.0, 795.0],
        'play': [1715.0, 650.0], 'behind': [1545.0, 910.0], 'hog': [1870.0, 445.0],
    }, 'right')
    cam_obl, diag_obl = conditional_camera(np.asarray(oblique['H_normalized_source_to_local_m'], float), (320, 0, 640, 360))
    assert cam_obl is not None
    assert diag_obl['camera_centre_m'][1] < 0
    assert diag_obl['camera_centre_m'][2] > 0
