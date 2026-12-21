import copy
import numpy as np
import pytest
from prototype.rink_template import template_panel, direct_homography_panel
from prototype.rink_calibration import project, verify_sealed_panel
from prototype.tests.test_calibration_store import confirm
from prototype.tests.test_workbench import app


def controls(panel):
    return {'camera_x_m':0,'distance_m':15 if panel=='left' else 60,'height_m':5 if panel=='left' else 7,
            'focal_px':2000 if panel=='left' else 5000,'yaw_deg':0,'pitch_deg':0,'roll_deg':0}


@pytest.mark.parametrize('panel',['left','right'])
def test_template_has_one_consistent_plane_and_height_camera_without_fake_checks(panel):
    r=template_panel(controls(panel),panel);verify_sealed_panel(r)
    assert r['fit_points']==r['check_points']==r['checks']==[]
    assert r['maximum_check_error_m'] is None
    assert r['check_status']=='operator_visual_alignment_only'
    P=np.array(r['camera_model']['projection_xyz_up_to_normalized_source'])
    H=np.array(r['H_normalized_source_to_local_m'])
    for xyz in [[.3,1.,0.],[-.4,-3.,.068]]:
        q=P@[*xyz,1.];pixel=q[:2]/q[2]
        elevated=P[:,[0,1,3]].copy();elevated[:,2]+=xyz[2]*P[:,2]
        np.testing.assert_allclose(project(np.linalg.inv(elevated),[pixel])[0],xyz[:2],atol=1e-10)
    np.testing.assert_allclose(H@P[:,[0,1,3]],np.eye(3),atol=1e-10)
    changed=copy.deepcopy(r);changed['template_parameters']['height_m']+=1
    with pytest.raises(ValueError,match='evidence changed'):verify_sealed_panel(changed)


def test_template_rejects_invalid_placement_and_controls():
    for key,value in [('height_m',0),('focal_px',float('nan')),('roll_deg',True)]:
        p=controls('left');p[key]=value
        with pytest.raises(ValueError):template_panel(p,'left')
    p=controls('left');p['yaw_deg']=40
    with pytest.raises(ValueError,match='inside'):template_panel(p,'left')


def test_template_actual_store_preview_confirm_snapshot_and_load(app):
    from prototype.rink_calibration import load_bundle
    video,frame,_,_=confirm(app)
    request={'video_id':video['id'],'valid_interval_s':[0,1],
        'panels':{panel:{'frame_id':frame['id'],'template_parameters':controls(panel)} for panel in ['left','right']}}
    preview=app.calibrations.preview(request)
    assert preview['status']=='checks_passed',preview
    saved=app.calibrations.confirm({'preview_id':preview['id'],'confirmed':True,'reviewer':'Synthetic template UI test','operator_kind':'agent'})
    assert all(p['reference_pose_support']['status']=='source_calibration_registered' for p in saved['panels'].values())
    folder=app.data/'template-snapshot';folder.mkdir()
    path=app.calibrations.snapshot([saved],folder,video['source_sha256'],[0,1])
    bundle=load_bundle(path)
    assert all(p['calibration_method']=='operator_template_alignment_v1' and p['checks']==[] for p in bundle['calibrations'][0]['panels'].values())


def test_direct_homography_panel_handles_oblique_camera_and_verifies():
    handles = {
        'left': [1390.0, 740.0],
        'right': [1918.0, 795.0],
        'play': [1715.0, 650.0],
        'behind': [1545.0, 910.0],
        'hog': [1870.0, 445.0],
    }
    rec = direct_homography_panel(handles, 'right')
    assert verify_sealed_panel(rec)
    assert rec['direct_handles'] == handles
    assert rec['camera_model']['camera_centre_m'][1] < 0
    changed = copy.deepcopy(rec)
    changed['direct_handles']['hog'][0] += 10.0
    with pytest.raises(ValueError, match='evidence changed'):
        verify_sealed_panel(changed)


@pytest.mark.parametrize('panel', ['left', 'right'])
def test_direct_homography_panel_standard_broadcast_cameras_are_above_ice_and_z_up(panel):
    from prototype.rink_template import _direct_world
    trec = template_panel(controls(panel), panel)
    P_t = np.array(trec['camera_model']['projection_xyz_up_to_normalized_source'])
    plane = P_t[:, [0, 1, 3]] * np.array([[3.0], [3.0], [1.0]])
    handles = {k: project(plane, [v])[0].tolist() for k, v in _direct_world(panel).items()}
    drec = direct_homography_panel(handles, panel)
    assert drec['status'] == 'checks_passed', drec
    assert drec['direct_fit_max_error_px'] < 1e-2
    assert drec['camera_model']['camera_centre_m'][2] > 0
    np.testing.assert_allclose(drec['camera_model']['camera_centre_m'],
                               trec['camera_model']['camera_centre_m'], atol=1e-2)
    P_d = np.array(drec['camera_model']['projection_xyz_up_to_normalized_source'])
    q0 = P_d @ np.array([0.0, 0.0, 0.0, 1.0])
    qz = P_d @ np.array([0.0, 0.0, 1.0, 1.0])
    assert (qz[1] / qz[2] - q0[1] / q0[2]) < 0.0
    assert verify_sealed_panel(drec)


def test_direct_homography_panel_rejects_bool_and_out_of_range_but_allows_edge_margin():
    handles = {
        'left': [1410.1, 706.5],
        'right': [1922.8, 802.2],
        'play': [1730.3, 632.5],
        'behind': [1530.5, 902.5],
        'hog': [1874.0, 438.3],
    }
    rec = direct_homography_panel(handles, 'right')
    assert rec['status'] == 'checks_passed', rec
    assert rec['camera_model']['camera_centre_m'][2] > 0

    for bad_val in ([True, 500.0], [1500.0, False], [5000.0, 500.0], [-500.0, 500.0], [1500.0, -200.0]):
        bad = copy.deepcopy(handles)
        bad['left'] = bad_val
        with pytest.raises(ValueError):
            direct_homography_panel(bad, 'right')


def test_direct_homography_panel_rejects_high_residual_nonphysical_handles():
    # Severely skewed / inconsistent handles that cannot be explained by a
    # 7-DOF panel-centred square-pixel pinhole camera within 12 px.
    handles = {
        'left': [220.0, 620.0],
        'right': [760.0, 510.0],
        'play': [330.0, 460.0],
        'behind': [650.0, 740.0],
        'hog': [830.0, 120.0],
    }
    rec = direct_homography_panel(handles, 'left')
    assert rec['status'] == 'rejected'
    assert rec['direct_fit_max_error_px'] > 12.0
    assert rec['reasons']
    assert verify_sealed_panel(rec)


def test_direct_defaults_for_both_panels_are_valid_physical_cameras():
    left_default = {'left': [310.0, 560.0], 'right': [650.0, 560.0],
                    'play': [480.0, 495.0], 'behind': [480.0, 635.0], 'hog': [480.0, 360.0]}
    right_default = {'left': [1290.0, 540.0], 'right': [1590.0, 540.0],
                     'play': [1440.0, 576.0], 'behind': [1440.0, 508.0], 'hog': [1440.0, 690.0]}
    for panel, h in (('left', left_default), ('right', right_default)):
        rec = direct_homography_panel(h, panel)
        assert rec['status'] == 'checks_passed', rec
        assert rec['camera_model']['camera_centre_m'][1] > 0
        assert rec['camera_model']['camera_centre_m'][2] > 0
        assert rec['direct_fit_max_error_px'] < 1.0
