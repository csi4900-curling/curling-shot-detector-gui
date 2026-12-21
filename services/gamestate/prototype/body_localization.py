"""Geometry-conditioned stone-body proposals and conditional height-aware localization.

This is a classical vision baseline, not a trained neural network. Inference never reads
benchmark stone labels or diagram positions. Camera intrinsics/stone heights are explicit
assumptions, not measured parameters; output positions remain provisional.
"""
from __future__ import annotations
import numpy as np


def project(H, points):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return np.empty((0, 2))
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    if not np.isfinite(q).all() or np.any(np.abs(q[:, 2]) < 1e-10):
        raise ValueError('Invalid planar projection')
    return q[:, :2] / q[:, 2, None]

VERSION = 'body-geometry-v1'
STONE_RADIUS_M = .139
CAP_PLANE_HEIGHT_M = .136
BODY_CENTRE_HEIGHT_M = .068


def feature_heights(values=None):
    """Resolve physical feature-height assumptions in metres, independent of video."""
    defaults = {'cap_with_body_support': CAP_PLANE_HEIGHT_M,
                'body_box_center': BODY_CENTRE_HEIGHT_M}
    if values is None:
        return defaults
    if not isinstance(values, dict) or set(values) - set(defaults):
        raise ValueError('Unknown projection height setting')
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError('Feature heights must be finite nonnegative metres')
        defaults[key] = float(value)
    return defaults


def local_shape(H, pixel):
    """Expected plane foreshortening from the local metric-to-image Jacobian."""
    world=project(H,[pixel])[0];inv=np.linalg.inv(H)
    pts=project(inv,[world,world+[.01,0],world+[0,.01]])
    J=np.column_stack([(pts[1]-pts[0])/.01,(pts[2]-pts[0])/.01])
    sv=np.linalg.svd(J,compute_uv=False)
    return float(sv[-1]/sv[0]),float(np.linalg.norm(J[:,0])*STONE_RADIUS_M)


def conditional_camera(H,region,aspect=1.,principal_shift=(0.,0.)):
    """Infer a pinhole model conditional on zero skew and specified pixel aspect/centre.

    Two orthonormal-plane constraints estimate squared focal length. Near frontoparallel
    views may be unidentifiable; return None instead of inventing a focal length.
    The measured plane homography is retained exactly; residual orthogonality is reported.
    """
    x0,y0,x1,y1=region;cx=(x0+x1)/2+principal_shift[0]*(x1-x0);cy=(y0+y1)/2+principal_shift[1]*(y1-y0)
    M=np.linalg.inv(H);M/=M[2,2]
    u=M[:,0].copy();v=M[:,1].copy();u[:2]-=[cx*u[2],cy*u[2]];v[:2]-=[cx*v[2],cy*v[2]]
    # fx = aspect * fy.
    a=np.array([u[0]*v[0]/aspect**2+u[1]*v[1],(u[0]**2-v[0]**2)/aspect**2+u[1]**2-v[1]**2])
    b=np.array([u[2]*v[2],u[2]**2-v[2]**2])
    if float(b@b)<1e-12:return None,{'status':'unidentifiable','reason':'Near-affine plane does not identify focal length'}
    f2=float(-a@b/(b@b))
    if not np.isfinite(f2) or f2<=0:return None,{'status':'inconsistent','reason':'No positive focal-length solution under assumed intrinsics'}
    focal=np.sqrt(f2);K=np.array([[aspect*focal,0,cx],[0,focal,cy],[0,0,1.]])
    B=np.linalg.inv(K)@M;scale=2/(np.linalg.norm(B[:,0])+np.linalg.norm(B[:,1]));r1=B[:,0]*scale;r2=B[:,1]*scale
    dot=abs(float(r1@r2));norm_error=abs(float(np.linalg.norm(r1)-np.linalg.norm(r2)))
    # Orient vertical normal (+Z) so the camera lies above the ice plane (camera[2] > 0),
    # supporting both standard Y > 0 and oblique Y < 0 camera placements.
    up = np.cross(r1, r2)
    up_norm = float(np.linalg.norm(up))
    if not np.isfinite(up_norm) or up_norm < 1e-12:
        return None, {'status': 'inconsistent', 'reason': 'Degenerate plane orientation'}
    up = up / up_norm
    t_scaled = B[:, 2] * scale
    camera = -np.linalg.inv(np.column_stack([r1, r2, up])) @ t_scaled
    if np.isfinite(camera).all() and camera[2] < 0:
        up = -up
        camera = -np.linalg.inv(np.column_stack([r1, r2, up])) @ t_scaled
    if not np.isfinite(camera).all() or camera[2] <= 0:
        return None, {'status': 'inconsistent', 'reason': 'Camera is nonfinite or not above the ice plane'}
    vertical = K @ up / scale
    return {'plane': M, 'vertical': vertical}, {'status': 'conditional', 'focal_y_px': float(focal), 'principal_point_px': [cx, cy],
          'assumed_pixel_aspect': aspect, 'camera_centre_m': camera.tolist(), 'orthogonality_residual': dot, 'axis_norm_difference': norm_error,
          'quality_rejection_applied': False, 'physical_accuracy_validated': False,
          'assumptions': 'Zero skew, principal point at panel centre, square pixels by default, no lens distortion. Not an independently calibrated 3D camera.'}


def is_in_front_of_camera(camera, xy, height=0.0, *, min_depth=1e-6):
    """Verify positive depth relative to the tee (0, 0, 0, 1) (cheirality check)."""
    plane = np.asarray(camera['plane'], dtype=np.float64)
    vertical = np.asarray(camera['vertical'], dtype=np.float64)
    tee_depth = float(plane[2, 2])
    if not np.isfinite(tee_depth) or abs(tee_depth) <= min_depth:
        return False
    pt_depth = float(plane[2, 0] * xy[0] + plane[2, 1] * xy[1] + height * vertical[2] + plane[2, 2])
    if not np.isfinite(pt_depth):
        return False
    return (pt_depth * tee_depth > 0.0) and (abs(pt_depth) > min_depth)


def _plane_depth_positive(plane, xy, *, min_depth=1e-6):
    tee_depth = float(plane[2, 2])
    if not np.isfinite(tee_depth) or abs(tee_depth) <= min_depth:
        return False
    pt_depth = float(plane[2, 0] * xy[0] + plane[2, 1] * xy[1] + plane[2, 2])
    if not np.isfinite(pt_depth):
        return False
    return (pt_depth * tee_depth > 0.0) and (abs(pt_depth) > min_depth)


def height_correct(camera, pixel, height):
    M = camera['plane'].copy(); M[:, 2] += height * camera['vertical']
    xy = project(np.linalg.inv(M), [pixel])[0]
    if not is_in_front_of_camera(camera, xy, height):
        raise ValueError('Pixel projects behind the camera (above the horizon)')
    return xy


def transported_reference_camera(reference_H,current_H,region):
    """Transport a fixed-camera prior with the accepted reference-to-current image map.

    This assumes camera changes act as an image homography (e.g. registration/zoom),
    not an unmodelled 3D camera translation. Re-estimating focal length on every noisy
    frame is avoided. Reference intrinsics remain assumptions.
    """
    camera,diagnostic=conditional_camera(reference_H,region)
    if camera is None:return None
    A=np.linalg.inv(current_H)@reference_H
    def transport(c):return {'plane':A@c['plane'],'vertical':A@c['vertical']}
    alternatives=[]
    for aspect,shift in [(a,(0.,0.)) for a in [.9,1.1]]+[(1.,s) for s in [(-.05,0),(.05,0),(0,-.05),(0,.05)]]:
        alt,_=conditional_camera(reference_H,region,aspect=aspect,principal_shift=shift)
        if alt is not None:alternatives.append(transport(alt))
    diagnostic=dict(diagnostic,temporal_model='Reference camera transported through accepted image registration; physical camera translation is not modelled.')
    return {'camera':transport(camera),'diagnostic':diagnostic,'alternatives':alternatives}


def localize(H,pixel,region,kind,camera_prior=None, *, heights_m=None):
    camera,diagnostic=(camera_prior['camera'],camera_prior['diagnostic']) if camera_prior is not None else conditional_camera(H,region)
    try:
        plane_H=np.linalg.inv(H)
        raw=project(H,[pixel])[0]
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
        return None,{'status':'unavailable','reason':'Pixel projects behind or onto the camera horizon','camera':diagnostic}
    if not _plane_depth_positive(plane_H,raw):
        return None,{'status':'unavailable','reason':'Pixel projects behind the camera (above the horizon)','camera':diagnostic}
    ratio,_=local_shape(H,pixel)
    height=feature_heights(heights_m)['cap_with_body_support' if kind=='cap_with_body_support' else 'body_box_center']
    if camera is not None:
        try:
            xy=height_correct(camera,pixel,height)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError):
            return None,{'status':'unavailable','reason':'Pixel projects behind the camera (above the horizon)','camera':diagnostic}
        alternatives=[]
        for h in [height-.02,height+.02]:
            try:
                alternatives.append(height_correct(camera,pixel,h))
            except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                pass
        if camera_prior is not None:
            for c in camera_prior['alternatives']:
                try:
                    alternatives.append(height_correct(c,pixel,height))
                except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                    pass
        else:
            for aspect in [.9,1.1]:
                c,_=conditional_camera(H,region,aspect=aspect)
                if c is not None:
                    try:
                        alternatives.append(height_correct(c,pixel,height))
                    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                        pass
            for shift in [(-.05,0),(.05,0),(0,-.05),(0,.05)]:
                c,_=conditional_camera(H,region,principal_shift=shift)
                if c is not None:
                    try:
                        alternatives.append(height_correct(c,pixel,height))
                    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                        pass
        sensitivity=max((float(np.linalg.norm(p-xy)) for p in alternatives),default=0.0)
        return xy,{'status':'conditional_height_corrected','height_m':height,'uncorrected_position_m':raw.tolist(),
                   'height_intrinsics_sensitivity_m':sensitivity,'sensitivity_note':camera_prior.get('uncertainty_scope','One-at-a-time ±2 cm feature height, ±10% pixel aspect, ±5% panel principal-point shifts. Not a confidence interval or total error bound.') if camera_prior is not None else 'One-at-a-time ±2 cm feature height, ±10% pixel aspect, ±5% panel principal-point shifts. Not a confidence interval or total error bound.', 'camera':diagnostic}
    if ratio>=.75 and kind=='body_outline':
        # With a high viewing angle, retain the body-centre projection while declaring height bias.
        sensitivity=height*np.sqrt(max(0.,1/ratio**2-1))
        return raw,{'status':'near_overhead_body_approximation','height_m':height,'uncorrected_position_m':raw.tolist(),
                    'height_intrinsics_sensitivity_m':float(sensitivity),'sensitivity_note':'Weak-perspective height-bias scale from local foreshortening. Not a confidence interval or full uncertainty.','camera':diagnostic}
    return None,{'status':'unavailable','reason':'Low-angle footprint cannot be supported by the conditional camera model','camera':diagnostic}
