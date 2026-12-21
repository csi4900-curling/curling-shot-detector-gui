"""One regulation-house template, positioned by an operator as a physical camera.

No generated marking is counted as an independent source measurement. This is
visual alignment, with structural camera checks and image-registration checks,
not a landmark residual or measured physical accuracy test.
"""
import math
import cv2
import numpy as np
from scipy.optimize import least_squares,minimize
from prototype.rink_calibration import POLICY, _overlay, evidence_digest, project

LIMITS={'camera_x_m':(-30.,30.),'distance_m':(2.,150.),'height_m':(.5,30.),
        'focal_px':(200.,50000.),'yaw_deg':(-45.,45.),'pitch_deg':(-45.,45.),'roll_deg':(-180.,180.)}


def _controls(parameters,panel):
    if panel not in ('left','right'):raise ValueError('Unknown camera panel')
    if set(parameters)!=set(LIMITS):raise ValueError('Supply the seven template camera controls')
    p={}
    for key,(lo,hi) in LIMITS.items():
        value=parameters[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo<=value<=hi:
            raise ValueError('Invalid template camera control: '+key)
        p[key]=float(value)
    return p


def _matrix(p,panel):
    C=np.array([p['camera_x_m'],p['distance_m'],p['height_m']])
    forward=-C/np.linalg.norm(C);right=np.array([C[1],-C[0],0.]);right/=np.linalg.norm(right)
    down=np.cross(right,forward);R=np.vstack([right,down,forward])
    # Proper camera-axis rotations preserve the fixed rink/vertical relationship.
    for axis,key in [(np.array([0.,1.,0.]),'yaw_deg'),(np.array([1.,0.,0.]),'pitch_deg'),(np.array([0.,0.,1.]),'roll_deg')]:
        R=cv2.Rodrigues(axis*math.radians(p[key]))[0]@R
    cx=480. if panel=='left' else 1440.
    K=np.array([[p['focal_px'],0,cx],[0,p['focal_px'],540.],[0,0,1.]])
    return K@np.column_stack([R,-R@C]),K,R,C


def template_panel(parameters,panel):
    p=_controls(parameters,panel)
    P,K,R,C=_matrix(p,panel);cx=K[0,2];plane=P[:,[0,1,3]]
    if abs(np.linalg.det(plane))<1e-8:raise ValueError('Template camera is degenerate')
    H=np.linalg.inv(plane)
    tee=project(plane,[[0.,0.]])[0]
    if not cx-480<=tee[0]<=cx+480 or not 0<=tee[1]<=1080:
        raise ValueError('Place the house centre inside this camera image')
    sign=-1 if panel=='left' else 1
    extent=np.array([[-1.829,-1.829],[1.829,-1.829],[-1.829,1.829],[1.829,1.829],[0.,sign*6.401]])
    if np.min(np.c_[extent,np.ones(len(extent))]@plane[2])<=0:
        raise ValueError('The visible house and hog line must be in front of the camera')
    result={'panel':panel,'status':'checks_passed','reasons':[],
        'calibration_origin':'Operator-positioned regulation rink template; visual alignment only',
        'calibration_method':'operator_template_alignment_v1','template_parameters':p,
        'template_dimensions_m':{'ring_radii':[1.829,1.219,.610],'tee_to_hog':6.401},
        'H_normalized_source_to_local_m':(H@np.diag([3.,3.,1.])).tolist(),
        'fit_points':[],'check_points':[],'parallel_lines':[],
        'projection_scope':'operator_template_alignment','image_hull_normalized':[],
        'checks':[],'maximum_check_error_m':None,'maximum_check_reprojection_px_at_1080p':None,
        'check_status':'operator_visual_alignment_only','absolute_accuracy_verified':False,
        'policy':{'version':POLICY['version'],'method':'operator_template_alignment_v1',
            'gate_status':'Finite physical camera and source-image registration support. Operator visual alignment only; no independent landmark residual or metric accuracy bound.',
            'extrapolation':'The physical template defines projection outside the house. Its accuracy there depends on the operator alignment; no independent extrapolation error bound is measured.'},
        'overlay_lines_normalized':_overlay(H,panel),
        'camera_model':{'type':'operator_positioned_pinhole_template_v1',
            'projection_xyz_up_to_normalized_source':(np.diag([1/3.,1/3.,1.])@P).tolist(),
            'focal_native_px':p['focal_px'],'principal_point_native_px':[cx,540.],
            'camera_centre_m':C.tolist(),'orthogonality_residual':float(abs(R[0]@R[1])),
            'assumptions':'Panel-centred principal point, square pixels, zero skew, no lens distortion. Camera pose and focal length chosen by the operator.',
            'fit_uses':'Operator placement of the connected rink template. No numerical landmark fit, generated check points, stone trajectory or camera-disagreement fitting.',
            'independent_physical_accuracy_verified':False}}
    result['evidence_sha256']=evidence_digest(result)
    return result


def edit_hog_handle(parameters,panel,target_native_px,maximum_house_drift_px,house_parameters=None):
    """Move the hog handle while protecting the visible, unparameterized rings.

    Points may slide along a ring. Protection uses symmetric distances to the
    original ellipse contours, not same-angle point correspondences. The input
    contours are operator template placements, never independent source labels.
    """
    p=_controls(parameters,panel);template_panel(p,panel)
    house=_controls(house_parameters if house_parameters is not None else parameters,panel)
    template_panel(house,panel)
    target=np.asarray(target_native_px,float)
    if target.shape!=(2,) or not np.isfinite(target).all():raise ValueError('Finite hog-handle target required')
    limit=float(maximum_house_drift_px)
    if not math.isfinite(limit) or not .1<=limit<=12:raise ValueError('Invalid house protection in image pixels')
    sign=-1 if panel=='left' else 1
    angles=np.linspace(0,2*math.pi,181,endpoint=False)
    radii=np.repeat([1.829,1.219,.610],len(angles))
    rings=np.vstack([r*np.c_[np.cos(angles),np.sin(angles)] for r in [1.829,1.219,.610]])
    world=np.vstack([rings,[[0.,0.],[0.,sign*6.401]]]);n=len(rings)
    keys=list(LIMITS);values=np.array([p[k] for k in keys]);scale=np.maximum(abs(values),1.)
    def matrix(x):return _matrix(dict(zip(keys,x*scale)),panel)[0][:,[0,1,3]]
    def predict(x):return project(matrix(x),world)
    initial=values/scale;reference_x=np.array([house[k] for k in keys])/scale
    reference=predict(reference_x);reference_H=np.linalg.inv(matrix(reference_x))
    def normal_errors(pixels,H):
        q=project(H,pixels);w=np.c_[pixels,np.ones(len(pixels))]@H[2]
        derivative=(H[:2,:2][None,:,:]-q[:,:,None]*H[2,:2][None,None,:])/w[:,None,None]
        radius=np.linalg.norm(q,axis=1)
        gradient=np.einsum('ni,nij->nj',q/np.maximum(radius[:,None],1e-12),derivative)
        return (radius-radii)/np.maximum(np.linalg.norm(gradient,axis=1),1e-12)
    def objective(x):
        try:
            b=predict(x)
            return float(np.sum((b[-1]-target)**2)+.0001*np.mean(normal_errors(b[:n],reference_H)**2))
        except (ValueError,np.linalg.LinAlgError):
            return 1e12
    def constraints(x):
        try:
            b=predict(x);H=np.linalg.inv(matrix(x))
            return np.r_[limit**2-normal_errors(b[:n],reference_H)**2,
                         limit**2-normal_errors(reference[:n],H)**2,
                         .05**2-np.sum((b[-2]-reference[-2])**2)]
        except (ValueError,np.linalg.LinAlgError):
            return np.full(2*n+1,-1e6)
    # Exact closest-ellipse verification uses maintained OpenCV, independently
    # of the smooth normal-distance approximation used by the optimiser.
    dense_angles=np.linspace(0,2*math.pi,721,endpoint=False)
    dense_world=np.vstack([r*np.c_[np.cos(dense_angles),np.sin(dense_angles)] for r in [1.829,1.219,.610]])
    def contours(x):return np.array_split(project(matrix(x),dense_world),3)
    originals=contours(reference_x)
    original_ellipses=[cv2.fitEllipse(a.astype('float32')) for a in originals]
    def metrics(x):
        current=contours(x);maximum=0.
        for original,ellipse,points in zip(originals,original_ellipses,current):
            fitted=cv2.fitEllipse(points.astype('float32'))
            closest=cv2.getClosestEllipsePoints(ellipse,points.astype('float32')).reshape(-1,2)
            reverse=cv2.getClosestEllipsePoints(fitted,original.astype('float32')).reshape(-1,2)
            maximum=max(maximum,float(np.max(np.linalg.norm(points-closest,axis=1))),
                        float(np.max(np.linalg.norm(original-reverse,axis=1))))
        b=predict(x)
        return maximum,float(np.linalg.norm(b[-2]-reference[-2])),float(np.linalg.norm(b[-1]-target))
    initial_metrics=metrics(initial)
    if initial_metrics[0]>limit+.002 or initial_metrics[1]>.052:
        raise ValueError('The house changed since this lock; place the house again before adjusting the hog line')
    best=initial.copy();best_metrics=initial_metrics
    def retain_feasible(x):
        nonlocal best,best_metrics
        try:
            candidate=dict(zip(keys,map(float,x*scale)));template_panel(candidate,panel)
            measured=metrics(x)
            if measured[0]<=limit+.002 and measured[1]<=.052 and measured[2]<best_metrics[2]-1e-7:
                best=x.copy();best_metrics=measured
        except (ValueError,cv2.error,np.linalg.LinAlgError,FloatingPointError):pass
    limits=np.array([LIMITS[k] for k in keys])/scale[:,None]
    def warm_residual(x):
        try:
            b=predict(x)
            return np.r_[normal_errors(b[:n],reference_H),(b[-2]-reference[-2])*50,(b[-1]-target)*30]
        except (ValueError,np.linalg.LinAlgError):
            return np.full(n+4,1e6)
    warm=least_squares(warm_residual,initial,bounds=limits.T,x_scale='jac',max_nfev=150)
    for fraction in [1.,.5,.25,.125,.0625]:retain_feasible(initial+fraction*(warm.x-initial))
    result=minimize(objective,warm.x,method='SLSQP',bounds=limits,
        constraints=[{'type':'ineq','fun':constraints}],callback=retain_feasible,
        options={'maxiter':150,'ftol':1e-7})
    retain_feasible(result.x)
    # A final infeasible trial must not discard earlier feasible progress.
    for fraction in [.5,.25,.125,.0625,.03125]:retain_feasible(initial+fraction*(result.x-initial))
    converged=bool(result.success)
    if best_metrics[2]>1.:
        pre_fallback=best_metrics[2]
        fallback=minimize(objective,initial,method='SLSQP',bounds=limits,
            constraints=[{'type':'ineq','fun':constraints}],callback=retain_feasible,
            options={'maxiter':150,'ftol':1e-7})
        retain_feasible(fallback.x)
        for fraction in [.5,.25,.125,.0625,.03125]:retain_feasible(initial+fraction*(fallback.x-initial))
        if best_metrics[2]<pre_fallback-1e-7 or not converged:
            converged=bool(fallback.success)
    movement=float(np.linalg.norm(predict(best)[-1]-predict(initial)[-1]))
    return {'parameters':dict(zip(keys,map(float,best*scale))),
            'pointer_error_px':best_metrics[2],'maximum_house_contour_error_px':best_metrics[0],
            'centre_drift_px':best_metrics[1],'house_contour_limit_px':limit,
            'house_protection_kind':'symmetric_distance_to_visible_ring_contours',
            'actual_hog_movement_px':movement,'target_reached':best_metrics[2]<=1.,
            'accepted':movement>1e-7,'optimizer_converged':converged,
            'scope':'Operator template editing constraints in image pixels; not independent physical accuracy.'}


DIRECT_HANDLE_KEYS = ('left', 'right', 'play', 'behind', 'hog')
DIRECT_FIT_MAX_ERROR_PX = 12.0


def _direct_world(panel):
    sign = -1.0 if panel == 'left' else 1.0
    return {
        'left': (-1.829, 0.0),
        'right': (1.829, 0.0),
        'play': (0.0, sign * 1.829),
        'behind': (0.0, -sign * 1.829),
        'hog': (0.0, sign * 6.401),
    }


def direct_homography_panel(handles, panel):
    """Fit a physical pinhole camera directly from 4 outer-ring handles + hog-line centre.

    Handles are ``{'left', 'right', 'play', 'behind', 'hog'}`` in canonical 1920x1080 image
    pixels. Unlike the bounded end-on template controls, this places no restriction on
    camera side of house, distance, height, or rotation angle.
    """
    if panel not in ('left', 'right'):
        raise ValueError('Unknown camera panel')
    if not isinstance(handles, dict) or set(handles) != set(DIRECT_HANDLE_KEYS):
        raise ValueError('Supply the five direct handles: left, right, play, behind, hog')
    cleaned = {}
    x_lo, x_hi = (-64.0, 1024.0) if panel == 'left' else (896.0, 1984.0)
    for key in DIRECT_HANDLE_KEYS:
        pt = handles[key]
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError('Invalid direct handle coordinate: ' + key)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pt):
            raise ValueError('Invalid direct handle coordinate: ' + key)
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError('Non-finite direct handle coordinate: ' + key)
        if not (x_lo <= x <= x_hi and -64.0 <= y <= 1144.0):
            raise ValueError('Direct handle coordinate out of panel bounds: ' + key)
        cleaned[key] = [x, y]

    world_map = _direct_world(panel)
    world_xy = np.array([world_map[k] for k in DIRECT_HANDLE_KEYS], float)
    px_xy = np.array([cleaned[k] for k in DIRECT_HANDLE_KEYS], float)

    G, _ = cv2.findHomography(world_xy, px_xy, 0)
    if G is None or not np.isfinite(G).all() or abs(np.linalg.det(G)) < 1e-12:
        raise ValueError('Direct handles are degenerate; separate the four ring edges and hog point')

    cx = 480.0 if panel == 'left' else 1440.0
    cy = 540.0

    def camera_from_vec(v):
        focal = math.exp(v[6])
        K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]])
        R = cv2.Rodrigues(v[:3])[0]
        t = v[3:6]
        # Orient the +Z column so the camera lies above the ice (C[2] > 0),
        # supporting both left-handed standard (Y > 0) and right-handed oblique (Y < 0) frames.
        if float(-(R[:, 2] @ t)) < 0.0:
            R = np.column_stack([R[:, 0], R[:, 1], -R[:, 2]])
        P = K @ np.column_stack([R, t])
        plane = P[:, [0, 1, 3]]
        return P, K, R, t, plane

    def residual(v):
        try:
            _, _, _, _, plane = camera_from_vec(v)
            q = np.c_[world_xy, np.ones(len(world_xy))] @ plane.T
            if np.min(q[:, 2]) <= 1e-4:
                return np.full(len(world_xy) * 2, 1e4)
            pred = q[:, :2] / q[:, 2:3]
            return (pred - px_xy).ravel()
        except (ValueError, np.linalg.LinAlgError):
            return np.full(len(world_xy) * 2, 1e4)

    solutions = []
    lo = np.array([-np.inf] * 6 + [math.log(100.0)])
    hi = np.array([np.inf] * 6 + [math.log(200000.0)])
    for sgn in (1.0, -1.0):
        Gs = G * sgn
        for focal in (800.0, 2000.0, 5000.0):
            K = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]])
            B = np.linalg.inv(K) @ Gs
            denom = np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1])
            if denom < 1e-12:
                continue
            scale = 2.0 / denom
            r1, r2, t = B[:, 0] * scale, B[:, 1] * scale, B[:, 2] * scale
            if t[2] <= 0.0:
                continue
            R = np.column_stack([r1, r2, np.cross(r1, r2)])
            U, _, Vt = np.linalg.svd(R)
            R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
            v0 = np.r_[cv2.Rodrigues(R)[0].ravel(), t, math.log(focal)]
            opt = least_squares(residual, v0, x_scale='jac', bounds=(lo, hi), max_nfev=800)
            if opt.success and np.isfinite(opt.fun).all():
                solutions.append(opt)

    if not solutions:
        raise ValueError('Could not fit a physical camera to these five handles')
    best = min(solutions, key=lambda s: float(s.fun @ s.fun))
    P, K, R, t, plane = camera_from_vec(best.x)
    if abs(np.linalg.det(plane)) < 1e-8:
        raise ValueError('Fitted camera plane is degenerate')
    H = np.linalg.inv(plane)
    C = (-R.T @ t)
    tee = project(plane, [[0.0, 0.0]])[0]
    if not cx - 480 <= tee[0] <= cx + 480 or not 0 <= tee[1] <= 1080:
        raise ValueError('Place the house centre inside this camera image')
    sign = -1 if panel == 'left' else 1
    extent = np.array([[-1.829, -1.829], [1.829, -1.829], [-1.829, 1.829], [1.829, 1.829], [0., sign * 6.401]])
    if np.min(np.c_[extent, np.ones(len(extent))] @ plane[2]) <= 0:
        raise ValueError('The visible house and hog line must be in front of the camera')

    predicted_handles = project(plane, world_xy)
    handle_errors_px = np.linalg.norm(predicted_handles - px_xy, axis=1)
    max_error_px = float(np.max(handle_errors_px))

    reasons = []
    if max_error_px > DIRECT_FIT_MAX_ERROR_PX:
        reasons.append(f'Direct handles fail the physical pinhole fit ({max_error_px:.2f} px > {DIRECT_FIT_MAX_ERROR_PX:.1f} px)')
    if not np.isfinite(C).all() or float(C[2]) <= 0.0:
        reasons.append('Fitted camera is not above the ice plane')
    # Check that +Z projects visually upward (dy/dz < 0 in image coordinates) at the tee.
    dy_dz_num = float(P[1, 2] * P[2, 3] - P[2, 2] * P[1, 3])
    if dy_dz_num >= 0.0:
        reasons.append('Fitted camera vertical axis does not project upward in the image')

    result = {
        'panel': panel,
        'status': 'rejected' if reasons else 'checks_passed',
        'reasons': reasons,
        'calibration_origin': 'Operator-positioned 4-point ring + hog direct homography; visual alignment only',
        'calibration_method': 'operator_template_alignment_v1',
        'direct_handles': cleaned,
        'direct_fit_max_error_px': max_error_px,
        'template_dimensions_m': {'ring_radii': [1.829, 1.219, .610], 'tee_to_hog': 6.401},
        'H_normalized_source_to_local_m': (H @ np.diag([3., 3., 1.])).tolist(),
        'fit_points': [],
        'check_points': [],
        'parallel_lines': [],
        'projection_scope': 'operator_template_alignment',
        'image_hull_normalized': [],
        'checks': [],
        'maximum_check_error_m': None,
        'maximum_check_reprojection_px_at_1080p': None,
        'check_status': 'operator_visual_alignment_only',
        'absolute_accuracy_verified': False,
        'policy': {
            'version': POLICY['version'],
            'method': 'operator_template_alignment_v1',
            'gate_status': 'Finite physical camera fitted from operator 4-point ring + hog handles. Visual alignment only; no independent landmark residual or metric accuracy bound.',
            'extrapolation': 'The physical camera defines projection outside the house. Its accuracy there depends on the operator alignment; no independent extrapolation error bound is measured.',
        },
        'overlay_lines_normalized': _overlay(H, panel),
        'camera_model': {
            'type': 'operator_positioned_pinhole_template_v1',
            'projection_xyz_up_to_normalized_source': (np.diag([1 / 3., 1 / 3., 1.]) @ P).tolist(),
            'focal_native_px': float(K[0, 0]),
            'principal_point_native_px': [cx, cy],
            'camera_centre_m': C.tolist(),
            'orthogonality_residual': float(abs(R[0] @ R[1])),
            'assumptions': 'Panel-centred principal point, square pixels, zero skew, no lens distortion. Unconstrained camera pose fitted from operator 4-point ring + hog handles.',
            'fit_uses': 'Operator placement of the four outer-ring handles and hog-line centre. No independent check points or trajectory fitting.',
            'independent_physical_accuracy_verified': False,
        },
    }
    result['evidence_sha256'] = evidence_digest(result)
    return result
