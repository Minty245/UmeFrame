"""Quest 3 four-monochrome-camera model (fitted from EgoBody3M sample metadata).

Headset frame: +x left, +y up, +z forward (right-handed).
Camera frame: OpenCV +x image right, +y image down, +z forward.
Projection: Fisheye62-like = PinholeSymmetric (f, cx, cy) + theta polynomial
(k0..k5 even powers) + tangential (k6=p, k7=q).
P_cam = R_cam_from_head @ P_head + t_cam_from_head.

Fitted parameters are local/private calibration; see quest3_cameras.json.
The polynomial fit is monotonic over the valid hemisphere for side cameras and
front_left; front_right turns over near theta~1.436 rad, so rays beyond the
monotonic limit (and any pixel beyond the lens image circle) are marked invalid
(render as black vignette).
"""
import json
import math
import os
import numpy as np

DEFAULT_LAYOUT = os.environ.get(
    'FHT_QUEST3_LAYOUT',
    os.path.expanduser('~/.local/share/frame-hand-tracking/models/body3pt/quest3_cameras.json'),
)
LAYOUT = None
CAMERAS = {}


def load_layout(path=None):
    global LAYOUT, CAMERAS
    path = path or os.environ.get('FHT_QUEST3_LAYOUT', DEFAULT_LAYOUT)
    with open(path) as fp:
        d = json.load(fp)
    cams = {}
    for name, c in d['cameras'].items():
        cc = dict(c)
        cc['R_cam_from_head'] = np.array(c['R_cam_from_head'], dtype=np.float64)
        cc['t_cam_from_head_cm'] = np.array(c['t_cam_from_head_cm'], dtype=np.float64)
        cc['pos_head_cm'] = np.array(c['pos_head_cm'], dtype=np.float64)
        cc['forward_head'] = np.array(c['forward_head'], dtype=np.float64)
        cc['right_head'] = np.array(c['right_head'], dtype=np.float64)
        cc['down_head'] = np.array(c['down_head'], dtype=np.float64)
        for key in ['source', 'target']:
            intr = dict(cc[key])
            intr['distortion'] = np.array(intr['distortion'], dtype=np.float64)
            cc[key] = intr
        cams[name] = cc
    LAYOUT = d
    CAMERAS = cams
    return d, cams


def _ensure():
    if LAYOUT is None:
        load_layout()


def distort(x, y, k):
    p, q = k[6], k[7]
    r2 = x * x + y * y
    xd = x + p * (2 * x * x + r2) + 2 * q * x * y
    yd = y + q * (2 * y * y + r2) + 2 * p * x * y
    return xd, yd


def undistort(xd, yd, k):
    p, q = k[6], k[7]
    x = xd.copy()
    y = yd.copy()
    for _ in range(16):
        r2 = x * x + y * y
        fx = x + p * (2 * x * x + r2) + 2 * q * x * y - xd
        fy = y + q * (2 * y * y + r2) + 2 * p * x * y - yd
        a = 1 + 6 * p * x + 2 * q * y
        b = 2 * (q * x + p * y)
        d = 1 + 6 * q * y + 2 * p * x
        det = a * d - b * b
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        dx = (d * fx - b * fy) / det
        dy = (a * fy - b * fx) / det
        x -= dx
        y -= dy
    return x, y


def theta_poly(theta, k, nrad=None):
    if nrad is None:
        nrad = max(1, min(6, len(k) - 2))
    t2 = theta * theta
    poly = np.ones_like(theta)
    pw = t2.copy()
    for i in range(nrad):
        poly = poly + k[i] * pw
        pw = pw * t2
    return poly


def theta_deriv(theta, k, nrad=None):
    """d/dtheta [theta * poly(theta)]"""
    if nrad is None:
        nrad = max(1, min(6, len(k) - 2))
    t2 = theta * theta
    poly = np.ones_like(theta)
    dpoly = np.zeros_like(theta)
    pw = t2.copy()
    for i in range(nrad):
        poly = poly + k[i] * pw
        term = np.where(theta > 1e-12, (2 * i + 2) * k[i] * pw / np.maximum(theta, 1e-12), 0.0)
        dpoly = dpoly + term
        pw = pw * t2
    return poly + theta * dpoly


def valid_theta_limit(k, which='target'):
    """Largest theta in (0, pi/2] where radial mapping is monotonic and positive."""
    th = np.linspace(0.0, math.pi / 2, 4001)
    der = theta_deriv(th, k)
    neg = np.where(der <= 0.0)[0]
    if len(neg):
        idx = int(neg[0])
        return max(float(th[max(idx - 1, 1)]), 1e-6)
    return float(th[-1])


def max_radius(cam, which='target'):
    intr = cam[which]
    k = intr['distortion']
    tl = valid_theta_limit(k, which)
    return float(intr['f'] * tl * theta_poly(np.array([tl]), k)[0]), tl


def project_cam(cam, P_cam, which='target'):
    intr = cam[which]
    f, cx, cy, k = intr['f'], intr['cx'], intr['cy'], intr['distortion']
    P = np.asarray(P_cam, dtype=np.float64)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    rxy = np.hypot(X, Y)
    theta = np.arctan(rxy / Z)
    poly = theta_poly(theta, k)
    scale = np.where(rxy > 1e-9, theta * poly / np.maximum(rxy, 1e-9), 1.0)
    x = X * scale
    y = Y * scale
    xd, yd = distort(x, y, k)
    u = f * xd + cx
    v = f * yd + cy
    return u, v, Z


def project_head(cam, P_head, which='target'):
    R = cam['R_cam_from_head']
    t = cam['t_cam_from_head_cm']
    P_cam = np.asarray(P_head, dtype=np.float64) @ R.T + t
    return project_cam(cam, P_cam, which)


def unproject_cam(cam, u, v, which='target', return_valid=False):
    """Inverse projection for front rays (theta <= valid monotonic limit).

    Returns unit rays in OpenCV camera frame. Pixels beyond the lens image
    circle / monotonic limit have zero ray and valid=False (render black).
    """
    intr = cam[which]
    f, cx, cy, k = intr['f'], intr['cx'], intr['cy'], intr['distortion']
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    xd = (u - cx) / f
    yd = (v - cy) / f
    x, y = undistort(xd, yd, k)
    r = np.hypot(x, y)
    tl = valid_theta_limit(k, which)
    rmax = tl * theta_poly(np.array([tl]), k)[0]
    valid = r <= rmax
    theta = np.zeros_like(r)
    rv = r[valid]
    if rv.size:
        # monotonic bisection on [0, tl]
        lo = np.zeros_like(rv)
        hi = np.full_like(rv, tl)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            val = mid * theta_poly(mid, k)
            lo = np.where(val < rv, mid, lo)
            hi = np.where(val < rv, hi, mid)
        theta[valid] = 0.5 * (lo + hi)
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    scale = np.where(r > 1e-9, sin_t / np.maximum(r, 1e-9), 0.0)
    rays = np.stack([x * scale, y * scale, cos_t], axis=-1)
    rays[~valid] = 0.0
    if return_valid:
        return rays, valid
    return rays


def camera_pose_in_head(cam):
    """Return R_head_from_cam (camera axes in headset frame) and camera position in headset frame (m)."""
    R = cam['R_cam_from_head']
    t = cam['t_cam_from_head_cm']
    R_hc = R.T
    C_m = (-R.T @ t) / 100.0
    return R_hc, C_m


def camera_pose_in_blender(cam, head_origin, R_bh):
    """Render pose for a camera attached to a headset with OpenXR R_bh (head-local -> Blender)."""
    G = np.diag([-1.0, 1.0, -1.0])
    R_ego_bh = np.asarray(R_bh, dtype=np.float64) @ G
    R_hc, C_m = camera_pose_in_head(cam)
    R_world = R_ego_bh @ R_hc
    pos_world = np.asarray(head_origin, dtype=np.float64) + R_ego_bh @ C_m
    return R_world, pos_world


if __name__ == '__main__':
    d, cams = load_layout()
    for name, cam in cams.items():
        R_hc, C = camera_pose_in_head(cam)
        mr, tl = max_radius(cam, 'target')
        print(name, 'pos_head_m', np.round(C, 4), 'fwd_head', np.round(cam['forward_head'], 4),
              'target', cam['target_size'], 'f', round(cam['target']['f'], 3),
              'cx', round(cam['target']['cx'], 3), 'cy', round(cam['target']['cy'], 3),
              'valid_theta_deg', round(math.degrees(tl), 2), 'max_r_px', round(mr, 2))
