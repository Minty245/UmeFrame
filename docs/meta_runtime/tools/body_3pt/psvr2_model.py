import json
import math
import os
import numpy as np

W = H = 1016
DEFAULT_CALIB = os.environ.get(
    'FHT_PSVR2_CALIB',
    os.path.expanduser('~/.local/share/frame-hand-tracking/models/body3pt/psvr2_calibration.json'),
)
CALIB_PATH = None
CAM = {}
T01_R = None
T01_t = None
R_RAW0 = None
R_RAW1 = None
MOUNT_PITCH_DEG = -14.5
CAM0_POS_HEAD = np.array([-0.041, -0.032, -0.094], dtype=np.float64)


def load_calibration(path=None):
    """Load PSVR2 camera calibration from a local JSON file.

    The calibration is device-specific and is kept outside the repository
    (default: ~/.local/share/frame-hand-tracking/models/body3pt/psvr2_calibration.json).
    Schema:
      image_size, mount_pitch_deg, cam0_pos_head[3], R_raw0[3][3], R_raw1[3][3],
      T01_R[3][3], T01_t[3], cameras: {"0": {fx,fy,cx,cy,coeffs[20]}, "1": {...}}
    """
    global CALIB_PATH, CAM, T01_R, T01_t, R_RAW0, R_RAW1, MOUNT_PITCH_DEG, CAM0_POS_HEAD, W, H
    path = path or os.environ.get('FHT_PSVR2_CALIB', DEFAULT_CALIB)
    with open(path) as fp:
        c = json.load(fp)
    W = H = int(c.get('image_size', 1016))
    CAM = {
        int(k): dict(
            fx=float(v['fx']), fy=float(v['fy']),
            cx=float(v['cx']), cy=float(v['cy']),
            coeffs=[float(x) for x in v['coeffs']],
        )
        for k, v in c['cameras'].items()
    }
    T01_R = np.array(c['T01_R'], dtype=np.float64)
    T01_t = np.array(c['T01_t'], dtype=np.float64)
    R_RAW0 = np.array(c['R_raw0'], dtype=np.float64)
    R_RAW1 = np.array(c['R_raw1'], dtype=np.float64)
    MOUNT_PITCH_DEG = float(c.get('mount_pitch_deg', -14.5))
    CAM0_POS_HEAD = np.array(c.get('cam0_pos_head', [-0.041, -0.032, -0.094]), dtype=np.float64)
    CALIB_PATH = path
    return dict(W=W, H=H, CAM=CAM, T01_R=T01_R, T01_t=T01_t, R_RAW0=R_RAW0, R_RAW1=R_RAW1,
                MOUNT_PITCH_DEG=MOUNT_PITCH_DEG, CAM0_POS_HEAD=CAM0_POS_HEAD, path=path)


def _ensure_calib():
    if not CAM:
        load_calibration()


def head_from_camera_rot(r_raw):
    _ensure_calib()
    a = math.radians(MOUNT_PITCH_DEG)
    c, s = math.cos(a), math.sin(a)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    G = Rx @ r_raw
    return G @ np.diag([1, -1, -1])


def R_head_from_cam0():
    _ensure_calib()
    return head_from_camera_rot(R_RAW0)


def R_head_from_cam1():
    _ensure_calib()
    # cam0_from_cam1 = inverse(T01)
    R_cam0_from_cam1 = T01_R.T
    return head_from_camera_rot(R_RAW0) @ R_cam0_from_cam1


def p_head_from_cam0(pos_head=None):
    _ensure_calib()
    return CAM0_POS_HEAD.copy() if pos_head is None else np.array(pos_head, dtype=np.float64)


def p_head_from_cam1(pos_head=None):
    _ensure_calib()
    if pos_head is None:
        pos_head = CAM0_POS_HEAD
    R0 = head_from_camera_rot(R_RAW0)
    p0_from_cam1 = -T01_R.T @ T01_t
    return np.array(pos_head, dtype=np.float64) + R0 @ p0_from_cam1


def psvr2_distort(x, y, p):
    c = p
    x2 = x * x
    y2 = y * y
    r2 = x2 + y2
    xy2 = 2 * x * y
    r4 = r2 * r2
    r8 = r4 * r4
    r10 = r8 * r2
    r12 = r8 * r4
    num = ((c[4] * r2 + c[1]) * r2 + c[0]) * r2 + c[16] * r12 + c[15] * r10 + c[14] * r8 + 1.0
    den = ((c[7] * r2 + c[6]) * r2 + c[5]) * r2 + c[19] * r12 + c[18] * r10 + c[17] * r8 + 1.0
    f = num / den if abs(den) > 1e-12 else 1.0
    xd = (c[9] * r2 + c[8]) * r2 + (2 * x2 + r2) * c[3] + xy2 * c[2] + f * x
    yd = (c[11] * r2 + c[10]) * r2 + (2 * y2 + r2) * c[2] + xy2 * c[3] + f * y
    cxr = math.cos(c[12])
    sxr = math.sin(c[12])
    cyr = math.cos(c[13])
    syr = math.sin(c[13])
    X = cyr * xd + syr * sxr * yd + syr * cxr
    Y = cxr * yd - sxr
    Z = -syr * xd + cyr * sxr * yd + cyr * cxr
    if abs(Z) < 1e-12:
        return 1e9, 1e9
    return X / Z, Y / Z


def psvr2_distort_vec(x, y, c):
    x2 = x * x
    y2 = y * y
    r2 = x2 + y2
    xy2 = 2 * x * y
    r4 = r2 * r2
    r8 = r4 * r4
    r10 = r8 * r2
    r12 = r8 * r4
    num = ((c[4] * r2 + c[1]) * r2 + c[0]) * r2 + c[16] * r12 + c[15] * r10 + c[14] * r8 + 1.0
    den = ((c[7] * r2 + c[6]) * r2 + c[5]) * r2 + c[19] * r12 + c[18] * r10 + c[17] * r8 + 1.0
    f = num / den
    xd = (c[9] * r2 + c[8]) * r2 + (2 * x2 + r2) * c[3] + xy2 * c[2] + f * x
    yd = (c[11] * r2 + c[10]) * r2 + (2 * y2 + r2) * c[2] + xy2 * c[3] + f * y
    cxr = math.cos(c[12])
    sxr = math.sin(c[12])
    cyr = math.cos(c[13])
    syr = math.sin(c[13])
    X = cyr * xd + syr * sxr * yd + syr * cxr
    Y = cxr * yd - sxr
    Z = -syr * xd + cyr * sxr * yd + cyr * cxr
    return X / Z, Y / Z


def project(cam_id, p_cam):
    _ensure_calib()
    p = np.asarray(p_cam, dtype=np.float64)
    c = CAM[cam_id]
    x = p[..., 0] / p[..., 2]
    y = p[..., 1] / p[..., 2]
    if p.ndim == 1:
        d = psvr2_distort(x, y, c['coeffs'])
        return np.array([c['fx'] * d[0] + c['cx'], c['fy'] * d[1] + c['cy']])
    flat = p.reshape(-1, 3)
    res = np.empty((flat.shape[0], 2))
    for i in range(flat.shape[0]):
        if flat[i, 2] <= 1e-6:
            res[i] = [np.nan, np.nan]
            continue
        d = psvr2_distort(flat[i, 0] / flat[i, 2], flat[i, 1] / flat[i, 2], c['coeffs'])
        res[i] = [c['fx'] * d[0] + c['cx'], c['fy'] * d[1] + c['cy']]
    return res.reshape(p.shape[:-1] + (2,))


def unproject(cam_id, u, v):
    _ensure_calib()
    c = CAM[cam_id]
    mx = (np.asarray(u, dtype=np.float64) - c['cx']) / c['fx']
    my = (np.asarray(v, dtype=np.float64) - c['cy']) / c['fy']
    shape = mx.shape
    mx = mx.ravel()
    my = my.ravel()
    out = np.empty((mx.size, 3), dtype=np.float64)
    for k in range(mx.size):
        x = float(mx[k])
        y = float(my[k])
        px, py = x, y
        for _ in range(16):
            f0, f1 = psvr2_distort(px, py, c['coeffs'])
            ex = f0 - x
            ey = f1 - y
            if abs(ex) + abs(ey) < 1e-11:
                break
            h = 1e-6
            fx1, fy1 = psvr2_distort(px + h, py, c['coeffs'])
            gx1, gy1 = psvr2_distort(px, py + h, c['coeffs'])
            j00 = (fx1 - f0) / h
            j10 = (fy1 - f1) / h
            j01 = (gx1 - f0) / h
            j11 = (gy1 - f1) / h
            det = j00 * j11 - j01 * j10
            if abs(det) < 1e-14:
                break
            dx = (j11 * ex - j01 * ey) / det
            dy = (-j10 * ex + j00 * ey) / det
            px -= dx
            py -= dy
            if abs(dx) + abs(dy) < 1e-11:
                break
        n = 1.0 / math.sqrt(px * px + py * py + 1.0)
        out[k] = [px * n, py * n, n]
    return out.reshape(shape + (3,))


def cam_pose_in_head(cam_id, cam0_pos=None):
    _ensure_calib()
    R0 = head_from_camera_rot(R_RAW0)
    p0 = CAM0_POS_HEAD if cam0_pos is None else np.array(cam0_pos, dtype=np.float64)
    if cam_id == 0:
        return R0, p0.copy()
    p0_from_cam1 = -T01_R.T @ T01_t
    return R0 @ T01_R.T, p0 + R0 @ p0_from_cam1


def head_from_blender_matrix():
    # columns = head axes in Blender: x=(1,0,0), y=(0,0,1), z=(0,-1,0)
    return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


if __name__ == '__main__':
    load_calibration()
    for i in [0, 1]:
        R, p = cam_pose_in_head(i)
        fwd = R[:, 2]
        xax = R[:, 0]
        yax = R[:, 1]
        print('cam', i, 'pos_head', p, 'fwd_head', fwd, 'x_head', xax, 'y_head', yax)
        print('  fwd angle down deg', math.degrees(math.asin(-fwd[1])), 'yaw', math.degrees(math.atan2(fwd[0], -fwd[2])))
    R0 = head_from_camera_rot(R_RAW0)
    R1raw = head_from_camera_rot(R_RAW1)
    R1cal = R_head_from_cam1()
    print('R1 cal vs r1_raw maxdiff', np.abs(R1cal - R1raw).max())
    for i in [0, 1]:
        for u, v in [(0, 508), (1016, 508), (508, 0), (508, 1016), (0, 0), (1016, 1016)]:
            d = unproject(i, u, v)
            print('cam', i, 'px', u, v, 'ray', d, 'theta deg', math.degrees(math.acos(d[2])))
