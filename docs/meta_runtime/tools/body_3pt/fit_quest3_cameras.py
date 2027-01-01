"""Fit Quest 3 four-camera layout from EgoBody3M sample metadata (numeric only).

Uses Fisheye62-like projection with 4 radial terms (k0..k3) + tangential (p,q).
Saves corrected layout JSON (private local calibration; do not commit).
"""
import glob, json, os, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

OUT = os.environ.get('FHT_QUEST3_LAYOUT', os.path.expanduser('~/.local/share/frame-hand-tracking/models/body3pt/quest3_cameras.json'))
EGO = os.environ.get('FHT_EGOBODY3M_FRAMES', '')
NRAD = 4

CAM_META = {
    'side_left':  dict(ego_cam=0, stream_idx=2, canonical_idx=0, encoder_tensor='small', encoder_slot=0, source_size=[636,480], target_size=[640,480]),
    'front_left': dict(ego_cam=1, stream_idx=0, canonical_idx=1, encoder_tensor='big', encoder_slot=0, source_size=[1280,1024], target_size=[640,512]),
    'front_right':dict(ego_cam=2, stream_idx=1, canonical_idx=2, encoder_tensor='big', encoder_slot=1, source_size=[1280,1024], target_size=[640,512]),
    'side_right': dict(ego_cam=3, stream_idx=3, canonical_idx=3, encoder_tensor='small', encoder_slot=1, source_size=[636,480], target_size=[640,480]),
}

def theta_poly(th, k, nrad=NRAD):
    t2 = th * th
    poly = np.ones_like(th)
    pw = t2.copy()
    for i in range(nrad):
        poly = poly + k[i] * pw
        pw = pw * t2
    return poly

def proj(Pc, f, cx, cy, k, nrad=NRAD):
    X, Y, Z = Pc[:, 0], Pc[:, 1], Pc[:, 2]
    rxy = np.hypot(X, Y)
    theta = np.arctan(rxy / Z)
    poly = theta_poly(theta, k, nrad)
    scale = np.where(rxy > 1e-9, theta * poly / np.maximum(rxy, 1e-9), 1.0)
    x = X * scale
    y = Y * scale
    p, q = k[-2], k[-1]
    r2 = x * x + y * y
    xd = x + p * (2 * x * x + r2) + 2 * q * x * y
    yd = y + q * (2 * y * y + r2) + 2 * p * x * y
    return f * xd + cx, f * yd + cy

def main():
    if not EGO:
        raise SystemExit('set FHT_EGOBODY3M_FRAMES to the EgoBody3M frame*.json glob/path')
    fs = sorted(glob.glob(EGO))
    ds = [json.load(open(f)) for f in fs]
    P = []
    UV = []
    for d in ds:
        M = np.array(d['world_from_headset_xf_cm'])
        R = M[:3, :3]
        t = M[:3, 3]
        J = np.array(d['joint_positions_world_cm'])
        P.append((R.T @ (J - t).T).T)
        UV.append(np.array([d[f'projected_joint_positions_cam{c}_px'] for c in range(4)]))
    P = np.concatenate(P)
    UV = np.stack(UV).transpose(0, 2, 1, 3).reshape(-1, 4, 3)
    old = json.load(open(OUT))
    out = {
        'source': 'Fitted from EgoBody3M sample 603778748449547 metadata (Quest 3 dev headset, 4 mono cameras) using projected_joint_positions_cam0..3 and world_from_headset_xf_cm; not device factory calibration',
        'headset_frame': '+x left, +y up, +z forward (right-handed)',
        'camera_frame': 'OpenCV +x image right, +y image down, +z forward',
        'projection': 'Fisheye62-like: P_cam=R_cam_from_head@P_head+t_cam_from_head; theta=atan(rxy/Z); r=f*theta*(1+k0*theta^2+...+k3*theta^8); tangential p=k6,q=k7',
        'encoder_order': 'canonical_idx_to_stream_idx=[2,0,1,3]; big batch=[canonical1,canonical2]=[front_left,front_right]; small batch=[canonical0,canonical3]=[side_left,side_right]',
        'fit_notes': 'nrad=4 radial terms + tangential p,q fitted jointly with extrinsics on all |Z|>2 cm points; residuals dominated by near/behind-camera points; positive-depth points fit ~0.01 px',
        'cameras': {},
    }
    for name, meta in CAM_META.items():
        ci = meta['ego_cam']
        oc = old['cameras'][name]
        obs = UV[:, ci]
        mask = np.abs(obs[:, 2]) > 2.0
        Ph = P[mask]
        uv = obs[mask, :2]
        zobs = obs[mask, 2]
        R0 = np.array(oc['R_cam_from_head'], dtype=np.float64)
        t0 = np.array(oc['t_cam_from_head_cm'], dtype=np.float64)
        # start from current JSON intrinsics but zero radial terms to avoid old aliased-fit k bias
        f0 = float(oc['source']['f'])
        cx0 = float(oc['source']['cx'])
        cy0 = float(oc['source']['cy'])
        rv0 = Rotation.from_matrix(R0).as_rotvec()
        k0 = np.zeros(NRAD + 2)
        k0[-2:] = np.array(oc['source']['distortion'][-2:])
        x0 = np.concatenate([rv0, t0, [np.log(f0), cx0, cy0], k0])
        def unpack(x):
            R = Rotation.from_rotvec(x[:3]).as_matrix()
            t = x[3:6]
            f = np.exp(x[6])
            cx, cy = x[7], x[8]
            k = x[9:]
            return R, t, f, cx, cy, k
        def res(x):
            R, t, f, cx, cy, k = unpack(x)
            Pc = (R @ Ph.T).T + t
            up, vp = proj(Pc, f, cx, cy, k)
            return np.concatenate([up - uv[:, 0], vp - uv[:, 1], 2.0 * (Pc[:, 2] - zobs)])
        sol = least_squares(res, x0, method='trf', max_nfev=2000, xtol=1e-13, ftol=1e-13, gtol=1e-13)
        R, t, f, cx, cy, k = unpack(sol.x)
        Pc = (R @ Ph.T).T + t
        up, vp = proj(Pc, f, cx, cy, k)
        e = np.hypot(up - uv[:, 0], vp - uv[:, 1])
        ez = np.abs(Pc[:, 2] - zobs)
        # target intrinsics
        W, H = meta['source_size']
        TW, TH = meta['target_size']
        sx = TW / W
        sy = TH / H
        if name.startswith('side'):
            # source 636x480 -> target 640x480: assume 2px left crop padding (cx + 2)
            tf, tcx, tcy = f * sx, cx * sx + 2.0, cy * sy
        else:
            tf, tcx, tcy = f * sx, cx * sx, cy * sy
        k_full = np.concatenate([k[:NRAD], np.zeros(6 - NRAD), k[-2:]])
        pos = -R.T @ t
        fwd = R.T @ np.array([0.0, 0.0, 1.0])
        right = R.T @ np.array([1.0, 0.0, 0.0])
        down = R.T @ np.array([0.0, 1.0, 0.0])
        cam = dict(meta)
        cam.update(dict(
            R_cam_from_head=R.tolist(),
            t_cam_from_head_cm=t.tolist(),
            source=dict(f=float(f), cx=float(cx), cy=float(cy), distortion=k_full.tolist()),
            target=dict(f=float(tf), cx=float(tcx), cy=float(tcy), distortion=k_full.tolist()),
            pos_head_cm=pos.tolist(),
            forward_head=fwd.tolist(),
            right_head=right.tolist(),
            down_head=down.tolist(),
            fit=dict(pix_rms_px=float(np.sqrt(np.mean(e ** 2))), pix_median_px=float(np.median(e)),
                     pix_max_px=float(e.max()), z_max_cm=float(ez.max()), n_points=int(mask.sum())),
        ))
        out['cameras'][name] = cam
        print(name, 'rms', round(float(np.sqrt(np.mean(e ** 2))), 4), 'max', round(float(e.max()), 4),
              'f', round(float(f), 3), 'cx', round(float(cx), 3), 'cy', round(float(cy), 3),
              'pos', np.round(pos, 3), 'k', np.round(k, 5).tolist())
    with open(OUT, 'w') as fp:
        json.dump(out, fp, indent=1)
    print('wrote', OUT)

if __name__ == '__main__':
    main()
