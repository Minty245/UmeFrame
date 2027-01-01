"""Crop/reproject PSVR2 luma views into the Quest 3 four-camera layout.

  python psvr2_to_quest3.py PSVR2_DIR OUT_DIR [META_FROM_DIR]

Uses the fitted Quest 3 camera orientations/FOVs and PSVR2 calibration to
rotate/crop the wide PSVR2 images into approximate Quest 3 side/front views
(side_left/right from PSVR2 cam0/1, front_left/right from cam0/1). Camera
translation is ignored (pure rotation crop), so this is an approximation of
what a Quest 3 camera would see.
"""
import json
import os
import sys
import time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psvr2_model as P
import quest3_model as Q

G = np.diag([-1.0, 1.0, -1.0])
CAM_SRC = {'side_left': 0, 'front_left': 0, 'front_right': 1, 'side_right': 1}
CAM_ORDER = ['side_left', 'front_left', 'front_right', 'side_right']


def sample_bilinear(img, u, v, fill=0.0):
    H, W = img.shape
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    fx = (u - x0).astype(np.float32)
    fy = (v - y0).astype(np.float32)
    valid = (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    x0c = np.clip(x0, 0, W - 1)
    x1c = np.clip(x0 + 1, 0, W - 1)
    y0c = np.clip(y0, 0, H - 1)
    y1c = np.clip(y0 + 1, 0, H - 1)
    v00 = img[y0c, x0c].astype(np.float32)
    v10 = img[y0c, x1c].astype(np.float32)
    v01 = img[y1c, x0c].astype(np.float32)
    v11 = img[y1c, x1c].astype(np.float32)
    out = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy
    out[~valid] = fill
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), valid


def make_crop_map(src_cam, cam_q):
    """Precompute the target-pixel -> source-pixel remap for one Quest 3 view."""
    W, H = cam_q['target_size']
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays, valid_q = Q.unproject_cam(cam_q, u, v, 'target', return_valid=True)
    R_hc_q = cam_q['R_cam_from_head'].T
    ray_oxr = (rays.reshape(-1, 3) @ R_hc_q.T) @ G.T
    R_hc_p, _ = P.cam_pose_in_head(src_cam)
    rp = ray_oxr @ R_hc_p
    z = rp[:, 2]
    good_ray = valid_q.ravel() & (z > 1e-4)
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    x = rp[:, 0] / zs
    y = rp[:, 1] / zs
    c = P.CAM[src_cam]
    xd, yd = P.psvr2_distort_vec(x, y, c['coeffs'])
    up = c['fx'] * xd + c['cx']
    vp = c['fy'] * yd + c['cy']
    # Quest 3 side cameras look ~62 deg sideways; PSVR2 cameras only ~17 deg, so the
    # cropped side views fall outside the PSVR2 lens circle at the edges. Replicate
    # the nearest valid PSVR2 pixel instead of painting a large black region: the
    # encoder was trained on full Quest 3 frames, and black side regions bias the
    # predicted arms upward (validated on the 8-move virtual scene: crop MAE
    # 0.0829 -> 0.0747, right wrist move1 err 0.65 -> 0.43 m).
    up = np.where(good_ray, up, 0.0)
    vp = np.where(good_ray, vp, 0.0)
    up = np.clip(np.nan_to_num(up, nan=0.0, posinf=P.W - 1.0, neginf=0.0), 0.0, P.W - 1.0)
    vp = np.clip(np.nan_to_num(vp, nan=0.0, posinf=P.H - 1.0, neginf=0.0), 0.0, P.H - 1.0)
    return dict(src_cam=src_cam, width=W, height=H, up=up, vp=vp, good=np.ones_like(good_ray))


def apply_crop_map(luma_src, cmap):
    out, inb = sample_bilinear(luma_src, cmap['up'], cmap['vp'], fill=0.0)
    out = out.reshape(cmap['height'], cmap['width'])
    valid = (cmap['good'] & inb).reshape(cmap['height'], cmap['width'])
    out[~valid] = 0
    return out, valid


def crop_view(luma_src, src_cam, cam_q):
    return apply_crop_map(luma_src, make_crop_map(src_cam, cam_q))


def main():
    Q.load_layout()
    if hasattr(P, 'load_calibration'):
        P.load_calibration()
    src_dir = sys.argv[1] if len(sys.argv) > 1 else '.'
    out_dir = sys.argv[2] if len(sys.argv) > 2 else src_dir + '_q3crop'
    meta_from = sys.argv[3] if len(sys.argv) > 3 else src_dir
    os.makedirs(out_dir, exist_ok=True)
    lumas = {}
    for cid in [0, 1]:
        p = os.path.join(src_dir, f'psvr2_cam{cid}_luma.npy')
        if os.path.exists(p):
            lumas[cid] = np.asarray(np.load(p), dtype=np.uint8)
        else:
            im = Image.open(os.path.join(src_dir, f'psvr2_cam{cid}_luma.png')).convert('L')
            lumas[cid] = np.asarray(im, dtype=np.uint8)
    views = {}
    for name in CAM_ORDER:
        t = time.time()
        cam = Q.CAMERAS[name]
        src = CAM_SRC[name]
        luma, valid = crop_view(lumas[src], src, cam)
        views[name] = luma
        np.save(os.path.join(out_dir, f'quest3_{name}_luma.npy'), luma)
        Image.fromarray(luma).save(os.path.join(out_dir, f'quest3_{name}_luma.png'))
        print(name, 'src psvr2 cam', src, 'shape', luma.shape, 'valid', round(float(valid.mean()), 3),
              'mean', round(float(luma.mean()), 2), 'time', round(time.time() - t, 2))
    small = np.stack([views['side_left'], views['side_right']], axis=0)[:, None, :, :].astype(np.uint8)
    big = np.stack([views['front_left'], views['front_right']], axis=0)[:, None, :, :].astype(np.uint8)
    np.save(os.path.join(out_dir, 'encoder_input_small.npy'), small)
    np.save(os.path.join(out_dir, 'encoder_input_big.npy'), big)
    meta = json.load(open(os.path.join(meta_from, 'meta.json')))
    meta['source_views'] = f'psvr2_to_quest3 crop from {src_dir}'
    meta['camera_src'] = CAM_SRC
    json.dump(meta, open(os.path.join(out_dir, 'meta.json'), 'w'), indent=1)
    print('saved', out_dir, small.shape, big.shape)


if __name__ == '__main__':
    main()
