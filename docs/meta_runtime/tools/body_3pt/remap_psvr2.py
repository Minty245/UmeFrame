"""Remap cubemap faces from render_virtual_scene.py into PSVR2 luma views.

  python remap_psvr2.py RENDER_DIR [OUT_DIR] [lut]

Reads meta.json + cam{0,1}_{px,nx,py,ny,pz,nz}.png from RENDER_DIR and writes
psvr2_cam{0,1}_luma.npy/.png into OUT_DIR (default RENDER_DIR). Pass `lut` to
apply psvr2_luma_lut, matching Psvr2Source's processed luma.
"""
import json
import math
import os
import sys
import time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psvr2_model as P


def unproject_vec(cam_id, u, v):
    c = P.CAM[cam_id]
    mx = (u - c['cx']) / c['fx']
    my = (v - c['cy']) / c['fy']
    x = mx.copy()
    y = my.copy()
    coeffs = c['coeffs']
    for _ in range(16):
        f0, f1 = P.psvr2_distort_vec(x, y, coeffs)
        ex = f0 - mx
        ey = f1 - my
        if np.max(np.abs(ex) + np.abs(ey)) < 1e-11:
            break
        h = 1e-6
        fx1, fy1 = P.psvr2_distort_vec(x + h, y, coeffs)
        gx1, gy1 = P.psvr2_distort_vec(x, y + h, coeffs)
        j00 = (fx1 - f0) / h
        j10 = (fy1 - f1) / h
        j01 = (gx1 - f0) / h
        j11 = (gy1 - f1) / h
        det = j00 * j11 - j01 * j10
        dx = (j11 * ex - j01 * ey) / det
        dy = (-j10 * ex + j00 * ey) / det
        x -= dx
        y -= dy
    n = 1.0 / np.sqrt(x * x + y * y + 1.0)
    return np.stack([x * n, y * n, n], axis=-1)


def sample_face(img, px, py):
    S = img.shape[0]
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    fx = (px - x0).astype(np.float32)
    fy = (py - y0).astype(np.float32)
    x0c = np.clip(x0, 0, S - 1)
    x1c = np.clip(x0 + 1, 0, S - 1)
    y0c = np.clip(y0, 0, S - 1)
    y1c = np.clip(y0 + 1, 0, S - 1)
    v00 = img[y0c, x0c]
    v10 = img[y0c, x1c]
    v01 = img[y1c, x0c]
    v11 = img[y1c, x1c]
    if img.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy


def luma_lut():
    lut = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        luma = i / 255.0
        p = (luma ** 0.75) * 2.0 - 0.135
        lut[i] = int(max(0.0, min(1.0, p)) * 255.0)
    return lut


def render_luma(render_dir, cam_id, apply_lut=False):
    P._ensure_calib()
    meta = json.load(open(os.path.join(render_dir, 'meta.json')))
    faces = {}
    for fm in meta['cameras'][str(cam_id)]['faces']:
        name = fm['name']
        im = np.asarray(Image.open(os.path.join(render_dir, f'cam{cam_id}_{name}.png')).convert('RGB'), dtype=np.float32)
        lum = 0.2126 * im[..., 0] + 0.7152 * im[..., 1] + 0.0722 * im[..., 2]
        faces[name] = dict(img=lum, f=np.array(fm['f']), x=np.array(fm['x']), y=np.array(fm['y']))
    fov = float(meta.get('face_fov_deg', 90.0))
    tan_half = math.tan(math.radians(fov) * 0.5)
    W = H = P.W
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    d = unproject_vec(cam_id, u, v)
    absd = np.abs(d)
    dom = np.argmax(absd, axis=-1)
    out = np.zeros((H, W), dtype=np.float32)
    for axis in range(3):
        for sign in [1, -1]:
            name = ('p' if sign > 0 else 'n') + ['x', 'y', 'z'][axis]
            mask = (dom == axis) & ((d[..., axis] * sign) > 0)
            if not mask.any():
                continue
            fm = faces[name]
            dd = d[mask]
            fw = dd @ fm['f']
            xx = dd @ fm['x']
            yy = dd @ fm['y']
            px = ((xx / fw) / tan_half + 1.0) * (fm['img'].shape[1] - 1) / 2.0
            py = (1.0 - (yy / fw) / tan_half) * (fm['img'].shape[0] - 1) / 2.0
            out[mask] = sample_face(fm['img'], px, py)
    luma = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    if apply_lut:
        luma = luma_lut()[luma]
    return luma


if __name__ == '__main__':
    P.load_calibration()
    render_dir = sys.argv[1] if len(sys.argv) > 1 else '.'
    out_dir = sys.argv[2] if len(sys.argv) > 2 else render_dir
    apply_lut = len(sys.argv) > 3 and sys.argv[3] == 'lut'
    os.makedirs(out_dir, exist_ok=True)
    for cid in [0, 1]:
        t = time.time()
        im = render_luma(render_dir, cid, apply_lut)
        np.save(os.path.join(out_dir, f'psvr2_cam{cid}_luma.npy'), im)
        Image.fromarray(im).save(os.path.join(out_dir, f'psvr2_cam{cid}_luma.png'))
        print('cam', cid, 'shape', im.shape, 'min', im.min(), 'max', im.max(), 'mean', im.mean(), 'time', time.time() - t)
