import math
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psvr2_model as P


def load_psvr2(scene_dir):
    return [np.load(os.path.join(scene_dir, f'psvr2_cam{i}_luma.npy')) for i in [0, 1]]


def psvr2_luma_lut():
    lut = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        luma = i / 255.0
        p = (luma ** 0.75) * 2.0 - 0.135
        lut[i] = int(max(0.0, min(1.0, p)) * 255.0)
    return lut


def apply_luma_lut(img):
    return psvr2_luma_lut()[np.asarray(img, dtype=np.uint8)]


def sample_bilinear(img, u, v, fill=0.0):
    H, W = img.shape
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    fx = (u - x0).astype(np.float32)
    fy = (v - y0).astype(np.float32)
    valid = (u >= -0.5) & (u <= W - 0.5) & (v >= -0.5) & (v <= H - 0.5)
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
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def reproject_pinhole(img, cam_id, out_w, out_h, fov_x_deg, center_dir=None, fill=0):
    P._ensure_calib()
    c = P.CAM[cam_id]
    fx = 0.5 * out_w / math.tan(math.radians(fov_x_deg) * 0.5)
    fy = fx
    cx = (out_w - 1) * 0.5
    cy = (out_h - 1) * 0.5
    u, v = np.meshgrid(np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64))
    dx = (u - cx) / fx
    dy = (v - cy) / fy
    if center_dir is None:
        x_p = np.array([1.0, 0, 0])
        y_p = np.array([0, 1.0, 0])
        z_p = np.array([0, 0, 1.0])
    else:
        z_p = np.asarray(center_dir, dtype=np.float64)
        z_p /= np.linalg.norm(z_p)
        up_ref = np.array([0.0, -1.0, 0.0])
        x_p = np.cross(z_p, up_ref)
        n = np.linalg.norm(x_p)
        if n < 1e-6:
            x_p = np.array([1.0, 0, 0])
        else:
            x_p /= n
        y_p = np.cross(z_p, x_p)
        y_p /= np.linalg.norm(y_p)
    # d in PSVR2 OpenCV camera coords
    ddx = z_p[0] + x_p[0] * dx + y_p[0] * dy
    ddy = z_p[1] + x_p[1] * dx + y_p[1] * dy
    ddz = z_p[2] + x_p[2] * dx + y_p[2] * dy
    zsafe = np.where(np.abs(ddz) < 1e-9, 1e-9, ddz)
    x = ddx / zsafe
    y = ddy / zsafe
    xd, yd = P.psvr2_distort_vec(x, y, c['coeffs'])
    us = c['fx'] * xd + c['cx']
    vs = c['fy'] * yd + c['cy']
    out = sample_bilinear(img, us, vs, fill=fill)
    out[(ddz <= 1e-6)] = fill
    return out


def resize(img, w, h):
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def letterbox(img, w, h, fill=0):
    H, W = img.shape
    s = min(w / W, h / H)
    nw = int(round(W * s))
    nh = int(round(H * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((h, w), fill, dtype=np.uint8)
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def crop_aspect(img, w, h):
    H, W = img.shape
    target = w / h
    if W / H > target:
        nw = int(round(H * target))
        x0 = (W - nw) // 2
        crop = img[:, x0:x0 + nw]
    else:
        nh = int(round(W / target))
        y0 = (H - nh) // 2
        crop = img[y0:y0 + nh, :]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)


def crop_zoom(img, w, h, frac):
    H, W = img.shape
    cw = int(round(W * frac))
    ch = int(round(H * frac))
    x0 = (W - cw) // 2
    y0 = (H - ch) // 2
    crop = img[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)


def make_views(imgs, proc):
    # proc: function(img, cam_id, W, H) -> uint8
    L, R = imgs
    v480 = [proc(L, 0, 640, 480), proc(R, 1, 640, 480)]
    v512 = [proc(L, 0, 640, 512), proc(R, 1, 640, 512)]
    return v480, v512


def pack_inputs(v480, v512):
    a = np.stack(v480, axis=0)[:, None, :, :].astype(np.uint8)
    b = np.stack(v512, axis=0)[:, None, :, :].astype(np.uint8)
    return [np.ascontiguousarray(a), np.ascontiguousarray(b)]


def make_proc(name):
    if name == 'stretch':
        return lambda im, cid, w, h: resize(im, w, h)
    if name == 'letterbox':
        return lambda im, cid, w, h: letterbox(im, w, h)
    if name == 'crop':
        return lambda im, cid, w, h: crop_aspect(im, w, h)
    if name.startswith('pinhole'):
        rest = name[len('pinhole'):]
        if 'a' in rest:
            fovs, aims = rest.split('a')
            fov = float(fovs)
            aim = int(aims)
            dirs = [P.unproject(0, 508, aim), P.unproject(1, 508, aim)]
            return lambda im, cid, w, h: reproject_pinhole(im, cid, w, h, fov, center_dir=dirs[cid])
        fov = float(rest)
        return lambda im, cid, w, h: reproject_pinhole(im, cid, w, h, fov)
    if name.startswith('cropzoom'):
        frac = float(name.replace('cropzoom', ''))
        return lambda im, cid, w, h: crop_zoom(im, w, h, frac)
    raise ValueError('unknown strategy ' + name)


def views_for(imgs, proc, assign='LR'):
    L, R = imgs
    v480 = [proc(L, 0, 640, 480), proc(R, 1, 640, 480)]
    v512 = [proc(L, 0, 640, 512), proc(R, 1, 640, 512)]
    if assign == 'LR':
        return v480, v512
    if assign == 'swap512':
        return v480, [v512[1], v512[0]]
    if assign == 'swapLR':
        return [v480[1], v480[0]], [v512[1], v512[0]]
    if assign == 'left':
        return [v480[0], v480[0]], [v512[0], v512[0]]
    if assign == 'right':
        return [v480[1], v480[1]], [v512[1], v512[1]]
    if assign == 'L480_R512':
        return [v480[0], v480[0]], [v512[1], v512[1]]
    if assign == 'R480_L512':
        return [v480[1], v480[1]], [v512[0], v512[0]]
    raise ValueError('unknown assign ' + assign)


if __name__ == '__main__':
    d = sys.argv[1] if len(sys.argv) > 1 else '.'
    imgs = load_psvr2(d)
    outdir = os.path.join(d, 'views')
    os.makedirs(outdir, exist_ok=True)
    for name in ['stretch', 'letterbox', 'crop', 'pinhole90']:
        v480, v512 = make_views(imgs, make_proc(name))
        cv2.imwrite(os.path.join(outdir, f'{name}_480_cam0.png'), v480[0])
        cv2.imwrite(os.path.join(outdir, f'{name}_512_cam1.png'), v512[1])
        print(name, 'shapes', v480[0].shape, v512[1].shape, 'mean', v480[0].mean(), v512[1].mean())
