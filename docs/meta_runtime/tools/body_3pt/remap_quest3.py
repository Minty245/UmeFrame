"""Remap Quest 3 cubemap faces into four camera views and encoder inputs.

  python remap_quest3.py RENDER_DIR [OUT_DIR]

Reads meta.json + q3_<camera>_<face>.png from RENDER_DIR and writes
quest3_<camera>_luma.npy/.png (target sizes 640x480 side, 640x512 front),
plus encoder_input_small.npy [2,1,480,640] and encoder_input_big.npy
[2,1,512,640] in exact encoder order:
  small = [side_left, side_right]
  big   = [front_left, front_right]
"""
import json
import math
import os
import sys
import time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quest3_model as Q

CAM_ORDER = ['side_left', 'front_left', 'front_right', 'side_right']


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
    return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy


def render_camera(render_dir, meta, name, cam):
    faces = {}
    for fm in meta['cameras'][name]['faces']:
        fname = fm['name']
        im = np.asarray(Image.open(os.path.join(render_dir, f'q3_{name}_{fname}.png')).convert('RGB'), dtype=np.float32)
        lum = 0.2126 * im[..., 0] + 0.7152 * im[..., 1] + 0.0722 * im[..., 2]
        faces[fname] = dict(img=lum, f=np.array(fm['f']), x=np.array(fm['x']), y=np.array(fm['y']))
    fov = float(meta.get('face_fov_deg', 90.0))
    tan_half = math.tan(math.radians(fov) * 0.5)
    W, H = cam['target_size']
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays, valid = Q.unproject_cam(cam, u, v, 'target', return_valid=True)
    absd = np.abs(rays)
    dom = np.argmax(absd, axis=-1)
    out = np.zeros((H, W), dtype=np.float32)
    for axis in range(3):
        for sign in [1, -1]:
            fname = ('p' if sign > 0 else 'n') + ['x', 'y', 'z'][axis]
            mask = (dom == axis) & ((rays[..., axis] * sign) > 0) & valid
            if not mask.any():
                continue
            fm = faces[fname]
            dd = rays[mask]
            fw = dd @ fm['f']
            xx = dd @ fm['x']
            yy = dd @ fm['y']
            px = ((xx / fw) / tan_half + 1.0) * (fm['img'].shape[1] - 1) / 2.0
            py = (1.0 - (yy / fw) / tan_half) * (fm['img'].shape[0] - 1) / 2.0
            out[mask] = sample_face(fm['img'], px, py)
    luma = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    luma[~valid] = 0
    return luma, valid


def main():
    Q.load_layout()
    render_dir = sys.argv[1] if len(sys.argv) > 1 else '.'
    out_dir = sys.argv[2] if len(sys.argv) > 2 else render_dir
    os.makedirs(out_dir, exist_ok=True)
    meta = json.load(open(os.path.join(render_dir, 'meta.json')))
    views = {}
    for name in CAM_ORDER:
        cam = Q.CAMERAS[name]
        t = time.time()
        luma, valid = render_camera(render_dir, meta, name, cam)
        views[name] = luma
        np.save(os.path.join(out_dir, f'quest3_{name}_luma.npy'), luma)
        Image.fromarray(luma).save(os.path.join(out_dir, f'quest3_{name}_luma.png'))
        print(name, 'shape', luma.shape, 'min', luma.min(), 'max', luma.max(), 'mean', round(float(luma.mean()), 2),
              'valid', round(float(valid.mean()), 4), 'time', round(time.time() - t, 2))
    small = np.stack([views['side_left'], views['side_right']], axis=0)[:, None, :, :].astype(np.uint8)
    big = np.stack([views['front_left'], views['front_right']], axis=0)[:, None, :, :].astype(np.uint8)
    np.save(os.path.join(out_dir, 'encoder_input_small.npy'), small)
    np.save(os.path.join(out_dir, 'encoder_input_big.npy'), big)
    print('saved encoder_input_small', small.shape, 'encoder_input_big', big.shape)


if __name__ == '__main__':
    main()
