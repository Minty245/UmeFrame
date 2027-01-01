#!/usr/bin/env python3
"""Run the encoder reference over a sweep of PSVR2 view strategies.

  python run_encoder_compare.py SCENE_DIR [WHICH]

SCENE_DIR needs psvr2_cam{0,1}_luma.npy. Writes encoder_compare_<which>.json
and encoder_features_<which>.npz (keys are strategy names) into SCENE_DIR.
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psvr2_model as P
import psvr2_strategies as S
from ref_encoder import EncRunner

STRATEGIES = [
    'pinhole90', 'pinhole60', 'pinhole70', 'pinhole80', 'pinhole100', 'pinhole120', 'pinhole140',
    'pinhole90a700', 'pinhole90a800', 'pinhole120a800',
    'stretch', 'letterbox', 'crop', 'cropzoom0.7',
]
ASSIGNS = ['swap512', 'swapLR', 'left', 'right', 'L480_R512', 'R480_L512']
ZERO_SLOTS = ['480_b0', '480_b1', '512_b0', '512_b1']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene_dir')
    ap.add_argument('which', nargs='?', default=None)
    ap.add_argument('--calib', default=None)
    args = ap.parse_args()
    scene_dir = args.scene_dir
    which = args.which or os.path.basename(os.path.normpath(scene_dir))
    P.load_calibration(args.calib)
    imgs = S.load_psvr2(scene_dir)
    cache = {}

    def get_views(name, assign='LR'):
        key = (name, assign)
        if key in cache:
            return cache[key]
        vs = S.views_for(imgs, S.make_proc(name), assign)
        cache[key] = vs
        return vs

    zeros480 = np.zeros((480, 640), dtype=np.uint8)
    zeros512 = np.zeros((512, 640), dtype=np.uint8)

    def run_inputs(v480, v512):
        r = EncRunner(inputs=S.pack_inputs(v480, v512))
        r.run(verbose=False)
        return r.final_output().reshape(-1).copy()

    cases = [(name, 'LR') for name in STRATEGIES]
    cases += [('pinhole90', a) for a in ASSIGNS]
    cases += [('zero_' + slot, None) for slot in ZERO_SLOTS]

    t0 = time.time()
    feats = {}
    results = {}
    for name, assign in cases:
        if name.startswith('zero_'):
            v480, v512 = get_views('pinhole90', 'LR')
            v480 = [x.copy() for x in v480]
            v512 = [x.copy() for x in v512]
            slot = name[5:]
            if slot == '480_b0':
                v480[0] = zeros480
            elif slot == '480_b1':
                v480[1] = zeros480
            elif slot == '512_b0':
                v512[0] = zeros512
            elif slot == '512_b1':
                v512[1] = zeros512
            key = name
        else:
            v480, v512 = get_views(name, assign)
            key = name if assign == 'LR' else f'{name}_{assign}'
        out = run_inputs(v480, v512)
        feats[key] = out
        results[key] = out
        print('ran', key, 'mean %.4f std %.4f min %.4f max %.4f' % (out.mean(), out.std(), out.min(), out.max()), flush=True)
    print('total time %.2f' % (time.time() - t0))

    base = results['pinhole90']
    rows = []
    for k, out in results.items():
        d = out - base
        mae = float(np.mean(np.abs(d)))
        mx = float(np.max(np.abs(d)))
        rel = float(np.linalg.norm(d) / max(np.linalg.norm(base), 1e-9))
        cos = float(np.dot(out, base) / (np.linalg.norm(out) * np.linalg.norm(base) + 1e-12))
        corr = float(np.corrcoef(out, base)[0, 1])
        rows.append(dict(name=k, mean=float(out.mean()), std=float(out.std()),
                         mae_vs_base=mae, max_vs_base=mx, rel_l2=rel, cos=cos, corr=corr))
        print(f'{k:22s} mean {out.mean():7.4f} std {out.std():7.4f} MAE {mae:7.4f} max {mx:7.4f} '
              f'relL2 {rel:7.4f} cos {cos:8.5f} corr {corr:8.5f}')
    json.dump(dict(scene=scene_dir, results=rows),
              open(os.path.join(scene_dir, f'encoder_compare_{which}.json'), 'w'), indent=1)
    np.savez(os.path.join(scene_dir, f'encoder_features_{which}.npz'), **feats)


if __name__ == '__main__':
    main()
