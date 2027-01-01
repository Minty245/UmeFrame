#!/usr/bin/env python3
"""Offline reference pipeline for the Meta Quest 3 camera body model.

Runs the quantized delegate_encoder_V81 vision encoder and delegate_lstm_V81
3-frame LSTM on PSVR2 luma views, a rendered PSVR2 virtual-scene directory, or
Quest 3 four-camera encoder inputs (--quest3-dir), and prints the 14
head-mounted world-aligned body keypoints. Model weights/contexts are local
files and are not included in this repository.

Conventions (validated against rendered virtual scenes and EgoBody3M):
  * Encoder inputs: [2,1,480,640] and [2,1,512,640], two views each.
  * The model head frame H_e has +x left, +y up, +z forward. OpenXR head-local
    H_x has +x right, +y up, +z back; G = diag(-1,1,-1) maps H_x coordinates
    to H_e coordinates. The model world frame has the same axis orientation as
    OpenXR H_x at a neutral headset: Rphys @ G is the rotation from H_x to
    model world and is identity at neutral (Rphys = G at neutral).
  * Rphys maps H_e coordinates to model-world coordinates. For a render
    meta.json, R_bh maps H_x to Blender world and
    Rphys = Cfront.T @ R_bh @ G with
    Cfront = [[1,0,0],[0,0,-1],[0,1,0]] (Cfront.T maps Blender world -> model world).
  * LSTM features per frame: 3000 image features + 9 headset_to_world_rot
    (row-major Rphys, i.e. Rphys.reshape(-1)) + 3 gravity/up vector
    (Rphys.T @ [0,1,0]).
  * Output keypoints are head-mounted world-aligned: metres in model-world
    axes relative to the headset origin, 14x3 in JOINT_NAMES order. They are
    NOT headset-local. Convert to H_e head-local with Rphys.T @ pred.
  * Render meta.json gt_head is H_x head-local; model-world GT offset is
    Cfront.T @ R_bh @ gt_head = Rphys @ G @ gt_head.
  * A static scene is repeated for --steps recurrent updates (default 10)
    starting from zero hidden/cell state.
"""
import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psvr2_model as P
import psvr2_strategies as S
from ref_encoder import EncRunner
from ref_dlstm import DelegateLstm

Cfront = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
G = np.diag([-1.0, 1.0, -1.0])
JOINT_NAMES = [
    'b_head', 'b_l_shoulder', 'b_l_arm', 'b_l_forearm', 'b_l_wrist',
    'b_r_shoulder', 'b_r_arm', 'b_r_forearm', 'b_r_wrist',
    'b_neck0', 'b_spine0', 'b_spine1', 'b_spine2', 'b_spine3',
]


def load_luma(path):
    if path.endswith('.npy'):
        return np.asarray(np.load(path), dtype=np.uint8)
    from PIL import Image
    return np.asarray(Image.open(path).convert('L'), dtype=np.uint8)


def rphys_from_render_meta(meta):
    return Cfront.T @ np.asarray(meta['R_bh'], dtype=np.float64) @ G


def make_extra(Rphys):
    Rphys = np.asarray(Rphys, dtype=np.float64)
    rot = Rphys.reshape(-1)
    gravity = Rphys.T @ np.array([0.0, 1.0, 0.0])
    return np.concatenate([rot, gravity]).astype(np.float32)


def load_gt(path):
    with open(path) as fp:
        d = json.load(fp)
    if isinstance(d, list):
        return np.asarray(d, dtype=np.float64).reshape(14, 3)
    if 'gt_head' in d:
        g = d['gt_head']
    elif 'joints_head' in d:
        g = d['joints_head']
    else:
        raise ValueError('GT JSON needs gt_head or joints_head (or a 14x3 list)')
    if isinstance(g, dict):
        return np.array([g[n] for n in JOINT_NAMES], dtype=np.float64)
    return np.asarray(g, dtype=np.float64).reshape(14, 3)


def gt_from_render_meta(meta, Rphys=None):
    if 'gt_head' not in meta:
        return None
    g = meta['gt_head']
    if isinstance(g, dict):
        g = np.array([g[n] for n in JOINT_NAMES], dtype=np.float64)
    else:
        g = np.asarray(g, dtype=np.float64).reshape(14, 3)
    if Rphys is None:
        return g
    return g @ (np.asarray(Rphys, dtype=np.float64) @ G).T


def gt_head_to_model_world(gt_head, Rphys):
    return np.asarray(gt_head, dtype=np.float64) @ (np.asarray(Rphys, dtype=np.float64) @ G).T


def main():
    ap = argparse.ArgumentParser(description='Run encoder+LSTM reference on PSVR2 luma views.')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--render-dir', help='virtual scene dir with psvr2_cam{0,1}_luma.npy and meta.json')
    src.add_argument('--quest3-dir', help='Quest 3 virtual-scene dir with encoder_input_small.npy, encoder_input_big.npy, meta.json')
    src.add_argument('--luma0', help='cam0 luma .npy/.png (requires --head-rot and --luma1)')
    ap.add_argument('--luma1', help='cam1 luma .npy/.png')
    ap.add_argument('--head-rot', nargs=9, type=float, default=None,
                    help='9 row-major values of Rphys (H_e model head frame -> model world) for --luma0/--luma1')
    ap.add_argument('--strategy', default='pinhole90',
                    help='stretch|letterbox|crop|cropzoom0.7|pinholeFOV|pinholeFOVaY (default pinhole90)')
    ap.add_argument('--assign', default='LR',
                    help='view assignment: LR|swap512|swapLR|left|right|L480_R512|R480_L512')
    ap.add_argument('--apply-lut', action='store_true', help='apply psvr2_luma_lut to luma before views')
    ap.add_argument('--calib', default=None, help='PSVR2 calibration JSON (default local model dir / FHT_PSVR2_CALIB)')
    ap.add_argument('--steps', type=int, default=10, help='recurrent LSTM steps from zero state (default 10)')
    ap.add_argument('--gate-order', default='ofig',
                    help='gate slice order permutation of ifog (default ofig; firmware is ifog)')
    ap.add_argument('--swap-state', action='store_true',
                    help='swap hidden/cell feedback (next hidden=T10, next cell=T21)')
    ap.add_argument('--encoder-ctx', default=None, help='delegate_encoder_V81_d0.ctx path')
    ap.add_argument('--quant-lib', default=None, help='optional libencquant.so path; none = NumPy')
    ap.add_argument('--lstm-wrap', default=None, help='wrapped_module___loweredModule__.bin path')
    ap.add_argument('--lstm-ctx', default=None, help='delegate_lstm_V81_d0.ctx path')
    ap.add_argument('--load-features', default=None, help='use saved 3000-float latent features (.npy) instead of encoder')
    ap.add_argument('--save-features', default=None, help='write 3000-float latent features to .npy')
    ap.add_argument('--gt-json', default=None, help='optional 14x3 OpenXR head-local (H_x) GT JSON (gt_head/joints_head/list)')
    ap.add_argument('--out', default=None, help='write results JSON')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    if args.calib:
        P.load_calibration(args.calib)

    meta = None
    gt = None
    quest3_inputs = None
    if args.quest3_dir:
        meta = json.load(open(os.path.join(args.quest3_dir, 'meta.json')))
        small = np.asarray(np.load(os.path.join(args.quest3_dir, 'encoder_input_small.npy')), dtype=np.uint8)
        big = np.asarray(np.load(os.path.join(args.quest3_dir, 'encoder_input_big.npy')), dtype=np.uint8)
        if small.shape != (2, 1, 480, 640) or big.shape != (2, 1, 512, 640):
            raise ValueError(f'unexpected Quest 3 encoder inputs {small.shape} {big.shape}')
        quest3_inputs = [np.ascontiguousarray(small), np.ascontiguousarray(big)]
        Rphys = rphys_from_render_meta(meta)
        gt = gt_from_render_meta(meta, Rphys)
    elif args.render_dir:
        meta = json.load(open(os.path.join(args.render_dir, 'meta.json')))
        luma0 = load_luma(os.path.join(args.render_dir, 'psvr2_cam0_luma.npy'))
        luma1 = load_luma(os.path.join(args.render_dir, 'psvr2_cam1_luma.npy'))
        Rphys = rphys_from_render_meta(meta)
        gt = gt_from_render_meta(meta, Rphys)
    else:
        if not args.luma1:
            ap.error('--luma0 requires --luma1')
        luma0 = load_luma(args.luma0)
        luma1 = load_luma(args.luma1)
        if args.head_rot is None:
            ap.error('--luma0/--luma1 requires --head-rot (9 row-major values of Rphys)')
        Rphys = np.asarray(args.head_rot, dtype=np.float64).reshape(3, 3)
    if args.gt_json:
        gt = gt_head_to_model_world(load_gt(args.gt_json), Rphys)

    if args.apply_lut and quest3_inputs is None:
        luma0 = S.apply_luma_lut(luma0)
        luma1 = S.apply_luma_lut(luma1)

    if args.load_features:
        feat = np.asarray(np.load(args.load_features), dtype=np.float32).reshape(-1)
        if feat.size != 3000:
            raise ValueError(f'expected 3000 latent features, got {feat.size}')
    elif quest3_inputs is not None:
        runner = EncRunner(inputs=quest3_inputs,
                           libpath=args.quant_lib, ctx_path=args.encoder_ctx)
        runner.run(verbose=False)
        feat = runner.final_output().reshape(-1).astype(np.float32)
        if args.save_features:
            np.save(args.save_features, feat)
    else:
        proc = S.make_proc(args.strategy)
        v480, v512 = S.views_for([luma0, luma1], proc, args.assign)
        runner = EncRunner(inputs=S.pack_inputs(v480, v512),
                           libpath=args.quant_lib, ctx_path=args.encoder_ctx)
        runner.run(verbose=False)
        feat = runner.final_output().reshape(-1).astype(np.float32)
        if args.save_features:
            np.save(args.save_features, feat)

    extra = make_extra(Rphys)
    features = np.zeros((3, 3012), dtype=np.float32)
    features[:, :3000] = feat.reshape(1, 3000)
    features[:, 3000:] = extra.reshape(1, 12)

    model = DelegateLstm(args.lstm_wrap, args.lstm_ctx, gate_order=args.gate_order)
    hid = np.zeros(256, dtype=np.float32)
    cell = np.zeros(256, dtype=np.float32)
    steps_out = []
    pred = None
    for step in range(max(1, args.steps)):
        T20, T21, T10, _dbg = model.forward(features, hid, cell)
        pred = T20.reshape(14, 3).astype(np.float64)
        if args.swap_state:
            hid, cell = T10, T21
        else:
            hid, cell = T21, T10
        entry = {'step': step + 1, 'keypoints': pred.tolist()}
        if gt is not None:
            err = np.linalg.norm(pred - gt, axis=1)
            entry.update({
                'mae_coord': float(np.abs(pred - gt).mean()),
                'joint_err': err.tolist(),
                'mean_joint_err': float(err.mean()),
            })
        steps_out.append(entry)
        if not args.quiet:
            if gt is not None:
                print(f'step {step + 1:2d} mae_coord {entry["mae_coord"]:.4f} '
                      f'mean_joint_err {entry["mean_joint_err"]:.4f} '
                      f'head {np.linalg.norm(pred[0] - gt[0]):.4f} '
                      f'wristL {np.linalg.norm(pred[4] - gt[4]):.4f} '
                      f'wristR {np.linalg.norm(pred[8] - gt[8]):.4f}')
            else:
                print(f'step {step + 1:2d} mean {pred.mean():.4f} min {pred.min():.4f} max {pred.max():.4f}')

    if not args.quiet:
        print('final keypoints (model-world head-mounted, metres):')
        for n, p in zip(JOINT_NAMES, pred):
            print(f'  {n:12s} {p[0]: .4f} {p[1]: .4f} {p[2]: .4f}')
        if gt is not None:
            err = np.linalg.norm(pred - gt, axis=1)
            print(f'final mae_coord {np.abs(pred - gt).mean():.4f} mean_joint_err {err.mean():.4f}')

    result = {
        'strategy': 'quest3_layout' if quest3_inputs is not None else args.strategy,
        'assign': 'quest3_4cam' if quest3_inputs is not None else args.assign,
        'camera_layout': 'quest3' if quest3_inputs is not None else 'psvr2',
        'output_frame': 'model_world_head_mounted',
        'gate_order': args.gate_order,
        'swap_state': bool(args.swap_state),
        'steps': args.steps,
        'joint_names': JOINT_NAMES,
        'Rphys': Rphys.tolist(),
        'extra': extra.tolist(),
        'feature_mean': float(feat.mean()),
        'feature_std': float(feat.std()),
        'keypoints': pred.tolist(),
        'steps_detail': steps_out,
    }
    if gt is not None:
        err = np.linalg.norm(pred - gt, axis=1)
        result['gt_keypoints'] = gt.tolist()
        result['mae_coord'] = float(np.abs(pred - gt).mean())
        result['joint_err'] = err.tolist()
        result['mean_joint_err'] = float(err.mean())
    if args.out:
        with open(args.out, 'w') as fp:
            json.dump(result, fp, indent=1)
        if not args.quiet:
            print('wrote', args.out)


if __name__ == '__main__':
    main()
