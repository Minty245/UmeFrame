#!/usr/bin/env python3
"""Run the body encoder + LSTM reference on a real PSVR2 capture directory.

Consumes the directory written by `fht_psvr2_capture` (frame_*_cam{0,1}.gray,
manifest.jsonl, capture_meta.json):
  * crops PSVR2 cam0/cam1 into the fitted Quest 3 four-camera layout
    (psvr2_to_quest3.crop_view, pure rotation; translation ignored),
  * runs delegate_encoder_V81 on each frame,
  * feeds a chronological 3-frame window (oldest -> newest) plus head-pose
    features to delegate_lstm_V81, updating hidden/cell state each frame,
  * writes head-mounted model-world, head-local H_e, and OpenVR standing-world
    keypoints, controller positions, and optional projected overlays on the
    four Quest 3 views.

Extra features match body_camera_ref.py: Rphys = G @ R_hw @ G maps the model
head frame H_e (+x left, +y up, +z forward) to the model world, where R_hw is
the OpenVR/OpenXR world-from-head-local (H_x: +x right, +y up, +z back)
rotation from the capture and G = diag(-1,1,-1). This treats the model world
as the OpenVR standing world yawed by G; that axis relation is a capture
convention, not firmware-traced. The LSTM receives row-major Rphys.reshape(-1)
(9) + Rphys.T @ [0,1,0] (3). Model output is head-mounted world-aligned in
model-world axes; OpenVR standing-world keypoints are t_head + G @ keypoints.

Note: the real engine's LSTM recurrence rate and 3-frame buffer initialization
are not device-verified; this tool runs one recurrent update per saved capture
frame (use --save-hz 10..30 for closer cadence) and pads initial windows by
repeating the earliest available frame.
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psvr2_model as P
import quest3_model as Q
import psvr2_to_quest3 as C
from body_camera_ref import JOINT_NAMES, make_extra
from ref_encoder import EncRunner
from ref_dlstm import DelegateLstm

G = np.diag([-1.0, 1.0, -1.0])
BONES = [
    ('b_head', 'b_neck0'), ('b_neck0', 'b_spine3'), ('b_spine3', 'b_spine2'),
    ('b_spine2', 'b_spine1'), ('b_spine1', 'b_spine0'),
    ('b_neck0', 'b_l_shoulder'), ('b_l_shoulder', 'b_l_arm'),
    ('b_l_arm', 'b_l_forearm'), ('b_l_forearm', 'b_l_wrist'),
    ('b_neck0', 'b_r_shoulder'), ('b_r_shoulder', 'b_r_arm'),
    ('b_r_arm', 'b_r_forearm'), ('b_r_forearm', 'b_r_wrist'),
]


def quat_to_R(q):
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def parse_pose(entry):
    if not entry or not entry.get('valid'):
        return None
    t = np.asarray(entry['t'], dtype=np.float64).reshape(3)
    if 'R' in entry:
        R = np.asarray(entry['R'], dtype=np.float64).reshape(3, 3)
    elif 'q_wxyz' in entry:
        R = quat_to_R(entry['q_wxyz'])
    else:
        raise ValueError('pose entry has neither R nor q_wxyz')
    return R, t


def load_luma(path, W, H):
    a = np.fromfile(path, dtype=np.uint8)
    if a.size != W * H:
        raise ValueError(f'{path}: expected {W * H} bytes ({W}x{H}), got {a.size}')
    return a.reshape(H, W)


def project_and_draw(views, pred_head_he, controllers, frame_idx, out_path):
    from PIL import Image, ImageDraw
    p_head_cm = np.asarray(pred_head_he, dtype=np.float64) * 100.0
    ctrl_cm = {}
    for k, v in (controllers or {}).items():
        if v is not None:
            ctrl_cm[k] = (np.asarray(v, dtype=np.float64) @ G.T) * 100.0
    imgs = {}
    for name in C.CAM_ORDER:
        im = Image.fromarray(views[name]).convert('RGB')
        dr = ImageDraw.Draw(im)
        cam = Q.CAMERAS[name]
        W, H = cam['target_size']
        u, v, Z = Q.project_head(cam, p_head_cm, 'target')
        uv = np.stack([u, v], axis=1)
        ok = (Z > 1e-4) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        for a, b in BONES:
            ia, ib = JOINT_NAMES.index(a), JOINT_NAMES.index(b)
            if ok[ia] and ok[ib]:
                dr.line([tuple(uv[ia]), tuple(uv[ib])], fill=(60, 200, 255), width=2)
        for j, namej in enumerate(JOINT_NAMES):
            if not ok[j]:
                continue
            x, y = float(u[j]), float(v[j])
            r = 4 if namej.endswith('wrist') else 3
            col = (255, 80, 80) if namej.endswith('wrist') else (255, 220, 60)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(0, 0, 0))
        for side, p_cm in ctrl_cm.items():
            uc, vc, zc = Q.project_head(cam, p_cm.reshape(1, 3), 'target')
            if zc[0] > 1e-4 and 0 <= uc[0] <= W - 1 and 0 <= vc[0] <= H - 1:
                x, y = float(uc[0]), float(vc[0])
                col = (80, 255, 120) if side == 'left' else (255, 140, 40)
                dr.ellipse([x - 5, y - 5, x + 5, y + 5], outline=col, width=2)
                dr.text((x + 7, y - 5), side[0].upper(), fill=col)
        dr.text((6, 6), f'frame {frame_idx} {name}', fill=(255, 255, 255))
        imgs[name] = im
    # 2x2 montage: top row side views, bottom row front views.
    rows = [('side_left', 'side_right'), ('front_left', 'front_right')]
    w = max(imgs[a].width + imgs[b].width for a, b in rows)
    h = sum(max(imgs[a].height, imgs[b].height) for a, b in rows)
    mont = Image.new('RGB', (w, h), (0, 0, 0))
    y = 0
    for a, b in rows:
        mont.paste(imgs[a], (0, y))
        mont.paste(imgs[b], (imgs[a].width, y))
        y += max(imgs[a].height, imgs[b].height)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    mont.save(out_path)


def main():
    ap = argparse.ArgumentParser(description='Run body encoder+LSTM reference on a fht_psvr2_capture directory.')
    ap.add_argument('capture_dir', help='directory written by fht_psvr2_capture')
    ap.add_argument('--calib', default=None, help='PSVR2 calibration JSON (default local model dir / FHT_PSVR2_CALIB)')
    ap.add_argument('--quest3-layout', default=None, help='fitted Quest 3 camera layout JSON (default local model dir / FHT_QUEST3_LAYOUT)')
    ap.add_argument('--quant-lib', default=None, help='optional libencquant.so path; none = NumPy')
    ap.add_argument('--encoder-ctx', default=None, help='delegate_encoder_V81_d0.ctx path')
    ap.add_argument('--lstm-wrap', default=None, help='wrapped_module___loweredModule__.bin path')
    ap.add_argument('--lstm-ctx', default=None, help='delegate_lstm_V81_d0.ctx path')
    ap.add_argument('--start-frame', type=int, default=0, help='skip saved frames before this index')
    ap.add_argument('--max-frames', type=int, default=0, help='process at most N saved frames (0 = all)')
    ap.add_argument('--gate-order', default='ofig',
                    help='gate slice order permutation of ifog (default ofig; firmware is ifog)')
    ap.add_argument('--swap-state', action='store_true',
                    help='swap hidden/cell feedback (next hidden=T10, next cell=T21)')
    ap.add_argument('--out', default=None, help='write results JSON')
    ap.add_argument('--csv', default=None, help='write keypoints CSV')
    ap.add_argument('--overlays', default=None, help='directory for 2x2 projected overlay PNGs')
    ap.add_argument('--overlay-every', type=int, default=1, help='save overlay every N processed frames (default 1)')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    cap = args.capture_dir
    meta_path = os.path.join(cap, 'capture_meta.json')
    cap_meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    manifest = []
    with open(os.path.join(cap, 'manifest.jsonl')) as fp:
        for line in fp:
            line = line.strip()
            if line:
                manifest.append(json.loads(line))
    if not manifest:
        raise SystemExit('manifest.jsonl is empty')

    if args.calib:
        P.load_calibration(args.calib)
    else:
        P.load_calibration()
    if args.quest3_layout:
        Q.load_layout(args.quest3_layout)
    else:
        Q.load_layout()
    cap_cal = (cap_meta.get('calibration') or {}) if isinstance(cap_meta, dict) else {}
    if cap_cal.get('loaded'):
        for cid in (0, 1):
            cc = cap_cal.get(f'cam{cid}')
            if not cc or cid not in P.CAM:
                continue
            pc = P.CAM[cid]
            if (abs(float(cc.get('fx', pc['fx'])) - pc['fx']) > 0.01 * max(1.0, abs(pc['fx'])) or
                    abs(float(cc.get('fy', pc['fy'])) - pc['fy']) > 0.01 * max(1.0, abs(pc['fy'])) or
                    abs(float(cc.get('cx', pc['cx'])) - pc['cx']) > 5.0 or
                    abs(float(cc.get('cy', pc['cy'])) - pc['cy']) > 5.0):
                print(f'warning: capture_meta calibration cam{cid} differs from loaded calibration; '
                      f'use --calib matching this headset for accurate crops/overlays', file=sys.stderr)

    entries = manifest[args.start_frame:]
    if args.max_frames > 0:
        entries = entries[:args.max_frames]
    if not entries:
        raise SystemExit('no frames selected')

    remaps = {name: C.make_crop_map(C.CAM_SRC[name], Q.CAMERAS[name]) for name in C.CAM_ORDER}
    runner = EncRunner(inputs=None, libpath=args.quant_lib, ctx_path=args.encoder_ctx)
    model = DelegateLstm(args.lstm_wrap, args.lstm_ctx, gate_order=args.gate_order)
    hid = np.zeros(256, dtype=np.float32)
    cell = np.zeros(256, dtype=np.float32)
    history = []  # last up to 3 (feat, extra) in chronological order
    last_head = None
    head_was_previous = False
    results = []
    csv_rows = []
    t_start = time.time()

    for local_i, ent in enumerate(entries):
        frame_no = int(ent.get('frame', args.start_frame + local_i))
        ts_ns = int(ent.get('timestamp_ns', 0))
        W = int(ent.get('width', P.W))
        H = int(ent.get('height', P.H))
        cam0 = load_luma(os.path.join(cap, ent.get('cam0_file', f'frame_{frame_no:06d}_cam0.gray')), W, H)
        cam1 = load_luma(os.path.join(cap, ent.get('cam1_file', f'frame_{frame_no:06d}_cam1.gray')), W, H)
        if (W, H) != (P.W, P.H):
            raise ValueError(f'capture image size {W}x{H} != calibration image size {P.W}x{P.H}')

        views = {}
        for name in C.CAM_ORDER:
            src = C.CAM_SRC[name]
            luma, _valid = C.apply_crop_map(cam0 if src == 0 else cam1, remaps[name])
            views[name] = luma
        small = np.stack([views['side_left'], views['side_right']], axis=0)[:, None, :, :].astype(np.uint8)
        big = np.stack([views['front_left'], views['front_right']], axis=0)[:, None, :, :].astype(np.uint8)
        if small.shape != (2, 1, 480, 640) or big.shape != (2, 1, 512, 640):
            raise ValueError(f'unexpected Quest 3 crop shapes {small.shape} {big.shape}')

        runner.inputs = [np.ascontiguousarray(small), np.ascontiguousarray(big)]
        runner.done = 0
        runner.run(verbose=False)
        feat = runner.final_output().reshape(-1).astype(np.float32)
        if feat.size != 3000:
            raise ValueError(f'expected 3000 encoder features, got {feat.size}')

        head = parse_pose(ent.get('head'))
        if head is not None:
            last_head = head
            head_was_previous = False
        else:
            head = last_head
            head_was_previous = True
        if head is None:
            if not args.quiet:
                print(f'frame {frame_no}: no valid head pose yet, skipping')
            continue
        R_hw, t_hw = head
        Rphys = G @ R_hw @ G
        extra = make_extra(Rphys)
        history.append((feat, extra))
        if len(history) > 3:
            history.pop(0)
        window = list(history)
        while len(window) < 3:
            window.insert(0, window[0])
        features = np.zeros((3, 3012), dtype=np.float32)
        for k, (fj, ej) in enumerate(window):
            features[k, :3000] = fj
            features[k, 3000:] = ej
        T20, T21, T10, _dbg = model.forward(features, hid, cell)
        pred = T20.reshape(14, 3).astype(np.float64)
        if args.swap_state:
            hid, cell = T10, T21
        else:
            hid, cell = T21, T10
        pred_world = t_hw[None, :] + pred @ G.T
        pred_head_he = pred @ Rphys
        pred_head_hx = pred_head_he @ G

        controllers = {}
        for side, key in [('left', 'left_controller'), ('right', 'right_controller')]:
            cp = parse_pose(ent.get(key))
            if cp is None:
                controllers[side] = None
            else:
                Rc, tc = cp
                controllers[side] = {
                    'head_local': (R_hw.T @ (tc - t_hw)).tolist(),
                    'world': tc.tolist(),
                }

        entry = {
            'frame': frame_no,
            'timestamp_ns': ts_ns,
            'head_valid': not head_was_previous,
            'head_pose_from_previous_frame': head_was_previous,
            'head_R_world_from_local': R_hw.tolist(),
            'head_t_world': t_hw.tolist(),
            'keypoints': pred.tolist(),
            'keypoints_head': pred_head_he.tolist(),
            'keypoints_head_hx': pred_head_hx.tolist(),
            'keypoints_world': pred_world.tolist(),
            'controllers': controllers,
        }
        results.append(entry)
        for j, n in enumerate(JOINT_NAMES):
            csv_rows.append([frame_no, ts_ns, n] +
                            [f'{v:.6f}' for v in pred[j]] +
                            [f'{v:.6f}' for v in pred_head_he[j]] +
                            [f'{v:.6f}' for v in pred_world[j]])

        if args.overlays and (local_i % max(1, args.overlay_every) == 0):
            ctrl_local = {k: (v['head_local'] if v is not None else None) for k, v in controllers.items()}
            project_and_draw(views, pred_head_he, ctrl_local, frame_no, os.path.join(args.overlays, f'frame_{frame_no:06d}_overlay.png'))

        if not args.quiet:
            extra_s = f' (head from previous)' if head_was_previous else ''
            print(f'frame {frame_no:4d} t={ts_ns * 1e-9:8.3f}s{extra_s} '
                  f'wristL={pred[4,0]:+.3f},{pred[4,1]:+.3f},{pred[4,2]:+.3f} '
                  f'wristR={pred[8,0]:+.3f},{pred[8,1]:+.3f},{pred[8,2]:+.3f}')

    out = {
        'format': 1,
        'capture_dir': os.path.abspath(cap),
        'capture_meta': cap_meta,
        'calibration': getattr(P, 'CALIB_PATH', None),
        'quest3_layout': getattr(Q, 'LAYOUT_PATH', None) or getattr(Q, 'DEFAULT_LAYOUT', None),
        'pipeline': 'psvr2_to_quest3 crop -> delegate_encoder_V81 -> delegate_lstm_V81 (1 update per saved frame)',
        'gate_order': args.gate_order,
        'swap_state': bool(args.swap_state),
        'keypoint_frame': 'model_world_head_mounted',
        'notes': 'keypoints are head-mounted model-world-aligned metres (model head frame H_e: +x left, +y up, +z forward, origin at headset); keypoints_head = Rphys.T @ keypoints in H_e head-local axes; keypoints_head_hx = G @ keypoints_head in OpenXR H_x axes (+x right, +y up, +z back); keypoints_world = t_head + G @ keypoints in OpenVR standing world. Rphys = G @ R_hw @ G. LSTM initial hidden/cell = 0; initial 3-frame windows pad by repeating the earliest frame; recurrence rate equals saved capture frame rate (not device-verified).',
        'joint_names': JOINT_NAMES,
        'frames_processed': len(results),
        'elapsed_s': round(time.time() - t_start, 3),
        'frames': results,
    }
    if args.out:
        with open(args.out, 'w') as fp:
            json.dump(out, fp, indent=1)
        if not args.quiet:
            print('wrote', args.out)
    if args.csv:
        with open(args.csv, 'w') as fp:
            fp.write('frame,timestamp_ns,joint,model_x,model_y,model_z,head_x,head_y,head_z,world_x,world_y,world_z\n')
            for row in csv_rows:
                fp.write(','.join(str(v) for v in row) + '\n')
        if not args.quiet:
            print('wrote', args.csv)
    if not args.quiet:
        print(f'processed {len(results)} frames in {out["elapsed_s"]:.1f}s')


if __name__ == '__main__':
    main()
