#!/usr/bin/env python3
"""Live PSVR2 camera -> virtual body trackers reference driver.

Connects to `fht_psvr2_live` over TCP (default 127.0.0.1:27873), crops each
PSVR2 frame pair into the Quest 3 four-camera layout, runs delegate_encoder_V81
in a worker pool (single-threaded per worker), runs the 3-frame delegate_lstm_V81
recurrence in order, and sends eight virtual GenericTracker poses over UDP
127.0.0.1:27872 to the `fht_trackers` SteamVR driver.

Default full-body path: the 14 camera-model keypoints (head-mounted
model-world-aligned metres) are converted to 9 upper-body IOBT joint rows (head from the HMD, shoulders/arms/
forearms from camera keypoints, wrists from tracked controllers when the bridge
sends header v2 controller poses, otherwise camera wrists) and streamed to
`fht_body3pt --replay /dev/stdin --fk-csv /dev/stdout` running body_iobt.ufb3.
Its skeleton FK gives all eight virtual trackers including moving feet/knees:
Waist=b_root, Chest=b_spine3, feet/knees=b_l_foot/b_r_foot/b_l_leg/b_r_leg,
elbows=b_l_forearm/b_r_forearm. `--no-iobt` falls back to the direct camera
keypoint mapping (Waist=b_spine0, Chest=b_spine3, elbows=b_*_forearm, static
feet/knees below the waist). `--smooth` adds optional EMA position smoothing.
Run while SteamVR + PSVR2 Toolkit + fht_trackers driver are active. The Python
encoder is a reference, not a real-time C++ runtime: use several workers
(default 8) for roughly 10-15 Hz updates.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse
import collections
import math
import multiprocessing as mp
import queue
import shutil
import socket
import struct
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psvr2_model as P
import quest3_model as Q
import psvr2_to_quest3 as C
from body_camera_ref import JOINT_NAMES, make_extra
from ref_dlstm import DelegateLstm

_REMAPS = None

G = np.diag([-1.0, 1.0, -1.0])
CANONICAL = np.diag([-1.0, 1.0, -1.0])
HEADER_FMT = '<IIIIIqII9f3f4f3f'
HEADER_SIZE = struct.calcsize(HEADER_FMT)
HEADER_FMT_V2 = HEADER_FMT + '2I18f6f'
HEADER_SIZE_V2 = struct.calcsize(HEADER_FMT_V2)
STREAM_MAGIC = 0x4C535446
STREAM_VERSION = 1
STREAM_VERSION_V2 = 2
TRACKER_MAGIC = 0x54424654
TRACKER_PORT = 27872
TRACKER_COUNT = 8


def quat_normalize(q):
    n = math.sqrt(sum(float(v) * float(v) for v in q))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(float(v) / n for v in q)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def quat_rotate(q, v):
    w, x, y, z = q
    ux, uy, uz = x, y, z
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx = 2.0 * (uy * vz - uz * vy)
    ty = 2.0 * (uz * vx - ux * vz)
    tz = 2.0 * (ux * vy - uy * vx)
    return (vx + w * tx + (uy * tz - uz * ty),
            vy + w * ty + (uz * tx - ux * tz),
            vz + w * tz + (ux * ty - uy * tx))


def quat_from_matrix(R):
    R = np.asarray(R, dtype=np.float64)
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
    return quat_normalize(q)


def worker_main(in_q, out_q, ready_q, cfg):
    try:
        from ref_encoder import EncRunner
        if _REMAPS is None:
            raise RuntimeError('crop remaps were not built before forking workers')
        remaps = _REMAPS
        enc = EncRunner(inputs=None, libpath=cfg['quant_lib'], ctx_path=cfg['encoder_ctx'])
        ready_q.put(True)
    except Exception as e:  # noqa: BLE001
        ready_q.put(f'worker init error: {e!r}')
        return
    while True:
        item = in_q.get()
        if item is None:
            break
        try:
            seq, w, h, cam0_bytes, cam1_bytes = item
            l0 = np.frombuffer(cam0_bytes, dtype=np.uint8).reshape(h, w)
            l1 = np.frombuffer(cam1_bytes, dtype=np.uint8).reshape(h, w)
            views = {}
            for name in C.CAM_ORDER:
                src = C.CAM_SRC[name]
                views[name], _ = C.apply_crop_map(l0 if src == 0 else l1, remaps[name])
            small = np.stack([views['side_left'], views['side_right']], 0)[:, None, :, :].astype(np.uint8)
            big = np.stack([views['front_left'], views['front_right']], 0)[:, None, :, :].astype(np.uint8)
            enc.inputs = [np.ascontiguousarray(small), np.ascontiguousarray(big)]
            enc.done = 0
            enc.run(verbose=False)
            feat = enc.final_output().reshape(-1).astype(np.float32)
            if feat.size != 3000:
                raise ValueError(f'expected 3000 features, got {feat.size}')
            out_q.put((seq, feat.tobytes(), None))
        except Exception as e:  # noqa: BLE001
            out_q.put((item[0] if item else -1, None, repr(e)))


class FrameReader:
    def __init__(self, sock, width, height):
        self.sock = sock
        self.width = width
        self.height = height
        self.buf = bytearray()
        self.eof = False

    def read_message(self):
        if self.eof:
            return None
        while True:
            try:
                chunk = self.sock.recv(65536)
            except BlockingIOError:
                break
            if not chunk:
                self.eof = True
                break
            self.buf.extend(chunk)
        if len(self.buf) < 20:
            return None
        magic, version, seq, w, h = struct.unpack_from('<IIIII', self.buf, 0)
        if magic != STREAM_MAGIC or version not in (STREAM_VERSION, STREAM_VERSION_V2):
            raise RuntimeError(f'bad stream header magic/version {magic:#x}/{version}')
        if w != self.width or h != self.height:
            raise RuntimeError(f'stream size {w}x{h} != calibration {self.width}x{self.height}')
        hdr_size = HEADER_SIZE if version == STREAM_VERSION else HEADER_SIZE_V2
        total = hdr_size + 2 * w * h
        if len(self.buf) < total:
            return None
        msg = bytes(self.buf[:total])
        del self.buf[:total]
        return msg, hdr_size, version


def make_tracker_packet(seq, positions_standing, q_stand, q_rs, t_rs):
    # Convert each Standing pose to RawAndUncalibrated for the server driver.
    body = bytearray()
    for pos, qs in zip(positions_standing, q_stand):
        q_raw = quat_normalize(quat_mul(q_rs, qs))
        p_raw = quat_rotate(q_rs, pos)
        p_raw = (p_raw[0] + t_rs[0], p_raw[1] + t_rs[1], p_raw[2] + t_rs[2])
        body.extend(struct.pack('<7f', p_raw[0], p_raw[1], p_raw[2], q_raw[0], q_raw[1], q_raw[2], q_raw[3]))
    time_us = int(time.monotonic() * 1e6) & 0xFFFFFFFFFFFFFFFF
    return struct.pack('<IIQ', TRACKER_MAGIC, seq & 0xFFFFFFFF, time_us) + bytes(body)


def build_tracker_poses(pred_model_world, head_R, head_t):
    pred_world = head_t[None, :] + pred_model_world @ G.T
    right = head_R[:, 0].copy()
    right[1] = 0.0
    n = float(np.linalg.norm(right))
    right = right / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
    waist = pred_world[10]   # b_spine0
    chest = pred_world[13]   # b_spine3
    lelbow = pred_world[3]   # b_l_forearm
    relbow = pred_world[7]   # b_r_forearm
    foot_y = 0.04
    lfoot = np.array([waist[0] - 0.10 * right[0], foot_y, waist[2] - 0.10 * right[2]])
    rfoot = np.array([waist[0] + 0.10 * right[0], foot_y, waist[2] + 0.10 * right[2]])
    lknee = 0.5 * (waist + lfoot)
    rknee = 0.5 * (waist + rfoot)
    positions = [waist, chest, lfoot, rfoot, lknee, rknee, lelbow, relbow]
    q_stand = quat_from_matrix(head_R @ CANONICAL)
    return positions, [q_stand] * TRACKER_COUNT


# --- FBS_IOBT full-body feature builder (head + camera upper body + optional controllers) ---
HEAD_PRE = G
WRIST_PRE = np.array([[-1.0, 0.0, 0.0], [0.0, 0.62932039, -0.77714596], [0.0, -0.77714596, -0.62932039]])
HEAD_Q = np.array([-0.5, 0.5, 0.5, 0.5])
HEAD_T = np.array([8.5955, 7.063, 0.0])
RIGHT_Q = np.array([0.5, 0.5, -0.5, -0.5])
RIGHT_T = np.array([-10.0, -5.0, 3.0])
LEFT_Q = np.array([-0.5, 0.5, -0.5, 0.5])
LEFT_T = np.array([10.0, 5.0, -3.0])


def _quat_from_R(R):
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s])
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = np.array([(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s])
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = np.array([(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s])
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = np.array([(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s])
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def _quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_rotate(q, v):
    u = np.asarray(q[1:], dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(u, v)
    return v + t * q[0] + np.cross(u, t)


def _quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _joint_feature(t_cm, q):
    R = _quat_to_R(q)
    return np.array([t_cm[0], t_cm[1], t_cm[2], R[0, 0], R[0, 1], R[0, 2], R[1, 0], R[1, 1], R[1, 2]],
                    dtype=np.float32)


def _pose_feature(R, t, local_pre, q_s, t_s):
    r = np.asarray(R, dtype=np.float64) @ local_pre
    q_in = _quat_from_R(r)
    n2 = float(np.dot(q_s, q_s))
    q_out = _quat_mul(q_in, _quat_conj(q_s) / n2)
    t_out = np.asarray(t, dtype=np.float64) * 100.0 - _quat_rotate(q_out, t_s)
    return _joint_feature(t_out, q_out), t_out


def build_iobt_feature(pred_model_world, head_R, head_t, controllers=None):
    """81-float FBS_IOBT row: head from HMD, upper-body joints from camera keypoints,
    wrists from tracked controllers when available (otherwise camera wrists)."""
    head_feat, _ = _pose_feature(head_R, head_t, HEAD_PRE, HEAD_Q, HEAD_T)
    feat = np.zeros(81, dtype=np.float32)
    feat[0:9] = head_feat
    world_cm = (np.asarray(head_t, dtype=np.float64)[None, :] +
                np.asarray(pred_model_world, dtype=np.float64) @ G.T) * 100.0
    # IOBT order: head, r_shoulder/arm/forearm/wrist, l_shoulder/arm/forearm/wrist
    cam_map = [None, 5, 6, 7, None, 1, 2, 3, None]
    ident = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    for ji, ci in enumerate(cam_map):
        if ci is None:
            continue
        feat[ji * 9:ji * 9 + 3] = world_cm[ci]
        feat[ji * 9 + 3:ji * 9 + 9] = ident
    for side, ji, ci, q_s, t_s in ((1, 4, 8, RIGHT_Q, RIGHT_T), (0, 8, 4, LEFT_Q, LEFT_T)):
        ctl = controllers[side] if controllers is not None else None
        if ctl is not None:
            cfeat, _ = _pose_feature(ctl[0], ctl[1], WRIST_PRE, q_s, t_s)
            feat[ji * 9:ji * 9 + 9] = cfeat
        else:
            feat[ji * 9:ji * 9 + 3] = world_cm[ci]
            feat[ji * 9 + 3:ji * 9 + 9] = ident
    return feat


class Body3PTStream:
    def __init__(self, bin_path, model_path, repeat=3, fps=30):
        cmd = [bin_path, '--model', model_path, '--replay', '/dev/stdin', '--fk-csv', '/dev/stdout',
               '--stride', '1', '--fps', str(fps)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=0)
        self.repeat = max(1, int(repeat))
        hdr = self.proc.stdout.readline().decode().strip()
        if not hdr.startswith('t,'):
            raise RuntimeError(f'body3pt stream did not start: {hdr[:80]!r}')

    def infer(self, feat81):
        payload = np.ascontiguousarray(feat81, dtype='<f4').tobytes()
        line = None
        for _ in range(self.repeat):
            try:
                self.proc.stdin.write(payload)
                self.proc.stdin.flush()
                raw = self.proc.stdout.readline()
            except (BrokenPipeError, OSError) as e:
                raise RuntimeError(f'body3pt stream write failed: {e}')
            if not raw:
                raise RuntimeError('body3pt stream closed')
            line = raw.decode().strip()
        vals = [float(x) for x in line.split(',')]
        if len(vals) != 1 + TRACKER_COUNT * 7:
            raise RuntimeError(f'bad body3pt FK row: {line[:80]!r}')
        arr = np.asarray(vals[1:], dtype=np.float64).reshape(TRACKER_COUNT, 7)
        positions = [arr[i, :3].copy() for i in range(TRACKER_COUNT)]
        quats = [quat_normalize(arr[i, 3:7]) for i in range(TRACKER_COUNT)]
        return positions, quats

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=1.0)
        except Exception:
            self.proc.kill()


def main():
    ap = argparse.ArgumentParser(description='Live PSVR2 camera -> virtual body trackers reference driver.')
    ap.add_argument('--host', default='127.0.0.1', help='fht_psvr2_live host (default 127.0.0.1)')
    ap.add_argument('--port', type=int, default=27873, help='fht_psvr2_live TCP port (default 27873)')
    ap.add_argument('--tracker-port', type=int, default=TRACKER_PORT, help='virtual tracker UDP port (default 27872)')
    ap.add_argument('--workers', type=int, default=8, help='encoder worker processes (default 8)')
    ap.add_argument('--calib', default=None, help='PSVR2 calibration JSON')
    ap.add_argument('--quest3-layout', default=None, help='fitted Quest 3 layout JSON')
    ap.add_argument('--quant-lib', default=None, help='optional libencquant.so path')
    ap.add_argument('--encoder-ctx', default=None, help='delegate_encoder_V81_d0.ctx path')
    ap.add_argument('--lstm-wrap', default=None, help='wrapped_module___loweredModule__.bin path')
    ap.add_argument('--lstm-ctx', default=None, help='delegate_lstm_V81_d0.ctx path')
    ap.add_argument('--gate-order', default='ofig',
                    help='gate slice order permutation of ifog (default ofig; firmware is ifog)')
    ap.add_argument('--swap-state', action='store_true',
                    help='swap hidden/cell feedback (next hidden=T10, next cell=T21)')
    ap.add_argument('--smooth', type=float, default=1.0, help='EMA factor 0..1 for tracker positions (1=off)')
    ap.add_argument('--seconds', type=float, default=0.0, help='stop after N seconds (0 = until Ctrl+C)')
    ap.add_argument('--print-every', type=float, default=1.0, help='status print interval seconds (0 = every frame)')
    ap.add_argument('--body3pt-bin', default=os.environ.get('FHT_BODY3PT_BIN', 'fht_body3pt'),
                    help='fht_body3pt binary for full-body IOBT FK (default: FHT_BODY3PT_BIN or PATH)')
    ap.add_argument('--body-model', default=os.path.expanduser(
        '~/.local/share/frame-hand-tracking/models/body3pt/body_iobt.ufb3'),
        help='FBS_IOBT .ufb3 model for full-body virtual trackers')
    ap.add_argument('--no-iobt', action='store_true', help='use direct camera keypoint mapping + static legs instead of IOBT FK')
    ap.add_argument('--iobt-repeat', type=int, default=3, help='repeat each camera feature frame N times into the 30 Hz IOBT window')
    args = ap.parse_args()

    if args.calib:
        P.load_calibration(args.calib)
    else:
        P.load_calibration()
    if args.quest3_layout:
        Q.load_layout(args.quest3_layout)
    else:
        Q.load_layout()
    W, H = P.W, P.H
    model = DelegateLstm(args.lstm_wrap, args.lstm_ctx, gate_order=args.gate_order)
    print(f'LSTM gate_order={args.gate_order} swap_state={bool(args.swap_state)}', flush=True)
    body_stream = None
    if not args.no_iobt:
        bin_path = args.body3pt_bin
        if os.path.sep not in bin_path:
            bin_path = shutil.which(bin_path) or bin_path
        if os.path.exists(bin_path) and os.path.exists(args.body_model):
            try:
                body_stream = Body3PTStream(bin_path, args.body_model, repeat=args.iobt_repeat, fps=30)
                print(f'IOBT full-body stream ready: {bin_path} ({args.body_model})', flush=True)
            except Exception as e:  # noqa: BLE001
                print(f'IOBT body model unavailable ({e}); falling back to direct camera keypoints', file=sys.stderr, flush=True)
        else:
            print(f'IOBT body model not found (bin={bin_path}, model={args.body_model}); using direct camera keypoints',
                  file=sys.stderr, flush=True)
    print('building Quest 3 crop remaps...', flush=True)
    global _REMAPS
    _REMAPS = {name: C.make_crop_map(C.CAM_SRC[name], Q.CAMERAS[name]) for name in C.CAM_ORDER}

    ctx = mp.get_context('fork')
    in_q = ctx.Queue(maxsize=max(2, args.workers * 2))
    out_q = ctx.Queue()
    ready_q = ctx.Queue()
    cfg = dict(calib=args.calib, layout=args.quest3_layout, quant_lib=args.quant_lib, encoder_ctx=args.encoder_ctx)
    workers = [ctx.Process(target=worker_main, args=(in_q, out_q, ready_q, cfg), daemon=True)
               for _ in range(max(1, args.workers))]
    for p in workers:
        p.start()
    print(f'starting {len(workers)} encoder worker(s)...', flush=True)
    for _ in workers:
        msg = ready_q.get()
        if msg is not True:
            print(msg, file=sys.stderr, flush=True)
            for p in workers:
                p.terminate()
            return 1
    print(f'workers ready; connecting to {args.host}:{args.port}', flush=True)

    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tcp = None
    while tcp is None:
        try:
            tcp = socket.create_connection((args.host, args.port), timeout=5.0)
            tcp.setblocking(False)
        except OSError as e:
            print(f'waiting for fht_psvr2_live on {args.host}:{args.port} ({e})...', flush=True)
            time.sleep(0.5)
    print('connected; streaming trackers', flush=True)
    reader = FrameReader(tcp, W, H)

    hid = np.zeros(256, dtype=np.float32)
    cell = np.zeros(256, dtype=np.float32)
    history = []
    order = collections.deque()
    meta = {}
    feats = {}
    prev_positions = None
    packet_seq = 0
    processed = 0
    dropped = 0
    t0 = time.monotonic()
    last_print = t0
    start_wall = time.monotonic()
    last_ts = None
    warned_pose = False
    warned_drop = False
    def drain_results():
        nonlocal hid, cell, packet_seq, processed, last_print, prev_positions, last_ts, body_stream
        while True:
            try:
                rseq, fbytes, err = out_q.get_nowait()
            except queue.Empty:
                break
            if err is not None:
                raise RuntimeError(f'worker error on frame {rseq}: {err}')
            feats[rseq] = np.frombuffer(fbytes, dtype=np.float32).reshape(-1).copy()
        while order and order[0] in feats:
            s = order.popleft()
            feat = feats.pop(s)
            ts_ns, head_R, head_t, q_rs, t_rs, extra, controllers = meta.pop(s)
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
            if body_stream is not None:
                try:
                    feat81 = build_iobt_feature(pred, head_R, head_t, controllers)
                    positions, q_stand = body_stream.infer(feat81)
                except Exception as e:  # noqa: BLE001
                    print(f'IOBT stream error ({e}); disabling IOBT', file=sys.stderr, flush=True)
                    body_stream.close()
                    body_stream = None
                    positions, q_stand = build_tracker_poses(pred, head_R, head_t)
            else:
                positions, q_stand = build_tracker_poses(pred, head_R, head_t)
            pos_arr = np.stack(positions, axis=0)
            if prev_positions is not None and 0.0 < args.smooth < 1.0:
                pos_arr = args.smooth * pos_arr + (1.0 - args.smooth) * prev_positions
            prev_positions = pos_arr.copy()
            pkt = make_tracker_packet(packet_seq, pos_arr, q_stand, q_rs, t_rs)
            udp.sendto(pkt, ('127.0.0.1', args.tracker_port))
            packet_seq += 1
            processed += 1
            now = time.monotonic()
            if args.print_every <= 0 or now - last_print >= args.print_every:
                last_print = now
                fps = processed / max(1e-6, now - t0)
                print(f'frame {s:5d} t={ts_ns * 1e-9:8.2f}s processed={processed} '
                      f'drops={dropped} rate={fps:4.1f}Hz waist=({pos_arr[0,0]:+.2f},{pos_arr[0,1]:+.2f},{pos_arr[0,2]:+.2f}) '
                      f'elbowL=({pos_arr[6,0]:+.2f},{pos_arr[6,1]:+.2f},{pos_arr[6,2]:+.2f}) '
                      f'elbowR=({pos_arr[7,0]:+.2f},{pos_arr[7,1]:+.2f},{pos_arr[7,2]:+.2f})', flush=True)
            last_ts = ts_ns

    try:
        while args.seconds <= 0 or time.monotonic() - start_wall < args.seconds:
            drain_results()
            item = reader.read_message()
            if item is None:
                if reader.eof:
                    raise EOFError('bridge closed connection')
                time.sleep(0.005)
                continue
            msg, hdr_size, version = item
            fmt = HEADER_FMT if version == STREAM_VERSION else HEADER_FMT_V2
            vals = struct.unpack_from(fmt, msg, 0)
            magic, version, seq, w, h, ts_ns, head_valid, raw_valid = vals[:8]
            rest = vals[8:]
            head_R = np.asarray(rest[0:9], dtype=np.float64).reshape(3, 3)
            head_t = np.asarray(rest[9:12], dtype=np.float64)
            q_rs = quat_normalize(rest[12:16])
            t_rs = tuple(float(v) for v in rest[16:19])
            controllers = None
            if version == STREAM_VERSION_V2:
                cv = vals[27:29]
                cr = vals[29:47]
                ct = vals[47:53]
                left = (np.asarray(cr[0:9], dtype=np.float64).reshape(3, 3), np.asarray(ct[0:3], dtype=np.float64)) if cv[0] else None
                right = (np.asarray(cr[9:18], dtype=np.float64).reshape(3, 3), np.asarray(ct[3:6], dtype=np.float64)) if cv[1] else None
                controllers = (left, right)
            cam0 = msg[hdr_size:hdr_size + W * H]
            cam1 = msg[hdr_size + W * H:hdr_size + 2 * W * H]
            if not head_valid or not raw_valid:
                if not warned_pose:
                    warned_pose = True
                    print('waiting for valid OpenVR head/raw pose; skipping invalid frames', file=sys.stderr, flush=True)
                continue
            extra = make_extra(G @ head_R @ G)
            meta[seq] = (ts_ns, head_R, head_t, q_rs, t_rs, extra, controllers)
            order.append(seq)
            try:
                in_q.put_nowait((seq, w, h, cam0, cam1))
            except queue.Full:
                order.pop()
                meta.pop(seq, None)
                dropped += 1
                if not warned_drop:
                    warned_drop = True
                    print('encoder queue full; dropping new frames until workers catch up', file=sys.stderr, flush=True)
                continue
    except (EOFError, ConnectionResetError, BrokenPipeError) as e:
        print(f'stream ended: {e}', file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print('interrupted', flush=True)
    finally:
        try:
            tcp.close()
        except Exception:
            pass
        for _ in workers:
            try:
                in_q.put_nowait(None)
            except Exception:
                pass
        for p in workers:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
        if body_stream is not None:
            body_stream.close()
        udp.close()
    print(f'done: processed {processed} frame(s), dropped {dropped}, packets {packet_seq}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
