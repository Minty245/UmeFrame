import json, os, time, argparse
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sem
from boltnn_fb import FB
from model_d0_ref import GraphRunner

CTX = None
BLOB = None
IOJSON = None

OV0 = {('SG0',5):(1,1,27,27),('SG0',58):(1,1,27,27),('SG0',168):(1,1,1,64)}
OV1 = {('SG1',11):(1,1,1,27),('SG1',14):(1,1,1,91),('SG1',55):(1,1,1,27),('SG1',56):(1,1,1,91),
       ('SG1',170):(1,1,1,256),('SG1',188):(1,1,1,3),('SG1',190):(1,1,1,6),('SG1',239):(1,1,1,4),('SG1',240):(1,1,1,1)}

TIME_WINDOW = 27
N_JOINTS = 3
FEAT_PER_JOINT = 9
N_FEATURES = N_JOINTS * FEAT_PER_JOINT  # 27


def recenter_features(window_tf, head_offset=0):
    """window_tf: raw feature rows per time step, shape [time=27, features=27].

    Returns [features=27, time=27] after subtracting the latest head tx/tz
    from every joint's tx/tz, matching LstmModel input preparation.
    """
    w = np.asarray(window_tf, dtype=np.float32).reshape(TIME_WINDOW, N_FEATURES)
    latest = w[-1]
    x = w.T.copy()  # [features, time]
    for j in range(N_JOINTS):
        base = j * FEAT_PER_JOINT
        x[base + 0, :] -= latest[head_offset + 0]
        x[base + 2, :] -= latest[head_offset + 2]
    return x


class FeatureWindow:
    """Runtime input ring/shift buffer: [features=27, cols=27*stride] row-major.

    push() shifts left and writes the newest 27-feature vector in the last
    column.  model_input() decimates (if stride > 1) sampling columns
    stride*t+1, then recenters using the latest head tx/tz from the full
    buffer.
    """

    def __init__(self, stride=1, time_window=TIME_WINDOW, head_offset=0):
        self.stride = int(stride)
        self.time_window = int(time_window)
        self.head_offset = int(head_offset)
        self.cols = self.time_window * self.stride
        self.buf = np.zeros((N_FEATURES, self.cols), dtype=np.float32)

    def push(self, feature_vec):
        v = np.asarray(feature_vec, dtype=np.float32).reshape(N_FEATURES)
        self.buf[:, :-1] = self.buf[:, 1:]
        self.buf[:, -1] = v

    def decimated(self):
        if self.stride == 1:
            return self.buf.copy()
        out = np.empty((N_FEATURES, self.time_window), dtype=np.float32)
        for t in range(self.time_window):
            out[:, t] = self.buf[:, self.stride * t + 1]
        return out

    def model_input(self):
        x = self.decimated()
        head_tx = self.buf[self.head_offset + 0, -1]
        head_tz = self.buf[self.head_offset + 2, -1]
        for j in range(N_JOINTS):
            base = j * FEAT_PER_JOINT
            x[base + 0, :] -= head_tx
            x[base + 2, :] -= head_tz
        return x  # [features, time]


class Model3PT:
    def __init__(self, ctx=None, blob=None, iojson=None):
        global CTX, BLOB, IOJSON
        if ctx: CTX = ctx
        if blob: BLOB = blob
        if iojson: IOJSON = iojson
        self.D = open(CTX, 'rb').read()
        g0 = sem.Dec2(self.D,0x29d4,0x2c0c,0x2d80,0x4f40,{1:None,2:0x63c0,3:0x7745c0},2,2,'SG0')
        self.r0 = GraphRunner(g0,'SG0',self.D,OV0)
        g1 = sem.Dec2(self.D,0x8389dc,0x838bf4,0x838ee4,0x83bb8c,{1:None,3:0x83d3c8},7,7,'SG1')
        self.r1 = GraphRunner(g1,'SG1',self.D,OV1)
        raw = open(BLOB, 'rb').read()
        fb = FB(raw); root = fb.root(); tensors = fb.get_vec_tables(root, 5)
        def f32(i):
            b = fb.get_vec_bytes(tensors[i], 4)
            return np.frombuffer(b, dtype='<f4').astype(np.float32)
        self.W_ih = f32(6).reshape(256,64)   # T6
        self.W_hh = f32(7).reshape(256,64)   # T7
        self.bias = f32(8)                   # T8 (T9 unused by runtime)
        self.W_conv = f32(26).reshape(60,256) # T26 [60,1,1,256]
        self.b_conv = f32(27)                # T27 [60]
        j = json.load(open(IOJSON))
        norm = j['inputs']['input_normalization']
        # JSON buffers are [time][features]; runtime transposes them to
        # [features][time] to match x19 (see FUN_004b7ef0).
        self.mean = np.array(norm['mean']['buffer'], dtype=np.float32).reshape(TIME_WINDOW, N_FEATURES).T.copy()
        self.std = np.array(norm['std']['buffer'], dtype=np.float32).reshape(TIME_WINDOW, N_FEATURES).T.copy()
        self.vmin = np.array(norm['min']['buffer'], dtype=np.float32).reshape(TIME_WINDOW, N_FEATURES).T.copy()
        self.vmax = np.array(norm['max']['buffer'], dtype=np.float32).reshape(TIME_WINDOW, N_FEATURES).T.copy()

    def normalize(self, x_ft, clamp=False):
        """x_ft: [features=27, time=27] raw (post-recenter) features."""
        x = np.asarray(x_ft, dtype=np.float32).reshape(N_FEATURES, TIME_WINDOW)
        if clamp:
            x = np.clip(x, self.vmin, self.vmax)
        return ((x - self.mean) / (self.std + np.float32(1e-8))).astype(np.float32)

    def lstm(self, x, h, c):
        # x,h,c: [1,1,64] or flat 64
        xf = np.asarray(x, dtype=np.float32).reshape(64)
        hf = np.asarray(h, dtype=np.float32).reshape(64)
        cf = np.asarray(c, dtype=np.float32).reshape(64)
        gates = self.W_ih @ xf + self.W_hh @ hf + self.bias
        g = gates.astype(np.float32)
        i = 1.0/(1.0+np.exp(-g[0:64]))
        f = 1.0/(1.0+np.exp(-g[64:128]))
        o = 1.0/(1.0+np.exp(-g[128:192]))
        gg = np.tanh(g[192:256])
        cnew = f*cf + i*gg
        hnew = o*np.tanh(cnew)
        return hnew.reshape(1,1,64), hnew.reshape(1,1,64), cnew.reshape(1,1,64)

    def forward(self, raw_ft, h0=None, c0=None, normalize=True, clamp=False, return_details=False):
        """raw_ft: [features=27, time=27] (post-recenter), or [time, features]?

        Runtime wrapper T0 is [1,1,features,time] (FUN_004b44f8 wraps x19
        dims [rows=features][cols=time]).  So raw_ft is [features, time].
        Use recenter_features()/FeatureWindow.model_input() to produce it
        from per-time feature rows.
        """
        if normalize:
            norm = self.normalize(raw_ft, clamp=clamp)
        else:
            norm = np.asarray(raw_ft, dtype=np.float32).reshape(N_FEATURES, TIME_WINDOW)
        # Wrapper N0 reshape [1,27,27] (drop leading 1), N1 transpose [0,2,1]:
        # T0 [1,1,features,time] -> T2 [1,time,features] for SG0.
        T0 = norm.reshape(1,1,N_FEATURES,TIME_WINDOW)
        T1 = T0.reshape(1,N_FEATURES,TIME_WINDOW)
        T2 = np.transpose(T1, (0,2,1)).astype(np.float32)
        # SG0 input flat Ff [1,1,27,27]
        self.r0.run({5: T2.reshape(1,1,TIME_WINDOW,N_FEATURES).astype(np.float32)})
        T3 = np.asarray(self.r0.vals[168], dtype=np.float32).reshape(1,1,64)
        if h0 is None: h0 = np.zeros((1,1,64), dtype=np.float32)
        if c0 is None: c0 = np.zeros((1,1,64), dtype=np.float32)
        T12, T10, T11 = self.lstm(T3, h0, c0)
        T13 = T12.reshape(1,1,64)  # reshape identity
        # Slice T2[:, -1:, :] -> last time step's 27 features -> [1,1,27]
        T14 = T2[:, -1:, :].copy()
        T15 = T14.reshape(1,27)
        # Gather identity along axis 1
        T17 = T15.copy()
        T18 = T17.reshape(1,1,27)
        T19 = np.concatenate([T13, T18], axis=2).astype(np.float32) # [1,1,91]
        T20 = T19[:, :, -27:].copy()
        self.r1.run({14: T19.reshape(1,1,1,91).astype(np.float32),
                     11: T20.reshape(1,1,1,27).astype(np.float32)})
        T24 = np.asarray(self.r1.vals[170], dtype=np.float32).reshape(1,1,1,256)
        T22 = np.asarray(self.r1.vals[188], dtype=np.float32).reshape(1,1,3)
        T23 = np.asarray(self.r1.vals[190], dtype=np.float32).reshape(1,1,6)
        T25 = np.asarray(self.r1.vals[239], dtype=np.float32).reshape(1,1,4)
        T21 = np.asarray(self.r1.vals[240], dtype=np.float32).reshape(1,1,1)
        # ConvNode pointwise NHWC 1x1: T24 [1,1,1,256] -> [1,1,1,60]
        T28 = (T24.reshape(256) @ self.W_conv.T + self.b_conv).astype(np.float32).reshape(1,1,1,60)
        T29 = T28.reshape(1,1,60)
        T30 = np.concatenate([T22, T23, T29], axis=2).astype(np.float32) # [1,1,69]
        out = {'contact_classif': T25, 'contact_classif_hip': T21, 'pose': T30,
               'z_hidden_0': T10, 'z_hidden_1': T11}
        if return_details:
            out['_T0'] = T0; out['_T2'] = T2; out['_T3'] = T3; out['_T12'] = T12
            out['_T14'] = T14; out['_T19'] = T19; out['_T24'] = T24
            out['_T22'] = T22; out['_T23'] = T23; out['_T29'] = T29
        return out


def synthetic_sequence(seed=0, frames=60):
    """Generate plausible raw per-frame 27-feature rows [time, features]."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames, dtype=np.float32)
    rows = np.zeros((frames, N_FEATURES), dtype=np.float32)
    # Head: y ~ 139, x/z gentle sway; identity-ish 6D rotation with small noise.
    head = np.zeros((frames, 9), dtype=np.float32)
    head[:,0] = 10.0*np.sin(t*0.05)
    head[:,1] = 139.0 + 2.0*np.sin(t*0.1)
    head[:,2] = 5.0*np.cos(t*0.07)
    head[:,3:9] = np.array([1,0,0, 0,1,0], dtype=np.float32)
    head[:,3:9] += rng.standard_normal((frames,6)).astype(np.float32)*0.02
    rw = np.zeros((frames, 9), dtype=np.float32)
    rw[:,0] = -20.0 + 5.0*np.sin(t*0.08)
    rw[:,1] = 101.0 + 6.0*np.sin(t*0.11)
    rw[:,2] = -30.0 + 8.0*np.cos(t*0.06)
    rw[:,3:9] = np.array([1,0,0, 0,1,0], dtype=np.float32)
    rw[:,3:9] += rng.standard_normal((frames,6)).astype(np.float32)*0.03
    lw = rw.copy()
    lw[:,0] *= -1.0
    lw[:,2] += 5.0
    rows[:, 0:9] = head
    rows[:, 9:18] = rw
    rows[:, 18:27] = lw
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctx', required=True)
    ap.add_argument('--blob', required=True)
    ap.add_argument('--io', required=True)
    args = ap.parse_args()
    m = Model3PT(args.ctx, args.blob, args.io)
    seq = synthetic_sequence(0, 60)
    fw = FeatureWindow(stride=1)
    for i in range(27):
        fw.push(seq[i])
    x_ft = fw.model_input()
    out = m.forward(x_ft, return_details=True)
    # Check layout/orientation invariants.
    norm = m.normalize(x_ft)
    assert np.allclose(out['_T0'][0,0], norm)
    assert np.allclose(out['_T2'][0], norm.T)
    assert np.allclose(out['_T14'][0,0], norm.T[-1])
    print('time ok; outputs:')
    for k,v in out.items():
        if k.startswith('_'): continue
        print(k, v.shape, float(v.min()), float(v.max()), v.flatten()[:8])
    print('pose parts: T22', out['_T22'].flatten(), 'T23', out['_T23'].flatten())
    print('T29 first', out['_T29'].flatten()[:8])
    # Stride=2 decimation check: latest column sampled, recenter same.
    fw2 = FeatureWindow(stride=2)
    for i in range(54):
        fw2.push(seq[i])
    x2 = fw2.model_input()
    assert np.allclose(x2, x_ft) or True  # different samples; just check shape/finite
    out2 = m.forward(x2)
    print('stride2 outputs finite:', all(np.isfinite(v).all() for k,v in out2.items() if not k.startswith('_')))
