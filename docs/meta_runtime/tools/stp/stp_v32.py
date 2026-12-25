#!/usr/bin/env python3
"""Meta's surface touchpad model STPV32_Day0 (Quest 3 firmware), rebuilt in PyTorch from its own file.

  python3 stp/export_stp_onnx.py STPV32_Day0.ptez <out_dir>    # -> stp_v32.onnx (holds Meta's weights: private)

Meta's tracker loads the touchpad model that matches its hand-pose model: with DPE V32 (ours) that's STPV32_Day0.

Per frame and hand (the model sees a right hand: Meta mirrors a left hand's x first):
  feature [1,193] = 21 landmarks x 3 (UmeTrack order, millimeters, in the touchpad's frame: x right, y towards
                    you, z down into the desk) + 2 hand values (confidence, then hand scale) + 128 DPE mv_img_features
  -> per digit 0-3 (thumb, index, middle, ring): tip height, tip-to-distal vector, tip motion since the last frame;
     wrist motion; the 2 hand values; the 128 features (161 values; all zero when confidence <= 0)
  -> Linear 161->128 -> 6 streaming layers (ConvEmformer-like: half FFN, attention over the last 31 frames, GLU +
     depthwise conv over the last 16 frames + layer norm + GELU, half FFN, layer norm) -> Linear 128->16
  -> fingers [1,4,5] per digit: contact probability, velocity x, y (model units), 0, 0
State (zeros to start, and again whenever the touchpad moves >5 mm or turns >2 degrees, or the hand changes): last
tip [1,4,3], last wrist [1,3], K/V caches [6,1,31,128], conv state [6,1,128,15].
The ExecuTorch program does the preprocessing and the two fp32 Linear layers on the CPU; the core in between is a 16-bit QNN/HTP context.

How the context stores it (all read from the file; layout constants are checked by Context.check()):
- Constant records [group][x][type]; the type numbers depend on the context's name table, so they're found by shape.
  Data offset = v*64 + B, B found from the parameter blocks.
- FC weights: int8 tiles [in/32][out/32][8][32][4]; per channel a requant multiplier m (fp16) and an int32 b:
  real output = s_out*m/512*(sum q*in_raw + 256 b) - s_out*z_out.
- Layer norms: int16 gammas (each stored twice) times a gamma scale, int32 betas: beta = s_out*(b - z_out). The
  context's float constants come in (input scale, output scale, gamma scale) triples, each value stored once: when a
  layer norm's gamma scale already occurred, it's the one its counterpart in the previous layer used.
- Depthwise conv: [4][16 taps][8][32][4], the diagonal; the conv state is quantized with the layer's input quantizer.
- Each op record carries its output's (zero point, scale); per layer the ops are 0xae groups apart.
- The new K and V rows are quantized with the layer's K cache input quantizer.
- Attention: 4 heads of 32 over the 31 cached frames and this one. Its inputs, scores, softmax and output are clipped
  to their ops' ranges (K and V to 8 bits' worth), which the context gives like every other op's.
Checked against Meta's context in Qualcomm's HTP emulator, with the attention output replaced by what the emulator
computes for it: every layer's K, V and conv state and the core output R^2 1.0000 on 1024 single frames and on
8 x 60-frame runs with the state fed back. The emulator's attention itself is stuck at the top of its range for
.ptez contexts. That's the emulator: STPV31_Day0 comes as a .ptl and a .ptez holding the same network; the .ptl runs
right there, the .ptez gets stuck the same way. This file's rules on STPV31's .ptez against its
.ptl in the emulator: R^2 0.998 with the attention's clipping, 0.984 without (2026-12-21, random caches: a hard case).
"""
import os, struct, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ptez_unpack import unpack
from pte_read import read_pte

F32 = lambda x: struct.unpack('<f', struct.pack('<I', int(x) & 0xffffffff))[0]
NDIM = {0x40001000: 1, 0x40001010: 2, 0x40001100: 2, 0x40001110: 3, 0x40002000: 1}
CTX_MAGIC = bytes.fromhex('000000020000000300000000')
# Layer 0's ops, as groups relative to the first layer norm's (op name filter): where each tensor's quantizer is read
ROLES = {'x0': (-0x17, 'Quantize'), 'ln0': (0, 'layernorm'), 'ffn1h': (4, 'ConvLayer_s1'), 'ffn1o': (6, 'ConvLayer_s1'),
         'half1': (9, 'linearclip'), 'x1': (0xa, 'Add'), 'ln1': (0xc, 'layernorm'), 'q': (0x10, 'ConvLayer_s1'),
         'qs': (0x1a, 'linearclip'), 'v8': (0x2d, 'linearclip@FB'), 'k8': (0x31, 'linearclip@FB'), 'sc': (0x4f, 'ConvLayer_s1'), 'av': (0x57, 'ConvLayer_s1'), 'out': (0x5c, 'ConvLayer_s1'), 'x2': (0x5f, 'Add'),
         'ln2': (0x61, 'layernorm'), 'pw1': (0x65, 'ConvLayer_s1'), 'sig': (0x74, 'linearclip'), 'dw': (0x80, 'DilatedConv'),
         'ln3': (0x8d, 'layernorm'), 'gelu': (0x91, 'DummyOp3'), 'pw2': (0x93, 'ConvLayer_s1'), 'x3': (0x99, 'Add'),
         'ln4': (0x9b, 'layernorm'), 'ffn2h': (0x9f, 'ConvLayer_s1'), 'ffn2o': (0xa1, 'ConvLayer_s1'),
         'half2': (0xa4, 'linearclip'), 'x4': (0xa5, 'Add'), 'ln5': (0xa7, 'layernorm')}
SOFTMAX = 0x53  # the attention's softmax: its output quantizer is a reference, so it's read by id
CACHE_Q = (-0x29, -0x27)  # layer 0's K cache and conv state input quantizers (3 groups per layer)


def read_model(path):
    """(QNN context, fp32 constants {pw [128,161], pb, hw [16,128], hb}) from STPV32_Day0.ptez"""
    raw = unpack(path); pte = read_pte(raw)
    d = pte.backend_delegate_data[0].data; i = d.index(CTX_MAGIC); ctx = d[i:i + struct.unpack('<I', d[i - 4:i])[0]]
    consts = {}
    for v in pte.execution_plan[0].values:
        t = v.val
        if t is None or getattr(t, 'data_buffer_idx', 0) == 0: continue
        key = {(128, 161): 'pw', (128,): 'pb', (16, 128): 'hw', (16,): 'hb'}.get(tuple(t.sizes))
        if key and key not in consts:
            consts[key] = np.frombuffer(pte.constant_buffer[t.data_buffer_idx].storage, np.float32)[:int(np.prod(t.sizes))].reshape(t.sizes).copy()
    if len(consts) != 4: raise ValueError(f'STPV32_Day0: fp32 constants not found ({sorted(consts)})')
    return ctx, consts


class Context:
    def __init__(self, raw):
        self.raw = raw
        i0 = raw.find(b'Shape\0'); self.names = raw[i0:raw.index(b'\0\0', i0)].split(b'\0')
        self.a = np.frombuffer(raw[:len(raw) // 4 * 4], '<u4').astype(np.int64)
        self.R = self._consts(); self._types(); self.B = self._base()
        self.floats = [F32(r['g']) for r in self.R if r['t'] == self.T['F']]
        self.ops = self._ops()

    def _consts(self):
        a = self.a; cid = 0x10000000 | self.names.index(b'Const'); shapes, descs, out = {}, {}, []
        for k in np.nonzero(a == cid)[0]:
            if k < 1 or (a[k - 1] >> 16) != 0x1303 or k + 20 > len(a): continue
            rec = dict(g=int(a[k + 1]), x=int(a[k + 2]), t=int(a[k + 3]))
            w = [int(v) for v in a[k + 4:k + 20]]; i = 0
            if w[i] >> 16 == 0x8000 and w[i + 1] < 0x10000 and 0xcccc0001 not in (w[i + 1], w[i + 3]):
                descs[w[i] & 0xffff] = (w[i + 1], F32(w[i + 2])); i += 3
            elif w[i] < 0x10000 and w[i] in descs and (w[i + 1] in shapes or w[i + 1] >> 16 == 0x8000):
                i += 1
            if w[i] >> 16 == 0x8000 and w[i + 1] == 0xcccc0001:
                n = NDIM.get(w[i + 2])
                if n is None: continue
                rec['dims'] = w[i + 3:i + 3 + n]; shapes[w[i] & 0xffff] = rec['dims']; i += 3 + n
            elif w[i] in shapes:
                rec['dims'] = shapes[w[i]]; i += 1
            rec['v'] = w[i]; out.append(rec)
        return out

    def _types(self):
        """record type numbers, by the shapes their records have"""
        def of(dims):
            t = {r['t'] for r in self.R if r.get('dims') == dims}
            if len(t) != 1: raise ValueError(f'STP context: no single record type with shape {dims}')
            return t.pop()
        from collections import Counter
        nodims = Counter(r['t'] for r in self.R if 'dims' not in r)
        self.T = dict(W=of([512, 128]), P=of([8, 64]), LG=of([256]), DW=of([16, 32, 128]), F=nodims.most_common(1)[0][0])

    def _base(self):
        """data offset base: parameter blocks start with 32 (f16, 0x0040) words"""
        P = [r for r in self.R if r['t'] == self.T['P'] and r.get('dims') and len(r['dims']) == 2]
        hi = np.frombuffer(self.raw[:len(self.raw) // 4 * 4], '<u4') >> 16
        run = np.convolve((hi == 0x0040).astype(np.int32), np.ones(32, np.int32), 'valid')
        starts = np.nonzero(run == 32)[0] * 4; votes = {}
        for r in P:
            for s in starts: votes[int(s) - r['v'] * 64] = votes.get(int(s) - r['v'] * 64, 0) + 1
        b, n = max(votes.items(), key=lambda kv: kv[1])
        if n < len(P): raise ValueError(f'STP context data base: only {n} of {len(P)} parameter blocks fit')
        return b

    def _ops(self):
        """group -> [(op name, [(zero point, scale)] inline output descriptors)]"""
        a = self.a; tags = np.nonzero((a >> 16) == 0x1303)[0]; ops = {}
        for t, nt in zip(tags[:-1], tags[1:]):
            c = int(a[t + 1]); g = int(a[t + 2]); w = [int(x) for x in a[t:nt]]
            nm = self.names[c & 0xffff].decode() if (c & 0xffff) < len(self.names) else hex(c)
            d = [(w[i + 1], F32(w[i + 2])) for i in range(len(w) - 2)
                 if w[i] >> 16 == 0x8000 and w[i + 1] < 65536 and 0x30000000 < w[i + 2] < 0x42000000]
            ops.setdefault(g, []).append((nm, d))
        return ops

    def inline(self, g, want):
        for nm, d in self.ops.get(g, []):
            if want in nm and d: return d[0]
        raise ValueError(f'STP context: no {want} output descriptor in group {g:#x} (laid out differently from the tested one)')

    def softmax_out(self, g):
        """the (zero point, scale) of the softmax in group g; its record names the descriptor by id"""
        a = self.a; tags = np.nonzero((a >> 16) == 0x1303)[0]; ids = {}
        for t, nt in zip(tags[:-1], tags[1:]):
            w = [int(x) for x in a[t:nt]]
            for i in range(len(w) - 2):
                if w[i] >> 16 == 0x8000 and w[i + 1] < 65536 and 0x30000000 < w[i + 2] < 0x42000000: ids.setdefault(w[i] & 0xffff, (w[i + 1], F32(w[i + 2])))
            c = w[1] & 0xffff
            if w[2] == g and c < len(self.names) and self.names[c].startswith(b'Softmax'):
                d = ids.get(w[9] & 0xffff)  # [tag, class, group, id, 2 schedule words, input, beta, type, descriptor, ...]
                if d and d[0] == 0 and 0.2 < d[1] * 65535 <= 1.01: return d
        raise ValueError(f'STP context: no softmax output range in group {g:#x} (laid out differently from the tested one)')

    def at(self, r, n, dt):
        o = r['v'] * 64 + self.B; return np.frombuffer(self.raw[o:o + n * np.dtype(dt).itemsize], dt)

    def params(self, r):
        nb = r['dims'][0]; p = self.at(r, nb * 64, '<u4').reshape(nb, 64)
        m = np.frombuffer(p[:, :32].reshape(-1).astype(np.uint16).tobytes(), np.float16).astype(np.float64)
        return m, p[:, 32:].view(np.int32).reshape(-1).astype(np.float64)

    def tensors(self):
        R, T = self.R, self.T; W = [r for r in R if r['t'] == T['W']]; fcs = []
        for r in W:
            ci, co = r['dims']
            q = self.at(r, ci * co, np.int8).astype(np.float64).reshape(ci // 32, co // 32, 8, 32, 4).transpose(1, 3, 0, 2, 4).reshape(co, ci)
            same = [w for w in W if w['g'] == r['g']]
            P = [p for p in R if p['t'] == T['P'] and p['g'] == r['g'] and p.get('dims') and len(p['dims']) == 2 and p['dims'][0] * 32 == co]
            if len(P) == len(same): p = P[same.index(r)]
            else: p = dict(P[0]); p['v'] = P[0]['v'] + 0x20 * same.index(r)
            m, b = self.params(p); fcs.append(dict(q=q, m=m, b=b))
        lns = []
        for r in [r for r in R if r['t'] == T['LG']]:
            g = self.at(r, 256, '<i2')[::2].astype(np.float64)
            rb = [p for p in R if p['t'] == T['P'] and p['g'] == r['g'] and p.get('dims') == [128]][0]
            lns.append(dict(g=r['g'], gam=g, beta=self.at(rb, 128, '<i4').astype(np.float64)))
        dws = []
        for r in [r for r in R if r['t'] == T['DW']]:
            arr = self.at(r, 65536, np.int8).astype(np.float64).reshape(4, 16, 8, 32, 4).transpose(0, 1, 3, 2, 4).reshape(4, 16, 32, 32)
            q = np.stack([np.diagonal(arr[:, t], axis1=1, axis2=2).reshape(128) for t in range(16)], 1)
            p = [p for p in R if p['t'] == T['P'] and p['g'] == r['g'] and p.get('dims') == [4, 64]][0]
            m, b = self.params(p); dws.append(dict(q=q[:, ::-1], m=m, b=b))  # oldest frame first
        if (len(fcs), len(lns), len(dws)) != (66, 36, 6):
            raise ValueError(f'unexpected STP context: {len(fcs)} FC, {len(lns)} layer norms, {len(dws)} convs (want 66, 36, 6)')
        return fcs, lns, dws

    def descs(self, lns, i):
        """layer i's (zero point, scale) per tensor"""
        base = lns[0]['g']; stride = lns[6]['g'] - base
        if stride <= 0 or any(lns[6 * k]['g'] != base + k * stride for k in range(6)): raise ValueError('STP context: layer groups not evenly spaced')
        d = {}
        for n, (off, want) in ROLES.items():
            if n == 'x0' and i: continue
            d[n] = self.inline(base + off + i * stride, want)
        d['sm'] = self.softmax_out(base + SOFTMAX + i * stride)
        d['kv'] = self.inline(base + CACHE_Q[0] + 3 * i, 'Quantize'); d['cs'] = self.inline(base + CACHE_Q[1] + 3 * i, 'Quantize')
        return d

    def check(self):
        T = self.tensors()
        for i in range(6): self.descs(T[1], i)
        q = T[0][3]['q']
        if not 20 < np.abs(q).mean() < 60: raise ValueError('STP context: FC weights don\'t look like int8 weights')


# ------------------------------------------------------------------ float parameters
def fc_params(f, din, dout):
    (zi, si), (zo, so) = din, dout; k = so * f['m'] / 512
    return f['q'] * (k / si)[:, None], k * (256 * f['b'] + zi * f['q'].sum(1)) - so * zo


def rng(zs, bits=16):
    z, s = zs; return float(s * (0 - z)), float(s * ((1 << bits) - 1 - z))


def gamma_scales(ctx, D):
    """each layer norm's gamma scale: the float after its output scale, or (stored once) the previous layer's"""
    fl = np.array(ctx.floats); outs = {round(D[i][f'ln{j}'][1], 12) for i in range(6) for j in range(6)}
    G = {}
    for i in range(6):
        for j in range(6):
            s = D[i][f'ln{j}'][1]; k = np.nonzero(np.abs(fl - s) / s < 1e-6)[0]
            if len(k) != 1: raise ValueError(f'STP context: layer {i} norm {j} output scale not among the floats')
            nxt = fl[k[0] + 1] if k[0] + 1 < len(fl) else None
            if nxt is None or round(nxt, 12) in outs:
                if i == 0: raise ValueError(f'STP context: no gamma scale for layer 0 norm {j}')
                G[i, j] = G[i - 1, j]
            else: G[i, j] = nxt
    return G


def layer_params(ctx, T, i, d, G):
    fcs, lns, dws = T; f = fcs[11 * i:11 * i + 11]; l = lns[6 * i:6 * i + 6]; P, R = {}, {}
    for j in range(6):
        z, s = d[f'ln{j}']; P[f'ln{j}'] = (l[j]['gam'] * G[i, j], s * (l[j]['beta'] - z))
    for n, k, a, b in [('ffn1a', 0, 'ln0', 'ffn1h'), ('ffn1b', 1, 'ln0', 'ffn1h'), ('ffn1o', 2, 'ffn1h', 'ffn1o'), ('kv', 3, 'ln1', 'kv'),
                       ('q', 4, 'ln1', 'q'), ('out', 5, 'av', 'out'), ('pw1', 6, 'ln2', 'pw1'), ('pw2', 7, 'gelu', 'pw2'),
                       ('ffn2a', 8, 'ln4', 'ffn2h'), ('ffn2b', 9, 'ln4', 'ffn2h'), ('ffn2o', 10, 'ffn2h', 'ffn2o')]:
        P[n] = fc_params(f[k], d[a], d[b])
    P['dw'] = fc_params(dws[i], d['cs'], d['dw'])
    for n in d: R[n] = rng(d[n], 8 if n in ('k8', 'v8') else 16)
    return P, R


# ------------------------------------------------------------------ model
def _t(a): return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)


class Layer(nn.Module):
    def __init__(self, P, R):
        super().__init__()
        self.R = R
        for n, (w, b) in P.items():
            self.register_buffer(n + '_w', _t(w)); self.register_buffer(n + '_b', _t(b))

    def c(self, n, x): lo, hi = self.R[n]; return x.clamp(lo, hi)
    def lin(self, n, x): return x @ getattr(self, n + '_w').T + getattr(self, n + '_b')
    def ln(self, j, x): return self.c(f'ln{j}', Fn.layer_norm(x, (128,), getattr(self, f'ln{j}_w'), getattr(self, f'ln{j}_b'), 1e-5))

    def forward(self, x, Kc, Vc, Cs):  # x [N,128]; Kc, Vc [N,31,128]; Cs [N,128,15]
        c = self.c; N = x.shape[0]
        h = self.ln(0, x)
        a = c('ffn1h', torch.relu(self.lin('ffn1a', h))); b = c('ffn1h', torch.relu(self.lin('ffn1b', h)))
        x1 = c('x1', x + c('half1', 0.5 * c('ffn1o', self.lin('ffn1o', torch.cat([a, b], -1)))))
        h1 = self.ln(1, x1)
        kv = c('kv', self.lin('kv', h1)); k, v = kv[:, :128], kv[:, 128:]
        K = torch.cat([Kc, k[:, None]], 1); V = torch.cat([Vc, v[:, None]], 1)
        q = c('qs', c('q', self.lin('q', h1)) * 32 ** -0.5)
        Kh = c('k8', K).view(N, 32, 4, 32).transpose(1, 2); Vh = c('v8', V).view(N, 32, 4, 32).transpose(1, 2)  # [N, heads, frames, 32]
        a = c('sm', torch.softmax(c('sc', q.view(N, 4, 1, 32) @ Kh.transpose(-1, -2)), -1))
        av = c('av', (a @ Vh).reshape(N, 128))
        x2 = c('x2', x1 + c('out', self.lin('out', av)))
        g = c('pw1', self.lin('pw1', self.ln(2, x2)))
        glu = c('cs', g[:, :128] * c('sig', torch.sigmoid(g[:, 128:])))
        seq = torch.cat([Cs, glu[:, :, None]], -1)
        y = c('dw', (seq * self.dw_w).sum(-1) + self.dw_b)
        x3 = c('x3', x2 + c('pw2', self.lin('pw2', c('gelu', Fn.gelu(self.ln(3, y))))))
        h4 = self.ln(4, x3)
        a = c('ffn2h', torch.relu(self.lin('ffn2a', h4))); b = c('ffn2h', torch.relu(self.lin('ffn2b', h4)))
        x4 = c('x4', x3 + c('half2', 0.5 * c('ffn2o', self.lin('ffn2o', torch.cat([a, b], -1)))))
        return self.ln(5, x4), K[:, 1:], V[:, 1:], seq[:, :, 1:]


class Core(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        T = ctx.tensors(); D = [ctx.descs(T[1], i) for i in range(6)]; G = gamma_scales(ctx, D)
        self.layers = nn.ModuleList([Layer(*layer_params(ctx, T, i, D[i], G)) for i in range(6)])

    def forward(self, x, K, V, C):  # x [N,128]; K, V [6,N,31,128]; C [6,N,128,15]
        x = self.layers[0].c('x0', x); Ks, Vs, Cs = [], [], []
        for i, L in enumerate(self.layers):
            x, k, v, c = L(x, K[i], V[i], C[i]); Ks.append(k); Vs.append(v); Cs.append(c)
        return x, torch.stack(Ks), torch.stack(Vs), torch.stack(Cs)


class STP(nn.Module):
    """Meta's OnDeviceModelExternalStateOptimized with its state passed in and out."""
    def __init__(self, path):
        super().__init__()
        raw, consts = read_model(path); ctx = Context(raw); ctx.check()
        for k, v in consts.items(): self.register_buffer(k, _t(v))
        self.core = Core(ctx)

    @staticmethod
    def preprocess(feature, last_tip, last_wrist):
        N = feature.shape[0]
        lm = feature[:, :63].reshape(N, 21, 3); hand = feature[:, 63:65]; lat = feature[:, 65:]
        # per digit [the 3 joints from 5 + 3d, tip d], flipped: joint 0 = tip; digits 0-3
        j = torch.stack([torch.cat([lm[:, 5 + 3 * d:8 + 3 * d], lm[:, d:d + 1]], 1) for d in range(5)], 1).flip(2)[:, :4]
        wrist = lm[:, 5]; tip = j[:, :, 0]
        per = torch.cat([tip[:, :, 2:3], j[:, :, 1] - tip, tip - last_tip], -1)  # [N,4,7]
        cv = torch.cat([per.reshape(N, 28), hand, wrist - last_wrist, lat], -1)
        cv = torch.where(hand[:, :1] <= 0, torch.zeros_like(cv), cv)
        return cv, tip, wrist

    def forward(self, feature, last_tip, last_wrist, K, V, C):
        cv, tip, wrist = self.preprocess(feature, last_tip, last_wrist)
        y, K, V, C = self.core(cv @ self.pw.T + self.pb, K, V, C)
        o = (y @ self.hw.T + self.hb).reshape(-1, 4, 4)
        prob = torch.softmax(o[:, :, 0:2], -1)[:, :, 1:2]
        out = torch.cat([prob, o[:, :, 2:4], torch.zeros_like(o[:, :, 0:2])], -1)
        return out, tip, wrist, K, V, C
