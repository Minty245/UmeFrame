#!/usr/bin/env python3
"""Meta's surface keyboard model SKBV32_Day0 (Quest 3 firmware), rebuilt in PyTorch from its own file.

  python3 skb/export_skb_onnx.py SKBV32_Day0.ptez <out_dir>    # -> skb_v32.onnx (holds Meta's weights: private)

One run per frame, both hands together (left then right, as Meta's service passes them):
  hand_features [1,2,62]  Meta's featurizer v4 (native code; src/backends/umetrack/surface_keyboard.cpp)
  latent        [1,2,128] DPE V32's mv_img_features (the version this model was trained with)
  prologue: hand_features -> Linear 62->62 -> LayerNorm; latent -> LayerNorm; [latent, features] -> Linear 190->384
  5 streaming layers (ConvEmformer-like): half FFN 384->1536->384, 8-head attention (head 48) over the last 80
  frames, GLU + depthwise conv over the last 7 frames + LayerNorm + GELU, half FFN, LayerNorm; after layers 1 and 3
  an intermediate CTC head on both hands (768 -> 57 keys + 2x2 modifier logits, softmax) projected back (61 -> 768)
  and added
  heads (fp32 in the .pte): both hands joined (768) -> vocab_logits [1,57] (CTC: 0 = blank, then Windows key codes:
  space, A-Z, Backspace, Enter, Tab, 1-9 0, ;=,-./` [\\]', Esc, arrows) and modifier_logits [1,2,2] (Shift, Alt:
  off, on), as the file's own model_config_json lists them
State per layer (zeros to start): K and V caches [80,2,384] (oldest first), conv state [2,384,6].

How the context stores it (an 8-bit QNN/HTP context; V31's was 16-bit):
- Constants are one sequence in 64-byte units (v) through 3 bases, plus two buffers of large weight tiles.
- FC weights: int8 tiles [out/32][in/4][32][4], one scale per tensor; per channel a requant multiplier m (fp16)
  and an int32 b. Real weights q * s_w; bias s_w s_in (b + z_in sum q) - s_out z_out, with s_out = s_in s_w 512 / m.
- Layer norms in fixed point: int16 gammas and int32 betas laid out for HVX lanes, each 16 (gamma) or 8 (beta)
  values repeated 4 times: per 32 channels, gammas of the even channels then the odd ones; betas of channels
  j % 4 = 0, 2, 1, 3 in rows 0..3. gamma = q * (the float after the output scale), beta = s_out (q - z_out).
- Each op's 8-bit output range is also where Meta's network clips, so this one clips there too (in float: imitating the
  8-bit rounding as well doesn't come closer to the emulator).
- The inputs' quantizers (graph start) give the K/V caches' and conv states' (zero point, scale) per layer.
Checked against Meta's context in Qualcomm's HTP emulator (480 frames, 8 sequences x 60 frames with state fed back,
Minty's recordings): K R^2 0.97-0.999 per layer, core output 0.986, vocab logits 0.994, the most likely key agrees on
99.6 % of frames. The rest is the 8-bit model's own rounding. Each formula above was confirmed by changing the
context (a layer norm's gammas zeroed, its betas set to the zero point) and reading the emulator's result.
"""
import functools, json, os, struct, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ptez_unpack import unpack
from pte_read import read_pte

F32 = lambda x: struct.unpack('<f', struct.pack('<I', int(x) & 0xffffffff))[0]
NDIM = {0x40001000: 1, 0x40001010: 2, 0x40001100: 2, 0x40001110: 3, 0x40002000: 1}
T_W, T_P, T_LG, T_F, T_DW = 6, 8, 10, 13, 15  # record types in this context
# Layout of the tested file (SKBV32_Day0.ptez); checked by Context.check().
BUF = {0x40000003: 351232, 0x40000004: 8715008}
SECTIONS = [(0x40000, -12231680), (0x50000, -8062208), (1 << 40, -3900672)]  # (v below, file offset of v = 0)
CTX_MAGIC = bytes.fromhex('000000020000000300000000')


def read_model(path):
    """(QNN context, heads {vw, vb, mw, mb}, model config) from SKBV32_Day0.ptez"""
    raw = unpack(path); pte = read_pte(raw); plan = pte.execution_plan[0]
    d = pte.backend_delegate_data[0].data; i = d.index(CTX_MAGIC); ctx = d[i:i + struct.unpack('<I', d[i - 4:i])[0]]
    heads = {}
    for v in plan.values:
        t = v.val
        if t is None or getattr(t, 'data_buffer_idx', 0) == 0: continue
        key = {(57, 768): 'vw', (57,): 'vb', (4, 768): 'mw', (4,): 'mb'}.get(tuple(t.sizes))
        if key: heads[key] = np.frombuffer(pte.constant_buffer[t.data_buffer_idx].storage, np.float32)[:int(np.prod(t.sizes))].reshape(t.sizes).copy()
    i = raw.index(b'{"decoder_config"'); cfg = json.loads(raw[i:raw.index(b'\0', i)])
    return ctx, heads, cfg


class Context:
    def __init__(self, raw):
        self.raw = raw
        i0 = raw.find(b'Shape\0'); self.names = raw[i0:raw.index(b'\0\0', i0)].split(b'\0')
        a = self.a = np.frombuffer(raw[:len(raw) // 4 * 4], '<u4').astype(np.int64)
        cid = 0x10000000 | self.names.index(b'Const')
        tags = np.nonzero((a >> 16) == 0x1303)[0]
        self.R, self.ops, self.seq = [], [], []
        shapes, descs = {}, {}
        for t, nt in zip(tags[:-1], tags[1:]):
            c = int(a[t + 1]); g = int(a[t + 2]); w = [int(x) for x in a[t:nt]]
            if c == cid: self._const(t + 1, shapes, descs)
            else:
                nm = self.names[c & 0xffff].decode() if (c & 0xffff) < len(self.names) else hex(c)
                d = [(w[i] & 0xffff, w[i + 1], F32(w[i + 2])) for i in range(len(w) - 2)
                     if w[i] >> 16 == 0x8000 and w[i + 1] < 65536 and 0x30000000 < w[i + 2] < 0x42000000]
                self.ops.append((g, nm, d)); self.seq.append((g, nm, d, w))
        self.floats = [F32(r['g']) for r in self.R if r['t'] == T_F]
        self.descs = {i: (z, s) for g, nm, dd in self.ops for i, z, s in dd}

    def _const(self, k, shapes, descs):
        a = self.a; rec = dict(g=int(a[k + 1]), x=int(a[k + 2]), t=int(a[k + 3]), k=k)
        w = [int(v) for v in a[k + 4:k + 24]]; i = 0
        if w[i] >> 16 == 0x8000 and w[i + 1] < 0x10000 and 0xcccc0001 not in (w[i + 1], w[i + 3]):
            descs[w[i] & 0xffff] = (w[i + 1], F32(w[i + 2])); rec['q'] = descs[w[i] & 0xffff]; i += 3
        elif w[i] < 0x10000 and w[i] in descs and (w[i + 1] in shapes or w[i + 1] >> 16 == 0x8000):
            rec['q'] = descs[w[i]]; i += 1
        if w[i] >> 16 == 0x8000 and w[i + 1] == 0xcccc0001:
            n = NDIM.get(w[i + 2])
            if n is None: return
            rec['dims'] = w[i + 3:i + 3 + n]; shapes[w[i] & 0xffff] = rec['dims']; i += 3 + n
        elif w[i] in shapes:
            rec['dims'] = shapes[w[i]]; i += 1
        rec['v'] = w[i]
        if w[i] in BUF: rec['off'] = w[i + 1] + BUF[w[i]]
        else: rec['off'] = next(w[i] * 64 + b for lim, b in SECTIONS if w[i] < lim)
        self.R.append(rec)

    def group(self, g, t=None): return [r for r in self.R if r['g'] == g and (t is None or r['t'] == t)]
    def groups(self, t): return sorted(set(r['g'] for r in self.R if r['t'] == t))
    def at(self, r, n, dt): return np.frombuffer(self.raw[r['off']:r['off'] + n * np.dtype(dt).itemsize], dt)

    def params(self, r):
        nb = r['dims'][0] if len(r['dims']) == 2 else 1; p = self.at(r, nb * 64, '<u4').reshape(nb, 64)
        m = np.frombuffer(p[:, :32].reshape(-1).astype(np.uint16).tobytes(), np.float16).astype(np.float64)
        return m, p[:, 32:].view(np.int32).reshape(-1).astype(np.float64)

    def param_recs(self, g):
        return sorted([p for p in self.group(g, T_P) if p.get('dims') and (len(p['dims']) == 2 or p['dims'] == [64])], key=lambda r: r['x'])

    @functools.lru_cache(None)
    def fc(self, g, pg=None):
        """int8 weights q [out, in], per-channel m, int32 b (params from group pg when the weights are shared), s_w"""
        W = sorted(self.group(g, T_W), key=lambda r: r['x']); P = self.param_recs(pg or g)
        if len(P) < len(W):  # one parameter record the parser misses: its block follows the previous one
            byx = {p['x']: p for p in P}; P2 = []
            for i in range(len(W)):
                x = P[0]['x'] + i
                if x in byx: P2.append(byx[x])
                else: q = dict(P2[-1]); q['x'] = x; q['off'] = P2[-1]['off'] + P2[-1]['dims'][0] * 256; P2.append(q)
            P = P2
        qs, ms, bs = [], [], []
        for w, p in zip(W, P):
            ci, cw = w['dims']; n = cw & 0xffff; co = n + (cw >> 16)
            d = self.at(w, ci * co, np.int8).astype(np.float64)
            qs.append(d.reshape(co // 32, ci // 4, 32, 4).transpose(0, 2, 1, 3).reshape(co, ci)[:n])
            m, b = self.params(p); ms.append(m[:n]); bs.append(b[:n])
        return np.concatenate(qs), np.concatenate(ms), np.concatenate(bs), W[0]['q'][1]

    @functools.lru_cache(None)
    def dw(self, g):
        T = sorted(self.group(g, T_DW), key=lambda r: r['x']); P = self.param_recs(g); qs, ms, bs = [], [], []
        for t, p in zip(T, P):
            k, _, n = t['dims']; nb = n // 32
            arr = self.at(t, k * 32 * n, np.int8).astype(np.float64).reshape(nb, k, 8, 32, 4).transpose(0, 1, 3, 2, 4).reshape(nb, k, 32, 32)
            q = np.stack([np.concatenate([np.diagonal(arr[b, j]) for b in range(nb)]) for j in range(k)], 1)
            m, b = self.params(p); qs.append(q[:, ::-1]); ms.append(m[:n]); bs.append(b[:n])  # oldest frame first
        return np.concatenate(qs), np.concatenate(ms), np.concatenate(bs), T[0]['q'][1]

    def ln_raw(self, g):
        """per channel: int16 gamma, int32 beta (HVX lane order undone; see the module notes)"""
        gam, bet = [], []
        for r in sorted(self.group(g, T_LG), key=lambda r: r['off']):
            rows, n = r['dims']; a = self.at(r, rows * n, '<i2').reshape(rows, n)
            bl = [row.reshape(-1, 4, 16)[:, 0, :] for row in a]
            for k in range(bl[0].shape[0] // 2):
                v = np.empty(32); v[0::2] = bl[0][k]; v[1::2] = bl[1][k]; gam.append(v)
        for r in sorted([r for r in self.group(g, T_P) if r.get('dims') and len(r['dims']) == 2 and r['dims'][0] == 4], key=lambda r: r['off']):
            rows, n = r['dims']; a = self.at(r, rows * n, '<i4').reshape(rows, n)
            bl = [row.reshape(-1, 4, 8)[:, 0, :] for row in a]
            for k in range(bl[0].shape[0] // 2):
                v = np.empty(32)
                for q, row in enumerate((0, 2, 1, 3)): v[q::4] = bl[row][k]
                bet.append(v)
        return np.concatenate(gam), np.concatenate(bet)

    def own(self, g):
        """an FC's own output (zero point, scale)"""
        d = [(z, s) for g2, nm, dd in self.ops if g2 == g and nm.startswith('ConvLayer_s1') for _, z, s in dd]
        return d[0] if d else None

    def ln_out(self, g):
        """a layer norm's output (zero point, scale): in its normalize op, or referenced there by id"""
        for g2, nm, d, w in self.seq:
            if g2 != g or 'normalize' not in nm: continue
            if d: return d[0][1], d[0][2]
            ref = w[w.index(0xc, 4) + 1]
            if ref in self.descs: return self.descs[ref]
        return None

    def softmax_out(self, lo, hi):
        """range of the attention softmax between two layer norms: in its record, or referenced there by id"""
        for g, nm, d, w in self.seq:
            if not (lo < g < hi and nm.startswith('Softmax_Crouton')): continue
            for z, sc in [(z, sc) for _, z, sc in d] + [self.descs[x] for x in w[9:] if x in self.descs]:
                if z == 0 and 0.2 < sc * 255 <= 1.01: return rng((z, sc))
        raise ValueError(f'SKB context: no softmax output range between groups {lo:#x} and {hi:#x}')

    def nearest(self, s, lo=0, hi=1 << 30):
        return min(((abs(s2 / s - 1), z2, s2) for g2, nm, dd in self.ops if lo <= g2 < hi for _, z2, s2 in dd), key=lambda t: t[0])

    def gscale(self, s_out):
        j = int(np.argmin([abs(f - s_out) / s_out for f in self.floats])); return self.floats[j + 1]

    def check(self):
        """The layout constants must fit this file: every layer norm's betas sit near its zero point, and the FCs
        fed by a layer norm show its zero point in their biases (corr -1 with the row sums)."""
        bad = []
        for g in self.groups(T_LG):
            gam, beta = self.ln_raw(g)
            if not (len(gam) == len(beta) and 60 < np.median(beta) < 200): bad.append(f'layer norm {g:#x}')
        n = 0
        for g in self.groups(T_W)[:6]:
            q, m, b, sw = self.fc(g); n += np.corrcoef(q.sum(1), b)[0, 1] < -0.9
        if n < 3: bad.append(f'FC weights ({n} of 6 fit)')
        if bad: raise ValueError('this SKB context is laid out differently from the tested one: ' + ', '.join(bad))


# ------------------------------------------------------------------ the model
def clip(x, r): return x if r is None else x.clamp(r[0], r[1])


def rng(zs):
    """the real values an 8-bit (zero point, scale) can hold: Meta's network clips there"""
    if zs is None: return None
    z, s = zs; return float(-z * s), float((255 - z) * s)


def _t(a): return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)


class Lin(nn.Module):
    def __init__(self, ctx, g, din, pg=None, dout=None):
        super().__init__()
        q, m, b, sw = ctx.fc(g, pg); zi, si = din
        so = si * sw * 512 / m
        if dout is None: dout = ctx.own(pg or g)
        if dout is None:
            e, zo, _ = ctx.nearest(float(np.median(so)), g - 0x100, g + 0x100)
            if e > 3e-3: raise ValueError(f'FC {g:#x}: no output descriptor fits')
        else: zo = dout[0]
        self.register_buffer('w', _t(q * sw)); self.register_buffer('b', _t(sw * si * (b + zi * q.sum(1)) - so * zo))
        self.iq = (zi, si); self.r = rng((zo, float(np.median(so))))

    def forward(self, x):
        pad = int(self.w.shape[1]) - int(x.shape[-1])
        if pad > 0: x = Fn.pad(x, (0, pad))
        return clip(x @ self.w.T + self.b, self.r)


class LN(nn.Module):
    def __init__(self, ctx, g, dout, n, gs=None):
        super().__init__()
        gq, bq = ctx.ln_raw(g); zo, so = dout
        self.register_buffer('w', _t(gq[:n] * (gs if gs is not None else ctx.gscale(so))))
        self.register_buffer('b', _t(so * (bq[:n] - zo))); self.r = rng(dout)

    def forward(self, x): return clip(Fn.layer_norm(x, (int(self.w.shape[0]),), self.w, self.b, 1e-5), self.r)


def din_of(ctx, g, fallback=None):
    """an FC's input (zero point, scale) from its own output and requant multiplier; a softmax's output (zero point
    0) is described nowhere, so it comes back as (0, s)"""
    o = ctx.own(g)
    if o is None: return fallback
    q, m, b, sw = ctx.fc(g); si = float(np.median(m)) * o[1] / (512 * sw); e, z, s = ctx.nearest(si, g - 0x80, g + 1)
    return (z, s) if e < 3e-3 else (0, si)


class Layer(nn.Module):
    H = 8

    def __init__(self, ctx, f, l, dg, kv_q, conv_q):
        super().__init__()
        d = [ctx.ln_out(g) for g in l]
        if d[3] is None: d[3] = din_of(ctx, f[6])  # no descriptor of its own: what the next FC reads
        self.ln = nn.ModuleList([LN(ctx, l[j], d[j], 384) for j in range(6)])
        self.ffn1i = Lin(ctx, f[0], d[0]); self.ffn1o = Lin(ctx, f[1], (0, ctx.own(f[0])[1]))
        dq = din_of(ctx, f[2]); self.q = Lin(ctx, f[2], dq); self.kv = Lin(ctx, f[3], dq, dout=kv_q)
        self.out = Lin(ctx, f[4], din_of(ctx, f[4])); self.pw1 = Lin(ctx, f[5], din_of(ctx, f[5], d[2]))
        self.pw2 = Lin(ctx, f[6], din_of(ctx, f[6]))
        self.ffn2i = Lin(ctx, f[7], d[4]); self.ffn2o = Lin(ctx, f[8], (0, ctx.own(f[7])[1]))
        qd, md, bd, sdw = ctx.dw(dg); zo, so = ctx.own(dg); zi, si = conv_q
        self.r_kv, self.r_conv, self.r_dw, self.r_av, self.r_sm = rng(kv_q), rng(conv_q), rng((zo, so)), rng(self.out.iq), ctx.softmax_out(l[1], l[2])
        self.register_buffer('dw_w', _t(qd * sdw)); self.register_buffer('dw_b', _t(sdw * si * (bd + zi * qd.sum(1)) - so * zo))

    def forward(self, x, Kc, Vc, Cs):  # x [N,384]; Kc, Vc [N,H,80,384/H]; Cs [N,384,6]
        N = x.shape[0]; H = self.H; hd = 384 // H
        x1 = x + 0.5 * self.ffn1o(torch.relu(self.ffn1i(self.ln[0](x))))
        h1 = self.ln[1](x1); kv = clip(self.kv(h1), self.r_kv); k = kv[:, :384]; v = kv[:, 384:]; q = self.q(h1) * hd ** -0.5
        # Attention over the last 80 frames and this one. It doesn't matter which frame is which (there's no position in
        # it), so the caches can be ring buffers, and this frame's row needn't be put next to them.
        qh = q.view(N, H, hd, 1); kh = k.view(N, H, 1, hd); vh = v.view(N, H, 1, hd)
        a = clip(torch.softmax(torch.cat([Kc @ qh, kh @ qh], 2), 2), self.r_sm).transpose(2, 3)
        x2 = x1 + self.out(clip((a[..., :-1] @ Vc + a[..., -1:] * vh).reshape(N, 384), self.r_av))
        g = self.pw1(self.ln[2](x2)); glu = clip(g[:, :384] * torch.sigmoid(g[:, 384:]), self.r_conv)
        seq = torch.cat([Cs, glu[:, :, None]], -1); y = clip((seq * self.dw_w).sum(-1) + self.dw_b, self.r_dw)
        x3 = x2 + self.pw2(Fn.gelu(self.ln[3](y)))
        x4 = x3 + 0.5 * self.ffn2o(torch.relu(self.ffn2i(self.ln[4](x3))))
        return self.ln[5](x4), k, v, glu


class Inter(nn.Module):
    """intermediate CTC head on both hands, softmax, projected back and added"""
    def __init__(self, ctx, gv, gm, gb, din, pv=None, pm=None):
        super().__init__()
        self.v = Lin(ctx, gv, din, pv); self.m = Lin(ctx, gm, din, pm); self.back = Lin(ctx, gb, din_of(ctx, gb, (0, 1 / 255)))

    def forward(self, x):  # x [S,2,384]
        S = x.shape[0]; xc = x.reshape(S, 768)
        p = torch.softmax(self.v(xc), -1); pm = torch.softmax(self.m(xc).view(S, -1, 2), -1).reshape(S, -1)
        return x + self.back(torch.cat([p, pm], -1)).view(S, 2, 384)


class Core(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        FCG = ctx.groups(T_W); LNG = ctx.groups(T_LG); DWG = ctx.groups(T_DW)
        assert len(FCG) == 51 and len(LNG) == 32 and len(DWG) == 5, (len(FCG), len(LNG), len(DWG))
        # the graph inputs' quantizers in order: hand features, latent, then per layer the K/V caches and conv state
        qin = [(z, s) for g, nm, dd in sorted(ctx.ops, key=lambda o: o[0]) if nm.startswith('Quantize@') for _, z, s in dd]
        conv_q = [d for d in qin[2:] if d[1] > 0.05][:5]; kv_q = [d for d in qin[2:] if d[1] <= 0.05][:5]
        self.r_hf, self.r_lat = rng(qin[0]), rng(qin[1])
        dln = ctx.ln_out(LNG[1])
        self.fc_hf = Lin(ctx, FCG[0], din_of(ctx, FCG[0])); self.ln_hf = LN(ctx, LNG[1], dln, 62)
        self.ln_lat = LN(ctx, LNG[0], dln, 128, gs=ctx.floats[4])  # shares ln_hf's output; own gamma scale
        self.fc_in = Lin(ctx, FCG[1], din_of(ctx, FCG[1]))
        LF = [FCG[2:11], FCG[11:20], FCG[23:32], FCG[32:41], FCG[42:51]]; LL = [LNG[2 + 6 * i:8 + 6 * i] for i in range(5)]
        self.layers = nn.ModuleList([Layer(ctx, LF[i], LL[i], DWG[i], kv_q[i], conv_q[i]) for i in range(5)])
        gv, gm, gb1 = FCG[20:23]; gb2 = FCG[41]
        pv2, pm2 = [g for g in sorted(set(r['g'] for r in ctx.R if r['t'] == T_P and LL[3][5] < r['g'] < gb2))
                    if ctx.param_recs(g) and not ctx.group(g, T_W)][:2]
        self.inter = nn.ModuleList([Inter(ctx, gv, gm, gb1, ctx.ln_out(LL[1][5])),
                                    Inter(ctx, gv, gm, gb2, ctx.ln_out(LL[3][5]), pv2, pm2)])

    def forward(self, hf, lat, K, V, C):  # hf [S,2,62], lat [S,2,128]; K, V [5,S*2,8,80,48]; C [5,S,2,384,6]
        S = hf.shape[0]; hf = clip(hf, self.r_hf); lat = clip(lat, self.r_lat)
        x = self.fc_in(torch.cat([self.ln_lat(lat), self.ln_hf(self.fc_hf(hf))], -1))
        ks, vs, cs = [], [], []
        for i, L in enumerate(self.layers):
            y, k, v, c = L(x.reshape(S * 2, 384), K[i], V[i], C[i].reshape(S * 2, 384, 6))
            x = y.view(S, 2, 384); ks.append(k.view(S * 2, L.H, -1)); vs.append(v.view(S * 2, L.H, -1)); cs.append(c.view(S, 2, 384))
            if i in (1, 3): x = self.inter[i // 2](x)
        return x, torch.stack(ks), torch.stack(vs), torch.stack(cs)


class SKB(nn.Module):
    """one frame: features and state in, logits, this frame's K and V rows and the next conv state out"""
    def __init__(self, path):
        super().__init__()
        raw, heads, cfg = read_model(path); ctx = Context(raw); ctx.check()
        assert cfg['decoder_config']['modifiers'] == [16, 18] and len(cfg['decoder_config']['alphabet']) == 57, cfg
        self.alphabet = cfg['decoder_config']['alphabet']
        self.core = Core(ctx)
        for k in ('vw', 'vb', 'mw', 'mb'): self.register_buffer(k, _t(heads[k]))

    def forward(self, hand_features, latent, K, V, C):
        x, k, v, c = self.core(hand_features, latent, K, V, C)
        C2 = torch.cat([C[..., 1:], c[..., None]], -1); x = x.reshape(x.shape[0], 768)
        return x @ self.vw.T + self.vb, (x @ self.mw.T + self.mb).view(x.shape[0], -1, 2), k, v, C2
