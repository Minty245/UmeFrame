import math, struct, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boltnn_fb import FB

MODEL_DIR = os.environ.get('FHT_BODY3PT_MODEL_DIR', os.path.expanduser('~/.local/share/frame-hand-tracking/models/body3pt'))
DEFAULT_WRAP = os.path.join(MODEL_DIR, 'delegate_lstm_V81', 'boltnn', 'wrapped_module___loweredModule__.bin')
DEFAULT_CTX = os.path.join(MODEL_DIR, 'delegate_lstm_V81_d0.ctx')
WRAP = os.environ.get('FHT_LSTM_WRAP', DEFAULT_WRAP)
CTX = os.environ.get('FHT_LSTM_CTX', DEFAULT_CTX)

def f32(x): return np.float32(x)

def s32(x):
    x &= 0xffffffff
    return x - 0x100000000 if x >= 0x80000000 else x
def u32(x): return x & 0xffffffff
def s64(x):
    x &= 0xffffffffffffffff
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x
def u64(x): return x & 0xffffffffffffffff

def roundf_half_away(x):
    x = float(np.float32(x))
    return float(np.floor(x + 0.5)) if x >= 0 else float(np.ceil(x - 0.5))

def frexpf(x):
    x = float(np.float32(x))
    if x == 0.0:
        return 0.0, 0
    m, e = math.frexp(x)
    return float(np.float32(m)), e

def gemmlowp_quantize_multiplier(x):
    x = np.float32(x)
    if not (x > 0) or np.isnan(x) or np.isinf(x):
        return 0, 0
    f, e = frexpf(x)
    v = roundf_half_away(np.float32(f * np.float32(2147483648.0)))
    u = u32(int(v))
    mult = s32(u)
    shift = s32(-e)
    if u == 0x80000000:
        mult = 0x40000000
        shift = s32(~e)
    return mult, shift

def gemmlowp_quantize_multiplier_smaller_than_one(x):
    x = np.float32(x)
    if not (x < np.float32(1.0)):
        return False, 0, 0
    if not (x >= np.float32(0.0)) or x == np.float32(0.0):
        return False, 0, 0
    f, e = frexpf(x)
    v = roundf_half_away(np.float32(f * np.float32(2147483648.0)))
    u = u32(int(v))
    mult = s32(u)
    shift = s32(-e)
    if u == 0x80000000:
        mult = 0x40000000
        shift = s32(~e)
    return True, mult, shift

def requantize_short(val, mult, offset, shift):
    val = s32(val); mult = s32(mult); offset = s32(offset); shift = s32(shift)
    if shift > 0:
        lVar7 = s64(mult * val)
        t = s32((shift << 25) & 0xffffffff)
        iVar2 = t >> 25
        if lVar7 >= 0:
            uVar8, uVar1 = 0, 0x40000000
        else:
            uVar8, uVar1 = 0xffffffff, 0xffffffff
        if lVar7 <= -1:
            uVar1 = 0xc0000001
        lVar7 = s64(lVar7 + ((uVar8 << 32) | uVar1))
        if iVar2 < 0:
            sh = -iVar2
            mask = (0xffffffff >> sh) if sh < 32 else 0
        else:
            sh = iVar2
            mask = ((0xffffffff << sh) & 0xffffffff) if sh < 32 else 0
        uVar3 = u32(~mask)
        signbits = u32(lVar7 >> 63)
        add = (signbits >> 1) & 0xffffffff
        uVar5 = u32(u64(lVar7 + add) >> 31)
        uVar4 = 0x7fffffff if mult == -0x80000000 else uVar5
        if val == -0x80000000:
            uVar4 = uVar5
        if iVar2 >= 0:
            res = s32(uVar4) >> iVar2
        else:
            res = s32(u32(uVar4 << (-iVar2)))
        lhs = (s32(uVar3) >> 1) - (s32(uVar4) >> 31)
        rhs = s32(u32(uVar4 & uVar3))
        if lhs < rhs:
            res = s32(res + 1)
    else:
        t = s32((shift * (-0x2000000)) & 0xffffffff)
        iVar2 = t >> 25
        if iVar2 < 0:
            v = s32(val) >> (-iVar2)
        else:
            v = s32(s32(val) << iVar2)
        lVar7 = s64(v * mult)
        if lVar7 >= 0:
            uVar8, uVar1 = 0, 0x40000000
        else:
            uVar8, uVar1 = 0xffffffff, 0xffffffff
        if lVar7 <= -1:
            uVar1 = 0xc0000001
        lVar7 = s64(lVar7 + ((uVar8 << 32) | uVar1))
        signbits = u32(lVar7 >> 63)
        add = (signbits >> 1) & 0xffffffff
        iVar6 = s32(u64(lVar7 + add) >> 31)
        res = 0x7fffffff if v == -0x80000000 else iVar6
        if mult == -0x80000000:
            res = iVar6
    r = s32(res + offset)
    if r > 0x7fff: r = 0x7fff
    if r < -0x8000: r = -0x8000
    return r

def requantize_long(val, mult, offset, shift):
    val = s32(val); mult = s32(mult); offset = s32(offset); shift = s32(shift)
    if shift > 0:
        lVar7 = s64(mult * val)
        t = s32((shift << 25) & 0xffffffff)
        iVar2 = t >> 25
        if lVar7 >= 0:
            uVar8, uVar1 = 0, 0x40000000
        else:
            uVar8, uVar1 = 0xffffffff, 0xffffffff
        if lVar7 <= -1:
            uVar1 = 0xc0000001
        lVar7 = s64(lVar7 + ((uVar8 << 32) | uVar1))
        if iVar2 < 0:
            sh = -iVar2
            mask = (0xffffffff >> sh) if sh < 32 else 0
        else:
            sh = iVar2
            mask = ((0xffffffff << sh) & 0xffffffff) if sh < 32 else 0
        uVar3 = u32(~mask)
        signbits = u32(lVar7 >> 63)
        add = (signbits >> 1) & 0xffffffff
        uVar5 = u32(u64(lVar7 + add) >> 31)
        uVar4 = 0x7fffffff if mult == -0x80000000 else uVar5
        if val == -0x80000000:
            uVar4 = uVar5
        if iVar2 >= 0:
            res = s32(uVar4) >> iVar2
        else:
            res = s32(u32(uVar4 << (-iVar2)))
        lhs = (s32(uVar3) >> 1) - (s32(uVar4) >> 31)
        rhs = s32(u32(uVar4 & uVar3))
        if lhs < rhs:
            res = s32(res + 1)
    else:
        t = s32((shift * (-0x2000000)) & 0xffffffff)
        iVar2 = t >> 25
        if iVar2 < 0:
            v = s32(val) >> (-iVar2)
        else:
            v = s32(s32(val) << iVar2)
        lVar7 = s64(v * mult)
        if lVar7 >= 0:
            uVar8, uVar1 = 0, 0x40000000
        else:
            uVar8, uVar1 = 0xffffffff, 0xffffffff
        if lVar7 <= -1:
            uVar1 = 0xc0000001
        lVar7 = s64(lVar7 + ((uVar8 << 32) | uVar1))
        signbits = u32(lVar7 >> 63)
        add = (signbits >> 1) & 0xffffffff
        iVar6 = s32(u64(lVar7 + add) >> 31)
        res = 0x7fffffff if v == -0x80000000 else iVar6
        if mult == -0x80000000:
            res = iVar6
    return s32(res + offset)

def quantize_value(mant, exp, sign, scale_exp):
    r0 = s32(0x40000000 | ((mant & 0x7fffff) << 7))
    r3 = s32(scale_exp - exp)
    r4 = s32(r3 + 126)
    sh = r4 & 0x3f
    if sh >= 32:
        v = -1 if r0 < 0 else 0
    else:
        v = r0 >> sh
    if r3 > -96:
        v = 0
    if not (r3 > -127):
        v = 0x7fffffff
    if sign != 0:
        v = -v
    return s32(v)

_Q16_CACHE = {}
def quantize_int16_ref(x, scale=1.0/2048.0, zp=0):
    key = (float(np.float32(scale)), int(zp))
    if key not in _Q16_CACHE:
        sc = np.float32(scale)
        f1 = np.float32(np.float32(0x7fff - zp) * sc)
        f2 = np.float32(-np.float32(np.float32(-0x8000 - zp) * sc))
        maxabs = max(float(f1), float(f2))
        n = int(math.ceil(float(np.float32(math.log2(maxabs)))))
        q = float(np.float32(math.ldexp(1.0, n - 31) / float(np.float64(sc))))
        ok, mult, shift = gemmlowp_quantize_multiplier_smaller_than_one(q)
        assert ok, (q, mult, shift)
        _Q16_CACHE[key] = (n, mult, shift)
    n, mult, shift = _Q16_CACHE[key]
    bits = struct.unpack('<I', struct.pack('<f', float(np.float32(x))))[0]
    mant = bits & 0x7fffff
    exp = (bits >> 23) & 0xff
    sign = bits >> 31
    v = quantize_value(mant, exp, sign, n)
    return requantize_short(v, mult, zp, shift)

_LUT = None
def get_lut():
    global _LUT
    if _LUT is None:
        vals = np.empty(65536, dtype=np.uint16)
        for idx in range(65536):
            i = idx - 32768
            x = float(i) / 2048.0
            # lround: round half away from zero
            y = 65536.0 / (1.0 + math.exp(-x))
            v = int(math.floor(y + 0.5)) if y >= 0 else int(math.ceil(y - 0.5))
            if v < 0: v = 0
            if v > 65535: v = 65535
            vals[idx] = v
        _LUT = vals
    return _LUT

def sat16(v):
    if v > 32767: return 32767
    if v < -32768: return -32768
    return v
def sat8(v):
    if v > 127: return 127
    if v < -128: return -128
    return v

def decode_fi(words):
    out = []
    for blk in range(len(words)//64):
        sw = words[blk*64:blk*64+32]
        bw = words[blk*64+32:blk*64+64]
        for j in range(32):
            w = int(sw[j]); b = int(bw[j]); b = b-0x100000000 if b>=0x80000000 else b
            scale12 = (((~w >> 16) & 1) << 11) | ((w & 0x3ff) << 1) | ((w >> 31) & 1)
            exp = (w >> 10) & 0x1f
            shape = ((w >> 15) & 1) << 2 | ((w >> 17) & 3)
            outbias = (((w >> 23) & 0xff) << 4) | (((w >> 22) & 1) << 3) | ((w >> 19) & 7)
            out.append(dict(scale12=scale12, exp=exp, shape=shape, outbias=outbias, bias=b, word=w))
    return out

def hmx_u8_cvt_ref(acc, inbias, exp, shape, scale, outbias, relu_enable, arg7,
                   fraction_only, jam_disable, extra8):
    MASK64=(1<<64)-1
    MASK128=(1<<128)-1
    def s64(v):
        v &= MASK64
        return v-(1<<64) if v>>63 else v
    def s16(v):
        v &= 0xffff
        return v-0x10000 if v>>15 else v
    # 1 add inbias
    rax = (int(acc) + int(inbias)) & MASK64
    extra_cond = ((extra8 & 0xffff)!=0) and (exp & 0xffff)>=9
    if extra_cond:
        r10 = (rax << 8) & MASK64
        ecx = (exp - 8) & 0xff
    else:
        r10 = rax
        ecx = exp & 0xffffffff
    neg = (r10 >> 63)!=0
    A=0x7fff00000; B=0x7fff80000
    rdi = A if neg else B
    if (shape & 0xffff) != 3: rdi = B
    # cmp $3,%r8w signed 16-bit > 3
    if s16(shape & 0xffff) > 3: rdi = A
    rsi = rdi if not neg else B
    rdx = (r10 << (ecx & 63)) & MASK64
    rax_shift = rdx >> 33
    if neg:
        ovf = (rax_shift >= 0x7fffffff)
    else:
        ovf = (rax_shift != 0)
    rbx = (rdx & 0x1fff00000) | ((1<<34) if neg else 0) | ((1<<33) if ovf else 0)
    bp = ((jam_disable & 0xffff) | (arg7 & 0xffff)) & 0xffff
    if bp == 0 and rbx != 0:
        rbx |= (1<<19)
    if (shape & 0xffff) != 7:
        rsi = rdi
    rsi &= rbx
    rax2 = rsi >> 19
    rcx = s16(rax2 & 0xffff)
    sh = shape & 0xffff
    if sh == 1:
        rcx = rcx if rcx < 0 else 0
    elif sh == 2:
        rcx = rcx if rcx > 0 else 0
    elif sh == 3:
        if rsi == 0:
            rcx = 0
        else:
            signmask = -1 if ((rsi << 29) & MASK64) >> 63 else 0
            rcx = rcx ^ signmask
    elif sh == 4:
        if r10 == 0:
            rcx = 0
        else:
            rcx = (~rcx) & MASK64
            if rcx >> 63: rcx -= (1<<64)
    elif sh == 5:
        rcx = (~rcx) & MASK64
        if rcx >> 63: rcx -= (1<<64)
        if neg:
            pass
        else:
            rcx = 0
    elif sh == 6:
        # if r10<=0 ->0 else ~rcx
        if s64(r10) <= 0:
            rcx = 0
        else:
            rcx = (~rcx) & MASK64
            if rcx >> 63: rcx -= (1<<64)
    elif sh == 7:
        if r10 == 0:
            rcx = 0
        else:
            signmask = -1 if ((rsi << 29) & MASK64) >> 63 else 0
            rcx = (rcx ^ signmask) & MASK64
            rcx = (~rcx) & MASK64
            if rcx >> 63: rcx -= (1<<64)
    # rcx is signed64
    rcx = (rcx << 19) & MASK64
    rsi_val = rcx if fraction_only == 0 else (rcx & 0x7ff80000)
    scale_i = s16(scale & 0xffff)
    rdi2 = (scale_i << 20) & MASK64
    prod = s64(rdi2) * s64(rsi_val)
    outbias_term = ((outbias & 0xffff) << 52) & MASK64
    total = 2*prod + outbias_term
    # arithmetic shift right 52
    res = total >> 52
    # cast16s_to_8s identity
    if relu_enable != 0:
        if res < 0: return 0
        if res > 0xfff: return 0xfff
        return res
    else:
        return res & 0xfff

def load_xpb(buf, Cin, N):
    Cin_pad = ((Cin + 3)//4)*4
    N_pad = ((N + 31)//32)*32
    b = np.frombuffer(buf, dtype=np.int8, count=Cin_pad*N_pad)
    arr = b.reshape(N_pad//32, Cin_pad//4, 32, 4)
    w = np.zeros((N_pad, Cin_pad), dtype=np.int32)
    for nb in range(N_pad//32):
        w[nb*32:(nb+1)*32, :] = arr[nb].transpose(1, 0, 2).reshape(32, Cin_pad)
    return w[:N, :Cin]

class DelegateLstm:
    def __init__(self, wrap_path=None, ctx_path=None, gate_order='ofig'):
        if len(gate_order) != 4 or set(gate_order) != set('ifog'):
            raise ValueError(f'gate_order must be a permutation of ifog, got {gate_order!r}')
        self.gate_order = gate_order
        self._gate_offsets = {ch: idx * 256 for idx, ch in enumerate(gate_order)}
        wrap_path = wrap_path or WRAP
        ctx_path = ctx_path or CTX
        self.raw = open(wrap_path, 'rb').read()
        self.fb = FB(self.raw)
        root = self.fb.root()
        self.tensors = self.fb.get_vec_tables(root, 5)
        self.ctx = open(ctx_path, 'rb').read()
        self.qscale = np.float32(struct.unpack_from('<f', self.ctx, 0)[0]) if False else np.float32(0.04076462984085083)
        self.qzp = 24
        self.outscale = np.float32(0.01583811640739441)
        self.outzp = 0
        # graph0 weights
        wA = self.ctx[0x238050:0x238050+384]
        self.wA = load_xpb(wA, 12, 32).astype(np.int64)
        fiA_words = np.frombuffer(self.ctx, dtype='<u4', count=64, offset=0x238a50)
        self.fiA = decode_fi(fiA_words)
        wB = self.ctx[0x4f50:0x4f50+2304000]
        self.wB = load_xpb(wB, 9000, 256).astype(np.int64)
        fiB_words = np.frombuffer(self.ctx, dtype='<u4', count=512, offset=0x238b50)
        self.fiB = decode_fi(fiB_words)
        # wrapper tensors
        self.T = []
        for t in self.tensors:
            name = self.fb.get_string(t, 0)
            dims = self.fb.get_vec_u32(t, 1)
            data = self.fb.get_vec_bytes(t, 4)
            scale = None; zp = None
            fo = self.fb.field(t, 3)
            if fo:
                p = t + fo
                scale = struct.unpack_from('<f', self.raw, p)[0]
                zp = struct.unpack_from('<i', self.raw, p+4)[0]
            self.T.append(dict(name=name, dims=dims, data=data, scale=scale, zp=zp))
        self.Wx_u8 = np.frombuffer(self.T[5]['data'], dtype=np.uint8).reshape(32,72,32,4).transpose(0,2,1,3).reshape(1024,288).astype(np.int64)
        self.Bx = np.frombuffer(self.T[6]['data'], dtype='<i4').astype(np.int64)
        self.Wh_u8 = np.frombuffer(self.T[7]['data'], dtype=np.uint8).reshape(32,64,32,4).transpose(0,2,1,3).reshape(1024,256).astype(np.int64)
        self.Bh = np.frombuffer(self.T[8]['data'], dtype='<i4').astype(np.int64)
        self.fc1_W = np.frombuffer(self.T[13]['data'], dtype='<f4').reshape(64,256).astype(np.float32)
        self.fc1_b = np.frombuffer(self.T[14]['data'], dtype='<f4').astype(np.float32)
        self.fc2_W = np.frombuffer(self.T[17]['data'], dtype='<f4').reshape(42,64).astype(np.float32)
        self.fc2_b = np.frombuffer(self.T[18]['data'], dtype='<f4')[:42].astype(np.float32)
        # LSTM ratios
        sc1 = float(np.float32(self.T[1]['scale']))
        scWx = float(np.float32(self.T[5]['scale']))
        ratio_x = float(np.float32(sc1 * scWx * 2048.0))
        self.mult_x, self.shift_x = gemmlowp_quantize_multiplier(ratio_x)
        sc_h = 0.0078125
        scWh = float(np.float32(self.T[7]['scale']))
        ratio_h = float(np.float32(sc_h * scWh * 2048.0))
        self.mult_h, self.shift_h = gemmlowp_quantize_multiplier(ratio_h)
        self.lut = get_lut()

    def hmx_conv(self, x_u8, w_s8, fi):
        # x_u8 [M,Cin], w_s8 [Cout,Cin]
        M, Cin = x_u8.shape
        Cout = w_s8.shape[0]
        acc = (x_u8.astype(np.int64) @ w_s8.T.astype(np.int64)).astype(np.int64)
        out = np.empty((M, Cout), dtype=np.uint8)
        for j in range(Cout):
            f = fi[j]
            assert f['shape'] == 0
            for i in range(M):
                st = hmx_u8_cvt_ref(int(acc[i, j]), f['bias'], f['exp'], f['shape'],
                                    f['scale12'], f['outbias'], 1, 1, 0, 0, 0)
                out[i, j] = (st >> 4) & 0xff
        return out

    def quantize_fb(self, x, scale, zp):
        # HTP Quantize@FB.Ff (libQnnHtpV69 quantize execute, 0x350380):
        # satub(convert_sf2w(sfadd(sfmpy(x, float32(1/scale)), float32(zp))))
        # convert_sf2w uses the default IEEE round-to-nearest-even mode (not :chop).
        x = np.asarray(x, dtype=np.float32)
        recip = np.float32(1.0) / np.float32(scale)
        t = np.float32(x * recip)
        t = np.float32(t + np.float32(zp))
        q = np.rint(t).astype(np.int64)
        return np.clip(q, 0, 255).astype(np.uint8)

    def graph0(self, features):
        # features float32 [3,3012] frame-major
        x = np.asarray(features, dtype=np.float32).reshape(3, 3012)
        q = self.quantize_fb(x, self.qscale, self.qzp)  # [3,3012]
        # branch B: 3 frames x first 3000 features flattened frame-major
        qB = q[:, :3000].reshape(1, 9000).astype(np.int64)
        outB = self.hmx_conv(qB, self.wB, self.fiB).reshape(256)
        # branch A: 3 frames x last 12 features
        qA = q[:, 3000:3012].astype(np.int64)
        outA = self.hmx_conv(qA, self.wA, self.fiA)  # [3,32]
        outA_last = outA[2].astype(np.int64)
        lin = np.clip((outA_last * 19926 + 16384) >> 15, 0, 255).astype(np.uint8)
        return np.concatenate([outB, lin]).astype(np.uint8)

    def quant_hidden(self, h):
        return self.quantize_fb(np.asarray(h, dtype=np.float32).reshape(256), 1.0/128.0, 128)

    def dequant_hidden(self, q):
        return ((q.astype(np.int32) - 128).astype(np.float32) * np.float32(1.0/128.0)).astype(np.float32)

    def lstm_step(self, Ax, Ah, cell_in):
        Ax = np.asarray(Ax, dtype=np.int64).reshape(288)
        Ah = np.asarray(Ah, dtype=np.int64).reshape(256)
        cell_in = np.asarray(cell_in, dtype=np.float32).reshape(256)
        # cell input quantization to int16
        cell_i16 = np.array([quantize_int16_ref(float(x), 1.0/2048.0, 0) for x in cell_in], dtype=np.int64)
        x_gemm = self.Wx_u8 @ Ax
        sumA_x = -int(Ax.sum()) * 128
        h_gemm = self.Wh_u8 @ Ah
        sumA_h = -int(Ah.sum()) * 128
        gates_raw = np.empty(1024, dtype=np.int64)
        for j in range(1024):
            xv = int(x_gemm[j]) + sumA_x + int(self.Bx[j])
            hv = int(h_gemm[j]) + sumA_h + int(self.Bh[j])
            xr = requantize_long(xv, self.mult_x, 0, self.shift_x)
            hr = requantize_long(hv, self.mult_h, 0, self.shift_h)
            g = sat16(s32(xr + hr))
            gates_raw[j] = (g ^ 0x8000) & 0xffff
        # activation
        gates = np.empty(1024, dtype=np.int64)
        for j in range(768):
            gates[j] = int(self.lut[gates_raw[j]])
        for j in range(768, 1024):
            idx = 2 * int(gates_raw[j]) - 32768
            if idx < 0: idx = 0
            elif idx > 65535: idx = 65535
            gates[j] = int(self.lut[idx])
        h_out = np.empty(256, dtype=np.uint8)
        cell_out_i16 = np.empty(256, dtype=np.int64)
        ig_off = self._gate_offsets['i']
        fg_off = self._gate_offsets['f']
        og_off = self._gate_offsets['o']
        gg_off = self._gate_offsets['g']
        for j in range(256):
            cprev = int(cell_i16[j])
            # Default is empirical [o, f, i, g]; firmware nnOpLstmExecuteCore
            # uses [i, f, o, g] (select with gate_order='ifog').
            ig = int(gates[ig_off + j])
            fg = int(gates[fg_off + j])
            og = int(gates[og_off + j])
            gg = int(gates[gg_off + j])
            t1 = (cprev * fg) >> 16
            t2 = ((gg - 0x8000) * ig) >> 20
            cnew = sat16(s32(t1 + t2))
            cell_out_i16[j] = cnew
            c2 = sat16(s32(cnew << 1))
            lutv = int(self.lut[c2 + 32768]) - 0x8000
            hv = (lutv * og) >> 24
            hb = sat8(hv) ^ 0x80
            h_out[j] = hb & 0xff
        cell_out = (cell_out_i16.astype(np.float32) * np.float32(1.0/2048.0)).astype(np.float32)
        return h_out.copy(), h_out.copy(), cell_out

    def forward(self, features, hidden_in, cell_in):
        T1 = self.graph0(features)  # [288] uint8
        T3 = self.quant_hidden(hidden_in)  # [256] uint8
        T11, T9, T10 = self.lstm_step(T1, T3, cell_in)
        T12 = self.dequant_hidden(T11)  # [256] float
        T15 = (self.fc1_W @ T12 + self.fc1_b).astype(np.float32)
        T16 = np.maximum(T15, np.float32(0.0))
        T19 = (self.fc2_W @ T16 + self.fc2_b).astype(np.float32)
        T20 = T19.reshape(1,1,14,3)
        T21 = self.dequant_hidden(T9)
        return T20, T21, T10, dict(T1=T1, T3=T3, T11=T11, T9=T9, T10=T10, T15=T15, T19=T19)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Run the quantized delegate_lstm_V81 wrapper on synthetic features.')
    ap.add_argument('--wrap', default=None, help='wrapped_module___loweredModule__.bin path (default: local model dir / FHT_LSTM_WRAP)')
    ap.add_argument('--ctx', default=None, help='delegate_lstm_V81_d0.ctx path (default: local model dir / FHT_LSTM_CTX)')
    args = ap.parse_args()
    m = DelegateLstm(args.wrap, args.ctx)
    rng = np.random.default_rng(0)
    feat = rng.normal(0.0, 1.0, size=(3,3012)).astype(np.float32)
    hid = rng.normal(0.0, 0.5, size=(256,)).astype(np.float32)
    cell = rng.normal(0.0, 0.5, size=(256,)).astype(np.float32)
    out = m.forward(feat, hid, cell)
    T20, T21, T10, dbg = out
    print('T1', dbg['T1'].shape, dbg['T1'].min(), dbg['T1'].max(), dbg['T1'].mean())
    print('T3', dbg['T3'].min(), dbg['T3'].max())
    print('T11', dbg['T11'].min(), dbg['T11'].max(), dbg['T11'].mean())
    print('T10', T10.min(), T10.max())
    print('T15', dbg['T15'][:8])
    print('T20 shape', T20.shape, 'minmax', T20.min(), T20.max())
    print('T20', T20.reshape(14,3)[:5])
    print('T21', T21.min(), T21.max(), T21[:8])
