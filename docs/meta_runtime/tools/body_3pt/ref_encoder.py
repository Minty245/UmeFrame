import sys, ctypes, time, os, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dec_encoder import EncDec
from ref_dlstm import decode_fi, hmx_u8_cvt_ref

MODEL_DIR = os.environ.get('FHT_BODY3PT_MODEL_DIR', os.path.expanduser('~/.local/share/frame-hand-tracking/models/body3pt'))
DEFAULT_CTX = os.environ.get('FHT_ENCODER_CTX', os.path.join(MODEL_DIR, 'delegate_encoder_V81_d0.ctx'))
SEGB = {1: 0x1a9d0, 4: 0x1a9d0, 5: 0x25a9d0}

def prod(d):
    n = 1
    for x in d:
        n *= int(x)
    return n

def load_dec(ctx_path=None):
    ctx_path = ctx_path or DEFAULT_CTX
    data = open(ctx_path, 'rb').read()
    dec = EncDec(data, 0x21dc, 0x2590, 0x2bf8, 0x19628, SEGB, 3, 5, 'enc')
    return data, dec

def _load_quant_lib(libpath=None):
    # Load the optional C quantizer; return None to use the exact NumPy path.
    if libpath == 'none':
        return None
    if libpath is None:
        libpath = os.environ.get('FHT_ENCQUANT_LIB')
    if libpath is None:
        cache = os.path.expanduser('~/.cache/frame-hand-tracking/body3pt/libencquant.so')
        if os.path.exists(cache):
            libpath = cache
    if libpath is None:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'encquant.c')
        cache = os.path.expanduser('~/.cache/frame-hand-tracking/body3pt/libencquant.so')
        if os.path.exists(src):
            try:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                subprocess.run(['cc', '-O2', '-shared', '-fPIC', src, '-o', cache], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                libpath = cache
            except Exception:
                libpath = None
    if libpath is None:
        return None
    lib = ctypes.CDLL(libpath)
    lib.quant_enc_u8.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return lib

def quantize_enc_u8_numpy(acc, bias, exp, scale12):
    # Bit-exact NumPy port of encquant.c quant_enc_u8 (validated against the C library).
    acc = np.ascontiguousarray(acc, dtype=np.int64)
    bias = np.asarray(bias, dtype=np.int32).astype(np.int64)
    exp = np.asarray(exp, dtype=np.uint64)
    sc = np.asarray(scale12, dtype=np.int16).astype(np.int64)
    rax = (acc + bias).astype(np.uint64)
    neg = (rax >> np.uint64(63)) != 0
    rdx = rax << (exp & np.uint64(63))
    rax_shift = rdx >> np.uint64(33)
    ovf = np.where(neg, rax_shift >= np.uint64(0x7fffffff), rax_shift != 0)
    rbx = (rdx & np.uint64(0x1fff00000)) | (neg.astype(np.uint64) * (np.uint64(1) << np.uint64(34))) | (ovf.astype(np.uint64) * (np.uint64(1) << np.uint64(33)))
    rsi = np.uint64(0x7fff80000) & rbx
    rax2 = rsi >> np.uint64(19)
    low = (rax2 & np.uint64(0xffff)).astype(np.int64)
    rcx16 = (low ^ 0x8000) - 0x8000
    res = (sc[None, :] * rcx16 + 32768) >> 12
    st = np.clip(res, 0, 0xfff)
    return ((st >> 4) & 0xff).astype(np.uint8)

class EncRunner:
    def __init__(self, inputs=None, libpath=None, ctx_path=None):
        self.data, self.dec = load_dec(ctx_path)
        self.vtcm = np.zeros(16 * 1024 * 1024, dtype=np.uint8)
        self.seg2 = np.zeros(4 * 1024 * 1024, dtype=np.uint8)
        self.seg3 = np.zeros(4 * 1024 * 1024, dtype=np.uint8)
        if inputs is None:
            inputs = [np.zeros((2, 1, 480, 640), dtype=np.uint8),
                      np.zeros((2, 1, 512, 640), dtype=np.uint8)]
        self.inputs = [np.ascontiguousarray(x, dtype=np.uint8) for x in inputs]
        self.lib = _load_quant_lib(libpath)
        self.done = 0

    # ---------- physical memory ----------
    def addr(self, b):
        if b is None:
            return ('zero', 0)
        if b[0] == 'seg':
            return ('seg%d' % b[1], b[2])
        if b[0] == 'file':
            fileoff, seg, off = b[1], b[2], b[3]
            if seg == 1:
                return ('vtcm', off)
            if seg in (4, 5):
                return ('file', fileoff)
            raise ValueError('bad file block %r' % (b,))
        raise ValueError('bad block %r' % (b,))

    def read_mem(self, space, off, n):
        if space == 'vtcm':
            return self.vtcm[off:off + n].copy()
        if space == 'seg2':
            return self.seg2[off:off + n].copy()
        if space == 'seg3':
            return self.seg3[off:off + n].copy()
        if space == 'file':
            return np.frombuffer(self.data, dtype=np.uint8, count=n, offset=off).copy()
        if space == 'zero':
            return np.zeros(n, dtype=np.uint8)
        raise ValueError(space)

    def write_mem(self, space, off, arr):
        arr = np.asarray(arr, dtype=np.uint8).reshape(-1)
        n = arr.size
        if space == 'vtcm':
            self.vtcm[off:off + n] = arr
        elif space == 'seg2':
            self.seg2[off:off + n] = arr
        elif space == 'seg3':
            self.seg3[off:off + n] = arr
        else:
            raise ValueError('write to %s' % space)

    def read_block(self, b, n):
        sp, off = self.addr(b)
        return self.read_mem(sp, off, n)

    def write_block(self, b, arr):
        sp, off = self.addr(b)
        self.write_mem(sp, off, arr)

    # ---------- shapes and CB tensors ----------
    def shape(self, t):
        sh = t.get('shape')
        if not isinstance(sh, dict) or sh.get('kind') != 'shape':
            # pre-shared shape slot 5: final encoder output [1,150,4,5]
            return [1, 150, 4, 5], [1, 150, 4, 5], [0, 0, 0, 0]
        return sh['raw'], sh['eff'], sh['flagbytes']

    def cb_read_eff(self, t):
        raw, eff, flags = self.shape(t)
        N, rH, rW, rC = raw
        _, eH, eW, eC = eff
        Hb, Wt, Cg = eH // 8, eW // 8, eC // 32
        nb = N * Hb * Wt * Cg
        blocks = t.get('blocks_used') or []
        if len(blocks) != nb:
            raise ValueError('T%s blocks %d != %d (raw %s eff %s)' % (t.get('slot'), len(blocks), nb, raw, eff))
        out = np.empty((nb, 2048), dtype=np.uint8)
        for i, b in enumerate(blocks):
            out[i] = self.read_block(b, 2048)
        return out.reshape(N, Hb, Wt, Cg, 8, 8, 32).transpose(0, 1, 4, 2, 5, 3, 6).reshape(N, eH, eW, eC)

    def cb_read_raw(self, t, pad_c=False):
        raw, eff, flags = self.shape(t)
        N, rH, rW, rC = raw
        _, eH, eW, eC = eff
        fH, fW = flags[1], flags[2]
        effarr = self.cb_read_eff(t)
        if fH + rH > eH or fW + rW > eW:
            raise ValueError('raw window out of eff: T%s raw %s eff %s fl %s' % (t.get('slot'), raw, eff, flags))
        arr = effarr[:, fH:fH + rH, fW:fW + rW, :rC]
        if pad_c:
            out = np.zeros((N, rH, rW, eC), dtype=np.uint8)
            out[:, :, :, :rC] = arr
            return out
        return arr

    def cb_write_eff(self, t, effarr):
        raw, eff, flags = self.shape(t)
        N, rH, rW, rC = raw
        _, eH, eW, eC = eff
        if tuple(effarr.shape) != (N, eH, eW, eC):
            raise ValueError('write eff shape %s != %s' % (effarr.shape, (N, eH, eW, eC)))
        Hb, Wt, Cg = eH // 8, eW // 8, eC // 32
        blocks = t.get('blocks_used') or []
        if len(blocks) != N * Hb * Wt * Cg:
            raise ValueError('write blocks mismatch T%s' % t.get('slot'))
        out = np.ascontiguousarray(effarr).reshape(N, Hb, 8, Wt, 8, Cg, 32).transpose(0, 1, 3, 5, 2, 4, 6).reshape(-1, 2048)
        for i, b in enumerate(blocks):
            self.write_block(b, out[i])

    def cb_write_raw(self, t, arr):
        raw, eff, flags = self.shape(t)
        N, rH, rW, rC = raw
        _, eH, eW, eC = eff
        fH, fW = flags[1], flags[2]
        if tuple(arr.shape) != (N, rH, rW, arr.shape[3]):
            raise ValueError('write raw shape mismatch %s' % (arr.shape,))
        if arr.shape[3] > rC or arr.shape[3] > eC:
            raise ValueError('write raw channel mismatch %s rawC %d' % (arr.shape, rC))
        if fH + rH > eH or fW + rW > eW:
            raise ValueError('write raw window out of eff T%s raw %s eff %s fl %s' % (t.get('slot'), raw, eff, flags))
        effarr = np.zeros((N, eH, eW, eC), dtype=np.uint8)
        effarr[:, fH:fH + rH, fW:fW + rW, :arr.shape[3]] = arr
        self.cb_write_eff(t, effarr)

    # ---------- helpers ----------
    def read_fi_words(self, t):
        raw, eff, flags = self.shape(t)
        n = prod(raw)
        b = self.read_block(t['block'], n * 4)
        return np.frombuffer(b, dtype='<u4').copy()

    def read_fi_i32(self, t):
        raw, eff, flags = self.shape(t)
        n = prod(raw)
        b = self.read_block(t['block'], n * 4)
        return np.frombuffer(b, dtype='<u4').copy()

    def quantize(self, acc, decfi):
        acc = np.ascontiguousarray(acc, dtype=np.int64)
        npix = acc.shape[0]
        bias = np.array([d['bias'] for d in decfi], dtype=np.int32)
        exp = np.array([d['exp'] for d in decfi], dtype=np.uint16)
        sc = np.array([d['scale12'] for d in decfi], dtype=np.uint16)
        if self.lib is None:
            return quantize_enc_u8_numpy(acc, bias, exp, sc)
        out = np.empty((npix, 32), dtype=np.uint8)
        self.lib.quant_enc_u8(acc.ctypes.data, npix, bias.ctypes.data, exp.ctypes.data, sc.ctypes.data, out.ctypes.data)
        return out

    # ---------- ops ----------
    def op_inputslice(self, op):
        ins = [x['tensor'] for x in op['inputs']]
        off = ins[1]['words']
        batch, row = int(off[0]), int(off[1])
        idx = int(ins[3]['words'][3])
        img = self.inputs[idx][batch, 0, row:row + 8, :]
        if img.shape != (8, 640):
            raise ValueError('input slice shape %s' % (img.shape,))
        out = op['outputs'][0]
        self.write_block(out['block'], img.reshape(-1))

    def op_w2v(self, op):
        ti = op['inputs'][0]['tensor']
        to = op['outputs'][0]
        fmt = ti['fmt']
        raw, eff, flags = self.shape(ti)
        n = prod(eff)
        if fmt in ('fi', 'Fi'):
            n *= 4
        elif fmt in ('xpb', 'Xpb', 'xwb', 'Xwb'):
            pass
        else:
            raise ValueError('w2v fmt %s' % fmt)
        b = self.read_block(ti['block'], n)
        self.write_block(to['block'], b)

    def op_dma_act(self, op):
        ti = op['inputs'][0]['tensor']
        to = op['outputs'][0]
        b = self.read_block(ti['blocks_used'][0], 2048)
        self.write_block(to['blocks_used'][0], b)

    def op_concat(self, op):
        ins = op['inputs']
        at = ins[0]['tensor']
        if at['fmt'] == 'ni':
            axis = int(at['word'])
        elif at['fmt'] == 'fi':
            v = self.read_fi_i32(at)
            axis = int(v[0])
        else:
            raise ValueError('concat axis fmt %s' % at['fmt'])
        arrs = []
        for x in ins[1:]:
            t = x['tensor']
            raw, eff, flags = self.shape(t)
            n = prod(raw)
            b = self.read_block(t['block'], n)
            arrs.append(np.frombuffer(b, dtype=np.uint8).reshape(raw))
        outarr = np.concatenate(arrs, axis=axis)
        to = op['outputs'][0]
        oraw, oeff, oflags = self.shape(to)
        if tuple(outarr.shape) != tuple(oraw):
            raise ValueError('concat shape %s != %s op%d' % (outarr.shape, oraw, op['i']))
        self.write_block(to['block'], outarr.reshape(-1))

    def op_flat_from_vtcm(self, op):
        ti = op['inputs'][0]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        n = prod(raw)
        b = self.read_block(ti['block'], n)
        self.write_block(to['block'], b)

    def op_flat_to_vtcm(self, op):
        ti = op['inputs'][0]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        n = prod(raw)
        b = self.read_block(ti['block'], n)
        self.write_block(to['block'], b)

    def op_pool(self, op):
        ti = op['inputs'][0]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        n = prod(raw)
        arr = np.frombuffer(self.read_block(ti['block'], n), dtype=np.uint8).reshape(raw)
        N, H, W, C = raw
        if H % 4 or W % 4 or N != 1:
            raise ValueError('pool shape %s' % (raw,))
        out = arr.reshape(N, H // 4, 4, W // 4, 4, C).sum(axis=(2, 4), dtype=np.uint16)
        out = ((out + 8) >> 4).astype(np.uint8)
        oraw, oeff, oflags = self.shape(to)
        if tuple(out.shape) != tuple(oraw):
            raise ValueError('pool out %s != %s' % (out.shape, oraw))
        self.write_block(to['block'], out.reshape(-1))

    def op_pad(self, op):
        ti = op['inputs'][0]['tensor']
        p = op['inputs'][1]['tensor']
        f = op['inputs'][2]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        arr = np.frombuffer(self.read_block(ti['block'], prod(raw)), dtype=np.uint8).reshape(raw)
        pv = self.read_fi_i32(p).astype(np.int64)
        fv = np.frombuffer(self.read_block(f['block'], 4), dtype='<f4')[0]
        fill = int(round(float(fv))) & 0xff
        pads = [(int(pv[d]), int(pv[4 + d])) for d in range(4)]
        out = np.pad(arr, pads, mode='constant', constant_values=fill)
        oraw, oeff, oflags = self.shape(to)
        if tuple(out.shape) != tuple(oraw):
            raise ValueError('pad out %s != %s' % (out.shape, oraw))
        self.write_block(to['block'], out.reshape(-1))

    def op_slice(self, op):
        ti = op['inputs'][0]['tensor']
        st = self.read_fi_i32(op['inputs'][1]['tensor']).astype(np.int64)
        en = self.read_fi_i32(op['inputs'][2]['tensor']).astype(np.int64)
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        arr = np.frombuffer(self.read_block(ti['block'], prod(raw)), dtype=np.uint8).reshape(raw)
        sl = []
        for d in range(4):
            s = int(st[d])
            e = int(en[d])
            if e < 0 or e > raw[d]:
                e = raw[d]
            sl.append(slice(s, e))
        out = arr[tuple(sl)]
        oraw, oeff, oflags = self.shape(to)
        if tuple(out.shape) != tuple(oraw):
            raise ValueError('slice out %s != %s' % (out.shape, oraw))
        self.write_block(to['block'], out.reshape(-1))

    def op_slicepad(self, op):
        ti = op['inputs'][0]['tensor']
        offt = op['inputs'][2]['tensor']
        off = offt['words']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        oraw, oeff, oflags = self.shape(to)
        arr = np.frombuffer(self.read_block(ti['block'], prod(raw)), dtype=np.uint8).reshape(raw)
        sl = tuple(slice(int(off[d]), int(off[d]) + int(oraw[d])) for d in range(4))
        out = arr[sl]
        if tuple(out.shape) != tuple(oraw):
            raise ValueError('slicepad out %s != %s' % (out.shape, oraw))
        self.write_block(to['block'], out.reshape(-1))

    def op_force_crouton(self, op):
        ti = op['inputs'][0]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        arr = np.frombuffer(self.read_block(ti['block'], prod(raw)), dtype=np.uint8).reshape(raw)
        oraw, oeff, oflags = self.shape(to)
        if tuple(arr.shape) != tuple(oraw):
            raise ValueError('crouton raw %s != %s' % (arr.shape, oraw))
        self.cb_write_raw(to, arr)

    def op_force_flat(self, op):
        ti = op['inputs'][0]['tensor']
        to = op['outputs'][0]
        arr = self.cb_read_raw(ti)
        oraw, oeff, oflags = self.shape(to)
        if tuple(arr.shape) != tuple(oraw):
            raise ValueError('flat raw %s != %s' % (arr.shape, oraw))
        self.write_block(to['block'], arr.reshape(-1))

    def op_transpose_impl(self, op):
        ti = op['inputs'][0]['tensor']
        pt = op['inputs'][2]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        arr = np.frombuffer(self.read_block(ti['block'], prod(raw)), dtype=np.uint8).reshape(raw)
        perm = tuple(int(x) for x in self.read_fi_i32(pt))
        out = np.transpose(arr, perm)
        oraw, oeff, oflags = self.shape(to)
        if tuple(out.shape) != tuple(oraw):
            raise ValueError('transpose_impl %s != %s' % (out.shape, oraw))
        self.write_block(to['block'], out.reshape(-1))

    def op_transpose2d(self, op):
        ti = op['inputs'][0]['tensor']
        pt = op['inputs'][1]['tensor']
        to = op['outputs'][0]
        arr = self.cb_read_raw(ti)
        perm = tuple(int(x) for x in self.read_fi_i32(pt))
        out = np.transpose(arr, perm)
        oraw, oeff, oflags = self.shape(to)
        if tuple(out.shape) != tuple(oraw):
            raise ValueError('transpose2d %s != %s' % (out.shape, oraw))
        self.cb_write_raw(to, out)

    def op_dequant(self, op):
        ti = op['inputs'][0]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        n = prod(raw)
        arr = np.frombuffer(self.read_block(ti['block'], n), dtype=np.uint8).astype(np.float32)
        iface = ti.get('iface') or {}
        zp = np.float32(iface.get('zp', 0))
        scale = np.float32(iface.get('scale', 1.0))
        out = ((arr - zp) * scale).astype('<f4')
        self.write_block(to['block'], out.reshape(-1).view(np.uint8))

    def op_s2d(self, op):
        ti = op['inputs'][0]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        rawH, rawW = raw[1], raw[2]
        flag1, flag2 = flags[1], flags[2]
        oraw, oeff, oflags = self.shape(to)
        outH = oraw[1]
        Wout = oeff[2] // 8
        if oeff[3] != 128 or eff[3] != 32:
            raise ValueError('s2d channels in %d out %d' % (eff[3], oeff[3]))
        in_eff = self.cb_read_eff(ti)[0]
        out_eff = np.zeros((1, 8, oeff[2], 128), dtype=np.uint8)
        r6 = (rawW + 7) >> 3
        ncols = r6 * 4
        if ncols > oeff[2]:
            raise ValueError('s2d ncols %d > effW %d' % (ncols, oeff[2]))
        rows = np.arange(outH)
        cols = np.arange(ncols)
        for c in range(4):
            sr = flag1 + 2 * rows + (1 if c >= 2 else 0)
            sc = flag2 + 2 * cols + (1 if c in (0, 2) else 0)
            if sr.max() >= in_eff.shape[0] or sc.max() >= in_eff.shape[1]:
                raise ValueError('s2d index out of range op%d raw %s eff %s fl %s out %s in_eff %s sr %d sc %d' % (op['i'], raw, eff, flags, oraw, in_eff.shape, int(sr.max()), int(sc.max())))
            vals = in_eff[sr[:, None], sc[None, :], :]
            out_eff[0, :outH, :ncols, c * 32:(c + 1) * 32] = vals
        self.cb_write_eff(to, out_eff)

    def op_xpb(self, op):
        ti = op['inputs'][0]['tensor']
        tw = op['inputs'][1]['tensor']
        tf = op['inputs'][2]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        rawH, rawW, rawC = raw[1], raw[2], raw[3]
        effC = eff[3]
        oraw, oeff, oflags = self.shape(to)
        outH, outW, outC = oraw[1], oraw[2], oraw[3]
        if outH != rawH - 2 or outW != rawW - 2:
            raise ValueError('xpb dims')
        rv = self.cb_read_raw(ti)[0]
        inp = np.zeros((rawH, rawW, effC), dtype=np.uint8)
        inp[:, :, :rawC] = rv
        wraw, weff, wflags = self.shape(tw)
        wb = np.frombuffer(self.read_block(tw['block'], prod(weff)), dtype=np.int8)
        acc = np.zeros((outH, outW, 32), dtype=np.float64)
        for t in range(9):
            ky = t // 3
            kx = 2 - (t % 3)
            W = wb[t * 128:(t + 1) * 128].reshape(32, 4).T.astype(np.float64)
            patch = inp[ky:ky + outH, kx:kx + outW, :4].reshape(outH * outW, 4).astype(np.float64)
            acc += (patch @ W).reshape(outH, outW, 32)
        acc64 = np.rint(acc).astype(np.int64)
        decfi = decode_fi(self.read_fi_words(tf))
        q = self.quantize(acc64.reshape(outH * outW, 32), decfi[:32]).reshape(outH, outW, 32)
        outarr = np.zeros((outH, outW, outC), dtype=np.uint8)
        c1 = min(outC, 32)
        outarr[:, :, :c1] = q[:, :, :c1]
        self.cb_write_raw(to, outarr.reshape(1, outH, outW, outC))

    def op_s1_xwb(self, op):
        ti = op['inputs'][0]['tensor']
        tw = op['inputs'][1]['tensor']
        tf = op['inputs'][2]['tensor']
        to = op['outputs'][0]
        raw, eff, flags = self.shape(ti)
        rawH, rawW, rawC = raw[1], raw[2], raw[3]
        effC = eff[3]
        oraw, oeff, oflags = self.shape(to)
        outH, outW, outC = oraw[1], oraw[2], oraw[3]
        outEffC = oeff[3]
        Cgin, Cgout = effC // 32, outEffC // 32
        if outH != rawH - 2 or outW != rawW - 2:
            raise ValueError('s1 dims')
        rv = self.cb_read_raw(ti)[0]
        inp = np.zeros((rawH, rawW, effC), dtype=np.uint8)
        inp[:, :, :rawC] = rv
        wraw, weff, wflags = self.shape(tw)
        wb = np.frombuffer(self.read_block(tw['block'], prod(weff)), dtype=np.int8)
        fiwords = self.read_fi_words(tf)
        decall = decode_fi(fiwords)
        patches = []
        for cg in range(Cgin):
            sub = inp[:, :, cg * 32:(cg + 1) * 32]
            pl = []
            for t in range(9):
                ky = t // 3
                kx = 2 - (t % 3)
                pl.append(sub[ky:ky + outH, kx:kx + outW, :].reshape(outH * outW, 32))
            patches.append(np.concatenate(pl, axis=1).astype(np.float64))
        outarr = np.zeros((outH, outW, outC), dtype=np.uint8)
        for g in range(Cgout):
            acc = np.zeros((outH * outW, 32), dtype=np.float64)
            for cg in range(Cgin):
                base = (g * Cgin + cg) * 9216
                Wmats = []
                for t in range(9):
                    rawtap = wb[base + t * 1024:base + (t + 1) * 1024]
                    W = rawtap.reshape(8, 32, 4).transpose(0, 2, 1).reshape(32, 32).astype(np.float64)
                    Wmats.append(W)
                Wbig = np.concatenate(Wmats, axis=0)
                acc += patches[cg] @ Wbig
            acc64 = np.rint(acc).astype(np.int64)
            decg = decall[g * 32:(g + 1) * 32]
            q = self.quantize(acc64, decg)
            c0 = g * 32
            c1 = min(outC, c0 + 32)
            if c1 > c0:
                outarr[:, :, c0:c1] = q.reshape(outH, outW, 32)[:, :, :c1 - c0]
        self.cb_write_raw(to, outarr.reshape(1, outH, outW, outC))

    def op_s2_xwb(self, op):
        pair_filt=[0x120,0x100,0x20,0]
        pair_woff=[0,4096,6144,8192]
        def filt_dims(f): return ((f>>3)&7)+1,(f&7)+1
        ti=op['inputs'][0]['tensor']; tw=op['inputs'][1]['tensor']; tf=op['inputs'][2]['tensor']; to=op['outputs'][0]
        raw,eff,flags=self.shape(ti); oraw,oeff,oflags=self.shape(to)
        rawHin,rawWin,rawCin=raw[1],raw[2],raw[3]; effHin,effWin,effCin=eff[1],eff[2],eff[3]
        rawHout,rawWout,rawCout=oraw[1],oraw[2],oraw[3]; outEffC=oeff[3]
        Cgin=effCin//32; Cgout=outEffC//32; G=Cgin//4
        wraw,weff,wflags=self.shape(tw)
        wb=np.frombuffer(self.read_block(tw['block'],prod(weff)),dtype=np.int8)
        fiwords=self.read_fi_words(tf)
        in_eff=self.cb_read_eff(ti)[0]
        in5=in_eff.reshape(effHin,effWin,G,4,32)
        out_eff=np.zeros((1,oeff[1],oeff[2],outEffC),dtype=np.uint8)
        for g in range(Cgout):
            dec=decode_fi(fiwords[g*64:(g+1)*64])
            wg=wb[g*G*9216:(g+1)*G*9216]
            acc=np.zeros((rawHout,rawWout,32),dtype=np.float64)
            for grp in range(G):
                for p in range(4):
                    filt=pair_filt[p]; field=(filt>>5)&0x3f; fy,fx=filt_dims(field)
                    woff=grp*9216+pair_woff[p]
                    taps=[]
                    for ty in range(fy):
                        for tx in range(fx):
                            rawtap=wg[woff+len(taps)*1024:woff+(len(taps)+1)*1024]
                            W=rawtap.reshape(8,32,4).transpose(0,2,1).reshape(32,32).astype(np.float64)
                            taps.append((ty,tx,W))
                    cp=p
                    for ty,tx,W in taps:
                        # default mapA: input cell (h+ty, w+1-tx), phase p
                        cidx = 1-tx
                        rows=slice(ty,ty+rawHout)
                        cols=slice(1-tx,1-tx+rawWout)
                        act=in5[rows,cols,grp,cp,:]
                        acc += (act.reshape(-1,32).astype(np.float64) @ W).reshape(rawHout,rawWout,32)
            q=self.quantize(np.rint(acc).astype(np.int64).reshape(-1,32),dec).reshape(rawHout,rawWout,32)
            c0=g*32; c1=min(rawCout,c0+32)
            if c1>c0:
                out_eff[0,:rawHout,:rawWout,c0:c1]=q[:,:,:c1-c0]
        self.cb_write_eff(to,out_eff)
    # ---------- dispatch ----------
    def run(self, max_ops=None, verbose=True):
        ops = self.dec.ops
        t0 = time.time()
        for idx, op in enumerate(ops):
            if max_ops is not None and idx >= max_ops:
                break
            cname = op['cname']
            base = cname if cname.startswith('@') else cname.split('@')[0]
            if base in ('Shape', 'Const', '@DummyOp1', '@DummyOp2', '@DummyOp3', '@BlockZap', '@SyncOp', '@DmaCheckpointSet', '@DmaCheckpointWait'):
                pass
            elif base == '*InputSlice':
                self.op_inputslice(op)
            elif base == 'ConvLayer.opt.weights_to_vtcm':
                self.op_w2v(op)
            elif base == 'ConvLayer.opt.activations_to_vtcm_dma':
                self.op_dma_act(op)
            elif base == 'Concat':
                self.op_concat(op)
            elif base in ('flat_from_vtcm', 'flat_to_vtcm'):
                self.op_flat_from_vtcm(op) if base == 'flat_from_vtcm' else self.op_flat_to_vtcm(op)
            elif base == 'BoltnnOpPackage::QuantizedPoolAvg2d.real8':
                self.op_pool(op)
            elif base == 'BoltnnOpPackage::Pad':
                self.op_pad(op)
            elif base == 'BoltnnOpPackage::Slice':
                self.op_slice(op)
            elif base == 'SlicePad_shape_inplace':
                self.op_slicepad(op)
            elif base == 'ForceFormat_Crouton_f2c':
                self.op_force_crouton(op)
            elif base == 'ForceFormat_Flat_c2f':
                self.op_force_flat(op)
            elif base == 'Transpose_impl':
                self.op_transpose_impl(op)
            elif base == 'Transpose.2D':
                self.op_transpose2d(op)
            elif base == 'BoltnnOpPackage::Dequantize.real8':
                self.op_dequant(op)
            elif base == 'ConvLayer_SpaceToDepth_stride2.tcm':
                self.op_s2d(op)
            elif base == 'ConvLayer_s1.opt':
                if op['inputs'][1]['tensor']['fmt'] == 'Xpb':
                    self.op_xpb(op)
                else:
                    self.op_s1_xwb(op)
            elif base == 'ConvLayer_s2.opt':
                self.op_s2_xwb(op)
            elif base == '*OutputSlice':
                self.done += 1
            else:
                raise ValueError('unhandled op %d %s' % (op['i'], cname))
            if verbose and (idx % 100 == 0):
                print('op %d/%d %s %.2fs' % (idx, len(ops), base, time.time() - t0), flush=True)
        return time.time() - t0

    def final_output(self):
        # find OutputSlice op and read its ff input
        for op in self.dec.ops:
            if op['cname'].split('@')[0] == '*OutputSlice':
                ti = op['inputs'][0]['tensor']
                st = op['inputs'][1]['tensor']
                sh = st.get('words')
                n = prod(sh)
                b = self.read_block(ti['block'], n * 4)
                return np.frombuffer(b, dtype='<f4').reshape(sh).copy()
        raise ValueError('no OutputSlice')

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Run the quantized delegate_encoder_V81 on blank 4-view inputs.')
    ap.add_argument('--ctx', default=None, help='delegate_encoder_V81_d0.ctx path (default: local model dir / FHT_ENCODER_CTX)')
    ap.add_argument('--quant-lib', default=None, help='optional libencquant.so path; use none for NumPy')
    args = ap.parse_args()
    r = EncRunner(libpath=args.quant_lib, ctx_path=args.ctx)
    dt = r.run(verbose=True)
    out = r.final_output()
    print('done %.2fs out shape %s min %.6g max %.6g mean %.6g' % (dt, out.shape, out.min(), out.max(), out.mean()))
    print(out.reshape(150,20)[:2])
