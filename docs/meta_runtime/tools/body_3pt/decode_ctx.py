import struct, sys, json
import numpy as np

F32 = lambda x: struct.unpack('<f', struct.pack('<I', int(x) & 0xffffffff))[0]

def parse_stream(a, lo, hi):
    recs = []
    idx = 0
    o = lo
    while o < hi:
        w = int(a[o // 4]); tag = w >> 8; low = w & 0xff
        if tag not in (0x1303ee, 0x1303ef):
            break
        if low != ((0x71 ^ idx) & 0xff):
            break
        j = o + 4
        while j < hi:
            w2 = int(a[j // 4])
            if (w2 >> 8) in (0x1303ee, 0x1303ef) and (w2 & 0xff) == ((0x71 ^ (idx + 1)) & 0xff):
                break
            j += 4
        words = [int(x) for x in a[o // 4 + 1:j // 4]]
        if not words:
            break
        c = words[0] & 0xffffffff
        recs.append(dict(k=o, cls=c & 0x1f, hi=(c >> 28) & 0xf, p=words[1:]))
        idx += 1
        o = j
    return recs

def parse_names(a, hdr_off):
    w0 = int(a[hdr_off // 4]); nw = int(a[hdr_off // 4 + 1])
    ncls = int(a[hdr_off // 4 + 2]); nb = int(a[hdr_off // 4 + 3])
    blob = struct.pack('<%dI' % nw, *[int(x) for x in a[hdr_off // 4 + 2:hdr_off // 4 + 2 + nw]])
    pos = 8
    names = []
    for _ in range(ncls):
        e = blob.find(b'\0', pos)
        names.append(blob[pos:e].decode('latin1')); pos = e + 1
    return names, ncls, nb

class Reader:
    def __init__(self, words):
        self.w = words
        self.i = 0
    def u32(self):
        if self.i >= len(self.w):
            raise ValueError('EOF')
        v = self.w[self.i]; self.i += 1; return v
    def u64(self):
        lo = self.u32(); hi = self.u32()
        return lo | (hi << 32)
    def left(self):
        return len(self.w) - self.i
    def rest(self):
        return self.w[self.i:]

class CtxDec:
    def __init__(self, data, co_off, ct_off, lo, hi, segbases=None, pre_tensors=0, pre_shared=0):
        self.data = data
        self.a = np.frombuffer(data, dtype='<u4')
        self.co, _, _ = parse_names(self.a, co_off)
        self.ct, _, _ = parse_names(self.a, ct_off)
        self.recs = parse_stream(self.a, lo, hi)
        self.seg = segbases or {}
        self.shared = [dict(kind='pre', slot=i+1) for i in range(pre_shared)]
        self.tensors = [dict(slot=i+1, pre=True) for i in range(pre_tensors)]
        self.ops = []
        self.errors = []
        self.parse()

    # --- shared object slots (graph+0x80 vector) ---
    def shared_obj(self, r):
        w = r.u32()
        idx = w & 0x7fffffff
        newflag = (w & 0x80000000) != 0
        if idx == 0:
            self.shared.append(None)
            return len(self.shared) - 1, True
        if idx <= len(self.shared):
            if newflag:
                self.shared[idx - 1] = None
                return idx - 1, True
            return idx - 1, False
        # idx > current size: allocate new at end (code ignores idx)
        if idx != len(self.shared) + 1:
            self.errors.append('shared idx gap %d len %d' % (idx, len(self.shared)))
        self.shared.append(None)
        return len(self.shared) - 1, True

    def parse_iface(self, r):
        slot, isnew = self.shared_obj(r)
        if isnew:
            zp = r.u32(); sc = r.u32()
            obj = dict(kind='iface', zp=zp, scale_bits=sc, scale=F32(sc))
            self.shared[slot] = obj
            return obj
        obj = self.shared[slot]
        if not isinstance(obj, dict) or obj.get('kind') not in ('iface', 'pre'):
            self.errors.append('iface ref to non-iface slot %d' % (slot + 1))
            return obj
        return obj

    def parse_shape(self, r):
        slot, isnew = self.shared_obj(r)
        if not isnew:
            obj = self.shared[slot]
            if not isinstance(obj, dict) or obj.get('kind') not in ('shape', 'pre'):
                self.errors.append('shape ref to non-shape slot %d' % (slot + 1))
            return obj
        hdr = r.u32()
        flags = 0
        if (hdr & 0xffff0000) == 0xcccc0000:
            flags = hdr & 0xffff
            hdr = r.u32()
        raw = []; eff = []; fb = []
        for d in range(4):
            code = hdr & 3
            if code == 0:
                rv = 1; ev = 1; fl = 0
            else:
                w = r.u32()
                fl = (w >> 24) & 0xff
                if code == 1:
                    rv = w & 0xffff
                    ev = (w & 0xffff) + ((w >> 16) & 0xff)
                elif code == 2:
                    rv = w & 0xffffff; ev = rv
                else:
                    rv = w & 0xffffff; ev = rv
            if hdr & 4:
                ev = r.u32()
            if hdr & 8:
                fl = r.u32() & 0xff
            raw.append(rv); eff.append(ev); fb.append(fl)
            hdr >>= 4
        obj = dict(kind='shape', flags=flags, raw=raw, eff=eff, flagbytes=fb, slot=slot + 1)
        self.shared[slot] = obj
        return obj

    def parse_block_pointer(self, r):
        w = r.u32()
        if w == 0:
            return None
        if w < 0x40000000:
            seg = w >> 16; off = (w & 0xffff) * 64
        else:
            seg = w & 0x0fffffff; off = r.u32()
        return self.map_block(seg, off)

    def map_block(self, seg, off):
        base = self.seg.get(seg)
        if base is None:
            return ('seg', seg, off)
        return ('file', base + off, seg, off)

    def parse_blocks(self, r, nblocks):
        out = []
        prev_seg = None
        prev_base = None
        prev_off = None
        def mkb(seg, off):
            return self.map_block(seg, off)
        while len(out) < nblocks:
            w = r.u32()
            if (w & 1) == 0:
                if prev_seg is None:
                    self.errors.append('rel block without seg')
                    out.append(('badrel', w)); continue
                off = w
                out.append(mkb(prev_seg, off))
                prev_off = off
            elif (w & 2) == 0:
                seg = w >> 22
                if seg == 0:
                    if (w & 0x3ffffc) == 0:
                        out.append(None)
                    else:
                        cnt = (w & 0x3ffffc) >> 2
                        out.extend([None] * cnt)
                else:
                    off = (w & 0x3ffffc) << 6
                    prev_seg = seg; prev_base = self.seg.get(seg, 0); prev_off = off
                    out.append(mkb(seg, off))
            elif (w & 4) == 0:
                cnt = w >> 3
                e = r.u32()
                if cnt != 0:
                    prev_seg = cnt; prev_base = self.seg.get(cnt, 0); prev_off = e
                    out.append(mkb(cnt, e))
                else:
                    nrun = e >> 16
                    stride = e & 0xffff
                    if stride >= 0x8000:
                        stride -= 0x10000
                    if prev_seg is None:
                        self.errors.append('fmt4 run without seg')
                    for _ in range(nrun):
                        if prev_off is not None:
                            prev_off += stride
                            out.append(mkb(prev_seg, prev_off))
                        else:
                            out.append(None)
            else:
                if (w & 8) != 0:
                    self.errors.append('fmt2 bad bit8')
                n_extra = (w & 0xf0) >> 4
                base = self.seg.get(1) or 0
                prev_seg = 1; prev_base = base; prev_off = (w >> 20) * 0x800
                out.append(self.map_block(1, (w & 0xfff00) * 8))
                out.append(self.map_block(1, (w >> 20) * 0x800))
                if n_extra:
                    ws = [r.u32() for _ in range(n_extra)]
                    i = 0
                    while i + 3 <= n_extra:
                        w0, w1, w2 = ws[i], ws[i+1], ws[i+2]
                        out.append(self.map_block(1, (w0 & 0xfff) * 0x800))
                        out.append(self.map_block(1, (w0 >> 1 & 0x7ff800)))
                        out.append(self.map_block(1, ((w0 >> 24) & 0xfff) * 0x800))
                        out.append(self.map_block(1, (w1 & 0xfff0) * 0x80))
                        out.append(self.map_block(1, (w1 >> 5 & 0x7ff800)))
                        out.append(self.map_block(1, ((w1 >> 16) & 0xfff) * 0x800))
                        out.append(self.map_block(1, (w2 & 0xfff00) * 8))
                        out.append(self.map_block(1, (w2 >> 20) * 0x800))
                        i += 3
                    rem = ws[i:]
                    if len(rem) == 1:
                        w0 = rem[0]
                        out.append(self.map_block(1, (w0 & 0xfff) * 0x800))
                        out.append(self.map_block(1, (w0 >> 1 & 0x7ff800)))
                    elif len(rem) == 2:
                        w0, w1 = rem
                        out.append(self.map_block(1, (w0 & 0xfff) * 0x800))
                        out.append(self.map_block(1, (w0 >> 1 & 0x7ff800)))
                        out.append(self.map_block(1, ((w0 >> 24) & 0xfff) * 0x800))
                        out.append(self.map_block(1, (w1 & 0xfff0) * 0x80))
                        out.append(self.map_block(1, (w1 >> 5 & 0x7ff800)))
        return out

    def parse_blocktable(self, r):
        w = r.u32()
        nblocks = (w >> 14) & 0x3fff
        if (w & 0x8002000) != 0:
            if (w & 0x3fff) == 0x3fff:
                r.u32()
            if nblocks == 0x3fff:
                nblocks = r.u32()
        link = None
        if (w & 0x40000000) != 0:
            u = r.u32()
            if u & 0x80000000:
                link_idx = u & 0x7fffffff
                block_off = r.u32()
            else:
                link_idx = u >> 16
                block_off = u & 0xffff
            link = (link_idx, block_off)
        if nblocks == 0:
            return dict(link=link, blocks=None)
        blocks = self.parse_blocks(r, nblocks)
        return dict(nblocks=nblocks, link=link, block_off=(link[1] if link else 0), blocks=blocks)

    def parse_tensor(self, r, opdesc=None):
        fw = r.u32()
        fmtidx = fw & 0x7fffffff
        register = (fw & 0x80000000) == 0
        if fmtidx >= len(self.ct):
            raise ValueError('fmt idx %d >= ct %d' % (fmtidx, len(self.ct)))
        fmt = self.ct[fmtidx]
        t = dict(fmt=fmt, fmtidx=fmtidx, register=register)
        if fmt == 's4':
            t['words'] = [r.u32() for _ in range(4)]
        elif fmt == 'ni':
            t['word'] = r.u32()
        else:
            if fmt in ('ff', 'Ff', 'fi', 'Fi'):
                t['iface'] = None
            elif fmt in ('FH', 'fH', 'CH', 'cH', 'fB', 'xpb', 'Xpb'):
                t['iface'] = self.parse_iface(r)
            else:
                raise ValueError('unknown fmt %s' % fmt)
            t['shape'] = self.parse_shape(r)
            if fmt in ('CH', 'cH'):
                t['blocks'] = self.parse_blocktable(r)
            else:
                t['block'] = self.parse_block_pointer(r)
        if register:
            self.tensors.append(t)
            t['slot'] = len(self.tensors)
        else:
            t['slot'] = None
        return t

    def op_common(self, rec, r):
        idlo = r.u32(); idhi = r.u32()
        hi = rec['hi']
        extras = []
        k = hi & 3
        if k == 0:
            extras = [r.u32(), r.u32()]
        elif k == 2:
            extras = [r.u32()]
        elif k == 3:
            extras = [r.u32()]
        return dict(idlo=idlo, idhi=idhi, extras=extras)

    def read_inputs(self, r, n, op):
        ins = []
        for _ in range(n):
            ref = r.u32()
            idx = ref - 1
            if idx < len(self.tensors):
                ins.append(dict(ref=ref, slot=idx + 1, tensor=self.tensors[idx]))
            else:
                ins.append(dict(ref=ref, slot=idx + 1, tensor=None, unresolved=True))
                self.errors.append('unresolved input ref %d (have %d tensors)' % (ref, len(self.tensors)))
        return ins

    def parse(self):
        for ridx, rec in enumerate(self.recs):
            r = Reader(rec['p'])
            cls = rec['cls']
            if cls >= len(self.co):
                self.errors.append('rec %d cls %d >= co' % (ridx, cls)); continue
            cname = self.co[cls]
            op = dict(i=ridx, k=rec['k'], cls=cls, cname=cname, hi=rec['hi'])
            try:
                op.update(self.op_common(rec, r))
                op['inputs'] = []
                op['outputs'] = []
                base = cname.split('@')[0]
                # standard ops
                std = {
                    'Quantize': (1, 1), 'Dequantize': (1, 1),
                    'ConvLayer_s1.opt': (1, 4),
                    'ConvLayer.opt.weights_to_vtcm': (1, 1),
                    'ForceFormat_Crouton_f2c': (1, 1), 'ForceFormat_Flat_c2f': (1, 1),
                    'Transpose_impl': (1, 3), 'Gather': (1, 4),
                    'SlicePad_shape_inplace': (1, 5), 'addsub_op_flat': (1, 3),
                    'Add.tcm': (1, 2), '*InputSlice': (1, 6),
                    'flat_from_vtcm': (1, 1), 'flat_to_vtcm': (1, 1),
                    'tanh_16': (1, 2),
                }
                if cname in ('Const', 'Shape', '@DummyOp1'):
                    op['outputs'] = [self.parse_tensor(r)]
                elif cname == '@DummyOp2':
                    op['outputs'] = [self.parse_tensor(r), self.parse_tensor(r)]
                elif cname == '@DummyOp3':
                    op['outputs'] = [self.parse_tensor(r), self.parse_tensor(r), self.parse_tensor(r)]
                elif cname in ('@DmaCheckpointSet', '@DmaCheckpointWait'):
                    op['param'] = r.u32()
                elif cname == '@SyncOp':
                    pass
                elif cname in ('@BlockZap', '@Spill', '@Fill'):
                    nbytes = r.u32()
                    op['nbytes'] = nbytes
                    nw = (nbytes + 3) // 4
                    if nbytes % 4:
                        self.errors.append('special %s nbytes not mult4: %d' % (cname, nbytes))
                    op['blob'] = [r.u32() for _ in range(nw)]
                elif base == 'Concat':
                    w = r.u32()
                    n_in = w & 0xffff; n_out = w >> 16
                    op['n_in'] = n_in; op['n_out'] = n_out
                    op['inputs'] = self.read_inputs(r, n_in, op)
                    op['outputs'] = [self.parse_tensor(r) for _ in range(n_out)]
                elif base == '*OutputSlice':
                    op['inputs'] = self.read_inputs(r, 4, op)
                elif base == 'BoltnnOpPackage::QuantizedActivation.real16':
                    op['skipword'] = r.u32()
                    op['inputs'] = self.read_inputs(r, 2, op)
                    op['outputs'] = [self.parse_tensor(r)]
                elif base in std:
                    n_out, n_in = std[base]
                    op['inputs'] = self.read_inputs(r, n_in, op)
                    op['outputs'] = [self.parse_tensor(r) for _ in range(n_out)]
                else:
                    raise ValueError('unknown op %s' % cname)
                op['leftover'] = r.rest()
                if op['leftover'] and not (ridx == len(self.recs)-1 and op['leftover'] == [0]):
                    self.errors.append('rec %d %s leftover %d words: %s' % (ridx, cname, len(op['leftover']), [hex(x) for x in op['leftover'][:8]]))
            except Exception as e:
                op['error'] = str(e)
                self.errors.append('rec %d %s EXC %s' % (ridx, cname, e))
            self.ops.append(op)

if __name__ == '__main__':
    import os
    ctx_path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('FHT_IOBT_CTX', os.path.expanduser('~/.local/share/frame-hand-tracking/models/body3pt/model_iobt_d0.ctx'))
    data = open(ctx_path, 'rb').read()
    for nm, args, pre in [('SG0', (0x2a1c, 0x2c54, 0x2dc8, 0x4f50, {1: None, 2: 0x6408, 3: 0x79c608}), (2, 2)),
                     ('SG1', (0x860a24, 0x860c3c, 0x860f38, 0x863cbc, {1: None, 2: None, 3: 0x865410}), (7, 7))]:
        dec = CtxDec(data, *args, pre_tensors=pre[0], pre_shared=pre[1])
        print('=====', nm, 'recs', len(dec.recs), 'tensors', len(dec.tensors), 'shared', len(dec.shared))
        print('errors', len(dec.errors))
        for e in dec.errors[:40]:
            print('  ', e)
        from collections import Counter
        print('ops', Counter(o['cname'] for o in dec.ops))
        print('tensor fmts', Counter(t.get('fmt','pre') for t in dec.tensors))
