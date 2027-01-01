import struct, sys, json
import numpy as np
from decode_ctx import parse_stream, parse_names, Reader, F32

class LinkTable:
    def __init__(self, idx):
        self.idx = idx
        self.table = None   # list of blocks (resolved) once defined
        self.pending = []   # list of tensor dicts waiting

class Tensor:
    pass

class Dec2:
    def __init__(self, data, co_off, ct_off, lo, hi, segbases, pre_tensors, pre_shared, name=''):
        self.data = data
        self.a = np.frombuffer(data, dtype='<u4')
        self.co, _, _ = parse_names(self.a, co_off)
        self.ct, _, _ = parse_names(self.a, ct_off)
        self.recs = parse_stream(self.a, lo, hi)
        self.seg = segbases
        self.name = name
        # shared objects: slots 1..pre_shared are pre-populated placeholders
        self.shared = [dict(kind='pre', slot=i+1, refs=[]) for i in range(pre_shared)]
        self.tensors = [dict(slot=i+1, pre=True) for i in range(pre_tensors)]
        self.ops = []
        self.errors = []
        self.link_tables = {}
        self.parse()
        self.resolve_aliases()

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
        if idx != len(self.shared) + 1:
            self.errors.append('shared idx gap %d len %d' % (idx, len(self.shared)))
        self.shared.append(None)
        return len(self.shared) - 1, True

    def parse_iface(self, r):
        slot, isnew = self.shared_obj(r)
        if isnew:
            zp = r.u32(); sc = r.u32()
            obj = dict(kind='iface', zp=zp, scale_bits=sc, scale=F32(sc), slot=slot+1)
            self.shared[slot] = obj
            return obj
        obj = self.shared[slot]
        if not isinstance(obj, dict) or obj.get('kind') not in ('iface', 'pre'):
            self.errors.append('iface ref to non-iface slot %d' % (slot + 1))
        if isinstance(obj, dict) and obj.get('kind') == 'pre':
            obj.setdefault('refs', []).append(('iface',))
        return obj

    def parse_shape(self, r):
        slot, isnew = self.shared_obj(r)
        if not isnew:
            obj = self.shared[slot]
            if not isinstance(obj, dict) or obj.get('kind') not in ('shape', 'pre'):
                self.errors.append('shape ref to non-shape slot %d' % (slot + 1))
            if isinstance(obj, dict) and obj.get('kind') == 'pre':
                obj.setdefault('refs', []).append(('shape',))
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
        prev_seg = None; prev_off = None
        def mkb(seg, off): return self.map_block(seg, off)
        while len(out) < nblocks:
            w = r.u32()
            if (w & 1) == 0:
                if prev_seg is None:
                    self.errors.append('rel block without seg'); out.append(('badrel', w)); continue
                off = w
                out.append(mkb(prev_seg, off)); prev_off = off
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
                    prev_seg = seg; prev_off = off
                    out.append(mkb(seg, off))
            elif (w & 4) == 0:
                cnt = w >> 3
                e = r.u32()
                if cnt != 0:
                    prev_seg = cnt; prev_off = e
                    out.append(mkb(cnt, e))
                else:
                    nrun = e >> 16
                    stride = e & 0xffff
                    if stride >= 0x8000: stride -= 0x10000
                    if prev_seg is None: self.errors.append('fmt4 run without seg')
                    for _ in range(nrun):
                        if prev_off is not None:
                            prev_off += stride; out.append(mkb(prev_seg, prev_off))
                        else: out.append(None)
            else:
                if (w & 8) != 0: self.errors.append('fmt2 bad bit8')
                n_extra = (w & 0xf0) >> 4
                idxs = [(w >> 8) & 0xfff, (w >> 20) & 0xfff]
                if n_extra:
                    bits = 0
                    for j in range(n_extra):
                        bits |= r.u32() << (32 * j)
                    for j in range((n_extra * 32) // 12):
                        idxs.append((bits >> (12 * j)) & 0xfff)
                prev_seg = 1; prev_off = idxs[-1] * 0x800
                for o in idxs:
                    out.append(self.map_block(1, o * 0x800))
        return out

    def parse_blocktable(self, r):
        w = r.u32()
        nblocks = (w >> 14) & 0x3fff
        if (w & 0x8002000) != 0:
            if (w & 0x3fff) == 0x3fff: r.u32()
            if nblocks == 0x3fff: nblocks = r.u32()
        link = None
        if (w & 0x40000000) != 0:
            u = r.u32()
            if u & 0x80000000:
                link_idx = u & 0x7fffffff; block_off = r.u32()
            else:
                link_idx = u >> 16; block_off = u & 0xffff
            link = (link_idx, block_off)
        if nblocks == 0:
            return dict(link=link, blocks=None, nblocks=None, block_off=(link[1] if link else 0))
        blocks = self.parse_blocks(r, nblocks)
        return dict(nblocks=nblocks, link=link, block_off=(link[1] if link else 0), blocks=blocks)

    def parse_tensor(self, r, opdesc=None):
        fw = r.u32()
        fmtidx = fw & 0x7fffffff
        register = (fw & 0x80000000) == 0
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
        if k == 0: extras = [r.u32(), r.u32()]
        elif k == 2: extras = [r.u32()]
        elif k == 3: extras = [r.u32()]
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
            cname = self.co[cls]
            op = dict(i=ridx, k=rec['k'], cls=cls, cname=cname, hi=rec['hi'])
            try:
                op.update(self.op_common(rec, r))
                op['inputs'] = []
                op['outputs'] = []
                base = cname.split('@')[0]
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
                    op['blob'] = [r.u32() for _ in range((nbytes + 3) // 4)]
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
                    self.errors.append('rec %d %s leftover %d: %s' % (ridx, cname, len(op['leftover']), [hex(x) for x in op['leftover'][:8]]))
            except Exception as e:
                op['error'] = str(e); self.errors.append('rec %d %s EXC %s' % (ridx, cname, e))
            self.ops.append(op)
        # assign outputs to tensor slots
        self.tensor_ops = {}
        for op in self.ops:
            for o in op['outputs']:
                if o.get('slot'):
                    self.tensor_ops[o['slot']] = op
        # resolve blocktable links now
        self.resolve_links()

    def resolve_links(self):
        self.errors_links = []
        # process ops in order, outputs in order (parse-time semantics)
        self.link_slot = {}
        self.link_placeholders = {}
        for op in self.ops:
            for t in op['outputs']:
                if t.get('fmt') not in ('CH', 'cH'): continue
                bt = t['blocks']
                link = bt.get('link')
                nblocks = bt.get('nblocks')
                if nblocks:
                    tbl = list(bt['blocks'])
                    if link:
                        idx, off = link
                        self.link_slot[idx] = tbl
                        # resolve pending placeholders pointing to this slot
                        for ph in self.link_placeholders.pop(idx, []):
                            ph['resolved_table'] = (idx, tbl)
                            ph['resolved_blocks'] = tbl[ph['link'][1]:]
                        t['bt_slot'] = idx; t['bt_off'] = off; t['bt_table'] = tbl
                        t['used_blocks'] = tbl[off:]
                    else:
                        t['used_blocks'] = tbl
                else:
                    if link:
                        idx, off = link
                        if idx in self.link_slot:
                            tbl = self.link_slot[idx]
                            t['bt_slot'] = idx; t['bt_off'] = off; t['bt_table'] = tbl
                            t['used_blocks'] = tbl[off:]
                        else:
                            ph = dict(tensor=t, link=link)
                            self.link_placeholders.setdefault(idx, []).append(ph)
                            t['forward_placeholder'] = ph
                    else:
                        self.errors_links.append('nblocks=0 no link for T%d' % t.get('slot'))
        for idx, phs in self.link_placeholders.items():
            for ph in phs:
                self.errors_links.append('unresolved forward link slot %d tensor %s' % (idx, ph['tensor'].get('slot')))
        # trim used_blocks by block count computed from shape
        for t in self.tensors:
            if t.get('fmt') in ('CH', 'cH') and 'used_blocks' in t:
                sh = t.get('shape', {})
                eff = sh.get('eff') if isinstance(sh, dict) else None
                if eff and len(eff) == 4:
                    if t['fmt'] == 'CH':
                        k = (eff[1] >> 3) * eff[0] * (eff[2] >> 2) * (eff[3] >> 5)
                    else:
                        k = (eff[1] >> 3) * eff[0] * (eff[2] >> 2) * (eff[3] >> 5)
                    t['kblocks'] = k
                    t['blocks_used'] = t['used_blocks'][:k]

    def resolve_aliases(self):
        # build block -> producer map for CH/cH tensors
        # physical block key: (seg, off) from map_block tuple
        def bkey(b):
            if b is None: return None
            if b[0] == 'file': return ('file', b[1])
            return b
        self.block_owner = {}
        for slot, op in sorted(self.tensor_ops.items()):
            t = self.tensors[slot-1]
            if t.get('fmt') in ('CH','cH') and 'blocks_used' in t:
                for i,b in enumerate(t['blocks_used']):
                    self.block_owner.setdefault(bkey(b), []).append((slot, i, op['cname']))
        # flat ranges: map base file offset to producer
        self.flat_owner = {}
        for slot, op in sorted(self.tensor_ops.items()):
            t = self.tensors[slot-1]
            if t.get('fmt') in ('FH','fH','Ff','fB','xpb','Xpb','fi','Fi','ni','s4'):
                blk = t.get('block')
                if blk and blk[0]=='file':
                    self.flat_owner.setdefault(blk[1], []).append((slot, op['cname'], t.get('fmt')))
