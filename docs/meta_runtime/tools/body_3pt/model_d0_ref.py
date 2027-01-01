import numpy as np, struct, json, sys
import sem

CTX = None  # set by callers; only used by __main__

def f32(x): return np.float32(x)
def s32_from_u32(x): return np.int32(np.uint32(x)).item()

MASK64=(1<<64)-1; MASK128=(1<<128)-1
def _s64(v):
    v&=MASK64; return v-(1<<64) if v>>63 else v
def _s16(v):
    v&=0xffff; return v-0x10000 if v>>15 else v
def _s32(v):
    v&=0xffffffff; return v-(1<<32) if v>>31 else v
def _u16_ref(a2,a3,bias,exp,shape,arg7,arg8,arg9=1,arg10=1,arg11=0,arg12=0,arg13=0,arg14=8,arg15=0):
    rsi=a2 & MASK64; rdx=a3 & MASK64
    rcx=_s32(bias); r8=_s16(exp); r9=_s16(shape)
    r13=arg12&0xffff; r14=arg10&0xffff
    v0=((_s64(rdx)>>8)+_s64(rsi)+rcx)&MASK64
    if arg13 & 0xffff:
        v_extra=((v0<<8)&MASK64)|(rdx&0xff)
        if r8>=9: v=v_extra; e=(r8-8)&0xffffffff
        else: v=v0; e=r8&0xffffffff
        rsi_val=v_extra
    else:
        v=v0; e=r8&0xffffffff; rsi_val=v0
    maskA=0x7ffffff00; maskB=0x7ffffff80
    rax=maskB
    if _s64(rsi_val)<0: rax=maskA
    if r9!=3: rax=maskB
    if r9>3: rax=maskA
    rdxm=maskB
    if _s64(rsi_val)>=0: rdxm=rax
    sh=e&63
    rbp=(v<<sh)&MASK64
    rbx=rbp>>33
    c1=1 if rbx!=0 else 0
    d1=1 if rbx>=0x7fffffff else 0
    rcxv=(d1<<33) if _s64(rsi_val)<0 else (c1<<33)
    rdi=((_s64(rsi_val)>>29)&0x400000000)|(rbp&0x1ffffff00)|rcxv
    if ((r13|r14)&0xffff)==0 and rdi!=0: rdi|=0x80
    if r9!=7: rdxm=rax
    rdxm&=rdi
    rax2=(rdxm<<29)&MASK64
    rdi=_s64(rax2)>>36
    if 1<=r9<=7:
        if r9==1: rdi &= (rdi>>63)
        elif r9==2:
            if rdi<=0: rdi=0
        elif r9==3:
            if rdxm==0: rdi=0
            else: rdi ^= (_s64(rax2)>>63)
        elif r9==4:
            rdi = 0 if rsi_val==0 else ~rdi
        elif r9==5:
            rdi = (~rdi) & (_s64(rsi_val)>>63)
        elif r9==6:
            rdi=~rdi
            if _s64(rsi_val)<=0: rdi=0
        elif r9==7:
            if rsi_val==0: rdi=0
            else:
                rdi ^= (_s64(rax2)>>63)
                rdi = ~rdi
    rdi=(rdi<<7)&MASK64
    esi=rdi&0x7fffff80
    rsi2=rdi if (arg11&0xffff)==0 else esi
    shc=(20-(arg14&0xff))&63
    a=(_s32(arg7)<<shc)&MASK64
    prod=_s64(a)*_s64(rsi2&MASK64)
    if arg15&0xffff:
        bval=((arg8&0xffffffff)<<44)&MASK64
        total=2*prod+bval
    else:
        bval=((arg8&0xffffffff)<<47)&MASK64
        total=2*prod+_s64(bval)
    total&=MASK128
    total_s=total-(1<<128) if total>>127 else total
    res=total_s>>40
    if arg9&0xffff:
        if res<0: return 0
        if res>0xffffff: return 0xffffff
        return res&0xffffffff
    return res&0xffffff

def _conv_ref(acc_lo,acc_hi,lo_word,hi_word):
    lo=int(lo_word)&0xffffffff; hi=_s32(int(hi_word))
    exp=(lo>>10)&0x1f
    shape=((lo>>15)&1)<<2 | ((lo>>17)&3)
    ecx=(lo>>6)&0x400
    edi=((lo&0x3ff)|ecx)
    edi=((edi<<1)|(lo>>31))&0xffffffff
    edi=(edi<<8)&0xffffffff
    r10=(edi | ((lo>>23)&0xff))&0xffffffff
    r10 ^= 0x80000
    arg8=(lo>>22)&1
    v=_u16_ref(acc_hi,acc_lo,hi,exp,shape,r10,arg8)
    return v>>8

def quantize_u16(x, zp, scale):
    x = np.asarray(x, dtype=np.float32)
    inv = np.float32(1.0) / np.float32(scale)
    y = (x * inv).astype(np.float32)
    ay = np.abs(y)
    q = np.floor(ay.astype(np.float64) + 0.5).astype(np.int64)
    q = np.where(y < 0, -q, q)
    i = q + int(zp)
    i = np.clip(i, -2**31, 2**31 - 1)
    return np.clip(i, 0, 65535).astype(np.uint16)

def mul_shift_params(scaleA, scaleB, out_scale, zpA, zpB, out_zp, param4=0):
    out_recip = np.float32(np.float32(1.0) / np.float32(out_scale))
    ratioA = np.float32(np.float32(scaleA) * np.float32(1.0) * out_recip)
    ratioB = np.float32(np.float32(scaleB) * np.float32(1.0) * out_recip)
    m = np.float32(max(float(ratioA), float(ratioB)))
    bits = np.float32(m * np.float32(1.00004)).view(np.uint32)
    k = max(int((int(bits) >> 23) & 0xff) - 126, -1)
    shift = 14 - k
    pow2 = np.float32(np.uint32(0x47000000 - (k << 23)).view(np.float32))
    pow2 = np.float32(abs(float(pow2)))
    def sf2uw(v):
        v = np.float32(v)
        if not np.isfinite(v) or v <= 0: return 0
        # round to nearest even
        return int(np.rint(float(v)))
    A_mult = min(0x7fff, sf2uw(np.float32(ratioA * pow2)))
    B_mult = min(0x7fff, sf2uw(np.float32(ratioB * pow2)))
    if param4 == 0:
        bias = (int(out_zp) << shift) - ((A_mult * int(zpA) + B_mult * int(zpB)) >> 1)
    else:
        bias = (int(out_zp) << shift) - ((A_mult * int(zpA) - B_mult * int(zpB)) >> 1)
    return A_mult, B_mult, shift, bias

def add_u16(A, B, A_mult, B_mult, shift, bias):
    A = np.asarray(A, dtype=np.uint64); B = np.asarray(B, dtype=np.uint64)
    S = A_mult * A + B_mult * B
    t = S >> 1
    u = t.astype(np.int64) + int(bias)
    u = np.clip(u, -2**31, 2**31 - 1)
    if shift > 0:
        r = (u + (1 << (shift - 1))) >> shift
    else:
        r = u
    return np.clip(r, 0, 65535).astype(np.uint16)

class GraphRunner:
    def __init__(self, g, name, D, overrides=None):
        self.g = g; self.name = name; self.D = D
        self.T = {t['slot']: t for t in g.tensors if 'fmt' in t}
        self.overrides = overrides or {}
        self.vals = {}
        self.ch_mem = {}
        self.fh_dummy_by_addr = {}
        for t in self.T.values():
            if t.get('fmt') == 'FH' and t.get('block') is not None:
                # detect Dummy outputs later
                pass
        # identify dummy-produced FH tensors
        self.dummy_fh = set()
        for op in g.ops:
            if op['cname'].startswith('@Dummy'):
                for o in op['outputs']:
                    if o.get('fmt') == 'FH':
                        self.dummy_fh.add(o['slot'])
        self.producer = {}
        for op in g.ops:
            for o in op['outputs']:
                self.producer[o['slot']] = op
        # map runtime weight/fi slots to const source slot
        self.wmap = {}
        for op in g.ops:
            if 'weights_to_vtcm' in op['cname']:
                self.wmap[op['outputs'][0]['slot']] = op['inputs'][0]['slot']

    def shape(self, slot):
        key = (self.name, slot)
        if key in self.overrides: return tuple(self.overrides[key])
        t = self.T[slot]
        sh = t.get('shape')
        if isinstance(sh, dict):
            if 'raw' in sh: return tuple(sh['raw'])
            if 'eff' in sh: return tuple(sh['eff'])
        if 'words' in t:
            return (len(t['words']),)
        return None

    def iface(self, slot):
        t = self.T[slot]
        return t.get('iface') or {'zp': 0, 'scale': 1.0}

    def file_block(self, slot):
        t = self.T[slot]
        b = t.get('block')
        if b is not None and b[0] == 'file':
            return b
        if slot in self.wmap:
            return self.file_block(self.wmap[slot])
        # maybe input of weights_to_vtcm? handled by wmap
        raise KeyError('no file block for slot %s %s' % (slot, t.get('fmt')))

    def const_words(self, slot):
        t = self.T[slot]
        if 'words' in t: return list(t['words'])
        if 'word' in t: return [t['word']]
        sh = self.shape(slot)
        n = int(np.prod(sh))
        b = self.file_block(slot)
        off = b[1]
        return list(struct.unpack_from('<%dI' % n, self.D, off))

    def const_bytes(self, slot, nbytes=None):
        b = self.file_block(slot)
        off = b[1]
        if nbytes is None:
            sh = self.shape(slot)
            nbytes = int(np.prod(sh))
        return self.D[off:off+nbytes]

    def get_ch_logical(self, slot):
        t = self.T[slot]
        sh = t['shape']
        raw = tuple(sh['raw']); eff = tuple(sh['eff'])
        N,H,W,C = raw
        _,Hp,Wp,Cp = eff
        bu = t['blocks_used']
        nb = len(bu)
        if nb == 0:
            return np.zeros(eff, dtype=np.uint16)
        Hblk = Hp // 8; Wblks = Wp // 4; Cblks = Cp // 32
        assert nb == N * Hblk * Wblks * Cblks, (self.name, slot, nb, N,Hblk,Wblks,Cblks)
        arr = np.zeros((nb, 8, 4, 32), dtype=np.uint16)
        for i, key in enumerate(bu):
            blk = self.ch_mem.get(key)
            if blk is None:
                # file constant block (e.g. cH zero block)
                if key[0] == 'file':
                    off = key[1]
                    rawb = self.D[off:off+2048]
                    u16 = np.frombuffer(rawb, dtype='<u2')
                    blk = np.zeros((8,4,32), dtype=np.uint16)
                    for h in range(8):
                        for w4 in range(4):
                            for c in range(32):
                                idx = h*128 + (w4>>1)*64 + c*2 + (w4&1)
                                blk[h,w4,c] = u16[idx]
                else:
                    blk = np.zeros((8,4,32), dtype=np.uint16)
            arr[i] = blk
        arr = arr.reshape(N, Hblk, Wblks, Cblks, 8, 4, 32)
        out = arr.transpose(0,1,4,2,5,3,6).reshape(N,Hp,Wp,Cp)
        return out

    def get_ch_raw(self, slot):
        arr = self.get_ch_logical(slot)
        sh = self.T[slot]['shape']
        N,H,W,C = sh['raw']
        return arr[:N,:H,:W,:C].copy()

    def write_ch(self, slot, arr):
        t = self.T[slot]
        sh = t['shape']
        raw = tuple(sh['raw']); eff = tuple(sh['eff'])
        N,H,W,C = raw
        _,Hp,Wp,Cp = eff
        bu = t['blocks_used']
        Hblk = Hp // 8; Wblks = Wp // 4; Cblks = Cp // 32
        assert len(bu) == N * Hblk * Wblks * Cblks, (self.name, slot, len(bu), N,Hblk,Wblks,Cblks)
        a = arr
        if a.shape != eff:
            b = np.zeros(eff, dtype=np.uint16)
            b[:min(N,a.shape[0]),:min(Hp,a.shape[1]),:min(Wp,a.shape[2]),:min(Cp,a.shape[3])] = a[:min(N,a.shape[0]),:min(Hp,a.shape[1]),:min(Wp,a.shape[2]),:min(Cp,a.shape[3])]
            a = b
        x = a.reshape(N, Hblk, 8, Wblks, 4, Cblks, 32).transpose(0,1,3,5,2,4,6).reshape(-1,8,4,32)
        for i, key in enumerate(bu):
            self.ch_mem[key] = x[i].copy()

    def set_fh(self, slot, arr):
        self.vals[slot] = np.asarray(arr, dtype=np.uint16)
        # resolve dummy FH aliases sharing same block address
        t = self.T.get(slot)
        if t is not None and t.get('fmt') == 'FH' and t.get('block') is not None:
            addr = t['block']
            for ds in self.dummy_fh:
                dt = self.T[ds]
                if dt.get('block') == addr:
                    self.vals[ds] = self.vals[slot].reshape(self.shape(ds))

    def get_fh(self, slot):
        if slot not in self.vals:
            # dummy alias source?
            if slot in self.dummy_fh:
                t = self.T[slot]
                for s, tt in self.T.items():
                    if tt.get('fmt') == 'FH' and tt.get('block') == t.get('block') and s in self.vals:
                        self.vals[slot] = self.vals[s].reshape(self.shape(slot))
                        break
            if slot not in self.vals:
                raise KeyError('FH slot %s not set' % slot)
        return self.vals[slot]

    def load_xpb(self, weight_slot):
        src = weight_slot if self.file_block_safe(weight_slot) else self.wmap.get(weight_slot)
        if src is None: raise KeyError('xpb src %s' % weight_slot)
        t = self.T[src]
        rawsh = t['shape']['raw']; effsh = t['shape']['eff']
        Cin_pad4 = rawsh[2]; Cout_raw = rawsh[3]
        Cout_eff = effsh[3]; CoutG = Cout_eff // 32
        CinG_raw = Cin_pad4 // 4
        nbytes = CoutG * CinG_raw * 128
        buf = self.D[t['block'][1]:t['block'][1]+nbytes]
        raw = np.frombuffer(buf, dtype=np.int8).reshape(CoutG, CinG_raw, 32, 4)
        CinG = (Cin_pad4 + 31) // 32
        w4 = np.zeros((CoutG, 32, CinG*8, 4), dtype=np.int64)
        w4[:, :, :CinG_raw, :] = raw.transpose(0,2,1,3)
        w = w4.reshape(CoutG*32, CinG*32)
        return w, CoutG, Cout_raw, CinG

    def file_block_safe(self, slot):
        t = self.T.get(slot)
        return t is not None and t.get('block') is not None and t['block'][0] == 'file'

    def load_fi(self, fi_slot):
        src = fi_slot if self.file_block_safe(fi_slot) else self.wmap.get(fi_slot)
        if src is None: raise KeyError('fi src %s' % fi_slot)
        t = self.T[src]
        sh = t['shape']['raw']; CoutG = sh[1]
        n = CoutG * 64
        buf = self.D[t['block'][1]:t['block'][1]+n*4]
        words = np.frombuffer(buf, dtype='<u4').reshape(CoutG, 64)
        lo = words[:, :32].astype(np.uint32)
        hi = words[:, 32:64].view(np.int32)
        return lo, hi, CoutG

    def conv(self, in_slot, w_slot, fi_slot, out_slot):
        act = self.get_ch_logical(in_slot)
        rawsh = self.T[out_slot]['shape']['raw']; effsh = self.T[out_slot]['shape']['eff']
        N,H,W,Cout = rawsh
        _,Hp,Wp,Cp = effsh
        w, CoutG, Cout_raw, CinG = self.load_xpb(w_slot)
        lo, hi, fiCoutG = self.load_fi(fi_slot)
        assert CoutG == fiCoutG
        Cin_use = CinG*32
        if act.shape[3] < Cin_use:
            act2 = np.zeros(act.shape[:3]+(Cin_use,), dtype=np.uint16)
            act2[:,:,:,:act.shape[3]] = act
            act = act2
        out = np.zeros(effsh, dtype=np.uint16)
        for n in range(N):
            for h in range(H):
                for ww in range(W):
                    vals = act[n,h,ww,:Cin_use].astype(np.int64)
                    low = vals & 0xff
                    high = vals >> 8
                    for co in range(Cout):
                        og, ol = divmod(co, 32)
                        row = w[og*32+ol]
                        acc_lo = int(np.dot(row, low))
                        acc_hi = int(np.dot(row, high))
                        out[n,h,ww,co] = _conv_ref(acc_lo, acc_hi, int(lo[og,ol]), int(hi[og,ol]))
        self.write_ch(out_slot, out)

    def run(self, inputs):
        for s, v in inputs.items():
            self.vals[s] = np.asarray(v, dtype=np.float32)
        for op in self.g.ops:
            cn = op['cname']; ins = [x['slot'] for x in op['inputs']]; outs = [x['slot'] for x in op['outputs']]
            if cn.startswith('*InputSlice') or cn.startswith('*OutputSlice') or cn.startswith('@') or cn in ('Const','Shape','@SyncOp'):
                if cn.startswith('@Dummy'):
                    # resolve any FH dummy alias if source already exists
                    for oslot in outs:
                        if oslot in self.dummy_fh:
                            try: self.get_fh(oslot)
                            except Exception: pass
                continue
            if cn.startswith('ConvLayer.opt.weights_to_vtcm'):
                continue
            if cn.startswith('Quantize@FH.Ff'):
                inp = ins[0]; out = outs[0]
                x = self.vals[inp]
                iface = self.iface(out)
                q = quantize_u16(x, iface['zp'], iface['scale'])
                self.set_fh(out, q.reshape(self.shape(out)))
                continue
            if cn.startswith('Dequantize@Ff.CH'):
                inp = ins[0]; out = outs[0]
                q = self.get_ch_raw(inp)
                iface = self.iface(inp)
                zp = int(iface['zp']); sc = np.float32(iface['scale'])
                v = (q.astype(np.int32) - zp).astype(np.float32) * sc
                self.vals[out] = v.reshape(self.shape(out))
                continue
            if cn.startswith('ForceFormat_Crouton_f2c'):
                inp = ins[0]; out = outs[0]
                x = self.get_fh(inp)
                rawsh = tuple(self.T[out]['shape']['raw']); effsh = tuple(self.T[out]['shape']['eff'])
                N,H,W,C = rawsh; _,Hp,Wp,Cp = effsh
                arr = np.zeros(effsh, dtype=np.uint16)
                xr = x.reshape(rawsh)
                arr[:N,:H,:W,:C] = xr
                self.write_ch(out, arr)
                continue
            if cn.startswith('ForceFormat_Flat_c2f'):
                inp = ins[0]; out = outs[0]
                x = self.get_ch_raw(inp)
                rawsh = tuple(self.T[out]['shape']['raw'])
                self.set_fh(out, x.reshape(rawsh))
                continue
            if cn.startswith('ConvLayer_s1'):
                self.conv(ins[0], ins[1], ins[2], outs[0])
                continue
            if cn.startswith('Transpose_impl'):
                inp = ins[0]; out = outs[0]
                x = self.get_fh(inp)
                perm = self.const_words(ins[2])
                perm = [int(p) for p in perm]
                y = np.transpose(x, axes=perm)
                self.set_fh(out, y.reshape(self.shape(out)))
                continue
            if cn.startswith('Gather@'):
                inp = ins[0]; out = outs[0]
                x = self.get_fh(inp)
                axis = int(self.const_words(ins[1])[0])
                idx = self.const_words(ins[2])
                y = np.take(x, idx, axis=axis)
                self.set_fh(out, y.reshape(self.shape(out)))
                continue
            if cn.startswith('SlicePad_shape_inplace'):
                inp = ins[0]; out = outs[0]
                x = self.get_fh(inp)
                offsets = self.const_words(ins[2])
                shp = [int(v) for v in self.const_words(ins[3])]
                outarr = np.zeros(tuple(shp), dtype=np.uint16)
                # copy overlap
                src_sl = []; dst_sl = []
                ok = True
                for d in range(len(shp)):
                    o = int(offsets[d]); n = shp[d]
                    lo = max(0, o); hi = min(x.shape[d], o+n)
                    if hi <= lo:
                        ok = False; break
                    src_sl.append(slice(lo, hi)); dst_sl.append(slice(lo-o, hi-o))
                if ok:
                    outarr[tuple(dst_sl)] = x[tuple(src_sl)]
                self.set_fh(out, outarr)
                continue
            if cn.startswith('addsub_op_flat'):
                A = self.get_fh(ins[0]); B = self.get_fh(ins[1]); out = outs[0]
                fi = self.const_words(ins[2])
                # bytes from fi words little endian
                byte2 = (int(fi[0]) >> 16) & 0xff
                byte4 = int(fi[1]) & 0xff
                ifaceA = self.iface(ins[0]); ifaceB = self.iface(ins[1]); ifaceO = self.iface(out)
                Am, Bm, sh, bias = mul_shift_params(ifaceA['scale'], ifaceB['scale'], ifaceO['scale'], ifaceA['zp'], ifaceB['zp'], ifaceO['zp'], 1 if byte4 else 0)
                y = add_u16(A, B, Am, Bm, sh, bias)
                self.set_fh(out, y.reshape(self.shape(out)))
                continue
            if cn.startswith('Concat@'):
                axis = int(self.const_words(ins[0])[0])
                arrs = [self.get_fh(s) for s in ins[1:]]
                y = np.concatenate(arrs, axis=axis)
                self.set_fh(outs[0], y.reshape(self.shape(outs[0])))
                continue
            if cn.startswith('Add.tcm'):
                A = self.get_ch_logical(ins[0]); B = self.get_ch_logical(ins[1]); out = outs[0]
                ifaceA = self.iface(ins[0]); ifaceB = self.iface(ins[1]); ifaceO = self.iface(out)
                Am, Bm, sh, bias = mul_shift_params(ifaceA['scale'], ifaceB['scale'], ifaceO['scale'], ifaceA['zp'], ifaceB['zp'], ifaceO['zp'], 0)
                y = add_u16(A, B, Am, Bm, sh, bias)
                self.write_ch(out, y.reshape(tuple(self.T[out]['shape']['eff'])))
                continue
            if cn.startswith('flat_from_vtcm') or cn.startswith('flat_to_vtcm'):
                inp = ins[0]; out = outs[0]
                x = self.get_fh(inp)
                self.set_fh(out, x.reshape(self.shape(out)))
                continue
            if 'QuantizedActivation.real16' in cn:
                inp = ins[0]; fbslot = ins[1]; out = outs[0]
                x = self.get_fh(inp)
                b = self.file_block(fbslot)
                nbytes = 131072
                lut = np.frombuffer(self.D[b[1]:b[1]+nbytes], dtype='<u2')
                y = lut[x.astype(np.uint16)]
                self.set_fh(out, y.reshape(self.shape(out)))
                continue
            if cn.startswith('tanh_16'):
                inp = ins[0]; out = outs[0]
                x = self.get_ch_raw(inp)
                iface = self.iface(inp)
                zp = int(iface['zp']); sc = float(np.float32(iface['scale']))
                xf = (x.astype(np.int32) - zp).astype(np.float64) * sc
                t = np.tanh(xf)
                y = np.floor((t + 1.0) * 32768.0 + 0.5)
                y = np.clip(y, 0, 65535).astype(np.uint16)
                rawsh = tuple(self.T[out]['shape']['raw']); effsh = tuple(self.T[out]['shape']['eff'])
                N,H,W,C = rawsh; _,Hp,Wp,Cp = effsh
                arr = np.zeros(effsh, dtype=np.uint16)
                arr[:N,:H,:W,:C] = y.reshape(rawsh)
                self.write_ch(out, arr)
                continue
            raise NotImplementedError((op['i'], cn, ins, outs))

def main():
    D = open(CTX,'rb').read()
    # quick tests if run directly
    print('loaded', len(D))

if __name__ == '__main__':
    main()
