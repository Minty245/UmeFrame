import sys, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sem
from decode_ctx import parse_names, Reader, F32

def parse_stream_flag(a, lo, hi):
    recs=[]; idx=0; o=lo
    def exp_tag(idx): return (((0x1303ee ^ (idx>>8))<<8) | (0x71 ^ (idx & 0xff))) & 0xffffffff
    while o+4 <= hi:
        w=int(a[o//4])
        if (w & 0x7fffffff) != exp_tag(idx):
            break
        flag = w >> 31
        nt = exp_tag(idx+1)
        j=o+4
        while j+4 <= hi:
            w2=int(a[j//4])
            if (w2 & 0x7fffffff)==nt:
                break
            j+=4
        words=[int(x) for x in a[o//4+1:j//4]]
        if not words: break
        cw=words[0]
        recs.append(dict(k=o, idx=idx, flag=flag, cls=cw&0x1f, hi=(cw>>28)&0xf, p=words[1:], end=j))
        idx+=1; o=j
        if idx>10000: break
    return recs

class EncDec(sem.Dec2):
    def __init__(self, data, co_off, ct_off, lo, hi, segbases, pre_tensors, pre_shared, name=''):
        self.data=data; self.a=np.frombuffer(data,dtype='<u4')
        self.co,_,_=parse_names(self.a, co_off)
        self.ct,_,_=parse_names(self.a, ct_off)
        self.recs=parse_stream_flag(self.a, lo, hi)
        self.seg=segbases; self.name=name
        self.shared=[dict(kind='pre',slot=i+1,refs=[]) for i in range(pre_shared)]
        self.tensors=[dict(slot=i+1,pre=True) for i in range(pre_tensors)]
        self.ops=[]; self.errors=[]; self.link_tables={}
        self.parse(); self.resolve_aliases()

    def parse_shape(self, r):
        slot, isnew = self.shared_obj(r)
        if not isnew:
            obj = self.shared[slot]
            if not isinstance(obj, dict) or obj.get('kind') not in ('shape', 'pre'):
                self.errors.append('shape ref to non-shape slot %d' % (slot + 1))
            if isinstance(obj, dict) and obj.get('kind') == 'pre':
                obj.setdefault('refs', []).append(('shape',))
            return obj
        hdr0 = r.u32()
        hdr = hdr0
        flags = 0
        if (hdr & 0xffff0000) == 0xcccc0000:
            flags = hdr & 0xffff
            hdr0 = r.u32(); hdr = hdr0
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
        obj = dict(kind='shape', flags=flags, hdr0=hdr0, raw=raw, eff=eff, flagbytes=fb, slot=slot + 1)
        self.shared[slot] = obj
        return obj

    def parse_tensor(self, r, opdesc=None):
        fw=r.u32(); fmtidx=fw & 0x7fffffff; register=(fw & 0x80000000)==0
        fmt=self.ct[fmtidx]
        t=dict(fmt=fmt, fmtidx=fmtidx, register=register)
        if fmt=='s4': t['words']=[r.u32() for _ in range(4)]
        elif fmt=='ni': t['word']=r.u32()
        else:
            if fmt in ('ff','Ff','fi','Fi'):
                t['iface']=None
            elif fmt in ('fB','FB','cB','CB','xpb','Xpb','xwb','Xwb','FH','fH','CH','cH'):
                t['iface']=self.parse_iface(r)
            else:
                raise ValueError('unknown fmt %s'%fmt)
            t['shape']=self.parse_shape(r)
            if fmt in ('cB','CB','CH','cH'):
                t['blocks']=self.parse_blocktable(r)
            else:
                t['block']=self.parse_block_pointer(r)
        if register:
            self.tensors.append(t); t['slot']=len(self.tensors)
        else:
            t['slot']=None
        return t

    def parse(self):
        var_header_ops = ('Concat', 'BoltnnOpPackage::Pad', 'BoltnnOpPackage::Slice',
                          'BoltnnOpPackage::QuantizedPoolAvg2d', 'BoltnnOpPackage::Dequantize')
        for ridx, rec in enumerate(self.recs):
            r=Reader(rec['p']); cls=rec['cls']; cname=self.co[cls]
            op=dict(i=ridx,k=rec['k'],cls=cls,cname=cname,hi=rec['hi'],flag=rec['flag'])
            try:
                op.update(self.op_common(rec,r))
                op['inputs']=[]; op['outputs']=[]
                base=cname.split('@')[0]
                std={
                    '*InputSlice': (1,6),
                    'ConvLayer.opt.weights_to_vtcm': (1,1),
                    'ConvLayer.opt.activations_to_vtcm_dma': (1,1),
                    'flat_from_vtcm': (1,1),
                    'flat_to_vtcm': (1,1),
                    'ForceFormat_Crouton_f2c': (1,1),
                    'ForceFormat_Flat_c2f': (1,1),
                    'Transpose_impl': (1,3),
                    'Transpose.2D': (1,2),
                    'ConvLayer_s1.opt': (1,4),
                    'ConvLayer_s2.opt': (1,3),
                    'ConvLayer_SpaceToDepth_stride2.tcm': (1,3),
                    'SlicePad_shape_inplace': (1,5),
                    'Gather': (1,4),
                    'Quantize': (1,1),
                }
                if cname in ('Shape','Const','@DummyOp1'):
                    op['outputs']=[self.parse_tensor(r)]
                elif cname=='@DummyOp2':
                    op['outputs']=[self.parse_tensor(r),self.parse_tensor(r)]
                elif cname=='@DummyOp3':
                    op['outputs']=[self.parse_tensor(r),self.parse_tensor(r),self.parse_tensor(r)]
                elif cname in ('@DmaCheckpointSet','@DmaCheckpointWait'):
                    op['param']=r.u32()
                elif cname=='@SyncOp':
                    pass
                elif cname in ('@BlockZap','@Spill','@Fill'):
                    nbytes=r.u32(); op['nbytes']=nbytes
                    op['blob']=[r.u32() for _ in range((nbytes+3)//4)]
                elif any(cname.startswith(p) for p in var_header_ops):
                    w=r.u32(); n_in=w&0xffff; n_out=w>>16
                    op['n_in']=n_in; op['n_out']=n_out
                    op['inputs']=self.read_inputs(r,n_in,op)
                    op['outputs']=[self.parse_tensor(r) for _ in range(n_out)]
                elif base=='*OutputSlice':
                    op['inputs']=self.read_inputs(r,4,op)
                elif base in std:
                    n_out,n_in=std[base]
                    op['inputs']=self.read_inputs(r,n_in,op)
                    op['outputs']=[self.parse_tensor(r) for _ in range(n_out)]
                else:
                    raise ValueError('unknown op %s'%cname)
                op['leftover']=r.rest()
                if op['leftover'] and not (ridx==len(self.recs)-1 and op['leftover']==[0]):
                    self.errors.append('rec %d %s leftover %d: %s'%(ridx,cname,len(op['leftover']),[hex(x) for x in op['leftover'][:8]]))
            except Exception as e:
                op['error']=str(e); self.errors.append('rec %d %s EXC %s'%(ridx,cname,e))
            self.ops.append(op)
        self.tensor_ops={}
        for op in self.ops:
            for o in op['outputs']:
                if o.get('slot'): self.tensor_ops[o['slot']]=op
        self.resolve_links()

    def resolve_links(self):
        self.errors_links=[]; self.link_slot={}; self.link_placeholders={}
        for op in self.ops:
            for t in op['outputs']:
                if t.get('fmt') not in ('cB','CB','CH','cH'): continue
                bt=t['blocks']; link=bt.get('link'); nblocks=bt.get('nblocks')
                if nblocks:
                    tbl=list(bt['blocks'])
                    if link:
                        idx,off=link; self.link_slot[idx]=tbl
                        for ph in self.link_placeholders.pop(idx,[]):
                            ph['resolved_table']=(idx,tbl); ph['resolved_blocks']=tbl[ph['link'][1]:]
                        t['bt_slot']=idx; t['bt_off']=off; t['bt_table']=tbl; t['used_blocks']=tbl[off:]
                    else: t['used_blocks']=tbl
                else:
                    if link:
                        idx,off=link
                        if idx in self.link_slot:
                            tbl=self.link_slot[idx]; t['bt_slot']=idx; t['bt_off']=off; t['bt_table']=tbl; t['used_blocks']=tbl[off:]
                        else:
                            ph=dict(tensor=t,link=link); self.link_placeholders.setdefault(idx,[]).append(ph); t['forward_placeholder']=ph
                    else: self.errors_links.append('nblocks=0 no link for T%d'%t.get('slot'))
        for idx,phs in self.link_placeholders.items():
            for ph in phs: self.errors_links.append('unresolved forward link slot %d tensor %s'%(idx,ph['tensor'].get('slot')))
        for t in self.tensors:
            if t.get('fmt') in ('cB','CB','CH','cH') and 'used_blocks' in t:
                sh=t.get('shape',{}); eff=sh.get('eff') if isinstance(sh,dict) else None
                if eff and len(eff)==4:
                    n,h,w,c = eff
                    k=n*((h+7)//8)*((w+7)//8)*((c+31)//32)
                    t['kblocks']=k; t['blocks_used']=t['used_blocks'][:k]

DEFAULT_CTX = os.path.expanduser('~/.local/share/frame-hand-tracking/models/body3pt/delegate_encoder_V81_d0.ctx')
SEGB = {1: 0x1a9d0, 4: 0x1a9d0, 5: 0x25a9d0}

if __name__=='__main__':
    ctx_path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('FHT_ENCODER_CTX', DEFAULT_CTX)
    data=open(ctx_path,'rb').read()
    dec=EncDec(data,0x21dc,0x2590,0x2bf8,0x19628,SEGB,3,5,'enc')
    print('recs',len(dec.recs),'tensors',len(dec.tensors),'shared',len(dec.shared),'errors',len(dec.errors))
    from collections import Counter
    print('op errors',sum(1 for o in dec.ops if 'error' in o),'leftover',sum(1 for o in dec.ops if o.get('leftover')))
    for e in dec.errors[:80]: print(' ',e)
    print('link errors',len(dec.errors_links))
    for e in dec.errors_links[:20]: print(' ',e)
    print('fmts',Counter(t.get('fmt','pre') for t in dec.tensors))
