import struct, numpy as np, sys, json
class FB:
    def __init__(self, buf):
        self.b = buf
    def u8(self,o): return self.b[o]
    def u16(self,o): return struct.unpack_from('<H',self.b,o)[0]
    def i16(self,o): return struct.unpack_from('<h',self.b,o)[0]
    def u32(self,o): return struct.unpack_from('<I',self.b,o)[0]
    def i32(self,o): return struct.unpack_from('<i',self.b,o)[0]
    def u64(self,o): return struct.unpack_from('<Q',self.b,o)[0]
    def f32(self,o): return struct.unpack_from('<f',self.b,o)[0]
    def root(self): return self.u32(0)
    def field(self,tab,idx):
        vt = tab - self.i32(tab)
        vsz = self.u16(vt)
        if 4 + idx*2 >= vsz: return 0
        return self.u16(vt + 4 + idx*2)
    def get_scalar(self,tab,idx,fmt='u32'):
        fo=self.field(tab,idx)
        if fo==0: return None
        return getattr(self,fmt)(tab+fo)
    def get_table(self,tab,idx):
        fo=self.field(tab,idx)
        if fo==0: return 0
        p=tab+fo
        return p + self.u32(p)
    def get_string(self,tab,idx):
        fo=self.field(tab,idx)
        if fo==0: return None
        p=tab+fo; s=p+self.u32(p); n=self.u32(s); return self.b[s+4:s+4+n].decode('latin1')
    def get_vec(self,tab,idx,esize=None):
        """returns (data_pos, length) for vector of scalars/tables"""
        fo=self.field(tab,idx)
        if fo==0: return None
        p=tab+fo; v=p+self.u32(p); n=self.u32(v); return (v+4,n)
    def get_vec_u32(self,tab,idx):
        r=self.get_vec(tab,idx)
        if r is None: return None
        p,n=r; return list(struct.unpack_from('<%dI'%n,self.b,p))
    def get_vec_bytes(self,tab,idx):
        r=self.get_vec(tab,idx)
        if r is None: return None
        p,n=r; return self.b[p:p+n]
    def get_vec_tables(self,tab,idx):
        r=self.get_vec(tab,idx)
        if r is None: return None
        p,n=r
        return [p+4*i+self.u32(p+4*i) for i in range(n)]
    def dump_fields(self,tab,maxf=24):
        out={}
        for i in range(maxf):
            fo=self.field(tab,i)
            if fo:
                p=tab+fo
                out[i]=(fo,self.b[p:p+16].hex())
        return out

def parse(path):
    raw=open(path,'rb').read()
    fb=FB(raw)
    root=fb.root()
    print('file len',hex(len(raw)),'root',hex(root))
    fields=fb.dump_fields(root)
    print('root fields:')
    for i,(fo,hexd) in fields.items():
        fo_val=root+fo
        # try interpret
        desc=''
        try:
            t=fb.get_string(root,i)
            if t is not None and len(t)<100 and all(32<=ord(c)<127 for c in t): desc=f'str={t!r}'
        except Exception: pass
        if not desc:
            u=fb.u32(fo_val)
            desc=f'u32={u} i32={fb.i32(fo_val)}'
        print(f'  f{i}: +{fo:#x} {desc}')
    nodes=fb.get_vec_tables(root,4)
    tensors=fb.get_vec_tables(root,5)
    print('nodes',len(nodes) if nodes else None,'tensors',len(tensors) if tensors else None)
    print('inputs',fb.get_vec_u32(root,6),'outputs',fb.get_vec_u32(root,7))
    for k in range(8,14):
        fo=fb.field(root,k)
        if fo:
            p=root+fo
            print(f'root f{k} raw', fb.b[p:p+24].hex())
    # nodes
    node_list=[]
    for i,t in enumerate(nodes or []):
        name=fb.get_string(t,0)
        nt=fb.get_scalar(t,1,'u8')
        attrs=fb.get_table(t,2)
        ins=fb.get_vec_u32(t,3)
        outs=fb.get_vec_u32(t,4)
        sc=fb.get_scalar(t,5,'u32')
        shp=fb.get_string(t,6)
        node_list.append(dict(i=i,name=name,type=nt,attr=attrs,ins=ins,outs=outs,sc=sc,shape=shp))
        print(f'N{i} {name} type={nt:#x} ins={ins} outs={outs} sc={sc:#x} shape={shp!r} attr={hex(attrs) if attrs else None}')
    tensor_list=[]
    for i,t in enumerate(tensors or []):
        name=fb.get_string(t,0)
        dims=fb.get_vec_u32(t,1)
        data=fb.get_vec_bytes(t,4)
        sc=fb.get_scalar(t,6,'u32')
        tensor_list.append(dict(i=i,name=name,dims=dims,data=data,sc=sc,tab=t))
        print(f'T{i} {name!r} dims={dims} data={len(data) if data is not None else None} sc={sc:#x}')
    return fb,root,node_list,tensor_list

if __name__=='__main__':
    parse(sys.argv[1])
