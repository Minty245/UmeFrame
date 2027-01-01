#!/usr/bin/env python3
"""Export Meta's Quest 3 FBS body models (FBS_3PT / FBS_IOBT) to a compact runtime file (.ufb3).

Inputs (all from your own firmware copy / local extraction):
  --ctx  <model_d0.ctx / model_iobt_d0.ctx>      extracted by boltnn_extract_ctx.py from the wrapper BoltNN blob
  --blob <wrapped_module___loweredModule__.bin>  from ptl_inspect.py on odm-bodytracking/fbs/model*.jit
  --io   <model.jit / model_iobt.jit>            archive/extra/model_io.json inside the .jit (or a JSON file)
  --out  <body.ufb3>                             private runtime model file (holds Meta's weights; keep local)
  --model auto|3pt|iobt                          optional override; auto detects from model_io joint count

Output format: magic 'UFB3', version, json_len, blob_len, JSON header, binary blob.
All arrays are little-endian. The model file holds Meta's weights: keep it private/local.
"""
import argparse, json, struct, sys, os, zipfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sem
from boltnn_fb import FB
from model_d0_ref import GraphRunner

CTX = BLOB = IOJSON = OUT = None

# QNN context addresses for the two FBS models.  SG0 is the temporal conv encoder
# (3PT: 27 features / IOBT: 81 features), SG1 is the pose/contact head.
MODELS = {
    '3pt': {
        'sg0': (0x29d4, 0x2c0c, 0x2d80, 0x4f40, {1: None, 2: 0x63c0, 3: 0x7745c0}, 2, 2, 'SG0'),
        'sg1': (0x8389dc, 0x838bf4, 0x838ee4, 0x83bb8c, {1: None, 3: 0x83d3c8}, 7, 7, 'SG1'),
        'name': 'FBS_3PT',
    },
    'iobt': {
        'sg0': (0x2a1c, 0x2c54, 0x2dc8, 0x4f50, {1: None, 2: 0x6408, 3: 0x79c608}, 2, 2, 'SG0'),
        'sg1': (0x860a24, 0x860c3c, 0x860f38, 0x863cbc, {1: None, 3: 0x865410}, 7, 7, 'SG1'),
        'name': 'FBS_IOBT',
    },
}

# Meta's runtime keeps rotations only for these input joint names (see F_3b4f00 in
# libbodyapiservice); the other joints' 6 rotation rows are zeroed before normalization.
ROTATION_JOINT_NAMES = {'b_head', 'b_r_wrist', 'b_l_wrist', '', 'b_r_leg'}

blob = bytearray()
def add_blob(arr, dtype):
    while len(blob) % 8:
        blob.append(0)
    a = np.ascontiguousarray(arr, dtype=dtype)
    off = len(blob)
    b = a.tobytes()
    blob.extend(b)
    return {"off": off, "n": int(a.size), "dtype": np.dtype(dtype).str[1:]}

def build_graph(name, r):
    blocks = {}
    block_inits = []  # list of uint16[1024] arrays (or None)
    def block_id(key):
        if key in blocks: return blocks[key]
        idx = len(blocks); blocks[key] = idx
        if key[0] == 'file':
            # convert raw file CH block to logical [8,4,32] block (same as GraphRunner.get_ch_logical)
            off = key[1]
            rawb = r.D[off:off+2048]
            u16 = np.frombuffer(rawb, dtype='<u2')
            blk = np.zeros((8,4,32), dtype=np.uint16)
            for h in range(8):
                for w4 in range(4):
                    for c in range(32):
                        idx2 = h*128 + (w4>>1)*64 + c*2 + (w4&1)
                        blk[h,w4,c] = u16[idx2]
            block_inits.append(blk.reshape(-1).copy())
        else:
            block_inits.append(np.zeros(1024, dtype=np.uint16))
        return idx

    # FH alias map: dummy FH slot -> source slot sharing block address
    alias = {}
    for s in sorted(r.dummy_fh):
        t = r.T[s]; b = t.get('block')
        src = [k for k,tt in r.T.items() if tt.get('fmt')=='FH' and tt.get('block')==b and k!=s]
        assert len(src)==1, (name, s, src)
        alias[s] = src[0]
    def canon(s): return alias.get(s, s)

    tensors = {}
    def meta(slot):
        if slot in tensors: return tensors[slot]
        t = r.T[slot]
        fmt = t['fmt']
        sh = r.shape(slot)
        iface = r.iface(slot)
        d = {"fmt": fmt, "zp": int(iface['zp']), "scale": float(iface['scale'])}
        if sh is not None:
            d["shape"] = [int(x) for x in sh]
        if fmt == 'CH':
            shd = t['shape']
            d["raw"] = [int(x) for x in shd['raw']]
            d["eff"] = [int(x) for x in shd['eff']]
            bu = t.get('blocks_used', [])
            d["blocks"] = [block_id(k) for k in bu]
        if slot in alias:
            d["alias"] = int(alias[slot])
        if fmt in ('FH','fH','Ff') and sh is None:
            raise RuntimeError(f'{name} slot {slot} fmt {fmt} has no shape')
        tensors[slot] = d
        return d

    def slot_meta_ensure(s):
        meta(s)
        if s in alias: meta(alias[s])

    ops = []
    for op in r.g.ops:
        cn = op['cname']; ins = [x['slot'] for x in op['inputs']]; outs = [x['slot'] for x in op['outputs']]
        if cn.startswith('*InputSlice') or cn.startswith('*OutputSlice') or cn.startswith('@') or cn in ('Const','Shape','@SyncOp'):
            continue
        if cn.startswith('ConvLayer.opt.weights_to_vtcm'):
            continue
        if cn.startswith('Quantize@FH.Ff'):
            i,o = ins[0], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            ops.append({"op":"quantize","in":i,"out":o}); continue
        if cn.startswith('Dequantize@Ff.CH'):
            i,o = ins[0], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            ops.append({"op":"dequantize","in":i,"out":o}); continue
        if cn.startswith('ForceFormat_Crouton_f2c'):
            i,o = ins[0], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            ops.append({"op":"ff_f2c","in":i,"out":o}); continue
        if cn.startswith('ForceFormat_Flat_c2f'):
            i,o = ins[0], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            ops.append({"op":"ff_c2f","in":i,"out":o}); continue
        if cn.startswith('ConvLayer_s1'):
            i,w_slot,fi_slot,o = ins[0], ins[1], ins[2], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            w, CoutG, Cout_raw, CinG = r.load_xpb(w_slot)
            lo, hi, fiCoutG = r.load_fi(fi_slot)
            assert CoutG == fiCoutG
            cin_use = CinG * 32
            W = w[:Cout_raw, :cin_use].astype(np.int8)
            lo_flat = lo.reshape(-1)[:Cout_raw].astype(np.uint32)
            hi_flat = hi.reshape(-1)[:Cout_raw].astype(np.int32)
            ops.append({"op":"conv","in":i,"out":o,"cout":int(Cout_raw),"cin_use":int(cin_use),
                        "w":add_blob(W,'i1'),"lo":add_blob(lo_flat,'u4'),"hi":add_blob(hi_flat,'i4')})
            continue
        if cn.startswith('Transpose_impl'):
            i,o = ins[0], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            perm = [int(x) for x in r.const_words(ins[2])]
            ops.append({"op":"transpose","in":i,"out":o,"perm":perm}); continue
        if cn.startswith('Gather@'):
            i,o = ins[0], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            axis = int(r.const_words(ins[1])[0])
            idx = [int(x) for x in r.const_words(ins[2])]
            ops.append({"op":"gather","in":i,"out":o,"axis":axis,"indices":idx}); continue
        if cn.startswith('SlicePad_shape_inplace'):
            i,o = ins[0], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            offsets = [int(x) for x in r.const_words(ins[2])]
            shp = [int(x) for x in r.const_words(ins[3])]
            ops.append({"op":"slicepad","in":i,"out":o,"offsets":offsets,"shape":shp}); continue
        if cn.startswith('addsub_op_flat'):
            a,b,o = ins[0], ins[1], outs[0]
            slot_meta_ensure(a); slot_meta_ensure(b); slot_meta_ensure(o)
            fi = r.const_words(ins[2])
            byte2 = (int(fi[0]) >> 16) & 0xff
            byte4 = int(fi[1]) & 0xff
            ops.append({"op":"addsub","a":a,"b":b,"out":o,"byte2":byte2,"byte4":byte4}); continue
        if cn.startswith('Add.tcm'):
            a,b,o = ins[0], ins[1], outs[0]
            slot_meta_ensure(a); slot_meta_ensure(b); slot_meta_ensure(o)
            ops.append({"op":"addtcm","a":a,"b":b,"out":o}); continue
        if cn.startswith('Concat@'):
            axis = int(r.const_words(ins[0])[0])
            arrs = ins[1:]; o = outs[0]
            for s in arrs: slot_meta_ensure(s)
            slot_meta_ensure(o)
            ops.append({"op":"concat","ins":arrs,"out":o,"axis":axis}); continue
        if cn.startswith('flat_from_vtcm') or cn.startswith('flat_to_vtcm'):
            i,o = ins[0], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            ops.append({"op":"flatcopy","in":i,"out":o}); continue
        if 'QuantizedActivation.real16' in cn:
            i,fbslot,o = ins[0], ins[1], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            b = r.file_block(fbslot)
            lut = np.frombuffer(r.D[b[1]:b[1]+131072], dtype='<u2').copy()
            ops.append({"op":"lut","in":i,"out":o,"lut":add_blob(lut,'u2')}); continue
        if cn.startswith('tanh_16'):
            i,o = ins[0], outs[0]
            slot_meta_ensure(i); slot_meta_ensure(o)
            ops.append({"op":"tanh","in":i,"out":o}); continue
        raise RuntimeError(f'{name}: unhandled op {cn} ins={ins} outs={outs}')

    # serialize block inits as one blob array of uint16 blocks [nblocks,1024]
    blk_arr = np.stack(block_inits) if block_inits else np.zeros((0,1024), dtype=np.uint16)
    blk_ref = add_blob(blk_arr.reshape(-1), 'u2') if block_inits else None
    return {"tensors": {str(k): v for k, v in tensors.items()},
            "nblocks": len(block_inits),
            "block_init": blk_ref,
            "ops": ops}


def derive_overrides(r, name):
    """Build shape overrides from the graph's InputSlice/OutputSlice shape constants.

    Pre-format tensors carry no shape in the context; the slice ops do, and the
    Quantize output feeding SG0/SG1 gets the same shape as its pre input.
    """
    ov = {}
    inputs = []
    outputs = []
    for op in r.g.ops:
        cn = op['cname']; ins = [x['slot'] for x in op['inputs']]; outs = [x['slot'] for x in op['outputs']]
        if cn.startswith('*InputSlice'):
            shp = [int(x) for x in r.const_words(ins[2])]
            out = outs[0]
            ov[(name, out)] = tuple(shp)
            inputs.append((out, tuple(shp)))
            for op2 in r.g.ops:
                if op2['cname'].startswith('Quantize') and op2['inputs'][0]['slot'] == out:
                    ov[(name, op2['outputs'][0]['slot'])] = tuple(shp)
        elif cn.startswith('*OutputSlice'):
            shp = [int(x) for x in r.const_words(ins[1])]
            out = ins[0]
            ov[(name, out)] = tuple(shp)
            idx = int(r.const_words(ins[3])[-1])
            outputs.append((idx, out, tuple(shp)))
    return ov, inputs, outputs


def wrapper_info(raw):
    fb = FB(raw); root = fb.root()
    nodes = fb.get_vec_tables(root, 4)
    tensors = fb.get_vec_tables(root, 5)
    inputs = fb.get_vec_u32(root, 6)
    outputs = fb.get_vec_u32(root, 7)
    def dims(i): return fb.get_vec_u32(tensors[i], 1)
    def data(i): return fb.get_vec_bytes(tensors[i], 4)
    def f32(i):
        b = data(i)
        return np.frombuffer(b, dtype='<f4').astype(np.float32)
    qnn = []
    lstm = gather = conv = None
    for n in nodes:
        nm = fb.get_string(n, 0) or ''
        ins = fb.get_vec_u32(n, 3) or []
        outs = fb.get_vec_u32(n, 4) or []
        if nm.startswith('QnnNode'):
            qnn.append((ins, outs))
        elif nm.startswith('LSTMNode'):
            lstm = (ins, outs)
        elif nm.startswith('GatherNode'):
            gather = ins
        elif nm.startswith('ConvNode'):
            conv = ins
    assert len(qnn) == 2 and lstm is not None and gather is not None and conv is not None
    sg0_ins, sg0_outs = qnn[0]
    sg1_ins, sg1_outs = qnn[1]
    assert len(sg0_ins) == 1 and len(sg1_ins) == 2
    # wrapper T0 is the model input [1,1,n_features,time_window]
    t0_dims = dims(inputs[0])
    # LSTM weights: node inputs are [x, h, c, W_ih, W_hh, bias]
    wih_i, whh_i, bias_i = lstm[0][3], lstm[0][4], lstm[0][5]
    wih_dims = dims(wih_i); whh_dims = dims(whh_i); bias_dims = dims(bias_i)
    assert wih_dims == whh_dims and len(wih_dims) == 2 and wih_dims[0] == 4 * wih_dims[1]
    hidden = int(wih_dims[1])
    W_ih = f32(wih_i).reshape(wih_dims[0], wih_dims[1])
    W_hh = f32(whh_i).reshape(whh_dims[0], whh_dims[1])
    bias = f32(bias_i).reshape(-1)
    assert bias.size == 4 * hidden
    # SG1 outputs: [contact, hip, root_t, root_r, feat] wrapper order
    sg1_out_dims = [dims(i) for i in sg1_outs]
    # Conv head weights: [60,1,1,256] and [60]
    conv_w_i, conv_b_i = conv[1], conv[2]
    cw_dims = dims(conv_w_i); cb_dims = dims(conv_b_i)
    assert len(cw_dims) == 4 and cw_dims[1] == 1 and cw_dims[2] == 1
    n_pose = int(cw_dims[0]); feat_dim = int(cw_dims[3])
    W_conv = f32(conv_w_i).reshape(n_pose, feat_dim)
    b_conv = f32(conv_b_i).reshape(-1)
    assert b_conv.size == n_pose
    # Gather indices for the 27 features fed alongside LSTM hidden state into SG1
    idx_i = gather[1]
    idx = np.frombuffer(data(idx_i), dtype='<i4').astype(int).tolist()
    return {
        't0_dims': t0_dims, 'sg1_in_ids': sg1_ins, 'sg1_out_ids': sg1_outs,
        'sg1_in_dims': [dims(i) for i in sg1_ins],
        'sg1_out_dims': sg1_out_dims, 'hidden': hidden,
        'W_ih': W_ih, 'W_hh': W_hh, 'bias': bias,
        'W_conv': W_conv, 'b_conv': b_conv, 'n_pose': n_pose, 'feat_dim': feat_dim,
        'gather_indices': idx,
    }


def main():
    global CTX, BLOB, IOJSON, OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ctx', required=True, help='model_d0.ctx / model_iobt_d0.ctx (extracted from the wrapper BoltNN blob)')
    ap.add_argument('--blob', required=True, help='wrapped_module___loweredModule__.bin (ptl_inspect.py on model*.jit)')
    ap.add_argument('--io', required=True, help='model.jit/model_iobt.jit (or model_io.json)')
    ap.add_argument('--out', required=True, help='output .ufb3 model file')
    ap.add_argument('--model', choices=['auto', '3pt', 'iobt'], default='auto')
    a = ap.parse_args()
    CTX, BLOB, IOJSON, OUT = a.ctx, a.blob, a.io, a.out
    if zipfile.is_zipfile(IOJSON):
        with zipfile.ZipFile(IOJSON) as z:
            io_obj = json.loads(z.read('archive/extra/model_io.json'))
    else:
        io_obj = json.load(open(IOJSON))
    inp = io_obj['inputs']
    names = list(inp['input_param_names'])
    n_joints = len(names)
    n_features = n_joints * 9
    time_window = int(inp.get('time_window_size', 27))
    model_key = a.model
    if model_key == 'auto':
        if n_joints == 3: model_key = '3pt'
        elif n_joints == 9: model_key = 'iobt'
        else: raise SystemExit(f'unsupported model input joint count {n_joints}')
    cfg = MODELS[model_key]
    if n_joints * 9 != n_features:
        raise SystemExit('bad n_features')
    head_offset = 0
    if 'b_head' in names:
        head_offset = names.index('b_head') * 9
    rot_joints = [i for i, nm in enumerate(names) if nm in ROTATION_JOINT_NAMES]

    D = open(CTX, 'rb').read()
    def make_runner(which):
        g = sem.Dec2(D, *cfg[which])
        r = GraphRunner(g, cfg[which][-1], D, {})
        ov, inputs, outputs = derive_overrides(r, cfg[which][-1])
        r.overrides = ov
        return r, inputs, outputs
    r0, in0, out0 = make_runner('sg0')
    r1, in1, out1 = make_runner('sg1')
    sg0 = build_graph('SG0', r0)
    sg1 = build_graph('SG1', r1)

    raw = open(BLOB, 'rb').read()
    wi = wrapper_info(raw)
    t0_dims = wi['t0_dims']
    if len(t0_dims) != 4 or t0_dims[2] != n_features or t0_dims[3] != time_window:
        raise SystemExit(f'wrapper input dims {t0_dims} != [1,1,{n_features},{time_window}]')
    if len(wi['gather_indices']) != 27 or any(i < 0 or i >= n_features for i in wi['gather_indices']):
        raise SystemExit('bad gather indices')

    # Normalization buffers in model_io.json are [time][features]; the runtime transposes
    # them to [features][time] (see FUN_004b7ef0), matching wrapper T0.
    norm = inp['input_normalization']
    nshape = norm['mean'].get('shape', [time_window, n_features])
    if list(nshape) != [time_window, n_features]:
        raise SystemExit(f'bad normalization shape {nshape}')
    mean_raw = np.array(norm['mean']['buffer'], dtype=np.float32).reshape(time_window, n_features)
    std_raw = np.array(norm['std']['buffer'], dtype=np.float32).reshape(time_window, n_features)
    mean = mean_raw.T.copy().reshape(-1)
    std = std_raw.T.copy().reshape(-1)

    # Graph input/output slot discovery.
    if len(in0) != 1 or len(out0) != 1:
        raise SystemExit(f'bad SG0 slices: {in0} {out0}')
    sg0_in = in0[0][0]
    sg0_out = out0[0][1]
    if sorted(i for i, _, _ in out1) != [0, 1, 2, 3, 4]:
        raise SystemExit(f'bad SG1 output indices: {out1}')
    out_by_idx = {i: (slot, shp) for i, slot, shp in out1}
    in_by_len = {}
    for slot, shp in in1:
        in_by_len[int(shp[-1])] = slot
    if 91 not in in_by_len or 27 not in in_by_len:
        raise SystemExit(f'bad SG1 inputs: {in1}')
    sg1_in_h = in_by_len[91]
    sg1_in_x = in_by_len[27]
    # Validate wrapper SG1 input/output shapes match the graph slice shapes.
    w_in_dims = wi['sg1_in_dims']
    if [int(d[-1]) for d in w_in_dims] != [91, 27]:
        raise SystemExit(f'bad wrapper SG1 input dims {w_in_dims}')
    w_out_dims = wi['sg1_out_dims']
    if len(w_out_dims) != 5:
        raise SystemExit(f'bad wrapper SG1 outputs {w_out_dims}')
    for k, dims_k in enumerate(w_out_dims):
        shp = out_by_idx[k][1]
        n_w = int(np.prod(dims_k)); n_g = int(np.prod(shp))
        if n_w != n_g:
            raise SystemExit(f'wrapper SG1 output {k} dims {dims_k} != graph shape {shp}')
    if [int(d[-1]) for d in w_out_dims] != [4, 1, 3, 6, 256]:
        raise SystemExit(f'unexpected wrapper SG1 output dims {w_out_dims}')
    header = {
        "version": 1,
        "model": cfg['name'],
        "time_window": time_window, "n_features": n_features, "n_joints": n_joints,
        "head_offset": head_offset, "rot_joints": rot_joints,
        "sg1_x_indices": wi['gather_indices'],
        "mean": add_blob(mean,'f4'), "std": add_blob(std,'f4'),
        "lstm": {"w_ih": add_blob(wi['W_ih'],'f4'), "w_hh": add_blob(wi['W_hh'],'f4'),
                 "bias": add_blob(wi['bias'],'f4')},
        "conv": {"w": add_blob(wi['W_conv'],'f4'), "b": add_blob(wi['b_conv'],'f4')},
        "graphs": {"SG0": sg0, "SG1": sg1},
        "io": {
            "sg0_in": sg0_in, "sg0_out": sg0_out,
            "sg1_in_h": sg1_in_h, "sg1_in_x": sg1_in_x,
            "sg1_contact": out_by_idx[0][0], "sg1_hip": out_by_idx[1][0],
            "sg1_root_t": out_by_idx[2][0], "sg1_root_r": out_by_idx[3][0],
            "sg1_feat": out_by_idx[4][0],
        }
    }
    js = json.dumps(header, separators=(',',':')).encode()
    with open(OUT, 'wb') as f:
        f.write(b'UFB3')
        f.write(struct.pack('<III', 1, len(js), len(blob)))
        f.write(js)
        f.write(blob)
    print('wrote', OUT, 'model', model_key, 'json', len(js), 'blob', len(blob),
          'ops', len(sg0['ops']), len(sg1['ops']),
          'tensors', len(sg0['tensors']), len(sg1['tensors']), 'blocks', sg0['nblocks'], sg1['nblocks'],
          'sg0_in/out', sg0_in, sg0_out, 'sg1_in_h/x', sg1_in_h, sg1_in_x,
          'sg1_out', {k: v[0] for k, v in out_by_idx.items()})

if __name__ == '__main__':
    main()
