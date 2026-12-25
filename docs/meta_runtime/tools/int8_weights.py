#!/usr/bin/env python3
"""Store an exported model's weights as Meta stores them: int8, one scale per output channel.

  python3 int8_weights.py model.onnx model_int8.onnx [--accuracy-level 4]

Meta's surface keyboard and touchpad run on the Quest's NPU with int8 weights (16-bit activations); our float exports
hold those weights as q * scale. This finds every MatMul whose constant weights are exactly that (each column a whole
number of steps of one scale, -128 to 127 of them) and turns it into ONNX Runtime's MatMulNBits (8 bits, one scale for
all of a column's blocks): the same int8 values and scales as Meta's file, a quarter of the size, and int8 maths.
MatMuls that aren't int8 underneath (Meta's fp32 CPU layers, the input and head projections) stay float.
accuracy level 4: ONNX Runtime also rounds each MatMul's input to int8 per block of 32 (fastest; Meta keeps 16 bits);
0: float input (the weights alone are int8). Needs onnx and numpy.
"""
import argparse, sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

BLOCK = 32


def int8_columns(w, tol=2e-3):
    """w [K, N] float -> (q int8 [K, N], scale [N]) when every column is a whole number of steps of one scale
    (-128..127), else None. Tries each possible largest step count per column."""
    amax = np.abs(w).max(0)
    found = amax == 0                      # all-zero columns: any scale
    best = np.where(found, 1.0, 0.0)
    for m in range(128, 0, -1):
        s = np.where(found, 1.0, amax / m)
        r = w / s
        ok = (np.abs(r - np.round(r)).max(0) < tol) & ~found
        if m == 128: ok &= w.max(0) < amax  # 128 steps only downwards (int8 ends at +127)
        best[ok] = s[ok]; found |= ok
        if found.all(): break
    if not found.all(): return None
    q = np.round(w / best).astype(np.int64)
    if q.max() > 127 or q.min() < -128 or np.abs(q * best - w).max() > 1e-6 * max(1.0, float(np.abs(w).max())): return None
    return q.astype(np.int8), best.astype(np.float32)


def convert(src, dst, level=4):
    m = onnx.load(src); g = m.graph
    init = {i.name: i for i in g.initializer}
    uses = {}
    for n in g.node:
        for x in n.input: uses[x] = uses.get(x, 0) + 1
    nodes, done, kept, drop = [], 0, 0, set()
    for n in g.node:
        b = n.input[1] if n.op_type == 'MatMul' else None
        w = numpy_helper.to_array(init[b]) if b in init else None
        r = int8_columns(w.astype(np.float64)) if w is not None and w.ndim == 2 and w.shape[0] % BLOCK == 0 else None
        if r is None:
            if n.op_type == 'MatMul' and w is not None: kept += 1
            nodes.append(n); continue
        q, s = r; K, N = q.shape; nb = K // BLOCK
        blob = (q.T.astype(np.int16) + 128).astype(np.uint8).reshape(N, nb, BLOCK)  # unsigned, zero point 128
        name = n.output[0] + '_int8'
        g.initializer.extend([numpy_helper.from_array(blob, name + '_B'),
                              numpy_helper.from_array(np.repeat(s, nb).astype(np.float32), name + '_scales')])
        nodes.append(helper.make_node('MatMulNBits', [n.input[0], name + '_B', name + '_scales'], list(n.output),
                                      name=name, domain='com.microsoft', K=K, N=N, bits=8, block_size=BLOCK,
                                      accuracy_level=level))
        uses[b] -= 1
        if uses[b] == 0: drop.add(b)
        done += 1
    del g.node[:]; g.node.extend(nodes)
    keep = [i for i in g.initializer if i.name not in drop]
    del g.initializer[:]; g.initializer.extend(keep)
    if not any(o.domain == 'com.microsoft' for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid('com.microsoft', 1))
    onnx.save(m, dst)
    print(f'wrote {dst}: {done} MatMuls int8, {kept} float (not int8 underneath)')
    return done


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--accuracy-level', type=int, default=4, choices=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    sys.exit(0 if convert(a.src, a.dst, a.accuracy_level) else 1)
