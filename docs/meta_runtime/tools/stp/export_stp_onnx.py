#!/usr/bin/env python3
"""Export Meta's surface touchpad model to ONNX (float; holds Meta's weights: keep it private).

  export_stp_onnx.py STPV32_Day0.ptez <out_dir>         -> stp_v32.onnx (stp_v32.py)

I/O (one hand per run; feed each new_* output back as the next frame's input; start from zeros):
  feature [1,193]  21 landmarks x 3 (mm, touchpad frame, a left hand mirrored in x), confidence, hand scale, 128 DPE features
  last_tip [1,4,3]  last_wrist [1,3]  k_cache, v_cache [6,1,31,128]  conv_state [6,1,128,15]
  fingers [1,4,5]  per digit (thumb, index, middle, ring): contact probability, velocity x, y, 0, 0
  new_last_tip, new_last_wrist, new_k_cache, new_v_cache, new_conv_state"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stp_v32 import STP


def main(src, out):
    os.makedirs(out, exist_ok=True)
    net = STP(src).eval(); p = os.path.join(out, 'stp_v32.onnx')
    z = lambda *s: torch.zeros(*s)
    torch.onnx.export(net, (z(1, 193), z(1, 4, 3), z(1, 3), z(6, 1, 31, 128), z(6, 1, 31, 128), z(6, 1, 128, 15)), p,
                      input_names=['feature', 'last_tip', 'last_wrist', 'k_cache', 'v_cache', 'conv_state'],
                      output_names=['fingers', 'new_last_tip', 'new_last_wrist', 'new_k_cache', 'new_v_cache', 'new_conv_state'],
                      opset_version=17, dynamo=False)
    print('wrote', p)


if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    with torch.no_grad(): main(sys.argv[1], sys.argv[2])
