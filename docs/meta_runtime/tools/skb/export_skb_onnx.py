#!/usr/bin/env python3
"""Export Meta's surface keyboard model SKBV32_Day0 (skb_v32.py) to ONNX.

  export_skb_onnx.py SKBV32_Day0.ptez <out_dir>    -> skb_v32.onnx (float; holds Meta's weights: keep it private)

I/O (one frame, both hands; start from zeros; feed new_conv_state back, and write new_k, new_v over the oldest of the
caches' 80 frames, i.e. k_cache[:, :, :, n % 80] = new_k after frame n, so nothing else has to move):
  hand_features [1,2,62] (Meta's featurizer v4), latent [1,2,128] (DPE V32 mv_img_features), left hand first
  k_cache, v_cache [5,2,8,80,48] (layer, hand, head, frame)  conv_state [5,1,2,384,6]
  vocab_logits [1,57] (CTC over blank + 56 keys; see skb_v32.py)  modifier_logits [1,2,2] (Shift, Alt)
  new_k, new_v [5,2,8,48], new_conv_state"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skb_v32 import SKB


def main(model, out):
    os.makedirs(out, exist_ok=True)
    net = SKB(model).eval(); p = os.path.join(out, 'skb_v32.onnx')
    z = lambda *s: torch.zeros(*s)
    torch.onnx.export(net, (z(1, 2, 62), z(1, 2, 128), z(5, 2, 8, 80, 48), z(5, 2, 8, 80, 48), z(5, 1, 2, 384, 6)), p,
                      input_names=['hand_features', 'latent', 'k_cache', 'v_cache', 'conv_state'],
                      output_names=['vocab_logits', 'modifier_logits', 'new_k', 'new_v', 'new_conv_state'],
                      opset_version=17, dynamo=False)
    print('wrote', p)


if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    with torch.no_grad(): main(sys.argv[1], sys.argv[2])
