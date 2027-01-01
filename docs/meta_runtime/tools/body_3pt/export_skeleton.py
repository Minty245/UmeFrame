#!/usr/bin/env python3
"""Export the body skeleton FK description (rest transforms + FB_momentum joint weights)
from the extracted model definition into a compact local JSON file. Meta's skeleton data
stays private/local: do not commit the generated JSON."""
import argparse, json, os

TRACKER_JOINTS = [
    "b_root", "b_spine3", "b_l_foot", "b_r_foot",
    "b_l_leg", "b_r_leg", "b_l_forearm", "b_r_forearm",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gltf", required=True, help="extracted fbs model definition JSON (glTF + FB_momentum)")
    ap.add_argument("--io", required=True, help="model_io.json from model.jit")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.gltf) as f:
        obj = json.load(f)
    with open(args.io) as f:
        io = json.load(f)
    nodes = obj["nodes"]
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    joints = obj["extensions"]["FB_momentum"]["transform"]["joints"]
    out_names = io["outputs"]["output_params_names"]
    if len(out_names) < 66:
        raise SystemExit(f"unexpected output_params_names length {len(out_names)}")
    pose_params = out_names[6:]
    out_nodes = []
    for i, n in enumerate(nodes):
        t = n.get("translation", [0.0, 0.0, 0.0])
        q = n.get("rotation", [0.0, 0.0, 0.0, 1.0])
        nm = n.get("name", "")
        w = {}
        for ax, ws in joints.get(nm, {}).items():
            w[ax] = [[p, float(v)] for p, v in ws.items()]
        out_nodes.append({
            "name": nm,
            "parent": parent.get(i, -1),
            "t": [float(t[0]) * 100.0, float(t[1]) * 100.0, float(t[2]) * 100.0],
            "q": [float(q[0]), float(q[1]), float(q[2]), float(q[3])],
            "w": w,
        })
    out = {
        "version": 1,
        "nodes": out_nodes,
        "pose_params": pose_params,
        "trackers": TRACKER_JOINTS,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {args.out}: {len(out_nodes)} nodes, {len(pose_params)} pose params")

if __name__ == "__main__":
    main()
