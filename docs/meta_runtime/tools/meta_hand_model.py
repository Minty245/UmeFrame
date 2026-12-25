#!/usr/bin/env python3
"""Meta's hand skeleton from the firmware -> hand_model.json for the tracker (no UmeTrack files needed).

  python3 meta_hand_model.py <runtime/common/defaultProfile.msgpack> <hand_model.json>
      [--rest-skeletons <runtime/common/defaultfbx_restSkeletons.msgpack> <meta_rest_skeletons.json>]

defaultProfile.msgpack (`handModel` + `skinnedModel` + `specialVertices`) is the generic hand Meta's tracker feeds its
pose model: 22 joints (axis, rest position in mm, limits), a 788-vertex skinned mesh with 17 bones, and named special
vertices (finger tips, palm center). It writes the same layout the umetrack backend loads (src/backends/umetrack/
ume_geometry.cpp): joints in meters, the tracker's 21 landmarks (5 finger tips, 15 joint centers, palm center) with
their bone weights, the 7 rigid wrist points the pose model's wrist output is fitted to, and the 15 mesh points Meta's
surface keyboard reads (tip, pad and edge vertex of each digit).

Checked: Meta's generic hand is numerically the same as UmeTrack's published generic hand (joints to 1e-5 mm, axes,
limits, mesh and skin weights), so this file is a drop-in for the UmeTrack one, built from the firmware instead.

--rest-skeletons also decodes defaultfbx_restSkeletons.msgpack: per hand (left, right) 19 bones as parent-relative
rest transforms (quaternion x,y,z,w; translation mm), the layout of Meta's older app-facing OVR hand skeleton
(wrist root, forearm stub, thumb 0-3, index/middle/ring 1-3, pinky 0-3; names inferred from the structure), plus its
22 joint axes and limits. Not used by the tracker; handy for mapping Meta's poses onto other skeletons (e.g. Valve's).
Both outputs hold Meta's data: keep them private.
"""
import json
import sys

import msgpack
import numpy as np

MM = 0.001
# The tracker's landmark layout (21): finger tips (thumb..pinky) as mesh vertices, then the joint centers below,
# then the palm center vertex. A joint center moves with the frame of the joint before it in its finger; the first
# joint of each finger (and the wrist) with the palm frame (1).
LANDMARK_JOINTS = [20, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19]
# Frame (bone) each joint rotates: 255 = none (the joint's rotation is folded into the next one's frame).
JOINT_FRAME = [255, 2, 3, 4, 255, 5, 6, 7, 255, 8, 9, 10, 255, 11, 12, 13, 255, 14, 15, 16, 255, 0]
PALM_FRAME = 1
# Meta's surface keyboard (featurizer v4) reads three mesh points per digit: the tip, pad and edge vertices. Meta's
# tracker takes them from the profile's specialVertices and falls back to these lists when the profile has none
# (its defaults; this profile has no fingerEdgeIndices).
KEYBOARD_DEFAULTS = {'fingerTipIndices': [662, 601, 517, 430, 695], 'fingerPadIndices': [646, 592, 508, 422, 686],
                     'fingerEdgeIndices': [649, 587, 503, 417, 676]}
OVR19 = ['WristRoot', 'ForearmStub', 'Thumb0', 'Thumb1', 'Thumb2', 'Thumb3', 'Index1', 'Index2', 'Index3',
         'Middle1', 'Middle2', 'Middle3', 'Ring1', 'Ring2', 'Ring3', 'Pinky0', 'Pinky1', 'Pinky2', 'Pinky3']


def joint_frame_of_landmark(j):
    first = j in (0, 4, 8, 12, 16, 20)
    return PALM_FRAME if first else JOINT_FRAME[j - 1]


def rigid_wrist_points():
    """The 7 points the pose model's wrist output is expressed in (origin, 3 axes, 3 plane diagonals; 0.1 m)."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, 0], [-1, 0, -1], [0, -1, -1]], float)
    n = np.linalg.norm(pts, axis=1, keepdims=True)
    return np.where(n > 0, pts / np.maximum(n, 1e-9) * 0.1, pts)


def load(path):
    return msgpack.unpackb(open(path, 'rb').read(), raw=False, strict_map_key=False)


def hand_model(profile):
    J = profile['handModel']['joints']
    assert len(J) == 22, f'expected 22 joints, got {len(J)}'
    sm, sv = profile['skinnedModel'], profile['specialVertices']
    verts = np.array(sm['RestPositions'], float)
    off, W = sm['SkinningOffsets'], sm['SkinningWeights']

    def vertex_weights(v):
        w = sorted(W[off[v]:off[v + 1]], key=lambda x: -x[1])[:3]
        idx = [int(b) for b, _ in w] + [w[0][0]] * (3 - len(w))
        wt = [float(x) for _, x in w] + [0.0] * (3 - len(w))
        return idx, wt

    rest = np.array([j['position'] for j in J], float)
    lm_pos, lm_idx, lm_w = [], [], []
    for v in sv['fingerTipIndices']:
        lm_pos.append(verts[v]); i, w = vertex_weights(v); lm_idx.append(i); lm_w.append(w)
    for j in LANDMARK_JOINTS:
        f = joint_frame_of_landmark(j)
        lm_pos.append(rest[j]); lm_idx.append([f] * 3); lm_w.append([1.0, 0.0, 0.0])
    v = sv['palmCenterIndex']
    lm_pos.append(verts[v]); i, w = vertex_weights(v); lm_idx.append(i); lm_w.append(w)
    # Surface keyboard points, per digit (thumb..little): tip, pad, edge.
    lists = {k: sv.get(k, d) for k, d in KEYBOARD_DEFAULTS.items()}
    kb = []
    for d in range(5):
        for k in ('fingerTipIndices', 'fingerPadIndices', 'fingerEdgeIndices'):
            v = lists[k][d]; i, w = vertex_weights(v)
            kb.append({'vertex': int(v), 'rest_position': (verts[v] * MM).tolist(), 'bone_indices': i, 'bone_weights': w})
    return {
        'source': "Meta Quest firmware runtime/common/defaultProfile.msgpack (generic hand; Meta's data, keep private)",
        'units': 'metres; left hand; joint angles in radians',
        'joint_names': [j['name'] for j in J],
        'joint_rotation_axes': [list(map(float, j['axis'])) for j in J],
        'joint_rest_positions': (rest * MM).tolist(),
        'landmark_rest_positions': (np.array(lm_pos) * MM).tolist(),
        'landmark_rest_bone_indices': lm_idx,
        'landmark_rest_bone_weights': lm_w,
        'joint_limits': [[float(j['lowerLimit']), float(j['upperLimit'])] for j in J],
        'wrist_rigid_points': rigid_wrist_points().tolist(),
        'surface_keyboard_points': kb,
    }


def rest_skeletons(data):
    out = []
    for side, sk in zip(('left', 'right'), data):
        bones = sk['bones']
        names = OVR19 if len(bones) == len(OVR19) else [f'bone{i}' for i in range(len(bones))]
        out.append({
            'hand': side,
            'units': 'translation mm, rotation quaternion x,y,z,w; each bone relative to its parent (inferred)',
            'bones': [{'name': n, 'rotation': b['r'], 'translation': b['t']} for n, b in zip(names, bones)],
            'joint_axes': sk.get('joints'),
            'joint_limits': sk.get('jalimits'),
        })
    return {'source': "Meta Quest firmware runtime/common/defaultfbx_restSkeletons.msgpack (keep private)",
            'hands': out}


def main():
    a = sys.argv[1:]
    if len(a) not in (2, 5) or (len(a) == 5 and a[2] != '--rest-skeletons'):
        sys.exit(__doc__)
    hm = hand_model(load(a[0]))
    json.dump(hm, open(a[1], 'w', newline='\n'))
    print('wrote', a[1])
    if len(a) == 5:
        json.dump(rest_skeletons(load(a[3])), open(a[4], 'w', newline='\n'), indent=1)
        print('wrote', a[4])


if __name__ == '__main__':
    main()
