"""Blender virtual-scene renderer for the Quest 3 four-camera layout.

  blender -b --python render_quest3_scene.py -- OUTDIR FACE_SIZE MODE P1 P2 P3 P4 [POSE]

  front: P1=head_y P2=head_z P3=human_yaw P4=unused
  self:  P1=pitch_down_deg P2=yaw_deg P3=roll_deg P4=human_yaw
  POSE:  rest | armsdown | armsup

Renders 6 cubemap faces per camera for side_left, front_left, front_right,
side_right using the fitted Quest 3 layout (local private JSON loaded by
quest3_model.py). Writes meta.json + q3_<name>_<face>.png.
"""
import bpy
import json
import math
import os
import sys
import time
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quest3_model as Q

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
outdir = argv[0] if len(argv) > 0 else 'render_q3'
face_size = int(argv[1]) if len(argv) > 1 else 512
mode = argv[2] if len(argv) > 2 else 'self'
p1 = float(argv[3]) if len(argv) > 3 else 30.0
p2 = float(argv[4]) if len(argv) > 4 else 0.0
p3 = float(argv[5]) if len(argv) > 5 else 0.0
p4 = float(argv[6]) if len(argv) > 6 else 0.0
pose = argv[7] if len(argv) > 7 else 'rest'
os.makedirs(outdir, exist_ok=True)

_, CAMERAS = Q.load_layout()
CAM_ORDER = ['side_left', 'front_left', 'front_right', 'side_right']

samples = int(os.environ.get('FHT_RENDER_SAMPLES', '24'))
glb = os.environ.get('FHT_HUMAN_GLB', '/tmp/fbs_model.glb')
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
for o in list(bpy.data.objects):
    if o.name not in ('mesh', 'Armature', 'Headset'):
        bpy.data.objects.remove(o, do_unlink=True)
human = bpy.data.objects['mesh']
arm = bpy.data.objects['Armature']
headset_empty = bpy.data.objects.get('Headset')
human_yaw = p3 if mode == 'front' else p4
arm.rotation_mode = 'XYZ'
arm.rotation_euler = (0, 0, math.radians(human_yaw))
human.location = (0, 0, 0)
bpy.context.view_layer.update()


def rotate_pose_bone_armspace(name, axis, deg):
    pb = arm.pose.bones.get(name)
    if pb is None:
        return
    pb.rotation_mode = 'QUATERNION'
    M = pb.matrix.copy()
    head = M.translation.copy()
    R = Matrix.Rotation(math.radians(deg), 4, Vector(axis))
    pb.matrix = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ M
    bpy.context.view_layer.update()


if pose == 'armsdown':
    rotate_pose_bone_armspace('b_l_arm', (0, 1, 0), 42)
    rotate_pose_bone_armspace('b_r_arm', (0, 1, 0), -42)
elif pose == 'armsup':
    rotate_pose_bone_armspace('b_l_arm', (0, 1, 0), -55)
    rotate_pose_bone_armspace('b_r_arm', (0, 1, 0), 55)

mat = bpy.data.materials.new('human_mat')
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get('Principled BSDF')
if bsdf:
    bsdf.inputs['Base Color'].default_value = (0.50, 0.48, 0.45, 1)
    bsdf.inputs['Roughness'].default_value = 0.8
human.data.materials.clear()
human.data.materials.append(mat)

bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
floor = bpy.context.object
fmat = bpy.data.materials.new('floor_mat')
fmat.use_nodes = True
fb = fmat.node_tree.nodes.get('Principled BSDF')
if fb:
    fb.inputs['Base Color'].default_value = (0.08, 0.08, 0.09, 1)
    fb.inputs['Roughness'].default_value = 0.9
floor.data.materials.append(fmat)

world = bpy.data.worlds.new('World')
bpy.context.scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
if bg:
    bg.inputs['Color'].default_value = (0.05, 0.06, 0.07, 1)
    bg.inputs['Strength'].default_value = 0.25

bpy.ops.object.light_add(type='AREA', location=(-1.2, -2.8, 3.0))
key = bpy.context.object
key.data.energy = 220
key.data.size = 3.0
key.rotation_euler = (math.radians(35), 0, math.radians(-20))
bpy.ops.object.light_add(type='AREA', location=(2.5, -1.5, 2.2))
fill = bpy.context.object
fill.data.energy = 70
fill.data.size = 2.5
fill.rotation_euler = (math.radians(65), 0, math.radians(55))

sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = samples
sc.cycles.use_denoising = False
sc.render.resolution_x = face_size
sc.render.resolution_y = face_size
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_mode = 'RGB'
sc.render.film_transparent = False
try:
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.look = 'None'
except Exception as e:
    print('view settings warn', e)
sc.view_settings.exposure = 0.0
sc.view_settings.gamma = 1.0

cam_data = bpy.data.cameras.new('facecam')
cam_data.type = 'PERSP'
cam_data.sensor_fit = 'AUTO'
FACE_FOV = float(os.environ.get('FHT_FACE_FOV', '120'))
cam_data.angle = math.radians(FACE_FOV)
cam_data.clip_start = 0.01
cam_data.clip_end = 100.0
cam = bpy.data.objects.new('facecam', cam_data)
sc.collection.objects.link(cam)
sc.camera = cam

if mode == 'front':
    R_bh = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    head_origin = np.array([0.0, p1, p2], dtype=np.float64)
elif mode == 'self':
    R_bh0 = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float64)
    pitch_down, yaw, roll = p1, p2, p3
    th = math.radians(-pitch_down)
    Rx = np.array([[1, 0, 0], [0, math.cos(th), -math.sin(th)], [0, math.sin(th), math.cos(th)]])
    yy = math.radians(yaw)
    Ry = np.array([[math.cos(yy), 0, math.sin(yy)], [0, 1, 0], [-math.sin(yy), 0, math.cos(yy)]])
    rr = math.radians(roll)
    Rz = np.array([[math.cos(rr), -math.sin(rr), 0], [math.sin(rr), math.cos(rr), 0], [0, 0, 1]])
    R_bh = R_bh0 @ Rx @ Ry @ Rz
    if headset_empty is not None:
        head_origin = np.array(headset_empty.matrix_world.translation, dtype=np.float64)
    else:
        head_origin = np.array([0.0, -0.1454, 1.6455], dtype=np.float64)
else:
    raise SystemExit('unknown mode ' + mode)

FACES = [
    ('pz', np.array([0, 0, 1.0]), np.array([0, -1.0, 0])),
    ('nz', np.array([0, 0, -1.0]), np.array([0, -1.0, 0])),
    ('px', np.array([1.0, 0, 0]), np.array([0, -1.0, 0])),
    ('nx', np.array([-1.0, 0, 0]), np.array([0, -1.0, 0])),
    ('py', np.array([0, 1.0, 0]), np.array([0, 0, 1.0])),
    ('ny', np.array([0, -1.0, 0]), np.array([0, 0, 1.0])),
]
meta = dict(face_size=face_size, face_fov_deg=FACE_FOV, mode=mode, pose=pose, human_yaw=human_yaw,
            head_origin=head_origin.tolist(), R_bh=R_bh.tolist(), cameras={},
            layout='quest3_cameras.json')


def basis_from_fu(f, u):
    f = f / np.linalg.norm(f)
    u = u / np.linalg.norm(u)
    x = np.cross(f, u)
    x = x / np.linalg.norm(x)
    zb = -f
    y = np.cross(zb, x)
    y = y / np.linalg.norm(y)
    return np.stack([x, y, zb], axis=1)


t0 = time.time()
for name in CAM_ORDER:
    cam_info = CAMERAS[name]
    R_world_cam, cam_pos_world = Q.camera_pose_in_blender(cam_info, head_origin, R_bh)
    faces_meta = []
    for fname, f, u in FACES:
        R_face = basis_from_fu(f, u)
        R_world = R_world_cam @ R_face
        M = np.eye(4)
        M[:3, :3] = R_world
        M[:3, 3] = cam_pos_world
        cam.matrix_world = Matrix(M.tolist())
        sc.render.filepath = os.path.join(outdir, f'q3_{name}_{fname}.png')
        bpy.ops.render.render(write_still=True)
        faces_meta.append(dict(name=fname, f=f.tolist(), u=u.tolist(),
                               x=basis_from_fu(f, u)[:, 0].tolist(), y=basis_from_fu(f, u)[:, 1].tolist()))
    meta['cameras'][name] = dict(R_world=R_world_cam.tolist(), pos_world=cam_pos_world.tolist(),
                                 R_hc=cam_info['R_cam_from_head'].T.tolist(),
                                 pos_head_m=(cam_info['pos_head_cm'] / 100.0).tolist(),
                                 target_size=cam_info['target_size'], faces=faces_meta)
    print('rendered', name, 'elapsed', time.time() - t0, flush=True)

joint_names = [
    'b_head', 'b_l_shoulder', 'b_l_arm', 'b_l_forearm', 'b_l_wrist',
    'b_r_shoulder', 'b_r_arm', 'b_r_forearm', 'b_r_wrist',
    'b_neck0', 'b_spine0', 'b_spine1', 'b_spine2', 'b_spine3',
]
gt_head = []
for n in joint_names:
    pb = arm.pose.bones.get(n)
    if pb is None:
        gt_head.append([0.0, 0.0, 0.0])
        continue
    p = np.array(arm.matrix_world @ pb.head, dtype=np.float64)
    gt_head.append((R_bh.T @ (p - head_origin)).tolist())
meta['joint_names'] = joint_names
meta['gt_head'] = gt_head
with open(os.path.join(outdir, 'meta.json'), 'w') as fp:
    json.dump(meta, fp, indent=1)
print('done', time.time() - t0, flush=True)
