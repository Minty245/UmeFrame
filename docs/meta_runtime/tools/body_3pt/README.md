# Body 3PT / IOBT (FBS_3PT / FBS_IOBT)

Meta's Quest 3 body-estimation pose models (`odm-bodytracking/fbs/model.jit` FBS_3PT and `model_iobt.jit` FBS_IOBT)
run on PC through UmeFrame's own quantized runtime (`src/backends/body3pt/`) and `fht_body3pt`. The converted
`.ufb3` file holds Meta's weights: keep it private and local.

| Model | Input | Joints | Output |
|---|---|---|---|
| FBS_3PT | 27 features x 27 frames | 3: `b_head`, `b_r_wrist`, `b_l_wrist` | 4 foot contacts + hip contact + 69 pose values |
| FBS_IOBT | 81 features x 27 frames | 9: `b_head`, `b_r_shoulder`, `b_r_arm`, `b_r_forearm`, `b_r_wrist`, `b_l_shoulder`, `b_l_arm`, `b_l_forearm`, `b_l_wrist` | same |

Each joint is 9 floats: position in cm + the first two rows of its rotation matrix. Only the rotation rows for
`b_head`, `b_r_wrist`, `b_l_wrist` (and `b_r_leg` if present) are used; the other joints' rotation rows are zeroed
before normalization. The runtime handles both layouts from the model header (feature count, joint count, head
offset, rotation mask, SG1 gather indices).

## Build the runtime model from your firmware copy

`model.jit` / `model_iobt.jit` are TorchScript archives; `ptl_inspect.py` extracts their BoltNN wrapper blobs, which
embed the QNN contexts (the SG0/SG1 graphs). `export_body3pt.py` decodes both graphs, the LSTM/Conv wrapper weights,
and the model_io normalization into the compact runtime file. It auto-detects 3PT vs IOBT from the model_io joint
count (`--model 3pt|iobt` overrides).

```
python3 docs/meta_runtime/tools/ptl_inspect.py model.jit inspected/model
python3 docs/meta_runtime/tools/boltnn_extract_ctx.py inspected/model/boltnn/wrapped_module___loweredModule__.bin inspected/ctx
python3 docs/meta_runtime/tools/body_3pt/export_body3pt.py \
  --ctx inspected/ctx_d0.ctx \
  --blob inspected/model/boltnn/wrapped_module___loweredModule__.bin \
  --io model.jit \
  --out ~/.local/share/frame-hand-tracking/models/body3pt/body_3pt.ufb3

python3 docs/meta_runtime/tools/ptl_inspect.py model_iobt.jit inspected/model_iobt
python3 docs/meta_runtime/tools/boltnn_extract_ctx.py inspected/model_iobt/boltnn/wrapped_module___loweredModule__.bin inspected/ctx_iobt
python3 docs/meta_runtime/tools/body_3pt/export_body3pt.py \
  --ctx inspected/ctx_iobt_d0.ctx \
  --blob inspected/model_iobt/boltnn/wrapped_module___loweredModule__.bin \
  --io model_iobt.jit \
  --out ~/.local/share/frame-hand-tracking/models/body3pt/body_iobt.ufb3
```

`--io` accepts either the `.jit` archive itself (reads `archive/extra/model_io.json`) or an extracted `model_io.json`.

## In the unified tracker (`fht-trackerd`)

`fht-trackerd` now runs FBS_3PT/FBS_IOBT itself, alongside hand tracking on Steam Frame and PSVR2 or alone on a
generic HMD (`headset = auto|steam_frame|psvr2|generic`, `body3pt = 1`). It polls OpenVR in its own thread, runs the
model at display rate / `body3pt_stride` (auto ~36 Hz), extrapolates and sends the eight virtual trackers every display
frame to `fht_trackers` over UDP 27872. Wrists come from the controllers while held and from hand tracking
(`index_device_pose`) when controllers are put down. `finger_emulation = 1` additionally seeds the hand model from a
held controller pose for Knuckles-style finger bones (see `docs/TRACKERD.md`). `fht_body3pt` remains the standalone
diagnostic tool and uses the same feature builder (`src/backends/body3pt/body3pt_features.*`).

## Run on PSVR2 / SteamVR controllers

With SteamVR running (PS VR2 App + PSVR2 Toolkit) and both controllers tracked:

```
fht_body3pt --model ~/.local/share/frame-hand-tracking/models/body3pt/body_3pt.ufb3 --seconds 10
```

It feeds head + right/left controller poses into the model at SteamVR's display rate, using Meta's decimation stride
(`stride = 1 + max(0, floor(rate/36 - 0.3))`; 72 Hz -> 2, 90 Hz -> 3, 120 Hz -> 4). Input pose conversion matches
`prepareFbsInputData` / `FUN_00555620` in `libbodyapiservice.so`:

- OpenVR device pose -> tracker frame: local pre-rotation `S = diag(-1, 1, -1)` for the headset; for both Sense
  controllers, `Rx(39 deg) @ [[-1,0,0],[0,0,-1],[0,-1,0]]` = `[[-1,0,0],[0,0.62932,-0.77715],[0,-0.77715,-0.62932]]`.
  This is a 180 degree rotation about a tilted yz axis combined with the 39 degree IMU pitch offset (matches PSVR2
  Toolkit's controller IMU offset); fitted on model self-consistency and body contacts. The old `Sx = diag(1,-1,-1)`
  is wrong.
- Static tracker -> skeleton joint transforms: `q_out = q_in * conj(q_s)/|q_s|^2`, `t_out = t_in - R(q_out) * t_s`:
  - head: `q_s=[0.5,0.5,0.5,-0.5]`, `t_s=[8.5955,7.063,0]` cm
  - right wrist: `q_s=[0.5,-0.5,-0.5,0.5]`, `t_s=[-10,-5,3]` cm
  - left wrist: `q_s=[0.5,-0.5,0.5,-0.5]`, `t_s=[10,5,-3]` cm
- Feature layout per joint: position cm, 6D = first two rows of the rotation matrix. For 3PT the feature row
  order is `[head, right wrist, left wrist]`.

Every model run prints the 4 foot contact scores (`b_l_ball, b_r_ball, b_l_subtalar, b_r_subtalar`), hip/spine0
contact score, root translation and root 6D rotation. `--log out.csv` writes all 69 pose values per run; `--log-frames
raw.bin` writes the raw 27-float head/wrist features (order `[head,right,left]`) and `--log-input in.bin` the
transformed model input features (27 floats for 3PT, 81 for IOBT). Numeric only; `--stride N` overrides the stride.
`--replay in.bin --fk-csv out.csv [--fps 30]` replays raw feature rows (n_features floats/frame, little-endian float32)
without SteamVR and writes the 8 skeleton-FK tracker poses per model run; `--replay /dev/stdin --fk-csv /dev/stdout`
is used by the live camera tracker to run FBS_IOBT as a streaming full-body FK helper.

Output pose semantics (from `libbodyapiservice.so`):

- `pose[0..2]` = root translation in decimetres relative to the head in x/z; `pose[1]` is relative to the skeleton
  default root y (92.3987 cm). The service adds `0.1 * head_x_cm` / `0.1 * head_z_cm` back to x/z, so world root is
  `(head_x + 10*root_tx, 92.3987 + 10*root_ty, head_z + 10*root_tz)` cm.
- `pose[3..8]` = first two rows `v1, v2` of root rotation delta `R = [v1; v2; v1 x v2]`; service Euler extraction
  gives `a=atan2(-R[1][2],R[2][2]), b=asin(R[0][2]), c=atan2(-R[0][1],R[0][0])`, i.e. `R = R_x(a) R_y(b) R_z(c)`.
  It is a local delta relative to rest root orientation `P` (columns x=up, y=forward, z=left); world root orientation is
  `P * R`. On hardware: standing root stays near upright, body yaw to the right gives negative world yaw, squat gives
  negative pitch (posterior pelvic tilt / looking up), bow gives positive pitch (forward).

### FBS_IOBT

```
fht_body3pt --model ~/.local/share/frame-hand-tracking/models/body3pt/body_iobt.ufb3 --synthetic
fht_body3pt --model ~/.local/share/frame-hand-tracking/models/body3pt/body_iobt.ufb3 --seconds 10
```

FBS_IOBT expects nine joint rows in `model_io` order: head, right shoulder/arm/forearm/wrist, left
shoulder/arm/forearm/wrist. SteamVR only tracks the headset and two controllers, so live IOBT mode fills the
shoulders/arms/forearms by interpolating between an estimated shoulder and the tracked wrist (identity rotations);
those intermediate joints are approximate and not real IOBT quality. `--synthetic` supplies all nine rows
procedurally. Output semantics, 60 Hz extrapolation, FK, and virtual trackers are the same as 3PT.

## Higher rates / 60 Hz output

The model takes ~14.3 ms per run on the current CPU build (median 14.1 ms, p95 17.5 ms, p99 20.9 ms; ~69 Hz max),
so 60 Hz model runs (`--stride 2` at a 120 Hz display, 27 samples over 0.45 s instead of 0.9 s) fit the 16.7 ms budget
on average but occasionally overrun; `--stride 1` (120 Hz) is impossible (14.5 ms > 8.3 ms) and degrades contacts.
Offline stride 2 quality is close to stride 4 (contacts 0.937 vs 0.923; foot 0.11 vs 0.35 cm). The default keeps the
30 Hz model stride and adds motion-vector 60 Hz steps with `--interp`: on skipped frames it extrapolates the 69 pose
values from the last two model outputs (`p(t) = p_last + alpha*(p_last-p_prev)`, alpha clamped to [-0.5, 1.0]) and
writes/prints them at ~60 Hz (every 2 frames at 120 Hz). `--trackers` implies `--interp`.

## Virtual generic trackers

`--trackers` computes skeleton FK (using the local skeleton file) and sends eight virtual GenericTracker poses over
UDP 127.0.0.1:27872 to the `fht_trackers` SteamVR driver: Waist (`b_root`), Chest (`b_spine3`), Left/Right Foot
(`b_l_foot`/`b_r_foot`), Left/Right Knee (`b_l_leg`/`b_r_leg`), Left/Right Elbow (`b_l_forearm`/`b_r_forearm`).
Tracker orientations are the joint's world rotation relative to rest, mapped to the canonical SteamVR tracker frame
(facing +Z at rest). Poses are built in SteamVR's Standing universe (using the head feature x/z as the head-joint
offset, floor y=0) and converted to RawAndUncalibrated using the HMD pose in both universes before UDP send, because
server drivers submit poses in raw universe.

Skeleton FK data is Meta's skeleton definition, so keep it local (do not commit):

```
python3 docs/meta_runtime/tools/body_3pt/export_skeleton.py \
  --gltf /path/to/extracted/fbs_model_definition.json \
  --io model.jit.model_io.json \
  --out ~/.local/share/frame-hand-tracking/models/body3pt/body_3pt.skel.json
```

Build/register the driver (Linux):

```
cmake --build <build> --target driver_fht_trackers
~/.steam/steam/steamapps/common/SteamVR/bin/linux64/vrpathreg adddriver <build>/fht_trackers
```

Restart SteamVR once to add the eight devices (the driver writes their roles into `steamvr.vrsettings` under
`trackers`), and restart again if SteamVR still shows type `fht_tracker` instead of `fht_tracker_waist` etc. Then run
with the headset and both controllers tracked:

```
fht_body3pt --model ~/.local/share/frame-hand-tracking/models/body3pt/body_3pt.ufb3 \
  --skel ~/.local/share/frame-hand-tracking/models/body3pt/body_3pt.skel.json --trackers --seconds 0
```

On NixOS, run the build binary through `steam-run` so it gets the SteamVR runtime libraries:

```
steam-run ~/.capy/work/umeframe-build/fht_body3pt --model ~/.local/share/frame-hand-tracking/models/body3pt/body_3pt.ufb3 --trackers --seconds 0
```

`--seconds 0` runs until Ctrl+C. `--synthetic --trackers` sends fake tracker poses for testing the driver without
controllers. Remove with `vrpathreg removedriver <build>/fht_trackers`. Controller roles must match the physical
hands; if SteamVR assigns left/right swapped, the model sees swapped wrists (old captures showed this).

Offline smoke test without SteamVR:

```
fht_body3pt --synthetic --model ~/.local/share/frame-hand-tracking/models/body3pt/body_3pt.ufb3
```

## Encoder / LSTM delegates (camera pipeline)

Meta's full camera body pipeline in `odm-bodytracking/runtime/` is separate from the pose models above:
`delegate_encoder_V81.ptl` is a quantized vision encoder taking four mono views (`[2,1,512,640]` and
`[2,1,480,640]`) and producing 3000 image features; `delegate_lstm_V81.ptl` is a quantized 3-frame LSTM tracker
taking 3 x 3012 features (3000 image features + 9 headset rotation + 3 gravity) and producing 14 body keypoints;
`trackingservice.bin` / `libtrackingengines.so` host that camera -> encoder -> LSTM pipeline.

PSVR2 exposes two 1016x1016 luma tracking cameras with a wider FOV than the encoder's 640-wide inputs. The
current tooling crops/reprojects/resamples the PSVR2 views into the encoder's four-view layout (reusing views
where needed) and runs the encoder + LSTM as a Python reference; they are not yet wired into `fht_body3pt` or
the C++ runtime. `fht_body3pt` still runs the 3PT/IOBT pose models directly from SteamVR poses.

### Local delegate artifacts

Keep the extracted delegate files private/local, alongside the `.ufb3` models:

```
python3 docs/meta_runtime/tools/ptl_inspect.py delegate_encoder_V81.ptl inspected/encoder
python3 docs/meta_runtime/tools/boltnn_extract_ctx.py inspected/encoder/boltnn/model___loweredModule__.bin inspected/encoder_ctx
python3 docs/meta_runtime/tools/ptl_inspect.py delegate_lstm_V81.ptl inspected/lstm
python3 docs/meta_runtime/tools/boltnn_extract_ctx.py inspected/lstm/boltnn/wrapped_module___loweredModule__.bin inspected/lstm_ctx

# copy into the local model directory (paths can be overridden with --encoder-ctx/--lstm-* or env vars)
cp inspected/encoder_ctx_d0.ctx ~/.local/share/frame-hand-tracking/models/body3pt/delegate_encoder_V81_d0.ctx
cp inspected/lstm_ctx_d0.ctx ~/.local/share/frame-hand-tracking/models/body3pt/delegate_lstm_V81_d0.ctx
mkdir -p ~/.local/share/frame-hand-tracking/models/body3pt/delegate_lstm_V81/boltnn
cp inspected/lstm/boltnn/wrapped_module___loweredModule__.bin \
  ~/.local/share/frame-hand-tracking/models/body3pt/delegate_lstm_V81/boltnn/wrapped_module___loweredModule__.bin
```

`ref_encoder.py` executes all 1333 encoder ops in op order against physical VTCM/segment memory (~0.6-0.85 s on
CPU). It uses an exact NumPy port of the validated `encquant.c` quantizer by default; pass `--quant-lib PATH` (or
set `FHT_ENCQUANT_LIB`) to use the C library, or `--quant-lib none` to force NumPy. `ref_dlstm.py` runs the
wrapper graph0 + LSTM + FC head on synthetic or supplied features.

### Reference camera runner

`body_camera_ref.py` combines view preprocessing, encoder, extra-feature construction, and the recurrent LSTM:

```
# virtual-scene render directory (reads psvr2_cam{0,1}_luma.npy + meta.json)
python3 docs/meta_runtime/tools/body_3pt/body_camera_ref.py \
  --render-dir path/to/render_self30_armsdown --strategy pinhole90a800 --steps 10

# raw PSVR2 luma arrays; --head-rot is 9 row-major values of Rphys (H_e model head frame -> model world)
python3 docs/meta_runtime/tools/body_3pt/body_camera_ref.py \
  --luma0 cam0_luma.npy --luma1 cam1_luma.npy \
  --head-rot 1 0 0 0 1 0 0 0 1 \
  --strategy pinhole90 --steps 10
```

For real-hardware A/B testing, `body_camera_ref.py`, `psvr2_capture_ref.py`, and
`psvr2_live_trackers.py` accept `--gate-order` (default `ofig`; any permutation
of `ifog`, e.g. firmware `ifog`) and `--swap-state` (swap hidden/cell feedback:
next hidden=`T10`, next cell=`T21`).

The model head frame `H_e` has +x left, +y up, +z forward. OpenXR head-local axes `H_x` are +x right, +y up,
+z back; `G = diag(-1,1,-1)` maps `H_x` coordinates to `H_e`. The model world axes match `H_x` at a neutral
headset (`Rphys @ G` is the rotation from `H_x` to model world and is identity at neutral, so `Rphys = G` at
neutral). For a SteamVR/OpenXR headset orientation `R_hw` (`H_x` -> tracking world), the reference capture
convention is `Rphys = G @ R_hw @ G` (it assumes the model world is the OpenVR standing world yawed by `G`).
The LSTM output is head-mounted world-aligned (model-world axes relative to the headset), not headset-local;
convert it to `H_e` head-local with `Rphys.T @ pred`.

View strategies: `stretch`, `letterbox`, `crop`, `cropzoom0.7`, and `pinholeFOV` (e.g. `pinhole90`) or
`pinholeFOVaY` (aimed pinhole; `Y` is the 1016-image pixel row used as optical center, e.g. `pinhole90a800`).
Pinhole strategies need a local PSVR2 calibration JSON (default
`~/.local/share/frame-hand-tracking/models/body3pt/psvr2_calibration.json`, override with `--calib` or
`FHT_PSVR2_CALIB`); the schema is documented in `psvr2_model.py`. Device calibration is not committed.

### Quest 3 four-camera layout reconstruction (fitted)

The stock Quest 3 body pipeline expects four mono tracking cameras: a side pair at 640x480 (`[2,1,480,640]`
small tensor) and a front pair at 640x512 (`[2,1,512,640]` big tensor). Decompiled engine mapping
`canonical_idx_to_stream_idx=[2,0,1,3]` plus EgoBody3M camera order gives stream order
`[front_left, front_right, side_left, side_right]` and canonical order `[side_left, front_left, front_right,
side_right]`. `remap_quest3.py` writes the encoder tensors in the exact order
small=`[side_left, side_right]`, big=`[front_left, front_right]`.

The four camera poses/intrinsics were fitted from numeric EgoBody3M sample metadata
(`projected_joint_positions_cam0..3`, `world_from_headset_xf_cm`, `joint_positions_world_cm`) with a
Fisheye62-like model (`theta=atan(rxy/Z)`, radial polynomial k0..k3 + tangential p,q, OpenCV camera frame,
headset frame `+x left, +y up, +z forward`). The fitted layout is local/private at
`~/.local/share/frame-hand-tracking/models/body3pt/quest3_cameras.json` (override `FHT_QUEST3_LAYOUT`); it is not
factory calibration and is not committed. Reprojection residuals over 480 points/camera are 0.067 px rms
(side_left), 0.172 (front_left), 0.295 (front_right), 0.045 (side_right); positive-depth points fit to ~0.01 px
and near/behind-camera points dominate the residual floor. Front-pair relative geometry cross-checks with the
HOT3D Quest 3 factory calibration (baseline ~6.34 cm vs ~6.37 cm, same camera-axis orientation). Camera corners
beyond the monotonic hemisphere / lens image circle render black (vignette-like); front_right turns over near
82 degrees. Side source 636x480 -> target 640x480 assumes a 2 px left crop padding (`cx+2`); front 1280x1024 ->
640x512 uses half-scale.

Quest 3 layout tools:

- `quest3_model.py`: layout loader, projection/unprojection (monotonic bisection; invalid corners), camera pose.
- `fit_quest3_cameras.py`: refit from EgoBody3M frame JSONs (`FHT_EGOBODY3M_FRAMES=...`); initializes from the
  current local layout JSON.
- `render_quest3_scene.py`: Blender six-face cubemaps for all four Quest 3 cameras + `meta.json` with `gt_head`.
  Faces default to `FHT_FACE_FOV=120` deg (enough for the ~55 deg off-axis fisheye rays) and record `face_fov_deg`;
  set `FHT_FACE_FOV=90` only for old 90 deg renders.
- `remap_quest3.py`: cubemaps -> `quest3_<name>_luma.npy/.png` and packed encoder inputs; scales face sampling by
  `tan(face_fov_deg/2)` (defaults to 90 deg for meta.json without `face_fov_deg`).
- `psvr2_to_quest3.py`: pure-rotation crop/reprojection of the two PSVR2 luma views into approximate Quest 3
  four-camera views (left/right from PSVR2 cam0/cam1, front from cam0/cam1), ignoring the few-cm baseline; writes
  the same encoder input files.

```
blender -b --python docs/meta_runtime/tools/body_3pt/render_quest3_scene.py -- render_q3_self30 1024 self 30 0 0 0 rest
python3 docs/meta_runtime/tools/body_3pt/remap_quest3.py render_q3_self30
python3 docs/meta_runtime/tools/body_3pt/body_camera_ref.py --quest3-dir render_q3_self30 --steps 10

python3 docs/meta_runtime/tools/body_3pt/psvr2_to_quest3.py render_self30 render_psvr2_q3_self30 render_q3_self30
python3 docs/meta_runtime/tools/body_3pt/body_camera_ref.py --quest3-dir render_psvr2_q3_self30 --steps 10
```

### Real PSVR2 hardware capture and runner

The capture tool `fht_psvr2_capture` (`tools/fht_psvr2_capture.cpp`, built when CMake finds the OpenVR API) records
the two PSVR2 tracking-camera luma streams together with OpenVR head and controller poses. Run it on the PC while
SteamVR is running with the PS VR2 App + PSVR2 Toolkit and the headset is worn (or the proximity sensor covered):

```
fht_psvr2_capture --seconds 10 --save-hz 10 --out ~/fht_psvr2_capture_001
```

It attaches to `/SHARE_VRT2_WIN` through `Psvr2Source` (same decoded 1016x1016 luma as the daemon), samples
`TrackingUniverseStanding` head/controller poses at ~1 kHz and interpolates them to each camera frame timestamp,
and writes `frame_%06d_cam0.gray` / `frame_%06d_cam1.gray` (uint8 luma, 1016x1016), `manifest.jsonl` (one JSON
line per frame with `head`, `left_controller`, `right_controller`, and `camera0_tracking_pose`: `valid`, `t`,
`q_wxyz`, and row-major `R` device-local -> OpenVR world), `capture_meta.json` (live calibration summary and clock
info), and `first_cam0.png` / `first_cam1.png`. Use `--save-hz 10` or `20` if you want the offline LSTM recurrence
closer to the engine's camera cadence; at 10 Hz a 10 s capture is about 200 MB of raw luma. These are real camera
images: keep captures local and do not commit or share them without permission.

Run the offline reference runner on the capture directory:

```
python3 docs/meta_runtime/tools/body_3pt/psvr2_capture_ref.py ~/fht_psvr2_capture_001 \
  --quant-lib /path/to/libencquant.so --out results.json --csv results.csv --overlays overlays/
```

Add `--gate-order ifog` and/or `--swap-state` to compare the firmware gate order
and swapped hidden/cell feedback against the default `ofig` normal-state
reference on the same capture.

`psvr2_capture_ref.py` crops cam0/cam1 into the Quest 3 side/front views with `psvr2_to_quest3.crop_view` (pure
rotation; ignores the few-cm PSVR2/Quest baseline). Out-of-lens target pixels are filled by edge replication
(nearest PSVR2 pixel) rather than black; this improves the virtual 8-move crop MAE from 0.0829 to 0.0747 and cuts
the arms-down right-wrist error from 0.65 to 0.43 m. It runs `delegate_encoder_V81` on every frame, and feeds a
chronological 3-frame window to `delegate_lstm_V81` from zero hidden/cell state. Head features use
`Rphys = G @ R_hw @ G` (`G = diag(-1,1,-1)`, mapping the model head frame `H_e` to model world), with row-major
`Rphys.reshape(-1)` and gravity `Rphys.T @ [0,1,0]`. Initial windows pad by repeating the earliest available
frame. Per-frame results contain head-mounted model-world-aligned keypoints (`keypoints`), `H_e` head-local
keypoints (`keypoints_head = Rphys.T @ keypoints`), OpenXR `H_x` head-local keypoints
(`keypoints_head_hx = G @ keypoints_head`), and OpenVR standing-world keypoints
`keypoints_world = t_head + G @ keypoints`, plus controller positions in head-local and world frames.
`--overlays DIR` writes 2x2 PNGs with predicted joints/wrists (red/cyan skeleton) and controller markers (green L /
orange R) projected onto the four Quest 3 crops; `--start-frame` and `--max-frames` limit processing.

Calibration/layout defaults are the local private files
(`~/.local/share/frame-hand-tracking/models/body3pt/psvr2_calibration.json` and `quest3_cameras.json`, override
with `--calib` / `--quest3-layout` or `FHT_PSVR2_CALIB` / `FHT_QUEST3_LAYOUT`). The capture's `capture_meta.json`
records the live Toolkit intrinsics/`r_raw` for checking; if the capture comes from a different headset, update
the local calibration JSON or pass a matching `--calib` before trusting overlays and keypoints. Without
`--quant-lib` the encoder falls back to the exact NumPy quantizer (slower).

Offline validation: synthetic capture fixtures built from `render_self30` (10 repeated frames, manifest head pose
chosen so `Rphys = G @ R_hw @ G` matches the render meta, controllers placed at the GT wrists) exercise manifest
parsing, crop preprocessing, chronological 3-frame window assembly, initial padding, extra features, and world
transforms; the mixed-frame fixture (alternating renders and head poses) is checked against the reference
implementation. Caveats: the LSTM recurrence rate is tied to the saved capture frame rate, the 3-frame buffer
initialization/state update is not device-verified, and the Quest 3 crop is an approximation of the four-camera
Quest layout. Real PSVR2 captures still show large camera-model wrist errors (roughly 0.3-0.8 m, most captures 0.4-0.8 m
vs controllers) even after the frame-convention fix, likely from PSVR2 crop/domain mismatch or model failure on
real inputs, so the reference is not yet accurate on hardware.

### Live camera -> virtual trackers (eyeball test path)

`fht_psvr2_live` (`tools/fht_psvr2_live.cpp`, built with the OpenVR targets) streams PSVR2 luma pairs and
OpenVR Standing/Raw head poses plus controller Standing poses (header v2) over local TCP (127.0.0.1:27873, ~10 Hz) to `psvr2_live_trackers.py`. The Python
script crops frames into the Quest 3 layout, runs the encoder in a worker pool, runs the 3-frame LSTM in order, and
sends eight virtual GenericTracker poses to the `fht_trackers` SteamVR driver over UDP 127.0.0.1:27872 (same
driver/protocol as `fht_body3pt --trackers`). No camera images are saved or uploaded by this path.

Prerequisites: SteamVR with PS VR2 App + PSVR2 Toolkit running and the headset worn; the `fht_trackers` driver
registered/restarted as in the virtual-tracker section above. Then in two terminals:

```
# terminal 1 (prefix with steam-run on NixOS if the OpenVR runtime libs are not on the loader path)
fht_psvr2_live --port 27873 --hz 10

# terminal 2
python3 docs/meta_runtime/tools/body_3pt/psvr2_live_trackers.py \
  --workers 8 --quant-lib /path/to/libencquant.so --smooth 0.5 \
  --body3pt-bin /path/to/build/fht_body3pt
```

Add `--gate-order ifog` and/or `--swap-state` to test the firmware gate order or
swapped hidden/cell feedback live; the startup line prints the selected options.

By default the script now runs the full-body FBS_IOBT model through `fht_body3pt` and sends all eight trackers
from its skeleton FK (Waist=`b_root`, Chest=`b_spine3`, feet/knees=`b_l_foot`/`b_r_foot`/`b_l_leg`/`b_r_leg`,
elbows=`b_l_forearm`/`b_r_forearm`), so the legs move with the estimated body instead of being static floor
estimates. Input to IOBT is 9 upper-body joints: head pose from the HMD, shoulder/arm/forearm positions from the
camera model's head-mounted model-world keypoints converted to OpenVR standing world with `t_head + G @ keypoints`,
and wrists from the tracked controllers when the bridge sends them (`fht_psvr2_live` header v2 includes left/right
controller Standing poses; header v1 still works camera-only). `--body3pt-bin` points at the built `fht_body3pt` binary (or set `FHT_BODY3PT_BIN`); `--no-iobt`
falls back to the old direct keypoint mapping (`b_spine0`/`b_spine3`/`b_l_forearm`/`b_r_forearm` plus static feet).
The IOBT stream is spawned as `fht_body3pt --replay /dev/stdin --fk-csv /dev/stdout --stride 1`; each camera feature
row is repeated `--iobt-repeat` (default 3) times to approximate a 30 Hz recurrence window, and `--smooth` applies
optional EMA position smoothing. The Python encoder is a CPU reference: crop remaps are built once before forking
workers, startup is a few seconds, and 8 workers give roughly 5-10 Hz updates depending on CPU load; GPU/C++ encoder
integration would be needed for full camera-rate tracking.

On the eight real PSVR2 captures, camera-model wrist errors remain large (roughly 0.3-0.8 m, most captures
0.4-0.8 m vs the tracked controllers) across feature/output conventions; the model often places the arms too high
and the right arm/wrist wrongly. Running FBS_3PT on the tracked controllers over the same captures produces a coherent full body with
moving feet/knees (0.1-0.6 m ranges), so the remaining gap is the camera model/crop on real PSVR2 inputs rather
than the SteamVR/UDP pipeline. Live bridge/live tracker TCP/UDP protocol was validated with a fake bridge (header
v1 and v2, IOBT path) and synthetic/real-capture frames; the full live loop on hardware is still untested.

### Validated model conventions

The reference was validated against rendered virtual scenes with a stock FBS human model:

- Encoder input order is `[2,1,480,640]` (small) and `[2,1,512,640]` (big), two views each. The BoltNN graph
  InputSlice order is 480 then 512 despite compile specs listing `[512,480]`; `body_camera_ref.py` follows the
  graph order.
- Model world axes relative to the Blender scene are `X_model = +X_blender` (human right), `Y_model = +Z_blender`
  (up), `Z_model = -Y_blender` (back), i.e. the OpenXR `H_x` axes at a neutral headset. The model head frame `H_e`
  has +x left, +y up, +z forward; OpenXR head-local `H_x` has +x right, +y up, +z back, with `H_e = G H_x`,
  `G = diag(-1,1,-1)`. With `Cfront = [[1,0,0],[0,0,-1],[0,1,0]]` and render `R_bh` (`H_x` -> Blender world),
  `Rphys = Cfront.T @ R_bh @ G` maps `H_e` -> model world (`Rphys = G` at neutral `R_bh = Cfront`).
- `headset_to_world_rot` is the 9-float **row-major** flatten of `Rphys` (`Rphys.reshape(-1)`), not
  `Rphys.T.reshape(-1)`.
- `gravity_vector_headset_space` is the **up** vector in model head coordinates, `Rphys.T @ [0,1,0]`, not gravity down.
- The 14 LSTM outputs are **head-mounted world-aligned** keypoints in metres (model-world axes relative to the
  headset), ordered `b_head, b_l_shoulder, b_l_arm, b_l_forearm, b_l_wrist, b_r_shoulder, b_r_arm, b_r_forearm,
  b_r_wrist, b_neck0, b_spine0, b_spine1, b_spine2, b_spine3`; they are not headset-local. Render ground truth in
  `meta.json` is `gt_head = R_bh.T @ (P_blender - headset_pos)` in `H_x` head-local axes; model-world GT is
  `Cfront.T @ R_bh @ gt_head = Rphys @ G @ gt_head`.
- Firmware `nnOpLstmExecuteCore` uses gate slices `[i, f, o, g]` (slice 0 input, slice 1 forget, slice 2
  output, slice 3 cell candidate); the flatbuffers float/native LSTM implementations use the same order. The
  current Python reference deliberately keeps `[o, f, i, g]` because empirical evaluations on reference features
  currently prefer it (EgoBody3M 40-frame: 4.44 cm coord / 8.71 cm joint MAE with swapped state `[i,f,o,g]` vs
  5.00 cm / 9.98 cm with normal-state `[o,f,i,g]`); this is an unresolved reference-feature/state anomaly, not
  firmware-proven. See `~/.capy/work/body/quest3_body_pipeline_firmware_audit.md`.
- A static scene is repeated as identical frames for recurrent updates from zero hidden/cell state; outputs
  converge after ~5-10 steps. The engine's internal ring buffer/state update is not fully decoded, so this is a
  reference model of the recurrence, not a device-verified state machine.

### Virtual-scene harness

The virtual-scene harness renders six cubemap faces per PSVR2 camera in Blender (`render_virtual_scene.py`, default
`FHT_FACE_FOV=120` with `face_fov_deg` recorded in meta.json), remaps them into 1016x1016 PSVR2 luma
(`remap_psvr2.py`, optional `lut`, sampling scaled by `tan(face_fov_deg/2)`, default 90 for old renders), and runs encoder strategy sweeps
(`run_encoder_compare.py`) or the combined pipeline (`body_camera_ref.py`). The stock FBS human GLB is private
(extracted from `libbodyapiservice.so`); pass it with `FHT_HUMAN_GLB`. Rendered scenes with known human poses
provide ground-truth OpenXR `H_x` head-local keypoints (`meta.json` now records `gt_head`).

Rendered-scene results (coordinate MAE in metres, 10 recurrent steps unless noted; synthetic 2-view inputs):

- Self-view, head pitch 30 deg: `pinhole90_L480_R512` 0.080, `pinhole90_left` 0.082, `pinhole70` 0.083,
  `pinhole90` 0.087, `stretch` 0.091, `letterbox` 0.096, `cropzoom0.7` 0.097, `pinhole90a800` 0.102.
  Differences are small; zeroing one 480 view changed the result little (`zero_480_b0` 0.086), and wrist errors
  dominate the total. Note: for this self-view the optical-axis `pinhole90` view is mostly empty (one hand and
  tiny body bits at the edge), so the torso is only clearly visible in the aimed `pinhole90a800` view.
- Yaw 25 deg / roll 10 deg scene: `pinhole90` step 1 MAE 0.096, step 10 0.086.
- Arms-down pose scene: `pinhole90a800` step 1 MAE 0.0855, step 10 0.0925; with the luma LUT applied step 1
  MAE 0.0848. The model moves predicted wrists downward for arms-down but underestimates the motion magnitude
  (synthetic duplicated-view inputs and domain gap are likely causes, not confirmed).
- Applying `psvr2_luma_lut` changes features and outputs modestly; it is not yet a clear accuracy lever.
- Quest 3 layout vs PSVR2 crops (coordinate MAE in metres after 10 recurrent steps; synthetic virtual scenes):

  | Scene | Quest 3 4-cam render | PSVR2 -> Quest 3 crops | PSVR2 `pinhole90` |
  |---|---|---|---|
  | Self-view, pitch 30, rest | 0.0515 | 0.0520 | 0.0859 |
  | Arms-down | 0.0704 | 0.0753 | 0.0910 |
  | Human yaw 30 (`hy30`) | 0.0867 | 0.0968 | 0.1292 |
  | Yaw 25 / roll 10 | 0.0799 | 0.0778 | 0.0861 |

  The PSVR2 crops reproject the wide PSVR2 views into the Quest 3 side/front camera orientations and FOVs;
  they cover ~62% of the target valid pixels for the side views and ~88-90% for the front views (black margins),
  and ignore the few-cm PSVR2/Quest camera translation. They still track the full four-camera Quest 3 render
  closely and beat the old duplicated-view pinhole strategies on all four synthetic scenes. This is a synthetic
  virtual-scene result, not real-capture validation.

Limitations: no ground-truth QNN/device comparison for the full encoder or LSTM; padding bytes are zeroed in
this reference while the real runtime's zero-initialization is inferred; graph0 slicing/weights/linear-clip were
validated against parsed ops and HTP disassembly, and `Quantize@FB.Ff` uses round-to-nearest-even, but the
engine's hidden/cell initialization and 3-frame ring-buffer assembly are not directly verified. The encoder
and LSTM are not yet integrated into C++ `fht_body3pt`.

## Files

- `decode_ctx.py`, `sem.py`: QNN context decoder (subgraph records, tensors, ifaces, blocks, ops).
- `boltnn_fb.py`: BoltNN wrapper flatbuffer reader.
- `model_d0_ref.py`: Python reference runner for the quantized SG0/SG1 graphs (3PT and IOBT).
- `model_3pt_ref.py`: Python reference for input recentering/normalization + SG0 + LSTM + SG1 + Conv wrapper.
- `export_body3pt.py`: writes the runtime `.ufb3` file for 3PT and IOBT.
- `export_skeleton.py`: writes the compact local skeleton/FK JSON (`body_3pt.skel.json`) used by `fht_body3pt --trackers`.
- `dec_encoder.py`, `ref_encoder.py`: encoder context decoder and reference runner (physical memory, all 1333 ops).
- `encquant.c`: validated C quantizer for encoder conv outputs; `ref_encoder.py` also has a bit-exact NumPy fallback.
- `ref_dlstm.py`: LSTM delegate wrapper reference runner (graph0 + LSTM + FC head).
- `body_camera_ref.py`: combined PSVR2 luma -> view strategy -> encoder -> LSTM reference pipeline.
- `psvr2_model.py`, `psvr2_strategies.py`: local PSVR2 calibration loader, reprojection/view strategies, and luma LUT.
- `render_virtual_scene.py`, `remap_psvr2.py`, `run_encoder_compare.py`: Blender virtual-scene renderer, PSVR2 cubemap-to-luma remapper, and encoder strategy sweep harness.
- `quest3_model.py`, `fit_quest3_cameras.py`, `render_quest3_scene.py`, `remap_quest3.py`, `psvr2_to_quest3.py`: fitted Quest 3 four-camera layout, Blender renderer, cubemap remapper, and PSVR2-crop approximation tools.
- `psvr2_capture_ref.py`: offline runner for `fht_psvr2_capture` directories (crop -> encoder -> recurrent LSTM, keypoints/overlays).
- `psvr2_live_trackers.py`: live camera -> virtual tracker reference driver for `fht_psvr2_live` (worker-pool encoder + LSTM + UDP 27872 trackers).
