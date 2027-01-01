# PC SteamVR driver (`fht`)

The Frame's Steam Link client has no hand tracking path (probe 2: no hand strings in
`/opt/steamvr/tools/vrlink`), so hands reach PC SteamVR through our own driver:

```
Frame: fht-trackerd ──UDP 27870 (wire::Packet, compact: v5, 1400 bytes)──► PC: driver_fht.dll ──► SteamVR
```

The driver adds two controllers, `FHT-HAND-L` and `FHT-HAND-R` (controller type `fht_hand`):

| Input | Source |
|---|---|
| `/input/skeleton/left|right` | 26 OpenXR joints → 31 SteamVR bones, `VRSkeletalTracking_Full`. SteamVR maps this to `XR_EXT_hand_tracking` |
| `/input/index_pinch` … `/input/pinky_pinch` (value, click) | Thumb-to-fingertip pinches |
| `/input/middle_pinch_scroll` (y, touch) | Middle pinch, then move the laser up or down; only while the dashboard is open |
| `/input/grip` (value, click) | Fist (middle, ring, little curl) |
| `/input/system/click` | Dashboard gesture (palm to the eyes + pinch) |
| `/pose/raw` | The device pose: where an Index controller held in the hand would be (`device_pose`, `index_pose_offset` / `index_pose_turn`) |
| `/pose/tip` | The laser: Meta's pointer ray (`game_laser`), or the device pose |
| `/pose/grip`, `/pose/openxr_grip`, `/pose/openxr_aim` | OpenXR's grip (`/pose/grip` is what SteamVR's generated OpenXR bindings use) (from the palm joint, fitted in Beat Saber and checked in Cubism: 40 mm to the palm side, 7 mm to the thumb side, 50 mm towards the fingers, turned 55 degrees so the handle runs across the palm; `grip_offset` / `grip_turn` nudge it live) and aim (as `/pose/tip`). For games that see a controller whose model isn't simulated (Frame controllers): SteamVR otherwise takes the grip from the controller model, and ours has none |

Dashboard bindings: index pinch = click (and switches the laser to that hand), pinky pinch = right click, middle pinch + move = scroll, system =
`ToggleDashboard`. The render model defaults to an invisible one (`render_model` in `driver.txt`, swapped live).

The device pose is sent as Steam Link sends Quest 3's hands: the wrist bone as the pose SteamVR moves
(`vecPosition` / `qRotation`, with the velocities below) and the fixed wrist-to-controller offset in
`driverFromHead`, which SteamVR applies on top. A turning hand then swings the controller point around the wrist,
and SteamVR adds the lever arm to the velocity games read. With `device_pose = aim` the laser's pose is the device
pose, with no offset. The skeleton and the pose components are expressed relative to the device pose. The input
layout mirrors Steam Link's own `svl_hand_interaction_augmented` profile
(index/middle/ring/pinky pinch, grip, system, skeleton), so binding ideas carry over. Our files are our own.

The tracker normally sends room-space poses using the Frame's head pose at camera capture.
For head-relative samples the driver uses its head history to place the hand in the room.
Install matching tracker and driver builds together. Only compact v5 packets are supported.

The driver also sends the HMD pose back to fht-trackerd (UDP 27871, `wire::HeadPose`, every RunFrame) at the
address the hand packets come from, so the tracker can follow hands in room space. Over Steam Link the Frame's own
SteamVR keeps running and sends them too; the tracker prefers the Frame's (same clock) and maps the PC's clock if
it has to use those.

## Input profiles and game bindings (what we learned)

- **Both machines (default):** `fht_hand_profile_pc.json` (`input_profile = remapped`) adds `fht_hand_remapping.json`,
  which tells SteamVR how to turn a game's Index (`knuckles`), Touch, generic OpenXR or Frame controller binding into
  one for our hands, skeleton included, and a default binding for The Lab (`steam.app.450390`). Result: full fingers
  with splay in The Lab. The Frame used the plain profile until 2026-12-01 (an early remapping broke its dashboard
  pinch); then standalone VRChat got no hands, since SteamVR only made it a Frame controller binding and nothing
  translated that to ours. Dashboard pinch works with the remapping now (Minty, 12-01), and the Frame controller layout
  was added.
- **VRChat (`steam.app.438100`) gets its own binding: hand position and the two skeletons only.** VRChat's guide for
  hand-tracking drivers (creators.vrchat.com, "SteamVR Skeletal Hand Tracking Driver Guide") says it works out
  pinches and gestures from a fully tracked skeleton itself, doesn't support controller emulation, and warns that
  extra buttons tied to hand tracking cause double clicks. Before this (2026-12-03) VRChat went through the Index
  remap, so our pinch buttons doubled up with its own.
- **The remap no longer pretends the headset is an Index** (`simulate_HMD` off for the Index and Touch layouts,
  2026-12-03). It broke the Frame's identity through Steam Link (12-02) and misreports the hardware to games;
  controller and render-model emulation stay on for old games.
- **Steam Link's client on the Frame** (`vrlink.client`) is itself a SteamVR app with Index (`knuckles`) bindings. With
  the remapping it got our hands translated from Index, and the Index layout's `simulate_controller_type` +
  `simulate_HMD` made it report an Index headset and Knuckles to the PC (2026-12-02): the PC no longer knew it was a
  Frame (no dashboard merging or desktop view). Both profiles now give `vrlink.client` its own binding
  (`legacy_bindings_fht_hand.json`), so nothing is remapped for it: it sees `fht_hand`, the PC refuses just that, and
  the headset stays a Frame. Our hands reach the PC over our own link either way.
- **Steam Link logs a line for our hands every frame** (`Unsupported Prop_ControllerType_String
  "fht_hand"` in the Frame's `vrlink.txt`), ~1150 lines a second while a PC game streams, so `vrlink.txt` rolled
  over within a minute; Babble Frame Runtime finds the PC from that file's `UDPServerAddresses`
  line and lost it (2026-12-02). The driver now sends an input only when it changes (Valve: "update a component every
  time its value changes"; re-sending is allowed; analog ones by 2% or more, or
  reaching 0 or 1); the finger data still goes every frame. It also no longer sends its own role-changed event,
  which SteamVR refused anyway ("VendorSpecificEvent 108 outside of reserved range").
  That didn't stop it: Steam Link reads whatever holds each hand role on the Frame every frame while a PC game wants
  input (quiet in the streamed dashboard and while controllers hold the roles), so the workaround was `bfr_compat` (hands
  stepped out of their roles while streaming with the dashboard closed). Removed 2026-12-07: fixed upstream (Steam
  Link's log and Babble Frame Runtime's update).
- **Plain** (`input_profile = plain`): `fht_hand_profile.json`, our dashboard bindings and The Lab's only.
- **SteamVR Home** uses its own generic binding (`tools/steamvr_environments/game/steamtours/cfg/bindings_generic.json`)
  for unknown controllers. It binds the skeleton (`/actions/global/in/handskeletonleft|right`), but Home draws its
  own large cartoon hands for our device; they open and close with our data. Not fixable from the driver.
- **Valve's Steam Link profile** (`{vrlink}/input/svl_hand_interaction_augmented_input_profile.json`) has the same
  layout as ours plus a remapping file and a The Lab binding; it's where the ideas above come from. Pointing our
  device at it didn't take (SteamVR kept `fht_hand`), so that option was removed. Our files are our own.
- A game binding that SteamVR "automatically remapped" shows as Custom and can't be switched back to Default when
  there is no default for our type. The desktop binding editor may open as a black window; the in-VR one works.
- Standalone games on the Frame (VRChat's Frame build, 2026-12-01) bind only the Frame controller, and VRChat asks
  for no OpenXR hand joints (no XR_EXT_hand_tracking, no skeleton), so they get buttons only. The frame_controller
  layout: index pinch = trigger, grip = grip, ring pinch = A (left: the bottom face button), middle pinch = B (left:
  the outer face button), pinky pinch = menu (left: view), swipes = thumbstick.
- `input_profile` in `driver.txt`: `plain` or `remapped` (same meaning on both machines; default remapped on
  both). Read when SteamVR starts.
- **The SteamVR dashboard while streaming is drawn by the Frame**, so hand input on it comes from the Frame's
  driver, not the PC's.

## Controller-held finger emulation (`FHT-PAD-L/R`)

`driver_fht` also adds two virtual Knuckles-type controllers, `FHT-PAD-L` and `FHT-PAD-R` (`Prop_ControllerType_String
= "knuckles"`, input profile `{indexcontroller}/input/index_controller_profile.json`, serial prefix `FHT-PAD`, role
hint left/right). They stay disconnected and low priority until the tracker sends a `wire::PadInputPacket` (UDP 27870,
same port as hand packets; magic `FHPD`, 76 bytes) with `valid = 1` for that side; while it is fresh (within
`pad_stale_ms`, default 300 ms) and the real controller has a valid raw pose, the pad device claims the hand role at
`pad_priority` (default 2000) and reports the real controller's raw pose. It forwards the real controller's inputs to
standard Knuckles paths: `/input/trigger/value|click|touch`, `/input/grip/value|click|touch`,
`/input/thumbstick/x|y|click|touch`, `/input/trackpad/x|y|click|touch`, `/input/a/click|touch`, `/input/b/click|touch`,
`/input/system/click|touch`, plus `/input/skeleton/left|right` (`VRSkeletalTracking_Full`, `/pose/raw`).

The pad's skeleton is updated from hand packets whose side has `wire::kFingerEmulation` (bit 7 of `Hand.flags`), using
the same `SkeletonFix` and SteamVR bone conversion as the hand device, with the real controller pose as the device
pose. Without that flag (fallback `off`, or emulation off) no skeleton update is sent; SteamVR keeps the last skeleton
while the pad continues forwarding controller inputs. When PadInput stops being valid/fresh the pad disconnects
(`deviceIsConnected = false`, priority `-pad_priority`), letting the real controller take the role back. The real
controller is excluded from `controllers_in_hands` (like `FHT-HAND` and `FHT-BODY`) so the pad is never mistaken for a
held controller. Input axis mapping reads each controller's `Prop_Axis0Type_Int32..4` (trigger/joystick/trackpad) and
maps the button bits `A`, `ApplicationMenu`, `Grip`, `System` and axis clicks; PSVR2 Sense/Frame/generic controller
legacy axis layouts should be verified on hardware. The pad render model is `{fht}fht_hand_invisible` so games draw
their own hand from the skeleton. Settings: `pad_priority` (default 2000), `pad_stale_ms` (default 300).

## Filtering, prediction and upsampling

The tracker filters measured wrist motion, joint angles and pointer poses at camera rate.
It selects the VR filter below 40 Hz and FMM at higher rates after two seconds of stable cadence.
On power-saving skips, the drivers keep the last measured segment.
Gesture recognition uses the measured hand. A recovery pose can maintain continuity without
starting a click or becoming a fresh measurement for prediction.

Both drivers reconstruct the hand and pointer for each SteamVR frame. They estimate the
tracking service's current time from packet send and arrival timestamps, then add one display
interval and the headset's vsync-to-photons time. The clock estimate includes the fastest
one-way delivery time, so the PC can underestimate sample age by that amount. Neither driver
delays playback to buffer network jitter.

Both drivers use tracker velocities to reconstruct the display pose. They submit it with the display lead, so
SteamVR only extrapolates the few milliseconds between that and the application's own prediction. The velocity
sent with it is the shown wrist's own motion, smoothed with a 50 ms time constant (0.8 / 0.2 per frame at 90 Hz,
as Steam Link does with Quest 3's wrist velocity) and capped at 10 m/s and 30 rad/s, above real hand motion: a raw
velocity flips at once when a hand reverses, and SteamVR carried the hand past the turn. The angular velocity is
in the wrist's own axes, which is how SteamVR reads it (Steam Link sends Quest 3's hands in world axes, which
SteamVR turns about the wrong axis). It starts over when the hand is lost and when the device pose switches
between the hand and the laser.
Without a current room-space measurement the driver can still show the received pose.

Each machine reads `prediction_strength_pct` from its own `driver.txt` (0–100, default 50).
The Frame's **Prediction strength** slider changes only the Frame setting. At 0% the driver
still resamples filtered poses at display rate.

## Diagnostics in `vrserver.txt`

During tracking, the motion summary reports display frequency, mean sample age, mean time from capture to display target and hand timing resets once a minute.

- `hand data age when used …; head turned …` every 10 s.
- The skeleton log reports SteamVR submission errors, wrist position and wrist-to-index-tip distance.
- `head poses sent to fht-trackerd at <ip>:27871: N valid, N invalid`.
- `FHT-HAND-R: input profile …`.

## Build (Windows)

Visual Studio 2022 with "Desktop development with C++":

```
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

`build\fht\` is then a complete driver folder (`driver.vrdrivermanifest`, `bin\win64\driver_fht.dll`,
`resources\`). CMake downloads `openvr_driver.h` (OpenVR v2.5.1) unless `OPENVR_INCLUDE_DIR` is set.

The release installer (`install.bat`) does all of this for you: it ships a prebuilt driver, copies it to
`%LOCALAPPDATA%\FrameHandTracking\driver\fht` (Linux PC: `~/.local/share/frame-hand-tracking/driver/fht`), registers
it (unregistering other copies called `fht`, e.g. a dev build), and creates `driver.txt` from the example if there's none. A kept `driver.txt` gets any settings added since it was
made, at their defaults with their comments, next to where the example has them (`installer/conf_merge.py`; the Frame
installer does the same for `handtracking.conf`); values already in it are never changed. A driver SteamVR has loaded is moved aside and replaced, so
SteamVR can stay open; restart it to load the new one. `install.bat --pc-only` does just this part.

## Register and test without a Frame

```
"C:\Program Files (x86)\Steam\steamapps\common\SteamVR\bin\win64\vrpathreg.exe" adddriver "C:\path\to\build\fht"
build\Release\fht_fakehand.exe                      (both index fingers pinch every 2 s)
build\Release\fht_fakehand.exe --mode dashboard     (left palm to your face + pinch: dashboard should toggle)
```

Start SteamVR, then run `fht_fakehand` on the same PC. Two hands should float in front of the headset and
follow it. Remove later with `vrpathreg removedriver "C:\path\to\build\fht"`.

Logs: SteamVR's `vrserver.txt`, lines starting `[fht]`.

## Skeleton conventions

SteamVR doesn't document its bone axes. `default_skeleton_fix` (`src/output/steamvr_skeleton.cpp`) holds them as
a constant change of frame per hand (one quaternion for the wrist, one for finger and aux bones), derived from ALVR's
OpenXR -> SteamVR conversion (MIT, `alvr/server_openvr/src/tracking.rs`). ALVR's wrist, finger and aux corrections
reduce to the same two quaternions per hand, which is a good sign they're right.

| Hand | Wrist fix (w x y z) | Finger / aux fix (w x y z) |
|---|---|---|
| Left | 0 0.7071 0.7071 0 | 0 0.7071 0 -0.7071 |
| Right | 0 0.7071 -0.7071 0 | 0.7071 0 -0.7071 0 |

The thumb's frames come from the plane it bends in (`thumb_frames_from_bend`). The earlier live overrides
(`skeleton_fix_*`, `thumb_roll/yaw/pitch_deg`, `thumb_from_bend`) were removed once the conventions were verified
against Valve's reference skeleton.

## Hands and controllers

The hands and the Frame controllers both claim the left/right hand roles, and SteamVR sends `/user/hand/*` input
(dashboard laser, clicks, system button) to one device per hand. A tracked hand takes its role (priority 1000).
While a controller is in that hand, the hand device reports itself disconnected (priority −1000) so the controller
gets the role; it reconnects when the controller is put down. A hand that is only lost keeps its role and stays
connected: each role change makes SteamVR reload every app's input bindings, and after ~185 reloads it refuses the
compositor's ("Too many binding loads" in vrserver.txt), so the dashboard and lasers stop until SteamVR restarts.
Releasing the role on every dropout (the old `hand_role_release_ms` / `disconnect_when_lost`) hit that in 18 minutes.
An opt-out role hint was tried first and stuck (no clicks at all), so it was removed.

Per hand: while a controller is in a hand, that side belongs to the controller and the other hand stays tracked.
The rules and the Steam Link handling live in `src/output/controller_handover.h` (with tests):
- **The Frame decides.** Its driver checks each controller against the tracked palm and relays the result through
  the tracker in the hand packets (`kControllerHeld`). The PC follows that report only: its controllers are Steam
  Link's copies, which freeze when put down (`pc_detect_controllers = 1` checks PC-connected controllers too).
- **Steam Link makes one PC device per hand role**, from whatever holds the role when it first looks (at stream
  start, or when a role first gets a holder), and never replaces it. It refuses our hands ("Unsupported controller
  type fht_hand"), so a controller reaches the PC only if it's on and in hand when the stream starts. Stepping our
  hands aside to work around this cost seconds of hand input, so it's accepted as a Steam Link limit. Steam Link also
  doesn't look again later: with our hands switched off mid-stream (`enabled = 0`), a controller turned on after the
  stream started still never reached the PC (Minty, 2026-11-24). Only Valve can change this.

## Hand model and debug skeleton view (2026-11-25, on by default 2026-11-26)

On the Frame, open **SteamVR Settings → UmeFrame → Hand model** to choose the **Hand model**, set **Model tint**,
or enable **Debug skeleton**. **Visibility** offers **Dashboard & No App** (`auto`), **Dashboard Only**
(`dashboard`), and **Always** (`always`).

The Frame's driver sends, per hand and update, its tracked joints (at display time), each SteamVR
bone's position (device pose x the chained skeleton) and the device pose, to `127.0.0.1:27873`
(`include/fht/debug_view.h`), while `hand_model` isn't `off` or `debug_skeleton = 1`. It also starts `fht_handview`
(`tools/fht_handview.cpp`, installed on the Frame) then, with SteamVR, and again if it stops (up to 5 quick failures,
then on the next driver.txt change); its output goes to `bin/fht_handview.log`. fht_handview reads driver.txt
(`hand_model`, `hand_color`, `hand_edge_color`, `hand_model_when`, `debug_skeleton`) and follows changes live; command-line
options override it (to run your own, set `hand_model = off` and `debug_skeleton = 0` first, or the overlays are
taken). `hand_model_when = auto` (default) shows the hands while the dashboard is open or no game is running (no scene
app), since games draw their own. Hands fade in and out over `hand_model_fade_ms` (150 ms; 0 = off, using SteamVR's
overlay opacity), and a hand the driver holds (`lost_hand_hold_ms`) dims to `hand_model_hold_opacity` (0.35; 1 = off) over
the hold, then fades out; games' own hands can't be faded. It draws on the GPU (Vulkan, 4x MSAA), one overlay per hand at the hand, turned to face you, with a picture
drawn for each eye (SteamVR allows 128 overlays in all, too few for a marker each):
- `--show hand` (default): a hand model that bends with the fingers. `--look ghost` (default): Ultraleap's
  GenericHand (Apache-2.0, `third_party/ultraleap/`) as a glassy shell, faint inside and brighter towards its outline,
  pale blue; `--look solid`: the same hand, matte, in the Frame controllers' dark gray; `--look capsules`:
  rounded segments on each bone and a filled palm; `--look glove` / `glove_slim`: Valve's VR glove from SteamVR's
  samples, textured; `--look <name>`: your own rigged hand, `~/.config/frame-hand-tracking/hands/<name>.glb` (below).
  `--color RRGGBB` changes the color (a tint for textured hands), `--edge-color RRGGBB` the
  ghost's outline (default: white, mixed with the hand's color). The mesh fades out down the
  wrist (no forearm).
- `--show skeleton`: the debug skeleton as small spheres and rods: green = tracked joints, pink = the SteamVR
  skeleton, cyan = the device pose and its pointing direction, and a tick from the middle of the wrist and each palm
  bone along its +y axis (yellow = SteamVR's bone, white = the tracked one): which way the bone is turned, which glove
  meshes follow and dots can't show.
- `--show both`: the hand with the skeleton drawn on top.
`--when auto|dashboard|always` as `hand_model_when`. `--border` outlines the overlay, `--width` sets its largest size
(0.30 m).

Your own hands (`tools/hand_models/hand_model.h`; the user guide with every bone name is [HAND_MODELS.md](HAND_MODELS.md)): any glTF binary with a skinned mesh whose joints carry Valve's hand
skeleton names (`wrist_r`, `finger_index_0_r`, ...: The Lab, SteamVR's samples) or Ultraleap's (`Wrist`, `index_a`,
...). Other joints' weights go to the wrist; centimeters and millimeters are noticed; which hand it is comes from
where its thumb sits; each primitive is a part with its material's color, embedded color texture (JPEG/PNG) and
glow. A file that won't load is logged once and the ghost hand drawn instead. These files are yours and never go in
the repo (`*.glb` is git-ignored). The Lab's robot hands: `tools/extract_lab_hands.py "<The Lab folder>"` on the PC
(needs `pip install UnityPy numpy pillow`; the release installer offers this itself when The Lab is installed, and
copies the result to the Frame) writes `lab_hands.glb` from your own copy: 81k vertices, 126k triangles (99k
of them the inner mechanics; `--no-interior` leaves those out), 2 textures, the blue knuckle and fingertip lights.

Hands rigged to Valve's hand skeleton (Valve's glove, The Lab's) follow, by default (`hand_model_fit = auto`), the
SteamVR skeleton the driver gives games, the way games draw them: each bone's matrix = its pose x its frame as
modeled, inverted, so the mesh keeps its own proportions and moves exactly as in The Lab (the driver sends each
bone's orientation too, debug packet version 3). The other hand is the mesh mirrored and, as on Valve's own left
glove, each finger and thumb bone half-turned about its length. The skeleton follows the Frame's driver.txt skeleton
settings, so copy the PC's there for the same fit as in games. Other hands, and `hand_model_fit = joints`:

How the mesh follows the hand (`tools/hand_skin.h`; the GPU moves the vertices, `tools/shaders/mesh.vert`): the mesh comes with its rig's
joints in the pose it was modeled in. Each bone gets a frame built the same way from those joints and from the
tracked ones: from the joint towards the next, with "up" starting as the palm's normal and carried down each finger
by the smallest turn between bones; once a finger is bent enough to show which way it hinges (its middle and end
joints), each bone's sideways axis follows that hinge (not the thumb: its hinge lies ~90 degrees from the palm's, and
turning onto it rolled the thumb a quarter turn against its base, creasing the web). (Dropping each bone's
direction out of the last "up" instead spun the bones 90-160 degrees in a fist: twisted fingers, Minty 2026-11-26.)
Each vertex moves with its bones (live frame x stretch x modeled frame inverted, mixed by the mesh's skin weights;
the CPU works out the 26 bone matrices each picture, the GPU moves the vertices, so a big mesh costs no CPU);
finger bones stretch to the tracked lengths, thickness follows the hand's size. Palm bones are special, because rigs
place a metacarpal's start differently (ours are made up, next to the wrist's center; UmeTrack's thumb metacarpal is
~40% longer than the mesh's): stretching to them put a ledge at the wrist and deepened the thumb's web. So the
fingers' palm bones hang unstretched from their knuckle, pointing away from the wrist, and the thumb's pivots where
the mesh has it (carried with the palm) and stretches to the tracked thumb knuckle (at most 1.5x). Hanging the thumb's
from its knuckle too swung the thumb's base off the palm and creased the web at the index knuckle (Minty, 2026-11-26).
Only joint positions are needed. The other hand is the mesh mirrored. The overlay is sized from how far each model
reaches past its bones and below the wrist. `tools/convert_hand_model.py` makes the model headers in `tools/hand_models/` from a
rigged glTF (`assimp export model.fbx model.gltf -fgltf2` first): weights moved onto the OpenXR joints (Ultraleap's
and Valve's bone names), identical vertices merged, optionally a wrist fade (the forearm cut off past it) and the
color texture (512x512 JPEG, decoded at start with stb_image, mipmaps made on the CPU). GenericHand: from the package
(`npm pack com.ultraleap.tracking@7.3.0 --registry https://package.openupm.com`). Valve's glove (`hand_model =
glove` / `glove_slim`): from the SteamVR Unity Plugin (BSD-3-Clause, `third_party/valve_glove/`). Before fitting, the four
finger knuckles are moved `hand_model_palm_mm` (default 8) up their fingers: the tracked knuckle is the joint's center,
deep in the hand, and GenericHand's webbing sat lower on the fingers than a real hand's (Minty, 2026-11-28). The palm and
webbing sit higher, the first finger bones are that much shorter, and the fingertips stay where they were.

The ghost look draws the mesh twice: depth only, then color where it's frontmost, so only the near surface shows
(premultiplied alpha; the overlays are flagged premultiplied).

Power: drawing the capsule hand cost ~1.5 W (14.5 W vs 13 W for tracking alone, Minty 2026-11-26). Now each overlay
is only as big as its hand needs from both eyes (four picture sizes, half of `--width` up to all of it, same pixels
per meter), the capsules have fewer triangles, and a hand is drawn again only when a joint moved 0.7 mm or an eye
3 mm (SteamVR keeps showing the last picture). The log line every 10 s (`bin/fht_handview.log` next to it, when the
driver starts it) gives the share of frames drawn, the CPU and GPU time per picture (GPU: timestamps around each
picture's commands) and the average overlay width.

Shaders: `tools/shaders/{capsule,mesh}.{vert,frag}`, compiled into `tools/handview_shaders.h` by
`tools/shaders/build.sh` (glslangValidator).

## Dashboard troubleshooting

`fht_fakehand --mode dashboard` prints `SYSTEM button sent` each time the gesture fires, and the driver logs
`[fht] FHT-HAND-L system button DOWN/up` in `vrserver.txt`. If both appear but the dashboard doesn't toggle,
SteamVR isn't using our dashboard binding: check SteamVR Settings → Controllers → Manage Controller Bindings →
SteamVR (dashboard) for the `fht_hand` controller and pick the default binding.

## Skeleton conventions, checked against Valve's reference hand (2026-11-20)

Sources of truth: Valve's OpenVR wiki ("Hand Skeleton", "Creating a Skeletal Input Driver"), `openvr_driver.h`
(`VRBoneTransform_t`, bone order), and Valve's reference hand skeleton with its open-to-fist curl animation as shipped
in OpenGloves (`glove_anim.glb`, MIT).

| Check | Valve's reference | Ours |
|---|---|---|
| 31 bones, parent-relative transforms, root at the device pose and never moved | yes | yes |
| Aux bones: children of the root, copying each finger's last knuckle | yes | yes (rebuilt after re-proportioning) |
| Finger bones point along local -X (right) / +X (left) | yes (bone offsets) | yes |
| Fingers curl about local +Z | yes (curl animation) | yes (our -X in OpenXR terms, both hands) |
| Thumb curls about its own local +Z, like the fingers | yes | **was not** (thumb "up" aimed at the back of the hand); now built from the thumb's bend plane |
| Knuckle and thumb-base offsets from the wrist | reference values | within a few mm on a synthetic hand; now sent as the reference |
| Bone lengths | reference hand | now the reference, scaled to the user's finger length (`skeleton_lengths = reference_scaled`) |
| Both motion ranges (with/without controller) updated, no grip limit pose for a free hand | allowed | yes |

Rotations stay tracked; only proportions follow the reference, because games rig their hand meshes to it.
