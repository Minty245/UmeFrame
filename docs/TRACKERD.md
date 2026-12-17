# fht-trackerd

The hand tracking daemon on the Frame.

```
XRService --camtap--> CamtapSource --> ExposureClassifier --> FrameSetBuilder --> Backend --> HandProcessor --> UDP
 (frames)              (map buffers)    (scene vs dark)        (one frame per      (model)     (pinch, aim,      local driver
                                                                camera, same moment)            dashboard)        + PC driver
```

## Run it

```
frame_install.sh camtap-on --restart-steamvr      # once: lets the daemon see camera frames
frame_install.sh tracker-on                       # start now and at every login
journalctl --user -u fht-trackerd -f              # watch it
frame_install.sh tracker-off                      # stop
```

Or by hand: `~/.local/share/frame-hand-tracking/bin/fht-trackerd [--backend synthetic] [--seconds N]`.
Only one program can receive camtap frames: stop the daemon before running `fht_camtap_dump`.

## What it does

- **Cameras.** Reads the kernel's media graph (`/dev/media0`) to learn which sensor feeds each `/dev/videoN`, so it
  works with and without the color passthrough module. Uses only the mono tracking
  sensors, one node per sensor (video7, the duplicate of upper_left, is ignored). Rig order:
  slam_left, slam_right, upper_left, upper_right.
- **Calibration.** Loads the factory calibration (`calibration_file`, default `/persist/xrservice.json`) and the
  headset's device config, and gives the backend each camera's KB4 lens model and its pose on the head. The log
  lists every camera's position; `fht_calib_show` prints the same with a lens round-trip check.
- **Scene frames only.** The cameras alternate a normal exposure and a very short one for controller LEDs. The
  classifier finds the 30 ms beat of the normal frames and locks onto it, so a dropped frame doesn't let a dark
  frame through.
- **Timestamps.** The Frame's camera clock isn't one we recognize, so timestamps are aligned to arrival (one shared
  offset for all cameras, assuming ~15 ms exposure → delivery) and re-aligned on a jump > 0.5 s (the clock can stop
  while the headset sleeps). The classifier relearns its rhythm when time goes backwards or a locked camera's
  frames stop splitting about half scene, half dark. Per-camera offsets were tried and broke set matching.
- **Start-up.** The backend learns camera sizes from the first set, so the daemon waits up to 3 s for a set from
  every camera before starting it.
- **Head poses.** UDP 27871 from the SteamVR drivers (`HeadFeed`): the backend tracks in room space when they
  arrive, relative to the headset when not. Prefers the Frame's own SteamVR; maps the PC's clock if it has to.
- **Frame sets.** Groups each camera's scene frame from the same moment (within 4 ms). A set is sent on when every
  active camera is in, or 20 ms later with whoever arrived.
- **Copies.** Images are copied out of XRService's buffers straight away (XRService reuses them), into a small pool.
  Rows are de-padded (the full VFEs pad rows to 1152 bytes).
- **Newest only.** If tracking is still busy when a new set arrives, the older waiting set is dropped (counted as
  "skipped" in the log), so latency never builds up.
- **Cores.** Tracking and the model's threads stay on the fastest cores the tracker is given (`tracker_cpus`, default
  `auto`: cpu2-4 on the Frame, whose cpu0-1 are slow little cores where the model takes ~5x as long). Hand search
  uses every core. The log's `cpu:` line shows where tracking frames ran.
- **Image backbones in ncnn.** The convolutions over each camera crop, most of the work of the tracking network and
  of Meta's hand detector, run in [ncnn](https://github.com/Tencent/ncnn), 8-bit, and the rest in ONNX Runtime
  (`umetrack_backbone`, default `ncnn_int8`; `src/backends/split_net.h`). Tracking network: 15 ms instead of 28 ms for
  both hands, as accurate as ONNX Runtime's int8. Hand search: 18.6 ms instead of 62 ms per pass, partly because the
  detector's two unused (black) camera inputs are worked out once and remembered; its scores stay within ~0.04 of
  ONNX Runtime's int8 model, and with hands going in and out of view it turned about the same share of finds into
  hands. The PC installer splits the models (`tools/umetrack/split_backbone.py`), and `frame_install.sh` builds ncnn
  (`installer/build_ncnn.sh`) and makes the 8-bit backbones with ncnn's `ncnn2int8` from the int8 models' scales.
  Without ncnn or those files the whole networks run in ONNX Runtime, and the log says why. Meta's models installed
  before ncnn came in have no split, and an update that keeps the models doesn't send them again: both PC installers
  then check the Frame and offer to add the split from the copy built on the PC (no rebuild, same models, the model
  choice untouched), and `frame_install.sh` prints a note if it's still missing. `umetrack_backbone_check
  = N` compares every Nth run with the whole network in ONNX Runtime and logs the difference.
- **MediaPipe in ncnn.** MediaPipe's palm detector and landmark model (the hand finder without Meta's models, and
  the presence checks) run whole in ncnn (`mediapipe_engine`, default `ncnn`; `src/backends/ncnn_net.h`), from
  `.ncnn` files shipped next to the ONNX ones (`tools/convert_mediapipe_ncnn.py`). Results match ONNX Runtime's
  within about a pixel (`tests/test_models.cpp`). Without ncnn or those files they run in ONNX Runtime; the log's
  `mediapipe: palm detector and landmarks in ...` line says which.
- **Output.** `wire::Packet` over UDP to `127.0.0.1:<pc_driver_port>` (the Frame's own driver) and to the PC, in its
  compact form (`encode_packet`, 930 bytes: one network packet; the raw 1802-byte form was split in two and lost
  whole if either half was). Drivers read both forms.
  Same packets as `fht_fakehand`. The PC is found by itself (`pc_host = auto`, the default): the PC's driver
  broadcasts a small hello (`wire::Hello`, "FHTP") to the head-pose port every 2 s, on every network the PC is on,
  and the tracker sends to that PC. With two setups on one network it stays with its PC while that one keeps
  announcing (5 s), and switches only to a PC it has a connection open to (Steam Link streams from it) when it has none
  to its current one. The PC's driver likewise stays with the Frame it's getting hands from, taking another one only
  after 3 s of quiet. `pc_host = off` or an address overrides it (for routers that block broadcasts).
- **Which models** (`backend`): `auto` (default) picks Meta's models if `fwdpe_*` are installed, else UmeTrack.
  `meta` and `umetrack` pick one (`resolve_backend` in `src/backends/backend_choice.cpp` sets the
  model and hand finder that goes with it); `synthetic` is a test hand. Older configs (`backend = umetrack` with
  `umetrack_model = meta_int8`) still mean Meta's models. If the chosen models don't start (missing or broken
  files), the tracker logs why and falls back: Meta's -> UmeTrack's (`fallback_backend`).
  UmeTrack's skeleton is `umetrack_hand_model.json` (older installs: `hand_model.json`), so it can sit next to Meta's.
- **Log** every 10 s: frames in (scene/dark), sets tracked per second, backend time, skipped sets, full/partial
  sets (a warning if most are partial: tracking is running on fewer cameras), each camera's brightness, latency
  (camera exposure → packet), head-pose rate and mode, and per-hand pinch clicks and dashboard-pose time.

## Backends

| Name | What |
|---|---|
| `synthetic` | Waving test hands timed by the camera clock. Proves cameras → daemon → drivers on the device. |
| `null` | No hands. For measuring the pipeline's own cost. |
| `umetrack` | Meta's UmeTrack (ONNX, `int8` / `int8_fine` / `float`) follows hands found by MediaPipe, in room space. The default. |
| `mercury` | Removed (its models didn't suit the Frame's cameras). |

## Tests

- `fht_tests`: classifier and frame-set grouping on the Frame's real cadence, including a dropped frame, a cadence
  change and a clock jump; head-pose history and PC clock mapping; UmeTrack geometry; pinch, fusion.
- `tests/trackerd/run_test.sh <build>`: a fake camtap stream (4 cameras, NV12 + GREY, padded rows, scene/dark
  cadence) through the real daemon to a UDP listener; checks camera sizes, brightness (dark frames excluded,
  padding removed) and packet rate.

## Recording for the hand detector check

Meta's hand detector (DET_V81) mixes its 4 camera inputs inside the network, so the camera order and orientation it
expects have to be found on real Frame frames first. With `record_det_dir = /home/steamos/fht_det` in
`handtracking.conf` (and optionally `record_det_sets`, default 300, and `record_det_every`, default 3), the tracker
saves every 3rd frame set's camera images shrunk 4x plus where it tracked each hand in each camera
(`src/daemon/det_recorder.h`), then logs when it's done. Move your hands around the whole view while it records.
A developer script then tries every order and orientation on it and picks the best.
The recording is device data: keep it in the git-ignored `captures/`.

## Meta's hand detector (DET_V81)

If `det_v81_int8.onnx` is installed (PC: `third_party\umetrack\`, copied to the Frame by the installer), the
MediaPipe finder runs it alongside the palm detector when it searches for new hands. The landmark model checks
every find either way. On a 60-set recording (matched within a quarter of the image):

| Finder | Hands found | Extra (false) finds per image |
|---|---|---|
| Palm detector only | 50% | 0.08 |
| Meta's detector only | 28% | 0.03 |
| Both (default) | 59% | 0.11 |

Meta's detector on its own spots 70% of hands, but it gives no direction, and the landmark model only accepts a
crop that's roughly upright. Each search tries one likely direction per camera (`MetaDetector::feed_for`), with one
retry from a near miss. Cost: about 8-18 ms more per search on x86. Set `mediapipe_hand_finder = palm` to turn it off.

### Pure Meta (the default with Meta's models)

With `umetrack_model = meta_int8` and the detector installed, MediaPipe isn't used to find hands at all (Minty:
hands "picked up within like a quarter of a second no matter how I angle it"). `mediapipe_hand_finder = palm` goes back.
Each of Meta's finds becomes a guessed hand: an average hand (measured on the recording) placed on the box and
turned to one of the camera's likely directions (`guess_hand` in `meta_det.cpp`). Meta's tracking model starts
from it, and the hand stays hidden until its hand-existence score says it's real; if not within
`umetrack_doubt_frames` frames, it's dropped. With the right direction the guess lands about one knuckle-width from
the real hand. The tracker log shows `Meta's detector finds: N became hands, M weren't hands`.

## Pinch (Meta's rule)

`pinch_mode = hybrid` (default) is Meta's hybrid mode: the rule below, but an index or middle pinch only starts once
Meta's microgesture model also says "pinch start", so thumb swipes along the finger don't click (without that model
it works as `meta`). `pinch_mode = meta` uses Meta's heuristic pinch for each finger on its own: the closest distance between the thumb's
last bone and the finger's last bone, strength `1 - smoothstep(d / 20 mm)`, smoothed `0.9 new + 0.1 old`; a pinch
starts above 0.2 (~14 mm) and ends past ~20 mm, or when the hand is lost. Index, middle, ring and little pinches all
send clicks. In games (PC remapping, as Steam Link's own hand profile does it, plus the two it leaves unbound):

| Hand | Index controller | Quest Touch |
|---|---|---|
| Index pinch, or thumb tap (microgesture) | Trigger | Trigger |
| Ring pinch | A | A / X |
| Middle pinch | B | B / Y |
| Swipes (microgestures) | Thumbstick flick | Thumbstick flick |
| Pointing (index out, others curled) | Thumbstick press + touch | Thumbstick press + touch |
| Fingers curled | Grip | Grip |

Steam Link's own hand mapping (SteamVR vrlink driver) binds only index pinch = trigger, curl = grip, little pinch =
B/Y and pointing = thumbstick press. UmeFrame binds little-finger pinch to menu/view for Frame controller bindings
and menu in The Lab. Swipe directions and
`thumb_tap` are settings in handtracking.conf.

Older games (legacy input): index (or thumb tap) = trigger, middle = menu (B), ring = A, swipes = thumbstick, pointing = thumbstick press.

## Microgestures (Meta's MGV32, being tested)

With Meta's tracking model V32 and `mg_v32.onnx` installed, each hand Meta's model is sure of adds its 12 thumb /
index / middle joint angles and 128 image features to a 165-frame history; the microgesture model reads it every
frame (~0.4 ms on x86). Gestures: swipe to the tip / knuckle, swipe forward / back, thumb tap, pinch and middle pinch
start / end. A gesture is logged when it becomes the top answer above `umetrack_microgesture_on`
(`microgesture: right hand, swipe forward (0.91)`), with a summary every few seconds. Thumb tap and swipes are
bound (table above). First headset test: pinch start/end and thumb tap very reliable (0.9+), swipes caught less often.

To check it offline, set `umetrack_microgesture_record = ~/mg.bin`, do each gesture a few times (say which, in
order), and copy the file to the PC to look through. The summary line also shows how often a
hand frame arrives: the model was made for the Quest's tracking rate, so a very different rate may need resampling.

### Held swipes and swipe directions

Meta's model has no "held" gesture (its unnamed state output stayed near zero on a recording of held swipes); a held
swipe reads as the swipe, a pause, then the opposite swipe as the thumb returns. So we add one: after a swipe, if
the thumb's joint angles stay nearly still (`swipe_hold_still`, rad/s) for `swipe_hold_still_ms`, the stick stays
pushed until the thumb moves again (`swipe_hold_move`), and the returning swipe is swallowed. On Minty's recording all
held swipes held and no quick swipe did. Directions (from the same recording): swipe back = up, forward = down, to
the knuckle = left, to the tip = right on the right hand; `swipe_inverted = 1` flips both axes.

## Meta's motion model (EMM, experimental)

`umetrack_emm = 1` (with Meta's tracking model and `emm_v1_q.onnx`): every confident frame, each hand's last two
frames (20 joint angles, wrist transform in mm) go through Meta's External Motion Model (a GRU; its state carries
over per hand), which predicts the next 6 frames. Used as Meta's tracker does:
next frame's crops are placed on the predicted hand (`umetrack_emm_crops`), and a hand that briefly fails is bridged
with the predicted frames instead of a constant-velocity guess (`umetrack_emm_bridge`, same 150 ms allowance). Offline:
continues constant motion within ~1 mm one frame ahead (4-5 mm six ahead), also for mirrored (right-hand) wrists;
fingers are continued at about half speed. ~0.1 ms per run on x86. The log line "motion model: ..." counts its uses.

An upsampling mode (an extra packet half a frame ahead, ~60/s) was tried and removed on 2026-11-22: it stuttered more,
and the driver's interpolation now gives even motion at 30/s.
