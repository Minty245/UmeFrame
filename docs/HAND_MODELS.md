# Your own hand models

The hand you see on the Frame (in the SteamVR dashboard, and while no game draws its own hands) can be any rigged
hand you have as a `.glb` file. This page is everything you need to make or adapt one yourself.

## Add a hand

1. Copy the file to the Frame as `~/.config/frame-hand-tracking/hands/<name>.glb` (create the `hands` folder if it
   isn't there).
2. Open the standalone **UmeFrame** app and pick the file under **Hand model → Your models**. You can also set
   `hand_model = <name>` in the Frame's `~/.config/frame-hand-tracking/driver.txt`. In **SteamVR Settings →
   UmeFrame**, the **Hand model** selector shows this choice as **Custom (driver.txt)**.
3. The model switches without a restart.

If the file can't be used you get the see-through ghost hand instead, and the reason is written to
`~/.local/share/frame-hand-tracking/bin/fht_handview.log` (see [Checking a model](#checking-a-model)).

## What the file needs

- **glTF binary (`.glb`)**, with one **rigged (skinned) mesh**: a mesh with a skin, normals and skin weights. If the
  file holds more than one, the first rigged mesh is used.
- **One hand.** The other hand is made by mirroring it. Left or right doesn't matter: it's worked out from where
  the thumb sits.
- **Bones named in one of the two schemes below**, covering the whole hand. Extra bones (forearm, helpers) are fine:
  anything not on the list moves with the wrist.
- **Any size unit.** Meters, centimeters and millimeters are recognised.
- **Looks:** each material's colour, its colour texture (embedded JPEG or PNG) and glow (emissive) are used.
- **Keep it light.** The hand is drawn on the Frame's own GPU. Tens of thousands of triangles are fine; The Lab's
  robot hands (126k) work but cost more battery.

## Bone names

Names must match exactly, including upper / lower case. Pick one scheme for the whole hand.

### Valve's hand skeleton

Used by The Lab and SteamVR's sample glove. End each name with `_r` or `_l` (`wrist_r`, `finger_index_0_l`). Hands
rigged this way move exactly as games move them, from the same skeleton the driver gives games.

| Part | Bones, base to tip |
|---|---|
| Wrist | `wrist_r` |
| Thumb | `finger_thumb_0_r`, `finger_thumb_1_r`, `finger_thumb_2_r`, `finger_thumb_r_end` |
| Index | `finger_index_meta_r`, `finger_index_0_r`, `finger_index_1_r`, `finger_index_2_r`, `finger_index_r_end` |
| Middle | `finger_middle_meta_r`, `finger_middle_0_r`, `finger_middle_1_r`, `finger_middle_2_r`, `finger_middle_r_end` |
| Ring | `finger_ring_meta_r`, `finger_ring_0_r`, `finger_ring_1_r`, `finger_ring_2_r`, `finger_ring_r_end` |
| Little | `finger_pinky_meta_r`, `finger_pinky_0_r`, `finger_pinky_1_r`, `finger_pinky_2_r`, `finger_pinky_r_end` |

Valve's `Root` and `_aux` helper bones are allowed and ignored.

### Ultraleap's hand skeleton

Used by Ultraleap's hands (GenericHand, the default hand here). No side in the names. Hands rigged this way are
fitted to your tracked joints.

| Part | Bones, base to tip |
|---|---|
| Wrist | `Wrist` (an `Elbow` bone is allowed) |
| Thumb | `thumb_meta`, `thumb_a`, `thumb_b`, `thumb_end` |
| Index | `index_meta`, `index_a`, `index_b`, `index_c`, `index_end` |
| Middle | `middle_meta`, `middle_a`, `middle_b`, `middle_c`, `middle_end` |
| Ring | `ring_meta`, `ring_a`, `ring_b`, `ring_c`, `ring_end` |
| Little | `pinky_meta`, `pinky_a`, `pinky_b`, `pinky_c`, `pinky_end` |

`_meta` is the bone in the palm leading to the finger (the metacarpal), `_end` the fingertip.

## A hand with other bone names

Hands from Unity's XR Hands (`L_IndexProximal`), Mixamo or VRChat avatars (`LeftHandIndex1`) and most other sources
use different names. Rename the bones and export again; any 3D tool that writes glTF can do it. In Blender:

1. **File → Import → glTF 2.0** (or the hand's own format).
2. Select the armature, go to Edit Mode or the Outliner, and rename each hand bone to the Ultraleap names above (the
   shorter scheme). Most rigs have the same bones: wrist, then per finger the palm bone, three finger bones and a
   tip. If a rig has no palm bones or no tip bones, add them (a tip bone can be a short bone at the fingertip).
3. **File → Export → glTF 2.0**, format **glTF Binary (.glb)**, with **Skinning** on and textures embedded (the
   default for .glb).

Delete the other hand and the rest of the body first if the file has them; only one hand is used.

## Checking a model

Open `~/.local/share/frame-hand-tracking/bin/fht_handview.log` on the Frame after picking the hand. A line like
`fht_handview: hand model <name>: ...` means it wasn't used, and says why:

| Message | Fix |
|---|---|
| `not a glTF binary (.glb)` | Export as glTF Binary, not .gltf + .bin or another format. |
| `no skinned mesh` | The mesh isn't attached to the armature; export with Skinning on. |
| `the skin's joints don't name a whole hand (missing OpenXR joints ...); joints: ...` | Bone names don't match. The message lists the file's bone names and the missing joints' numbers (table below). |
| `needs normals` / `needs skin weights` | Export with normals and skinning on. |

Joint numbers in that message (OpenXR's hand joints):

| Number | Joint |
|---|---|
| 1 | Wrist |
| 2 / 3 / 4 / 5 | Thumb: palm bone (`_meta` / `_0`), next, next, tip |
| 6 / 7 / 8 / 9 / 10 | Index: palm bone, three finger bones, tip |
| 11 to 15 | Middle, the same way |
| 16 to 20 | Ring |
| 21 to 25 | Little |

The fit can be adjusted in the Frame's `driver.txt`: `hand_model_palm_mm` (how far the knuckles sit up the fingers),
`hand_model_finger_width` and `hand_color`.

## Your real hands (passthrough)

**Hand model → Real hands** (`hand_model = passthrough` in the Frame's `driver.txt`) shows your own hands, in black and
white, instead of a model. To see them in games too, set **Visibility** to **Always**.

How it works: the tracker cuts each hand and what's around it out of the tracking cameras' pictures, about 30 times a
second, and `fht_handview` shows that picture where your hand is, with no hand model. The picture moves with your hand at the
display's rate; further from the hand it stays where it was in the room. Nothing in SteamVR is changed, so it shows wherever
the hand models do.

- **Area around your hands** (`hand_passthrough_area_mm`, 0 to 250) is a slider in the settings. Small areas follow your
  hand's shape. From about 25 mm the area turns into a circle; from 80 mm it is one, about 65 cm across at the most.
- Everything is drawn at your hand's distance, so things further back sit a little off. A big circle also covers what's behind
  it, such as the surface keyboard. With two big circles over each other, each shows its own hand's side.
- With no recent picture of a hand (300 ms), nothing is drawn for it.
- `hand_passthrough_brightness` in `driver.txt` adjusts how bright they are; `hand_color` tints them.
- The pictures stay in the Frame's memory, readable only by your user, and are wiped when it's off. They're never saved
  or sent.

Code: `src/output/hand_photo_writer.cpp` (tracker), `src/common/hand_photo.h` (handing over), `tools/hand_photo_view.h` and
`tools/shaders/photo.*` (drawing).

## Sharing

These files are yours: they stay on your Frame and are never part of this project. Check a model's licence before
sharing it with others.
