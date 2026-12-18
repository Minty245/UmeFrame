# Architecture

```
 Frame (SteamOS)                                                         PC (Windows, SteamVR)
 ┌──────────────────────────────────────────────────────────────┐
 │ XRService ──(LD_PRELOAD frame tap, or IVRTrackedCamera)──┐    │
 │                                                          ▼    │
 │ fht-trackerd                                                  │
 │   CameraSource → Backend → Filters → Gestures → HandState     │
 │                  (UmeTrack)                           │
 │        │                                       │              │
 │        ▼                                       ▼              │
 │ Frame-local SteamVR driver           Output to PC:            │
 │ (standalone use, dashboard)          UDP stream (wire::Packet)├──► fht PC driver (drivers/steamvr)
 └──────────────────────────────────────────────────────────────┘     (skeletal input + XR_EXT_hand_tracking)
```

## Pieces

**Daemon:** `fht-trackerd`, see `docs/TRACKERD.md`.

**CameraSource.** Gives the backend timestamped mono frames plus intrinsics and extrinsics. Color input is
converted to luma. Implementations: `xrservice_tap` (preferred), `tracked_camera`,
`v4l2_direct` (SteamVR stopped, for capture), `file` (recorded clips, for tests).

**Backend.** One interface: frames in, `HandState` for each hand out (26 OpenXR joints in the HMD frame,
confidence, timestamp). Backends:

| Backend | License | Status |
|---|---|---|
| `mercury` (Monado) | Code BSL-1.0, models [?] | Tried and removed: its models didn't suit the Frame's cameras |
| `umetrack` (Meta) | CC BY-NC 4.0 | Option; 4 fisheye mono views, matches the Frame's layout |
| `meta` (Quest 3 firmware) | Meta's, never shipped | User supplies the files |

**Motion.** The tracker filters wrist poses, finger angles and pointer poses. Frame and PC use the same sender clock estimate and display timing calculation. Each driver reconstructs hands and pointers at its display rate.

**Gestures** (`src/gestures`), independent of the backend:
- *Pinch*: thumb-tip to index-tip distance → strength 0–1, with hysteresis and a minimum hold time.
- *Aim ray* (laser pointer): starts at the pinch point, points along shoulder → hand, smoothed. Same model
  as Meta's "pointer pose".
- *Dashboard*: palm facing your eyes, fingers open, then a pinch held for N ms → system button.

**Outputs.** Two hand-tracking devices, each with skeletal input (`VRSkeletalTracking_Full`), an aim pose and
per-finger pinch, grip and system inputs (`docs/STEAMVR_DRIVER.md`). The Frame's Steam Link client has no hand
path, so the PC side is our own driver; the same driver code also builds for the Frame's local SteamVR. SteamVR maps skeletal input to `XR_EXT_hand_tracking` for
OpenXR games. Hand meshes for the dashboard and Home are SteamVR render models, swapped live from config.

## Config

One text file, `~/.config/frame-hand-tracking/handtracking.conf`, reloaded when it changes. Every setting and its
default is in `config/handtracking.example.conf`. Tuning values are placeholders until we have Meta's values
from the Quest 3S.

## Power plan

1. No hands seen → detector at a low rate (e.g. 5 Hz) on one downscaled camera.
2. Hands found → per-hand crops only, keypoints at full rate, detector only to re-acquire.
3. Inference on DSP or GPU when available, CPU (A720 cores, not X4) as fallback.
4. The daemon can stop entirely when the controllers are in use (config).
