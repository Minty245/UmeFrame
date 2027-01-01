# Meta runtime tools

Everything here reads files from **your own** firmware copy and writes its results next to them. Nothing Meta-owned is in
this repo, and what the tools write (decoded tensors, fitted scalars, ONNX files) holds Meta's weights: keep it private.
Paths come from arguments or environment variables. Nothing is hardcoded.

Python: numpy, torch, onnx, msgpack (`pip install -r requirements.txt` at the repo root). The release installer runs
all of this for you (`install.bat`, "Meta's models"); these are the same steps by hand.

## One step: fetch and build (`fetch_and_build.py`)
```
python3 fetch_and_build.py --archive <firmware archive URL> --out <dir>      # the tested builds, picked from the archive
python3 fetch_and_build.py --archive <URL> --list                            # builds on the archive
python3 fetch_and_build.py --zip q3_53145330025800520.zip --out <dir>   # local zip or direct URL
python3 fetch_and_build.py --archive <URL> --build newest --scan --out <dir> # what's in a newer build (builds nothing)
```
You choose the firmware source: no archive is built in. The archive needs one page per device (`<URL>/Quest_3_firmware`)
linking the OTA zips by name (`q3_<build>.zip`). Only the ODM partition is read, over HTTP range requests when the server
allows them (about 180 MB of a 1.3 GB zip), otherwise the zip is downloaded to `<dir>/cache`. The zip, `payload.bin` and
the ext4 image are read by the script itself, so fetching and unpacking need no extra packages. It then builds every model
below: DPEV32 (fwdpe, with the microgesture features), DET and MGV32. No emulator, SDK, dataset or executorch is
needed (`pte_read.py` reads `.pte` programs); the build needs Python 3.11–3.13 and `pip install -r requirements.txt` (repo root), and runs on Windows too.

**Builds.** By default it uses the builds the tools were made and tested with:

| Build | Models used |
|---|---|
| Quest 3 `53145330025800520` (or `53145330010400520`, same files) | DPEV32MG, MGV32MG, DET_ENC_V81 |

DPEV32MG, MGV32MG and DET_ENC_V81 are byte-identical in Quest 3S build `4183210012200610`. Every model found is checked against the sha256
of the tested file (`KNOWN` in the script): a changed file still converts but is reported as unchecked, and a newer model
version (say `DPEV33MG`) is flagged as worth decoding. `--scan` only reports, for checking new firmware.
After a successful run only `<dir>/onnx` is left: the unpacked firmware, downloads and intermediate files are deleted
(`--keep-firmware` keeps them; a failed run keeps them, so a rerun skips the download). Downloads run in parallel (`--threads`, default 8): the ODM partition's data is fetched in up-to-8 MB range requests and
decompressed on several threads, so a build's ODM takes seconds on a fast link. Archive pages may link `<build>.zip` or
`<dev>_<build>.zip`, absolutely or relatively, or show the build number as the link text.
`--build <n>|newest` and `--device` select the build. `--stage <dir>` copies the files the
Frame loads into one folder; `--dpe-params` uses a fitted `head32_params.pt` instead of the head biases read from the
firmware. Results go in `<dir>/onnx` and hold Meta's weights: keep them private.

The PC installer runs this for you: `installer\install_frame.ps1 -Models meta` (see the main README).

## Models for the Frame tracker (`umetrack` backend)

| Output | Backend setting | Made by |
|---|---|---|
| `fwdpe_{1view,2view,scale}[_int8].onnx`, **DPEV32MG** (hand pose) | `umetrack_model = meta_int8` / `meta` | `dpe_v32/` |
| `det_v81[_int8].onnx`, **hand detector** | `mediapipe_hand_finder` (auto with Meta's models) | `det_v81/` |
| `mg_v32[_float].onnx`, **microgestures** (swipes, taps, pinch start/end) | used when present | `mg_v32/` |
| `hand_model.json`, **hand skeleton** | used by Meta mode | `meta_hand_model.py` |

They go in `~/.local/share/frame-hand-tracking/models/umetrack` on the Frame (the installer puts them there).

### DPEV32MG (`dpe_v32/`)
```
python3 ptez_unpack.py DPEV32MG.ptez DPEV32MG.pte
python3 boltnn_extract_ctx.py DPEV32MG.pte v32                     # -> v32_d0.ctx, v32_d1.ctx
python3 dpe_v32/export_dpe32_onnx.py --pte DPEV32MG.pte --ctx v32 --mg-features <out_dir>
```

### MGV32MG (`mg_v32/`)
```
python3 ptl_inspect.py MGV32MG.ptl inspected/MGV32MG
python3 mg_v32/export_mg_onnx.py inspected/MGV32MG <out_dir>        # -> mg_v32.onnx, mg_v32_float.onnx
```
Its per-frame inputs come from the pose model: export the fwdpe files with `--mg-features`.

### Hand skeleton (`meta_hand_model.py`)
`meta_hand_model.py <defaultProfile.msgpack> <hand_model.json> [--rest-skeletons <defaultfbx_restSkeletons.msgpack> <out.json>]`:
Meta's generic hand in the layout the tracker loads, so Meta mode needs no UmeTrack files.

### DET_ENC_V81 (`det_v81/`)
```
python3 boltnn_extract_ctx.py DET_ENC_V81.ptl det                   # -> det_d0.ctx
python3 det_v81/export_det_onnx.py det_d0.ctx <out_dir>             # -> det_v81.onnx, det_v81_int8.onnx
```


### Body 3PT / IOBT (`body_3pt/`)
```
python3 ptl_inspect.py model.jit inspected/model
python3 boltnn_extract_ctx.py inspected/model/boltnn/wrapped_module___loweredModule__.bin inspected/ctx
python3 body_3pt/export_body3pt.py --ctx inspected/ctx_d0.ctx \
  --blob inspected/model/boltnn/wrapped_module___loweredModule__.bin --io model.jit \
  --out ~/.local/share/frame-hand-tracking/models/body3pt/body_3pt.ufb3

python3 ptl_inspect.py model_iobt.jit inspected/model_iobt
python3 boltnn_extract_ctx.py inspected/model_iobt/boltnn/wrapped_module___loweredModule__.bin inspected/ctx_iobt
python3 body_3pt/export_body3pt.py --ctx inspected/ctx_iobt_d0.ctx \
  --blob inspected/model_iobt/boltnn/wrapped_module___loweredModule__.bin --io model_iobt.jit \
  --out ~/.local/share/frame-hand-tracking/models/body3pt/body_iobt.ufb3
```
The 3-point body model (head + left/right wrists) and the 9-point IOBT model (head + shoulders/arms/forearms/wrists).
`export_body3pt.py` auto-detects the model from `model_io.json` (`--model 3pt|iobt` overrides). `fht_body3pt` runs
either model from SteamVR head/controller poses (see `body_3pt/README.md`); the runtime lives in
`src/backends/body3pt/`. The separate `delegate_encoder_V81` / `delegate_lstm_V81` camera pipeline consumes four
640-wide mono views (Quest 3 side pair 640x480 + front pair 640x512); PSVR2's two 1016x1016
cameras can be cropped/reprojected into the Quest 3 four-camera layout or PSVR2 pinhole views. `body_3pt/ref_encoder.py`,
`ref_dlstm.py`, and `body_camera_ref.py` provide a validated Python reference for the camera -> encoder -> LSTM
pipeline (with a virtual-scene harness); `fht_psvr2_capture` + `body_3pt/psvr2_capture_ref.py` record real PSVR2
frames/poses and run the same reference offline for hardware testing; `fht_psvr2_live` + `psvr2_live_trackers.py`
stream the camera pipeline live to the `fht_trackers` virtual tracker driver for eyeball testing. It is not wired
into C++ `fht_body3pt` yet. See `body_3pt/README.md`.

## The files
`fetch_and_build.py` (all of the above from a firmware source), `ptez_unpack.py`, `ptl_inspect.py`, `pte_read.py`
(unpacking Meta's model files), `boltnn_extract_ctx.py`, `boltnn_decode.py`, `boltnn_encoder.py` (the model blobs),
`ftl_reference.py` and the folders' model rebuilds (`dpe_v32.py`, `det_v81.py`, `mg_v32.py`, `stp_v32.py`,
`skb_v32.py`); `int8_weights.py` (the surface models with Meta's own int8 weights, for the Frame).
