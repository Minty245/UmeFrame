#!/usr/bin/env bash
# make_frame_bundle.sh - pack a finished Frame (aarch64) build into the bundle a release installs with
# `frame_install.sh install-prebuilt`. Run on an aarch64 Linux machine (the release workflow uses GitHub's arm runner).
#
#   release/make_frame_bundle.sh <build dir> <ONNX Runtime dir> <ncnn dir> <version> <out.tar.gz>
#
# Layout: fht-frame/VERSION, build/ (programs, camtap library, SteamVR driver), onnxruntime/lib (MIT), ncnn/ (bin/ncnn2int8,
# LICENSE.txt, VERSION: ncnn itself is built into fht-trackerd; BSD-3), src/ (the parts of the repo frame_install.sh
# reads: MediaPipe models (Apache-2.0), UmeTrack license/readme, configs, systemd unit, helper scripts), licenses/
# (what fht_handview and fht-trackerd have built in). Programs get RUNPATH $ORIGIN/../onnxruntime/lib so they find ONNX Runtime where it's installed.
# Nothing of Meta's is packed: Meta's models are built by each user on their PC.
set -euo pipefail
BUILD=$(cd "$1" && pwd); ORT=$(cd "$2" && pwd); NCNN=$(cd "$3" && pwd); VERSION=$4; OUT=$5
REPO=$(cd "$(dirname "$0")/.." && pwd)
command -v patchelf >/dev/null || { echo "patchelf is needed (apt install patchelf)" >&2; exit 1; }
[ -f "$BUILD/fht/driver.vrdrivermanifest" ] || { echo "$BUILD has no SteamVR driver (build first)" >&2; exit 1; }
[ -f "$BUILD/fht-trackerd" ] || { echo "$BUILD has no fht-trackerd" >&2; exit 1; }
[ -f "$BUILD/fht_handview" ] || { echo "$BUILD has no fht_handview (the hand model)" >&2; exit 1; }
[ -x "$NCNN/bin/ncnn2int8" ] || { echo "$NCNN has no bin/ncnn2int8 (installer/build_ncnn.sh)" >&2; exit 1; }
[ -f "$BUILD/fht_settings" ] || { echo "$BUILD has no fht_settings (the settings page: needs libfreetype-dev, libegl-dev)" >&2; exit 1; }

STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
B="$STAGE/fht-frame"; mkdir -p "$B/build" "$B/onnxruntime/lib" "$B/src" "$B/ncnn/bin"
echo "$VERSION" > "$B/VERSION"

# Programs and libraries frame_install.sh copies from the build folder
cp -r "$BUILD/fht" "$B/build/"
[ -d "$BUILD/fht_trackers" ] && cp -r "$BUILD/fht_trackers" "$B/build/"
for f in fht-trackerd fht_fakehand fht_calib_show fht_camtap_dump libfht_camtap.so fht_camtest libopenvr_api.so fht_handview fht_settings \
         fht_mediapipe_offline fht_umetrack_bench fht_umetrack_check fht_clip_replay fht_vrsetting; do
    [ -f "$BUILD/$f" ] && cp "$BUILD/$f" "$B/build/"
done
[ -d "$BUILD/fht_settings_assets" ] && cp -r "$BUILD/fht_settings_assets" "$B/build/"  # the settings page (fonts: OFL, inside)
for f in "$B"/build/fht* ; do
    [ -f "$f" ] && file "$f" | grep -q ELF && patchelf --set-rpath '$ORIGIN:$ORIGIN/../onnxruntime/lib' "$f"
done
cp -a "$ORT"/lib/libonnxruntime.so* "$B/onnxruntime/lib/"
[ -f "$ORT/LICENSE" ] && cp "$ORT/LICENSE" "$B/onnxruntime/LICENSE"
cp "$NCNN/bin/ncnn2int8" "$B/ncnn/bin/"; cp "$NCNN/LICENSE.txt" "$NCNN/VERSION" "$B/ncnn/"

# The repo files frame_install.sh reads from its source folder
mkdir -p "$B/src/third_party" "$B/src/installer" "$B/src/config" "$B/src/drivers/steamvr" "$B/src/tools"
cp -r "$REPO/third_party/mediapipe" "$B/src/third_party/"
cp -r "$REPO/third_party/symspell" "$B/src/third_party/"  # the keyboard's autocorrect list (MIT, SCOWL; licenses inside)
cp -r "$REPO/third_party/swipe_typing" "$B/src/third_party/"  # its model for swiped words (MIT; license inside)
mkdir -p "$B/src/third_party/umetrack"; cp "$REPO"/third_party/umetrack/{LICENSE,README.md} "$B/src/third_party/umetrack/"
cp -r "$REPO/installer/systemd" "$B/src/installer/"
cp "$REPO/installer/frame_install.sh" "$REPO/installer/conf_merge.py" "$B/src/installer/"
cp "$REPO/config/handtracking.example.conf" "$B/src/config/"
cp "$REPO/drivers/steamvr/driver.example.txt" "$B/src/drivers/steamvr/"
for f in frame_cams.sh frame_cam4_test.sh frame_calib_probe.sh fast_hands.sh camera_switch.sh; do cp "$REPO/tools/$f" "$B/src/tools/"; done
[ -f "$REPO/tools/record_clip.sh" ] && cp "$REPO/tools/record_clip.sh" "$B/src/tools/"  # private repo only
# The model build scripts, for building the models on the Frame itself (frame_install.sh --build-models; no PC)
cp "$REPO/requirements.txt" "$B/src/"
mkdir -p "$B/src/tools/umetrack" "$B/src/docs/meta_runtime"
for f in build_umetrack.py export_onnx.py onnx_run.py quantize.py export_hand_model.py lib_patch.py \
         pytorch3d_shim_transforms.py split_backbone.py; do cp "$REPO/tools/umetrack/$f" "$B/src/tools/umetrack/"; done
(cd "$REPO/docs/meta_runtime" && tar -cf - --exclude=__pycache__ --exclude='*.pyc' tools) | tar -xf - -C "$B/src/docs/meta_runtime"
cp "$REPO/LICENSE" "$B/LICENSE"
# Licenses of what's built into fht_handview: Ultraleap's GenericHand (Apache-2.0), Valve's glove (BSD-3), stb_image
mkdir -p "$B/licenses"
cp "$REPO/third_party/ultraleap/LICENSE.md" "$B/licenses/ultraleap-generic-hand-LICENSE.md"
cp "$REPO/third_party/valve_glove/LICENSE" "$B/licenses/valve-glove-LICENSE"
cp "$REPO/third_party/stb/LICENSE" "$B/licenses/stb-LICENSE"
# ... and into fht_settings: RmlUi (MIT; the page's Inter and JetBrains Mono fonts carry their OFL in its folder)
cp "$REPO/third_party/rmlui_backends/LICENSE-RmlUi.txt" "$B/licenses/RmlUi-LICENSE.txt"
# ... and into fht-trackerd: ncnn (BSD-3)
cp "$NCNN/LICENSE.txt" "$B/licenses/ncnn-LICENSE.txt"

mkdir -p "$(dirname "$OUT")"
tar -czf "$OUT" -C "$STAGE" fht-frame
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
