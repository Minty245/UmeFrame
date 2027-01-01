#!/usr/bin/env bash
# frame_install.sh - runs ON the Steam Frame (called by install_frame.ps1 over SSH, or by hand).
# Builds UmeFrame from a source tarball, registers the SteamVR driver with the Frame's own SteamVR,
# and creates default config files. Never touches system files; everything lives in the user's home.
#
#   frame_install.sh install <source.tar.gz> [--restart-steamvr] [--models umetrack|meta] [--meta-models <models.tar.gz>]
#                    [--umetrack-models <models.tar.gz>]
#                    [--camtap | --no-camtap]   (default: asks whether to turn the camera tap on, if it isn't yet)
#                    [--hand-glb <name.glb>] [--hand-model <name>]   (a hand model you made, e.g. from your copy of The
#                    Lab: copied to ~/.config/frame-hand-tracking/hands/; --hand-model sets hand_model in driver.txt)
#                    [--build-models umetrack|meta] [--firmware <archive base URL>] [--firmware-zip <zip or URL>]...
#                    (build the models here on the Frame, for people without a PC: see build_models_here below)
#   frame_install.sh install-prebuilt <fht-frame.tar.gz> [same options]
#       install-prebuilt: a release's ready-built Frame bundle (release/make_frame_bundle.sh): nothing is compiled here,
#       so cmake and g++ aren't needed on the Frame.
#       --models picks the tracking models in handtracking.conf (backend = umetrack, umetrack_model = int8 / meta_int8);
#       left out, the config is kept as it is. --meta-models: Meta's models built on the PC by install_frame.ps1
#       (docs/meta_runtime/tools/fetch_and_build.py), unpacked into models/umetrack. --umetrack-models: UmeTrack's
#       models built on the PC by the release installer (tools/umetrack/build_umetrack.py), unpacked there too, so
#       the tracker can fall back to them if Meta's don't start.
#   frame_install.sh uninstall [--restart-steamvr] [--purge]
#       --purge also deletes the settings (~/.config/frame-hand-tracking: driver.txt, handtracking.conf, your hand
#       model files), the installer's copy folder (~/.cache/fht-install) and the installer's SSH key from
#       ~/.ssh/authorized_keys (the line ending in "frame-hand-tracking").
#   frame_install.sh camtap-on  [--restart-steamvr]   (opt-in camera-buffer tap in XRService, see docs/CAMTAP.md)
#   frame_install.sh camtap-off [--restart-steamvr]
#   frame_install.sh tracker-on    (start fht-trackerd now and at login; needs camtap-on)
#   frame_install.sh clock-off     (sudo: removes the CPU-clock helper an earlier version's clock-on installed)
#   frame_install.sh tracker-off
set -euo pipefail

APP=frame-hand-tracking
ROOT="$HOME/.local/share/$APP"
SRC="$ROOT/src"
BUILD="$ROOT/build"
DRIVER="$ROOT/driver/fht"          # stable path registered with SteamVR
TRACKERS_DRIVER="$ROOT/driver/fht_trackers"  # the 8 virtual body trackers (driver_fht_trackers)
CONF="$HOME/.config/$APP"
HEADERS=/opt/steamvr/tools/hellovr_vulkan_linux/src/openvr/headers

say() { printf '\033[1;36m[fht]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[fht] %s\033[0m\n' "$*" >&2; exit 1; }

# The tracker and SteamVR run as the user's background services. Some terminals on the Frame don't point at them
# ("Failed to connect to user scope bus", UmeFrame #35), so look where they normally are. services=0: still out of
# reach, and the install then ends by asking for a restart of the headset, which starts everything.
services=1
services_reachable() { timeout 10 systemctl --user show-environment >/dev/null 2>&1; }
if ! services_reachable; then
    export XDG_RUNTIME_DIR="/run/user/$(id -u)"
    unset DBUS_SESSION_BUS_ADDRESS
    services_reachable || services=0
fi

find_vrpathreg() {
    for c in /opt/steamvr/bin/vrpathreg.sh /opt/steamvr/bin/linuxarm64/vrpathreg \
             "$HOME/.local/share/Steam/steamapps/common/SteamVR/bin/vrpathreg.sh"; do
        [ -x "$c" ] && { echo "$c"; return; }
    done
    find /opt/steamvr -maxdepth 4 -name 'vrpathreg*' -type f -perm -u+x 2>/dev/null | head -n1
}

# Register/unregister via vrpathreg, falling back to editing openvrpaths.vrpath directly.
register() {  # $1 = adddriver|removedriver, $2 = driver folder (default $DRIVER)
    local reg driver="${2:-$DRIVER}"; reg=$(find_vrpathreg || true)
    if [ -n "$reg" ] && "$reg" "$1" "$driver" >/dev/null 2>&1; then
        say "vrpathreg $1 ok ($reg)"
        return
    fi
    local paths="$HOME/.config/openvr/openvrpaths.vrpath"
    [ -f "$paths" ] || die "Can't find vrpathreg or $paths"
    python3 - "$paths" "$1" "$driver" <<'EOF'
import json, sys
path, action, driver = sys.argv[1:]
d = json.load(open(path))
ext = [p for p in d.get("external_drivers") or [] if p != driver]
if action == "adddriver":
    ext.append(driver)
d["external_drivers"] = ext or None
json.dump(d, open(path, "w"), indent=2)
EOF
    say "updated $paths ($1)"
}

DROPIN_DIR="$HOME/.config/systemd/user/steamvr.service.d"
DROPIN="$DROPIN_DIR/fht-camtap.conf"
CAMTAP_LIB="$ROOT/lib/libfht_camtap.so"

camtap_on() {
    [ -f "$CAMTAP_LIB" ] || die "camtap library not installed ($CAMTAP_LIB); run install first"
    # Keep any LD_PRELOAD the service already has (other mods), with ours first.
    local existing
    existing=$(systemctl --user show steamvr.service -p Environment --value 2>/dev/null | tr ' ' '\n' | sed -n 's/^LD_PRELOAD=//p' | tr ':' ' ' || true)
    existing=$(echo "$existing" | tr ' ' '\n' | grep -v 'libfht_camtap.so' | tr '\n' ' ')
    mkdir -p "$DROPIN_DIR"
    printf '[Service]\nEnvironment="LD_PRELOAD=%s"\n' "$(echo "$CAMTAP_LIB $existing" | xargs)" > "$DROPIN"
    systemctl --user daemon-reload 2>/dev/null || true
    say "camtap ON ($DROPIN). Takes effect when SteamVR restarts."
}

camtap_off() {
    rm -f "$DROPIN"
    systemctl --user daemon-reload 2>/dev/null || true
    say "camtap OFF. Takes effect when SteamVR restarts."
}

# ---- ONNX Runtime (runs the MediaPipe and UmeTrack models), downloaded on the Frame (never shipped in our repo).
ORT_VERSION=1.23.1
ORT_DIR="$ROOT/onnxruntime"
NCNN_DIR="$ROOT/ncnn"   # ncnn (BSD-3): the tracking network's image backbone (umetrack_backbone), installer/build_ncnn.sh
MODELS_DIR="$ROOT/models"
NUGET_SHA256=e04551ecddfd42e1922c8cb916f5faf2c229ae5edfe2fe883cc1193c52e16a28

fetch_onnxruntime() {
    command -v curl >/dev/null || { say "curl missing: the model backends can't be built"; return 0; }
    if [ ! -f "$ORT_DIR/lib/libonnxruntime.so" ] || [ "$(cat "$ORT_DIR/VERSION" 2>/dev/null)" != "$ORT_VERSION" ]; then
        say "Downloading ONNX Runtime $ORT_VERSION (aarch64)"
        local tmp; tmp=$(mktemp -d)
        local tgz="onnxruntime-linux-aarch64-$ORT_VERSION"
        if curl -fsSL -o "$tmp/ort.tgz" "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/$tgz.tgz" &&
           tar -xzf "$tmp/ort.tgz" -C "$tmp" && [ -d "$tmp/$tgz/lib" ]; then
            rm -rf "$ORT_DIR"; mkdir -p "$ORT_DIR"
            cp -r "$tmp/$tgz/include" "$tmp/$tgz/lib" "$ORT_DIR/"
        else
            say "GitHub download failed; trying the NuGet package (larger)"
            curl -fsSL -o "$tmp/ort.nupkg" \
                "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ORT_VERSION/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg" ||
                { rm -rf "$tmp"; say "ONNX Runtime download failed: model backends not built"; return 0; }
            echo "$NUGET_SHA256  $tmp/ort.nupkg" | sha256sum -c --quiet || { rm -rf "$tmp"; die "ONNX Runtime package checksum mismatch"; }
            rm -rf "$ORT_DIR"; mkdir -p "$ORT_DIR/include" "$ORT_DIR/lib"
            python3 - "$tmp/ort.nupkg" "$ORT_DIR" <<'PY'
import sys, zipfile, os
z = zipfile.ZipFile(sys.argv[1]); out = sys.argv[2]
for n in z.namelist():
    if n.startswith("build/native/include/") and not n.endswith("/"):
        open(os.path.join(out, "include", os.path.basename(n)), "wb").write(z.read(n))
    if n.startswith("runtimes/linux-arm64/native/") and not n.endswith("/"):
        open(os.path.join(out, "lib", os.path.basename(n)), "wb").write(z.read(n))
PY
            ln -sf libonnxruntime.so "$ORT_DIR/lib/libonnxruntime.so.1"
        fi
        echo "$ORT_VERSION" > "$ORT_DIR/VERSION"
        rm -rf "$tmp"
    fi
}

# set_conf <key> <value> [file]: change the key's (uncommented) lines in handtracking.conf (or the file given),
# or add it at the end.
set_conf() {
    local f="${3:-$CONF/handtracking.conf}"
    if grep -qE "^[[:space:]]*$1[[:space:]]*=" "$f"; then
        sed -i -E "s|^([[:space:]]*)$1[[:space:]]*=.*|\1$1 = $2|" "$f"
    else
        printf '%s = %s\n' "$1" "$2" >> "$f"
    fi
}

restart_steamvr() {
    say "Restarting SteamVR on the Frame..."
    systemctl --user restart steamvr.service || say "Couldn't restart steamvr.service; restart SteamVR yourself."
}

# ---- Building the tracking models here, without a PC (2026-12-08: a user has no PC). The PC installer normally builds
# them (fht_install.py: same scripts, same pinned packages); this does the same on the Frame: uv (a standalone Python
# manager), Python 3.12 and requirements.txt's exact packages (all have aarch64 Linux wheels), then
#   UmeTrack: tools/umetrack/build_umetrack.py (Meta's public release, CC BY-NC: fetched from Meta's GitHub here)
#   Meta:     docs/meta_runtime/tools/fetch_and_build.py from firmware the user points at (--firmware / --firmware-zip)
# and split_backbone.py, packed like the PC's packages so the install below unpacks them the usual way.
# ~1 GB of downloads the first time (PyTorch is most of it); UmeTrack's took 93 s on Minty's Frame, downloads and
# packages included (2026-12-08). Meta's outputs matched the
# tested build byte for byte; UmeTrack's int8 files differ by rounding only (ONNX vs PyTorch 0.0001 mm). Python
# and packages are kept in
# $MB (removed with the rest by uninstall), downloads in $MBCACHE (kept, so a retry is quick; removed by --purge).
UV_VERSION=0.11.32   # keep in step with .github/workflows/release.yml
MB="$ROOT/modelbuild"
MBCACHE="$HOME/.cache/fht-modelbuild"

model_python() {
    local uv="$MB/bin/uv" arch
    export UV_CACHE_DIR="$MBCACHE/uv" UV_PYTHON_INSTALL_DIR="$MB/python"
    if [ ! -x "$uv" ]; then
        arch=$(uname -m)
        local name="uv-$arch-unknown-linux-gnu.tar.gz" url="https://github.com/astral-sh/uv/releases/download/$UV_VERSION"
        say "Getting uv $UV_VERSION (sets up Python for the model build)"
        mkdir -p "$MB/bin" "$MBCACHE"
        curl -fsSL -o "$MBCACHE/$name" "$url/$name" && curl -fsSL -o "$MBCACHE/$name.sha256" "$url/$name.sha256" \
            || die "Couldn't download uv from GitHub"
        (cd "$MBCACHE" && sha256sum -c "$name.sha256" >/dev/null) || die "uv download didn't match its checksum"
        tar -xzf "$MBCACHE/$name" -C "$MB/bin" --strip-components=1 || die "Couldn't unpack uv"
    fi
    if ! "$MB/venv/bin/python" -c pass 2>/dev/null; then  # none yet, or the Python under it is gone (UmeFrame #38)
        say "Setting up Python 3.12 for the model build (first time only)"
        "$uv" venv --quiet --clear --python 3.12 "$MB/venv" || die "Couldn't set up Python (uv venv failed; see above)"
    fi
    "$MB/venv/bin/python" -c 'import torch' 2>/dev/null ||
        say "Installing the model-build packages: PyTorch (CPU), onnx, onnxruntime and a few more (~1 GB, first time only)"
    "$uv" pip install --quiet --python "$MB/venv/bin/python" --torch-backend cpu -r "$SRC/requirements.txt" ||
        die "Installing the Python packages failed (see above)"
    PY="$MB/venv/bin/python"
}

pack_stage() {  # pack_stage <stage dir> <out.tar.gz>: like the PC installer's packages (BUILT left out)
    "$PY" "$SRC/tools/umetrack/split_backbone.py" "$1" ||
        say "Couldn't split off the image backbones (see above): those networks will run in ONNX Runtime alone (slower)"
    tar -czf "$2" -C "$1" --exclude=BUILT . || die "Couldn't pack the models in $1"
}

build_models_here() {  # build_models_here umetrack|meta: sets ume_tar (and meta_tar)
    say "Building the models on the Frame (a few minutes: UmeTrack's ~1.5, with Meta's ~2.5, downloads included)."
    [ -f "$SRC/requirements.txt" ] && [ -f "$SRC/tools/umetrack/build_umetrack.py" ] ||
        die "This package has no model build scripts (an older release?): build the models with the PC installer"
    command -v curl >/dev/null || die "curl is needed to build the models here"
    model_python
    say "Building UmeTrack's models from Meta's public UmeTrack release (downloads ~105 MB the first time; a few minutes)"
    rm -rf "$MBCACHE/umetrack-stage"
    "$PY" "$SRC/tools/umetrack/build_umetrack.py" --work "$MBCACHE/umetrack-build" --stage "$MBCACHE/umetrack-stage" &&
        [ -f "$MBCACHE/umetrack-stage/umetrack_1view_int8.onnx" ] ||
        die "Building UmeTrack's models failed (see above). Downloads are kept in $MBCACHE, so a retry is quicker."
    pack_stage "$MBCACHE/umetrack-stage" "$MBCACHE/fht-umetrack-models.tar.gz"
    ume_tar="$MBCACHE/fht-umetrack-models.tar.gz"
    if [ "$1" = meta ]; then
        [ ${#firmware_args[@]} -gt 0 ] ||
            die "Meta's models need your Quest 3 firmware: --firmware <your archive's base URL> or --firmware-zip <zip>"
        say "Building Meta's models from your firmware (a few minutes; Meta's weights stay on this Frame)"
        rm -rf "$MBCACHE/meta-stage"
        PYTHONWARNINGS=ignore "$PY" "$SRC/docs/meta_runtime/tools/fetch_and_build.py" "${firmware_args[@]}" \
            --out "$MBCACHE/meta-build" --stage "$MBCACHE/meta-stage" &&
            [ -f "$MBCACHE/meta-stage/fwdpe_1view_int8.onnx" ] ||
            die "Building Meta's models failed (see above). Downloads are kept in $MBCACHE, so a retry is quicker."
        pack_stage "$MBCACHE/meta-stage" "$MBCACHE/fht-meta-models.tar.gz"
        chmod 600 "$MBCACHE/fht-meta-models.tar.gz"
        meta_tar="$MBCACHE/fht-meta-models.tar.gz"
    fi
    "$MB/bin/uv" cache clean --quiet 2>/dev/null || true  # the downloaded wheels (~1 GB): installed already
    say "Models built on the Frame"
}

cmd=${1:-}
case "$cmd" in
install|install-prebuilt)
    prebuilt=0; [ "$cmd" = install-prebuilt ] && prebuilt=1
    tarball=${2:-}; [ -f "$tarball" ] || die "usage: $0 $cmd <$([ $prebuilt = 1 ] && echo fht-frame || echo source).tar.gz> [--restart-steamvr] [--models umetrack|meta] [--meta-models <tar.gz>] [--umetrack-models <tar.gz>]"
    restart=0; models=""; meta_tar=""; ume_tar=""; camtap=ask; hand_glb=""; hand_model=""; build_models=""
    firmware_args=()
    shift 2
    while [ $# -gt 0 ]; do
        case "$1" in
            --restart-steamvr) restart=1 ;;
            --camtap) camtap=yes ;;
            --no-camtap) camtap=no ;;
            --models) models=${2:-}; shift ;;
            --meta-models) meta_tar=${2:-}; shift ;;
            --umetrack-models) ume_tar=${2:-}; shift ;;
            --hand-glb) hand_glb=${2:-}; shift ;;
            --hand-model) hand_model=${2:-}; shift ;;
            --build-models) build_models=${2:-}; shift ;;
            --firmware) firmware_args+=(--archive "${2:-}"); shift ;;
            --firmware-zip) firmware_args+=(--zip "${2:-}"); shift ;;
            *) die "unknown option: $1" ;;
        esac
        shift
    done
    case "$models" in ""|umetrack|meta) ;; *) die "--models must be umetrack or meta" ;; esac
    case "$build_models" in ""|umetrack|meta) ;; *) die "--build-models must be umetrack or meta" ;; esac
    [ -z "$build_models" ] || [ -n "$models" ] || models=$build_models
    [ -z "$meta_tar" ] || [ -f "$meta_tar" ] || die "Meta models package not found: $meta_tar"
    [ -z "$ume_tar" ] || [ -f "$ume_tar" ] || die "UmeTrack models package not found: $ume_tar"
    [ -z "$hand_glb" ] || [ -f "$hand_glb" ] || die "Hand model not found: $hand_glb"
    case "$hand_model" in ""|*[!A-Za-z0-9_.-]*) [ -z "$hand_model" ] || die "--hand-model: letters, digits, _ . - only" ;; esac
    if [ $prebuilt = 1 ]; then
        # Release bundle: fht-frame/{VERSION, build/ (programs + driver), src/ (models, configs, scripts), onnxruntime/}
        say "Unpacking the release bundle"
        bundle="$ROOT/.bundle"; rm -rf "$bundle"; mkdir -p "$bundle"; tar -xzf "$tarball" -C "$bundle"
        B="$bundle/fht-frame"
        [ -f "$B/build/fht/driver.vrdrivermanifest" ] || die "Not a Frame release bundle: $tarball"
        [ "$(uname -m)" = aarch64 ] || say "Note: this bundle is for the Frame (aarch64), this machine is $(uname -m)"
        rm -rf "$SRC"; mkdir -p "$SRC"; cp -r "$B/src/." "$SRC/"
        if [ -d "$B/onnxruntime/lib" ]; then rm -rf "$ORT_DIR"; mkdir -p "$ORT_DIR"; cp -r "$B/onnxruntime/lib" "$ORT_DIR/"; fi
        if [ -d "$B/ncnn" ]; then rm -rf "$NCNN_DIR"; cp -r "$B/ncnn" "$NCNN_DIR"; fi  # ncnn2int8 (the library is built in)
        BUILD="$B/build"
        if [ -d "$B/licenses" ]; then rm -rf "$ROOT/licenses"; mkdir -p "$ROOT"; cp -r "$B/licenses" "$ROOT/"; fi
        say "Release $(cat "$B/VERSION" 2>/dev/null || echo '?')"
    else
        command -v cmake >/dev/null && command -v g++ >/dev/null || die "cmake and g++ are needed on the Frame"
        say "Unpacking source to $SRC"
        rm -rf "$SRC"; mkdir -p "$SRC"; tar --warning=no-unknown-keyword -xzf "$tarball" -C "$SRC"  # no notes about Windows tar's file flags
        fetch_onnxruntime
        # Without ncnn the tracker still works: it runs the whole network in ONNX Runtime.
        say "ncnn: $NCNN_DIR (built once per ncnn version, ~3 minutes)"
        bash "$SRC/installer/build_ncnn.sh" "$NCNN_DIR" || say "Couldn't build ncnn: the tracker will run the whole network in ONNX Runtime"
    fi
    # No PC: build the models here (--build-models), or offer it when this Frame has none and someone is at the keyboard
    # running this by hand (the PC installer always passes --camtap / --no-camtap and --models, so it's never asked).
    if [ -z "$build_models" ] && [ -z "$ume_tar" ] && [ -z "$meta_tar" ] && [ -t 0 ] && [ "$camtap" = ask ] &&
        [ -z "$models" ] &&
        ! ls "$MODELS_DIR"/umetrack/*_1view_int8.onnx >/dev/null 2>&1; then
        say "This Frame has no UmeTrack or Meta models yet."
        say "UmeTrack's models can be built here: a couple of minutes and ~1 GB of downloads the first time."
        say "(Meta's: run again with --build-models meta --firmware <your archive's base URL>.)"
        read -r -p "[fht] Build UmeTrack's models on the Frame now? Hand tracking needs them. [Y/n] " a || a=n
        case "${a:-y}" in [yY]*) build_models=umetrack; [ -n "$models" ] || models=umetrack ;; esac
    fi
    # Meta's models from before 1.3.0 have no desk keyboard, and updates keep them: offer to build them again. Built in
    # a subshell: if it fails, the install goes on with the models that are here.
    keyboard_offer=0
    if [ -z "$build_models$ume_tar$meta_tar$models" ] && [ -t 0 ] && [ "$camtap" = ask ] && [ ${#firmware_args[@]} -eq 0 ] &&
        [ -f "$MODELS_DIR/umetrack/fwdpe_1view_int8.onnx" ] && ! ls "$MODELS_DIR"/umetrack/skb_v*.onnx >/dev/null 2>&1; then
        keyboard_offer=1
        say "New: a keyboard and touchpad on your desk. Your Meta models are from before it came in."
        say "To add it, give your firmware archive's base URL and they're built again (a few minutes, ~1 GB the first time)."
        read -r -p "[fht] Firmware archive base URL (Enter: skip): " a || a=""
        case "$a" in
            "") ;;
            http://*.zip|https://*.zip) say "That's a single file: use --build-models meta --firmware-zip <zip> for those. Skipped." ;;
            http://*|https://*)
                firmware_args=(--archive "$a")
                if (build_models_here meta); then
                    ume_tar="$MBCACHE/fht-umetrack-models.tar.gz"; meta_tar="$MBCACHE/fht-meta-models.tar.gz"
                else say "The desk keyboard wasn't added (see above). Going on with the models you have."; fi ;;
            *) say "That isn't a web address (https://...). Skipped." ;;
        esac
    fi
    [ -z "$build_models" ] || build_models_here "$build_models"

    mkdir -p "$MODELS_DIR"
    rm -f "$MODELS_DIR"/umetrack/emm_v1*.onnx  # Meta's motion model (EMM), from older installs: no longer used
    if [ -d "$SRC/third_party/mediapipe" ]; then  # MediaPipe models ship with the source (Apache-2.0)
        mkdir -p "$MODELS_DIR/mediapipe"
        cp "$SRC"/third_party/mediapipe/*.onnx "$SRC/third_party/mediapipe/LICENSE" "$MODELS_DIR/mediapipe/"
        cp "$SRC"/third_party/mediapipe/*.ncnn.param "$SRC"/third_party/mediapipe/*.ncnn.bin "$MODELS_DIR/mediapipe/" 2>/dev/null || true
    fi
    if ls "$SRC"/third_party/umetrack/*.onnx >/dev/null 2>&1; then  # UmeTrack (Meta, CC BY-NC 4.0)
        mkdir -p "$MODELS_DIR/umetrack"
        cp "$SRC"/third_party/umetrack/*.onnx "$SRC/third_party/umetrack/LICENSE" "$MODELS_DIR/umetrack/" 2>/dev/null || true
        # its own name, so it doesn't replace Meta's hand_model.json
        if [ -f "$SRC/third_party/umetrack/hand_model.json" ]; then
            cp "$SRC/third_party/umetrack/hand_model.json" "$MODELS_DIR/umetrack/umetrack_hand_model.json"
        fi
    fi
    if [ -n "$ume_tar" ]; then  # UmeTrack's models, built on the PC from Meta's public release (CC BY-NC 4.0)
        mkdir -p "$MODELS_DIR/umetrack"
        tar -xzf "$ume_tar" -C "$MODELS_DIR/umetrack" || die "Couldn't unpack $ume_tar"
        rm -f "$ume_tar"
        say "UmeTrack's models installed in $MODELS_DIR/umetrack"
    fi

    if [ -n "$meta_tar" ]; then  # Meta's models, built on the PC from firmware the user chose (private: Meta's weights)
        mkdir -p "$MODELS_DIR/umetrack"
        tar -xzf "$meta_tar" -C "$MODELS_DIR/umetrack" || die "Couldn't unpack $meta_tar"
        chmod 600 "$MODELS_DIR"/umetrack/fwdpe_*.onnx "$MODELS_DIR"/umetrack/fwdpe_backbone.* "$MODELS_DIR"/umetrack/det_v81*.onnx \
            "$MODELS_DIR"/umetrack/det_v81_backbone.* "$MODELS_DIR"/umetrack/mg_v32*.onnx \
            "$MODELS_DIR"/umetrack/stp_v*.onnx "$MODELS_DIR"/umetrack/skb_v*.onnx \
            2>/dev/null || true
        rm -f "$meta_tar"
        say "Meta's models installed in $MODELS_DIR/umetrack"
    fi

    if [ "$models" = meta ]; then  # check before building, so a missing model stops the install early
        ls "$MODELS_DIR"/umetrack/fwdpe_1view_int8.onnx "$MODELS_DIR"/umetrack/fwdpe_2view_int8.onnx \
            "$MODELS_DIR"/umetrack/fwdpe_scale_int8.onnx >/dev/null 2>&1 ||
            die "Meta's models aren't installed in $MODELS_DIR/umetrack (build them on the PC: the release installer, or install_frame.ps1 -Models meta)"
    fi

    if [ $prebuilt = 0 ]; then
    say "Building (this takes a minute on the Frame)"
    # The Frame's own SteamVR header only if it has pose components (the laser on /pose/tip); the one shipped with
    # hellovr is older and built a driver without them (2026-12-01). Otherwise CMake downloads a current one. Always
    # passed, so an older choice left in the build's CMake cache doesn't stick.
    hdr_arg=(-DOPENVR_INCLUDE_DIR=)
    grep -q CreatePoseComponent "$HEADERS/openvr_driver.h" 2>/dev/null && hdr_arg=(-DOPENVR_INCLUDE_DIR="$HEADERS")
    cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DFHT_ONNXRUNTIME_DIR="$ORT_DIR" -DFHT_NCNN_DIR="$NCNN_DIR" "${hdr_arg[@]}" | grep -i "model backends" || true
    # A failed build must stop here: otherwise the previous programs would be installed again as if new.
    if ! cmake --build "$BUILD" -j"$(nproc)" > "$BUILD/build.log" 2>&1; then
        grep -E "error|warning" "$BUILD/build.log" || true
        die "Build failed (see above, full log: $BUILD/build.log); nothing was installed"
    fi
    grep -E "warning" "$BUILD/build.log" || true
    [ -f "$BUILD/fht/driver.vrdrivermanifest" ] || die "Build failed (no driver produced)"
    "$BUILD/fht_tests" >/dev/null || die "Unit tests failed on the Frame"
    say "Build OK, tests passed"
    fi

    # The 8-bit image backbone for ncnn (umetrack_backbone = ncnn_int8): made here from the float one the PC split off
    # (tools/umetrack/split_backbone.py) and the int8 model's scales (.table). Remade on every install (a second).
    for t in "$MODELS_DIR"/umetrack/*_backbone.table; do
        [ -f "$t" ] && [ -x "$NCNN_DIR/bin/ncnn2int8" ] || continue
        b=${t%.table}
        if "$NCNN_DIR/bin/ncnn2int8" "$b.ncnn.param" "$b.ncnn.bin" "${b}_int8.ncnn.param" "${b}_int8.ncnn.bin" "$t" >/dev/null 2>&1; then
            chmod --reference="$b.ncnn.bin" "${b}_int8.ncnn.param" "${b}_int8.ncnn.bin"
            say "8-bit image backbone: $(basename "$b")_int8"
        else
            say "Couldn't make $(basename "$b")_int8: the tracker will run that network whole in ONNX Runtime"
        fi
    done
    # Meta's models installed before ncnn came in (2026-12-06) have no split backbone, and an update that doesn't send
    # them again (the source installer without -Models, the release installer's "Keep") never makes one: they then run
    # whole in ONNX Runtime, about 3x slower to find hands. The PC installers offer to fix it; say so here too, for any
    # other way in. (UmeTrack's are split by the release installer every time.)
    if ls "$MODELS_DIR"/umetrack/fwdpe_*.onnx >/dev/null 2>&1 && [ ! -f "$MODELS_DIR/umetrack/fwdpe_backbone.table" ]; then
        say "Note: Meta's models here have no ncnn copy, so they run the slower way (ONNX Runtime alone). Install again"
        say "      with them to add it (release installer: pick Meta's models; source installer: -Models meta)."
    fi

    mkdir -p "$ROOT/driver" "$ROOT/bin"
    rm -rf "$DRIVER"; cp -r "$BUILD/fht" "$DRIVER"
    if [ -f "$BUILD/fht_trackers/driver.vrdrivermanifest" ]; then
        rm -rf "$TRACKERS_DRIVER"; cp -r "$BUILD/fht_trackers" "$TRACKERS_DRIVER"
    fi
    cp "$BUILD/fht_fakehand" "$BUILD/fht_calib_show" "$ROOT/bin/"
    for t in fht_mediapipe_offline fht_umetrack_bench fht_umetrack_check fht_clip_replay fht_vrsetting; do
        [ -f "$BUILD/$t" ] && cp "$BUILD/$t" "$ROOT/bin/"
    done
    if [ -f "$BUILD/fht_camtest" ]; then
        # fht_handview runs whenever SteamVR does (the driver starts it), so it and the libopenvr_api.so it has loaded
        # are copied to a temp name and renamed into place: copying over them fails ("Text file busy") or breaks the
        # running copy. Then the running one is stopped and the driver starts the new one within a second or two.
        for f in fht_camtest libopenvr_api.so fht_handview; do
            [ -f "$BUILD/$f" ] && cp "$BUILD/$f" "$ROOT/bin/.$f.new" && mv -f "$ROOT/bin/.$f.new" "$ROOT/bin/$f"
        done
        pkill -x fht_handview 2>/dev/null && say "Restarted the hand model (fht_handview)" || true
    fi
    if [ -f "$BUILD/libfht_camtap.so" ]; then
        mkdir -p "$ROOT/lib"
        # Copy to a temp name and rename, so a running XRService keeps its mapped copy intact.
        cp "$BUILD/libfht_camtap.so" "$ROOT/lib/.libfht_camtap.so.new" && mv -f "$ROOT/lib/.libfht_camtap.so.new" "$CAMTAP_LIB"
        cp "$BUILD/fht_camtap_dump" "$ROOT/bin/"
    fi
    if [ -f "$BUILD/fht-trackerd" ]; then
        # Rename into place so a running daemon keeps its copy; the service picks up the new one on restart.
        if [ -f "$SRC/third_party/symspell/words_en.txt" ]; then  # the surface keyboard's autocorrect list
            rm -rf "$ROOT/share/autocorrect"; mkdir -p "$ROOT/share"; cp -r "$SRC/third_party/symspell" "$ROOT/share/autocorrect"
        fi
        if [ -d "$SRC/third_party/swipe_typing" ]; then  # ...and its model for swiped words
            rm -rf "$ROOT/share/swipe_typing"; mkdir -p "$ROOT/share"; cp -r "$SRC/third_party/swipe_typing" "$ROOT/share/"
        fi
        cp "$BUILD/fht-trackerd" "$ROOT/bin/.fht-trackerd.new" && mv -f "$ROOT/bin/.fht-trackerd.new" "$ROOT/bin/fht-trackerd"
        mkdir -p "$HOME/.config/systemd/user"
        cp "$SRC/installer/systemd/fht-trackerd.service" "$HOME/.config/systemd/user/"
        systemctl --user daemon-reload 2>/dev/null || true
        # Start with the headset from now on (disarm with enabled = 0 in handtracking.conf, or
        # systemctl --user disable --now fht-trackerd to stop it starting).
        if [ $services = 0 ]; then  # what enable does, by hand: a restart of the headset then starts it
            mkdir -p "$HOME/.config/systemd/user/default.target.wants"
            ln -sfn ../fht-trackerd.service "$HOME/.config/systemd/user/default.target.wants/fht-trackerd.service"
        else
            systemctl --user enable fht-trackerd 2>/dev/null || say "Couldn't enable fht-trackerd; start it yourself"
        fi
        if [ $services = 0 ]; then :
        elif systemctl --user is-active --quiet fht-trackerd 2>/dev/null; then
            systemctl --user restart fht-trackerd && say "Restarted fht-trackerd"
        else
            systemctl --user start fht-trackerd && say "Started fht-trackerd (it now starts with the headset)"
        fi
    fi
    if [ -f "$BUILD/fht_settings" ]; then
        # The standalone UmeFrame app opens when wanted (it opens as a window in the SteamVR dashboard and quits with its
        # Close button), listed with the system's apps. Earlier versions ran it as a service with SteamVR: removed.
        if [ -f "$HOME/.config/systemd/user/fht-settings.service" ]; then
            systemctl --user disable --now fht-settings 2>/dev/null || true
            rm -f "$HOME/.config/systemd/user/fht-settings.service"
            systemctl --user daemon-reload 2>/dev/null || true
        fi
        cp "$BUILD/fht_settings" "$ROOT/bin/.fht_settings.new" && mv -f "$ROOT/bin/.fht_settings.new" "$ROOT/bin/fht_settings"
        mkdir -p "$ROOT/share"; rm -rf "$ROOT/share/fht_settings"; cp -r "$BUILD/fht_settings_assets" "$ROOT/share/fht_settings"
        mkdir -p "$HOME/.local/share/applications"
        cat > "$HOME/.local/share/applications/fht-settings.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=UmeFrame
Comment=Hand tracking settings (opens in the SteamVR dashboard)
Exec=$ROOT/bin/fht_settings
Icon=$ROOT/share/fht_settings/icon.png
Terminal=false
Categories=Settings;
DESKTOP
        say "Standalone settings app: UmeFrame in your apps (or run $ROOT/bin/fht_settings)"
    fi
    if [ -f "$SRC/tools/frame_cams.sh" ]; then
        for t in frame_cams.sh fast_hands.sh camera_switch.sh frame_cam4_test.sh frame_calib_probe.sh record_clip.sh; do
            [ -f "$SRC/tools/$t" ] && install -m 755 "$SRC/tools/$t" "$ROOT/bin/$t"
        done
    fi

    mkdir -p "$CONF"
    [ -f "$CONF/driver.txt" ] || cp "$SRC/drivers/steamvr/driver.example.txt" "$CONF/driver.txt"
    # Old defaults copied from an earlier example: brought up to date when still at exactly that value.
    # update_default <key> <old> <new> <why>
    update_default() {
        local re="^([[:space:]]*$1[[:space:]]*=[[:space:]]*)$2[[:space:]]*\$"
        if grep -qE "$re" "$CONF/driver.txt"; then
            sed -i -E "s/$re/\\1$3/" "$CONF/driver.txt"
            say "driver.txt: $1 $2 -> $3 (the old default; $4)"
        fi
    }
    # 2026-12-06: with 4000, a controller held still in a game flipped to the hand.
    update_default controller_rest_no_hand_ms 4000 0 "a controller held still now stays held"
    # 2026-12-06: resting no longer releases a controller by itself, so the look for the hand can start sooner.
    update_default controller_rest_ms 750 400 "hands take over sooner after a controller is put down"
    [ -f "$CONF/handtracking.conf" ] || cp "$SRC/config/handtracking.example.conf" "$CONF/handtracking.conf"
    # idle_search_ms = 200 (an older example's value) overrode the tracker's own choice (100 ms with ncnn, 200
    # without, 2026-12-06): commented out, so the tracker picks.
    re_idle='^([[:space:]]*)(idle_search_ms[[:space:]]*=[[:space:]]*200[[:space:]]*)$'
    if grep -qE "$re_idle" "$CONF/handtracking.conf"; then
        sed -i -E "s/$re_idle/\\1# \\2  (old default; the tracker now picks 100 ms with ncnn, 200 without)/" "$CONF/handtracking.conf"
        say "handtracking.conf: idle_search_ms = 200 (the old default) commented out; the tracker picks 100 or 200 ms"
    fi
    # umetrack_doubt_unc = 0.017 (the default up to 1.2.0) is too strict for Meta's models: hands lying flat on a desk, at the
    # desk keyboard, went unsure every few seconds. auto = the right limit for the models in use (2026-12-20).
    re_doubt='^([[:space:]]*umetrack_doubt_unc[[:space:]]*=[[:space:]]*)0\.017[[:space:]]*$'
    if grep -qE "$re_doubt" "$CONF/handtracking.conf"; then
        sed -i -E "s/$re_doubt/\\1auto/" "$CONF/handtracking.conf"
        say "handtracking.conf: umetrack_doubt_unc 0.017 -> auto (the old default; hands flat on a desk stay tracked)"
    fi
    # bfr_compat: removed 2026-12-07 (fixed upstream in Steam Link and Babble Frame Runtime): commented out.
    re_bfr='^([[:space:]]*)(bfr_compat[[:space:]]*=.*)$'
    if [ -f "$CONF/driver.txt" ] && grep -qE "$re_bfr" "$CONF/driver.txt"; then
        sed -i -E "s/$re_bfr/\\1# \\2  (removed: fixed in Steam Link and Babble Frame Runtime)/" "$CONF/driver.txt"
        say "driver.txt: bfr_compat commented out (no longer needed: fixed upstream)"
    fi
    # Settings added by updates since a file was made: added to it at their defaults, with their comments, so
    # they can be tuned (values already there are kept; see installer/conf_merge.py).
    for pair in "drivers/steamvr/driver.example.txt:driver.txt" "config/handtracking.example.conf:handtracking.conf"; do
        ex="$SRC/${pair%%:*}"; f="$CONF/${pair##*:}"
        [ -f "$SRC/installer/conf_merge.py" ] && [ -f "$ex" ] && [ -f "$f" ] || continue
        if out=$(python3 -I "$SRC/installer/conf_merge.py" "$ex" "$f" 2>&1); then
            if [ -n "$out" ]; then say "$out"; fi
        else
            say "${pair##*:}: couldn't add new settings ($out); it works as it is"
        fi
    done
    say "Config: $CONF (existing files kept)"
    if [ -n "$hand_glb" ]; then  # the user's own model (e.g. from their copy of The Lab): stays on this headset
        mkdir -p "$CONF/hands"
        install -m 600 "$hand_glb" "$CONF/hands/$(basename "$hand_glb")" && rm -f "$hand_glb"
        say "Hand model file: $CONF/hands/$(basename "$hand_glb")"
    fi
    if [ -n "$hand_model" ]; then
        set_conf hand_model "$hand_model" "$CONF/driver.txt"
        say "Hand model: $hand_model (hand_model in driver.txt; applies live)"
    fi
    if [ -n "$models" ]; then
        ume="$MODELS_DIR/umetrack"
        if [ "$models" = meta ]; then
            set_conf backend umetrack
            set_conf umetrack_model meta_int8
            say "Tracking models: Meta's (backend = umetrack, umetrack_model = meta_int8)"
            ls "$ume"/umetrack_1view_int8.onnx >/dev/null 2>&1 && say "  (UmeTrack is installed too: used if Meta's don't start)"
        else
            ls "$ume"/umetrack_1view_int8.onnx >/dev/null 2>&1 && { [ -f "$ume/umetrack_hand_model.json" ] || [ -f "$ume/hand_model.json" ]; } ||
                say "Note: UmeTrack's models aren't in $ume yet (the release installer builds them; or third_party/umetrack/README.md)"
            set_conf backend umetrack
            set_conf umetrack_model int8
            say "Tracking models: UmeTrack (backend = umetrack, umetrack_model = int8)"
        fi
    fi

    # The camera tap (docs/CAMTAP.md): hand tracking gets its camera frames through it. It loads into SteamVR's
    # camera service, so it's the user's call: asked here (Enter = yes), or --camtap / --no-camtap.
    if [ -f "$DROPIN" ]; then
        if grep -qs libfht_camtap.so /proc/[0-9]*/maps; then say "Camera tap: already on"
        else say "Camera tap: set up, and on once SteamVR restarts"; fi
    else
        ans=""
        case "$camtap" in
            yes) ans=y ;;
            no) ans=n ;;
            *) if [ -t 0 ]; then
                   printf '[fht] Hand tracking reads the cameras through a small hook (camtap) in SteamVR'"'"'s camera service.\n'
                   printf '      It only watches the camera frames and changes nothing (docs/CAMTAP.md); undo any time with\n'
                   printf '      bash %s camtap-off --restart-steamvr\n' "$0"
                   read -r -p "[fht] Turn the camera tap on now? [Y/n] " ans
                   ans=${ans:-y}
               fi ;;
        esac
        case "$ans" in
            [Yy]*) camtap_on ;;
            *) say "Camera tap left off: hand tracking gets no camera frames until you run: bash $0 camtap-on --restart-steamvr" ;;
        esac
    fi

    register adddriver
    [ -f "$TRACKERS_DRIVER/driver.vrdrivermanifest" ] && register adddriver "$TRACKERS_DRIVER"
    [ $prebuilt = 1 ] && rm -rf "$ROOT/.bundle"
    say "Installed. Driver: $DRIVER"
    say "Test: $ROOT/bin/fht_fakehand 127.0.0.1 --mode dashboard"
    ls "$MODELS_DIR"/umetrack/*_1view*.onnx >/dev/null 2>&1 ||
        say "NO HAND MODELS INSTALLED: hand tracking won't work yet. Run this again with --build-models umetrack at the end."
    if [ $keyboard_offer = 1 ] && ! ls "$MODELS_DIR"/umetrack/skb_v*.onnx >/dev/null 2>&1; then
        say "The desk keyboard isn't there yet. To add it later: run this again with --build-models meta --firmware <your archive's base URL>."
    fi
    if [ $services = 0 ]; then
        say "ALMOST DONE: restart your headset to start hand tracking (a full restart, not sleep)."
    elif [ "$restart" = 1 ]; then restart_steamvr
    else say "Restart SteamVR on the Frame to load the driver."; fi
    ;;
clock-off)
    # Removes the CPU-clock helper an earlier version installed with clock-on (no longer used).
    sudo systemctl disable --now fht-cpu-clock.service 2>/dev/null || true
    sudo rm -f /etc/systemd/system/fht-cpu-clock.service && sudo systemctl daemon-reload
    say "Removed. Reboot to reset the CPU minimum-clock permissions."
    ;;
camtap-on)
    camtap_on
    [ "${2:-}" = "--restart-steamvr" ] && restart_steamvr || true
    ;;
camtap-off)
    camtap_off
    [ "${2:-}" = "--restart-steamvr" ] && restart_steamvr || true
    ;;
tracker-on)
    systemctl --user daemon-reload
    systemctl --user enable --now fht-trackerd && say "fht-trackerd running. Log: journalctl --user -u fht-trackerd -f"
    ;;
tracker-off)
    systemctl --user disable --now fht-trackerd 2>/dev/null || true
    say "fht-trackerd stopped"
    ;;
uninstall)
    systemctl --user disable --now fht-trackerd fht-settings 2>/dev/null || true  # fht-settings: older versions' service
    rm -f "$HOME/.config/systemd/user/fht-trackerd.service" "$HOME/.config/systemd/user/fht-settings.service" \
          "$HOME/.local/share/applications/fht-settings.desktop"
    # Tracking frequency: back to the normal camera mode now, live through camtap (while it still runs), so XRService doesn't
    # stay in it until its next start.
    fifo="/run/user/$(id -u)/fht-camtap.ctl"
    [ -p "$fifo" ] && timeout 2 bash -c 'printf "fast off\n" > "$1"' _ "$fifo" 2>/dev/null || true
    camtap_off
    # And in XRService's settings file, what 1.1.x put there (only our two keys; applies when SteamVR next starts it).
    [ -x "$ROOT/bin/fast_hands.sh" ] && "$ROOT/bin/fast_hands.sh" off --no-restart >/dev/null 2>&1 || true
    register removedriver || true
    [ -f "$TRACKERS_DRIVER/driver.vrdrivermanifest" ] && register removedriver "$TRACKERS_DRIVER" || true
    rm -rf "$ROOT"
    purge=0; rs=0
    for a in "${@:2}"; do
        case "$a" in --purge) purge=1 ;; --restart-steamvr) rs=1 ;; esac
    done
    if [ $purge = 1 ]; then
        rm -rf "$CONF" "$HOME/.cache/fht-install" "$MBCACHE"  # (this script may run from there: bash keeps it open)
        if [ -f "$HOME/.ssh/authorized_keys" ] && grep -q ' frame-hand-tracking$' "$HOME/.ssh/authorized_keys"; then
            grep -v ' frame-hand-tracking$' "$HOME/.ssh/authorized_keys" > "$HOME/.ssh/authorized_keys.fht" || true
            chmod 600 "$HOME/.ssh/authorized_keys.fht" && mv "$HOME/.ssh/authorized_keys.fht" "$HOME/.ssh/authorized_keys"
            say "Removed the installer's SSH key from ~/.ssh/authorized_keys"
        fi
        say "Removed $ROOT and the settings in $CONF"
    else
        say "Removed $ROOT (settings in $CONF kept)"
    fi
    [ $rs = 1 ] && restart_steamvr || true
    ;;
*)
    die "usage: $0 install <source.tar.gz> | install-prebuilt <fht-frame.tar.gz>  [--models umetrack|meta] [--meta-models <tar.gz>] | uninstall | camtap-on | camtap-off | tracker-on | tracker-off | clock-off   [--restart-steamvr]"
    ;;
esac
