#!/usr/bin/env bash
# tools/cdsp_hmx_setup.sh - Build & enable/disable the version-checked UmeFrame HMX
# extension for Steam Frame's dsp_service (never modifies /opt/steamvr).
#
# Usage:
#   sudo bash tools/cdsp_hmx_setup.sh enable   # compile hmx_kernel.c, patch copy, add drop-in, restart dsp_service
#   sudo bash tools/cdsp_hmx_setup.sh disable  # remove drop-in, restart stock dsp_service
#   bash tools/cdsp_hmx_setup.sh status        # show current status
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

STOCK_DIR="/opt/steamvr/drivers/cv/bin/linuxarm64"
STOCK_CDSP="$STOCK_DIR/cdsp_sm8650.mbn"
STOCK_ADSP="$STOCK_DIR/adsp_sm8650.mbn"
EXPECTED_SHA256="4f9fd567eb582c24f1f960a6525fafb0bd75733223ffa7ce8d6541cfd2a62b1c"

OUT_DIR="/var/lib/frame-hand-tracking/cdsp_hmx"
DROPIN_DIR="/etc/systemd/system/dsp_service.service.d"
DROPIN_FILE="$DROPIN_DIR/umeframe-hmx.conf"

cmd="${1:-status}"

case "$cmd" in
  status)
    echo "Stock cdsp_sm8650.mbn SHA256: $(sha256sum "$STOCK_CDSP" | awk '{print $1}')"
    if [ -f "$DROPIN_FILE" ]; then
      echo "UmeFrame HMX drop-in: ENABLED ($DROPIN_FILE)"
    else
      echo "UmeFrame HMX drop-in: DISABLED"
    fi
    echo "dsp_service: $(systemctl is-active dsp_service || true)"
    ;;

  disable)
    rm -f "$DROPIN_FILE"
    rmdir "$DROPIN_DIR" 2>/dev/null || true
    systemctl daemon-reload
    systemctl restart dsp_service
    echo "[cdsp_hmx] Disabled UmeFrame HMX extension; stock dsp_service active."
    ;;

  enable)
    ACTUAL_SHA256="$(sha256sum "$STOCK_CDSP" | awk '{print $1}')"
    if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
      echo "[cdsp_hmx] ERROR: cdsp_sm8650.mbn SHA256 mismatch!"
      echo "  expected: $EXPECTED_SHA256"
      echo "  actual:   $ACTUAL_SHA256"
      echo "  Refusing to patch unknown firmware version."
      exit 1
    fi

    WORK="$(mktemp -d /tmp/fht_hmx_build.XXXXXX)"
    trap 'rm -rf "$WORK"' EXIT

    echo "[cdsp_hmx] Compiling Hexagon v75 HMX kernel..."
    clang --target=hexagon -mv75 -mhvx -mhvx-length=128b -O3 -fno-unroll-loops \
      -ffreestanding -fno-builtin -fno-stack-protector -Wall -Wextra \
      -I "$REPO_DIR/src/cdsp" \
      -c "$REPO_DIR/src/cdsp/hmx_kernel.c" -o "$WORK/hmx_kernel.o"

    ld.lld --oformat=binary \
      -T "$REPO_DIR/src/cdsp/hmx_kernel.ld" -e _hmx_entry \
      -o "$WORK/hmx_kernel.bin" "$WORK/hmx_kernel.o"

    KERNEL_SZ="$(stat -c%s "$WORK/hmx_kernel.bin")"
    # Keep strictly below htid 0 stack top (0x8702c200; 44 KB leaves 4.5 KB stack headroom)
    echo "[cdsp_hmx] Compiled hmx_kernel.bin ($KERNEL_SZ bytes; limit 45056 bytes)"
    if [ "$KERNEL_SZ" -gt 45056 ]; then
      echo "[cdsp_hmx] ERROR: hmx_kernel.bin exceeds 44 KB safe zone below htid 0 stack!"
      exit 1
    fi

    cat << 'EOF' > "$WORK/patch.s"
.globl _p
_p:
  call _hmx_entry
EOF
    cat << 'EOF' > "$WORK/patch.ld"
_hmx_entry = 0x87020000;
SECTIONS { . = 0x870005b8; .text : { *(.text*) } }
EOF
    clang --target=hexagon -mv75 -c "$WORK/patch.s" -o "$WORK/patch.o"
    ld.lld --oformat=binary -T "$WORK/patch.ld" -e _p -o "$WORK/patch.bin" "$WORK/patch.o"

    mkdir -p "$OUT_DIR"
    python3 - "$STOCK_CDSP" "$WORK/patch.bin" "$WORK/hmx_kernel.bin" "$OUT_DIR/cdsp_sm8650.mbn" << 'PY'
import sys
stock, patch_p, kern_p, out_p = sys.argv[1:5]
mbn = bytearray(open(stock, "rb").read())
patch = open(patch_p, "rb").read()
kern = open(kern_p, "rb").read()
assert len(patch) == 4, f"bad patch len {len(patch)}"
# Verify target gap 0x87020000..+len(kern) is 100% zeroed
off = 0x54 + 0x20000
assert all(b == 0 for b in mbn[off:off + len(kern)]), "0x87020000 gap not zero!"
mbn[0x54 + 0x5b8 : 0x54 + 0x5bc] = patch
mbn[off : off + len(kern)] = kern
open(out_p, "wb").write(mbn)
PY
    ln -sf "$STOCK_ADSP" "$OUT_DIR/adsp_sm8650.mbn"
    chmod 755 "$OUT_DIR" "$OUT_DIR/cdsp_sm8650.mbn"

    mkdir -p "$DROPIN_DIR"
    cat << EOF > "$DROPIN_FILE"
[Service]
WorkingDirectory=$OUT_DIR
ExecStart=
ExecStart=$STOCK_DIR/dsp_service
EOF
    systemctl daemon-reload
    systemctl restart dsp_service
    sleep 1
    echo "[cdsp_hmx] Enabled! dsp_service status: $(systemctl is-active dsp_service)"
    ;;

  *)
    echo "Usage: $0 {enable|disable|status}"
    exit 1
    ;;
esac
