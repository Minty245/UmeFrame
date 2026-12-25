#!/usr/bin/env bash
# End-to-end: fake camtap stream -> fht-trackerd (synthetic backend) -> UDP packets. Usage: run_test.sh <build-dir>
set -euo pipefail
B=$(cd "${1:-build}" && pwd)
SRC=$(cd "$(dirname "$0")/../.." && pwd)
g++ -std=c++17 -O2 -I"$SRC/src" "$SRC/tests/trackerd/fake_camtap.cpp" -o "$B/fake_camtap"
mkdir -p "/run/user/$(id -u)"
OUT=$(mktemp -d)
PORT=27999
printf 'local_driver = 1\npc_driver_port = %s\n' $PORT > "$OUT/test.conf"
python3 - "$PORT" > "$OUT/udp.log" <<'PY' &
import socket, struct, sys, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", int(sys.argv[1]))); s.settimeout(0.5)
n = 0; end = time.time() + 14
while time.time() < end:
    try:
        d, addr = s.recvfrom(4096)
        if d[:4] == b"FHT1":
            n += 1
            # Act like the PC driver over Steam Link: head pose back to the sender, stamped with another clock.
            pc_ns = time.monotonic_ns() - 5000 * 10**9
            for k in range(3):
                s.sendto(struct.pack("<IHHq7fB3x", 0x48544846, 1, 48, pc_ns + k * 11_000_000, 0, 1.6, 0, 1, 0, 0, 0, 1),
                         (addr[0], 27871))
    except socket.timeout:
        pass
print("packets", n)
PY
sleep 0.3
"$B/fht-trackerd" --backend synthetic --config "$OUT/test.conf" --seconds 13 > "$OUT/trackerd.log" 2>&1 &
sleep 0.3
"$B/fake_camtap" 12
wait
cat "$OUT/trackerd.log" "$OUT/udp.log"
n=$(awk '/packets/{print $2}' "$OUT/udp.log")
# 12 s at 33.3 sets/s = ~400 packets; allow slack for start-up.
if [ "$n" -ge 330 ] && grep -q "started with cameras: video0(1056x1024, uncalibrated) video3(1056x1024, uncalibrated) video9(640x480, uncalibrated) video13(640x480, uncalibrated)" "$OUT/trackerd.log" && grep -q "brightness: video0=120 video3=120 video9=120 video13=120" "$OUT/trackerd.log" && grep -q "head poses from SteamVR: [0-9]*/s (PC clock, mapped (offset +5000.0 s)); \(tracking in room space\|some frames without a head pose\)" "$OUT/trackerd.log"; then echo "trackerd test: PASS"; else echo "trackerd test: FAIL"; exit 1; fi
