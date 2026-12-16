#!/usr/bin/env bash
# camera_switch.sh: switch XRService's tracking cameras live, through camtap (a test; see
# src/camtap/camtap_modeswitch.cpp). No restart: head tracking should keep going.
#
#   (The settings page's Tracking frequency uses the same switch through fast_hands.sh; this is the raw tool.)
#   camera_switch.sh fast [60|90]    60: controller mode at that rate (controllers track); 90: SLAM only
#                                    (controllers don't). Not saved: fast_hands.sh set ... saves it.
#   camera_switch.sh normal          back to scene + controller frames
#   camera_switch.sh status | log    what camtap found / its log
#   camera_switch.sh mode N | rate N | config N   raw values, for testing (config = XRService's configured mode:
#                                    1 Auto lets the controllers pick 4; anything else keeps the mode you set)
FIFO="/run/user/$(id -u)/fht-camtap.ctl"
LOG="/run/user/$(id -u)/fht-camtap.ctl.log"

send() {
    if [ ! -p "$FIFO" ]; then
        echo "camtap isn't listening ($FIFO missing): is camtap on, and has SteamVR restarted since installing?"; exit 1
    fi
    local before; before=$(wc -l < "$LOG" 2>/dev/null || echo 0)
    if ! timeout 2 bash -c 'printf "%s\n" "$1" > "$2"' _ "$*" "$FIFO"; then
        echo "camtap didn't take the command (is XRService running?)"; exit 1
    fi
    sleep 0.5
    tail -n +"$((before + 1))" "$LOG"
}

case "${1:-}" in
enable|disable)
    echo "Not needed any more: camtap always listens; choosing Tracking frequency (settings page or fast_hands.sh set) opts in." ;;
fast) send "fast ${2:-90}" ;;
normal) send normal ;;
mode|rate|config) send "$1 ${2:?value}" ;;
status) send status ;;
log) cat "$LOG" 2>/dev/null || echo "no log yet" ;;
*) sed -n '2,13p' "$0"; exit 1 ;;
esac
