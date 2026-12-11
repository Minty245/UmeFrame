#!/usr/bin/env bash
# fast_hands.sh: Fast hands, more camera frames for hand tracking. 60 keeps the controllers (XRService's controller
# mode at a 60 Hz SLAM rate: scene frames every 16.7 ms on the lower cameras plus 30 controller frames); 90 is SLAM
# only (no controller frames, so controllers don't track) for the most hand frames. off = the Frame's normal 30 + 30.
# (45 was dropped 2026-12-09: controller mode ignores that rate; `on 45` still gives 1.1.x's SLAM-only 45.)
#
#   fast_hands.sh set off|60|90|auto   what the settings page runs. Saves the choice (~/.config/frame-hand-tracking/
#                           fast_hands) and switches live through camtap, inside XRService (head tracking keeps going;
#                           camtap applies the saved choice again whenever XRService starts). If camtap can't (camtap
#                           off, or an XRService build it doesn't know), XRService's settings file is used instead and
#                           XRService restarted (head tracking pauses ~10-15 s). Also clears what 1.1.x left in that file.
#                           Auto requires live switching. The tracker uses 60 Hz only while both hands are tracked.
#   fast_hands.sh on [45|60|90]  the settings-file way only (default 90), with a restart of XRService
#   fast_hands.sh off       remove our keys from the settings file and restart XRService
#   fast_hands.sh status    what the file says, and what XRService and the tracker are doing
#   fast_hands.sh log       recent camera / controller lines from XRService and the tracker -> ~/fast_hands_log.txt
#   add --no-restart to on/off to only change the file (it takes effect at XRService's next start), or --steamvr
#   to restart all of SteamVR instead (tried 2026-12-07: SteamVR came back, then XRService restarted on top, so the
#   switch took twice as long)
#
# Only captureSessionSettings.trackingCameras.streamingMode and .slamFrameFPSMode are touched; anything else in the
# file is kept. The first `on` saves the file as it was to ~/.config/frame-hand-tracking/XRServiceSettings.before.json.
set -euo pipefail
F="$HOME/.config/openvr/config/cv/xrservice/XRServiceSettings.json"
STATE="$HOME/.config/frame-hand-tracking/fast_hands"
FIFO="/run/user/$(id -u)/fht-camtap.ctl"
CTLLOG="/run/user/$(id -u)/fht-camtap.ctl.log"
BACKUP="$HOME/.config/frame-hand-tracking/XRServiceSettings.before.json"
LOGS="$HOME/.local/share/Steam/logs"
cmd="${1:-status}"
restart=1
xrs_only=1
rate=90
for a in "${@:2}"; do
    case "$a" in
        --no-restart) restart=0 ;; --steamvr) xrs_only=0 ;; --xrservice-only) xrs_only=1 ;; 45|60|90|off|auto) rate="$a" ;;
        *) echo "unknown option $a"; exit 2 ;;
    esac
done
case "$rate" in 45) FPSMODE=2 ;; 60) FPSMODE=3 ;; *) FPSMODE=4 ;; esac
case "$rate" in 60) STREAMMODE=4 ;; *) STREAMMODE=0 ;; esac  # 60 keeps the controllers

edit() {  # $1 = on | off
    mkdir -p "$(dirname "$BACKUP")"
    [ -f "$F" ] || echo '{}' > "$F"
    [ "$1" = on ] && [ ! -f "$BACKUP" ] && cp "$F" "$BACKUP"
    python3 - "$F" "$1" "$FPSMODE" "$STREAMMODE" <<'EOF'
import json, sys
p, mode, fps_mode, stream_mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = json.load(open(p))
c = d.setdefault("captureSessionSettings", {})
t = c.setdefault("trackingCameras", {})
if mode == "on":
    t["streamingMode"] = stream_mode   # 0 = SLAM only (no controller frames), 4 = with controller frames
    t["slamFrameFPSMode"] = fps_mode   # 2 = 45 a second, 3 = 60, 4 = 90
else:
    t.pop("streamingMode", None)
    t.pop("slamFrameFPSMode", None)
    if not t: c.pop("trackingCameras")
    if not c: d.pop("captureSessionSettings")
d.get("xrSessionSettings", {}).pop("streamingMode", None)  # left over from earlier tests; XRService rejects it
json.dump(d, open(p, "w"), indent=4)
print(json.dumps(d, indent=4))
EOF
}

switch() {  # $1 = on | off. XRService may write its settings file when it quits (it keeps its light-flicker estimate
            # there), so the file is edited after it has quit and before it starts again.
    local pid
    pid="$(pidof XRService || true)"
    if [ "$restart" = 0 ]; then
        edit "$1"; echo "File changed; it applies at XRService's next start"; return
    fi
    if [ "$xrs_only" = 1 ]; then
        if [ -z "$pid" ]; then edit "$1"; echo "XRService isn't running; the change applies when SteamVR starts it"; return; fi
        echo "Restarting XRService (head tracking pauses for several seconds; SteamVR and games keep running)..."
        kill "$pid"
        for _ in $(seq 1 50); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
        edit "$1"
    else
        echo "Restarting SteamVR..."
        systemctl --user stop steamvr.service || true
        for _ in $(seq 1 100); do pidof XRService >/dev/null || break; sleep 0.2; done
        edit "$1"
        systemctl --user start steamvr.service || { echo "Couldn't start steamvr.service: start SteamVR yourself"; return; }
    fi
    for _ in $(seq 1 60); do
        sleep 1
        local now; now="$(pidof XRService || true)"
        if [ -n "$now" ] && [ "$now" != "$pid" ]; then echo "XRService is back (pid $now)"; sleep 4; status; return; fi
    done
    echo "XRService didn't come back within 60 s: restart SteamVR"
}

latest_log() { ls -t "$LOGS"/XRService-*.log 2>/dev/null | head -1; }

status() {
    echo "== choice: $(cat "$STATE" 2>/dev/null || echo 'none saved') (camtap $( [ -p "$FIFO" ] && echo listening || echo 'not listening'))"
    echo "== file: $F"
    python3 -c "import json,sys; t=json.load(open(sys.argv[1])).get('captureSessionSettings',{}).get('trackingCameras',{}); print('   fast hands keys:', {k:t[k] for k in ('streamingMode','slamFrameFPSMode') if k in t} or 'none (normal)')" "$F" 2>/dev/null || echo "   (no file)"
    echo "== XRService: pid $(pidof XRService || echo 'not running'), log $(basename "$(latest_log)")"
    grep -hE "streamingMode|streaming mode|camera FPS|Falling back|invalid setting" "$(latest_log)" 2>/dev/null | tail -4 | sed 's/^/   /'
    echo "== tracker:"
    journalctl --user -u fht-trackerd --since "10 min ago" --no-pager 2>/dev/null | grep -E "fast camera mode|dark frames are back|XRService (dis)?connected" | tail -4 | sed 's/^/   /'
}

live() {  # live <off|60|90>: through camtap; 0 if it switched
    [ -p "$FIFO" ] || return 1
    local before; before=$(wc -l < "$CTLLOG" 2>/dev/null || echo 0)
    timeout 2 bash -c 'printf "%s\n" "$1" > "$2"' _ "fast $1" "$FIFO" || return 1
    for _ in $(seq 1 20); do
        sleep 0.1
        local out; out=$(tail -n +"$((before + 1))" "$CTLLOG" 2>/dev/null || true)
        if grep -q "refused" <<<"$out"; then echo "$out"; return 1; fi
        if grep -q "done in" <<<"$out"; then echo "$out"; return 0; fi
    done
    return 1
}

save_choice() {
    local temp
    temp=$(mktemp "${STATE}.XXXXXX")
    printf '%s\n' "$1" > "$temp" && mv -f -- "$temp" "$STATE"
}

set_choice() (  # set_choice <off|60|90|auto>
    umask 077
    flock -x 9
    if [ "$1" = auto ]; then
        if ! live off; then
            echo "Auto 60 Hz needs live camera switching"
            return 1
        fi
        if [ -f "$F" ] && grep -q '"slamFrameFPSMode"' "$F"; then edit off >/dev/null; fi
        save_choice auto
        echo "Fast hands: Auto 60 Hz"
        return
    fi
    save_choice "$1"
    if live "$1"; then
        # Switched live: what 1.1.x put in XRService's settings file would only come back at its next start (and be
        # switched again by camtap), so it's cleared now, without a restart.
        [ -f "$F" ] && grep -q '"slamFrameFPSMode"' "$F" && edit off >/dev/null
        echo "Fast hands: $1 (switched live)"
        return
    fi
    echo "camtap couldn't switch live (camtap off, or an XRService it doesn't know): using XRService's settings file"
    if [ "$1" = off ]; then switch off; else switch on; fi
) 9>"${STATE}.lock"

case "$cmd" in
    set)
        case "$rate" in off|60|90|auto) ;; *) echo "set off|60|90|auto"; exit 2 ;; esac
        [ $# -ge 2 ] || { echo "set off|60|90|auto"; exit 2; }
        mkdir -p "$(dirname "$STATE")"
        set_choice "$rate" ;;
    on|off) switch "$cmd" ;;
    status) status ;;
    log)
        out="$HOME/fast_hands_log.txt"
        {
            for f in $(ls -t "$LOGS"/XRService-*.log | head -2); do
                echo "===== $f"
                grep -E "streamingMode|streaming mode|camera FPS|camerasToUse|Falling back|Received controller|invalid setting|SLAM.*Hz" "$f" | tail -30
            done
            echo "===== tracker"
            journalctl --user -u fht-trackerd --since "15 min ago" --no-pager | grep -E "fast camera mode|dark frames are back|XRService (dis)?connected"
            echo "===== SteamVR (controllers)"
            grep -E "Controller c[0-9a-f]+: |Driver 'cv' started activation|disconnect" "$LOGS/vrserver.txt" | tail -15
        } > "$out" 2>&1
        echo "saved $out"
        ;;
    *) sed -n '2,10p' "$0"; exit 2 ;;
esac
