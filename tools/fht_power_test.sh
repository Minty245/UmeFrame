#!/usr/bin/env bash
# fht_power_test.sh [--secs N] [--settle N] [--warmup N] [--delay N] [--label NAME] [--cores LIST] - a power test on
# the Frame.
#
# Measures the battery draw in three states:
#   off:   tracking off              (handtracking.conf: enabled = 0)
#   track: tracking on, model off    (enabled = 1, driver.txt: hand_model = off)
#   model: tracking on, model on     (hand_model as it was, or ghost if it was off)
# The headset heats up a lot while it's measured (60 to 90 C), and a hotter chip draws more. So it warms up first
# (--warmup, 60 s, model on), then measures model, track, off, track, model and averages each state's two runs: heat
# that keeps rising adds the same to every state and cancels out of the differences. Each run settles (--settle, 10 s),
# then is averaged (--secs, 40 s). About 5 minutes in all, then both settings are put back exactly as they were.
# Unplug the headset and keep moving your hands the whole time (the same movement throughout). --delay (20 s) gives
# you time to put the headset on first.
#
# Copy it to the Frame once, then run it from the PC (from Windows, use double quotes as here):
#   scp tools/fht_power_test.sh steamos@frame.local:
#   ssh -t steamos@frame.local "bash ~/fht_power_test.sh --label main"
# With --cores 5-6 it compares which cores tracking runs on instead (tracker_cpus in handtracking.conf):
#   off:   tracking off
#   now:   tracking on, tracker_cpus as it is
#   moved: tracking on, tracker_cpus = the list given
# in the order now, moved, off, moved, now, with the hand model as you have it. The tracker restarts for each. Watch
# for judder in the "moved" runs: SteamVR draws on some of the same cores.
#   ssh -t steamos@frame.local "bash ~/fht_power_test.sh --label cores --cores 5-6"
#
# Every run also shows where the power goes, from the Frame's own power meters (MAX34417; the names' meanings are from
# framenpu's tests): vph the whole headset, apc0 cores 0-1, apc2 cores 2-4, apc1 cores 5-6, gfx the GPU, nsp the NPU.
#
# The summary is printed and saved as ~/fht-power-<label>-<time>.txt on the Frame. Run it once per build and compare
# the "tracking" and "model" lines; the absolute watts move with heat and battery charge, the differences much less.
set -uo pipefail

SECS=40 SETTLE=10 WARMUP=60 DELAY=20 LABEL=test CORES=
while [ $# -gt 0 ]; do
    case "$1" in
        --secs) SECS=$2; shift ;;
        --settle) SETTLE=$2; shift ;;
        --delay) DELAY=$2; shift ;;
        --warmup) WARMUP=$2; shift ;;
        --label) LABEL=$2; shift ;;
        --cores) CORES=$2; shift ;;
        -h|--help) sed -n '2,/^set /{/^#/p}' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
[[ -z "$CORES" || "$CORES" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || { echo "--cores wants a list like 5-6" >&2; exit 2; }
SYS=${FHT_SYS_DIR:-/sys}

CONF=${FHT_CONF_DIR:-$HOME/.config/frame-hand-tracking}
TRACKER=$CONF/handtracking.conf DRIVER=$CONF/driver.txt
for f in "$TRACKER" "$DRIVER"; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done

# The battery, as the tracker finds it: the first power supply of type Battery.
BAT=${FHT_BATTERY_DIR:-}
if [ -z "$BAT" ]; then
    for d in /sys/class/power_supply/*; do [ "$(cat "$d/type" 2>/dev/null)" = Battery ] && { BAT=$d; break; }; done
fi
[ -n "$BAT" ] || { echo "no battery found in /sys/class/power_supply" >&2; exit 1; }

# get <file> <key>: the key's value (last uncommented line), or empty. set <file> <key> <value>: change or add it.
get() { sed -n -E "s/^[[:space:]]*$2[[:space:]]*=[[:space:]]*([^#]*[^#[:space:]])?[[:space:]]*(#.*)?$/\1/p" "$1" | tail -1; }
set_key() {
    if grep -qE "^[[:space:]]*$2[[:space:]]*=" "$1"; then
        sed -i -E "s|^([[:space:]]*)$2[[:space:]]*=.*|\1$2 = $3|" "$1"
    else
        printf '%s = %s\n' "$2" "$3" >> "$1"
    fi
}

ENABLED0=$(get "$TRACKER" enabled) CPUS0=$(get "$TRACKER" tracker_cpus) MODEL0=$(get "$DRIVER" hand_model)
MODEL_ON=${MODEL0:-ghost}
[ "$MODEL_ON" = off ] && MODEL_ON=ghost
BACKUP=$(mktemp -d)
cp -p "$TRACKER" "$DRIVER" "$BACKUP/"
restore() {  # both files exactly as they were (the tracker and driver pick the change up live)
    cp -p "$BACKUP/handtracking.conf" "$TRACKER" && cp -p "$BACKUP/driver.txt" "$DRIVER" && rm -rf "$BACKUP"
    [ -n "$CORES" ] && systemctl --user restart fht-trackerd  # tracker_cpus is only read when it starts
    echo "settings restored (enabled = ${ENABLED0:-1}, hand_model = ${MODEL0:-ghost}, tracker_cpus = ${CPUS0:-auto})"
}
trap restore EXIT
trap 'exit 130' INT TERM

watts() {  # the battery draw now, in W (positive while discharging)
    local p i v
    if p=$(cat "$BAT/power_now" 2>/dev/null); then
        awk -v p="$p" 'BEGIN { p = p < 0 ? -p : p; printf "%.3f", p / 1e6 }'
    else
        i=$(cat "$BAT/current_now" 2>/dev/null) v=$(cat "$BAT/voltage_now" 2>/dev/null) || return 1
        awk -v i="$i" -v v="$v" 'BEGIN { w = i * v / 1e12; w = w < 0 ? -w : w; printf "%.3f", w }'
    fi
}
cpu_ticks() {  # total user+system CPU ticks of the processes named $1 (comm)
    local name=$1 t=0 f c rest
    local -a fields
    for f in /proc/[0-9]*/stat; do
        { read -r rest < "$f"; } 2>/dev/null || continue  # it may have exited since the glob
        c=${rest#*(}; c=${c%%)*}
        [ "$c" = "$name" ] || continue
        read -r -a fields <<< "${rest##*) }"  # from field 3 (state): utime and stime are the 12th and 13th
        t=$((t + fields[11] + fields[12]))
    done
    echo "$t"
}
gpu_mhz() {  # the GPU's clock now, in MHz, if a devfreq for it can be found
    local d
    for d in /sys/class/devfreq/*; do
        case "$(cat "$d/name" 2>/dev/null) $d" in
            *gpu*|*kgsl*|*3d0*) awk '{ printf "%.0f", $1 / 1e6 }' "$d/cur_freq" 2>/dev/null; return ;;
        esac
    done
}
max_temp() {  # the hottest thermal zone, in degrees C
    cat "$SYS"/class/thermal/thermal_zone*/temp 2>/dev/null | awk 'BEGIN { m = 0 } $1 > m { m = $1 } END { printf "%.0f", m / 1000 }'
}

# The power meters and the CPU's temperature sensors, found once: "<name> <file>" per line.
METERS=$(for h in "$SYS"/class/hwmon/hwmon*; do
    case "$(cat "$h/name" 2>/dev/null)" in max34417*) ;; *) continue ;; esac
    for l in "$h"/power*_label; do
        n=$(cat "$l" 2>/dev/null) || continue
        [ "$n" = unused ] || echo "$n ${l%_label}_input"
    done
done)
HEAT=$(for z in "$SYS"/class/thermal/thermal_zone*; do
    case "$(cat "$z/type" 2>/dev/null)" in
        cpu[01]-*) echo "0-1 $z/temp" ;; cpu[234]-*) echo "2-4 $z/temp" ;; cpu[56]-*) echo "5-6 $z/temp" ;;
    esac
done)
sample() {  # one reading of every meter ("m <name> <W>") and the hottest sensor of each group of cores ("t <cores> <C>")
    local n f v
    while read -r n f; do { read -r v < "$f"; } 2>/dev/null && echo "m $n $v"; done <<< "$METERS"
    while read -r n f; do { read -r v < "$f"; } 2>/dev/null && echo "t $n $v"; done <<< "$HEAT" |
        awk '!($2 in m) || $3 > m[$2] { m[$2] = $3 } END { for (k in m) print "t", k, m[k] }'
}

PROCS="fht-trackerd fht_handview vrcompositor vrserver"
HZ=$(getconf CLK_TCK)
OUT=$HOME/fht-power-$LABEL-$(date +%Y%m%d-%H%M%S).txt
declare -A W GPU

measure() {  # measure <name>: settle, then average for SECS seconds
    local name=$1 n=0 sum=0 gsum=0 gn=0 w g p
    local -A t0
    sleep "$SETTLE"
    local since; since=$(date +%s)
    : > "$BACKUP/samples"
    for p in $PROCS; do t0[$p]=$(cpu_ticks "$p"); done
    for ((s = 0; s < SECS; s++)); do
        if w=$(watts); then sum=$(awk -v a="$sum" -v b="$w" 'BEGIN { print a + b }'); n=$((n + 1)); fi
        g=$(gpu_mhz); [ -n "$g" ] && { gsum=$((gsum + g)); gn=$((gn + 1)); }
        sample >> "$BACKUP/samples"
        sleep 1
    done
    W[$name]=$(awk -v s="$sum" -v n="$n" 'BEGIN { printf "%.2f", n ? s / n : 0 }')
    local temp; temp=$(max_temp)
    GPU[$name]=$([ "$gn" -gt 0 ] && echo $((gsum / gn)) || echo "-")
    local c=""
    for p in $PROCS; do
        c+=" $p $(( ($(cpu_ticks "$p") - t0[$p]) * 100 / (HZ * SECS) ))%"
    done
    echo "  $name: ${W[$name]} W, ${temp} C, GPU ${GPU[$name]} MHz,$c"
    awk -v name="$name" '
        $1 == "m" { s[$2] += $3 / 1e6; n[$2]++ }
        $1 == "t" { t[$2] += $3 / 1000; c[$2]++; if ($3 / 1000 > hi[$2]) hi[$2] = $3 / 1000 }
        function w(k) { return n[k] ? sprintf("%.2f", s[k] / n[k]) : "-" }
        function h(k) { return c[k] ? sprintf("%.0f/%.0f", t[k] / c[k], hi[k]) : "-" }
        END {
            if (n["vph"]) printf "     meters %s: headset %s W | cores 0-1 %s, 2-4 %s, 5-6 %s | GPU %s | NPU %.2f W\n", name,
                w("vph"), w("apc0"), w("apc2"), w("apc1"), w("gfx"), w("nsp1") + w("nsp2")
            if (c["2-4"]) printf "     heat %s, average/peak C: cores 0-1 %s, 2-4 %s, 5-6 %s\n", name, h("0-1"), h("2-4"), h("5-6")
        }' "$BACKUP/samples"
    # How fast tracking was, from the tracker's own log (a line every 10 s while it sees hands).
    journalctl --user -u fht-trackerd --since "@$since" --no-pager -o cat 2>/dev/null | awk -v name="$name" '
        match($0, /backend [0-9.]+ ms avg/) { v = substr($0, RSTART + 8) + 0; if (v) { b += v; bn++ } }
        match($0, /hand packet sent [0-9.]+ ms avg/) { l += substr($0, RSTART + 17); ln++ }
        END { if (bn) printf "     speed %s: model %.1f ms, camera to hands %s ms\n", name, b / bn, ln ? sprintf("%.0f", l / ln) : "-" }'
}

{
    echo "fht power test '$LABEL', $(date '+%F %T'): ${SETTLE}s settle + ${SECS}s average per state"
    echo "battery $BAT ($(cat "$BAT/status" 2>/dev/null)), hottest zone $(max_temp) C"
    echo "also running: $(for p in babble-runtime eyecam-rec eyetracking; do pgrep -x "$p" >/dev/null && printf '%s ' "$p"; done)"
} | tee "$OUT"
[ "$(cat "$BAT/status" 2>/dev/null)" = Discharging ] || echo "WARNING: not discharging: unplug the headset, or the watts are charger minus draw" | tee -a "$OUT"
echo "Put the headset on and start moving your hands; warming up in ${DELAY}s, then ${WARMUP}s of warm-up."
sleep "$DELAY"

cores() {  # restart the tracker with tracker_cpus = $1, and check in its log that it really moved
    local since line=""
    set_key "$TRACKER" enabled 1
    set_key "$TRACKER" tracker_cpus "$1"
    since=$(date +%s)
    systemctl --user restart fht-trackerd
    for _ in $(seq 20); do
        line=$(journalctl --user -u fht-trackerd --since "@$since" --no-pager -o cat 2>/dev/null | grep "tracking runs on" | tail -1)
        [ -n "$line" ] && break
        sleep 1
    done
    echo "  ${line:-the tracker's log doesn't say which cores it uses}"
    case "$line" in *"couldn't move"*|*"isn't a list"*|"") return 1 ;; esac
}
state() {  # state off|track|model|now|moved: set the settings for it
    case "$1" in
        now) cores "${CPUS0:-auto}" ;;
        moved) cores "$CORES" ;;
        off) set_key "$TRACKER" enabled 0 ;;
        track) set_key "$DRIVER" hand_model off; set_key "$TRACKER" enabled 1 ;;
        model) set_key "$DRIVER" hand_model "$MODEL_ON"; set_key "$TRACKER" enabled 1 ;;
    esac
}
ORDER="model track off track model"
[ -n "$CORES" ] && ORDER="now moved off moved now"
state "${ORDER%% *}" || exit 1
echo "  warm-up: $(max_temp) C" | tee -a "$OUT"
sleep "$WARMUP"
i=0
for st in $ORDER; do
    i=$((i + 1))
    state "$st" || { echo "stopping: the tracker didn't move to those cores" | tee -a "$OUT"; exit 1; }
    measure "$i $st" | tee -a "$OUT"
done

# Each state's average over its two runs (one for off), read back from the file.
avg() { sed -n -E "s/^  [0-9] $1: ([0-9.]+) W.*/\1/p" "$OUT" | awk '{ s += $1; n++ } END { printf "%.2f", n ? s / n : 0 }'; }
mavg() {  # the same for the meters: mavg <state> <what comes before the number>
    sed -n -E "s/^     meters [0-9] $1: .*$2 ([0-9.]+).*/\1/p" "$OUT" | awk '{ s += $1; n++ } END { if (n) printf "%.2f", s / n; else printf "-" }'
}
delta() { awk -v a="$1" -v b="$2" 'BEGIN { if (a == "-" || b == "-") print "-"; else printf "%+.2f", a - b }'; }
row() { printf '%-30s %8s %8s %8s   %s\n' "$@"; }
{
    if [ -n "$CORES" ]; then
        echo
        row "watts (average of both runs)" off now moved "moved - now"
        line() { row "$1" "$2" "$3" "$4" "$(delta "$4" "$3")"; }
        line "whole headset (battery)" "$(avg off)" "$(avg now)" "$(avg moved)"
        for m in "headset" "cores 0-1" "2-4" "5-6"; do
            case "$m" in headset) n="whole headset (meter)" ;; cores*) n="$m" ;; *) n="cores $m" ;; esac
            line "$n" "$(mavg off "$m")" "$(mavg now "$m")" "$(mavg moved "$m")"
        done
        echo "Compare the two \"now\" runs above first: a difference smaller than theirs is noise."
    else
        w_off=$(avg off) w_track=$(avg track) w_model=$(avg model)
        echo "averages: off $w_off W, track $w_track W, model $w_model W"
        echo "tracking: $(delta "$w_track" "$w_off") W   (track - off)"
        echo "model:    $(delta "$w_model" "$w_track") W   (model - track)"
    fi
    echo "hottest zone at the end $(max_temp) C; saved to $OUT"
} | tee -a "$OUT"
