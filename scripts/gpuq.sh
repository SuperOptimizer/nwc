#!/bin/sh
# scripts/gpuq.sh [GPU...]: forlindesk2's GPUs (default 0 and 1): who holds and who waits on each one's lock
# (/tmp/intgate-gpuN.lock: agents' scripts/gpurun.sh jobs, exclusive or shared, and the gate queue's holder; the queue's
# gates' own jobs on /tmp/intgate-q-gpuN.lock), then gpurun.sh's waiters (first come first served, polling: not in
# lslocks), oldest first: "gpuN held|shared|wait|queue  AGE  PID  COMMAND". From lslocks, ps and /tmp/gpurun-*.
[ $# -gt 0 ] || set -- 0 1
w=$(tput cols 2>/dev/null || echo 160)
D=${GPURUN_DIR:-/tmp}
age() { s=$1; [ "$s" -ge 3600 ] && printf '%dh%02dm' $((s / 3600)) $((s % 3600 / 60)) || printf '%dm%02ds' $((s / 60)) $((s % 60)); }
now=$(date +%s)
Q=${GATEQ:-/data/nwc-gateq}
for g in "$@"; do
    [ -s "$Q/reserve-gpu$g" ] && printf '%-5s %-6s  %s\n' "gpu$g" reserv "$(head -1 "$Q/reserve-gpu$g") (tag, then members, the first served first)$(sed -n 2p "$Q/reserve-gpu$g" | sed 's/^/: /')"
    for L in "$D/intgate-gpu$g.lock" "$D/intgate-q-gpu$g.lock"; do
        [ -e "$L" ] || continue
        q=; [ "$L" = "$D/intgate-q-gpu$g.lock" ] && q=q
        lslocks -n -o PID,TYPE,MODE,PATH 2>/dev/null | awk -v p="$L" '$4 == p { print $1, ($3 ~ /\*$/ ? "wait" : ($3 ~ /READ/ ? "shared" : "held")) }' |
            while read -r pid st; do
                e=$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' '); [ -n "$e" ] || continue
                c=$(tr '\0\n\t' '   ' < /proc/$pid/cmdline 2>/dev/null | tr -s ' ')
                case $c in flock*) k=$(pgrep -P "$pid" | head -1); [ -n "$k" ] && c=$(tr '\0\n\t' '   ' < /proc/$k/cmdline 2>/dev/null | tr -s ' ') ;; esac
                c=${c#flock -[nw]* } c=${c#flock $L }; echo "$e gpu$g$q $st $pid $c"
            done | sort -u -k4,4 | sort -k3,3 -k1,1nr | while read -r e gg st pid c; do
                printf '%-5s %-6s %7s %8s  %s\n' "$gg" "$st" "$(age "$e")" "$pid" "$c" | cut -c1-"$w"
            done
    done
    # (gpurun.sh's jobs on it, with their mode and the cap's clock)
    for j in $(ls "$D/gpurun-jobs" 2>/dev/null | grep "^gpu$g-[0-9]*$"); do
        kill -0 "${j##*-}" 2>/dev/null || continue
        read -r js mib md c < "$D/gpurun-jobs/$j"
        printf '%-5s %-6s %7s %8s  %s MiB  %s\n' "gpu$g" "$md" "$(age $((now - js)))" "${j##*-}" "$mib" "$c" | cut -c1-"$w"
    done
done
for f in $(ls "$D/gpurun-wait" 2>/dev/null | sort); do
    p=${f##*-}; kill -0 "$p" 2>/dev/null || continue
    read -r v gs sh est c < "$D/gpurun-wait/$f" 2>/dev/null
    case $v in v3) o=${c%% *}; c="[$o] ${c#* }" ;; v2) ;; *) read -r gs sh c < "$D/gpurun-wait/$f" 2>/dev/null; est= ;; esac   # (older gpurun.sh lines)
    gg=$(echo "$gs" | tr , /); [ "${est:-0}" != 0 ] && c="(-e $est) $c"
    printf '%-5s %-6s %7s %8s  %s\n' "gpu$gg" "$([ "$sh" = 1 ] && echo wait-c || echo wait)" "$(age $((now - ${f%%[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]-*})))" "$p" "$c" | cut -c1-"$w"
done
