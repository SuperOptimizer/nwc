#!/bin/sh
# scripts/gpuq.sh [GPU...]: who holds and who waits on forlindesk2's GPU locks (/tmp/intgate-gpuN.lock, default 0 and 1),
# a line each, oldest wait first: "gpuN held|wait  AGE  PID  COMMAND". From lslocks (a waiter's lock is marked "*") and ps;
# COMMAND is what the locking process runs (flock's own command, else the process's), cut to the terminal width.
[ $# -gt 0 ] || set -- 0 1
w=$(tput cols 2>/dev/null || echo 160)
age() { s=$1; [ "$s" -ge 3600 ] && printf '%dh%02dm' $((s / 3600)) $((s % 3600 / 60)) || printf '%dm%02ds' $((s / 60)) $((s % 60)); }
for g in "$@"; do
    L=/tmp/intgate-gpu$g.lock
    n=0 nw=0
    lslocks -n -o PID,MODE,PATH 2>/dev/null | awk -v p="$L" '$3 == p { print $1, ($2 ~ /\*$/ ? "wait" : "held") }' |
        while read -r pid st; do
            e=$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' '); [ -n "$e" ] || continue
            c=$(tr '\0\n\t' '   ' < /proc/$pid/cmdline 2>/dev/null | tr -s ' ')
            case $c in flock*) k=$(pgrep -P "$pid" | head -1); [ -n "$k" ] && c=$(tr '\0\n\t' '   ' < /proc/$k/cmdline 2>/dev/null | tr -s ' ') ;; esac
            c=${c#flock -[nw]* } c=${c#flock $L }; echo "$e gpu$g $st $pid $c"
        done | sort -k3,3 -k1,1nr | while read -r e gg st pid c; do
            printf '%s %-4s %7s %8s  %s\n' "$gg" "$st" "$(age "$e")" "$pid" "$c" | cut -c1-"$w"
        done
done
