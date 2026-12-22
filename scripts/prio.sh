#!/bin/sh
# scripts/prio.sh ink|bg CMD...: CMD in a systemd user scope with a CPU weight (ink 1000, bg 1 and nice 19), so that ink goes
# before background work on a shared machine; /data/prio.sh on forlindesk2 is this file. nice, and the kernel's autogroup, rank
# processes within one login only: every ssh login there is a CPU group of its own with an equal share (measured, two loops on
# one core from two logins: 3.15 s against 3.16 s with nice 19 and autogroup 19; weights 1000 and 1: 6.4 s against 0.5 s). Both
# sides must be in scopes: against a plain login a bg scope still gets about a third. No systemd user session: nice alone.
# The environment, the directory and the exit status are CMD's.
k=$1
[ $# -ge 2 ] || k=
case $k in
ink) w=1000 n= ;;
bg) w=1 n="nice -n 19" ;;
*) echo "usage: scripts/prio.sh ink|bg CMD..." >&2; exit 2 ;;
esac
shift
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if systemd-run --user --scope -q -p CPUWeight=$w true 2>/dev/null; then exec systemd-run --user --scope -q -p CPUWeight=$w $n "$@"; fi
exec $n "$@"
