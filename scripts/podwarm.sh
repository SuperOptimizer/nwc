#!/bin/sh
# scripts/podwarm.sh NAME [WARM] [MCCDIR] (on forlindesk2; a copy is /data/nwc-pods/podwarm.sh): before a gate, put the warm
# nwc cache (default /data/nwc-warm, scripts/intgate.sh's) and optionally an mcc install on pod NAME where scripts/intgate.sh
# looks for them (/root/intgate/cache, /root/intgate/mcc), so the gate's prep ships nothing. Run it right after podprep.sh
# (it overlaps the stacking); running it again ships only what changed (the cache when the pod's .warm-id differs, mcc when
# its .id does). The pod image carries no cache: a cache serves one mcc, and most rounds bring a new one.
N=${1:-} W=${2:-/data/nwc-warm} M=${3:-}; D=/root/intgate; P=${PODS:-/data/nwc-pods}
[ -n "$N" ] && [ -f "$P/$N/ssh" ] || { echo "usage: podwarm.sh NAME [WARM] [MCCDIR]"; exit 2; }
S() { sh "$P/$N/ssh" "$@"; }
t0=$(date +%s)
if [ -n "$M" ]; then
    id=$(cksum < "$M/mcc" | cut -d' ' -f1)
    [ "$(S "cat $D/mcc/.id 2>/dev/null")" = "$id" ] ||
        tar -C "$M" -czf - . | S "rm -rf $D/mcc && mkdir -p $D/mcc && tar -C $D/mcc -xzf - && echo $id > $D/mcc/.id" || exit 1
fi
wid=$(cat "$W/.warm-id" 2>/dev/null)
[ -n "$wid" ] || { echo "podwarm: no warm cache at $W"; exit 1; }
if [ "$(S "cat $D/cache/.warm-id 2>/dev/null")" != "$wid" ]; then
    tar -C "$W" --exclude=./mcudahw/driver --exclude=./mcudahw-ptxas/driver --exclude='*.lock' --exclude='*.log' -cf - . | gzip -1 |
        S "mkdir -p $D/cache && gzip -dc | tar -C $D/cache -xf - && echo $wid > $D/cache/.warm-id" || exit 1
fi
echo "podwarm $N: warm cache $wid ($(du -sh "$W" | cut -f1)) in $(($(date +%s) - t0)) s"
