#!/bin/sh
# scripts/warmmain.sh [MCC]: after a push to main, on forlindesk2: the gate on origin/main, queued (scripts/gateq.sh) and run on
# the queue's vast pods, whose new kernels go to the HF kernel cache (verditelabs/nwc-warm, scripts/hfcache.sh) that the next
# gates' pods start from; -U also refreshes /data/nwc-warm from what the pods compiled. Kernels are
# named by their text (jit.c nwc_kcanon), so the cache's kernels serve every net, test and mode with this mcc.
#   ssh forlindesk2 'cd /data/fin-nwc && git fetch -q && git checkout -q origin/main && sh scripts/warmmain.sh'
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
# (default: the mcc this tree's README is tested with, ~/.local/mcc-<rev>; ~/.local/mcc lagged two bumps behind it and a
# land's warm run, 1797027012, warmed aca0307 with mcc-eb2b463 under a key no gate used)
rv=$(sed -n 's/.*tested with mcc \([0-9a-f]\{7\}\).*/\1/p' "$here/README.md" | head -1)
MD=$HOME/.local/mcc/mcc; [ -n "$rv" ] && [ -x "$HOME/.local/mcc-$rv/mcc" ] && MD=$HOME/.local/mcc-$rv/mcc
MCC=${1:-${NWC_MCC:-$MD}}
git -C "$here" fetch -q origin main
sha=$(git -C "$here" rev-parse FETCH_HEAD)
# one warm run at a time, at most one start per WARMMAIN_GAP seconds (default 1800), on the newest main: main moves several
# times an hour, and a full gate a push (or a newer push stopping the older run part way) kept both GPUs busy with code a
# gate had already passed. A push while a run is going, or within the gap of the last start, leaves one waiter, which
# starts the newest main when the run has ended and the gap has passed.
P=/tmp/nwc-warmmain.pid Wt=/tmp/nwc-warmmain.waiter GAP=${WARMMAIN_GAP:-1800}
now=$(date +%s) busy=0 last=0
# (the compiler's id, as intgate.sh's MCCID: a new mcc's warm run - right after its install, before the gate of the bump, so
# that gate runs warm - is not the running one's, nor held by the gap)
MCCID=$(cksum < "$(readlink -f "$MCC")" | cut -d' ' -f1)
if [ -f $P ] && read opg osha ost omcc < $P && [ -n "$opg" ] && [ "${omcc:-$MCCID}" = "$MCCID" ]; then
    last=${ost:-0}
    if kill -0 -"$opg" 2>/dev/null; then
        busy=1
        if [ "$osha" = "$sha" ] || git -C "$here" merge-base --is-ancestor "$sha" "$osha" 2>/dev/null; then
            echo "warmmain: $osha (already containing $sha) is running; nothing to do"; exit 0
        fi
        # only queued (scripts/gateq.sh: its request, ID TIME-PID, is the recorded pid's, and the runner has not started it): it
        # never ran, so the newest main takes its place now (the waiter withdraws its request on TERM) and no gap applies
        GQ=${GATEQ:-/data/nwc-gateq}
        if ls "$GQ/req" 2>/dev/null | grep -q -- "-$opg\$" && ! ls "$GQ/run" 2>/dev/null | grep -q -- "-$opg\$"; then
            kill "$opg" 2>/dev/null; i=0
            while kill -0 "$opg" 2>/dev/null && [ $i -lt 30 ]; do sleep 1; i=$((i + 1)); done
            echo "warmmain: $osha was only queued: withdrawn for $sha"; busy=0 last=0
        fi
    fi
fi
if [ $busy = 1 ] || [ $((now - last)) -lt "$GAP" ]; then
    if [ -f $Wt ] && kill -0 "$(cat $Wt)" 2>/dev/null; then echo "warmmain: a waiter ($(cat $Wt)) will start the newest main"; exit 0; fi
    setsid nohup sh -c 'echo $$ > "$1"
        while { read g s t _ < "$2" && kill -0 -"$g"; } 2>/dev/null || [ $(($(date +%s) - ${t:-0})) -lt "$3" ]; do sleep 60; done
        rm -f "$1"; cd "$4" && git fetch -q && git checkout -q origin/main && exec sh scripts/warmmain.sh "$5"' \
        sh $Wt $P "$GAP" "$here" "$MCC" < /dev/null > /tmp/nwc-warmmain.waiter.log 2>&1 &
    echo "warmmain: $sha queued: the newest main starts when the running one ends and ${GAP} s have passed since the last start"
    exit 0
fi
# what a passing gate already covered with this mcc ($WARM.gated: "tree commit runid mccid" of each passing run, intgate.sh;
# gated() matches tree and mcc): the same tree needs
# nothing (its kernels are in the warm cache already); a merge of covered parents only the nets' kernels (-j smoke: the
# tests' kernels are the parents', in the warm cache that run is seeded from)
WARM=${INTGATE_WARM:-/data/nwc-warm} JOBS=
tree=$(git -C "$here" rev-parse "$sha^{tree}")
gated() { awk -v t="$1" -v i="$MCCID" '$1 == t && $4 == i { f = 1 } END { exit !f }' "$WARM.gated" 2>/dev/null; }
if gated "$tree"; then echo "warmmain: $sha's tree passed a gate already; nothing to do"; exit 0; fi
cov=1 np=0
for pa in $(git -C "$here" rev-list --parents -n 1 "$sha" | cut -d' ' -f2-); do
    np=$((np + 1)); gated "$(git -C "$here" rev-parse "$pa^{tree}")" || cov=0
done
[ $cov = 1 ] && [ $np -ge 2 ] && JOBS="-j smoke" && echo "warmmain: $sha merges gated parents: the nets' smoke only"
# in a session of its own, so that stopping it stops only the gate and not whatever started it
# main's perf report (scripts/mainreport.sh: nwc explain on a few nets, diffed against the previous main's), in a session of its
# own: a newer main's warmmain does not stop it (it queues for gpu0 between the gates' runs, and for the report lock)
if [ "${MAINREPORT:-0}" != 0 ]; then   # (off by default since the desk went to mega and recon: perf work is drained)
    L=/data/nwc-explain/logs s12=$(echo "$sha" | cut -c1-12)
    mkdir -p "$L" && cp "$here/scripts/mainreport.sh" "$L/mainreport-$s12.sh"   # (a copy: this checkout moves on with the next main)
    MAINREPORT_REPO=$here setsid nohup sh "$L/mainreport-$s12.sh" "$sha" "$MCC" < /dev/null > "$L/$s12.log" 2>&1 &
fi
exec setsid -w sh -c 'echo "$$ $2 $(date +%s) $6" > "$1"; exec sh "$3/scripts/intgate.sh" -s "$2" -m "$4" -U $5 -x smoke:dinovol_vit gpu0 gpu1 cpu' \
    sh "$P" "$sha" "$here" "$MCC" "$JOBS" "$MCCID"
