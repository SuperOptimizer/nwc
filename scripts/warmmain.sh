#!/bin/sh
# scripts/warmmain.sh [MCC]: after a push to main, on forlindesk2: the gate on origin/main, which replaces the canonical warm
# cache (/data/nwc-warm) with its own (-U: even when a job failed), so the next gate, test run or net starts warm. Kernels are
# named by their text (jit.c nwc_kcanon), so the cache's kernels serve every net, test and mode with this mcc.
#   ssh forlindesk2 'cd /data/fin-nwc && git fetch -q && git checkout -q origin/main && sh scripts/warmmain.sh'
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
MCC=${1:-${NWC_MCC:-$HOME/.local/mcc/mcc}}
git -C "$here" fetch -q origin main
sha=$(git -C "$here" rev-parse FETCH_HEAD)
# one warm run at a time: main moves several times an hour, and each push used to queue its own full gate on the two GPUs.
# A newer main replaces a running older one (its process group is stopped); an older one exits if a newer one runs.
P=/tmp/nwc-warmmain.pid
if [ -f $P ] && read opg osha < $P && [ -n "$opg" ] && kill -0 -"$opg" 2>/dev/null; then
    if [ "$osha" = "$sha" ] || git -C "$here" merge-base --is-ancestor "$sha" "$osha" 2>/dev/null; then
        echo "warmmain: $osha (already containing $sha) is running; nothing to do"; exit 0
    fi
    echo "warmmain: replacing the run for $osha"; kill -TERM -"$opg" 2>/dev/null || :
    # its host jobs (testmodes, nwc test) run in process groups of their own and would hold the GPU locks: stop them too
    o8=$(echo "$osha" | cut -c1-8)
    me=$(ps -o pgid= -p $$ | tr -d ' ')
    for g in $(ps -eo pgid=,args= | awk -v d="/data/intgate-$o8-" -v me="$me" '$1 != me && index($0, d) { print $1 }' | sort -u); do
        kill -TERM -"$g" 2>/dev/null || :
    done
fi
# in a session of its own, so that stopping it stops only the gate and not whatever started it
# then main's perf report (scripts/mainreport.sh: nwc explain on a few nets, diffed against the previous main's)
exec setsid -w sh -c 'echo "$$ $2" > "$1"; sh "$3/scripts/intgate.sh" -s "$2" -m "$4" -U -x smoke:dinovol_vit gpu0 gpu1 cpu; r=$?
    [ "${MAINREPORT:-1}" = 0 ] || sh "$3/scripts/mainreport.sh" "$2" "$4"; exit $r' \
    sh "$P" "$sha" "$here" "$MCC"
