#!/bin/sh
# scripts/tunewarm.sh [-n] [NET...]: after an mcc bump lands (and warmmain has run), on forlindesk2: the priority nets tuned
# into the canonical warm cache (/data/nwc-warm), each run through scripts/gpurun.sh (gpu0 between gates: gpu1 is reserved,
# /data/nwc-gateq/reserve-gpu1), and src/tune_picks.inc regenerated from their picks.
# The tune cache is keyed by the compiler (jit.c tune_salt: a winner can be wrong under another one), so a bump leaves the warm
# cache with no tuned schedules, and the gates' and warm runs' NWC_TUNE=cached took every kernel's default until it was
# refilled (winding infer after 67938e1: 72 of its 87 convs). Each net runs as a user's first run does (NWC_TUNE=1, its
# kernels timed, the picks kept in the cache), the shipped picks not taken (NWC_TUNE_SHIPPED=0: every kernel timed, its pick
# noted in build/tunewarm.txt), then `scripts/tunepicks.sh -m` puts this device's picks into src/tune_picks.inc (commit it).
# Perf measurement, not a gate: run it from an nwc tree on main after `make examples`, with the mcc main uses:
#   ssh forlindesk2 'cd /data/fin-nwc && git checkout -q origin/main && make MCC=... examples && sh scripts/tunewarm.sh'
# -n: the plan only. NET: winding (infer and train, the atlas checkpoint) or a net of examples/nets (train 2 steps, infer 1).
# Default: the priority nets (winding, ultra, ufsm_tiny, lasagna, ink3d).
set -u
dry=0
[ "${1:-}" = -n ] && { dry=1; shift; }
NETS=${*:-winding ultra ufsm_tiny lasagna ink3d}
here=$(cd "$(dirname "$0")/.." && pwd)
MCC=${NWC_MCC:-$HOME/.local/mcc/mcc}
WARM=${TUNEWARM_CACHE:-/data/nwc-warm} GPU=${TUNEWARM_GPU:-any} CKPT=${WINDING_CKPT:-/data/hfmodels/winding_surface_model/atlas.pt}
O=$here/build/tunewarm.txt LOG=$here/build/tunewarm
echo "tunewarm: nets $NETS into $WARM on -g $GPU with $MCC; picks noted in $O"
[ $dry = 1 ] && exit 0
cd "$here" || exit 1
mkdir -p "$LOG"; : > "$O"
export NWC_MCC=$MCC NWC_CACHE=$WARM NWC_TUNE=1 NWC_TUNE_SHIPPED=0 NWC_TUNE_PICKS=$O
unset NWC_SEARCH
t00=$(date +%s)
run() {   # run NAME CMD...: one run under a GPU's lock (gpurun: one at most 30 min if a gate comes), its output in build/tunewarm/NAME.txt (sh has no locals: not $n)
    rn=$1; shift; t0=$(date +%s)
    sh scripts/gpurun.sh -g "$GPU" "$@" > "$LOG/$rn.txt" 2>&1 || echo "tunewarm: $rn failed ($LOG/$rn.txt)"
    echo "tunewarm: $rn $(($(date +%s) - t0)) s, $(wc -l < "$O") picks noted"
}
for n in $NETS; do
    if [ "$n" = winding ]; then
        run winding.infer build/examples/winding infer "$CKPT" --bench 1
        run winding.train build/examples/winding train "$CKPT" --steps 2
    else
        run "$n.train" build/examples/nets/$n train 2
        run "$n.infer" build/examples/nets/$n infer 1
    fi
done
[ -s "$O" ] && sh scripts/tunepicks.sh -u "$O"   # (-u: the device's other picks kept, the 16 nets tunepicks.sh covers besides)
echo "tunewarm: $(($(date +%s) - t00)) s"
