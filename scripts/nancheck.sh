#!/usr/bin/env bash
# nancheck.sh: the Vesuvius nets train for a few steps with a finite loss (GPU).
#   scripts/nancheck.sh [-s STEPS] [-p PATCH] [-e "ENV=.. ENV=.."] [net ...]
# Each net (default vesuvius_ps128 and fiber, the two whose loss went NaN at step 2: AdamW's moments of their 2^22+ element
# weights unwritten, docs/internals.md) trains STEPS steps (default 5, after the harness's warm-up steps) at PATCH (default the
# net's) under the ENV given; the harness exits 3 when a step's loss is not finite. Prints a line a net, exits 1 if any failed.
# Needs build/examples (make examples).
set -u
cd "$(dirname "$0")/.."
steps=5 patch=0 envs=""
while [ $# -gt 0 ]; do
    case $1 in
        -s) shift; steps=$1 ;;
        -p) shift; patch=$1 ;;
        -e) shift; envs=$1 ;;
        -*) echo "usage: $0 [-s STEPS] [-p PATCH] [-e ENVS] [net ...]" >&2; exit 2 ;;
        *) break ;;
    esac
    shift
done
[ $# -gt 0 ] || set -- vesuvius_ps128 fiber
export MCUDA_BACKEND=gpu NWC_BACKEND=gpu
bad=0
for n in "$@"; do
    out=$(env $envs NET_VERBOSE=1 build/examples/nets/$n train "$steps" "$patch" 2>&1)
    st=$?
    losses=$(printf '%s\n' "$out" | awk '$1 == "step" { printf "%s ", $NF }')
    if [ $st -ne 0 ]; then
        bad=1
        echo "$n ${envs:-default}: FAIL (exit $st) losses $losses$(printf '%s\n' "$out" | grep -m1 -E 'nwc:|error' || true)"
    else
        echo "$n ${envs:-default}: ok, losses $losses"
    fi
done
exit $bad
