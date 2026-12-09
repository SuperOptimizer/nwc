#!/bin/sh
# scripts/graphopt_bench.sh reps "net mode" ...: step time with NWC_GRAPHOPT off and on, alternating, `reps` runs each
# (build/examples/nets/<net> <mode> 8: min of the steps after warm-up; a run that fails, e.g. out of memory on a shared
# GPU, is retried twice); prints "net mode off_ms on_ms" with the min over the runs (1e30: every try failed).
# The environment passes through (NWC_BACKEND, NWC_GEMM, NWC_ACT, NWC_CACHE, ...).
cd "$(dirname "$0")/.." || exit 1
reps=$1
shift
step() {   # step <graphopt> <net> <mode>
    for t in 1 2 3; do
        v=$(NWC_GRAPHOPT=$1 ./build/examples/nets/"$2" "$3" 8 2>&1 | grep -a '^net ' | sed 's/.*step_ms \([0-9.]*\).*/\1/')
        [ -n "$v" ] && { echo "$v"; return; }
        sleep 20
    done
    echo 1e30
}
for nm in "$@"; do
    set -- $nm
    off=1e30 on=1e30
    i=0
    while [ $i -lt "$reps" ]; do
        a=$(step 0 "$1" "$2")
        b=$(step 1 "$1" "$2")
        off=$(echo "$off $a" | awk '{print ($2 < $1) ? $2 : $1}')
        on=$(echo "$on $b" | awk '{print ($2 < $1) ? $2 : $1}')
        i=$((i + 1))
    done
    echo "$1 $2 $off $on"
done
