#!/bin/sh
# scripts/graphopt_bench.sh reps "net mode" ...: step time with NWC_GRAPHOPT off and on, alternating, `reps` runs each
# (build/examples/nets/<net> <mode> 8: min of the steps after warm-up); prints "net mode off_ms on_ms" with the min over
# the runs. The environment passes through (NWC_BACKEND, NWC_GEMM, NWC_ACT, NWC_CACHE, ...).
cd "$(dirname "$0")/.." || exit 1
reps=$1
shift
for nm in "$@"; do
    set -- $nm
    off=1e30 on=1e30
    i=0
    while [ $i -lt "$reps" ]; do
        a=$(NWC_GRAPHOPT=0 ./build/examples/nets/"$1" "$2" 8 2>&1 | grep -a '^net ' | sed 's/.*step_ms \([0-9.]*\).*/\1/')
        b=$(NWC_GRAPHOPT=1 ./build/examples/nets/"$1" "$2" 8 2>&1 | grep -a '^net ' | sed 's/.*step_ms \([0-9.]*\).*/\1/')
        off=$(echo "$off ${a:-1e30}" | awk '{print ($2 < $1) ? $2 : $1}')
        on=$(echo "$on ${b:-1e30}" | awk '{print ($2 < $1) ? $2 : $1}')
        i=$((i + 1))
    done
    echo "$1 $2 $off $on"
done
