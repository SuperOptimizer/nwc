#!/bin/sh
# scripts/graphopt_dry.sh [net ...]: NWC_GRAPHOPT's decision on each net's first step, both modes, without running it
# (NWC_GRAPHOPT_DRY=1: the report, then exit): nodes, rules, kernels and roofline ms before / after, search time.
# The environment passes through (NWC_BACKEND, NWC_GEMM, NWC_ACT, NWC_GRAPHOPT_ALGO, ...).
cd "$(dirname "$0")/.." || exit 1
nets="$*"
[ -z "$nets" ] && nets=$(ls examples/nets/*.c | sed 's|.*/||; s|\.c$||')
for n in $nets; do
    for m in train infer; do
        printf '%s %s: ' "$n" "$m"
        NWC_GRAPHOPT=${NWC_GRAPHOPT:-1} NWC_GRAPHOPT_DRY=1 NWC_GRAPHOPT_CACHE=0 ./build/examples/nets/"$n" "$m" 1 2>&1 | grep -a 'nwc graphopt' | tail -1
    done
done
