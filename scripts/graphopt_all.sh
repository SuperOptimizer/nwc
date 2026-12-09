#!/bin/sh
# scripts/graphopt_all.sh outdir: the measurements of docs/graphopt.md on a GPU: the test suite under NWC_GRAPHOPT=1, the
# decision on every net (bf16, fp8), then step times off / on (3 runs) where a rewrite was accepted.
cd "$(dirname "$0")/.." || exit 1
o=$1
mkdir -p "$o"
export NWC_BACKEND=gpu MCUDA_BACKEND=gpu NWC_GEMM=bf16
NWC_GRAPHOPT=1 ./build/nwc test > "$o/test.txt" 2>&1
sh scripts/graphopt_dry.sh > "$o/dry_bf16.txt" 2>&1
NWC_ACT=fp8 sh scripts/graphopt_dry.sh > "$o/dry_fp8.txt" 2>&1
NWC_GRAPHOPT_ALGO=taso sh scripts/graphopt_dry.sh > "$o/dry_taso.txt" 2>&1
for p in bf16 fp8; do
    grep -a accepted "$o/dry_$p.txt" | awk '{print $1" "$2}' | tr -d : > "$o/acc_$p.txt"
    IFS='
'
    if [ $p = fp8 ]; then export NWC_ACT=fp8; fi
    sh scripts/graphopt_bench.sh 3 $(cat "$o/acc_$p.txt") > "$o/bench_$p.txt" 2>&1
    unset IFS
done
echo finished > "$o/done"
