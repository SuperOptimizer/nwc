#!/usr/bin/env bash
# perfcheck.sh: GPU perf regression check against docs/perf-baseline.txt.
#   scripts/perfcheck.sh [--update] [-n RUNS] [-t PCT]
# Runs convbench (P=64, C=16 and 64; bf16 and fp8 activations; fwd / dgrad / wgrad) and tinyconv's step, RUNS times each
# (default 3), takes the minimum, and fails if any is more than PCT % (default 10) slower than the baseline. --update rewrites
# the baseline. Needs build/examples (make examples); NWC_CACHE as set (default ~/.cache/nwc, so tuned kernels are reused).
set -u
cd "$(dirname "$0")/.."
runs=3 tol=10 update=0
while [ $# -gt 0 ]; do
    case $1 in
        --update) update=1 ;;
        -n) shift; runs=$1 ;;
        -t) shift; tol=$1 ;;
        *) echo "usage: $0 [--update] [-n RUNS] [-t PCT]" >&2; exit 2 ;;
    esac
    shift
done
base=docs/perf-baseline.txt
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MCUDA_BACKEND=gpu NWC_BACKEND=gpu
make -s examples >/dev/null || exit 2
out=$(mktemp)
trap 'rm -f "$out"' EXIT
for cfg in bf16 fp8; do
    if [ $cfg = bf16 ]; then envs="NWC_GEMM=bf16"; else envs="NWC_GEMM=bf16 NWC_ACT=fp8"; fi
    for ((i = 0; i < runs; i++)); do
        env $envs build/examples/convbench 64 | awk -v cfg=$cfg '$1 == 64 && ($2 == "16->16" || $2 == "64->64") { split($2, c, "-"); print "conv-" cfg "-C" c[1] "-" $3, $4 }' >>"$out" || exit 2
    done
done
for ((i = 0; i < runs; i++)); do
    build/examples/tinyconv 100 | awk '/^min step/ { print "tinyconv-step", $3 }' >>"$out"
done
cur=$(awk '{ if (!($1 in m) || $2 < m[$1]) m[$1] = $2 } END { for (k in m) printf "%s %.3f\n", k, m[k] }' "$out" | sort)
if [ $update = 1 ]; then
    printf '%s\n' "$cur" >"$base"
    echo "wrote $base"
    exit 0
fi
[ -f "$base" ] || { echo "no $base (run with --update)" >&2; exit 2; }
printf '%s\n' "$cur" | awk -v tol="$tol" -v base="$base" '
    BEGIN { while ((getline l < base) > 0) { split(l, a, " "); b[a[1]] = a[2] } }
    { r = ($1 in b) ? $2 / b[$1] : 0
      st = !($1 in b) ? "new" : r > 1 + tol / 100 ? "SLOWER" : "ok"
      if (st == "SLOWER") bad++
      printf "%-24s %9.3f ms  baseline %9.3f  x%.2f  %s\n", $1, $2, ($1 in b) ? b[$1] : 0, r, st }
    END { if (bad) { printf "%d slower than baseline by more than %d%%\n", bad, tol; exit 1 } print "perf ok" }'
