#!/bin/sh
# scripts/testmodes.sh [nwc test args...]: the GPU suite in several modes at once on one machine, each `nwc test` in a mode
# a process of its own (its tests forked, own TMPDIR each; the multinode tests use pre-bound ports and tokens, so the
# suites do not cross-talk), all sharing NWC_CACHE (safe with concurrent writers). Logs: $OUT/t-<mode>.log.
#   NWC_TEST_MODES  modes, comma separated (default def,fp8,mx4,go): def, fp8 (NWC_ACT=fp8), mx4 (NWC_ACT=mx4),
#                   go (NWC_GRAPHOPT=1), bf16 (NWC_GEMM=bf16), auto (NWC_PREC=auto: the GPU's default outside the tests,
#                   NWC_GEMM=bf16 and the precision table / rules), cpu (MCUDA_BACKEND=cpu NWC_BACKEND=cpu)
#   NWC_TEST_J      tests at once in each mode (default 2 per GPU mode)
#   OUT             the logs' directory (default .)
#   NWC_TEST_REQUIRE_GPU  default 1: a test skipped in a GPU mode fails (no silent "no GPU")
# Exit status: 0 when every mode passed.
here=$(cd "$(dirname "$0")/.." && pwd)
nwc=${NWC_BIN:-$here/build/nwc}
out=${OUT:-.}
modes=${NWC_TEST_MODES:-def,fp8,mx4,go}
mkdir -p "$out"
pids=
for m in $(echo "$modes" | tr , ' '); do
    case $m in
    def) e= ;;
    fp8) e=NWC_ACT=fp8 ;;
    mx4) e=NWC_ACT=mx4 ;;
    go) e=NWC_GRAPHOPT=1 ;;
    bf16) e=NWC_GEMM=bf16 ;;
    auto) e=NWC_PREC=auto ;;
    cpu) e="MCUDA_BACKEND=cpu NWC_BACKEND=cpu NWC_TEST_REQUIRE_GPU=0" ;;
    *) echo "testmodes: unknown mode $m" >&2; exit 2 ;;
    esac
    j=${NWC_TEST_J:-2}
    [ "$m" = cpu ] && j=${NWC_TEST_J_CPU:-0}
    env NWC_TEST_REQUIRE_GPU=${NWC_TEST_REQUIRE_GPU:-1} MCUDA_BACKEND=${MCUDA_BACKEND:-gpu} $e NWC_TEST_J=$j "$nwc" test "$@" > "$out/t-$m.log" 2>&1 &
    pids="$pids $!:$m"
done
rc=0
for pm in $pids; do
    wait "${pm%%:*}" || rc=1
    m=${pm#*:}
    echo "$m: $(grep -E '^[0-9]+ tests:' "$out/t-$m.log") ($(grep -E 's elapsed at' "$out/t-$m.log" | awk '{print $1}') s)"
    grep '^failed:' "$out/t-$m.log" | sed "s/^/  /"
done
exit $rc
