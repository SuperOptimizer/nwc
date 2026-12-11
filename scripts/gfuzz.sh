#!/bin/sh
# scripts/gfuzz.sh [nwc fuzz args...]: `nwc fuzz` (random graphs, the reference against the backend; src/gfuzz.c) in each
# mode of NWC_FUZZ_MODES (default f32,def,fp8,mx4,go: f32 GEMMs, where the tolerance is tightest (2e-4), and the
# modes of scripts/testmodes.sh), one after the other on one GPU.
# Failures and their reductions in $OUT/<mode>/ (default ./gfuzz), the log $OUT/<mode>.log. Never tunes (NWC_TUNE=0,
# NWC_SEARCH=0). Exit status: 0 when no mode found a failure.
here=$(cd "$(dirname "$0")/.." && pwd)
nwc=${NWC_BIN:-$here/build/nwc}
out=${OUT:-gfuzz}
rc=0
for m in $(echo "${NWC_FUZZ_MODES:-f32,def,fp8,mx4,go}" | tr , ' '); do
    case $m in
    def) e= ;;
    fp8) e=NWC_ACT=fp8 ;;
    mx4) e=NWC_ACT=mx4 ;;
    go) e=NWC_GRAPHOPT=1 ;;
    bf16) e=NWC_GEMM=bf16 ;;
    f32) e=NWC_GEMM=f32 ;;
    auto) e=NWC_PREC=auto ;;
    cpu) e="MCUDA_BACKEND=cpu NWC_BACKEND=cpu" ;;
    *) echo "gfuzz: unknown mode $m" >&2; exit 2 ;;
    esac
    mkdir -p "$out/$m"
    env NWC_TUNE=0 NWC_SEARCH=0 $e "$nwc" fuzz -o "$out/$m" "$@" > "$out/$m.log" 2>&1 || rc=1
    echo "$m: $(tail -1 "$out/$m.log")"
    grep '^seed' "$out/$m.log" | sed 's/^/  /'
done
exit $rc
