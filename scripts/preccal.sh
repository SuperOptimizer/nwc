#!/bin/sh
# scripts/preccal.sh OUT NET...: the one-time precision calibration of examples/nets (prec.c's table, src/prectab.inc). Per net,
# netbench (train and infer, step time and the roofline floor) three times, untuned: NWC_PREC=search (NWC_PREC_VERBOSE: every
# site's errors, the candidates' times and A/B deviations, the choice, the graph's signature), NWC_GEMM=bf16 with f32 sites, and
# f32 (PRECCAL_CFGS=auto: the default, unset NWC_PREC, the table checked). Logs: OUT/NET-CFG/ (bench.md, netbench.*/NET-MODE.err); OUT/times. scripts/prectab.py OUT makes the table.
O=${1:?usage: preccal.sh OUT NET...}; shift
mkdir -p "$O"
B=$(cd "$(dirname "$0")/.." && pwd)/build/examples
export NWC_TUNE=${NWC_TUNE:-0} NWC_SEARCH=${NWC_SEARCH:-0} NETBENCH_TIMEOUT=${NETBENCH_TIMEOUT:-1500}
unset NWC_ACT NWC_GRAPHOPT NWC_JOINT
for n in "$@"; do
    for c in ${PRECCAL_CFGS:-search bf16 f32}; do
        case $c in
        search) e="NWC_GEMM=bf16 NWC_PREC=search NWC_PREC_VERBOSE=1 NET_PRETRAIN=${NET_PRETRAIN:-200}" ;;   # (inference on 200 f32-trained steps)
        bf16) e="NWC_GEMM=bf16 NWC_PREC=f32" ;;
        f32) e="NWC_GEMM=f32 NWC_PREC=f32" ;;
        floor) e="NWC_GEMM=bf16 NWC_PREC=search" ;;   # (after search: the cached choice's step and floor, no pretraining)
        auto) e="NWC_PREC= NWC_PREC_VERBOSE=1" ;;   # (the default: unset)
        esac
        d=$O/$n-$c; mkdir -p "$d"
        t0=$(date +%s)
        env $e NWC_PREC_ALL=1 NWC_PREC_EST=1 TMPDIR="$d" "$B/netbench" -s ${PRECCAL_STEPS:-5} -m ${PRECCAL_MODES:-both} "$n" > "$d/bench.md" 2>&1
        echo "$n $c ${PRECCAL_MODES:-both} $(($(date +%s) - t0)) s" >> "$O/times"
    done
done
