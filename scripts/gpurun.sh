#!/bin/sh
# scripts/gpurun.sh [-g GPU] [-t SECONDS] [-n] COMMAND [ARGS...]: COMMAND on forlindesk2's GPU GPU (default 1) under its lock
# (/tmp/intgate-gpuGPU.lock, the one the gate and the agents share), with its compiles done first, outside the lock.
#
# A cold nwc run spends minutes before its first launch - the trace, lowering, planning, mcc and own SASS for thousands of
# kernels - and an agent's job held gpu1's lock for all of it while a dozen others waited with the GPU at 0 %. Here
# COMMAND runs twice:
#   1. dry, without the lock (MCUDA_DRY=1, mcuda hw/dry.c): the program runs on the host as it would on the GPU - same
#      device name, attributes and memory, so the same plans and kernels - and its kernels are compiled into the caches
#      (NWC_CACHE, MCUDA_CACHE), but the GPU does nothing (no context, no memory, launches that do nothing; what it
#      computes is zeros, so its output is thrown away: gpurun-dry.log). Tuning and the schedule search are read from
#      the cache only (NWC_TUNE=cached NWC_SEARCH=cached): a dry run times nothing, so a kernel the real run then tunes
#      for the first time is compiled under the lock (once: its picks are cached after). At most SECONDS (default 1800).
#      Both runs plan for the same memory, NWC_VRAM (unset: the card's total less 1 GB, lowered under the lock to what
#      is free there if less).
#   2. for real, under the lock: the kernels are in the cache, the GPU's time is the run's.
# -n: the dry run only. The exit status is the real run's. The dry run needs COMMAND built with an mcc whose mcuda has
# MCUDA_DRY (microc wf/dry and later): an older one would run it on the GPU, outside the lock - so a COMMAND whose binary
# does not hold mcuda's dry-run message goes straight to the lock.
#   sh scripts/gpurun.sh build/examples/winding train ckpt.pt --bench 5
G=1 T=1800 DRYONLY=0
while getopts g:t:n o; do
    case $o in g) G=$OPTARG ;; t) T=$OPTARG ;; n) DRYONLY=1 ;; *) echo "usage: gpurun.sh [-g GPU] [-t SECONDS] [-n] COMMAND [ARGS...]" >&2; exit 2 ;; esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || { echo "usage: gpurun.sh [-g GPU] [-t SECONDS] [-n] COMMAND [ARGS...]" >&2; exit 2; }
L=${GPURUN_LOG:-./gpurun-dry.log}
# GPU G's memory in MiB, FIELD total or free: mcuda-smi (microc, on the NVIDIA driver's own interface) beside mcc or on
# PATH, else nvidia-smi (until every mcc in use has mcuda-smi)
gpumem() {
    m=$(command -v mcuda-smi 2>/dev/null || ls "$(dirname "$(readlink -f "${NWC_MCC:-$HOME/.local/mcc/mcc}")")/mcuda-smi" 2>/dev/null)
    if [ -n "$m" ]; then "$m" -i "$1" --query "memory.$2" 2>/dev/null | head -1
    else nvidia-smi -i "$1" --query-gpu="memory.$2" --format=csv,noheader,nounits 2>/dev/null | head -1; fi
}
t0=$(date +%s)
b=$(command -v "$1" 2>/dev/null)
D=
if [ -n "$b" ] && [ -f "$b" ] && grep -q 'a dry run (MCUDA_DRY)' "$b" 2>/dev/null; then

    # (both runs plan for one budget, so that the real one finds every kernel compiled: unset, a step plans for the
    # device's free memory, which a dry run - no context - does not know. The card's total less 1 GB, not its free memory
    # now: that is the other jobs', and it gave a run 8960M while another held gpu1. Under the lock the real run keeps
    # it if that much is free then, else plans for what is: compiles under the lock, but no OOM)
    if [ -z "${NWC_VRAM:-}" ]; then
        t=$(gpumem "$G" total)
        [ -n "$t" ] && [ "$t" -gt 2048 ] && D=$(( (t - 1024) / 256 * 256 )) && echo "gpurun: dry run plans for NWC_VRAM=${D}M (gpu$G's $t MiB less 1 GB)" >&2
    fi
    env CUDA_VISIBLE_DEVICES=$G ${D:+NWC_VRAM=${D}M} MCUDA_DRY=1 NWC_TUNE=cached NWC_SEARCH=cached nice -n 10 timeout "$T" "$@" > "$L" 2>&1
    rc=$?
    echo "gpurun: dry run $(($(date +%s) - t0)) s (exit $rc; its output: $L)" >&2
else
    echo "gpurun: $1 has no dry run (built with an mcc without MCUDA_DRY, or not a binary): straight to the lock" >&2
fi
t1=$(date +%s)
[ $DRYONLY = 1 ] && exit 0
# (under the lock: the budget checked against the memory free now - another process outside the lock may hold some)
lockrun() {
    echo "gpurun: lock after $(( $(date +%s) - t1 )) s" >&2
    if [ -n "$D" ]; then
        f=$(gpumem "$G" free)
        if [ -n "$f" ] && [ "$f" -lt $((D + 256)) ]; then
            echo "gpurun: gpu$G has $f MiB free, under the dry run's ${D} MiB: NWC_VRAM=$((f - 512))M (its plan may compile here)" >&2
            D=$((f - 512))
        fi
        export NWC_VRAM=${D}M
    fi
    CUDA_VISIBLE_DEVICES=$G "$@"
}
exec 9> /tmp/intgate-gpu$G.lock
flock 9 || exit 1
lockrun "$@"
