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
#      Both runs plan for the same memory, NWC_VRAM (unset: the GPU's free memory now, less 512 MB).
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
# (the same memory budget for both runs, so that both plan the same kernels: unset, a step plans for the device's free
# memory, which a dry run - no context - does not know, and which differs by the time the lock comes. The GPU's free
# memory now, less 512 MB: the first try, a winding train, planned 4591 kernels dry and 4484 for real, 116 compiled under
# the lock)
if [ -z "${NWC_VRAM:-}" ]; then
    f=$(nvidia-smi -i "$G" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ -n "$f" ] && [ "$f" -gt 1024 ] && export NWC_VRAM=$(( (f - 512) / 256 * 256 ))M && echo "gpurun: NWC_VRAM=$NWC_VRAM for both runs" >&2
fi
t0=$(date +%s)
b=$(command -v "$1" 2>/dev/null)
if [ -n "$b" ] && [ -f "$b" ] && grep -q 'a dry run (MCUDA_DRY)' "$b" 2>/dev/null; then
    CUDA_VISIBLE_DEVICES=$G MCUDA_DRY=1 NWC_TUNE=cached NWC_SEARCH=cached nice -n 10 timeout "$T" "$@" > "$L" 2>&1
    rc=$?
    echo "gpurun: dry run $(($(date +%s) - t0)) s (exit $rc; its output: $L)" >&2
else
    echo "gpurun: $1 has no dry run (built with an mcc without MCUDA_DRY, or not a binary): straight to the lock" >&2
fi
t1=$(date +%s)
[ $DRYONLY = 1 ] && exit 0
flock /tmp/intgate-gpu$G.lock sh -c 'echo "gpurun: lock after $(( $(date +%s) - $1 )) s" >&2; shift; exec env CUDA_VISIBLE_DEVICES='"$G"' "$@"' sh "$t1" "$@"
