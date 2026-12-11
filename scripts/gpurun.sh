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
#      Both runs plan for the same memory, NWC_VRAM (see below).
#   2. for real, under the lock: the kernels are in the cache, the GPU's time is the run's.
# -n: the dry run only. The exit status is the real run's. The dry run needs COMMAND built with an mcc whose mcuda has
# MCUDA_DRY (microc wf/dry and later): an older one would run it on the GPU, outside the lock - so a COMMAND whose binary
# does not hold mcuda's dry-run message goes straight to the lock.
# The memory budget, NWC_VRAM, is fixed: yours if set, else the card's total less 1 GB (15104M on a 5060 Ti) - never
# the memory free at the time, which is other processes' and gave two arms of one A/B different plans (7936M and
# 15104M: a miscompile that showed in one plan only looked like nondeterminism, 2026-12-11). Under the lock, if less
# than that is free (a process outside the lock holds some), the run waits up to GPURUN_MEMWAIT seconds (600) for it,
# naming the processes, then fails (exit 75) rather than run a different plan. The budget is the first line of the
# run's output (stderr): "gpurun: NWC_VRAM=...".
#   sh scripts/gpurun.sh build/examples/winding train ckpt.pt --bench 5
G=1 T=1800 DRYONLY=0
while getopts g:t:n o; do
    case $o in g) G=$OPTARG ;; t) T=$OPTARG ;; n) DRYONLY=1 ;; *) echo "usage: gpurun.sh [-g GPU] [-t SECONDS] [-n] COMMAND [ARGS...]" >&2; exit 2 ;; esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || { echo "usage: gpurun.sh [-g GPU] [-t SECONDS] [-n] COMMAND [ARGS...]" >&2; exit 2; }
L=${GPURUN_LOG:-./gpurun-dry.log}
# GPU G's memory in MiB, FIELD total or free (scripts/gpumem.sh: mcuda-smi, on the NVIDIA driver's own interface)
gpumem() { sh "$(dirname "$0")/gpumem.sh" "$1" "memory.$2"; }
t0=$(date +%s)
b=$(command -v "$1" 2>/dev/null)
# the budget, fixed (above)
if [ -n "${NWC_VRAM:-}" ]; then
    V=$NWC_VRAM why="set by the caller"
else
    t=$(gpumem "$G" total)
    [ -n "$t" ] && [ "$t" -gt 2048 ] || { echo "gpurun: gpu$G's total memory unknown (scripts/gpumem.sh): set NWC_VRAM" >&2; exit 75; }
    V=$(( (t - 1024) / 256 * 256 ))M why="gpu$G's $t MiB less 1 GB"
fi
export NWC_VRAM=$V
echo "gpurun: NWC_VRAM=$V ($why), for the dry run and the real one" >&2
# (in MiB, for the check under the lock: 15104M, 15G, 8000000000)
vmib() { case $1 in *[Gg]) echo $(( ${1%[Gg]} * 1024 )) ;; *[Mm]) echo "${1%[Mm]}" ;; *[Kk]) echo $(( ${1%[Kk]} / 1024 )) ;; *) echo $(( $1 / 1048576 )) ;; esac; }
if [ -n "$b" ] && [ -f "$b" ] && grep -q 'a dry run (MCUDA_DRY)' "$b" 2>/dev/null; then
    env CUDA_VISIBLE_DEVICES=$G MCUDA_DRY=1 NWC_TUNE=cached NWC_SEARCH=cached nice -n 10 timeout "$T" "$@" > "$L" 2>&1
    rc=$?
    echo "gpurun: dry run $(($(date +%s) - t0)) s (exit $rc; its output: $L)" >&2
else
    echo "gpurun: $1 has no dry run (built with an mcc without MCUDA_DRY, or not a binary): straight to the lock" >&2
fi
t1=$(date +%s)
[ $DRYONLY = 1 ] && exit 0
# (under the lock: the budget's memory must be free - a process outside the lock may hold some; wait for it, then fail)
lockrun() {
    echo "gpurun: lock after $(( $(date +%s) - t1 )) s" >&2
    need=$(vmib "$V") w0=$(date +%s) said=
    while :; do
        f=$(gpumem "$G" free)
        [ -z "$f" ] || [ "$f" -ge "$need" ] && break
        if [ $(( $(date +%s) - w0 )) -ge "${GPURUN_MEMWAIT:-600}" ]; then
            echo "gpurun: FAIL gpu$G has $f MiB free under its lock, under the budget NWC_VRAM=$V, for ${GPURUN_MEMWAIT:-600} s: not run (a smaller plan would not be the same run). Its processes:" >&2
            sh "$(dirname "$0")/gpumem.sh" "$G" procs >&2
            exit 75
        fi
        [ -n "$said" ] || { echo "gpurun: gpu$G has $f MiB free, NWC_VRAM=$V needs $need: waiting (processes outside the lock hold it):" >&2; sh "$(dirname "$0")/gpumem.sh" "$G" procs >&2; said=1; }
        sleep 10
    done
    echo "gpurun: NWC_VRAM=$V ($why; ${f:-?} MiB free)" >&2
    CUDA_VISIBLE_DEVICES=$G "$@"
}
exec 9> /tmp/intgate-gpu$G.lock
flock 9 || exit 1
lockrun "$@"
