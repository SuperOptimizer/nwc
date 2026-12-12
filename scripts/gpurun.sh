#!/bin/sh
# scripts/gpurun.sh [-g any|0|1] [-c] [-e SECONDS] [-t SECONDS] [-n] COMMAND [ARGS...]: COMMAND on one of forlindesk2's
# GPUs under its lock (/tmp/intgate-gpuN.lock, the one the gate queue and the agents share), its compiles done first,
# outside the lock.
#
# Which GPU (-g): vast[:TYPE] a vast.ai instance (scripts/vast/run.sh: the warm pool, the pushed commit built there;
# TYPE big or NxGPU, e.g. 4x5090); any (the default) takes whichever of gpu0 and gpu1 frees first; 0 or 1 that one. An A/B's arms share a
# GPU: run them all in one call (gpurun.sh sh ab.sh - the GPU the call got, -e covering the script), or, a script calling
# gpurun.sh for each arm, -g same:KEY on every call: the first takes any GPU and records it (/tmp/gpurun-same/KEY), the
# later ones wait for that one. Not -g 1: every A/B pinned there left gpu0 idle again (2026-12-11). gpu0 is the gate
# queue's first: a job takes it only while no gate is queued or running (scripts/gateq.sh: the queue holds gpu0's lock
# from a request's arrival until the queue is empty), and a gate that arrives waits only for the jobs on gpu0 then, at
# most GATEQ_GPU0_CAP seconds (1800) from each one's start: a job past that when a gate waits is stopped (its process
# group, TERM then KILL; the job's output says so, exit 143). -e SECONDS: the job's expected time; above the cap, it
# takes gpu0 only while no gate is queued, and is stopped as any other past the cap when one comes. The GPU the job got is the first line under the lock: "gpurun: gpuN ...".
# Waiters are served first come first served (/tmp/gpurun-wait: a waiter takes a GPU only when no older waiter could).
# A reserved GPU (/data/nwc-gateq/reserve-gpuN, its first word the owner's tag: gpu1 is "mega"'s, the 3D-ink project's long
# training runs, 2026-12-11) is its owner's alone: -g any leaves it out, -g N of it refuses, and its owner's jobs take it
# with -g TAG (the GPUs reserved for TAG) or GPURUN_OWNER=TAG. With gpu1 reserved, everyone else's jobs share gpu0 with the
# gate queue: a timing job fits between gates (the 30-minute stop below); -e past the cap waits for an idle queue.
#
# Exclusive or shared (-c): a timing job (a bench, an A/B, a profile, tuning) is exclusive, as before: the GPU is its
# alone. A job whose result does not depend on timing (a --ref check, a test, a determinism or fit check) passes -c:
# shared jobs run together on a GPU (flock -s on its lock: never alongside an exclusive job, which takes it -x) within
# its memory: each holds its NWC_VRAM (yours if set, else GPURUN_SHARE_VRAM, 4096M), and a shared job starts only when
# the GPU's other shared jobs' budgets and its own fit in the card's memory less 1 GB. Use -c for every job that does not
# time anything: correctness jobs waiting behind timing runs one at a time was half of gpu1's queue (2026-12-11).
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
# The memory budget, NWC_VRAM, is fixed: yours if set, else (exclusive) the smaller card's total less 1 GB (15104M on a
# 5060 Ti) - never the memory free at the time, which is other processes' and gave two arms of one A/B different plans
# (7936M and 15104M: a miscompile that showed in one plan only looked like nondeterminism, 2026-12-11). Under the lock, if
# less than that is free (a process outside the lock holds some), the run waits up to GPURUN_MEMWAIT seconds (600) for
# it, naming the processes, then fails (exit 75) rather than run a different plan. The budget is the first line of the
# run's output (stderr): "gpurun: NWC_VRAM=...".
# A GPU the health preflight refuses (scripts/gpupreflight.sh: a recent Xid for it or hung task, a D-state process holding an
# NVIDIA device) runs nothing: exit 76.
#   sh scripts/gpurun.sh build/examples/winding train ckpt.pt --bench 5
#   sh scripts/gpurun.sh -c build/examples/winding infer ckpt.pt --ref DIR
G=any T=1800 DRYONLY=0 SH=0 EST=0
use() { echo "usage: gpurun.sh [-g any|0|1|same:KEY|TAG] [-c] [-e SECONDS] [-t SECONDS] [-n] COMMAND [ARGS...]" >&2; exit 2; }
while getopts g:t:e:nc o; do
    case $o in g) G=$OPTARG ;; t) T=$OPTARG ;; e) EST=$OPTARG ;; n) DRYONLY=1 ;; c) SH=1 ;; *) use ;; esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || use
# (same:KEY: the GPU the first call with KEY got, recorded in /tmp/gpurun-same/KEY; the first one takes any)
SK=
Q=${GATEQ:-/data/nwc-gateq} CAP=${GATEQ_GPU0_CAP:-1800}
# (-g vast[:TYPE]: on a vast instance of the warm pool, scripts/vast/run.sh - TYPE big, or NxGPU such as 4x5090 for a
# scaling test; the commit as pushed to GitHub, built there; the GPU the job's alone)
case $G in vast) exec sh "$(dirname "$0")/vast/run.sh" "$@" ;; vast:?*) exec sh "$(dirname "$0")/vast/run.sh" -t "${G#vast:}" "$@" ;; esac
# (reservations: GATEQ/reserve-gpuN, "TAG [MEMBER...]": the GPU is TAG's - its own jobs, -g TAG - and, a shared pool,
# its MEMBERs', the first of them served first: gpu1 "mega" is mega's alone; gpu0 "recon mega" is the desk pool,
# mega's and recon's, mega's jobs ahead of recon's (2026-12-11). No file: anyone's)
resv() { r=; [ -s "$Q/reserve-gpu$1" ] && read -r r _ < "$Q/reserve-gpu$1"; echo "$r"; }
mayuse() {   # G OWNER: may OWNER's job take GPU G
    [ -s "$Q/reserve-gpu$1" ] || return 0
    [ -n "$2" ] && case " $(head -1 "$Q/reserve-gpu$1") " in *" $2 "*) return 0 ;; esac
    return 1
}
prio() { set -- $(head -1 "$Q/reserve-gpu$1" 2>/dev/null); echo "${2:-}"; }   # (G's first member: its jobs go first)
OWN=${GPURUN_OWNER:-}
case $G in same:?*) SK=${GPURUN_DIR:-/tmp}/gpurun-same/${G#same:}; mkdir -p "${SK%/*}" 2>/dev/null; G=any; [ -s "$SK" ] && G=$(cat "$SK")
    mayuse "$G" "$OWN" || G=any ;; esac   # (a key bound to a GPU reserved since: any)
case $G in
any) GS= ; for g in 1 0; do mayuse $g "$OWN" && GS="$GS $g"; done; GS=${GS# } ;;
0|1) mayuse "$G" "$OWN" || { echo "gpurun: gpu$G is reserved ($Q/reserve-gpu$G: $(head -1 "$Q/reserve-gpu$G")): -g with its tag or a member's, or GPURUN_OWNER" >&2; exit 2; }
     GS=$G ;;
[a-z]*) case $G in desk) [ -n "$OWN" ] || OWN=desk ;; *) OWN=$G ;; esac
     GS=; for g in 1 0; do mayuse $g "$OWN" && [ -s "$Q/reserve-gpu$g" ] && GS="$GS $g"; done; GS=${GS# }
     [ -n "$GS" ] || { echo "gpurun: no GPU is reserved for $G ($Q/reserve-gpuN)" >&2; exit 2; } ;;
*) use ;;
esac
# (no desk GPU for this caller - forlindesk2 is mega's and recon's: -g any goes to vast)
if [ -z "$GS" ] && [ "$G" = any ]; then echo "gpurun: the desk GPUs are reserved (mega, recon): on vast instead (-g vast)" >&2; exec sh "$(dirname "$0")/vast/run.sh" "$@"; fi
[ -n "$GS" ] || { echo "gpurun: every GPU is reserved ($Q/reserve-gpu*): the desk is mega's and recon's (-g mega, -g recon); others: -g vast" >&2; exit 2; }
L=${GPURUN_LOG:-./gpurun-dry.log}
# GPU G's memory in MiB, FIELD total or free (scripts/gpumem.sh: mcuda-smi, on the NVIDIA driver's own interface)
gpumem() { sh "$(dirname "$0")/gpumem.sh" "$1" "memory.$2"; }
vmib() { case $1 in *[Gg]) echo $(( ${1%[Gg]} * 1024 )) ;; *[Mm]) echo "${1%[Mm]}" ;; *[Kk]) echo $(( ${1%[Kk]} / 1024 )) ;; *) echo $(( $1 / 1048576 )) ;; esac; }
t0=$(date +%s)
b=$(command -v "$1" 2>/dev/null)
# the cards' memory: the smallest of those the job may take (the dry run plans for any of them)
TOT=
for g in $GS; do
    t=${GPURUN_TOTAL:-$(gpumem "$g" total)}   # (GPURUN_TOTAL: the card's MiB, for a test without a GPU)
    [ -n "$t" ] && [ "$t" -gt 2048 ] || { echo "gpurun: gpu$g's total memory unknown (scripts/gpumem.sh): set NWC_VRAM, or -g the other" >&2; exit 75; }
    [ -z "$TOT" ] || [ "$t" -lt "$TOT" ] && TOT=$t
done
CARD=$(( (TOT - 1024) / 256 * 256 ))   # (MiB: a card's memory less 1 GB, what one exclusive job or every shared one may use)
if [ -n "${NWC_VRAM:-}" ]; then V=$NWC_VRAM why="set by the caller"
elif [ $SH = 1 ]; then V=${GPURUN_SHARE_VRAM:-4096M} why="a shared job's (GPURUN_SHARE_VRAM)"
else V=${CARD}M why="the card's $TOT MiB less 1 GB"
fi
export NWC_VRAM=$V
need=$(vmib "$V")
[ "$need" -le "$CARD" ] || { echo "gpurun: NWC_VRAM=$V is more than the card's ${CARD}M" >&2; exit 2; }
echo "gpurun: NWC_VRAM=$V ($why), for the dry run and the real one; $([ $SH = 1 ] && echo shared || echo exclusive) on gpu $G" >&2
DG=${GS%% *}
if [ -n "$b" ] && [ -f "$b" ] && grep -q 'a dry run (MCUDA_DRY)' "$b" 2>/dev/null; then
    env CUDA_VISIBLE_DEVICES=$DG MCUDA_DRY=1 NWC_TUNE=cached NWC_SEARCH=cached nice -n 10 timeout "$T" "$@" > "$L" 2>&1
    rc=$?
    echo "gpurun: dry run $(($(date +%s) - t0)) s (exit $rc; its output: $L)" >&2
else
    echo "gpurun: $1 has no dry run (built with an mcc without MCUDA_DRY, or not a binary): straight to the lock" >&2
fi
t1=$(date +%s)
[ $DRYONLY = 1 ] && exit 0

# ---- the lock: first come first served among the waiters; gpu0 only while the gate queue is empty ----
WL=${GPURUN_DIR:-/tmp}/gpurun-wait JD=${GPURUN_DIR:-/tmp}/gpurun-jobs LD=${GPURUN_DIR:-/tmp}   # (GPURUN_DIR: a test's)
mkdir -p "$WL" "$JD" 2>/dev/null
me=$WL/$(date +%s%N)-$$
# (a waiter's file: "v3 GPUS SH EST OWNER COMMAND" (v2: no OWNER), GPUS comma-separated: the first line a waiter behind reads (older); the
# old "GPUS SH COMMAND", GPUS space-separated, matched a GPU number anywhere in it - SH's 0 too - so a -g 1 job held gpu0
# for every waiter behind it while gpu0 sat idle, 2026-12-11)
echo "v3 $(echo $GS | tr ' ' ,) $SH $EST ${OWN:--} $*" | tr '\n' ' ' > "$me"
trap 'rm -f "$me"' EXIT
trap 'exit 130' INT TERM HUP
# (gpu0's queue has a gate: a request queued and a runner gating - a request left without a runner, the runner's lock free,
# holds nobody off gpu0)
gated() { grep -qsw gpu0 "$Q/gpus" && [ -n "$(ls -A "$Q/req" 2>/dev/null)" ] && ! flock -n "$Q/runner.lock" true 2>/dev/null; }
older() {   # G: a live waiter ahead of this one that could take G now - one that came before, or on a pool GPU one of its
            # first member's when this one is not (gpu0: none past the cap while gates use it)
    pm=$(prio "$1") past=0
    for w in $(ls "$WL" | sort); do
        [ "$WL/$w" = "$me" ] && { [ -n "$pm" ] && [ "$OWN" != "$pm" ] || return 1; past=1; continue; }
        kill -0 "${w##*-}" 2>/dev/null || { rm -f "$WL/$w"; continue; }
        read -r v a b c d _ < "$WL/$w"
        [ $past = 1 ] && [ "$v $d" != "v3 $pm" ] && continue   # (behind this one: only the pool's first member's)
        [ -n "$pm" ] && [ "$OWN" = "$pm" ] && [ "$v $d" != "v3 $pm" ] && continue   # (this one is: only its own kind ahead)
        if [ "$v" = v3 ] || [ "$v" = v2 ]; then wg=$(echo "$a" | tr , ' ') we=$c
        else   # (an older gpurun.sh's "GPUS SH COMMAND": "1 0 0 ..." is any, else the first field)
            case "$a $b" in [01]\ [01]) wg="$v $a" ;; *) wg=$v ;; esac
            we=0
        fi
        case " $wg " in *" $1 "*) ;; *) continue ;; esac
        [ "$1" = 0 ] && gated && continue   # (gpu0 while a gate waits: nobody's)
        return 0
    done
    return 1
}
used() {   # G: the MiB the live shared jobs on G hold (their /tmp/gpurun-jobs files: start, MiB, mode, command)
    u=0
    for j in $(ls "$JD" 2>/dev/null | grep "^gpu$1-"); do
        kill -0 "${j##*-}" 2>/dev/null || { rm -f "$JD/$j"; continue; }
        read -r _ m _ < "$JD/$j"; u=$((u + ${m:-0}))
    done
    echo $u
}
GOT= said=
while [ -z "$GOT" ]; do
    for g in $GS; do
        [ "$g" = 0 ] && gated && continue
        older "$g" && continue
        exec 9> "$LD/intgate-gpu$g.lock"
        if [ $SH = 1 ]; then
            flock -s -n 9 || continue
            # (the ledger under its own lock: two shared jobs starting at once must not both fit)
            exec 8> "$LD/intgate-gpu$g.share"
            flock 8
            [ $(( $(used "$g") + need )) -le "$CARD" ] || { exec 8>&- 9>&-; continue; }
        else
            flock -x -n 9 || continue
        fi
        [ "$g" = 0 ] && gated && { exec 8>&- 9>&-; continue; }   # (a gate came meanwhile)
        GOT=$g
        break
    done
    [ -n "$GOT" ] && break
    [ -n "$said" ] || { echo "gpurun: waiting for gpu $G ($(ls "$WL" | wc -l) waiting: sh scripts/gpuq.sh)" >&2; said=1; }
    sleep 2
done
rm -f "$me"
G=$GOT
# (a GPU whose driver shows trouble - an Xid for it or a hung task in the last 30 min, a D-state process holding an NVIDIA
# device - is not handed out: a new CUDA context there can wedge every CUDA process on the host. scripts/gpupreflight.sh)
if ! pf=$(sh "$(dirname "$0")/gpupreflight.sh" "$G" 2>&1); then
    echo "gpurun: gpu$G refused by the health preflight: $(echo "$pf" | grep refused). Not run; tell the user (a GPU reset may be needed)" >&2
    exit 76
fi
[ -n "$SK" ] && [ ! -s "$SK" ] && echo "$G" > "$SK"
echo "gpurun: gpu$G, $([ $SH = 1 ] && echo "shared ($(used "$G") MiB of ${CARD} held by the others)" || echo exclusive), lock after $(( $(date +%s) - t1 )) s" >&2

# (the budget's memory must be free - a process outside the lock may hold some; wait for it, then fail)
w0=$(date +%s) said=
while [ $SH = 0 ]; do
    f=$([ -n "${GPURUN_TOTAL:-}" ] || gpumem "$G" free)
    [ -z "$f" ] || [ "$f" -ge "$need" ] && break
    if [ $(( $(date +%s) - w0 )) -ge "${GPURUN_MEMWAIT:-600}" ]; then
        echo "gpurun: FAIL gpu$G has $f MiB free under its lock, under the budget NWC_VRAM=$V, for ${GPURUN_MEMWAIT:-600} s: not run (a smaller plan would not be the same run). Its processes:" >&2
        sh "$(dirname "$0")/gpumem.sh" "$G" procs >&2
        exit 75
    fi
    [ -n "$said" ] || { echo "gpurun: gpu$G has $f MiB free, NWC_VRAM=$V needs $need: waiting (processes outside the lock hold it):" >&2; sh "$(dirname "$0")/gpumem.sh" "$G" procs >&2; said=1; }
    sleep 10
done
# the job in its own process group (setsid), recorded in /tmp/gpurun-jobs/gpuG-PGID: the shared ledger, and what the gate
# queue stops when a gate has waited past the job's cap on gpu0 (scripts/gateq.sh holder: it writes the file's .killed)
CUDA_VISIBLE_DEVICES=$G setsid "$@" < /dev/null 8>&- &
c=$!
J=$JD/gpu$G-$c
echo "$(date +%s) $need $([ $SH = 1 ] && echo shared || echo excl) $*" > "$J"
exec 8>&-   # (the ledger's lock: the job is on it now)
trap 'kill -TERM -$c 2>/dev/null; rm -f "$J" "$J.killed"; exit 130' INT TERM HUP
trap 'rm -f "$J" "$J.killed"' EXIT
wait $c; rc=$?
if [ -f "$J.killed" ]; then
    echo "gpurun: STOPPED by the gate queue: the job ran on gpu$G past GATEQ_GPU0_CAP (${CAP} s) while a gate waited for gpu0 ($(cat "$J.killed")). Run it on gpu1 (-g 1), or give -e SECONDS" >&2
    rc=143
fi
exit $rc
