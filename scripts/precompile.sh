#!/bin/sh
# scripts/precompile.sh [-G GPU] [-n GPUS] [-m MCCREV] [-V NWC_VRAM] [-c CACHE] [-p] [-j CORES] [-t SECONDS] -- COMMAND [ARGS...]:
# COMMAND's kernels compiled on this machine's CPU for the GPU it will run on, before that GPU is rented - so the rented
# GPU's clock pays none of the compile.
#
# COMMAND (a built nwc program: an example, a net, megadv; run from the checkout it was built in) runs dry (MCUDA_DRY=1,
# mcuda hw/dry.c: the program runs on the host as on the GPU, its kernels compiled into the caches, nothing launched; what
# it computes is zeros, so its output is thrown away, CACHE/.precompile.log) into CACHE, by default
# /data/nwc-precompile/mcc-MCCREV: one cache per compiler, every precompile adding to it. Then (-p) the files the run added
# go to Hugging Face as one bundle under mcc-MCCREV (scripts/hfcache.sh put verditelabs/nwc-warm), which an instance's
# setup pulls (the coordinator's [repos.nwc] pre: hfcache.sh get) before the job starts.
#
# What makes the dry run's kernels the GPU's:
#   - the same GPU: -G GPU, the target's description (scripts/gpus/GPU.dev, or a file: written by a dry run on that GPU
#     with MCUDA_DRY_SAVE=FILE): its name, memory, SMs and limits answer the run's device queries (MCUDA_DRY_AS), and no
#     driver is opened - so any machine, with a GPU or none, compiles for it. The SMs decide tiles and plans: megadv's SSL
#     step plans 3566 kernels on an RTX 5090, 3562 on a 5060 Ti at the same NWC_VRAM; a dry run as the 5090 on forlindesk2
#     made the 5090's 828 cubins, the same bytes (microc 4582d73 + a8bb7ae). Without -G: this machine's GPU.
#     -n GPUS: the target's count (data-parallel jobs; default 1)
#   - the same cubins: own SASS is keyed by the compute capability alone (microc 4582d73 on; before, by the GPU's name and
#     driver version, and a 5060 Ti's cubins served no 5090)
#   - the same plan: NWC_VRAM (-V; default the job's own NWC_VRAM if set) the memory the target GPU plans for - the plan
#     decides which kernels there are (recompute, fusion at the budget). A job that leaves NWC_VRAM unset plans for its
#     GPU's free memory: pass -V with the target card's total less 1 GB (5090: 31000M)
#   - the same mode: the job's NWC_* environment (NWC_ACT, NWC_PLAN, NWC_GRAPHOPT, ...) set for this command too
#   - tuning: none here (NWC_TUNE=cached NWC_SEARCH=cached: a dry run times nothing). A job that tunes compiles its
#     candidates on the GPU; instances run NWC_TUNE=cached (the coordinator's env), so they compile nothing past this.
# At most CORES cores (-j, default 8: forlindesk2's GPUs' jobs need the rest) at nice 19; the dry run's host memory is the
# program's (megadv's SSL step ~4 GB). Prints the kernels compiled and the time.
# -t SECONDS: the dry run's deadline (default PRECOMPILE_TIMEOUT, 3600): a run that hangs dry (nwc's lift_wide_gpu did,
# to a 900 s timeout, 2026-12-13) is killed with what it spawned, said so, and the kernels it compiled before are kept
# (and put, with -p); exit 3 then, after the put.
#   sh scripts/precompile.sh -G rtx5090 -V 31000M -p -- build/examples/megadv ssl none --batch 1 --train full --steps 1
set -u
M= V=${NWC_VRAM:-} C= PUT=0 J=8 G= NG=1 TMO=${PRECOMPILE_TIMEOUT:-3600}
use() { echo "usage: precompile.sh [-G GPU] [-n GPUS] [-m MCCREV] [-V NWC_VRAM] [-c CACHE] [-p] [-j CORES] [-t SECONDS] -- COMMAND [ARGS...]" >&2; exit 2; }
while getopts G:n:m:V:c:pj:t: o; do
    case $o in G) G=$OPTARG ;; n) NG=$OPTARG ;; m) M=$OPTARG ;; V) V=$OPTARG ;; c) C=$OPTARG ;; p) PUT=1 ;; j) J=$OPTARG ;; t) TMO=$OPTARG ;; *) use ;; esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || use
[ -x "$1" ] || { echo "precompile: $1 is not a built program" >&2; exit 2; }
grep -q 'a dry run (MCUDA_DRY)' "$1" 2>/dev/null || { echo "precompile: $1 has no dry run (built with an mcc without MCUDA_DRY)" >&2; exit 2; }
AS=
if [ -n "$G" ]; then
    gf=$G; [ -f "$gf" ] || gf=$(dirname "$0")/gpus/$G.dev
    [ -f "$gf" ] || { echo "precompile: no GPU $G (scripts/gpus: $(ls "$(dirname "$0")/gpus" | sed 's/\.dev$//' | tr '\n' ' '))" >&2; exit 2; }
    # (an mcc before a8bb7ae would ignore MCUDA_DRY_AS and plan for this machine's GPU, quietly)
    grep -q 'MCUDA_DRY_AS' "$1" 2>/dev/null || { echo "precompile: $1 is built with an mcc without MCUDA_DRY_AS (microc a8bb7ae)" >&2; exit 2; }
    AS=$(mktemp); sed "s/^count .*/count $NG/" "$gf" > "$AS"
fi
if [ -z "$M" ]; then   # (the mcc the program was built with, as NWC_MCC or the install's VERSION names it)
    mc=${NWC_MCC:-}
    [ -n "$mc" ] && [ -f "$(dirname "$mc")/VERSION" ] && M=$(cut -c1-7 < "$(dirname "$mc")/VERSION")
fi
[ -n "$M" ] || { echo "precompile: which mcc? (-m REV, or NWC_MCC=<install>/mcc)" >&2; exit 2; }
C=${C:-/data/nwc-precompile/mcc-$M}
mkdir -p "$C" || exit 1
[ -f "$C/.seeded" ] || touch "$C/.seeded"   # (hfcache put: the files newer than .seeded)
# the cores: the last J of this process's set (forlindesk2: 24-31 by default)
n=$(nproc) lo=$((n - J)); [ $lo -lt 0 ] && lo=0
t0=$(date +%s)
env MCUDA_DRY=1 MCUDA_DRIVER=libcuda ${AS:+MCUDA_DRY_AS=$AS} NWC_TUNE=cached NWC_SEARCH=cached NWC_CACHE="$C" NWC_JIT_TIMES=1 ${V:+NWC_VRAM=$V} \
    sh "$(dirname "$0")/prio.sh" bg timeout -k 30 "$TMO" taskset -c $lo-$((n - 1)) "$@" > "$C/.precompile.log" 2>&1
rc=$? hung=0
# (timeout: its own process group, signalled whole - the JIT's workers too; 124 TERM, 137 the KILL 30 s on)
case $rc in 124|137) hung=1 rc=0; echo "precompile: $* hung: killed after $TMO s; the kernels compiled before it kept" >&2 ;; esac
t1=$(date +%s)
[ -z "$AS" ] || rm -f "$AS"
b=$(grep -m1 '^nwc jit times' "$C/.precompile.log" | sed 's/ | gemm tune.*//')
echo "precompile: $* (${G:-this GPU}${G:+ x$NG}, mcc $M${V:+, NWC_VRAM=$V}): exit $rc, $((t1 - t0)) s; $b"
[ $rc = 0 ] || { tail -5 "$C/.precompile.log" >&2; exit $rc; }
if [ $PUT = 1 ]; then
    # (the token: a header file, never on a command line - HF_HDR, default ~/.hf_hdr; made from ~/huggingface if missing)
    H=${HF_HDR:-$HOME/.hf_hdr}
    if [ ! -f "$H" ] && [ -f "$HOME/huggingface" ]; then
        (umask 077 && printf 'Authorization: Bearer %s\n' "$(tr -d ' \n' < "$HOME/huggingface")" > "$H")
    fi
    HF_HDR=$H sh "$(dirname "$0")/hfcache.sh" put verditelabs/nwc-warm "mcc-$M" "$C" && touch "$C/.seeded"
fi
[ $hung = 0 ] || exit 3
