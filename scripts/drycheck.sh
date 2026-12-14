#!/bin/sh
# scripts/drycheck.sh [-G GPU] TREE MCC [OUT]: the gate queue's CPU precheck of a gate's merged tree, before it takes gpu0 and rents
# pods: TREE (a source tree: built here) dry-compiles (MCUDA_DRY=1: mcuda's host stand-in, nothing run on a GPU) every
# kernel the GPU suite in each mode (def fp8 mx4 go) and every examples/nets smoke (train 1 + infer 1) emits, all at once,
# on the warm cache (DRYCHECK_CACHE, default /data/nwc-warm: a kernel is named by its text, so only what the tree changed
# compiles, and the gate after it finds those warm). The tests' results mean nothing dry (no GPU computed them); a kernel
# mcc refuses - "X.cu:L:C: error:", "mcc failed" - fails the precheck (4cdfb2cc's undeclared v4 failed a 4-commit batch
# gate on gpu0 and 2 pods, 11 min, and its halves, 2026-12-11; dry, minutes on the CPU). Exit 0: none; 1: some, listed;
# 2: it could not build or run. OUT: its logs (default TREE/drycheck).
# -G GPU: dry-compile as that GPU (scripts/gpus/GPU.dev, or a file: MCUDA_DRY_AS, no driver opened; precompile.sh) - its
#   SMs and memory plan the kernels a pod with that card compiles, and own SASS is keyed by the compute capability alone
#   (microc 4582d73), so the cache it fills serves that card's gates (once per mcc bump: warm cache and HF, then every pod of
#   that sm finds its suites' kernels made). Refused with a tree built by an mcc without MCUDA_DRY_AS (microc a8bb7ae).
#   Without -G: this machine's GPU (DRYCHECK_GPU), as before.
#   DRYCHECK_J  processes at once (default 16, niced: the machine's timing runs share it): the build's -j, the smokes at
#               once; each mode's suite runs its tests DRYCHECK_J/4 at a time
#   DRYCHECK_TEST_TIMEOUT  each test's deadline, s (default 120: NWC_TEST_TIMEOUT): a test that hangs dry (lift_wide_gpu
#               ran to a 900 s timeout under MCUDA_DRY=1, 2026-12-13) is killed, named ("timed out, its kernels past
#               that point unchecked") and the rest go on - not a failure of the precheck. Each smoke run: 5x that
G=
[ "${1:-}" = -G ] && { G=${2:?usage: drycheck.sh [-G GPU] TREE MCC [OUT]}; shift 2; }
T=${1:?usage: drycheck.sh [-G GPU] TREE MCC [OUT]} M=${2:?usage: drycheck.sh [-G GPU] TREE MCC [OUT]}
O=${3:-$T/drycheck}
J=${DRYCHECK_J:-16}
mkdir -p "$O" || exit 2
t0=$(date +%s)
cd "$T" || exit 2
nice -n 10 make -s -j"$J" MCC="$M" all examples > "$O/make.log" 2>&1 || { tail -5 "$O/make.log"; echo "drycheck: the tree does not build ($O/make.log)"; exit 2; }
t1=$(date +%s)
if [ -n "$G" ]; then
    gf=$G; [ -f "$gf" ] || gf=scripts/gpus/$G.dev
    [ -f "$gf" ] || { echo "drycheck: no GPU $G (scripts/gpus: $(ls scripts/gpus 2>/dev/null | sed 's/\.dev$//' | tr '\n' ' '))"; exit 2; }
    grep -q MCUDA_DRY_AS build/nwc 2>/dev/null || { echo "drycheck: -G needs an mcc with MCUDA_DRY_AS (microc a8bb7ae): $M has none"; exit 2; }
    export MCUDA_DRY_AS="$(cd "$(dirname "$gf")" && pwd)/$(basename "$gf")"
fi
export MCUDA_DRY=1 MCUDA_BACKEND=gpu NWC_BACKEND=gpu NWC_MCC="$M" NWC_CACHE="${DRYCHECK_CACHE:-/data/nwc-warm}" NWC_TUNE=cached NWC_SEARCH=cached
export CUDA_VISIBLE_DEVICES=${DRYCHECK_GPU:-0} NWC_TEST_REQUIRE_GPU=0   # (dry: the device only named, its attributes read; nothing runs on it)
# (lift_wide_gpu: 10 GB of host work around two kernels, alone - 977 of the dry def suite's 1121 s)
export NWC_TEST_SKIP=${DRYCHECK_SKIP:-lift_wide_gpu}
TT=${DRYCHECK_TEST_TIMEOUT:-120}
export NWC_TEST_TIMEOUT=$TT
# (the suites: 4 at once, J/4 tests each; then the smokes, J at once - every net's two runs a job)
tj=$(( J / 4 )); [ $tj -ge 1 ] || tj=1
OUT=$O NWC_TEST_MODES=def,fp8,mx4,go NWC_TEST_J=$tj timeout 1800 nice -n 10 sh scripts/testmodes.sh > "$O/testmodes.out" 2>&1
ls examples/nets/*.c 2>/dev/null | sed 's|.*/||; s|\.c$||' | while read -r n; do [ -x "build/examples/nets/$n" ] && echo "$n"; done |
    nice -n 10 xargs -P "$J" -I{} sh -c 'for m in train infer; do timeout $2 build/examples/nets/{} $m 1 > "$1/smoke-{}-$m.log" 2>&1 || [ $? != 124 ] || echo "TIMEOUT after $2 s" >> "$1/smoke-{}-$m.log"; done' _ "$O" $((TT * 5))
t2=$(date +%s)
E=$(grep -hE '\.cu:[0-9]+:[0-9]+: error:|mcc failed' "$O"/t-*.log "$O"/smoke-*.log 2>/dev/null | sed 's|^.*/||' | sort | uniq | head -20)
n=$(grep -lE '\.cu:[0-9]+:[0-9]+: error:|mcc failed' "$O"/t-*.log "$O"/smoke-*.log 2>/dev/null | sed 's|.*/||; s|\.log$||' | tr '\n' ' ')
echo "drycheck: build $((t1 - t0)) s, dry compile $((t2 - t1)) s${G:+ (as $G)}"
# (the tests and smokes that hung: by name - a test's name is the bare line its output starts with, TIMEOUT its last)
H=$(for f in "$O"/t-*.log; do [ -f "$f" ] && awk -v m="$(basename "$f" .log | sed 's/^t-//')" '/^[a-z0-9_]+$/ { n = $0 } /^  TIMEOUT$/ { print m ":" n }' "$f"; done
    grep -l '^TIMEOUT after' "$O"/smoke-*.log 2>/dev/null | sed 's|.*/smoke-||; s|\.log$||')
[ -z "$H" ] || echo "drycheck: timed out (killed, the rest went on; their kernels past that point unchecked): $(echo $H)"
[ -z "$E" ] && { echo "drycheck: every kernel compiles"; exit 0; }
echo "drycheck: kernels that do not compile, in: $n"
echo "$E"
exit 1
