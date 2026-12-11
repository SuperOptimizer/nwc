#!/bin/sh
# scripts/drycheck.sh TREE MCC [OUT]: the gate queue's CPU precheck of a gate's merged tree, before it takes gpu0 and rents
# pods: TREE (a source tree: built here) dry-compiles (MCUDA_DRY=1: mcuda's host stand-in, nothing run on a GPU) every
# kernel the GPU suite in each mode (def fp8 mx4 go) and every examples/nets smoke (train 1 + infer 1) emits, all at once,
# on the warm cache (DRYCHECK_CACHE, default /data/nwc-warm: a kernel is named by its text, so only what the tree changed
# compiles, and the gate after it finds those warm). The tests' results mean nothing dry (no GPU computed them); a kernel
# mcc refuses - "X.cu:L:C: error:", "mcc failed" - fails the precheck (4cdfb2cc's undeclared v4 failed a 4-commit batch
# gate on gpu0 and 2 pods, 11 min, and its halves, 2026-12-11; dry, minutes on the CPU). Exit 0: none; 1: some, listed;
# 2: it could not build or run. OUT: its logs (default TREE/drycheck).
#   DRYCHECK_J  processes at once (default 16, niced: the machine's timing runs share it): the build's -j, the smokes at
#               once; each mode's suite runs its tests DRYCHECK_J/4 at a time
T=${1:?usage: drycheck.sh TREE MCC [OUT]} M=${2:?usage: drycheck.sh TREE MCC [OUT]}
O=${3:-$T/drycheck}
J=${DRYCHECK_J:-16}
mkdir -p "$O" || exit 2
t0=$(date +%s)
cd "$T" || exit 2
nice -n 10 make -s -j"$J" MCC="$M" all examples > "$O/make.log" 2>&1 || { tail -5 "$O/make.log"; echo "drycheck: the tree does not build ($O/make.log)"; exit 2; }
t1=$(date +%s)
export MCUDA_DRY=1 MCUDA_BACKEND=gpu NWC_BACKEND=gpu NWC_MCC="$M" NWC_CACHE="${DRYCHECK_CACHE:-/data/nwc-warm}" NWC_TUNE=cached NWC_SEARCH=cached
export CUDA_VISIBLE_DEVICES=${DRYCHECK_GPU:-0} NWC_TEST_REQUIRE_GPU=0   # (dry: the device only named, its attributes read; nothing runs on it)
# (lift_wide_gpu: 10 GB of host work around two kernels, alone - 977 of the dry def suite's 1121 s)
export NWC_TEST_SKIP=${DRYCHECK_SKIP:-lift_wide_gpu}
# (the suites: 4 at once, J/4 tests each; then the smokes, J at once - every net's two runs a job)
tj=$(( J / 4 )); [ $tj -ge 1 ] || tj=1
OUT=$O NWC_TEST_MODES=def,fp8,mx4,go NWC_TEST_J=$tj timeout 1800 nice -n 10 sh scripts/testmodes.sh > "$O/testmodes.out" 2>&1
ls examples/nets/*.c 2>/dev/null | sed 's|.*/||; s|\.c$||' | while read -r n; do [ -x "build/examples/nets/$n" ] && echo "$n"; done |
    nice -n 10 xargs -P "$J" -I{} sh -c 'for m in train infer; do timeout 600 build/examples/nets/{} $m 1 > "$1/smoke-{}-$m.log" 2>&1; done' _ "$O"
t2=$(date +%s)
E=$(grep -hE '\.cu:[0-9]+:[0-9]+: error:|mcc failed' "$O"/t-*.log "$O"/smoke-*.log 2>/dev/null | sed 's|^.*/||' | sort | uniq | head -20)
n=$(grep -lE '\.cu:[0-9]+:[0-9]+: error:|mcc failed' "$O"/t-*.log "$O"/smoke-*.log 2>/dev/null | sed 's|.*/||; s|\.log$||' | tr '\n' ' ')
echo "drycheck: build $((t1 - t0)) s, dry compile $((t2 - t1)) s"
[ -z "$E" ] && { echo "drycheck: every kernel compiles"; exit 0; }
echo "drycheck: kernels that do not compile, in: $n"
echo "$E"
exit 1
