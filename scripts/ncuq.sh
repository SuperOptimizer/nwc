#!/bin/sh
# scripts/ncuq.sh [-m MCCDIR] [-s own|ptxas] [-c CACHE] [-o OUT] [-n N] QHASH PROGRAM [ARGS...]: Nsight Compute on one nwc
# kernel, named by its text hash (the q... of NWC_PROFILE's lines), on forlindesk2. A tool, not part of the build.
#
# ncu cannot instrument nwc's static programs: it profiles nothing ("No kernels were profiled", even unfiltered). So this
# builds the checkout it is run from against glibc (scripts/csbuild.sh: build-glibc/, once per mcc; PROGRAM is the path
# under build/, e.g. examples/winding or examples/nets/ultra), fills a cache of its own (CACHE, default
# /data/nwc-ncu/<mcc rev>-<sass>: a glibc build's CPU .so files differ from the static one's; the tune picks and device
# figures seeded from /data/nwc-warm/tune) with dry runs outside the GPU lock (MCUDA_DRY=1, until one takes under 5 min),
# then runs ncu under scripts/gpurun.sh (exclusive: counters are timing):
#   ncu -k regex:QHASH -c N --graph-profiling node --set full --import-source no -o OUT
# and prints its details page (OUT.txt beside OUT.ncu-rep) and the stalls by instruction (OUT.sass.csv, scripts/ncuhot.py).
# Graph launches (train steps) need --graph-profiling node; application-only keeps ncu out of mcc's children (with all it
# held a GPU 30 min at 0 %). One arm (own, ptxas) a call: each its own cache, its own dry runs and gpurun.
#   -m MCCDIR   the mcc install (default: the one README names, ~/.local/mcc-<rev>); its microc checkout is
#               /data/nwc-microc/<rev> (intgate's), cloned at <rev> when missing
#   -s          NWC_SASS: own (default) or ptxas (the reference)
#   -n N        kernels to profile (default 1: the first launch of QHASH)
#   -o OUT      the report's path without extension (default /data/nwc-ncu/QHASH-<sass>)
# The environment passes through (NWC_TUNE, NWC_PREC_SET, NWC_ACT ...; NWC_TUNE and NWC_SEARCH default to cached).
# QHASH list: no ncu - one run under gpurun with NWC_PROFILE, printing the kernels' lines (NCUQ_LIST of them, 60) with
# the q-hashes this build and cache give them (the tune picks, NWC_VRAM and the mcc change the plans, so the names).
# Example: sh scripts/ncuq.sh q48280af1f18a01e0 examples/winding train /data/hfmodels/winding_surface_model/atlas.pt --steps 1
set -e
N=$(cd "$(dirname "$0")/.." && pwd)
MD= S=own C= O= CNT=1
while getopts m:s:c:o:n: f; do
    case $f in m) MD=$OPTARG ;; s) S=$OPTARG ;; c) C=$OPTARG ;; o) O=$OPTARG ;; n) CNT=$OPTARG ;; *) exit 2 ;; esac
done
shift $((OPTIND - 1))
[ $# -ge 2 ] || { sed -n '2,20p' "$0" >&2; exit 2; }
Q=$1 P=$2; shift 2
[ -n "$MD" ] || MD=$HOME/.local/mcc-$(sed -n 's/.*tested with mcc \([0-9a-f]*\).*/\1/p' $N/README.md | head -1)
[ -x "$MD/mcc" ] || { echo "ncuq: no mcc at $MD (-m)" >&2; exit 2; }
R=${MD##*/mcc-}
U=/data/nwc-microc/$R
if [ ! -d "$U/libc/glibc/include" ]; then
    git clone -q "${MICROC_REPO:-https://github.com/SuperOptimizer/microc}" "$U.ncuq.tmp" && git -C "$U.ncuq.tmp" checkout -q "$R" && mv "$U.ncuq.tmp" "$U"
fi
NCU=${NCU:-$(ls -d /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | tail -1)}
[ -x "$NCU" ] || NCU=/usr/local/cuda/bin/ncu
# the glibc build: again when the mcc or the checkout's HEAD changed, or PROGRAM is missing
B=$N/build-glibc
ST="$R $(git -C $N rev-parse HEAD) $(git -C $N status --porcelain -uno | md5sum | cut -c1-8)"
if [ ! -x "$B/$P" ] || [ "$(cat $B/.ncuq-stamp 2>/dev/null)" != "$ST" ]; then
    echo "ncuq: glibc build of $P ($B, $(date +%T))"
    sh $N/scripts/csbuild.sh "$MD" "$U" "$N" "$P" > $B.log 2>&1 || { tail -15 $B.log; exit 1; }
    echo "$ST" > $B/.ncuq-stamp
fi
C=${C:-/data/nwc-ncu/$R-$S}
O=${O:-/data/nwc-ncu/$Q-$S}
mkdir -p "$C/tune" "$(dirname "$O")"
[ -n "$(ls "$C/tune")" ] || cp -r /data/nwc-warm/tune/. "$C/tune/"
# (NWC_VRAM: the dry runs and the real one plan for the same memory, or the kernels differ: gpurun's exclusive default on
#  forlindesk2's 5060 Tis unless set)
export NWC_MCC=$N/mccg-dir/mcc NWC_CACHE=$C NWC_SASS=$S NWC_TUNE=${NWC_TUNE:-cached} NWC_SEARCH=${NWC_SEARCH:-cached} NWC_VRAM=${NWC_VRAM:-15104M}
cd $N
# warm: a cold kernel would compile under ncu, inside the GPU lock. The second dry run must pass in under 5 min
for r in 1 2; do
    t0=$(date +%s)
    MCUDA_DRY=1 nice -n 10 timeout 5400 $B/$P "$@" > $O.dry.log 2>&1 || { echo "ncuq: dry run $r failed ($O.dry.log)"; tail -5 $O.dry.log; exit 1; }
    dt=$(($(date +%s) - t0)); echo "ncuq: dry run $r: $dt s"
done
[ $dt -lt 300 ] || { echo "ncuq: not warm after two dry runs ($dt s): not profiled"; exit 1; }
if [ "$Q" = list ]; then   # the kernels and their q-hashes, as this build and cache name them (one run, NWC_PROFILE)
    sh $N/scripts/gpurun.sh -e 1800 env NWC_PROFILE=${NWC_PROFILE:-1} $B/$P "$@" > $O.run.log 2>&1 || { tail -5 $O.run.log; exit 1; }
    grep -E " q[0-9a-f]{16}" $O.run.log | head -${NCUQ_LIST:-60}
    exit 0
fi
sh $N/scripts/gpurun.sh -e 1800 "$NCU" --target-processes application-only -k "regex:$Q" -c "$CNT" --graph-profiling node \
    --set full --import-source no -o "$O" -f $B/$P "$@" > $O.run.log 2>&1 || { echo "ncuq: ncu failed ($O.run.log)"; tail -5 $O.run.log; exit 1; }
grep -q "No kernels were profiled" $O.run.log && { echo "ncuq: no kernel $Q ran ($O.run.log)"; exit 1; }
"$NCU" -i "$O.ncu-rep" --page details > "$O.txt"
"$NCU" -i "$O.ncu-rep" --page source --csv --print-source sass > "$O.sass.csv"
cat "$O.txt"
python3 $N/scripts/ncuhot.py "$O.sass.csv" 20 || true
echo "ncuq: $O.ncu-rep, $O.txt, $O.sass.csv (scripts/ncuhot.py CSV [--op OP])"
