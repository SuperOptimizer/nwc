#!/bin/sh
# scripts/tunewarm.sh [-n] [NET...]: after an mcc bump lands (and warmmain has run): the priority nets tuned on a vast
# instance (TUNEWARM_GPU=vast, the default; TUNEWARM_VAST=TYPE) into the HF kernel cache, and src/tune_picks.inc regenerated
# here from their picks. TUNEWARM_GPU=0|1|any: on the desk instead, into /data/nwc-warm (mega's and recon's GPUs now).
# The tune cache is keyed by the compiler (jit.c tune_salt: a winner can be wrong under another one), so a bump leaves the warm
# cache with no tuned schedules, and the gates' and warm runs' NWC_TUNE=cached took every kernel's default until it was
# refilled (winding infer after 67938e1: 72 of its 87 convs). Each net runs as a user's first run does (NWC_TUNE=1, its
# kernels timed, the picks kept in the cache), the shipped picks not taken (NWC_TUNE_SHIPPED=0: every kernel timed, its pick
# noted in build/tunewarm.txt), then `scripts/tunepicks.sh -m` puts this device's picks into src/tune_picks.inc (commit it).
# Perf measurement, not a gate: run it from an nwc tree on main after `make examples`, with the mcc main uses:
#   ssh forlindesk2 'cd /data/fin-nwc && git checkout -q origin/main && make MCC=... examples && sh scripts/tunewarm.sh'
# -n: the plan only. NET: winding (infer and train, the atlas checkpoint), n2i (recon's denoiser: a random width-16 model and a
# synthetic 128x512x2048 scan, inferred as recon runs it - NWC_GEMM=bf16, 128x512x512 tiles) or a net of examples/nets (train
# 2 steps, infer 1). Default: the priority nets (winding, ultra, ufsm_tiny, lasagna, ink3d, n2i). No kernels go to HF (the
# user's rule: no build artifacts there); the picks come back in build/tunewarm.txt.
set -u
dry=0
[ "${1:-}" = -n ] && { dry=1; shift; }
NETS=${*:-winding ultra ufsm_tiny lasagna ink3d n2i}
here=$(cd "$(dirname "$0")/.." && pwd)
MCC=${NWC_MCC:-$HOME/.local/mcc/mcc}
GPU=${TUNEWARM_GPU:-vast}
# (on vast - forlindesk2 is mega's and recon's: one instance of the pool runs every net (gpurun -g vast: this commit, pushed,
# built there with README's mcc), its cache seeded from and pushed back to the HF kernel cache (RUN_HFPUT, scripts/hfcache.sh),
# and build/tunewarm.txt brought back for tunepicks.sh here)
if [ "$GPU" = vast ] && [ $dry = 0 ]; then
    cd "$here" || exit 1; mkdir -p build; t00=$(date +%s)
    RUN_FETCH=build/tunewarm.txt sh scripts/gpurun.sh -g vast${TUNEWARM_VAST:+:$TUNEWARM_VAST} \
        env TUNEWARM_GPU=here sh scripts/tunewarm.sh $NETS || echo "tunewarm: the vast run failed"
    [ -s build/tunewarm.txt ] && sh scripts/tunepicks.sh -u build/tunewarm.txt
    echo "tunewarm: $(($(date +%s) - t00)) s (vast); commit src/tune_picks.inc"; exit 0
fi
WARM=${TUNEWARM_CACHE:-/data/nwc-warm} CKPT=${WINDING_CKPT:-/data/hfmodels/winding_surface_model/atlas.pt}
if [ "$GPU" = here ]; then   # (on the instance: its cache, and the public atlas checkpoint from HF)
    WARM=${NWC_CACHE:-/root/cache}; CKPT=/root/atlas.pt
    [ -s $CKPT ] || curl -sfL --retry 3 -o $CKPT https://huggingface.co/scrollprize/winding_surface_model/resolve/main/atlas_joint_192_v4_step9000.pt
fi
O=$here/build/tunewarm.txt LOG=$here/build/tunewarm
echo "tunewarm: nets $NETS into $WARM on -g $GPU with $MCC; picks noted in $O"
[ $dry = 1 ] && exit 0
cd "$here" || exit 1
mkdir -p "$LOG"; : > "$O"
export NWC_MCC=$MCC NWC_CACHE=$WARM NWC_TUNE=1 NWC_TUNE_SHIPPED=0 NWC_TUNE_PICKS=$O
unset NWC_SEARCH
t00=$(date +%s)
run() {   # run NAME CMD...: one run under a GPU's lock (gpurun: one at most 30 min if a gate comes), its output in build/tunewarm/NAME.txt (sh has no locals: not $n)
    rn=$1; shift; t0=$(date +%s)
    if [ "$GPU" = here ]; then "$@" > "$LOG/$rn.txt" 2>&1 || { echo "tunewarm: $rn failed"; tail -5 "$LOG/$rn.txt"; }
    else sh scripts/gpurun.sh -g "$GPU" "$@" > "$LOG/$rn.txt" 2>&1 || echo "tunewarm: $rn failed ($LOG/$rn.txt)"; fi
    echo "tunewarm: $rn $(($(date +%s) - t0)) s, $(wc -l < "$O") picks noted"
}
for n in $NETS; do
    if [ "$n" = winding ]; then
        run winding.infer build/examples/winding infer "$CKPT" --bench 1
        run winding.train build/examples/winding train "$CKPT" --steps 2
    elif [ "$n" = n2i ]; then   # (the kernels of recon's runs: a random model and scan give the same ones - a7da's n2ilint.sh)
        D=$here/build/tunewarm/n2i; mkdir -p "$D"
        printf '%s\n' '#include <stdio.h>' '#include <stdlib.h>' '#include <stdint.h>' \
            'int main(int c, char **v) { long n = atol(v[1]); FILE *f = fopen(v[2], "wb"); uint64_t s = 88172645463325252ull; float b[4096];' \
            '  for (long i = 0; i < n; i += 4096) { for (int k = 0; k < 4096; k++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; b[k] = 0.02f + 0.01f * (float)((s >> 40) & 0xffff) / 65536.0f; }' \
            '    fwrite(b, 4, (size_t)(n - i < 4096 ? n - i : 4096), f); } return fclose(f); }' > "$D/gen.c"
        "$MCC" -O2 "$D/gen.c" -o "$D/gen" && "$D/gen" $((64 * 64 * 64)) "$D/p_0.f32" && cp "$D/p_0.f32" "$D/p_1.f32" && "$D/gen" $((128 * 512 * 2048)) "$D/in.f32" &&
            (cd "$D" && NWC_TUNE=0 "$here/build/examples/n2i" train m.nwc 0 64,64,64 p > train.log 2>&1) || echo "tunewarm: n2i's model and scan failed"
        run n2i.infer env NWC_GEMM=bf16 N2I_TILE=128,512,512 build/examples/n2i infer "$D/m.nwc" 128,512,2048 "$D/in.f32" "$D/out.f32"
        rm -f "$D/in.f32" "$D/out.f32"
    else
        run "$n.train" build/examples/nets/$n train 2
        run "$n.infer" build/examples/nets/$n infer 1
    fi
done
[ "$GPU" != here ] && [ -s "$O" ] && sh scripts/tunepicks.sh -u "$O"   # (-u: the device's other picks kept, the 16 nets tunepicks.sh covers besides)
echo "tunewarm: $(($(date +%s) - t00)) s"
