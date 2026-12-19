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
# synthetic 128x512x2048 scan, inferred as recon runs it - NWC_GEMM=bf16, 128x512x512 tiles), megaink (mega's ink inference:
# SuperOptimizer/mega at MEGA_REV built on this tree, wsm2's checkpoint at tile 192 in fp8 with fp8 attention, its data from
# the private HF repo verditelabs/mega-ckpt by the token header HF_HDR), megaft (mega's ink fine-tune at side 192 in Q3: * 88888,
# NWC_CONV_FP8, bf16 masters, AdamW8, 3 steps on a synthetic item, m4a4deg-s8's checkpoint from the same repo) or a net of
# examples/nets (train 2 steps, infer 1).
# Default: the priority nets (winding, ultra, ufsm_tiny, lasagna, ink3d, n2i, megaink, megaft). No kernels go to HF (the
# user's rule: no build artifacts there); the picks come back in build/tunewarm.txt.
set -u
dry=0
[ "${1:-}" = -n ] && { dry=1; shift; }
NETS=${*:-winding ultra ufsm_tiny lasagna ink3d n2i megaink megaft}
here=$(cd "$(dirname "$0")/.." && pwd)
MCC=${NWC_MCC:-$HOME/.local/mcc/mcc}
GPU=${TUNEWARM_GPU:-vast}
# (on vast - forlindesk2 is mega's and recon's: one instance of the pool runs every net (gpurun -g vast: this commit, pushed,
# built there with README's mcc), its cache seeded from and pushed back to the HF kernel cache (RUN_HFPUT, scripts/hfcache.sh),
# and build/tunewarm.txt brought back for tunepicks.sh here)
if [ "$GPU" = vast ] && [ $dry = 0 ]; then
    cd "$here" || exit 1; mkdir -p build; t00=$(date +%s)
    case " $NETS " in *" megaink "*|*" megaft "*) export RUN_SECRETS=hf ;; esac   # (their checkpoints: verditelabs/mega-ckpt)
    rm -f build/tunewarm.txt build/tunewarm.txt.bad build/tunewarm/smoke.mega2.txt   # (an earlier run's: not taken for this one's)
    RUN_FETCH="build/tunewarm.txt build/tunewarm.txt.bad build/tunewarm/smoke.mega2.txt" sh scripts/gpurun.sh -g vast${TUNEWARM_VAST:+:$TUNEWARM_VAST} \
        env TUNEWARM_GPU=here sh scripts/tunewarm.sh $NETS || echo "tunewarm: the vast run failed"
    if [ -s build/tunewarm.txt ]; then
        sh scripts/tunepicks.sh -u build/tunewarm.txt
        echo "tunewarm: $(($(date +%s) - t00)) s (vast); commit src/tune_picks.inc"; exit 0
    fi
    echo "tunewarm: $(($(date +%s) - t00)) s (vast); no picks came back (the run or its smoke failed): src/tune_picks.inc unchanged"
    [ -s build/tunewarm.txt.bad ] && echo "tunewarm: the failed smoke's picks in build/tunewarm.txt.bad, its output in build/tunewarm/smoke.mega2.txt"
    exit 1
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
    elif [ "$n" = megaink ]; then   # (mega's ink inference as production runs it: wsm2's encoder + decoder at tile 192, fp8, attention fp8)
        # (SuperOptimizer/mega at MEGA_REV with this tree as its nwc - a clone, not the submodule: git submodule needs git-sh-setup, which
        # the vast image lacks; its checkpoint and a bench volume from the private HF repo
        # verditelabs/mega-ckpt by the instance's token header, HF_HDR - as the kernel cache's own fetch: never on a command line)
        D=$here/build/tunewarm/mega H=${HF_HDR:-/root/.hf_hdr} U=https://huggingface.co/verditelabs/mega-ckpt/resolve/main
        R=${MEGA_REV:-7cb7c3e4783ef27de1001ffee5b4c17138db92d1} IF=$D/wsm2-enc.pt.zst
        mkdir -p "$D"
        { [ -d "$D/src/.git" ] || git clone -q https://github.com/SuperOptimizer/mega "$D/src"; } && git -C "$D/src" fetch -q origin "$R" && git -C "$D/src" checkout -q "$R" &&
            { rmdir "$D/src/third_party/nwc" 2> /dev/null; [ -e "$D/src/third_party/nwc/.git" ] || git clone -q "$here" "$D/src/third_party/nwc"; } &&
            git -C "$D/src/third_party/nwc" fetch -q "$here" HEAD && git -C "$D/src/third_party/nwc" checkout -q FETCH_HEAD &&
            { [ -s "$IF" ] || curl -sfL --retry 3 -H @"$H" -o "$IF" "$U/init/wsm2-enc.pt.zst"; } &&
            { [ -d "$D/mbench" ] || { curl -sfL --retry 3 -H @"$H" -o "$D/mega-bench.tar" "$U/bench/mega-bench.tar" && mkdir -p "$D/mbench.t" && tar -C "$D/mbench.t" -xf "$D/mega-bench.tar" && mv "$D/mbench.t/mbench" "$D/mbench" && rm -f "$D/mega-bench.tar"; }; } &&
            make -s -C "$D/src" -j"$(nproc)" MCC="$MCC" > "$LOG/mega.build.txt" 2>&1 || echo "tunewarm: mega's build or data failed"
        mkdir -p "$D/out"
        run megaink.infer env NWC_ATTN_FP8=1 "$D/src/build/mega" infer "$IF" "$D/mbench/p4h-b0/vol9.zarr" "$D/out" --tile 192
    elif [ "$n" = megaft ]; then   # (mega's ink fine-tune as production trains it: the dg base at side 192, Q3 - every site e4m3
        # ("* 88888"), NWC_CONV_FP8, bf16 masters, AdamW8; a few steps on a synthetic 192^3 item: the kernels depend on the shapes
        # alone. SuperOptimizer/mega at MEGA_FT_REV with this tree as its nwc, as megaink; its starting checkpoint (m4a4deg-s8's
        # eval-3000) from verditelabs/mega-ckpt by the token header; run in mega's tree: its data/allowed.tsv)
        D=$here/build/tunewarm/megaft H=${HF_HDR:-/root/.hf_hdr} U=https://huggingface.co/verditelabs/mega-ckpt/resolve/main
        R=${MEGA_FT_REV:-7327378c002ad11a1fbdb812a381d5b3acdce892} C=$D/m4a4deg-s8.nwc
        mkdir -p "$D"
        { [ -d "$D/src/.git" ] || git clone -q https://github.com/SuperOptimizer/mega "$D/src"; } && git -C "$D/src" fetch -q origin "$R" && git -C "$D/src" checkout -q "$R" &&
            { rmdir "$D/src/third_party/nwc" 2> /dev/null; [ -e "$D/src/third_party/nwc/.git" ] || git clone -q "$here" "$D/src/third_party/nwc"; } &&
            git -C "$D/src/third_party/nwc" fetch -q "$here" HEAD && git -C "$D/src/third_party/nwc" checkout -q FETCH_HEAD &&
            { [ -s "$C" ] || curl -sfL --retry 3 -H @"$H" "$U/init/m4a4deg-s8.nwc.zst" | zstd -dcq > "$C"; } && [ -s "$C" ] &&
            make -s -C "$D/src" -j"$(nproc)" MCC="$MCC" > "$LOG/megaft.build.txt" 2>&1 || echo "tunewarm: mega's build or ft data failed"
        for z in vol tgt; do   # (192^3 u8 zarrs, uncompressed: noise and a noisy target)
            mkdir -p "$D/$z.zarr" && printf '%s' '{"zarr_format":2,"shape":[192,192,192],"chunks":[192,192,192],"dtype":"|u1","compressor":null,"fill_value":0,"order":"C","filters":null,"dimension_separator":"."}' > "$D/$z.zarr/.zarray" &&
                head -c $((192 * 192 * 192)) /dev/urandom > "$D/$z.zarr/0.0.0"
        done
        printf 'syn\t%s\t%s\t-\t1\tprob\tbase:wsm2,scroll:frag-dls\n' "$D/vol.zarr" "$D/tgt.zarr" > "$D/items.tsv" && printf '* 88888\n' > "$D/q3.set"
        rm -rf "$D/out"
        run megaft.train sh -c 'cd "$0" && exec env "$@"' "$D/src" MEGA_CTPRIOR=0 MEGA_BASE_SRC=base:dg NWC_STORE_BF16=100 NWC_MASTER_BF16=1 NWC_ADAMW8=1 NWC_CONV_FP8=1 NWC_PREC_SET="$D/q3.set" \
            "$D/src/build/mega" ft "$C" "$D/items.tsv" "$D/out" --side 192 --steps 3 --warmup 0 --seed 8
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
# The picks' smoke, on the instance: mega2 train 3 256 (Q3) built with them, shipped picks taken, must run. Tuned alone, a pick can
# win with a frame the driver then refuses in a net's run, its buffers allocated (c6d9403: a 46 KB frame, 13.9 GB on an RTX
# 5060 Ti; mega2 trains on 16 GB cards). Failed: the picks are not brought back (TUNEWARM_NOSMOKE=1: no smoke)
if [ "$GPU" = here ] && [ -s "$O" ] && [ -z "${TUNEWARM_NOSMOKE:-}" ]; then
    t0=$(date +%s)
    cp src/tune_picks.inc build/tune_picks.inc.was && sh scripts/tunepicks.sh -u "$O" > /dev/null &&
        make -s -j"$(nproc)" MCC="$MCC" examples > "$LOG/smoke.build.txt" 2>&1 &&
        env -u NWC_TUNE_PICKS NWC_TUNE=cached NWC_TUNE_SHIPPED=1 build/examples/nets/mega2 train 3 256 > "$LOG/smoke.mega2.txt" 2>&1
    r=$?
    mv build/tune_picks.inc.was src/tune_picks.inc
    if [ $r != 0 ]; then
        echo "tunewarm: SMOKE FAILED (rc $r): mega2 train 3 256 with the new picks; picks kept in $O.bad, not brought back"
        for f in "$LOG/smoke.build.txt" "$LOG/smoke.mega2.txt"; do
            [ -f "$f" ] && grep -E "nwc|mcuda|error|rror:" "$f" | tail -6 | sed "s|^|tunewarm smoke $(basename "$f"): |" | cut -c1-300
        done
        mv "$O" "$O.bad"
    else
        echo "tunewarm: smoke mega2 train 3 256 with the new picks: ran ($(($(date +%s) - t0)) s, $(grep -h 'ms in kernels\|step_ms' "$LOG/smoke.mega2.txt" | tail -1 | cut -c1-120))"
    fi
fi
[ "$GPU" != here ] && [ -s "$O" ] && sh scripts/tunepicks.sh -u "$O"   # (-u: the device's other picks kept, the 16 nets tunepicks.sh covers besides)
echo "tunewarm: $(($(date +%s) - t00)) s"
