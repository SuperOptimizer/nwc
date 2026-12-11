#!/bin/sh
# refs.sh REPO DIR (on a pod; scripts/intgate.sh ships it): the winding references of the private HF repo REPO
# (ref32/*.zst, refcpu/*.zst: scripts/vast/hfrefs.py's upload) into DIR/ref32 and DIR/refcpu, decompressed, and the
# public checkpoint (scrollprize/winding_surface_model) as DIR/atlas.pt - once per instance: a file there is kept, so an
# instance gating again (a pool's, or one back after an outbid) downloads nothing. The token's header is /root/.hf_hdr
# (written over ssh's stdin, mode 600; the caller deletes it), read by curl from the file: never on a command line.
R=$1 D=$2 H=/root/.hf_hdr U=https://huggingface.co
mkdir -p "$D" || exit 1
t0=$(date +%s) n=0 b=0
for sub in ref32 refcpu; do
    mkdir -p "$D/$sub"
    for p in $(curl -s -m 60 -H @"$H" "$U/api/models/$R/tree/main/$sub" | grep -o '"path":"[^"]*\.zst"' | sed 's/"path":"//; s/"$//'); do
        f=$D/$sub/$(basename "$p" .zst)
        [ -s "$f" ] && continue
        curl -sfL -m 1800 --retry 3 -H @"$H" "$U/$R/resolve/main/$p" -o "$f.zst" && zstd -q -d -f --long=27 "$f.zst" -o "$f.t" &&
            mv "$f.t" "$f" && b=$((b + $(wc -c < "$f.zst"))) && rm -f "$f.zst" && n=$((n + 1)) || { echo "refs: $p failed"; exit 1; }
    done
done
[ -s "$D/atlas.pt" ] || { curl -sfL -m 3600 --retry 3 "$U/scrollprize/winding_surface_model/resolve/main/atlas_joint_192_v4_step9000.pt" -o "$D/atlas.pt.t" &&
    mv "$D/atlas.pt.t" "$D/atlas.pt" && n=$((n + 1)) && b=$((b + $(wc -c < "$D/atlas.pt"))); } || { echo "refs: atlas.pt failed"; exit 1; }
[ -s "$D/ref32/pts_r2.f32" ] && [ -s "$D/refcpu/train_loss.f32" ] || { echo "refs: incomplete"; exit 1; }
echo "refs: $n files, $((b / 1000000)) MB fetched in $(($(date +%s) - t0)) s"
