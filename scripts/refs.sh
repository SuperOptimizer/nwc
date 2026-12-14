#!/bin/sh
# refs.sh REPO DIR (on a pod; scripts/intgate.sh ships it): the winding references of the private HF repo REPO
# (ref32/*.zst, refcpu/*.zst: scripts/vast/hfrefs.py's upload) into DIR/ref32 and DIR/refcpu, decompressed, and the
# public checkpoint (scrollprize/winding_surface_model) as DIR/atlas.pt - once per instance: a file there is kept, so an
# instance gating again (a pool's, or one back after an outbid) downloads nothing. The token's header is /root/.hf_hdr
# (written over ssh's stdin, mode 600; the caller deletes it), read by curl from the file: never on a command line.
R=$1 D=$2 H=/root/.hf_hdr U=https://huggingface.co
mkdir -p "$D" || exit 1; : > "$D/.want"
# (an HF API GET, its body on stdout: a 429 - HF's 1000 API requests / 5 min a token - waits its retryAfter (at most
# 5 min a try, 4 tries) instead of reading as an empty listing; another failure says so and returns 1)
hfapi() {
    for i in 1 2 3 4 5; do
        c=$(curl -s -m 60 -H @"$H" -w '%{http_code}' -o "$H.api$$" "$1") || c=000
        case $c in
        200) cat "$H.api$$"; rm -f "$H.api$$"; return 0 ;;
        429) w=$(grep -o '"retryAfter": *[0-9]*' "$H.api$$" | grep -o '[0-9]*$'); w=${w:-60}; [ "$w" -gt 300 ] && w=300
             echo "$2: HF rate limit, waiting ${w} s (try $i)" >&2; rm -f "$H.api$$"; [ $i = 5 ] || sleep $((w + 2)) ;;
        *) echo "$2: HF API $c: $(head -c 200 "$H.api$$" 2>/dev/null)" >&2; rm -f "$H.api$$"; return 1 ;;
        esac
    done
    return 1
}
t0=$(date +%s) n=0 b=0
for sub in ref32 refcpu; do
    mkdir -p "$D/$sub"
    l=$(hfapi "$U/api/models/$R/tree/main/$sub" refs) || { echo "refs: cannot list $sub"; exit 1; }
    # (only what acc:winding judges and its inputs: infer (ref32) pts_r*/valid_* and its ct and sheets; train (refcpu) the loss,
    # the probed gradients and its t_* targets. The enc_* tensors (enc_feat never read, the rest printed comparisons only,
    # 3.4 GB of the 3.6) are fetched with REFS_DIAG=1. 5.6 GB a pod took 220 s, 2026-12-13)
    printf '%s' "$l" | grep -o '"path":"[^"]*\.zst"' | sed 's/"path":"//; s/"$//' | grep -v '/enc_feat\.' |
        { if [ "${REFS_DIAG:-0}" = 1 ]; then cat; else grep -v '/enc_'; fi; } |
        { if [ $sub = refcpu ]; then grep -v -E '/(pts_|valid_)'; else grep -v '/t_'; fi; } >> "$D/.want"
done
# (4 files at a time - one stream ran ~25 MB/s - and the public checkpoint alongside; a file there is kept)
one() { f=$D/$(dirname "$1" | xargs basename)/$(basename "$1" .zst)
    [ -s "$f" ] && return 0
    curl -sfL -m 1800 --retry 3 -H @"$H" "$U/$R/resolve/main/$1" -o "$f.zst" && zstd -q -d -f --long=27 "$f.zst" -o "$f.t" &&
        mv "$f.t" "$f" && wc -c < "$f.zst" >> "$D/.got" && rm -f "$f.zst" || { echo "refs: $1 failed"; return 1; }; }
: > "$D/.got"; : > "$D/.fail"
[ -s "$D/atlas.pt" ] || { curl -sfL -m 3600 --retry 3 "$U/scrollprize/winding_surface_model/resolve/main/atlas_joint_192_v4_step9000.pt" -o "$D/atlas.pt.t" &&
    mv "$D/atlas.pt.t" "$D/atlas.pt" && wc -c < "$D/atlas.pt" >> "$D/.got" || echo atlas.pt >> "$D/.fail"; } &
k=0
while read -r p; do
    { one "$p" || echo "$p" >> "$D/.fail"; } &
    k=$((k + 1)); [ $((k % 4)) = 0 ] && wait
done < "$D/.want"
wait
[ -s "$D/.fail" ] && { echo "refs: failed: $(tr '\n' ' ' < "$D/.fail")"; exit 1; }
n=$(wc -l < "$D/.got"); b=$(awk '{ s += $1 } END { print s + 0 }' "$D/.got"); rm -f "$D/.want" "$D/.got" "$D/.fail"
[ -s "$D/ref32/pts_r2.f32" ] && [ -s "$D/refcpu/train_loss.f32" ] || { echo "refs: incomplete"; exit 1; }
echo "refs: $n files, $((b / 1000000)) MB fetched in $(($(date +%s) - t0)) s"
