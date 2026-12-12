#!/bin/sh
# hfcache.sh get|put REPO KEY DIR (on a pod; scripts/intgate.sh ships it): the kernel cache on Hugging Face - the
# private model repo REPO (verditelabs/nwc-warm) holds, under KEY/ (the compiler's id: kernels are keyed by the mcc that
# built them: mcc-<rev>), bundles of cache entries, each a tar.zst of the files one gate's pod added.
#   get: every bundle under KEY/ this DIR has not had yet (DIR/.hf-got lists them) fetched and unpacked into DIR -
#        entries are named by their content and never rewritten, so bundles only add; once per instance each
#   put: the files DIR gained since DIR/.seeded (the gate's start) as one bundle KEY/<epoch>-<host>.tar.zst, zstd -19
#        --long, uploaded over HF's LFS (batch, PUT, commit); nothing when nothing is new
# The token is the header file /root/.hf_hdr ("Authorization: Bearer ...", written over ssh's stdin, mode 600; the
# caller deletes it), read by curl from the file: never on a command line or in the environment.
set -u
OP=$1 R=$2 K=$3 D=$4 H=${HF_HDR:-/root/.hf_hdr} U=https://huggingface.co
[ -r "$H" ] || { echo "hfcache: no token header ($H)"; exit 1; }
mkdir -p "$D" || exit 1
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
t0=$(date +%s)
case $OP in
get)
    touch "$D/.hf-got"; n=0 b=0
    l=$(hfapi "$U/api/models/$R/tree/main/$K" hfcache) || { echo "hfcache: cannot list $K"; exit 1; }
    for p in $(printf '%s' "$l" | grep -o '"path":"[^"]*\.tar\.zst"' | sed 's/"path":"//; s/"$//'); do
        grep -qx "$p" "$D/.hf-got" && continue
        f=$D/.hf-bundle.tar.zst
        curl -sfL -m 3600 --retry 3 -H @"$H" "$U/$R/resolve/main/$p" -o "$f" && zstd -q -d --long=27 -c "$f" | tar -C "$D" -xf - &&
            b=$((b + $(wc -c < "$f"))) && echo "$p" >> "$D/.hf-got" && n=$((n + 1)) || { rm -f "$f"; echo "hfcache: $p failed"; exit 1; }
        rm -f "$f"
    done
    echo "hfcache: got $n bundles, $((b / 1000000)) MB, in $(($(date +%s) - t0)) s" ;;
put)
    [ -f "$D/.seeded" ] || { echo "hfcache: no $D/.seeded"; exit 1; }
    L=$D/.hf-new
    (cd "$D" && find . -type f -newer .seeded ! -name '*.lock' ! -name '*.tmp' ! -name '*.log' ! -name '.hf-*' ! -name '.seeded' \
        ! -name '.warm-id' ! -path './mcudahw*/driver/*' ! -path './.hf-stage/*' | LC_ALL=C sort) > "$L"
    [ -s "$L" ] || { echo "hfcache: nothing new"; exit 0; }
    name=$(date +%s)-$(hostname | tr -c 'a-zA-Z0-9\n' _).tar.zst f=$D/.hf-put.tar.zst
    # (the new files hard-linked into a staging tree, then the tree tarred: the image's tar has no -T; a tar or zstd failure
    # uploads nothing - an empty bundle went up from a tunewarm run, 2026-12-11)
    S=$D/.hf-stage; rm -rf "$S"; mkdir -p "$S" || exit 1
    while IFS= read -r p; do mkdir -p "$S/${p%/*}" && ln "$D/$p" "$S/$p" 2>/dev/null || cp "$D/$p" "$S/$p" || exit 1; done < "$L"
    tar -C "$S" -cf "$f.tar" . || { rm -rf "$S" "$f.tar"; echo "hfcache: tar failed"; exit 1; }
    rm -rf "$S"
    zstd -q -19 -T0 --long=27 --rm -o "$f" -f "$f.tar" || { rm -f "$f.tar" "$f"; echo "hfcache: zstd failed"; exit 1; }
    sz=$(wc -c < "$f") oid=$(sha256sum "$f" | cut -d' ' -f1)
    j=$(curl -s -m 120 -H @"$H" -H 'Accept: application/vnd.git-lfs+json' -H 'Content-Type: application/vnd.git-lfs+json' \
        -d "{\"operation\":\"upload\",\"transfers\":[\"basic\"],\"hash_algo\":\"sha256\",\"objects\":[{\"oid\":\"$oid\",\"size\":$sz}]}" \
        "$U/$R.git/info/lfs/objects/batch")
    href=$(printf '%s' "$j" | grep -o '"upload":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
    if [ -n "$href" ]; then   # (no upload action: the object is there already)
        curl -sf -m 7200 --retry 3 -X PUT -T "$f" "$href" -o /dev/null || { echo "hfcache: upload failed"; exit 1; }
        vref=$(printf '%s' "$j" | grep -o '"verify":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
        [ -z "$vref" ] || curl -sf -m 120 -H @"$H" -H 'Content-Type: application/vnd.git-lfs+json' \
            -d "{\"oid\":\"$oid\",\"size\":$sz}" "$vref" -o /dev/null || { echo "hfcache: verify failed"; exit 1; }
    fi
    printf '%s\n%s\n' "{\"key\":\"header\",\"value\":{\"summary\":\"cache bundle $K/$name ($(wc -l < "$L") files)\"}}" \
        "{\"key\":\"lfsFile\",\"value\":{\"path\":\"$K/$name\",\"algo\":\"sha256\",\"oid\":\"$oid\",\"size\":$sz}}" |
        curl -sf -m 120 -H @"$H" -H 'Content-Type: application/x-ndjson' --data-binary @- "$U/api/models/$R/commit/main" -o /dev/null ||
        { echo "hfcache: commit failed"; exit 1; }
    echo "$K/$name" >> "$D/.hf-got"
    echo "hfcache: put $K/$name, $(wc -l < "$L") files, $((sz / 1000000)) MB, in $(($(date +%s) - t0)) s"
    rm -f "$f" "$L" ;;
*) echo "usage: hfcache.sh get|put REPO KEY DIR"; exit 2 ;;
esac
