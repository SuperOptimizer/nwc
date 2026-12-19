#!/bin/sh
# hfput.sh FILE PATH (from a7da's a7da-cj/hfput.sh; HF_RATE: curl --limit-rate): FILE to the private dataset verditelabs/mega-data at PATH over HF's LFS (as nwc's scripts/hfcache.sh);
# hfput.sh -q PATH: 0 when PATH is there. The token header /root/.hf_hdr is read by curl from the file, never printed.
H=${HF_HDR:-/root/.hf_hdr} U=https://huggingface.co R=verditelabs/mega-data
if [ "$1" = -q ]; then curl -sfI -m 60 -H @"$H" "$U/datasets/$R/resolve/main/$2" -o /dev/null; exit $?; fi
f=$1 p=$2 sz=$(wc -c < "$1") oid=$(sha256sum "$1" | cut -d' ' -f1)
j=$(curl -s -m 120 -H @"$H" -H 'Accept: application/vnd.git-lfs+json' -H 'Content-Type: application/vnd.git-lfs+json' \
    -d "{\"operation\":\"upload\",\"transfers\":[\"basic\"],\"hash_algo\":\"sha256\",\"objects\":[{\"oid\":\"$oid\",\"size\":$sz}]}" \
    "$U/datasets/$R.git/info/lfs/objects/batch")
href=$(printf '%s' "$j" | grep -o '"upload":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
if [ -n "$href" ]; then
    curl -sf -m 7200 --retry 3 --limit-rate ${HF_RATE:-40M} -X PUT -T "$f" "$href" -o /dev/null || { echo "hfput: upload failed"; exit 1; }
    vref=$(printf '%s' "$j" | grep -o '"verify":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
    [ -z "$vref" ] || curl -sf -m 120 -H @"$H" -H 'Content-Type: application/vnd.git-lfs+json' -d "{\"oid\":\"$oid\",\"size\":$sz}" "$vref" -o /dev/null || { echo "hfput: verify failed"; exit 1; }
fi
printf '%s\n%s\n' "{\"key\":\"header\",\"value\":{\"summary\":\"mega $p\"}}" "{\"key\":\"lfsFile\",\"value\":{\"path\":\"$p\",\"algo\":\"sha256\",\"oid\":\"$oid\",\"size\":$sz}}" |
    curl -sf -m 120 -H @"$H" -H 'Content-Type: application/x-ndjson' --data-binary @- "$U/api/datasets/$R/commit/main" -o /dev/null || { echo "hfput: commit failed"; exit 1; }
echo "hfput: $p $sz bytes"
