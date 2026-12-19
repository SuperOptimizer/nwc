#!/bin/sh
# warmash.sh push KEY TAR | seed KEY CACHE [NEWER-THAN] | mcc KEY DIR | merge KEY | gc KEEP | leak TAR  (on forlindesk2)
# The public kernel cache on dl.ash2txt.org (the user's choice, 12-18): https://dl.ash2txt.org/community-uploads/forrest/nwc-warm/KEY/
# holds index.txt (one bundle name a line, oldest first) and the bundles, each a tar.zst of GPU cache entries (NWC_CACHE layout:
# *.ptx.zst, *.so, mcudahw/*.cubin, tune/, sched/, prec/, mempack/ (plan.c's memory-search answers, by device: a P1024 distill
# plans 7 programs, each a 3000-order search); the CPU kernels' .so are keyed by the host's instruction set as well,
# so an instance finds those a host with its extensions made). KEY: mcc-<rev>. Instances fetch it over plain HTTPS (mega's mtjob.sh), no
# credentials; only this desk uploads, over sftp (lftp via ASH, recon's wrapper: the password from ~/ash2txt, never printed).
# A local mirror (W, /data/nwc-warm-ash/KEY/) holds what was uploaded. Every bundle is checked for desk paths, hostnames, user
# names and IPs before it goes up (leak); one that has any is refused.
#   push: TAR (a job's delta, mtjob's /root/warm-delta.tar.zst fetched back with coord -F) added as KEY/<epoch>-<n>.tar.zst
#   seed: the GPU entries of CACHE (newer than the file NEWER-THAN, if given) bundled and pushed
#   mcc: DIR (the mcc install of KEY's rev) as KEY/mcc-install.tzst (+ .sha256 in the mirror), for gate pods
#   merge: KEY's bundles made one (<epoch>-base.tar.zst), the others deleted
#   gc: only the KEEP keys most recently pushed kept, here and there
set -u
OP=$1 W=${WARMASH_DIR:-/data/nwc-warm-ash} ASH=${ASH:-/data/recon/p1756/ash.sh} RR=/nwc-warm
URL=https://dl.ash2txt.org/community-uploads/forrest/nwc-warm
mkdir -p "$W" || exit 1
leak() {   # (0: clean; prints what it found otherwise)
    T=$(mktemp -d "$W/.leak.XXXXXX") || return 1
    zstd -q -dc --long=27 "$1" | tar -C "$T" -xf - || { rm -rf "$T"; echo "leak: unpack failed"; return 1; }
    ln_=$(find "$T" -type f | wc -l)
    h=$(cd "$T" && { find . -type f | grep -vE '^\./([0-9a-f]+\.ptx\.zst|[0-9a-f]+\.so|mcudahw/[0-9a-f]+\.cubin|(tune|sched|prec|mempack)/[^/]+)$';
        grep -rlaE '/home/|/data/|/root/|/tmp/|/usr/|forlindesk|forrest|([0-9]{1,3}\.){3}[0-9]{1,3}' . ;
        for z in $(find . -name '*.ptx.zst'); do zstd -q -dc "$z" | grep -qaE '/home/|/data/|/root/|/tmp/|/usr/|forlindesk|forrest' && echo "$z"; done; } | head -5)
    rm -rf "$T"
    [ -z "$h" ] && { echo "leak: $ln_ files, none with a path, host, user or IP"; return 0; }
    echo "leak: $ln_ files; these have one: $(echo $h)"; return 1
}
index() {   # (KEY's index.txt from the mirror, uploaded with the bundles named)
    (cd "$W/$1" && ls -1 *.tar.zst 2>/dev/null | LC_ALL=C sort) > "$W/$1/index.txt"
}
up() {   # KEY FILE...: the files to KEY/, then index.txt; sizes checked over https
    k=$1; shift
    c="mkdir -p $RR/$k; cd $RR/$k"
    for f in "$@"; do c="$c; put $f"; done
    sh "$ASH" "$c; put $W/$k/index.txt" > /dev/null 2>&1 || { echo "warmash: upload failed"; return 1; }
    for f in "$@" "$W/$k/index.txt"; do
        r=$(curl -sI -m 60 "$URL/$k/$(basename "$f")" | tr -d '\r' | awk 'tolower($1) == "content-length:" {print $2}' | tail -1)
        [ "$r" = "$(wc -c < "$f")" ] || { echo "warmash: $(basename "$f"): https size ${r:-none}, local $(wc -c < "$f")"; return 1; }
    done
}
case $OP in
leak) leak "$2" ;;
push)
    K=$2 F=$3; mkdir -p "$W/$K"; leak "$F" || exit 1
    n=$(date +%s)-$(ls "$W/$K" | grep -c 'tar.zst$').tar.zst
    cp "$F" "$W/$K/$n" && index "$K" && up "$K" "$W/$K/$n" || exit 1
    echo "warmash: pushed $URL/$K/$n ($(($(wc -c < "$W/$K/$n") / 1000000)) MB)" ;;
seed)
    K=$2 C=$3 N=${4:-}; S=$(mktemp -d "$W/.seed.XXXXXX") || exit 1
    (cd "$C" && find . -type f \( \( -name '*.ptx.zst' -o -name '*.so' \) -path './*' ! -path './*/*' -o -path './mcudahw/*.cubin' -o -path './tune/*' \
        -o -path './sched/*' -o -path './prec/*' -o -path './mempack/*' \) ! -name '*.lock' ! -name '*.tmp' ${N:+-newer "$N"} | LC_ALL=C sort) > "$S.list"
    [ -s "$S.list" ] || { rm -rf "$S" "$S.list"; echo "warmash: nothing to seed"; exit 0; }
    (cd "$C" && tar -cf - -T "$S.list") | nice -n 19 zstd -q -19 -T8 --long=27 -o "$S.tar.zst" || { rm -rf "$S" "$S.list" "$S.tar.zst"; exit 1; }
    echo "warmash: $(wc -l < "$S.list") entries, $(($(wc -c < "$S.tar.zst") / 1000000)) MB"
    sh "$0" push "$K" "$S.tar.zst"; r=$?
    rm -rf "$S" "$S.list" "$S.tar.zst"; exit $r ;;
merge)
    K=$2; set -- $(cat "$W/$K/index.txt" 2>/dev/null)
    [ $# -gt 1 ] || { echo "warmash: $K has one bundle or none"; exit 0; }
    old="$*" T=$(mktemp -d "$W/.merge.XXXXXX") || exit 1
    for b in $old; do zstd -q -dc --long=27 "$W/$K/$b" | tar -C "$T" -xf - || exit 1; done
    n=$(date +%s)-base.tar.zst
    (cd "$T" && tar -cf - .) | nice -n 19 zstd -q -19 -T8 --long=27 -o "$W/$K/$n" || exit 1
    rm -rf "$T"
    leak "$W/$K/$n" || exit 1
    for b in $old; do rm -f "$W/$K/$b"; done
    index "$K" && up "$K" "$W/$K/$n" || exit 1
    c="cd $RR/$K"; for b in $old; do c="$c; rm $b"; done
    sh "$ASH" "$c" > /dev/null 2>&1 || echo "warmash: removing the merged bundles failed"
    echo "warmash: merged $# bundles of $K into $n ($(($(wc -c < "$W/$K/$n") / 1000000)) MB)" ;;
mcc)
    # the compiler's install (DIR, ~/.local/mcc-<rev>: static binaries, headers, run-time libraries) as KEY/mcc-install.tzst, for gate
    # pods (scripts/intgate.sh), which otherwise build it from GitHub (25-150 s a pod). Without linux-x64/ext (third-party
    # libraries, whose objects keep this desk's build paths; a pod links its image's). Not in index.txt (not a cache bundle).
    # Checked like a bundle: no desk path, host or user name in any file. Once a key
    K=$2 D=$3 F=$W/$2/mcc-install.tzst; mkdir -p "$W/$K"
    [ -s "$F" ] && curl -sfI -m 60 "$URL/$K/mcc-install.tzst" > /dev/null && { echo "warmash: $K's install is up already"; exit 0; }
    [ -x "$D/mcc" ] || { echo "warmash: no mcc in $D"; exit 1; }
    tar -C "$D" --exclude=./linux-x64/ext -cf - . | nice -n 19 zstd -q -19 -T8 -o "$F.t" || exit 1
    T=$(mktemp -d "$W/.leak.XXXXXX") || exit 1
    zstd -q -dc "$F.t" | tar -C "$T" -xf - || { rm -rf "$T" "$F.t"; echo "warmash: unpack failed"; exit 1; }
    h=$(grep -rlaE '/home/|/data/|forlindesk|forrest' "$T" | head -3); rm -rf "$T"
    [ -z "$h" ] || { rm -f "$F.t"; echo "warmash: $K's install has a desk path or name in: $(echo $h | sed "s#$W/[^/]*/##g")"; exit 1; }
    mv "$F.t" "$F" && sha256sum < "$F" | cut -d' ' -f1 > "$F.sha256" && index "$K" && up "$K" "$F" || exit 1
    echo "warmash: pushed $URL/$K/mcc-install.tzst ($(($(wc -c < "$F") / 1000000)) MB)" ;;
gc)
    keep=$(ls -1t "$W" | grep '^mcc-' | head -n "$2")
    for k in $(ls -1 "$W" | grep '^mcc-'); do
        printf '%s\n' "$keep" | grep -qx "$k" && continue
        sh "$ASH" "rm -r $RR/$k" > /dev/null 2>&1 || echo "warmash: remote $k not removed"
        rm -rf "${W:?}/$k"; echo "warmash: dropped $k"
    done
    echo "warmash: kept $(echo $keep)" ;;
*) echo "usage: warmash.sh push KEY TAR | seed KEY CACHE [NEWER-THAN] | mcc KEY DIR | merge KEY | gc KEEP | leak TAR"; exit 2 ;;
esac
