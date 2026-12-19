#!/bin/sh
# scripts/inkqual.sh TAG "PROFILE..." "SHEET..." [ZARR_URL SEG_URL]: upstream ink models (inksdk profiles) on tifxyz segments, on a
# GPU instance. Fetches the scan's level 0 (a sharded zarr, public HTTPS), each sheet's x/y/z.tif + meta.json and each profile's
# checkpoint (public HF / GitHub, pinned revisions), renders every sheet (build/examples/surfrender: 33 layers, -16..+16 along
# the normal, the normal toward the next sheet's mesh - the last sheet's away from the previous), runs each profile on it
# (inksdk run --vol: forward and reverse maps where the profile has both) and writes OUT/<sheet>/<model>-{fwd,rev}.png (8-bit,
# 0 off the surface; gambiarra's at 4.8 um a pixel: mask-4.8um) plus OUT/<sheet>/mask.u8.zst ([H][W], 255 on the surface) and OUT/log.tsv (sheet, model, seconds, tiles, the share of the surface reading
# 0). With /root/.hf_hdr (coord -S hf): OUT as inkqual/TAG.tar uploaded to the private dataset verditelabs/mega-data.
# INKQUAL_TTA="PROFILE=N ...": inksdk --tta N for those profiles (dihedral test-time augmentation; default 1). INKQUAL_MAP=
# "PROFILE=A,B ...": surfrender --map A B for those (an intensity domain). OUT/<sheet>/surface.png: the CT on the surface.
# INKQUAL_CHARTS="NAME ..." with INKQUAL_CHARTS_URL (a private HF folder, /root/.hf_hdr): each profile also on those charts of
# each sheet (URL/<sheet>/NAME.uv.f32.zst, surfrender --uv), outputs suffixed -NAME (gambiarra: the grid only).
# INKQUAL_SHIFTS="shiftS ...": each profile also on the surface volume shifted S voxels along the normal (-shiftS outputs).
# INKQUAL_ARMS: the arms run instead (default: grid, the charts, the shifts).
#   sh scripts/inkqual.sh bench "ink_9um@reader-v3 hecate@9.6um" "000001"
# Defaults: PHerc1756p 20261205132653 (volcomp, 8.139 um) and qual's sandwich-v5 segments.
set -u
TAG=$1 PROFS=$2 SHEETS=$3
Z=${4:-https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1756p/volumes/20261205132653-8.139um-1.65m-99keV-masked.zarr/0}
G=${5:-https://dl.ash2txt.org/community-uploads/qual/PHerc1756p/sandwich-v5/segments}
W=${INKQUAL_DIR:-/root/inkqual} B=$(pwd)/build/examples
OUT=$W/out-$TAG
mkdir -p "$W/vol" "$W/seg" "$W/models" "$OUT"
t0=$(date +%s)

# the scan: every shard that exists (absent ones read as 0)
if [ ! -f "$W/vol/.done" ]; then
    curl -sf -o "$W/vol/zarr.json" "$Z/zarr.json" || { echo "inkqual: no $Z/zarr.json"; exit 1; }
    for z in 0 1 2 3 4 5 6 7; do for y in 0 1 2 3 4 5 6 7; do for x in 0 1 2 3 4 5 6 7; do echo "$z/$y/$x"; done; done; done |
        xargs -P 16 -I{} sh -c 'mkdir -p "$(dirname "$1/c/{}")"; curl -sf --retry 3 -o "$1/c/{}" "$2/c/{}" || rm -f "$1/c/{}"' _ "$W/vol" "$Z"
    touch "$W/vol/.done"
fi
echo "inkqual: scan $(du -shL "$W/vol" | cut -f1) at $(( $(date +%s) - t0 )) s"

# the checkpoints (the ink-sdk's fetch, its pinned revisions)
HF=https://huggingface.co
get() { [ -s "$W/models/$1" ] || { mkdir -p "$(dirname "$W/models/$1")" && curl -sfL --retry 3 -o "$W/models/$1" "$2"; } || echo "inkqual: cannot fetch $1"; }
for p in $PROFS; do
    case $p in
    ink_9um@reader-v3) get reader-v3/reader-v3.pth $HF/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth ;;
    ink_9um@reader-v4) get reader-v4/reader-v4.pth $HF/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth ;;
    hecate@9.6um) get hecate/hecate_9.6um.pth $HF/scrollprize/hecate/resolve/9cb86e500e944b11a06a7020403cde5dffb5bcb2/hecate_9.6um.pth ;;
    studio@softloss-20261023) get studio/studio-softloss-20261023-ema.safetensors https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors ;;
    timesformer@gp-scroll1) get timesformer-gp-scroll1/model.safetensors $HF/scrollprize/timesformer_GP_scroll1/resolve/61b81d31ddb93c89a2b3b00c66769d18bd96ccb2/model.safetensors ;;
    gambiarra@paris4-4.8um) get gambiarra/model.safetensors $HF/scrollprize/ink_paris4_3d_4.8um_gambiarra/resolve/4c7119858d4390747e14ddfea6cedcebe65e0530/model.safetensors ;;
    v8in@ink-8um-v8in) get ink-8um-v8in/model.safetensors $HF/YoussefMoNader/ink-8um-v8in/resolve/d89166b41a3f5fad7749b3d7c0fdd1bd3695d844/model.safetensors
        get ink-8um-v8in/config.json $HF/YoussefMoNader/ink-8um-v8in/resolve/d89166b41a3f5fad7749b3d7c0fdd1bd3695d844/config.json ;;
    *) echo "inkqual: no checkpoint source for $p" ;;
    esac
done

seg() { [ -s "$W/seg/$1/z.tif" ] || { mkdir -p "$W/seg/$1" && for f in x.tif y.tif z.tif meta.json; do curl -sf --retry 3 -o "$W/seg/$1/$f" "$G/$1/$f" || return 1; done; }; }
printf 'sheet\tmodel\tseconds\ttiles\tzero_share\tD\tH\tW\n' > "$OUT/log.tsv"
for s in $SHEETS; do
    n=$(printf '%06d' $(( $(echo "$s" | sed 's/^0*//') + 1 ))) p=$(printf '%06d' $(( $(echo "$s" | sed 's/^0*//') - 1 )))
    seg "$s" || { echo "inkqual: no segment $s"; continue; }
    if seg "$n"; then side="--toward $W/seg/$n"; elif seg "$p"; then side="--toward $W/seg/$p --away"; else side=""; fi
    o=$OUT/$s r=$W/r-$s
    mkdir -p "$o" "$r"
    for arm in ${INKQUAL_ARMS:-grid ${INKQUAL_CHARTS:-} ${INKQUAL_SHIFTS:-}}; do
    # an arm: the mesh's own grid, or a chart (NAME.uv.f32 of $INKQUAL_CHARTS_URL/<sheet>/NAME.uv.f32.zst: surfrender --uv)
    asfx= uvo=
    case $arm in shift*) asfx=-$arm uvo="--shift ${arm#shift}" ;; esac
    if [ "$arm" != grid ] && [ "${arm#shift}" = "$arm" ]; then
        asfx=-$arm uvo="--uv $W/charts/$s/$arm.uv.f32"
        if [ ! -s "$W/charts/$s/$arm.uv.f32" ]; then
            mkdir -p "$W/charts/$s"
            curl -sfL -H @/root/.hf_hdr -o "$W/charts/$s/$arm.uv.f32.zst" "$INKQUAL_CHARTS_URL/$s/$arm.uv.f32.zst" && zstd -q -d -f --rm "$W/charts/$s/$arm.uv.f32.zst" ||
                { echo "inkqual: no chart $arm for $s"; continue; }
        fi
    fi
    cur=
    for m in $PROFS; do
        # the surface volume at the model's scale: 1 voxel a pixel (8 - 9.6 um models), or gambiarra's 4.8 um (65 layers; the grid only)
        case $m in gambiarra@*) [ "$arm" = grid ] || continue; want="--res $(awk -v u=${INKQUAL_UM:-8.139} 'BEGIN { printf "%.5f", 4.8 / u }') --half 32" sfx=-4.8um ;; *) want="" sfx= ;; esac
        mp=$(echo " ${INKQUAL_MAP:-} " | sed -n "s/.* $m=\([-0-9.]*\),\([-0-9.]*\) .*/\1 \2/p")
        [ -n "$mp" ] && want="$want --map $mp" sfx="$sfx-map"
        sfx=$asfx$sfx
        if [ "$cur" != "x$want" ]; then
            line=$("$B/surfrender" render "$W/vol" "$W/seg/$s" "$r" $want $uvo $side --threads "$(nproc)" | tee /dev/stderr | grep '^surfrender: [0-9]')
            set -- $line
            D=$2 H=$3 Wd=$4 cur="x$want"
            zs=$(echo "$line" | sed 's/.*px, \([0-9.]*\) of them.*/\1/')
            cp "$r/mask.u8" "$o/mask$sfx.u8" && zstd -q -f --rm "$o/mask$sfx.u8"
            cp "$r/surface.png" "$o/surface$sfx.png"
        fi
        mn=$(echo "$m" | tr '@' '-')$asfx
        rm -f "$r"/forward.f32 "$r"/reverse.f32
        ts=$(date +%s)
        tta=$(echo " ${INKQUAL_TTA:-} " | sed -n "s/.* $m=\([0-9]*\) .*/\1/p")
        res=$("$B/inksdk" run "$m" --models "$W/models" --vol "$r/vol.u8" "$D" "$H" "$Wd" --out "$r" --tta "${tta:-1}" 2>&1 | tee /dev/stderr | grep 'tiles in' | tail -1)
        te=$(( $(date +%s) - ts ))
        tiles=$(echo "$res" | sed -n 's/.*, \([0-9]*\) tiles in.*/\1/p')
        [ -f "$r/forward.f32" ] && "$B/surfrender" png "$r/forward.f32" "$r/mask.u8" "$H" "$Wd" "$o/$mn-fwd.png"
        [ -f "$r/reverse.f32" ] && [ "$m" = "${m#gambiarra@}" ] && [ "$m" = "${m#hecate@}" ] && "$B/surfrender" png "$r/reverse.f32" "$r/mask.u8" "$H" "$Wd" "$o/$mn-rev.png"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$s" "$m$asfx" "$te" "${tiles:-?}" "$zs" "$D" "$H" "$Wd" >> "$OUT/log.tsv"
        echo "inkqual: $s $m$asfx ${te} s"
    done
    done
    rm -f "$r/vol.u8" "$r/mask.u8" "$r/forward.f32" "$r/reverse.f32" "$r/mean.f32" "$r/valid.u8"
    rmdir "$r" 2> /dev/null
done
echo "inkqual: done at $(( $(date +%s) - t0 )) s"
cat "$OUT/log.tsv"

if [ -f /root/.hf_hdr ]; then
    tar -C "$W" -cf "$W/$TAG.tar" "out-$TAG"
    f=$W/$TAG.tar H=/root/.hf_hdr U=https://huggingface.co R=verditelabs/mega-data P=inkqual/$TAG.tar
    sz=$(wc -c < "$f") oid=$(sha256sum "$f" | cut -d' ' -f1)
    j=$(curl -s -m 120 -H @"$H" -H 'Accept: application/vnd.git-lfs+json' -H 'Content-Type: application/vnd.git-lfs+json' \
        -d "{\"operation\":\"upload\",\"transfers\":[\"basic\"],\"hash_algo\":\"sha256\",\"objects\":[{\"oid\":\"$oid\",\"size\":$sz}]}" \
        "$U/datasets/$R.git/info/lfs/objects/batch")
    href=$(printf '%s' "$j" | grep -o '"upload":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
    if [ -n "$href" ]; then
        curl -sf -m 7200 --retry 3 -X PUT -T "$f" "$href" -o /dev/null || { echo "inkqual: upload failed"; exit 1; }
        vref=$(printf '%s' "$j" | grep -o '"verify":{"href":"[^"]*"' | sed 's/.*"href":"//; s/"$//')
        [ -z "$vref" ] || curl -sf -m 120 -H @"$H" -H 'Content-Type: application/vnd.git-lfs+json' -d "{\"oid\":\"$oid\",\"size\":$sz}" "$vref" -o /dev/null || { echo "inkqual: verify failed"; exit 1; }
    fi
    printf '%s\n%s\n' "{\"key\":\"header\",\"value\":{\"summary\":\"inkqual $TAG\"}}" "{\"key\":\"lfsFile\",\"value\":{\"path\":\"$P\",\"algo\":\"sha256\",\"oid\":\"$oid\",\"size\":$sz}}" |
        curl -sf -m 120 -H @"$H" -H 'Content-Type: application/x-ndjson' --data-binary @- "$U/api/datasets/$R/commit/main" -o /dev/null || { echo "inkqual: commit failed"; exit 1; }
    echo "inkqual: uploaded $P ($sz bytes, sha256 $oid)"
fi
