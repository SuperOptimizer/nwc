#!/bin/sh
# windfetch.sh DIR SCROLL:VOLUME_ID... : the published segment surfaces (surface-compressor .sfc) of those scans from
# dl.ash2txt.org/community-uploads/forrest/surfcomp, as DIR/surf/SCROLL/VOLUME_ID/NAME.sfc, and DIR/sheets.json, a villa
# sheets config over them (a scan whose volume volcomp/ does not mirror is left out) (patch_volumes: DIR/vol/SCROLL/<the volcomp zarr>/0, fetched by windvol.sh).
#   e.g. scripts/windfetch.sh /data/windtrain/pub PHerc0139:20250728140407-9.362um PHerc0172:20241024131838-7.91um
set -eu
D=$1; shift
U=https://dl.ash2txt.org/community-uploads/forrest
mkdir -p "$D/surf"
[ -s "$D/surf/manifest.json" ] || curl -sfo "$D/surf/manifest.json" $U/surfcomp/manifest.json
dirs= vols=
for sv in "$@"; do
  sc=${sv%%:*} vid=${sv#*:}
  z=$(curl -sf "$U/volcomp/$sc/volumes/" | grep -o "href=\"${vid%%-*}-[^\"]*\.zarr/\"" | head -1 | cut -d'"' -f2) || true
  [ -n "$z" ] || { echo "windfetch: no volume ${vid%%-*} under volcomp/$sc: left out" >&2; continue; }
  mkdir -p "$D/surf/$sc/$vid"
  grep -o "\"path\": \"$sc/segments/[^\"]*-on-$vid\.sfc\"" "$D/surf/manifest.json" | cut -d'"' -f4 | while read -r p; do
    f="$D/surf/$sc/$vid/$(basename "$p")"
    if [ ! -s "$f" ]; then curl -sfo "$f.part" "$U/surfcomp/$p"; mv "$f.part" "$f"; fi
  done
  dirs="$dirs${dirs:+, }\"$D/surf/$sc/$vid\"" vols="$vols${vols:+, }\"$D/vol/$sc/${z%/}/0\""
  echo "$sc $vid: $(ls "$D/surf/$sc/$vid" | wc -l) surfaces, volume $z"
done
printf '{"data": {"patches_dir": [%s], "patch_volumes": [%s]}}\n' "$dirs" "$vols" > "$D/sheets.json"
