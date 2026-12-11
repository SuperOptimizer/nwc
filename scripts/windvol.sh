#!/bin/sh
# windvol.sh DIR INDEX.json [winding shards options]: the volcomp shards an index's windows reach, from dl.ash2txt into the
# volumes windfetch.sh's sheets config names (DIR/vol/SCROLL/ZARR/0), with each array's zarr.json. WINDING: the winding
# binary (default build/examples/winding).   e.g. scripts/windvol.sh /data/windtrain/pub pub/index.json --split val --first 8
set -eu
D=$1 IX=$2; shift 2
W=${WINDING:-build/examples/winding}
U=https://dl.ash2txt.org/community-uploads/forrest/volcomp
get() {   # local path under DIR/vol -> its URL under volcomp/SCROLL/volumes
  rel=${1#"$D/vol/"}; sc=${rel%%/*}
  [ -s "$1" ] || { mkdir -p "$(dirname "$1")"; curl -sfo "$1.part" "$U/$sc/volumes/${rel#*/}"; mv "$1.part" "$1"; }
}
for v in $(grep -o "\"volume\": \"[^\"]*\"" "$IX" | cut -d'"' -f4 | sort -u); do get "$v/zarr.json"; done
n=0
"$W" shards "$IX" "$@" | while read -r v c; do get "$v/$c" && n=$((n + 1)) && echo "$v/$c"; done | wc -l | sed 's/$/ shards present/'
