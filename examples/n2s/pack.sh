#!/bin/sh
# pack.sh NAME PATH...: PATHs (relative to PACK_SRC, default .) as a tar stream, zstd -1, 1900 MB parts, to HF (verditelabs/mega-data,
# hfput.sh beside this script, HF_HDR the token header file) at recon/n2s/NAME/partNN, each part deleted once up (work dir PACK_WORK,
# default $TMPDIR or /tmp); prints "NAME NPARTS" when every part is up. n2sjob.sh fetches them (NP = NPARTS).
set -eu
N=$1; shift; H=$(cd "$(dirname "$0")" && pwd)/hfput.sh; W=${PACK_WORK:-${TMPDIR:-/tmp}}/pack-$N; mkdir -p $W; cd "${PACK_SRC:-.}"
tar -cf - "$@" | nice -n 19 zstd -1 -T4 -q | (cd $W && split -b 1900M -d -a 2 - part)
k=0; for p in $(ls $W | sort); do nice -n 19 sh $H $W/$p recon/n2s/$N/$p; rm -f -- $W/$p; k=$((k + 1)); done
rmdir $W; echo "$N $k"
