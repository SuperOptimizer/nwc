#!/bin/sh
# scripts/lint.sh [FILE...]: a second compiler's diagnostics over nwc's C sources, check only (mcc builds everything; this
# builds nothing). gcc (or clang: LINT_CC=clang) -fsyntax-only -std=c23 -Wall -Wextra, with mcc's own headers (its
# cuda_runtime.h, the ext libraries'), so a C23 constraint mcc missed is still caught: int cv[11] passed for a
# const int64_t * broke mx wgrad for hours with no diagnostic. Exit 1 on any warning or error.
# Noise turned off here, by name, with the reason:
#   -Wno-missing-field-initializers  designated / {0} initializers leave the rest zero on purpose (60 hits)
#   -Wno-unused-parameter            callback signatures (lowering hooks, job runners) take what they don't use
# make lint; scripts/intgate-host.sh's cpu job runs it (skipped there when no gcc/clang).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
CC=${LINT_CC:-gcc}
command -v "$CC" > /dev/null 2>&1 || { echo "lint: no $CC: skipped"; exit 0; }
# (a gcc that is mcc - our images' - is not a second compiler)
"$CC" --version 2>/dev/null | head -1 | grep -q '^mcc' && { echo "lint: $CC is mcc: skipped"; exit 0; }
MCC=${MCC:-${NWC_MCC:-$HOME/.local/mcc/mcc}}
D=$(dirname "$MCC")
[ $# -gt 0 ] || set -- src/*.c lib/*.c examples/*.c examples/nets/*.c
tmp=$(mktemp -d); k=0
for f in "$@"; do
    k=$((k + 1))
    "$CC" -fsyntax-only -std=c23 -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -D_GNU_SOURCE \
        -Iinclude -Isrc -Ithird_party/volcomp -Ithird_party/sfc -isystem "$D/cuda/include" -isystem "$D/linux-x64/ext/include" "$f" > "$tmp/$k" 2>&1 &
    # (LINT_J at a time, then all waited for: POSIX sh, no `jobs`)
    [ $((k % ${LINT_J:-8})) != 0 ] || wait
done
wait
cat "$tmp"/* > "$tmp/all"
n=$(grep -c 'warning:\|error:' "$tmp/all")
cat "$tmp/all"
rm -r "$tmp"
echo "lint: $# files, $n diagnostics ($CC)"
[ "$n" = 0 ]
