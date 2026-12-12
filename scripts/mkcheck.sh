#!/bin/sh
# scripts/mkcheck.sh [MCC]: an incremental build is a clean one. Run in a built checkout (make all examples with MCC,
# default ~/.local/mcc/mcc); works in a copy of it (hard links, the stamp and every file it changes replaced, never written
# in place), with make -q / -n, so nothing here is rebuilt or changed:
#   1. the tree is up to date (make -q)
#   2. a header changed (src/jit.h): plan.o and the examples are rebuilt
#   3. another compiler (a copy of mcc elsewhere: another path) or other flags: every object and example is rebuilt
# Exit 1 with what failed. (scripts/intgate-host.sh's cpu job runs it; objects of two mccs linked into one binary gave
# wrong winding --ref results that looked like miscompiles)
set -u
MCC=${1:-${NWC_MCC:-$HOME/.local/mcc/mcc}}
here=$(cd "$(dirname "$0")/.." && pwd)
# (microbuild, when make is its shim (see Makefile): the same three checks with microbuild -n, in a copy of the sources built
# there: its keys hold the checkout's path while mcc writes it into -g objects, so the gate's build/ is not reused)
MB=${MB-$(command -v microbuild 2>/dev/null || { [ -x "$HOME/.local/bin/microbuild" ] && echo "$HOME/.local/bin/microbuild"; })}
if [ -n "$MB" ]; then
    T=$(mktemp -d "$here/.mkcheck.XXXXXX") || exit 1
    trap 'rm -rf "$T"' EXIT
    for d in BUILD Makefile include src lib examples third_party frozen; do
        [ -e "$here/$d" ] && { cp -a "$here/$d" "$T/$d" || { echo "mkcheck: cannot copy $d"; exit 1; }; }
    done
    cd "$T" || exit 1
    export MICROBUILD_ROOT="$T"
    MCC="$MCC" "$MB" -s :default :examples > mb.log 2>&1 || { tail -5 mb.log; echo "mkcheck: the copy does not build with microbuild"; exit 1; }
    nobj=$(ls build/src/*.o build/lib/*.o 2>/dev/null | wc -l)
    nex=$(find build/examples -type f ! -name '*.d' | wc -l)
    count() { MCC="$1" NWC_CFLAGS="${2:-}" "$MB" -n :default :examples 2>&1 | awk '/ -c / { o++ } / -o build\/examples\// { e++ } END { print o + 0, e + 0 }'; }
    bad=0
    left=$(MCC="$MCC" "$MB" -n :default :examples 2>&1)
    [ -z "$left" ] || { echo "mkcheck: 1. the built tree is not up to date: $(echo "$left" | head -3 | tr '\n' ' ')"; bad=1; }
    cp src/jit.h jit.h.orig && echo '/* mkcheck */' >> src/jit.h
    MCC="$MCC" "$MB" -n :default :examples 2>/dev/null | grep -q 'src/plan.c' || { echo "mkcheck: 2. src/jit.h changed, src/plan.c not rebuilt"; bad=1; }
    set -- $(count "$MCC")
    [ "$2" -ge "$nex" ] || { echo "mkcheck: 2. src/jit.h changed: $2 of $nex examples relinked"; bad=1; }
    cp -p jit.h.orig src/jit.h
    mkdir -p m2 && cp "$(readlink -f "$MCC")" m2/mcc
    set -- $(count "$T/m2/mcc")
    [ "$1" -ge "$nobj" ] && [ "$2" -ge "$nex" ] || { echo "mkcheck: 3. another mcc: $1 of $nobj objects, $2 of $nex examples rebuilt"; bad=1; }
    set -- $(count "$MCC" "-DNWC_MKCHECK")
    [ "$1" -ge "$nobj" ] && [ "$2" -ge "$nex" ] || { echo "mkcheck: 3. other flags: $1 of $nobj objects, $2 of $nex examples rebuilt"; bad=1; }
    [ $bad = 0 ] && echo "mkcheck: ok, microbuild (up to date; a header, another mcc and other flags rebuild: $nobj objects, $nex examples)"
    exit $bad
fi
[ -f "$here/build/.build-id" ] || { echo "mkcheck: no build/.build-id: build first (make all examples)"; exit 1; }
# (in the checkout, so that its hard links stay on one file system: the gate's checkout is on /data, /tmp is another -
# "Invalid cross-device link" failed every gate's cpu job; a copy where links fail all the same)
T=$(mktemp -d "$here/.mkcheck.XXXXXX") || exit 1
trap 'rm -rf "$T"' EXIT
for d in Makefile include src lib examples third_party frozen build; do
    [ -e "$here/$d" ] || continue
    cp -al "$here/$d" "$T/$d" 2>/dev/null || { rm -rf "${T:?}/$d"; cp -a "$here/$d" "$T/$d"; } || { echo "mkcheck: cannot copy $d"; exit 1; }
done
cd "$T" || exit 1
bad=0
nobj=$(ls build/src/*.o build/lib/*.o 2>/dev/null | wc -l)
nex=$(find build/examples -type f ! -name '*.d' | wc -l)
# (make -n lists the commands it would run: one "-c" per object, one "-o build/examples/" per example)
count() { make -n MCC="$1" ${2:+"$2"} all examples 2>&1 | awk '/ -c / { o++ } / -o build\/examples\// { e++ } END { print o + 0, e + 0 }'; }

make -q MCC="$MCC" all examples > /dev/null 2>&1 || { echo "mkcheck: 1. the built tree is not up to date: $(make -n MCC="$MCC" all examples 2>&1 | head -3 | tr '\n' ' ')"; bad=1; }

cp src/jit.h src/jit.h.t && mv src/jit.h.t src/jit.h && touch src/jit.h
set -- $(count "$MCC")
make -n MCC="$MCC" all examples 2>/dev/null | grep -q 'src/plan.c' || { echo "mkcheck: 2. src/jit.h changed, src/plan.c not rebuilt"; bad=1; }
[ "$2" -ge "$nex" ] || { echo "mkcheck: 2. src/jit.h changed: $2 of $nex examples relinked"; bad=1; }

mkdir -p m2 && cp "$(readlink -f "$MCC")" m2/mcc
cp -a build/.build-id build/.build-id.k && mv build/.build-id.k build/.build-id   # (its own inode: make rewrites it here)
set -- $(count "$T/m2/mcc")
[ "$1" -ge "$nobj" ] && [ "$2" -ge "$nex" ] || { echo "mkcheck: 3. another mcc: $1 of $nobj objects, $2 of $nex examples rebuilt"; bad=1; }
set -- $(count "$MCC" "CFLAGS+=-DNWC_MKCHECK")
[ "$1" -ge "$nobj" ] && [ "$2" -ge "$nex" ] || { echo "mkcheck: 3. other flags: $1 of $nobj objects, $2 of $nex examples rebuilt"; bad=1; }

[ $bad = 0 ] && echo "mkcheck: ok (up to date; a header, another mcc and other flags rebuild: $nobj objects, $nex examples)"
exit $bad
