#!/bin/sh
# scripts/windows/build.sh [-s SRC] [-o OUT] [-b BRANCH] [-u URL] [-j N] [-x] [-t] BOOT: the whole stack on Windows from source, with nothing
# but Git (its sh runs this) and, to use the GPU, NVIDIA's driver. BOOT is the archive that mkboot.sh makes (or an unpacked one, or an
# install of microc's rootfs/mkwininstall.sh): the mcc.exe that compiles the first mcc.exe, its C library, our shell and tools.
#   sh scripts/windows/build.sh mcc-boot-<rev>.tar.gz
#   -s SRC      the directory that holds (or gets) the clones microc, nwc, mega, recon (default: the one this nwc clone is in). One that is
#               there is built as it stands, not updated; one that is not is cloned
#   -o OUT      where the toolchain goes: OUT/mcc (default SRC/../toolchain); OUT/stage is scratch, removed at the end
#   -b BRANCH   what is cloned (default: this nwc clone's branch)      -u URL    from URL/<name> (default: beside this clone's origin)
#   -j N        jobs (default: the CPUs but four)
#   -x          the third-party libraries (zlib, zstd, blosc, curl ...) from source too: downloads them, sha256 checked, into OUT/ext (default: BOOT's)
#   -t          then the quick tests, on the CPU: nwc's quick suite, recon's two short codec tests, mega's reserved-region checker
# It ends with the paths of what it made. A second run builds only what has changed, except the toolchain, which is made anew each time.
set -e
usage() { sed -n '2,/^set -e/s/^# \{0,1\}//p' "$0" >&2; exit 2; }
case $(uname -s) in MINGW*|MSYS*) ;; *) echo "build.sh: run it with Git's sh, on Windows" >&2; exit 2;; esac
H=$(cd "$(dirname "$0")/../.." && pwd -W)
SRC= OUT= BR= URL= J= X= T=
while getopts s:o:b:u:j:xt c; do
    case $c in s) SRC=$OPTARG;; o) OUT=$OPTARG;; b) BR=$OPTARG;; u) URL=$OPTARG;; j) J=$OPTARG;; x) X=1;; t) T=1;; *) usage;; esac
done
shift $((OPTIND - 1))
[ $# = 1 ] && [ -e "$1" ] || usage
full() { case $1 in /*|?:*) cygpath -m "$1";; *) cygpath -m "$PWD/$1";; esac; }
BOOT=$(full "$1")
SRC=$(full "${SRC:-$H/..}"); mkdir -p "$SRC"; SRC=$(cd "$SRC" && pwd -W)
OUT=$(full "${OUT:-$SRC/../toolchain}"); mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd -W)
case $SRC$OUT in *[\ \'\"\$]*) echo "build.sh: no spaces or quotes in the paths, please ($SRC, $OUT): make and the scripts split words" >&2; exit 2;; esac
BR=${BR:-$(git -C "$H" symbolic-ref --short -q HEAD || echo main)}
if [ -z "$URL" ]; then URL=$(git -C "$H" remote get-url origin); URL=${URL%/}; URL=${URL%/*}; fi
n=$(nproc); J=${J:-$((n > 6 ? n - 4 : 2))}
LC_ALL=C; export LC_ALL
# (a caller's settings of these would reach the builds)
unset MCC CC CUDA EXT NWC B MB OBJ FPFLAGS LIBC NWC_CFLAGS MCC_FLAGS
t0=$(date +%s); step() { echo "== $(($(date +%s) - t0)) s: $*"; }

step "clones in $SRC"
for r in microc nwc mega recon; do
    if [ ! -e "$SRC/$r/.git" ]; then git clone -q -c core.autocrlf=false -b "$BR" "$URL/$r" "$SRC/$r"; fi
    echo "   $r $(git -C "$SRC/$r" rev-parse --short=7 HEAD)$(git -C "$SRC/$r" diff --quiet HEAD || echo +)"
done

S=$OUT/stage; rm -rf "$S"; mkdir -p "$S/m/windows-x64"
if [ -d "$BOOT" ]; then M=$BOOT
else
    step "unpacking $BOOT"
    mkdir "$S/boot"; tar xzf "$(cygpath -u "$BOOT")" -C "$(cygpath -u "$S/boot")"; M=$S/boot/mcc
fi
[ -f "$M/mcc.exe" ] && [ -f "$M/bin/mbox.exe" ] || { echo "build.sh: $BOOT has no mcc.exe and bin/mbox.exe" >&2; exit 1; }
# our shell and tools, a name each (the archive has the one file)
if [ ! -f "$M/bin/sh.exe" ]; then
    for a in $("$M/bin/mbox.exe" --list | tr -d '\r'); do ln -f "$M/bin/mbox.exe" "$M/bin/$a.exe"; done
    cp "$M/mcc.exe" "$M/bin/make.exe"
fi

# from here on nothing of Git's but git itself: our shell, our tools
G=$(dirname "$(command -v git)")
run() { PATH="$(cygpath -u "$M/bin"):$G:/c/Windows/System32" "$M/bin/sh.exe" -e "$@"; }
D=$S/m
cd "$SRC/microc"
if [ -n "$X" ]; then
    step "third-party sources"
    EXT=$(cygpath -u "$OUT/ext") sh libc/ext/fetch.sh zlib-1.4 zstd-1.5.7 c-blosc-1.21.6 libjpeg-turbo-2.1.5.1 curl-8.11.0 xxHash-0.8.3 bearssl-0.6
fi
step "microc: mcc.exe, its C library, CUDA, the shell and tools"
cat > "$S/microc.sh" <<'XE'
M=$1 D=$2 X=$3
CC1="-ffast-math -w"
$M/mcc.exe --target=x86_64-windows $CC1 -o $D/mcc.exe src/*.c
sh libc/mkwinlibc.sh $D/mcc.exe $D
$D/mcc.exe --target=x86_64-windows $CC1 -o $D/mcc2.exe src/*.c   # (mcc.exe has the C library in it: once more, with its own)
mv $D/mcc2.exe $D/mcc.exe
if [ -n "$X" ]; then
    sh rootfs/mkwinbox.sh $D/bin
    EXT=$X ARCH=windows sh rootfs/mkulibs.sh $D/mcc.exe $D
else
    mkdir -p $D/windows-x64/ext
    cp -R $M/windows-x64/ext/include $M/windows-x64/ext/lib $D/windows-x64/ext/
fi
CUDA_FLAVOURS=windows-x64 sh cuda/mkcuda.sh $D/mcc.exe $D
XE
MCC=$D/mcc.exe; export MCC; OBJ=$S/winbox; export OBJ
run "$S/microc.sh" "$M" "$D" "${X:+$OUT/ext}"
REPLACE=1 run rootfs/mkwininstall.sh "$D/mcc.exe" "$OUT/mcc"
unset MCC OBJ
N=$OUT/mcc
make() { d=$1; shift; (cd "$SRC/$d" && PATH="$(cygpath -u "$N/bin"):$G:/c/Windows/System32" "$N/mcc.exe" make -s -j"$J" MCC="$N/mcc.exe" "$@"); }
step "nwc";   make nwc all examples
step "mega";  make mega NWC=../nwc all
step "recon"; make recon

if [ -n "$T" ]; then
    export MCUDA_BACKEND=cpu NWC_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_MCC="$N/mcc.exe" NWC_CACHE="${NWC_CACHE:-$OUT/cache}" NWC_TEST_J="$J"
    PATH="$PATH:$(cygpath -u "$N/bin")"
    step "nwc test --quick (CPU)"; (cd "$SRC/nwc" && out/nwc.exe test --quick > "$OUT/nwc-quick.txt" 2>&1) || { tail -n 40 "$OUT/nwc-quick.txt"; exit 1; }
    tail -n 1 "$OUT/nwc-quick.txt"
    step "recon, mega"
    for k in pcodec upc_synth; do (cd "$SRC/recon" && out/recon.exe test $k | tail -n 1); done
    make mega NWC=../nwc test
fi
rm -rf "$S"
step "done"
ls -1 "$N/mcc.exe" "$SRC"/nwc/out/nwc.exe "$SRC"/mega/out/mega.exe "$SRC"/mega/out/uw.exe "$SRC"/recon/out/recon.exe
echo "to use nwc: export NWC_MCC=$N/mcc.exe NWC_CACHE=<a directory, C:/...> PATH=\"\$PATH:$(cygpath -u "$N/bin")\""
