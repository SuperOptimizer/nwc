#!/bin/sh
# scripts/csbuild.sh MCCDIR MICROC [NWC [TARGET...]]: nwc built against glibc, dynamically, for NVIDIA's tools that inject
# through LD_PRELOAD or libcuda's CUDA_INJECTION64_PATH (compute-sanitizer, Nsight Compute): a static program ignores the
# one and cannot load the other ("terminated before first instrumented API call", ncu's "No kernels were profiled").
# A tool, not part of the build: nwc itself stays static, built by mcc alone.
#   MCCDIR  an mcc install (~/.local/mcc-<rev>); MICROC  a microc checkout at the same rev (its glibc headers, mkcuda.sh)
#   NWC     the nwc checkout to build in (default: this directory); the build goes to NWC/build-glibc
#   TARGET  what to build there besides nwc (default examples/winding): examples/nets/ultra, ...
# Makes: MICROC-built mcudahw on glibc (NWC/cs-hw/cudahw), NWC/mccg-dir/mcc (the compiler nwc's JIT calls: C against
# glibc, -shared links -nostdlib, .cu as is; cuda/ and linux-x64/ beside it are the install's), build-glibc/nwc and the
# targets. Run with NWC_MCC=NWC/mccg-dir/mcc and a cache of its own (the CPU .so files differ from a static build's).
set -e
MD=$1 M=$1/mcc; U=$2; N=${3:-$PWD}
G=$U/libc/glibc/include
[ -x "$M" ] && [ -d "$G" ] || { echo "usage: csbuild.sh MCCDIR MICROC [NWC [TARGET...]]" >&2; exit 2; }
shift 2; [ $# -gt 0 ] && shift
T=${*:-examples/winding}
cd $U
MK=mkcuda.sh; [ -f cuda/mkcuda.sh ] && MK=cuda/mkcuda.sh   # (microcuda vendored at cuda/ from the bump after e12451d)
sed 's|sh cuda/hw/mklib.sh "\$CC"|sh cuda/hw/mklib.sh "$MCC"|' $MK > $N/.mkcuda-glibc.sh   # (the device library: plain mcc)
HWCC="$M -mglibc -isystem $G" sh $N/.mkcuda-glibc.sh $M $N/cs-hw hw
rm -f $N/.mkcuda-glibc.sh
cd $N
H=$N/cs-hw/cudahw
mkdir -p mccg-dir build-glibc
ln -sfn $MD/cuda mccg-dir/cuda
ln -sfn $MD/linux-x64 mccg-dir/linux-x64
cat > mccg-dir/mcc <<EOM
#!/bin/sh
case " \$* " in *" -shared "*) exec $M "\$@" -nostdlib ;; *.cu" "*) exec $M "\$@" ;; esac
exec $M -mglibc -isystem $G "\$@"
EOM
chmod +x mccg-dir/mcc
cat > build-glibc/glibcshim.c <<'EOM'
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
const char *mcuda_backend(void) { return "gpu"; }   /* (the mux's; libcudart here is mcudahw alone) */
long __clone_raw(int (*fn)(void *), void *stack, long flags, void *arg, int *ptid, void *fs, int *ctid)
{ (void)fs; long r = clone(fn, stack, (int)flags, arg, ptid, (void *)0, ctid); return r < 0 ? -errno : r; }
EOM
$M -mglibc -isystem $G -O2 -c build-glibc/glibcshim.c -o build-glibc/glibcshim.o
sed 's/^CFLAGS := -static /CFLAGS := /' Makefile > build-glibc/Makefile.glibc
L="build-glibc/glibcshim.o -L$H/lib64 -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread -ldl"
MK="make -f build-glibc/Makefile.glibc -j12 B=build-glibc CUDA=$H EXT=/usr"
nice -n 19 $MK MCC="$M -mglibc -isystem $G" LIBS="$L" build-glibc/nwc
rm -f build-glibc/libnwc.a && ar rcs build-glibc/libnwc.a build-glibc/src/*.o build-glibc/lib/*.o   # (mcc's ar: no index)
for t in $T; do nice -n 19 $MK MCC="$M -mglibc -isystem $G" LIBS="$L" build-glibc/$t; done
echo "csbuild: $N/build-glibc/nwc, $(for t in $T; do printf '%s ' $N/build-glibc/$t; done); NWC_MCC=$N/mccg-dir/mcc"
