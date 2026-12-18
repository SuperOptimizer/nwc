#!/bin/sh
# podmcc.sh REV DEST (runs ON a pod with the pod image, ufsm-hostfs:mcc-<rev>): mcc at microc revision REV, fetched from GitHub (MICROC_REPO)
# and built here, installed in DEST (mcc, linux-x64, cuda, VERSION: an install's layout), with the image's third-party
# libraries (/usr/linux-x64/ext). For a gate or a pod whose -m rev is not the image's (scripts/intgate.sh, and
# /data/nwc-pods/boot.sh on forlindesk2). Nothing comes from forlindesk2: GitHub down, this fails.
# The image has no C library headers of a distribution, so the steps are run one by one rather than `make x64 cuda`:
#   mcc itself with the image's (cc = its mcc; -w: a newer mcc's warnings must not stop an older tree's -Werror)
#   mklxlibc.sh (libc/mklxlibc.sh once microlibc is vendored there; its glibc-only part, libmcc.a for -mglibc links,
#   skipped: no /usr/include here), mkcuda.sh
#   mkinstall.sh with the image's ext (EXTFROM=/usr: microbuild is built beside mcc with its zstd), then ext from the
#   image again (an older mkinstall.sh). Log: B/build.log.
R=$1 DEST=$2 U=${MICROC_REPO:-https://github.com/SuperOptimizer/microc}
[ -n "$R" ] && [ -n "$DEST" ] || { echo "usage: podmcc.sh REV DEST" >&2; exit 2; }
B=/root/microc-$R; t0=$(date +%s)
rm -rf $B "$DEST" && git init -q $B && cd $B || exit 1
git fetch -q --filter=blob:none $U "+refs/heads/*:refs/remotes/o/*" && git checkout -q --detach "$R" ||
    { echo "podmcc: microc $R is not on GitHub ($U)" >&2; exit 1; }
# (the C library's scripts: libc/ since microlibc is vendored there, the root before; the CUDA run time's: cuda/ since
# microcuda is vendored there, the root before)
LX=mklxlibc.sh; [ -f libc/mklxlibc.sh ] && LX=libc/mklxlibc.sh
MK=mkcuda.sh; [ -f cuda/mkcuda.sh ] && MK=cuda/mkcuda.sh
MI=mkinstall.sh; [ -f rootfs/mkinstall.sh ] && MI=rootfs/mkinstall.sh   # (the rootfs's scripts: rootfs/ since microrootfs is vendored there)
sed -i 's#if \[ -n "\$GS" \] || {#if [ -n "$GS" ] || [ -f /usr/include/fcntl.h ] \&\& {#' $LX
grep -q 'fcntl.h ] &&' $LX || { echo "podmcc: $LX is not as expected" >&2; exit 1; }
{ make -j"$(nproc)" CC="cc -w" build/stage0/mcc && sh $LX build/stage0/mcc build/stage0 x86_64 &&
  sh $MK build/stage0/mcc build/stage0 && EXTFROM=/usr sh $MI build/stage0/mcc "$DEST"; } > build.log 2>&1 &&
    mkdir -p "$DEST/linux-x64" && rm -rf "$DEST/linux-x64/ext" && cp -r /usr/linux-x64/ext "$DEST/linux-x64/ext" ||
    { echo "podmcc: microc $R did not build:" >&2; tail -5 build.log >&2; exit 1; }
# (its microbuild on PATH too: the Makefiles that look only there - mega's, recon's - build through it as well)
if [ -x "$DEST/microbuild" ] && [ -w /usr/bin ]; then ln -sf "$DEST/microbuild" /usr/bin/microbuild; fi
echo "podmcc: mcc $R in $DEST, $(($(date +%s) - t0)) s"
