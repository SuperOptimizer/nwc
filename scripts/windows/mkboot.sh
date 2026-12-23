#!/bin/sh
# scripts/windows/mkboot.sh MCC-DIR [OUT-DIR]: the archive scripts/windows/build.sh starts from, mcc-boot-<rev>.tar.gz, out of an install of
# microc's rootfs/mkwininstall.sh (MCC-DIR: what build.sh leaves in toolchain/mcc). Of bin/ only mbox.exe goes in, the one program behind
# every name there; build.sh makes the names again.
set -e
M=$1; O=${2:-.}
[ -f "$M/mcc.exe" ] && [ -f "$M/bin/mbox.exe" ] && [ -f "$M/windows-x64/ext/lib/libzstd.a" ] && [ -f "$M/cuda/lib64/libcudart.a" ] ||
    { echo "usage: scripts/windows/mkboot.sh MCC-DIR [OUT-DIR] (a whole install: with ext and cuda)" >&2; exit 2; }
REV=$(cat "$M/VERSION")
case $REV in *+|unknown) echo "mkboot: note: made of a changed microc tree ($REV)";; esac
mkdir -p "$O"; F=$O/mcc-boot-$REV.tar.gz
T=$O/.mkboot.$$; mkdir "$T"; trap 'rm -rf "$T"' EXIT
mkdir -p "$T/mcc/bin"
cp -R "$M/mcc.exe" "$M/microbuild.exe" "$M/windows-x64" "$M/cuda" "$M/VERSION" "$M/deps.lock" "$T/mcc/"
cp "$M/bin/mbox.exe" "$T/mcc/bin/"
# (sorted, one time and owner: the same install, the same archive)
(cd "$T" && find mcc | LC_ALL=C sort | tar --no-recursion --owner=0 --group=0 --mtime='2026-01-01 00:00:00Z' -cf - -T - | gzip -9n) > "$F"
echo "$F: $(wc -c < "$F") bytes, sha256 $(sha256sum "$F" | cut -d' ' -f1)"
