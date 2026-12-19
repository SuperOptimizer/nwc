#!/bin/sh
# warmget.sh KEY CACHE (on an instance): the public kernel cache's bundles for KEY (mcc-<rev>; warmash.sh) unpacked into CACHE, once a
# job: CACHE/.seeded-KEY marks it done (a second arm of an A/B fetches nothing; .warmget-short-KEY, a fetch cut short, holds
# off another for 2 h). Never holds a job up: a bundle moving under
# WARMGET_LOW bytes/s (default 1 MB/s) for 60 s is dropped, and the whole fetch stops after WARMGET_TMO seconds (default 300); a bundle
# lands whole or not at all (unpacked aside first: no cut-off entry), the rest compiles cold, with a warning. Exit 0 always; prints one "warmget:" line.
# (12-19: three A/B jobs on one vast host spent $1.59 in a 256 MB fetch repeated per arm at a few hundred KB/s.)
K=$1 C=$2 U=${WARMASH_URL:-https://dl.ash2txt.org/community-uploads/forrest/nwc-warm}/$1
mkdir -p "$C" || { echo "warmget: $C: cannot make it"; exit 0; }
[ -f "$C/.seeded-$K" ] && { echo "warmget: $K already fetched here"; exit 0; }
[ -n "$(find "$C" -maxdepth 1 -name ".warmget-short-$K" -mmin -120 2>/dev/null)" ] && { echo "warmget: $K came short here under 2 h ago: not again (cold)"; exit 0; }
t0=$(date +%s) T=${WARMGET_TMO:-300} nb=0 bad=0
for b in $(curl -sf -m 30 "$U/index.txt"); do
    left=$((T - ($(date +%s) - t0)))
    [ $left -le 10 ] && { bad=$((bad + 1)); continue; }
    rm -rf "$C/.warmget" && mkdir -p "$C/.warmget" || break
    if curl -sf -m $left --speed-limit ${WARMGET_LOW:-1048576} --speed-time 60 "$U/$b" | zstd -q -dc --long=27 | tar -C "$C/.warmget" -xf - 2>/dev/null &&
        cp -a "$C/.warmget/." "$C/"; then nb=$((nb + 1)); else bad=$((bad + 1)); fi
done
rm -rf "$C/.warmget"
touch "$C/.seeded"
[ $bad -eq 0 ] && touch "$C/.seeded-$K" || touch "$C/.warmget-short-$K"
s="warmget: $K: $nb bundles in $(($(date +%s) - t0)) s, $(find "$C" -type f | wc -l) files"
[ $bad -gt 0 ] && s="$s; WARNING: $bad bundles not fetched (slow host or timeout): those kernels compile cold"
echo "$s"
exit 0
