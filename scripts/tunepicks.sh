#!/bin/sh
# scripts/tunepicks.sh [-o PICKS] [NET...]: the tuner's shipped picks for this machine's GPU (src/tune_picks.inc; jit.c "shipped
# picks"). Each net (default: the priority nets below) trains 2 steps and infers 1 in a fresh cache with every kernel searched
# alone and to the end (NWC_TUNE_CAP 64, a round of 16, no early stop, no followers, no shipped picks taken), each pick noted
# (NWC_TUNE_PICKS: appended to PICKS, default build/tunepicks.txt). Then src/tune_picks.inc keeps the other devices' lines and
# takes this device's from PICKS, one per kernel geometry (the first). Run from the nwc tree after `make examples`, on one GPU
# (CUDA_VISIBLE_DEVICES), with nothing else on it: the picks are timings. Several machines of the same GPU can share the nets
# (-o each its own file, then `scripts/tunepicks.sh -m FILE...` merges them into src/tune_picks.inc without running anything).
O=build/tunepicks.txt; merge=0
while [ $# -gt 0 ]; do
    case $1 in -o) O=$2; shift 2;; -m) merge=1; shift; break;; -u) merge=2; shift; break;; *) break;; esac
done
INC=src/tune_picks.inc
mk_inc() {   # mk_inc FILE...: src/tune_picks.inc from the old one's other devices (merge 2, -u: all its lines the files do not
             # replace) and the files' lines
    devs=$(cat "$@" | awk '{print $2}' | sort -u | tr '\n' ' ')
    [ $merge = 2 ] && devs=
    { sed -n 1,2p $INC
      { cat "$@" | awk 'NF == 12'
        sed -n 's/^"\(.*\)\\n"$/\1/p' $INC | awk -v d="$devs" 'BEGIN {n = split(d, a, " "); for (i = 1; i <= n; i++) skip[a[i]] = 1} !($2 in skip)'; } |
          awk '!seen[$1 " " $2 " " $3]++' | sort -k2,2 -k1,1 -k3,3 | sed 's/^\(.*\)$/"\1\\n"/'
      echo '""'; } > $INC.new && mv $INC.new $INC
    echo "tunepicks: $INC: $(grep -c '^"[cg] ' $INC) picks ($(cat "$@" | awk 'NF == 12' | sort -u -k1,3 | wc -l) of this run's device(s))"
}
[ $merge != 0 ] && { mk_inc "$@"; exit; }
NETS=${*:-ultra ssl_heads ufsm_tiny wind96 ift3 papyrus restore dino_train vwt villawind dino3d dinovol dinovol_vit kaggle_surf lasagna ink3d unet25d hybrid21 resnet3d_ink guided_unet timesformer}
mkdir -p build/tunepicks; : >> $O
export NWC_TUNE=1 NWC_TUNE_CAP=64 NWC_TUNE_BATCH=16 NWC_TUNE_PATIENCE=99 NWC_TUNE_ROOF=0 NWC_TUNE_NOFOLLOW=1 NWC_TUNE_SHIPPED=0 NWC_TUNE_PICKS=$(pwd)/$O
for n in $NETS; do
    C=build/tunepicks/c-$n; rm -rf $C; t0=$(date +%s)
    NWC_CACHE=$C build/examples/nets/$n train 2 > build/tunepicks/$n.train.txt 2>&1 || echo "tunepicks: $n train failed (build/tunepicks/$n.train.txt)"
    NWC_CACHE=$C build/examples/nets/$n infer 1 > build/tunepicks/$n.infer.txt 2>&1 || echo "tunepicks: $n infer failed (build/tunepicks/$n.infer.txt)"
    echo "tunepicks: $n $(($(date +%s) - t0)) s, $(wc -l < $O) picks noted"
    rm -rf $C
done
mk_inc $O
