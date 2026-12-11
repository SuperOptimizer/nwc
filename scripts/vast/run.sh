#!/bin/sh
# run.sh [-t TYPE] CMD...: scripts/gpurun.sh -g vast[:TYPE] - CMD on a vast instance of the warm pool (nwc-poolN: one
# reused, else one rented: VAST_JOB=bench, class perf; TYPE "big" for 30+ GB), in this checkout's commit as GitHub has it
# (push it first: nothing of the tree goes from here), built there with the mcc of the tree's README (the image's, else
# built from GitHub: podmcc.sh) and the instance's own kernel cache (/root/cache, kept while the instance lives). The GPU
# is the job's alone (an A/B's arms in one call: `gpurun.sh -g vast sh ab.sh`). A small script among CMD's words that git
# does not track (ab.sh, 64 KB at most) goes with it; data never does (fetch it on the instance: HF, S3).
# The pool: an instance is leased under PODS/poolN.lock for the job; idle POOL_IDLE s (1200) it is destroyed by
# sweep.sh; at most POOL_MAX (2) instances. CMD's output comes back as it runs; the exit status is CMD's.
set -u
P=${PODS:-/data/nwc-vast}; export PODS=$P
TYPE=
[ "${1:-}" = -t ] && { TYPE=$2; shift 2; }
[ $# -ge 1 ] || { echo "usage: run.sh [-t TYPE] CMD..." >&2; exit 2; }
SHA=$(git rev-parse HEAD) || exit 2
U=${NWC_REPO:-https://github.com/SuperOptimizer/nwc}
git status --porcelain -uno | grep -q . && echo "vast run: uncommitted changes here; the instance runs $SHA as pushed" >&2
REV=$(sed -n 's/.*tested with mcc \([0-9a-f]\{7\}\).*/\1/p' README.md | head -1)
[ -n "$REV" ] || { echo "vast run: no tested mcc rev in README.md" >&2; exit 2; }
t0=$(date +%s)
N=
lease() {   # a pool instance of the type, free (its lock), else a new one while the pool has room; N and fd 7 its lease
    for n in $(sh "$P/status.sh" 2>/dev/null | awk -F'\t' '$1 ~ /^nwc-pool[0-9]+$/ && $3 == "RUNNING" { print substr($1, 5) }'); do
        [ "$(cat "$P/$n/type" 2>/dev/null)" = "${TYPE:-small}" ] || continue
        exec 7> "$P/$n.lock"
        flock -n 7 && { N=$n; return 0; }
        exec 7>&-
    done
    live=$(sh "$P/status.sh" 2>/dev/null | awk -F'\t' '$1 ~ /^nwc-pool[0-9]+$/' | wc -l)
    [ "$live" -lt "${POOL_MAX:-2}" ] || return 1
    k=0; while sh "$P/status.sh" 2>/dev/null | grep -q "^nwc-pool$k	"; do k=$((k + 1)); done
    N=pool$k; exec 7> "$P/$N.lock"; flock -n 7 || return 1
    mkdir -p "$P/$N"; echo "${TYPE:-small}" > "$P/$N/type"; rm -f "$P/$N/mcc.rev"
    echo "vast run: renting $N (${TYPE:-small})" >&2
    VAST_JOB=bench VAST_CLASS=perf sh "$P/deploy.sh" "$N" "$TYPE" >&2 || { exec 7>&-; N=; return 1; }
    echo pool > "$P/$N/owner"   # (the pool's: sweep.sh destroys it once idle, not for want of a live owner)
}
w0=$(date +%s)
until lease; do
    [ $(($(date +%s) - w0)) -lt 1800 ] || { echo "vast run: no pool instance in 30 min" >&2; exit 1; }
    echo "vast run: the pool is busy or full: waiting" >&2; sleep 30
done
S=$P/$N/ssh; touch "$P/$N/used"
echo "vast run: $N ($(sh "$P/status.sh" | awk -F'\t' -v n="nwc-$N" '$1 == n { print $4, $5 }')) for $SHA" >&2
# the instance's mcc (once per rev) and tree (once per commit), and the build
if [ "$(sh "$S" "cat /root/mcc.rev 2>/dev/null")" != "$REV" ]; then
    sh "$S" "cat > /root/podmcc.sh" < "$(dirname "$0")/../podmcc.sh" &&
    sh "$S" "if [ \"\$(cat /usr/VERSION 2>/dev/null)\" = $REV ] && [ -x /usr/mcc ]; then rm -rf /root/mccd && mkdir -p /root/mccd && for f in mcc linux-x64 cuda VERSION; do ln -s /usr/\$f /root/mccd/\$f; done && ln -sf /root/mccd/mcc /root/mcc; else
        sh /root/podmcc.sh $REV /root/mcc-$REV > /root/podmcc.log 2>&1 || { tail -3 /root/podmcc.log; exit 1; }; ln -sf /root/mcc-$REV/mcc /root/mcc; fi
        echo $REV > /root/mcc.rev" || { echo "vast run: no mcc $REV on $N" >&2; exit 1; }
fi
sh "$S" "mkdir -p /root/w /root/cache && cd /root/w && { [ -d $SHA/.git ] || { rm -rf $SHA.t && git init -q $SHA.t && cd $SHA.t &&
    git fetch -q --depth 1 $U $SHA && git checkout -q FETCH_HEAD && cd .. && mv $SHA.t $SHA; }; } &&
    cd $SHA && make -s -j\$(nproc) MCC=\$(readlink -f /root/mcc) all examples > /root/w/$SHA.build.log 2>&1 || { tail -5 /root/w/$SHA.build.log; exit 1; }" ||
    { echo "vast run: $SHA did not fetch (pushed?) or build on $N" >&2; exit 1; }
for a in "$@"; do   # (untracked small scripts among the words go along)
    [ -f "$a" ] && ! git ls-files --error-unmatch "$a" > /dev/null 2>&1 && [ "$(wc -c < "$a")" -le 65536 ] &&
        sh "$S" "mkdir -p /root/w/$SHA/$(dirname "$a") && cat > /root/w/$SHA/$a" < "$a"
done
t1=$(date +%s)
echo "vast run: ready in $((t1 - t0)) s; running" >&2
q=; for a in "$@"; do q="$q '$(printf %s "$a" | sed "s/'/'\\\\''/g")'"; done
sh "$S" "cd /root/w/$SHA && export NWC_MCC=\$(readlink -f /root/mcc) NWC_CACHE=/root/cache NWC_TUNE=${NWC_TUNE:-cached} NWC_SEARCH=${NWC_SEARCH:-cached} && $q"
rc=$?
touch "$P/$N/used"
echo "vast run: exit $rc after $(($(date +%s) - t1)) s on $N" >&2
exit $rc
