#!/bin/sh
# run.sh [-t TYPE] CMD...: scripts/gpurun.sh -g vast[:TYPE] - CMD as a coordinator job (coord submit --wait, below: the
# coordinator's instance and its rules); RUN_LEGACY=1, or no coordinator: on a vast instance of the warm pool (nwc-poolN: one
# reused, else one rented: VAST_JOB=bench, class perf; TYPE "big" for 30+ GB), in this checkout's commit as GitHub has it
# (push it first: nothing of the tree goes from here), built there with the mcc of the tree's README (the image's, else
# built from GitHub: podmcc.sh) and the instance's own kernel cache (/root/cache, kept while the instance lives). The GPU
# is the job's alone (an A/B's arms in one call: `gpurun.sh -g vast sh ab.sh`). A small script among CMD's words that git
# does not track (ab.sh, 64 KB at most) goes with it; data never does (fetch it on the instance: HF, S3).
# The pool: an instance is leased under PODS/poolN.lock for the job; idle POOL_IDLE s (1200) it is destroyed by
# sweep.sh; at most POOL_MAX (2) instances. CMD's output comes back as it runs; the exit status is CMD's. The caller's
# NWC_* variables go along (NWC_TUNE / NWC_SEARCH default cached). RUN_FETCH="FILE...": files of the tree CMD wrote,
# brought back. RUN_HFPUT=1: the kernels CMD added pushed to the HF cache (HFCACHE, scripts/hfcache.sh).
set -u
# (through the coordinator - one renter for every agent: its caps, the 5060 Ti default, idle release, cancel cleanup, the
# accounting - with COORD (default /data/coordinator/coord) and no RUN_LEGACY=1. The pool below rented outside it: two
# short wasted rentals in a day, 2026-12-13)
C=${COORD:-/data/coordinator/coord}
if [ "${RUN_LEGACY:-0}" != 1 ] && [ -x "$C" ]; then
    T=
    [ "${1:-}" = -t ] && { T=$2; shift 2; }
    [ $# -ge 1 ] || { echo "usage: run.sh [-t TYPE] CMD..." >&2; exit 2; }
    SHA=$(git rev-parse HEAD) || exit 2
    git status --porcelain -uno | grep -q . && echo "vast run: uncommitted changes here; the instance runs $SHA as pushed" >&2
    git branch -r --contains "$SHA" 2>/dev/null | grep -q . || echo "vast run: $SHA is not on a pushed branch: the instance cannot fetch it" >&2
    REV=$(sed -n 's/.*tested with mcc \([0-9a-f]\{7\}\).*/\1/p' README.md | head -1)
    [ -n "$REV" ] || { echo "vast run: no tested mcc rev in README.md" >&2; exit 2; }
    set -- "$@"; a=
    case $T in big) a="-M 30" ;; [1-9]x*) a="-n ${T%%x*} -g ${T#*x} --why timing-nxgpu" ;; esac
    for v in $(env | sed -n 's/^\(NWC_[A-Z0-9_]*\)=.*/\1/p'); do a="$a -e $v=$(printenv "$v")"; done
    for w in "$@"; do [ -f "$w" ] && ! git ls-files --error-unmatch "$w" > /dev/null 2>&1 && [ "$(wc -c < "$w")" -le 65536 ] && a="$a -f $w"; done
    for f in ${RUN_FETCH:-}; do a="$a -F $f"; done
    # (RUN_SECRETS=hf: the coordinator's HF token header onto the instance, /root/.hf_hdr - tunewarm's megaink and megaft data)
    [ -n "${RUN_SECRETS:-}" ] && a="$a -S $RUN_SECRETS"
    out=$(COORD_OWNER=${COORD_OWNER:-${USER:-agent}} "$C" submit -w vast -k perf -r nwc -s "$SHA" -v MCC="$REV" -t "${RUN_MAXTIME:-3600}" $a -- "$@") || exit 2
    id=$(echo "$out" | tail -1); echo "vast run: coordinator job $id" >&2
    "$C" wait -f "$id"; rc=$?
    if [ -n "${RUN_FETCH:-}" ]; then d=$("$C" fetch "$id" "/tmp/vast-run-$id"); for f in $RUN_FETCH; do [ -f "$d/out/$f" ] && mkdir -p "$(dirname "$f")" && cp "$d/out/$f" "$f"; done; fi
    exit $rc
fi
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
# (the caller's NWC_* settings go along, but for the paths the instance has its own of: NWC_MCC, NWC_CACHE)
fw=$(env | grep '^NWC_' | grep -v '^NWC_MCC=\|^NWC_CACHE=' | while IFS= read -r kv; do printf " %s='%s'" "${kv%%=*}" "$(printf %s "${kv#*=}" | sed "s/'/'\\\\''/g")"; done)
# (RUN_HFPUT=1: the HF kernel cache, scripts/hfcache.sh, fetched first, and the kernels CMD compiled and tuned pushed to it
# after, for the gates' pods; the token over ssh's stdin into /root/.hf_hdr, deleted right after each use)
TOK=${HF_TOKEN_FILE:-$HOME/huggingface} HFC=${HFCACHE:-verditelabs/nwc-warm}
hfhdr() { { printf 'Authorization: Bearer '; cat "$TOK"; echo; } | sh "$S" "umask 077; cat > /root/.hf_hdr"; }
if [ "${RUN_HFPUT:-0}" = 1 ] && [ -r "$TOK" ]; then
    sh "$S" "cat > /root/hfcache.sh" < "$(dirname "$0")/../hfcache.sh"
    hfhdr; sh "$S" "sh /root/hfcache.sh get $HFC mcc-$REV /root/cache; rm -f /root/.hf_hdr; touch /root/cache/.seeded" >&2
fi
sh "$S" "cd /root/w/$SHA && export NWC_TUNE=cached NWC_SEARCH=cached $fw NWC_MCC=\$(readlink -f /root/mcc) NWC_CACHE=/root/cache && $q"
rc=$?
# (RUN_FETCH: files of the tree CMD wrote, brought back here - results, tune picks; downloads only)
for f in ${RUN_FETCH:-}; do mkdir -p "$(dirname "$f")"; sh "$S" "cat /root/w/$SHA/$f" > "$f" && echo "vast run: fetched $f" >&2; done
if [ "${RUN_HFPUT:-0}" = 1 ] && [ -r "$TOK" ]; then
    hfhdr; sh "$S" "sh /root/hfcache.sh put $HFC mcc-$REV /root/cache; rm -f /root/.hf_hdr" >&2
fi
touch "$P/$N/used"
echo "vast run: exit $rc after $(($(date +%s) - t1)) s on $N" >&2
exit $rc
