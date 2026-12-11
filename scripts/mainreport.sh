#!/bin/sh
# scripts/mainreport.sh SHA MCC: main's perf report, after warmmain's gate (scripts/warmmain.sh runs it): `nwc explain` on a
# few nets (MAINREPORT_NETS), infer and train, 3 steps on gpu0 with the tuner's and the search's cached picks (no tuning),
# built in $NWC_EXPLAIN_DIR/src and kept in $NWC_EXPLAIN_DIR (default /data/nwc-explain)/<sha>/<net>-<mode>.{remarks,txt}, with `nwc explain --diff` against
# the previous main's (<net>-<mode>.diff) and <dir>/latest naming this one. The kernels come from the warm cache: mcc's
# static remarks only for kernels compiled here (docs/internals.md, Remarks).
#   ssh forlindesk2 'cd /data/fin-nwc && sh scripts/mainreport.sh $(git rev-parse HEAD) ~/.local/mcc-<rev>/mcc'
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
SHA=$1 MCC=$2
OUT=${NWC_EXPLAIN_DIR:-/data/nwc-explain} NETS=${MAINREPORT_NETS:-"wind96 ufsm_tiny lasagna villawind primus"}
s12=$(echo "$SHA" | cut -c1-12)
d=$OUT/$s12
mkdir -p "$d"
# its own checkout (OUT/src: the warm one is the gate's, and may not be at SHA), built incrementally
[ -d "$OUT/src/.git" ] || git clone -q "$here" "$OUT/src" || exit 1
cd "$OUT/src" && git fetch -q "$here" "$SHA" 2>/dev/null || git fetch -q origin || exit 1
git checkout -q -f "$SHA" || { echo "mainreport: no $SHA"; exit 1; }
taskset -c 0-7 make MCC="$MCC" -j8 all examples > "$d/build.log" 2>&1 || { echo "mainreport: build failed ($d/build.log)"; exit 1; }
# gpu0 the gates' way (scripts/intgate-host.sh): its lock taken only while no gate run owns it, then held for the report
LOCK=/tmp/intgate-gpu0.lock
exec 9> "$LOCK"
end=$(($(date +%s) + 7200))
while :; do
    if flock -n 9; then
        o=$(cat "$LOCK.owner" 2>/dev/null)
        { [ -z "$o" ] || ! grep -qs intgate "/proc/${o##*-}/cmdline"; } && break
        flock -u 9
    fi
    [ "$(date +%s)" -lt "$end" ] || { echo "mainreport: gpu0 busy for 2 h"; exit 1; }
    sleep 30
done
prev=$(cat "$OUT/latest" 2>/dev/null || :)
for n in $NETS; do
    for m in infer train; do
        CUDA_VISIBLE_DEVICES=0 NWC_CACHE=${NWC_CACHE:-/data/nwc-warm} NWC_TUNE=cached NWC_SEARCH=cached NWC_PERFLINT_TOP=${NWC_PERFLINT_TOP:-40} \
            timeout 1200 build/nwc explain -s 3 -o "$d/$n-$m.remarks" "$n" "$m" > "$d/$n-$m.txt" 2>&1 || echo "mainreport: $n $m failed ($d/$n-$m.txt)"
        [ -n "$prev" ] && [ "$prev" != "$s12" ] && [ -s "$OUT/$prev/$n-$m.remarks" ] && [ -s "$d/$n-$m.remarks" ] &&
            build/nwc explain --diff "$OUT/$prev/$n-$m.remarks" "$d/$n-$m.remarks" > "$d/$n-$m.diff" 2>&1
        printf '%s %s: ' "$n" "$m"; grep -m1 'step_ms' "$d/$n-$m.txt" | sed 's/.*step_ms/step_ms/' || echo
        [ -s "$d/$n-$m.diff" ] && grep -m1 '^regressions' "$d/$n-$m.diff" | sed 's/^/    /'
    done
done
echo "$s12" > "$OUT/latest"
echo "mainreport: $d (previous: ${prev:-none})"
