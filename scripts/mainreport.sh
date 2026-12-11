#!/bin/sh
# scripts/mainreport.sh SHA MCC: main's perf report (scripts/warmmain.sh starts it, in a session of its own, beside its gate): `nwc explain` on a
# few nets (MAINREPORT_NETS), infer and train, 3 steps: on a pod rented for it (spend.sh's general class; untuned, a
# cold compile, its code from GitHub; only while the gate queue rents pods, GATEQ/pods above 0, or MAINREPORT_POD=1) when one is to be had, else on gpu0 with the tuner's and the
# search's cached picks (no tuning), built in $NWC_EXPLAIN_DIR/src and kept in $NWC_EXPLAIN_DIR (default /data/nwc-explain)/<sha>/<net>-<mode>.{remarks,txt},
# with `nwc explain --diff` against the previous main's made the same way (<net>-<mode>.diff; <sha>/where: pod or gpu0) and
# <dir>/latest naming this one. On gpu0 the kernels come from the warm cache: mcc's static remarks only for kernels compiled
# here (docs/internals.md, Remarks).
#   ssh forlindesk2 'cd /data/fin-nwc && sh scripts/mainreport.sh $(git rev-parse HEAD) ~/.local/mcc-<rev>/mcc'
set -u
here=${MAINREPORT_REPO:-$(cd "$(dirname "$0")/.." && pwd)}   # (warmmain runs a copy of this script: its checkout moves on)
SHA=$1 MCC=$2
OUT=${NWC_EXPLAIN_DIR:-/data/nwc-explain} NETS=${MAINREPORT_NETS:-"wind96 ufsm_tiny lasagna villawind primus"}
s12=$(echo "$SHA" | cut -c1-12)
d=$OUT/$s12
mkdir -p "$OUT"
# one report at a time (a newer main's warmmain starts its own: they queue here). Once it is this one's turn it is skipped
# when a newer main already has a report or waits behind it (one report per main, the superseded skipped)
exec 8> "$OUT/.lock"
flock 8
newer() { [ "$1" != "$SHA" ] && git -C "$here" merge-base --is-ancestor "$SHA" "$1" 2>/dev/null; }
git -C "$here" fetch -q origin main 2>/dev/null || :
for r in $(ls "$OUT" 2>/dev/null); do
    [ -s "$OUT/$r/done" ] && newer "$(cat "$OUT/$r/done")" && { echo "mainreport: $s12 skipped, $r (newer) has a report"; exit 0; }
done
nw=0
for a in $(pgrep -f "[m]ainreport[-0-9a-f]*[.]sh [0-9a-f]" 2>/dev/null); do
    o=$(tr '\0' ' ' < /proc/$a/cmdline 2>/dev/null | awk '{ for (i = 1; i < NF; i++) if ($i ~ /mainreport[-0-9a-f]*[.]sh$/) print $(i + 1) }')
    [ -n "$o" ] && newer "$o" && nw=$((nw + 1))
done
[ "$nw" -ge 1 ] && { echo "mainreport: $s12 skipped, $nw newer main(s) wait for a report"; exit 0; }
mkdir -p "$d"
# its own checkout (OUT/src: the warm one is the gate's, and may not be at SHA), built incrementally (the diffs; gpu0's runs)
[ -d "$OUT/src/.git" ] || git clone -q "$here" "$OUT/src" || exit 1
cd "$OUT/src" && git fetch -q "$here" "$SHA" 2>/dev/null || git fetch -q origin || exit 1
git checkout -q -f "$SHA" || { echo "mainreport: no $SHA"; exit 1; }
taskset -c 0-7 make MCC="$MCC" -j8 all examples > "$d/build.log" 2>&1 || { echo "mainreport: build failed ($d/build.log)"; exit 1; }
prev=$(cat "$OUT/latest" 2>/dev/null || :)

report() {   # WHERE: each net's step time and its regressions against the previous report made the same way; this one marked done
    pk=$(cat "$OUT/$prev/where" 2>/dev/null || echo gpu0)
    for n in $NETS; do
        for m in infer train; do
            [ -n "$prev" ] && [ "$prev" != "$s12" ] && [ "$pk" = "$1" ] && [ -s "$OUT/$prev/$n-$m.remarks" ] && [ -s "$d/$n-$m.remarks" ] &&
                build/nwc explain --diff "$OUT/$prev/$n-$m.remarks" "$d/$n-$m.remarks" > "$d/$n-$m.diff" 2>&1
            printf '%s %s: ' "$n" "$m"; grep -m1 'step_ms' "$d/$n-$m.txt" 2>/dev/null | sed 's/.*step_ms/step_ms/' || echo
            [ -s "$d/$n-$m.diff" ] && grep -m1 '^regressions' "$d/$n-$m.diff" | sed 's/^/    /'
        done
    done
    echo "$1" > "$d/where"
    echo "$s12" > "$OUT/latest"
    echo "$SHA" > "$d/done"
    echo "mainreport: $d on $1 (previous: ${prev:-none})"
}

# ---- a pod (spend.sh's general class, named mr<pid>: not nwc-gate*, the gates' own), terminated however this ends ----
# (it ran in the gate class, its approval unnamed: as main moved it rented at the next batch gate's start, its pod and its
# 5-minute ledger line each counted against the gate cap, and the gate got no pod - 3033938a's batch, 07:45)
PODS=${PODS:-/data/nwc-pods} pn=mr$$ rented=
podsdown() { [ -n "$rented" ] && sh "$PODS/terminate.sh" "$pn" > /dev/null 2>&1; rented=; }
trap podsdown EXIT
trap 'podsdown; exit 1' INT TERM
# (MAINREPORT_POD: 1 rents, 0 does not; default: as the gates do, a pod only while GATEQ/pods is above 0 - it is 0 since
# 2026-12-11, the user's "no pod rentals for now", and the report then runs on gpu0 between gates)
np=$(cat "${GATEQ:-/data/nwc-gateq}/pods" 2>/dev/null | tr -cd 0-9)
if [ "${MAINREPORT_POD:-$([ "${np:-0}" -gt 0 ] && echo 1 || echo 0)}" != 0 ] && [ -f "$PODS/deploy.sh" ]; then
    for tr in "NVIDIA RTX PRO 4000 Blackwell|0.60" "NVIDIA RTX PRO 4500 Blackwell|0.75"; do
        sh "$PODS/spend.sh" "${tr##*|}" general "$pn" >> "$d/pod.log" 2>&1 || continue
        sh "$PODS/deploy.sh" "$pn" "${tr%|*}" 2>&1 | grep -v -i "key" >> "$d/pod.log"
        [ -f "$PODS/$pn/create.json" ] && grep -q '"id"' "$PODS/$pn/create.json" && { rented=1; break; }
        echo "mainreport: no ${tr%|*} to rent" >> "$d/pod.log"
    done
fi
if [ -n "$rented" ]; then
    ok=
    for i in $(seq 1 60); do
        sh "$PODS/status.sh" > /dev/null 2>&1
        [ -f "$PODS/$pn/ssh" ] && sh "$PODS/$pn/ssh" "echo up" 2>/dev/null | grep -q up && { ok=1; break; }
        sleep 10
    done
    if [ -n "$ok" ]; then
        # (the pod's job, a script fed to its shell: nwc at SHA from GitHub, built, each net explained untuned; back as a tar)
        job=$d/pod-job.sh
        {
            echo 'M=$(readlink -f "$(command -v mcc)")'
            echo "export NWC_MCC=\$M NWC_CACHE=/root/mrcache NWC_TUNE=0 NWC_SEARCH=0 NWC_PERFLINT_TOP=${NWC_PERFLINT_TOP:-40}"
            echo '[ -d /root/nwc/.git ] || git clone -q https://github.com/SuperOptimizer/nwc /root/nwc || exit 1'
            echo "cd /root/nwc && git fetch -q origin $SHA && git checkout -q -f FETCH_HEAD || exit 1"
            echo 'make MCC=$M -j32 all examples > /root/mr-build.log 2>&1 || { tail -20 /root/mr-build.log; exit 1; }'
            echo 'mkdir -p /root/mr'
            echo "for n in $NETS; do for m in infer train; do"
            echo '    timeout 1200 build/nwc explain -s 3 -o /root/mr/$n-$m.remarks $n $m > /root/mr/$n-$m.txt 2>&1 || echo "$n $m failed"'
            echo 'done; done'
        } > "$job"
        sh "$PODS/$pn/ssh" "sh -s" < "$job" > "$d/pod.log" 2>&1
        sh "$PODS/$pn/ssh" "tar -C /root/mr -cf - ." 2>/dev/null | tar -C "$d" -xf - 2>/dev/null
        podsdown
        ls "$d"/*.remarks > /dev/null 2>&1 && { report pod; exit 0; }
        echo "mainreport: the pod made no report ($d/pod.log): gpu0 instead"
    fi
    podsdown
fi

# ---- gpu0 the gates' way (scripts/intgate-host.sh): its lock taken only while no gate run owns it, then held for the report ----
LOCK=/tmp/intgate-gpu0.lock   # (the gate queue's GPU: its lock is its own, scripts/gateq.sh)
grep -qsw gpu0 "${GATEQ:-/data/nwc-gateq}/gpus" && LOCK=/tmp/intgate-q-gpu0.lock
exec 9> "$LOCK"
# (and the agents' lock, /tmp/intgate-gpu0.lock, which their scripts/gpurun.sh jobs take on gpu0 between gates; both at
# once or neither: holding one while waiting for the other would stall the gate queue's holder)
exec 7> /tmp/intgate-gpu0.lock
end=$(($(date +%s) + 7200))
while :; do
    if [ "$LOCK" = /tmp/intgate-gpu0.lock ] || flock -n 7; then
        if flock -n 9; then
            o=$(cat "$LOCK.owner" 2>/dev/null)
            { [ -z "$o" ] || ! grep -qs intgate "/proc/${o##*-}/cmdline"; } && break
            flock -u 9
        fi
        flock -u 7
    fi
    [ "$(date +%s)" -lt "$end" ] || { echo "mainreport: gpu0 busy for 2 h"; exit 1; }
    sleep 30
done
for n in $NETS; do
    for m in infer train; do
        CUDA_VISIBLE_DEVICES=0 NWC_CACHE=${NWC_CACHE:-/data/nwc-warm} NWC_TUNE=cached NWC_SEARCH=cached NWC_PERFLINT_TOP=${NWC_PERFLINT_TOP:-40} \
            timeout 1200 build/nwc explain -s 3 -o "$d/$n-$m.remarks" "$n" "$m" > "$d/$n-$m.txt" 2>&1 || echo "mainreport: $n $m failed ($d/$n-$m.txt)"
    done
done
report gpu0
