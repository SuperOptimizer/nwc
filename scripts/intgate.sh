#!/bin/sh
# scripts/intgate.sh: the integration gate. One pinned nwc commit, every check, spread over the hosts given, longest job first,
# with a timing line per step and a summary table. Run it on the machine that reaches the hosts (forlindesk2: its GPUs, the
# pods' ssh files in /data/nwc-pods); docs/integration.md is the round around it.
#
#   scripts/intgate.sh -s SHA [options] HOST...
#
# HOST:  gpuN          GPU N of this machine (CUDA_VISIBLE_DEVICES=N); the local hosts share one checkout, build and cache
#        cpu           this machine's CPU: the CPU-only jobs (cpu, microc); without one they go to any host
#        pod:NAME      a RunPod pod, through /data/nwc-pods/NAME/ssh (PODS), work directory /root/intgate
#        pod:auto[=GPU_TYPE]  a pod rented for this gate and terminated at its end (twice: two pods); over the spend cap
#                      or none to rent: gpu0 / gpu1 instead (below, "pod:auto")
#        ssh:HOST[:DIR][@N] any machine ssh reaches, work directory DIR (default /tmp/intgate), its GPU N (CUDA_VISIBLE_DEVICES)
# Options:
#   -s SHA   the nwc commit: a sha or HEAD (REPO's), or a ref fetched from origin (int/ultra). ssh hosts get it archived
#            from REPO (an unpushed commit is fine); pods fetch it from GitHub (NWC_REPO, default
#            github.com/SuperOptimizer/nwc), so there it must be pushed, and the gate fails on that pod if it is not
#   -m MCC   the mcc binary (default $NWC_MCC, else ~/.local/mcc/mcc). ssh hosts get a copy of its install directory. A pod
#            uses its image's mcc (/usr/mcc) when /usr/VERSION is MCC's VERSION; otherwise it clones microc (MICROC_REPO,
#            default github.com/SuperOptimizer/microc) at that revision and builds it (scripts/podmcc.sh, ~15 s; the image's
#            linux-x64/ext is reused). Nothing is uploaded to a pod: when GitHub is down, a pod's prep fails
#   -w WORK  this run's directory (default /data/intgate-<sha>-<time>): time.log, results, summary.txt, jobs/<job>.out
#   -W WARM  the canonical warm cache (default $INTGATE_WARM, else /data/nwc-warm): seeds every host's NWC_CACHE (local:
#            hard links, instant; remote: shipped once per warm cache, kept in <dir>/cache); a passing run replaces it with
#            its own cache (-N: not). Its times file (WARM.times) is the next run's costs.
#   -c FILE  the cost table (default scripts/intgate-costs.txt): "JOB SECONDS [GPU_GB]"
#   -p LOG   a previous run's time.log: its measured times override the table (default WARM.times when there)
#   -t NETS  the nets whose smoke tunes from scratch (NWC_TUNE=fresh; default $INTGATE_TUNED, else none: tuning was 78% of a
#            cold net's wall for 2.7% of its step; "all": every net); the others run on cached picks, untuned
#   -j SEL   the jobs, comma separated kinds or names (default all): mode, ref, det, nan, cpu, smoke, microc, smoke:ufsm_tiny ...
#   -x SEL   jobs left out, named the same way (the summary says so; a job needing more GPU memory than every GPU of the run
#            has is skipped by itself, dinovol_vit on 16 GB cards)
#   -M DIR   a built microc checkout: its make test as a job (on the cpu host); -M rev:SHA: microc at SHA, cloned from GitHub
#            and built here once (/data/nwc-microc/SHA). Skipped ("skipped, passed on DATE") when this exact compiler already
#            passed the whole suite on this host: scripts/microctest.sh, records in $GATEQ/microc-pass
#   -F       microc's suite in full, whatever is recorded
#   -r REPO  the nwc repository the commit comes from (default this checkout)
#   -P       no pre-flight (lint and the quick CPU suite on the local build, before any job: scripts/precheck.sh's checks)
#   -V       nvrm on every host (GATE_NVRM=1: MCUDA_DRIVER=nvrm, over the temporary libcuda default) - a gate of its own;
#   -n       print the plan (jobs, costs, the longest-first assignment) and stop;  -N  do not update WARM;  -U  update it even
#            when the gate failed (its kernels are as good; a tuned net that failed may leave a bad pick: rerun it -t)
# Jobs (scripts/intgate-host.sh): mode:def mode:fp8 mode:mx4 mode:go (the GPU suite, NWC_TEST_REQUIRE_GPU=1: any skip but an
# NWC_T_HW test's fails), ref (def under NWC_SASS=ptxas), det (determinism), nan:vesuvius_ps128 nan:fiber (nancheck.sh),
# cpu (the CPU suite), smoke:NET for every examples/nets/NET.c (train 1 + infer 1), microc (with -M), acc:winding and
# acc:winding-untuned. A job in scripts/intgate-known.txt that fails is KNOWN: listed, not a gate failure
# (winding infer against its PyTorch reference: a local GPU only).
# Scheduling: one queue, longest first (costs: -p's measurements, else the table); a host takes the next job it can run (its
# GPU's memory at least the job's GB) when it is free: LPT list scheduling, which also absorbs wrong costs.
# Locks: a GPU runs one job at a time and belongs to one run (scripts/intgate-host.sh: flock on the host's lock file, owner
# file), so a relaunched or second gate cannot double up on it: its prep waits until the other run gives the host up
# (LOCKWAIT seconds, default 3600; the other hosts run the jobs meanwhile), then takes it.
# Output: WORK/time.log "step|host|start|end|exit|note" (epoch s), WORK/summary.txt; exit 0 when every job passed.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
# (a cwd that is gone - the queue's runner started from a worktree since removed - made git fail: "getcwd() failed",
# "Unable to read current working directory", and a microc clone died before any test, 6da3df8c 2026-12-13: run from here)
[ -d "$(pwd 2>/dev/null)" ] || cd "$here" || cd /
usage() { sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
# (a gate on this machine's own hosts goes through the gate queue, scripts/gateq.sh: one gate at a time, queued commits
# merged into one run; GATEQ=0 or INTGATE_DIRECT=1: not)
if [ "${INTGATE_DIRECT:-0}" != 1 ] && [ "${GATEQ:-}" != 0 ] && [ -w "$(dirname "${GATEQ:-/data/nwc-gateq}")" ]; then
    case " $* " in *" pod:"*|*" ssh:"*|*" -n "*|*" -h "*) ;; *) exec sh "$here/scripts/gateq.sh" submit "$@" ;; esac
fi
SHA= MCC=${NWC_MCC:-$HOME/.local/mcc/mcc} WORK= WARM=${INTGATE_WARM:-/data/nwc-warm} COSTS=$here/scripts/intgate-costs.txt PREV=
TUNED=${INTGATE_TUNED:-} SEL=all EXCL= MICROC= REPO=$here DRY=0 UPDATE=1 NVRM=0 MFULL=0 PODS=${PODS:-$(cat "${GATEQ:-/data/nwc-gateq}/podsdir" 2>/dev/null)} PRE=1
# (pods are vast's, /data/nwc-vast: RunPod's only with the user's say-so, RUNPOD_OK=1 - a gate queue runner started before
# podsdir existed rented RunPod pods at $0.60/h each, 2026-12-11)
case ${PODS:-} in ""|/data/nwc-pods*) [ "${RUNPOD_OK:-0}" = 1 ] && [ -n "$PODS" ] || PODS=/data/nwc-vast ;; esac
OPTS=
while getopts s:m:w:W:c:p:t:j:x:M:r:nNUPVFh o; do
    case $o in s|m|w|W|c|p|t|j|x|M|r) OPTS="$OPTS -$o $OPTARG" ;; *) OPTS="$OPTS -$o" ;; esac
    case $o in
    s) SHA=$OPTARG ;; m) MCC=$OPTARG ;; w) WORK=$OPTARG ;; W) WARM=$OPTARG ;; c) COSTS=$OPTARG ;; p) PREV=$OPTARG ;;
    t) TUNED=$OPTARG ;; j) SEL=$OPTARG ;; x) EXCL=$OPTARG ;; M) MICROC=$OPTARG ;; r) REPO=$OPTARG ;; n) DRY=1 ;; N) UPDATE=0 ;; U) UPDATE=2 ;; P) PRE=0 ;; V) NVRM=1 ;; F) MFULL=1 ;; *) usage ;;
    esac
done
shift $((OPTIND - 1))
[ -n "$SHA" ] && [ $# -gt 0 ] || usage
HOSTS=$*
TS=$(date +%s)   # (the gate's start: renting and booting pods comes before T0 - the wall split in the summary)
[ -z "$PREV" ] && [ -f "$WARM.times" ] && PREV=$WARM.times

# ---- pod:auto[=GPU_TYPE]: a pod rented for this gate alone (PODS: deploy.sh, status.sh, spend.sh, terminate.sh) ----
# Each one is a fresh pod of the pod image (ufsm-hostfs:mcc-<rev>), named nwc-gate<pid>-<n>: its code comes from GitHub
# (rprep), and it is terminated when the gate ends, however it ends (EXIT, INT, TERM; status.sh flags a gate pod up for
# more than an hour as leaked). Before renting, `spend.sh RATE gate` checks the gate pods' own budget ($1.50/h: two
# PRO 4000s, or a 4000 and a 4500; the general $2.50/h is apart, neither borrows); over it, or no pod to be had, the
# gate queues for this machine's GPUs instead (gpu0, gpu1: the one not named yet, whose lock it waits for), else it
# goes without. The usual gate: `pod:auto pod:auto cpu` (two pods, the CPU jobs here). GPU_TYPE: a RunPod GPU type id (default: the cheapest that passes the suite with
# 16 GB or more, the RTX PRO 4000, then the 4500).
AUTOTYPES="NVIDIA RTX PRO 4000 Blackwell|0.60
NVIDIA RTX PRO 4500 Blackwell|0.75" AUTOPODS= PODRATES= PODBOOT= PENDING= RT=
# (a pod backend's own types, PODS/autotypes, "TYPE|MAX $/h" a line, tried in order: the vast one's is any sm_120 16 GB card but a 5090, interruptible then on-demand,
# then a 5090 the same way, each at most $0.40/h (2026-12-15: a 5060 Ti only at $0.27 found none for 3 h and four batches
# had no host)
[ -s "$PODS/autotypes" ] && AUTOTYPES=$(cat "$PODS/autotypes")
rentkill() {   # NAME: its rent subshell stopped, deploy.sh's vast.py with it (the subshell's own child; PID recorded at launch)
    rp=$(cat "$RT/$1.pid" 2>/dev/null); [ -n "$rp" ] || return 0
    pkill -TERM -P "$rp" 2>/dev/null; kill -TERM "$rp" 2>/dev/null; return 0
}
podsdown() {
    # (not the pods this run gave to the warm pool: another gate may have claimed them)
    for n in $AUTOPODS; do [ -e "$RT/released-$n" ] && continue; sh "$PODS/terminate.sh" "$n" > /dev/null 2>&1 && echo "intgate: pod $n terminated"; done
    AUTOPODS=
}
# ---- the warm pool (PODS/warm/NAME): a gate pod whose every job passed is kept GATE_WARM_S (1200) s for the next gate instead of
# terminated - gates ran back to back all night, each renting three fresh pods that compiled every kernel cold, fetched the
# refs and built mcc, 5% GPU-busy (2026-12-14). Kept between gates: /root/cache (kernels keyed by text and mcc) and /root/refs;
# each gate has its own work directory (rdir), nothing of an earlier one is read. Never pooled: a pod lost, with a failed job
# or a failed prep, a big pod; retired (terminated) after GATE_WARM_N (6) gates or under 20 GB free. Normal and nvrm (-V)
# gates share it: only a job's driver choice differs ----
WARMS=${GATE_WARM_S:-1200} WARMN=${GATE_WARM_N:-6}
warmclaim() {   # -> a pooled pod's name, checked clean and claimed (atomic mv); none: nothing printed
    [ "$WARMS" -gt 0 ] && [ -d "$PODS/warm" ] || return 0
    for f in "$PODS"/warm/*; do
        [ -f "$f" ] || continue; w=${f##*/}
        mv "$f" "$RT/claim-$w" 2>/dev/null || continue   # (another gate's, or the reaper's, first)
        # (clean: no process of an earlier job left, the GPU's memory near 0; its preflight is the gate's prep, as for any pod)
        c=$(sh "$PODS/$w/ssh" 'n=$(ps -eo comm= | grep -vcE "^(ps|sh|bash|dash|sshd|dropbear|grep|init|tini|start-container|wc)$"); m=$( { mcuda-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null; } | sort -n | tail -1); echo "procs=$n mem=${m:-x}"; [ "$n" -le 2 ] && [ -n "$m" ] && [ "$m" -lt 1000 ] && echo CLEAN' 2>/dev/null)
        case $c in *CLEAN) echo "$$" > "$PODS/$w/owner"; echo "$w"; return 0 ;; esac   # (this gate's now: no sweep takes it)
        echo "intgate: warm pod $w not clean (${c:-no ssh}): terminated" >&2
        sh "$PODS/terminate.sh" "$w" > /dev/null 2>&1
    done
}
warmrelease() {   # NAME: into the warm pool, with a reaper that terminates it unclaimed after WARMS s; or retired
    [ "$WARMS" -gt 0 ] || return 1
    g=$(( $(cat "$PODS/$1/gates" 2>/dev/null || echo 0) + 1 )); echo "$g" > "$PODS/$1/gates"
    fr=$(rsh "pod:$1" "df -Pk /root | awk 'NR == 2 { print int(\$4 / 1048576) }'" 2>/dev/null)
    if [ "$g" -ge "$WARMN" ] || [ "${fr:-0}" -lt 20 ]; then echo "intgate: pod $1 retired ($g gates, ${fr:-?} GB free)"; return 1; fi
    # (the reaper takes only its own release - a token in the file: an earlier release's reaper does not end a later one early)
    tk=$(date +%s)-$$-$g
    mkdir -p "$PODS/warm" && echo "$tk" > "$PODS/warm/$1" && : > "$RT/released-$1" || return 1
    # (fds 3-9 closed: the reaper outlives the gate, and an inherited runner.lock (gateq's fd 9) stalls the queue till it ends)
    setsid sh -c "sleep $WARMS; [ \"\$(cat '$PODS/warm/$1' 2>/dev/null)\" = '$tk' ] && mv '$PODS/warm/$1' '$PODS/warm/.reaped-$1' 2>/dev/null && sh '$PODS/terminate.sh' '$1' > /dev/null 2>&1" > /dev/null 2>&1 < /dev/null 3>&- 4>&- 5>&- 6>&- 7>&- 8>&- 9>&- &
    echo "intgate: pod $1 to the warm pool for the next gate ($WARMS s; $g gates, $fr GB free)"
}
collect1() {   # HOST: a remote host's new kernels - a pod's to HF, from the pod - into $WORK/cache, once (at the gate's end, or
    # when a pod is released early: its slots done). $WORK/cache becomes the warm cache only for a passing run
    h=$1 ck=$WORK/collected-$(echo "$1" | tr -c 'a-zA-Z0-9\n' _)
    [ -f "$ck" ] && return; : > "$ck"; mkdir -p "$WORK/cache"
    [ "$(kind "$h")" = local ] && return
    [ -f "$WORK/lost-$(echo "$h" | tr -c 'a-zA-Z0-9\n' _)" ] && return   # (a host lost mid-run: its kernels with it)
    # (a pod gone since its last job - outbid, offline, swept - is skipped with one probe, not three ssh refusals and a
    # broken archive; its kernels go with it, as a lost host's do, and the landing goes on)
    if [ "$(kind "$h")" = pod ] && ! rsh "$h" true < /dev/null > /dev/null 2>&1; then
        echo "intgate: $h: gone since its last job (no ssh): its new kernels are not collected"; return
    fi
    d=$(rdir "$h")
    # (no kernel bundle to HF from the pod any more: the user, 2026-12-13 - build artifacts go out of date; HF is for durable
    # data. Pods compile on the instance; the earlier bundles are still pulled in prep until that is fast)
    # (the pod image's tar has no -T: the list through xargs, which may run tar more than once - concatenated archives,
    # read here with -i; ./.seeded always in it, so an archive comes even with nothing new, and dropped below. With -T
    # every pod's new kernels were lost: "tar: unknown option -T")
    rsh "$h" "cd $d/cache && { echo ./.seeded; find . -type f -newer .seeded ! -name '*.lock' ! -name '*.tmp' ! -name '*.log' ! -path './mcudahw*/driver/*'; } | xargs tar -cf - | gzip -1" |
        gzip -dc | tar -i -m -C "$WORK/cache" -xf -
}
podusage1() {   # NAME: a pod this gate rented - its rate, time up, traffic - a line of $WORK/podusage, once (released early, or at the end)
    n=$1; [ -f "$WORK/usage-$n" ] && return; : > "$WORK/usage-$n"
    echo "$PODRATES" | tr ' ' '\n' > "$WORK/podrates.$n"
    cj=$PODS/$n/create.json
    rate=$(sed -n 's/.*"rate": *\([0-9.]*\).*/\1/p' "$cj" 2>/dev/null) t=$(sed -n 's/.*"t": *\([0-9]*\).*/\1/p' "$cj" 2>/dev/null)
    [ -n "$rate" ] || rate=$(awk -F'|' -v n="$n" '$1 == n { print $2 }' "$WORK/podrates.$n" 2>/dev/null)
    [ -n "$t" ] || t=$(awk -F'|' -v n="$n" '$1 == n { print $3 }' "$WORK/podrates.$n" 2>/dev/null)
    [ -s "$RT/$n.claimed" ] && t=$(cat "$RT/$n.claimed")   # (a warm pod: this gate's share from its claim)
    b=$(rsh "pod:$n" "awk 'NR > 2 && \$1 != \"lo:\" { sub(/.*:/, \"\"); split(\$0, f, \" \"); r += f[1]; x += f[9] } END { print r, x }' /proc/net/dev" 2>/dev/null)
    now=$(date +%s)
    echo "$n ${rate:-0} $((now - ${t:-$now})) ${b:-0 0}" | awk '{ printf "%s %.3f %d %.2f %.2f %.4f\n", $1, $2, $3, $4 / 1e9, $5 / 1e9, $2 * $3 / 3600 }' >> "$WORK/podusage"
}
podgiveup() {   # HOST: a pod this gate rented and gave up on (prep failed, or no job left before its prep ended) is
    # terminated now, not at the gate's end: one sat "exited" for the rest of a batch, billing its disk, 2026-12-11.
    # (a worker is a subshell: AUTOPODS keeps the name, and the end's terminate.sh of a pod gone is harmless)
    case $1 in pod:*) case " $AUTOPODS " in *" ${1#pod:} "*)
        # (ban: its prep failed - ssh refused, no answer - and its machine is left out a week (PODS/blacklist, the renter's
        # and the coordinator's): host 81.39.139.61 refused two gates' pods the same way, 2026-12-13)
        if [ "${2:-}" = ban ]; then
            m=$(sed -n 's/.*"machine": *\([0-9][0-9]*\).*/\1/p' "$PODS/${1#pod:}/create.json" 2>/dev/null)
            [ -n "$m" ] && [ -w "$PODS" ] && echo "$(date +%s) $m 168" >> "$PODS/blacklist" && echo "intgate: machine $m of ${1#pod:} left out a week (prep failed)"
        fi
        podusage1 "${1#pod:}"   # (its time billed to now, not to the gate's end: a pod given up at prep showed 1899 s, 2026-12-13)
        sh "$PODS/terminate.sh" "${1#pod:}" > /dev/null 2>&1 && echo "intgate: pod ${1#pod:} terminated (given up)" ;; esac ;; esac
}
podup() {   # NAME: wait (up to 10 min) until its ssh answers
    for i in $(seq 1 60); do
        sh "$PODS/status.sh" > /dev/null 2>&1
        [ -f "$PODS/$1/ssh" ] && sh "$PODS/$1/ssh" "echo up" 2>/dev/null | grep -q up && return 0
        sleep 10
    done
    return 1
}
rent() {   # NAME TYPE RATE: rent one pod when the spend allows
    sp=$(sh "$PODS/spend.sh" "$3" gate "$1" 2>&1) || { echo "intgate: renting $2 (\$$3/h): no: $(echo "$sp" | tail -1)"; return 1; }
    # (listed before it is deployed: a gate stopped while deploy.sh waits for ssh - the queue's TERM reaches both - left its
    # two pods up, unused, $1.14/h, and holding the gate budget, 2026-12-11; terminate.sh of a pod not there is harmless)
    AUTOPODS="$AUTOPODS $1" ra=$(date +%s)
    # (deploy.sh waits for ssh, and terminates a pod that exits or has none in 2 min)
    # (VAST_RAM_GB 64: acc:winding-untuned plans at NWC_VRAM 7936M with ~47 GB of pinned host memory (cudaMallocHost);
    # a 30 GB pod - machine 148455 - aborted it, exit 134, in c1b271e0's and 039f9e24's gates, 2026-12-11)
    # (VAST_OWNER $$, the gate: deploy's caller is rent's background subshell, which ends once the pod is up - the sweep
    # (cron, every 10 min) then found the pod ownerless and destroyed it under the gate's jobs, d1eb1987's 3 pods at 15 min, 2026-12-16)
    VAST_OWNER=$$ VAST_RAM_GB=${VAST_RAM_GB:-64} VAST_MAXDPH=$3 VAST_JOB=${VAST_JOB:-gate} DEPLOYWAIT=${DEPLOYWAIT:-180} sh "$PODS/deploy.sh" "$1" "$2" > "$PODS/$1.deploy" 2>&1 || {
        # (off the list once gone: a failed name left in it waited 10 min in podup, and voided the pods-alone check)
        sh "$PODS/terminate.sh" "$1" > /dev/null 2>&1; AUTOPODS=$(echo $AUTOPODS | tr ' ' '\n' | grep -vx "$1" | tr '\n' ' ')
        # (its reason shown: "no auto to rent" alone hid a \$3/TB bandwidth filter that left out every 5060 Ti, 2026-12-14)
        echo "intgate: no $2 to rent, or it did not come up: $(grep -iv key "$PODS/$1.deploy" 2>/dev/null | grep -v '^$' | tail -1)"
        rm -f "$PODS/$1.deploy"; return 1; }
    rm -f "$PODS/$1.deploy"
    PODRATES="$PODRATES $1|$3|$(date +%s)"   # (RunPod's create.json has no rate: the asked one, from now; WORK is not set yet)
    # (rent asked at ra, instance created at create.json's t, ssh up now: the summary's rent wait and boot)
    ct=$(sed -n 's/.*"t": *\([0-9]*\).*/\1/p' "$PODS/$1/create.json" 2>/dev/null)
    PODBOOT="$PODBOOT $1|$ra|${ct:-$ra}|$(date +%s)"
    echo "intgate: rented $2 as $1 (\$$3/h)"
}
case " $HOSTS " in *" pod:auto"*)
    # (TERM / INT too: sh runs no EXIT trap when a signal kills it, and the queue's stop path - every waiter gone, kill -TERM
    # of the gate's group - comes while it rents, before the run's own INT TERM trap below: 63d2d4f9's two pods, stopped at
    # 11:19 on 2026-12-11, stayed up until a sweep)
    trap podsdown EXIT
    trap 'trap - INT TERM; podsdown; exit 143' INT TERM
    hs= k=0
    # (the pods rented at once, each in its own subshell - its rate and boot back through RT/NAME.ok: one after another,
    # a bad offer's 7 min held the pods already up idle, 6da3df8c 2026-12-14. Every name listed first, for podsdown)
    RT=$(mktemp -d)
    for h in $HOSTS; do
        case $h in pod:auto|pod:auto=*) ;; *) continue ;; esac
        k=$((k + 1)) n=gate$$-$k t=${h#pod:auto}
        [ $DRY = 1 ] && continue
        # (a pooled pod first, for an ordinary pod:auto: up already - its rent wait and boot 0)
        if [ -z "$t" ] && w=$(warmclaim) && [ -n "$w" ]; then
            n=$w now=$(date +%s); echo "$n" > "$RT/k.$k"; echo "$now" > "$RT/$n.claimed"; : > "$RT/$n.poolable"
            rate=$(sed -n 's/.*"rate": *\([0-9.]*\).*/\1/p' "$PODS/$n/create.json" 2>/dev/null)
            AUTOPODS="$AUTOPODS $n"; echo "$n|${rate:-0}|$now|$n|$now|$now|$now" > "$RT/$n.ok"
            echo "intgate: warm pod $n claimed (\$${rate:-?}/h)"; continue
        fi
        echo "$n" > "$RT/k.$k"; [ -z "$t" ] && : > "$RT/$n.poolable"
        AUTOPODS="$AUTOPODS $n"
        # (15 s apart: a pod's instance listed before the next one picks, so two do not take one machine's - or one offer)
        ( sleep $(( (k - 1) * 15 ))
          if [ -n "$t" ]; then rent "$n" "${t#=}" 0.90 && ok=1
          else
              IFS='
'
              for tr in $AUTOTYPES; do unset IFS; rent "$n" "${tr%|*}" "${tr##*|}" && { ok=1; break; }; done
              unset IFS
          fi
          if [ "${ok:-0}" = 1 ]; then echo "${PODRATES##* }|${PODBOOT##* }" > "$RT/$n.ok.t" && mv "$RT/$n.ok.t" "$RT/$n.ok"; else : > "$RT/$n.fail"; fi ) &
        echo $! > "$RT/$n.pid"
    done
    # (the gate starts once the first pod is up - or every rent has failed - not the slowest: each pod still renting is a
    # host already, its worker waiting for it (pending). One pod's boot of 225 s held the two up idle, ddacc500 2026-12-14)
    if [ $DRY = 0 ] && [ -n "$AUTOPODS" ]; then
        while :; do
            set -- "$RT"/*.ok; [ -e "$1" ] && break
            nd=0; for n in $AUTOPODS; do [ -e "$RT/$n.fail" ] || nd=1; done; [ $nd = 0 ] && break
            sleep 3
        done
    fi
    k=0
    for h in $HOSTS; do
        case $h in pod:auto|pod:auto=*) ;; *) hs="$hs $h"; continue ;; esac
        k=$((k + 1)) n=gate$$-$k ok=0
        if [ $DRY = 1 ]; then hs="$hs pod:$n"; continue; fi
        n=$(cat "$RT/k.$k" 2>/dev/null || echo "$n")
        if [ -s "$RT/$n.ok" ]; then
            ok=1; IFS='|' read -r r1 r2 r3 b1 b2 b3 b4 < "$RT/$n.ok"; unset IFS
            PODRATES="$PODRATES $r1|$r2|$r3" PODBOOT="$PODBOOT $b1|$b2|$b3|$b4"
        elif [ ! -e "$RT/$n.fail" ]; then ok=1; PENDING="$PENDING $n"; echo "intgate: pod $n still renting: its jobs start when it is up"
        else AUTOPODS=$(echo $AUTOPODS | tr ' ' '\n' | grep -vx "$n" | tr '\n' ' '); fi
        if [ $ok = 1 ]; then
            hs="$hs pod:$n"
        elif [ -n "${GATEQ_OWNER:-}" ] || [ -s "$PODS/autotypes" ]; then   # (vast: this machine's GPUs are mega's and recon's)
            echo "intgate: $h: no pod: the queue's gate runs without it"   # (the queue's GPUs only: GATEQ/gpus)
        else
            for g in gpu0 gpu1; do
                case " $HOSTS $hs " in *" $g "*) ;; *) hs="$hs $g"; echo "intgate: $h queues for $g instead"; ok=1; break ;; esac
            done
            [ $ok = 1 ] || echo "intgate: $h: no pod, and gpu0 and gpu1 are in the gate already: one host fewer"
        fi
    done
    # (a gate of pods alone that got none: it keeps trying, every 2 min up to POD_WAIT s (1800), and then borrows gpu0
    # once, under the agents' lock /tmp/intgate-gpu0.lock - the user's fallback, 2026-12-11)
    if [ $DRY = 0 ] && [ -z "$(echo "$hs" | tr ' ' '\n' | grep -E '^(gpu[0-9]+|cpu|pod:.*|ssh:.*)$')" ]; then
        w0=$(date +%s) k=$((k + 1)) n=gate$$-$k ok=0
        while [ $ok = 0 ] && [ $(($(date +%s) - w0)) -lt "${POD_WAIT:-1800}" ]; do
            echo "intgate: no pod yet: trying again in 2 min"; sleep 120
            IFS='
'
            for tr in $AUTOTYPES; do unset IFS; rent "$n" "${tr%|*}" "${tr##*|}" && { ok=1; break; }; done
            unset IFS
        done
        if [ $ok = 1 ]; then hs="$hs pod:$n"
        else echo "intgate: no pod in $((${POD_WAIT:-1800} / 60)) min: gpu0 borrowed for this gate"; hs="$hs gpu0"; fi
    fi
    HOSTS=${hs# }
    # (no pod after all, only this machine's hosts: the gate queue's, like any local gate - its pods returned first)
    if [ "${INTGATE_DIRECT:-0}" != 1 ] && [ "${GATEQ:-}" != 0 ] && [ $DRY = 0 ] && [ -z "$AUTOPODS" ] && [ -w "$(dirname "${GATEQ:-/data/nwc-gateq}")" ]; then
        case " $HOSTS " in *" pod:"*|*" ssh:"*) ;; *) trap - EXIT; echo "intgate: no pod: queued instead"; exec sh "$here/scripts/gateq.sh" submit $OPTS $HOSTS ;; esac
    fi
    for n in $AUTOPODS; do case " $PENDING " in *" $n "*) continue ;; esac; podup "$n" || echo "intgate: pod $n did not come up (its prep will fail; it is terminated at the end)"; done ;;
esac

# ---- the reference data on HF (REFS_HF, private: verditelabs/nwc-refs), for acc:winding on pods ----
REFS_HF=${REFS_HF:-verditelabs/nwc-refs} REFSOK=0 HFTOK=${HF_TOKEN_FILE:-$HOME/huggingface} HFCACHE=${HFCACHE-verditelabs/nwc-warm}
case " $HOSTS " in *" pod:"*)
    # (a 429 - HF's API quota for the token - waits its retryAfter, up to 3 tries: read as "no refs" it silently left
    # acc:winding out of the gate; still refused, the gate says so)
    for i in 1 2 3; do
        [ -r "$HFTOK" ] || break
        r=$({ printf 'Authorization: Bearer '; cat "$HFTOK"; } | curl -s -m 30 -H @- -w '\n%{http_code}' "https://huggingface.co/api/models/$REFS_HF/tree/main/refcpu" 2>/dev/null)
        case $(printf '%s' "$r" | tail -1) in
        200) if printf '%s' "$r" | grep -q '"refcpu/train_loss.f32.zst"'; then REFSOK=1
             else echo "intgate: $REFS_HF lists no refcpu/train_loss.f32.zst (refs incomplete): acc:winding cannot run on pods"; fi; break ;;
        429) w=$(printf '%s' "$r" | grep -o '"retryAfter": *[0-9]*' | grep -o '[0-9]*$'); w=${w:-60}; [ "$w" -gt 300 ] && w=300
             echo "intgate: HF rate limit on the refs listing, waiting ${w} s"; [ $i = 3 ] || sleep $((w + 2)) ;;
        *) echo "intgate: the refs listing failed (HTTP $(printf '%s' "$r" | tail -1)): acc:winding off pods"; break ;;
        esac
    done ;;
esac

# ---- the commit, the compiler ----
case $SHA in
HEAD*|@*) FULL=$(git -C "$REPO" rev-parse -q --verify "$SHA^{commit}") ;;
*[!0-9a-f]*) git -C "$REPO" fetch -q origin "$SHA" && FULL=$(git -C "$REPO" rev-parse FETCH_HEAD) ;;
*) FULL=$(git -C "$REPO" rev-parse -q --verify "$SHA^{commit}" 2>/dev/null) ||
       { git -C "$REPO" fetch -q origin "$SHA" 2>/dev/null; FULL=$(git -C "$REPO" rev-parse -q --verify "$SHA^{commit}"); } ;;
esac
[ -n "${FULL:-}" ] || { echo "intgate: no commit $SHA in $REPO" >&2; exit 2; }
S8=$(echo "$FULL" | cut -c1-8)
MCC=$(readlink -f "$MCC")
[ -x "$MCC" ] || { echo "intgate: no mcc at $MCC" >&2; exit 2; }
MCCDIR=$(dirname "$MCC") MCCID=$(cksum < "$MCC" | cut -d' ' -f1)
MCCREV=$(cat "$MCCDIR/VERSION" 2>/dev/null)
RUNID=$S8-$(date +%m%d%H%M%S)-$$
WORK=${WORK:-/data/intgate-$RUNID}

# -M rev:SHA: microc at that revision, a checkout of its own here (MICROCS, default /data/nwc-microc/SHA), cloned and built
# once (make, make x64, make cuda: the cpu host runs its make test)
case $MICROC in rev:*)
    r=${MICROC#rev:} d=${MICROCS:-/data/nwc-microc}/${MICROC#rev:}
    mkdir -p "$(dirname "$d")"
    (
        flock 7
        [ -f "$d/.built" ] && exit 0
        rm -rf "$d.tmp" && git clone -q "${MICROC_REPO:-https://github.com/SuperOptimizer/microc}" "$d.tmp" && git -C "$d.tmp" checkout -q "$r" &&
            { make -C "$d.tmp" -s -j"$(nproc)" && make -C "$d.tmp" -s x64 && make -C "$d.tmp" -s cuda; } > "$d.tmp.log" 2>&1 && touch "$d.tmp/.built" && rm -rf "$d" && mv "$d.tmp" "$d"
    ) 7> "$d.lock" || { echo "intgate: cannot clone and build microc $r ($d.tmp.log)" >&2; exit 2; }
    MICROC=$d ;;
esac

# ---- the jobs and their costs ----
# known JOB: its line's reason in scripts/intgate-known.txt (the gate's own copy: main's), or nothing
KNOWNF=$here/scripts/intgate-known.txt
known() { [ -r "$KNOWNF" ] && awk -v j="$1" '$1 == j && $1 !~ /^#/ { $1 = ""; sub(/^ /, ""); print; exit }' "$KNOWNF"; }
alljobs() {
    for m in def fp8 mx4 go; do echo mode:$m; done
    echo ref; echo det; echo nan:vesuvius_ps128; echo nan:fiber; echo cpu
    # (acc:winding needs the reference data: forlindesk2's, with one of its GPUs in the gate, or on a pod REFS_HF's copy -
    # refs.sh, fetched once per instance, zstd. Always a job of a gate with a GPU: refs that cannot be had (REFSOK=0: the
    # listing refused or failed) leave it "not run" - a FAIL unless -x acc - never silently out of the gate: an HF 429 read
    # as "no refs" dropped it from pod gates that then passed, 2026-12-11)
    case " $HOSTS " in *" gpu"[0-9]*|*" pod:"*) git -C "$REPO" cat-file -e "$FULL:examples/winding.c" 2>/dev/null &&
        { echo acc:winding; echo acc:winding-untuned; } ;; esac
    git -C "$REPO" ls-tree --name-only "$FULL" examples/nets/ | sed -n 's|^examples/nets/\(.*\)\.c$|smoke:\1|p'
    [ -z "$MICROC" ] || echo microc
}
selected() {   # JOB: in SEL (its kind or its name), not in EXCL
    for s in $(echo "$EXCL" | tr , ' '); do [ "$s" = "$1" ] || [ "$s" = "${1%%:*}" ] && return 1; done
    [ "$SEL" = all ] && return 0
    for s in $(echo "$SEL" | tr , ' '); do [ "$s" = "$1" ] || [ "$s" = "${1%%:*}" ] && return 0; done
    return 1
}
# "SECONDS GB JOB" a line, longest first: the previous run's measured time, else the table's, else a default by kind
costs() {
    for j in $(alljobs); do selected "$j" && echo "$j"; done | awk -v table="$COSTS" -v prev="$PREV" '
        BEGIN {
            while (table != "" && (getline l < table) > 0) { if (l ~ /^ *(#|$)/) continue; split(l, f, " "); c[f[1]] = f[2]; g[f[1]] = f[3] + 0 }
            while (prev != "" && (getline l < prev) > 0) { n = split(l, f, "|"); if (n >= 5 && f[3] ~ /^[0-9]+$/ && f[2] != "gate") m[f[1]] = f[4] - f[3] }
        }
        { j = $1; k = j; sub(/:.*/, "", k)
          s = (j in m) ? m[j] : (j in c) ? c[j] : (k == "smoke") ? 120 : 300
          print s, (j in g ? g[j] : 0), j }' | sort -k1,1nr -k3,3
}

# ---- hosts ----
kind() { case $1 in gpu[0-9]*) echo local ;; cpu) echo local ;; pod:*) echo pod ;; ssh:*) echo ssh ;; *) echo bad ;; esac; }
for h in $HOSTS; do [ "$(kind "$h")" != bad ] || { echo "intgate: unknown host $h" >&2; exit 2; }; done
hascpu=0; for h in $HOSTS; do [ "$h" = cpu ] && hascpu=1; done
# (a pod's: a fresh directory per gate, /root/intgate-RUNID - a pod kept in the warm pool runs several gates, none sees another's
# checkout or outputs - its cache a link to the pod's one /root/cache, the kernels keyed by their text and the mcc)
rdir() { h=${1%@*}; case $h in pod:*) echo "/root/intgate-$RUNID" ;; ssh:*:*) echo "${h#ssh:*:}" ;; ssh:*) echo /tmp/intgate ;; esac; }
rhost() { h=${1%@*}; h=${h#ssh:}; echo "${h%%:*}"; }
rsh() {   # HOST CMD: CMD on a remote host
    rs_h=$1; shift
    case $rs_h in pod:*) sh "$PODS/${rs_h#pod:}/ssh" "$*" ;; ssh:*) ssh -o BatchMode=yes "$(rhost "$rs_h")" "$*" ;; esac
}
# can HOST (GPU memory MEM GB, 0: unknown or none) run JOB needing GB?
# (its own variable names: sh has no locals, and hasjob's call, MEM 0, once set slot's mem to 0, which then popped a 24 GB
# job onto a 16 GB GPU)
hfhdr() {   # HOST: the HF token's header onto a pod, over ssh's stdin into /root/.hf_hdr (600); hfdone deletes it
    { printf 'Authorization: Bearer '; cat "$HFTOK"; echo; } | rsh "$1" "umask 077; cat > /root/.hf_hdr"
}
hfdone() { rsh "$1" "rm -f /root/.hf_hdr" < /dev/null; }
canrun() {
    cr_h=$1 cr_m=$2 cr_g=$3 cr_j=$4
    case $cr_j in cpu|microc) [ $hascpu = 0 ] || [ "$cr_h" = cpu ]; return ;;
    acc:*) case $cr_h in gpu[0-9]*) ;; pod:*) [ "$REFSOK" = 1 ] || return 1
        # (one pod runs the acc jobs, the first to take one: the refs fetched once - another only if that pod is lost)
        if [ -s "$WORK/accpod" ]; then ap=$(cat "$WORK/accpod")
            [ "$ap" = "$cr_h" ] || [ -f "$WORK/lost-$(echo "$ap" | tr -c 'a-zA-Z0-9\n' _)" ] || return 1; fi ;;
        *) return 1 ;; esac ;; esac
    [ "$cr_h" != cpu ] || return 1
    [ "$cr_g" = 0 ] || [ "$cr_m" = 0 ] || [ "$cr_m" -ge "$cr_g" ]
}

if [ $DRY = 1 ]; then
    echo "intgate plan: $FULL, mcc $MCC ($MCCID), hosts $HOSTS, tuned: $TUNED"
    costs | awk -v hosts="$HOSTS" '
        BEGIN { nh = split(hosts, H, " ") }
        { best = 0
          for (i = 1; i <= nh; i++) {
              ok = ($3 == "cpu" || $3 == "microc") ? (hosts ~ /(^| )cpu( |$)/ ? H[i] == "cpu" : 1) : H[i] != "cpu"
              if (ok && (best == 0 || L[i] < L[best])) best = i }
          L[best] += $1; J[best] = J[best] " " $3 "(" $1 ")"; tot += $1 }
        END { for (i = 1; i <= nh; i++) { printf "%-14s %6d s:%s\n", H[i], L[i], J[i]; if (L[i] > mx) mx = L[i] }
              printf "total %d s of jobs, predicted wall %d s (%.0f min) on %d hosts\n", tot, mx, mx / 60, nh }'
    exit 0
fi

mkdir -p "$WORK/jobs" "$WORK/inflight" || exit 1
TL=$WORK/time.log
: > "$WORK/results"
echo "# step|host|start|end|exit|note (epoch s): run $RUNID, nwc $FULL, mcc $MCC ($MCCID), hosts $HOSTS" > "$TL"
tline() { echo "$1|$2|$3|$4|$5|$6" >> "$TL"; }
T0=$(date +%s)
echo "intgate $RUNID: nwc $FULL, mcc $MCCID, work $WORK"
costs > "$WORK/queue"
echo "intgate: $(wc -l < "$WORK/queue") jobs, $(awk '{ s += $1 } END { print s }' "$WORK/queue") s of work (predicted), hosts: $HOSTS"

# seed DIR from WARM: a plain copy of this compiler's entries only - those newer than the mcc binary (kernels are named by
# their text and the mcc's id, so an older file is an older compiler's: 102k files, 1.2 GB of the 627k, 58 GB, for
# 4439ef4) - and the drivers' caches. Not a btrfs snapshot of WARM: a snapshot first flushes all of /data's pending
# writes, and one sat 22 min in D (start_delalloc_inodes) behind 21 GB of another job's dirty pages, the gate with it,
# 2026-12-15; not hard links of all of it either (204 s for 627k files, 2026-12-11). WORK/seed.mark: what is newer is
# what this run added (the warm update merges only that)
seed() {
    touch "$WORK/seed.mark"; SEEDHOW=copy
    mkdir -p "$1"
    [ -d "$WARM" ] || return 0
    m=$(readlink -f "$MCC")
    (cd "$WARM" && find . -type f -newer "$m" ! -name '*.lock' ! -name '*.tmp' ! -path '*/driver/*' -print) > "$WORK/seed-list" 2>/dev/null
    (cd "$WARM" && tar -cf - -T "$WORK/seed-list") | tar -C "$1" -xf - 2>/dev/null
    for d in mcudahw/driver mcudahw-ptxas/driver; do
        [ -d "$WARM/$d" ] || continue
        mkdir -p "$1/${d%/driver}" && cp -a "$WARM/$d" "$1/$d"
    done
    SEEDHOW="copy of $(wc -l < "$WORK/seed-list") entries of this mcc"
    touch "$1/.seeded"
}

# ---- local prep: the checkout, the build, the cache (shared by gpuN and cpu) ----
# (beside the remote hosts' preps, which need none of it: the seed's copy of the warm cache took 56-117 s, 2026-12-19, that
# every pod waited for. The local hosts' preps and the pre-flight wait for it (WORK/local.ok); failed, it stops the run)
LOCALS=; for h in $HOSTS; do [ "$(kind "$h")" = local ] && LOCALS="$LOCALS $h"; done
localprep() {
    t0=$(date +%s)
    mkdir -p "$WORK/src" && git -C "$REPO" archive "$FULL" | tar -C "$WORK/src" -xf - && echo "$FULL" > "$WORK/src/.sha"
    seed "$WORK/cache"
    t1=$(date +%s); tline "seed cache (local, $SEEDHOW)" local "$t0" "$t1" 0 ""
    out=$(cd "$WORK/src" && make -s -j"$(nproc)" MCC="$MCC" all examples 2>&1); rc=$?
    t2=$(date +%s); tline "build nwc+examples (local)" local "$t1" "$t2" $rc ""
    if [ $rc != 0 ]; then
        printf '%s\n' "$out" | grep -i -m5 error; echo "local build failed" > "$WORK/preflight.fail"; kill -TERM $$; return 1
    fi
    : > "$WORK/local.ok"
}
# pre-flight (scripts/precheck.sh's checks, -P: not): lint and the quick CPU suite on the built tree - a new warning failed 5 of
# 16 gates' cpu jobs an hour in. Beside the hosts' preps, not before them (the pods' fetch and builds took 75 s that waited
# for its 38 s, 2026-12-18): failed, it stops the run - every host's prep and job, its rented pods terminated (the TERM trap
# below) - and the run fails naming it. The local hosts' slots wait for it (WORK/preflight.ok) before their first job
preflight() {
    t2=$(date +%s)
    (cd "$WORK/src" && MCC=$MCC LINT_J=16 sh scripts/lint.sh) > "$WORK/lint.log" 2>&1; rc=$?
    t3=$(date +%s); tline "pre-flight lint" local "$t2" "$t3" $rc ""
    if [ $rc != 0 ]; then
        grep -E -m10 'warning:|error:' "$WORK/lint.log"; echo "pre-flight lint failed ($WORK/lint.log)" > "$WORK/preflight.fail"
        kill -TERM $$; return 1
    fi
    r=$(cd "$WORK/src" && MCUDA_BACKEND=cpu NWC_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_CACHE=$WORK/cache NWC_MCC=$MCC build/nwc test --quick 2>&1 |
        tee "$WORK/quick.log" | grep -E '^[0-9]+ tests:' | tail -1)
    t4=$(date +%s)
    case $r in *" 0 failed"*) tline "pre-flight cpu quick" local "$t3" "$t4" 0 "$r"; : > "$WORK/preflight.ok" ;;
    *) tline "pre-flight cpu quick" local "$t3" "$t4" 1 "${r:-no summary}"; grep -E '^failed:' "$WORK/quick.log" | head -3
       echo "pre-flight cpu quick failed: ${r:-no summary} ($WORK/quick.log)" > "$WORK/preflight.fail"; kill -TERM $$; return 1 ;;
    esac
}
[ -n "$LOCALS" ] || : > "$WORK/local.ok"
{ [ -n "$LOCALS" ] && [ $PRE = 1 ]; } || : > "$WORK/preflight.ok"

# ---- the queue: a host takes the longest job it can run ----
# GPU memory shared by a host's job slots: a job with its GB in the cost table (scripts/intgate-costs.txt) runs beside
# others while the GBs fit the GPU (1 GB spare); one without takes the whole GPU. SLOTS (default 2) jobs at once on a GPU
# host: the smokes are seconds of host work each with the GPU near idle. A slot takes the first job in the queue it can
# run or waits for room: never one behind it (the longest still go first).
SLOTS=${INTGATE_SLOTS:-2}
pop() {   # HOST MEM: the next job for it, removed from the queue, its GB taken from the host's (none: nothing printed)
    (
        flock 8
        u=$(cat "$WORK/used-$1" 2>/dev/null); u=${u:-0}
        while read -r c gb j; do
            if canrun "$1" "$2" "$gb" "$j"; then
                need=$gb; [ "$gb" = 0 ] || [ "$2" = 0 ] && need=${2:-0}
                if [ "$u" = 0 ] || { [ "$gb" != 0 ] && [ "$2" != 0 ] && [ $((u + need + 1)) -le "$2" ]; }; then
                    awk -v j="$j" '$3 != j' "$WORK/queue" > "$WORK/queue.t" && mv "$WORK/queue.t" "$WORK/queue"
                    [ "$need" = 0 ] && need=1000
                    echo $((u + need)) > "$WORK/used-$1"
                    echo "$c $gb $j $need"
                fi
                break
            fi
        done < "$WORK/queue"
    ) 8> "$WORK/queue.lock"
}
requeue() {   # "PRED GB JOB": a job back at the queue's head
    ( flock 8; { echo "$1"; cat "$WORK/queue"; } > "$WORK/queue.t" && mv "$WORK/queue.t" "$WORK/queue" ) 8> "$WORK/queue.lock"
}
lost() {   # HOST: a remote host gone (its pod listed as not running by PODS's status.sh, or no ssh answer three times, 20 s apart)
    # (its own variable: sh has no locals, and as st it overwrote the caller's job status - every job that failed on a
    # pod still running was recorded as RUNNING and not counted, so vast gates passed with failed jobs, 2026-12-11)
    case $1 in pod:*) lo_st=$(sh "$PODS/status.sh" 2>/dev/null | awk -F'\t' -v n="nwc-${1#pod:}" '$1 == n { print $3 }')
                      case $lo_st in RUNNING|"") ;; *) return 0 ;; esac ;; esac
    for t in 1 2 3; do rsh "$1" "echo up" 2>/dev/null | grep -q up && return 1; sleep 20; done
    return 0
}
unpop() {   # HOST GB: a job's memory back
    ( flock 8; u=$(cat "$WORK/used-$1" 2>/dev/null); echo $(( ${u:-0} - $2 )) > "$WORK/used-$1" ) 8> "$WORK/queue.lock"
}
WAITS="RUNHOST=$(hostname) GATEQ_OWNER=${GATEQ_OWNER:-} LOCKWAIT=${LOCKWAIT:-3600} JOBWAIT=${JOBWAIT:-${LOCKWAIT:-3600}}"
# a local GPU's lock: the gate queue's GPUs (GATEQ/gpus) have their own, the old one being held by scripts/gateq.sh hold
# so that older intgate.sh copies (that lock, no queue) cannot gate on them outside the queue
QD=${GATEQ:-/data/nwc-gateq}; [ "$QD" = 0 ] && QD=/data/nwc-gateq
glock() {
    case " $(cat "$QD/gpus" 2>/dev/null | tr '\n' ' ') " in *" $1 "*) echo "/tmp/intgate-q-$1.lock" ;; *) echo "/tmp/intgate-$1.lock" ;; esac
}
# (not in the queue's own gates: the holders start from main's gateq.sh, so a branch gating this never holds the old lock
# while main's gates still use it)
[ -z "${GATEQ_OWNER:-}" ] && [ -w "$QD" ] && sh "$here/scripts/gateq.sh" hold 2>/dev/null
henv() {   # HOST: the environment of intgate-host.sh there (PLAINDONE=1: the run has mode:def, so fp8 / mx4 skip its plain tests;
          # TESTJ: a GPU suite's tests at once - 8 on a pod, its cores its own; 4 here, where the agents' builds keep the 32
          # cores loaded (load 45-51: -j 8 took go's suite from 185 to 380 test-seconds, 68 to 91 s))
    pd=0; selected mode:def && pd=1
    # TESTFULL: the GPU suites' full matrices (NWC_TEST_FULL=1: conv_variants' and conv_direct's every variant x shape x
    # dtype) in a warm run (-U: warmmain after each mcc bump); a landing gate runs the trimmed ones
    tf=0; [ $UPDATE = 2 ] && tf=1
    case $(kind "$1") in
    local)
        g=${1#gpu}; [ "$1" = cpu ] && g=
        echo "HW=$WORK/h/$1 SRC=$WORK/src CACHE=$WORK/cache NWC_MCC=$MCC RUNID=$RUNID TUNED='$TUNED' MICROC='$MICROC' MICROCPASS='$QD/microc-pass' MICROCFULL=$MFULL PLAINDONE=$pd GATE_NVRM=$NVRM TESTFULL=$tf TESTJ=4 $WAITS" \
             "LOCK=$(glock "$1") CUDA_VISIBLE_DEVICES=$g" ;;
    *)  d=$(rdir "$1"); g=; case $1 in *@*) g="CUDA_VISIBLE_DEVICES=${1##*@}" ;; esac
        echo "HW=$d SRC=$d/src CACHE=$d/cache NWC_MCC=$d/mcc/mcc RUNID=$RUNID TUNED='$TUNED' PLAINDONE=$pd GATE_NVRM=$NVRM TESTFULL=$tf TESTJ=8 $WAITS $g" \
             "WIND_REF=/root/refs/ref32 WIND_REFT=/root/refs/refcpu WIND_CKPT=/root/refs/atlas.pt" ;;
    esac
}
HOSTHELPERS="gpumem.sh refs.sh hfcache.sh microctest.sh"   # (the scripts intgate-host.sh calls from its own directory: shipped with it to a remote host)
hrun() {   # HOST ARGS: intgate-host.sh ARGS on HOST
    h=$1; shift
    case $(kind "$h") in
    # (the cpu host is this machine's CPU, shared with its own work - mega and recon since 2026-12-11: its jobs at nice 19
    # and at most INTGATE_CPU_QUOTA of CPU (800%: 8 cores) in a systemd scope where there is one, of weight 1 (scripts/prio.sh:
    # nice counts within one login only), no GPU)
    local) if [ "$h" = cpu ]; then
               cq=; systemd-run --user --scope -q -p CPUQuota=${INTGATE_CPU_QUOTA:-800%} true 2>/dev/null &&
                   cq="systemd-run --user --scope -q -p CPUWeight=1 -p CPUQuota=${INTGATE_CPU_QUOTA:-800%}"
               $cq nice -n 19 env -i HOME="$HOME" PATH="$PATH" USER="${USER:-}" MU_J=8 NWC_TEST_J_CPUHOST=8 MCUDA_BACKEND=cpu CUDA_VISIBLE_DEVICES= \
                   sh -c "$(henv "$h") exec sh '$here/scripts/intgate-host.sh' $*"
           else env -i HOME="$HOME" PATH="$PATH" USER="${USER:-}" sh -c "$(henv "$h") exec sh '$here/scripts/intgate-host.sh' $*"; fi ;;
    *) rsh "$h" "$(henv "$h") sh $(rdir "$h")/intgate-host.sh $*" ;;
    esac
}
# a remote host's prep: the checkout and the compiler (an ssh host: uploaded from here; a pod: from GitHub, nothing
# uploaded but this script), the warm cache when it has another (pods run -W nowarm), the host script
ASHURL=${ASHURL:-https://dl.ash2txt.org/community-uploads/forrest/nwc-warm} ASHDIR=${WARMASH_DIR:-/data/nwc-warm-ash}
ashstart() {   # HOST DIR: the ash bundles of mcc-MCCREV fetched on the pod in the background (DIR/ash.log; DIR/ash.done at the end)
    [ "$(kind "$1")" = pod ] && [ "${ASHPULL:-1}" = 1 ] && [ -n "$MCCREV" ] || return 0
    ASHT0=$(date +%s)
    rsh "$1" "cat > $2/ashpull.sh" << ASHEOF || return 0
#!/bin/sh
U=$ASHURL/mcc-$MCCREV C=/root/cache M=/root/cache/.ash-mcc-$MCCREV n=0 f=0
if ! command -v zstd > /dev/null || ! command -v curl > /dev/null; then echo "ash: no curl or zstd here: cold"
elif ! idx=\$(curl -sf -m 60 \$U/index.txt); then echo "ash: no bundles for mcc-$MCCREV: cold"
else
    for b in \$idx; do
        grep -qx "\$b" \$M 2>/dev/null && continue
        if curl -sf -m 1800 \$U/\$b | zstd -q -dc --long=27 | tar -C \$C -xf -; then echo "\$b" >> \$M; n=\$((n + 1)); else f=\$((f + 1)); fi
    done
    echo "ash: mcc-$MCCREV: \$n bundles fetched, \$f failed, \$(wc -l < \$M 2>/dev/null || echo 0) held"
fi
ASHEOF
    rsh "$1" "rm -f $2/ash.done; nohup sh -c 'sh $2/ashpull.sh > $2/ash.log 2>&1; : > $2/ash.done' > /dev/null 2>&1 < /dev/null &" < /dev/null || return 0
}
ashwait() {   # HOST DIR: the fetch ashstart began, finished (up to 20 min: past that the pod goes on with what it has)
    [ "$(kind "$1")" = pod ] && [ "${ASHPULL:-1}" = 1 ] && [ -n "$MCCREV" ] || return 0
    i=0; while [ $i -lt 240 ] && ! rsh "$1" "test -e $2/ash.done" < /dev/null 2> /dev/null; do sleep 5; i=$((i + 1)); done
    r=$(rsh "$1" "tail -1 $2/ash.log" < /dev/null 2> /dev/null); [ $i -lt 240 ] || r="ash: still fetching after 20 min, going on (${r:-no log})"
    case $r in *" 0 failed"*) ;; *) echo "intgate: $1: warning: ${r:-ash: no answer}" >&2 ;; esac
    tline "fetch cache (ash)" "$1" "${ASHT0:-$(date +%s)}" "$(date +%s)" 0 "${r:-no answer}"
}
rprep() {
    h=$1 d=$(rdir "$1")
    t0=$(date +%s)
    # a run of this machine that holds the host's lock but is gone (stopped by its pgid or KILL: no release) frees it
    # here, where its pid can be checked; the host's own check cannot see this machine's processes (else: 4 h)
    o=$(rsh "$h" "[ \"\$(cat $d/lock.run 2>/dev/null)\" = $(hostname) ] && cat $d/lock.owner 2>/dev/null")
    if [ -n "$o" ] && ! grep -qs intgate "/proc/${o##*-}/cmdline"; then
        rsh "$h" "[ \"\$(cat $d/lock.owner 2>/dev/null)\" = $o ] && : > $d/lock.owner"
        echo "intgate: $h: freed the lock of run $o (gone)"
    fi
    if [ "$(kind "$h")" = pod ]; then
        # (its own work directory this gate, the pod's cache linked in)
        rsh "$h" "mkdir -p /root/cache $d && ln -sfn /root/cache $d/cache" || { echo "intgate: $h: ssh failed making $d" >&2; return 1; }
        # the public warm cache for this mcc (dl.ash2txt.org, plain HTTPS: scripts/warmash.sh; nothing goes up from here) pulled
        # into the pod's cache while it builds, the bundles it has not got yet (/root/cache/.ash-KEY); none, or a failure: a
        # warning, and the kernels it lacks are compiled cold. ASHPULL=0: not
        ashstart "$h" "$d"
        # a pod fetches the commit from GitHub (nothing goes up from here): a commit not pushed fails here, loudly
        # (ssh's own failure, 255, is the pod's: a pod that dropped its connection was reported as "is it pushed?" while
        # gateq had pushed the commit, 2026-12-11; git's last line goes with a real fetch failure)
        o=$(rsh "$h" "mkdir -p $d/cache && rm -rf $d/src && git init -q $d/src && cd $d/src &&
            git fetch -q --depth 1 ${NWC_REPO:-https://github.com/SuperOptimizer/nwc} $FULL 2>&1 | tail -2 && git checkout -q FETCH_HEAD && echo $FULL > .sha && echo FETCHED" 2>&1)
        rc=$?
        case $o in *FETCHED) ;;
        *) if [ $rc = 255 ]; then echo "intgate: $h: ssh failed while fetching nwc: $(echo "$o" | tail -1)" >&2
           else echo "intgate: $h: cannot fetch nwc $FULL from GitHub (pushed?): $(echo "$o" | grep -v '^$' | tail -1)" >&2; fi
           return 1 ;; esac
        tline "fetch nwc" "$h" "$t0" "$(date +%s)" 0 "$S8"
    elif rsh "$h" "test -x /usr/bin/podsync.sh"; then
        echo "intgate: $h is a pod (its image has podsync.sh): name it pod:NAME; nothing is uploaded to pods" >&2; return 1
    else
        rsh "$h" "rm -rf $d/src.new && mkdir -p $d/src.new $d/cache" &&
            git -C "$REPO" archive "$FULL" | rsh "$h" "tar -C $d/src.new -xf - && echo $FULL > $d/src.new/.sha && rm -rf $d/src && mv $d/src.new $d/src" || return 1
    fi
    rsh "$h" "cat > $d/intgate-host.sh" < "$here/scripts/intgate-host.sh" || return 1
    # its helpers beside it (intgate-host.sh calls them as "$HS/NAME.sh"; scripts/gatecheck.sh keeps HOSTHELPERS whole:
    # shipping intgate-host.sh alone failed every pod job of every gate from ef88066 on, "gpu0's total memory unknown")
    for f in $HOSTHELPERS; do rsh "$h" "cat > $d/$f" < "$here/scripts/$f" || return 1; done
    # (the winding references are not fetched here: only the pod that runs acc fetches them, before its first acc job - see
    # accrefs. Every pod pulled ~6 GB at prep, 2026-12-13)
    if [ "$(rsh "$h" "cat $d/mcc/.id 2>/dev/null")" != "$MCCID" ]; then
        t1=$(date +%s)
        if [ "$(kind "$h")" = pod ] && [ -z "$MCCREV" ]; then
            echo "intgate: $h: $MCCDIR has no VERSION, and a pod builds mcc from its revision" >&2; return 1
        elif [ "$(kind "$h")" = pod ] && [ "$(rsh "$h" "cat /usr/VERSION 2>/dev/null")" = "$MCCREV" ] &&
            rsh "$h" "test -x /usr/mcc"; then
            # the image's own (the pod image: /usr/mcc, /usr/linux-x64, /usr/cuda, the layout of an install)
            rsh "$h" "rm -rf $d/mcc && mkdir -p $d/mcc && for f in mcc linux-x64 cuda VERSION; do ln -s /usr/\$f $d/mcc/\$f; done && { ! [ -x /usr/bin/mcuda-smi ] || ln -s /usr/bin/mcuda-smi $d/mcc/mcuda-smi; } && echo $MCCID > $d/mcc/.id" || return 1
            tline "image mcc" "$h" "$t1" "$(date +%s)" 0 "$MCCREV"
        elif [ "$(kind "$h")" = pod ] && [ "${ASHMCC:-1}" = 1 ] && ish=$(cat "$ASHDIR/mcc-$MCCREV/mcc-install.tzst.sha256" 2>/dev/null) &&
            [ -n "$ish" ] && rsh "$h" "rm -rf $d/mcc && mkdir -p $d/mcc && cd $d/mcc &&
                curl -sf -m 300 -o ../mcc-install.tzst $ASHURL/mcc-$MCCREV/mcc-install.tzst &&
                [ \"\$(sha256sum < ../mcc-install.tzst | cut -d' ' -f1)\" = $ish ] && zstd -q -dc ../mcc-install.tzst | tar -xf - &&
                [ \"\$(cksum < mcc | cut -d' ' -f1)\" = $MCCID ] && rm -rf linux-x64/ext && cp -r /usr/linux-x64/ext linux-x64/ext &&
                { [ ! -x microbuild ] || [ ! -w /usr/bin ] || ln -sf $d/mcc/microbuild /usr/bin/microbuild; } && echo $MCCID > .id" < /dev/null; then
            # this desk's own install of it (the one the gate runs, byte for byte: the kernel cache's key), from the public mirror
            # (scripts/warmash.sh mcc, pushed by a passing gate), its tarball checked against this desk's hash and its mcc against
            # MCCID; the image's ext. Not there or not matching: built from GitHub below (25-150 s a pod). ASHMCC=0: not tried
            tline "fetch mcc (ash)" "$h" "$t1" "$(date +%s)" 0 "$MCCREV"
        elif [ "$(kind "$h")" = pod ]; then
            [ "${ASHMCC:-1}" = 1 ] && [ -n "${ish:-}" ] && echo "intgate: $h: warning: the mirror's mcc-$MCCREV install did not fetch or match: built from GitHub" >&2
            # microc at that revision from GitHub, built on the pod (scripts/podmcc.sh; the image's ext reused)
            { rsh "$h" "cat > $d/podmcc.sh" < "$here/scripts/podmcc.sh" &&
                rsh "$h" "sh $d/podmcc.sh $MCCREV $d/mcc && echo $MCCID > $d/mcc/.id"; } ||
                { echo "intgate: $h: cannot build microc $MCCREV from GitHub: is it pushed?" >&2; return 1; }
            tline "build mcc" "$h" "$t1" "$(date +%s)" 0 "$MCCREV"
        elif rsh "$h" "test -x /usr/bin/podsync.sh"; then
            # (a pod reached as ssh:HOST: nothing is uploaded to a pod; name it pod:NAME)
            echo "intgate: $h is a pod (its image has podsync.sh): name it pod:NAME; nothing is uploaded to pods" >&2; return 1
        else
            tar -C "$MCCDIR" -czf - . | rsh "$h" "rm -rf $d/mcc && mkdir -p $d/mcc && tar -C $d/mcc -xzf - && echo $MCCID > $d/mcc/.id" || return 1
            tline "ship mcc" "$h" "$t1" "$(date +%s)" 0 "$(du -sh "$MCCDIR" | cut -f1)"
        fi
    fi
    wid=$(cat "$WARM/.warm-id" 2>/dev/null)
    # (never to a pod: nothing goes up to one; it pulls the public ash bundles instead, ashstart)
    if [ -n "$wid" ] && [ "$(kind "$h")" != pod ] && [ "$(rsh "$h" "cat $d/cache/.warm-id 2>/dev/null")" != "$wid" ]; then
        # only the files the host lacks: cache entries are named by content and never rewritten, and a pod's uplink from
        # here is slow (a whole 7 GB cache at ~0.5 MB/s took hours on every warm refresh)
        t1=$(date +%s) lw=$WORK/warm-$(echo "$h" | tr -c "a-zA-Z0-9\n" _).l; rw=${lw%.l}.r
        (cd "$WARM" && find . -type f ! -path './mcudahw/driver/*' ! -path './mcudahw-ptxas/driver/*' ! -name '*.lock' \
            ! -name '*.log' ! -name .warm-id ! -name .seeded | LC_ALL=C sort) > "$lw" &&
            rsh "$h" "cd $d/cache && find . -type f | LC_ALL=C sort" > "$rw" || return 1
        LC_ALL=C comm -23 "$lw" "$rw" > "$lw.new"
        # zstd where the host has it: kernel sources and PTX compress ~17x at -10 --long (gzip -1: ~4.6x), which at a
        # pod's ~0.6 MB/s from here is a fresh pod's whole cache in ~15 min instead of hours
        if [ -n "$(rsh "$h" "command -v zstd" 2>/dev/null)" ] && command -v zstd > /dev/null; then
            tar -C "$WARM" -cf - -T "$lw.new" | zstd -q -10 --long=27 -T0 |
                rsh "$h" "zstd -q -d --long=27 | tar -C $d/cache -xf - && echo $wid > $d/cache/.warm-id" || return 1
        else
            tar -C "$WARM" -cf - -T "$lw.new" | gzip -1 |
                rsh "$h" "gzip -dc | tar -C $d/cache -xf - && echo $wid > $d/cache/.warm-id" || return 1
        fi
        tline "ship warm cache" "$h" "$t1" "$(date +%s)" 0 "$(wc -l < "$lw.new") new of $(wc -l < "$lw") files"
        rm -f "$lw" "$rw" "$lw.new"
    fi
    # (a pod's kernel cache from HF - HFCACHE, the bundles earlier gates' pods pushed for this compiler: scripts/hfcache.sh,
    # once per instance each - instead of compiling every kernel cold)
    # (off by default: HFPULL=1 to pull. A cold compile is ~10 s a process on a 5060 Ti instance; the pull cost ~37 s and
    # ~0.56 GB a pod, 2026-12-13, and the user wants no build artifacts kept on HF)
    if [ "${HFPULL:-0}" = 1 ] && [ "$(kind "$h")" = pod ] && [ -n "$HFCACHE" ] && [ -r "$HFTOK" ]; then
        t1=$(date +%s)
        hfhdr "$h" && r=$(rsh "$h" "sh $d/hfcache.sh get $HFCACHE mcc-${MCCREV:-$MCCID} $d/cache" < /dev/null 2>&1 | tail -1)
        tline "fetch cache (HF)" "$h" "$t1" "$(date +%s)" 0 "$r"
    fi
    [ "$(kind "$h")" = pod ] && [ -r "$HFTOK" ] && hfdone "$h"
    ashwait "$h" "$d"
    rsh "$h" "touch $d/cache/.seeded"
}
hasjob() {   # HOST [MEM]: does the queue hold a job it could run (MEM unknown or not given: any GPU job)
    while read -r c gb j; do canrun "$1" "${2:-0}" "$gb" "$j" && return 0; done < "$WORK/queue"
    return 1
}
worker() {   # HOST: prep, then jobs until the queue has none for it
    h=$1
    # (a pod still renting: waited for - up, it preps; its rent failed, or no job is left for it, it is given up)
    case "$h" in pod:*) case " $PENDING " in *" ${h#pod:} "*)
        while [ ! -e "$RT/${h#pod:}.ok" ]; do
            if [ -e "$RT/${h#pod:}.fail" ] || ! hasjob "$h"; then
                [ -e "$RT/${h#pod:}.fail" ] && w="its rent failed" || { w="no job left for it"; rentkill "${h#pod:}"; }
                echo "intgate: pod ${h#pod:}: $w before it came up: given up"
                : > "$WORK/lost-$(echo "$h" | tr -c 'a-zA-Z0-9\n' _)"; podgiveup "$h"; return
            fi
            sleep 5
        done
        echo "intgate: pod ${h#pod:} up: $(cut -d'|' -f2 "$RT/${h#pod:}.ok") \$/h, its prep starts" ;; esac ;; esac
    t0=$(date +%s)
    # (in the background, given up once the queue holds nothing this host could run: a GPU host waiting up to an hour for
    # another run to release it kept a gate open after the other hosts had run every job)
    pf=$WORK/prep-$(echo "$h" | tr -c 'a-zA-Z0-9\n' _)
    # (a remote host's prep tried twice, 20 s apart: a fresh pod's first ssh or GitHub fetch can fail; its reason kept)
    for try in 1 2; do
        if [ "$(kind "$h")" = local ]; then mkdir -p "$WORK/h/$h"
            (while [ ! -f "$WORK/local.ok" ]; do sleep 2; done; NOBUILD=1 hrun "$h" prep > "$pf" 2>&1) &
        else (rprep "$h" > "$pf.rprep" 2>&1 || { echo "RESULT FAIL remote prep: $(grep -v '^$' "$pf.rprep" | tail -1)"; exit 1; }
              hrun "$h" prep 2>&1) > "$pf" 2>&1 & fi
        pp=$!
        while kill -0 $pp 2>/dev/null; do
            if ! hasjob "$h"; then
                pkill -TERM -P $pp 2>/dev/null; kill -TERM $pp 2>/dev/null
                tline "prep" "$h" "$t0" "$(date +%s)" 0 "given up: no job left for it"; podgiveup "$h"; return
            fi
            sleep 5
        done
        r=$(tail -1 "$pf" 2>/dev/null)
        case $r in "RESULT OK"*) break ;; esac
        [ "$(kind "$h")" != local ] && [ $try = 1 ] && hasjob "$h" || break
        echo "intgate: $h: prep failed (${r:-no answer}): trying again"; sleep 20
    done
    t1=$(date +%s)
    case $r in "RESULT OK"*) tline "prep" "$h" "$t0" "$t1" 0 "${r#RESULT OK }" ;;
    *) tline "prep" "$h" "$t0" "$t1" 1 "${r:-no answer}"
       # (a pod's prep failure is GONE: shown, not a failure - its jobs go to the other hosts, and a job no host ran fails the
       # gate as "not run"; a commit that breaks prep breaks it on every pod. A dropped vast pod failed a batch whose every
       # job passed elsewhere, and sent it to bisection, 2026-12-11. Any other host's prep failure fails the gate)
       ps=FAIL; [ "$(kind "$h")" = pod ] && ps=GONE
       echo "prep|$h|$ps|$((t1 - t0))|${r:-no answer}" >> "$WORK/results"
       echo "intgate: $h: prep failed: ${r:-no answer}: its jobs go to the other hosts"; podgiveup "$h" ban; return ;; esac
    mem=$(echo "$r" | sed -n 's/.*gpumem \([0-9][0-9]*\).*/\1/p'); mem=${mem:-0}
    [ "$h" = cpu ] || echo "$h $mem" >> "$WORK/hostmem"
    k=1; [ "$h" = cpu ] || [ "$mem" = 0 ] || k=$SLOTS
    while [ $k -gt 1 ]; do slot "$h" "$mem" & k=$((k - 1)); done
    slot "$h" "$mem"
    wait
    hrun "$h" release > /dev/null 2>&1   # (the host is the next run's)
    # (a pod this gate rented, with no job left it can take: its kernels collected and it terminated now, not at the gate's
    # end - gate pods were 92% not busy over 3 days, idle tails among it, 2026-12-13)
    case "$h" in pod:*) case " $AUTOPODS " in *" ${h#pod:} "*)
        [ -f "$WORK/lost-$(echo "$h" | tr -c 'a-zA-Z0-9\n' _)" ] || collect1 "$h"
        podusage1 "${h#pod:}"
        # (pooled for the next gate only when it was not lost and every job it ran passed: nothing of a failure carried on)
        if [ -e "$RT/${h#pod:}.poolable" ] && [ ! -f "$WORK/lost-$(echo "$h" | tr -c 'a-zA-Z0-9\n' _)" ] &&
           ! awk -F'|' -v h="$h" '$2 == h && $3 != "OK" { f = 1 } END { exit !f }' "$WORK/results" && warmrelease "${h#pod:}"; then :
        else sh "$PODS/terminate.sh" "${h#pod:}" > /dev/null 2>&1 && echo "intgate: pod ${h#pod:} terminated (its jobs done)"; fi ;; esac ;; esac
}
accrefs() {   # POD: the winding references on it, before its first acc job (REFS_HF's zstd files and the public checkpoint,
    # kept on the instance); this pod is then the gate's acc pod. The token over ssh's stdin into a 600 header file, deleted after
    ah=$1 rk=$WORK/refs-$(echo "$1" | tr -c 'a-zA-Z0-9\n' _)
    [ -s "$WORK/accpod" ] && [ "$(cat "$WORK/accpod")" != "$ah" ] && [ ! -f "$WORK/lost-$(cat "$WORK/accpod" | tr -c 'a-zA-Z0-9\n' _)" ] || echo "$ah" > "$WORK/accpod"
    [ -f "$rk" ] && return 0
    at=$(date +%s); ad=$(rdir "$ah")
    hfhdr "$ah" && rsh "$ah" "sh $ad/refs.sh $REFS_HF /root/refs" < /dev/null > "$rk.log" 2>&1 && : > "$rk"
    arc=$?; hfdone "$ah"
    tline "fetch refs" "$ah" "$at" "$(date +%s)" $arc "$(tail -1 "$rk.log")"
}
slot() {   # HOST MEM: jobs until the queue has none for the host
    h=$1 mem=$2 hk=$(echo "$1" | tr -c 'a-zA-Z0-9\n' _)
    # (a local host's jobs wait for the pre-flight; a remote host's do not: the pre-flight waits for the local seed, which
    # took 267 s on 2026-12-19 while the pods were ready at 40-121 s. A failed pre-flight still stops the run, its pods' jobs with it)
    if [ "$(kind "$h")" = local ]; then while [ ! -f "$WORK/preflight.ok" ]; do sleep 2; done; fi
    while :; do
        [ -f "$WORK/lost-$hk" ] && break
        n=$(pop "$h" "$mem")
        # (its own memory: asked as unknown, a 24 GB job no GPU here could run kept every slot waiting, and the gate never
        # reached its end to skip it - c292489's, 50 min. And a host with nothing to do stays while a remote host runs a
        # job: that job comes back if its host is lost)
        if [ -z "$n" ]; then
            hasjob "$h" "$mem" && { sleep 3; continue; }
            [ -n "$(ls -A "$WORK/inflight" 2>/dev/null)" ] || break
            # (jobs in flight on other hosts: a local host waits for them; of the pods, one - the first idle - stays as their
            # spare, the rest go: each idle pod waited for the last job anywhere)
            [ "$(kind "$h")" = local ] || mkdir "$WORK/spare" 2>/dev/null || [ "$(cat "$WORK/spare/h" 2>/dev/null)" = "$h" ] || break
            [ "$(kind "$h")" = local ] || echo "$h" > "$WORK/spare/h"
            sleep 3; continue
        fi
        set -- $n; j=$3 sh_=$2
        f=$WORK/jobs/$(echo "$j" | tr ':/' '__').out
        case "$j:$h" in acc:*:pod:*) accrefs "$h" ;; esac
        [ "$(kind "$h")" = local ] || : > "$WORK/inflight/$hk-$(echo "$j" | tr ':/' '__')"
        a=$(date +%s); hrun "$h" job "$j" SHARED=$sh_ > "$f" 2>&1; b=$(date +%s)
        unpop "$h" "$4"
        r=$(grep '^RESULT ' "$f" | tail -1); r=${r:-RESULT FAIL no result ($(tail -1 "$f"))}
        st=OK rc=0; case $r in "RESULT OK"*) ;; *) st=FAIL rc=1 ;; esac
        # (a remote host lost under its job - an interruptible pod outbid, a host gone - is not the job's failure: the
        # job goes back to the queue's head, for another host, at most twice; the lost host takes no more jobs. Lost: its
        # pod listed as not running, or no ssh answer in three tries 20 s apart)
        if [ $st = FAIL ] && [ "$(kind "$h")" != local ] && lost "$h"; then
            : > "$WORK/lost-$hk"
            nt=$(grep -cx "$j" "$WORK/requeued" 2>/dev/null)
            if [ "${nt:-0}" -lt 2 ]; then
                echo "$j" >> "$WORK/requeued"; requeue "$1 $2 $j"
                rm -f "$WORK/inflight/$hk-$(echo "$j" | tr ':/' '__')"
                tline "$j" "$h" "$a" "$b" 0 "host lost: requeued"
                echo "  $(date +%H:%M:%S) $h $j: host lost after $((b - a)) s: requeued for another host"
                break
            fi
            r="$r (host lost, the third time for this job)"
        fi
        rm -f "$WORK/inflight/$hk-$(echo "$j" | tr ':/' '__')"
        d=${r#RESULT OK}; d=${d#RESULT FAIL}
        # (a known failure, scripts/intgate-known.txt: it fails the way main does, under investigation; it is reported,
        # KNOWN, and does not fail the gate. When it passes it says so, to be taken off the list)
        kw=$(known "$j")
        if [ -n "$kw" ]; then
            if [ $st = FAIL ]; then st=KNOWN rc=0 d="$d [known failure: $kw]"; else d="$d [listed as a known failure ($kw), passes now: take it off scripts/intgate-known.txt]"; fi
        fi
        tline "$j" "$h" "$a" "$b" $rc "$d"
        echo "$j|$h|$st|$((b - a))|$1|$d" >> "$WORK/results"
        echo "  $(date +%H:%M:%S) $h $j: $st $((b - a)) s (predicted $1)$( [ $st = OK ] || echo ":$d")"
    done
}

# (stopped: its jobs on this machine with it, its rented pods; by a failed pre-flight: the same, and the run fails naming it)
stopped() {
    trap - INT TERM; podsdown
    if [ -f "$WORK/preflight.fail" ]; then
        echo "intgate: $(cat "$WORK/preflight.fail"): the run stopped"; trap '' TERM; kill 0; exit 1
    fi
    kill 0
}
trap stopped INT TERM
: > "$WORK/podusage"
touch "$WORK/seed.mark"   # (before any host's prep: what a host compiles from here on is newer, for the warm update)
if [ -n "$LOCALS" ]; then { localprep && { [ -f "$WORK/preflight.ok" ] || preflight; }; } & fi
for h in $HOSTS; do worker "$h" & done
wait
T1=$(date +%s)
# a job needing more GPU memory than any of the run's GPUs has (all known) is skipped, not failed: dinovol_vit's train
# needs 24 GB, no 16 GB card runs it (no -x to remember). A host whose prep failed fails the run anyway
# (the hosts still up: a host lost mid-run is not counted - the gate's only 5090 lost, dinovol_vit's smoke was "not run" and
# failed a gate that otherwise passed, 6d52ecac 2026-12-13; with the 16 GB cards left it is skipped, its line says why)
: > "$WORK/hostmem.up"
while read -r h m_; do [ -f "$WORK/lost-$(echo "$h" | tr -c 'a-zA-Z0-9\n' _)" ] || echo "$h $m_" >> "$WORK/hostmem.up"; done < "$WORK/hostmem" 2>/dev/null
lostbig=$(cmp -s "$WORK/hostmem" "$WORK/hostmem.up" 2>/dev/null || echo " - a larger one was lost mid-run")
maxmem=$(awk '$2 == 0 { u = 1 } $2 > m { m = $2 } END { print u ? 0 : m + 0 }' "$WORK/hostmem.up" 2>/dev/null)
: > "$WORK/skipped"
if [ "${maxmem:-0}" -gt 0 ]; then
    awk -v m="$maxmem" '$2 > m' "$WORK/queue" > "$WORK/skipped"
    awk -v m="$maxmem" '!($2 > m)' "$WORK/queue" > "$WORK/queue.t" && mv "$WORK/queue.t" "$WORK/queue"
fi
left=$(wc -l < "$WORK/queue")
tline gate all "$T0" "$T1" "$(grep -c '|FAIL|' "$WORK/results")" "$left jobs no host could run"

# ---- each rented pod's cost and traffic (its rate over its time up, its interfaces' bytes from /proc/net/dev), in the
# summary and PODS/usage.log ("EPOCH NAME RATE SECONDS GB_IN GB_OUT COST"): what a gate costs, and the job-type traffic
# estimates of the vast ranking measured ----
for n in $PENDING; do [ -e "$RT/$n.ok" ] || [ -e "$RT/$n.fail" ] || rentkill "$n"; done   # (a rent still running at the end: stopped; podsdown terminates its name)
for n in $PENDING; do [ -s "$RT/$n.ok" ] || continue; IFS='|' read -r r1 r2 r3 b1 b2 b3 b4 < "$RT/$n.ok"; unset IFS
    PODRATES="$PODRATES $r1|$r2|$r3" PODBOOT="$PODBOOT $b1|$b2|$b3|$b4"; done   # (the pods that came up after the start)
for n in $AUTOPODS; do podusage1 "$n"; done
[ -s "$WORK/podusage" ] && [ -w "$PODS" ] && awk -v e="$(date +%s)" '{ print e, $0 }' "$WORK/podusage" >> "$PODS/usage.log"

# ---- the summary ----
{
    echo "intgate $RUNID: nwc $FULL, mcc $MCCID, hosts $HOSTS"
    [ -z "$EXCL" ] || echo "left out (-x): $EXCL"
    [ "$SEL" = all ] || echo "only (-j): $SEL"
    echo
    printf '%-26s %-12s %-4s %6s %6s  %s\n' job host res wall pred detail
    sort -t'|' -k4,4nr "$WORK/results" | awk -F'|' '{ printf "%-26s %-12s %-4s %6s %6s  %s\n", $1, $2, $3, $4, $5, substr($6, 1, 140) }'
    awk -v m="${maxmem:-0}" -v l="$lostbig" '{ printf "skipped (%s GB; the largest GPU still up has %s%s): %s\n", $2, m, l, $3 }' "$WORK/skipped"
    awk -F'|' '{ print }' "$WORK/queue" | sed 's/^/not run (no host for it): /; / acc:/s/$/ (acc on a pod needs the HF refs: REFSOK='"$REFSOK"', and refs.sh on the pod)/'
    echo
    [ -s "$WORK/podusage" ] && { awk '{ printf "pod %-14s $%.3f/h %5d s up, %.2f GB in, %.2f GB out: $%.4f\n", $1, $2, $3, $4, $5, $6; c += $6; g += $4 }
        END { printf "pods: $%.4f, %.2f GB pulled\n\n", c, g }' "$WORK/podusage"; }
    printf '%-12s %6s %5s %6s\n' host busy jobs idle
    awk -F'|' -v T="$((T1 - T0))" '$3 != "" && $1 != "prep" { b[$2] += $4; n[$2]++ } END { for (h in b) printf "%-12s %6d %5d %6d\n", h, b[h], n[h], T - b[h] }' "$WORK/results" | sort
    # (failed: every job whose result is not OK or KNOWN - a status this script did not mean to write fails the gate,
    # never passes it)
    fails=$(awk -F'|' '$3 != "OK" && $3 != "KNOWN" && !($1 == "prep" && $3 == "GONE")' "$WORK/results" | wc -l)
    echo
    # (where the gate's wall went: renting and booting pods (before T0), prep until the first job, jobs from the first
    # start to the last end, and the tail to here - a gate is billed on every pod for all of it)
    echo "$PODBOOT" | tr ' ' '\n' | awk -F'|' 'NF == 4 { printf "pod %-14s rent wait %4d s, boot %4d s\n", $1, $3 - $2, $4 - $3 }'
    awk -F'|' -v TS="$TS" -v T0="$T0" -v now="$(date +%s)" 'FNR == NR { if ($1 != "prep") j[$1] = 1; next }
        ($1 in j) && $3 ~ /^[0-9]+$/ { if ($2 != "cpu" && (!f || $3 < f)) f = $3; if (!c || $3 < c) c = $3; if ($4 > l) l = $4 }
        END { if (!f) f = c; if (!f) { f = now; l = now }   # (the first GPU job: the cpu host starts at once)
              printf "wall split: rent+boot %d s, prep to the first GPU job %d s, jobs %d s, tail %d s\n", T0 - TS, f - T0, l - f, now - l }' \
        "$WORK/results" "$TL"
    echo "wall $((T1 - T0)) s ($(( (T1 - T0 + 30) / 60 )) min), $(awk -F'|' '{ s += $4 } END { print s + 0 }' "$WORK/results") s of jobs; $fails failed$(k=$(grep -c '|KNOWN|' "$WORK/results"); [ "$k" = 0 ] || echo " ($k more known failures)"), $left not run: $( [ "$fails" = 0 ] && [ "$left" = 0 ] && echo PASS || echo FAIL)"
} > "$WORK/summary.txt"
cat "$WORK/summary.txt"
ok=0; [ "$fails" = 0 ] && [ "$left" = 0 ] && ok=1
# a passing full run's tree and mcc, for warmmain.sh and gateq.sh (what a gate covered needs no second one)
[ $ok = 1 ] && [ "$SEL" = all ] && [ -d "$(dirname "$WARM")" ] && echo "$(git -C "$REPO" rev-parse "$FULL^{tree}") $FULL $RUNID $MCCID" >> "$WARM.gated"

# the measured times, for the next run's order (appended: the newest line of a job counts)
if [ -d "$(dirname "$WARM")" ]; then
    cat "$TL" >> "$WARM.times" && tail -n 5000 "$WARM.times" > "$WARM.times.t" && mv "$WARM.times.t" "$WARM.times"
fi

# ---- a passing run's cache becomes the warm cache (remote hosts' new files pulled in first) ----
# (not over a newer one: when the warm cache's commit already contains this run's, an older warmmain that finished late
# would put the cache back a step; several agents queue warmmains as main moves)
newer() { w=$(cut -d- -f1 "$WARM/.warm-id" 2>/dev/null); [ -n "$w" ] && [ "$w" != "$S8" ] &&
    wf=$(git -C "$REPO" rev-parse -q --verify "$w^{commit}" 2>/dev/null) && git -C "$REPO" merge-base --is-ancestor "$FULL" "$wf"; }
if [ $UPDATE != 0 ] && newer; then
    echo "intgate: warm cache kept: it is from $(cat "$WARM/.warm-id"), which already contains $S8"; UPDATE=0
fi
if { [ $ok = 1 ] && [ $UPDATE = 1 ]; } || [ $UPDATE = 2 ]; then
    t0=$(date +%s)
    mkdir -p "$WORK/cache"
    for h in $HOSTS; do collect1 "$h"; done
    find "$WORK/cache" \( -name '*.lock' -o -name '*.tmp' -o -name '.seeded' -o -name '.warm-id' \) -type f -delete 2>/dev/null
    # merged into it in place, not swapped for it: entries it lacks or holds older are linked in, and nothing it has newer
    # is replaced - scripts/tunewarm.sh tunes into it meanwhile (a swap lost the picks written after this run seeded, and
    # those written into the old directory during the swap). The drivers' caches are copies (the driver rewrites its files
    # in place). Only entries older than two weeks are deleted, where they are
    mkdir -p "$WARM"
    for d in mcudahw/driver mcudahw-ptxas/driver; do
        [ -d "$WORK/cache/$d" ] && mkdir -p "$WARM/$d" && cp -au "$WORK/cache/$d/." "$WARM/$d/" && rm -rf "${WORK:?}/cache/$d"
    done
    # (what this run added - newer than its seed - copied in, an entry WARM holds newer kept: hard links cannot cross into
    # WARM from a snapshot of it, and linking every entry back walked the whole cache again; no du of 53 GB either)
    nf=0
    if [ -f "$WORK/seed.mark" ]; then
        (cd "$WORK/cache" && find . -type f -newer "$WORK/seed.mark" ! -name '*.lock' ! -name '*.tmp' -print > "$WORK/new-entries")
        nf=$(wc -l < "$WORK/new-entries")
        [ "$nf" = 0 ] || (cd "$WORK/cache" && tar -cf - -T "$WORK/new-entries") | tar -C "$WARM" --keep-newer-files -xf - 2>/dev/null
    else cp -alu --remove-destination "$WORK/cache/." "$WARM/" 2>/dev/null; nf=all; fi
    find "$WARM" -type f -mtime +14 ! -path '*/driver/*' ! -name '*.lock' -delete 2>/dev/null
    echo "$RUNID" > "$WARM/.warm-id.t" && mv "$WARM/.warm-id.t" "$WARM/.warm-id"
    t1=$(date +%s); tline "update warm cache" local "$t0" "$t1" 0 "$WARM: $nf new entries"
    echo "intgate: warm cache $WARM updated ($nf new entries, $((t1 - t0)) s)"
    # ... and the public one (dl.ash2txt.org, mcc-MCCREV, scripts/warmash.sh seed: its leak check refuses a bundle with a path,
    # host, user or IP): what this run added, one bundle the next gates' pods pull; in the background, the verdict waits for
    # none of it. ASHSEED=0: not
    if [ "${ASHSEED:-1}" = 1 ] && [ -n "$MCCREV" ] && [ -f "$WORK/seed.mark" ] && [ -r "${ASH:-/data/recon/p1756/ash.sh}" ]; then
        setsid sh -c "sh '$here/scripts/warmash.sh' mcc 'mcc-$MCCREV' '$MCCDIR'; sh '$here/scripts/warmash.sh' seed 'mcc-$MCCREV' '$WORK/cache' '$WORK/seed.mark'" > "$WORK/ashseed.log" 2>&1 < /dev/null &
        echo "intgate: its new entries go to $ASHURL/mcc-$MCCREV in the background ($WORK/ashseed.log)"
    fi
fi
[ $ok = 1 ]
