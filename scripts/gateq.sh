#!/bin/sh
# scripts/gateq.sh: the gate queue. On a machine whose GPUs several agents gate on at once (forlindesk2), intgate.sh hands
# a gate on this machine's own hosts (gpuN, cpu) to the queue instead of running it: one runner takes the queued gates
# that share a compiler (their job selections merged: the union, the exclusions any makes; on the queue's hosts), first
# come first served (warm runs, -U, last), merges their commits onto origin/main, and gates the merge once;
# when that fails with more than one commit in it, it gates each half again (bisection) until each commit has a verdict of
# its own. Nine gates waiting on two GPUs (each building, seeding and taking the hosts in turn while the GPUs sat idle) become
# one gate run after another.
#
#   intgate.sh ARGS          (as before: queued unless a host is a pod or ssh host, or -n, or GATEQ=0 / INTGATE_DIRECT=1)
#   scripts/gateq.sh submit ARGS   the same, directly;   scripts/gateq.sh list   the queue and the running batch
#   GATEQ_FRONT=1: the request goes ahead of every other (with those that share its options, as a batch) - one-shot, for
#            a fix to the gate itself, when main's gate fails every request (2026-12-11: mkcheck's cross-device link). Not
#            for ordinary changes.
#   --land (first; or GATEQ_LAND=1): a merge queue - when the gate passes, the queue pushes the commit to main itself:
#            main unchanged and the whole batch landing: the gated commit, exactly what passed; else the landing commits
#            merged onto the newest main, pushed unless a file they change is one main changed since (or a batch-mate
#            not landing changed), in which case they are gated again on the newest main (twice at most). Then warmmain
#            for a main the gate did not warm. (Branches passed, main moved before their authors pushed, and they queued
#            again: mlp, tunechk, prec8.)
#
# The waiting intgate prints the queue, then the gate's own output as it runs, and exits as the gate did for its commit:
# 0 pass, 1 fail. A commit already contained in a queued newer one is gated with it (a branch pushed twice gates once).
# A gate whose waiters are all gone (killed, cancelled) is stopped. A merge whose tree a full gate already passed
# (WARM.gated) passes without running. One commit alone is gated as it is (not merged); a batch is main + each commit, in
# the order they came. Env: GATEQ (the queue's directory, default /data/nwc-gateq), GATEQ_MAX (commits in a batch, 6),
# GATEQ_REPO (the runner's clone, GATEQ/repo; its origin is fetched for main). GATEQ/pods: the pod:auto hosts each
# gate adds (a number, default 0). GATEQ/gpus: the local GPUs gates may use (default: those asked for). GATEQ_PIN=1: the
# runner keeps its own script (else it restarts with main's when that changed: testing a branch's gateq.sh, pin it).
# The queue's GPUs: their lock is /tmp/intgate-q-gpuN.lock (scripts/intgate.sh), and the old one, /tmp/intgate-gpuN.lock,
# is held for good (hold: a process per GPU while GATEQ/gpus lists it), so an older or foreign intgate.sh, which knows only
# the old lock and no queue, finds the GPU busy instead of gating on it outside the queue.
#   gateq.sh hold            start those holders (submit, run and intgate.sh do)
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
Q=${GATEQ:-/data/nwc-gateq}
MAXB=${GATEQ_MAX:-6}
QR=${GATEQ_REPO:-$Q/repo}
# (the pod backend of the gates' pod:auto hosts: GATEQ/podsdir names its PODS directory - /data/nwc-vast, the vast.ai one,
# scripts/vast/; else RunPod's, /data/nwc-pods. How many: GATEQ/pods, 0 for none)
[ -s "$Q/podsdir" ] && PODS=$(cat "$Q/podsdir") && export PODS
WARMG=${INTGATE_WARM:-/data/nwc-warm}.gated
ONMAIN= MMAIN=   # (mccmain's; parse reads them, also before any mccmain: set -u)

log() { echo "gateq $(date +%H:%M:%S): $*"; }
queued() { [ -n "$(ls -A "$Q/req" 2>/dev/null)" ]; }   # (a gate queued or running)
live() { queued && ! flock -n "$Q/runner.lock" true 2>/dev/null; }   # (and a runner gating: a holder holds gpu0 for nothing else)

# ---- hold: the old lock of each queue GPU held while a gate is queued or running (see above). Not while a run of an
# older intgate.sh owns it (a holder taking it between that run's jobs would stall it): tried again at the next call ----
hold() {
    [ -w "$Q" ] || return 0
    (
        flock -w 30 7 || exit 0
        for g in $(cat "$Q/gpus" 2>/dev/null); do
            p=$(cat "$Q/hold-$g" 2>/dev/null)
            if [ -n "$p" ] && grep -qs gateq-hold "/proc/$p/cmdline"; then
                # (a holder from before gpu sharing - flock's, held for good - started by an old checkout's submit: its
                # process group stopped once the queue is empty, so gpu0 goes back to the agents)
                [ "$(tr '\0' '\n' < "/proc/$p/cmdline" | head -1)" = flock ] && ! queued && kill -TERM "-$p" 2>/dev/null
                continue
            fi
            L=${GPURUN_DIR:-/tmp}/intgate-$g.lock
            o=$(cat "$L.owner" 2>/dev/null)
            case $o in
            ""|"the gate queue"*) ;;
            gateq-*)   # (a runner's reservation: its gates use the old lock until it runs a gateq.sh that has hold)
                s=$(tr '\0' '\n' < "/proc/${o#gateq-}/cmdline" 2>/dev/null | sed -n 2p)
                [ -n "$s" ] && ! grep -qs '^hold()' "$s" && continue ;;
            *) grep -qs intgate "/proc/${o##*-}/cmdline" && continue ;;
            esac
            # (the holder waits for gpu0's agent jobs - stopping one past its cap - and holds the lock while a gate is queued)
            queued || continue
            # (gateq-hold: its name for an older checkout's hold(), which then starts none of its own)
            nohup setsid sh "$0" holder "$L" "$g" gateq-hold < /dev/null > /dev/null 2>&1 7>&- 8>&- 9>&- &
            echo $! > "$Q/hold-$g"
        done
    ) 7> "$Q/hold.lock"
}

# holder LOCK GPU: the holder's process. It takes LOCK (-x) once the jobs on it are done - agents' scripts/gpurun.sh jobs,
# which take no queue GPU while a request is queued, so a gate waits only for those already running - stopping each one
# past GATEQ_GPU0_CAP seconds (1800) from its start (its process group, recorded in /tmp/gpurun-jobs/gpuN-PGID; .killed
# tells its gpurun why); then holds LOCK until the queue has been empty for 30 s, and gives the GPU back to the agents
holder() {
    L=$1 g=$2 cap=${GATEQ_GPU0_CAP:-1800} n=${2#gpu} JD=${GPURUN_DIR:-/tmp}/gpurun-jobs
    exec 8> "$L"
    until flock -x -n 8; do
        live || exit 0
        now=$(date +%s)
        for j in $(ls "$JD" 2>/dev/null | grep "^gpu$n-[0-9]*$"); do
            pg=${j##*-}; read -r js _ < "$JD/$j" 2>/dev/null || continue
            [ $((now - ${js:-now})) -ge "$cap" ] && [ ! -f "$JD/$j.killed" ] && kill -0 "-$pg" 2>/dev/null || continue
            echo "at $(date +%H:%M:%S), after $((now - js)) s" > "$JD/$j.killed"
            kill -TERM "-$pg" 2>/dev/null
            ( sleep 30; kill -KILL "-$pg" 2>/dev/null ) &
        done
        sleep 5
    done
    echo "the gate queue ($g: gate from a checkout merged with origin/main)" > "$L.owner"
    e=0
    while grep -qsw "$g" "$Q/gpus" && [ $e -lt 3 ]; do live && e=0 || e=$((e + 1)); sleep 10; done
    : > "$L.owner"
}
# held: wait until each queue GPU's holder has its lock (the jobs on it done), before a batch's gate takes it
held() {
    s=$(date +%s) said=
    for g in $(cat "$Q/gpus" 2>/dev/null); do
        until p=$(cat "$Q/hold-$g" 2>/dev/null) && grep -qs gateq "/proc/$p/cmdline" && case $(cat "${GPURUN_DIR:-/tmp}/intgate-$g.lock.owner" 2>/dev/null) in "the gate queue"*) true ;; *) false ;; esac; do
            queued || return 0
            [ -n "$said" ] || { log "waiting for the agents' jobs on $g (sh scripts/gpuq.sh)"; said=1; }
            sleep 5; hold
        done
    done
    [ -z "$said" ] || log "the queue's GPUs held after $(($(date +%s) - s)) s"
}

# ---- submit ARGS: queue a gate, wait for its verdict ----
submit() {
    SHA= MCC=${NWC_MCC:-$HOME/.local/mcc/mcc} WORK= REPO=$here key= args= land=${GATEQ_LAND:-0}
    [ "${1:-}" = --land ] && { land=1; shift; }
    OPTIND=1
    while getopts s:m:w:W:c:p:t:j:x:M:r:nNUPVh o; do
        case $o in
        s) SHA=$OPTARG ;; m) MCC=$OPTARG ;; w) WORK=$OPTARG ;; r) REPO=$OPTARG ;;
        M) case $OPTARG in rev:*) key="$key -M $OPTARG" args="$args -M $OPTARG"; continue ;; esac
           d=$(cd "$OPTARG" && pwd) || exit 2
           # (the same microc revision from any checkout batches together; one with local changes only with itself)
           if [ -z "$(git -C "$d" status --porcelain -uno 2>/dev/null)" ]; then key="$key -M rev:$(git -C "$d" rev-parse HEAD)"; else key="$key -M $d"; fi
           args="$args -M $d" ;;
        W|c|p|t|j|x) key="$key -$o $OPTARG" args="$args -$o $OPTARG" ;;
        N|U|P|V) key="$key -$o" args="$args -$o" ;;
        *) exit 2 ;;
        esac
    done
    shift $((OPTIND - 1))
    hosts=$*
    [ -n "$SHA" ] && [ -n "$hosts" ] || exit 2
    REPO=$(cd "$REPO" && pwd) || exit 2
    case $SHA in
    HEAD*|@*) FULL=$(git -C "$REPO" rev-parse -q --verify "$SHA^{commit}") ;;
    *[!0-9a-f]*) timeout 120 git -C "$REPO" fetch -q origin "$SHA" && FULL=$(git -C "$REPO" rev-parse FETCH_HEAD) ;;
    *) FULL=$(git -C "$REPO" rev-parse -q --verify "$SHA^{commit}" 2>/dev/null) ||
           { timeout 120 git -C "$REPO" fetch -q origin "$SHA" 2>/dev/null; FULL=$(git -C "$REPO" rev-parse -q --verify "$SHA^{commit}"); } ;;
    esac
    [ -n "${FULL:-}" ] || { echo "intgate: no commit $SHA in $REPO" >&2; exit 2; }
    MCC=$(readlink -f "$MCC")
    [ -x "$MCC" ] || { echo "intgate: no mcc at $MCC" >&2; exit 2; }
    key="-m $MCC$key :: $hosts" args="-m $MCC$args"
    mkdir -p "$Q/req" "$Q/res" "$Q/log" || exit 2
    # (the same commit, options and hosts already queued - its waiter gone, e.g. a reboot, and this a resubmit: wait on that
    # request instead of queuing it twice)
    id=
    for r in $(ls "$Q/req" 2>/dev/null); do
        [ "$(field sha "$r")" = "$FULL" ] && [ "$(field key "$r")" = "$key" ] && [ "$(field land "$r")" = "$land" ] && { id=$r; break; }
    done
    if [ -n "$id" ]; then log "$(echo "$FULL" | cut -c1-8) already queued as $id: waiting on it"
    else
        id=$(date +%s)-$$
        printf 'sha %s\nrepo %s\nkey %s\nargs %s\nhosts %s\nwork %s\nland %s\nfront %s\n' "$FULL" "$REPO" "$key" "$args" "$hosts" "$WORK" "$land" "${GATEQ_FRONT:-0}" > "$Q/req/.$id"
        mv "$Q/req/.$id" "$Q/req/$id"
    fi
    tp=
    # (a waiter killed by the host shutting down leaves its request queued: the runner after the reboot gates it again,
    # and a resubmit waits on it; any other kill withdraws it)
    trap 'case $(systemctl is-system-running 2>/dev/null) in stopping) ;; *) rm -f "$Q/req/$id" ;; esac
          [ -n "$tp" ] && kill $tp 2>/dev/null; exit 130' INT TERM HUP
    n=$(ls "$Q/req" | wc -l)
    log "$(echo "$FULL" | cut -c1-8) queued as $id ($((n - 1)) ahead or alongside; scripts/gateq.sh list)"
    shown=
    while [ ! -f "$Q/res/$id" ]; do
        # a runner when there is none (it runs detached: one waiter going away does not stop the others' gate)
        # (from a copy: a checkout updated under a running sh script breaks it)
        if flock -n "$Q/runner.lock" true 2>/dev/null && cp "$0" "$Q/intgate-queue-$$.sh"; then
            setsid sh "$Q/intgate-queue-$$.sh" run >> "$Q/log/runner.log" 2>&1 < /dev/null &
        fi
        if [ -f "$Q/run/$id" ] && { read -r lg < "$Q/run/$id"; [ "$lg" != "$shown" ]; }; then
            [ -n "$tp" ] && kill $tp 2>/dev/null
            log "gating now: $(sed -n 2p "$Q/run/$id")"
            tail -n +1 -f "$lg" 2>/dev/null & tp=$!
            shown=$lg
        fi
        sleep 5
    done
    sleep 1; [ -n "$tp" ] && kill $tp 2>/dev/null
    read -r v rest < "$Q/res/$id"
    log "$(echo "$FULL" | cut -c1-8): $v $rest"
    rm -f "$Q/res/$id" "$Q/run/$id"
    [ "$v" = PASS ]
}

# ---- run: the runner (one at a time): batches until the queue is empty ----
field() { sed -n "s/^$1 //p" "$Q/req/$2" 2>/dev/null; }
verdict() {   # ID PASS|FAIL NOTE
    [ -f "$Q/req/$1" ] || return 0
    echo "$2 $3" > "$Q/res/.$1" && mv "$Q/res/.$1" "$Q/res/$1"
    rm -f "$Q/req/$1"
}
# podsweep: terminate the gate pods (nwc-gate<pid>-<n>, scripts/intgate.sh pod:auto) whose gate process is gone - one
# stopped or killed before its trap could (PODS: deploy.sh's directory; status.sh lists the pods)
podsweep() {
    P=${PODS:-/data/nwc-pods}
    [ -r "$P/sweep.sh" ] && sh "$P/sweep.sh" 2>&1 | while read -r l; do log "$l"; done   # (vast: every unowned instance)
    [ -r "$P/status.sh" ] || return 0
    sh "$P/status.sh" 2>/dev/null | awk -F'\t' '$1 ~ /^nwc-gate[0-9]+-[0-9]+$/ { print $1 }' | while read -r n; do
        g=${n#nwc-gate}; g=${g%-*}
        kill -0 "$g" 2>/dev/null && continue
        # (a pod in the warm pool - its reaper ends it - or claimed by a later gate, PODS/NAME/owner that gate's pid: not an
        # orphan. Both pools of 2026-12-14 06:2x were terminated here once their first gate exited)
        [ -e "$P/warm/${n#nwc-}" ] && continue
        o=$(cat "$P/${n#nwc-}/owner" 2>/dev/null); [ -n "$o" ] && kill -0 "$o" 2>/dev/null && continue
        sh "$P/terminate.sh" "${n#nwc-}" > /dev/null 2>&1 && log "pod $n terminated: its gate (pid $g) is gone"
    done
}
alive() { for i in "$@"; do [ -f "$Q/req/$i" ] && return 0; done; return 1; }
# precheck BASE COMMIT MCC: scripts/drycheck.sh (main's, BASE's) on COMMIT's tree, built in GATEQ/pre: every kernel of the GPU
# suites and the smokes dry-compiled on the CPU (minutes, the warm cache) before a gate takes gpu0 and rents pods. 0: they
# compile (or no drycheck.sh, or no mcc to build with); 1: some do not (PREW: the first lines). Opt-in (GATEQ_PRECHECK=1 or a
# file GATEQ/precheck): it runs before the gate, serially, and under the host's load (~117) took 1417 s, more than a whole
# gate, and with no pods rented it saves no money - off until it runs alongside the gate's build and aborts it
precheck() {
    PREW=
    { [ "${GATEQ_PRECHECK:-0}" = 1 ] || [ -e "$Q/precheck" ]; } && [ -x "$3" ] || return 0
    pd=$Q/pre
    rm -rf "$pd" && mkdir -p "$pd/src" || return 0
    git -C "$QR" show "$1:scripts/drycheck.sh" > "$pd/drycheck.sh" 2>/dev/null && [ -s "$pd/drycheck.sh" ] || return 0
    git -C "$QR" archive "$2" | tar -x -C "$pd/src" || return 0
    sh "$pd/drycheck.sh" "$pd/src" "$3" "$pd/out" > "$pd/precheck.log" 2>&1; prc=$?
    log "precheck $(echo "$2" | cut -c1-8): $(grep '^drycheck:' "$pd/precheck.log" | tr '\n' ' ')"
    [ $prc = 1 ] || return 0   # (2: it could not build or run - the gate finds out why)
    mkdir -p "$Q/log/pre" && cp "$pd/precheck.log" "$Q/log/pre/$(date +%m%d%H%M%S)-$(echo "$2" | cut -c1-8).log"
    PREW="$(sed -n '/do not compile/,$p' "$pd/precheck.log" | head -4 | tr '\n' ' ' | cut -c1-400) ($Q/log/pre)"
    return 1
}
# (a gate whose jobs had no host is tried again while this says so: INFRA_KEY its IDs, infra_n its tries, infra_t0 the first)
infra_more() {
    [ "${infra_key:-}" = "$1" ] || { infra_key=$1 infra_n=0 infra_t0=$(date +%s); }
    infra_n=$((infra_n + 1)); [ $(($(date +%s) - infra_t0)) -lt "${GATEQ_INFRA_S:-10800}" ]
}
gate() {   # ID...: gate them as one, bisecting a failure
    set -- $(for i in "$@"; do [ -f "$Q/req/$i" ] && echo "$i"; done)
    [ $# -gt 0 ] || return 0
    mccmain; a=$(bargs "$@") w=$(field work "$1")
    # extra hosts: GATEQ/pods holds how many pod:auto hosts each gate adds to the local ones (rented at its start within the
    # spend cap, else it runs without them; terminated at its end: intgate.sh's pod:auto). Pods compile cold, so a pod
    # pays off on the smokes and modes; 0 or no file: none
    np=$(cat "$Q/pods" 2>/dev/null | tr -cd 0-9); np=${np:-0}
    # the hosts: the queue's, whatever a request asked for (so requests differing only in hosts batch together) - GATEQ/gpus,
    # the local GPUs the gates use (e.g. "gpu0": the other is the agents' own, so a gate never waits behind their timing
    # runs; a night's gate waited 20 min for gpu0 and never got gpu1; no file: every GPU the batch's requests named), and cpu
    if [ -f "$Q/gpus" ]; then h=$(cat "$Q/gpus")
    else h=$(for i in "$@"; do field hosts "$i"; done | tr ' ' '\n' | grep '^gpu' | sort -u | tr '\n' ' ')
    fi
    # (a GPU reserved for someone, GATEQ/reserve-gpuN - gpu1, mega's since 2026-12-11 - never, whatever was asked)
    h=$(for x in $h; do [ -s "$Q/reserve-$x" ] || echo "$x"; done)
    h=$(echo $h)
    if [ -z "$h" ] && [ "$np" -gt 0 ]; then
        # (no GPU of this machine for gates - both are mega's and recon's since 2026-12-11 - so every job, the CPU suite
        # too, runs on rented instances: GATEQ/pods of them, the first big enough for a job over 16 GB (pod:auto=big,
        # dinovol_vit's 24 GB train); a gate of a few jobs (-j: a bisection's halves) one. scripts/intgate.sh rents them,
        # waits up to 30 min for one, and then borrows gpu0 once)
        case " $a " in *" -j "*) np=1 ;; esac
        # (the big pod - a 5090 or PRO 6000, for dinovol_vit's 24 GB smoke alone - only with GATEQ/bigpod: without it that job
        # is skipped and listed, as CLAUDE.md has it, and every pod is a cheap 16 GB card. A PRO 6000 at $0.64/h sat at 0%
        # most of a gate for one 17 s smoke, 2026-12-13; no 24 GB card fits a 24 GB job)
        h=pod:auto; [ -s "$Q/bigpod" ] && h=pod:auto=big; np=$((np - 1))
        case " $a " in *" -j "*) h=pod:auto ;; esac
        while [ "$np" -gt 0 ]; do h="$h pod:auto" np=$((np - 1)); done
        # (and this machine's cpu host, CPU only, for the cpu and microc jobs - scripts/intgate.sh pins them to it: the
        # pods' image has no gcc for lint (its gcc is mcc) and no microc checkout, and the two had gone unrun, 2026-12-11)
        h="$h cpu"
    else
        h="$h cpu"
        # (not for a gate of a few jobs, -j: a bisection's 1-job half rented two pods, and the 5-min spend ledger then
        # refused the next full gate its pods)
        case " $a " in *" -j "*) np=0 ;; esac
        case " $h " in *" gpu"*) while [ "$np" -gt 0 ]; do h="$h pod:auto" np=$((np - 1)); done ;; esac
    fi
    timeout 300 git -C "$QR" fetch -q origin main || { log "fetch of main failed"; for i in "$@"; do verdict "$i" FAIL "the gate queue could not fetch origin/main"; done; return; }
    base=$(git -C "$QR" rev-parse FETCH_HEAD)
    for i in "$@"; do timeout 300 git -C "$QR" fetch -q "$(field repo "$i")" "$(field sha "$i")" || verdict "$i" FAIL "the gate queue could not fetch $(field sha "$i") from $(field repo "$i")"; done
    set -- $(for i in "$@"; do [ -f "$Q/req/$i" ] && echo "$i"; done)
    [ $# -gt 0 ] || return 0
    git -C "$QR" reset -q --hard && git -C "$QR" clean -qfdx
    # (a landing commit gated again, landtry: merged onto the newest main - alone it would be the same tree again, and its
    # verdict "passed a full gate already" without landing: 845a3730, 2026-12-11)
    if [ $# = 1 ] && [ -z "$(field landtry "$1")" ]; then
        M=$(field sha "$1") what="$(echo "$M" | cut -c1-8) alone"
        git -C "$QR" checkout -q --detach "$M"
    else
        git -C "$QR" checkout -q --detach "$base"
        set -- $(for i in "$@"; do
            s=$(field sha "$i")
            if git -C "$QR" -c user.name=gateq -c user.email=gateq@localhost merge -q --no-edit "$s" > /dev/null 2>&1; then echo "$i"
            else git -C "$QR" merge --abort 2>/dev/null; git -C "$QR" reset -q --hard
                 # (one that merges with main but not with a batch-mate waits for the next batch, once - the batch goes on
                 # without it; one that does not merge with main fails now)
                 if git -C "$QR" merge-tree --write-tree "$base" "$s" > /dev/null 2>&1 && [ -z "$(field deferred "$i")" ]; then
                     echo "deferred 1" >> "$Q/req/$i"
                     log "$(echo "$s" | cut -c1-8) conflicts with a batch-mate (not with main): left for the next batch" >&2
                 else verdict "$i" FAIL "does not merge with origin/main$([ -n "$(field deferred "$i")" ] && echo " and the commits queued before it, twice"): merge origin/main and gate again" >&2; fi
            fi
        done)
        [ $# -gt 0 ] || return 0
        M=$(git -C "$QR" rev-parse HEAD)
        what="main $(echo "$base" | cut -c1-8)"; for i in "$@"; do what="$what + $(field sha "$i" | cut -c1-8)"; done
    fi
    # (the CPU precheck of the merged tree: a kernel that does not compile fails here, before gpu0 and pods. A batch's
    # failure: each request merged onto main alone, prechecked - those failing fail, the rest gated on as a batch,
    # prechecked again)
    pm=$(echo " $a " | sed -n 's/.* -m \([^ ]*\) .*/\1/p')
    if ! precheck "$base" "$M" "$pm"; then
        if [ $# = 1 ]; then verdict "$1" FAIL "(as $what: the CPU precheck: $PREW)"; return; fi
        log "$what: the precheck failed: each alone"
        ok= bad=0
        for i in "$@"; do
            git -C "$QR" reset -q --hard && git -C "$QR" checkout -q --detach "$base" &&
                git -C "$QR" -c user.name=gateq -c user.email=gateq@localhost merge -q --no-edit "$(field sha "$i")" > /dev/null 2>&1 || { ok="$ok $i"; continue; }
            if precheck "$base" "$(git -C "$QR" rev-parse HEAD)" "$pm"; then ok="$ok $i"
            else verdict "$i" FAIL "(the CPU precheck, merged onto main $(echo "$base" | cut -c1-8) alone: $PREW)"; bad=$((bad + 1)); fi
        done
        [ -n "$ok" ] || return
        # (the reduced batch is prechecked again; when each passes alone the batch's failure is an interaction: its halves,
        # each prechecked, as a gate's failure bisects)
        if [ $bad -gt 0 ]; then gate $ok
        else
            set -- $ok
            n=$(($# / 2)) l= r= c=0
            for i in "$@"; do c=$((c + 1)); [ $c -le $n ] && l="$l $i" || r="$r $i"; done
            log "$what: each passes the precheck alone: its halves"
            gate $l
            gate $r
        fi
        return
    fi
    # (pods fetch the commit from GitHub: it goes up as gateq/<sha> - a batch's merge, or a commit only its requester's
    # checkout had - and the ref is deleted when the gate is done)
    pushed=
    case " $h " in *" pod:"*) timeout 120 git -C "$QR" push -q "${GATEQ_PUSH:-git@github.com:SuperOptimizer/nwc.git}" "$M:refs/heads/gateq/$(echo "$M" | cut -c1-12)" 2>/dev/null &&
        pushed=gateq/$(echo "$M" | cut -c1-12) || log "could not push $M to GitHub: its pods will fail prep" ;; esac
    mi=$(field args "$1" | sed -n 's/.*-m \([^ ]*\).*/\1/p'); mi=$(cksum < "$(readlink -f "$mi")" 2>/dev/null | cut -d' ' -f1)
    if awk -v t="$(git -C "$QR" rev-parse "$M^{tree}")" -v i="$mi" '$1 == t && $4 == i { f = 1 } END { exit !f }' "$WARMG" 2>/dev/null; then
        log "$what: its tree passed a full gate already (this mcc)"
        REGATE=
        landreq "$base" "$M" "$what (its tree passed a full gate already)" "$@"
        for i in "$@"; do [ "$(field land "$i")" = 1 ] || verdict "$i" PASS "(as $what: this tree passed a full gate already)"; done
        [ -z "$REGATE" ] || gate $REGATE
        return
    fi
    b=$(date +%m%d%H%M%S)-$$ lg=$Q/log/batch-$(date +%m%d%H%M%S)-$(echo "$M" | cut -c1-8).log
    [ $# = 1 ] && [ -n "$w" ] && wa="-w $w" || wa=
    for i in "$@"; do printf '%s\n%s\n' "$lg" "$what" > "$Q/run/$i"; done
    log "gate $what ($*): $lg"
    # (the gate's own scripts are main's, not the tested tree's: a commit gated alone that predates a gate change ran its old
    # intgate-host.sh, which waited an hour for gpu0's old lock - held by the queue since 777dcdf - f13b10e's, after 4 h queued)
    G=$Q/gatescripts
    rm -rf "$G.new" && mkdir -p "$G.new" && git -C "$QR" archive "$base" scripts | tar -x -C "$G.new" && rm -rf "$G" && mv "$G.new" "$G" ||
        { log "could not take main's gate scripts"; G=$QR; }
    INTGATE_DIRECT=1 GATEQ_OWNER=$RES setsid sh "$G/scripts/intgate.sh" -s "$M" -r "$QR" $a $wa $h > "$lg" 2>&1 < /dev/null &
    p=$!
    while kill -0 $p 2>/dev/null; do
        if ! alive "$@"; then log "every waiter of $what is gone: gate stopped"; kill -TERM -$p 2>/dev/null; fi
        sleep 10
    done
    wait $p; rc=$?
    [ -n "${pushed:-}" ] && timeout 120 git -C "$QR" push -q "${GATEQ_PUSH:-git@github.com:SuperOptimizer/nwc.git}" ":refs/heads/$pushed" 2>/dev/null; pushed=
    reserve
    for i in "$@"; do rm -f "$Q/run/$i"; done
    log "$what: exit $rc"
    if [ $rc = 0 ]; then
        REGATE=
        landreq "$base" "$M" "$what" "$@"
        for i in "$@"; do [ "$(field land "$i")" = 1 ] || verdict "$i" PASS "(as $what)"; done
        [ -z "$REGATE" ] || gate $REGATE
    elif grep -q '; 0 failed[^,]*, [1-9][0-9]* not run: FAIL' "$lg" && infra_more "$*"; then
        # (no job failed, some had no host - no pod rented, or every pod lost: the infrastructure's fault, not a commit's.
        # Gated again as it was, not bisected or failed: e42774b4's 7 commits got a false FAIL and went to halves,
        # 2026-12-14; four batches failed "0 failed, 38 not run" with no 5060 Ti on offer, 2026-12-15. After a backoff -
        # 2 min, then 2 more a try, at most 15 - for up to GATEQ_INFRA_S (3 h): then its verdict as before)
        d=$((120 * infra_n)); [ $d -gt 900 ] && d=900
        log "$what: no job failed, $(sed -n 's/.*, \([0-9]*\) not run: FAIL/\1/p' "$lg" | tail -1) had no host: infrastructure, gated again in $d s (try $infra_n)"
        sleep $d; gate "$@"
    elif [ $# = 1 ]; then verdict "$1" FAIL "(as $what; $lg)"
    else
        # bisect: each half alone (a commit the other half needs fails with it again, and is then gated alone)
        n=$(($# / 2)) l= r= c=0
        for i in "$@"; do c=$((c + 1)); [ $c -le $n ] && l="$l $i" || r="$r $i"; done
        log "$what failed: gating the halves"
        gate $l
        gate $r
    fi
}
# ---- landing (submit --land): BASE M WHAT ID...: a passing gate's landing commits pushed to main (see the top);
# verdicts for them, or REGATE: those to gate again on the newest main ----
lfiles() { git -C "$QR" diff --name-only "$1" "$2" 2>/dev/null | sort -u; }
landreq() {
    b=$1 m=$2 wh=$3; shift 3
    L= N= ls_= ns_=
    for i in "$@"; do
        if [ "$(field land "$i")" = 1 ]; then L="$L $i" ls_="$ls_ $(field sha "$i")"; else N="$N $i" ns_="$ns_ $(field sha "$i")"; fi
    done
    [ -n "$L" ] || return 0
    pu=${GATEQ_PUSH:-git@github.com:SuperOptimizer/nwc.git}
    for try in 1 2 3; do
        timeout 120 git -C "$QR" fetch -q origin main || { for i in $L; do verdict "$i" PASS "(as $wh; not landed: could not fetch main)"; done; return; }
        nm=$(git -C "$QR" rev-parse FETCH_HEAD)
        tb=$b; [ $# = 1 ] && tb=$(git -C "$QR" merge-base "$m" "$nm")   # (a commit gated alone: the main it contains)
        if [ -z "$N" ] && git -C "$QR" merge-base --is-ancestor "$nm" "$m"; then
            P=$m how="the gated commit"
        else
            # the files main changed since the tested tree's, and those of batch-mates not landing, against the landing ones'
            { lfiles "$tb" "$nm"; for x in $ns_; do lfiles "$(git -C "$QR" merge-base "$tb" "$x")" "$x"; done; } | sort -u > "$Q/land.other"
            c=$(for x in $ls_; do lfiles "$(git -C "$QR" merge-base "$tb" "$x")" "$x"; done | sort -u | grep -Fx -f "$Q/land.other")
            if [ -n "$c" ]; then
                log "$wh: main moved (or a batch-mate stays out) and touches $(echo "$c" | head -3 | tr '\n' ' '): gating the landing commits again"
                for i in $L; do
                    t=$(field landtry "$i"); t=${t:-0}
                    if [ "$t" -ge 2 ]; then verdict "$i" PASS "(as $wh; not landed: main kept changing the same files - merge origin/main and push)"
                    else echo "landtry $((t + 1))" >> "$Q/req/$i"; REGATE="$REGATE $i"; fi
                done
                return
            fi
            git -C "$QR" reset -q --hard && git -C "$QR" checkout -q --detach "$nm" || return
            ok=1
            for x in $ls_; do
                git -C "$QR" -c user.name=gateq -c user.email=gateq@localhost merge -q --no-edit -m "gateq: land $(echo "$x" | cut -c1-8) (gated as $wh)" "$x" > /dev/null 2>&1 ||
                    { git -C "$QR" merge --abort 2>/dev/null; ok=0; break; }
            done
            if [ $ok = 0 ]; then for i in $L; do verdict "$i" PASS "(as $wh; not landed: does not merge with main now - merge origin/main and gate again)"; done; return; fi
            P=$(git -C "$QR" rev-parse HEAD) how="merged onto main $(echo "$nm" | cut -c1-8) (no file in common with what changed)"
        fi
        if timeout 120 git -C "$QR" push -q "$pu" "$P:refs/heads/main" 2>/dev/null; then
            log "$wh: landed on main as $(echo "$P" | cut -c1-8): $how"
            for i in $L; do verdict "$i" PASS "(as $wh; landed on main as $(echo "$P" | cut -c1-8): $how)"; done
            # (the kernels the gate's pods compiled went to HF (hfcache put, mcc-REV): pulled into the warm cache here, on the
            # CPU - they are main's warm fill. warmmain only while the queue gates on local GPUs, which warm the cache
            # themselves: behind the branch gates a warm run of a superseded main was never run, and with mains landing all
            # day /data/nwc-warm stopped filling, 2026-12-11)
            hfwarm
            [ "$P" = "$m" ] || [ ! -s "$Q/gpus" ] || warm "$(field args "$(echo $L | cut -d' ' -f1)")"
            return
        fi
        log "$wh: the push to main was refused (main moved): trying again"
    done
    for i in $L; do verdict "$i" PASS "(as $wh; not landed: main kept moving - merge origin/main and push)"; done
}
hfwarm() {   # the HF kernel cache of main's compiler (README's mcc rev) into the warm cache: only bundles not had yet
    W=${INTGATE_WARM:-/data/nwc-warm} hc=${HFCACHE-verditelabs/nwc-warm} tok=${HF_TOKEN_FILE:-$HOME/huggingface}
    [ -n "$hc" ] && [ -r "$tok" ] && [ -d "$W" ] || return 0
    rv=$(git -C "$QR" show "${P:-FETCH_HEAD}:README.md" 2>/dev/null | sed -n 's/.*tested with mcc \([0-9a-f]\{7\}\).*/\1/p' | head -1)
    [ -n "$rv" ] || return 0
    ( exec 9>&-; exec 7> "$Q/hfwarm.lock"; flock -n 7 || exit 0
      h=$(mktemp) && chmod 600 "$h" && { printf 'Authorization: Bearer '; tr -d ' \n' < "$tok"; echo; } > "$h" &&
      echo "$(date '+%m-%d %H:%M:%S') mcc-$rv: $(HF_HDR=$h nice -n 19 sh "$here/scripts/hfcache.sh" get "$hc" "mcc-$rv" "$W" 2>&1 | tail -1)" >> "$Q/log/hfwarm.log"
      rm -f "$h" ) < /dev/null > /dev/null 2>&1 &
}
warm() {   # ARGS: warmmain.sh on the newest main (its own clone: the runner's is busy), with the args' compiler
    mc=$(echo "$1" | sed -n 's/.*-m \([^ ]*\).*/\1/p')
    W=$Q/warmrepo
    [ -d "$W/.git" ] || timeout 900 git clone -q "${NWC_REPO:-https://github.com/SuperOptimizer/nwc}" "$W" || return 0
    timeout 120 git -C "$W" fetch -q origin main && git -C "$W" checkout -q -f --detach FETCH_HEAD || return 0
    # (9>&-: not with the runner's lock: warmmain's queued gate waited for a runner that its own copy of the lock kept
    # from starting - e6ebb36's warm, 07:18, and every request behind it)
    # (main's own compiler, its README's, over the request's: a land of a request on an older mcc warmed main under a key
    # no later gate used)
    rv=$(sed -n 's/.*tested with mcc \([0-9a-f]\{7\}\).*/\1/p' "$W/README.md" | head -1)
    [ -n "$rv" ] && [ -x "$HOME/.local/mcc-$rv/mcc" ] && mc=$HOME/.local/mcc-$rv/mcc
    (cd "$W" && setsid sh scripts/warmmain.sh "$mc" < /dev/null >> "$Q/log/warmmain.log" 2>&1 9>&- &)
}

# The queue's GPUs (GATEQ/gpus) are held for it while it runs: their owner file names the runner (gateq-PID; its script is
# named intgate-queue-*, which intgate-host.sh's liveness check counts as a live run), so a gate started directly - from an
# old checkout without the queue - waits for them like for any other run instead of taking one between two batches; the
# queue's own gates are let in (GATEQ_OWNER). Agents' own runs (flock on gpu1) are not affected.
RES=gateq-$$
reserve() {
    for g in $(cat "$Q/gpus" 2>/dev/null); do
        L=/tmp/intgate-q-$g.lock
        (
            flock -n 9 || exit 0
            o=$(cat "$L.owner" 2>/dev/null)
            if [ -z "$o" ] || { [ "$o" != "$RES" ] && ! grep -qs intgate "/proc/${o##*-}/cmdline"; }; then
                echo "$RES" > "$L.owner"; hostname > "$L.run"
            fi
        ) 9> "$L"
    done
}
unreserve() {
    for g in $(cat "$Q/gpus" 2>/dev/null); do
        L=/tmp/intgate-q-$g.lock
        ( flock -w 60 9 && [ "$(cat "$L.owner" 2>/dev/null)" = "$RES" ] && : > "$L.owner" ) 9> "$L"
    done
}
# a request's options apart (from its args line, older requests too): the compiler, the job selection (-j), the exclusions
# (-x), microc (-M), and the rest (-N -P -U -c -W -p -t: a batch shares them)
parse() {   # ID: P_MCC P_SEL P_EXCL P_MIC P_REST
    P_MCC= P_SEL=all P_EXCL= P_MIC= P_REST=
    set -- $(field args "$1")
    OPTIND=1
    while getopts s:m:w:W:c:p:t:j:x:M:r:nNUPVh o; do
        case $o in
        m) P_MCC=$OPTARG; case " $ONMAIN " in *" $OPTARG "*) P_MCC=$MMAIN ;; esac ;; j) P_SEL=$OPTARG ;; x) P_EXCL=$OPTARG ;; M) P_MIC=$OPTARG ;;
        W|c|p|t) P_REST="$P_REST -$o $OPTARG" ;; N|U|P|V) P_REST="$P_REST -$o" ;;
        esac
    done
}
# the batch key: what queued gates must share to be one run - compiler (microc main's: the newest) and the rest (-j / -x /
# -M are merged; the hosts are the queue's)
gkey() { parse "$1"; echo "$P_MCC$P_REST"; }
# the next batch: the requests of one key, the key whose compiler is the oldest first (newest mcc last: a gate on an older
# mcc does not wait behind a newer compiler's), then by the oldest request
# A compiler on microc's main (its VERSION an ancestor of origin/main) counts as main's newest queued one: gates on
# microc main revisions batch together with the newest of them (main is where they all land); a compiler from a microc
# branch batches only with its own. ONMAIN: those mccs; MMAIN: the newest
mccmain() {
    ONMAIN= MMAIN= bt=0
    QM=$Q/microc
    if [ -n "${LISTONLY:-}" ]; then   # (list: no network, no locks; the runner's last fetch)
        [ -f "$QM/.git/FETCH_HEAD" ] || return 0
    else
        [ -d "$QM/.git" ] || timeout 300 git clone -q --filter=blob:none "${MICROC_REPO:-https://github.com/SuperOptimizer/microc}" "$QM" 2>/dev/null || return 0
        timeout 120 git -C "$QM" fetch -q origin main 2>/dev/null || return 0
    fi
    for m in $(for i in $(ls "$Q/req"); do set -- $(field args "$i"); while [ $# -gt 0 ]; do [ "$1" = -m ] && echo "$2"; shift; done; done | sort -u); do
        r=$(cat "$(dirname "$m")/VERSION" 2>/dev/null) || continue
        git -C "$QM" merge-base --is-ancestor "$r" FETCH_HEAD 2>/dev/null || continue
        ONMAIN="$ONMAIN $m"
        t=$(git -C "$QM" log -1 --format=%ct "$r" 2>/dev/null); [ "${t:-0}" -gt $bt ] && bt=$t MMAIN=$m
    done
    # main's README's mcc (installed here, ~/.local/mcc-<rev>) when it is newer: a request on an older one (its VERSION an
    # ancestor of the README's) gates on it, with the rest, whether or not a request names it or microc's main has it yet.
    # A bump (a newer mcc than the README's) keeps its own. (Eleven gates on fb88cab, cc8e81e and 0e9abf8 made three batches)
    rr=$(git -C "$QR" show refs/remotes/origin/main:README.md 2>/dev/null | sed -n 's/.*tested with mcc \([0-9a-f]\{7,\}\).*/\1/p' | head -1)
    rm_=$(readlink -f "$HOME/.local/mcc-$rr/mcc" 2>/dev/null)
    [ -n "$rr" ] && [ -x "$rm_" ] || return 0
    git -C "$QM" cat-file -e "$rr^{commit}" 2>/dev/null || { [ -z "${LISTONLY:-}" ] && timeout 120 git -C "$QM" fetch -q origin 2>/dev/null &&
        git -C "$QM" cat-file -e "$rr^{commit}" 2>/dev/null; } || return 0   # (a batch branch: microc's main may follow later)
    [ -n "$MMAIN" ] && ! git -C "$QM" merge-base --is-ancestor "$(cat "$(dirname "$MMAIN")/VERSION" 2>/dev/null)" "$rr" 2>/dev/null && return 0
    for m in $(for i in $(ls "$Q/req"); do set -- $(field args "$i"); while [ $# -gt 0 ]; do [ "$1" = -m ] && echo "$2"; shift; done; done | sort -u); do
        r=$(cat "$(dirname "$m")/VERSION" 2>/dev/null) || continue
        git -C "$QM" merge-base --is-ancestor "$r" "$rr" 2>/dev/null && ONMAIN="$ONMAIN $m"
    done
    MMAIN=$rm_
}
# Order: first come, first served by a batch's oldest request (ids start with the time queued); warm-cache runs (-U,
# warmmain.sh) after every branch gate, except a new mcc's first (below). (The oldest compiler went first: f13b10e's batch waited 4 h behind the newer
# requests of an older mcc, and warmmain of a superseded main ran ahead of it.)
# A warm run on a compiler no gate has warmed yet (no WARM.gated line with its cksum: a new mcc's pre-warm, warmmain.sh
# right after the install) goes first instead, ahead of the gates: the gates on that mcc then run warm. (cc8e81e's
# README-bump gate ran ahead of its pre-warm, cold: ~13 min against ~6.)
coldmcc() {
    mi=$(field args "$1" | sed -n 's/.*-m \([^ ]*\).*/\1/p'); [ -n "$mi" ] || return 1
    mi=$(cksum < "$(readlink -f "$mi")" 2>/dev/null | cut -d' ' -f1); [ -n "$mi" ] || return 1
    ! awk -v i="$mi" '$4 == i { f = 1 } END { exit !f }' "$WARMG" 2>/dev/null
}
nextbatch() {
    mccmain
    for i in $(ls "$Q/req" | sort); do parse "$i"; u=0; case " $P_REST " in *" -U "*) u=2; coldmcc "$i" && u=0 ;; *) u=1 ;; esac
        grep -q '^front 1$' "$Q/req/$i" && u=-1   # (GATEQ_FRONT=1: a fix to the gate itself, ahead of everything)
        [ $u = 1 ] && grep -q '^deferred 1$' "$Q/req/$i" && u=0   # (one a batch-mate's conflict left out: next, first in its batch)
        echo "$u $i $(gkey "$i" | tr ' ' '\001')"; done |
        sort -k1,1n -k2,2n | awk -v max="$MAXB" 'NR == 1 { k = $3 } $3 == k && n < max { print $2; n++ }'
}
# a warm run (-U) queued for a commit that is no longer main: done without running (a gate on main, or a later warmmain,
# warms the main that replaced it)
supersede() {
    timeout 120 git -C "$QR" fetch -q origin main 2>/dev/null && m=$(git -C "$QR" rev-parse -q --verify FETCH_HEAD) || return 0
    for i in $(ls "$Q/req" 2>/dev/null); do
        [ -f "$Q/run/$i" ] && continue
        parse "$i"; case " $P_REST " in *" -U "*) ;; *) continue ;; esac
        coldmcc "$i" && continue   # (a new mcc's pre-warm: an older main warms nearly every kernel of the newer one)
        s=$(field sha "$i")
        [ "$s" = "$m" ] || { log "$(echo "$s" | cut -c1-8): a warm run of a superseded main (main is $(echo "$m" | cut -c1-8)): not run"
                             verdict "$i" PASS "(not run: main moved on to $(echo "$m" | cut -c1-8); the newer main is warmed instead)"; }
    done
}
# the options of a batch: -j the union (all when any wants all), -x every exclusion (but jobs another names), -M the first given
bargs() {   # ID...
    sel= ex= mic= all=0 rest= mcc=
    for i in "$@"; do
        parse "$i"; mcc=$P_MCC rest=$P_REST
        [ "$P_SEL" = all ] && all=1 || sel="$sel,$P_SEL"
        [ -n "$mic" ] || mic=$P_MIC
        ex="$ex,$P_EXCL"
    done
    # (-x: every exclusion any of them made - one requester's skip, e.g. microc where its tree has none, must not fail
    # its batch-mates - but for a job another one names in its -j)
    ex=$(echo "$ex" | tr , '\n' | grep -v '^$' | sort -u | while read -r x; do echo ",$sel," | grep -q ",$x," || echo "$x"; done | paste -sd, -)
    a="-m $mcc$rest"
    [ $all = 1 ] || a="$a -j $(echo "${sel#,}" | tr , '\n' | sort -u | paste -sd, -)"
    [ -z "$ex" ] || a="$a -x $ex"
    # (microc's tests at the compiler's own revision: the batch's mcc may be main's newest, not the one a request named)
    [ -n "$mic" ] && [ -n "$MMAIN" ] && [ "$mcc" = "$MMAIN" ] && r=$(cat "$(dirname "$mcc")/VERSION" 2>/dev/null) && mic=rev:$r
    [ -z "$mic" ] || a="$a -M $mic"
    echo "$a"
}
run() {
    # (in the queue's own directory, whatever the submitter's: a runner started from a worktree later removed lost its cwd,
    # and the next batch's microc clone died on "getcwd() failed" before any test - 6da3df8c, 2026-12-13)
    cd "$Q" || exit 1
    mkdir -p "$Q/req" "$Q/res" "$Q/log" "$Q/run"
    case $0 in "$Q"/intgate-queue-*.sh) trap 'unreserve; rm -f "$0"' EXIT ;; *) trap unreserve EXIT ;; esac
    exec 9> "$Q/runner.lock"
    flock -n 9 || exit 0
    [ -d "$QR/.git" ] || timeout 900 git clone -q "${NWC_REPO:-https://github.com/SuperOptimizer/nwc}" "$QR" || { log "no clone at $QR"; exit 1; }
    log "runner $$"
    # (a run marker no runner owns: a batch the last runner was gating when it died - a reboot. Its requests are gated again)
    for f in $(ls "$Q/run" 2>/dev/null); do log "request $f was being gated by a runner that is gone: queued again"; rm -f "$Q/run/$f"; done
    reserve
    while :; do
        hold
        first=$(ls "$Q/req" | sort | head -1)
        [ -n "$first" ] || break
        # (main's gateq.sh, when it changed: a runner busy for hours would otherwise keep its own old code)
        if [ "${GATEQ_PIN:-0}" != 1 ] && timeout 120 git -C "$QR" fetch -q origin main 2>/dev/null && git -C "$QR" show FETCH_HEAD:scripts/gateq.sh > "$Q/runner-next.sh" 2>/dev/null &&
            [ -s "$Q/runner-next.sh" ] && ! cmp -s "$0" "$Q/runner-next.sh"; then
            mv "$Q/runner-next.sh" "$Q/intgate-queue-$$-$(date +%s).sh"; log "runner $$: main's gateq.sh changed: restarting with it"
            trap - EXIT; case $0 in "$Q"/intgate-queue-*.sh) rm -f "$0" ;; esac
            exec sh "$(ls -t "$Q"/intgate-queue-$$-*.sh | head -1)" run
        fi
        supersede
        podsweep
        held
        gate $(nextbatch)
    done
    podsweep   # (also when the queue empties: a gate stopped last left its pods with no batch after it to sweep them)
    log "runner $$: queue empty"
}

list() {   # (read-only and never blocking: no fetch, no lock)
    LISTONLY=1
    mccmain
    for i in $(ls "$Q/req" 2>/dev/null | sort); do
        s=$(field sha "$i" | cut -c1-8)
        st=queued; [ -f "$Q/run/$i" ] && st="gating ($(sed -n 2p "$Q/run/$i"))"
        echo "$i $s $st :: $(gkey "$i")"
    done
    [ -d "$Q/req" ] && [ -n "$(ls "$Q/req")" ] && echo "next batch: $(nextbatch | tr '\n' ' ')"
}

cmd=${1:-}; [ $# -gt 0 ] && shift
case $cmd in submit) hold; submit "$@" ;; run) run ;; list) list ;; hold) hold ;; holder) holder "$@" ;; *) sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2 ;; esac
