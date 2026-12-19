#!/bin/sh
# scripts/intgate-host.sh: one host's side of the integration gate (scripts/intgate.sh runs it; not meant to be run by hand).
#   intgate-host.sh prep          claim the host for this run (LOCK), build nwc in $SRC (all, examples) with $NWC_MCC unless
#                                 NOBUILD=1; print the GPU's memory (GB)
#   intgate-host.sh job JOB       run one gate job; the last line printed is "RESULT OK|FAIL <detail>"
# Environment (set by intgate.sh):
#   HW      this host's work directory: out/<job>/ (logs);  SRC  the checkout (default $HW/src; local hosts share one)
#   NWC_MCC the compiler;  CACHE  NWC_CACHE (shared by the jobs of a host; local hosts share one)
#   LOCK    the GPU's lock file (default $HW/lock; a local GPU's is /tmp/intgate-gpuN.lock, whatever the work directory,
#           or /tmp/intgate-q-gpuN.lock for the gate queue's GPUs: scripts/gateq.sh holds their old one),
#           LOCK.owner the run that holds the host
#   RUNID   the gate run's id: prep takes the host (LOCK free and no live run owning it, then LOCK.owner = RUNID); a job
#           takes LOCK for its time and runs only while LOCK.owner is its run's; release (the run's end) gives the host up.
#           No second runner on a GPU: two at once OOM each other and time each other's kernels (the ultra batch lost 20 min
#           to a relaunched waiter)
#   RUNHOST the machine the run's intgate.sh runs on (its pid ends RUNID): an owner whose run died there is stale
#   LOCKWAIT seconds prep waits for another run to give the host up (default 3600; then "host busy");  JOBWAIT  seconds a
#           job waits for LOCK (default LOCKWAIT)
#   TESTFULL  1: the GPU suites with NWC_TEST_FULL=1 (the full test matrices: a warm run, intgate.sh -U)
#   TUNED   nets whose smoke tunes (NWC_TUNE=fresh: the tuner and the schedule search run whatever is cached); the others run
#           NWC_TUNE=cached NWC_SEARCH=cached (cached picks and schedules, no tuning), the way a net runs after its first time
# Jobs:
#   mode:M          the GPU suite in mode M (testmodes.sh: def fp8 mx4 go bf16), NWC_TEST_REQUIRE_GPU=1: a skip fails
#                   unless the test is NWC_T_HW (a GPU feature this one lacks)
#   ref             mode def under NWC_SASS=ptxas (NVIDIA's assembler: the reference for our own SASS), its own mcuda cache
#   det             determinism: norm_repeat, ufsm_tiny's train losses twice equal, its inference output bitwise equal
#   nan:NET         scripts/nancheck.sh NET (5 train steps, finite loss)
#   smoke:NET       NET train 1 and infer 1 (examples/nets), exit 0, a result line, finite loss
#   acc:winding     winding infer and a train step against their PyTorch references (WIND_REF, WIND_REFT, WIND_CKPT):
#                   pts_r2's error, the loss's and the gradients' under ACC_MAXREL, ACC_LOSSREL, ACC_GRADREL
#   acc:winding-untuned  the same untuned (NWC_TUNE=0 NWC_SEARCH=0): the tests' and a fresh cache's kernels
# `job JOB SHARED=1`: the lock taken shared (intgate.sh runs jobs whose memory it knows side by side on one GPU); an agent's
# own run under the lock (exclusive) still waits for them all
#   cpu             scripts/lint.sh (gcc diagnostics, check only), then the suite on the CPU (MCUDA_BACKEND=cpu NWC_BACKEND=cpu)
#   microc          microc's make test (MICROC: its checkout, built), in parallel (MU_J)
set -u
# (this script's own directory: the gate queue runs main's gate scripts, $Q/gatescripts, against the gated tree, which may
# be older and lack a helper main added - warmmain on b45f100 had no scripts/gpumem.sh, and every net job failed in 0 s.
# Gate helpers come from here; scripts that test the tree's own state (testmodes, lint, mkcheck, nancheck) from the tree.
# scripts/gatecheck.sh keeps it so)
HS=$(cd "$(dirname "$0")" && pwd)
# (a remote host's copy from an intgate.sh that shipped intgate-host.sh alone: the helper from the tree, which has it since b45f100)
[ -f "$HS/gpumem.sh" ] || ! [ -f "$HS/src/scripts/gpumem.sh" ] || cp "$HS/src/scripts/gpumem.sh" "$HS/gpumem.sh"
cmd=$1; shift
SRC=${SRC:-$HW/src} LOCK=${LOCK:-$HW/lock}
mkdir -p "$HW"
export NWC_MCC NWC_CACHE=$CACHE
unset NWC_ACT NWC_GRAPHOPT NWC_GEMM NWC_TUNE NWC_SEARCH NWC_SASS MCUDA_CACHE
# (own SASS strict in every job: a kernel our assembler refuses stops the job, mcuda's line naming the kernel and the
# instruction ("mcuda: fatal: KERNEL: no code of our own for it: WHY"), not handed quietly to NVIDIA's ptxas - zero
# fallbacks on sm_120 in every net and suite, 2026-12-14, kept so. ref runs NVIDIA's assembler: nothing to refuse there)
export MCUDA_SASS_STRICT=${MCUDA_SASS_STRICT:-1}
# (-V: nvrm on the jobs alone on their GPU, explicitly; mcuda's own default otherwise - nvrm where it has its GPU, libcuda for a
# shared one and for NVIDIA's assembler. The temporary libcuda pin of 2026-12-14 removed once a238's nvrm gate passed)
[ "${GATE_NVRM:-0}" = 1 ] && export MCUDA_DRIVER=nvrm

case $cmd in
release)
    exec 9> "$LOCK"
    flock -w 120 9 && [ "$(cat "$LOCK.owner" 2>/dev/null)" = "$RUNID" ] && : > "$LOCK.owner"
    exit 0 ;;
prep)
    # (waited for: a gate started while another holds the host queues behind it instead of failing. Between that run's
    # jobs LOCK is free, so the owner file says whether its run still lives: given up (release), its intgate.sh gone
    # (RUNHOST is this machine, or not written by an older run, and its pid runs no intgate), or untouched for 4 h (a remote host's crashed run))
    exec 9> "$LOCK"
    end=$(($(date +%s) + ${LOCKWAIT:-3600})) said=
    while :; do
        if flock -n 9; then
            o=$(cat "$LOCK.owner" 2>/dev/null); oh=$(cat "$LOCK.run" 2>/dev/null)
            [ -z "$o" ] && break
            [ -n "${GATEQ_OWNER:-}" ] && [ "$o" = "$GATEQ_OWNER" ] && break   # (held for the gate queue: scripts/gateq.sh, this run its gate)
            [ "${oh:-$(hostname)}" = "$(hostname)" ] && ! grep -qs intgate "/proc/${o##*-}/cmdline" && break
            [ -n "$(find "$LOCK.owner" -mmin +240 2>/dev/null)" ] && break
            flock -u 9
        fi
        [ "$(date +%s)" -lt "$end" ] || { echo "RESULT FAIL host busy: $LOCK owned by run $(cat "$LOCK.owner" 2>/dev/null) for ${LOCKWAIT:-3600} s"; exit 1; }
        [ -n "$said" ] || { echo "waiting for $LOCK: run $(cat "$LOCK.owner" 2>/dev/null) has it" >&2; said=1; }
        touch /tmp/intgate-wait 2>/dev/null   # (GPU workers that yield to gates, winding volume, give their locks up)
        sleep 10
    done
    echo "$RUNID" > "$LOCK.owner"; echo "${RUNHOST:-}" > "$LOCK.run"
    cd "$SRC" || { echo "RESULT FAIL no checkout at $SRC"; exit 1; }
    out=; [ "${NOBUILD:-0}" = 1 ] || out=$(make -s -j"$(nproc)" MCC="$NWC_MCC" all examples 2>&1)
    if [ $? -ne 0 ] || [ ! -x build/nwc ] || [ ! -x build/examples/nets/ufsm_tiny ]; then printf '%s\n' "$out" | grep -i -m5 error; echo "RESULT FAIL build"; exit 1; fi
    mem=$(sh "$HS/gpumem.sh" "${CUDA_VISIBLE_DEVICES:-0}" memory.total)   # (mcuda-smi: no NVML, no nvidia-smi)
    echo "RESULT OK built $(git rev-parse --short HEAD 2>/dev/null || cat .sha 2>/dev/null) gpumem ${mem:+$((mem / 1024))}"
    exit 0 ;;
job) ;;
*) echo "usage: intgate-host.sh prep | job JOB | release" >&2; exit 2 ;;
esac

JOB=$1 SHARED=0
# (SHARED=GB: a job whose GPU memory is known, beside other such jobs of this run: the lock shared, and a net's step
# planned for GB (NWC_VRAM), not for whatever another job left free when it was lowered: the same plan whatever ran beside)
case ${2:-} in SHARED=[1-9]*) SHARED=1 GB=${2#SHARED=} ;; esac
O=$HW/out/$(echo "$JOB" | tr ':/' '__')
mkdir -p "$O"
# the host's lock: one job at a time, and only this run's
# (queued for: the jobs of a run come to a host one at a time, but others take the GPU between them - an agent's timing
# run under the same lock, a child that outlives its job (an mcc precompile worker of a net killed by its timeout) holding
# the inherited descriptor. A wait of 120 s failed ~6 jobs of 16 gates as "host busy" with nothing wrong. So a job waits
# its turn, JOBWAIT seconds (default LOCKWAIT, 3600). A holder left behind by a run that is gone - every process holding
# the lock in a process group whose leader has exited, none of them this run's - is stopped by its process group, then
# the lock is taken. The holders are named when it does not come free)
exec 9> "$LOCK"
touch "$LOCK.owner"
end=$(($(date +%s) + ${JOBWAIT:-${LOCKWAIT:-3600}})) said= me=$(ps -o pgid= -p $$ | tr -d ' ')
sf=; [ $SHARED = 1 ] && sf=-s
until flock $sf -n 9; do
    hs=$(fuser "$LOCK" 2>/dev/null | tr -s ' ') orphan=1 gs=
    for h in $hs; do
        g=$(ps -o pgid= -p "$h" 2>/dev/null | tr -d ' ')
        [ -n "$g" ] && [ "$g" != "$me" ] || continue   # (this job itself has the file open)
        ! kill -0 "$g" 2>/dev/null || { orphan=0; break; }   # (its leader alive: a real holder)
        gs="$gs $g"
    done
    if [ $orphan = 1 ] && [ -n "$gs" ]; then
        echo "job: $LOCK held by orphaned process groups$gs (their leaders gone): stopped" >&2
        for g in $(echo "$gs" | tr ' ' '\n' | sort -u); do kill -TERM -"$g" 2>/dev/null; done
        sleep 5; continue
    fi
    [ "$(date +%s)" -lt "$end" ] || { echo "RESULT FAIL host busy: $LOCK held for ${JOBWAIT:-${LOCKWAIT:-3600}} s by run $(cat "$LOCK.owner" 2>/dev/null), processes $(echo "$hs" | head -c 200)"; exit 1; }
    [ -n "$said" ] || { echo "job: waiting for $LOCK (processes$hs)" >&2; said=1; }
    sleep 5
done
lw=$(($(date +%s) - end + ${JOBWAIT:-${LOCKWAIT:-3600}}))
echo "job: lock wait $lw s"   # (the queue wait in the job's time: scripts/gatestats.sh)
[ "$(cat "$LOCK.owner" 2>/dev/null)" = "$RUNID" ] || { echo "RESULT FAIL host taken by run $(cat "$LOCK.owner" 2>/dev/null)"; exit 1; }
cd "$SRC" || { echo "RESULT FAIL no checkout"; exit 1; }

# suite LOG [cpu]: OK when the summary line has 0 failed and (on the GPU) every skip is an NWC_T_HW test's (on the CPU the
# GPU tests skip)
suite_check() {
    log=$1 oncpu=${2:-}
    sum=$(grep -E '^[0-9]+ tests:' "$log" | tail -1)
    [ -n "$sum" ] || { echo "=== $log: no summary; its last 200 lines"; tail -200 "$log"; echo "RESULT FAIL no summary ($(tail -3 "$log" | tr '\n' ' '))"; return 1; }
    failed=$(echo "$sum" | sed -E 's/.* ([0-9]+) failed.*/\1/')
    skipped=$(awk '/^[^ ]/ { name = $1 } /^  SKIP$/ { print name }' "$log" | sort -u)
    names=$(build/nwc test --list 2>/dev/null)
    hw=$(echo "$names" | awk '/ hw$/ { print $1 }')
    bad=
    [ -n "$oncpu" ] || for s in $skipped; do echo "$hw" | grep -qx "$s" || bad="$bad $s"; done
    fl=$(grep '^failed:' "$log" | head -1)
    # (a failing test's own output - its block of the log, the last 200 lines; 10 tests at most - onto stdout, which the gate
    # keeps in its work dir (jobs/JOB.out): the pod and its log go with it, and 039f9e24's joint_gopt failure kept only the
    # RESULT line, 2026-12-11)
    if [ "$failed" != 0 ]; then
        shown=   # (set -u: unset, it ended the job with "shown: parameter not set" and no RESULT - 584d08b7's ref, 2026-12-13)
        for t in $(echo "${fl#failed:}" | tr ',' ' ' | head -c 4000); do
            [ "$(printf '%s\n' "$shown" | wc -w)" -lt 10 ] || break; shown="$shown $t"
            echo "=== $t (failed): its output, the last 200 lines"
            # (to the next test's name: the test's own lines need not be indented - conv_sparse_mx's and jit_tensorcore's
            # ref failures on 5090 pods showed only their names, 12-18 and 12-19, their errors and FAIL dropped)
            echo "$names" | awk -v t="$t" 'NR == FNR { n[$1] = 1; next } ($0 in n) { on = ($0 == t) } on' - "$log" | tail -200
        done
    fi
    if [ "$failed" != 0 ] || [ -n "$bad" ]; then echo "RESULT FAIL $sum ${fl:+($fl)}${bad:+ skipped, not NWC_T_HW:$bad}"; return 1; fi
    echo "RESULT OK $sum"
}

gpu_env() { export MCUDA_BACKEND=gpu NWC_BACKEND=gpu; }
# fixvram: a net job's memory budget fixed, so its plan does not depend on what else is on the GPU (unset, a step plans
# for the memory free at the time: another process's 7 GB gave one A/B's arms different plans, and a miscompile that
# showed in one of them only looked like nondeterminism, 2026-12-11). NWC_VRAM: a shared job's GB as set, else the
# card's total less 1 GB (15104M on a 5060 Ti). That much must be free: the job waits up to GATE_MEMWAIT s (600) for a
# process outside the lock to let it go, then fails naming them, rather than run a smaller plan. The suites (mode:*,
# ref) keep the planner's own budget: their tests run 8 at a time and none comes near it
fixvram() {
    g=${CUDA_VISIBLE_DEVICES:-0}
    if [ -z "${NWC_VRAM:-}" ]; then
        t=$(sh "$HS/gpumem.sh" "$g" memory.total)
        [ -n "$t" ] && [ "$t" -gt 2048 ] || { echo "RESULT FAIL gpu$g's total memory unknown (scripts/gpumem.sh): no fixed budget"; exit 0; }
        export NWC_VRAM=$(( (t - 1024) / 256 * 256 ))M
    fi
    case $NWC_VRAM in *[Gg]) need=$(( ${NWC_VRAM%[Gg]} * 1024 )) ;; *[Mm]) need=${NWC_VRAM%[Mm]} ;; *) need=0 ;; esac
    [ $SHARED = 1 ] && return 0   # (beside this run's other jobs: their sum is what the scheduler checked)
    w0=$(date +%s)
    while f=$(sh "$HS/gpumem.sh" "$g" memory.free); [ -n "$f" ] && [ "$f" -lt "$need" ]; do
        [ $(( $(date +%s) - w0 )) -lt "${GATE_MEMWAIT:-600}" ] || { echo "RESULT FAIL gpu$g has $f MiB free under the lock, NWC_VRAM=$NWC_VRAM needs $need, for ${GATE_MEMWAIT:-600} s: held by $(sh "$HS/gpumem.sh" "$g" procs | tr -s ' \n' ' ' | cut -c1-300)"; exit 0; }
        sleep 10
    done
    echo "intgate-host: NWC_VRAM=$NWC_VRAM (fixed; ${f:-?} MiB free)" >&2
}

case $JOB in
mode:*)
    m=${JOB#mode:} np=0
    # (fp8 and mx4 leave out the plain tests when the gate runs def, PLAINDONE: they run the same there; NWC_T_PLAIN)
    case $m in fp8|mx4) [ "${PLAINDONE:-0}" = 1 ] && np=1 ;; esac
    NWC_TEST_FULL=${TESTFULL:-0} NWC_TEST_NOPLAINS=$np NWC_TEST_MODES=$m NWC_TEST_J=${NWC_TEST_J:-${TESTJ:-8}} NWC_TEST_REQUIRE_GPU=1 OUT=$O timeout 5400 sh scripts/testmodes.sh > "$O/testmodes.out" 2>&1
    suite_check "$O/t-$m.log" ;;
ref)
    # (NVIDIA's assembler: the PTX goes to the driver, which nvrm has not got - ref is libcuda's even in an nvrm gate (-V):
    # forced to nvrm, a238's nvrm run failed ref 107/158 at the first load, error 200, 95178820 2026-12-14)
    [ "${GATE_NVRM:-0}" = 1 ] && export MCUDA_DRIVER=libcuda
    NWC_TEST_FULL=${TESTFULL:-0} NWC_SASS=ptxas MCUDA_SASS_STRICT=0 MCUDA_CACHE=$CACHE/mcudahw-ptxas NWC_TEST_MODES=def NWC_TEST_J=${NWC_TEST_J:-${TESTJ:-8}} NWC_TEST_REQUIRE_GPU=1 OUT=$O \
        timeout 5400 sh scripts/testmodes.sh > "$O/testmodes.out" 2>&1
    suite_check "$O/t-def.log" ;;
cpu)
    # (a second compiler's diagnostics first, scripts/lint.sh: a C23 constraint mcc misses fails the job)
    MCC=$NWC_MCC sh scripts/lint.sh > "$O/lint.log" 2>&1 || { tail -20 "$O/lint.log"; echo "cpu: lint failed ($O/lint.log)"; exit 1; }
    # (an incremental build is a clean one: a header, another mcc or other flags rebuild what they touch; scripts/mkcheck.sh)
    # (the gated tree's own gate script, the one that lands, checked: scripts/gatecheck.sh)
    [ ! -f scripts/gatecheck.sh ] || sh scripts/gatecheck.sh > "$O/gatecheck.log" 2>&1 || { echo "RESULT FAIL $(cat "$O/gatecheck.log")"; exit 1; }
    sh scripts/mkcheck.sh "$NWC_MCC" > "$O/mkcheck.log" 2>&1 || { cat "$O/mkcheck.log"; echo "RESULT FAIL $(head -1 "$O/mkcheck.log")"; exit 1; }
    # (half the cores: the cpu host shares the machine with gpu0's suites, 8 tests at once each, and a gate's critical path is
    # gpu0's: with -j 32 here and microc's make test at 32 alongside, gpu0's def suite took 645 test-seconds against ~270)
    MCUDA_BACKEND=cpu NWC_BACKEND=cpu NWC_TEST_J=${NWC_TEST_J_CPUHOST:-$(( ($(nproc) + 1) / 2 ))} timeout 3600 build/nwc test > "$O/t-cpu.log" 2>&1
    suite_check "$O/t-cpu.log" cpu ;;
det)
    gpu_env; fixvram
    export NWC_TUNE=cached NWC_SEARCH=cached   # (no tuning in the gate: cached picks, else the heuristic's)
    r=$(build/nwc test norm_repeat 2>&1 | tee "$O/norm_repeat.log" | grep -E '^[0-9]+ tests:')
    for i in 1 2; do NET_VERBOSE=1 build/examples/nets/ufsm_tiny train 6 2>&1 | tee "$O/train$i.log" | awk '$1 == "step" { printf "%s ", $NF }' > "$O/l$i"; done
    for i in 1 2; do NET_SAME=1 NET_DUMP=$O/y$i build/examples/nets/ufsm_tiny infer 3 > "$O/infer$i.log" 2>&1; done
    ok=1 why=
    case $r in *" 0 failed"*) ;; *) ok=0 why="norm_repeat: $r;" ;; esac
    { [ -s "$O/l1" ] && cmp -s "$O/l1" "$O/l2"; } || { ok=0; why="$why train losses differ ($(cat "$O/l1") | $(cat "$O/l2"));"; }
    { [ -s "$O/y1" ] && cmp -s "$O/y1" "$O/y2"; } || { ok=0; why="$why infer output differs;"; }
    [ $ok = 1 ] && echo "RESULT OK norm_repeat, ufsm_tiny train losses $(cat "$O/l1")equal, infer bitwise equal" || echo "RESULT FAIL $why" ;;
nan:*)
    n=${JOB#nan:}
    fixvram
    out=$(NWC_TUNE=cached NWC_SEARCH=cached sh scripts/nancheck.sh "$n" 2>&1); rc=$?
    printf '%s\n' "$out" > "$O/nancheck.log"
    [ $rc = 0 ] && echo "RESULT OK $(printf '%s\n' "$out" | tail -1)" || echo "RESULT FAIL $(printf '%s\n' "$out" | tail -2 | tr '\n' ' ')" ;;
smoke:*)
    n=${JOB#smoke:}
    gpu_env
    tuned=0
    for t in $TUNED; do [ "$t" = "$n" ] || [ "$t" = all ] && tuned=1; done
    if [ $tuned = 1 ]; then export NWC_TUNE=fresh; else export NWC_TUNE=cached NWC_SEARCH=cached; fi
    export NWC_SMOKE=1   # (a net with a smaller smoke shape takes it: dinovol_vit's 64^3 crops fit a 16 GB card, its 96^3 step does not)
    [ $SHARED = 1 ] && [ -z "${NWC_VRAM:-}" ] && export NWC_VRAM=${GB}G
    fixvram
    res= ok=1
    for m in train infer; do
        t0=$(date +%s)
        NWC_PREC_STRICT=1 NWC_JIT_TIMES=1 timeout 1800 "build/examples/nets/$n" $m 1 > "$O/$m.log" 2>&1; r=$?   # (a precision table line the graph orphaned fails it)
        t1=$(date +%s)
        line=$(grep "^net $n mode" "$O/$m.log")
        ms=$(printf '%s\n' "$line" | grep -o 'step_ms [0-9.]*' | cut -d' ' -f2)
        loss=$(printf '%s\n' "$line" | grep -o 'loss [^ ]* [^ ]*')
        st=ok
        [ $r -ne 0 ] && st="exit $r"
        [ -z "$line" ] && st="${st#ok} no result"
        case "$loss" in *nan*|*inf*) st="loss $loss" ;; esac
        # (its reason: the first error lines, else the log's last ones - and the tail kept in the job's output: 7 smokes
        # "exit 3 no result: " with nothing else, 2026-12-14)
        [ "$st" = ok ] || { ok=0; w=$(grep -m2 -i -E 'error|nwc:|fail' "$O/$m.log" | tr '\n' ' '); [ -n "$w" ] || w=$(tail -3 "$O/$m.log" | tr '\n' ' ')
            st="$st: $w"; echo "=== $n $m (failed): the last 30 lines of its log"; tail -30 "$O/$m.log"; }
        res="$res $m $((t1 - t0)) s step_ms ${ms:-?} $st;"
    done
    [ $ok = 1 ] && echo "RESULT OK$( [ $tuned = 1 ] && echo ' tuned'):$res" || echo "RESULT FAIL$( [ $tuned = 1 ] && echo ' tuned'):$res" ;;
acc:winding|acc:winding-untuned)
    # winding against its PyTorch reference, with the cached picks (acc:winding: as a net runs after its first time) or
    # none (acc:winding-untuned: NWC_TUNE=0 NWC_SEARCH=0, what the tests and a fresh cache get; a031 found it drifting,
    # 2.8e-2 to 1.4e-1, 2026-12-11). Infer (ref32: ct and 4 sheets at 192^3): pts_r2's max
    # error relative to its max under ACC_MAXREL (3e-2); good builds give 1.56e-2 on every mcc tried (rms rel 2.4e-3), and
    # mcc 0e9abf8's miscompile 1.60e-1 when every other job passed. Train (refcpu, one step against f32 torch on the CPU):
    # the loss's relative error under ACC_LOSSREL (3e-2; good 9.9e-3) and every probed gradient's rms rel under
    # ACC_GRADREL (0.3; good at most 0.13). Each graph has to match winding's calibrated precision table line
    # (NWC_PREC_STRICT=1: a graph change re-keys it and auto would silently run the unchecked rules)
    gpu_env
    export NWC_PREC_STRICT=1
    # (untuned, at the budget a950 found it miscompiles in, 7936M, ACC_VRAM: at 15104M the same build passed - a plan,
    # not chance, 2026-12-11)
    [ "$JOB" = acc:winding-untuned ] && [ -z "${NWC_VRAM:-}" ] && export NWC_VRAM=${ACC_VRAM:-7936M}
    fixvram
    if [ "$JOB" = acc:winding-untuned ]; then export NWC_TUNE=0 NWC_SEARCH=0; else export NWC_TUNE=cached NWC_SEARCH=cached; fi
    D=${WIND_REF:-/data/winding-nwc/ref32} DT=${WIND_REFT:-/data/winding-nwc/refcpu} CK=${WIND_CKPT:-/data/hfmodels/winding_surface_model/atlas.pt}
    [ -r "$D/pts_r2.f32" ] && [ -r "$DT/train_loss.f32" ] && [ -r "$CK" ] || { echo "RESULT FAIL no reference here ($D, $DT, $CK)"; exit 0; }
    num() { echo "$1" | grep -qE '^[0-9.]+(e[-+]?[0-9]+)?$' && awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 <= b + 0) }'; }   # (awk takes "nan" for 0)
    t0=$(date +%s) why=
    timeout 1200 build/examples/winding infer "$CK" --ref "$D" > "$O/infer.log" 2>&1; r=$?
    l=$(grep -E '^  pts_r2 ' "$O/infer.log" | head -1)
    rel=$(printf '%s\n' "$l" | sed -n 's/.*(rel \([^)]*\)).*/\1/p')
    [ $r = 0 ] && [ -n "$rel" ] || why="infer: exit $r, no pts_r2 line ($(grep -m2 -i -E 'error|nwc:|fail' "$O/infer.log" | tr '\n' ' '));"
    [ -n "$why" ] || num "$rel" "${ACC_MAXREL:-3e-2}" || why="infer pts_r2 rel $rel over ${ACC_MAXREL:-3e-2};"
    nomatch() { grep -m1 -E 'nwc prec: WARNING|its table line matched no graph' "$1" | cut -c1-200; }
    [ -z "$(nomatch "$O/infer.log")" ] || why="$why infer: no precision table line: $(nomatch "$O/infer.log");"
    t1=$(date +%s)
    # (untuned at 7936M the train plans ~50 GB of pinned host memory for its offloaded buffers; a pod whose instance cannot
    # pin that - its host short, or the driver refusing - exited 134 on main itself (fb787c9, job 683, 2026-12-15). Then the
    # next budget up, ACC_VRAM_UP: the low-VRAM, offloading path still, with less to pin; 15104M (the card) passed at 9.1e-3.
    # The budget each step ran at is in the result)
    vr=$NWC_VRAM vnote=
    for v in $NWC_VRAM $( [ "$JOB" = acc:winding-untuned ] && echo "${ACC_VRAM_UP:-11904M 15104M}" ); do
        NWC_VRAM=$v timeout 1200 build/examples/winding train "$CK" --ref "$DT" > "$O/train.log" 2>&1; r=$?; vr=$v
        [ $r != 0 ] && grep -q 'pinned host memory for the offloaded buffers refused' "$O/train.log" || break
        vnote="$vnote train at $v: $(grep -o '[0-9.]* GB of pinned host memory[^;]*' "$O/train.log" | head -1 | cut -c1-120);"
    done
    lr=$(sed -n 's/^  loss: torch [^,]*, rel err \([^ ]*\).*/\1/p' "$O/train.log" | head -1)
    gw=$(awk '$1 ~ /^grad_/ { for (i = 1; i < NF; i++) if ($i == "rms" && $(i + 1) == "rel") { v = $(i + 2); if (v !~ /^[0-9.]+(e[-+]?[0-9]+)?$/ || v + 0 > m + 0) { m = v; n = $1 } } } END { print m, n }' "$O/train.log")
    [ $r = 0 ] && [ -n "$lr" ] || why="$why train: exit $r, no loss line ($(grep -m2 -i -E 'error|nwc:|fail' "$O/train.log" | tr '\n' ' '));"
    [ -z "$lr" ] || num "$lr" "${ACC_LOSSREL:-3e-2}" || why="$why train loss rel $lr over ${ACC_LOSSREL:-3e-2};"
    [ -z "$(nomatch "$O/train.log")" ] || why="$why train: no precision table line: $(nomatch "$O/train.log");"
    [ -z "$lr" ] || num "${gw%% *}" "${ACC_GRADREL:-0.3}" || why="$why train ${gw#* } rms rel ${gw%% *} over ${ACC_GRADREL:-0.3};"
    w="infer $((t1 - t0)) s, train $(( $(date +%s) - t1 )) s"
    [ -z "$why" ] && echo "RESULT OK infer pts_r2 rel $rel, train loss rel $lr, worst grad rms rel ${gw%% *} ($w, NWC_VRAM=$NWC_VRAM, train $vr)${vnote:+ [$vnote]}" ||
        echo "RESULT FAIL $why a miscompile? ($w, NWC_VRAM=$NWC_VRAM, train $vr)${vnote:+ [$vnote]}" ;;
microc)
    [ -n "${MICROC:-}" ] && [ -d "$MICROC" ] || { echo "RESULT FAIL MICROC unset"; exit 1; }
    # (CUDA_VISIBLE_DEVICES unset: the cpu host's empty value hides mcuda's CPU device too, and tc5 runs on it; half the
    # cores, as the cpu job's suite)
    out=$(unset CUDA_VISIBLE_DEVICES; cd "$MICROC" && make test J="${MU_J:-$(( ($(nproc) + 1) / 2 ))}" 2>&1); rc=$?
    printf '%s\n' "$out" > "$O/microc.log"
    s=$(printf '%s\n' "$out" | grep -E 'passed' | tr '\n' ';')
    [ $rc = 0 ] && echo "RESULT OK $s" || echo "RESULT FAIL $s $(printf '%s\n' "$out" | grep -m3 FAIL | tr '\n' ' ')" ;;
*) echo "RESULT FAIL unknown job $JOB" ;;
esac
