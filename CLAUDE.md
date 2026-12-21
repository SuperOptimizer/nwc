# nwc: working notes for Claude

nwc is a C23 trace+JIT neural-net compiler for the Vesuvius Challenge nets (README.md is the user's guide;
docs/internals.md is the design). It is built **only** by microc's `mcc` (~/trex-deps/microc, our own toolchain).
Own stack first: mcc's own SASS (`NWC_SASS=own`, the default) and mcuda power everything; NVIDIA's ptxas is a
reference only (`NWC_SASS=ptxas`). Perf comes second to correctness, but the goal is hardware-limit kernels for every
net in examples/nets/.

## Machines
- **Laptop (WSL, RTX 5080 Laptop): no GPU jobs.** Edit, build, CPU tests only (`MCUDA_BACKEND=cpu build/nwc test`).
- **forlindesk2** (ssh; 32 cores, 2x RTX 5060 Ti 16 GB, sm_120): both GPUs are recon's (2026-12-18; reserve-gpu0 and
  reserve-gpu1 in /data/nwc-gateq), one scroll per GPU. mega's GPU work runs on vast; its CPU prep (nice 19) and recon
  share the CPU. **Nothing else runs there**: no gates, warm or tune
  runs, timing A/Bs or other agents' GPU or heavy CPU work (gpurun refuses them on both GPUs; `-g any` sends them to
  vast). Only the gate queue's runner and the vast backend (/data/nwc-vast) live there. Work dirs under /data.
- **vast.ai** (scripts/vast/, installed in /data/nwc-vast; key ~/vastai, never printed): gates, warm and tune runs, perf
  and timing, the nvrm repro, multi-GPU tests and any agent's GPU or heavy CPU work run on short interruptible Blackwell
  instances sized to the job, destroyed when done (sweep.sh destroys unowned ones). Spend caps by purpose in
  /data/nwc-vast/caps (perf $2.00/h, $2.50/h in all); budget in /data/nwc-vast/budget (setup phase: $100). RunPod (/data/nwc-pods) only when the user asks;
  never print its API key.
- **Data to instances:** upload from forlindesk2 to private HF repos (verditelabs/*, token ~/huggingface, never printed,
  onto instances only over ssh stdin into a 600 file) niced and bandwidth-limited, and pull it down on instances; never
  copy desk -> instance directly (scp, rsync: ~0.6 MB/s). Everything moved is compressed (zstd or the format's own).
- Never modify or delete scroll data: /data/ultra-corpus, /vesuvius, ~/nas. Delete only dirs nwc work created, by name
  (no `rm` with globs, no `cd x && rm`).

## Build and test
    make MCC=~/.local/mcc-<rev>/mcc            # build/nwc + build/libnwc.a (ext libs: <mcc dir>/linux-x64/ext)
    build/nwc test --quick                     # inner loop
    build/nwc test --area conv,mx              # one area
    scripts/testmodes.sh                       # GPU suite in def / fp8 / mx4 / graphopt
- `make` runs microbuild (BUILD; github.com/SuperOptimizer/microbuild) when it is on PATH, the old rules otherwise (`MB=`):
  same commands, same bytes. A build rule changes in BUILD and in the Makefile's fallback alike, until the fallback goes.
- Tests: `NWC_TEST(name)` / `NWC_TEST_F(name, flags)` in `*_test.c`. A test that needs special hardware
  (sm_100a/sm_103a tcgen05, block-scaled mma) must be `NWC_T_HW`: under `NWC_TEST_REQUIRE_GPU=1` any other skip fails.
  A test that is inherently f32 is `NWC_T_PLAIN` (keep it through merges: losing it fails 7 ink tests under fp8/mx4).
- **Never tune in tests or gates.** Tuning is ~78% of a cold run for ~3% step time. Use `NWC_TUNE=0`/`cached`,
  `NWC_SEARCH=0`/`cached`; tune only when measuring perf.
- Share caches: `NWC_CACHE` is safe across processes and checkouts with the same mcc. The warm cache is
  forlindesk2's /data/nwc-warm, keyed by the mcc's bytes. A gate's local hosts (cpu) start from a copy of this mcc's
  entries in it; pods get nothing from the desk (HFPULL and RUN_HFPUT are off) and compile cold, except the kernel cache: the public
  dl.ash2txt mirror (community-uploads/.../nwc-warm/mcc-<rev>/, scripts/warmash.sh: push / seed / merge / gc / leak; leak-checked,
  no paths or hosts; uploads only from the desk) holds tar.zst bundles per mcc (GPU entries and the CPU kernels' .so), which vast jobs and gate pods pull over HTTPS at
  start (intgate.sh's prep, beside the builds; missing or failed: a warning, and cold), their deltas fetched back and merged
  by the desk (user 2026-12-18); no build artifacts on HF. And a passing or -U gate copies the kernels its pods compiled back
  into /data/nwc-warm and seeds them to the mirror as a bundle (warmash.sh seed, leak-checked, in the background), with
  the gate's mcc install (warmash.sh mcc: no linux-x64/ext; gate pods take it, hash-checked, instead of building microc). Kernels are named by their
  text (jit.c `nwc_kcanon`), so one cache serves every net, test and mode. **After every push to main**, run
  `scripts/warmmain.sh` on forlindesk2 (the gate on origin/main, -U, queued and run on vast pods, filling /data/nwc-warm).

## Integration (docs/integration.md is the full procedure)
- Work goes to **main**. The user wants everything merged; don't park finished or WIP work on side branches.
- Merge origin/main into your branch often (at least before reporting ready); stale branches cost the integrator.
- Gate and land from forlindesk2: `sh scripts/intgate.sh --land -s <sha> -m ~/.local/mcc-<rev>/mcc -M <microc dir> gpu0 cpu`
  (the host list is the queue's business: gates run on vast pods; `-n` prints the plan). `--land`: when the gate passes, the queue pushes the commit to main itself (merged onto a main
  that moved, unless that touched the same files: then gated again) and warms the cache; don't push it yourself. A job needing more GPU memory than every GPU of the gate has (dinovol_vit's train: 24 GB) is
  skipped and listed as such, not failed; no -x needed.
- One branch per submission: batch your finished changes, never queue a branch another queued one contains, and keep
  a microc change and its nwc side in one mcc bump (docs/integration.md).
- Hosts are flock'd by the gate; never start a second runner on the same GPU (duplicate runners caused false OOMs).
- **Gates run on vast** (the gate queue, scripts/gateq.sh: intgate.sh queues itself; each batch rents its pods, a 30+ GB
  one for dinovol_vit's train, and destroys them at its end; a host lost to an outbid requeues its job; the summary
  gives the gate's $ and GB). Correctness checks (--ref, det, tests) go through the gate, not your own GPU runs: once
  CPU tests pass, submit; the queue batches everyone's branches and bisects a failure. Your own GPU runs are timing A/Bs
  and profiles: `sh scripts/gpurun.sh -g TAG CMD...` (compiles dry outside the lock first; an A/B's arms in one call,
  `gpurun.sh sh ab.sh`, or each call `-g same:KEY`; `-c` shares the GPU, for a run that times nothing). TAG: `recon`
  (both desk GPUs); the desk GPUs are recon's only: everyone else's GPU work - timing
  A/Bs, profiles, the nvrm repro, multi-GPU tests (`-g vast:4x5090`) - runs on vast, `-g vast[:TYPE]` (`-g any` does it
  for them), and heavy CPU work too. `sh scripts/gpuq.sh`: who holds and waits on each GPU.
- A microc change: build and install a new mcc (`make && make x64 && make cuda && make desk-install
  DEST=~/.local/mcc-<rev>`), test nwc against it, push microc main and nwc main together, update README's tested rev.
  Right after installing it on forlindesk2: `sh scripts/warmmain.sh ~/.local/mcc-<rev>/mcc` from a main checkout (main's
  gate with the new mcc on vast pods: it tests nwc against it and fills /data/nwc-warm for that mcc).
  Once it lands, after warmmain: `sh scripts/tunewarm.sh` from a main checkout on forlindesk2 (the priority nets tuned on
  one vast instance, `gpurun -g vast`, from a cold cache; tune picks are keyed by the mcc, so a bump leaves the cache
  untuned); it brings build/tunewarm.txt back and writes src/tune_picks.inc here: commit that through the gate.
- After integrating: delete merged branches and worktrees (local and origin), kill stale waiters on forlindesk2.
- Time every integration step. Compiling is no longer the slow part: a cold host-only compile of mega2's training step (325 kernels)
  takes 15.5 s on 16 of forlindesk2's cores, 1.6 s from the cache; mega2 inference 3.8 s, reader_v3 inference 1.5 s (2026-12-21). A gate (629 s
  median over 57) waited on the desk's CPU jobs, microc's suite above all (403 s median); it is skipped where that exact compiler
  already passed it (scripts/microctest.sh; intgate.sh `-F` runs it anyway).

## Agents
- Few agents: one or two at most; ask the user before starting more. Don't fan out because a list has many items.
- Don't stop, redirect or interrupt the B300/sm_103 agent. If it dies, resume it.
- No new pods without the user saying so.

## Commits
End messages with the session's Co-Authored-By / Claude-Session lines. Commit messages say what changed and why,
with measured numbers where it's perf.
