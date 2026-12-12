# Integration rounds in under an hour

An integration round stacks the branches that are ready onto main, gates the stack (CPU suite, the GPU suite in 4 modes,
the ptxas reference, determinism, nancheck, a 1-step smoke of every net, microc's tests) and pushes main once. The ultra
batch (2026-12-09) took 4-5 h. Where the time went, what changed, and how to run a round now.

## Running a round

1. **Branches merge main often.** Snippet for agents (put it in their brief):

   > Before you report READY, and at least every few hours while you work: `git fetch origin && git merge origin/main`,
   > resolve, rebuild, rerun your tests, push. A branch that is a day behind main is the integrator's conflict, not yours;
   > one that merged main an hour ago stacks with no conflict. Report READY with the sha you pushed.

2. **Stack** (any machine with the repo; a worktree of its own, nothing pushed):

       scripts/intstack.sh wf/a wf/b wf/c ...          # onto origin/main, as int/stack-MMDD-HHMM in ../nwc-intstack-MMDD-HHMM

   It stops at the first conflict with the files listed (resolve in the worktree, `git commit --no-edit`, then
   `scripts/intstack.sh -c -w DIR`), or with `-s` skips the conflicting branches and stacks the rest (hand each back to its
   agent: "merge main, push"). Its table has each branch's merge time, files changed and conflicting files.

3. **microc**, if the round has microc branches: stack them the same way in microc (`git merge` each, or intstack.sh's
   loop by hand), `make && make x64 && make cuda`, `make desk-install DEST=~/.local/mcc-<rev>` and copy it to forlindesk2.
   Its `make test` now runs in parallel (below): 35 s on the laptop, 6 s on forlindesk2, as a gate job (`-M`).
   Then pre-warm: `sh scripts/warmmain.sh ~/.local/mcc-<rev>/mcc` on forlindesk2 from a main checkout. Kernels are cached
   per mcc, so the first gate on a new mcc compiles everything (the fb88cab bump's took 788 s against ~350 warm); this runs
   main's gate with the new mcc (-U) into /data/nwc-warm first. WARM.gated records the mcc of each passing tree, so a
   tree gated with the old mcc is not taken as covered.

4. **Gate** from forlindesk2, on two pods rented for it plus this machine's CPU (no waits for its GPUs):

       ssh forlindesk2
       cd /data/<checkout> && git fetch && git checkout <the stack's sha or a branch with scripts/intgate.sh>
       sh scripts/intgate.sh -s <stack sha> -m ~/.local/mcc-<rev>/mcc -M /data/<microc checkout> pod:auto pod:auto cpu

   `-s` takes a sha, HEAD, or a ref fetched from origin. ssh hosts get the source by `git archive` (unpushed is fine);
   pods fetch it from GitHub, so with a pod in the gate the sha must be pushed (the pod's prep fails otherwise).
   `-n` prints the plan first: the jobs, their costs, the longest-first assignment and the predicted wall time.
   Pods (`/data/nwc-pods`): `deploy.sh NAME GPU_TYPE`, `podprep.sh NAME`, and gate them with `-W nowarm`. Nothing is
   uploaded to a pod from forlindesk2: nwc and microc come from GitHub (if GitHub is down, pod gates fail). The image
   `ghcr.io/superoptimizer/ufsm-hostfs:mcc-<rev>` (microc's public package; deploy.sh's default, pinned; `:current`
   is the latest, which RunPod's template "mcc-hostfs" runs) carries mcc `<rev>` at /usr/mcc with linux-x64/ext and
   cuda; when the gate's `-m` is another rev, the pod clones microc at that rev and builds it (scripts/podmcc.sh,
   about 15 s; the image's ext reused). deploy.sh waits for ssh and terminates a pod that exits or has no ssh in
   2 min. Before renting, `spend.sh RATE [gate|general]` (locked, with a 5-minute ledger of approved rentals) checks
   the class's budget: general pods $2.50/h, gate pods (nwc-gate*) $1.50/h of their own; neither borrows.
   `pod:auto` in the host list rents a gate pod (RTX PRO 4000, else 4500) and terminates it when the gate ends; with
   the gate budget full it queues for gpu0 / gpu1 instead. One such gate measured 18 s to ssh, 21 s of prep, cold jobs
   1.0-1.5x the warm local ones, about $0.21 a pod. status.sh flags a gate pod up for over an hour as LEAKED.
   **After each mcc bump on main**, rebuild and push the image on forlindesk2: `sh /data/nwc-pods/mkpodimg.sh <rev>`
   (a fresh microc checkout at `<rev>` under /data, `make hostfs`, the pod scripts, tags `:mcc-<rev>` and `:current`,
   and deploy.sh's default once the tag pulls anonymously).
   **vast.ai** (scripts/vast/, installed with `sh scripts/vast/install.sh /data/nwc-vast`; the key is forlindesk2
   ~/vastai, never printed) has the same interface - deploy.sh, status.sh, terminate.sh, spend.sh, NAME/ssh - so
   `PODS=/data/nwc-vast` makes intgate's `pod:NAME` and `pod:auto` vast instances, and the gate queue uses it when
   /data/nwc-gateq/podsdir names it (and /data/nwc-gateq/pods is above 0; both off for now, the user's no-rentals
   decision of 2026-12-11). vast.py: interruptible (bid) instances by default, Blackwell (sm_120) only unless
   VAST_CC=any, verified hosts with reliability >= 0.95, bandwidth <= $3/TB each way, storage <= $0.30/GB/month,
   8+ cores, 30+ GB RAM; ranked by the job's cost there: rate x (hours + download time at the host's measured
   speed) + GB in and out at its $/GB, per job type (VAST_JOB: gate, bench, mega-a, mega-b, ...; vast.py PROFILES,
   mega's ~35-48 GB of crops a run): the nearly free bandwidth hosts first for anything that downloads. Never two of ours on one machine (a second bid there
   outbid our first). The image's own entry point runs (runtype "args": dropbear on 22 from PUBLIC_KEY; vast's "ssh"
   runtype replaces it and found no sshd in our FROM-scratch image), port 22 published; ssh in 17-49 s. Spend: by purpose
   (the name: gate*, perf*/pool*, mega*/train*, else general), the live rate of each class's nwc-* instances plus its
   approvals of the last 5 minutes (spend.ledger) within its cap and all of them within the total - /data/nwc-vast/caps:
   gate 1.50, perf 1.00, mega-train 2.50, general 1.00, total 2.50 $/h (the total raised to ~5 for mega's SSL
   pretraining, M3, Dec 16-27, then back) - so one purpose cannot starve another; and $5 of credit. An outbid instance is stopped by vast (status PREEMPTED, its
   disk kept) and runs again when its bid is the highest.
   **Preemption in a gate**: a remote host lost under a job (its pod listed as not running, or three ssh tries
   20 s apart unanswered) is not the job's failure: the job goes back to the queue's head for another host (twice at
   most), the lost host takes no more jobs, and the other hosts wait while any remote job is running, since it may
   come back.
   **Gates on vast alone** (GATEQ/gpus empty, GATEQ/podsdir /data/nwc-vast, GATEQ/pods N): N pods, the first
   `pod:auto=big` (30 GB or more: a 5090 or a PRO 6000, for dinovol_vit's 24 GB train), the CPU suite on them too; a
   bisection's half one pod. No pod to be had: the gate tries every 2 min for 30 min, then borrows gpu0 once. The
   summary gives each pod's rate, time up, GB in and out (/proc/net/dev) and cost, and PODS/usage.log keeps them. The
   first full one (2026-12-11): 39 jobs on a 5090, a 5060 Ti and a PRO 4000, 0 failed, 371 s of jobs, 659 s in all,
   $0.10, 0.03 GB pulled (code and mcc from GitHub, kernels compiled cold). acc:winding runs on a pod from the
   private HF copy of its references (verditelabs/nwc-refs, zstd: scripts/vast/hfrefs.py uploaded them once, niced
   and throttled; scripts/refs.sh fetches them once per instance, the token over ssh's stdin into a 600 header
   file, deleted after) and the public checkpoint (scrollprize/winding_surface_model).
   **Timing on vast**: `scripts/gpurun.sh -g vast[:TYPE] CMD` (scripts/vast/run.sh) runs CMD on an instance of the
   warm pool (nwc-poolN, class perf: one reused while free, else one rented, at most 2; idle 20 min, sweep.sh destroys
   it) in this checkout's commit as GitHub has it - push first - built there with the README's mcc and the
   instance's own kernel cache; an untracked script of CMD's (ab.sh, <= 64 KB) goes along, data never does. TYPE: big
   (30+ GB), or NxGPU (4x5090, 8xPRO6000: a multi-GPU box; deploy records its pcie_bw, gpu_lanes and the container's
   topology in /data/nwc-vast/NAME/p2p.txt, peer access being the multi-GPU code's own check). First run: ufsm_tiny
   train on a pooled PRO 4000, 15 s to ready, 6 s to run.
   **Budget** (/data/nwc-vast/budget): a cumulative budget per phase - setup $100 (all testing and setup, the user's
   2026-12-11), then fullrun $1,000 once the user tops up and says go (its line given the credit then; `phase
   fullrun`). Spent = the phase's start credit - the credit; warnings at 50, 75 and 90 % in budget.log and every spend
   line; at 100 % nothing but gates is rented.
   **Long training** on interruptible instances: `scripts/vast/train.sh NAME CMD` (in /data/nwc-vast, setsid nohup)
   rents nwc-NAME (heavy ranking, 150 GB disk), sets up the training repo (TRAIN_REPO, SuperOptimizer/mega, with its
   submodules) and mcc from GitHub, and runs CMD with NWC_CKPT_DIR=/root/ckpt, restarting it whenever the instance is
   back after an outbid (it resumes from /root/ckpt; the bid goes up 15 % every 15 min while it is down, to
   TRAIN_MAXDPH). Checkpoints come down to /data/mega/ckpt/NAME every 10 min, a record only: nothing is uploaded to an
   instance, so an instance lost for good is replaced by one that resumes from TRAIN_RESUME_URL (a repo CMD pushes
   checkpoints to and fetches them from) or starts over.

5. **Push** main when the summary says PASS (the gate does not push). A passing gate has also refreshed the warm cache.

## The gate (scripts/intgate.sh)

- **Hosts:** `gpuN` (a GPU of this machine), `cpu` (CPU jobs: the CPU suite, microc), `pod:NAME` (through
  /data/nwc-pods/NAME/ssh), `ssh:HOST[:DIR][@N]`. Local hosts share one checkout, one build and one cache.
- **Jobs** (scripts/intgate-host.sh): `mode:def|fp8|mx4|go` (the GPU suite, `NWC_TEST_REQUIRE_GPU=1`: any skip that is
  not an `NWC_T_HW` test's fails; checked by the script as well, for checkouts whose nwc does not), `ref` (def under
  `NWC_SASS=ptxas`, its own mcuda cache), `det`, `nan:vesuvius_ps128`, `nan:fiber`, `cpu`, `smoke:NET` for every
  examples/nets/NET.c (train 1, then infer 1: exit 0, a result line, a finite loss), `microc`.
- **Scheduling:** one queue, longest first; a host takes the next job it can run when it is free (LPT list scheduling).
  Costs come from the last run's measurements (`<warm>.times`, appended by every run) and else from
  scripts/intgate-costs.txt, which also gives a job's least GPU memory (dinovol_vit's train step does not fit 16 GB: it
  needs a pod). A job needing more than the largest GPU of the run has (every GPU's memory known) is "skipped", and the
  gate can still pass; any other job no host ran (a host down, its prep failed) is "not run", and the gate fails.
- **Locks:** a host's prep takes it for its run (its lock file free and no live run in its owner file, then the owner
  file), every job takes the lock for its time and runs only while its run owns the host, and the run gives the host up
  when its queue is done. A relaunched gate, or a second one, waits for the host (`LOCKWAIT` s, default 3600, then "host
  busy") instead of doubling up (the ultra batch's duplicate waiters: 20 min and false OOMs); a dead run's ownership is
  stale (its intgate.sh gone, or 4 h without a job on a remote host). No wrapper loops around the gate are needed.
- **Queue** (scripts/gateq.sh): a gate on this machine's own hosts (`gpuN`, `cpu`; no pod or ssh host) is queued, not
  run: one runner gates the queued commits that ask for the same options and compiler as one run (first come, first
  served; warm runs last), merged onto origin/main (up to `GATEQ_MAX`, 6), and bisects a failing batch until each commit
  has its own verdict. Opt-in (`GATEQ_PRECHECK=1` in the runner's environment, or a file `/data/nwc-gateq/precheck`), off by
  default: before a gate takes gpu0, its merged tree is **prechecked on the CPU** (scripts/drycheck.sh: 2-3 min past its
  build on a quiet host, 1417 s under a load of ~117 - longer than a gate, so not every gate pays for it): built, then every kernel of the GPU suites (def fp8 mx4 go) and of every
  smoke dry-compiled (`MCUDA_DRY=1`, the warm cache, `-j 16`, niced). A kernel mcc refuses fails it at once: a batch's
  failure prechecks each commit merged onto main alone, fails those that do not compile and prechecks the rest again as a
  batch (each passing alone: its halves). Logs in `/data/nwc-gateq/log/pre` (4cdfb2c's undeclared
  `v4` took a batch's gate, gpu0 and two pods 11 min to find; dry, the CPU finds it alone). `--land` (first argument, or
  `GATEQ_LAND=1`) makes it a merge queue: a passing commit is pushed to
  main by the queue - the gated commit itself when main has not moved, else merged onto the newest main when no file it
  changes is one main changed since (otherwise gated again on the newest main, twice at most) - and warmmain runs for a
  main the gate did not warm. A warm run queued for a main that has moved on is dropped. The waiting
  intgate.sh prints the gate's output as it runs and exits with its commit's verdict. A commit alone is gated as it is; a
  merge whose tree a full gate passed passes at once; a gate whose waiters were all killed is stopped. `scripts/gateq.sh
  list` shows the queue; `GATEQ=0` (or `INTGATE_DIRECT=1`) runs the gate directly. A `pod:auto` gate whose pods
  cannot be rented (the gate pods' budget) queues as well. `/data/nwc-gateq/gpus` holds the local GPUs the gates use
  (gpu0) and `/data/nwc-gateq/pods` the pods each adds (2). A queue GPU's lock is `/tmp/intgate-q-gpuN.lock`; the old
  one, `/tmp/intgate-gpuN.lock` (the agents' gpurun.sh lock), is held for the queue while a gate is queued or running
  (`gateq.sh hold`: a holder per listed GPU, which waits for the agents' jobs already on it, stops any past
  `GATEQ_GPU0_CAP` seconds (1800) from its start, and gives the GPU back once the queue has been empty for 30 s), so an
  intgate.sh from an old or foreign checkout (no queue, only the old lock) finds gpu0 busy instead of gating outside the
  queue (2026-12-11: one from /data/perf-repo did), and the runner starts a batch only once the holder has it. While the
  runner lives it also holds gpu0's new owner file, so a direct gate (INTGATE_DIRECT=1) waits for gpu0 instead of taking
  it between batches.
  Batches: every queued request that shares a compiler and options is one gate (up to `GATEQ_MAX`, 6); a request that
  arrives while a gate runs joins the next. One that merges with main but conflicts with a batch-mate waits for the next
  batch (once, then first in it); one that does not merge with main fails at once. A landing commit gated again because
  main moved is merged onto the newest main (2026-12-11: 845a3730, gated alone twice, passed on its cached tree and
  never landed).
- **Submitting (keep the queue short):**
  - Batch your own finished changes into one branch per submission.
  - Don't submit a branch that another of your queued branches already contains: withdraw the older request
    instead, by killing its submitter's PID (the number after the `-` in its `/data/nwc-gateq/req` name, a
    `gateq.sh submit` of yours; its TERM trap removes the request).
  - A fix to the gate itself, when main's gate fails every request: `GATEQ_FRONT=1 sh scripts/intgate.sh --land ...`
    puts it ahead of the queue (one-shot; not for ordinary changes). Requests the same bug dooms can be stopped with a
    FAIL verdict naming it (write `res/ID`, then remove `req/ID`): their waiters exit, to resubmit after the fix.
  - Keep a microc change and its nwc side together in one mcc bump, so that no branch gates alone on a different mcc
    than README's. (2026-12-11: three of one agent's branches, each containing the one before, queued separately.)
- **GPU use on forlindesk2:** correctness goes through the gate - every test mode, the smokes, acc:winding and
  acc:winding-untuned run there, so an agent's own --ref, det or test runs before a gate are duplicate work: once CPU
  tests pass, submit (the queue batches and bisects). Agents' own GPU runs are timing A/Bs and profiles:
  `sh scripts/gpurun.sh CMD...` (a dry run first, MCUDA_DRY: its kernels compiled into the cache outside the lock; then
  CMD under the GPU's lock with nothing left to compile). `-g any` (the default) takes whichever unreserved GPU frees
  first, waiters first come first served; gpu0 only while no gate is queued and gating (a request with no runner holds
  nobody off), and a job on gpu0 is stopped (exit 143, its output says so) once it has run 30 min and a gate is waiting.
  A reserved GPU (/data/nwc-gateq/reserve-gpuN, "TAG [MEMBER...]") is its tag's and, a pool, its members', the
  first member's jobs served ahead of the others' whatever their age: `-g TAG` or `-g MEMBER` (or GPURUN_OWNER) takes
  it, `-g N` of it refuses others, `-g any` leaves it out. Since 2026-12-11 forlindesk2 is mega's and recon's: gpu1
  "mega", gpu0 "recon mega" (`-g mega`: gpu1 then gpu0, ahead of recon's; `-g recon`: gpu0), gates run on vast pods, and
  anyone else's `-g any` runs on vast (`-g vast`).
  An A/B's arms share a GPU: run them all in one call (`gpurun.sh sh ab.sh`), or give each call
  `-g same:KEY` (the first takes any GPU, the rest wait for it). A timing run has its GPU alone; `-c` marks a run whose result does not depend on timing: such runs
  share a GPU (never with a timing run) within its memory, each with its NWC_VRAM (default 4096M). `sh scripts/gpuq.sh`
  shows both GPUs: holders, shared jobs, waiters. 2026-12-11: gpu1 had 9 waiters while gpu0 sat idle between gates.
- **Output:** `WORK/time.log` (`step|host|start|end|exit|note`, epoch s: prep, seeding, build, every job),
  `WORK/jobs/<job>.out`, the logs on the host (`out/<job>/`), and `WORK/summary.txt`: every job's host, result, wall and
  predicted seconds, each host's busy and idle time, the wall time, PASS / FAIL. Exit 0 on PASS.

## Warm caches

- **Canonical cache:** forlindesk2 `/data/nwc-warm` (`-W`). It holds NWC_CACHE: the kernels (`.ptx`, `.so`), tune picks
  (`tune/`), schedules (`sched/`), test times, and mcuda's machine code (`mcudahw/`, `mcudahw-ptxas/`: own SASS and
  ptxas's, keyed by the PTX). Every host's cache is seeded from it: local hosts by hard links (instant; the driver's own
  cache and the logs, which are written in place, are copied), remote ones by a tar shipped once per warm cache (its
  `.warm-id`). A passing run replaces it with its own cache (pods' new files pulled back first; files unused for 14 days
  dropped); `-N` leaves it.
- **Tune picks are safe across versions.** A pick's key is the kernel's source, the device, the instruction, and now the
  compiler (a hash of mcc's bytes) and a `TUNE_EPOCH` raised when what a pick means changes; a GEMM's key also covers its
  candidate list (its pick is an index into it). A conv pick is also checked against the current parameters
  (`nwc_conv_variant`) and a GEMM pick against `nwc_gemm_ok` when read. So a cache from another round never applies a
  pick made for other kernels or by another mcc: they simply miss.
- **Pods:** no cache, ever: the image carries none and nothing is uploaded (a pod's uplink from here is ~0.5 MB/s);
  pods compile cold (`-W nowarm`). Their new cache files are still pulled back into a passing run's warm cache.

## Cheaper smoke

The smoke's cost was the JIT and tuning, not running (dinovol_vit train: 235-544 s of wall for a 1.2 s step).

- Most nets run `NWC_TUNE=cached NWC_SEARCH=cached`: cached tune picks and schedules where there are some, the
  heuristic's tiles and schedule 0 elsewhere, no tuning or schedule search.
- The nets that met tuner bugs (`-t`, default papyrus, dino_train, ift3, restore, wind96) run `NWC_TUNE=fresh`: the tuner
  and the schedule search run whatever is cached (picks and schedules ignored and replaced), so a tuner change is
  exercised every round. `-t all` tunes every net.

## Where the time went, before and after

TIMINGS

## Still to do

TODO
