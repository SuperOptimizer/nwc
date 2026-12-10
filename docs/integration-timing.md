# Integration timing: the ultra batch (2026-12-09)

Where the integration agent's time went, from its timing log (`int-t.sh`: step|where|start|end|exit, epoch seconds), the
pods' `/root/int-time.log`, commit and push times (`git reflog origin/main`) and the scratch files' times. All times CST.
Pods: intu1 RTX PRO 4000, intu2 / intu5 RTX PRO 4500, intu3 / intu4 RTX 4090, b300a B300 (sm_103, shared with sm103);
forlindesk2: 2x RTX 5060 Ti and the gfx1036 iGPU.

## Before the ultra batch (reconstructed)

Approximate: from push times and the scratch files' times, not a timing log (which started with the ultra batch).

| step | where | start | end | minutes | notes |
|---|---|---|---|---|---|
| batch 1 (adaamp, winding2 → nanfix, CPU suites, tm2 suites) | laptop, tm2 | 06:20 | 08:33 | 133 | pushes 1ebb87c 07:36, e916cf7 08:33 |
| wf/fast fast track | laptop, tm2 | 10:10 | 10:28 | 18 | int-fast.sh 10:16; pushed ff6762b 10:28 |
| batch 2 (adaamp, opt4, attnbwd; microc nvrm, amd) | laptop, tm2 | 10:28 | 11:33 | 65 | merges 10:28; amd suites 11:01-11:09; never pushed |
| shard perf setup (intp1, intp2) | pods | 11:11 | 11:46 | 35 | int-shard.sh, int-perf.sh; perf-lite defined |
| batch 3 (modes, crashes, joint2, inksdk, modes2) | laptop, pods | 11:19 | 12:00 | 41 | merges 11:19-11:52; killed at 12:00 ("kill all batches") |
| idle / waiting for FINALs | — | 12:00 | 12:03 | 3 | the drain was folded into the ultra merges |

Batches 2 and 3 (about 110 minutes) produced merges but no push: their gates were overtaken by new READYs and then
cancelled for the ultra batch. Their merge resolutions were reused, so the cost was the gate runs, not the merges.

## The ultra batch

| step | where | start | end | minutes | notes |
|---|---|---|---|---|---|
| merges: allnets, jit2, sm103b, leftovers, amd's nwc commit | laptop | 12:04 | 12:06 | 2 | on top of batch 3's merges (11:19-11:52); conflicts in emit.c, jit.c, conv_cu.c, attn.c, jit_test.c |
| microc stack build + make test (core stack) | laptop | 12:03 | 12:10 | 7 | nwc/jit2, sasscb, nvrm2, amd, sm103's branch, leftovers |
| pods intu1-5 deploy + podprep (parallel) | forlindesk2 | 12:09 | 12:12 | 3 | 5 pods at once |
| mcc-fe619d3 install + to 5 pods | laptop, pods | 12:12 | 12:13 | 1 | ext copied in (mkinstall leaves it out) |
| nwc CPU suite (d6c39c3) | laptop | 12:13 | 12:15 | 2 | 111 tests, 0 failed |
| microc make test + tc5 | laptop | 12:12 | 12:21 | 9 | 1098 passed, 0 failed |
| microc x64cuda GPU=1 / GPU=amd | forlindesk2 | 12:21 | 12:22 | 1 | NVIDIA 71 pass; AMD 70 / 1 fail (api) |
| testmodes def+fp8 (intu2), mx4+go (intu5) | pods | 12:14 | 12:20 | 6 | 7 ink_* failures under fp8 / mx4 |
| ptxas reference + determinism + nancheck | intu1 | 12:14 | 12:47 | 33 | 110/111; losses and output bitwise equal |
| b300a: tcgen05 tests + testmodes def | b300a | 12:15 | 12:22 | 7 | conv_wg_det, wg_mx failed (sm_103) |
| fix: ink tests NWC_T_PLAIN (fb03d73) + reruns | laptop, intu2, intu5 | 12:18 | 12:26 | 8 | 7/7 under fp8 and mx4 |
| fix: conv_wg_det / wg_mx on sm_103 (40c5f81) + b300a rerun | laptop, b300a | 12:22 | 12:33 | 11 | |
| fix: microc api 96 KB on the gfx1036 (d186f8f) + microc gate again | laptop, forlindesk2 | 12:23 | 12:33 | 10 | NVIDIA 71, AMD 71 |
| mcc-7470373 install, CPU suite again under it | laptop | 12:33 | 12:36 | 3 | same bytes as fe619d3; 0 failed |
| tuned smoke, 31 nets x train + infer, sm_120 (intu1, 2, 5) and Ada (intu3, 4) | pods | 12:20 | 13:14 | 54 | duplicate runners on intu1 / intu3 (below) |
| solo reruns (v8in, dinovol_vit, mednext / papyrus / lasagna to intu4) | intu2, intu4, intu5 | 13:00 | 13:15 | 15 | all OK |
| push microc 7470373, nwc c21cdfb | laptop | 13:19 | 13:19 | 0 | |
| perf coverage (old ff6762b vs new c21cdfb) | intu2, intu5, b300a | 13:21 | PERF_END | PERF_MIN | own SASS def / fp8 / mx4, tuned; ptxas on perf-lite |

Gate wall time, merges to push: 12:04 → 13:19, 75 minutes, of which the tuned smoke was 54.

## Idle and waiting

- 12:22-12:47 the smoke shards waited on a stale `podsync` pin (the branch moved under them with the fixes; FAILSYNC on intu2 /
  intu5, 2 of their smoke runs lost) until int-gate.sh fell back to checking out the pinned sha: about 25 minutes of two pods.
- Duplicate smoke runners: `int-rest.sh` was launched twice on intu1 and intu3 (a relaunch while the first waiter lived), so
  two runners shared each GPU: a false out-of-memory (v8in on intu1), a dinovol_vit "no result" on intu3 and every net run
  twice, about 20 minutes of two pods. Fixed with `flock -n /root/int-gate.lock` in int-gate.sh.
- b300a waited for the sm103 agent's convbench to pause before the perf runs (about 10 minutes).
- The old tree's own-SASS perf runs failed at once (mcc-253a20d has no own encoding for atom.add.u64); restarted with the old
  tree on its shipped default, the driver (about 10 minutes of three pods).

## The coordinator's speed-ups

- Build once: one build per pod per sha (`make -s -j16`, seconds with mcc); the laptop builds once per sha. Gain: small (mcc
  builds nwc in under a minute).
- Warm cache: of limited use here. nwc's kernel cache is keyed by the mcc bytes, and the batch changed mcc, so every pod
  started cold; within a pod the testmodes, smoke and perf runs shared it. Gain: the second and later modes of testmodes
  ran in 5-6 minutes for two modes.
- forlindesk2's 5060 Tis and iGPU: the microc NVIDIA and AMD suites ran there (1 minute each), in parallel with the laptop's
  make test. Gain: about 10 minutes against running them after it.
- Overlap: CPU suite, microc gate, testmodes, the ptxas reference, the b300a shard and the smoke all ran at once on 7
  machines; sequentially that is about 3 hours of runs (testmodes 4 x 3, ptxas 30, smoke about 100 on one GPU, microc 20). Gain:
  about 2 hours.
- Monitor / until-loops instead of polling: one Monitor over the six shards' result files, silent but for results and
  failures. Gain: tokens more than minutes.

## Top 5 time sinks, and how to cut each

1. Tuned per-net smoke, 54 minutes: 31 nets x 2 tuned from a cold cache. Cut: smoke untuned (NWC_TUNE=0) for correctness and
   leave tuning to the perf run, or seed the cache by mcc version before the batch.
2. Batches 2 and 3 gated and then cancelled, about 110 minutes: Cut: freeze the batch at its first gate; READYs that arrive
   during a gate go to the next batch, not into a re-merge.
3. Duplicate runners and stale sync pins, about 45 pod-minutes: Cut: the flock (done), and gate scripts that check out a
   sha they are given rather than a moving branch.
4. ptxas reference + determinism + nancheck on one pod, 33 minutes: Cut: split the reference testmodes from the determinism
   and nancheck runs across two pods.
5. Fix-and-rerun rounds (ink, sm_103, api), about 30 minutes: Cut: run the branch's own tests under NWC_TEST_REQUIRE_GPU in
   all four modes and on sm_103 before READY, so skips that become failures show up on the branch.

## Own SASS vs ptxas on sm_120: open items (2026-12-09, mcc 3e09c02; merged with cfc96d1 as 23fe540)

Step ms on an RTX PRO 4500, own / ptxas: ssl_heads bf16 GEMM 87.0 / 68; fp8 ultra 355 / 257, ssl_heads 191 / 150,
resnet3d_ink 195 / 109, ink3d 492 / 356, lasagna 845 / 677 (ran into CUDA error 700 before 3e09c02); mx4 papyrus 309 / 247.
- Long-K GEMMs (ssl_heads bf16): k137 2048x2048x32768 10.8 ms (ptxas 4.13), k123 256x8192x32768 7.1 ms (ptxas 2.49), k2
  32768x2048x2048 4.9 ms (ptxas 3.45). The 64-bit ISETP AND fold (c8cde77, PX_NOPAND) took k137 from 23.6 ms; what is left
  is register pressure (206 regs vs ptxas's) and the main loop's schedule.
- bf16 dconv weight-gradient convs: the list scheduler blows up on them; not started.
- mxf4 dconv (papyrus mx4) and isel hoisting of loop-invariant address math: not started.
- The 3e09c02 gate ran 24 of 39 jobs, all OK (def, go, ref, mx4, fp8, det, 18 smoke). The pod was stopped for credit
  before the rest ran; the cpu suite was run on the laptop instead. Smoke not run: ultra, gambiarra, dino_train, unet25d,
  primus, resnet3d_ink, ssl_heads, guided_unet, ift3, timesformer, wind96, restore, ufsm_tiny (ultra, ssl_heads,
  resnet3d_ink and ufsm_tiny ran clean in the timing runs).
