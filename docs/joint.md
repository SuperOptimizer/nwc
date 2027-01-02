# Joint search (`NWC_JOINT`)

`NWC_JOINT=1` (or `NWC_PREC=search` together with `NWC_GRAPHOPT=search`; `NWC_JOINT=0` never) replaces the sequence

    graphopt (roofline + kappa, sites at a placeholder fp8) -> prec.c (schedule 0) -> schedule search (on the chosen precision) -> memory plan

with one search over graph rewrite x per-tensor precision x schedule (fusion, recompute, Winograd, conv kernel, layouts),
each candidate checked against the memory it would need. Off by default; `src/joint.c`, `src/prec.h` (prec.c's pieces it
reuses), `src/joint.h`.

## What each pass misses alone

| interaction | sequential | joint |
|---|---|---|
| a fusion only worth doing at fp8 (`SC_MAT` / `SC_STORE`: recompute an operand in the conv's staging, or store it once) | the schedule search sees only the precision prec.c picked at schedule 0 | every (precision, schedule) pair is costed; the best few are timed |
| a rewrite that changes which tensors can go to fp4 | graphopt decides with every site at fp8, then prec.c calibrates the rewritten graph only | each graph is calibrated on its own tensors and gets its own precision candidates |
| Winograd versus fusing the epilogue (`SC_DIRECT`) | decided after precision (Winograd is bf16 only: an fp8 operand rules it out) | Winograd at bf16 against the block-scaled direct conv at fp8 in the same ranking |
| recompute that frees memory | the plan is fixed after everything else | a candidate's model cost includes its memory plan's recompute / offload estimate; one that would not fit is dropped, not run |

## The search

The search runs f32 programs: the calibration's and the reference's. Where they do not fit the device (planned, with everything
recomputed or offloaded that can be: mega2 at its patch on 16 GB needs 18.2 GB at the least, its bf16 step 15.1) there is no
search: a line on stderr says what was needed and what there is, and the run goes on as without `NWC_JOINT` (`nwc test
joint_nofit`), its first step's program held besides the later ones': mega2's step is about 1.4 % longer so (1,087 against 1,072 ms on an
RTX 5060 Ti, 2.8 GB offloaded instead of 2.7). The run ended there before.

1. **Graphs**: the step's own and graphopt's proposal: the same equality saturation and extraction, the rules
   backward-eliminated under the model below (`nwc_gopt_propose`), not accepted by graphopt's own threshold.
2. **Precisions**: per graph, prec.c's calibration on that graph's tensors (one f32 run with the sites' samples), its
   five candidates (bf16 cap, fp8 cap, fp8 with bf16 weights, gradients at fp8, uncapped) plus all-f32.
3. **Model ranking**: every (graph, precision) is lowered dry at schedule 0 and costed; the best three get a coordinate
   search over the schedule bits on the model (two rounds). Lowering is cheap (30-45 lowerings of an 8k-node training graph
   in 0.4-0.5 s); a program whose arena would not fit next to what the device holds is dropped.
4. **Validation on the device**: the f32 reference is built, timed and timed kernel by kernel, and runs prec.c's A/B
   reference (two runs of `NWC_PREC_STEPS` steps, the tolerance from their agreement). Then, best model cost first, up to
   `NWC_JOINT_TOPK` (4) distinct (graph, precision) pairs, each at its best schedule by the model, are built (cached kernel tiles, as prec.c's trials) and timed, each kernel timed too; after
   each the model is recalibrated and every remaining candidate re-costed. A candidate 3% faster than the best so far runs
   the A/B (prec.c's test, unchanged: each output averaged over the last half of the steps within `NWC_PREC_TOL` relative of
   f32's, or twice f32's own deviation; a deviation in the upper half of the limit measured twice more, the largest
   counting: `NWC_PREC_REPEAT`), against the f32 step of the candidate's own graph (run once per graph, as prec.c
   on the graph graphopt chose: what the check bounds is the precisions, the rewrites being exact up to rounding). A (graph, precision) is A/B-checked once whatever its schedule; a precision whose
   every site is at least as coarse as one that failed on the same graph is ruled out without a run. Stops when the model says no candidate
   left can beat the best by more than 10% of its cost.
5. **Schedule refinement**: from the winner, one schedule bit at a time, on the device: the first round times every bit
   (as the sequential schedule search does: the model ranks schedules worst, Winograd against direct convolution above
   all), the second only those the model puts within 10% of the winner. This replaces the sequential schedule search.
6. **Tuned finalists**: the trials so far run on the tuner's cached kernel choices and defaults elsewhere, while a step tunes
   its program. A candidate whose kernels were tuned before (the step's own f32 program, by any earlier run) is timed at its
   best, one new to the tuner at its defaults: the trial ranks them unfairly (below). So the winner and up to `NWC_JOINT_TUNE`
   (3) other passing candidates (an A/B-passed precision, or f32) of distinct graph and precision within `NWC_JOINT_TUNE_GAP`
   (30%) of it, nearest first, are built as a step would build them (their kernels tuned) and timed again; the fastest wins
   (by 1%). A finalist is skipped when it could not win even if tuning made its untuned kernels (`kern.untuned`, their
   measured times summed) `NWC_JOINT_TUNE_GAIN` (35%) faster. The winner's tuning is the step's own, done here.
7. **Cache**: the choice (graph, precision string, schedule) per graph key, knobs and device in `<cache>/joint` (the rewrite
   beside it as graphopt's plan file), and per graph fingerprint in memory. Later steps replay it; the program is lowered under
   its schedule (`nwc_sched_force`, NWC_SEARCH not run) and the tuner tunes the winner's kernels as usual.

Bounds: `NWC_JOINT_MS` (300000) for the whole search (a build is not begun if the slowest so far would overrun it); the model
phase at most a quarter of it. Under `NWC_DEVICES > 1` without a cached choice: f32, no search (as prec.c).

## The cost model

A kernel costs:

- its **measured time**, when a kernel of the same signature (kind, shapes, reduction, conv geometry, formats, Winograd,
  multi-output, its expression with buffers by type and size, not slot number) was timed on this device: by the joint search's
  per-kernel timing (events around each launch, min of 2) or by the tuner (its best GEMM / direct-conv candidate);
- else launch (3 us) + its roofline time (max of DRAM bytes / measured bandwidth, MACs / the tensor rate of its precision)
  x its class's measured inefficiency. Classes: kernel kind (map, map with a reduction, depthwise, scatter, GEMM, direct conv,
  Winograd conv, weight gradient, format writer, attention) x precision (f32, bf16, fp8, fp4). A class's inefficiency is
  (sum of measured times less launches) / (sum of roofline times) over its measured kernels, with a prior worth 2 ms of
  roofline time (map 1.3, GEMM / conv 1.8, attention 2.5, ...).

A program costs the sum x the measured ratio of whole-program time to summed kernel times (overlap, gaps), plus its memory
plan's recompute / offload estimate. Measurements persist in `<cache>/tune/<hash>` (`NWC_JOINT_KT` names another file), so
the model improves across nets and runs. Updates are incremental: each candidate keeps its kernels' signatures and roofline
times, so recalibrating after a measurement re-costs every candidate without lowering again, and a kernel already measured
costs exactly what it measured.

This is also graphopt's missing measured-time cost model: in the joint search graphopt's backward elimination costs its
lowerings with it, and `NWC_GRAPHOPT_COST=measured` uses it in plain `NWC_GRAPHOPT` too.

## Knobs

`NWC_JOINT` (`1`; unset: on when `NWC_PREC=search` and `NWC_GRAPHOPT=search`; `0` off), `NWC_JOINT_DIMS` (letters searched:
`g` graph, `p` precision, `s` schedule; default `gps`), `NWC_JOINT_TOPK` (4), `NWC_JOINT_MS` (300000), `NWC_JOINT_VERBOSE=1`,
`NWC_JOINT_CACHE=0` (search again), `NWC_JOINT_KT` (the kernel-time table), `NWC_JOINT_TUNE` (3), `NWC_JOINT_TUNE_GAP` (0.3),
`NWC_JOINT_TUNE_GAIN` (0.35). prec.c's `NWC_PREC_BUDGET`, `_TOL`, `_STEPS`, `_REPEAT` (2) and graphopt's knobs apply.

Tests: `joint_search` (prec_test.c: the A/B'd choice trains like f32, the cache reproduces it), `joint_gopt` (gopt_test.c:
both graphs calibrated, lowered and costed; the choice trains like the plain graph).

## Results

Configs (each a fresh search cache, all from one primed compile cache; `NWC_GEMM=bf16`; step_ms of the example, 20 steps):
B0 main plain; B1 main `NWC_PREC=search`; B3 main `NWC_PREC=search NWC_GRAPHOPT=search` (the sequential pipeline: graphopt,
then prec.c, then the schedule search); joint `NWC_JOINT=1`. "best" is the best of B0, B1 and B3 for that net. Search
seconds are the first run's wall time less B0's warm wall time (compiles included).

### Round 2 (tuned finalists, the A/B repeat, rotary tables memoised)

**RTX PRO 4500 (one RunPod pod, SECURE), the build of wf/joint2.** B0 / B1 / B3 run the same build with `NWC_JOINT=0` (so
the A/B repeat and the memoised rotary tables are in every column). step_ms: min over the search run and 3 warm runs;
"device" is `NWC_HOSTTIME`'s wait for the device plus enqueue, a step's mean (min over runs; joint's warm runs count the
build of its program in that mean, so only B0 / B1 / B3 are shown where it inflates joint's).

| net | mode | B0 | B1 prec | B3 gopt+prec | joint | joint / best | search s: B1 / B3 / joint |
|---|---|---|---|---|---|---|---|
| ssl_heads | infer | 62.3 | 54.2 | 62.3 | 62.0 | (1.144) | 1 / 7 / 19 |
| ssl_heads | train | 70.1 | 70.2 | 70.0 | 67.3 | **0.960** | 2 / 15 / 35 |
| hybrid21 | infer | 39.4 | 39.7 | 39.6 | 39.7 | 1.007 | 20 / 34 / 74 |
| reader_v3 | infer | 24.6 | 24.7 | 24.8 | 24.7 | 1.004 | 25 / 38 / 80 |
| kaggle_surf | infer | 115.4 | 115.6 | 115.4 | 115.4 | 1.000 | 67 / 64 / 129 |
| fiber | train | 247.8 | 248.8 | 258.5 | 249.0 | 1.005 | 165 / 521 / 238 |
| resnet3d_ink | train | 36.0 | 34.2 | 32.3 | 32.3 | 0.999 | 186 / 193 / 94 |
| ift3 | train | 36.1 | 31.9 | 32.2 | 31.2 | **0.980** | 168 / 101 / 159 |
| dinovol | infer | 51.8 | 51.8 | 52.1 | 52.0 | 1.004 | 38 / 46 / 82 |
| guided_unet | infer | 17.1 | 17.1 | 17.1 | 17.1 | 1.003 | 23 / 26 / 57 |
| vwt | infer | 96.7 | 97.1 | 97.1 | 97.1 | 1.004 | 55 / 45 / 51 |
| gambiarra | train | 85.2 | 85.6 | 84.6 | 84.7 | 1.002 | 93 / 234 / 178 |
| unet25d | train | 50.3 | 50.8 | 50.9 | 50.7 | 1.009 | 89 / 61 / 51 |
| hecate96 | train | 65.5 | 60.4 | 58.0 | 57.9 | 0.999 | 509 / 977 / 366 |
| ink3d | infer | 31.1 | 31.3 | 27.1 | 27.0 | 0.996 | 107 / 146 / 96 |
| dino_train | infer | fail | fail | fail | fail | NA | (mcuda error 700 loading a kernel, B0 too; runs on the 5060 Ti) |

Geomean joint / best over the 14 rows besides ssl_heads infer: 0.998, the worst 1.009 (unet25d train; device time
41.52 against 41.50 ms). ssl_heads infer runs one program in every config (below): its 1.144 is the step's spread. Where
the device times are close the step_ms spread between processes (0.5-1% here, pod-to-pod far more) decides the sign.
The pod was stopped before lasagna, vesuvius_ps128, mednext and timesformer (credit).

RTX 5060 Ti (forlindesk2, shared, the same build less the rotary memo for the first four): hybrid21 infer 1.000, reader_v3
infer 0.999, ift3 train 1.018 (device 1.008), ssl_heads train 0.956, kaggle_surf infer 1.001, resnet3d_ink train 0.993,
ssl_heads infer 1.020 (device 1.011).

What the round found:

- **The device-time objective and the step disagreed because the trials are untuned.** A trial builds its program with the
  tuner's cached kernel choices and defaults elsewhere (`nwc_jit_trial`). The bench primes the cache with B0 (the original
  graph at f32), so that program's trial is tuned and every other one is at its defaults. Tuning a rewrite's kernels:
  hybrid21 infer 95.7 -> 82.3 ms (RTX 5060 Ti; the original 80.9), 39.5 -> 34.1 ms (PRO 4500; 33.4), reader_v3 infer
  50.7 -> 44.6 ms (44.1), ssl_heads train 70.0 -> 64.8 ms (67.5: the rewrite wins once tuned; round 1 kept the original,
  1.04 against B3). Host time (graph build, uploads, downloads) is the same for every candidate of a net and does not
  reorder them; the example's step is the device time plus 4-8 ms of host work on these nets. So the joint search now tunes
  its finalists (step 6 above): the trial picks the candidates, the tuned time picks the winner. On the current main the
  rewritten hybrid21 / reader_v3 graphs lose by 1-2% once tuned, and joint keeps the original (round 1's build, before
  wf/nanfix, had the tuned rewrite ahead: B3's 71.9 against 75.6 ms).
- **The A/B near its limit**: ift3 train's all-mx4 measured 8.6e-3, 1.18e-2, 1.29e-2 (limit 1e-2) in three processes in
  round 1. A deviation in the upper half of the limit is now measured three times, the largest counting: B1, B3 and joint
  then agree run to run (9.05e-3 in both B1 and B3 on the 5060 Ti; on the PRO 4500 B1 / B3 keep fp8 gradients at 7.2e-3,
  joint all-mx4 at 9.8e-3, both within the limit on every repeat).
- **ssl_heads infer** has no precision sites and every config runs the same program (graph 0, schedule 0, 11.55 ms on the
  device); its step is the 1.07 GB output's download (42-56 ms of a 54-67 ms step on the PRO 4500, 79% of the step on the
  5060 Ti), which varies by 25% between processes of the same program. Round 1's 1.18 was that spread. ssl_heads train: the
  tuned rewrite wins (0.96).
- **kaggle_surf infer's spread** was host time: each step rebuilt the ViT's rotary tables (48 `nt_rope3` calls, 2.2M
  cos / sin / pow), 70-80 ms of graph build on the 5060 Ti's host and more on a pod's shared vCPUs, before the device starts.
  `nt_rope3` now keeps its last 8 tables: graph build 81 -> 6 ms, the step 312 -> 246 ms (5060 Ti) and 230-260 -> 115 ms
  (PRO 4500), every config alike.

Search time: joint's includes tuning its finalists (the winner's tuning is the step's own, which B1 / B3 do after their
search too). Where a rewrite is close it tunes the rewrite as well, 5-90 s. Against B1 / B3 (PRO 4500, table): below or level with the
cheaper of the two on the large training steps (resnet3d_ink, hecate96, ink3d, unet25d), above both on the small inference
steps whose rewrite gets tuned (hybrid21 74 s against 20 / 34, reader_v3 80 against 25 / 38, kaggle_surf 129 against 67 /
64).

Default on: not yet. Joint is level with or ahead of the best flag on the 14 nets measured (geomean 0.998, none above
1.009), but 12 of the 30 nets x 2 modes were not rerun, dino_train infer fails on main on the PRO 4500, and turning it on
by default also turns on the precision search (reduced precisions chosen without being asked for) and a first-run search
of 20-370 s per graph, with the test suites then searching every graph unless they set `NWC_JOINT=0`. The proposal:
`NWC_JOINT` on by default on the GPU backend with `NWC_JOINT_MS` 120000 once the remaining nets are rerun.

### Round 1 (before the tuned finalists)

**RTX 5060 Ti (forlindesk2, GPU 1, `NWC_JIT_PROCS=4`), the final build.** The nets narrowed to those where the pod
sweep below showed joint and sequential choices differing. Each step_ms is the min over the search run and 3 warm runs.

| net | mode | B0 | B1 prec | B3 gopt+prec | joint | joint / best | search s: B1 / B3 / joint |
|---|---|---|---|---|---|---|---|
| hecate96 | train | 114.1 | 114.6 | 114.6 | 90.6 | **0.794** | 184 / 113 / 427 |
| resnet3d_ink | train | 63.2 | 61.8 | 59.9 | 58.2 | 0.971 | 151 / 145 / 143 |
| dino3d | infer | 55.5 | 55.3 | 55.5 | 55.5 | 1.003 | 140 / 82 / 58 |
| ssl_heads | infer | 128.7 | 128.3 | 127.9 | 128.1 | 1.001 | 1 / 6 / 8 |
| reader_v3 | infer | 44.1 | 44.3 | 42.7 | 44.5 | 1.043 | 21 / 74 / 28 |
| hybrid21 | infer | 75.6 | 75.6 | 71.9 | 75.6 | 1.051 | 9 / 36 / 23 |
| ift3 | train | 61.0 | 50.8 | 49.2 | 52.8 | 1.072 | 143 / 173 / 152 |

(hecate96, dino3d and ift3 ran on the build before "each rewritten graph timed at f32"; it changes nothing for them:
their rewritten graph was timed anyway.)

- hecate96 train: the precision joint picked is one of prec.c's five candidates (A/B deviation 2.3e-3),
  but prec.c, trying them in its fixed order under its budget, kept f32; joint ranks the five by the model and times the
  best first: x1.16 on the trial, -21% per step.
- hybrid21 infer and reader_v3 infer: graphopt (B3) accepts its rewrite because at the placeholder fp8 its timing says
  59.8 -> 56.3 ms; at f32, which is what prec.c then keeps (every reduced precision fails the A/B), the rewritten program
  is slower on the device (joint times it: 77.7 against 66.9 ms; B3's own schedule search measures 77.9 ms). Joint keeps the
  original graph, B3 the rewrite, and the example's step_ms, which includes the inference step's host side, ranks them the
  other way round. The device-time objective and the end-to-end step disagree here; joint follows the former.
- ift3 train: the A/B is noisy near its limit. B3's prec.c accepts all-mx4 on the original graph (deviation 8.6e-3, limit
  1e-2); joint's run of nearly the same candidate measured over the limit, and joint kept fp8 on the rewritten graph.

**RTX PRO 4500 (5 RunPod pods, all 30 nets x 2 modes started, 41 finished before the account ran out of credit).** The
step_ms is the min over the search run and one or three warm runs. `*`: joint from an earlier build (before the per-graph
A/B reference, the f32 timing of the rewritten graph and the full first round of schedule bits); "fail" is an example that
fails on main too (OOM, NaN), or one cut off.

| net | mode | B0 | B1 prec | B3 gopt+prec | joint | joint / best | search s: B1 / B3 / joint |
|---|---|---|---|---|---|---|---|
| dino3d | infer | 29.5 | 25.3 | 25.7 | 25.5 * | 1.007 | 104 / 127 / 145 |
| dino3d | train | 129.1 | 129.8 | 112.3 | 110.0 * | 0.979 | 714 / 1847 / 493 |
| dino_train | infer | 45.3 | 48.2 | 48.1 | 46.3 * | 1.023 | 23 / 34 / 38 |
| dino_train | train | 120.4 | 105.3 | 105.4 | 105.3 * | 1.000 | 102 / 106 / 118 |
| dinovol | infer | 181.2 | 177.7 | 181.0 | 181.4 | 1.021 | 36 / 42 / 70 |
| dinovol | train | 301.6 | 303.4 | 304.7 | 303.0 * | 1.004 | 102 / 307 / 98 |
| dinovol_vit | infer | 60.7 | 61.0 | 61.3 | 61.2 * | 1.008 | 13 / 12 / 12 |
| dinovol_vit | train | 337.4 | 338.5 | 339.2 | 338.0 * | 1.002 | 137 / 108 / 103 |
| fiber | infer | 52.2 | 48.0 | 48.6 | 48.5 * | 1.010 | 130 / 97 / 71 |
| fiber | train | 231.8 | 232.9 | 209.2 | 231.5 * | 1.107 | 163 / 504 / 260 |
| gambiarra | infer | 17.8 | 17.9 | 17.9 | 17.9 | 1.002 | 66 / 72 / 95 |
| gambiarra | train | 82.1 | 82.3 | 81.5 | 82.6 | 1.013 | 116 / 259 / 153 |
| guided_unet | infer | 16.3 | 16.4 | 16.5 | 16.6 * | 1.022 | 25 / 27 / 28 |
| guided_unet | train | 76.5 | 76.7 | 76.8 | 77.2 * | 1.009 | 66 / 162 / 61 |
| hecate96 | infer | 16.3 | 11.6 | 11.7 | 11.7 | 1.011 | 170 / 83 / 102 |
| hecate96 | train | 59.7 | 51.3 | 60.7 | 50.1 * | 0.977 | 547 / 137 / 446 |
| hybrid21 | infer | 35.5 | 35.8 | 34.4 | 35.7 * | 1.039 | 21 / 86 / 31 |
| hybrid21 | train | 176.3 | 176.4 | 183.4 | 176.8 | 1.003 | 130 / 552 / 205 |
| ift3 | infer | 9.8 | 9.8 | 10.1 | 9.9 | 1.004 | 23 / 25 / 27 |
| ift3 | train | 34.3 | 29.6 | 31.3 | 30.4 * | 1.029 | 231 / 189 / 212 |
| ink3d | infer | 29.4 | 29.8 | 29.8 | 25.6 | 0.869 | 241 / 160 / 782 |
| kaggle_surf | infer | 248.9 | 233.9 | 229.9 | 256.0 | 1.114 | 199 / 90 / 134 |
| kaggle_surf | train | 352.6 | 353.4 | 353.6 | 355.3 * | 1.008 | 90 / 87 / 89 |
| lasagna | train | 232.1 | 215.7 | 221.9 | 192.0 | 0.890 | 445 / 357 / 476 |
| mednext | infer | 93.4 | 93.7 | 95.8 | 93.7 * | 1.004 | 44 / 177 / 40 |
| mednext | train | fail | fail | fail | fail | NA | 5 / 41 / 1 |
| papyrus | infer | fail | 90.3 | 90.9 | fail | NA | 65 / 43 / 39 |
| papyrus | train | fail | fail | fail | fail | NA | -5 / 29 / -8 |
| reader_v3 | infer | 23.8 | 23.7 | 23.8 | 25.8 | 1.090 | 32 / 42 / 55 |
| reader_v3 | train | 109.5 | 109.9 | 113.2 | 109.7 | 1.002 | 103 / 370 / 117 |
| resnet3d_ink | train | 32.9 | 31.6 | 30.3 | 31.9 | 1.052 | 195 / 197 / 94 |
| restore | infer | 9.3 | 9.3 | 9.4 | 9.3 | 1.008 | 26 / 25 / 27 |
| ssl_heads | infer | 78.9 | 66.4 | 80.4 | 78.4 | 1.182 | 2 / 7 / 13 |
| ssl_heads | train | 66.8 | 66.6 | 63.7 | 66.5 | 1.044 | 2 / 40 / 20 |
| timesformer | infer | 23.2 | 23.3 | 23.2 | 23.1 | 0.996 | 14 / 11 / 12 |
| timesformer | train | 93.5 | 93.6 | 94.2 | 94.0 | 1.005 | 29 / 23 / 25 |
| ultra | infer | 20.6 | 20.7 | 20.6 | 20.6 | 0.999 | 27 / 31 / 36 |
| unet25d | train | 50.8 | 50.5 | 51.6 | 51.1 | 1.013 | 95 / 66 / 54 |
| vesuvius_ps128 | infer | 49.8 | 46.2 | 45.8 | 46.0 | 1.004 | 198 / 92 / 88 |
| vesuvius_ps128 | train | 221.0 | 205.9 | 212.1 | 182.3 | 0.885 | 376 / 346 / 461 |
| vwt | infer | 105.0 | 107.0 | 107.0 | 106.8 | 1.017 | 99 / 69 / 75 |

Geomean joint / best over the 38 rows with all four configs: 1.010. Joint faster by 3% or more: ink3d infer (0.869),
lasagna train (0.890), vesuvius_ps128 train (0.885); slower by 3% or more: fiber train* (1.107, the A/B against graph 0's
f32 rejected graph 1's fp8, fixed since), kaggle_surf infer (1.114, run-to-run spread of 230-260 ms on the same program),
reader_v3 infer and hybrid21 infer (above), resnet3d_ink train (1.052; joint wins on the 5060 Ti), ssl_heads infer (1.182)
and train (1.044).

Noise: for the smaller nets the example's step_ms varies 5-10% between processes running the same program (the device
timing of the search, the "trial", varies under 1%); a single run per config, and the best of three baselines against one
joint run, biases the comparison against joint by a few percent. The device-time column of the searches (B1 / B3 schedule
search best, joint's winner) agrees to within 1% wherever the choices agree.

Search time: joint's is of the order of B1's (prec.c + schedule search) and below B3's (graphopt + prec.c + schedule
search) for large training steps (dino3d train: 263 s against 714 s and 1847 s; fiber train 262 / 163 / 504 s), because a
schedule is searched for the winner only and the model rules out most candidates without a build. Cached per graph and
device afterwards (`<cache>/joint`), as the sequential passes are.

What did not pay: on most nets the sequential choice was already the joint one (same graph, precision and schedule within
1% of device time); the joint search's gains come from ranking the precision candidates by the model before timing them
(hecate96, ink3d, lasagna, vesuvius_ps128) rather than from rewrite x precision interactions, which the A/B rarely lets
through: where joint kept a rewritten graph (dino3d train, ift3 train) it is at the same kind of precision prec.c gives the
original graph.
