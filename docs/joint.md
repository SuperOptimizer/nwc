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
   f32's, or twice f32's own deviation), against the f32 step of the candidate's own graph (run once per graph, as prec.c
   on the graph graphopt chose: what the check bounds is the precisions, the rewrites being exact up to rounding). A (graph, precision) is A/B-checked once whatever its schedule; a precision whose
   every site is at least as coarse as one that failed on the same graph is ruled out without a run. Stops when the model says no candidate
   left can beat the best by more than 10% of its cost.
5. **Schedule refinement**: from the winner, one schedule bit at a time, on the device: the first round times every bit
   (as the sequential schedule search does: the model ranks schedules worst, Winograd against direct convolution above
   all), the second only those the model puts within 10% of the winner. This replaces the sequential schedule search.
6. **Cache**: the choice (graph, precision string, schedule) per graph key, knobs and device in `<cache>/joint` (the rewrite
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
`NWC_JOINT_CACHE=0` (search again), `NWC_JOINT_KT` (the kernel-time table). prec.c's `NWC_PREC_BUDGET`, `_TOL`, `_STEPS`
and graphopt's knobs apply.

Tests: `joint_search` (prec_test.c: the A/B'd choice trains like f32, the cache reproduces it), `joint_gopt` (gopt_test.c:
both graphs calibrated, lowered and costed; the choice trains like the plain graph).

## Results

RESULTS
