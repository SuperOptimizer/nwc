# Graph-level superoptimisation (`NWC_GRAPHOPT`)

`NWC_GRAPHOPT=0|1|search` (default 0) rewrites a step's graph (forward, or forward + backward after `nt_grad`) before the
precision search and lowering: `src/gopt.c` (the pass), `src/egraph.c` (e-graph), `src/gopt_gen.c` + `src/gopt_pat.c`
(rule language and generator), `src/gopt_rules.inc` (the generated rules), `src/gopt_test.c` (tests). The line of work:
TASO (Jia et al., SOSP 2019: generated and verified substitutions, cost-based backtracking), PET (Wang et al., OSDI 2021:
partially equivalent transformations with correction kernels), Tensat (Yang et al., MLSys 2021: equality saturation and
extraction), Ruler (Nandi et al., OOPSLA 2021: rule-set pruning by e-graph derivability).

## Pipeline

    graph -> autodiff -> [graphopt] -> precision (prec.c) -> lowering / fusion (lower.c) -> tuner (jit.c) -> emit -> mcc

1. **E-graph** of the step's roots (`eg_of_nt`): parameters, inputs and external buffers are opaque leaves; each nt node an
   e-node; hash-consed, union-find, batch rebuild (rehash until no merge). Analyses per class: constant axes (`cax`, the
   axes a value is constant along: broadcast biases), a constant fill (with folding: `x - x`, `0 * x`, sums of fills,
   zero-sum detection), and zero-sum axis sets (`v - mean_A(v)` sums to zero over A; so does the backward form
   `p + expand(sum_A(-p) / n)`), which prove e.g. that the gradient of a bias in front of an instance norm is zero.
2. **Saturation** (`eg_run`): every generated rule (both directions, matching on the class's nodes, egg-style backoff: a
   rule matching more than 4000 << bans times is banned for 2^bans rounds), then the hand rules, then constant folding, a
   rebuild; until saturated, `NWC_GRAPHOPT_ROUNDS` (8), `NWC_GRAPHOPT_NODES` (6 x the graph + 2000) or half of
   `NWC_GRAPHOPT_MS` (4000). The budgets' milliseconds are of work, not time (egraph.c `nwc_gopt_ms`: matching steps,
   rebuilt nodes, classes a cost walks, kernels lowered; `NWC_GRAPHOPT_UPMS` units a millisecond, about one on a laptop
   CPU), so a graph gets the same plan on a loaded machine as on an idle one; the wall clock moves it on only past 8x.
   `NWC_GRAPHOPT_WALL=1`: the wall clock, as before (a weight gradient's GEMM form or its conv varied run to run).
3. **Extraction**: greedy by tree cost (each node's own roofline time + a launch for kernel ops, elementwise and movement
   ops ~free since lower.c fuses them), then local search on the DAG cost: the graph's kernels as lower.c would form them
   (kernel ops, roots, multi-user elementwise nodes that read more than they write, GEMM-lowered operands materialised;
   a kernel reads its region's buffers and leaves), time = sum of max(bytes / bandwidth, MACs / rate) + launches. So a
   rewrite that breaks a fusion is charged for it. Local search runs from the greedy extraction and from the original.
   `NWC_GRAPHOPT_ALGO=taso` runs TASO's backtracking search instead (a queue of graphs by cost, each expanded by every
   single rewrite, kept within alpha = 1.05 of the best, `NWC_GRAPHOPT_ALPHA`), `both` the better of the two.
4. **Acceptance by the real lowering**: the extraction and the original both go through `nwc_lower` (dry, no compile) and
   are costed on the roofline of the kernels lower.c actually forms (`kern.rbytes / rmacs`, the device's measured
   bandwidth and tensor rate, `nwc_roofline`). Then backward elimination: each rule the extraction used is banned in turn,
   the extraction redone and lowered, the best ban kept while one improves. A kernel costs bytes / bandwidth, or for a
   conv / GEMM MACs / rate + kappa x bytes / bandwidth (kappa 3, see Results); a rewrite whose memory plan needs more than
   the original is refused. Accepted when it beats the original by 1% (`NWC_GRAPHOPT_MIN`).
   `NWC_GRAPHOPT=search` instead times both graphs on the device (`nwc_jit_trial`, min of 3) and keeps the rewrite only if
   it is 1% faster.
5. **Plan**: the accepted graph is a list of new nodes over the step's own (by index in the step) and persistent nodes
   (by place from the oldest), replayed every step; memoised by a fingerprint of the step and cached on disk under
   `<cache>/graphopt` per graph key and knobs (`NWC_GRAPHOPT_CACHE=0` searches again). A kept graph is cached as "kept".

Knobs: `NWC_GRAPHOPT_MS`, `_ROUNDS`, `_NODES`, `_ALGO=eqsat|taso|both`, `_ALPHA`, `_EXACT=bit|real|fmt` (the least exact
rule class allowed, default fmt), `_OFF=h,h` (hand rules off by number), `_GEN=0` (hand rules only), `_KAPPA`, `_MIN`, `_VERBOSE=1`, `_CACHE=0`, `_DRY=1` (print the
decision on the first step and exit: `scripts/graphopt_dry.sh`), `_TEST=1` (tests: the hand rewrites preferred whatever
they cost).

## Rules

### Generated (`nwc rulegen [k] [out]`)

TASO's generator over nwc's ops, in three worlds of typed variables: elementwise and reductions (`neg relu add sub mul
max min sum amax`, broadcast, fills 0 and 1; variables full-shaped or of extent 1 along the reduced axis), matmul
(`matmul add sub neg` and transposition over `[M,K] [K,N] [K,N] [N,P]`) and convolution (`conv`, its data and weight
gradients, `add sub neg` over input / weight / output-shaped variables, with a symbolic geometry G).

- **Enumeration**: every well-typed term up to k ops, bottom up; each evaluated in f64 by the reference interpreter
  (`ref.c`) on two random input sets and fingerprinted; a term with the fingerprint of an earlier one is a candidate
  `term = earlier` and is not grown further (observational equivalence).
- **Verification**: a quick check on one configuration, then on every configuration of the world (other sizes, axes and
  batch ranks; conv geometries 1^3, 3^3 pad 1, stride 2, 2^3 stride 2, dilation 2, two groups) with random reals,
  Gaussians, ties, zeros, large values and small integers. Rules without relu / max / min are polynomial identities:
  checked exactly on integer points of {-8..8}^n in f64, 16 trials a configuration prove them per shape by
  Schwartz-Zippel (error < (4/17)^16 < 1e-10): "proved"; the rest "tested".
- **Exactness tags**: `bit` (same bits: neg, relu, max, transposes), `real` (equal in exact arithmetic; f32 rounding
  differs: reassociation), `fmt` (also changes which tensor a storage format rounds: moving a negation into a conv's
  weights, matmul reassociation). `NWC_GRAPHOPT_EXACT` limits what is applied.
- **Pruning** (Ruler): in size order, a rule is dropped when its two sides merge in a small e-graph under the rules kept so
  far within 4 rounds; a candidate so derived is not verified separately (the kept rules are).

Counts: see "Results".

### Hand-written (domain rules, `gopt.c`)

| # | rule | exactness | notes |
|---|---|---|---|
| 0 | norm-shift: `(x + b) - mean_A(x + b) = x - mean_A(x)` when b is constant along A (also through a reshape) | real | a conv bias before an instance norm (the ResEnc nets' conv + IN) cancels; the zero-sum analysis then folds its gradient to 0 |
| 1 | merge parallel convs: `conv(x, W1), conv(x, W2)` = slices of `conv(x, W1 ‖ W2)` | real | same input and geometry |
| 2 | merge parallel weight gradients: `convw(x, g1), convw(x, g2)` = slices of `convw(x, g1 ‖ g2)` | real | training |
| 3 | merge data gradients: `convd(g1, W1) + convd(g2, W2) = convd(g1 ‖ g2, W1 ‖ W2)` | real | training |
| 4 | merge parallel matmuls sharing the left operand (weights concatenated before their broadcast) | real | qkv-like projections |
| 5 | fold a 1x1 conv into its producer conv: `conv1(conv(x, W), V) = conv(x, V·W)` | fmt | off under `NWC_ACT` (the stored format sits between) |
| 6 | fold a per-channel affine into the next conv: `conv(y·s + t, W) = conv(y, W·s) + image of t`; pad 0: a per-channel constant; padded: PET's correction `conv(1, Σ_c W·t)` (exact at the borders) | fmt | group norm's affine |
| 7 | avg-pool 2 then 1x1 conv = one 2^3 stride-2 conv with weights / 8 | fmt | ResEnc-style pooled skips |
| 8 | conv of a channel pad / concat = convs of the parts with weight slices, summed | bit / real | U-Net decoders |
| 9 | 1x1 conv commutes with a linear map along a spatial axis (`nt_upsample_linear`'s matmuls) | real | conv at the low resolution |
| 10, 11 | transposes, reshapes and broadcasts compose / cancel | bit | |

Each hand rule is checked by `gopt_infer` / `gopt_train` (a net containing every pattern; rewritten outputs against the
plain run: 9e-7 relative, f32) on CPU and GPU.

## Results

`nwc rulegen 3` (laptop CPU, 18 min): 14032 candidates, 13104 pass the quick check, 12752 derived from rules already
kept, 352 checked on every configuration, 309 verified (96 proved, 213 tested), 309 kept. k = 2: 695 candidates, 72 kept.
Hand rules: 12, plus constant folding. Every hand rule is exercised by `gopt_infer` / `gopt_train` (CPU and GPU).

Setup: RTX 5060 Ti (sm_120, 16 GB, shared machine), `NWC_GEMM=bf16`, `NWC_TUNE=0 NWC_SEARCH=0`, each net's default
patch; step time = min over 3 runs (alternating off / on) of each run's min of 8 steps; kernels and roofline from the
dry decision (`scripts/graphopt_dry.sh`, `scripts/graphopt_bench.sh`). Search time 3-8 s a graph (half saturation, then
extraction and up to ~10 dry lowerings for the backward elimination; capped at 2 x `NWC_GRAPHOPT_MS`), once, then cached.

### Step time, accepted rewrites (ms, off -> on)

| net | mode | bf16 | fp8 (`NWC_ACT=fp8`) |
|---|---|---|---|
| primus | train | 295.2 -> 251.2 (-14.9%) | 344.5 -> 325.3 (-5.6%) |
| reader_v3 | train | 242.4 -> 236.1 (-2.6%) | 249.6 -> 229.6 (-8.0%) |
| fiber | train | kept (rewrite needs more memory) | 556.5 -> 521.2 (-6.3%) |
| hybrid21 | train | 370.0 -> 363.9 (-1.7%) | 388.8 -> 365.2 (-6.1%) |
| hybrid21 | infer | kept | 72.3 -> 69.1 (-4.4%) |
| mednext | infer | kept | 320.1 -> 303.6 (-5.2%) |
| dino3d / ink3d | train | kept | 293.0 -> 281.1 (-4.1%) / 291.7 -> 280.6 (-3.8%) |
| dinovol | train | 457.9 -> 451.0 (-1.5%) | 579.4 -> 556.4 (-4.0%) |
| lasagna | train | kept | 552.8 -> 539.4 (-2.4%) |
| vesuvius_ps128 | train | kept (memory) | 537.5 -> 525.2 (-2.3%) |
| resnet3d_ink | train | 86.5 -> 84.4 (-2.4%) | 91.8 -> 89.7 (-2.3%) |
| reader_v3 | infer | kept | 55.5 -> 54.2 (-2.4%) |
| guided_unet | train | 174.3 -> 170.7 (-2.1%) | 185.8 -> 184.5 (-0.7%) |
| v8in | train | 272.1 -> 266.5 (-2.1%) | 460.8 -> 454.2 (-1.4%) |
| hecate96 | train / infer | kept | 137.8 -> 137.0 (-0.6%) / 22.8 -> 22.4 (-1.6%) |
| ultra, unet25d | train | -0.4%, -0.2% | -, -0.8% |
| gambiarra | train | kept | 190.2 -> 190.7 (+0.3%, noise) |

Every other net and mode: kept as it was (the rewrite did not lower the cost by 1%). mednext train does not fit the 16 GB
card either way. (The fp8 runs predate the memory check; fiber / vesuvius_ps128 bf16 ran out of memory rewritten, which
is what the check now refuses.)

Where the wins come from: primus (bf16 -15%, 72 fewer kernels) is the generated rules alone (`NWC_GRAPHOPT_GEN=0`
keeps the graph): distributivity factoring the backward's sums of matmuls and products sharing an operand
(`(add (matmul x0 x1) (matmul x2 x1))`, `(add (mul x0 x1) (mul x0 x2))`, `(add (sum x0) (sum x1))`) and reshape
composition. The ResEnc / U-Net / MedNeXt training wins are norm-shift (the conv bias before an instance norm dropped,
its gradient folded to zero) plus the same factoring; fp8 gains more because the conv operand traffic it removes is a
larger share there. hybrid21 / reader_v3 bf16 accept graphs whose rewrites are pure CSE of the backward.

Where it did not help: inference in bf16 (nothing accepted: the hand rules aimed at inference, parallel-conv merging,
1x1 / affine / pooling folds, upsample commuting, concat splits, fire on the nets but do not lower the lowered cost, since
lower.c already fuses the pointwise parts and these convs are a small share), and every ViT-style net (dinovol_vit,
timesformer, ssl_heads: kept). The first cost model (kernel = max(bytes / bw, MACs / rate)) accepted rewrites that were
slower: dino3d train 281.6 -> 290.9, dino_train 250.1 -> 260.9, dinovol 458.9 -> 468.1 ms; profiles showed the rewritten
direct convs reading an extra fused operand buffer (1074 -> 1342 MB) and running 3.6 ms slower, far more than the bytes'
DRAM time. Charging conv / GEMM operand bytes at kappa = 3 (`NWC_GRAPHOPT_KAPPA`) and requiring a 1% gain removed those.
`NWC_GRAPHOPT=search` (device timing) confirms primus train: trial 263.3 -> 218.6 ms.

### Equality saturation against TASO's search

Same budget (4 s extraction), same rules, first cost model: eqsat's extraction had the lower model cost on every graph
(TASO's backtracking expanded 1-70 states: each expansion costs every alternative of every rewritten class on the whole
DAG); after the real lowering eqsat was better on 21 of the 26 graphs both rewrote, TASO on 5 (mednext train 692 vs 711
ms roofline, kaggle_surf train, surfrecto infer, villawind / vwt train by < 0.5%).

## What is left

- A cost model from measured kernel times: done in the joint search (docs/joint.md), whose model graphopt uses there and
  under `NWC_GRAPHOPT_COST=measured`; it is only as good as the kernels measured so far on the device, so `search` mode
  (timing the rewrite) stays the reliable one.
- Conv channel splitting for tiles, attention reassociation, layout-transpose cancellation across kernels (the rules exist
  for transposes, nets rarely have them across kernels).
- TASO's search needs incremental cost evaluation to be competitive at these graph sizes (8-11k nodes in training); the
  joint model re-costs a lowered program from its kernels' kept features, but a rewrite still needs a new lowering.
