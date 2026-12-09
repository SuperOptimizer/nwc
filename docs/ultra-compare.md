# ultra's ink training in nwc, on real scroll data, against ultra itself

`examples/ultra_train.c` trains ultra's net (~/trex-deps/ultra, NETSPEC 2-6; `examples/nets/ultra.c` on random data) in
nwc on ultra's own sample groups, window for window the same data as `ultra train`, and logs one line per step.

    build/examples/ultra_train --win 128 --steps 4000 [--seed 1] [--loaders 8] [--log run.tsv] SAMPLE.zarr ...

## Setup

- Data: two of ultra's labelled sample groups (`/vesuvius/ultra/samples`, read in place): PHerc0343P 8.64 um 116 keV and
  PHerc0500P2 9.362 um 113 keV, both `train`; class weights from ultra's sampler caches (void 0.209, papyrus 17.02,
  ink 255, other material 0.194). Window 128^3, batch 1, seed 1, 4000 steps, no eval.
- Same windows: ultra_train ports ultra's draw (block by class-weight mass, placement, 48 symmetries), targets (void by
  distance transform, label band), dithered u8 weights and intensity augmentation (ramps, masked blur, noise).
  Windows 0..5 dumped by both (`--dump`, ultra's `data_window`) are byte-identical (ct, class set, weight).
- Net: NETSPEC 2 (54.02M weights, 6 levels 32..192, fold / unfold, 8 residual blocks, weight standardisation with
  gains, ReLU on read, data mask at every level). Loss NETSPEC 4: sum w (-log sum_{k in S} p_k) / max(sum w, 1).
- Optimiser: ultra's NorMuon (cfg `opt 1`), in nwc `NT_NORMUON` (lib/optim.c, exact test `normuon_exact`), lr 1e-3.
- ultra a3fe4c9988bc (`ultra train --cfg ... --win 128`, `opt 1`, loaders 4): MX4 activations (e2m1 + ue8m0 per 32
  channels), stochastic rounding of gradients, fp32 masters. nwc runs: f32 (default); `NWC_GEMM=bf16`; `NWC_GEMM=bf16
  NWC_ACT=fp8`; `NWC_GEMM=bf16 NWC_ACT=mx4 NWC_ACT_SR=1` (2000 steps, `NWC_TUNE=0`); all `NWC_SEARCH=0`.
- GPU: forlindesk2 GPU 1, RTX 5060 Ti 16 GB (sm_120), both trainers; the machine's other GPU and CPUs were shared with
  other jobs.

## Loss

Single-window losses swing between 0.01 and 1 from window to window, so the table has two means ending at each step:
ultra's `loss.tgt` row (the mean of its 10-step interval) against nwc's mean of the same 10 steps, and the mean of
100 steps. Raw rows: [ultra-compare.csv](ultra-compare.csv).

Mean of the 10 steps ending at the step (ultra: its `loss.tgt` row):

| step | ultra | nwc f32 | nwc bf16 | nwc bf16 + fp8 | nwc bf16 + mx4 SR |
|---|---|---|---|---|---|
| 100 | 0.608 | 0.549 | 0.555 | 0.549 | 0.594 |
| 500 | 0.486 | 0.550 | 0.548 | 0.553 | 0.558 |
| 1000 | 0.429 | 0.404 | 0.404 | 0.406 | 0.412 |
| 2000 | 0.333 | 0.348 | 0.345 | 0.349 | 0.349 |
| 4000 | 0.333 | 0.331 | 0.332 | 0.333 | |

Mean of the 100 steps ending at the step:

| step | ultra | nwc f32 | nwc bf16 | nwc bf16 + fp8 | nwc bf16 + mx4 SR |
|---|---|---|---|---|---|
| 100 | 1.131 | 1.046 | 1.049 | 1.061 | 1.110 |
| 500 | 0.432 | 0.458 | 0.458 | 0.460 | 0.471 |
| 1000 | 0.386 | 0.389 | 0.389 | 0.390 | 0.396 |
| 2000 | 0.419 | 0.425 | 0.424 | 0.424 | 0.428 |
| 4000 | 0.438 | 0.437 | 0.437 | 0.439 | |

Mean of each 1000 steps (steps 1-1000, ..., 3001-4000) and of all 4000:

| | 1-1000 | 1001-2000 | 2001-3000 | 3001-4000 | all |
|---|---|---|---|---|---|
| ultra | 0.5254 | 0.4035 | 0.3828 | 0.3818 | 0.4234 |
| nwc f32 | 0.5295 | 0.4091 | 0.3837 | 0.3843 | 0.4266 |
| nwc bf16 | 0.5293 | 0.4092 | 0.3837 | 0.3840 | 0.4265 |
| nwc bf16 + fp8 | 0.5314 | 0.4096 | 0.3841 | 0.3847 | 0.4275 |
| nwc bf16 + mx4 SR | 0.5486 | 0.4133 | | | |
| nwc bf16 + mx4 SR, fp4 weight gradient (wf/opt2) | 0.5495 | 0.4166 | | | |
| nwc bf16 + mx4 SR, wf/opt3 (f32 Gram-space Newton-Schulz, ReLU mask from the stored copy) | 0.5256 | 0.4103 | | | |
| nwc bf16 + mx4 SR, wf/opt4 (async steps, symmetric GEMMs, NorMuon in fewer passes) | 0.5256 | 0.4111 | | | |

## Step time

Median step ms (loader waits excluded, both), RTX 5060 Ti:

| | step ms | first step |
|---|---|---|
| ultra (MX4) | 99 | 2.8 s to the first window |
| nwc f32 | 550 | 8 s (kernels and tunes cached by an earlier run; 224 s cold) |
| nwc `NWC_GEMM=bf16` | 244 | 37 min (tuning every GEMM / direct conv, then cached) |
| nwc bf16 + `NWC_ACT=fp8` | 206 | 65 min (tuning) |
| nwc bf16 + `NWC_ACT=mx4 NWC_ACT_SR=1`, `NWC_TUNE=0` | 288 | 38 s |
| the same, wf/opt2 (fp4 weight gradient, GEMM split-K, fused channel sums) | 140 | 4 s (cached kernels) |
| the same, wf/opt3 (Gram-space Newton-Schulz, conv epilogues, GEMM tiles) | 106 | 4 s (cached kernels) |
| the same, wf/opt4 (async steps, symmetric GEMMs, float4 GEMM loads, NorMuon passes) | 88 | 4 s (cached kernels) |

Under `NWC_PROFILE=1` the bf16 step spends 238 ms in kernels: the direct convs at 1.1-1.7x and their weight gradients
at 1.7-1.9x the bf16 tensor-core floor (26.8 TMAC/s), the 128^3 x 32 channel elementwise maps at 1-1.5x the DRAM floor.
ultra logs 8 ms forward convs, 9 ms data gradient, 21 ms weight gradient and 17 ms the rest per step: its convs run
on MX4 operands (4.25 bits a value) with the fp4 MMA (`mma.sync m16n8k64 kind::mxf4`, src/conv.h, wgrad.cu), which
nwc does not have (its fp8 / mx4 are storage formats; the MMA stays bf16).

Round 2 (wf/opt2): the weight gradient runs on the block-scaled mma too (`NWC_ACT=mx4`: kind::mxf4 m16n8k64, fp8:
kind::mxf8f6f4 m16n8k32; graph.c wg_mx, conv_cu.c emit_wgq_*, after ultra's wgrad.cu): a prep kernel rounds g
(stochastically under `NWC_ACT_SR`) and three x-shifted views of x into e2m1 / e4m3 blocks of 32 voxels along x, a GEMM
kernel walks rings of x and g rows. So mx4 training is fp4 end to end (forward, data and weight gradient), as in ultra. On
the same windows its loss stays where the earlier mx4 run was (block means 0.5495 / 0.4166 against 0.5486 / 0.4133;
f32 0.5295 / 0.4091). Step, RTX 5060 Ti, `examples/nets/ultra train 5 128` (random data, AdamW, `NWC_TUNE=0`): bf16
170 ms; fp8 + SR 141 -> 120 ms with the fp8 weight gradient; mx4 + SR 135 -> 108 ms with the fp4 one, 97 ms after the
channel-sum fusion and the small convs kept direct (docs/netperf.md, round 2); ultra_train (real data, NorMuon) mx4 + SR
288 -> 140 ms against ultra's 99 (the rest: NorMuon's Newton-Schulz GEMMs, ~31 ms, and the elementwise maps). Round 3 (data gradient
on tap pairs, its epilogue storing the next fp4 gradient, docs/netperf.md): block means 0.5475 / 0.4140, ultra_train
160 -> 131 ms over 300 steps on main's build at that point.

Round 3 (wf/opt3, docs/netperf.md): ultra_train mx4 + SR 134.5 -> 106.4 ms median (40 steps, idle 5060 Ti; kernels 2822
-> 1906 a step). NorMuon's Newton-Schulz on the matrices of at most 192 rows runs in the Gram space in f32, all of them
batched (A = X X^T, 5 iterations of 192^3 products on the 39 padded Gram matrices at once, then Q X); the conv epilogues write the bias /
mask / ReLU maps and the stored copies the next conv reads, the ReLU's gradient mask comes from that copy (as ultra's ReLU
on read); the GEMM heuristic takes 64 x 128 tiles. Loss over the same 2000 windows: block means 0.5256 / 0.4103 (wf/opt2
0.5495 / 0.4166, f32 0.5295 / 0.4091, ultra 0.5254 / 0.4035). What is left (NWC_PROFILE=min, ~100 ms of kernels): the
forward and data-gradient convs 23 ms (ultra 17), the weight gradients and their rounding 24 (ultra 21), the stored-format
writers, maps and reductions 31, NorMuon's X-space bf16 GEMMs for the 256-1280-row matrices 19 (at 1.5x the bf16 floor),
and ~6 ms of gaps between the 1906 kernels.

Both together (wf/opt3 merged with main at 8dbce60: the forward convs' epilogues writing the stored ReLU, the data
gradients' writing the stored masked gradient and the bias sums): ultra_train 40 steps median 105.8 ms (min 101.8; the
5060 Ti shared with other jobs), 95 ms of kernels in 1881 (GEMMs 19, data gradients 15.6, weight gradients and their
rounding 24, forward convs 8.5, stored-format writers 9, maps and reductions 15). Loss over the same 2000 windows: block
means 0.5276 / 0.4095.

Round 4 (wf/opt4, docs/netperf.md): ultra_train mx4 + SR 103.8 -> 87.7 ms median (min 101.6 -> 87.0; 25-40 steps, idle 5060
Ti), below ultra's 99. The step's GPU time was already the sum of its kernels (a kernel in a replayed graph costs ~0.6 us);
the 6-10 ms "gaps" were the host's work between steps, serialised with the device: `nt_step_end_async` launches a step and
returns, so the host builds the next while the GPU runs (-6 ms). Then the NorMuon products X X^T and A A compute only the
tiles on and above the diagonal and mirror them (-2.5 ms), the e2m1 weight-gradient prep reads 32 channels as one uint4
(-1.5), NorMuon's step takes fewer passes and kernels a matrix (-2.9), and the pipelined bf16 GEMM loads its f32 operands
as float4s (-2.7). Loss over the same 2000 windows: block means 0.5256 / 0.4111 (ultra 0.5254 / 0.4035; main 0.5276 / 0.4095;
the runs vary by ~0.002 with the atomics' order).

## Conclusions

- nwc trains ultra's net on real scroll data as ultra does: on the same windows the loss curves agree within the
  window-to-window noise at every step, and the 1000-step means differ by 0.2 to 1.4 % (nwc slightly above in every block; not
  ultra's lower precision: nwc's own mx4 + SR run is above its f32 one, not below).
- bf16 GEMMs change nothing measurable (all-steps mean 0.4265 against 0.4266 in f32). `NWC_ACT=fp8` converges like
  f32 (0.4275) and is the fastest nwc setup; mx4 with stochastic rounding trains too, 2-4 % above f32 at 1000-2000 steps.
- Speed: ultra is 2.1x faster than nwc's fastest (fp8 storage, bf16 MMA) and 5.6x faster than f32. nwc's largest
  kernels already run at 1.1-1.9x the bf16 floor, so closing the gap needs block-scaled fp4 / fp8 MMA in the convs,
  not better schedules.
- nwc's first step: the on-device tuner compiles and times every candidate of each GEMM / direct conv and took 37 min
  (bf16) and 65 min (fp8) for this net (once per device; cached after); `NWC_TUNE=0` starts in under a minute with the
  heuristic schedules.

Reproduce (forlindesk2): `ultra train --cfg ultra128.cfg --win 128` (cfg: the two samples, `seed 1`, `steps 4000`,
`opt 1`, `loaders 4`); `ultra_train --win 128 --steps 4000 --loaders 8 --log nwc128.tsv` on the same two `.zarr` (ultra's
`.sampler` caches beside them). Per-run logs in `/data/ultrareal/runs`.
