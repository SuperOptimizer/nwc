# Conv benchmark: nwc vs ufsm

`examples/convbench.c` (`build/examples/convbench [P...]`): batch 1, 3x3x3, pad 1, f32 params, C->C for C in 16, 32, 64.
Each of forward, data grad, weight grad is its own nwc step (`nt_grad` of `sum(conv(x, w) * u)`, result assigned to a
parameter). Min wall ms of 10 steps after 2 warmups, so it includes launch and the step's fixed overhead. TFLOP/s counts
2*P^3*C*C*27. DRAM floor = 2 tensors of P^3*C*4 B at 900 GB/s. GPU: RTX 5080 Laptop (WSL2).
Run with `NWC_BACKEND=gpu MCUDA_BACKEND=gpu LD_LIBRARY_PATH=/usr/lib/wsl/lib NWC_GEMM=f32|bf16`.

## nwc (min ms; TFLOP/s in parentheses)

| P | C | kernel | f32 | bf16 | DRAM floor ms |
|---|---|---|---|---|---|
| 128 | 16 | fwd | 27.6 (1.05) * | 10.9 (2.65) | 0.30 |
| 128 | 16 | dgrad | 14.8 (1.95) | 11.2 (2.59) | 0.30 |
| 128 | 16 | wgrad | 17.7 (1.63) | 16.7 (1.74) | 0.30 |
| 128 | 32 | fwd | 24.8 (4.67) | 19.2 (6.03) | 0.60 |
| 128 | 32 | dgrad | 24.1 (4.82) | 21.9 (5.29) | 0.60 |
| 128 | 32 | wgrad | 35.7 (3.25) | 30.0 (3.87) | 0.60 |
| 128 | 64 | fwd | 61.5 (7.54) | 45.5 (10.2) | 1.19 |
| 128 | 64 | dgrad | 63.7 (7.28) | 49.6 (9.35) | 1.19 |
| 128 | 64 | wgrad | 78.0 (5.95) | 63.1 (7.35) | 1.19 |
| 256 | 16 | fwd | 100.5 (2.31) | 164.7 (1.41) * | 2.39 |
| 256 | 16 | dgrad | 109.6 (2.12) | 106.6 (2.17) | 2.39 |
| 256 | 16 | wgrad | 176.5 (1.31) | 149.7 (1.55) | 2.39 |
| 256 | 32 | fwd | 207.8 (4.46) | 172.7 (5.37) | 4.77 |
| 256 | 32 | dgrad | 218.1 (4.25) | 186.4 (4.98) | 4.77 |
| 256 | 32 | wgrad | 310.2 (2.99) | 268.2 (3.46) | 4.77 |
| 256 | 64 | fwd | 724.9 (5.12) | 393.2 (9.44) | 9.54 |
| 256 | 64 | dgrad | 650.0 (5.71) | 470.7 (7.88) | 9.54 |
| 256 | 64 | wgrad | 669.9 (5.54) | 550.6 (6.74) | 9.54 |

\* first-in-process outliers (JIT/tune warmup or noise); rerun to confirm.

## ufsm `bench_f4conv P` (same GPU)

It runs. Its kernels are MX fp4/fp8 tensor-core kernels with fused GroupNorm+SiLU, statistics and stochastic rounding,
so they are not the same arithmetic as nwc's f32/bf16 convs. Its 64-wide cases run at P/2, and it has no 64->64 wgrad
(its wgrad list is 16, 32 at P and P/2 only).

| P | case (ufsm name) | ufsm ms | nwc f32 / bf16 ms |
|---|---|---|---|
| 128 | fwd 16->16 | 0.468 | 27.6 / 10.9 |
| 128 | bdata 16->16 (mx8) | 0.535 | 14.8 / 11.2 |
| 128 | wgrad 16->16 | 0.710 | 17.7 / 16.7 |
| 128 | fwd 32->32 | 0.673 | 24.8 / 19.2 |
| 128 | bdata 32->32 (mx8) | 0.826 | 24.1 / 21.9 |
| 128 | wgrad 32->32 | 5.225 | 35.7 / 30.0 |
| 128 | fwd 64->64 @P/2=64 | 0.329 | (nwc P=128 only) |
| 256 | fwd 16->16 | 3.154 | 100.5 / 164.7 |
| 256 | bdata 16->16 (mx8) | 3.335 | 109.6 / 106.6 |
| 256 | wgrad 16->16 | 3.770 | 176.5 / 149.7 |
| 256 | fwd 32->32 | 4.623 | 207.8 / 172.7 |
| 256 | bdata 32->32 (mx8) | 6.918 | 218.1 / 186.4 |
| 256 | wgrad 32->32 | 6.712 | 310.2 / 268.2 |
| 256 | fwd 64->64 @P/2=128 | 1.918 | 61.5 / 45.5 (nwc P=128) |
| 256 | bdata 64->64 @P/2=128 | 1.977 | 63.7 / 49.6 (nwc P=128) |

ufsm is 20-70x faster than nwc's f32/bf16 paths (nwc tops out near 10 TFLOP/s on 64->64 bf16, 3-5 on 16/32 channels).
ufsm's times are at or near the DRAM floor of 4-bit storage; nwc is 10-100x above the f32 DRAM floor.

## Tuned direct-conv schedules (wf/pipe), P=128

Min wall ms of convbench at P=128 over 3-4 alternating runs (the GPU is shared, so single runs vary by 2x), before (wf/mx)
-> after (tuned variants, branch-free batched staging, cp.async ring for fp8). Columns: fwd / dgrad / wgrad.

| C | bf16 | f32 | fp8 (NWC_ACT=fp8, bf16 mma) |
|---|---|---|---|
| 16 | 1.31 / 1.45 / 1.24 -> 1.23 / 1.33 / 0.94 | 2.44 / 2.44 / 3.07 -> 2.32 / 2.37 / 2.21 | 1.47 / 1.44 / 2.16 -> 1.34 / 1.32 / 2.08 |
| 32 | 3.05 / 2.85 / 3.48 -> 2.68 / 2.85 / 2.58 | 7.19 / 7.27 / 11.39 -> 7.14 / 7.32 / 8.08 | 2.45 / 2.45 / 5.18 -> 2.23 / 2.35 / 4.54 |
| 64 | 9.34 / 9.09 / 12.19 -> 9.03 / 8.46 / 9.65 | 25.7 / 26.7 / 49.6 -> 26.3 / 23.4 / 42.6 | 8.97 / 8.96 / 17.06 -> 5.54 / 5.42 / 16.32 |

## Block-scaled fp4 mma (wf/lowprec2), P=128

convbench min ms, NWC_GEMM=bf16, NWC_TUNE=0, on an RTX 5080 (desktop, RunPod pod; not the laptop of the tables above).
mx4: before, the e2m1 input widened onto the m16n8k32 e4m3 mma; after, `mma.m16n8k64.kind::mxf4` (e2m1 x e2m1). Columns
fwd / dgrad / wgrad; f32 and fp8 unchanged (within 1%).

| C | f32 act | fp8 act | mx4 act before | mx4 act after |
|---|---|---|---|---|
| 16 | 0.73 / 0.73 / 0.66 | 0.84 / 0.84 / 1.08 | 1.00 / 1.00 / 1.07 | 0.85 / 0.86 / 1.08 |
| 32 | 1.79 / 1.79 / 2.24 | 1.65 / 1.65 / 2.59 | 2.27 / 2.27 / 2.53 | 1.61 / 1.61 / 2.54 |
| 64 | 5.39 / 5.40 / 7.10 | 3.83 / 3.84 / 8.00 | 6.30 / 6.30 / 8.03 | 3.41 / 3.40 / 7.99 |

Against ufsm's MX-fp4 forward (the same op, plus its fused GN+SiLU and statistics): 16->16 0.468 ms, 32->32 0.673 ms
(`bench_f4conv 128`, RTX 5080 laptop, above) against nwc mx4 0.85 / 1.61 here, so ufsm stays 1.8-2.4x ahead. ufsm's
binary could not run on the pod: its mcuda writes PTX 9.1, which the pod's driver (CUDA 13.0) refuses.

## The GN+SiLU chain under NWC_ACT, `convbench -g P C`

One training step of conv(silu(gn(conv(X, W0))), W1), ufsm's `bench_f4conv` dataflow: the first conv's epilogue stores its
output (fp8 / mx4) and the GN statistics, the second conv applies GN + SiLU and rounds to MX blocks in its staging (`mxf8q` /
`mx4q`, block-scaled mma), the backward's data gradients likewise. RTX 5060 Ti (forlindesk2, `CUDA_VISIBLE_DEVICES=0`, other
jobs on the other GPU), untuned (`NWC_TUNE=0 NWC_SEARCH=0`), `NWC_GEMM=bf16`; min step ms of 3 runs, main -> this.

| P | C | fp8 | mx4 |
|---|---|---|---|
| 64 | 16 | 1.58 -> 0.93 | 1.84 -> 0.98 |
| 64 | 32 | 3.74 -> 2.19 | 4.09 -> 2.29 |
| 64 | 64 | 8.71 -> 5.45 | 10.48 -> 5.71 |
| 128 | 16 | 14.95 -> 8.89 | 16.73 -> 8.51 |
| 128 | 32 | 31.05 -> 21.51 | 32.67 -> 19.01 |
| 128 | 64 | 70.83 -> 53.91 | 84.66 -> 49.65 |

After merging wf/lowprec2 (the staged e2m1 rounding and the stored e2m1 input both on `kind::mxf4` with e2m1 weights,
`mxf4q` / `mxf4`), P=128, same card on `CUDA_VISIBLE_DEVICES=1` (shared, noisier), min of 3: mx4 C 16 / 32 / 64 7.57 / 16.68 /
42.91 ms against main's widening onto the e4m3 mma 7.75 / 17.56 / 46.88 (`NWC_MXF4=0` on the merge: 7.75 / 17.51 / 46.80) and
wf/lowprec2's operand placement 15.17 / 29.99 / 66.77; fp8 unchanged (8.02 / 19.87 / 51.20, main 8.00 / 19.89 / 51.20).
netbench train, `NWC_ACT=mx4`: ufsm_tiny 107.1 ms (main 109.5, lowprec2 128.3), ultra 149.3 (162.1, 157.0); fp8 ufsm_tiny 110.0
(109.5), ultra 152.4 (155.7).

The C x C kernels at P=128 (`NWC_PROFILE=min`) against `bench_f4conv 128` on the same card, ms, nwc fp8 / mx4 (ufsm):
forward 16->16 0.85 / 0.92 (fp4 0.34), 32->32 2.22 / 2.46 (0.79); data gradient 16 0.63 / 0.87 (mx8 0.43, mx4 0.30), 32 1.46
/ 2.12 (1.14, 0.69); weight gradient (bf16 in both formats) 16 1.10, 32 3.89 (ufsm 0.51, 1.15). ufsm runs fp4 x fp4 mma
(`kind::mxf4` m16n8k64, its weights e2m1 too) and an fp4 / fp8 weight gradient whose operands are requantised along the
voxels; nwc keeps e4m3 weights (an e2m1 operand is widened to e4m3 codes on `kind::mxf8f6f4`) and a bf16 weight gradient (a
native e4m3 one, both operands rounded per 32-voxel block in staging, measured 1.6-2.4 ms against bf16's 1.3 at 64^3 x 64 on
the laptop 5080). The rest of nwc's step is the GN backward's reductions and elementwise passes, which ufsm fuses into its kernels.
