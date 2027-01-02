# The Vesuvius nets on nwc: step time against the roofline

The networks of [nets.md](nets.md), 30 of them (hercuvit, item 9, is not ported: its masked-attention query decoder was left
out), as `examples/nets/<net>.c` (`net.h`: the harness and the shared blocks), each a training step (forward, loss, gradient, AdamW) and an inference step
(forward) on random data, measured by `build/examples/netbench -s 5` (min and median of 5 steps after 3 of warm-up; each run
again under `NWC_PROFILE=1` for the kernels).

Setup: RTX 5080 Laptop (60 SMs, 16 GB, WSL2), shared with other jobs at times; `NWC_GEMM=bf16` (bf16 operands, f32
accumulation), f32 activations, `NWC_TUNE=0 NWC_SEARCH=0`: the heuristic schedules, not the tuned ones (the tuner and the
schedule search take minutes per net; for ufsm_tiny they take 18 minutes the first time and give 86 ms instead of 118).
Floor of a kernel = max(DRAM bytes / 896 GB/s, multiply-adds / 25.2 T/s for bf16 tensor cores, 12.6 for f32): its operands
read once and its output written once, no fusion beyond what nwc did. step / floor = step time / the sum of the floors.

The run patch is the net's real one where it fits, else the largest that fits in 16 GB with nwc's arena (activations of
the whole step kept, f32; no recompute): `input` is the run, `real` the size in nets.md. Patches at 64^3 to 96^3 for the
ResEnc U-Nets (102-142 M parameters), 128^3 for most of the rest.

## Summary

| net | mode | input | real | params | step ms (min / med) | arena GB | kernels | kernel ms | floor ms | step / floor | TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| wind96 | train | 1x4x128x128x128 | 512^3 B1 | 11.68M | 277.7 / 288.0 | 8.4 | 1035 | 242.2 | 102.03 | 2.7 | 10.2 |
| wind96 | infer | 1x4x128x128x128 | 512^3 B1 | 11.68M | 78.9 / 82.0 | 0.8 | 168 | 39.0 | 22.65 | 3.5 | 10.8 |
| ift3 | train | 1x4x128x128x128 | 576^3 B1 | 14.48M | 92.7 / 103.8 | 3.7 | 1224 | 93.6 | 32.06 | 2.9 | 6.0 |
| ift3 | infer | 1x4x128x128x128 | 576^3 B1 | 14.48M | 23.9 / 25.2 | 0.4 | 199 | 30.0 | 6.21 | 3.9 | 7.4 |
| papyrus | train | 1x4x128x128x128 | 256^3 B1 | 1.55M | 119.7 / 120.7 | 4.4 | 657 | 108.1 | 44.04 | 2.7 | 8.3 |
| papyrus | infer | 1x4x256x256x256 | 256^3 B1 | 1.55M | 261.9 / 264.2 | 4.6 | 106 | 178.5 | 75.25 | 3.5 | 10.1 |
| ufsm_tiny | train | 2x4x96x96x96 | 96^3 B2 | 1.34M | 118.5 / 119.9 | 3.7 | 657 | 107.3 | 36.93 | 3.2 | 7.0 |
| ufsm_tiny | infer | 2x4x96x96x96 | 96^3 B2 | 1.34M | 27.3 / 29.0 | 0.5 | 106 | 19.8 | 7.88 | 3.5 | 9.5 |
| restore | train | 1x1x128x128x128 | 512^3 B1 | 7.80M | 125.7 / 128.6 | 4.4 | 1033 | 128.9 | 45.09 | 2.8 | 8.1 |
| restore | infer | 1x1x128x128x128 | 512^3 B1 | 7.80M | 26.8 / 26.9 | 0.5 | 168 | 24.3 | 9.65 | 2.8 | 11.9 |
| dino_train | train | 1x4x128x128x128 | 512^3-768^3 B1 | 12.82M | 358.1 / 384.8 | 10.0 | 1297 | 288.3 | 123.89 | 2.9 | 10.0 |
| dino_train | infer | 1x4x128x128x128 | 512^3-768^3 B1 | 12.82M | 195.5 / 198.7 | 1.1 | 235 | 54.6 | 29.31 | 6.7 | 5.7 |
| vwt | train | 1x2x64x64x192 | 128x128x384 B2 | 8.50M | 155.4 / 159.3 | 4.8 | 2107 | 151.1 | 60.22 | 2.6 | 6.3 |
| vwt | infer | 1x2x64x64x192 | 128x128x384 B2 | 8.50M | 41.4 / 45.7 | 0.2 | 483 | 40.9 | 17.30 | 2.4 | 7.6 |
| villawind | train | 1x2x64x64x192 | 128x128x384 B2 | 10.88M | 213.9 / 217.4 | 6.9 | 2125 | 201.2 | 81.59 | 2.6 | 5.4 |
| villawind | infer | 1x2x64x64x192 | 128x128x384 B2 | 10.88M | 57.4 / 58.7 | 0.2 | 465 | 53.2 | 20.62 | 2.8 | 6.5 |
| dinovol | train | 1x1x64x64x64 | 192^3 tiles (inference) | 64.23M | 124.9 / 126.8 | 2.1 | 2081 | 119.0 | 27.77 | 4.5 | 4.1 |
| dinovol | infer | 1x1x128x128x128 | 192^3 tiles (inference) | 64.23M | 423.7 / 429.5 | 1.4 | 440 | 267.8 | 119.45 | 3.5 | 3.6 |
| surfrecto | train | 1x1x128x128x128 | 256^3 B1 (inference) | 142.33M | 402.8 / 438.9 | 10.6 | 4495 | 411.0 | 168.14 | 2.4 | 11.6 |
| surfrecto | infer | 1x1x128x128x128 | 256^3 B1 (inference) | 142.33M | 87.4 / 87.8 | 0.8 | 758 | 78.0 | 39.99 | 2.2 | 16.4 |
| gambiarra | train | 8x1x64x64x64 | 64^3 (inference) | 24.50M | 306.5 / 326.3 | 8.0 | 1051 | 287.2 | 112.42 | 2.7 | 10.4 |
| gambiarra | infer | 8x1x64x64x64 | 64^3 (inference) | 24.50M | 49.2 / 49.7 | 0.8 | 157 | 51.2 | 24.85 | 2.0 | 19.1 |
| dino3d | train | 1x1x128x128x128 | 256^3 B1 (inference) | 142.09M | 456.2 / 466.5 | 10.0 | 2953 | 435.5 | 159.45 | 2.9 | 10.3 |
| dino3d | infer | 1x1x128x128x128 | 256^3 B1 (inference) | 142.09M | 76.7 / 77.0 | 0.8 | 438 | 67.4 | 37.38 | 2.1 | 18.7 |
| v8in | train | 1x1x96x256x256 | 96x256x256 (inference) | 56.16M | 381.8 / 419.4 | 7.6 | 881 | 369.5 | 126.45 | 3.0 | 8.9 |
| v8in | infer | 1x1x96x256x256 | 96x256x256 (inference) | 56.16M | 67.4 / 78.1 | 1.2 | 143 | 67.4 | 29.76 | 2.3 | 13.6 |
| hecate96 | train | 8x1x16x64x64 | 16x64x64 (inference) | 129.93M | 143.5 / 148.7 | 1.6 | 2617 | 155.9 | 46.02 | 3.1 | 10.5 |
| hecate96 | infer | 8x1x16x64x64 | 16x64x64 (inference) | 129.93M | 33.4 / 34.8 | 0.1 | 412 | 35.9 | 12.00 | 2.8 | 14.6 |
| reader_v3 | train | 4x1x17x384x384 | 17x384x384 (inference) | 34.65M | 490.1 / 504.0 | 11.8 | 2565 | 464.3 | 117.32 | 4.2 | 3.9 |
| reader_v3 | infer | 4x1x17x384x384 | 17x384x384 (inference) | 34.65M | 126.7 / 128.6 | 1.3 | 474 | 112.0 | 27.79 | 4.6 | 4.9 |
| ultra | train | 1x1x128x128x128 | 512^3 B1 | 54.04M | 183.8 / 187.2 | 5.5 | 1467 | 182.8 | 128.47 | 1.4 | 27.2 |
| ultra | infer | 1x1x128x128x128 | 512^3 B1 | 54.04M | 53.0 / 59.0 | 0.8 | 324 | 46.2 | 36.54 | 1.4 | 32.2 |
| ssl_heads | train | 1x128x32x32x32 | 64^3 cells (512^3 window) | 26.54M | 337.2 / 347.1 | 8.7 | 249 | 320.3 | 101.81 | 3.3 | 5.5 |
| ssl_heads | infer | 1x128x32x32x32 | 64^3 cells (512^3 window) | 13.27M | 405.4 / 406.8 | 2.2 | 35 | 42.8 | 14.27 | 28.4 | 1.1 |
| vesuvius_ps128 | train | 2x1x96x96x96 | 128^3 B2 | 102.45M | 380.4 / 391.5 | 8.5 | 2426 | 363.4 | 133.60 | 2.8 | 10.4 |
| vesuvius_ps128 | infer | 2x1x128x128x128 | 128^3 B2 | 102.45M | 141.7 / 143.5 | 1.6 | 359 | 118.0 | 73.50 | 1.9 | 20.3 |
| fiber | train | 2x1x64x64x64 | 256^3 B2 | 142.09M | 139.3 / 148.5 | 2.6 | 2920 | 161.3 | 46.57 | 3.0 | 8.4 |
| fiber | infer | 2x1x128x128x128 | 256^3 B2 | 142.09M | 148.2 / 153.1 | 1.6 | 438 | 123.2 | 73.97 | 2.0 | 19.4 |
| ink3d | train | 1x1x128x128x128 | 256^3 B2 | 142.09M | 384.4 / 408.9 | 10.0 | 2953 | 417.9 | 159.45 | 2.4 | 12.2 |
| ink3d | infer | 1x1x128x128x128 | 256^3 B2 | 142.09M | 75.0 / 77.7 | 0.8 | 438 | 67.5 | 37.38 | 2.0 | 19.1 |
| hybrid21 | train | 64x1x17x64x64 | 17x128x128 B64 | 34.65M | 206.7 / 226.7 | 5.2 | 2565 | 219.4 | 52.94 | 3.9 | 4.1 |
| hybrid21 | infer | 64x1x17x128x128 | 17x128x128 B64 | 34.65M | 217.3 / 221.1 | 2.4 | 474 | 199.2 | 49.40 | 4.4 | 5.0 |
| unet25d | train | 8x21x256x256 | 21x256x256 B8 (config crop) | 34.64M | 308.8 / 314.7 | 4.6 | 2462 | 297.1 | 56.80 | 5.4 | 4.2 |
| unet25d | infer | 8x21x256x256 | 21x256x256 B8 (config crop) | 34.64M | 89.7 / 91.2 | 0.3 | 453 | 78.2 | 15.15 | 5.9 | 4.6 |
| guided_unet | train | 1x1x128x128x128 | 128^3 B1 | 14.35M | 278.1 / 296.0 | 7.9 | 768 | 260.1 | 105.02 | 2.6 | 10.4 |
| guided_unet | infer | 1x1x128x128x128 | 128^3 B1 | 14.35M | 49.7 / 50.2 | 0.8 | 115 | 39.2 | 23.17 | 2.1 | 17.0 |
| mednext | train | 2x1x64x64x64 | 128^3-256^3 B2 | 10.53M | 338.9 / 341.3 | 10.1 | 1919 | 327.2 | 78.28 | 4.3 | 0.8 |
| mednext | infer | 2x1x128x128x128 | 128^3-256^3 B2 | 10.53M | 577.4 / 581.0 | 5.0 | 303 | 637.2 | 91.18 | 6.3 | 1.3 |
| primus | train | 2x1x96x96x96 | 128^3 B2 | 151.04M | 188.2 / 199.5 | 6.4 | 2142 | 182.4 | 61.87 | 3.0 | 2.8 |
| primus | infer | 2x1x128x128x128 | 128^3 B2 | 151.04M | 115.4 / 121.6 | 2.2 | 525 | 66.6 | 30.13 | 3.8 | 3.7 |
| dinovol_vit | train | 16x1x64x64x64 | 96^3 global + 48^3 local crops | 501.39M | 923.5 / 933.4 | 6.9 | 6838 | 866.2 | 270.42 | 3.4 | 3.4 |
| dinovol_vit | infer | 16x1x96x96x96 | 96^3 global + 48^3 local crops | 218.83M | 185.8 / 193.2 | 0.2 | 728 | 142.1 | 62.73 | 3.0 | 8.7 |
| kaggle_surf | train | 1x1x128x128x128 | 192^3 B2 | 230.97M | 203.2 / 211.8 | 4.6 | 1193 | 161.3 | 93.99 | 2.2 | 13.9 |
| kaggle_surf | infer | 1x1x192x192x192 | 192^3 B2 | 230.97M | 551.3 / 557.0 | 2.8 | 871 | 451.1 | 188.71 | 2.9 | 9.4 |
| lasagna | train | 2x1x96x96x96 | 128^3 B2 | 102.45M | 392.4 / 398.1 | 8.6 | 2418 | 360.8 | 133.99 | 2.9 | 10.1 |
| lasagna | infer | 2x1x128x128x128 | 128^3 B2 | 102.45M | 172.0 / 173.9 | 1.6 | 359 | 115.1 | 73.84 | 2.3 | 16.7 |
| resnet3d_ink | train | 32x1x32x64x64 | Zx64x64 tiles, Z 26-65 (inference) | 65.78M | 109.8 / 112.9 | 1.3 | 683 | 101.6 | 33.42 | 3.3 | 6.3 |
| resnet3d_ink | infer | 32x1x32x64x64 | Zx64x64 tiles, Z 26-65 (inference) | 65.78M | 24.6 / 25.0 | 0.3 | 107 | 20.8 | 5.70 | 4.3 | 9.0 |
| timesformer | train | 32x1x26x64x64 | 26x64x64 tiles (inference) | 29.79M | 979.7 / 980.5 | 12.5 | 1528 | 918.0 | 304.20 | 3.2 | 2.4 |
| timesformer | infer | 32x1x26x64x64 | 26x64x64 tiles (inference) | 29.79M | 167.0 / 167.7 | 0.3 | 356 | 155.9 | 32.39 | 5.2 | 4.7 |

## Where the time goes

Over the 30 training steps, 8.7 s of kernels against 3.0 s of floor; by kind of kernel, the time above the floor (5.7 s):

| kernels | time | above floor | share of the loss |
|---|---|---|---|
| large GEMMs (`gemm M x N x K b1`, N or K >= 4096: convs on the implicit GEMM, big linears) | 2227 ms | 1982 ms | 35% |
| elementwise / reductions (`map`: norms, activations, AdamW; 50k kernels) | 3019 ms | 1586 ms | 28% |
| small or batched GEMMs (attention, depthwise convs, tiny matrices) | 1850 ms | 1486 ms | 26% |
| direct convs (forward, data and weight gradients, weight staging) | 1607 ms | 605 ms | 11% |

1. **Convs that miss the direct conv.** The direct conv (`dconv`, 1.2-2.5x its floor) covers stride-1 3D convs up to 3^3. A
   stride-2 conv, its data gradient (a stride-2 transposed conv) and its weight gradient go to the implicit GEMM at 8-20x
   their floor (1-3 of the 25 TMAC/s). The worst kernel of every U-Net training step is `gemm 32x2097152x1728`, the data
   gradient of the 32 -> 64 stride-2 conv at 128^3: 52 ms against 4.6 in wind96, dino_train, surfrecto (65 ms against 3.9 in
   the ResEnc nets at 96^3 x 2). The strided convs lose ~80 ms of wind96's 278 ms step and ~100 of vesuvius_ps128's 380. A
   stride-2 direct conv (forward, and the data gradient parity-decomposed into 8 stride-1 convs, as ufsm does) is the
   largest single gain on the list.
2. **Depthwise convs** (MedNeXt) lower to batched GEMMs with one row (`gemm 1x27x524288 b64`, 35-226x their floor): mednext
   inference 577 ms against a 91 ms floor, 1.3 TFLOP/s. They want a depthwise direct conv (a map over the 27 taps).
3. **Maps**: ~1.5-5x their floor each, and many of them: a ResEnc training step is 2400-2900 kernels, most of them
   normalisation statistics and applications, activations and one AdamW update per parameter tensor. Fusing the optimiser
   into one multi-tensor kernel and the norms' apply into the following conv's operand load are the two levers.
   (Since done in part, after these tables: the norms' apply and activation are recomputed in the next conv's staging and
   AdamW is one kernel a parameter; training steps 34-37% fewer kernels, 5-11% faster on a 5060 Ti: docs/internals.md, block
   fusion.)
4. **Small-M GEMMs**: attention and MLP products with 13-16 rows (`gemm 13x864x4608 b64` in dinovol_vit, 40-50x;
   `gemm 16x512x2048 b832` in timesformer, 22-27x in its training step), and tiny batched matrices (`gemm 2x4x2 b65536` in
   hecate96, 300x; `gemm 8x8x4 b1536` in restore). The GEMM tiles (64-128 rows) run mostly empty; such products want a
   small-M tile or a map lowering.
5. **Long-K weight gradients as GEMMs** (`gemm 64x864x262144`, `64x1152x147456` in the 2.5D nets): 12-22x with the
   heuristic's split-K; the tuner usually finds a better split.
6. **Outside the kernels**: an inference step downloads its output to pageable host memory (~3.5 GB/s under WSL):
   dino_train's 48-channel 128^3 output is 116 of its 195 ms, ssl_heads' 1.07 GB of features 300 of 405 ms. dinovol inference
   spends ~85 ms a step building its graph on the host.

Found and fixed while porting (this branch): the arena gave every temporary its own bytes (now shared by liveness: vwt
inference 50.7 -> 1.9 GB, wind96 training at 96^3 6.5 -> 3.5 GB); the tuners allocated scratch for every buffer of the step
at once (vwt, villawind, dinovol and timesformer failed for memory even with `NWC_TUNE=0`); pools with padding or overlap
built an index table on the host every step (v8in inference 5.7 s -> 67 ms, resnet3d_ink 2.6 s -> 25 ms); batched GEMMs of
more than 65535 matrices failed to launch (hecate96); a 1^3 weight gradient took the direct conv (568 ms -> < 1 ms); the
first step of a 4850-kernel program compiled for minutes on one core (now `NWC_JIT_PROCS` processes); 256-root limits in
the graph walk and the reference interpreter.

## Round 2 (wf/opt2): fp4 end to end, GEMM split-K, fused channel sums

RTX PRO 6000 Blackwell (188 SMs, 1.6 TB/s), `NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`, per-net runs as netbench does them
(min of 5 steps). Changes:

- **Weight gradient on the block-scaled mma** under `NWC_ACT=mx4` (`kind::mxf4`) and `fp8` (`kind::mxf8f6f4`), after ultra's
  wgrad.cu (docs/internals.md): with the forward and data gradient already there, mx4 training is fp4 end to end.
  convbench -g 128 64 mx4 + SR: 3.06 ms bf16 -> 0.82 rounding + 0.53 mma.
- **GEMM heuristic**: split-K blocks count toward filling the device, splits as short as 4 k-tiles (was 16). The long-K,
  few-tile GEMMs (deep convs on the implicit GEMM, 160x512x27648, 192x64x5184) went 30-90x -> 10-15x their floor.
- **Channel sums in the stored format's writer** (`NWC_ACT`): a gradient read only by its QST and a bias-gradient SUM is no
  longer written in f32 and read back twice (lower.c find_qsums).
- **Small-volume 3^3 convs stay direct under fp8 / mx4** (opt1b's minimum tiles sent them to the GEMM, which decodes the
  stored operand per element).

ultra 128^3 train, untuned (min step ms):

| | main f8ac3c1 | wf/opt2 |
|---|---|---|
| RTX PRO 6000, mx4 + SR | 47.6 | 37.5 |
| RTX PRO 6000, fp8 + SR | 50.0 | 43.3 |
| RTX 5060 Ti, mx4 + SR | 146 | 97 |
| RTX 5060 Ti, fp8 + SR | 156 | 109 |
| RTX 5060 Ti, ultra_train (real data, NorMuon), mx4 + SR | 288 | 140 (ultra itself: 99) |

The 5060 Ti mx4 + SR step (NWC_PROFILE=1, 105 ms of kernels before the channel-sum fusion; non-kernel time ~3 ms):
forward and data-gradient convs 19.9 ms (ultra 8 + 9), weight gradients 24.6 (ultra 21: rounding 12.5, mma 8.2, bf16 for
the < 32-voxel rows 3.9), elementwise maps, stored-format writers and reductions 54.7 (ultra's rest 17), GEMMs 5.9. The fusion
took ~12 ms of the elementwise bucket. ultra_train adds NorMuon: its Newton-Schulz GEMMs (5 iterations a matrix, 472
kernels, 31 ms at 2.6x the bf16 floor) and 1300 elementwise kernels. Tuning (PRO 4500, NWC_TUNE=1 + NWC_SEARCH) gains < 3%
(56.6 -> 55.1 ms).

f32 activations (the default), all 60 runs against the wf/opt2 base: total 9790 -> 9827 ms, i.e. no change beyond
run-to-run noise (papyrus training 220-267 ms and ssl_heads inference 275-313 ms across repeated runs of either build).
Kernel time fell where the GEMMs are long-K or few-tile: ssl_heads train 287.7 -> 277.0 ms, villawind train 281.4 -> 258.9,
timesformer train 61.2 -> 52.0, unet25d train 39.8 -> 30.4, primus train 81.4 -> 76.5, v8in train 76.3 -> 69.4.

## Round 3 (wf/opt3): NorMuon in the Gram space, conv epilogues, GEMM tiles

RTX 5060 Ti, `NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`. Changes:

- **NorMuon's Newton-Schulz in the Gram space** (lib/optim.c newton_schulz): a matrix of at most 192 rows (and at least 3x
  as many columns) iterates on A = X X^T instead of X: B = bA + cA^2, Q <- aQ + BQ, A <- (aI + B) A (aI + B), then
  X5 = Q X. All such matrices of a step go together, padded to one size and batched, in f32 (`nt_matmul_f32`: the
  iteration amplifies rounding; bf16 there is 5 % off, tf32 10-40 %, f32 5e-5). Larger ones keep the bf16 X-space
  iteration. `NWC_NS_GRAM=0`: all in X space.
- **Conv epilogues** (`NWC_GEMM=bf16`, lower.c find_epis / fq_conv): an elementwise function of a direct conv's output and
  small tensors (bias add, padding mask) is computed in the conv's epilogue (kern oex) instead of being written by a map
  that reads the conv's f32 output back; a stored format (`NWC_ACT`) of a function of it (the ReLU the next conv reads) is
  quantised there too (kern q2 / q2x), so the conv's f32 output is not written at all where nothing else reads it.
- **The ReLU's gradient mask from the stored copy** (`NWC_ACT`, graph.c / grad.c node qz): the f32 pre-activation is no
  longer kept for the backward, as ultra's ReLU on read. `NWC_RELU_MASK=f32`: as before.
- **GEMM heuristic tiles**: at most 64x128 for bf16 and 64x64 for f32 (tuning picked them on every large NorMuon product,
  1.3-1.5x faster than 128x128); `NWC_TUNE=gemm` tunes only the GEMMs. The f32 GEMM reads its shared tiles as float4.
- The e2m1 weight-gradient rounding kernel stores uint4s; the 3-class head's bf16 weight gradient takes 32 input channels
  a block (2.11 -> 1.76 ms).

ultra (min / median step ms, mx4 + SR):

| | main 4f9b050 | wf/opt3 |
|---|---|---|
| `examples/nets/ultra train 8 128` (random data, AdamW) | 98.1 / 99.1 | 82.1 / 82.7 |
| ultra_train (real data, NorMuon), 30-40 steps | median 134.5 | median 106.4 (min 105.5; ultra itself: 99) |

ultra_train's kernels (NWC_PROFILE=min): ~101 ms, 2822 -> 1906 kernels. GEMMs 31 -> 19 ms (the Gram-space
products of the <= 192-row matrices 3.5 ms, the bf16 X-space ones of the 256-1280-row matrices 14 ms at 1.5x the bf16 floor), the
elementwise maps 26 -> 10, the stored-format writers 19 -> 14. Loss over 2000 real windows: block means 0.5256 / 0.4103
(wf/opt2 0.5495 / 0.4166; ultra 0.5254 / 0.4035; docs/ultra-compare.md).

## Round 3 (wf/fp4dgrad): the data gradient on fp4, its epilogue storing the next gradient

RTX 5060 Ti, `NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`, `NWC_ACT_SR=1`, min of 5 steps, main 7484635 -> wf/fp4dgrad
(docs/internals.md):

- **Tap pairs**: a data gradient (or forward conv) whose input has an odd number of 32-channel blocks takes `kind::mxf4`'s K 64
  as 2 taps x 32 channels instead of zero-padding half of it, at 2 blocks an SM. convbench -g 128 32 dgrad 2.04 -> 1.10 ms;
  ultra's 32x32 128^3 dgrad 1.07 -> 0.85.
- **The data gradient's epilogue writes the next stored gradient**: Q(where(y + b > 0, dgrad, 0)) and the bias gradient's channel
  sums (ultra fuses mask and SR into its dgrad epilogue the same way); the f32 gradient and the store-mx4 pass over it go.
  ultra: 25 store kernels (-5.7 ms) for +3.6 ms in the dgrad kernels (profiled), 4-7 ms a step unprofiled.

| train step, ms | mx4 main | mx4 branch | fp8 main | fp8 branch |
|---|---|---|---|---|
| ultra 128^3 | 95.8 | 92.1 | 109.1 | 109.4 |
| ultra_train (real data, NorMuon), 300 steps | 160.4 | 130.9 | | |
| dino_train | 191.6 | 182.9 | 209.9 | 208.8 |
| v8in | 307.7 | 288.7 | 249.8 | 249.3 |
| fiber | 396.3 | 388.5 | 502.9 | 503.2 |
| papyrus | 509.1 | 498.8 | 567.6 | 568.5 |
| guided_unet | 131.2 | 127.1 | 176.4 | 177.0 |

The other 20 nets that fit move by less than 2% either way (fp8 has no tap pairs: e4m3's K 32 is one tap). dinovol_vit,
mednext, villawind and vwt run out of memory at their default sizes on the 16 GB card (either build); mednext at 64^3 139.4 ->
139.4 (its depthwise data gradients are not on the block-scaled mma). Loss: ultra_train mx4 + SR, 2000 steps on the same
windows, block means 0.5475 / 0.4140 (round 2: 0.5495 / 0.4166; ultra 0.5254 / 0.4035); mean step 136.4 ms.

## Round 4 (wf/opt4): async steps, symmetric GEMMs, NorMuon passes, float4 GEMM loads

RTX 5060 Ti, `NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`, ultra_train (real data, NorMuon) mx4 + SR, median / min of 25-40
steps after 5, idle GPU, A/B alternated:

| change | median ms | |
|---|---|---|
| main (opt3 + fp4dgrad merged) | 103.8 (min 101.6) | |
| `nt_step_end_async` / `nt_sync` (ultra_train's default; `--sync` off) | 97.7 | the host builds step s+1 while the GPU runs s |
| symmetric GEMMs (lower.c mm_sym, kern gsym) | 95.0 | X X^T, A A: tiles below the diagonal skipped, mirrored in the epilogue; `NWC_GEMM_SYM=0` |
| e2m1 weight-gradient prep: 32 channels a uint4 (conv_cu.c wq_fast) | 93.6 | `NWC_WGQ_VEC=0` |
| NorMuon in fewer passes (lib/optim.c) | 90.7 | the norm scale folded into the first Newton-Schulz step, one-pass std, momentum in the parameter's shape |
| float4 operand loads in the pipelined bf16 GEMM (emit.c ld_vec, vgrp) | 88.1 | contiguity proven symbolically; `NWC_GEMM_VEC=0` |
| horizontal fusion of small identical maps (lower.c hfuse) | 87.7 | 1724 -> 1370 kernels a step; `NWC_HFUSE=0` |

What the profile showed: the replayed graph's device time (`NWC_HOSTTIME` now reports it) equalled the sum of the kernels'
(in-graph launches ~0.6 us each, measured), so fusing kernels for their launches buys little; the step's 6-10 ms beyond the
kernels was host time, which the async step hides. hfuse merges maps whose kernel text matches but for buffers and that
are independent (a parameter's optimiser maps and its same-shaped peers), member m at blockIdx.y m; only maps of at most
4 MB (a large map moved away from its producer loses its reads from L2: ultra infer +2.7 % before the limit).
`NWC_PROFILE=graph` times each kernel in the stream with the gap before it.

What is left (NWC_PROFILE=min, ~78 ms of kernels): GEMMs ~13 ms (NorMuon's X-space products ~2x the bf16 floor), the
stored-format writers ~9 (the largest re-reads an f32 skip), the e2m1 weight-gradient preps ~9 (2x their DRAM floor), the
fp4 weight gradients 7.5, data gradients 15, forward convs 8, the 3-class head's bf16 data and weight gradients 4.5 (x8 its
floor: 3 channels in a K 16 mma).

Merged with main's wf/nanfix (deterministic reductions; ultra_train 103.8 -> 115.8 ms on main, the data gradients' exact channel
sums +8.9 ms and split-K partials +1.6): the conv statistics by per-warp slots, a butterfly in the stored-format epilogue and a
finish kernel, split-K partials summed by a finish kernel (docs/internals.md). The same bits run to run (norm_repeat; vesuvius_ps128
inference drift 0); ultra_train median 87.8 / 88.1 ms (main 116.2 / 115.4); vesuvius_ps128 train 523.0 / 532.0 ms (main 535.0 /
534.9), fiber train 538.2 / 547.6 (main 556.6 / 549.6), vesuvius_ps128 infer 117.7 (main 127.3).

All nets (netbench -s 5, train and infer, default f32 activations, best of 2 runs each, main and branch alternated): total
-0.4 %; timesformer -7 / -12 %, ssl_heads train -8 %, dinovol_vit infer -12 %, primus -2 / -4 % (GEMM float4 loads,
symmetric products); every other net within +-3 %.

## Against ufsm

ufsm (`~/ufsm`, DESIGN.md) is the hand-written CUDA trainer these nets come from. Same network, same card class:

| net | nwc (this table, untuned) | nwc tuned | ufsm | PyTorch + cuDNN |
|---|---|---|---|---|
| ufsm_tiny, train 96^3 B2 (16-32-64-80, GN(8)+SiLU) | 118.5 ms (14.9 Mvox/s) | 86 ms (20.6) | 36 ms bf16, 31 ms fp8 (49 Mvox/s; RTX 5060 Ti) | 96.6 ms (5060 Ti) |
| restore, train (widths 16..192, as ufsm's P512 trainer) | 125.7 ms at 128^3 B1 (16.7 Mvox/s) | | 590 ms at P512 (~230 Mvox/s; MX-fp4, laptop 5080) | |
| wind96, train | 277.7 ms at 128^3 (7.5 Mvox/s) | | | |
| dino_train, train | 358.1 ms at 128^3 (5.9 Mvox/s) | | ~634 ms at P384 (89 Mvox/s; MX-fp4, laptop 5080) | |

On the one exact match nwc is 3.3x slower than ufsm untuned and 2.4x tuned, and between 1.2x slower and 1.1x faster than
PyTorch + cuDNN. On the production nets the gap is 10-15x per voxel: ufsm stores activations as MX-fp4 (nwc: f32 unless
`NWC_ACT`), runs patches 3-4x larger per edge in the same 16 GB (its planner recomputes and offloads; nwc keeps the whole step), and
has a stride-2 direct conv with a parity-decomposed data gradient (item 1 above).

## RTX PRO 6000 Blackwell: before and after the off-floor kernel work

Setup: a RunPod RTX PRO 6000 Blackwell Server Edition (188 SMs, 96 GB, 1598 GB/s measured; bf16 mma 113.4 T multiply-adds/s),
`NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`, each net at its real patch where it fits in 96 GB (vwt, villawind at 128,
dinovol at 128 train / 192 infer, fiber at 192 train / 256 infer), the same runs as netbench (`-s 5`, then 3 steps under
`NWC_PROFILE=1`). Floors as above with this card's bandwidth and rates. Before: main at 4b31473; after: wf/opt1b at bf98f97 (before the merge of main's fusion work)
(space-to-depth and parity-phase direct convs for stride 2, 2D convs as depth-1 3D ones, a too-few-tiles GEMM fallback,
depthwise stencils and their weight gradient, batch-folded and tiny GEMMs, a pipelined bf16 GEMM, 32-bit and unrolled
maps, tiled transposes, warp and column reductions, pipelined downloads, a peak-sized pinned pool, threads capped by the
cgroup quota: docs/internals.md, "Off-floor kernels").

| net | mode | input | step ms before | after | step / floor before | after | kernel ms after | floor ms after | TFLOP/s after |
|---|---|---|---|---|---|---|---|---|---|
| wind96 | train | 1x4x256x256x256 | 1094.3 | 454.2 | 3.6 | 1.4 | 390.8 | 314.08 | 45.2 |
| ift3 | train | 1x4x320x320x320 | 593.8 | 418.4 | 2.7 | 1.8 | 319.1 | 236.48 | 20.4 |
| papyrus | train | 1x4x256x256x256 | 343.8 | 297.3 | 2.3 | 1.9 | 199.4 | 154.73 | 25.5 |
| ufsm_tiny | train | 2x4x96x96x96 | 41.6 | 26.9 | 2.7 | 1.6 | 23.6 | 16.31 | 28.0 |
| restore | train | 1x1x320x320x320 | 671.8 | 470.0 | 2.3 | 1.5 | 424.5 | 304.87 | 32.7 |
| dino_train | train | 1x4x256x256x256 | 2762.2 | 609.2 | 7.5 | 1.6 | 465.9 | 374.70 | 43.8 |
| vwt | train | 1x2x128x128x384 | 469.9 | 347.7 | 1.7 | 1.3 | 337.8 | 268.81 | 23.3 |
| villawind | train | 1x2x128x128x384 | 649.3 | 487.9 | 1.7 | 1.3 | 481.9 | 380.45 | 19.5 |
| dinovol | train | 1x1x128x128x128 | 462.1 | 314.0 | 2.6 | 1.8 | 226.8 | 178.04 | 14.4 |
| surfrecto | train | 1x1x256x256x256 | 926.0 | 599.3 | 2.0 | 1.3 | 613.9 | 478.19 | 57.5 |
| gambiarra | train | 8x1x64x64x64 | 87.8 | 54.1 | 2.1 | 1.3 | 52.3 | 42.88 | 52.0 |
| dino3d | train | 1x1x256x256x256 | 895.2 | 554.4 | 2.1 | 1.3 | 553.3 | 439.17 | 62.1 |
| v8in | train | 1x1x96x256x256 | 127.9 | 87.0 | 2.5 | 1.7 | 88.8 | 51.42 | 32.8 |
| hecate96 | train | 8x1x16x64x64 | 62.3 | 50.3 | 3.8 | 3.0 | 58.2 | 16.52 | 29.2 |
| reader_v3 | train | 4x1x17x384x384 | 171.7 | 82.7 | 3.2 | 1.6 | 91.9 | 52.85 | 22.3 |
| ultra | train | 1x1x256x256x256 | 376.7 | 363.9 | 1.3 | 1.3 | 353.4 | 280.38 | 109.9 |
| ssl_heads | train | 1x128x64x64x64 | 767.7 | 474.3 | 2.1 | 1.3 | 430.5 | 359.89 | 31.0 |
| vesuvius_ps128 | train | 2x1x128x128x128 | 217.1 | 146.0 | 2.0 | 1.3 | 147.3 | 112.38 | 58.9 |
| fiber | train | 2x1x192x192x192 | 795.6 | 528.1 | 2.2 | 1.4 | 517.2 | 373.46 | 55.0 |
| ink3d | train | 1x1x256x256x256 | 863.7 | 559.6 | 2.0 | 1.3 | 548.4 | 439.17 | 61.5 |
| hybrid21 | train | 64x1x17x128x128 | 266.6 | 131.0 | 2.8 | 1.4 | 127.3 | 93.02 | 25.0 |
| unet25d | train | 8x21x256x256 | 112.2 | 41.2 | 4.7 | 1.8 | 46.2 | 22.89 | 30.0 |
| guided_unet | train | 1x1x128x128x128 | 88.4 | 49.9 | 2.2 | 1.2 | 52.2 | 40.56 | 50.8 |
| mednext | train | 2x1x128x128x128 | 812.5 | 414.1 | 2.3 | 1.2 | 415.6 | 346.99 | 4.9 |
| primus | train | 2x1x128x128x128 | 158.3 | 128.4 | 2.2 | 1.8 | 98.9 | 71.38 | 10.0 |
| dinovol_vit | train | 16x1x96x96x96 | 466.9 | 238.9 | 2.1 | 1.7 | 239.5 | 143.28 | 39.1 |
| kaggle_surf | train | 1x1x192x192x192 | 322.6 | 273.2 | 2.3 | 2.0 | 176.4 | 139.31 | 35.4 |
| lasagna | train | 2x1x128x128x128 | 235.0 | 151.3 | 2.1 | 1.3 | 144.3 | 112.90 | 56.9 |
| resnet3d_ink | train | 32x1x32x64x64 | 34.5 | 27.9 | 2.4 | 2.0 | 27.9 | 14.16 | 23.1 |
| timesformer | train | 32x1x26x64x64 | 290.3 | 78.0 | 1.8 | 1.6 | 78.9 | 48.80 | 30.4 |
| wind96 | infer | 1x4x256x256x256 | 279.7 | 121.1 | 3.9 | 1.7 | 90.9 | 71.37 | 57.6 |
| ift3 | infer | 1x4x320x320x320 | 313.6 | 98.9 | 6.1 | 1.9 | 78.1 | 50.78 | 30.2 |
| papyrus | infer | 1x4x256x256x256 | 108.3 | 60.6 | 3.1 | 1.7 | 48.9 | 34.94 | 43.5 |
| ufsm_tiny | infer | 2x4x96x96x96 | 12.8 | 9.8 | 3.5 | 2.7 | 5.8 | 3.67 | 26.3 |
| restore | infer | 1x1x320x320x320 | 174.5 | 116.6 | 2.5 | 1.7 | 106.2 | 68.99 | 45.9 |
| dino_train | infer | 1x4x256x256x256 | 724.8 | 210.7 | 8.0 | 2.4 | 113.0 | 89.52 | 43.3 |
| vwt | infer | 1x2x128x128x384 | 144.9 | 105.0 | 1.7 | 1.2 | 91.4 | 87.55 | 25.9 |
| villawind | infer | 1x2x128x128x384 | 182.1 | 131.7 | 1.6 | 1.2 | 122.4 | 111.66 | 24.1 |
| dinovol | infer | 1x1x192x192x192 | 1251.1 | 958.9 | 2.3 | 1.8 | 651.3 | 542.02 | 8.0 |
| surfrecto | infer | 1x1x256x256x256 | 195.2 | 152.3 | 1.6 | 1.3 | 149.9 | 117.83 | 75.5 |
| gambiarra | infer | 8x1x64x64x64 | 17.1 | 14.2 | 1.7 | 1.5 | 14.0 | 9.77 | 65.9 |
| dino3d | infer | 1x1x256x256x256 | 168.2 | 138.6 | 1.6 | 1.3 | 135.4 | 106.12 | 82.9 |
| v8in | infer | 1x1x96x256x256 | 26.3 | 23.2 | 2.2 | 2.0 | 20.1 | 11.49 | 39.7 |
| hecate96 | infer | 8x1x16x64x64 | 15.2 | 13.1 | 4.0 | 3.5 | 14.4 | 3.72 | 37.3 |
| reader_v3 | infer | 4x1x17x384x384 | 50.2 | 22.1 | 3.4 | 1.6 | 20.0 | 13.85 | 27.9 |
| ultra | infer | 1x1x256x256x256 | 116.4 | 89.6 | 1.7 | 1.3 | 80.9 | 67.26 | 152.2 |
| ssl_heads | infer | 1x128x64x64x64 | 1592.4 | 336.8 | 39.2 | 8.3 | 56.5 | 40.67 | 11.0 |
| vesuvius_ps128 | infer | 2x1x128x128x128 | 46.4 | 38.3 | 1.7 | 1.4 | 39.2 | 26.76 | 75.0 |
| fiber | infer | 2x1x256x256x256 | 397.1 | 279.6 | 1.9 | 1.3 | 261.1 | 212.50 | 82.2 |
| ink3d | infer | 1x1x256x256x256 | 166.7 | 140.4 | 1.6 | 1.3 | 134.7 | 106.12 | 81.8 |
| hybrid21 | infer | 64x1x17x128x128 | 83.1 | 33.4 | 3.2 | 1.4 | 30.4 | 24.49 | 32.9 |
| unet25d | infer | 8x21x256x256 | 40.1 | 13.4 | 5.7 | 2.1 | 10.4 | 6.30 | 30.9 |
| guided_unet | infer | 1x1x128x128x128 | 22.0 | 14.0 | 2.4 | 1.5 | 12.7 | 9.23 | 60.2 |
| mednext | infer | 2x1x128x128x128 | 163.5 | 74.5 | 2.9 | 1.3 | 73.2 | 56.00 | 9.0 |
| primus | infer | 2x1x128x128x128 | 57.4 | 46.4 | 3.9 | 3.2 | 22.0 | 14.67 | 9.3 |
| dinovol_vit | infer | 16x1x96x96x96 | 58.9 | 46.1 | 2.4 | 1.9 | 28.7 | 24.84 | 34.9 |
| kaggle_surf | infer | 1x1x192x192x192 | 245.6 | 199.2 | 3.0 | 2.5 | 101.7 | 80.37 | 25.9 |
| lasagna | infer | 2x1x128x128x128 | 64.4 | 42.3 | 2.4 | 1.6 | 37.4 | 26.95 | 67.9 |
| resnet3d_ink | infer | 32x1x32x64x64 | 7.9 | 6.9 | 4.6 | 4.2 | 4.9 | 1.63 | 32.2 |
| timesformer | infer | 32x1x26x64x64 | 43.4 | 15.7 | 3.3 | 1.2 | 16.0 | 13.01 | 50.3 |

All 60 runs faster; the sum of the step times 21937 -> 12013 ms (x1.83).

The 8 biggest movers of step / floor:

| net | mode | step / floor before | after | step ms before | after | what moved it |
|---|---|---|---|---|---|---|
| ssl_heads | infer | 39.2 | 8.3 | 1592.4 | 336.8 | host: the pool's threads capped by the cgroup quota (256 -> 40), the download pipelined |
| dino_train | train | 7.5 | 1.6 | 2762.2 | 609.2 | host: the 3.2 GB pinned target kept (pool budget = peak), copies on the pool |
| dino_train | infer | 8.0 | 2.4 | 724.8 | 210.7 | host: pipelined download, conversion on the pool; tiled transposes |
| ift3 | infer | 6.1 | 1.9 | 313.6 | 98.9 | stride-2 convs direct (space-to-depth), host download |
| unet25d | infer | 5.7 | 2.1 | 40.1 | 13.4 | 2D convs as depth-1 3D direct convs |
| unet25d | train | 4.7 | 1.8 | 112.2 | 41.2 | 2D convs as depth-1 3D direct convs |
| wind96 | infer | 3.9 | 1.7 | 279.7 | 121.1 | stride-2 convs direct (space-to-depth) |
| timesformer | infer | 3.3 | 1.2 | 43.4 | 15.7 | batch-folded and pipelined GEMMs, warp reductions |

Where the remaining time goes (after; kernel time against floor over all 60 runs, by kernel kind):

| kind | kernel runs | ms | floor ms | x | lost ms |
|---|---|---|---|---|---|
| dconv-wgrad | 961 | 1186 | 465 | 2.5 | 720 |
| map | 56630 | 5540 | 4949 | 1.1 | 591 |
| gemm | 4483 | 1216 | 698 | 1.7 | 517 |
| dconv | 4276 | 2302 | 1817 | 1.3 | 485 |
| convw | 4276 | 60 | 13 | 4.7 | 47 |
| scatter | 6 | 1 | 0 | 47.8 | 1 |

The biggest loser of each run (after):

| net | mode | kernel | ms | floor ms | x |
|---|---|---|---|---|---|
| wind96 | train | dconv-wgrad bf16 64x32 256x256x256 n1 | 19.01 | 8.18 | 2.3 |
| ift3 | train | dconv-wgrad bf16 32x16 320x320x320 n1 | 18.09 | 4.00 | 4.5 |
| papyrus | train | dconv-wgrad bf16 48x16 256x256x256 n1 | 14.02 | 3.07 | 4.6 |
| ufsm_tiny | train | dconv-wgrad bf16 48x16 96x96x96 n2 | 0.87 | 0.32 | 2.7 |
| restore | train | dconv-wgrad bf16 48x16 320x320x320 n1 | 29.20 | 5.99 | 4.9 |
| dino_train | train | dconv-wgrad bf16 96x32 256x256x256 n1 | 29.39 | 12.27 | 2.4 |
| vwt | train | dconv bf16 256x96 32x32x384 n1 | 6.05 | 2.30 | 2.6 |
| villawind | train | gemm 768x192x98304 b1 | 8.09 | 0.24 | 34.1 |
| dinovol | train | gemm 384x384x262144 b1 | 2.36 | 0.50 | 4.7 |
| surfrecto | train | dconv-wgrad bf16 32x32 256x256x256 n1 | 18.96 | 4.09 | 4.6 |
| gambiarra | train | dconv-wgrad bf16 64x32 64x64x64 n8 | 1.73 | 1.02 | 1.7 |
| dino3d | train | dconv-wgrad bf16 32x32 256x256x256 n1 | 19.05 | 4.09 | 4.7 |
| v8in | train | gemm 64x343x1572864 b1 | 3.72 | 0.30 | 12.2 |
| hecate96 | train | dconv bf16 2048x256 4x4x4 n8 | 0.55 | 0.01 | 69.1 |
| reader_v3 | train | dconv-wgrad bf16 16x16 17x384x384 n4 | 2.30 | 0.80 | 2.9 |
| ultra | train | dconv-wgrad bf16 64x32 256x256x256 n1 | 19.16 | 8.18 | 2.3 |
| ssl_heads | train | gemm 256x8192x262144 b1 | 15.05 | 5.55 | 2.7 |
| vesuvius_ps128 | train | dconv-wgrad bf16 32x32 128x128x128 n2 | 2.73 | 1.02 | 2.7 |
| fiber | train | dconv-wgrad bf16 32x32 192x192x192 n2 | 15.29 | 3.45 | 4.4 |
| ink3d | train | dconv-wgrad bf16 32x32 256x256x256 n1 | 19.01 | 4.09 | 4.6 |
| hybrid21 | train | dconv-wgrad bf16 16x16 17x128x128 n64 | 3.16 | 1.43 | 2.2 |
| unet25d | train | dconv-wgrad bf16 64x32 1x256x256 n8 | 0.72 | 0.13 | 5.7 |
| guided_unet | train | dconv-wgrad bf16 32x32 128x128x128 n1 | 1.39 | 0.51 | 2.7 |
| mednext | train | map out 134217728 red 27 | 3.99 | 0.38 | 10.5 |
| primus | train | gemm 512x108x524288 b1 | 3.09 | 0.81 | 3.8 |
| dinovol_vit | train | gemm 3456x2048x256 b1 | 0.78 | 0.02 | 37.3 |
| kaggle_surf | train | dconv-wgrad bf16 64x32 192x192x192 n1 | 7.44 | 3.45 | 2.2 |
| lasagna | train | dconv-wgrad bf16 32x32 128x128x128 n2 | 2.74 | 1.02 | 2.7 |
| resnet3d_ink | train | map out 33554432 red 1 | 1.76 | 0.51 | 3.5 |
| timesformer | train | gemm 512x1152x13312 b1 | 0.43 | 0.07 | 6.3 |
| wind96 | infer | dconv bf16 64x32 256x256x256 n1 | 10.60 | 8.18 | 1.3 |
| ift3 | infer | dconv bf16 32x16 320x320x320 n1 | 8.73 | 4.00 | 2.2 |
| papyrus | infer | dconv bf16 48x16 256x256x256 n1 | 7.24 | 3.07 | 2.4 |
| ufsm_tiny | infer | dconv bf16 48x16 96x96x96 n2 | 0.86 | 0.32 | 2.6 |
| restore | infer | dconv bf16 48x16 320x320x320 n1 | 15.31 | 5.99 | 2.6 |
| dino_train | infer | gemm 2097152x256x128 b1 | 5.80 | 2.02 | 2.9 |
| vwt | infer | gemm 2359296x64x32 b1 | 1.06 | 0.57 | 1.9 |
| villawind | infer | gemm 2359296x64x32 b1 | 1.07 | 0.57 | 1.9 |
| dinovol | infer | dconv bf16 384x384 96x96x96 n1 | 10.94 | 1.70 | 6.4 |
| surfrecto | infer | dconv bf16 64x32 256x256x256 n1 | 15.95 | 8.18 | 1.9 |
| gambiarra | infer | dconv bf16 64x32 64x64x64 n8 | 1.72 | 1.02 | 1.7 |
| dino3d | infer | dconv bf16 64x32 256x256x256 n1 | 15.88 | 8.18 | 1.9 |
| v8in | infer | dconv bf16 4096x512 12x8x8 n1 | 1.40 | 0.05 | 29.1 |
| hecate96 | infer | gemm 64x512x82944 b1 | 0.52 | 0.02 | 21.7 |
| reader_v3 | infer | dconv bf16 16x16 17x384x384 n4 | 1.82 | 0.80 | 2.3 |
| ultra | infer | dconv bf16 64x32 256x256x256 n1 | 15.90 | 8.18 | 1.9 |
| ssl_heads | infer | gemm 262144x2048x2048 b1 | 16.54 | 9.70 | 1.7 |
| vesuvius_ps128 | infer | dconv bf16 64x32 128x128x128 n2 | 3.51 | 2.05 | 1.7 |
| fiber | infer | dconv bf16 64x32 256x256x256 n2 | 34.14 | 16.36 | 2.1 |
| ink3d | infer | dconv bf16 64x32 256x256x256 n1 | 15.88 | 8.18 | 1.9 |
| hybrid21 | infer | dconv bf16 16x16 17x128x128 n64 | 2.82 | 1.43 | 2.0 |
| unet25d | infer | dconv bf16 64x32 1x256x256 n8 | 0.26 | 0.13 | 2.1 |
| guided_unet | infer | dconv bf16 64x32 128x128x128 n1 | 1.65 | 1.02 | 1.6 |
| mednext | infer | dconv bf16 64x128 128x128x128 n2 | 3.60 | 2.02 | 1.8 |
| primus | infer | dconv bf16 108x512 64x64x64 n2 | 2.22 | 0.81 | 2.7 |
| dinovol_vit | infer | gemm 864x3456x4096 b1 | 0.33 | 0.11 | 3.0 |
| kaggle_surf | infer | dconv bf16 64x32 192x192x192 n1 | 6.11 | 3.45 | 1.8 |
| lasagna | infer | dconv bf16 64x32 128x128x128 n2 | 3.47 | 2.05 | 1.7 |
| resnet3d_ink | infer | gemm 64x524288x343 b1 | 0.41 | 0.10 | 4.0 |
| timesformer | infer | gemm 13312x512x2048 b1 | 0.29 | 0.12 | 2.3 |

The direct conv's weight gradient at small channel counts (16 to 48 output channels over 256^3 to 320^3, x4.5) and its
forward 64x32 (x2) are what is left of the big nets' kernel time; ssl_heads' and the ViTs' GEMMs at x1.7 to x3. The rows
of x20 and more are kernels of microseconds.

## ssl_heads inference: the output reduced on the device (wf/sslout)

ssl_heads' 8.3x on the RTX PRO 6000 (336.8 ms at 64^3 against 40.7 ms of floor, 56.5 ms of kernels) was not its kernels: an
inference step downloaded its dense head logits, [S][8192] f32, 8.6 GB at 64^3, and a 1.07 GB concat copy built them. What the
head's logits are used for at inference is the prototype assignment, so the example now reduces them on the device to, per
position, the argmax and its softmax probability ([S][2], `assign` in examples/nets/ssl_heads.c; `NET_SSL_LOGITS=1` keeps the
dense logits, for --ref and anyone who wants them). netbench now counts host transfers in a step's floor: the floor is the
larger of the kernels' floors and the bytes up and down at `NETBENCH_PCIE_GBS` (28, measured: main downloads 1.07 GB at 32^3
in 38.3 ms on a 5060 Ti's PCIe 5.0 x8), so an output-bound step no longer reads as slow kernels.

RTX 5060 Ti (gpu1), `NWC_GEMM=bf16`, cached tune, ms a step (min):

| build | 32^3 step | kernels | host MB | 64^3 step |
|---|---|---|---|---|
| main ef88066 | 59.6 | 21.3 | 1090 | does not fit (17.2 GB live) |
| wf/sslout, `NET_SSL_LOGITS=1` | 59.2 | 21.2 | 1090 | |
| wf/sslout, four passes over the logits | 26.6 | 25.9 | 17 | 209.8 |
| wf/sslout, three (the row max taken once) | 24.0 | 23.4 | 17 | |
| + redfuse: the sum and the argmax one read (two passes) | 21.5 | | 17 | |
| + rowstats: the statistics in the GEMM's epilogue (no logits stored) | 19.1 | 18.6 | 17 | |

`redfuse` now merges sibling warp reductions of different ops (a row's sum of exp(x - max) and its argmax, after the max:
one read of the rows). Then `lower.c` `gemm_rowstats`: a GEMM whose product only row statistics read - a max, a sum, the
sum of exp(x - M), the max of an expression comparing x with M (an argmax), loads ready before it (a label: cross entropy's
target logit) - reduces each output tile's rows in its epilogue, in a fixed order, to partials per n tile its finish
combines (online softmax). ssl_heads' logits GEMM: 4.59 ms + 2 x 2.6 ms of reductions -> 7.56 ms (cached tune: its new
text untuned; 2.9x its MAC floor, the epilogue's passes over the accumulators), argmax equal on all 32768 rows against the
unfused path, p within 1.2e-10. Left: that GEMM's tile under the epilogue (tuning, an mma epilogue reading the accumulators
once), and the GEMMs at 1.3-1.5x.

Parked (wf/rowstats2, not on main): row statistics on tiles up to 128 x 128, a row's mma lanes shuffled first, so the
GEMM gets its unfused tile. Tuned, the fused GEMM ran 6.44 ms (no better than the 64 x 128 cap's 6.3) against 4.05 ms for
the bare GEMM: the epilogue's passes over the accumulators cost 2.4 ms, not the tile. Next, if ssl_heads (low priority)
comes back: an epilogue reading each accumulator once for all the statistics.

## Known issue: tuned picks that lose to the default in the step

Winding train at 192^3 on the RTX 5060 Ti (main 7652771, mcc eb2b463, picks from its tunewarm): the cached-tune profile
against an `NWC_TUNE=0` one, 4444 kernels matched by description and order. The tuned picks win on 76 kernels by 34.2 ms
and lose (by more than 3 % and 0.05 ms) on 10 by 5.4 ms:

| kernel | tuned ms | default ms |
|---|---|---|
| dconv-wgrad bf16 480x480 12^3 n8 | 15.54 | 12.73 |
| dconv mxf8 65x32 192^3 | 11.00 | 10.24 |
| dconv bf16 176x88 48^3 | 1.25 | 0.66 |
| dconv-wgrad bf16 480x480 24^3 | 5.34 | 5.01 |
| dconv bf16 256x64 96^3 | 9.35 | 9.06 |
| dconv wino-bf16 176x88 48^3 | 2.34 | 2.19 |
| dconv wino-bf16 120x120 24^3 (two) | 0.44, 0.34 | 0.29, 0.24 |
| dgrad wino-bf16 120x120 24^3 (two) | 0.35, 0.34 | 0.24, 0.24 |

Not diagnosed. The small ones work on a few MB to 120 MB, which the L2 holds: the tuner times a kernel alone, warm, where
the step runs it cold. The 12^3 weight gradient (131 MB) and the 65 x 32 (934 MB) do not fit that. A cheap fix, not made:
tunewarm re-times its final pick against the default in the step and keeps the faster.

## Studio and WSM v3: what is left (31 December 2026)

RTX 5080 Laptop, native Windows, mcc 6290473, each comparison in turns; other jobs used the CPU, and the card's clock moved by up to a sixth
between runs.

Studio in `mixed`, a step of 16 windows (fastest run of each of its 440 kernels): 161.6 ms, floors 105.2.

| kernels | ms | floor ms | x |
|---|---|---|---|
| 70 convs on 8-bit maps | 113.3 | 68.6 | 1.7 |
| 70 stores to 8 bits (norm and SiLU in them) | 23.8 | 15.4 | 1.5 |
| 2 Winograd convs in 16 bits (their floor is a direct conv's) | 15.5 | 17.0 | .9 |
| all others | 9.0 | 4.2 | 2.1 |

Its 48 -> 48 convs that write a residual sum channels-last take 5.2 and 6.1 ms, the one that writes it row-major 4.1. Tried on that, and not kept:

- **Channels-last bf16 outputs by whole 32-byte sectors** (two shuffles, one 4-byte store in the place of two 2-byte ones): the same bits,
  4.16, 4.21, 4.25 -> 4.22, 4.27, 4.30 s for 17 x 1024 x 1024. Half-filled sectors are not what it costs.
- **Row-major maps**: the readers lose more than the writer wins. 3.92 and 4.04 s as it is; `NWC_CL_QST=0` 4.07, 4.12; `NWC_CL_MAPS=0` 4.06, 4.22;
  `NWC_CL_STATS=0` 4.33, 4.30; `NWC_CL_GN=0` 4.42, 4.27.
- **Tuned kernels** (`NWC_TUNE` and `NWC_SEARCH` unset): Studio 3.69, 3.91, 3.71 -> 3.58, 3.57, 3.58 s; WSM v3 .206, .213, .217 -> .197, .208, .220 s a
  tile, no more than its spread. Tuning takes some 90 s for v3 there, in every job that starts with an empty cache.
- **Winograd for WSM v3's convs** (`NWC_WINO=1`): .239, .246 -> .251, .248 s a tile.

## A 28 M-parameter U-Net's training step at 512^3: the weight gradients (1 January 2027)

max's winding net (24, 64, 96, 128, 160, 192 channels from 256^3 down, Muon, bf16 convs, maps of 40 MB and more in bf16), RTX 5080 Laptop,
mcc 4beda54, `NWC_TUNE=0 NWC_SEARCH=0`, each comparison in turns; the card's clock moved by up to a sixth between runs.

Its 38 bf16 weight gradients were the largest kind of kernel, at twice their floor. What they spend, with the products or the staging taken out of
the kernel (ms, one run; the parts overlap):

| kernel | whole | products alone | staging alone | floor |
|---|---|---|---|---|
| 24 x 24 at 256^3 | 23 - 26 | 18 - 23 | 15 - 16 | 8.2 |
| 64 x 64 at 128^3 | 9.7 - 14.8 | 6.5 - 8.2 | 7.6 - 8.7 | 7.3 |

- **A warp a pair of channel tiles** (`conv_cu.c` `emit_wg_bal`; `NWC_WG_BAL=0`): a block of 9 warps, one a row of taps, leaves the four schedulers of an
  SM with 3, 2, 2 and 2. With a warp an (m tile, n tile, plane of taps) a block has 12, 18 or 24, and more channels a block cost warps, not
  registers: 24 input channels go in one block of exactly 24 (they were two of 16), 64 and 96 in blocks of 32. `convbench -g`, three rounds:
  24 x 24 at 256^3 25.5 - 28.8 -> 19.4 - 20.4 ms, 64 x 64 at 128^3 12.3 - 13.5 -> 9.2 - 11.6, 96 x 96 at 64^3 2.72 - 3.01 -> 2.63 - 2.65, 128 x 128 at 32^3
  .79 -> .74 - .85. Blocks of 32 at 128 and 160 channels lost 10 and 25 %, three m tiles at 64 a half. 2D convs keep the old form: not timed.
- **Row-major operands a row at a time** (`wg_row_loads`; `NWC_WG_ROW=0`): in a training step the maps lie row-major, and were staged two bytes
  a load, a norm's five numbers of the channel read again for every two values. 24 x 64 of stride 2 at 128^3, two rounds: 14.2, 15.9 -> 12.9,
  12.5 ms; the 3^3 ones, whose products hide it, within the noise. A map of one channel (a mask over the voxels) is read so too.
- **Exact blocks in the old form do not pay** (`NWC_DCV=0,0,3`: 24 channels in 9 warps): 26.5, 24.8 -> 34.7, 27.3 ms; two-stage staging
  (`0,0,0,2`) 37.1, 36.2, both together 51.9, 50.4. Winograd for weight gradients was tried on 26 December 2026 and did not pay either.
- **17 to 24 output channels in three products for four** (`fwd_sw_turn`, plan sw 3; `NWC_CONV_SW24=0`): 24 -> 24 at 256^3, three rounds, the forward
  15.2 - 15.9 -> 13.2 - 14.4 ms, the data gradient 15.9 - 16.6 -> 15.3 - 15.8; 8 -> 24 no different. The same bits.
- **Plain Muon's matrices together** (`lib/optim.c` `muon_all`; `NWC_NS_GRAM=0`): NorMuon's Gram-space path for matrices of any shape, tall ones
  as their transposes. 4603 -> 2794 kernels a step; the GEMMs' own time stayed at 13 - 16 ms.

All weight gradients of the step, two rounds: 195.7, 214.4 -> 176.3, 178.7 ms (the Winograd convs, which nothing changed, 118.5, 126.0 and 121.8,
124.1). The gradient at trained weights on six real crops of 512^3: cosine 1.0000000 to the old forms' on each, .99917 at the least to full f32's,
as before.

The step, three rounds in turns (ms: a fifth of the steps under it, the fastest, the median; the card's own time a step in each round):

| | a fifth under | fastest | median | card |
|---|---|---|---|---|
| all of it off | 613 | 604 | 623 | 635.0, 675.2, 622.7 |
| all of it on (the default) | 576 | 565 | 604 | 600.1, 584.4, 666.3 |
| on, Muon a matrix at a time (`NWC_NS_GRAM=0`) | 584 | 577 | 592 | 648.8, 587.5, 593.2 |
| on, and the convs' gradients in e4m3 | 540 | 527 | 550 | 556.0, 545.6, 552.2 |

So 1809 kernels fewer in Muon gain nothing that shows over the spread.

- **The gradients alone in 8 bits** (`NWC_PREC_SET` with the line `* .8.8.`; not the default): 6 % of the step. At trained weights on the six
  crops the gradient's cosine is .99998 and more to the bf16 step's and .99908 at the least to full f32's (.99917 without): it passes the .999 test,
  with little room, and its length is .3 to .7 % short on every crop. Six crops and no loss curve: another mix passed by as little
  on four crops and failed on eight fresh ones (internals.md, "Low precision in training: what holds").
- **A weight as the sum of two e4m3 terms**, by estimate only, not built: two passes at the 8-bit rate are 61 TMAC/s for bf16's 32.5. The 64-channel convs run
  through Winograd at .8 to 1.0 of a direct bf16 floor already, which two 8-bit passes at Studio's 1.7 times their floor would not beat; the
  24 x 24 ones would win some 3 ms each, 2 % of the step in all, and the activations' own rounding stays.
- `NWC_STORE_BF16=4`, `NWC_GRAPHOPT=1`, `NWC_GRAPH=0` on the net before its norms were rewritten, three rounds on a busy machine: 764, 785, 749 ms as it is; 768,
  734, 839; 776, 842, 775; 881, 876, 797. None wins.

**The whole step with the compiler of the same day** (mcc ad6e733: integer sums in one form, own SASS's new orders), and the net's group norms by
sums of each channel that the convolutions add up. Three rounds in turns, ms; the time to get going from an empty cache, six compiling processes, twice:

| | fastest | a fifth under | median | card | from an empty cache |
|---|---|---|---|---|---|
| mcc 4beda54, nwc and the net before | 713 | 724 | 747 | 748 | 35, 37 s |
| now | 561 | 600 | 631 | 604 | 25, 23 s |
| now, with `PX_TRIES=1` | 546 | 577 | 602 | 579 | 47, 59 s |

`PX_TRIES=1` (own SASS: the large kernels in four other ways too) is off unless it is in the environment. Timed kernel by kernel in their place it is worth 3 ms
a step, less than the rounds above are apart. For training that runs for hours; not for tests, gates or short runs. It is part of the key of
mcuda's cubin cache, so such a run makes its kernels anew once, beside those made without.

**Its gradient against full f32's**, at trained weights on six real crops of 512^3: in f32 the old and the new step agree to cosine 1.0000000. In bf16 the
smallest cosine is .99917 where it was .99939; the limit is .999. The cause is the net's new norm alone: a group's mean and spread follow from sums over
each channel, which a 16-bit map rounds in another way. The new compiler and nwc with the old norm give the old digits, the old ones with the new norm
.99917. It is one crop, always the same: as it is and with 6 % more and 6 % less contrast .99917 each time, with the old norm .99939, .99935 and .99952; the
other five stay over .9998 with both, and of all 18 comparisons the new norm is the nearer to f32 in 7. The loss after 12 steps moves by the same cause from
3.2251 to 3.2277; in full f32 it is 3.2299 with either norm.

Left: 8 x 24 at 256^3, whose input is the 8-bit volume, 15 ms at a floor of 3.8 (staged a value at a time; loading its other operand by rows
changed nothing), and the stores to bf16, 27 - 31 ms at a floor of 20.

## Per net: the 10 kernels losing the most time to their floor

#### wind96, train (1x4x128x128x128): 277.7 ms a step, kernels 242.2 ms, floor 102.03 ms (step x2.7, kernels x2.4), 1416 GMAC, 53.56 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k676 gemm 32x2097152x1728 b1 | 51.917 | 4.598 | mac | 11.3 | 47.319 |
| k633 gemm 64x262144x2592 b1 | 17.716 | 1.724 | mac | 10.3 | 15.992 |
| k678 gemm 64x864x262144 b1 | 8.799 | 0.575 | mac | 15.3 | 8.224 |
| k20 gemm 64x262144x864 b1 | 5.351 | 0.575 | mac | 9.3 | 4.776 |
| k590 gemm 96x32768x3456 b1 | 3.823 | 0.431 | mac | 8.9 | 3.392 |
| k336 dconv-wgrad bf16 64x32 128x128x128 n1 | 7.830 | 4.598 | mac | 1.7 | 3.232 |
| k635 gemm 96x1728x32768 b1 | 3.059 | 0.216 | mac | 14.2 | 2.843 |
| k322 dconv-wgrad bf16 32x32 128x128x128 n1 | 4.512 | 2.299 | mac | 2.0 | 2.213 |
| k692 dconv-wgrad bf16 32x32 128x128x128 n1 | 4.246 | 2.299 | mac | 1.8 | 1.947 |
| k51 gemm 96x32768x1728 b1 | 1.656 | 0.216 | mac | 7.7 | 1.440 |

#### wind96, infer (1x4x128x128x128): 78.9 ms a step, kernels 39.0 ms, floor 22.65 ms (step x3.5, kernels x1.7), 427 GMAC, 8.75 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k11 gemm 64x262144x864 b1 | 5.716 | 0.575 | mac | 9.9 | 5.141 |
| k28 gemm 96x32768x1728 b1 | 1.602 | 0.216 | mac | 7.4 | 1.386 |
| k45 gemm 128x4096x2592 b1 | 0.626 | 0.054 | mac | 11.6 | 0.572 |
| k1 dconv bf16 4x32 128x128x128 n1 | 0.902 | 0.337 | mem | 2.7 | 0.565 |
| k153 gemm 64x128x64 b4096 | 0.722 | 0.225 | mem | 3.2 | 0.497 |
| k6 dconv bf16 32x32 128x128x128 n1 | 2.676 | 2.299 | mac | 1.2 | 0.377 |
| k154 gemm 128x128x64 b4096 | 0.826 | 0.449 | mem | 1.8 | 0.377 |
| k161 dconv bf16 32x32 128x128x128 n1 | 2.653 | 2.299 | mac | 1.2 | 0.354 |
| k100 dconv bf16 352x160 8x8x8 n1 | 0.356 | 0.031 | mac | 11.5 | 0.325 |
| k98 gemm 8x8x4 b1536 | 0.287 | 0.001 | mem | 287.0 | 0.286 |

#### ift3, train (1x4x128x128x128): 92.7 ms a step, kernels 93.6 ms, floor 32.06 ms (step x2.9, kernels x2.9), 278 GMAC, 24.32 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k805 gemm 16x2097152x432 b1 | 12.010 | 0.575 | mac | 20.9 | 11.435 |
| k762 gemm 16x262144x864 b1 | 2.221 | 0.144 | mac | 15.4 | 2.077 |
| k821 dconv-wgrad bf16 16x16 128x128x128 n1 | 1.978 | 0.575 | mac | 3.4 | 1.403 |
| k391 dconv-wgrad bf16 32x16 128x128x128 n1 | 2.545 | 1.149 | mac | 2.2 | 1.396 |
| k807 gemm 16x432x262144 b1 | 1.558 | 0.169 | mem | 9.2 | 1.389 |
| k20 gemm 16x262144x432 b1 | 1.242 | 0.169 | mem | 7.3 | 1.073 |
| k719 gemm 32x32768x1728 b1 | 0.934 | 0.072 | mac | 13.0 | 0.862 |
| k416 map out 8 red 1 | 0.684 | 0.000 | mem | 0.0 | 0.684 |
| k0 convw bf16 4x16 128x128x128 n1 | 0.652 | 0.000 | mem | 0.0 | 0.652 |
| k363 gemm 1x16x2097152 b1 | 0.785 | 0.159 | mem | 4.9 | 0.626 |

#### ift3, infer (1x4x128x128x128): 23.9 ms a step, kernels 30.0 ms, floor 6.21 ms (step x3.9, kernels x4.8), 89 GMAC, 3.94 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k0 convw bf16 4x16 128x128x128 n1 | 2.202 | 0.000 | mem | 0.0 | 2.202 |
| k11 gemm 16x262144x432 b1 | 2.031 | 0.169 | mem | 12.0 | 1.862 |
| k165 map out 8 red 1 | 1.450 | 0.000 | mem | 0.0 | 1.450 |
| k116 convw bf16 448x192 4x4x4 n1 | 1.362 | 0.016 | mem | 85.1 | 1.346 |
| k48 map out 8 red 32768 | 1.137 | 0.001 | mem | 1137.0 | 1.136 |
| k183 gemm 64x128x64 b1024 | 1.133 | 0.056 | mem | 20.2 | 1.077 |
| k1 dconv bf16 4x16 128x128x128 n1 | 0.766 | 0.187 | mem | 4.1 | 0.579 |
| k129 gemm 8x8x4 b1536 | 0.546 | 0.001 | mem | 546.0 | 0.545 |
| k157 gemm 32x32x16 b2048 | 0.558 | 0.014 | mem | 39.9 | 0.544 |
| k9 map out 33554432 red 1 | 0.842 | 0.300 | mem | 2.8 | 0.542 |

#### papyrus, train (1x4x128x128x128): 119.7 ms a step, kernels 108.1 ms, floor 44.04 ms (step x2.7, kernels x2.5), 499 GMAC, 28.81 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k418 gemm 16x2097152x864 b1 | 19.481 | 1.149 | mac | 17.0 | 18.332 |
| k375 gemm 32x262144x1728 b1 | 7.433 | 0.575 | mac | 12.9 | 6.858 |
| k332 gemm 64x32768x2592 b1 | 2.631 | 0.216 | mac | 12.2 | 2.415 |
| k226 dconv-wgrad bf16 48x16 128x128x128 n1 | 3.752 | 1.724 | mac | 2.2 | 2.028 |
| k420 gemm 32x432x262144 b1 | 1.983 | 0.187 | mem | 10.6 | 1.796 |
| k20 gemm 32x262144x432 b1 | 1.872 | 0.187 | mem | 10.0 | 1.685 |
| k228 gemm 64x64x128 b4096 | 1.175 | 0.225 | mem | 5.2 | 0.950 |
| k377 gemm 64x864x32768 b1 | 0.955 | 0.072 | mac | 13.3 | 0.883 |
| k51 gemm 64x32768x864 b1 | 0.702 | 0.072 | mac | 9.8 | 0.630 |
| k198 gemm 1x16x2097152 b1 | 0.777 | 0.159 | mem | 4.9 | 0.618 |

#### papyrus, infer (1x4x256x256x256): 261.9 ms a step, kernels 178.5 ms, floor 75.25 ms (step x3.5, kernels x2.4), 1318 GMAC, 39.89 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k11 gemm 32x2097152x432 b1 | 20.706 | 1.498 | mem | 13.8 | 19.208 |
| k94 dconv bf16 48x16 256x256x256 n1 | 30.779 | 13.794 | mac | 2.2 | 16.985 |
| k92 gemm 256x256x128 b8192 | 13.767 | 3.595 | mem | 3.8 | 10.172 |
| k91 gemm 128x256x128 b8192 | 9.002 | 1.798 | mem | 5.0 | 7.204 |
| k99 dconv bf16 16x16 256x256x256 n1 | 10.490 | 4.598 | mac | 2.3 | 5.892 |
| k28 gemm 64x262144x864 b1 | 6.391 | 0.575 | mac | 11.1 | 5.816 |
| k97 map out 268435456 red 1 | 6.825 | 2.397 | mem | 2.8 | 4.428 |
| k6 dconv bf16 16x16 256x256x256 n1 | 8.407 | 4.598 | mac | 1.8 | 3.809 |
| k102 map out 268435456 red 1 | 6.085 | 2.397 | mem | 2.5 | 3.688 |
| k1 dconv bf16 4x16 256x256x256 n1 | 5.139 | 1.498 | mem | 3.4 | 3.641 |

#### ufsm_tiny, train (2x4x96x96x96): 118.5 ms a step, kernels 107.3 ms, floor 36.93 ms (step x3.2, kernels x2.9), 413 GMAC, 24.27 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k418 gemm 16x1769472x864 b1 | 20.417 | 0.970 | mac | 21.0 | 19.447 |
| k375 gemm 32x221184x1728 b1 | 8.800 | 0.485 | mac | 18.1 | 8.315 |
| k420 gemm 32x432x221184 b1 | 2.733 | 0.158 | mem | 17.3 | 2.575 |
| k332 gemm 64x27648x2160 b1 | 2.473 | 0.152 | mac | 16.3 | 2.321 |
| k226 dconv-wgrad bf16 48x16 96x96x96 n2 | 3.011 | 1.455 | mac | 2.1 | 1.556 |
| k20 gemm 32x221184x432 b1 | 1.642 | 0.158 | mem | 10.4 | 1.484 |
| k377 gemm 64x864x27648 b1 | 1.184 | 0.061 | mac | 19.4 | 1.123 |
| k227 gemm 96x48x96 b6144 | 1.365 | 0.506 | mem | 2.7 | 0.859 |
| k228 gemm 48x48x96 b6144 | 1.031 | 0.190 | mem | 5.4 | 0.841 |
| k164 map out 84934656 red 1 | 1.460 | 0.758 | mem | 1.9 | 0.702 |

#### ufsm_tiny, infer (2x4x96x96x96): 27.3 ms a step, kernels 19.8 ms, floor 7.88 ms (step x3.5, kernels x2.5), 129 GMAC, 4.21 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k11 gemm 32x221184x432 b1 | 2.121 | 0.158 | mem | 13.4 | 1.963 |
| k94 dconv bf16 48x16 96x96x96 n2 | 2.967 | 1.455 | mac | 2.0 | 1.512 |
| k0 convw bf16 4x16 96x96x96 n2 | 0.817 | 0.000 | mem | 0.0 | 0.817 |
| k92 gemm 96x96x48 b6144 | 1.054 | 0.379 | mem | 2.8 | 0.675 |
| k6 dconv bf16 16x16 96x96x96 n2 | 1.051 | 0.485 | mac | 2.2 | 0.566 |
| k28 gemm 64x27648x864 b1 | 0.623 | 0.061 | mac | 10.2 | 0.562 |
| k91 gemm 48x96x48 b6144 | 0.717 | 0.190 | mem | 3.8 | 0.527 |
| k45 gemm 80x3456x1728 b1 | 0.330 | 0.019 | mac | 17.4 | 0.311 |
| k90 gemm 48x96x48 b3072 | 0.377 | 0.095 | mem | 4.0 | 0.282 |
| k39 convw bf16 64x64 24x24x24 n2 | 0.282 | 0.001 | mem | 282.0 | 0.281 |

#### restore, train (1x1x128x128x128): 125.7 ms a step, kernels 128.9 ms, floor 45.09 ms (step x2.8, kernels x2.9), 510 GMAC, 29.25 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k674 gemm 16x2097152x864 b1 | 21.968 | 1.149 | mac | 19.1 | 20.819 |
| k631 gemm 32x262144x1728 b1 | 7.428 | 0.575 | mac | 12.9 | 6.853 |
| k588 gemm 64x32768x2592 b1 | 3.232 | 0.216 | mac | 15.0 | 3.016 |
| k20 gemm 32x262144x432 b1 | 2.761 | 0.187 | mem | 14.8 | 2.574 |
| k676 gemm 32x432x262144 b1 | 2.399 | 0.187 | mem | 12.8 | 2.212 |
| k334 dconv-wgrad bf16 48x16 128x128x128 n1 | 3.604 | 1.724 | mac | 2.1 | 1.880 |
| k276 dconv bf16 48x16 128x128x128 n1 | 2.802 | 1.724 | mac | 1.6 | 1.078 |
| k336 gemm 64x64x128 b4096 | 1.225 | 0.225 | mem | 5.4 | 1.000 |
| k272 gemm 64x128x64 b4096 | 1.202 | 0.225 | mem | 5.3 | 0.977 |
| k545 gemm 96x4096x3456 b1 | 0.942 | 0.054 | mac | 17.4 | 0.888 |

#### restore, infer (1x1x128x128x128): 26.8 ms a step, kernels 24.3 ms, floor 9.65 ms (step x2.8, kernels x2.5), 159 GMAC, 5.05 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k98 gemm 8x8x4 b1536 | 1.866 | 0.001 | mem | 1866.0 | 1.865 |
| k11 gemm 32x262144x432 b1 | 1.946 | 0.187 | mem | 10.4 | 1.759 |
| k156 dconv bf16 48x16 128x128x128 n1 | 3.103 | 1.724 | mac | 1.8 | 1.379 |
| k28 gemm 64x32768x864 b1 | 0.728 | 0.072 | mac | 10.1 | 0.656 |
| k153 gemm 64x128x64 b4096 | 0.697 | 0.225 | mem | 3.1 | 0.472 |
| k1 dconv bf16 1x16 128x128x128 n1 | 0.553 | 0.159 | mem | 3.5 | 0.394 |
| k45 gemm 96x4096x1728 b1 | 0.380 | 0.027 | mac | 14.1 | 0.353 |
| k154 gemm 128x128x64 b4096 | 0.779 | 0.449 | mem | 1.7 | 0.330 |
| k0 convw bf16 1x16 128x128x128 n1 | 0.298 | 0.000 | mem | 0.0 | 0.298 |
| k100 dconv bf16 320x128 8x8x8 n1 | 0.300 | 0.022 | mac | 13.6 | 0.278 |

#### dino_train, train (1x4x128x128x128): 358.1 ms a step, kernels 288.3 ms, floor 123.89 ms (step x2.9, kernels x2.3), 1787 GMAC, 62.03 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k854 gemm 32x2097152x1728 b1 | 51.869 | 4.598 | mac | 11.3 | 47.271 |
| k811 gemm 64x262144x2592 b1 | 16.667 | 1.724 | mac | 9.7 | 14.943 |
| k856 gemm 64x864x262144 b1 | 10.178 | 0.575 | mac | 17.7 | 9.603 |
| k357 map out 201326592 red 1 | 9.992 | 1.797 | mem | 5.6 | 8.195 |
| k20 gemm 64x262144x864 b1 | 5.242 | 0.575 | mac | 9.1 | 4.667 |
| k417 dconv-wgrad bf16 96x32 128x128x128 n1 | 11.159 | 6.897 | mac | 1.6 | 4.262 |
| k416 dconv bf16 32x96 128x128x128 n1 | 9.983 | 6.897 | mac | 1.4 | 3.086 |
| k768 gemm 96x32768x3456 b1 | 3.313 | 0.431 | mac | 7.7 | 2.882 |
| k813 gemm 96x1728x32768 b1 | 2.994 | 0.216 | mac | 13.9 | 2.778 |
| k419 gemm 64x64x128 b8192 | 2.998 | 0.449 | mem | 6.7 | 2.549 |

#### dino_train, infer (1x4x128x128x128): 195.5 ms a step, kernels 54.6 ms, floor 29.31 ms (step x6.7, kernels x1.9), 553 GMAC, 10.97 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k11 gemm 64x262144x864 b1 | 6.928 | 0.575 | mac | 12.0 | 6.353 |
| k28 gemm 96x32768x1728 b1 | 1.752 | 0.216 | mac | 8.1 | 1.536 |
| k228 dconv bf16 32x32 128x128x128 n1 | 3.632 | 2.299 | mac | 1.6 | 1.333 |
| k6 dconv bf16 32x32 128x128x128 n1 | 3.530 | 2.299 | mac | 1.5 | 1.231 |
| k220 gemm 64x128x64 b8192 | 1.511 | 0.449 | mem | 3.4 | 1.062 |
| k223 dconv bf16 96x32 128x128x128 n1 | 7.859 | 6.897 | mac | 1.1 | 0.962 |
| k221 gemm 128x128x64 b8192 | 1.601 | 0.899 | mem | 1.8 | 0.702 |
| k233 dconv bf16 32x48 128x128x128 n1 | 1.435 | 0.749 | mem | 1.9 | 0.686 |
| k45 gemm 128x4096x2592 b1 | 0.699 | 0.054 | mac | 12.9 | 0.645 |
| k1 dconv bf16 4x32 128x128x128 n1 | 0.938 | 0.337 | mem | 2.8 | 0.601 |

#### vwt, train (1x2x64x64x192): 155.4 ms a step, kernels 151.1 ms, floor 60.22 ms (step x2.6, kernels x2.5), 487 GMAC, 42.23 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k1466 gemm 32x196608x1728 b1 | 4.424 | 0.431 | mac | 10.3 | 3.993 |
| k1432 gemm 64x49152x2592 b1 | 2.490 | 0.323 | mac | 7.7 | 2.167 |
| k1468 gemm 64x864x49152 b1 | 1.203 | 0.108 | mac | 11.1 | 1.095 |
| k31 gemm 64x49152x864 b1 | 0.936 | 0.108 | mac | 8.7 | 0.828 |
| k1434 gemm 96x1728x12288 b1 | 0.825 | 0.081 | mac | 10.2 | 0.744 |
| k734 gemm 8x8x16 b36864 | 0.717 | 0.032 | mem | 22.4 | 0.685 |
| k607 gemm 8x16x8 b36864 | 0.714 | 0.032 | mem | 22.3 | 0.682 |
| k62 gemm 96x12288x1728 b1 | 0.694 | 0.081 | mac | 8.6 | 0.613 |
| k102 map out 2359296 red 1 | 0.537 | 0.021 | mem | 25.6 | 0.516 |
| k0 gemm 32x196608x54 b1 | 0.520 | 0.035 | mem | 14.9 | 0.485 |

#### vwt, infer (1x2x64x64x192): 41.4 ms a step, kernels 40.9 ms, floor 17.30 ms (step x2.4, kernels x2.4), 158 GMAC, 11.74 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k18 gemm 64x49152x864 b1 | 0.909 | 0.108 | mac | 8.4 | 0.801 |
| k447 gemm 8x16x8 b36864 | 0.718 | 0.032 | mem | 22.4 | 0.686 |
| k36 gemm 96x12288x1728 b1 | 0.678 | 0.081 | mac | 8.4 | 0.597 |
| k0 gemm 32x196608x54 b1 | 0.422 | 0.035 | mem | 12.1 | 0.387 |
| k468 gemm 16x32x16 b18432 | 0.420 | 0.063 | mem | 6.7 | 0.357 |
| k230 gemm 192x48x192 b256 | 0.391 | 0.084 | mem | 4.7 | 0.307 |
| k404 gemm 192x48x192 b256 | 0.385 | 0.084 | mem | 4.6 | 0.301 |
| k172 gemm 192x48x192 b256 | 0.376 | 0.084 | mem | 4.5 | 0.292 |
| k346 gemm 192x48x192 b256 | 0.375 | 0.084 | mem | 4.5 | 0.291 |
| k288 gemm 192x48x192 b256 | 0.374 | 0.084 | mem | 4.5 | 0.290 |

#### villawind, train (1x2x64x64x192): 213.9 ms a step, kernels 201.2 ms, floor 81.59 ms (step x2.6, kernels x2.5), 574 GMAC, 60.60 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k1466 gemm 32x196608x1728 b1 | 5.206 | 0.431 | mac | 12.1 | 4.775 |
| k1432 gemm 64x49152x2592 b1 | 2.796 | 0.323 | mac | 8.7 | 2.473 |
| k1468 gemm 64x864x49152 b1 | 1.213 | 0.108 | mac | 11.2 | 1.105 |
| k31 gemm 64x49152x864 b1 | 0.936 | 0.108 | mac | 8.7 | 0.828 |
| k1434 gemm 96x1728x12288 b1 | 0.905 | 0.081 | mac | 11.2 | 0.824 |
| k718 gemm 64x768x192 b192 | 0.841 | 0.072 | mac | 11.7 | 0.769 |
| k589 gemm 8x16x8 b36864 | 0.729 | 0.032 | mem | 22.8 | 0.697 |
| k716 gemm 8x8x16 b36864 | 0.711 | 0.032 | mem | 22.2 | 0.679 |
| k62 gemm 96x12288x1728 b1 | 0.685 | 0.081 | mac | 8.5 | 0.604 |
| k552 gemm 192x192x768 b64 | 0.651 | 0.072 | mac | 9.0 | 0.579 |

#### villawind, infer (1x2x64x64x192): 57.4 ms a step, kernels 53.2 ms, floor 20.62 ms (step x2.8, kernels x2.6), 187 GMAC, 14.30 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k18 gemm 64x49152x864 b1 | 0.937 | 0.108 | mac | 8.7 | 0.829 |
| k429 gemm 8x16x8 b36864 | 0.726 | 0.032 | mem | 22.7 | 0.694 |
| k36 gemm 96x12288x1728 b1 | 0.715 | 0.081 | mac | 8.8 | 0.634 |
| k125 gemm 192x192x768 b64 | 0.669 | 0.072 | mac | 9.3 | 0.597 |
| k235 gemm 192x192x768 b64 | 0.660 | 0.072 | mac | 9.2 | 0.588 |
| k345 gemm 192x192x768 b64 | 0.620 | 0.072 | mac | 8.6 | 0.548 |
| k400 gemm 192x192x768 b64 | 0.618 | 0.072 | mac | 8.6 | 0.546 |
| k290 gemm 192x192x768 b64 | 0.616 | 0.072 | mac | 8.6 | 0.544 |
| k180 gemm 192x192x768 b64 | 0.605 | 0.072 | mac | 8.4 | 0.533 |
| k317 gemm 64x192x768 b192 | 0.473 | 0.072 | mac | 6.6 | 0.401 |

#### dinovol, train (1x1x64x64x64): 124.9 ms a step, kernels 119.0 ms, floor 27.77 ms (step x4.5, kernels x4.3), 253 GMAC, 19.60 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k1361 gemm 32x262144x1728 b1 | 6.351 | 0.575 | mac | 11.0 | 5.776 |
| k1285 gemm 64x32768x3456 b1 | 2.685 | 0.287 | mac | 9.4 | 2.398 |
| k1209 gemm 128x4096x6912 b1 | 1.498 | 0.144 | mac | 10.4 | 1.354 |
| k642 gemm 384x384x32768 b1 | 1.357 | 0.192 | mac | 7.1 | 1.165 |
| k1363 gemm 64x864x32768 b1 | 0.864 | 0.072 | mac | 12.0 | 0.792 |
| k428 gemm 517x480x3456 b1 | 0.730 | 0.034 | mac | 21.5 | 0.696 |
| k504 gemm 517x480x3456 b1 | 0.730 | 0.034 | mac | 21.5 | 0.696 |
| k466 gemm 517x480x3456 b1 | 0.727 | 0.034 | mac | 21.4 | 0.693 |
| k314 gemm 517x480x3456 b1 | 0.725 | 0.034 | mac | 21.3 | 0.691 |
| k352 gemm 517x480x3456 b1 | 0.724 | 0.034 | mac | 21.3 | 0.690 |

#### dinovol, infer (1x1x128x128x128): 423.7 ms a step, kernels 267.8 ms, floor 119.45 ms (step x3.5, kernels x2.2), 753 GMAC, 92.54 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k423 dconv bf16 384x384 64x64x64 n1 | 7.242 | 1.533 | mac | 4.7 | 5.709 |
| k20 gemm 64x262144x864 b1 | 5.856 | 0.575 | mac | 10.2 | 5.281 |
| k414 gemm 8x262144x216 b8 | 4.022 | 0.150 | mem | 26.8 | 3.872 |
| k347 map out 41010 red 4101 | 3.435 | 0.751 | mem | 4.6 | 2.684 |
| k137 map out 41010 red 4101 | 3.397 | 0.751 | mem | 4.5 | 2.646 |
| k231 gemm 4101x48x4101 b10 | 3.257 | 0.786 | mem | 4.1 | 2.471 |
| k227 map out 41010 red 4101 | 3.181 | 0.751 | mem | 4.2 | 2.430 |
| k257 map out 41010 red 4101 | 3.178 | 0.751 | mem | 4.2 | 2.427 |
| k167 map out 41010 red 4101 | 3.162 | 0.751 | mem | 4.2 | 2.411 |
| k225 gemm 4101x4101x48 b10 | 3.116 | 0.768 | mem | 4.1 | 2.348 |

#### surfrecto, train (1x1x128x128x128): 402.8 ms a step, kernels 411.0 ms, floor 168.14 ms (step x2.4, kernels x2.4), 2340 GMAC, 83.17 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k2907 gemm 32x2097152x1728 b1 | 51.908 | 4.598 | mac | 11.3 | 47.310 |
| k2749 gemm 64x262144x3456 b1 | 20.185 | 2.299 | mac | 8.8 | 17.886 |
| k2909 gemm 64x864x262144 b1 | 8.811 | 0.575 | mac | 15.3 | 8.236 |
| k43 gemm 64x262144x864 b1 | 6.355 | 0.575 | mac | 11.1 | 5.780 |
| k2543 gemm 128x32768x6912 b1 | 6.866 | 1.149 | mac | 6.0 | 5.717 |
| k1193 map out 134217728 red 1 | 5.641 | 1.198 | mem | 4.7 | 4.443 |
| k2241 gemm 256x4096x8640 b1 | 3.591 | 0.359 | mac | 10.0 | 3.232 |
| k2957 dconv-wgrad bf16 32x32 128x128x128 n1 | 5.451 | 2.299 | mac | 2.4 | 3.152 |
| k2751 gemm 128x1728x32768 b1 | 3.268 | 0.287 | mac | 11.4 | 2.981 |
| k1238 dconv-wgrad bf16 64x32 128x128x128 n1 | 6.522 | 4.598 | mac | 1.4 | 1.924 |

#### surfrecto, infer (1x1x128x128x128): 87.4 ms a step, kernels 78.0 ms, floor 39.99 ms (step x2.2, kernels x2.0), 718 GMAC, 14.53 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k27 gemm 64x262144x864 b1 | 5.613 | 0.575 | mac | 9.8 | 5.038 |
| k96 gemm 128x32768x1728 b1 | 2.270 | 0.287 | mac | 7.9 | 1.983 |
| k751 dconv bf16 64x32 128x128x128 n1 | 6.127 | 4.598 | mac | 1.3 | 1.529 |
| k186 gemm 256x4096x3456 b1 | 1.531 | 0.144 | mac | 10.6 | 1.387 |
| k318 gemm 320x512x6912 b1 | 0.787 | 0.045 | mac | 17.5 | 0.742 |
| k1 dconv bf16 1x32 128x128x128 n1 | 0.883 | 0.309 | mem | 2.9 | 0.574 |
| k723 dconv bf16 640x320 8x8x8 n1 | 0.620 | 0.112 | mac | 5.5 | 0.508 |
| k749 dconv bf16 64x256 64x64x64 n1 | 0.762 | 0.375 | mem | 2.0 | 0.387 |
| k716 dconv bf16 640x320 4x4x4 n1 | 0.371 | 0.014 | mac | 26.5 | 0.357 |
| k651 convw bf16 320x320 2x2x2 n1 | 0.308 | 0.019 | mem | 16.2 | 0.289 |

#### gambiarra, train (8x1x64x64x64): 306.5 ms a step, kernels 287.2 ms, floor 112.42 ms (step x2.7, kernels x2.6), 1591 GMAC, 55.01 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k670 gemm 32x2097152x1728 b1 | 68.562 | 4.598 | mac | 14.9 | 63.964 |
| k594 gemm 64x262144x3456 b1 | 22.651 | 2.299 | mac | 9.9 | 20.352 |
| k672 gemm 64x864x262144 b1 | 11.646 | 0.575 | mac | 20.3 | 11.071 |
| k518 gemm 128x32768x6912 b1 | 8.678 | 1.149 | mac | 7.6 | 7.529 |
| k27 gemm 64x262144x864 b1 | 5.673 | 0.575 | mac | 9.9 | 5.098 |
| k442 gemm 256x4096x8640 b1 | 4.853 | 0.359 | mac | 13.5 | 4.494 |
| k307 dconv-wgrad bf16 64x32 64x64x64 n8 | 8.801 | 4.598 | mac | 1.9 | 4.203 |
| k596 gemm 128x1728x32768 b1 | 4.163 | 0.287 | mac | 14.5 | 3.876 |
| k77 gemm 128x32768x1728 b1 | 2.429 | 0.287 | mac | 8.5 | 2.142 |
| k268 map out 134217728 red 1 | 3.029 | 1.198 | mem | 2.5 | 1.831 |

#### gambiarra, infer (8x1x64x64x64): 49.2 ms a step, kernels 51.2 ms, floor 24.85 ms (step x2.0, kernels x2.1), 469 GMAC, 8.60 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k15 gemm 64x262144x864 b1 | 7.727 | 0.575 | mac | 13.4 | 7.152 |
| k43 gemm 128x32768x1728 b1 | 2.858 | 0.287 | mac | 10.0 | 2.571 |
| k150 dconv bf16 64x32 64x64x64 n8 | 6.976 | 4.598 | mac | 1.5 | 2.378 |
| k71 gemm 256x4096x3456 b1 | 1.699 | 0.144 | mac | 11.8 | 1.555 |
| k99 gemm 320x512x6912 b1 | 0.876 | 0.045 | mac | 19.5 | 0.831 |
| k1 dconv bf16 1x32 64x64x64 n8 | 1.094 | 0.309 | mem | 3.5 | 0.785 |
| k143 dconv bf16 128x64 32x32x32 n8 | 3.057 | 2.299 | mac | 1.3 | 0.758 |
| k129 dconv bf16 512x256 8x8x8 n8 | 1.048 | 0.575 | mac | 1.8 | 0.473 |
| k70 map out 4194304 red 1 | 0.486 | 0.037 | mem | 13.1 | 0.449 |
| k82 convw bf16 128x256 8x8x8 n8 | 0.448 | 0.000 | mem | 0.0 | 0.448 |

#### dino3d, train (1x1x128x128x128): 456.2 ms a step, kernels 435.5 ms, floor 159.45 ms (step x2.9, kernels x2.7), 2339 GMAC, 75.36 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k1958 gemm 32x2097152x1728 b1 | 64.215 | 4.598 | mac | 14.0 | 59.617 |
| k1851 gemm 64x262144x3456 b1 | 22.508 | 2.299 | mac | 9.8 | 20.209 |
| k1513 gemm 256x4096x8640 b1 | 9.726 | 0.359 | mac | 27.1 | 9.367 |
| k1960 gemm 64x864x262144 b1 | 8.719 | 0.575 | mac | 15.2 | 8.144 |
| k816 dconv-wgrad bf16 64x32 128x128x128 n1 | 11.028 | 4.598 | mac | 2.4 | 6.430 |
| k1713 gemm 128x32768x6912 b1 | 7.204 | 1.149 | mac | 6.3 | 6.055 |
| k777 map out 134217728 red 1 | 6.795 | 1.198 | mem | 5.7 | 5.597 |
| k30 gemm 64x262144x864 b1 | 5.927 | 0.575 | mac | 10.3 | 5.352 |
| k1991 dconv-wgrad bf16 32x32 128x128x128 n1 | 6.965 | 2.299 | mac | 3.0 | 4.666 |
| k11 dconv bf16 32x32 128x128x128 n1 | 6.305 | 2.299 | mac | 2.7 | 4.006 |

#### dino3d, infer (1x1x128x128x128): 76.7 ms a step, kernels 67.4 ms, floor 37.38 ms (step x2.1, kernels x1.8), 718 GMAC, 12.19 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k17 gemm 64x262144x864 b1 | 5.728 | 0.575 | mac | 10.0 | 5.153 |
| k56 gemm 128x32768x1728 b1 | 2.436 | 0.287 | mac | 8.5 | 2.149 |
| k431 dconv bf16 64x32 128x128x128 n1 | 6.358 | 4.598 | mac | 1.4 | 1.760 |
| k106 gemm 256x4096x3456 b1 | 1.558 | 0.144 | mac | 10.8 | 1.414 |
| k178 gemm 320x512x6912 b1 | 0.748 | 0.045 | mac | 16.6 | 0.703 |
| k1 dconv bf16 1x32 128x128x128 n1 | 0.891 | 0.309 | mem | 2.9 | 0.582 |
| k403 dconv bf16 640x320 8x8x8 n1 | 0.658 | 0.112 | mac | 5.9 | 0.546 |
| k273 dconv bf16 320x320 4x4x4 n1 | 0.390 | 0.007 | mac | 55.7 | 0.383 |
| k429 dconv bf16 64x256 64x64x64 n1 | 0.750 | 0.375 | mem | 2.0 | 0.375 |
| k396 dconv bf16 640x320 4x4x4 n1 | 0.388 | 0.014 | mac | 27.7 | 0.374 |

#### v8in, train (1x1x96x256x256): 381.8 ms a step, kernels 369.5 ms, floor 126.45 ms (step x3.0, kernels x2.9), 1692 GMAC, 69.19 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k464 gemm 128x393216x3456 b1 | 38.623 | 6.897 | mac | 5.6 | 31.726 |
| k538 gemm 64x343x1572864 b1 | 28.260 | 1.369 | mac | 20.6 | 26.891 |
| k402 gemm 256x49152x6912 b1 | 18.725 | 3.448 | mac | 5.4 | 15.277 |
| k456 gemm 256x393216x512 b1 | 12.749 | 2.044 | mac | 6.2 | 10.705 |
| k310 gemm 512x6144x13824 b1 | 9.827 | 1.724 | mac | 5.7 | 8.103 |
| k0 gemm 64x1572864x343 b1 | 9.201 | 1.369 | mac | 6.7 | 7.832 |
| k465 gemm 128x3456x49152 b1 | 8.404 | 0.862 | mac | 9.7 | 7.542 |
| k54 gemm 128x49152x3456 b1 | 7.712 | 0.862 | mac | 8.9 | 6.850 |
| k470 gemm 128x256x393216 b1 | 6.756 | 0.674 | mem | 10.0 | 6.082 |
| k102 gemm 256x6144x6912 b1 | 5.112 | 0.431 | mac | 11.9 | 4.681 |

#### v8in, infer (1x1x96x256x256): 67.4 ms a step, kernels 67.4 ms, floor 29.76 ms (step x2.3, kernels x2.3), 460 GMAC, 15.67 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k0 gemm 64x1572864x343 b1 | 9.009 | 1.369 | mac | 6.6 | 7.640 |
| k30 gemm 128x49152x3456 b1 | 6.530 | 0.862 | mac | 7.6 | 5.668 |
| k59 gemm 256x6144x6912 b1 | 5.413 | 0.431 | mac | 12.6 | 4.982 |
| k102 gemm 512x768x13824 b1 | 3.038 | 0.216 | mac | 14.1 | 2.822 |
| k137 gemm 256x4096x4608 b1 | 1.869 | 0.192 | mac | 9.7 | 1.677 |
| k132 gemm 256x1024x6912 b1 | 1.063 | 0.072 | mac | 14.8 | 0.991 |
| k127 gemm 256x256x27648 b1 | 1.063 | 0.072 | mac | 14.8 | 0.991 |
| k28 dconv bf16 256x128 96x64x64 n1 | 1.500 | 0.674 | mem | 2.2 | 0.826 |
| k11 dconv bf16 64x256 96x64x64 n1 | 1.356 | 0.562 | mem | 2.4 | 0.794 |
| k25 dconv bf16 64x256 96x64x64 n1 | 1.220 | 0.562 | mem | 2.2 | 0.658 |

#### hecate96, train (8x1x16x64x64): 143.5 ms a step, kernels 155.9 ms, floor 46.02 ms (step x3.1, kernels x3.4), 756 GMAC, 18.33 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k747 dconv-wgrad bf16 384x256 16x16x16 n8 | 6.006 | 3.448 | mac | 1.7 | 2.558 |
| k1525 gemm 128x32768x3456 b1 | 3.091 | 0.575 | mac | 5.4 | 2.516 |
| k1403 gemm 256x4096x6912 b1 | 2.647 | 0.287 | mac | 9.2 | 2.360 |
| k861 gemm 512x512x13824 b1 | 2.385 | 0.144 | mac | 16.6 | 2.241 |
| k732 dconv-wgrad bf16 256x256 16x16x16 n8 | 3.971 | 2.299 | mac | 1.7 | 1.672 |
| k818 gemm 4x2x4 b65536 | 1.283 | 0.009 | mem | 142.6 | 1.274 |
| k615 gemm 2x4x2 b65536 | 1.205 | 0.004 | mem | 301.2 | 1.201 |
| k619 dconv bf16 3072x64 4x4x4 n8 | 1.302 | 0.108 | mac | 12.1 | 1.194 |
| k819 gemm 2x2x4 b65536 | 1.171 | 0.004 | mem | 292.8 | 1.167 |
| k1599 gemm 64x343x131072 b1 | 1.256 | 0.114 | mac | 11.0 | 1.142 |

#### hecate96, infer (8x1x16x64x64): 33.4 ms a step, kernels 35.9 ms, floor 12.00 ms (step x2.8, kernels x3.0), 244 GMAC, 3.34 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k360 gemm 2x4x2 b65536 | 1.204 | 0.004 | mem | 301.0 | 1.200 |
| k361 gemm 4x4x2 b65536 | 1.085 | 0.007 | mem | 155.0 | 1.078 |
| k364 dconv bf16 3072x64 4x4x4 n8 | 1.103 | 0.108 | mac | 10.2 | 0.995 |
| k30 gemm 128x4096x3456 b1 | 0.732 | 0.072 | mac | 10.2 | 0.660 |
| k0 gemm 64x131072x343 b1 | 0.761 | 0.114 | mac | 6.7 | 0.647 |
| k359 gemm 2x4x2 b32768 | 0.614 | 0.002 | mem | 307.0 | 0.612 |
| k340 gemm 512x64x13824 b1 | 0.520 | 0.033 | mem | 15.8 | 0.487 |
| k87 gemm 256x512x6912 b1 | 0.500 | 0.036 | mac | 13.9 | 0.464 |
| k392 map out 12582912 red 1 | 0.457 | 0.112 | mem | 4.1 | 0.345 |
| k390 gemm 8x16x8 b16384 | 0.342 | 0.014 | mem | 24.4 | 0.328 |

#### reader_v3, train (4x1x17x384x384): 490.1 ms a step, kernels 464.3 ms, floor 117.32 ms (step x4.2, kernels x4.0), 952 GMAC, 83.79 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k772 gemm 64x1152x147456 b1 | 7.367 | 0.431 | mac | 17.1 | 6.936 |
| k754 gemm 32x576x589824 b1 | 7.110 | 0.431 | mac | 16.5 | 6.679 |
| k1744 dconv-wgrad bf16 16x16 17x384x384 n4 | 9.339 | 2.748 | mac | 3.4 | 6.591 |
| k1743 dconv bf16 16x16 17x384x384 n4 | 8.685 | 2.748 | mac | 3.2 | 5.937 |
| k790 gemm 128x2304x36864 b1 | 5.944 | 0.431 | mac | 13.8 | 5.513 |
| k1757 dconv-wgrad bf16 1x16 17x384x384 n4 | 6.805 | 1.477 | mem | 4.6 | 5.328 |
| k1667 gemm 32x589824x576 b1 | 4.566 | 0.431 | mac | 10.6 | 4.135 |
| k1729 gemm 1x16x10027008 b1 | 4.812 | 0.761 | mem | 6.3 | 4.051 |
| k1561 gemm 64x147456x1152 b1 | 4.259 | 0.431 | mac | 9.9 | 3.828 |
| k704 gemm 64x147456x1152 b1 | 4.241 | 0.431 | mac | 9.8 | 3.810 |

#### reader_v3, infer (4x1x17x384x384): 126.7 ms a step, kernels 112.0 ms, floor 27.79 ms (step x4.6, kernels x4.0), 308 GMAC, 17.70 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k456 gemm 64x147456x1152 b1 | 4.202 | 0.431 | mac | 9.7 | 3.771 |
| k6 dconv bf16 16x16 17x384x384 n4 | 6.308 | 2.748 | mac | 2.3 | 3.560 |
| k465 gemm 32x589824x576 b1 | 3.968 | 0.431 | mac | 9.2 | 3.537 |
| k1 dconv bf16 1x16 17x384x384 n4 | 4.081 | 0.761 | mem | 5.4 | 3.320 |
| k84 gemm 64x147456x576 b1 | 2.573 | 0.216 | mac | 11.9 | 2.357 |
| k77 gemm 64x147456x576 b1 | 2.416 | 0.216 | mac | 11.2 | 2.200 |
| k438 gemm 256x9216x4608 b1 | 2.592 | 0.431 | mac | 6.0 | 2.161 |
| k49 gemm 64x147456x576 b1 | 2.283 | 0.216 | mac | 10.6 | 2.067 |
| k447 gemm 128x36864x2304 b1 | 2.460 | 0.431 | mac | 5.7 | 2.029 |
| k70 gemm 64x147456x576 b1 | 2.162 | 0.216 | mac | 10.0 | 1.946 |

#### ultra, train (1x1x128x128x128): 183.8 ms a step, kernels 182.8 ms, floor 128.47 ms (step x1.4, kernels x1.4), 2498 GMAC, 40.21 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k545 dconv-wgrad bf16 64x256 64x64x64 n1 | 7.786 | 4.598 | mac | 1.7 | 3.188 |
| k533 dconv-wgrad bf16 64x32 128x128x128 n1 | 6.372 | 4.598 | mac | 1.4 | 1.774 |
| k1017 dconv-wgrad bf16 256x64 64x64x64 n1 | 6.230 | 4.598 | mac | 1.4 | 1.632 |
| k509 dconv-wgrad bf16 32x32 128x128x128 n1 | 3.383 | 2.299 | mac | 1.5 | 1.084 |
| k1039 dconv-wgrad bf16 32x32 128x128x128 n1 | 3.330 | 2.299 | mac | 1.4 | 1.031 |
| k580 dconv bf16 512x96 32x32x32 n1 | 2.753 | 1.724 | mac | 1.6 | 1.029 |
| k581 dconv-wgrad bf16 96x512 32x32x32 n1 | 2.743 | 1.724 | mac | 1.6 | 1.019 |
| k569 dconv-wgrad bf16 128x64 64x64x64 n1 | 3.222 | 2.299 | mac | 1.4 | 0.923 |
| k652 dconv bf16 1024x160 8x8x8 n1 | 0.913 | 0.090 | mac | 10.1 | 0.823 |
| k544 dconv bf16 256x64 64x64x64 n1 | 5.342 | 4.598 | mac | 1.2 | 0.744 |

#### ultra, infer (1x1x128x128x128): 53.0 ms a step, kernels 46.2 ms, floor 36.54 ms (step x1.4, kernels x1.3), 852 GMAC, 6.97 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k68 dconv bf16 1024x160 8x8x8 n1 | 0.874 | 0.090 | mac | 9.7 | 0.784 |
| k308 dconv bf16 64x32 128x128x128 n1 | 5.301 | 4.598 | mac | 1.2 | 0.703 |
| k83 dconv bf16 1280x192 4x4x4 n1 | 0.684 | 0.017 | mac | 40.2 | 0.667 |
| k38 dconv bf16 512x96 32x32x32 n1 | 2.387 | 1.724 | mac | 1.4 | 0.663 |
| k0 convw bf16 1x32 128x128x128 n1 | 0.358 | 0.000 | mem | 0.0 | 0.358 |
| k224 dconv bf16 320x160 8x8x8 n1 | 0.342 | 0.028 | mac | 12.2 | 0.314 |
| k53 dconv bf16 768x128 16x16x16 n1 | 0.703 | 0.431 | mac | 1.6 | 0.272 |
| k157 convw bf16 192x192 4x4x4 n1 | 0.273 | 0.007 | mem | 39.0 | 0.266 |
| k208 map out 192 red 1 | 0.240 | 0.000 | mem | 0.0 | 0.240 |
| k73 map out 160 red 1 | 0.196 | 0.000 | mem | 0.0 | 0.196 |

#### ssl_heads, train (1x128x32x32x32): 337.2 ms a step, kernels 320.3 ms, floor 101.81 ms (step x3.3, kernels x3.1), 919 GMAC, 67.32 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k185 gemm 2048x2048x32768 b1 | 32.248 | 5.449 | mac | 5.9 | 26.799 |
| k184 gemm 32768x2048x2048 b1 | 26.307 | 5.449 | mac | 4.8 | 20.858 |
| k58 gemm 32768x2048x2048 b1 | 22.444 | 5.449 | mac | 4.1 | 16.995 |
| k7 gemm 32768x2048x2048 b1 | 20.785 | 5.449 | mac | 3.8 | 15.336 |
| k168 gemm 32768x256x8192 b1 | 14.895 | 2.725 | mac | 5.5 | 12.170 |
| k191 gemm 128x2048x32768 b1 | 10.441 | 0.341 | mac | 30.6 | 10.100 |
| k69 gemm 32768x8192x256 b1 | 12.452 | 2.725 | mac | 4.6 | 9.727 |
| k115 map out 32768 red 8192 | 12.002 | 2.397 | mem | 5.0 | 9.605 |
| k24 gemm 32768x8192x256 b1 | 12.209 | 2.725 | mac | 4.5 | 9.484 |
| k169 gemm 256x8192x32768 b1 | 12.118 | 2.725 | mac | 4.4 | 9.393 |

#### ssl_heads, infer (1x128x32x32x32): 405.4 ms a step, kernels 42.8 ms, floor 14.27 ms (step x28.4, kernels x3.0), 232 GMAC, 6.80 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k3 gemm 32768x2048x2048 b1 | 20.015 | 5.449 | mac | 3.7 | 14.566 |
| k14 gemm 32768x8192x256 b1 | 11.364 | 2.725 | mac | 4.2 | 8.639 |
| k6 gemm 32768x256x2048 b1 | 2.558 | 0.681 | mac | 3.8 | 1.877 |
| k0 gemm 32768x2048x128 b1 | 1.784 | 0.341 | mac | 5.2 | 1.443 |
| k34 map out 268439552 red 1 | 2.941 | 2.397 | mem | 1.2 | 0.544 |
| k5 map out 67108864 red 1 | 0.760 | 0.599 | mem | 1.3 | 0.161 |
| k1 map out 67108864 red 1 | 0.756 | 0.599 | mem | 1.3 | 0.157 |
| k2 map out 67108864 red 1 | 0.750 | 0.599 | mem | 1.3 | 0.151 |
| k4 map out 67108864 red 1 | 0.744 | 0.599 | mem | 1.2 | 0.145 |
| k8 map out 32768 red 256 | 0.167 | 0.038 | mem | 4.4 | 0.129 |

#### vesuvius_ps128, train (2x1x96x96x96): 380.4 ms a step, kernels 363.4 ms, floor 133.60 ms (step x2.8, kernels x2.7), 1972 GMAC, 62.78 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k1602 gemm 32x1769472x1728 b1 | 65.093 | 3.879 | mac | 16.8 | 61.214 |
| k1495 gemm 64x221184x3456 b1 | 18.597 | 1.940 | mac | 9.6 | 16.657 |
| k1604 gemm 64x864x221184 b1 | 10.490 | 0.485 | mac | 21.6 | 10.005 |
| k1357 gemm 128x27648x6912 b1 | 6.049 | 0.970 | mac | 6.2 | 5.079 |
| k30 gemm 64x221184x864 b1 | 5.064 | 0.485 | mac | 10.4 | 4.579 |
| k1497 gemm 128x1728x27648 b1 | 3.929 | 0.242 | mac | 16.2 | 3.687 |
| k1635 dconv-wgrad bf16 32x32 96x96x96 n2 | 5.199 | 1.940 | mac | 2.7 | 3.259 |
| k1157 gemm 256x3456x8640 b1 | 3.154 | 0.303 | mac | 10.4 | 2.851 |
| k679 dconv-wgrad bf16 64x32 96x96x96 n2 | 5.769 | 3.879 | mac | 1.5 | 1.890 |
| k634 map out 113246208 red 1 | 2.879 | 1.011 | mem | 2.8 | 1.868 |

#### vesuvius_ps128, infer (2x1x128x128x128): 141.7 ms a step, kernels 118.0 ms, floor 73.50 ms (step x1.9, kernels x1.6), 1435 GMAC, 23.02 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k17 gemm 64x524288x864 b1 | 13.953 | 1.149 | mac | 12.1 | 12.804 |
| k56 gemm 128x65536x1728 b1 | 4.157 | 0.575 | mac | 7.2 | 3.582 |
| k352 dconv bf16 64x32 128x128x128 n2 | 12.726 | 9.196 | mac | 1.4 | 3.530 |
| k106 gemm 256x8192x3456 b1 | 2.791 | 0.287 | mac | 9.7 | 2.504 |
| k1 dconv bf16 1x32 128x128x128 n2 | 1.919 | 0.618 | mem | 3.1 | 1.301 |
| k178 gemm 320x1024x6912 b1 | 1.304 | 0.090 | mac | 14.5 | 1.214 |
| k24 dconv bf16 64x64 64x64x64 n2 | 3.120 | 2.299 | mac | 1.4 | 0.821 |
| k350 dconv bf16 64x256 64x64x64 n2 | 1.474 | 0.749 | mem | 2.0 | 0.725 |
| k15 map out 134217728 red 1 | 2.279 | 1.797 | mem | 1.3 | 0.482 |
| k324 dconv bf16 640x320 8x8x8 n2 | 0.696 | 0.225 | mac | 3.1 | 0.471 |

#### fiber, train (2x1x64x64x64): 139.3 ms a step, kernels 161.3 ms, floor 46.57 ms (step x3.0, kernels x3.5), 585 GMAC, 25.31 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k1925 gemm 32x524288x1728 b1 | 15.261 | 1.149 | mac | 13.3 | 14.112 |
| k1818 gemm 64x65536x3456 b1 | 4.935 | 0.575 | mac | 8.6 | 4.360 |
| k1680 gemm 128x8192x6912 b1 | 3.126 | 0.287 | mac | 10.9 | 2.839 |
| k1927 gemm 64x864x65536 b1 | 2.275 | 0.144 | mac | 15.8 | 2.131 |
| k30 gemm 64x65536x864 b1 | 1.298 | 0.144 | mac | 9.0 | 1.154 |
| k1480 gemm 256x1024x8640 b1 | 1.128 | 0.090 | mac | 12.5 | 1.038 |
| k1820 gemm 128x1728x8192 b1 | 0.821 | 0.072 | mac | 11.4 | 0.749 |
| k100 gemm 128x8192x1728 b1 | 0.730 | 0.072 | mac | 10.1 | 0.658 |
| k822 dconv-wgrad bf16 64x32 64x64x64 n2 | 1.779 | 1.149 | mac | 1.5 | 0.630 |
| k190 gemm 256x1024x3456 b1 | 0.587 | 0.036 | mac | 16.3 | 0.551 |

#### fiber, infer (2x1x128x128x128): 148.2 ms a step, kernels 123.2 ms, floor 73.97 ms (step x2.0, kernels x1.7), 1436 GMAC, 23.43 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k17 gemm 64x524288x864 b1 | 14.099 | 1.149 | mac | 12.3 | 12.950 |
| k56 gemm 128x65536x1728 b1 | 4.585 | 0.575 | mac | 8.0 | 4.010 |
| k431 dconv bf16 64x32 128x128x128 n2 | 12.151 | 9.196 | mac | 1.3 | 2.955 |
| k106 gemm 256x8192x3456 b1 | 1.965 | 0.287 | mac | 6.8 | 1.678 |
| k1 dconv bf16 1x32 128x128x128 n2 | 1.841 | 0.618 | mem | 3.0 | 1.223 |
| k178 gemm 320x1024x6912 b1 | 1.295 | 0.090 | mac | 14.4 | 1.205 |
| k429 dconv bf16 64x256 64x64x64 n2 | 1.471 | 0.749 | mem | 2.0 | 0.722 |
| k403 dconv bf16 640x320 8x8x8 n2 | 0.667 | 0.225 | mac | 3.0 | 0.442 |
| k24 dconv bf16 64x64 64x64x64 n2 | 2.727 | 2.299 | mac | 1.2 | 0.428 |
| k396 dconv bf16 640x320 4x4x4 n2 | 0.393 | 0.028 | mac | 14.0 | 0.365 |

#### ink3d, train (1x1x128x128x128): 384.4 ms a step, kernels 417.9 ms, floor 159.45 ms (step x2.4, kernels x2.6), 2339 GMAC, 75.36 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k1958 gemm 32x2097152x1728 b1 | 60.277 | 4.598 | mac | 13.1 | 55.679 |
| k1851 gemm 64x262144x3456 b1 | 21.136 | 2.299 | mac | 9.2 | 18.837 |
| k1960 gemm 64x864x262144 b1 | 8.238 | 0.575 | mac | 14.3 | 7.663 |
| k1513 gemm 256x4096x8640 b1 | 6.465 | 0.359 | mac | 18.0 | 6.106 |
| k1713 gemm 128x32768x6912 b1 | 7.146 | 1.149 | mac | 6.2 | 5.997 |
| k777 map out 134217728 red 1 | 7.057 | 1.198 | mem | 5.9 | 5.859 |
| k30 gemm 64x262144x864 b1 | 6.196 | 0.575 | mac | 10.8 | 5.621 |
| k1991 dconv-wgrad bf16 32x32 128x128x128 n1 | 7.082 | 2.299 | mac | 3.1 | 4.783 |
| k816 dconv-wgrad bf16 64x32 128x128x128 n1 | 8.695 | 4.598 | mac | 1.9 | 4.097 |
| k1853 gemm 128x1728x32768 b1 | 3.758 | 0.287 | mac | 13.1 | 3.471 |

#### ink3d, infer (1x1x128x128x128): 75.0 ms a step, kernels 67.5 ms, floor 37.38 ms (step x2.0, kernels x1.8), 718 GMAC, 12.19 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k17 gemm 64x262144x864 b1 | 6.176 | 0.575 | mac | 10.7 | 5.601 |
| k56 gemm 128x32768x1728 b1 | 1.973 | 0.287 | mac | 6.9 | 1.686 |
| k431 dconv bf16 64x32 128x128x128 n1 | 6.158 | 4.598 | mac | 1.3 | 1.560 |
| k106 gemm 256x4096x3456 b1 | 1.555 | 0.144 | mac | 10.8 | 1.411 |
| k178 gemm 320x512x6912 b1 | 0.739 | 0.045 | mac | 16.4 | 0.694 |
| k1 dconv bf16 1x32 128x128x128 n1 | 0.922 | 0.309 | mem | 3.0 | 0.613 |
| k403 dconv bf16 640x320 8x8x8 n1 | 0.643 | 0.112 | mac | 5.7 | 0.531 |
| k429 dconv bf16 64x256 64x64x64 n1 | 0.753 | 0.375 | mem | 2.0 | 0.378 |
| k396 dconv bf16 640x320 4x4x4 n1 | 0.380 | 0.014 | mac | 27.1 | 0.366 |
| k267 convw bf16 320x320 4x4x4 n1 | 0.304 | 0.019 | mem | 16.0 | 0.285 |

#### hybrid21, train (64x1x17x64x64): 206.7 ms a step, kernels 219.4 ms, floor 52.94 ms (step x3.9, kernels x4.1), 423 GMAC, 38.35 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k772 gemm 64x1152x65536 b1 | 2.938 | 0.192 | mac | 15.3 | 2.746 |
| k1743 dconv bf16 16x16 17x64x64 n64 | 3.015 | 1.221 | mac | 2.5 | 1.794 |
| k754 gemm 32x576x262144 b1 | 1.895 | 0.192 | mac | 9.9 | 1.703 |
| k1667 gemm 32x262144x576 b1 | 1.826 | 0.192 | mac | 9.5 | 1.634 |
| k1561 gemm 64x65536x1152 b1 | 1.782 | 0.192 | mac | 9.3 | 1.590 |
| k678 gemm 256x4096x4608 b1 | 1.709 | 0.192 | mac | 8.9 | 1.517 |
| k704 gemm 64x65536x1152 b1 | 1.697 | 0.192 | mac | 8.8 | 1.505 |
| k1744 dconv-wgrad bf16 16x16 17x64x64 n64 | 2.596 | 1.221 | mac | 2.1 | 1.375 |
| k790 gemm 128x2304x16384 b1 | 1.565 | 0.192 | mac | 8.2 | 1.373 |
| k1729 gemm 1x16x4456448 b1 | 1.683 | 0.338 | mem | 5.0 | 1.345 |

#### hybrid21, infer (64x1x17x128x128): 217.3 ms a step, kernels 199.2 ms, floor 49.40 ms (step x4.4, kernels x4.0), 548 GMAC, 31.39 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k456 gemm 64x262144x1152 b1 | 7.651 | 0.766 | mac | 10.0 | 6.885 |
| k465 gemm 32x1048576x576 b1 | 6.938 | 0.766 | mac | 9.1 | 6.172 |
| k49 gemm 64x262144x576 b1 | 5.632 | 0.383 | mac | 14.7 | 5.249 |
| k63 gemm 64x262144x576 b1 | 5.416 | 0.383 | mac | 14.1 | 5.033 |
| k28 gemm 32x1048576x288 b1 | 5.046 | 0.383 | mac | 13.2 | 4.663 |
| k1 dconv bf16 1x16 17x128x128 n64 | 5.733 | 1.353 | mem | 4.2 | 4.380 |
| k438 gemm 256x16384x4608 b1 | 5.121 | 0.766 | mac | 6.7 | 4.355 |
| k70 gemm 64x262144x576 b1 | 4.734 | 0.383 | mac | 12.4 | 4.351 |
| k84 gemm 64x262144x576 b1 | 4.685 | 0.383 | mac | 12.2 | 4.302 |
| k35 gemm 32x1048576x288 b1 | 4.520 | 0.383 | mac | 11.8 | 4.137 |

#### unet25d, train (8x21x256x256): 308.8 ms a step, kernels 297.1 ms, floor 56.80 ms (step x5.4, kernels x5.2), 645 GMAC, 34.12 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k742 gemm 64x1152x131072 b1 | 4.674 | 0.383 | mac | 12.2 | 4.291 |
| k760 gemm 128x2304x32768 b1 | 4.670 | 0.383 | mac | 12.2 | 4.287 |
| k724 gemm 32x576x524288 b1 | 4.069 | 0.383 | mac | 10.6 | 3.686 |
| k1654 gemm 32x288x524288 b1 | 3.568 | 0.192 | mac | 18.6 | 3.376 |
| k1670 gemm 32x288x524288 b1 | 3.547 | 0.192 | mac | 18.5 | 3.355 |
| k674 gemm 64x131072x1152 b1 | 3.534 | 0.383 | mac | 9.2 | 3.151 |
| k723 gemm 64x524288x288 b1 | 3.533 | 0.383 | mac | 9.2 | 3.150 |
| k687 gemm 32x524288x576 b1 | 3.452 | 0.383 | mac | 9.0 | 3.069 |
| k1531 gemm 64x131072x1152 b1 | 3.448 | 0.383 | mac | 9.0 | 3.065 |
| k1637 gemm 32x524288x576 b1 | 3.434 | 0.383 | mac | 9.0 | 3.051 |

#### unet25d, infer (8x21x256x256): 89.7 ms a step, kernels 78.2 ms, floor 15.15 ms (step x5.9, kernels x5.2), 207 GMAC, 8.28 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k435 gemm 64x131072x1152 b1 | 3.595 | 0.383 | mac | 9.4 | 3.212 |
| k444 gemm 32x524288x576 b1 | 3.230 | 0.383 | mac | 8.4 | 2.847 |
| k426 gemm 128x32768x2304 b1 | 2.393 | 0.383 | mac | 6.2 | 2.010 |
| k417 gemm 256x8192x4608 b1 | 2.139 | 0.383 | mac | 5.6 | 1.756 |
| k63 gemm 64x131072x576 b1 | 1.760 | 0.192 | mac | 9.2 | 1.568 |
| k56 gemm 64x131072x576 b1 | 1.747 | 0.192 | mac | 9.1 | 1.555 |
| k49 gemm 64x131072x576 b1 | 1.738 | 0.192 | mac | 9.1 | 1.546 |
| k28 gemm 64x131072x576 b1 | 1.727 | 0.192 | mac | 9.0 | 1.535 |
| k42 gemm 64x131072x576 b1 | 1.713 | 0.192 | mac | 8.9 | 1.521 |
| k408 gemm 320x2048x5760 b1 | 1.525 | 0.150 | mac | 10.2 | 1.375 |

#### guided_unet, train (1x1x128x128x128): 278.1 ms a step, kernels 260.1 ms, floor 105.02 ms (step x2.6, kernels x2.5), 1452 GMAC, 53.96 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k475 gemm 32x2097152x1728 b1 | 54.850 | 4.598 | mac | 11.9 | 50.252 |
| k430 gemm 64x262144x3456 b1 | 23.102 | 2.299 | mac | 10.0 | 20.803 |
| k477 gemm 64x864x262144 b1 | 9.060 | 0.575 | mac | 15.8 | 8.485 |
| k385 gemm 128x32768x6912 b1 | 8.093 | 1.149 | mac | 7.0 | 6.944 |
| k30 gemm 64x262144x864 b1 | 6.177 | 0.575 | mac | 10.7 | 5.602 |
| k191 map out 134217728 red 1 | 6.445 | 1.198 | mem | 5.4 | 5.247 |
| k340 gemm 256x4096x8640 b1 | 4.973 | 0.359 | mac | 13.9 | 4.614 |
| k508 dconv-wgrad bf16 32x32 128x128x128 n1 | 6.007 | 2.299 | mac | 2.6 | 3.708 |
| k432 gemm 128x1728x32768 b1 | 3.540 | 0.287 | mac | 12.3 | 3.253 |
| k236 dconv-wgrad bf16 64x32 128x128x128 n1 | 7.009 | 4.598 | mac | 1.5 | 2.411 |

#### guided_unet, infer (1x1x128x128x128): 49.7 ms a step, kernels 39.2 ms, floor 23.17 ms (step x2.1, kernels x1.7), 423 GMAC, 8.91 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k17 gemm 64x262144x864 b1 | 6.050 | 0.575 | mac | 10.5 | 5.475 |
| k108 dconv bf16 64x32 128x128x128 n1 | 6.320 | 4.598 | mac | 1.4 | 1.722 |
| k34 gemm 128x32768x1728 b1 | 1.914 | 0.287 | mac | 6.7 | 1.627 |
| k51 gemm 256x4096x3456 b1 | 1.563 | 0.144 | mac | 10.9 | 1.419 |
| k68 gemm 320x512x6912 b1 | 0.758 | 0.045 | mac | 16.8 | 0.713 |
| k1 dconv bf16 1x32 128x128x128 n1 | 0.943 | 0.309 | mem | 3.1 | 0.634 |
| k106 dconv bf16 64x256 64x64x64 n1 | 0.766 | 0.375 | mem | 2.0 | 0.391 |
| k87 dconv bf16 512x256 16x16x16 n1 | 0.914 | 0.575 | mac | 1.6 | 0.339 |
| k25 map out 64 red 1 | 0.269 | 0.000 | mem | 0.0 | 0.269 |
| k75 dconv bf16 320x320 8x8x8 n1 | 0.293 | 0.056 | mac | 5.2 | 0.237 |

#### mednext, train (2x1x64x64x64): 338.9 ms a step, kernels 327.2 ms, floor 78.28 ms (step x4.3, kernels x4.2), 139 GMAC, 69.84 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k632 gemm 1x27x524288 b64 | 19.136 | 0.169 | mem | 113.2 | 18.967 |
| k579 gemm 1x27x524288 b32 | 11.126 | 0.150 | mem | 74.2 | 10.976 |
| k604 gemm 1x27x524288 b32 | 10.573 | 0.150 | mem | 70.5 | 10.423 |
| k631 gemm 1x524288x27 b64 | 10.706 | 0.300 | mem | 35.7 | 10.406 |
| k1207 gemm 1x27x524288 b32 | 10.419 | 0.150 | mem | 69.5 | 10.269 |
| k473 gemm 1x524288x27 b64 | 10.292 | 0.169 | mem | 60.9 | 10.123 |
| k1232 gemm 1x27x524288 b32 | 10.127 | 0.150 | mem | 67.5 | 9.977 |
| k711 gemm 1x27x65536 b128 | 9.498 | 0.042 | mem | 226.1 | 9.456 |
| k1180 gemm 1x524288x27 b32 | 6.785 | 0.084 | mem | 80.8 | 6.701 |
| k1230 gemm 1x524288x27 b32 | 5.636 | 0.150 | mem | 37.6 | 5.486 |

#### mednext, infer (2x1x128x128x128): 577.4 ms a step, kernels 637.2 ms, floor 91.18 ms (step x6.3, kernels x7.0), 363 GMAC, 80.68 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k266 gemm 1x4194304x27 b64 | 122.767 | 1.348 | mem | 91.1 | 121.419 |
| k279 gemm 1x4194304x27 b32 | 61.462 | 1.198 | mem | 51.3 | 60.264 |
| k290 gemm 1x4194304x27 b32 | 56.162 | 1.198 | mem | 46.9 | 54.964 |
| k14 gemm 1x4194304x27 b32 | 54.787 | 1.198 | mem | 45.7 | 53.589 |
| k3 gemm 1x4194304x27 b32 | 48.846 | 1.198 | mem | 40.8 | 47.648 |
| k231 gemm 1x524288x27 b128 | 31.326 | 0.337 | mem | 93.0 | 30.989 |
| k48 gemm 1x524288x27 b64 | 15.387 | 0.300 | mem | 51.3 | 15.087 |
| k37 gemm 1x524288x27 b64 | 15.183 | 0.300 | mem | 50.6 | 14.883 |
| k255 gemm 1x524288x27 b64 | 14.727 | 0.300 | mem | 49.1 | 14.427 |
| k244 gemm 1x524288x27 b64 | 12.513 | 0.300 | mem | 41.7 | 12.213 |

#### primus, train (2x1x96x96x96): 188.2 ms a step, kernels 182.4 ms, floor 61.87 ms (step x3.0, kernels x2.9), 261 GMAC, 51.81 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k685 gemm 512x108x221184 b1 | 6.965 | 0.612 | mem | 11.4 | 6.353 |
| k672 map out 113246208 red 1 | 7.189 | 4.044 | mem | 1.8 | 3.145 |
| k702 gemm 864x216x27648 b1 | 2.284 | 0.205 | mac | 11.1 | 2.079 |
| k668 gemm 2x64x1769472 b1 | 2.434 | 0.521 | mem | 4.7 | 1.913 |
| k634 dconv bf16 108x512 48x48x48 n2 | 2.161 | 0.612 | mem | 3.5 | 1.549 |
| k678 map out 113246208 red 1 | 3.012 | 1.532 | mem | 2.0 | 1.480 |
| k671 map out 113246208 red 1 | 2.598 | 1.517 | mem | 1.7 | 1.081 |
| k684 dconv bf16 512x108 48x48x48 n2 | 1.659 | 0.612 | mem | 2.7 | 1.047 |
| k669 map out 113246208 red 1 | 3.050 | 2.022 | mem | 1.5 | 1.028 |
| k646 map out 113246208 red 1 | 2.347 | 1.517 | mem | 1.5 | 0.830 |

#### primus, infer (2x1x128x128x128): 115.4 ms a step, kernels 66.6 ms, floor 30.13 ms (step x3.8, kernels x2.2), 216 GMAC, 22.77 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k514 dconv bf16 108x512 64x64x64 n2 | 6.517 | 1.451 | mem | 4.5 | 5.066 |
| k505 dconv bf16 216x864 32x32x32 n2 | 2.857 | 0.485 | mac | 5.9 | 2.372 |
| k521 map out 268435456 red 1 | 3.795 | 2.415 | mem | 1.6 | 1.380 |
| k518 map out 268435456 red 1 | 3.336 | 2.415 | mem | 1.4 | 0.921 |
| k515 map out 268435456 red 1 | 3.291 | 2.397 | mem | 1.4 | 0.894 |
| k487 dconv bf16 864x3456 8x8x8 n2 | 0.869 | 0.121 | mac | 7.2 | 0.748 |
| k496 dconv bf16 432x1728 16x16x16 n2 | 0.826 | 0.242 | mac | 3.4 | 0.584 |
| k523 dconv bf16 64x2 128x128x128 n2 | 1.695 | 1.236 | mem | 1.4 | 0.459 |
| k0 gemm 864x1024x4096 b1 | 0.541 | 0.144 | mac | 3.8 | 0.397 |
| k29 gemm 512x864x2304 b2 | 0.437 | 0.081 | mac | 5.4 | 0.356 |

#### dinovol_vit, train (16x1x64x64x64): 923.5 ms a step, kernels 866.2 ms, floor 270.42 ms (step x3.4, kernels x3.2), 1556 GMAC, 214.20 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k3932 gemm 13x864x4608 b64 | 6.668 | 0.131 | mac | 50.9 | 6.537 |
| k3697 gemm 13x864x4608 b64 | 6.357 | 0.131 | mac | 48.5 | 6.226 |
| k3227 gemm 13x864x4608 b64 | 6.264 | 0.131 | mac | 47.8 | 6.133 |
| k4026 gemm 13x864x4608 b64 | 5.965 | 0.131 | mac | 45.5 | 5.834 |
| k4073 gemm 13x864x4608 b64 | 5.751 | 0.131 | mac | 43.9 | 5.620 |
| k3321 gemm 13x864x4608 b64 | 5.722 | 0.131 | mac | 43.7 | 5.591 |
| k3885 gemm 13x864x4608 b64 | 5.710 | 0.131 | mac | 43.6 | 5.579 |
| k3180 gemm 13x864x4608 b64 | 5.485 | 0.131 | mac | 41.9 | 5.354 |
| k3509 gemm 13x864x4608 b64 | 5.445 | 0.131 | mac | 41.6 | 5.314 |
| k3603 gemm 13x864x4608 b64 | 5.388 | 0.131 | mac | 41.1 | 5.257 |

#### dinovol_vit, infer (16x1x96x96x96): 185.8 ms a step, kernels 142.1 ms, floor 62.73 ms (step x3.0, kernels x2.3), 805 GMAC, 34.39 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k387 gemm 221x4608x864 b16 | 1.401 | 0.558 | mac | 2.5 | 0.843 |
| k657 gemm 221x4608x864 b16 | 1.395 | 0.558 | mac | 2.5 | 0.837 |
| k597 gemm 221x4608x864 b16 | 1.380 | 0.558 | mac | 2.5 | 0.822 |
| k117 gemm 221x4608x864 b16 | 1.376 | 0.558 | mac | 2.5 | 0.818 |
| k567 gemm 221x4608x864 b16 | 1.373 | 0.558 | mac | 2.5 | 0.815 |
| k537 gemm 221x4608x864 b16 | 1.373 | 0.558 | mac | 2.5 | 0.815 |
| k687 gemm 221x4608x864 b16 | 1.371 | 0.558 | mac | 2.5 | 0.813 |
| k627 gemm 221x4608x864 b16 | 1.369 | 0.558 | mac | 2.5 | 0.811 |
| k507 gemm 221x4608x864 b16 | 1.368 | 0.558 | mac | 2.5 | 0.810 |
| k207 gemm 221x4608x864 b16 | 1.368 | 0.558 | mac | 2.5 | 0.810 |

#### kaggle_surf, train (1x1x128x128x128): 203.2 ms a step, kernels 161.3 ms, floor 93.99 ms (step x2.2, kernels x1.7), 1408 GMAC, 45.97 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k20 gemm 64x262144x864 b1 | 5.671 | 0.575 | mac | 9.9 | 5.096 |
| k892 map out 134217728 red 1 | 5.681 | 1.198 | mem | 4.7 | 4.483 |
| k962 dconv-wgrad bf16 64x32 128x128x128 n1 | 7.011 | 4.598 | mac | 1.5 | 2.413 |
| k48 gemm 128x32768x1728 b1 | 1.850 | 0.287 | mac | 6.4 | 1.563 |
| k947 dconv-wgrad bf16 32x32 128x128x128 n1 | 3.773 | 2.299 | mac | 1.6 | 1.474 |
| k76 gemm 256x4096x3456 b1 | 1.561 | 0.144 | mac | 10.8 | 1.417 |
| k995 dconv bf16 64x128 64x64x64 n1 | 3.565 | 2.299 | mac | 1.6 | 1.266 |
| k966 gemm 256x64x262144 b1 | 1.857 | 0.674 | mem | 2.8 | 1.183 |
| k996 dconv-wgrad bf16 128x64 64x64x64 n1 | 3.223 | 2.299 | mac | 1.4 | 0.924 |
| k932 gemm 2x32x2097152 b1 | 1.177 | 0.318 | mem | 3.7 | 0.859 |

#### kaggle_surf, infer (1x1x192x192x192): 551.3 ms a step, kernels 451.1 ms, floor 188.71 ms (step x2.9, kernels x2.4), 2581 GMAC, 99.09 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k20 gemm 64x884736x864 b1 | 22.139 | 1.940 | mac | 11.4 | 20.199 |
| k18 map out 226492416 red 1 | 17.628 | 3.033 | mem | 5.8 | 14.595 |
| k859 dconv bf16 64x32 192x192x192 n1 | 28.991 | 15.518 | mac | 1.9 | 13.473 |
| k5 map out 226492416 red 1 | 15.017 | 2.054 | mem | 7.3 | 12.963 |
| k862 map out 226492416 red 1 | 13.451 | 2.022 | mem | 6.7 | 11.429 |
| k867 map out 226492416 red 1 | 12.804 | 2.022 | mem | 6.3 | 10.782 |
| k13 map out 226492416 red 1 | 12.151 | 2.022 | mem | 6.0 | 10.129 |
| k864 dconv bf16 32x32 192x192x192 n1 | 14.483 | 7.759 | mac | 1.9 | 6.724 |
| k48 gemm 128x110592x1728 b1 | 7.482 | 0.970 | mac | 7.7 | 6.512 |
| k15 dconv bf16 32x32 192x192x192 n1 | 13.598 | 7.759 | mac | 1.8 | 5.839 |

#### lasagna, train (2x1x96x96x96): 392.4 ms a step, kernels 360.8 ms, floor 133.99 ms (step x2.9, kernels x2.7), 1973 GMAC, 63.14 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k1594 gemm 32x1769472x1728 b1 | 65.202 | 3.879 | mac | 16.8 | 61.323 |
| k1487 gemm 64x221184x3456 b1 | 18.285 | 1.940 | mac | 9.4 | 16.345 |
| k1596 gemm 64x864x221184 b1 | 10.587 | 0.485 | mac | 21.8 | 10.102 |
| k1349 gemm 128x27648x6912 b1 | 6.218 | 0.970 | mac | 6.4 | 5.248 |
| k30 gemm 64x221184x864 b1 | 5.209 | 0.485 | mac | 10.7 | 4.724 |
| k1149 gemm 256x3456x8640 b1 | 3.639 | 0.303 | mac | 12.0 | 3.336 |
| k1489 gemm 128x1728x27648 b1 | 3.552 | 0.242 | mac | 14.7 | 3.310 |
| k1627 dconv-wgrad bf16 32x32 96x96x96 n2 | 5.234 | 1.940 | mac | 2.7 | 3.294 |
| k671 dconv-wgrad bf16 64x32 96x96x96 n2 | 6.444 | 3.879 | mac | 1.7 | 2.565 |
| k634 map out 113246208 red 1 | 2.737 | 1.011 | mem | 2.7 | 1.726 |

#### lasagna, infer (2x1x128x128x128): 172.0 ms a step, kernels 115.1 ms, floor 73.84 ms (step x2.3, kernels x1.6), 1436 GMAC, 23.32 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k17 gemm 64x524288x864 b1 | 13.473 | 1.149 | mac | 11.7 | 12.324 |
| k56 gemm 128x65536x1728 b1 | 4.207 | 0.575 | mac | 7.3 | 3.632 |
| k352 dconv bf16 64x32 128x128x128 n2 | 11.870 | 9.196 | mac | 1.3 | 2.674 |
| k106 gemm 256x8192x3456 b1 | 2.005 | 0.287 | mac | 7.0 | 1.718 |
| k178 gemm 320x1024x6912 b1 | 1.346 | 0.090 | mac | 15.0 | 1.256 |
| k1 dconv bf16 1x32 128x128x128 n2 | 1.733 | 0.618 | mem | 2.8 | 1.115 |
| k15 map out 134217728 red 1 | 2.542 | 1.797 | mem | 1.4 | 0.745 |
| k350 dconv bf16 64x256 64x64x64 n2 | 1.479 | 0.749 | mem | 2.0 | 0.730 |
| k324 dconv bf16 640x320 8x8x8 n2 | 0.697 | 0.225 | mac | 3.1 | 0.472 |
| k35 dconv bf16 64x64 64x64x64 n2 | 2.707 | 2.299 | mac | 1.2 | 0.408 |

#### resnet3d_ink, train (32x1x32x64x64): 109.8 ms a step, kernels 101.6 ms, floor 33.42 ms (step x3.3, kernels x3.0), 344 GMAC, 19.57 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k442 gemm 64x343x524288 b1 | 6.012 | 0.456 | mac | 13.2 | 5.556 |
| k356 gemm 64x65536x3456 b1 | 4.821 | 0.575 | mac | 8.4 | 4.246 |
| k231 dconv-wgrad bf16 512x512 1x2x2 n32 | 2.962 | 0.036 | mac | 82.3 | 2.926 |
| k241 dconv-wgrad bf16 512x512 1x2x2 n32 | 2.957 | 0.036 | mac | 82.1 | 2.921 |
| k249 dconv-wgrad bf16 512x512 1x2x2 n32 | 2.699 | 0.036 | mac | 75.0 | 2.663 |
| k314 gemm 128x8192x6912 b1 | 2.919 | 0.287 | mac | 10.2 | 2.632 |
| k0 gemm 64x524288x343 b1 | 3.022 | 0.456 | mac | 6.6 | 2.566 |
| k226 dconv-wgrad bf16 512x512 1x2x2 n32 | 2.461 | 0.036 | mac | 68.4 | 2.425 |
| k236 dconv-wgrad bf16 512x512 1x2x2 n32 | 2.456 | 0.036 | mac | 68.2 | 2.420 |
| k440 map out 33554432 red 1 | 3.236 | 0.908 | mem | 3.6 | 2.328 |

#### resnet3d_ink, infer (32x1x32x64x64): 24.6 ms a step, kernels 20.8 ms, floor 5.70 ms (step x4.3, kernels x3.6), 111 GMAC, 1.79 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k0 gemm 64x524288x343 b1 | 3.235 | 0.456 | mac | 7.1 | 2.779 |
| k83 dconv bf16 512x512 1x2x2 n32 | 0.697 | 0.036 | mac | 19.4 | 0.661 |
| k78 dconv bf16 512x512 1x2x2 n32 | 0.693 | 0.036 | mac | 19.2 | 0.657 |
| k72 dconv bf16 512x512 1x2x2 n32 | 0.692 | 0.036 | mac | 19.2 | 0.656 |
| k20 gemm 128x8192x1728 b1 | 0.699 | 0.072 | mac | 9.7 | 0.627 |
| k40 gemm 256x1024x3456 b1 | 0.597 | 0.036 | mac | 16.6 | 0.561 |
| k81 dconv bf16 512x512 1x2x2 n32 | 0.574 | 0.036 | mac | 15.9 | 0.538 |
| k76 dconv bf16 512x512 1x2x2 n32 | 0.570 | 0.036 | mac | 15.8 | 0.534 |
| k91 gemm 256x512x6912 b1 | 0.512 | 0.036 | mac | 14.2 | 0.476 |
| k96 gemm 128x2048x3456 b1 | 0.503 | 0.036 | mac | 14.0 | 0.467 |

#### timesformer, train (32x1x26x64x64): 979.7 ms a step, kernels 918.0 ms, floor 304.20 ms (step x3.2, kernels x3.0), 1186 GMAC, 253.73 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k927 gemm 16x512x2048 b832 | 15.219 | 0.553 | mac | 27.5 | 14.666 |
| k850 gemm 16x512x2048 b832 | 13.974 | 0.553 | mac | 25.3 | 13.421 |
| k996 gemm 16x2048x512 b832 | 13.458 | 0.553 | mac | 24.3 | 12.905 |
| k919 gemm 16x2048x512 b832 | 13.138 | 0.553 | mac | 23.8 | 12.585 |
| k773 gemm 16x512x2048 b832 | 12.841 | 0.553 | mac | 23.2 | 12.288 |
| k842 gemm 16x2048x512 b832 | 12.610 | 0.553 | mac | 22.8 | 12.057 |
| k1004 gemm 16x512x2048 b832 | 12.354 | 0.553 | mac | 22.3 | 11.801 |
| k765 gemm 16x2048x512 b832 | 12.045 | 0.553 | mac | 21.8 | 11.492 |
| k696 gemm 16x512x2048 b832 | 12.015 | 0.553 | mac | 21.7 | 11.462 |
| k955 gemm 16x512x1152 b832 | 11.264 | 0.311 | mac | 36.2 | 10.953 |

#### timesformer, infer (32x1x26x64x64): 167.0 ms a step, kernels 155.9 ms, floor 32.39 ms (step x5.2, kernels x4.8), 396 GMAC, 19.61 GB

| kernel | ms | floor ms | bound | x | lost ms |
|---|---|---|---|---|---|
| k341 gemm 16x2048x512 b832 | 4.927 | 0.553 | mac | 8.9 | 4.374 |
| k215 gemm 16x512x2048 b832 | 4.813 | 0.553 | mac | 8.7 | 4.260 |
| k255 gemm 16x2048x512 b832 | 4.771 | 0.553 | mac | 8.6 | 4.218 |
| k129 gemm 16x512x2048 b832 | 4.694 | 0.553 | mac | 8.5 | 4.141 |
| k298 gemm 16x2048x512 b832 | 4.690 | 0.553 | mac | 8.5 | 4.137 |
| k172 gemm 16x512x2048 b832 | 4.639 | 0.553 | mac | 8.4 | 4.086 |
| k169 gemm 16x2048x512 b832 | 4.587 | 0.553 | mac | 8.3 | 4.034 |
| k258 gemm 16x512x2048 b832 | 4.548 | 0.553 | mac | 8.2 | 3.995 |
| k301 gemm 16x512x2048 b832 | 4.519 | 0.553 | mac | 8.2 | 3.966 |
| k212 gemm 16x2048x512 b832 | 4.462 | 0.553 | mac | 8.1 | 3.909 |
