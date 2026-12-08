# nwc internals and experiment notes

Detail moved out of the README: how a step is compiled, the GPU kernels, schedules, precision formats, memory planning, tiled inference, and what nwc needs from microc. Numbers are from an RTX 5080 laptop under WSL2, from when each change was made.

## Compiling a step and the GPU kernels

Compiling a step: the graph is serialised to a canonical key; a step with a key seen before replays its program. A new
one is lowered (`src/lower.c`: movement ops become index arithmetic, elementwise chains fuse into their consumer,
reductions / matmul / conv are kernels), its kernels are written as C or CUDA C (`src/emit.c`) over hash-consed scalar
expressions with bounds and div/mod simplification (`src/expr.c`), compiled by mcc through the cache in `~/.cache/nwc`
(`NWC_CACHE`; `NWC_KEEP_SOURCE=1` keeps the generated source there) and loaded with dlopen or as PTX (`src/jit.c`).

Matmul and the convolutions (forward, data and weight gradients) are one implicit GEMM each, their operands fused
expressions read in place (no im2col buffer). CPU: packed panels and an AVX2 5x16 microkernel, split-K when the output
is small. GPU: shared-memory tiles in f32 or on the tensor cores, picked by `NWC_GEMM=f32|tf32|bf16`; each GEMM's tile
is chosen by timing the candidates on the device, once per kernel and device, kept in `<cache>/tune` (`NWC_TUNE=0`: a
heuristic instead, `NWC_TUNE_VERBOSE=1`: report). `NWC_PROFILE=1` times every kernel (on the GPU by CUDA events around its launch) and prints the totals at exit (the largest 25, `NWC_PROFILE_TOP=n`: n). Each line also carries the kernel's DRAM bytes (every slot it reads or writes once, by dtype) and multiply-adds, recorded at
lowering, and on the GPU its roofline floor: max(bytes / bandwidth, MACs / tensor rate) and measured / floor. Bandwidth is the
device's memory clock x 2 x bus width; the tensor rate is SMs x clock x 256 MAC (bf16 mma, f32 accumulate) or 128 (tf32, f32 FMA)
per SM per clock (sm_120). The clock and the bandwidth are measured, not the driver's (WSL reports the base clock): once per device a calibration kernel
keeps every SM busy with FMAs for 100 ms and compares clock64 with globaltimer, and a float4 copy over 256 MB gives the
bandwidth; both are cached in `<cache>/tune/dev-*` and printed in the profile header next to the driver's figures
(`NWC_PEAK_CLOCK_MHZ` / `NWC_PEAK_GBS` override). A ratio just under 1 then means the GPU boosted above the sustained clock; tiny kernels show huge ratios (launch bound). Profiling a kernel in depth: `NWC_KEEP_SOURCE=1` keeps the generated
.cu under `NWC_CACHE`, and `ncu --kernel-name k<i> ./prog` (k<i> as in the profile) shows its counters, with ncu from the CUDA
toolkit. WSL2 exposes no GPU performance counters to it in general, and no `ncu` is installed here, so this is untested: the
roofline numbers above are the substitute.

On the GPU, 3D convs with stride 1, dilation 1, one group and kernels up to 3 (pad below the kernel) take a direct path
instead (`src/conv_cu.c`, `NWC_NO_DCONV=1`: the GEMM): a block stages its output tile's input and halo into shared memory
once per chunk of channels, its operand's fused expression evaluated on the way, and every tap is an offset into it;
bf16 mma with the weights packed into fragment order by a kernel of their own, or f32 FMA. The data gradient is the
same kernel on the flipped, transposed weights; the weight gradient reduces chunks of voxel tiles per block and adds
them atomically. A buffer only these convs read, written by an elementwise kernel or a direct conv, is stored
channels-last with its channels padded to 4 (`NWC_NO_CL=1`: row-major): its loads go through that layout, its writer's
domain is permuted, and a conv stages a plain one 16 bytes a load. When a direct conv's output feeds a group norm (`lib/nn.c`:
mean x, then mean (x - mean)^2, precise when |mean| >> std), the conv's epilogue adds up x, x - c and (x - c)^2 per group (warp
reduce, shared, then one atomic a group per block) about a shift c, the first value any block offers for the group
(`dc_shift`, one atomicCAS); a tiny kernel at the variance's place finishes sum (x - mean)^2 = S2 - 2 (mean - c) S1 + M
(mean - c)^2 from them and the mean. The reductions get no big kernels (`NWC_NO_GNFUSE=1`: they do).

Direct-conv schedules: each kernel's plan has a variant (kern `dv`): voxel tile, warps along m, channel chunk, stages of the
shared ring (1, or 2: the next chunk / tile staged while this one computes), blocks an SM (`__launch_bounds__`, so the register
cap), warps, output channels a block, the staging batch, and for the weight gradient its channel tiles and voxel chunks (blocks
an SM the chunks aim for). Staging is unrolled and branch free: an operand is evaluated at coordinates clamped into its domain
and selected after, a batch of elements' loads in flight before their stores; the 2-stage ring spreads the next stage's pieces
between the MMA groups (plain loads, as the staging does math), and the fp8 kernel copies its codes with `cp.async` (zero
fill outside). Convs of 5e8 multiply-adds or more are tuned on the device like the GEMMs: a coordinate search from the default
(every one-parameter change of the best so far in one module, the GPU kept busy 0.3 s first, 3 round-robin passes, up to 3
rounds), kept in `<cache>/tune` per kernel source and device; `NWC_TUNE=0` keeps the defaults, `NWC_DCV=d0,..,d7` forces a
variant on every conv (tests). 64^3 x 64 kernels, before -> after (ms, idle GPU): bf16 weight gradient 1.46 -> 1.16, f32
weight gradient 5.59 -> 4.21, fp8 forward / data gradient 0.65 -> 0.35 (block-scaled mma at one block an SM: at 128
registers it spills), bf16 forward 0.99 -> 0.97; f32 forward unchanged. The 2-stage ring rarely beat a single stage with two
blocks an SM (the tuner keeps it as a choice), so producer / consumer warp specialisation was not pursued.

Low-precision activations: `NWC_ACT=f32|bf16|fp8|mx4` (default f32) stores every conv operand, the input and in the backward
pass the output gradient, in that format: bf16, or MX blocks of 32 channels with one ue8m0 scale each, e4m3 values (fp8) or
e2m1 (mx4). The graph gets a stored-format OP_QUANT on each operand (`nwc_act_quant`), so the reference emulates it bit for
bit (`src/mxq.inc`, the codecs both share: the ultra / ufsm scale rule, round to nearest, `NWC_ACT_SR=1` stochastic rounding
for the gradients, keyed by element and the same each step). Its writer (a QST kernel, the producer's elementwise chain fused
in) stores it channels-last, C padded to 4 (past 32 to a multiple of 32), a block per thread on the CPU and per 32 positions
x block through shared memory on the GPU; readers decode it in their loads. With `NWC_GEMM=bf16` the direct conv's forward
form (forward and data gradient) on an fp8 input runs the block-scaled `mma.m16n8k32.kind::mxf8f6f4` (sm_120a), the weights
rounded to e4m3 per 32 input channels by their packing kernel as bf16 would round them (`NWC_NO_MXMMA=1`: bf16 mma on the
decoded input); everything else decodes to bf16 / f32 in staging. At 64^3 x 64 channels the forward / data-gradient kernels
take 0.71 ms (bf16: 1.0); the weight gradient decodes (1.7 ms, f32 input 1.5) and each store is an extra pass (0.26 ms), so
whole steps are no faster yet. tinyconv's loss at step 60: 0.1059 f32, 0.1060 fp8, 0.1060 mx4.

Schedule search (GPU, `src/jit.c` `new_prog`): beyond each kernel's tile, a step's lowering has choices (`SC_*` in `src/jit.h`):
the implicit GEMM instead of the direct conv for forward / data-gradient convs and for weight gradients, f32 FMA instead of
bf16 mma for direct convs with 8 or fewer in or out channels, a conv's operand expression materialised by an elementwise
kernel instead of recomputed in its staging, row-major instead of channels-last buffers, group-norm sums as reductions of
their own instead of in the conv epilogue. A new step of 1 GFLOP or more is lowered under candidate schedules, a coordinate
search from the default (each one-bit change of the best so far, up to 3 rounds; schedules lowering to the same program are
skipped), each built and timed on the device with the step's own inputs and parameters (its kernels write only its own
arena), with kernel tiles from the tuner's cache and defaults elsewhere; the winner is then built tuned and kept per graph
key and device in `<cache>/sched`. `NWC_SEARCH_MS` (default 30000) bounds the search, compiles included (a candidate that
would overrun is not begun); `NWC_SEARCH=0` off, `=1` on for any step; `NWC_SCHED=<bits>` forces a schedule;
`NWC_SEARCH_VERBOSE=1` reports. On the benchmarks here the default schedule won every time (bench1 64^3 x 16 / 64 channels,
tinyconv, a 2-level GN U-Net at 64^3 x 16 with stride-2 down, trilinear up and concat, 71 GFLOP a step: GEMM convs 2-3x
slower, FMA, materialised operands, row-major and unfused GN sums 3-20% slower), so steady-state times are unchanged
(U-Net 7.2 ms, bench1 64 64 17-18.7 ms, 64 16 4.2-4.9 ms, tinyconv 0.80-0.88 ms, before and after, shared GPU); the search
costs about 30 s once per new step (more while the winner's kernels are tuned the first time). Not done: fusing an
elementwise chain into the producer's epilogue (only bias adds could go there in these nets; group norm needs the whole
output first), the depth-to-space up-conv epilogue and a flash-attention kernel.

Lowering changes with it: a reshape is index arithmetic by groups of axes whose extents multiply to the same (an axis of 1 is
index 0), not a flatten and unravel of the whole shape; a pad along an axis of extent 1 reads index 0; a small function of the
indices alone (constants, aranges and elementwise / movement ops of them, 4096 elements at most) is recomputed where read
instead of getting a kernel and a buffer; a channels-last elementwise kernel whose expression reads row-major buffers of its
size at 8 or more places steps its threads along x, not the channels (kern `fast`), so those loads coalesce. `NWC_UP_FUSE=1`
makes `nt_upsample_linear` by 2 (align_corners 0) slices, pads and arithmetic instead of a matmul per axis, so the
upsample and the concat after it fuse into one elementwise kernel (27 loads an element) and its gradient into the next; on
that U-Net it measured even with the matmuls (64^3: 7.4 vs 7.2 ms, 128^3: 55-71 vs 60-62 ms, noisy), so it is not the default.


## Memory, compiling, the Vesuvius nets

The arena: buffers whose lives (first to last kernel touching them; inputs from the start, roots to the end) do not overlap share
bytes, placed largest first at the lowest free offset (`src/lower.c` pack_arena; `NWC_ARENA_FLAT=1`: every buffer its own,
`NWC_ARENA_VERBOSE=1`: report). It was the sum of every temporary: a 6-level GN U-Net training step at 96^3 needed 6.5 GB, now
3.5 GB (still ~4 KB a voxel: no recompute or offload, f32 activations by default). Compiling: mcuda compiles a kernel when it is
first launched, and NVIDIA's driver compiles one program at a time in a process, so a new step of a few thousand kernels kept
one core busy for minutes. Now each new module (a step's program, a tuner's candidates) is first compiled into mcuda's and the
driver's caches by `NWC_JIT_PROCS` copies of the program (default half the cores, at most 16; 1: off), each taking every N-th
kernel (microc branch `nwc/nets`: `__mcuda_precompile`, and the launch facts read from the kernel's own definition instead of
a search from the start of a 57 MB module, which alone cost 70 s); `CUDA_CACHE_MAXSIZE` defaults to 4 GB. A 102M-parameter
ResEnc U-Net step at 64^3 x 2 (4850 kernels), its kernels already in the caches: first step 70 s -> 16 s. Also: a 1^3
weight gradient is the GEMM, not the direct conv (a convT's 64 -> 256 at 32^3 x 2: 568 ms -> under 1 ms), and pooling with
windows that tile the input (stride = kernel, no pad) is a reshape and a reduction instead of a gather through a host-built
index table (that table was 70% of the host time of a ResEnc step); overlapping or padded windows are the K taps as strided
views of the padded input, combined by max or summed (a ResNet stem's 3^3 / 2 max pool built a 170M-entry table every step:
v8in inference 5.7 s -> 0.17 s a step). The tuners allocate scratch for one kernel's buffers at a time (all of a step's,
unshared, did not fit for a ViT), and a batched GEMM of more than 65535 matrices (x split) folds the batch into gridDim.x.

`examples/nets/<net>.c` (`net.h`: harness and blocks): the networks of `docs/nets.md` with random data,
`build/examples/nets/<net> train|infer [steps] [patch]` (a training step: forward, loss, gradient, AdamW; an inference
step: forward). `build/examples/netbench [-s steps] [-m train|infer] [net[:patch]...]` runs each twice, plain and under
`NWC_PROFILE`, and prints each net's step time against the roofline floor of its kernels and the 10 kernels losing the most
time to their floor; results and the comparison with ufsm in `docs/netperf.md`.

## Step replay (GPU)

A step's work goes on one stream: input uploads are async copies from pinned memory, each kernel's launch (grid, block,
arguments) is worked out once per program, outputs are copied async into pinned buffers owned by the program and read after
a single stream sync. From the second run of a program the whole step (memsets, kernels, output copies, parameter
assignments) is captured as a CUDA graph and replayed with one `cudaGraphLaunch` while the buffers it was captured with are
the ones bound (a program with `nt_read` roots, or whose buffers keep changing, launches kernel by kernel; `NWC_GRAPH=0`
turns graphs off; the CPU run time has none and answers not-supported, so the same code runs there). Needs mcuda's graph
functions (microc branch `nwc/graph`). `NWC_HOSTTIME=1` prints where a step's host time goes (user code, graph build, key +
lookup, bind + upload, enqueue, wait for the device, output copies), averaged over the runs after the third. tinyconv
(2 x 16^3, 3 convs, 47 kernels a step, GPU): 1.75 ms a step (570 steps/s) before, 0.85 ms (1180 steps/s) after: bind and
upload 294 -> 64 us, enqueue 516 -> 102 us, outputs and assignments 337 -> 20 us; what is left is the device (390 us, 47 small
kernels), the example's own sampling and metrics (190 us), graph key and lookup (55 us) and building the graph (32 us).

## Memory planning and whole-volume inference

Buffers share the arena by live range (`src/plan.c`, after lowering: biggest first, each at the lowest address free over its
range; integer buffers never share, so tuning runs on the arena's layout stay safe). `nt_set_vram(bytes)` or `NWC_VRAM=6G` sets a
device-memory budget for a step (arena + parameters): a step whose live peak is over it gets buffers recomputed (the kernel that
wrote one runs again just before its first use after a gap, its inputs kept or recomputed in turn: activation checkpointing) or
sent to pinned host memory and back (copies in the step's stream, captured in its CUDA graph), picked greedily by bytes saved at
the peak per estimated second (roofline kernel time vs PCIe). Gradients equal the unplanned step's (`nwc test plan_budget`).
`NWC_PLAN=recompute|offload` allows one remedy only, `NWC_PLAN_VERBOSE=1` reports, `NWC_NO_PLAN=1` gives every buffer its own
memory; `nt_mem_last()` returns the last plan's numbers.

`nt_infer_volume(net, ctx, &opts)` (`include/nt_data.h`, `src/tile.c`) runs a net over a volume (a zarr per input channel, or a
host array) tile by tile. The compiler builds the net on probes [P][m][m] (one axis at a time) and propagates, for every element
of every node, the interval of input coordinates it depends on (conv taps, pools and unfolds through their index tables,
interpolation matrices by their nonzeros, windows through reshapes); reductions spanning the probe over local operands are
statistics (group norm: the result is then approximate, `opts.exact` 0). From the output's intervals: the period tiles must be
aligned to and the halo. The tile is the largest (cube, clamped to the volume) whose lowered program fits the budget (`opts.vram`,
`NWC_VRAM`, else 85% of free device memory); only outputs whose field lies in the tile (or at the volume's border) are kept,
overlaps blended (constant or gaussian), the next tile read by a thread while the device runs this one. For nets without
statistics the result equals one whole-volume step (`nwc test tile_infer tile_zarr`; tile_field checks halos and periods).
`examples/volinfer.c` runs the papyrus F-full U-Net (docs/nets.md #3) both ways. Numbers (RTX 5080 laptop, shared):
- inference, frozen GN: field halo 51 / 44 voxels, period 8, exact; a 512^3 zarr under a 2 GB budget: tile 200^3 (1.96 GB:
  arena + parameters), 64 tiles, 1.3e7 voxels/s after the first tile (118 s: compile and tuning); one 256^3 tile is 4.1 GB.
- training at its real patch, P256 B1: every buffer apart 53.8 GB, live peak 21.2 GB (more than the device's 16 GB); under an
  8 GB budget: arena 7.8 GB, 30 buffers recomputed, 41 offloaded (6.4 GB pinned host), 6.4 s a step (NWC_TUNE=0). P128: 2.65 GB
  unplanned at 268 ms a step; under 1 GB, 0.98 GB at 1150 ms (offload copies dominate over WSL's PCIe).

## Spatial sparsity

Scroll volumes are mostly masked air (value 0). Two levels skip it (`src/tile.c`, `src/graph.c`, `src/conv_cu.c`; tests
`nwc test sparse_conv sparse_tile`; `examples/sparsevol.c` measures on real volumes).

**Tiles** (`nt_infer_volume`): `opts.mask_zarr` (a coarse array over the whole input: an OME-Zarr pyramid's level, `<vol>/5`) or
`opts.mask` (host, any resolution) marks occupancy; a coarse voxel covers ceil(shape / mask shape) voxels. The mask is dilated
by `mask_dilate` coarse voxels (default 1); a tile is skipped when every coarse voxel its whole input (valid core plus the
net's halo, so the receptive field is covered) touches is 0. Skipped tiles are never read nor run. `skip_below` also skips,
after reading, tiles whose input is all <= `below`. A skipped tile's outputs are 0 (`NT_EMPTY_ZERO`) or the net's response to
a tile of zeros (`NT_EMPTY_NET`, run once): the latter is bit for bit what the dense run computes there, so with an exact mask
the result equals dense. `nt_zarr_write` leaves all-zero chunks unwritten (they read as the fill value 0).

**Blocks** (`nt_sparse_begin(mask, block, base)`): until `nt_sparse_end` (or the step's end) every 3D conv's output is
multiplied by the block mask at its resolution: a conv at base x 2^-k gets blocks of block x 2^-k voxels, or the mask
max-pooled where that is under a voxel; other resolutions are left dense. Semantics are "masked" (sparse-conv libraries'
submanifold convs with block granularity): the product is in the graph, so the reference, the CPU, gradients and norms all see
y * mask (a norm's statistics include the zeros of inactive blocks; an active block's halo reads its inactive neighbours'
masked values, not the dense ones). On the GPU the direct conv (forward form, bf16 / mx / f32) reads the mask and a block of
threads whose output tile meets no active block skips staging and the mma loop: its sums are 0 and only the epilogue runs.
When the blocks are whole tiles (multiples of 8 voxels; the plan keeps TZ a divisor) the masking MUL is the conv's output
itself and is dropped from the consumers' expressions (`lower.c mask_exact`). Inactive tiles still launch and store their
epilogue, and elementwise kernels, norms and the data / weight gradients stay dense (no compacted tile list yet).
`NWC_NO_SPARSE=1` computes the same masked graph without skipping (the test's exactness check). In `nt_infer_volume`,
`opts.block` > 0 sets the mask per tile from the input (a block active where any voxel > `below`, dilated by `block_dilate`
blocks) and fills the outputs of inactive blocks as `empty` says; it is approximate (masked semantics), not equal to dense.

Measured (`examples/sparsevol`):
- occupancy, Herculaneum corpus (`/data/ultra-corpus`: 59 OME-Zarr v3 volumes, each a base level and level 5, sharded
  volcomp, which nwc cannot read: slabs of 512 z-slices exported to zarr v2 with `ultra fetch`); `stats VOL 5`, blocks of the
  level-5 voxel (32^3; 8^3 of the 2.2 um scan's stored level 2), level-5 mask dilated by 1:

  | slab | empty blocks at level 0 | coarse-empty | after dilation | 256^3 tiles skipped | false negatives (nonzeros), before / after dilation |
  |---|---|---|---|---|---|
  | PHerc0139 9.4 um z 10240+ (512x6621^2) | 62.7% | 58.8% | 48.8% | 37.0% | 1.5e-4 (474 blocks) / 0 |
  | PHerc1447 8.6 um z 12000+ (512x8343^2) | 79.4% | 77.1% | 71.7% | 65.4% | 1.6e-4 (435 blocks) / 0 |
  | PHerc0343P 8.6 um z 2560+ (512x5057^2) | 93.9% | 91.6% | 85.2% | 75.4% | 7.2e-4 (169 blocks) / 0 |
  | PHerc0500P2 2.2 um, level 2 z 3328+ (512x4553^2) | 94.0% | 93.3% | 91.7% | 82.4% | 0 / 0 |

  The coarse level misses a few nonzeros (its downsampling rounds faint edges to 0); dilating by one coarse voxel catches all
  of them in these slabs. The DLS pyramids under `/vesuvius/ultra/samples-dls` are not masked (air is noise, never 0): nothing
  to skip there.
- end to end, `sparsevol infer` (the papyrus U-Net, frozen GN, bf16, 256^3 tiles, reading the zarr included; RTX 5060 Ti,
  shared): PHerc0139 box 512x3072x3072 (z 10240+, y and x 0+): dense 166 s; level-5 mask 115 s (34.9% of 972 tiles skipped,
  1.44x); mask and `skip_below` 98.5 s (52.0% skipped, 1.68x); both outputs equal to dense (max diff 0). Adding `block` 16
  inside the tiles run (86.6% of blocks active) is slower, 149 s: few inactive blocks, the host's per-tile block scan and the
  masked U-Net's extra multiplies cost more than the skipped tiles save; its outputs differ from dense near the active
  region's edge (masked semantics: 2.6% of voxels). PHerc0343P box 512x3072x3072 (z 2560+, y and x 1024+): dense 183 s;
  mask 113 s (46.2% skipped, 1.62x); mask and `skip_below` 70.6 s (70.7% skipped, 2.60x), equal to dense. A 2048..5120
  box of PHerc1447 is all scroll: nothing skipped, the mask costs nothing (182 vs 186 s).
- block-masked convs, `sparsevol bench 128 C 16` (8 chained 3^3 convs C -> C at 128^3, bf16, blocks of 16^3 active at random,
  RTX 5090): at 100% active the same as dense; 50 / 25 / 10% active: C=32 1.56 / 1.84 / 2.20x, C=64 1.72 / 2.47 / 3.29x,
  C=128 1.79 / 3.24 / 5.68x. Inactive tiles still store their epilogue, so the small-channel convs gain least.

## Data parallel (NWC_DEVICES)
`NWC_DEVICES=n` (or `nt_set_devices(n)`, n <= 8) trains n replicas of each step, replica r on GPU r mod the device count
(`src/dp.c`). The step is built at one replica's batch: `nt_input_split` takes the global batch and gives replica r its rows;
`nt_grad` wraps each parameter's gradient in an all-reduce (the mean over the replicas, `OP_ALLREDUCE`), lowered as a copy
kernel placed right after the gradient's last kernel. The program runs once per replica (its own stream, arena, inputs and
copies of the parameters, kernels launched one by one: no graph replay). At each copy kernel the replicas' buffers are
reduced in place by a ring (reduce-scatter then all-gather, n chunks, an add kernel) on a communication stream per replica,
while the compute streams go on with the backward pass; a compute stream waits for a reduction only before the first kernel
that reads it (the optimiser). Copies go peer to peer where `cudaDeviceCanAccessPeer` allows it, else through pinned host
memory (sender's stream device -> host, receiver's host -> device after its event; `NWC_DP_P2P=0` forces this,
`NWC_DP_SAMEDEV=1` puts every replica on GPU 0). Every replica then takes the same optimiser step on the same reduced bytes,
so the replicas stay bit for bit equal. `nt_out` gives the mean over the replicas (the global batch's loss for a mean loss);
batch statistics are per replica; no `nt_read` inside the step or host offload. The CPU backend runs the replicas one after
the other. `nwc test dp_cpu dp_gpu`: 2 replicas at batch 2 against one at batch 4, SGD and AdamW (the GPU's AdamW staged),
4 steps: parameters within 6e-8. `NWC_DP_PROFILE=1` prints, at exit, replica 0's device time a step, the time its
communication stream spends in all-reduces and how long its compute stream stalled for them.

forlindesk2 (2x RTX 5060 Ti 16 GB, sm_120, both under one PCIe host bridge): no peer access (`cudaDeviceCanAccessPeer` 0),
so the copies are staged. `NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`, each replica at the net's batch (2 devices: twice the
samples a step), min step of 20 (tinyconv: of 300); GPU 1 was shared with another job part of the time:

| net | 1 GPU ms | 2 GPUs ms | throughput | all-reduce a step | its comm-stream time | overlapped |
|---|---|---|---|---|---|---|
| tinyconv | 0.167 | 0.45-0.61 | 0.55-0.75x | 0.01 MB | 0.17 ms | 90% |
| ufsm_tiny | 134.5 | 138.9 | 1.94x | 5.4 MB | 65 ms | 100% |
| ultra | 211.8 | 216.2 | 1.96x | 216 MB | 127 ms | 85% (19 ms stall) |
| wind96 | 330.6 | 336.4 | 1.97x | 47 MB | 204 ms | 97% |

The comm-stream time includes waiting for the other replica at each ring stage, so it overstates the transfer; what costs is
the stall (the reductions of the first layers' gradients, finished last in the backward pass). tinyconv's step is launch
bound: one replica replays a CUDA graph, two launch ~100 kernels each from the host. (ultra at lr 1e-3 has loss spikes with
one GPU or two; the end loss of a 20-step run is noise.)

## microc notes
nwc wants microc at c8c24e9 or later: since then the FMA intrinsics accumulate in place (vfmadd231), which the CPU
microkernel depends on for its speed (72 -> 131 GFLOP/s a core). Without a GPU, the direct conv's f32 kernels
need 3b9a76e (branch nwc/emufix): before it mcuda's x86-64 translation lost a word of an `ld.v4` in a loop that keeps
the fourth in a register (conv_direct and conv_fuse fail on the CPU run time; `MCUDA_JIT_NOLOOP=1` hides it). Things nwc works around that belong in microc:
- a static program's dlopen gives a shared object only the GNU-ABI table of glibcabi.c, so generated CPU kernels get
  their math (expf, tanhf, ...) through a table nwc fills (`struct nwc_libm`);
- mcuda caches a launch by the address of the kernel name, so nwc passes interned names;
- mcuda keeps every module record and its PTX forever (no unregister), so nwc never frees them;
- mcc's x86-64 allocator keeps 3 of the 16 vector registers as scratch, so the CPU microkernel is 5x16, not 6x16.
- codegen audit (bench1 64^3 x 64 bf16, the three direct convs): mcc's PTX against nvcc -arch=sm_120a's from the same .cu,
  both through the driver's ptxas, runs as fast (forward 0.85 vs 1.06 ms, data grad 0.77 vs 0.78, weight grad 1.14 vs
  1.10): ptxas does the scheduling and allocation, and which text gets the better allocation is luck (nvcc's forward spills
  472 bytes). The one change that counted was in nwc: the bf16 packs (`dc_pk`, the bf16 GEMM's stores) are one
  `cvt.rn.bf16x2.f32` where the integer rounding was 13 instructions: 64^3 x 64 weight gradient 1.14 -> 1.05 ms,
  convbench 128^3 kernels 42.1 -> 40.8 ms in all (64-wide forward 9.0 -> 8.5), though the 16-wide forward goes
  0.73 -> 0.83 (ptxas hoists its loads over the barrier and packs after it). microc branch nwc/mcc adds what nvcc's
  text had and mcc's lacked (an "if" around a store without a branch, clamps as min / max): neutral on these kernels.
- mcuda's CPU run time computes the f32 direct conv kernels wrong (its x86-64 translation of their loops; `MCUDA_JIT=0`,
  `MCUDA_JIT_NOLOOP=1` or `MCUDA_JIT_NOCACHE=1` get them right), so without a GPU f32 convs keep the GEMM.

### Freezing: a standalone program from a run

`nt_freeze_begin()` before the steps, `nt_freeze_write(dir, &opts)` after (`include/nt_data.h`, `src/freeze.c`): the programs the run
compiled, written as a directory that `make`s into `prog` with mcc alone (no libnwc, nothing compiled or tuned at run time):
`kern<i>.c` or `.cu` (the kernels as the JIT built them, GEMM tiles, conv variants and schedule baked in; the CUDA ones called by
`<<< >>>` from a launcher, so mcc builds them ahead of time), `model.c` (tables: slots with their arena offsets, each launch's grid /
block / shared memory / buffer to clear, outputs and parameter assignments, parameters by name with shapes, the volume plan, the
optimiser's scalars), the runtime (`frozen/rt.c`: arena, parameter load / save of nwc and safetensors checkpoints by name, one step
on the CPU pool or the GPU, replayed as a CUDA graph from the second step; `frozen/main.c`), the zarr reader and pool from this tree,
`params.nwc` (the parameters at the time) and `in/` (the inputs of the last run). Backend: the one the steps ran on.

    prog run    [--ckpt f] [--in name=file.bin] [--out name=file.f32]   one step of program 0
    prog train  [--ckpt f] [--steps n] [--lr x] [--save f]              steps; the optimiser's lr, bias corrections (`opt.*` inputs) from its step count
    prog volume [--ckpt f] [--overlap x] [--gauss] --out dir zarr...    nt_infer_volume's tiling (opts.volume): tile, halo / period, blend, over zarr volumes

A volume program is frozen by running `nt_infer_volume` between begin and write (a real run, or `plan_only` with just the volume's
shape: it picks the tile under the budget and runs one tile of zeros); the frozen tile is fixed, the volume's shape is not
(at least a tile along each axis). `nt_name` names inputs and outputs (`--in x=...`); programs with host offload (`nt_set_vram`) or
`nt_read` are not frozen. `build/examples/freeze infer|train <dir>` freezes the papyrus U-Net (volinfer's) and compares both runs;
`nwc test freeze_volume freeze_train` build and run frozen programs on the current backend: the tiled output equals the JIT run
(max difference 0, CPU and GPU), three AdamW steps match (loss and parameters to 2.4e-7 on the GPU, exact on the CPU).
Measured on an RTX 5060 Ti (shared with other jobs, caches cold for the JIT), the papyrus U-Net on a 192^3 volume under an 800 MB
budget (8 tiles of 144^3): the JIT run took 657 s to its first tile (compile and tune), the frozen program 5.2 s (mcuda's PTX to
SASS), then 7.5e6 (JIT) vs 6.3e6 (frozen) voxels/s: the same kernels and plan, the difference is within the noise of the shared
GPU; output identical. Training the same net, a 32^3 patch: the frozen step is 5.4 ms after a first step of 190 ms (module load and
graph capture), losses equal the JIT's to 1e-4 over 20 steps (1e-6 over 5).


### Quantisation at the producers (fp8 / mx4)

The quantisation is placed at the producers (ufsm's dataflow; `NWC_ACT_AT=in`: the operand placement above). A conv output a
group norm reads (`nt_group_norm`, with or without a broadcast bias between) is stored by the conv's own epilogue (`kern qo`:
the block maximum shuffled across the lanes that hold a block's channels, the group statistics summed from the stored values),
and the norm + activation of stored tensors that feeds a direct conv is never written: fp8 / mx4 round it to MX blocks in the
conv's staging (`nwc_act_staged`, kern dmx 3 / 4, profile name `mxf8q` / `mx4q`: 2 or 4 lanes a halo position, 8 channels each,
the stored input read 8 codes a load) onto the block-scaled mma. The reference sees the same rounding as a stored OP_QUANT
(bit exact), the weight gradient reads the unrounded expression (bf16 mma, as without NWC_ACT). Backward, the data gradient of
such an operand is stored by its conv's epilogue, and the output gradient computed from stored tensors is rounded (stochastically
under `NWC_ACT_SR=1`) in the data-gradient conv's staging when it reads one stored tensor; one reading several (a group norm's
gradient) gets a store kernel. Group-norm sums over a channels-last stored tensor run their threads along the channels
(`kern rperm`: 0.34 -> 0.12 ms at 64^3 x 64). Strided convs (the implicit GEMM) keep the operand placement. e2m1 codes decode in
three integer operations, not a compare chain (the mx4-staged forward 32x32 at 128^3: 3.55 -> 2.46 ms). On an RTX 5060 Ti
(untuned, min ms, main -> this): ufsm's `bench_f4conv` chain as `convbench -g P C` (docs/convbench.md) at 128^3 x 32 fp8 31.0
-> 21.5, mx4 32.7 -> 19.0; netbench train steps ufsm_tiny fp8 127.8 -> 110.2, mx4 136.7 -> 110.0, ultra fp8 174.0 -> 161.1,
mx4 219.6 -> 171.4 (ufsm: ufsm_tiny 31 ms fp8). Not done: fp4 x fp4 mma (`kind::mxf4`, needs e2m1 weights) and a native fp8
weight gradient (tried on the laptop 5080: 1.6-2.4 ms against bf16's 1.3 at 64^3 x 64, its per-32-voxel requantising
staging costing more than the mma saves).
tinyconv's loss at step 60 (5060 Ti): 0.1059 f32, 0.1060 fp8, 0.1075 mx4 (e2m1 on the block-scaled mma, its weights rounded
to e4m3; `NWC_ACT_SR=1` 0.1061).

Schedule search (GPU, `src/jit.c` `new_prog`): beyond each kernel's tile, a step's lowering has choices (`SC_*` in `src/jit.h`):
the implicit GEMM instead of the direct conv for forward / data-gradient convs and for weight gradients, f32 FMA instead of
bf16 mma for direct convs with 8 or fewer in or out channels, a conv's operand expression materialised by an elementwise
kernel instead of recomputed in its staging, row-major instead of channels-last buffers, group-norm sums as reductions of
their own instead of in the conv epilogue. A new step of 1 GFLOP or more is lowered under candidate schedules, a coordinate
search from the default (each one-bit change of the best so far, up to 3 rounds; schedules lowering to the same program are
skipped), each built and timed on the device with the step's own inputs and parameters (its kernels write only its own
arena), with kernel tiles from the tuner's cache and defaults elsewhere; the winner is then built tuned and kept per graph
key and device in `<cache>/sched`. `NWC_SEARCH_MS` (default 30000) bounds the search, compiles included (a candidate that
would overrun is not begun); `NWC_SEARCH=0` off, `=1` on for any step; `NWC_SCHED=<bits>` forces a schedule;
`NWC_SEARCH_VERBOSE=1` reports. On the benchmarks here the default schedule won every time (bench1 64^3 x 16 / 64 channels,
tinyconv, a 2-level GN U-Net at 64^3 x 16 with stride-2 down, trilinear up and concat, 71 GFLOP a step: GEMM convs 2-3x
slower, FMA, materialised operands, row-major and unfused GN sums 3-20% slower), so steady-state times are unchanged
(U-Net 7.2 ms, bench1 64 64 17-18.7 ms, 64 16 4.2-4.9 ms, tinyconv 0.80-0.88 ms, before and after, shared GPU); the search
costs about 30 s once per new step (more while the winner's kernels are tuned the first time). Not done: fusing an
elementwise chain into the producer's epilogue (only bias adds could go there in these nets; group norm needs the whole
output first), the depth-to-space up-conv epilogue and a flash-attention kernel.

Lowering changes with it: a reshape is index arithmetic by groups of axes whose extents multiply to the same (an axis of 1 is
index 0), not a flatten and unravel of the whole shape; a pad along an axis of extent 1 reads index 0; a small function of the
indices alone (constants, aranges and elementwise / movement ops of them, 4096 elements at most) is recomputed where read
instead of getting a kernel and a buffer; a channels-last elementwise kernel whose expression reads row-major buffers of its
size at 8 or more places steps its threads along x, not the channels (kern `fast`), so those loads coalesce. `NWC_UP_FUSE=1`
makes `nt_upsample_linear` by 2 (align_corners 0) slices, pads and arithmetic instead of a matmul per axis, so the
upsample and the concat after it fuse into one elementwise kernel (27 loads an element) and its gradient into the next; on
that U-Net it measured even with the matmuls (64^3: 7.4 vs 7.2 ms, 128^3: 55-71 vs 60-62 ms, noisy), so it is not the default.


### 2:4 weight sparsity

`nt_sparse24(w, axis)` (lib/nn.c) is a graph composition, so the reference, CPU and GPU agree exactly: of each 4 consecutive
entries along `axis` the 2 largest |w| are kept (j beats i if |w_j| > |w_i|, or equal and j < i; i is kept when fewer than 2
beat it: abs, two compares, a sum over 4) and the result is `w * mask`, an OP_MUL with `a[0] = NWC_MUL_STE`, `a[1] = axis + 1`.
Training is SR-STE without the decay term: the forward uses the masked weights, grad.c passes the gradient of that MUL to w
unmasked (straight through), the optimiser updates the dense w, and the mask is recomputed from it every step (it is part of
the step's graph; a few small kernels). Pruning after N dense steps is calling `nt_sparse24` from step N on (one recompile).

A conv whose weights are such a node along axis 1 (input channels) gets `a[0] = 1` (nt_conv); with `NWC_GEMM=bf16` and more
than 16 input channels its direct conv forward runs on the sparse tensor cores (kern `dsp`, profile name `bf16sp`;
`NWC_NO_SPMMA=1` off). The CONVW kernel (`emit_pack_sp`) evaluates the masked weights and compresses them into
`mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32` A fragments, a thread a lane of a (16-row tile,
tap, 32-channel chunk): register q holds row g + 8 (q & 1), 4-channel group t + 4 (q >> 1), its two nonzeros as bf16 (the
lower index in the low half); after all fragments a metadata word a lane: the groups 4 (t & 1) .. + 3 of row g in nibbles
0..3, of row g + 8 in nibbles 4..7, each nibble the two 2-bit indices, the lower one low (sparsity selector 0: lanes 4g and
4g + 1 supply it; lanes 4g + 2, 4g + 3 carry a copy). A group with fewer than two nonzeros names zeros as well (the products
are exact either way); one with more would be wrong, which `nt_sparse24` rules out. The forward kernel is the bf16 one with
32-channel steps (CK a multiple of 32, Cip padded to 32): per step and tap, a uint4 and a metadata word per m tile, two
ldmatrix.x4 per pair of n tiles (B = channels 0..15 then 16..31 of the step: the k32 B fragment is two k16 ones), and one
sparse mma per (m tile, n tile) where the dense kernel does two. The tuner's variants apply (tuned separately).

The data gradient's weights are the transpose, 2:4 along the output channels, so it (and the weight gradient, whose output is
the dense gradient) stays on the dense kernels; a mask along Co would be needed for a sparse data gradient. Not done: the fp8
input path (`kind::mxf8f6f4.block_scale` sparse m16n8k64), the implicit GEMM (strided convs, nt_matmul), and Ci <= 16.

RTX 5090 (pod, sm_120), `convbench -f [-s] -c C P`, NWC_GEMM=bf16, `NWC_PROFILE=min` forward kernel ms, tuned, dense -> 2:4:
P 64: C 32 0.096 -> 0.067 (1.43x), C 64 0.323 -> 0.228 (1.42x), C 128 1.136 -> 0.767 (1.48x); P 128: C 32 0.667 -> 0.512
(1.30x), C 64 2.126 -> 1.613 (1.32x), C 128 8.40 -> 5.96 (1.41x). Not 2x: the B operand's ldmatrix traffic and the staging
are the same as dense, only the mma count and the A loads halve.
Accuracy, tinyconv (`-c C -s K`: its 2nd and 3rd convs 2:4 from step K), mean loss of the last 20 of 300 steps: C 16 on the
CPU: dense 0.0085, 2:4 from the start 0.0083, from step 100 0.0088; C 32 on the 5090 (NWC_GEMM=bf16, the 32x32 conv on the
sparse mma, 0.013 ms against 0.019 for the same-shape dense data gradient): dense 0.0072, 2:4 from the start 0.0080, from step 100 0.0073 (step
0.264 -> 0.287 ms: the mask and packing kernels outweigh the saving at 16^3).
