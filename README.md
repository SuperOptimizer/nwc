# nwc

A neural-net compiler for the Vesuvius Challenge. Networks are plain C programs that call a lazy tensor API
(`include/nt.h`). Each training or inference step is traced into a graph, differentiated (`nt_grad`), lowered to fused
kernels, searched over schedules, and emitted as C, CUDA C or PTX, which microc's `mcc` compiles at run time. Compiled
programs are cached on disk and in memory; a step seen before replays its program (on the GPU as one CUDA graph).

A program builds a step with `nt_*` calls between `nt_step_begin` and `nt_step_end`; nothing runs until the step ends
(or `nt_read`, a graph break). `NWC_BACKEND` picks how it runs: `ref` (the reference interpreter, double precision, the
oracle every compiled kernel is tested against), `cpu` or `gpu`; unset, `gpu` when mcuda finds a GPU (and
`MCUDA_BACKEND` is not `cpu`), else `cpu`.

## Quick start

nwc is built only by mcc (microc, `~/trex-deps/microc`), installed at `~/.local/mcc/mcc`; `make MCC=/path/to/mcc` or `NWC_MCC` at run
time (the compiler the JIT calls) point elsewhere. This tree is tested with mcc ad6e733 as native Windows
programs (RTX 5080 Laptop, card and CPU); on Linux (RTX 5060 Ti) the whole suite last ran with 4beda54.
Its code for sm_100a / sm_103a is compiled, not run.
With [microbuild](https://github.com/SuperOptimizer/microbuild) on PATH, `make` is a shim over it (`BUILD` holds the
rules: the same commands and bytes, cached by content across checkouts; a no-op build takes ~5 ms); without it, make builds as before.

    make                                     # build/nwc (CLI + tests) and build/libnwc.a
    MCUDA_BACKEND=cpu build/nwc test         # all tests on the CPU (make check: same, default env)
    build/nwc test tile_infer plan_budget    # named tests only
    build/nwc test --quick                   # the inner-loop tier (every area and emitter; ~50 s on a GPU, warm cache)
    build/nwc test --area conv,mx            # the tests of src/conv_test.c, src/mx_test.c; --list shows areas and flags
    scripts/testmodes.sh                     # GPU: def, NWC_ACT=fp8, NWC_ACT=mx4, NWC_GRAPHOPT=1 side by side
    scripts/gfuzz.sh -c -g -n 400 -s SEED -k 14   # GPU: random conv nets with a loss against the reference, in six modes
    scripts/fusecmp.sh                       # GPU: a training step of every example net, all fusions off against as it is
    make examples                            # build/examples/{tinyconv,convbench,netbench,volinfer,nets/*}
    build/examples/tinyconv 60               # a 3D conv net segmenting noisy sheets, prints the loss

GPU (WSL2): mcuda finds the driver through `LD_LIBRARY_PATH=/usr/lib/wsl/lib`; without it, it silently falls back to
its CPU emulator. `MCUDA_BACKEND=gpu` makes that an error.

    export LD_LIBRARY_PATH=/usr/lib/wsl/lib MCUDA_BACKEND=gpu NWC_BACKEND=gpu
    NWC_GEMM=bf16 build/examples/tinyconv 60

The GPU driver: mcudahw runs on **nvrm** by default (microc's nvrm: NVIDIA's kernel driver driven directly, no NVIDIA
user space, our own SASS for every kernel), with **libcuda** (NVIDIA's user-space driver) as the fallback: on a kernel
driver nvrm does not know (580 to 621), or a GPU it cannot open, mcuda says so once and takes libcuda.
`MCUDA_DRIVER=libcuda` (or `nvrm`) chooses for a process; a machine whose GPUs other users share keeps the word
`libcuda` in `~/.config/mcuda/driver` (`MCUDA_DRIVER_FILE`), which applies when `MCUDA_DRIVER` is unset. nvrm runs
beside other processes, its own and libcuda's, on one GPU (testmodes at -j 8 under nvrm beside libcuda's suite on the
same card, 24 rounds clean, 2026-12-14). NVIDIA's assembler (`NWC_SASS=ptxas`, a gate's ref suite) is libcuda's: mcuda
takes libcuda by default where it is asked for.

### Windows

nwc builds and runs as a native Windows program, without WSL and without another compiler: microc's `mcc.exe` compiles nwc and,
at run time, its kernels; mcuda takes the GPU through NVIDIA's `nvcuda.dll` (nvrm is Linux only), with our own SASS as on Linux.
Tested with mcc ad6e733 on Windows 11 and an RTX 5080 Laptop. In Git Bash:

    M=C:/path/to/mcc                         # an install of microc's rootfs/mkwininstall.sh: mcc.exe, microbuild.exe, bin/ (our sh and tools)
    $M/mcc.exe make MCC=$M/mcc.exe -j16 all examples      # out/nwc.exe, out/libnwc.a, out/examples/... (out, not build: the file BUILD is in the way)
    export NWC_MCC=$M/mcc.exe NWC_CACHE=C:/path/to/cache PATH="$PATH:/c/path/to/mcc/bin"
    out/nwc.exe test --quick
    NWC_BACKEND=cpu MCUDA_BACKEND=cpu out/nwc.exe test    # the CPU suite
    NWC_BIN=out/nwc.exe scripts/testmodes.sh              # the GPU suite in its four modes

- `NWC_MCC` and `NWC_CACHE` take paths as Windows writes them (`C:/...`). Of `scripts/`, only `testmodes.sh` and `windows/` have been tried there.
- A GPU job started while another holds the lock of your choice waits with `$M/bin/flock.exe FILE CMD...`.
- Memory: Windows promises programs no more than RAM and page file together, touched or not, and a program is charged for much of its GPU
  arena too (about 16 GB for a 10 GB arena). At that limit a program is refused memory with gigabytes of RAM free, and one built with
  mcc 6290473 or older then dies at the first touch: `killed by SIGSEGV`. A trainer meets it where it needs memory in one piece, when it
  saves. Watch "Committed" in the Task Manager; a larger page file moves the limit, `NWC_CKPT_RAW=1` makes the save need less.
- `nwc test` there (2027-01-01, mcc ad6e733): 270 passed and 2 skipped (sm_100a / sm_103a only) on the GPU. On the CPU 230 passed and 40
  skipped, in the fp8, mx4 and graphopt modes 267, 266 and 268 passed and 2 skipped, all with 13 GB of memory allowed: `conv_wide_gpu` and
  `lift_wide_gpu` need more and could not run. `ink_ink2d_16` fails in fp8 and mx4, `plan_in8` in mx4, with 4beda54 and the main before too:
  their limits are for the default mode.
- Step times on that laptop, untuned, warm cache, min / median ms of 10 steps:

  | net | `NWC_GEMM=bf16` train | infer | `NWC_ACT=fp8` train | infer |
  |---|---|---|---|---|
  | ufsm_tiny (96^3, B2) | 44.4 / 50.8 | 10.8 / 10.9 | 31.3 / 32.0 | 9.5 / 9.7 |
  | ultra (128^3) | 56.6 / 58.2 | 21.8 / 22.5 | 69.1 / 70.3 | 20.9 / 21.2 |
  | reader_v3 (17x384x384, B4) | 148.9 / 162.9 | 31.2 / 32.8 | 108.2 / 114.7 | 25.8 / 29.7 |
  | winding (192^3, `WINDING_SYNC=1`) | 1355 / 1370 | 396 / 405 | 1105 / 1111 | 360 / 372 |
- The whole stack from fresh clones, with only Git and NVIDIA's driver on the machine: `sh scripts/windows/build.sh mcc-boot-<rev>.tar.gz` in
  Git Bash clones microc, mega and recon beside this clone and builds the toolchain (with the `mcc.exe` of that archive, then with
  itself), nwc, mega and recon; `-x`: the third-party libraries from source too; `-t`: the quick tests. The archive (11 MB) is made by
  `scripts/windows/mkboot.sh M` from any install; there is no published one yet.
- mcc itself builds on Windows too (microc: `libc/mkwinlibc.sh`, `cuda/mkcuda.sh` with `CUDA_FLAVOURS=windows-x64`,
  `rootfs/mkwininstall.sh`, each given `mcc.exe`; tests: `tests/win.sh`, `tests/winself.sh`).

Tests register with `NWC_TEST(name)` after `static int test_name(void)` (0 pass, `NWC_SKIP` skip) in any `*_test.c`,
or `NWC_TEST_F(name, flags)`: `NWC_T_QUICK` (in `--quick`), `NWC_T_SOLO` (runs alone), `NWC_T_TUNE` (keeps the tuner,
the schedule search and the precompile workers on), `NWC_T_PLAIN` (runs with `NWC_ACT*` unset: inherently f32, as
grad's finite differences; `NWC_TEST_NOPLAIN=1` runs it in the mode anyway; `NWC_TEST_NOPLAINS=1` leaves these tests out unless named, as a gate's fp8 and mx4 suites do: they run the same in its def suite). `nwc test` runs each test in a process of its own (own TMPDIR, process group and deadline,
`NWC_TEST_TIMEOUT` s, default 1200), `-j N` at once (default: the cores on the CPU, 4 on the GPU; `NWC_TEST_J`), the
longest first (`<cache>/test-times`), output printed whole in name order; others run with `NWC_TUNE=0 NWC_SEARCH=0` unless
set, and without precompile workers (`NWC_TEST_JIT_PROCS`, default 0: a test's kernels compile faster at first launch). At the end: the 10 slowest tests and the time in mcc, ptxas (the precompile workers), tuning, the search and first
runs. `-j 1` streams the output; `NWC_TEST_FORK=0` runs all in one process (a debugger). The cache (`NWC_CACHE`) can be
shared by concurrent suites, checkouts and machines with the same mcc (keyed by its bytes, not its path): compiles are
flock'd per key, every file written whole and renamed.
Without a GPU, f32 direct convs keep the GEMM (mcuda's CPU run time mistranslates them; see docs/internals.md).

## API overview

All in `include/nt.h` unless noted; read its comments for signatures.

| area | calls |
|---|---|
| tensors | `nt_input`, `nt_const`, `nt_full`, `nt_arange`, `nt_rand`; elementwise and unary math, `nt_where`, comparisons; reductions (`nt_sum`, `nt_mean`, `nt_amax`, `nt_logsumexp`, ...); movement (`nt_reshape`, `nt_permute`, `nt_slice`, `nt_pad`, `nt_concat`, `nt_gather`, `nt_scatter_add`, `nt_fold` / `nt_unfold`, pixel shuffle); `nt_cast`, `nt_quant` |
| parameters | `nt_param`, `nt_state`, `nt_init_he` / `_normal` / `_uniform`, `nt_param_get` / `_set`, `nt_assign`, `nt_free_all` |
| steps | `nt_step_begin`, `nt_step_end`, `nt_out`, `nt_item`, `nt_read` |
| data parallel | `nt_set_devices` / `NWC_DEVICES`, `nt_devices`, `nt_input_split` (the global batch, split over the replicas) |
| autodiff | `nt_grad` (reverse mode; the backward pass is ordinary graph nodes) |
| optimisers | `nt_opt_init/step/free`: `NT_SGD`, `NT_ADAMW`, `NT_MUON`, `NT_NORMUON` (ultra's relative NorMuon); `nt_ema` |
| layers | `nt_linear`, `nt_conv`, `nt_max_pool` / `nt_avg_pool`, `nt_upsample_linear` / `_nearest`, `nt_weight_std`, `nt_sparse24` / `nt_sparse24t` / `nt_sparse48p` (2:4, transposable 2:4, pair-wise 4:8 weight sparsity, SR-STE) |
| norms | `nt_group_norm` (+ `_frozen`, `_ema`, `_slab`), `nt_layer_norm`, `nt_qk_norm`; activations `nt_relu`, `nt_gelu`, `nt_silu`, `nt_swiglu`, ... |
| attention | `nt_attention`, `nt_attn_block`, `nt_window_attention`, `nt_ray_attention` (+ `nt_rays_*`), `nt_deform_attention`, `nt_rope3` |
| losses | `nt_mse`, `nt_cross_entropy`, `nt_dice_loss`, `nt_soft_bce_dice`, `nt_wind4_loss`, `nt_count_loss`, `nt_phase_pair_loss`, `nt_phase_shift_loss`, `nt_phase_density_loss`, `nt_shift_huber`, and their target builders (`nt_phasor_targets`, `nt_unwrap_targets`) |
| augmentation | `nt_aug(x, labels, seed, &cfg, &labels_out)`: flips, permutes, affine, elastic, intensity, noise; labels follow (`lib/aug.c`) |
| data (`nt_data.h`) | local zarr v2/v3 rank-3 arrays (raw, zstd, blosc, zlib/gzip, volcomp, crc32c; v3 sharding): `nt_arr_open/read/input`, a read's chunks decoded on threads into an LRU cache (`nt_arr_cache`); `nt_sampler_*` keeps N slots of random mask-centred crops filled by a thread pool, deterministic in (seed, crop index); `nt_zarr_write` |
| checkpoints | `nt_save` / `nt_load` (nwc's format) and `nt_save_safetensors` / `nt_load_safetensors`, by tensor name; `_opt` forms also keep the optimiser state; `nt_load_pt(path, key, strip)` reads a PyTorch `.pt` (zip + pickle, natively) by state-dict name |
| inference | `nt_infer_volume(net, ctx, &opts)` runs a net over a zarr or host volume tile by tile (below); `nt_net_field` is the analysis alone |
| sparsity | `nt_infer_volume` options `mask_zarr` (a pyramid level) / `mask` + `mask_dilate`, `skip_below`, `empty`, `batch`, `grid`, `block`: tiles placed over the mask's occupied region only (empty space unread and unrun), batches of tiles a step, block-sparse convs inside tiles; `nt_sparse_begin(mask, block, base)` / `nt_sparse_end`, `nt_block_mask`: every 3D conv's output masked by a block mask, the direct conv skipping inactive tiles ([docs/internals.md](docs/internals.md#spatial-sparsity)); `examples/sparsevol` measures it on a real volume |
| memory | `nt_set_vram(bytes)` / `NWC_VRAM`; `nt_mem_last()` |

Whole-volume inference (`src/tile.c`): the net is built on small probes and every node's input interval is propagated
to get the halo and the period tiles must align to; the tile is the largest cube whose lowered program fits the VRAM
budget (`opts.vram`, `NWC_VRAM`, else 85% of free device memory); only outputs whose field lies in the tile are kept,
overlaps blended (constant or gaussian; an exact net under constant blending writes its outputs in place), tiles read and
outputs scattered on their own threads while the device runs the next batch. For nets without statistics over the whole
input the result equals one whole-volume step (group norm makes it approximate unless frozen). Window mode (`opts.halo`)
skips the analysis for nets whose field is wider than any tile (deep nnU-Nets): sliding windows that keep all but a margin.
`examples/volinfer.c` runs the papyrus U-Net both ways; `build/examples/nets/<net> volume VOL LEVEL box...` any net of
examples/nets over a real OME-Zarr volume, dense and sparse.

VRAM budget planning (`src/plan.c`): buffers share the arena by live range. A step whose live peak exceeds the budget
gets buffers recomputed (activation checkpointing) or offloaded to pinned host memory, picked greedily by bytes saved
per estimated second. The budget is `nt_set_vram` / `NWC_VRAM`, else on the GPU the device's free memory when the step is
compiled (less `NWC_VRAM_RESERVE`), so a step too big for the device, or for what other jobs left of it, is planned to fit
instead of failing to allocate; one that cannot fit even so says why. Gradients equal the unplanned step's (`nwc test plan_budget plan_auto`).

## Backends and precisions

| backend | what it does |
|---|---|
| `ref` | interpreter over the graph, f64; emulates the stored formats bit for bit; the test oracle |
| `cpu` | generated C through mcc; packed-panel GEMM with an AVX2 5x16 microkernel, split-K; thread pool (`NWC_THREADS`) |
| `gpu` | generated CUDA C / PTX through mcuda; shared-memory tiled GEMM, direct 3D convs, CUDA-graph replay |

| setting | values | effect |
|---|---|---|
| `NWC_GEMM` | `f32` (default), `tf32`, `bf16` | GPU GEMM / direct-conv operand type (tensor cores for tf32, bf16; f32 accumulation) |
| `NWC_ACT` | `f32` (default), `bf16`, `fp8`, `mx4` | storage format of every conv operand (input and, backward, output gradient); fp8 / mx4 are MX blocks of 32 channels with a ue8m0 scale, e4m3 / e2m1 values. On the GPU it implies `NWC_GEMM=bf16` (the tensor cores, block-scaled for fp8 / mx4) unless `NWC_GEMM` is set |
| `NWC_ACT_SR=1` | | stochastic rounding for the gradients (and a GEMM site's nvfp4 gradient operand), keyed by step, site and element; `NWC_SR_STEP=0`: the same uniforms every step, as before (the CPU backend's kernels always so) |
| `NWC_ACT_AT` | unset (default), `in` | where fp8 / mx4 rounding happens: at the producer (the conv epilogue stores it; GN + SiLU feeding a direct conv are rounded in its staging and never written, as in ufsm) or at each consumer's operand |
| `NWC_PREC` | `auto` (the default on the GPU unless `NWC_ACT`, or `NWC_GEMM` f32 / tf32, is set), `search`, `f32` / `off` (the default elsewhere) | each stored tensor's and weight operand's format (f32 / bf16 / fp8 / mx4). `auto`: under `NWC_GEMM=bf16`, a calibrated net's choice from the precision table (`src/prectab.inc`, keyed by the graph's structure, any patch or batch; `NWC_PREC_TABLE=file` first), another graph the corpus's rules (fp8, the heads f32); no search, nothing timed. Every site (stored tensors, conv weights, weight gradients, the fused attention, the heads, each GEMM: its forward and both gradients separately) is searched. A GEMM site takes `b`, `8` (both operands e4m3), `4` (both e2m1, kind::mxf4) or a mixed choice `x` (A e4m3, B e2m1), `y` (A e2m1, B e4m3), `e` / `f` (A / B e5m2, the other e4m3), `g` (A e5m2, B e2m1); A is the left operand ([details](docs/internals.md)). An inference search's reference is the precision the loaded checkpoint was trained in (`nwc.prec.train`, f32 if untagged). `search`: an error-budget prune on the step's batch, then a short training A/B against f32 (loss within `NWC_PREC_TOL`), the fastest passing; cached per graph key. `f32`: none (`NWC_ACT`, `NWC_GEMM` as set; `nwc test` sets it) ([details](docs/internals.md)) |
| `NWC_GRAPHOPT` | `0` (default), `1`, `search` | graph-level superoptimisation before precision and lowering: generated and verified rewrite rules (`nwc rulegen`) plus domain rules (bias before a norm, parallel-conv merging, 1x1 / affine / pooling folds, concat splits, upsample commuting), equality saturation, extraction by a fusion-aware roofline cost, accepted only if nwc's real lowering costs less (`search`: if it runs faster); cached per graph ([docs/graphopt.md](docs/graphopt.md)) |
| `NWC_JOINT` | unset (default), `1`, `0` | graph rewrite, per-tensor precision and schedule (fusion, recompute, Winograd, kernels) searched together instead of in sequence: a cost model calibrated on measured kernel times ranks them, the best few are timed and pass prec.c's training A/B; cached per graph. Unset: on when `NWC_PREC=search` and `NWC_GRAPHOPT=search` ([docs/joint.md](docs/joint.md)) |

With `NWC_GEMM=bf16` the direct conv's forward and data gradient on an fp8 input use the block-scaled
`mma.kind::mxf8f6f4`, on an mx4 input `mma.kind::mxf4` (e2m1 x e2m1, sm_120a; plain e4m3 mma on Ada, below). Codecs are shared by reference and kernels (`src/mxq.inc`; `third_party/ultra` has the
fp / bf16 / MX4 helpers vendored from ultra).
Conv weights made 2:4 sparse along their input channels by `nt_sparse24(w, 1)` run the bf16 direct conv forward on the sparse
`mma.sp::ordered_metadata` m16n8k32 (more than 16 input channels; docs/internals.md, "2:4 weight sparsity"); transposable
ones (`nt_sparse24t(w)`) the data gradient too, and under `NWC_ACT=fp8` both on the block-scaled e4m3 k64 sparse mma; pair-wise
4:8 ones (`nt_sparse48p(w, 1)`) the forward under `NWC_ACT=mx4` on the e2m1 `kind::mxf4nvf4` k128 sparse mma (sm_120a).
`NET_SP24=s|t|p` opts the Vesuvius nets' convs in.

## Supported GPUs

The kernels are compiled for the device's compute capability (`NWC_CUDA_ARCH` overrides) and use only what it has
(`nwc_gpu_has`, `src/cc.c`); every precision runs on every listed GPU, the reference checks all of them (`nwc test`).

| GPU | arch | f32 / tf32 / bf16 | `NWC_ACT=fp8` (input of a direct conv) | `NWC_ACT=mx4` | codecs (e4m3 / e2m1) |
|---|---|---|---|---|---|
| Blackwell RTX 50xx, RTX PRO | sm_120 | mma m16n8k16 bf16, m16n8k8 tf32, FMA | block-scaled `mma.m16n8k32.kind::mxf8f6f4` | `mma.kind::mxf4` e2m1 x e2m1 (`NWC_MXF4=0`: widened to e4m3) | `cvt` instructions |
| Blackwell B200, B300 | sm_100, sm_103 | as sm_120; `NWC_GEMM=bf16` GEMMs also on `tcgen05.mma` (tensor memory), a tuner candidate | as Ada: plain e4m3 mma (the block-scaled `mma.sync` is sm_120a only) | as Ada | `cvt` instructions |
| Ada RTX 40xx, RTX x000 Ada, L4, L40 | sm_89 | same | plain `mma.m16n8k32` e4m3, MX scales applied to each 32-channel k block's sums | widened to e4m3, e4m3 mma | e4m3 `cvt`; e2m1 in software |
| Ampere A100, RTX 30xx, RTX A2000-A6000 | sm_80, sm_86 | same | stored fp8, decoded to bf16 in staging, bf16 mma | decoded to bf16, bf16 mma | software (`src/mxq.inc`) |

Shared memory per block is planned within 99 KB (every arch above); the tuner, schedule and calibration caches key on the
GPU's name, compiled kernels on the arch. 2:4 sparse weights (`mma.sp`, bf16) and Winograd run on all of them; the fp8 flash-attention forward (block-scaled) on sm_120 only. Older GPUs (sm_75 and before) are refused. Numbers per arch: docs/internals.md.

## Performance

- **Direct conv** (`src/conv_cu.c`): on the GPU, 3D (and 2D, as depth 1) convs with dilation 1, one group and kernel <= 3
  stage an input tile and halo into shared memory and run bf16 mma or f32 FMA (forward, data and weight gradient); stride 2
  through a space-to-depth (forward, weight gradient) or 8 parity phases (data gradient); depthwise convs a tiled stencil;
  others, and convs too small to fill the device, use the implicit GEMM. Details:
  [docs/internals.md](docs/internals.md#off-floor-kernels-strided-depthwise-and-tiny-convs-maps-host-time).
- **Winograd** (`src/conv_cu.c`, bf16): 3^3 forward and data-gradient convs can run F(2x2, 3x3) in y, x with the z taps direct (12
  multiplies an output, not 27), transforms in the staging and the epilogue, the products on the tensor cores. The tuner picks
  direct or Winograd per kernel (default Winograd at 64+ channels in and out: 1.2-1.3x faster kernels there; error about 2x the
  direct conv's, still bf16-level); `NWC_WINO=0|1`, schedule bit `SC_DIRECT`. Details: docs/internals.md.
- **Fusion** (`src/lower.c`): elementwise chains fuse into their consumer; a node with several users is recomputed in each
  when that reads no more bytes (a group norm's apply and activation run in the next conv's staging, its weight gradient's and
  the backward maps, never stored), and a root flowing into one map is stored by it as a further output (AdamW: one kernel a
  parameter, not three). Training steps: 34-37% fewer kernels, 5-11% faster; inference 15-20% faster (RTX 5060 Ti, five
  nets; docs/internals.md).
- **Tuner**: GEMM tiles, and direct convs of 5e8+ MACs, are timed on the device once per kernel and device and kept in `<cache>/tune`.
- **Schedule search** (`NWC_SEARCH`): new GPU steps of 1 GFLOP or more are lowered under candidate schedules, each timed
  on the device; the winner is kept per graph key in `<cache>/sched`. On the benchmarks so far the default schedule always won.
- **Flash attention** (`src/attn_cu.c`): with `NWC_GEMM=bf16` on the GPU `nt_attention` (head dims <= 128) is one node,
  its forward and backward kernels bf16 mma with an online softmax (masks, causal, windows), nothing of S x S stored;
  dinovol / vwt / villawind inference 1.4-1.9x faster, training 1.1-1.15x (RTX 5080). `NWC_ATTN=0` off. Under `NWC_ACT=fp8`
  the forward runs on the block-scaled fp8 mma, keys resident in shared memory: 1.2-2x faster than bf16 attention. Keys past
  what fits (bf16 always) are rounded once by a pre-pass (bf16 rows, or e4m3 64-key tile records with their ue8m0 scales) and
  streamed through a ring of shared-memory tiles by cp.async: mega's 13829^2 d48 b20 forward on an RTX 5090, bf16 5.09 -> 4.03
  ms, fp8 7.70 -> 2.69 ms (`NWC_ATTN_PRE=0`: every block stages and rounds the keys itself, as before).
- **Precision search** (`NWC_PREC=search`, `src/prec.c`): per stored tensor and weight operand, f32 / bf16 / fp8 / mx4 by an
  error-budget prune on the step's batch, candidates timed on the device, a short training A/B against f32; the fastest
  passing is cached per graph key. RTX PRO 4500, train steps: ufsm_tiny 48.4 -> 39.8 ms, wind96 120.1 -> 103.1, ultra
  87.2 -> 76.0 (fp8 chosen everywhere, loss within 0.002 of f32). [Details](docs/internals.md).
- **Step replay**: from the second run a step is one CUDA graph launch (`NWC_GRAPH=0` off; `NWC_HOSTTIME=1` shows host time).
- **Data parallel** (`src/dp.c`, `NWC_DEVICES=n`): n replicas of the step, one per GPU, each launched by a host thread of its
  own, the batch split by `nt_input_split`; parameter gradients are averaged in buckets (a pull reduce-scatter and all-gather,
  peer to peer or staged through pinned host memory: GeForce cards have no peer access) on communication streams that overlap
  the rest of the backward pass, then every replica takes the same optimiser step. Host offload works inside the replicas.
  vast 4x RTX 5090: megadv ssl (mega's full DINOVOL step, B1 a GPU) at 3.97x one GPU, ink3d 256^3 at 3.88x, the 568 MB
  all-reduce in 74 ms against the old per-gradient ring's 475. Details:
  [docs/internals.md](docs/internals.md#data-parallel-nwc_devices).
- **Profile**: `NWC_PROFILE=1` times every kernel and prints, per kernel, DRAM bytes, MACs, and its roofline floor
  (max of bytes / bandwidth and MACs / tensor rate) and measured / floor. Clock and bandwidth are measured once per
  device, not taken from the driver (WSL reports the base clock), and cached in `<cache>/tune/dev-*`.
- **Perf sanitizer**: `NWC_PERFLINT=1` profiles the run and, at exit, lists every place nwc took a slower path than its
  best, ranked by the time it is estimated to cost: a conv's channels padded, a direct conv staging a row-major operand
  or recomputing an expression, an elementwise map not fused into its conv's epilogue (and why), a layout-only copy, a
  GEMM on FMA or loading a float at a time, an MX site running as bf16, a kernel at its default schedule, and any kernel
  above 2x its floor with no known reason. Each names the kernel, the net op (with the nearest named parameter) and the
  fix. mcc's own remarks (`MCC_PERF_REMARKS`, microc 467f8c4 on: kernels compiled in the run, so a fresh `NWC_CACHE` to
  see them all) join the same list.
  `build/nwc explain <net> [infer|train]` runs a net that way and keeps the remarks (`-o file`); `build/nwc explain --diff A B`
  compares two runs kernel by kernel (docs/internals.md, Remarks).
- **Regression check**: `scripts/perfcheck.sh [-n RUNS] [-t PCT] [--update]` (GPU) runs convbench (P=64, C=16/64, bf16 and
  fp8, fwd / dgrad / wgrad) and tinyconv, keeps the minimum of RUNS (3), and exits 1 if any is over PCT % (10) slower than
  `docs/perf-baseline.txt`. Update the baseline on an idle GPU with a warm cache; a shared GPU inflates times, so rerun before believing a failure.

Where it stands (RTX 5080 laptop, WSL2, untuned heuristic schedules): the 30 Vesuvius nets take 2-4x their roofline
floor per step in the median (ultra U-Net 1.4x; the worst are attention / small-batch GEMM nets and ssl_heads inference,
5-28x), reaching 5-30 TFLOP/s. Direct convs at 128^3 x 64 channels run 7-10 TFLOP/s (bf16 10) against a 25 TFLOP/s bf16 peak.
The tuner and search take minutes per net the first time and can give 20-30% on top (ufsm_tiny: 118 -> 86 ms). Tables and per-kernel losses:
[docs/netperf.md](docs/netperf.md) (nets step by step, vs ufsm), [docs/convbench.md](docs/convbench.md) (conv kernels vs ufsm),
[docs/nets.md](docs/nets.md) (the networks, their sizes and precisions). Mechanics, schedules, experiments: [docs/internals.md](docs/internals.md).

## Multi-node training

Several machines train one net through a coordinator, nodes joining and leaving at any time (spot GPUs, mixed models,
WAN or LAN); our own TCP transport, no NCCL. Design, protocol and measurements: [docs/multinode.md](docs/multinode.md).

    build/nwc coord 0.0.0.0:29400 state/                 # the coordinator (rendezvous, collectives hub, job queue)
    NWC_NET=coordhost:29400 NWC_NET_MODE=diloco build/examples/nets/ufsm_tiny train 1000    # on each node
    build/nwc launch local:2 pod:mypod user@host:1:0 -- build/examples/nets/ufsm_tiny train 1000   # or all at once

`nwc launch` (`scripts/launch.sh`) starts the coordinator and a worker per `local|[user@]host|pod:NAME[:devices[:gpus[:dir]]]`
through `ssh -R` tunnels (only ssh needs to be reachable). Modes: `sync` (data parallel every step: each gradient is
sent while the backward pass goes on, compressed bf16 / fp8 with error feedback; for LANs) and `diloco` (H local steps,
then an averaged pseudo-gradient and an outer Nesterov step; adaptive rounds for mixed GPU speeds; streaming fragments
with overlap; for WANs). A killed node is dropped after `NWC_NET_GRACE`; a new or returning node fetches the weights and
optimiser state from a peer at the next sync boundary; the coordinator can restart; checkpoints are written in the
background and resumed from automatically, data order included. Programs use `include/nt_net.h` (the nets' harness does
under `NWC_NET`). Independent jobs: `nwc jobs HOST:PORT add CMD`, `nwc jobs HOST:PORT list`, `nwc work HOST:PORT` on
each machine; a lost job is queued again.

## Freezing a program

`nt_freeze_begin()` before a run's steps and `nt_freeze_write(dir, &opts)` after (`src/freeze.c`) write the compiled programs as a
directory that builds into `prog` with mcc alone: no libnwc, nothing compiled or tuned at run time (kernels, launch and arena plans,
parameters by name, and the runtime in `frozen/`). `prog run | train | volume` runs one step, training steps, or
`nt_infer_volume`'s tiling over zarr volumes; checkpoints load and save as nwc or safetensors. Frozen output equals the JIT run
(`nwc test freeze_volume freeze_train`); `build/examples/freeze infer|train <dir>` is an example. Details: docs/internals.md.

## One C file

`nt_export_c("net.c", &opts)` (`include/nt_data.h`, `src/export.c`) writes an inference step as a single C11 file for deployment:
it needs a C compiler (gcc, clang, MSVC or mcc; Linux or Windows) and nothing of nwc, mcc or CUDA's toolkit. On a GPU it needs
NVIDIA's driver, whose library it looks for when it runs.

    cc -O2 net.c -o net -lm -ldl -lpthread                       # Windows: clang -O2 net.c -o net.exe, or cl /O2 /std:c11 /arch:AVX2 net.c
    ./net run --weights net.safetensors --in x=x.raw --out y=y.raw [--device auto|gpu|gpu:1|cpu|cpu:8] [--bench 50]

Inside: the CPU's kernels as C, the GPU's as machine code of our own assembler with the JIT's launches and memory plan, a C interface
(`net_open`, `net_run`, `net_close`, .. : the file's head describes it; `-DNET_NO_MAIN` leaves the program out). Inputs and outputs
are raw arrays, named in the step with `nt_name`. The weights are a safetensors file beside it, or with `opts.embed` in the file.
`opts.archs = "120,89,80"` writes code for several GPU generations; the file's head says which was run and which only compiled.
Any net of `examples/nets`: `NET_EXPORT=net.c build/examples/nets/papyrus infer 1 128`, with a test vector beside it. Training steps
and stochastic rounding are refused. Tests: `nwc test export_unet export_words export_program export_archs export_refused`. Details: docs/internals.md.

## Environment variables

Cache dir `<cache>` is `NWC_CACHE`, default `~/.cache/nwc`.

| variable | meaning |
|---|---|
| `NWC_BACKEND` | `ref`, `cpu` (default), `gpu` |
| `MCUDA_BACKEND` | mcuda's: `gpu` errors if no driver, `cpu` forces the emulator (set `LD_LIBRARY_PATH=/usr/lib/wsl/lib` on WSL) |
| `MCUDA_DRIVER` | mcudahw's driver: `nvrm` (default where nvrm knows the kernel driver) or `libcuda`; unset, `~/.config/mcuda/driver` (`MCUDA_DRIVER_FILE`) may hold `libcuda` for a machine whose GPUs are shared |
| `NWC_MCC` | path of the `mcc` the JIT runs (default `~/.local/mcc/mcc`) |
| `NWC_CACHE` | compile / tune / schedule cache directory; when set, mcuda's cache of the kernels' machine code (own SASS or ptxas) is `<cache>/mcudahw` unless `MCUDA_CACHE` says otherwise, so one shared directory serves both |
| `NWC_CUDA_ARCH` | mcc flag for the target, e.g. `--cuda-arch=890`; default the device's (`--cuda-arch=1200a` on an RTX 50xx) |
| `NWC_CL_GN` | `0`: a group norm's view of a conv's output (32 or more channels) keeps it row-major; default: channels-last through it (inference graphs) |
| `NWC_CL_STATS` | `0`: statistics summed in a conv's epilogue count as readers of its buffer (row-major then) |
| `NWC_CL_DOWN=0` | the map a 2^3 conv of stride 2 reads stays row-major in training (default: channels-last, for its weight gradient) |
| `NWC_CL_QST` | `0`: a map that an 8- or 4-bit store kernel reads stays row-major; default: channels-last (inference graphs) |
| `NWC_BRICK` | `0`: maps that gather take their output row by row, not in bricks of 32 x 32 x 64 |
| `NWC_CL_LOG=N` | says which reader keeps each map of N or more values row-major |
| `NWC_STAT_EPI` | `0`: the group norm's statistics of a map a conv's epilogue computes (a residual sum) are kernels of their own; default: added up there |
| `NWC_GN_SRC` | `0`: a residual sum only a group norm reads is evaluated by its mean, its variance and its map each; default: stored by its conv's epilogue (inference graphs) |
| `NWC_RES_SRC` | `0`: a residual sum read more than once is evaluated by each reader where it is large; default: stored by its conv's epilogue (inference graphs) |
| `NWC_CL_MOVE` | `0`: a map that convs read through a concat or an up-convolution's shuffle alone stays row-major; default: channels-last (inference graphs) |
| `NWC_QST_REG` | `0`: an fp8 or bf16 writer of a row-major source goes through a tile's shared memory; default: its values in registers (e4m3: not a concat's; `1`: that too) |
| `NWC_PACK_SPLIT` | `0`: a conv's sums are zeroed by the kernel that packs its weights, so both run at every step; default: apart in inference, the weights packed once |
| `NWC_EPI_ALL=1`, `NWC_GNFUSE_MX=1`, `NWC_SQ=0` | every conv writes the map after it, also where it would run Winograd; a group norm's statistics are added up in 8-bit convs too; an 8-bit input is stored once, not rounded by each conv that reads it. What `nt_store16(NT_S16_MX)` sets for a program (Studio); training nets measured slower with them |
| `NWC_GNFUSE_W8` | `0`: a conv with e4m3 weights and a 16-bit input leaves the group norm's statistics to kernels of their own |
| `NWC_KONST` | `0`: kernels that read parameters alone run at every step; default: once a version of the parameters (inference) |
| `NWC_KONST_LOG` | `1`: the kernels run once and their buffers; `2`: also why the others are not |
| `NWC_WINO48` | `0`: no 48-channel Winograd blocks |
| `NWC_WINO96` | `1` / `0`: 96 and 192 output channels of a Winograd conv in blocks of 96 or not; by default on Blackwell only |
| `NWC_BM96` | `0`: no blocks of 96 output channels in a direct conv (96, 288 ... channels), none of 128 or 96 at 1^3 in bf16 |
| `NWC_WINO_F16` | `1`: Winograd's products and their sums in f16: closer to f32 than bf16's, for nets whose values stay well inside f16's range; the default of a program in 16 bits (`nt_store16`) on Blackwell. `0`: bf16, the default on Ampere and Ada, where it is faster |
| `NWC_WINO_OUT` | `0`: Winograd convs write f32 outputs only (no bf16 stores, no epilogue map) |
| `NWC_CL_MAPS` | `0`: buffers elementwise maps read stay row-major; default (`1`): in inference graphs channels-last when convs and maps read them, a map computed again in its readers only when all of those take channels-last; `2`: training graphs too (ufsm_tiny train 73.1 -> 81.4 ms, papyrus 624 -> 614) |
| `NWC_KEEP_SOURCE=1` | keep the generated C / .cu in the cache |
| `NWC_NO_LIFT=1` | GPU maps and reductions keep their sizes as literals (default: arguments, one kernel per op pattern; docs/internals.md) |
| `NWC_KLIFT` | from how many positions on a GPU map has its sizes in its text, not as arguments (default 2^20: faster code, compiled per shape); `1`: never, `0`: always |
| `NWC_KLIST=file` | append each distinct GPU kernel of a build to file: name, kind, source bytes, arguments, description |
| `NWC_JIT_VERBOSE` | show mcuda's per-kernel compile messages |
| `NWC_JIT_PROCS` | worker processes that precompile a new module's kernels (default the usable cores less one, max 64; 1 off) |
| `NWC_JIT_TIMES` | `1`: print where compile and tune time went at exit |
| `NWC_PRECOMPILE`, `NWC_PRECOMPILE_PART` | internal: set by nwc for its precompile children |
| `NWC_THREADS` | CPU thread-pool size |
| `NT_READ_THREADS` | threads a zarr read decodes its chunks on (default the CPUs, at most 32) |
| `NT_ZARR_CACHE_MB` | an array's decoded-chunk cache (default 1024; `nt_arr_cache`) |
| `NWC_GEMM` | `f32`, `tf32`, `bf16`: GPU operand type |
| `NWC_GEMM_BF16_STORE=0` | under `NWC_GEMM=bf16` a tensor only bf16 GEMMs read is stored bf16 (the default: exact, winding train -1.2 GB stashed, speed-neutral); `0` keeps it f32 |
| `NWC_ADAMW8=1` | AdamW (at `nt_opt_init`): the moments of parameters of whole 256-element blocks as u8 log codes with an f32 scale a block (2 bytes an element instead of 8; megadv M3 192 params+states 2250 -> 1618 MB) |
| `NWC_MASTER_BF16=1` | (at `nt_opt_init`) parameters of 1024+ elements stored bf16, each step's new value stochastically rounded (M3 192 with `NWC_ADAMW8=1`: 1406 MB, the loss within 0.01 of f32 over 120 steps) |
| `NWC_TOK_SITES=1` | a transformer's saved token tensors (`nt_act_store`: megadv's ViT LN, qkv, attention, fc1 outputs) become precision sites |
| `NWC_ATTN_SAVE=1` | a bf16 attention's output and log-sum-exp kept bf16 for its readers and backward, not f32 (M3 224: -234 MB live, +1.4% step) |
| `NWC_ACT` | `f32`, `bf16`, `fp8`, `mx4`: conv operand storage |
| `NWC_ACT_SR=1` | stochastic rounding of gradients in `NWC_ACT` formats, new uniforms each step (`NWC_SR_STEP=0`: the same each step) |
| `NWC_STORE_BF16_FEW=1` | under `NWC_STORE_BF16`, fields of 1 to 3 channels are stored bf16 too; by default they stay f32, in whatever shape the loss brings them to (a phase or directions, whose neighbours are subtracted) |
| `NWC_STORE_BF16_ATTN=0` | under `NWC_STORE_BF16`, the queries, keys and values of a bf16 attention stay f32 (default: stored bf16, as its tiles hold them) |
| `NWC_ACT_FEW=0` | fp8 / mx4 tensors of 1 to 3 channels (a net's input volume) in their format too; by default `NWC_ACT` keeps them bf16, whose two bytes a voxel one channel takes in fp8 anyway |
| `NWC_ACT_AT=in` | round low-precision operands at each consumer instead of at the producer (default) |
| `NWC_WG_MX` | `0`: the 3^3 conv weight gradient under `NWC_ACT=mx4` / `fp8` stays bf16 (default: block-scaled mma on sm_120a; `1` everywhere, the reference emulating it) |
| `NWC_RELU_MASK=f32` | `NWC_ACT`: a ReLU read by a conv through its stored format takes its gradient mask from its f32 input (default: from the stored copy, as ultra) |
| `NWC_NO_QEPIX=1` | GPU `NWC_GEMM=bf16`: a stored format of a function of a direct conv's output (bias, mask, ReLU) in a kernel of its own, not the conv's epilogue |
| `NWC_NO_EPI=1` | GPU `NWC_GEMM=bf16`: an elementwise function of a direct conv's output in a kernel of its own, not the conv's epilogue |
| `NWC_NS_GRAM=0` | NorMuon and Muon: every Newton-Schulz iteration in X space (bf16), a matrix at a time, none in the Gram space (f32, all matrices of a step batched) |
| `NWC_KDUMP=1` | print each kernel with the slots it writes and reads and their nodes' ops |
| `NWC_NO_QSUM=1` | `NWC_ACT`: a gradient's channel sums (bias) in their own kernel, not in its stored format's writer |
| `NWC_QSUM_ATOMIC=1`, `NWC_DW_ATOMIC=1`, `NWC_WG_ATOMIC=1` | GPU: the stored format's channel sums, the depthwise weight gradient, the chunked direct-conv weight gradient added atomically (default: per-tile / per-chunk partials summed in order, the same bit for bit every run) |
| `NWC_PREC` | `auto` (the GPU's default: the precision table, else rules), `search` (per-tensor precision search; `auto` instead, and a line that says so, where its f32 calibration does not fit the GPU), `f32` / `off` |
| `NWC_PREC_TABLE` | `none`: no table, the rules alone; else a precision table file read before `src/prectab.inc` (lines `name mode signature sites choice [@device]`: `@device`, the GPU's `nwc_dev_key`, for that GPU only, over a line naming none) |
| `NWC_PREC_K` | the A/B's bound anchored to bf16: a candidate may deviate up to max(`NWC_PREC_TOL`, K x the bf16 candidate's deviation) (default 10; 0: `NWC_PREC_TOL` alone) |
| `NWC_PREC_PICK` | `bits` (default): the cheapest passing candidate (post-norm-only ones over bf16 only when 3% faster); `time`: the fastest passing |
| `NWC_PREC_CONFIRM`, `NWC_PREC_MARGIN` | the choice timed against the bf16 baseline (no site low, bf16 GEMM operands) alternately, 3 rounds; kept only when 3% faster, else the baseline |
| `NWC_PREC_ALL=1`, `NWC_PREC_EST=1` | the search A/Bs every candidate; estimates each site's error under better MX scales and a block Hadamard rotation |
| `NET_PRETRAIN=n` | examples/nets inference: n f32 training steps on a learnable target first (trained weights for NWC_PREC's A/B) |
| `NWC_PREC_PERTURB=0` | the search's second f32 reference run starts from the same parameters, not bf16-rounded ones |
| `NWC_PREC_BUDGET`, `NWC_PREC_TOL`, `NWC_PREC_STEPS` | the prune's relative RMS error bound (0.2), the A/B's loss tolerance (0.01), its steps (8) |
| `NWC_PREC_VERBOSE=1`, `NWC_PREC_CACHE=0` | report the search; search again |
| `NWC_JOINT`, `NWC_JOINT_DIMS`, `NWC_JOINT_TOPK`, `NWC_JOINT_MS` | joint search: on / off (where its f32 programs do not fit the GPU the run says so and goes on without it, about 1.4 % a step slower on mega2); dimensions (`gps`); candidates timed (4); time bound (300000 ms) |
| `NWC_JOINT_VERBOSE=1`, `NWC_JOINT_CACHE=0`, `NWC_JOINT_KT` | report; search again; the measured kernel-time table (default in `<cache>/tune`) |
| `NWC_GRAPHOPT_COST=measured` | graphopt's lowered cost from the joint search's measured-time model |
| `NWC_PREC_FORCE=<pattern>` | the sites' formats, cyclic: `f` `b` `8` `4` (tests) |
| `NWC_EMU_HAD=1\|bwd\|wgrad`, `NWC_EMU_HADN=16`, `NWC_EMU_SR=1`, `NWC_EMU_W2D=1` | emulated 4-bit GEMM sites (letters `m` mx4, `v` nvfp4 in an `NWC_PREC_SET`; the GEMM runs bf16, so for accuracy tests, not speed): Hadamard rotation, its 16-point form, stochastic rounding of gradient operands, one weight scale a 16 x 16 tile |
| `NWC_GEMM_MX=8\|4\|n\|x\|y\|e\|f\|g` | every GEMM on the block-scaled mma at that choice (the GEMM sites' letters: `n` nvfp4, e2m1 with an e4m3 scale a 16 and a per-tensor f32 scale on kind::mxf4nvf4), whatever the sites say (an A/B; tests) |
| `NWC_GEMM_F4P=0` | an e2m1 GEMM as e4m3 codes on the e4m3 mma, not packed on kind::mxf4 |
| `NWC_GEMM_QS=n` | the block-scaled GEMM's ring stages (default 4, 3 where 4 do not fit the shared memory) |
| `NWC_GEMM_QA=1` | a block-scaled GEMM's A stored e4m3 / e2m1 by its producer, read by the ring as it lies (no rounding pass over A; opt-in, not faster yet) |
| `NWC_GEMM_QA_WG=1` | with `NWC_GEMM_QA=1`, the weight gradient reads that stored copy (X rounded twice: a numerics choice) |
| `NWC_GEMM_PAIR_MX=0` | block-scaled GEMM sites without the SwiGLU's paired epilogue (default on) |
| `NWC_GEMM_SPLIT_MX=1` | block-scaled GEMM sites with the gate backward's split epilogue (default off: slower than the map) |
| `NWC_PREC_SET=file` | an A/B over auto's or the search's choice: lines `text formats`, the sites whose net op contains `text` (`*` all, `@name` the site of that name, `~text` the sites whose name contains `text` (`~act:conv:` every conv output's), `#i-j` by index, only after the dump's `index N <hex>` line when this graph's first N sites match it) take `formats`, 5 of `f b 8 4 .` (a GEMM site also `n` nvfp4 and the mixed `x y e f g`) for act, grad, staged act, staged grad, weight (`.` keeps); the heads kept. In the run's first graph a line naming no site fails the run (`?text`: optional) |
| `NWC_PREC_GROUPS=8` / `4` | `NWC_PREC=search`: the choice refined by groups of sites (a region of the net at one resolution) at fp8 / mx4, admitted greedily, the most time saved first, while the A/B stays within the bound (opt-in; its own cache key) |
| `NWC_PREC_SITES=file` | writes the sites, a line each: index, kind, format, voxels, net op, `key=` its name (kind, op, shape, nearest parameter, a GEMM's pass: stable across knobs; the input to `NWC_PREC_SET`), every graph of the run under a header with its signatures and site count (a table line's key) and its `index N <hex>` line |
| `NWC_PREC_STRICT=1` | fail the run (exit 3) when a net with calibrated precision table lines compiles a graph none of them matches, or a line of it matched no graph; without it, a warning naming the graph and the nearest line (the gate's acc:winding sets it) |
| `NWC_NO_GEMM` | f32 convs / matmuls not lowered to the GEMM kernel (tests) |
| `NWC_NO_DCONV=1` | GPU: implicit GEMM instead of the direct conv |
| `NWC_NO_DCONV_STRIDE=1`, `NWC_CONV2D_GEMM=1`, `NWC_NO_DW=1`, `NWC_DW_GEMM=1` | GPU: stride-2 convs, 2D convs, depthwise convs on the GEMM / plain maps |
| `NWC_DCONV_MINTILES=n` | GPU: forward / data-gradient convs of fewer voxel x channel tiles take the GEMM (default 8; `NWC_DCONV_ANY=1`: never); a tile is 256 voxels x 64 channels, 64 x 32 in a flat 3^2 conv |
| `NWC_EPI_WHOLE=0` | GPU: a forward conv's stores and statistics test every voxel and channel against the output's bounds and load a norm's scale and shift a value, as before (default: only the tests its tiles need; the same bytes) |
| `NWC_DGRAD_PATCH=0` | the data gradient of a 3D conv that cuts its input into patches (kernel = stride, no pad) as a kernel a place of the patch, as before (default on the GPU: one 1^3 conv onto all of them; `1`: on the CPU too) |
| `NWC_CONV_SW=0`, `=1` | a bf16 3D conv with 8 output channels or fewer as one with 16, half the rows of its products empty (default: 16 voxels a product by 8 channels, half as many products); `1`: so only where nothing is computed in the conv's epilogue |
| `NWC_CONV_KQ_STR=0` | a strided bf16 3D conv of 8 or 24 input channels pads its products' depth with zeros (default: the taps' channels side by side in it, as without a stride) |
| `NWC_CONV_SW24=0` | a bf16 3D conv with 17 to 24 output channels as one with 32 (default: 16 voxels a product by 8 channels, three products for four; the same bits) |
| `NWC_WG_TZ=4` | a bf16 conv weight gradient in tiles of 4 planes at every depth (default: of 1 or 2 where the map is 2, 3, 5 or 6 planes deep and has 256 input channels or fewer) |
| `NWC_WG_BAL=0` | a bf16 3^3 conv weight gradient's products split over 9 warps, one a row of taps (default: one a pair of channel tiles and plane of taps, 12 to 24 warps, and blocks of exactly 24 input channels where there are 24) |
| `NWC_WG_ROW=0` | its operands from row-major maps staged a value at a time (default: a row of 8 to 10 voxels at a time, 16 bytes a load) |
| `NWC_WG_SWAP=0` | a bf16 conv weight gradient with the output's channels always the products' 16 rows (default: the input's, where that takes fewer products a tap, as at 16 -> 8 channels) |
| `NWC_IN_OVERLAP=0` | inputs of 1 MB and more go up after the step in flight (default: while it runs, into a second copy on the device; where that finds no room, as with 0) |
| `NWC_IN_TAIL=0` | under a plan that moves maps to host memory too the next inputs go into second copies (default: into a part of the arena that the last kernels of the step in flight leave free) |
| `NWC_STAGE_POS=0` | a bf16 3D conv of at most 32 input channels that reads a concatenation of expressions: staged a pair of channels a thread, as before (default: a position with all its channels, their expressions folded and what they share loaded once) |
| `NWC_CHRED_ND=1` | sums to outputs along several axes ([batch][channels]) of a row-major operand by a block all the outputs too, as before (`0`: never; default: a block an output there, each reading its own run) |
| `NWC_QST_RUNS=0` | GPU: a joined (concat) map's block-code writer branches at every channel, as before (default: once a run of blocks, where the pieces are whole blocks; the same bytes) |
| `NWC_GEMM_CLDIR=0` | the GEMMs of 1^3 and patch convs' weight gradients read operands stored bf16 channels-last value by value (`=1`: only the patches'); default: 16 bytes a copy, the same bits |
| `NWC_GEMM_PIPE=0`, `NWC_GEMM_ORD=0`, `NWC_NO_BFOLD=1`, `NWC_TINY_GEMM=1` | GPU GEMM: no software pipeline, A along k / B along n, no batch folding, tiny matmuls and 1x1 convs' weight gradients to one channel as GEMMs (`0`: those weight gradients to any few channels as sums) |
| `NWC_NO_MAP_UNROLL=1`, `NWC_NO_TMAP=1`, `NWC_TMAP_MIX=0`, `NWC_QST_WIDE=0`, `NWC_QST_LAZY=0`, `NWC_QST_PACK=0`, `NWC_QST_MINB=n`, `NWC_NO_WARPRED=1`, `NWC_NO_COLRED=1`, `NWC_MAP_I64=1` | GPU maps: no 4-a-thread unroll, tiled transpose, tiled transpose of a map whose operands are in mixed layouts, a bf16 writer of 4-channel blocks 8 blocks a tile, its selects as branches, any writer's codes one a store (default 4 or 2), its blocks an SM asked (default 4), warp / column reductions, 32-bit indices |
| `NWC_OUT_WHOLE=1` | GPU: outputs over 32 MB download in one copy in the step, not in pieces after it |
| `NWC_NO_SPARSE=1` | GPU: block-masked convs (`nt_sparse_begin`) computed in full, no tiles skipped |
| `NWC_NO_CL=1` | GPU: row-major buffers instead of channels-last |
| `NWC_NO_GNFUSE=1` | GPU: group-norm sums as their own reductions, not in the conv epilogue |
| `NWC_NO_MXMMA=1` | GPU: bf16 mma on decoded fp8 / mx4 input instead of block-scaled mma |
| `NWC_NO_RECOMP=1` | elementwise nodes with several users stored, not recomputed in each (schedule bit `SC_STORE`) |
| `NWC_NO_MULTI=1` | no multi-output maps (an AdamW update three kernels a parameter) |
| `NWC_SINK_GATHER=0`, `NWC_ABSORB_ONCE=1`, `NWC_STORE_U8=0`, `NWC_RECOMP_DRY=0` | a program that samples and noises pictures: a gather's indices stored, not computed in its kernel; one pass of the folding into later kernels; a computed value cast to bytes and read by several recomputed in each, not stored; an expression of small tensors only (a random field) recomputed up to 48 nodes, not 96 |
| `NWC_ATTN` | `0`: attention as its composite ops; `1`: the fused node on any backend (default: GPU with `NWC_GEMM=bf16`, or any precision from 2^24 scores up, 2^26 past head dim 96: f32 tiled FMA forward and backward) |
| `NWC_ATTN_FP8` | GPU: the fp8 (e4m3, block-scaled mma) flash-attention forward, default under `NWC_ACT=fp8` (`0`: bf16; `1`: fp8 even for small ones) |
| `NWC_ATTN_F16` | `1`: the bf16 flash-attention forward's products and their sums in f16 (`q k`, `P v`): faster where a card's f16 mma keeps f16 sums (1.8 times bf16's rate on sm_89 and sm_120) and its output closer to f32, for nets whose values stay well inside f16's range; the backward is bf16's |
| `NWC_ATTN_PF` | GPU bf16 flash-attention forward: `0` stages each key tile after the previous one's products (default: the next tile's k and v loaded into registers during this one's, ptxas 947 -> 908 ms a winding cube) |
| `NWC_ATTN_SIMT` | GPU f32 fused attention: `0` the scalar kernels (a thread a row), `fwd` the tiled forward with the scalar backward; `NWC_ATTN_SIMT_W=32\|64` the backward's walked tile, `NWC_ATTN_SIMT_U` its products' unroll (default 4) |
| `NWC_MXF4=0` | GPU: an mx4 conv input widened to e4m3 onto the fp8 block-scaled mma (weights e4m3) instead of the fp4 `kind::mxf4` mma |
| `NWC_NO_SPMMA=1` | GPU: sparse conv weights (`nt_sparse24` / `24t` / `48p`) on the dense mma instead of the sparse one |
| `NWC_UP_FUSE=1` | `nt_upsample_linear` x2 as slices / pads / arithmetic instead of a matmul per axis |
| `NWC_TUNE` | `0`: heuristic tiles, no on-device tuning; `gemm`: GEMMs tuned, convs not; `cached`: picks from the cache only, the heuristic elsewhere (no tuning); `fresh`: everything tuned and searched again, cached picks and schedules ignored. Picks are keyed by the kernel, the device and the compiler (mcc's bytes), so a cache shared across versions never applies a stale one |
| `NWC_TUNE_VERBOSE=1` | report the tuner (GEMMs: the pick against the heuristic's tile and time) |
| `NWC_ARCH_TILES=0` | sm_120's shapes for the bf16 weight gradient on Ada too (docs/internals.md, "Tuning on Ada and Ampere") |
| `NWC_DCV=d0,..,d8` | force a direct-conv variant on every conv (tests; d8 1 direct, 2 Winograd) |
| `NWC_NORM_BWD` | `0`: a group norm's gradient by autodiff's chain of sums; `1` (default): in closed form, from the same two sums a channel where groups are channels, else the sums by channel (scale, shift) and by group apart; `2`: from two sums a channel for any groups: faster, but the memory planner has fewer buffers to recompute under a tight budget |
| `NWC_CONV_FLAT` | `0`: flat convs of many input channels (3^2 from 256, on small maps from 128; 1^2 on small maps from 384) run as others do (default: smaller blocks, the next chunk staged while one is multiplied; docs/internals.md) |
| `NWC_WG_GSTORE` | a direct bf16 weight gradient's output gradient stored once in bf16 where its expression reads two maps or more (default; with 8 to 16 input channels only where one of them has no stored format); `1`: only where it is made of stored formats; `0`: never, staged again for every 16 input channels; `2`: also where `NWC_STORE_BF16` has those maps in bf16 already |
| `NWC_WG_XSTORE` | `0`: a direct bf16 weight gradient of more than 32 output channels stages its input's expression for every block of 32 of them; default: stored once in bf16 (not with formats per site or `NWC_ACT`) |
| `NWC_VSTAT_WINO=1` | a channel norm's statistics summed in the conv's epilogue even where that takes the conv from Winograd to the direct kernel (default: there a kernel of their own) |
| `NWC_WINO` | `0`: no Winograd convs (nor in the tuner); `1`: Winograd for every eligible conv by default |
| `NWC_SEARCH` | `0` off, `1` on for any step (default: steps of 1 GFLOP or more); `cached`: a cached schedule or schedule 0, no search |
| `NWC_SEARCH_MS` | schedule search time bound (default 30000) |
| `NWC_SEARCH_VERBOSE=1` | report the search |
| `NWC_SCHED=<bits>` | force a schedule |
| `NWC_GRAPH=0` | no CUDA-graph replay |
| `NWC_SASS` | the GPU kernels' machine code. Default `own`: mcc's own SASS assembler everywhere (tests, examples, netbench, training), each kernel made once (microc `PX_FAST=1`: about ptxas's compile time; with `PX_TRIES=1` in the environment the large ones are also made in four other ways and the cheapest by a static count is kept: for training that runs for hours, docs/netperf.md); `full`: own with its tries for faster code (25-250x the compile time); a kernel it refuses, or a GPU it has none for (only sm_120 has one), goes to the driver's ptxas, each such fallback logged on stderr and as a line (kernel, sm, reason) in `MCUDA_SASS_FALLBACKS` (default `<NWC_CACHE>/sass-fallbacks.log`). `ptxas` (or `driver`): NVIDIA's ptxas, the reference (integration runs set it). `auto`: per kernel the fastest of ptxas, own and own superoptimised at its first launch; `super`: own superoptimised always. netbench prints which ran: compare like with like |
| `NWC_HOSTTIME=1` | print where a step's host time goes |
| `NWC_PROFILE=1` | per-kernel time, bytes, MACs, roofline at exit |
| `NWC_PROFILE=min` | per-kernel fastest run (a shared GPU) |
| `NWC_PROFILE_PARTS=1` | a kernel with a pre-pass or finish (GEMM split-K, block-scaled rounding): each part's device time per launch on stderr |
| `NWC_PROFILE_TOP=n` | kernels listed (default 25) |
| `NWC_PROFILE_OPS=MS` | with `NWC_PROFILE=1`: the kernels under MS ms a run, summed by kind and net op (what the many small kernels cost together) |
| `MCUDA_PROF=phase` (+ `NWC_GRAPH=0`, `MCUDA_PROF_OUT=/abs/file`) | mcuda's own-stack cycle probes, any NVIDIA GPU, no counters: mean `%clock64` cycles a warp before the first `mma.` (`MCUDA_PROF_MARK`), across the MMAs, and after (the epilogue), one `mcuda-phase` line a kernel; own SASS and ptxas get the same probes (mcc >= 4466f5a) |
| `NWC_PERFLINT=1` | perf sanitizer: slower paths taken, ranked by estimated ms lost, with fixes (`NWC_PERFLINT_TOP=n`, default 40) |
| `NWC_REMARKS=path` | the remarks machine-readable (nwc-remark v1, nwc-kernel v1; `1`: stderr) |
| `NWC_EXPLAIN=1` | as `nwc explain`: the per-kernel report with every layer's decisions |
| `NWC_INF_MAT=n` | inference graphs: a direct conv of n or more out channels (default 32) reads its operand from a buffer an elementwise kernel writes (0: staged) |
| `NWC_PEAK_CLOCK_MHZ`, `NWC_PEAK_GBS` | override the measured clock / bandwidth |
| `NWC_DEVICES=n` | data-parallel replicas (default 1), replica r on GPU r mod the device count |
| `NWC_DP_ALGO` | data parallel all-reduce: `bucket` (default: bucketed, a host thread per replica) or `ring` (per gradient, one thread) |
| `NWC_DP_BUCKET_MB` | data parallel: the largest bucket of gradients all-reduced at once (32) |
| `NWC_DP_P2P=0` | replicas' copies staged through host memory even where peer access works |
| `NWC_DP_SAMEDEV=1` | every replica on GPU 0 (tests) |
| `NWC_DP_PROFILE=1` | data parallel: device time, all-reduce time and the compute stall it causes, at exit (`NWC_DP_VERBOSE=1`: the buckets) |
| `NWC_VRAM` | device-memory budget for planning and tiled inference, e.g. `6G` (`0`: none); unset: the GPU's free memory less `NWC_VRAM_RESERVE` |
| `NWC_VRAM_RESERVE` | GPU memory the automatic budget leaves out of the plan (context, modules, graphs, tuner scratch; default max(512 MB, 4% of the device)) |
| `NWC_PLAN` | `recompute`, `offload` or `compress`: allow one remedy only |
| `NWC_PLAN_VERBOSE=1` | report the memory plan (`5`: each mix's, and under a budget the large buffers that are made again or moved, and what is live at the peak) |
| `NWC_PLAN_IN8=0` | hold an 8-bit input (a scan's cube) in the arena for the whole program, as before 2026-12-31, not until its last reader |
| `NWC_PLAN_CHECK=1` | (debugging) check the rewritten step: every second version (a recompute's or an upload's) made before a kernel reads it; with `NWC_PLAN_WHO=b` a slot's origin, transfers, writers (and their buffers' versions), readers and the buffers packed into its memory; `NWC_PLAN_WHO=k<i>` kernel i's buffers. `NWC_NANWATCH=b` (with `NWC_NANCHECK=1 NWC_GRAPH=0`): the kernels before which slot b's count of non-finite values changes (`h<b>`: its hash), and which poisoned buffers share its memory |
| `NWC_MEM_REPORT=1` | what the step's memory holds at its live peak, by role (stashed, working, workspaces, gradients, optimiser results), format and module, before and after the plan |
| `NWC_MEM_WINDOW=0` | the planner recomputes single buffers only, not windows of the forward (every stashed buffer a stretch of 6, 24 or 96 kernels writes, recomputed together: checkpointing); `only`: windows alone (tests) |
| `NWC_MEM_CHOOSE=0` | the first remedy mix that fits (every remedy, then offload alone), not the cheapest of several (every remedy, recompute alone, single buffers, offload alone; estimated time) |
| `NWC_MEM_COMPRESS=bf16` | the planner may hold a stashed f32 buffer as a bf16 copy across its gap (lossy: every later reader, forward or backward, gets the rounded values). Unset, with low-precision activations (`NWC_ACT`), only where no exact plan fits the budget, and stderr says so; `=0`: never |
| `NWC_MEM_COMPRESS=fp8` | the same with e4m3 copies, a scale per 32 consecutive elements (a quarter of f32's bytes; the forward unchanged) |
| `NWC_MEM_OVERLAP=1` | offloads on a copy stream overlapping the kernels (GPU), joined where the copied buffer is next needed |
| `NWC_MEM_SHARE=0` | each GPU program its own arena, not one shared by the process's programs (a step and its update, evaluation, inference: one stream, one after another) |
| `NWC_MEM_SPLIT=n` | `nt_mem_split` (the chooser's micro-batches or tiles, from the last plan) returns n; nets: `NET_MICRO=n\|auto` trains the batch in n micro-batches (auto: the chooser's split), gradients accumulated |
| `NWC_MEM_OVER=0` | no map is stored over the input that its elementwise kernel is the last to read (GPU) |
| `NWC_MEM_OVER_MIN=bytes` | the smallest map stored over its input (default 1048576; the test gfuzz_over sets 1) |
| `NWC_MEM_BACK=0` | the planner takes no recomputation back where it stalls above the budget |
| `NWC_CL_BIG=1` | under a budget, a training step's map of a twelfth of it or more may lie channels-last too; by default it stays row-major, in every precision, so that the plan can store it over the map it is made from |
| `NWC_MEM_INPLACE=0` | assignments (the optimiser's new parameters and moments) kept as temporaries and copied over, not written in place |
| `NWC_MEM_SCATTER_MB` | a GPU scatter's exact-sum scratch over this (default 256) runs in chunks of targets (0: never); `NWC_MEM_SCATTER_PRE=0`: each chunk evaluates the sources itself |
| `NWC_SCATTER_SHARED=0` | every source of a GPU scatter into at most 1,024 targets its own atomics on the card's memory (default: a block of 8,192 sources adds up in shared memory first; the same bits) |
| `NWC_MEM_PACK` | arena packing orders to try, a bit each (1 biggest first, 2 size x lifetime, 4 by start, 8 longest first; default 15: all, the smallest kept), first and best fit |
| `NWC_MEM_DUMP=file` | append the arena's buffers (size start end) for packing offline |
| `NWC_NO_PLAN=1` | every buffer its own memory |
| `NWC_ARENA_FLAT=1` | no live-range sharing in the arena |
| `NWC_ARENA_VERBOSE=1` | report arena packing |
| `NWC_NET` | multi-node: the coordinator's `host:port` (unset: alone) |
| `NWC_NET_MODE` | `sync` (default) or `diloco` |
| `NWC_NET_CODEC`, `NWC_NET_EF` | collective payload `f32`, `bf16` (default), `fp8` (e4m3, a scale per 256); error feedback (1) |
| `NWC_NET_BATCH` | nets: samples a step on this node (default the net's batch x `NWC_DEVICES`); the averages are weighted by it |
| `NWC_DILOCO_H`, `NWC_DILOCO_LR`, `NWC_DILOCO_MOM` | DiLoCo: inner steps a round (50), outer Nesterov lr (0.7) and momentum (0.9) |
| `NWC_DILOCO_ADAPT` | 1 (default): a round closes when the first node has done H steps (shares follow speed) |
| `NWC_DILOCO_FRAGS`, `NWC_DILOCO_OVERLAP` | streaming DiLoCo: fragments synced staggered (1); inner steps an exchange may overlap (0) |
| `NWC_CKPT_DIR`, `NWC_CKPT_EVERY` | checkpoints (resumed from at start) and the rounds between them (100) |
| `NWC_CKPT_RAW=1` | checkpoints not compressed, written a tensor at a time: no buffer of the state's size in host memory (Windows, below its limit: see there) |
| `NWC_CKPT_ZLEVEL` | zstd level of a checkpoint (3) |
| `NWC_CKPT_PUSH=1`, `NWC_CKPT_COPY` | also send checkpoints to the coordinator; a command run on each (`%s`: its path) |
| `NWC_NET_HB`, `NWC_NET_TIMEOUT`, `NWC_NET_GRACE` | heartbeat (1 s); silence (10 s) and disconnection (3 s) before a node is gone |
| `NWC_NET_STRAGGLE` | seconds after a collective's first contribution before it completes without the late (60) |
| `NWC_NET_SETTLE` | coordinator: seconds after its start it holds contributions back while workers reconnect (3) |
| `NWC_NET_MIN` | workers starting together wait for this many (1) |
| `NWC_NET_NAME`, `NWC_NET_SLOT` | a worker's name; the slot (data share) it asks for |
| `NWC_NET_SEED`, `NWC_NET_SLOTS` | data order seed; lease slots, at least the number of nodes (16) |
| `NWC_NET_CHUNK` | floats a collective chunk (262144) |
| `NWC_NET_ZSTD`, `NWC_NET_LZ4=1` | compress frames (zstd level, or lz4) |
| `NWC_NET_CHAOS` | fault injection: `drop=p,delay=ms,corrupt=p,kill=p,seed=n` |
| `NWC_NET_VERBOSE=1` | a line a round |
| `NWC_WORK_DIR` | `nwc work`: where job logs go |
| `NET_LOSS_LOG` | nets: step, samples, loss, group loss, seconds a line |
| `NET_LR`, `NET_OPT` | nets under NWC_NET: the inner optimiser's lr, `muon` for (Nor)Muon instead of AdamW |
| `NET_EXPORT`, `NET_EXPORT_ARCHS`, `NET_EXPORT_TARGETS`, `NET_EXPORT_EMBED`, `NET_EXPORT_PTX` | `examples/nets infer`: write the net as one C file (`NET_EXPORT=net.c`) for these GPUs (`120,89`), for `cpu` or `gpu` alone, with its weights inside (1), with PTX too (1) |
| `NWC_EXPORT_CC` | the export tests: a further C compiler to build with |
| `NET_DRY`, `NET_VERBOSE` | `examples/nets`: build the graph and stop; print each step's time and loss |
| `NETBENCH_TIMEOUT` | netbench: seconds a run may take (default 2400); `TMPDIR` for its scratch |

## Repo layout

| path | what |
|---|---|
| `include/nt.h`, `include/nt_data.h` | the API; data, sampler, whole-volume inference |
| `src/graph.c`, `src/grad.c`, `src/ref.c` | nodes, shape rules, builders, steps; autodiff; reference interpreter |
| `src/lower.c`, `src/expr.c`, `src/emit.c` | lowering, hash-consed scalar expressions, C / CUDA emitters |
| `src/conv_cu.c` | the GPU's direct convs |
| `src/jit.c`, `src/jit.h`, `src/cc.c`, `src/pool.c` | program cache, tuner, schedule search, replay; mcc compile cache; CPU thread pool |
| `src/dp.c` | data parallel: split inputs, replica runs, gradient all-reduce |
| `src/net.c`, `src/coord.c`, `src/mnode.c`, `include/nt_net.h` | multi-node: transport, coordinator, worker (docs/multinode.md) |
| `src/export.c`, `frozen/one.c` | `nt_export_c`: a net as one C file; its run time |
| `src/freeze.c`, `frozen/` | standalone programs from captured steps: writer; the runtime and main copied next to the kernels |
| `src/plan.c`, `src/tile.c` | memory planner; receptive-field analysis and tiled inference |
| `src/ckpt.c`, `src/mxq.inc` | checkpoints (nwc, safetensors); stored-format codecs |
| `src/prec.c` | the precision search (`NWC_PREC`) |
| `src/joint.c` | the joint search (`NWC_JOINT`): rewrite x precision x schedule, measured-time cost model |
| `lib/` | `nn.c` layers and norms, `attn.c`, `optim.c`, `losses.c`, `aug.c`, `data.c` (zarr, sampler), `ops.c`, `ink*.c` (the ink-sdk models, `include/nt_ink.h`); `*_test.c` tests |
| `src/*_test.c`, `lib/*_test.c` | the tests (`build/nwc test`) |
| `examples/` | `tinyconv`, `convbench`, `netbench`, `volinfer`, `ultra_train` (ultra's ink training on its real samples, [docs/ultra-compare.md](docs/ultra-compare.md)); `nets/<net>.c` the Vesuvius nets on random data (`build/examples/nets/<net> train\|infer [steps] [patch]`, or `volume` over a real volume); `sparsevol` (spatial sparsity on real volumes); `winding` (scrollprize/winding_surface_model from its PyTorch checkpoint: inference on a 192^3 cube and its joint training step, matched against PyTorch; `--discover N` finds the sheets on the host as its discover_windings_in_cube, `--full-loss` trains with the whole surface_decoder_loss); `volwarp` (a scan resampled through a stack of sheet surfaces in one chart frame into a flat stacked volume, each half gap read along its own sheet's normal ray; volcomp CT plus lossless strain / thickness / tear-flag maps; `slice` and `planes` checks; the sheet-stack tools in scripts/unroll); `inksdk` (every LimeGS/ink-sdk model with its pipeline, from the exact checkpoints: `inksdk list | run | train`, [docs/nets.md](docs/nets.md#the-limegsink-sdk-models-libinkc-includent_inkh)); `inksurf` (the same nets, and our small [ink2d](docs/nets.md#ink2d), over a whole published strip while it is fetched) |
| `scripts/perfcheck.sh` | perf regression check |
| `scripts/launch.sh` | `nwc launch`: a multi-node run over ssh / RunPod |
| `docs/` | `nets.md`, `netperf.md`, `convbench.md`, `graphopt.md`, `joint.md`, `internals.md`, `perf-baseline.txt` |
| `third_party/ultra` | fp / bf16 / MX4 helpers vendored from ultra |
| `third_party/volcomp` | volcomp.h (MIT), the scroll volumes' chunk codec, vendored from ultra |

## Dependency on microc

nwc needs microc's `mcc` (and its mcuda run time) at `~/.local/mcc/mcc`; fixes to it belong in `~/trex-deps/microc`.
Needed revisions: c8c24e9 or later (FMA intrinsics accumulate in place; the CPU microkernel runs 72 -> 131 GFLOP/s a core),
and 3b9a76e (nwc/emufix) for the direct conv's f32 kernels on the CPU run time. Workarounds nwc carries and the codegen audit
of mcc against nvcc are in [docs/internals.md](docs/internals.md#microc-notes).
Several GPUs (`NWC_DEVICES`) use only calls mcuda already had; microc branch nwc/p2p adds `cudaDeviceGetP2PAttribute` and
tests peer access, cross-device event waits and host-staged copies (`tests/cuda/multidev.cu`).
Ampere / Ada need microc branch nwc/archs: `MCUDA_ARCH` / `--cuda-arch=sm_NN`, PTX checked against the target (an instruction
the GPU lacks is a compile error naming the GPU it needs), and its own SASS backend only on sm_120 (ptxas elsewhere).
