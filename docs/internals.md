# nwc internals and experiment notes

Detail moved out of the README: how a step is compiled, the GPU kernels, schedules, precision formats, memory planning, tiled inference, and what nwc needs from microc. Numbers are from an RTX 5080 laptop under WSL2, from when each change was made.

## Compiling a step and the GPU kernels

Compiling a step: the graph is serialised to a canonical key; a step with a key seen before replays its program. A new
one is lowered (`src/lower.c`: movement ops become index arithmetic, elementwise chains fuse into their consumer,
reductions / matmul / conv are kernels), its kernels are written as C or CUDA C (`src/emit.c`) over hash-consed scalar
expressions with bounds and div/mod simplification (`src/expr.c`), compiled by mcc through the cache in `~/.cache/nwc`
(`NWC_CACHE`; `NWC_KEEP_SOURCE=1` keeps the generated source there) and loaded with dlopen or as PTX (`src/jit.c`).

GPU kernels are named by their text (`nwc_kcanon`: `q<hash>`), so one kernel is compiled once whatever program or module
holds it, and mcuda's SASS cache (keyed by the kernel's PTX) finds it again. Before hashing, the text's buffer, temporary and
loop-variable numbers (b12, t40, v3) are renumbered in order of first use (`nwc_kc_ids`), and the maps and reductions
(`emit.c`: elementwise, fused, movement, norms) take their sizes as arguments: the emitter writes each size, stride, constant
and divisor as a marker (`\001<type><hex>\002`), and the build lifts the markers into parameters `nwcP<i>` after the buffers,
their values kept with the kernel (`kern.pv`) and passed at launch. A divisor is passed as its magic number
(`nwc_udiv_magic`: x / d = (mulhi(x, m) + x) >> l for x < 2^31), so a runtime division costs what a constant one did; a
power of two as a shift or a mask (the text says only that it is one). What literals buy stays literal: divisors the fast
path does not take (floor division of a negative dividend), reduction loops of 16 or fewer (unrolled), the step of a block
reduction's loop (32-bit), and stencils (a depthwise conv's weight gradient, reductions over 64 or fewer elements: their
per-element index arithmetic folds; lifted, mednext was 16% slower). An unrolled map whose domain is its output's shape
stores at its flat index. One
kernel then serves every shape of its op pattern: ink3d's cold run compiles 410 kernels where it compiled 1829. Kernels of
2^31 elements or more, and `NWC_NO_LIFT=1`, keep their sizes as literals. So do large ones (jit.c `kc_big`: 2^20 or more among the
text's numbers; `NWC_KLIFT=1` lifts there too, `0` nowhere): a constant folds where an argument cannot, and takes no register. WSM's
last concatenation, one half of its channels upsampled and the other a skip through its norm, worked out both halves for every
channel: 688 -> 520 instructions, 60 -> 40 loads, 125 -> 46 registers, 8.84 -> 2.71 ms on an RTX 3090. There, medians of three rounds,
`NWC_KLIFT=1` -> by this rule: a WSM tile .203 -> .196 s, the cube net's step .127 -> .123, V5 4.465 -> 4.350 (96 tiles, batch 2). `0`,
every size in the text, does the same for the cube net, .195 for WSM, 4.414 for V5, .327 -> .324 for the 3D ink net's step and nothing
for the critic; on the RTX 5080 Laptop `0` against `1`: WSM .229 -> .223, V5 2.25 -> 2.21, cube .146 -> .141. A net's cold
compile takes 2 to 5 s more of 25 to 30, for as many kernels; it is across nets and shapes that a large kernel is no longer shared. GEMMs and attention keep theirs (their tiles and
loop bounds are specialised). Forward and data-gradient convs lift their batch, spatial extents, padding and tile counts
(`nwc_emit_cu_conv`): the generator emits each conv twice, the second time with a shadow geometry (the batch + 1, each axis
of more than one output 32 larger), and every number the two texts differ in becomes a marker; numbers in preprocessor
lines, shared-memory sizes, unrolled loop headers, divisors and array bounds stay literal, and a conv whose two texts differ
in structure keeps its literals. Channels, kernel size, stride, dilation, tile shape and format stay compiled in. The tuner
keys a conv by its text with the markers lifted, and shipped picks by the geometry without its spatial sizes (falling back
to the spatial one). Measured on a PRO 4500 (wind96, papyrus, ultra; 3 alternating runs each): step time flat (within
0.3%); a net's cold run compiles 2-4% fewer kernels (its convs at different resolutions differ in channels too), and the
same net at a second patch size (3/4) then compiles 16-28% fewer (wind96 253 -> 196, papyrus 165 -> 119, ultra 175 -> 147),
inference at that size after training 20 -> 2 (wind96). Weight gradients keep their literals: lifted, they ran 4-8% slower
(wind96, ufsm_tiny, papyrus, dino_train: papyrus's 48x16 256^3 weight gradient 125 -> 142 ms), which is not the tile
decode's magic division (literal again, no change); steps lost 1.5-3%. `NWC_CONV_LIFT=0` keeps every conv's literals.
`NWC_KLIST=file` appends each
distinct kernel of a build (name, kind, source bytes, arguments, description) to file.

Matmul and the convolutions (forward, data and weight gradients) are one implicit GEMM each, their operands fused
expressions read in place (no im2col buffer). CPU: packed panels and an AVX2 5x16 microkernel, split-K when the output
is small. GPU: shared-memory tiles in f32 or on the tensor cores, picked by `NWC_GEMM=f32|tf32|bf16`; each GEMM's tile
is chosen by timing the candidates on the device, once per kernel and device, kept in `<cache>/tune` (`NWC_TUNE=0`: a
heuristic instead, `NWC_TUNE_VERBOSE=1`: report). `NWC_PROFILE=1` times every kernel (on the GPU by CUDA events around its launch) and prints the totals at exit (`NWC_PROFILE=min`: each kernel's fastest run, for a shared GPU; the largest 25, `NWC_PROFILE_TOP=n`: n). Each line also carries the kernel's DRAM bytes (every slot it reads or writes once, by dtype) and multiply-adds, recorded at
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
them atomically. Of 3^3 taps in bf16 it gives a warp one pair of channel tiles and one plane of taps (`emit_wg_bal`; docs/netperf.md has the
numbers), and stages maps that lie row-major a row of voxels at a time (`wg_row_loads`). A buffer only these convs read, written by an elementwise kernel or a direct conv, is stored
channels-last with its channels padded to 4 (`NWC_NO_CL=1`: row-major): its loads go through that layout, its writer's
domain is permuted, and a conv stages a plain one 16 bytes a load. In an inference graph (no conv gradients) a buffer elementwise maps read (not
reductions) may be channels-last too, so a full-resolution chain of group norm, activation and residual add between two convs
is not transposed to row-major and back (winding's encoder 1225 -> 1180 ms a 192^3 cube, ufsm_tiny's inference 23.4 -> 22.3
ms; in training graphs ufsm_tiny's step went 74.7 -> 97.4 ms, so not there; `NWC_CL_MAPS=0`: off). In training the weight
gradient of a 2^3 conv of stride 2 takes its map channels-last (`cl_down`; bignet at 1024^3 on an RTX 5060 Ti: the 8 channels at
512^3, conv and weight gradient 34.8 -> 27.1 ms; `NWC_CL_DOWN=0`: row-major). An 8- or 4-bit store
kernel counts among those readers (`cl_qst`): it takes 32 channels of a position at once from registers, where a row-major map
goes through shared memory at 3 to 6 times its floor; such a map of more than 32 channels is padded to a multiple of 32, the
last block half full. A group norm's gradient (`grad.c`, NWC_ADD_NORMAFF) can take
everything from two sums a channel, of g and of g x^: the gradients of scale and shift over the batch, the norm's own over its group.
So it is where groups are channels; for groups of more channels only with `NWC_NORM_BWD=2` (`0`: autodiff's chain). Summed by channel and
by group separately, each of g and x is read twice: the cube net's sums over 32 channels at 96^3 1.29 -> .76 ms with it, its step
.150 -> .143 s. It is not the default because it leaves the memory planner fewer buffers to recompute (mega2's step within 12 GB:
+105 ms of recomputing for +49, within 10 GB no plan fits; plan_recompute_dgrad found it), and mega2 is no faster with it.
When a direct conv's output feeds a group norm (`lib/nn.c`:
mean x, then mean (x - mean)^2, precise when |mean| >> std), the conv's epilogue adds up the group's sums, the same bits in
every run: a thread sums its values of a channel in floats about its own first value c (x - c, (x - c)^2, their count: nothing
cancels when |mean| >> std), turns them into doubles (sums of x and x^2; plain sums stay floats), adds them with its lanes in a
fixed order into its warp's slot in shared memory (one writer a slot: plain adds; the stored-format epilogue `fwd_store_qx`
reduces a warp's 32 channels by a 31-shuffle butterfly, lane l ending with channel l, its slots in the staged tile's unused 33rd
column); the block adds its warps' slots in order and those as 128-bit fixed point (value 2^48, |sum| < 2^78) into the kernel's
own scratch slot (`kern part`, zeroed by the packing kernel; in an inference graph by a small kernel of its own, `pack_split`, so the
packing reads parameters alone and runs once), 4 32-bit digits in 4 64-bit words (integer atomics nobody waits
on: the order the blocks come in changes no bit). A one-block kernel after the conv (`k<i>_f`, conv_cu.c `stats_fin`, glaunch
`fname`) writes the output's sums, a variance's about the group's mean (as the shift c), and a tiny kernel at the variance's
place finishes sum (x - mean)^2 = S2 - 2 (mean - c) S1 + M (mean - c)^2 from them and the mean. The norm of a map the epilogue
computes, a residual block's sum, is added up the same way from the values the epilogue stores (lower.c `stat_epi`). (wf/nanfix first had the
blocks add doubles into 128-bit sums in shared memory, each warp and channel, and the last block to finish convert them: ultra's
data gradients 15.5 -> 24.4 ms; now 13.9.) The reductions get no big kernels
(`NWC_NO_GNFUSE=1`: they do). Before, the sums were float atomics about the first value any block offered (one atomicCAS):
dense inference of vesuvius_ps128 differed between runs by ~3e-4 (random data, up to 7e-3 at mean 100), the norm's tiny
reordering differences grown through the net.

Repeatability (`nwc test norm_repeat`): what a step's norms and losses hang on reduces in a fixed order on the GPU. Besides the
conv statistics above: a block reduction split over S blocks (a loss's mean, a norm's sums of a plain tensor, emit.c) writes S
partials and the last of them sums them in order; a GEMM's split-K stores each split's partials and a kernel after it
(`k<i>_f`, emit.c `emit_cu_gemm_fin`) adds them, an element a thread, in a fixed order. Two runs
of a dense inference give the same bits (vesuvius_ps128 128^3: before ~3e-4 apart). Float atomics left, all in the backward
pass or in ops that are atomic by nature: the direct conv's weight gradient over voxel chunks (conv_cu.c, `chunks > 1`, and
the block-scaled one), the depthwise conv's weight gradient (emit.c `emit_dw`), a stored format's channel sums under `NWC_ACT`
(a bias or norm affine gradient, emit.c `emit_qst`), `nt_scatter_add` with `NWC_SCATTER_ATOMIC=1` (and the gathers whose gradient it is; by default its sums are integers of 128 bits, into few
targets added up a block in shared memory first, emit.c `emit_scatter_sh`), and on the CPU
a GEMM split along K over threads (`nwc_addf`). A CPU reduction adds up in double (a group of 4e5 values of mean 1e3 lost the
mean in a float sum).

Direct-conv schedules: each kernel's plan has a variant (kern `dv`): voxel tile, warps along m, channel chunk, stages of the
shared ring (1, or 2: the next chunk / tile staged while this one computes), blocks an SM (`__launch_bounds__`, so the register
cap), warps, output channels a block, the staging batch, and for the weight gradient its channel tiles and voxel chunks (blocks
an SM the chunks aim for). Staging is unrolled and branch free: an operand is evaluated at coordinates clamped into its domain
and selected after, a batch of elements' loads in flight before their stores; the 2-stage ring spreads the next stage's pieces
between the MMA groups (plain loads, as the staging does math), and the fp8 kernel copies its codes with `cp.async` (zero
fill outside). A bf16 conv of one input chunk (32 channels at most) whose input is a concatenation of expressions is staged by position
(`fst_pos`): a thread takes a voxel with all its channels, the channel written into the expression at compile time, so the
pieces of a concatenation fold away and shared loads are made once. The weight gradient's chunks: 4 blocks an SM's worth, up
to 16 while their partial sums stay under 1 / 32 of the input's bytes (a wave's tiles dealt out among its blocks, for the
halo's sake, gained .5 % and made the f32 sums' error 3.7 times larger: left out). The bf16 product has 16 rows and 8 columns: with 8 channels on one side of a conv those are the columns
(`sw`, `wsw`). Convs of 5e8 multiply-adds or more are tuned on the device like the GEMMs: a coordinate search from the default
(every one-parameter change of the best so far, the GPU kept busy 0.3 s first when idle, 3 round-robin passes timed by CUDA
events, one run each and then the faster of two for the candidates within 10 % of the best, up to 3 rounds), kept in `<cache>/tune` per kernel source
and device. All of a program's convs are searched at once, pipelined: each candidate a module of its own (its kernel named as in
the program, the best so far found in the caches in the next round), mcc side by side, the workers compiling while the GPU
times the kernels whose candidates are ready (each candidate loaded by a one-block launch while the device runs the
kernel before; the last kernel timed run every 50 ms while none is ready, so the GPU stays clocked up), and a kernel's next
round begun as soon as it is timed; identical convs are
searched once; `NWC_TUNE=0` keeps the defaults, `NWC_DCV=d0,..,d7` forces a
variant on every conv (tests). 64^3 x 64 kernels, before -> after (ms, idle GPU): bf16 weight gradient 1.46 -> 1.16, f32
weight gradient 5.59 -> 4.21, fp8 forward / data gradient 0.65 -> 0.35 (block-scaled mma at one block an SM: at 128
registers it spills), bf16 forward 0.99 -> 0.97; f32 forward unchanged. The 2-stage ring rarely beat a single stage with two
blocks an SM (the tuner keeps it as a choice), so producer / consumer warp specialisation was not pursued.

Winograd convs (`src/conv_cu.c` `emit_fwd_wino2`, `emit_pack_wino`; bf16 only, the forward form: forward conv and data
gradient of 3^3 convs not on the block-scaled mma). F(2x2, 3x3) in y and x with the three z taps direct: per output 12
multiplies, not 27. A block owns TZ x 8 x 8 outputs (TZ x 16 columns: an output z and a 2x2 tile) and BM output channels. Per
chunk of 16 (or 32) input channels the halo is staged exactly as the direct conv stages it (the operand's fused expression
evaluated on the way), every input z-slice of it is transformed once, V = B^T d B in f32 to bf16 V[point][z][tile][channel]
in shared memory (16-byte chunks of a row swizzled for ldmatrix), and the 16 point-wise products, each summed over the 3 z
taps, are m16n8k16 mma with U = G g G^T (per z tap) as the A operand, packed by the CONVW kernel (48 taps instead of 27, the
buffer sized for either layout). A^T is folded in after every chunk: along x by the accumulator chain itself (D = A B + C:
m1 seeds both outputs, U negated at c = 3, then one add each), along y by adds into 4 sums per (co, column); the epilogue
stores the sums and adds the group-norm statistics as the direct conv's does. Variant parameters as the direct conv's
(dv[0] TZ, [2] CK, [6] BM, [1] warps along m, [5] warps, [3] stages: the next chunk's halo staged during the products, [4]
blocks an SM, [7] staging batch) plus dv[8]: 1 direct, 2 Winograd, 0 the default (Winograd at 64+ channels in and out). The
tuner times direct and Winograd as one parameter of its search, per kernel and device; `NWC_WINO=0` takes Winograd out of the
default and the tuner, `=1` makes it the default for every eligible conv; the schedule search's `SC_DIRECT` bit lowers a step
with no Winograd convs where the default would use them. A weight-gradient Winograd was not written: the forward form did
not win by enough to expect it (its products would be per tile pair, accumulated over all voxels).

Accuracy (`nwc test wino_accuracy`, random inputs, He-scaled weights, against the f64 reference): relative RMS error 4.4e-3
for the forward conv and the data gradient at 16-256 input channels, 1.9x the direct bf16 conv's 2.3e-3, flat in the channel
count (V is a sum of 4 inputs and U of 9 weights / 4, each rounded to bf16 once). A full 3D F(2,3) (4^3 tiles, 8 multiplies
an output) was written first: 2.4x the direct conv's error, and slower than the 2D form (its fold of 64 points into 8
outputs after every chunk and its 64-point transform cost more than the multiplies saved: 8.5 vs 8.0 ms below). fp8 operands
(U, V in e4m3) were not tried: V's range is the input's x4 and U's x2.25, and a 2x error at bf16 suggests e4m3 (3 mantissa
bits, the direct fp8 path's error ~1e-2) would be around 2-3e-2.

Kernel ms (`NWC_PROFILE=1`, `CONVBENCH_C=.. CONVBENCH_M=..`, convbench's batch-1 3^3 pad-1 C -> C convs, tuned, forlindesk2's
RTX 5060 Ti GPU 0, 36 SMs, bf16 26.4 TMAC/s measured peak), direct (`NWC_WINO=0`) vs the tuner's pick with Winograd eligible:

| shape | fwd direct | fwd Winograd | dgrad direct | dgrad Winograd |
|---|---|---|---|---|
| 128^3 x 16 | 1.23 | (direct kept) | 1.23 | 1.29 |
| 128^3 x 32 | 2.72 | (direct kept) | 2.73 | (direct kept) |
| 128^3 x 64 | 9.75 | 8.06 | 9.73 | 8.06 |
| 64^3 x 128 | 4.87 | 3.74 | 4.88 | 3.76 |

At 128^3 x 64 the direct conv runs at 89% of the tensor rate; Winograd's products alone would take 3.9 ms, but the kernel
spends 8: ncu (through a host harness that loads the kernel's PTX: nwc's static binaries are not instrumentable) shows the
tensor pipe 55-62% busy, stalls on the U fragments' global loads (each warp's A operand straight from L2, reused by only its
2-4 column tiles: 0.06 B per multiply-add from L2) and the phases (staging, transform, products) serialised by barriers at
1-2 blocks an SM. A double-buffered halo at TZ = 4 (one block an SM, 97 KB) did not beat two single-stage blocks. What would
help next: U staged in shared memory per point group by cp.async (96 KB a chunk at BM 64: does not fit with the halo and V),
or a producer warp group staging the halo while the others multiply.

Per-net steps (netbench, min ms, `NWC_GEMM=bf16`, untuned and no schedule search so only the default differs, same GPU),
direct only (`NWC_WINO=0`) -> the Winograd default: ufsm_tiny train 125.2 -> 122.2, infer 26.3 -> 23.9; restore 129.3 ->
127.8, 25.0 -> 25.2; wind96 297.5 -> 299.9, 59.7 -> 58.8; papyrus 1037 -> 1038, 219.2 -> 219.2; vesuvius_ps128 778.9 -> 781.4,
128.6 -> 129.6. Within noise except ufsm_tiny: these nets spend their time in convs of 32 channels or fewer, the
implicit GEMM stems and the weight gradients; vesuvius_ps128's 64+-channel convs (about 30% of its inference) run at the
direct conv's MAC floor under Winograd, but its direct convs at 64^3 and below were already near it.

A conv whose channel norm's statistics are summed in its epilogue (`find_vstats`) runs the direct kernel, for only that one can. Where the
conv would be Winograd (`vs_wino`: 48 channels or more in and out) the pass over the output that this saves costs less than Winograd wins:
bignet's training step at 1024^3 on an RTX 5060 Ti, its four 64 x 64 convs at 128^3 46.7 -> 29 ms, the step .800 -> .789 s. So the
statistics are a kernel of their own there (`NWC_VSTAT_WINO=1`: in the epilogue all the same).

A direct weight gradient stages its g once for every block of 16 input channels. Where g is an expression of two maps or more (a
norm's and an activation's backward over the next conv's data gradient) that is every map read again, a value a load, so above 16 input
channels and 2^23 values it is stored once in bf16, the rounding its mma applies anyway, and read 8 channels a load (graph.c
`nwc_wg_gexpr`; with 8 to 16 channels too, unless every map it reads has a stored format already, and under `NWC_STORE_BF16` above 16 output channels; `NWC_WG_GSTORE=1`: only where g is made of stored formats, 0: never). The cube net's 32 x 32 at 96^3, batch 2, on an RTX
3090: 4.8 -> 2.5 ms, the store .76; all its weight gradients 34.6 -> 28.6 ms with 2.0 ms of stores more, the step .131 -> .127 s. The RTX
5080 Laptop gains nothing to tell (.148 -> .147), nor does the critic on either. Under `NWC_STORE_BF16` maps of that size are bf16 as they are
and read 8 a load, and the copy is left out: a winding U-Net's step at 384^3 on the RTX 5080 Laptop takes as long without (medians 293 against 285 ms, on
the card's own clock 264 against 269) and holds a map less.

The x of such a weight gradient, where it is an expression (a norm's x^, scaled, shifted and through the activation), is worked out again for every block
of 32 output channels, and 2.3 times a voxel in each for the blocks' halos. Above 32 output channels it is stored once in bf16 as well, just before the
kernel (graph.c `nwc_wg_xexpr`, `NWC_WG_XSTORE=0`: never; not with formats per site or `NWC_ACT`, nor a map of over 1 GB): a 27 M diffusion U-Net's step
(8 x 24 x 256^2, `NWC_STORE_BF16=16`) on an RTX 5090 149.9 -> 139.2 ms, the peak of its memory unchanged, the gradients the same bits.

The weight gradient by Winograd was tried on 26 December 2026 and not taken: the transpose of the forward form, F(2x2, 3x3) in y, x, the
z taps direct, w = G^T (sum over the 2 x 2 patches of (A g A^T) (B^T x B)) G, right in every shape tested. It has 12 / 27 of the mma, but
its 48 sums a channel pair (27 direct) leave registers for blocks of 1024 pairs at most, and staging and transforming g and x for so
small a block costs what the mma saves. RTX 5080 Laptop, convbench's weight gradient, two rounds, direct against the best of seven
shapes: 64 x 64 at 128^3 11.2 to 11.4 -> 10.6 to 11.2 ms, 128 x 128 at 96^3 19.4 to 19.6 -> 19.2 to 19.6, 32 x 32 at 128^3 3.0 to
3.1 both.

The weight gradients of 1^3 convs, and of convs whose kernel is their stride (2^3, 2 x 2, a patch), are GEMMs over the voxels: small
sides, k in the hundred thousands. Their operands, stored bf16 channels-last, were read value by value, a warp's 32 loads in 32
different sectors, because the 16-byte stages (emit.c `gemm_direct`, `ld_vec`) took row-major slots alone. Since 27 December 2026
they take these too (`gemm_cldir`): [k][channel] as it lies, by cp.async, read by a transposed ldmatrix. A patch conv's input rows
are channel x place in the patch, so the 8 neighbours in memory are 8, 4 or 2 rows apart: `gemm_dview` tests every row's place,
stages the 8 as neighbours and stores each output column under the row it stands for. The same mma on the same values: the same
bits (test conv_cldir), an ink net's 60 training steps equal in every digit of loss and gradient norms. That net (max's first24 at
512^3, bf16) on the RTX 5080 Laptop: its nine largest such products 22 -> 7.5 ms a step (11
without the patches), the step, in turns, against the build of the day before (4cada20) 382 -> 343 and 393 -> 359 ms. The training
steps of 20 of the 24 nets of examples/nets looked at hold some; two timed on the same card in bf16, each run's fastest step:
hecate96 (161 kernels) 79.8 -> 75.6 and 78.3 -> 75.9 ms, mednext 713 -> 664, once. `NWC_GEMM_CLDIR=0`: as before; `=1`: without
the patches. Tried beside it and not taken: `NWC_QST_ALL=0` (that net's 8-channel writers in registers, qst_reg, 9.8 -> 8.9 ms, its
others slower: 41.2 -> 41.5 in all).

Low-precision activations: `NWC_ACT=f32|bf16|fp8|mx4` (default f32) stores every conv operand, the input and in the backward
pass the output gradient, in that format: bf16, or MX blocks of 32 channels with one ue8m0 scale each, e4m3 values (fp8) or
e2m1 (mx4). The graph gets a stored-format OP_QUANT on each operand (`nwc_act_quant`), so the reference emulates it bit for
bit (`src/mxq.inc`, the codecs both share: the ultra / ufsm scale rule, round to nearest, `NWC_ACT_SR=1` stochastic rounding
for the gradients, keyed by element and the same each step). Its writer (a QST kernel, the producer's elementwise chain fused
in) stores it channels-last, C padded to 4 (past 32 to a multiple of 32), a block per thread on the CPU and per 32 positions
x block through shared memory on the GPU; readers decode it in their loads. With `NWC_GEMM=bf16` the direct conv's forward
form (forward and data gradient) on an fp8 input runs the block-scaled `mma.m16n8k32.kind::mxf8f6f4` (sm_120a), the weights
rounded to e4m3 per 32 input channels by their packing kernel as bf16 would round them (`NWC_NO_MXMMA=1`: bf16 mma on the
decoded input; an e2m1 input is widened to e4m3 codes in staging and runs on the same mma); everything else decodes to bf16 /
f32 in staging. On the GPU the codecs are the `cvt` instructions themselves (`NWC_HW_CODEC` in `src/mxq.inc`: branch free, the
same bits as the reference's emulation).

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
mx4 219.6 -> 171.4 (ufsm: ufsm_tiny 31 ms fp8).
The weight gradient of a 3^3 stride-1 conv with 32k channels (x 32 voxels or more) runs on the block-scaled mma as ultra's
wgrad.cu does it (graph.c wg_mx, OP_CONV_BWD_WEIGHT a[6] the format, a[7] the seed; conv_cu.c emit_wgq_*): its reduction runs
over voxels, so both operands are re-blocked along x. A CONVW kernel evaluates g and x for a row (n, z, y), 64 x and 32
channels into shared memory and rounds g (stochastically under `NWC_ACT_SR`: a 16-bit uniform per value from the hash of its
block and value / 4) and the three views v_k[x] = x[x + k - 1] (nearest) to e2m1 (mx4) or e4m3 (fp8) blocks of 32 voxels,
one scale each, in the mma's fragment order. The conv (576 threads: 9 (dz, dy) taps x 2 n-halves) keeps rings of x rows (4
planes and their halo, 3 views) and g rows in shared memory (cp.async, a row ahead), runs `kind::mxf4 m16n8k64` (e4m3:
`kind::mxf8f6f4 m16n8k32`) and adds its 27 taps of 32 x 32 into the output, its units of (4 planes, a K block, rows) split
over chunks for a full wave. ref.c emulates it bit for bit (test wg_mx). convbench -g 128 64 mx4 + SR: 3.06 ms (bf16) ->
0.82 (rounding) + 0.53 (mma); ultra 128^3 on the 5060 Ti mx4 + SR 135 -> 108 ms, fp8 + SR 141 -> 120. `NWC_WG_MX=0`: off.
The data gradient (the forward form on the flipped, transposed weights, `kern bd`, profile name `dgrad` / `dgrad-ph`) on
`kind::mxf4`: an input whose padded channels are an odd number of 32-blocks (32, 96, ...) takes K 64 as two taps x 32
channels (`dplan tp`, profile `mxf4tp`, after ultra's conv.cu) instead of zero-padding half of every k64: the CONVW kernel
packs the weights by tap pair (`TU` = ceil(taps / 2)), the staging keeps 16-byte rows and one scale a position, and the
pair's two taps read their halves of the A fragment from their own shifted rows (scale_vec::2X, one scale each). Tap pairs
run 2 blocks an SM (`NWC_MXTP=0`: off; the 64-channel form stays at 1: it spills at 2). The output gradient the next data
gradient reads (the QST of where(y + b > 0, dgrad, 0), with a bias gradient's channel sums; lower.c find_dg_epi) is written
by the data-gradient conv's own epilogue (`kern qx`, conv_cu.c fwd_store_qx): the accumulators go through shared memory a
32-channel slice at a time, then a thread a voxel evaluates the mask (y read along x), rounds its block (stochastically
under `NWC_ACT_SR`, the QST kernel's keys) and stores its 16 / 32 code bytes and scale, the channel sums by warp shuffles;
the f32 gradient is never written (`NWC_NO_DGEPI=1`: off). mx_test act_quant covers stride 2 (parity phases), group norm
and the bias + ReLU form, bit exact against the reference.
tinyconv's loss at step 60 (5060 Ti): 0.1059 f32, 0.1060 fp8, 0.1075 mx4 (e2m1 on the block-scaled mma, its weights rounded
to e4m3; `NWC_ACT_SR=1` 0.1061).

Precision search (`NWC_PREC=search`, `src/prec.c`): instead of one `NWC_ACT` for the whole net, the compiler picks a format
per site: every tensor `NWC_ACT` would store (activations, gradients, the staged norm + activation operands; f32, bf16, fp8,
mx4) and every direct conv's weight operand (e2m1 on the `kind::mxf4` mma when its input is mx4, e4m3 on the block-scaled mma when its input is MX (an mx4 one widened), bf16 mma, f32 FMA). The graph
is built with a placeholder OP_QUANT at each site (`a[4]` its number, the conv's `a[4]` for a weight); at the step's end it is
rewritten in place to the choice (an f32 site is dropped, its readers read its input; a conv's `a[5]` is its weight format),
so the reference emulates any mix bit for bit (`NWC_PREC_FORCE=<pattern>`, cyclic over the sites, tests it: `prec_mixed`).
The search, once per graph key and device (kept in `<cache>/prec`, with the knobs below in the key): (1) calibration, the
all-f32 program run once on the step's own batch with a sample of every site's tensor as an extra output (batch 0, a slab
of depth slices, ~2^18 elements, whole 32-channel blocks), each format's relative RMS error by the reference's codecs, the
formats over `NWC_PREC_BUDGET` (0.2) pruned (on the nets below every tensor measures 0.0015-0.0017 bf16, 0.024-0.035 fp8,
0.094-0.152 mx4, so the prune passes everything and the A/B decides); (2) five
candidates: every site at its cheapest allowed format capped at bf16, at fp8, at fp8 with bf16-mma weights, activations
uncapped with gradients at fp8, and uncapped; each built (schedule 0, cached kernel tiles) and timed on the device against
the f32 program; (3) a training A/B: from the same parameters the f32 program and each candidate at least 3% faster than the
best so far take `NWC_PREC_STEPS` (8) optimiser steps on the batch, and pass when each output (the loss) averaged over the
last half of the steps is within `NWC_PREC_TOL` (0.01) relative of f32's (single steps' losses jitter by ~1% in Adam's
first steps). A training that does not reproduce itself (two f32 runs differ through the device's atomics; ultra's random
labels make it spike at step 6) compares the first 4, 2 or 1 steps instead, the most whose f32 runs agree within tol / 2.
The fastest passing candidate is kept (a later one must be 3% faster than the best so far; none: f32) and the parameters
restored. The steps after are as fast as `NWC_ACT` would make them: the memo is keyed by a cheap fingerprint of the step's
nodes (the graph key, ~1.5 ms on ultra, only on a miss), so the search costs ~0.3 ms of host time a step. `NWC_PREC_VERBOSE=1` prints each site's errors and choice, the candidates' times, losses and deviation;
`NWC_PREC_CACHE=0` searches again. A graph break (`nt_read`) runs in f32; with `NWC_DEVICES` > 1 only a cached choice is
used (search with one device first).

RTX PRO 4500 Blackwell (RunPod, 32 GB, sm_120), `NWC_GEMM=bf16`, netbench-style train steps (min ms of 10 after 3 warm-up;
the loss after 13 steps on random data), plain (f32 activations) -> `NWC_PREC=search` (cached choice), hand `NWC_ACT=fp8`
for reference:

| net | sites (act / grad / staged / weight) | chosen | step ms f32 -> search (fp8) | speedup | loss f32 -> search (delta) | A/B deviation | search |
|---|---|---|---|---|---|---|---|
| ufsm_tiny 96^3 B2 | 24 / 21 / 19 / 15 | fp8 everywhere, e4m3 weights | 48.37 -> 39.79 (40.60) | 1.22x | 0.6945 -> 0.6941 (-0.0004) | 1.6e-3 | 25 s |
| wind96 128^3 | 38 / 33 / 29 / 23 | fp8 everywhere, e4m3 weights | 120.07 -> 103.13 (102.62) | 1.16x | 0.6943 -> 0.6944 (+0.0001) | 3.1e-4 | 32 s |
| ultra 128^3 | 45 / 44 / 0 / 45 | fp8 everywhere, e4m3 weights | 87.15 -> 75.99 (76.50) | 1.15x | 1.0986 -> 1.1002 (+0.0016) | 8.4e-5 (4 steps) | 34 s |

Every candidate at fp8 passed the A/B; it was also the fastest in the trials (untuned, schedule 0): mx4 activations with
fp8 gradients tied on ufsm_tiny (33.9 vs 34.1 ms, not 3% faster) and were 4-13% slower on wind96 / ultra, mx4 everywhere
10-37% slower (e2m1 staging and widening cost more than the bytes save at these sizes); bf16 stored at the producers was
3-25% slower than f32 activations, fp8 with bf16-mma weights 3-18%. So on these nets the search finds what a hand `NWC_ACT=fp8` gives, by
measurement, per graph; the search itself costs 25-35 s once (plus compiling the chosen step). ultra's loss delta is its
chaotic random-label training (f32 itself jumps to 2.28 at step 6), not the format: over the 4 reproducible steps fp8 is
within 8.4e-5.

Precision by default (`NWC_PREC=auto`, prec.c's table and rules): the GPU's default with `NWC_PREC` unset. `NWC_ACT` set,
or `NWC_GEMM` f32 / tf32, is never auto. Every step runs at `NWC_GEMM=bf16` with each site's format from a table of calibrated nets (`src/prectab.inc`, version
2; `NWC_PREC_TABLE=file` is read before it). A line is `name mode signature sites choice [@device]`: a format's speed is the
device's (ift3's inference at bf16 storage and e4m3 weights: 9% faster than bf16 alone on an RTX 5060 Ti, 18% slower on an
RTX PRO 4500), so a line may name a GPU class (`nwc_dev_key`: its name and SM count, the tuner's shipped picks' key) and is then
taken on that GPU only, over a line naming none. The search's choice is never slower than the bf16 baseline (no site stored
low, bf16 weight operands): the two are timed alternately, best of 3, and the choice kept only when 3% faster. `NWC_PREC=auto`
that `NWC_ACT` or an f32 / tf32 `NWC_GEMM` overrides stores no sites (it does not search). The signature hashes the step's
graph's structure: every node's op, type, rank and inputs (by distance back), a parameter's shape, a conv's geometry, the
roots' kinds. Shapes are left out, so one entry serves the net at any patch or batch. A graph not in the table takes the
corpus's rules (prec.c `rules`): a training step stores activations (staged ones too) and runs the weights in mx4, with gradients
in fp8; an inference step keeps f32 sites on the bf16 mma; the heads (`mark_heads`) stay f32 with bf16-mma weights, the attention
bf16. Nothing is searched or timed (the rules are unchecked, so they stay conservative where a search would not).

Every site is eligible for every format the kernels run; nothing is excluded by a rule. The search tries each candidate first
with the heads at its formats, then with them protected (bits takes the first passing). The fused attention is a site (kind
weight, its k calibrated): 4 runs the fp8 flash-attention forward. A conv's weight gradient runs on the block-scaled mma
(below) when its weight site is 4 (e2m1), or 8 with an MX-stored input (e4m3), and the geometry fits (`nwc_wg_mx_ok`). The
GEMM (`OP_MATMUL`, a ViT's linear layers) is a site on sm_120 under `NWC_GEMM=bf16` (graph.c `nwc_gemm_mx_ok`), each of a
layer's three GEMMs (the forward, its data and weight gradients) separately; the NWC_PREC_SITES dump names a gradient's role
and its forward's site (`gemm=dgrad parent=i`) so a recipe can group them. `8` and `4` put both operands on the block-scaled
mma at e4m3 / e2m1 (ue8m0 per 32 along K); `x y e f g` mix the grids per operand (A the left operand: x A e4m3 B e2m1, y the
reverse, e / f A / B on the e5m2 grid, g A e5m2 B e2m1), all as e4m3 codes on the e4m3 mma (an e2m1 or e5m2 value is an
e4m3 one; under a per-32 scale e5m2's range buys nothing e4m3's does not). The operands are rounded once a GEMM (`<name>_p`,
emit.c `emit_cu_gemm_pre`) into codes [batch][rows][K] and scales [batch][K / 32][rows]; the GEMM copies k tiles of 64 code
bytes a row by cp.async into a ring of 4 stages (3 where 4 do not fit) in dynamic shared memory, tiles up to 128 x 256.
Both operands e2m1 run packed, two codes a byte, on kind::mxf4's m16n8k64. The pre-pass reads an operand laid out along its
rows (a weight gradient's X^T and dY^T, a [K][N] weight) a row a lane, coalesced; a tensor only GEMMs read is stored bf16 for
block-scaled readers too, so the pre-pass reads half the bytes (one rounding more: f32 -> bf16 -> the codes).

A checkpoint is written from one buffer (ckpt.c): the state is counted, then each tensor's bytes go straight to their places in the
byte-transposed form the frame holds, then zstd writes it out in pieces of 1 MB, to `path.part`, renamed over `path` when it is whole. It
was a buffer that doubled, a transposed copy and room for the whole frame. A state of 1.18 GB on Windows: 7.67 -> 4.58 GB
of committed memory for the program in all, 2.8-3.0 -> 2.4-2.7 s, the same file; `NWC_CKPT_RAW=1` 3.46 GB, 2.1 s. That was a trainer's
crash (2026-12-26): the save asked for memory at Windows' commit limit (README, Windows).

Checkpoints record the precision their weights were trained in (`nwc.prec.train`, in nwc's format and safetensors metadata;
`nt_prec_trained`): the format most of the training step's stored activations took under NWC_PREC, or NWC_ACT's, else the
loaded checkpoint's carried over. An untagged checkpoint, or a torch .pt, is f32. An inference search compares its candidates
against inference at that precision, not f32, so an mx4-trained net is judged against itself at mx4. The calibration's
per-site errors stay against f32 values. A table hit also seeds `<cache>/prec`, so `NWC_PREC=search` takes the calibrated choice. Where
the search's f32 calibration does not fit the device it is not run: a line says what it needed and what there is, and the rest of the run is under `auto` (f32 where
`NWC_GEMM=f32` or `NWC_ACT` rules auto out; `nwc test prec_nofit`). `NWC_PREC=f32`
(or `off`) is the old default: no sites, `NWC_ACT` / `NWC_GEMM` as set. `nwc test` sets it unless the mode says otherwise
(testmodes `auto` runs the suite at `NWC_PREC=auto`; `NWC_T_PLAIN` tests unset `NWC_ACT*` and `NWC_GEMM`).

The table comes from one calibration over examples/nets (`scripts/preccal.sh OUT NET...` on one GPU, `scripts/prectab.py OUT
[--inc]` for the report and the lines). Each net runs `NWC_PREC=search` once per mode, untuned, with every candidate A/B'd
(`NWC_PREC_ALL=1`). The choice is the cheapest passing candidate (`NWC_PREC_PICK=bits`, the search's default since; `time`
is the old fastest-passing rule): a net is judged at the fewest bits within accuracy, whatever today's kernels make of them.
Bits order: mx4 everywhere, mx4 activations with fp8 gradients, fp8, post-norm-only mx4 (the stored tensors bf16, the staged
norm + activation operands mx4), fp8 with bf16-mma weights, post-norm-only fp8, bf16. Inference is A/B'd on weights trained for
200 f32 steps (`NET_PRETRAIN`) on a learnable target (the input's sign at the output's position): random-init GroupNorm U-Nets
amplify any rounding, and random labels collapse the output to a constant. Two A/B changes came with the calibration:
- The reference's second f32 run starts from bf16-rounded parameters (`NWC_PREC_PERTURB=0`: not). The device is
  deterministic now, so f32 matched itself bit for bit, and ultra's chaotic random-label training (loss 1.099 -> 2.07 by step
  8) was compared over all 8 steps. Every format failed there, bf16 too, at 5e-2. Perturbed, the A/B compares the first 4 steps.
- The bound is anchored to bf16: a candidate passes within max(`NWC_PREC_TOL`, `NWC_PREC_K` (10) x the bf16 candidate's
  deviation), the bf16 candidate A/B'd first. How far a net's output moves under any rounding is the net's, not the
  format's: the GroupNorm U-Nets' inference moves 2.6e-3 to 4.5e-3 at bf16. Post-norm-only fp8 moves 6-9x that, fp8 14-15x
  (the formats' per-tensor error ratio, 0.0265 / 0.0017). So K = 10 admits post-norm fp8 and keeps plain fp8 out. Post-norm
  candidates store f32, more bits than bf16's storage, so bits takes them over bf16 only when 3% faster.
- `NWC_PREC_EST=1` adds per-site error estimates of two better MX quantisers: each block's scale chosen as the better of the
  codecs' ceil rule and one below it, and a 32-channel Walsh-Hadamard rotation of each block (QuaRot-style, folded into the
  conv's weights).

Accept rules for a priority net's line. The search, and `NWC_PREC_GROUPS`'s per-site group screens (`NWC_PREC_SET` over auto,
`NWC_PREC_SITES` for the sites), only nominate candidates. A line goes into `src/prectab.inc` after a check on real data
against f32, with auto (the line it replaces, or the rules) measured the same way. Every line must also save at least 5% of
kernel time (`NWC_PROFILE=min`) against auto on the same GPU (`gpurun.sh -g same:KEY`).
- Winding surface model, training: a 33-step loss curve on real data. Its mean |loss - f32's| over steps 12-32 stays within
  auto's own.
- Winding, inference: downstream sheet discovery agrees with auto's. `winding --discover --out` on real cubes, compared by
  scripts/sheetcmp.py:
  - the same sheet count;
  - max phase difference <= 0.21;
  - point-to-surface p95 <= 0.35 voxel, and >= 99% of points within 1 voxel.
- ultra, training: 500 steps on real windows (examples/ultra_train, the same windows for every arm). The loss is averaged per
  100-step block, and every block's |mean - f32's| stays within auto's own deviation from f32 in that block. Over 33 steps,
  ultra's step-to-step noise exceeds what the formats change.
- Ink, inference: `inksdk run --float --out` (the maps before the SDK's 8-bit write) on a real crop, compared by
  scripts/mapcmp.py over the pixels valid in both where either map is nonzero. Each map needs Pearson r >= 0.999 and max |dp|
  <= 0.05 against f32. On 8-bit maps, a near-constant map fails r on one LSB: reader-v3's reverse map (std 0.014) gives auto
  r 0.99897 at max |dp| 1/255. On the float maps it passes.
- No line for a net without real data (lasagna, dinovol, ufsm_tiny): synthetic screens don't count.
The gate's acc:winding runs `NWC_PREC_STRICT=1`, so a winding graph that matches no line fails.

Block-scaled fp4 (wf/lowprec2): an mx4 input (cl a multiple of 8, so a position's codes are 4-byte aligned for the copies)
runs `mma.m16n8k64.kind::mxf4.block_scale.scale_vec::2X` (e2m1 x e2m1, two ue8m0 scales a row / column for the 64-channel
chunk, bytes 0 / 1 for channels 0-31 / 32-63), where it used to be widened onto the e4m3 path. The stored nibbles and both
block scales are staged as they are (a position is the same 32 bytes as fp8's, now 64 channels), and the weights are rounded
to e2m1 per 32 input channels by their packing kernel (`emit_pack_mx4`: lane 4g + k/8 of register (k >> 5) 2 + (row >> 3),
nibble k & 7). act_quant's mx4 weights are on the e2m1 grid, so the compiled nets equal the reference exactly. convbench P=128
forward / data gradient, RTX 5080 (RunPod pod), before -> after: 16 ch 1.00 -> 0.85 ms, 32 ch 2.27 -> 1.61, 64 ch 6.30 ->
3.41 (136 TFLOP/s). The pod's driver (CUDA 13.0) reads PTX up to 9.0 and mcc writes 9.1: microc's `MCUDA_PTXDOWN=1`
rewrites the version (branch nwc/lowprec2).

Native fp8 weight gradient: not done, after measuring that it cannot pay. With its bf16 mma replaced by one integer op
(the staging, loads and stores unchanged) the weight-gradient kernel at P=128 goes 7.97 -> 6.82 ms (fp8 input, 64 ch), 2.58
-> 2.28 (32 ch), 1.08 -> 1.05 (16 ch): the mma is at most 15% of it. An e4m3 mma would save about half of that and needs
operands requantised along the voxels (x's blocks run along the channels) with a scale per channel and tile, an extra pass
through shared memory and a barrier; the kernel is bound by staging (decoding fp8 costs more than reading f32: 6.82 vs
6.65 ms with the stub).

Flash attention (`src/attn_cu.c`, OP_ATTN / OP_ATTN_BWD): with `NWC_GEMM=bf16` on the GPU (or `NWC_ATTN=1` anywhere; `=0`
off) `nt_attention` with head dims up to 128 becomes one node `nwc_attention(q, k, v, mask, causal, window)`, its output
[.., Sq, Dv + 1] (the last column the row's natural-log log-sum-exp, sliced off). Its backward is one OP_ATTN_BWD node
packing dq, dk, dv ([.., Sq D + Sk D + Sk Dv]); a mask that needs a gradient gets it through a materialised composite
(P (dO v^T - rowsum(dO o)), P from the saved log-sum-exp). The reference evaluates both nodes in double; the CPU and the
GPU under f32 below the tiled kernels' sizes run a scalar kernel (a task a query row; backward a dq row or a dk / dv row); bf16 runs the tensor-core
kernels: forward a block of 4 warps a 64-query tile, q fragments in registers, per 64-key tile k and v staged as bf16 (their
fused expressions evaluated in staging), S on m16n8k16, the mask expression evaluated per score, online softmax in base 2
(-1e30 sentinels: the JIT's fast math), P from the accumulators straight into A fragments, o / l and the log-sum-exp at
the end. Backward FA2 without atomics: key blocks (k, v in registers, walking query tiles: dV, dK) and query blocks
(walking key tiles: dQ) in one launch.

f32 attention on the GPU (`NWC_GEMM` f32 / tf32; fused from 2^24 scores, 2^26 past head dim 96): tiled FMA kernels
(`emit_fwd32`, `emit_bwd32`; `NWC_ATTN_SIMT=0` the scalar kernels, `=fwd` the scalar backward). The backward matches the
forward's tiling and is deterministic (each output element summed by one thread in a fixed order, no atomics; attn_fused
checks two runs bit for bit): key blocks own 64 keys (k, v transposed in shared memory) and walk query tiles of W (32, or 64
where two blocks fit an SM): S^T, P^T from the saved log-sum-exp, dP^T = v dO^T (a thread 4 x 4), dS^T = P^T (dP^T -
rowsum(dO o)) / sqrt D, then P and dS through shared memory into dV += P^T dO, dK += dS^T q (a thread 4 rows x its
columns: groups of 4, a float2 half group where the head dim leaves one, 48 at W 32); query blocks own 64 queries and walk
key tiles: S, P, dP, dS, dQ += dS k. 7 MACs a score-dim instead of the minimum 5 (S and dP computed by both kinds). The
products are unrolled 4 steps with each step's shared loads first; the next walked tile (q, dO, rowsum; k, v) is loaded
into registers while the current one computes. Staging everywhere (bf16 tiles too) is unrolled with every load before any
store: it had been one load at a time, two thirds of the bf16 backward's time.
Per kernel, RTX PRO 4500 (pod), 10 heads of 48, ms (x the profile's MAC floor; the backward's floor counts 5 MACs):

| tokens | f32 bwd scalar | f32 bwd tiled | f32 fwd | bf16 bwd before -> after | bf16 fwd before -> after |
|---|---|---|---|---|---|
| 1733 (winding 96^3) | 20.3 (x84) | 0.98 (x4.1) | 0.40 (x4.1) | 0.353 -> 0.259 (x2.9 -> x2.1) | 0.100 |
| 13829 (winding 192^3) | 1093 (x71) | 57 (x3.7) | 20.2 (x3.3) | 22.3 -> 14.2 (x2.9 -> x1.8) | 5.1 -> 4.3 |

At 13829 tokens the f32 backward's time without its staging is 47 ms, without the contiguous products 47 ms, its
scores and dP part 28 ms. winding f32 training at 96^3 (synthetic cube, one sheet): 626 ms a step with the scalar backward
(NWC_ATTN=1), 385 ms tiled, 421 ms as the composite (so the threshold moved from 2^26 to 2^24); 192^3 f32 training needs
38 GB and does not fit the 32 GB pod (its 10 encoder backward kernels: 10.9 s scalar, 0.57 s tiled).

The bf16 forward's products in f16 with f16 sums (`NWC_ATTN_F16=1`, off): `mma.f16.f16.f16.f16` ran 1.8 times as fast as the bf16 one
in registers on sm_120 and sm_89, and f16 keeps 3 bits more. The scores' sums over a head's dims and those of P v over a tile of 64
keys are f16, widened and added in f32; the backward is bf16's. winding's tile of 192^3 on an RTX 5080 Laptop: attention 74.2 -> 59.9
ms, the tile 5 % shorter, the output's mean error a quarter to a fifth of bf16's. Nothing is scaled: a net whose longest query row
times its longest key row, or 64 times its largest value, comes near 65504 must not use it (winding's stay 76 times under).
The same in the GEMMs was tried and not taken (2026-12-26, branch f16-gemm, deleted): mean error 7 to 9 times smaller than bf16's,
but winding's tile got slower, .225 -> .250 s with its MLPs so (.27 before their operands were stored in f16 as well; one round, three
before), and without scaling gradients of 5e-4 fall under f16's smallest normal number: up to 1.4 % off in act_quant. It would need
block scales, and to refuse training steps by itself.

fp8 attention forward (wf/fp8attn; the default under `NWC_ACT=fp8`, `NWC_ATTN_FP8=0` bf16, `=1` fp8 even where too small
to pay): both products on the block-scaled `mma.m16n8k32.kind::mxf8f6f4`, q and k e4m3 with a ue8m0 scale per row and 32
head columns, v per column and 32 keys (MX blocks along each mma's K, so the scales are the mma's own), P x 256 to e4m3
straight from the accumulators. The first version was 3x slower than bf16 (vwt 384 x 384 x 1024 heads: 2.48 ms against
0.81) because every 64-query block re-staged and re-quantised all of k and v (6 times at 384 keys) in several passes
through a bf16 scratch (a row max, a tile max by atomics, byte-wise transposes, 4 barriers a tile). Now the operands'
expressions go straight to e4m3 in one pass (a thread 8 values, the block's max by two shuffles), and at 1 byte a value
every key a block's queries see stays resident in shared memory (up to a few hundred keys at head dim 64): staged once,
the block (16 warps, 256 queries) walks its query tiles with no barrier in the key loop; longer key ranges go a 64-key
tile at a time with 8 warps. Where there are fewer 64-query tiles than 2 an SM the bf16 kernel runs. Attention forward
kernel ms a step, RTX 5080 pod, NWC_ACT=fp8, bf16 -> fp8 (first version in brackets): vwt infer 8.53 -> 4.81 (26.85),
villawind infer 12.76 -> 6.17 (15.30), dinovol infer 4.47 -> 3.68 (14.12), timesformer infer 2.10 -> 1.86 (3.43);
training at 64 voxels vwt 0.42 -> 0.44, villawind 0.57 -> 0.47, dinovol 0.24 -> 0.25, timesformer 2.12 -> 1.88. Step
ms: vwt infer 137.1 -> 134.0, villawind 157.8 -> 150.7, dinovol 211.5 -> 210.1, timesformer 74.7 -> 74.5 (training
unchanged within 1%: its backward stays bf16). The 384-key kernels reach the f32 operands' DRAM floor (0.44 ms, floor 0.47
by the roofline's count); going further needs the projections to store q / k / v as e4m3. Error against the double
reference (attn_fused test): y max 4-6e-2, mean 1e-2 of the largest value (bf16: 3e-3, 5e-4); vwt's training loss at step
60 0.3973 (bf16 attention 0.3974), timesformer 0.6931 (0.6931). The backward stays bf16 (FA2) on the forward's o and
log-sum-exp.

Nets, RTX 5080 (RunPod pod), NWC_GEMM=bf16, untuned, step min ms, flash attention before -> after (inference at the
default patch, training at 64-voxel patches):

| net | infer f32 act | infer fp8 act | train f32 act | train fp8 act |
|---|---|---|---|---|
| dinovol | 341.6 -> 239.4 | 338.7 -> 231.8 | 80.4 -> 73.6 | 88.8 -> 78.8 |
| vwt | 252.6 -> 169.5 | 243.1 -> 145.1 | 82.9 -> 73.7 | 80.7 -> 71.2 |
| villawind | 323.9 -> 170.9 | 314.4 -> 163.6 | 108.9 -> 94.7 | 108.4 -> 94.3 |
| reader_v3 (convs only) | 82.0 -> 80.7 | 77.9 -> 79.4 | 272.0 -> 272.3 | 331.6 -> 332.5 |
| dino3d (convs only) | 47.6 -> 46.6 | 40.2 -> 40.0 | 214.3 -> 217.8 | 204.7 -> 202.8 |

Schedule search (GPU, `src/jit.c` `new_prog`): beyond each kernel's tile, a step's lowering has choices (`SC_*` in `src/jit.h`):
the implicit GEMM instead of the direct conv for forward / data-gradient convs and for weight gradients, f32 FMA instead of
bf16 mma for direct convs with 8 or fewer in or out channels, a conv's operand expression materialised by an elementwise
kernel instead of recomputed in its staging, row-major instead of channels-last buffers, group-norm sums as reductions of
their own instead of in the conv epilogue. A new step of 1 GFLOP or more is lowered under candidate schedules, a coordinate
search from the default (each one-bit change of the best so far, up to 3 rounds; schedules lowering to the same program are
skipped), each built and timed on the device with the step's own inputs and parameters (its kernels write only its own
arena), with kernel tiles from the tuner's cache and defaults elsewhere; the winner is then built tuned and kept per graph
key and device in `<cache>/sched`. `NWC_SEARCH_MS` (default 30000) bounds the search, compiles included (a candidate that
would overrun is not begun; one whose roofline floor, each kernel at 1.2 x the spec bandwidth and 1.5 x the driver's clock, is
above the best's time is not built, and a candidate's timing stops at a run 1.3 x the best's); `NWC_SEARCH=0` off, `=1` on for any step; `NWC_SCHED=<bits>` forces a schedule;
`NWC_SEARCH_VERBOSE=1` reports. On the benchmarks here the default schedule won every time (bench1 64^3 x 16 / 64 channels,
tinyconv, a 2-level GN U-Net at 64^3 x 16 with stride-2 down, trilinear up and concat, 71 GFLOP a step: GEMM convs 2-3x
slower, FMA, materialised operands, row-major and unfused GN sums 3-20% slower), so steady-state times are unchanged
(U-Net 7.2 ms, bench1 64 64 17-18.7 ms, 64 16 4.2-4.9 ms, tinyconv 0.80-0.88 ms, before and after, shared GPU); the search
costs about 30 s once per new step (more while the winner's kernels are tuned the first time). A seventh bit, `SC_STORE`,
turns off the recomputation below; an eighth, `SC_DIRECT`, keeps convs whose default plan is Winograd (below) on the direct conv. Not done: the depth-to-space up-conv epilogue.

Lowering changes with it: a reshape is index arithmetic by groups of axes whose extents multiply to the same (an axis of 1 is
index 0), not a flatten and unravel of the whole shape; a pad along an axis of extent 1 reads index 0; a small function of the
indices alone (constants, aranges and elementwise / movement ops of them, 4096 elements at most) is recomputed where read
instead of getting a kernel and a buffer; a channels-last elementwise kernel whose expression reads row-major buffers of its
size at 8 or more places steps its threads along x, not the channels (kern `fast`), so those loads coalesce. `NWC_UP_FUSE=1`
makes `nt_upsample_linear` by 2 (align_corners 0) slices, pads and arithmetic instead of a matmul per axis, so the
upsample and the concat after it fuse into one elementwise kernel (27 loads an element) and its gradient into the next; on
that U-Net it measured even with the matmuls (64^3: 7.4 vs 7.2 ms, 128^3: 55-71 vs 60-62 ms, noisy), so it is not the default.

Block fusion (`src/lower.c` `recompute`, `absorb`, `stage_guard`). A node read by several kernels used to get a buffer of its
own. Now an elementwise node with several users, nothing else asking for its buffer (a GEMM operand, a gather source, a
broadcast), is recomputed in every user when what it reads through unbuffered nodes is at most its own size of large buffers
(small ones, a norm's statistics and affine or a bias, are free), in under 48 nodes, and nothing above it reads it at shifted
places (a slice or gather: a pool would evaluate it per tap). So a conv's bias, the group norm's centring and apply and the
activation after it are never stored: the next direct conv evaluates them while staging its input (forward and weight
gradient: ufsm's conv prologue), and the backward maps from the conv output and the statistics; a transposed conv's
depth-to-space is index arithmetic in its consumer the same way. The bias and activation are thus applied where the value is
read, not in the producer's epilogue (which would need the group norm's statistics before the conv finishes); the group-norm
sums stay in the conv epilogue. Second, a root (an assignment) whose every use flows through elementwise nodes of its shape
into one other elementwise kernel is computed and stored there as a further output (`kern` `xo` / `xr`, up to 8, row-major):
AdamW's two moments go into the parameter's kernel (three kernels a parameter become one, the moments not read back), as
does SGD's momentum; a buffered node all of whose uses flow into one map loses its buffer. The passes repeat until none does, and a use
as a gather's index counts (the gather reads it at its own element): a program that cuts pictures out of a volume at turned,
jittered places does it in one kernel. Values it narrows to bytes and several then read are stored as those bytes
(`narrows`), and a random field, small tensors only, is computed where it is read up to 96 nodes: a GPU does some hundred
operations in the time of four bytes' traffic. synth's windows of 512^3 at 2.4 um, RTX 5060 Ti: 66 -> 14 ms in kernels, and a
fourth of the memory (`nwc test sample_bytes`; `NWC_SINK_GATHER=0`, `NWC_ABSORB_ONCE=1`, `NWC_STORE_U8=0`, `NWC_RECOMP_DRY=0`). Every form of an elementwise GPU
map stores them: the 4x unrolled one of 2^22+ elements did not (and the tiled transpose takes none), so a weight that big
(vesuvius_ps128, fiber: 320 -> 640 3^3 convs) kept moments of whatever the arena held there: their loss went NaN at step 2
(`nwc test adamw_big`; `scripts/nancheck.sh` trains the two nets and fails on a non-finite loss; `NWC_NANCHECK=1` with
`NWC_GRAPH=0` fills each temporary with NaN before its first kernel and stops at the first kernel whose output is not finite,
`=2` prints each output's hash to compare two runs). Third, a direct conv's operand
whose expression holds 4+ slices (a stencil) or 64+ nodes is computed by an elementwise kernel first: the branch-free unrolled
staging of `NWC_UP_FUSE=1`'s 27-load trilinear upsample made a 48 -> 16 conv at 96^3 875x its floor (ufsm_tiny inference
1.5 s a step, before this change too); with the guard `NWC_UP_FUSE=1` is 118 vs 121 ms a ufsm_tiny training step but 26 vs
24 ms an inference step, so still not the default (fusing the upsample into staging needs a staging that interpolates a
half-resolution tile). `NWC_NO_RECOMP=1` / schedule `SC_STORE` and `NWC_NO_MULTI=1` turn the first two off; `nwc test
fuse_counts` checks a GN U-Net block's AdamW steps against them (equal to 1e-7, 92 -> 59 kernels on the GPU). A node read
at shifted places above is not recomputed (`rc_above`); each node above is visited once, at any depth. Until 2026-12 a way of more than 16
nodes counted as shifted, so a residual net's training step stored x - mean, the scaled value and the sigmoid of its written-out group norms
beside x (`nwc test fuse_norm_deep`: 86 -> 47 MB live; a 3D ink net at 1024^3: 78 -> 55 GB; `NWC_RECOMP_DEEP=0`; training steps on the
RTX 5060 Ti, untuned: primus 215 -> 165 ms, unet25d 119 -> 107, fiber 409 -> 376, lasagna 406 -> 376, dino3d 214 -> 198, ink3d 212 -> 197,
hybrid21 347 -> 325, guided_unet 132 -> 124, villawind 790 -> 748, inkpaint 204 -> 194, ss3d_painter 224 -> 208, surfrecto 240 -> 229, reader_v3
231 -> 222, dinovol 242 -> 240; wind96 71.5 -> 72.8; mega2, ultra, ufsm_tiny, papyrus, hecate96, mednext, resnet3d_ink, scrollsr the same). A node over
several large operands is computed in its readers' kernels when they read most of those operands anyway (`rc_shared`: a gradient times an
activation's slope, a function of the conv's output that the norm's sums and gradient read too; `NWC_RECOMP_SHARE=0`), and a sum of a value that
a stored format's writer computes through a reshape is added up there (`NWC_QSUM_VIEW=0`: a kernel of its own). The step's live
peak drops with the buffers (plan_budget's net: 4.2 -> 2.6 MB on the CPU), and the memory planner, when its greedy mix of
recomputation and offload stalls above the budget, retries with offload alone.

Measured by netbench (`NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`, f32 activations) on forlindesk2's RTX 5060 Ti (GPU 0, 36 SMs,
448 GB/s), before -> after, kernels a step and step ms (min of 5; losses equal to 4 digits):

| net | train kernels | train ms | infer kernels | infer ms |
|---|---|---|---|---|
| ufsm_tiny 2x4x96^3 | 620 -> 392 | 134.2 -> 121.3 | 137 -> 103 | 28.9 -> 23.7 |
| restore 1x1x128^3 | 974 -> 619 | 142.6 -> 127.3 | 217 -> 163 | 30.7 -> 24.7 |
| wind96 1x4x128^3 | 976 -> 618 | 332.6 -> 296.3 | 217 -> 163 | 72.4 -> 58.0 |
| papyrus 1x4x96^3 | 620 -> 392 | 62.4 -> 56.1 | 137 -> 103 | 14.0 -> 11.9 |
| vesuvius_ps128 (ResEnc) 2x1x64^3 | 2295 -> 1517 | 134.2 -> 128.0 | 480 -> 384 | 27.1 -> 23.1 |

Where it went (ufsm_tiny training): full-size elementwise kernels 137 (29.4 ms) -> 52 (11.1 ms); small maps (mostly AdamW on
biases and norm affines) 290 -> 147; the direct convs pay for the recomputation in staging, forward 15.9 -> 18.7 ms and weight
gradient 10.0 -> 12.9 ms. Left: the stride-2 convs on the implicit GEMM (62 ms of the 121), 93 reductions (12.5 ms: a group
norm's backward sums each read the gradient again; one kernel with several accumulators needs a zeroed buffer per output
for its split blocks) and ~150 tiny maps a step.


## Memory, compiling, the Vesuvius nets

The arena: buffers whose lives (first to last kernel touching them; inputs from the start, roots to the end) do not overlap share
bytes, placed largest first at the lowest free offset (`src/lower.c` pack_arena; `NWC_ARENA_FLAT=1`: every buffer its own,
`NWC_ARENA_VERBOSE=1`: report). It was the sum of every temporary: a 6-level GN U-Net training step at 96^3 needed 6.5 GB, now
3.5 GB (still ~4 KB a voxel: no recompute or offload, f32 activations by default). Compiling: mcuda compiles a kernel when it is
first launched, and NVIDIA's driver compiles one program at a time in a process, so a new step of a few thousand kernels kept
one core busy for minutes. Now the kernels of each new module (a step's program, a tuner's candidates) that mcuda's and the
driver's caches lack (`__mcuda_precompile_pending`, microc branch `nwc/jitspeed`) are first compiled into them by `NWC_JIT_PROCS` workers, copies of the
program (default the cores less one, as the affinity mask and the cgroup's CPU quota allow, fewer when the GPU's free memory
would not hold their contexts, ~300 MB each; 1: off), which take the kernels one at a time from a pipe as they come free
(microc branch `nwc/nets`: `__mcuda_precompile`, and the launch facts read from the kernel's own definition instead of a
search from the start of a 57 MB module, which alone cost 70 s); `CUDA_CACHE_MAXSIZE` defaults to 4 GB. The workers are
started before mcc runs on a module it has not compiled before (a context takes the driver ~0.1 s of one lock, 3.3 s for 26
at once) and kept until the program is built (through a schedule search: every candidate's build), not started again per
module. A warm start loads a program's kernels before its first launch (`__mcuda_load`): the driver loads a module in ~35 us
on an idle GPU but ~1.8 ms behind running kernels (winding infer: 423 loads, 0.77 s at the launches, 0.012 s ahead). A program's untuned GEMMs are tuned together (each one's candidates a module, all
compiled side by side and by the workers, then timed in turn; identical kernels once). A step's program is compiled in parts of up to 64 kernels or 128 KB of source, the workers started as
its lowering begins, mcc on them side by side (`nwc_cc_many`); children are started
with `clone(CLONE_VM | CLONE_VFORK)` (a fork of a process holding a CUDA context copied gigabytes of page tables: tens of ms
each, hundreds of times). `NWC_JIT_TIMES=1` prints where the compile and tune time went (mcc, workers, tuning launches,
search) at exit. A 102M-parameter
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

## The test suite's time (wf/fast, 2026-12-09)

`nwc test` forks a process per test, `-j N` at once (main.c run_tests), and ends with the slowest tests and the time per
phase from `nwc_jt` (mcc, ptxas by the precompile workers, tuning, the search, first runs: the driver's JIT of what the
workers did not compile). Where the time went, GPU suite, def mode:

- **The precompile workers opened on every GPU build.** `nwc_cc_cached` keyed without the arch flag, so every module
  looked uncached and `build` / `tune` opened `NWC_JIT_PROCS` workers, each making a CUDA context, and `pool_close` waited
  for them: 548-711 builds a suite, ~1 s each on a busy GPU. Base forlindesk2 (RTX 5060 Ti, shared): builds 526 of 711 s
  (cold `NWC_CACHE`), 684 of 858 s warm; mcc 31 s, ptxas 5 s (the machine's mcuda cache warm). Fixed (one key function),
  and workers given nothing to do are killed rather than waited for.
- **The workers lose to the first launch in tests.** Fully cold (fresh `NWC_CACHE` and `MCUDA_CACHE`), mx + attn_fused:
  -j 4 with 4 workers each 84 s (ptxas 217 s summed), no workers 45 s (first runs 118 s summed); -j 1 with 16 workers
  231 s, none 94 s. The workers compile every kernel of a module, the first launch only those launched. Tests run without
  workers (`NWC_TEST_JIT_PROCS`, default 0); nets keep them. Base def fully cold: ptxas 362 s for 5707 kernels (4 workers).
- **Then**: CPU suite run time dominated (sparse_tile 62 s of 142); GPU warm def 37.5 s at -j 4 with mcc 0.2 s and
  ptxas 2.2 s, cold `NWC_CACHE` 78 s with mcc 27.5 s and first runs 99 s (summed over tests). A fully cold machine pays ptxas
  for ~5000-6000 kernels a mode.
- mcc builds nwc itself in 0.3 s (full) / 0.1 s (one file): not worth work.
- Cache keys: two warm runs recompile nothing except tests that search on timing with their caches off (joint_gopt,
  `NWC_JOINT_CACHE=0`: 12 mcc runs). The compiler's identity in the key is now a hash of its bytes (and
  mcuda_device.h), not its path and mtime, so `NWC_CACHE=/data/nwc-cache-shared` serves checkouts, symlinked installs
  and pods with the same mcc.
- The old in-process runner lost the suite's mode: act_quant, gopt_* `unsetenv` `NWC_ACT` / `NWC_GRAPHOPT` at their
  end, so the fp8 / mx4 / graphopt suites ran almost every test in the default mode. Isolated, 20 tests with f32 tolerances
  fail there. wf/modes made 19 of them run in fp8 / mx4 / graphopt: test weights on e2m1's grid (`nwc_wgrid`; the GPU's
  block-scaled mma rounds weights, the reference does not emulate it), the tolerances of format-error checks from
  `nwc_act_eps()`, the comparisons against what a stored conv output really holds; and found two bugs (aug's displacement
  field rounded to fp8, `nwc_act_hold`; graphopt's e-graph segfaulting on block-sparse convs). Only grad stays
  `NWC_T_PLAIN` (finite differences of a rounded function are 0).

**Comparing two builds by their kernels' texts** (`NWC_KSRC=dir`, `MCUDA_DRY=1`, `test --quick`, then `diff -rq`): leave out `joint_search`. That
test searches formats by timing candidates, so what it compiles varies from run to run with the same build: main's own, ten times in turn, made 49
texts seven times and 45 three times (2026-12-26), among them a Winograd kernel that had looked like a difference between two builds. Of the
quick suite's 4,400 or so texts a mode no other differed between two builds with the same code generation. The compiler is not at fault: another choice is another text, and has another name in the cache.

## Kernels that are wrong without a word: the checks (2026-12-26)

Four faults of one week, none seen by the suites: a fusion or a recomputation that gives a wrong number and no error.

| fault | where | who met it | why the tests did not |
|---|---|---|---|
| a sum over channels of a loss mask, half the conv's size, added up at the conv's voxels (`find_vstats`, fixed in 4cada20: loss .605 for 2.911) | `NWC_GEMM=bf16` | the ink net's training step | no mode of `testmodes.sh`'s defaults sets `NWC_GEMM=bf16`; no net was compared with its fusions off |
| a conv read only by its channel sum given two stored formats and writing one: the other's reader read what the buffer held (`find_vnorm`) | `NWC_ACT=fp8` or `mx4` with `NWC_GEMM=bf16` | random graphs only: no example net in 210 lowerings | the fp8 and mx4 modes run f32 weights |
| `nt_amax`'s gradient (and `nt_max_pool`'s) goes where x == max(x); two kernels that each evaluate x may fuse a product into a sum in the one and not in the other: no element is the maximum and the gradient is gone (`amax_mat`) | every mode, CPU too | random graphs only: the mend changes the lowering of none of the 35 example nets | a maximum's operand was a leaf or a stored node in every test |
| a pool of expressions with two equal nodes rebuilt node by node (`x_remap`) | a plan that shares slots | mednext, with its gradients as outputs: stopped with an error, not silent | - |

What looks for them now:

- **`order_check`** (lower.c, every compile): a kernel that loads a temporary no kernel writes before it stops the compile
  (`NWC_ORDER_CHECK=warn`: says so; `0`: not looked for). It let one that no kernel writes at all pass, which was the second fault.
- **`nwc fuzz -c`** (gfuzz.c): random graphs shaped like a 3-D conv net and its loss, each against the reference. The small graphs of plain
  `nwc fuzz` never reach what is hung onto a direct conv's epilogue. The suite runs a fixed few (gfuzz_test.c): `gfuzz_quick`, in `--quick`, 12
  small graphs and on a GPU 6 conv ones (2.8 s cold, .6 s warm on an RTX 5060 Ti), and `gfuzz_conv`, 40 more. By hand
  `scripts/gfuzz.sh -c -g -n 400 -s SEED -k 14`, any number, in six modes; choose seeds nobody has run.
- **`scripts/fusecmp.sh`**: one training step of every net in examples/nets/ with all fusions off and as it is, loss and every gradient compared.
  The switches are read out of the source. Several nets' gradients move by a percent for a change of 1e-7 in the weights (norms over few
  elements at smoke size), so a net past its tolerance is compared with its own movement, not given a wider one.

Covered so far, on an RTX 5060 Ti (sm_120): `nwc fuzz -c`, 2400 graphs of up to 14 or 16 ops, 6600 runs: seeds 10001-11000 in bf16; 20001-20400,
30001-30100, 31001-31100, 32001-32100, 33001-33100, 40001-40200, 41001-41200 and 42001-42200 in bf16, fp8, mx4 and f32 (the last 600 with
everything mended: all agree in all four). `fusecmp.sh`, all 35 nets: they agree in f32, bf16, fp8 and mx4 (9e28289). The generator changed twice on the way, so a seed below 40001 is another graph today. They met the
second fault three times in 800 fp8 and mx4 runs, the third once in 400 f32 runs. `NWC_TEST_MODES=bf16,auto scripts/testmodes.sh`, the two
modes that are not in its defaults: bf16 passes; in auto `sched_share` fails, and did before (604dada: the search's winner is not shared
between two dilations there, a matter of time, not of numbers).

What these do not see: a fusion without a switch (fusecmp), what random graphs of up to 14 ops do not make (attention, sparse convs, the
memory plan at a tight budget: `plan_*` tests), and an error under the 16-bit formats' own rounding.

## Off-floor kernels: strided, depthwise and tiny convs, maps, host time

Measured on an RTX PRO 6000 Blackwell (188 SMs, 1.6 TB/s) at the nets' real patches; `docs/netperf.md` has the tables.

- Strided convs (`src/lower.c` `s2d_x`, `conv_phase`): a stride-2 forward conv and its weight gradient run the direct conv on
  the input's space-to-depth (the phases q < min(2, K) of each strided axis become channels, x'[m] = x[2 m + q - P], taps
  W'[j] = W[2 j + q], zero past K, no pad), the weight gradient on a materialised x' into W', gathered back to W; the data
  gradient (a stride-2 transposed conv) is 8 stride-1 direct convs, one per output parity (taps t = 2 j + q, flipped), each
  writing its phase of dx (`kern dph`). The implicit GEMM these replaced ran 15-28x its floor (`gemm 32x16777216x1728`: 150 ms
  at 256^3); `NWC_NO_DCONV_STRIDE=1` keeps it. Roofline MACs count the conv's own taps, not the space-to-depth's zeros.
  Kernels past 3^3 at stride 2 (`str_taps`): the data gradient's phases take up to 6 taps an axis, the weight gradient up to 4. An 8 -> 48
  layer of 4^3 from 256^3: data gradient 482 -> 8 ms on the RTX 5080 laptop, weight gradient 27.7 -> 7.7 ms on the 5060 Ti; its forward alone
  7.3 -> 8.6 ms there, but the direct conv's epilogue adds the bias and stores bf16 (8.7 -> 5.4 ms in the ink net's step on the laptop).
  `NWC_STR_WIDE=0`: GEMMs; `=1`: the forward the GEMM.
- Small convs: a forward or data-gradient conv with fewer than 8 tiles of 256 voxels x 64 channels (`NWC_DCONV_MINTILES`; 64 x 32 in a flat 3^2 one from 128 input channels)
  goes to the GEMM, which splits k (a 1024 -> 160 conv at 8^3: 46x its floor as a direct conv); 4-16 measured within 3% on
  hecate96 / resnet3d_ink, 20 and 30 8-20% slower. A 2D conv is a 3D one of depth 1 (`graph.c`; `NWC_CONV2D_GEMM=1`: not),
  so it takes the direct conv (TZ 1).
- Depthwise convs (`lower.c` `dw_setup`, `emit.c` `emit_dw`; MedNeXt): forward and data gradient a tiled stencil (input and
  halo of TZ x 8 x 32 outputs of one (n, c) in shared memory, weights in registers); the weight gradient the same tiles, each
  thread's column of g against the staged x for every tap, warp and block sums added atomically to dW[c][tap] (3^3 taps at
  most). They were batched 1-row GEMMs (35-226x) and then block reductions re-reading x per tap (10-18x). `NWC_NO_DW=1`,
  `NWC_DW_GEMM=1` go back.
- GEMMs: a batched matmul whose B (A) is the same for every batch (a linear layer) is one GEMM with the batch folded into m
  (n), and its weight gradient one GEMM over all rows (`grad.c`), not a batched one summed after (`NWC_NO_BFOLD=1`); tiny
  matrices (both sides <= 16, or k <= 8) are a map, a thread an output (`gemm 2x4x2 b65536`: 185x; `NWC_TINY_GEMM=1`); the
  heuristic tile reads each operand in its memory order and prefers tiles at most half empty (a 16 x 64 tile for 13-16 row
  products); bf16 GEMMs whose operand loads are fixed per thread are software pipelined (the next k tile into registers
  during the MMAs, two shared buffers, ldmatrix fragments; `NWC_GEMM_PIPE=0`).
- Maps (`emit.c`): 32-bit index arithmetic where the domain is below 2^30 (64-bit division by a constant is a multi-word
  multiply); elementwise maps of 4M+ elements do 4 elements a thread, loads before stores (`NWC_NO_MAP_UNROLL=1`); a map
  whose largest operand is contiguous along another axis than its output (a layout change, a permute) a 32 x 32 tile
  through shared memory (`NWC_NO_TMAP=1`); a reduction along its operand's contiguous axis a warp an output
  (`NWC_NO_WARPRED=1`), a long strided reduction to at most 1M outputs 32 outputs a block, 8 warps over the reduction
  (`NWC_NO_COLRED=1`).
- Maps that gather (`emit.c` `nwc_cu_brick`: a buffer of a million values or more read at places other buffers hold): the
  threads take the output in bricks of 32 x 32 x 64 instead of row by row, so what a cache line holds is wanted together
  whichever way the volume is turned. bignet's windows, cut on the card turned and stretched, 1024^3 out of 1032^3 bytes: 157 ->
  57 ms on the RTX 5060 Ti, its step .92 -> .80 s, the same bytes. A 768^3 gather: turned about 81 -> 9.1 and 11.3 -> 7.9 ms, along
  the source's own axes 6.1 -> 8.1 (`NWC_BRICK=0` where no window is ever turned).
- Host time: an output over 32 MB downloads after the step in 32 MB pieces into its pinned buffer, 8 in flight, each
  converted to the caller's floats on the pool as it lands (`NWC_OUT_WHOLE=1`: one copy); `nt_input` copies on the pool;
  idle pinned input buffers are kept up to the most ever live at once (dino_train's 3.2 GB target was pinned afresh every
  step: 2.4 s -> 0.7 s); the pool's thread count respects a cgroup CPU quota (`/sys/fs/cgroup/cpu.max`: a RunPod pod
  shows 384 CPUs and allows 40; 256 threads were throttled for most of each period: ssl_heads inference 806 -> 330 ms).

### Low-precision training kernels (RTX PRO 4500, 2026-12-09)

The mx4 training of the small-channel GroupNorm U-Nets (papyrus, ufsm_tiny, ift3, restore, wind96, dino_train) at
`NWC_GEMM=bf16 NWC_ACT=mx4`, untuned, step ms before -> after: papyrus 368.9 -> 305.0, dino_train 109.6 -> 96.5, wind96
89.0 -> 79.3, restore 52.6 -> 48.0, ift3 47.7 -> 43.6, ufsm_tiny 44.2 -> 41.6. What did it:
- Channel reductions (`emit.c` `nwc_cu_chred`; `NWC_NO_CHRED=1`): a norm's statistics or a bias gradient of a channels-last
  operand, at most 256 outputs, one block over all of them (it was a block an output, every sector read T times), 4 positions
  a trip (latency bound: a nibble load in flight a thread); siblings over the same domain one kernel (`lower.c` `redfuse`,
  `kern xo / xr` on a reduction; `NWC_NO_REDFUSE=1`). A 1x1 weight gradient to at most 256 weights is such a reduction, not a
  GEMV-shaped GEMM (`lower.c` `wg_tiny`).
- Not where an output's values lie in one run, as a norm's over [batch][groups] of a row-major operand: a block all of them reads
  a few bytes a sector, so there a block an output. A concat's parts are read under clamps, which `chred_lin` cannot follow, so the
  group norm after a U-Net's skip still took the block over all: `chred_run` looks at the index itself. Studio at 4 windows of 256 px
  on the RTX 5080 Laptop: its two largest such sums 46.5 and 41.8 -> 1.9 and 1.8 ms, a step 409 -> 269 ms. It shows only at 256 outputs or
  fewer (Studio's 32 groups: 8 windows a step or fewer); no kernel of our other nets changed.
- A norm of a concat is the parts' norms where each group lies within one part (`ink_studio.c` `gns_cat`): the up-sampled part is summed
  by the conv that writes it, the skip has been summed already for the norm before the down conv. And a residual sum that only a norm
  reads is stored by its conv, which sums it too (`lower.c` `gn_src`; `NWC_GN_SRC=0`). Studio at 4 windows of 256 px, RTX 5080
  Laptop: the reductions 18.6 -> 9.1 ms, the head 5.3 -> 1.5, all kernels 257.6 -> 240.7 with the stores of the next point.
- A 3D U-Net that only reads, at 2.4 um on windows of 1024^3 (max's ink net; RTX 5080 Laptop): its dearest kernels were not the widest
  convs but those at the ends of the ways, 8 to 96 channels on 256^3 and 512^3, 4 to 7 times over their DRAM floor. Four causes:
  - 8 input channels fill half a product's depth; the quilting of 8-channel groups (`conv_cu.c` `kq`) now takes strided convs too: the
    6^3 by 2 layer 8 -> 48 78 -> 28 ms (`NWC_CONV_KQ_STR=0`).
  - 8 output channels fill half a product's rows; the form with 16 voxels a row block (`sw`) had only the plain epilogue. Its sums are
    turned into the plain layout by a shuffle (`fwd_sw_turn`), so any epilogue can follow (`NWC_CONV_SW=1`: as before).
  - A map read through a concat or an up-convolution's shuffle was row-major: a staging tile takes 8 or 16 bytes a sector there, from a
    page a channel. Where direct convs alone read it, it is channels-last (`lower.c` `cl_move`; `NWC_CL_MOVE=0`).
  - A residual sum read by a norm, its map and the next sum was evaluated by each; now its conv's epilogue stores it and sums it
    (`res_src`; `NWC_RES_SRC=0`), also where the sum's other operand is a conv's output (`find_epis`' second walk).
  Together a window 683 / 658 -> 539 / 587 ms (two rounds; the laptop's clock wanders), kernels 543 -> 484. Of our other nets only
  dinovol's kernels change (14.5 -> 13.7 GB a step, 62.6 -> 61.9 ms, three rounds in turn); no training step's does.
  Read with 8-bit inputs from 48 channels on (`nt_prec_file`, `NT_S16_MX`), old program against new: RTX 5090 247 -> 158 ms a window, RTX
  5070 Ti 514 -> 338; its kernels on the 5090 217 -> 126.5 ms. Three things tried there and left out: the 8-bit rounding in the convs'
  staging in place of a kernel that stores it (88 -> 73 GB a window, but 498 -> 555 ms on the laptop: every conv lost, 128 x 128 at 128^3
  15 against 23 ms with its store counted in); reductions split into 2,048 or 8,192 blocks for 512 (no difference); the tuner's picks on
  the 5090 (its kernels one by one 4 % faster, a window 158 -> 180 ms, two rounds; why is not known).
- Stored-format writers of a row-major source: a thread's codes in one store of 4 to 8 bytes, not one each (`NWC_QST_PACK=0`), and its
  values in registers, a warp 32 positions, without the tile's shared memory and its two barriers (`emit.c` `qst_reg`;
  `NWC_QST_REG=0`). The ink net's training step at 512^3 on the laptop: its bf16 writers 44.8 -> 35.9 ms of about 350. An e4m3 concat's
  writer keeps the tile: 32 channels' code for each piece ran 1.5 to 2.5 times as long.
- bf16 weight gradient: the staged operand in fast math (`conv_cu.c` `value_fast`, it is rounded to bf16 anyway;
  `NWC_WG_FAST=0`), voxel chunks rounded to whole waves of blocks.
- Stored-format writers on a channels-last operand: a thread one channel, the per-channel terms out of the tile loop
  (`emit.c` `qst_cl`; `NWC_QST_CL=0`).

Open:
- These kernels are instruction bound on recomputing a norm + activation from mx4 (the reductions 7x their DRAM floor,
  the writers 6x); own SASS runs them 1.4-2.9x slower than ptxas (papyrus 312 vs 234 ms a step): the largest remaining gap.
- Post-norm fp8 inference (stored f32, the staged norm + activation and the weights e4m3: `NWC_PREC_FORCE=k:ff8f8`, the site
  kinds' formats) passes accuracy on the GN nets but is not 3% faster than bf16 activations with e4m3 weights (ift3 infer at
  23% of its floor); the fp8 forward conv's fused norm + activation staging has to get cheaper before the table picks it.
  ultra infer at fp8: 18.6 ms, 42% of floor.
- Long-k GEMMs: ssl_heads' bf16 2048 x 2048 x 32768 is 4.13 ms under ptxas against a 2.35 ms floor (split-k already fills
  the waves, `ksplit`): the mma loop's efficiency; own SASS 23.6 ms.

## Remarks: nwc-remark v1, NWC_PERFLINT

Every layer that takes a slower path than its best, or can say why a kernel is slow, records a **remark** into one sink
(src/perflint.c). The run is profiled (as `NWC_PROFILE=min`); at exit each remark gets the time it is estimated to cost,
joined to its kernel by name. `NWC_PERFLINT=1` prints them ranked by that cost (`NWC_PERFLINT_TOP=n`, default 40);
`NWC_REMARKS=<abs path>` appends them machine-readable (`1` or `-`: stderr). Both cost nothing when unset.

**Recording** (jit.h):

    void nwc_remark(const char *layer, int tier, const jprog *p, int k, const nt_node *t,
                    const char *cat, double frac, const char *fix, const char *fmt, ...);

- `layer`: a token: `lower`, `emit`, `conv`, `gemm`, `attn`, `prec`, `tune`, `search`, `plan`, `mem`, `dp`, `arch`, `run`
  (mcc's lines come in as `mcc` / `sass`, the profile's own as `prof`).
- `tier`: 1 a fallback (a slower path taken), 2 measured (the profile: a kernel above 2x its floor), 3 static advice.
- `p, k`: the program and kernel index (`k < 0` or `p` null: no kernel yet, e.g. a precision site at its choice); `t`: the
  trace node it is about (null: the kernel's own node, kern `lid`).
- `cat`: a fixed token naming the case (`conv-pad`, `gemm-scalar-load`, `fusion-blocked`, ...); `frac`: the fraction of
  the kernel's time it costs, `< 0` unknown (it then gets its share of the kernel's gap to the floor, split among the
  kernel's other unknown-cost remarks); `fix`: what to change, in the net or in nwc; `fmt`: what was done and why.
- `nwc_lint(p, k, cat, frac, op, fix, fmt, ...)` is the same with the layer taken from the category and tier 1.

The tuner and the schedule search remark their decisions (`tune-gemm`, `tune-conv`, `search`, tier 3, no cost of their own): the schedule picked, the candidates timed and illegal, why the search stopped, and the tuned time against the floor.
Remarks are kept once a kernel and category; a program freed before it ran (a schedule-search candidate) drops its own.

**Line format** (one line a remark, tab-separated, no tabs inside a field; `-` for an empty field):

    nwc-remark v1  layer  tier  kernel  op  prov  est_ms  conf  category  reason  fix

- `kernel`: the kernel key, the extern "C" symbol as in the PTX: `q<16 hex>` (jit.c `nwc_kcanon`, a name from the
  kernel's text, so the same in every run, net and mode). A GEMM's pre kernel `q.._p` and a finisher `q.._f` belong to
  `q..`.
- `op`: the trace node, `n<id>` (nt_node `id`: creation order, stable for the same program).
- `prov`: the net op: its kind, shape and the nearest named parameter it reads (`conv 65->32 [1,32,192,192,192] of
  decoder.up3.conv.weight`); mcc's lines give `file:line:col` here.
- `est_ms`: estimated ms lost a run of the kernel (`-`: it never ran, or no kernel).
- `conf`: `real` (from this run's compile and its measured time), `standalone` (mcc compiling the kernel alone).

**Kernel records**: the same file gets one line a kernel name, its measured time a step:
`nwc-kernel v1  kernel  count  ms  floor_ms  lost_ms  what  prov` (count: the kernels of that name, a net's repeated blocks).
**Step remarks** (`nwc_remark_ms`, layer `run`) have no kernel and carry their own measured ms a step: the host's time in each
phase of a step outside enqueueing and waiting for the device (`step-host`: user code, graph build, key, uploads, downloads;
from the 4th run on, as NWC_HOSTTIME), `step-nograph` under NWC_GRAPH=0.

**nwc explain** `[-s steps] [-o file] <net> [infer|train]` runs examples/nets/<net> (or a program path with its arguments) under
NWC_EXPLAIN=1, NWC_KEEP_SOURCE=1 and NWC_REMARKS=file: the kernels ranked by ms above their floor a step, each with its net
op, every layer's remarks (lowering, emitters, the tuner's picks, mcc's with the source line) and its time against its floor;
the step's remarks first. It also sets MCUDA_PROF (file.prof) and joins mcuda's launch profile: a kernel of 1 ms or more a
launch at a theoretical occupancy of a third or less gets a tier-2 `occupancy-low` remark naming its registers, threads and
shared memory (nwc_prof_join). `nwc explain --diff A B` compares two runs' files: the kernels by the change in their ms (joined by
key, else by net op and kind: a kernel whose text changed has a new key, shown `~`), the remarks gone and new (tier 1 and 2), and the kernels whose time against their floor rose more than NWC_DIFF_RATIO (default 10 %), valued at B's floor (a ratio survives a clock or GPU change; raw ms does not).
scripts/mainreport.sh (warmmain runs it after its gate) keeps one per main for a few nets in /data/nwc-explain/<sha>/ on
forlindesk2, each diffed against the previous main's.

**mcc's remarks** (microc's `-Rperf`): nwc sets `MCC_PERF_REMARKS` to a per-run file when unset, so the JIT's compiles and
the runtime's own-SASS passes append there: `function TAB tier TAB category TAB est TAB file:line:col TAB text; fix: hint
TAB confidence` (tier 1 fallbacks, 3 advisory; older mccs without the tier field parse too). They join the report by
kernel key; kernels compiled in an earlier run are not compiled again, so a fresh `NWC_CACHE` sees them all.

## Step replay (GPU)

A step's work goes on one stream: input uploads are async copies from pinned memory, each kernel's launch (grid, block,
arguments) is worked out once per program, outputs are copied async into pinned buffers owned by the program and read after
a single stream sync. From the second run of a program the whole step (memsets, kernels, output copies, parameter
assignments) is captured as a CUDA graph and replayed with one `cudaGraphLaunch` while the buffers it was captured with are
the ones bound (a program with `nt_read` roots, or whose buffers keep changing, launches kernel by kernel; `NWC_GRAPH=0`
turns graphs off; the CPU run time has none and answers not-supported, so the same code runs there). Needs mcuda's graph
functions (microc branch `nwc/graph`). `NWC_HOSTTIME=1` (`=all`: the first runs too) prints where a step's host time goes (user code, graph build, key +
lookup, bind + upload, enqueue, wait for the device, output copies), averaged over the runs after the third. tinyconv
(2 x 16^3, 3 convs, 47 kernels a step, GPU): 1.75 ms a step (570 steps/s) before, 0.85 ms (1180 steps/s) after: bind and
upload 294 -> 64 us, enqueue 516 -> 102 us, outputs and assignments 337 -> 20 us; what is left is the device (390 us, 47 small
kernels), the example's own sampling and metrics (190 us), graph key and lookup (55 us) and building the graph (32 us).

With `nt_step_end_async` the next step is built while the device runs this one, and its inputs of 1 MB and more go up meanwhile
(`inputs_prefetch`). Synth's cube net (192^3, batch 2, an RTX 5080 Laptop), whose program had waited for every step: the device idle
26 -> 1.5 ms a step, the step .168 -> .154 s, weights and losses the same bits. Many small kernels are not a cost in a replay: 600 of 64
values each take .3 ms, for the graph runs independent ones side by side (in `NWC_PROFILE` each shows as .02 to .03 ms, the events').

## Memory planning and whole-volume inference

Buffers share the arena by live range (`src/plan.c`, after lowering: biggest first, each at the lowest address free over its
range; integer buffers never share, so tuning runs on the arena's layout stay safe). `nt_set_vram(bytes)` or `NWC_VRAM=6G` sets a
device-memory budget for a step (arena + parameters): a step whose live peak is over it gets buffers recomputed (the kernel that
wrote one runs again just before its first use after a gap, its inputs kept or recomputed in turn: activation checkpointing) or
sent to pinned host memory and back (copies in the step's stream, captured in its CUDA graph), picked greedily by bytes saved at
the peak per estimated second (roofline kernel time at fixed rates vs PCIe; the cost the plan reports takes the kernels run again at this
GPU's rated speeds instead: .9 to 1.25 of the real cost on an RTX 5060 Ti, six nets at half their arenas). Gradients equal the unplanned step's (`nwc test plan_budget`).
With no budget set (`NWC_VRAM` unset, `nt_set_vram(-1)`) the GPU's budget is what `cudaMemGetInfo` reports free when the step
is lowered, plus the parameters already on the device, less `NWC_VRAM_RESERVE` (default max(512 MB, 4% of the device): the
context's growth, modules, the step's graph, reads kept on the device, the tuner's per-kernel scratch); `NWC_VRAM=0` or
`nt_set_vram(0)`: none. Before, the default was no budget: a step whose arena did not fit what was free (a net at its real patch,
or a GPU shared with another job) failed at `cudaMalloc`. A step that fits is planned as before (no remedies, no cost).
Data-parallel replicas get recomputation only (dp.c cannot offload). When parameters and optimiser state alone exceed the
budget, or no more buffers can be recomputed or moved, the plan says so on stderr with the numbers (`nwc test plan_auto`).

The next step's big inputs go up while a step runs (`NWC_IN_OVERLAP`), into second copies on the card. Under a plan with host offloads, where the card is
full and the step is launched kernel by kernel, they go into the arena itself instead, past the last kernel that touches the place (jit.c `tail_find`:
the earliest kernel from which a gap of their size stays free, if what follows takes as long as the upload). The winding net's step at 1,024^3 on an
RTX 5090 (`NWC_VRAM=30G`, 1.16 GB of inputs): 1,104 MiB less on the card, 1,361 against 1,361 ms a step; `NWC_IN_OVERLAP=0` saves the same and costs 31 ms.
Another program between two steps uses the same arena: then they go up with the card idle, from the third such time into second copies.
What the card holds besides: with `NWC_PLAN_VERBOSE` or `NWC_MEM_REPORT` the plan's line gives the second copies of the step's inputs (jit.c
`inputs_prefetch`: the next step's go up while this one runs; left out where there is no room), and after a program's fourth run a line gives the
card's use by what nwc asked for and, for the rest, how much was there before the first arena, after the first run (the kernels' code and local memory)
and after the later ones. An allocation the driver refuses, the card's or pinned host memory's, ends with a line that names its size, its purpose
and what is free and held; host memory a process limit would refuse is asked for before it is mapped (`nwc_host_room`), not met as a fault in it.
The graph optimiser's memory check (`src/gopt.c`) compares unbudgeted arenas (its lowering used to plan twice).
RTX 5060 Ti 16 GB, `NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`, training at the nets' default patches, another process holding
6 GB of the card (min step ms; before: main at a2906fc):

| net | live peak | before | after: budget, plan | after: step | peak device memory |
|---|---|---|---|---|---|
| dinovol 128^3 B1 | 8.4 GB + 0.77 params | 526 ms (fit) | 9.08 GB: 1 recomputed | 548 ms | 8.7 GB |
| papyrus 256^3 B1 | 11.3 GB + 0.02 | arena alloc: out of memory | 9.08 GB: 7 recomputed, arena 9.0 GB | 751 ms (703 unshared) | 8.8 GB |
| vesuvius_ps128 128^3 B2 | 9.7 GB + 1.23 | arena alloc: out of memory | 9.08 GB: 22 recomputed, arena 7.7 GB | 530 ms (511 unshared) | 8.9 GB |
| villawind 1x2x128x128x384, `NWC_ACT=fp8`, card unshared | 23.4 GB + 0.13 | arena alloc: out of memory | 15.66 GB: 56 recomputed, arena 15.5 GB | 1010 ms | 15.1 GB |

On the unshared card the three fit as before (no remedies, same step times); in all four the planner picked recomputation only,
no offload.
Each greedy iteration scores the 64 largest candidates whose gap spans the peak (a full peak evaluation each), applies the
best and, while the peak is still more than twice their bytes over the target, the next of the best 8; each of the two
attempts (both remedies, then offload alone) has a minute. Scoring every spanning candidate took 1.5 s an iteration on
dinovol_vit's training step (5085 kernels, 2131 candidates): the minute ran out with nothing applied and the step failed to
allocate; now it plans 237 recomputed and 66 offloaded buffers under 10 GB in 5.6 s. A step whose arena still does not fit
stops with the sizes and exit status 2 (jit.c arena_alloc), not an abort.
`NWC_PLAN=recompute|offload` allows one remedy only, `NWC_PLAN_VERBOSE=1` reports, `NWC_NO_PLAN=1` gives every buffer its own
memory; `nt_mem_last()` returns the last plan's numbers.
An input lives until its last reader, an 8-bit one too since 2026-12-31 (`NWC_PLAN_IN8=0`: to the end, as indices still do): a 1024^3 window
of a scan is 1.07 GB that a net looks at once or twice. Reading 1024^3: a winding net 8.13 -> 7.06 GB,
the 3D ink net 10.8 -> 9.7 (dry plans); the winding net at 512^3 on an RTX 5080 Laptop 1.02 -> .88 GB, 54 ms a read both ways, the same output.

### Remedies, the chooser, exactness (2026-12-11)

The planner's menu, cheapest first (`src/plan.c`; README lists the switches):
- *Free.* Buffers share the arena by live range (above). Elementwise maps with several consumers are inlined into them when
  their operands' bytes are no more than their own (`lower.c` recompute(); a slice costs its own bytes, not its buffer's: the
  SwiGLU gate's sigmoid and silu were stored, 3.8 GB in winding's backbone at 192^3, live peak 34.4 -> 30.6 GB). The GPU
  programs of a process share one arena (`jit.c` sharena, `NWC_MEM_SHARE=0`: each its own): a step and its optimiser's
  update program (gradient accumulation above 1), an evaluation, the inference program ran one after another on one stream but
  each kept its arena until `nwc_jit_reset`. Winding's fit at 192^3, accumulation 2, f32, on a 16 GB card: the step's arena
  (13.0 GB) held while the update program planned for the 2.6 GB left, under its parameters and optimiser state (2.4 GB) plus
  its own 1.9 GB peak: out of memory; shared, the update takes the step's bytes and the fit runs. The planner's device budget
  counts the shared arena as free.
  An elementwise kernel's output is stored over an input of the same size, format and layout that the kernel is the last to read, at the
  element it writes (`find_over`, GPU; the same bits; `NWC_MEM_OVER=0`: not): a gradient through a norm and its activation takes one map, not
  two. Under a budget (the automatic one too), a training step's map of a twelfth of it and more stays row-major for that, whatever the precision
  (lower.c; `NWC_CL_BIG=1`: channels-last all the same). These two and the recomputation taken back (`take_back`, below) are on for every net.
- *Nearly free.* Recompute (a writer runs again before the next use after a gap; its inputs kept or recomputed in turn) where
  the kernels are cheap; windows of 6, 24 or 96 forward kernels recomputed together (`NWC_MEM_WINDOW`: checkpointing, a block's
  stash for its inputs); offload to pinned host memory, on the step's stream, or (`NWC_MEM_OVERLAP=1`) on two copy streams
  joined where the buffer is next needed.
- *Lossy.* `NWC_MEM_COMPRESS=bf16`: a stashed f32 buffer held as a bf16 copy across its gap. `=fp8`: an e4m3 copy (an ST_MX8
  slot, cl 32: a ue8m0 scale per 32 consecutive elements of the flat buffer, rounded to nearest), written by a K_QST kernel and
  decoded by the readers' loads; buffers whose numel is not a multiple of 32 stay uncompressed.
- *Costly.* Recompute of long chains, offload whose copies the kernels in its gap do not cover.

The chooser (`NWC_MEM_CHOOSE`, default on) runs the greedy under four mixes in threads - every remedy, recompute alone,
single buffers (no windows), offload alone - and keeps the one that fits at the least estimated time (roofline kernel time,
PCIe 12 GB/s), else the smallest arena. Where the greedy stalls above its target it takes a recomputation back (`take_back`, `NWC_MEM_BACK=0`:
not): a buffer made again needs its inputs live or made again too, and three maps of a residual block made again at one kernel, each from
the one before, held more than the last of them kept would. Winding 128^3 at a 5 GB budget (RTX PRO 4000, no checkpoint): every remedy with
overlap 332 recomputed (6 windows) + 85 offloaded, +3.9 s estimated; recompute alone 355 (10 windows), +51 ms; offload alone 377
(5.6 GB host), +936 ms.

A winding U-Net of widths 24, 64, 96, 128, 160, 192 from 512^3 x 24 down, a training step on 1024^3 in bf16 (`NWC_STORE_BF16=40`), as planned (a dry
run). One map of its top level is 6.4 GB. Before, five of them met in one kernel and no plan went under 33.9 GB: one was in f32 for a mask's sake
(`few_mark`), one was the gradient's second copy for the weight gradients (`NWC_WG_GSTORE`), one the output beside the input it was made from.

| budget | before: arena | added, estimated | now: arena | added, estimated |
|---|---|---|---|---|
| none | 70.1 GB | | 62.9 GB | |
| 46.9 GB | 40.4 | .15 s, 36 maps recomputed | 45.3 | .06 s, 21 recomputed |
| 32.2 GB | 33.9 (too much) | 11.8 s, 862 moved to the host | 29.8 | .27 s, 38 recomputed |
| 27.9 GB | | | 27.5 | 1.2 s, 166 recomputed, 5.5 GB moved |
| 25.8 GB | | | 24.0 | 5.0 s, 70 recomputed, 27.8 GB moved |

Measured at 512^3 (an eighth of the maps) on an RTX 5080 Laptop, arms in turns, medians: before in 7.0 GB 606 ms; now in 7.0 GB 592 ms, in
4.3 GB 615 ms (nothing moved; before, no plan without moving 9.5 GB a step), in 3.5 GB 937 ms (3.5 GB moved); the loss after 12 steps 3.2277 and 3.2278. The
gradient at trained weights on six real crops: the smallest cosine to f32's .99917 before and now.

Recompute, or keep a low-precision copy for the way back? `NWC_BACK_STORE=fp8|mx4` (the forward exact, the gradients reading an 8- or 4-bit copy of its
maps; written, not in this tree yet) against the plan alone, the same net. Measured at 512^3 on an RTX 5060 Ti, medians of 12 steps, two
passes within 1 %:

| copies | arena, all memory | ms a step | arena, 4.4 GB budget | ms a step |
|---|---|---|---|---|
| none | 8.0 GB | 639 - 644 | 4.1 GB, 35 recomputed | 685 - 686 |
| 8 bits | 5.0 GB | 719 - 722 | 3.7 GB, 1.2 GB moved | 933 - 938 |
| 4 bits | 3.4 GB | 680 - 683 | 3.4 GB | 684 |

Down to about half the memory recompute: it costs what the 4-bit copies cost and the gradient stays exact. 4-bit copies pay only below that,
and 8-bit ones lose in both columns. At 1024^3, from DRY PLANS only (estimates, no step was run): at 32.2 and 30.1 GB recomputing adds .27 s; at 27.9 GB
.83 s with 2.5 GB moved, where the 4-bit copies fit whole (26.8 GB of maps); the 8-bit ones add 1.4 to 2.1 s over that range. What the
copies do to a training run is a question of its own, not answered by these times.

Overlap (`NWC_MEM_OVERLAP=1`) stays off by default: it wins only where the plan must offload a lot. RTX 5060 Ti 16 GB, ms a
step (median), budgets the parameters and optimiser state plus a share of the unplanned live peak:

| net (train) | unplanned | + 50%, off / on | + 30%, off / on |
|---|---|---|---|
| lasagna 128^3 B2 (live 10.5 GB, persistent 1.2 GB) | 556 | 593 / 603 | 1235 / 610 |
| dinovol 128^3 B1 (live 6.5 GB, persistent 0.8 GB) | 363 | 382 / 457 | 465 / 504 |

The losses are the unplanned ones in every case. Off, lasagna at 30% recomputes long chains (+120%); on, its copies run under
the kernels (+10%). dinovol's offloads at either budget cost more on the copy streams (their joins wait) than on the step's.

Outside one program the chooser has two more remedies, the step split in parts: `nt_mem_split(batch)` reads the last plan and
returns n micro-batches (a divisor of the batch; 0: tiles of a volume, 1 / n of its voxels) whose live peak (live / n) fits the
budget unplanned, when the plan did not fit or its remedies' estimated time exceeds the parts' own (their launches, a pass over
the parameters and the gradients' accumulation each), else 1. The nets' driver applies it (`NET_MICRO=auto`; `=n` forces n): n
programs a step, each summing its gradients into persistent accumulators, then the optimiser's own program (sharing the
step's arena) over their mean. GroupNorm's statistics are per sample, so the losses match the whole batch's (ufsm_tiny 32^3 B2
on the CPU: 0.76241 0.72671 0.72090 0.70508 both ways). lasagna 128^3 B2, the budgets above, `NET_MICRO=auto` (it chose 2
micro-batches of 1 at both), ms a step (median), overlap off / on: + 50% 559 / 546 (the whole batch planned: 593 / 603); + 30%
633 / 577 (1235 / 610; each micro-batch still planned, at half the peak); unplanned 525 (the whole batch 556). Losses 0.2947
0.2566 against 0.2947 0.2567 (the gradients' sums in another order).

Exactness: every remedy gives the unplanned step's bits (on the GPU; the CPU's threads add some sums in any order). What broke
it, each found on winding 128^3 --ref at 5 GB (losses 81.31928253 52.25433350 39.63599777 unplanned):
- a recompute's copy of a split-K GEMM or a block-split reduction sums through partials of its own (`re_part`), packed at their
  own slot's size (sized through the rewritten kernel list they were another kernel's, sometimes 0: over a live buffer);
- a writer is not recomputed when a buffer it reads is written again before the recompute (an hfused AdamW's parameters, whose
  members have no writer of their own; sums in parts) - `nwc test plan_written`;
- a conv's weight gradient (atomics into a zeroed output, or shared partials) is not recomputed;
- an overlapped upload's recompute readers re-required after the upload moved earlier; a reader at a second version's own time
  ordered after its upload (`require`, cmpop);
- a data parallel step is not offloaded (dp.c takes no transfers).
Debugging: `NWC_NANCHECK=1|2` (poison and per-kernel output hashes: diff two runs, or a planned run against `NWC_VRAM=0` by the
original slots), `NWC_PLAN_CHECK=1 NWC_PLAN_WHO=b|k<i>` (a slot's or a kernel's versions, transfers, the buffers packed into
its memory), `NWC_NANWATCH=[h]b` (where a slot's non-finite count or hash changes), `NWC_PLAN_VERBOSE=2|3`,
`NWC_MEM_OVERLAP=cpu` (the overlapped plan on the CPU, its copies in order), `NWC_MEM_RE_ALL=1` (every candidate recomputed).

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

**Readers** (`lib/data.c`): zarr v3 `sharding_indexed` (inner chunks of a shard, the index at the end or start, its `bytes` +
`crc32c` codecs checked; absent chunks, `~0` in the index, and absent shards read as the fill value), the `crc32c` codec and
`volcomp` (`third_party/volcomp/volcomp.h`, volume-compressor's single header, 1.5.0, every mode it has; 128^3 chunks; the scroll corpus stores every
level as shards of 1024^3 holding volcomp chunks of 128^3). The decode unit is the inner chunk; a shard's index is read once
(pread of its tail) and kept, a chunk's bytes are one pread. A read's chunks are fetched and decoded on `NT_READ_THREADS`
threads (default: the CPUs, at most 32) into the array's LRU cache of decoded chunks (`NT_ZARR_CACHE_MB`, default 1 GB;
`nt_arr_cache`; a chunk being decoded is waited for, not decoded twice), so the tiles' overlapping halos decode a chunk once;
u8 / u16 to f32 rows convert without the generic per-element path. A u8 volcomp box that the cache's cap does not hold (`vc_box`;
`nt_arr_cache(a, 0)`: every box of 8 chunks and more, from the second read on) goes past the cache: a layer of chunks at a time straight
into a buffer of 130 planes, of the rim's chunks only the 16^3 blocks the box and its deblocking touch, deblocked there and copied
out, all steps on all threads; the same bytes. A window of 1024^3 at q 8 (PHercParis3, 2.4 um): 6.0 to 7.4 -> 2.2 to 2.9 core-seconds
(half of it had been the deblocking, one thread's work), 1.2 GB less memory. `nwc test zarr_shard zarr_volcomp zarr_volcomp_box zarr_volcomp_modes`: sharded fixtures
written in C (raw, zstd, blosc, gzip inner codecs, crc32c, index at either end, an absent chunk and shard, a corrupt index
refused), lossless volcomp read back exactly, a winding volume's two arrays (modes "predict" and "labels") too, and a net over a sharded volcomp volume equal to the same volume from host memory,
dense and with a sharded mask (tiles placed, batches of 2).

**Active tiles** (`src/tile.c`): the tiles to run are the grid's tiles the mask does not call empty, a compacted list in grid
order (part 1's); skipped regions are never read, have no step and no device copy. `opts.batch` tiles a step: a reader thread
gathers the tiles' inputs (tiles `skip_below` finds empty take no place) into a contiguous [B][cin][T] buffer, NSLOT = 3
batches ahead of the device (each zarr read decoding on its own threads, above), and a writer thread scatters a batch's outputs
while the device runs the next. An exact net under constant blending is written in place (store mode: every tile keeping an
output computes it from the same field, so no weight sums and no full-volume accumulators: 4 (cout + 1) bytes a voxel less); the empty
value is filled first from the net's response to a tile of zeros, taken at the position part 1 takes it (inside the core it must
not depend on the position, checked; within the halo of the volume's border it does: padding), so the result is part 1's and,
where the dilated mask is non-zero, dense's. Other nets keep the weighted blend. Tried and dropped: tiles placed greedily over
the outputs whose field meets the mask instead of the grid. At 256^3 tiles on PHerc0139 it placed as many tiles as the grid
keeps (642), and its off-grid origins (multiples of the period, 8) are not bit-exact on the GPU: bf16 kernels (Winograd at the
1/8 level) round with the position at their own tile phase, 1.8e-2 differences; with 24^3 tiles it placed more tiles than the
grid (1287 vs 960). Window mode (`opts.halo` > 0, `opts.period`): no field analysis (one build gives the scale and channels); a
tile keeps all but `halo` voxels at each side: sliding windows for nets whose field is wider than any tile (the nnU-Net style
surface nets), approximate by nature; `build/examples/nets/<net> volume` runs any net of examples/nets that way over a real
volume, dense and masked. Sub-tile skipping stays `opts.block` (part 1's masked convs, below): its per-tile block scan and the
masking cost more than the inactive blocks inside run tiles save, and it changes outputs near the occupied region's edge.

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

Measured, part 2 (forlindesk2, RTX 5060 Ti, shared with other jobs: the PHerc0139 rows and the reader at a load of 80-110 on
its 32 cores, the PHerc0343P row rerun at 10-30; under load part 1 took 60.0 s, part 2 42.3 s there):
- reader, `sparsevol read` (tiles of 256^3 stepping 154 as the U-Net's halo makes them, read as f32, over a 512x1024x1024 box
  of PHerc0139 inside the scroll, 108 tiles): part 1's reader on the zarr v2 export (blosc zstd) 272 ms a tile; part 2 on the
  same export 30.9 ms (8.8x); on the corpus volume itself (sharded volcomp q 8) 20.0 ms (13.6x; 1 thread 61.4 ms, no cache
  42.2 ms). The export and the volcomp decode are byte for byte equal (level 0 and 5).
- end to end, `sparsevol infer` (the papyrus U-Net, frozen GN, bf16, 256^3 tiles, reading included), boxes of 512x3072x3072
  (4.8 GB of u8); "sparse" is the level-5 mask (dilated by 1) and `skip_below`:

  | volume, box | part 1 dense | part 1 sparse | part 2 dense | part 2 sparse | tiles run | vs part 1 sparse | vs dense |
  |---|---|---|---|---|---|---|---|
  | PHerc0139, z 10240+ (v2 export / volcomp) | 192.4 s | 86.1 s | 144.6 s | 72.2 s (batch 2: 66.7 s) | 467 of 972 | 1.19x (1.29x) | 2.0x |
  | PHerc0343P, z 2560+, y x 1024+ | 180.7 s | 72.5 s | 146.9 s | 42.1 s | 285 of 972 | 1.72x | 3.5x |

  Part 1 read the zarr v2 exports (it cannot read the corpus); part 2 the corpus volumes directly (on the PHerc0139 export:
  dense 137.8 s, sparse 67.7 s). Every sparse output equals dense everywhere (max difference 0). Part 1's sparse runs were
  bound by its reader (210 ms a tile); part 2's by the device: 142-148 ms a 256^3 tile dense or sparse, the reader (2-6 s a
  run on its thread) and the writer (1-6 s) hidden, the device waiting for reads 0.15 s at most in a run. Batches of 2
  tiles gain 8% (fewer, larger launches); the batch's program is another program, so on the GPU its outputs differ from the
  unbatched run's in the last bits (1e-7 relative in `nwc test sparse_tile`); batch 1 is bit for bit dense.
- a surface net, `build/examples/nets/vesuvius_ps128 volume` (net 15, the nnU-Net ResEnc surface / medial U-Net, random
  weights, bf16; window mode: 128^3 tiles keeping all but 16 voxels a side, gaussian blend; 2 output channels), boxes of
  512x2048x2048 (2.1 GB of u8) read from the volcomp corpus, sparse at 4 tiles a step: PHerc0343P z 2560+, y x 1024+: dense
  161.0 s, sparse 63.5 s (840 of 2205 tiles run, 2.5x); PHerc0139 z 10240+, y x 1536+ (all scroll, nothing skipped): 143.7 s
  dense, 117.2 s in batches of 4 (139.4 s one tile a step). Its outputs are not reproducible run to run on the GPU: the instance
  norms' statistics are summed in a varying order (a conv + IN over 32 x 96^3 run three times: 1.5e-5 apart), amplified through dozens of IN layers of
  random weights to 0.25-0.5 between two dense runs, and 1.8 between dense and sparse near the scroll's edges, where tiles of
  little variance amplify most. The skipping itself is exact: `nwc test zarr_volcomp` runs the same window / gaussian path with
  a deterministic net over a sharded volcomp volume, masked equal to dense (difference 0, CPU and GPU).

## Data parallel (NWC_DEVICES)
`NWC_DEVICES=n` (or `nt_set_devices(n)`, n <= 8) trains n replicas of each step, replica r on GPU r mod the device count
(`src/dp.c`). The step is built at one replica's batch: `nt_input_split` takes the global batch and gives replica r its rows;
`nt_grad` wraps each parameter's gradient in an all-reduce (the mean over the replicas, `OP_ALLREDUCE`), lowered as a copy
kernel placed right after the gradient's last kernel. The program runs once per replica (its own stream, arena, inputs,
copies of the parameters and, where the plan offloads, its own pinned host memory, copy streams and events: plan.c `jxstate`;
kernels launched one by one, no graph replay), each replica's kernels launched by a host thread of its own.

The all-reduces go by buckets (`NWC_DP_ALGO=bucket`, the default): the gradients, in the order their copy kernels run, are
grouped into buckets of up to `NWC_DP_BUCKET_MB` (32) MB, closed before a gradient whose copy kernel comes at or after the
first reader of one already in; a gradient that is not a float arena buffer, or as large as a bucket, is a bucket alone,
reduced in place, the others packed into a buffer of the replica's. After a bucket's last copy kernel the replica's thread
records it ready on its compute stream; the calling thread takes the buckets in order, once every replica has one ready, and
enqueues on the replicas' communication streams: pack, then (staged) the bucket to the replica's pinned host buffer; a pull
reduce-scatter (replica r copies chunk r of each other replica's bucket, from its host buffer or by peer access, and one kernel
sums the n in replica order, times 1 / n; staged: the reduced chunk back to its host buffer); a pull all-gather; once every
replica has gathered, unpack, "done". Each phase waits only on the other replicas' events of the phase before: 3 (n - 1)
waits a replica and bucket, where the ring (`NWC_DP_ALGO=ring`: per gradient, 2 (n - 1) stages of n^2 waits, from the thread
that also launched every replica's kernels) needed thousands a step. A compute stream waits for a bucket only before the
first kernel that reads it (the optimiser). Copies go peer to peer when every pair of devices allows it, else everything
through pinned host memory (`NWC_DP_P2P=0` forces this, `NWC_DP_SAMEDEV=1` puts every replica on GPU 0). GeForce cards have
no peer access at all (RTX 5060 Ti, RTX 5090: `cudaDeviceCanAccessPeer` 0, error 217 on enabling it), so on those boxes the
staged path is the only one. Every replica takes the same optimiser step on the same reduced bytes (each chunk summed once,
by its owner), so the replicas stay bit for bit equal. `nt_out` gives the mean over the replicas (the global batch's loss
for a mean loss); batch statistics are per replica; no `nt_read` inside the step. The CPU backend runs the replicas one
after the other. `nwc test dp_cpu dp_gpu`: 2 and 4 replicas against one at the global batch, SGD and AdamW (the GPU's AdamW
staged), small buckets, and host offload in the replicas (`NWC_PLAN=offload` under a small `NWC_VRAM`), 4 steps: parameters
within 2e-4 relative. `NWC_DP_PROFILE=1` prints, at exit, replica 0's device time a step, the time its communication stream
spends in all-reduces and how long its compute stream stalled for them; `NWC_DP_VERBOSE=1` the buckets.

vast 4x RTX 5090 (PCIe 4.0 x16 each, staged: no peer access; NWC_TUNE / NWC_SEARCH cached on a cold cache, so untuned),
the batch per replica fixed at 1, median step ms (throughput against one GPU), and the all-reduce's communication-stream
time a step:

| net | 1 GPU | 2, ring | 2, bucket | 4, ring | 4, bucket | all-reduce | 4: ring / bucket comm ms |
|---|---|---|---|---|---|---|---|
| ink3d 256^3 (dino_guided) | 738 | 738 (2.00x) | 738 (2.00x) | 798 (3.70x) | 761 (3.88x) | 568 MB | 475 / 74 |
| megadv ssl full 192^3, bf16, recompute | 1525 | 1535 | 1536 (1.99x) | 1545 | 1536 (3.97x) | 424 MB | 740 / 200 |

ssl in f32 (recompute alone, no offload: it fits 32 GB with mega's head sizes): 1760 ms at x1, 1762 at x4 (3.99x). The
PCIe floor of that box with all four GPUs copying both ways at once: 15.5 GB/s a GPU and direction (28 one way); ink3d's
bucketed all-reduce moves 852 MB a GPU each way in 74 ms, 11.5 GB/s. Buckets of 8 MB: 279 ms; of 128 MB: 53 ms but a
4 ms stall (the last bucket finishes later). The first measurement (a 4x 5090 in Latvia, the ring): ink3d 569 -> 692 ms at
x4, replica 0's device time 569 -> 628, the GPUs waiting for the single thread's launches between the ring's calls.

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

## GPU architectures (Ampere, Ada, Blackwell)

`nwc_gpu_arch()` (`src/cc.c`) is device 0's compute capability x 10 (`NWC_CUDA_ARCH` overrides; 1200 on mcuda's emulator);
mcc compiles for it (`--cuda-arch=860`, `890`, `1200a`; mcc refuses an instruction the target lacks, naming the GPU it needs,
and its own SASS backend, nwc's default (`NWC_SASS=own`), is used on sm_120, sm_100 / sm_103 and Ampere / Ada (sm_80, sm_86, sm_89; 2026-12-26, microc 6290473: the suite of 253 tests in its
four modes on an RTX 3090 and an RTX 4070 Ti Super), the driver's ptxas elsewhere and for a kernel it
refuses, each logged). What the kernels use (`nwc_gpu_has`):

- sm_120a: the block-scaled `mma.m16n8k32.kind::mxf8f6f4` for an fp8 / mx4 input of a direct conv; e4m3 / e2m1 `cvt`.
- sm_89: no block scale. `emit_fwd_mx` runs the plain `mma.m16n8k32.f32.e4m3.e4m3` into zeroed sums and adds them into the
  accumulator times the row's (weight) and column's (voxel) scales, 2^(ea + eb), one 32-channel k block a mma (`DC_F8MMA`;
  the weight packing is the same, a lane reads the scales of lanes 4g, 4g + 1). e4m3 `cvt`; e2m1 in software. Ada's e4m3 mma
  accumulates in reduced precision, so its sums differ from the reference's by ~1e-5 relative (act_quant's tolerance there).
- sm_80 / sm_86: no fp8 mma: an fp8 / mx4 input is decoded to bf16 in staging (the `NWC_NO_MXMMA` path), the staged rounding
  of GN + SiLU (`nwc_act_staged`) is a stored QST kernel instead, every codec is `src/mxq.inc`'s software one.

The generated source picks codecs by `__CUDA_ARCH__`; the lowering key and the compile cache carry the arch; tuner, schedule
and calibration caches key on the GPU's name already. The roofline's per-SM rate is per arch (`mac_rate`, `src/jit.c`): bf16 /
f32-accumulate 256 MACs a clock on GeForce sm_86 / sm_89 / sm_120, 512 on the professional Ampere / Ada cards, 1024 on A100;
fp8 twice bf16 on Ada (sm_120 keeps 1024).

Measured (RunPod, 2026-12-08; `convbench 64 128`, min ms; nets with `NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`, step ms and the
sum of the kernels' floors under `NWC_PROFILE=1`; 4090 min of 5 steps, A4000 median). Calibration: RTX 4090 (sm_89) 1008 GB/s, 128 SMs at 2626 MHz: bf16 86.0,
fp8 172.1 TMAC/s; RTX A4000 (sm_86) 448 GB/s, 48 SMs at 1596 MHz: bf16 39.2 TMAC/s.

| conv 3^3 (TFLOP/s) | 4090 bf16 | 4090 fp8 | A4000 bf16 | A4000 fp8 |
|---|---|---|---|---|
| P64 C16 fwd / dgrad / wgrad | 55 / 47 / 37 | 54 / 42 / 35 | 13.4 / 12.8 / 13.4 | 11.0 / 10.6 / 9.7 |
| P64 C32 | 73 / 71 / 53 | 94 / 89 / 60 | 24.0 / 24.7 / 23.1 | 20.1 / 20.1 / 17.9 |
| P64 C64 | 96 / 94 / 79 | 122 / 122 / 83 | 37.7 / 37.6 / 32.6 | 34.5 / 34.5 / 23.3 |
| P128 C16 | 38 / 37 / 40 | 41 / 41 / 42 | 14.1 / 14.1 / 15.7 | 11.1 / 11.1 / 10.6 |
| P128 C32 | 66 / 66 / 64 | 84 / 84 / 70 | 25.4 / 25.4 / 25.4 | 21.9 / 21.9 / 18.9 |
| P128 C64 | 91 / 96 / 85 | 126 / 125 / 91 | 34.6 / 34.3 / 26.4 | 30.3 / 32.2 / 18.9 |

| net, step ms (floor ms) | 4090 train | 4090 infer | A4000 train | A4000 infer |
|---|---|---|---|---|
| ufsm_tiny 2x4x96^3 | 46.4 (17.2) | 14.2 (3.2) | 141.7 (38.5) | 29.6 (7.1) |
| ultra 128^3 | 79.9 (46.6) | 30.4 (11.3) | 211.3 (103.2) | 66.7 (24.8) |
| wind96 4x128^3 | 108.4 (42.1) | 55.3 (7.8) | 319.5 (93.9) | 85.9 (17.3) |
| ufsm_tiny `NWC_ACT=fp8` | 40.0 (10.2) | | 162.5 (25.9) | |

fp8 pays on Ada (e4m3 mma, 1.3x the bf16 conv at 64 channels); on Ampere it only halves the stored bytes (the decode in
staging and the software encode in the epilogue cost more than the reads saved at these sizes).

### Tuning on Ada and Ampere (RTX 4090, RTX A5000; RunPod 2026-12-09)

- "GEMMs at 0.02-0.2 TFLOP/s" was the CPU backend: `NWC_BACKEND` defaulted to `cpu` then (now: the GPU when there is one), so a net run without
  `NWC_BACKEND=gpu` lowers every conv to an im2col GEMM on the host (ufsm_tiny train 26 s a step on the 4090 pod's CPU).
  On the GPU no op falls to a pathological path.
- The conv tuner could crash a fresh tuning with the driver's ptxas (error 700 at the next load; 3 of 3 runs of a 64^3 x 64
  weight gradient on the 4090): while a kernel's next round compiled, the keep-warm launch took `m[fast]`, already replaced
  by a new round's module, with the old round's grid and shared bytes. Fixed (`tune_convs` keeps the fastest launch apart).
- Budgets: sm_86 / sm_89 have sm_120's 64K registers and 99 KB of shared memory a block (100 KB an SM), so no plan of
  sm_120's is out of reach there; only sm_80's 163 KB is left unused (plans stop at 99 KB). The staged operands are f32
  expressions converted on the way (cp.async copies bytes only); the stored fp8 / mx4 operands already stage by
  cp.async in a ring of up to 2 stages, chosen per device by the tuner.
- Ada defaults (`conv_cu.c` `sm8x_wg`, `NWC_ARCH_TILES=0` off): the bf16 weight gradient takes one n tile a warp at 16 / 32 input
  channels and half the voxel chunks. Ampere keeps sm_120's (a cube net's step on an RTX 3090: 135.8 ms, 139.2 with
  Ada's; the chunks were neutral on the A5000's nets). Until 2026-12-26 Ada also had, from the 4090's tuner, Winograd 4 planes a block with its staging double buffered,
  the 16-channel forward 2 planes a block and GEMM tiles of at most 64 x 128 where both sides pass 128. The kernels have changed
  since, and all three had become losses (see "Four cards, seven jobs" below): gone.
- e4m3 decode on sm_80 / sm_86 branch free through f16 (exact). fp4 / mx4: Ada widens e2m1 to e4m3 onto its fp8 mma, Ampere
  decodes to bf16; `NWC_PREC=search` on the 4090 stores every site fp8, none mx4 (ufsm_tiny x1.18, ultra x1.21 against f32).
  On the A5000 `NWC_ACT=fp8` train steps went 77.3 / 183.3 / 176.1 -> 72.3 / 163.1 / 164.2 ms (ufsm_tiny / ultra / wind96)
  with the decode, still slower than bf16 (61.7 / 155.3 / 134.8): there fp8 storage only pays where memory is short, and the
  precision search, which times its candidates, is what should choose it (its A5000 run was cut off with the pod).

Kernel classes over the 7 nets below, train + infer, untuned (`NWC_GEMM=bf16 NWC_TUNE=0 NWC_SEARCH=0`), before -> after;
% of peak = achieved MACs over the bf16 rate (4090 85.0 TMAC/s, A5000 58.5), floor / ms = the roofline's share:

| class | 4090 ms | 4090 % of peak | 4090 floor / ms | A5000 ms | A5000 % of peak |
|---|---|---|---|---|---|
| gemm (1471) | 296 -> 260 | 30 -> 34 % | 35 -> 39 % | 634 -> 642 | 21 -> 20 % |
| dconv bf16 forward (90) | 62 -> 61 | 35 -> 36 % | 50 % | 133 | 24 % |
| dconv weight gradient (115) | 62 -> 52 | 29 -> 35 % | 32 -> 38 % | 116 | 23 % |
| Winograd forward (80) | 20.5 -> 19.5 | 75 -> 79 % | 75 -> 79 % | 50 | 45 % |
| data gradient bf16 (31) | 20.7 -> 20.3 | 47 -> 48 % | 63 % | 39 | 37 % |
| attention backward (80) | 22.4 | 7 % | 35 % | 61 | 4 % |
| maps (8845) | 295 -> 300 | | 95 % | 505 -> 499 | |

Step ms (min of 5), before -> after:

| net | 4090 train | 4090 infer | A5000 train | A5000 infer |
|---|---|---|---|---|
| ufsm_tiny 2x4x96^3 | 34.2 -> 31.8 | 11.5 -> 10.0 | 62.3 -> 61.7 | 19.9 -> 19.7 |
| ultra 128^3 | 74.4 -> 70.0 | 21.9 -> 19.7 | 152.7 -> 155.3 | 45.5 -> 45.8 |
| wind96 4x128^3 | 80.4 -> 73.6 | 26.0 -> 24.5 | 135.9 -> 134.8 | 41.6 -> 39.1 |
| restore 128^3 | 38.0 -> 37.0 | 10.3 -> 9.4 | 68.5 -> 67.9 | 20.0 -> 18.2 |
| dinovol_vit 16x96^3 | 321.5 -> 306.9 | 62.6 -> 57.5 | 660.1 -> 678.5 | 133.8 -> 124.6 |
| timesformer 32x26x64^2 | 85.0 -> 79.4 | 24.9 -> 21.5 | 182.3 -> 185.8 | 53.3 -> 48.0 |
| primus 2x128^3 | 155.4 -> 153.1 | 56.1 -> 58.5 | 263.3 -> 251.7 | 99.8 -> 97.4 |

(The A5000's "after" ran with the Ada GEMM heuristic on as well, since dropped there: its changes are within run-to-run noise,
2-5 % on these pods.) What is left: the GEMM's staging (scalar f32 loads, a convert, a 32-bit store per pair) holds it to 30-40 %
of the tensor rate, worst on the professional Ampere cards whose mma is twice the GeForce rate; vector loads of contiguous
operands are the next step there. PyTorch was not compared: the pod image has no glibc (no Python, no torch wheels).

### Four cards, seven jobs (2026-12-26)

The same package, inputs and commands on rented single cards, `NWC_TUNE=0 NWC_SEARCH=0`, mcc 6290473, own SASS; ms a tile or a step,
the median of three rounds that stay within 1 % of each other. reader5@v5: tiles of a 21 x 1300 x 1700 volume, batch 1; WSM: winding
surface model v3, tiles of 192^3, the decoder in 8 bits or all bf16; cube net: a training step on two 192^3 crops; 3D ink net: a training
step at 512^3 with bf16 maps. The RTX 4070 Ti Super's column is a card at 2610 MHz measured before Ada's shapes went (50.4, 169.3, 175.8,
123, 105, 294.5), times what the change won on another at 2340 (below).

| ms (tuned) | RTX 3090 | RTX 4070 Ti Super | RTX 5060 Ti | RTX 5090 |
|---|---|---|---|---|
| reader5@v5, mixed | 45.4 (44.6) | 39.7 | 53.1 (52.3) | 16.7 (16.1) |
| WSM, decoder 8 bits | 205.5 | 164.5 | 247.1 (242.9) | 60.2 (60.4) |
| WSM, bf16 | 189.6 (189.9) | 166.4 | 276.2 (273.1) | 66.7 (66.5) |
| cube net, bf16 | 131 (134.5) | 117 | 178 (179.5) | 49 (48) |
| cube net, 8 bits | 144 | 105 | 125 (122) | 37 (37) |
| 3D ink net | 293.8 (285.1) | 278.5 | 440.4 (424.1) | 119.3 (113.9) |

| share of the hardware limit | RTX 3090 | RTX 4070 Ti Super | RTX 5060 Ti | RTX 5090 |
|---|---|---|---|---|
| reader5@v5, mixed | .50 | .57 | .68 | .46 |
| WSM, decoder 8 bits | .66 | .70 | .76 | .69 |
| WSM, bf16 | .72 | .78 | .80 | .74 |
| cube net, bf16 | .53 | .63 | .66 | .58 |
| cube net, 8 bits | .48 | .56 | .61 | .53 |
| 3D ink net | .58 | .65 | .65 | .61 |

- **Share of the hardware limit**: each kernel's floor (its bytes at the card's bandwidth, its multiply-adds at 256 bf16 a clock an SM - 512 e4m3
  on Ada, 1024 mxf8 on sm_120 - and the clock it ran at, whichever is longer; no kernel counted above 1), summed, over the time in
  kernels. It falls with the size of the card more than with its age: the 5090 stands where the 3090 does, the 4070 Ti Super between them and
  the 5060 Ti. Small kernels (reader5's maps and convs of 1-2 ms) lose the most on the wide cards.
- **Rates in registers alone** (m16n8k16, multiply-adds a clock an SM): bf16 with f32 sums 253 on a 3090, 254 on the 4070 Ti Super, 253 on the
  5060 Ti; f16 with f32 sums 243 on the first two; f16 with f16 sums 457, 458 and 467. `mac_rate`'s 214 for sm_120 is what a 5060 Ti sustains against
  2810 MHz with every SM busy, not its rate a clock.
- **Flat convs of many channels** (`conv_cu.c` plan, `NWC_CONV_FLAT=0`: as before) lost the most on the 5090: a U-Net's lower levels give it a block an
  SM or fewer, and a block's time was the wait for the weights, 10 us a 32-channel chunk on any card (640 x 320 at 24^2: .182 ms on the 5060 Ti,
  .200 on the 5090). Now 3^2 convs from 256 input channels (from 128 where there are at most 5 blocks an SM) run in blocks of 32 output channels, 1^2
  ones from 384 (at most 5 blocks an SM) in chunks of 64, both with the next chunk staged while one is multiplied, one block an SM. RTX 5090,
  one V5 batch of 1: that conv .193 -> .046 ms, 512 x 256 at 48^2 .155 -> .044, the eleven 256 x 256 .87 -> .27; V5 1.730 -> 1.642 s for 96 tiles, at batch 2 1.602 -> 1.571, at 4 the same. The
  same bits in the maps. No gain to tell on the RTX 5080 Laptop (V5 2.340 -> 2.327 s, V3 none): the fewer units, the more blocks each has.
- **Blocks of 96 output channels** (`conv_cu.c` plan, `NWC_BM96=0`, `NWC_WINO96`): 96 channels ran as two blocks of 64, a quarter of the
  mma on zeros. In one block of 96, and at 1^3 in blocks of 128 or 96 of one plane: Studio in `mixed` on an RTX 5080 Laptop 4.43 -> 4.05 s
  (80 windows of 256, medians of 4), in 16 bits on a 4070 Ti Super 4.78 -> 4.57 s, 10.42 -> 9.92 in windows of 128 (RTX 3090 6.28 -> 5.98 and 13.63 -> 13.05); V5 there 3.277 -> 3.242,
  the 3D ink net's step 250 -> 246.5 ms at 512^3, WSM and the cube net the same. A conv's sums are the same bits; a group norm's statistics are
  added up in another order (Studio's maps at most .004 apart). Winograd in one block of 96 instead of two of 48 transforms its input once:
  95 -> 80 ms for ten convs on the laptop, but Studio 1 % slower on the 4070 Ti Super: Blackwell only. Blocks of 128 there: half as slow again.
- **Flat 3^2 convs of few voxels** (`lower.c` `dconv_ok`): 320 x 320 at 12^2 ran as a GEMM of 25 blocks, .13 ms; direct .05: V3 .495 -> .472 s for 64 windows.
- **An instance norm's statistics in its conv's epilogue** (as a group norm's in 3D) lost where tried, V3 .495 -> .535 s, V5 3.26 -> 3.38: a sum a
  channel is an atomic add a channel and block, while the two passes of their own read the map at the card's bandwidth, .7 ms of V3's 11.3.
- **A profile's tiny kernels cost nothing on the clock.** 130 of V3's 405 kernels a step compute one value a channel (a norm's mean and 1 / std from its
  sums), 14 us each in the profile, 1.8 of 18.3 ms. Done by their readers instead (V3 289 kernels, V5 829 for 1,048): the profile's sum fell to
  16.4 ms, but V3, V4 and V5 took the same time on an RTX 5080 Laptop (four rounds in turns, V5 1 % more). The profile waits after every kernel;
  a run does not. Not kept.
- **V5's batch**: 96 tiles at batch 1, 2, 4, 8 take 1.73, 1.60, 1.65, 1.85 s on the 5090, 3.79, 3.67, 3.65, 3.83 on a 4070 Ti Super; no gain on the RTX 5080
  Laptop.
- **Winograd's products in 16-bit programs** (`NWC_WINO_F16`, `lower.c` `nwc_wino_f16`): f16 on Blackwell, bf16 on Ampere and Ada since 2026-12-26. V5, 96
  tiles at batch 2, f16 -> bf16: RTX 3090 4.34 -> 4.12 s, 4070 Ti Super 3.70 -> 3.49 (mixed: 3.68 -> 3.47; its 30 Winograd kernels 26.7 -> 21.9 ms a
  run), RTX 5080 Laptop no difference beyond its spread (2.07 - 2.19 s). Studio on the 4070 Ti Super: the same, 12.71 and 12.69 s. The maps of the two:
  V5 r .999995 or better, at most .0039 apart, .0002 in the mean; Studio r .9997, at most .015, .0006 in the mean.
- **The day's three changes on Ada** (convs of flat windows, the weight gradient's g stored once, large kernels' sizes in the text), the 4070 Ti Super again, off -> on:
  Reader V3 at batch 1 1.016 -> .933 s for 96 tiles, at batch 4 the same; the cube step .124 -> .120 s; WSM .1676 -> .1658 s a tile (8-bit decoder
  .1645 -> .1628); V5 3.70 -> 3.68; the 3D ink step 299.5 -> 295.1 ms; the critic within its spread (128 - 139 ms). The same bits in V5's maps and WSM's tiles.
- **8 bits**: on Ampere, which has no such mma, the 8-bit decoder and the 8-bit cube step lose 8 % and 10 %: bf16 there. On Ada the cube step wins
  10 %, the decoder 1 %.
- **Ada's own shapes against sm_120's** (`NWC_ARCH_TILES`, one RTX 4070 Ti Super, time in kernels): Winograd kernels 25.2 -> 16.2 ms of a V5
  tile, 26.7 -> 19.2 of a WSM tile in bf16, 70.7 -> 57.7 of the 3D ink step; 16-channel forward convs 7.8 -> 4.8 (V5); GEMMs over 128 a side
  31.6 -> 28.8 (WSM). The weight gradient keeps its own: 35.2 -> 28.5 ms of the cube step, both rules together (one n tile a warp alone
  loses 15 %). On the clock: V5 56.3 -> 44.3 ms a tile, WSM 185.4 -> 180.1, 3D ink 360.8 -> 341.2, the outputs within the same bounds of an
  RTX 5080's (V5's maps at most .0037 apart).
- **Tuning** wins little on top: 3D ink 3-5 %, V5 1-4 %, WSM -1 to 2 %, the cube step in bf16 -3 to 2 %. A kernel timed alone is not the kernel in
  the step. The picks of these jobs for the 5060 Ti, the 4070 Ti Super and the 5090 are in
  `src/tune_picks.inc`, which saves a fresh machine the search (15-90 s a job).
- **Clocks**: mcuda gave every card the 5060 Ti's clocks. With the true ones V5, WSM and the 3D ink net compile to the same kernels (159 files
  for the 3090, 156 for the 4070 Ti Super): the figures only reach the profile's floors, the graph optimiser and the precision search. nwc
  measures the SMs' clock itself, under load until it stops climbing.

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

### NVIDIA compute-sanitizer on our kernels (forlindesk2, /data/nwc-san)
compute-sanitizer (memcheck, racecheck, initcheck, synccheck; /usr/local/cuda-13/bin) checks the cubins our own SASS
makes: mcudahw loads them through libcuda, which the tool instruments. It injects through LD_PRELOAD, which the usual
static nwc ignores ("terminated before first instrumented API call"), so it needs nwc built against glibc,
dynamically:
- `sh /data/nwc-san/csbuild.sh ~/.local/mcc-<rev> MICROC [NWC]` (MICROC: a microc checkout at that rev) builds
  mcudahw on glibc (NWC/cs-hw), `NWC/build-glibc/nwc` and `build-glibc/examples/winding`, and `NWC/mccg-dir/mcc`, the
  compiler nwc's JIT must call (`NWC_MCC`): C against glibc, its CPU kernels' .so linked `-nostdlib` (glibc's dlopen
  refuses mcc's libc.so). Give it a cache of its own (`NWC_CACHE`): its .so files differ; GPU entries can be copied.
- `sh /data/nwc-san/csan.sh TOOL OUT build-glibc/nwc test NAME`: the test dry (compiles, no lock), then under the
  tool on gpu1 through scripts/gpurun.sh; `csw.sh`: winding infer on the f32 reference (`KERNELS`, `TOOLS`, `BISECT`).
- `--kernel-name kns=NAME` (repeatable) keeps the slow instrumentation to the kernels in question.
- `MCUDA_SASS_BISECT` hashes the module's PTX, which is mcc's: a value found with one mcc selects nothing with another.
First findings (mcc cc8e81e, untuned): attn_fused clean on all four tools; the winding attention drift was a stale
zero-register table in px (deterministic, so nothing for the sanitizers), not a race.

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

### One C file: nt_export_c

`src/export.c` writes, `frozen/one.c` is the template: its `nwcx_` becomes the net's name, and three marks are replaced by the head
comment, the CPU's kernels and the tables. `opts.step` is run once for each target between `nt_freeze_begin` and the end, so the net
is lowered anew for each; the programs' inputs, outputs and parameters are compared by name, shape and type, and any difference
refuses the export.

- **CPU kernels**: emit.c's text, with what only mcc or GCC takes rewritten (the vector libm table cut, atomics behind macros, the
  AVX2 GEMM kernel beside a plain form for `-DNET_NO_AVX2`). A construct the writer does not know refuses the export.
- **GPU kernels**: each kernel's own PTX as mcuda gives it to the assembler (`MCUDA_DUMP`), assembled by `px_cubin` for the
  generation asked for. A kernel our assembler refuses is embedded as PTX, and the head counts them. The launches are `jprog.plan`'s
  (clear, operand maxima, preparation, kernel, finish). The second run is captured as a CUDA graph and replayed.
  `-DNET_NO_GRAPH` leaves that out.
- **Other generations** (`opts.archs`): `nwc_set_gpu_arch` lowers for them, `nwc_freeze_dry` stops the step after it is compiled and
  planned. That code is not run here, and the head says so. PTX (`opts.ptx`) of an 8.x generation runs on every later GPU; from
  9.0 on mcc's targets are of one generation ("a").
- **Data in the file** (kernels, fixed inputs, weights with `opts.embed`): base 85 in strings of 13,000 characters, 1.25 bytes a byte.
  10 MB of data compiles in 0.9 s with clang and with MSVC (octal strings: a 40 MB source, 0.9 and 1.2 s; an array of 64-bit
  numbers: 2.5 s and 486 MB of the compiler's memory). At 100, 400 and 1600 MB: clang 5.5, 18.6 and 80 s; MSVC 4.5 and 16 s with
  0.7 and 2.6 GB of memory; stopped at 1600 MB after 26 minutes, unfinished. clang's 1600 MB program was built, not run. So
  up to 400 MB is measured with both; over that the export says so, and over 1500 MB it refuses (a Windows program ends at 2 GB).
- **Weights**: safetensors, mapped, taken by name with shape and type checked.
- **Privacy**: the export is refused when the home directory, user name, working directory or host name is in the text or a kernel.
- **Memory**: `net_alloc` gives page-locked memory, which the GPU copies directly; other pointers work and cost a copy.

The tests build the file with every compiler found and run it in an empty directory with an empty environment: the GPU's output
must be the JIT's, bit for bit; the CPU's within 1e-5 of the largest value, of the JIT's and of the reference's.

### Quantisation at the producers (fp8 / mx4)

The quantisation is placed at the producers (ufsm's dataflow; `NWC_ACT_AT=in`: the operand placement above). A conv output a
group norm reads (`nt_group_norm`, with or without a broadcast bias between) is stored by the conv's own epilogue (`kern qo`:
the block maximum shuffled across the lanes that hold a block's channels, the group statistics summed from the stored values),
and the norm + activation of stored tensors that feeds a direct conv is never written: fp8 / mx4 round it to MX blocks in the
conv's staging (`nwc_act_staged`, kern dmx 3 / 4, profile name `mxf8q` / `mxf4q`: up to 4 (e4m3) or 8 (e2m1) lanes a halo
position, 8 channels each, the stored input read 8 codes a load) onto the block-scaled mma: e4m3 on `kind::mxf8f6f4`, e2m1
written as the stored nibbles lie (a lane a word, lanes 0-3 / 4-7 the 64-channel chunk's two scales) onto `kind::mxf4` with
e2m1 weights, as a stored mx4 input (`NWC_MXF4=0`: both widened to e4m3 codes onto the e4m3 mma with e4m3 weights, `mx4f8` /
`mx4q`). The reference sees the same rounding as a stored OP_QUANT
(bit exact), the weight gradient reads the unrounded expression (bf16 mma, as without NWC_ACT). Backward, the data gradient of
such an operand is stored by its conv's epilogue, and the output gradient computed from stored tensors is rounded (stochastically
under `NWC_ACT_SR=1`) in the data-gradient conv's staging when it reads one stored tensor; one reading several (a group norm's
gradient) gets a store kernel. Group-norm sums over a channels-last stored tensor run their threads along the channels
(`kern rperm`: 0.34 -> 0.12 ms at 64^3 x 64). Strided convs (the implicit GEMM) keep the operand placement. e2m1 codes decode in
three integer operations, not a compare chain (the mx4-staged forward 32x32 at 128^3: 3.55 -> 2.46 ms). On an RTX 5060 Ti
(untuned, min ms, main -> this): ufsm's `bench_f4conv` chain as `convbench -g P C` (docs/convbench.md) at 128^3 x 32 fp8 31.0
-> 21.5, mx4 32.7 -> 19.0; netbench train steps ufsm_tiny fp8 127.8 -> 110.2, mx4 136.7 -> 110.0, ultra fp8 174.0 -> 161.1,
mx4 219.6 -> 171.4 (ufsm: ufsm_tiny 31 ms fp8). Not done: a native fp8 weight gradient (tried on the laptop 5080: 1.6-2.4 ms against bf16's 1.3 at 64^3 x 64, its per-32-voxel requantising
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
would overrun is not begun; one whose roofline floor, each kernel at 1.2 x the spec bandwidth and 1.5 x the driver's clock, is
above the best's time is not built, and a candidate's timing stops at a run 1.3 x the best's); `NWC_SEARCH=0` off, `=1` on for any step; `NWC_SCHED=<bits>` forces a schedule;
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


### Low precision in training: what holds, what was left (2026-12-24)

The test: the gradient at fixed weights on fixed crops against full f32's (`NWC_GEMM=f32 NWC_PREC=f32`); pass at a cosine of .999 and more on
every crop, tensors under .99 holding 1 % of the squared norm at most. It clears a format for a loss-curve test, not for training: WSM v3's
`auto` passes at its released weights (.9993) and fails after 300 training steps (.9934).

- fp8's error comes from the forward pass. In a 3D ink U-Net and in WSM v3 fp8 gradients alone pass (.9994 and more); fp8 activations and weights
  of the full-resolution layers do not, nor does any part of WSM's forward pass (.45 - .996). A mix picked on four crops (fp8 but for the
  full-resolution encoder, step -16 % against bf16) passed there by .00003 and failed on eight fresh ones (.9987).
- **The attention's backward in 8 bits**, `NWC_ATTN_FP8_BWD=1` (the products for V and P in block-scaled e4m3) and `=2` (K and Q too), off by
  default. WSM v3's training step on an RTX 5060 Ti, three interleaved rounds against auto: 1667 -> 1614 ms (-3.2 %) and 1601 ms (-4.0 %);
  the kernel itself 276 -> 222 and 208 ms a step. Both pass the test at v3's weights (.9993 and .9991 at least); no loss curve was run, the
  gain being small. The fp8 forward fails (.988 - .991), and with only P V in fp8 narrowly (.9989).
- **f16 sums in the direct bf16 convs** (`mma` products with f16 accumulation, added to f32 sums a chunk at a time) and stores gathered 16 bytes
  at a time: tried and not landed (519fe27). No faster in the winding net or the ink net (1034-1048 against 1045-1061 ms a step at 512^3),
  and the ink net's loss on the same data came out at 1.65 for 1.09.
- **Maps stored in bf16** (`NWC_STORE_BF16=MB`), a trained winding U-Net of 3.3 M parameters, four crops of 512^3: at 40 MB the gradient's
  cosine to the same step with f32 maps is .999995 and more and the loss within .0004. At 4 MB the loss was .3 to 1.1 % too high (1.2024
  for 1.1935): the net's one-channel answer stays f32 as `[1][1][d][h][w]`, but the loss brings it to `[d][h][w]`, takes its label off
  and subtracts neighbours, and in that shape it was rounded. Such a field now stays f32 whatever its shape (`few_mark`): at 4 and at
  .1 MB the loss is within .0005 and the cosine .99999, against .99996 between bf16 and f32 products. A dozen steps on noise had shown
  no difference: check a setting at trained weights on real crops. A mask of one channel expanded to a map's channels is no such field: a norm over
  the cells that hold scan had its maps in f32 for it, 12 of 4.3 to 12.9 GB at 1024^3 in a wider net, until `few_mark` stopped at the expand. RTX 5080 Laptop at 512^3: 237 -> 198 ms a step and 5.9 -> 3.2 GB.
- **An idea, not built: a weight as the sum of two e4m3 terms**, the rounded weight and its rounded remainder, each a block-scaled mma pass on the
  same fp8 operand. It would take the 8-bit weights' error away at half of fp8's mma rate, by the rates (1021 against 256 products a clock an SM)
  still about twice bf16's; the activations' own rounding stays. An estimate: staging, memory and the second accumulation are not in it, and
  some 40 % of the ink net's bf16 step is maps and stores, not convs.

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

**Transposable masks: the data gradient on the sparse mma.** The data gradient's weights are the transpose, 2:4 along the
output channels. `nt_sparse24t(w)` keeps, of each 4 x 4 block of (output, input) channels at a tap, the pattern with 2 kept
in each row and each column (90 of them) of the largest sum of |w|, so both the weights and their transpose are 2:4 along
their input channels. It is one reduction kernel: per block and pattern the score (the 16 |w| times the pattern's column of
a [16][90] 0 / 1 table), keyed floor(2^16 S / the block's sum) 128 + 127 - p (exact in f32), the maximum the best pattern
(scores within 2^-16 of the block's sum of each other tie: the first); the mask is a gather from the table. nt_conv marks
such a conv `NWC_CSP_CI | NWC_CSP_CO`, its data gradient gets `NWC_CSP_CI` and runs on the same sparse kernel (the CONVW
kernel packs the flipped, transposed weights the way it packs the forward's). The weight gradient stays dense (its output is
the dense gradient).

**fp8 (`NWC_ACT=fp8`).** `mma.sp::ordered_metadata ... m16n8k64 ... kind::mxf8f6f4.block_scale.scale_vec::1X` e4m3 (sm_120a):
2:4, but one ue8m0 scale for all 64 of K, where nwc's block is 32 channels. The packing kernel (`emit_pack_mxsp`) scales
a (row, tap, 64-channel chunk) as one block. The activation's two 32-channel scales become one: when the staging rounds the
input itself (`mxf8spq`, kern dmx 3) its shuffled maximum spans the 64 channels (one scale, as the 1X mma wants); from a
stored e4m3 tensor (`mxf8sp`, a data gradient) a pass over the staged chunk rounds the block of the smaller scale again
under the larger (`dc_e4m3_shr`) and the mma reads the larger byte. Either way the input is rounded more coarsely than
nwc_act_staged's reference (64-channel blocks), within the tests' tolerance. Lanes 4g + t: A registers row g + 8 (r & 1),
its nonzeros of K [32 (r >> 1) + 8t, +8); metadata a word a lane, row g + 8 (t & 1), groups 8 (t >> 1) .. + 7 (all lanes:
selector 0x0); scales lane 4g (row g), 4g + 1 (row g + 8). 64-channel steps; Ci a multiple of 64 after padding to 32.

**fp4 (`NWC_ACT=mx4`).** The e2m1 sparse kinds (`kind::mxf4` 2X, `kind::mxf4nvf4` 2X / 4X, m16n8k128) are not 2:4 but
pair-wise 4:8: of each 8 consecutive K, 2 of the 4 pairs kept. `nt_sparse48p(w, 1)` is that mask (the two pairs of the
largest |w_2i| + |w_2i+1|, ties as nt_sparse24, SR-STE), and the kernel uses `kind::mxf4nvf4.block_scale.scale_vec::4X`
with ue8m0 scales: one every 32 of K, nwc's mx4 blocks. A k128 step is a tap pair (2u, 2u + 1) x 64 channels on the dense
mx4 staging (B: two ldmatrix.x4, one a tap; its scale word the two taps' 16-bit words), so a 3^3 conv's 27 taps take 14
sparse mmas a 64-channel chunk where the dense kernel takes 27. Not transposable (a pair-wise pattern along Co would need
its own mask): the data gradient stays dense.

microc (`nwc/sparse24b`, installed as `~/.local/mcc-05dac2a` on forlindesk2): its own SASS lacked `HMMA.SP` (bf16 / f16
m16n8k16 / k32), now selected (and the block-scaled `QMMA.SF.SP` / `OMMA.SF.SP` it had are checked against ptxas); the
mcuda CPU emulator runs `mma.sp::ordered_metadata` (bf16 / f16, e4m3 / e5m2, the block-scaled kinds). nwc's default
(ptxas) needs neither.

RTX 5060 Ti (forlindesk2, sm_120), `NWC_PROFILE=min` kernel ms, tuned, 3^3 conv C -> C at P^3. bf16 (`convbench [-s|-t] -c C
P`, NWC_GEMM=bf16; dense at C >= 64 is Winograd), dense -> 2:4 (forward with -s or -t; the data gradient with -t):

| P | C | fwd dense | fwd 2:4 | dgrad dense | dgrad 2:4t |
|---|---|---|---|---|---|
| 64 | 32 | 0.368 | 0.273 (1.35x) | 0.370 | 0.275 (1.35x) |
| 64 | 64 | 0.967 | 0.834 (1.16x) | 0.965 | 0.831 (1.16x) |
| 64 | 128 | 3.618 | 3.075 (1.18x) | 3.618 | 3.087 (1.17x) |
| 128 | 32 | 2.766 | 2.074 (1.33x) | 2.762 | 2.076 (1.33x) |
| 128 | 64 | 7.823 | 6.842 (1.14x) | 7.827 | 6.825 (1.15x) |
| 128 | 128 | 31.16 | 26.72 (1.17x) | 31.23 | 26.80 (1.17x) |

fp8 and mx4 (`convbench -g P C [t|p]`: conv, activation, conv on the sparse weights; the second conv's forward reads the
staged rounding, `q`; its data gradient a stored e4m3 / e2m1 gradient):

| P | C | fp8 fwd | fp8 fwd 2:4t | fp8 dgrad | fp8 dgrad 2:4t | mx4 fwd | mx4 fwd 4:8p |
|---|---|---|---|---|---|---|---|
| 64 | 64 | 0.521 | 0.393 (1.33x) | 0.510 | 0.421 (1.21x) | 0.377 | 0.351 (1.07x) |
| 64 | 128 | 1.895 | 1.546 (1.23x) | 1.680 | 1.359 (1.24x) | 1.417 | 1.340 (1.06x) |
| 128 | 64 | 4.113 | 3.068 (1.34x) | 3.892 | 3.111 (1.25x) | 2.894 | 2.719 (1.06x) |
| 128 | 128 | 14.90 | 12.27 (1.21x) | 13.38 | 10.67 (1.25x) | 11.32 | 10.66 (1.06x) |

Not 2x anywhere: the B operand (activations) is staged and loaded as dense, only the mma count and the A loads halve; the
mx4 kernel is bound by its staging (the dense one runs at 3x the e2m1 mma floor), so halving its mmas gains least. The
masks are a few small kernels a step (nt_sparse24t: 5, 0.02 ms in all at 64 channels, 0.05 at 128).

Accuracy, tinyconv C 32 on the 5060 Ti (`-s / -t / -p K`: its 2nd conv (and 3rd, -s / -p) sparse from step K), mean loss
of the last 20 of 300 steps: bf16 dense 0.0072, 2:4 from the start 0.0077, from 100 0.0076, transposable 0.0075 / 0.0075;
fp8 dense 0.0073, transposable 0.0072 / 0.0078; mx4 dense 0.0086, pair-wise 4:8 0.0093 / 0.0088. The step at 16^3 is
slower (bf16 0.202 -> 0.244 ms with 2:4t from the start: the mask and packing kernels outweigh the saving at that size).
Per step, `NET_SP24=s|t|p` (every conv with more than 16 input channels), 5060 Ti, patch 128, NWC_TUNE=0 (the tuner faults
on ultra at 8dbce60, sparse or not), min step ms dense -> sparse: ultra bf16 188.7 -> 184.3 (s) / 189.5 (t), fp8 + SR
109.2 -> 113.4 (t), mx4 + SR 92.0 -> 94.2 (p); papyrus bf16 81.0 -> 79.8 (s) / 81.5 (t), fp8 63.5 -> 64.9 (t), mx4 58.0 ->
58.2 (p). About even: untuned, the sparse kernel loses to Winograd at 64^3 x 256 channels (4.08 against 3.39 ms) and a 32 ->
64 data gradient at 128^3 runs at twice its floor (8.2 against the dense 4.8), and ultra's weight gradients, the same
kernels, take 6 ms more in the sparse graph (the same in isolation: what fuses into their operands differs); the losses
over 30 steps of random data match dense.
Earlier (RTX 5090, nt_sparse24, forward only): P 64 C 32 0.096 -> 0.067, C 64 0.323 -> 0.228, C 128 1.136 -> 0.767 ms
against the dense direct conv (not Winograd).
