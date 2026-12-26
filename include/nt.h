#pragma once
/* nt: the nwc tensor API. Every nt_* operation is lazy: it adds a node to the current step's graph and returns at once.
   Nothing is computed until nt_step_end (or a host read, nt_read, which is a graph break). The graph of a step is what
   nwc compiles; with NWC_REF=1 (and, until the JIT exists, always) the reference interpreter runs it in double precision.

   Lifetimes: parameters and optimiser state (nt_param, nt_state) live until nt_free_all; every other tensor belongs to
   the step it was made in and is invalid after nt_step_end.

   Shapes are row-major, up to NT_MAXDIM dimensions. Binary operations broadcast numpy-style. A "real" tensor (NT_F32)
   holds real numbers whose storage format the compiler chooses; nt_quant states a format explicitly. */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { NT_MAXDIM = 8 };

typedef enum {
    NT_F32,   /* real */
    NT_I32,   /* integer */
    NT_U8,    /* byte; comparisons give 0 / 1 in it */
} nt_dtype;

/* storage formats nt_quant rounds to (the value stays real) */
typedef enum {
    NT_FMT_BF16,
    NT_FMT_F16,
    NT_FMT_E4M3,   /* fp8, saturating to +-448 */
    NT_FMT_E5M2,   /* fp8, saturating to +-57344 */
    NT_FMT_MX4,    /* e2m1 values, one ue8m0 scale per 32 consecutive values of the last axis (which must be a multiple of 32) */
    NT_FMT_MX8,    /* e4m3 values, one ue8m0 scale per 32: a storage format only (NWC_ACT=fp8), not for nt_quant */
} nt_fmt;

typedef struct nt_node *nt;

/* ---- steps ---- */
void nt_step_begin(void);
void nt_step_end(void);    /* realises every nt_out and nt_assign of the step, then frees the step's tensors */
/* as nt_step_end, but on the GPU returns once the step is launched (its kernels run while the host builds the next step):
   its nt_out values land in their dst at the next step's end, a parameter read or nt_sync(). Elsewhere (CPU, a host read
   in the step, replicas) the same as nt_step_end */
void nt_step_end_async(void);
void nt_sync(void);        /* waits for a step in flight and delivers its nt_out values */
void nt_free_all(void);    /* frees everything, parameters included */

/* ---- leaves ---- */
nt nt_input(nt_dtype, int rank, const int64_t *shape, const void *data);   /* data: float, int32_t or uint8_t; copied */
nt nt_input_ref(nt_dtype, int rank, const int64_t *shape, const void *data);   /* not copied: unchanged until the step ends */
/* page-locked host memory on the GPU (else malloc): nt_input_ref uploads straight from it, a large f32 nt_out downloads
   straight into it (no staging copy, which a host's memory bandwidth bounds) */
void *nt_host_alloc(size_t bytes);
void nt_host_free(void *);
nt nt_param(const char *name, int rank, const int64_t *shape);             /* real, persistent, zero; trainable */
nt nt_state(const char *name, int rank, const int64_t *shape);             /* real, persistent, zero; not trainable;
   a name that starts with ~: scratch between steps (a batch made on the device), which no checkpoint holds */
nt nt_state_dt(const char *name, nt_dtype dt, int rank, const int64_t *shape);   /* a state of type dt (f32, u8: an 8-bit optimiser's codes); nt_assign casts to it */
/* a parameter stored as bf16 from now on (bf16 master weights): its copies 2 bytes an element, its value rounded to bf16 (nearest
   even) now and at every nt_param_set; a value assigned to it is rounded by the store (nearest even: nt_opt_step rounds its
   updates stochastically first, NWC_MASTER_BF16). Before the first data-parallel step */
void nt_param_bf16(nt p);
/* a transformer's token tensor [...][C] its backward pass reads (a GEMM output, an activation): under NWC_TOK_SITES=1 a precision
   site (NWC_PREC), stored in its format in blocks of 32 along C; else y itself */
nt nt_act_store(nt y);
/* y (any channel count: a 9-channel head, a 1-channel loss map) stored in fmt (NT_FMT_MX8 / MX4: a ue8m0 scale per 32 consecutive
   elements of its row-major order; NT_FMT_BF16) - every reader, the backward's too, reads the rounded value; y itself when its
   last axis is not a multiple of 32 or fmt is negative. Rounded to nearest (seed 0) or stochastically (an odd seed) */
nt nt_store_rows(nt y, int fmt, uint64_t seed);
int nt_param_is_bf16(nt p);
void nt_param_set(nt p, const float *data);                                /* host values into a parameter or state */
void nt_param_get(nt p, float *data);
nt nt_const(double v);                                                     /* real scalar (rank 0) */
nt nt_full(nt_dtype, int rank, const int64_t *shape, double v);
nt nt_arange(int64_t n);                                                   /* I32 [n]: 0 .. n-1 */
nt nt_rand(int rank, const int64_t *shape, uint64_t seed);                 /* real uniform [0, 1), a pure function of seed and index */

/* initialisers for parameters, on the host, from a seed: made when the value is first read (a checkpoint loaded over one skips it) */
void nt_init_normal(nt p, double std, uint64_t seed);
void nt_init_uniform(nt p, double lo, double hi, uint64_t seed);
void nt_init_he(nt p, int64_t fan_in, uint64_t seed);                      /* normal, std sqrt(2 / fan_in) */

/* ---- reading ---- */
int nt_rank(nt);
int64_t nt_dim(nt, int axis);    /* a negative axis counts from the end */
int64_t nt_numel(nt);
nt_dtype nt_type(nt);
void nt_name(nt, const char *name);   /* names a step tensor (an input, an output) for a frozen program (nt_freeze_write, nt_data.h) */
void nt_out(nt, float *dst);     /* at nt_step_end, the values of t into dst (numel floats) */
/* a U8 t's bytes into dst as they are (GPU / CPU backends); dst stays a byte destination until nt_out_u8_done(dst), after the
   step that fills it has delivered (nt_sync) */
void nt_out_u8(nt, uint8_t *dst);
void nt_out_u8_done(uint8_t *dst);
void nt_read(nt, float *dst);    /* now (a graph break) */
double nt_item(nt);              /* nt_read of a one-element tensor */

/* ---- elementwise ---- */
nt nt_neg(nt), nt_exp(nt), nt_log(nt), nt_sqrt(nt), nt_rsqrt(nt), nt_recip(nt), nt_relu(nt), nt_sigmoid(nt), nt_tanh(nt),
   nt_abs(nt), nt_sin(nt), nt_cos(nt), nt_floor(nt), nt_erf(nt), nt_square(nt), nt_gelu(nt), nt_silu(nt);
nt nt_atan2(nt y, nt x);   /* the angle of (x, y), -pi .. pi (0 at the origin); its gradient (x dy - y dx) / (x^2 + y^2), 0 at the origin */
nt nt_gelu_erf(nt);   /* x Phi(x), the exact (erf) form; nt_gelu is the tanh form */
nt nt_add(nt, nt), nt_sub(nt, nt), nt_mul(nt, nt), nt_div(nt, nt), nt_max(nt, nt), nt_min(nt, nt);
nt nt_lt(nt, nt), nt_le(nt, nt), nt_gt(nt, nt), nt_ge(nt, nt), nt_eq(nt, nt);   /* U8 0 / 1 */
nt nt_where(nt cond, nt a, nt b);
nt nt_adds(nt, double), nt_muls(nt, double), nt_pows(nt, double);
nt nt_clamp(nt, double lo, double hi);
nt nt_cast(nt, nt_dtype);            /* real to integer truncates toward zero */
nt nt_detach(nt);                    /* the same values, no gradient through it (torch's .detach()) */
nt nt_quant(nt, nt_fmt);             /* round to nearest in the format; the gradient passes straight through */

/* ---- reductions (axes: bit i = axis i; keepdim 0 drops the reduced axes) ---- */
nt nt_sum(nt, unsigned axes, int keepdim);
nt nt_amax(nt, unsigned axes, int keepdim);
nt nt_mean(nt, unsigned axes, int keepdim);
nt nt_sum_all(nt);
nt nt_mean_all(nt);

/* ---- movement ---- */
nt nt_reshape(nt, int rank, const int64_t *shape);   /* one entry may be -1 */
nt nt_permute(nt, const int *perm);                   /* output axis i is input axis perm[i] */
nt nt_transpose(nt, int a, int b);
nt nt_expand(nt, int rank, const int64_t *shape);     /* broadcast to shape */
nt nt_slice(nt, const int64_t *start, const int64_t *stop);
nt nt_pad(nt, const int64_t *lo, const int64_t *hi);  /* zeros */
nt nt_flip(nt, unsigned axes);
nt nt_concat(int n, const nt *ts, int axis);
nt nt_gather(nt src, nt idx);                         /* out[i] = src.flat[idx[i]], shape of idx (I32) */
/* a window of x of the given shape at runtime offsets off (I32 [rank], each 0 .. x's dim - shape; data, not part of the
   graph's text: one program for every offset), differentiable to x (its gradient: zero outside the window) */
nt nt_slice_dyn(nt x, nt off, const int64_t *shape);
nt nt_scatter_add(nt idx, nt val, int64_t n);         /* real [n]: out[idx[i]] += val[i]; a negative index adds nothing (nt_grad to a val with one: not supported) */

/* ---- compute ---- */
nt nt_matmul(nt a, nt b);   /* [..., M, K] x [..., K, N]; batch axes broadcast; a 1-D operand is a row / column */
nt nt_matmul_f32(nt a, nt b);   /* the same, computed in f32 on the GPU whatever NWC_GEMM says (not tf32 / bf16) */
/* x [N][Ci][spatial nd], w [Co][Ci / groups][k nd]; nd = rank - 2 in 1..3; per spatial axis stride, padding (both sides)
   and dilation; null arrays mean 1, 0, 1 */
nt nt_conv(nt x, nt w, const int *stride, const int *pad, const int *dil, int groups);
/* Block sparsity (submanifold-style masking): between nt_sparse_begin and nt_sparse_end (or the step's end) every 3D conv's
   output is multiplied by the block mask at its resolution: mask [N][1][ceil(base / block)..] (f32, nonzero = active) over a
   base volume base[3] (the net's input); a conv whose output is base x 2^-k (or x 2^k) gets the mask with blocks of
   block x 2^-k voxels, max-pooled when that is under a voxel. The masked value is part of the graph (ref, CPU, gradients all
   see y * mask); the GPU's direct conv skips the tiles of inactive blocks (their sums are 0) and runs only its epilogue there. */
void nt_sparse_begin(nt mask, int block, const int64_t base[3]);
void nt_sparse_end(void);
nt nt_block_mask(nt x, int block, double below);   /* [N][1][ceil(d / block)]..: 1 where a block of x (any channel) has a value > below */

/* ---- memory ---- */
/* the device memory a step may use (arena and parameters), bytes; 0 none; -1 the default: NWC_VRAM (e.g. 6G, 0 none), else on the
   GPU the device's free memory when the step is compiled, less NWC_VRAM_RESERVE (default max(512 MB, 4%)). A step that does not
   fit is planned to: buffers recomputed (activation checkpointing) or kept in host memory between uses, chosen by cost; one
   that cannot fit even so is reported on stderr */
void nt_set_vram(int64_t bytes);
void nt_profile_reset(void);   /* NWC_PROFILE: the kernels run so far left out of the report (warm-up, a pretraining) */
typedef struct {
    int64_t budget, naive, live, arena, params, host;   /* bytes: budget, every buffer apart, live-range peak, the arena, parameters, host */
    int recompute, offload;                             /* buffers recomputed / offloaded */
    double extra_s;                                     /* estimated cost of those, seconds a step */
    int kernels;                                        /* the program's kernels */
    int compress;                                       /* buffers held as a bf16 copy across their gap (NWC_MEM_COMPRESS) */
    double step_s;                                      /* estimated seconds of the program's kernels (roofline) */
} nt_mem_info;
nt_mem_info nt_mem_last(void);   /* the plan of the last program compiled */
/* the chooser's remedies outside one program, from the last plan (a step at `batch` samples; 0: a volume, its tile): the parts to
   run it in - micro-batches (batch / n samples each, the gradients accumulated) or tiles (1 / n the voxels) - where those fit the
   budget unplanned at less estimated time than the plan's remedies (their launches and a pass over the parameters a part, against
   extra_s); 1 when the plan fits as it is or splitting costs more; batch when nothing fits. NWC_MEM_SPLIT=n forces n */
int nt_mem_split(int batch);

/* ---- data parallel ---- */
/* replicas of each step (default NWC_DEVICES, else 1; at most 8): a step is built at one replica's batch and runs once per
   replica, replica r on GPU r mod the device count (NWC_DP_SAMEDEV=1: all on GPU 0), each with its own copies of the
   parameters. nt_grad's gradients of parameters are the mean over the replicas (an all-reduce over PCIe peer copies,
   overlapping the rest of the backward pass), so every replica takes the same optimiser step; nt_out gives the mean over the
   replicas. Not with nt_read inside the step. */
void nt_set_devices(int n);
int nt_devices(void);
/* an input split over the replicas along axis 0: shape[0] is the global batch (a multiple of nt_devices()), data all of it;
   the tensor has shape[0] / nt_devices() rows, replica r reading rows r shape[0] / n onwards */
nt nt_input_split(nt_dtype, int rank, const int64_t *shape, const void *data);
/* gradient accumulation over micro-batches with replicas: nt_grad_reduce(0) leaves nt_grad's parameter gradients each replica's
   own (sum them into nt_state accumulators, a program per micro-batch), nt_grad_reduce(1) (the default) all-reduces them again;
   nt_allreduce(x) is the mean of x over the replicas (x itself with one), for the accumulators' once per optimiser step. The
   same global batch on fewer GPUs: more micro-batches a step (an elastic resume, docs/internals.md) */
void nt_grad_reduce(int on);
nt nt_allreduce(nt x);

/* ---- autodiff ---- */
/* gradients of the scalar loss with respect to wrt[0..n-1], into g[0..n-1] (zeros where loss does not depend on one) */
void nt_grad(nt loss, int n, const nt *wrt, nt *g);
/* at nt_step_end, after every value of the step is computed, p takes the value of v (p is a parameter or state) */
void nt_assign(nt p, nt v);

/* ---- library: layers, losses, optimisers (lib/) ---- */
nt nt_linear(nt x, nt w, nt b);                   /* x [..., in] w [in][out] b [out] or null */
nt nt_softmax(nt, int axis);
nt nt_log_softmax(nt, int axis);
nt nt_logsumexp(nt, int axis, int keepdim);
nt nt_cross_entropy(nt logits, nt labels);        /* logits [..., C], labels I32 [...]: per-item loss [...] */
nt nt_mse(nt a, nt b);                            /* mean of squares, scalar */
nt nt_layer_norm(nt x, nt g, nt b, double eps);   /* over the last axis; g, b [C] or null */
nt nt_group_norm(nt x, int groups, nt g, nt b, double eps);   /* x [N][C][...]; g, b [C] or null */
nt nt_group_norm_frozen(nt x, int groups, nt g, nt b, nt mean, nt var, double eps);   /* constant statistics [groups]; both null: mean 0, rstd 1 */
nt nt_group_norm_slab(nt x, int groups, int sz, nt g, nt b, double eps);   /* statistics per (sample, group, slab of sz planes of axis 2) */
void nt_group_stats(nt x, int groups, nt *mean, nt *var);                  /* pooled batch mean and biased variance, [groups] */
nt nt_group_norm_ema(nt x, int groups, nt g, nt b, nt run_mean, nt run_var, double mom, double eps);   /* running statistics, updated at step end */
nt nt_weight_std(nt w, nt gain, double eps);      /* scaled weight standardisation per output channel; gain [Co] or null */
/* 2:4 structured sparsity (SR-STE): w with the 2 smallest |w| of each 4 consecutive entries along axis zeroed (ties: the lower
   index kept); the mask is recomputed from w every step and the gradient reaches w dense (straight through). Conv weights
   2:4 along axis 1 (input channels) run the direct conv forward on the sparse tensor cores (GPU, NWC_GEMM=bf16) */
nt nt_sparse24(nt w, int axis);
nt nt_sparse24t(nt w);             /* transposable 2:4 of conv weights [Co][Ci][..]: 2:4 along Co and Ci (the data gradient sparse too) */
nt nt_sparse48p(nt w, int axis);   /* pair-wise 4:8 along axis (the e2m1 sparse mma's pattern) */
nt nt_attention(nt q, nt k, nt v, nt mask);       /* [..., S, D]; softmax(q k^T / sqrt D + mask) v; mask additive or null */

/* attention variants (lib/attn.c; sources ~/ufsm/src/attn.h, nn_attn*.cu). Weights are [in][out]. */
nt nt_qk_norm(nt x, int heads, nt gain);                       /* x [..., C]: unit RMS per head (eps 1e-6) times gain [C] or null */
nt nt_rope3(nt x, const float *pos, double base);              /* x [..., S, heads, hd], pos [S][3]; hd = 3 per, axial rotary */
void nt_grid_pos(float *pos, int nreg, int D, int H, int W);   /* pos [nreg + D H W][3] of a z y x grid after nreg register tokens */
nt nt_rope_apply(nt x, nt sin, nt cos, int prefix);            /* x [..., S, hd]: x cos + [-x2 | x1] sin past `prefix` tokens */
/* dinovol Compass RoPE: x [B][heads][prefix + T][hd], radii [heads][hd/2], angles [heads][hd/2][2] (params), coords [T][3] */
nt nt_rope_compass(nt x, nt radii, nt angles, const float *coords, int64_t T, int prefix);
void nt_rope_grid_coords(float *c, int64_t D, int64_t H, int64_t W);   /* [D H W][3]: 2 (i + 0.5) / n - 1 per axis */
nt nt_swiglu(nt h);                                         /* [..., 2F] -> silu(a) b */
typedef struct {   /* hybrid U-Net bottleneck transformer block: pre-LN MHA (QK-norm, RoPE if pos) + pre-LN SwiGLU MLP, residual */
    int heads;
    const float *pos;   /* [S][3] or null */
    double base;
    nt ln1g, ln1b, wqkv, bqkv, qg, kg, wo, bo, ln2g, ln2b, w1, b1, w2, b2;   /* wqkv [C][3C], w1 [C][2F], w2 [F][C]; biases / gains may be null */
} nt_attn_block_p;
nt nt_attn_block(nt x, const nt_attn_block_p *p);              /* x [B, S, C] */
nt nt_window_attention(nt q, nt k, nt v, const int *win, nt mask);   /* q k v [B, D, H, W, hd], windows win[3] dividing D H W */
typedef struct nt_rays nt_rays;                                /* radial ray plan: stencil rows and weights of every ray slot */
nt_rays *nt_rays_make(int n, int D, int Hh, int W, const int *ad, int Q, int Nr, const float *ray);   /* ray [n][Q][8] as at_rays */
void nt_rays_free(nt_rays *);
nt nt_rays_gather(nt x, const nt_rays *, int norm);            /* [n, S, C] -> [n, Q, Nr, C] */
nt nt_rays_scatter(nt y, const nt_rays *);                     /* normalised adjoint: [n, Q, Nr, C] -> [n, S, C] */
nt nt_ray_attention(nt q, nt k, nt v, int heads, const nt_rays *, nt qg, nt kg, const float *pos, double base);   /* [n, S, C] */
nt nt_deform_attention(int L, const nt *v, const int64_t (*dims)[3], const double *f, const int64_t *grid, nt off, nt logits);

/* spatial ops on [N][C][spatial...] (1 to 3 spatial axes); k, stride, pad, dil are per spatial axis (stride, pad, dil may be null) */
nt nt_unfold(nt x, const int *k, const int *stride, const int *pad, const int *dil);   /* [N][C K][out...], channel c K + tap */
nt nt_fold(nt cols, const int64_t *out, const int *k, const int *stride, const int *pad, const int *dil);   /* adjoint of unfold: overlaps sum */
nt nt_max_pool(nt x, const int *k, const int *stride, const int *pad);   /* stride null: k; pads with -inf */
nt nt_avg_pool(nt x, const int *k, const int *stride, const int *pad);   /* pad counts as zeros */
nt nt_upsample_nearest(nt x, const int *scale);
nt nt_upsample_linear(nt x, const int64_t *size, int align_corners);     /* (bi / tri)linear to the given spatial size */
/* F.grid_sample, 3D bilinear: vol [N][C][D][H][W] at grid [N][P][3] = (x, y, z) in [-1, 1] -> [N][C][P]; align_corners as
   torch's; padding NT_PAD_ZEROS or NT_PAD_BORDER; differentiable in vol and grid */
enum { NT_PAD_ZEROS, NT_PAD_BORDER };
nt nt_pad_mode(nt, const int64_t *lo, const int64_t *hi, int mode);   /* NT_PAD_ZEROS (nt_pad), or NT_PAD_BORDER: the edge
                                                                   repeated (F.pad mode='replicate'); differentiable */
nt nt_grid_sample(nt vol, nt grid, int align_corners, int padding);
nt nt_pixel_shuffle(nt x, const int *r);     /* [N][C prod r][s...] -> [N][C][s r...] */
nt nt_pixel_unshuffle(nt x, const int *r);   /* the inverse */
nt nt_set_mask(nt bits, int64_t classes);    /* I32 [...] class bits -> real 0 / 1 [..., classes] (classes <= 24) */
nt nt_set_cross_entropy(nt logits, nt allowed);   /* logits [..., C], allowed real [..., C]: -log of the softmax mass on the allowed set, [...] */
nt nt_dice_loss(nt p, nt t, nt w, double eps);    /* soft dice over all elements, weights w or null; scalar */

/* the special losses of the Vesuvius nets (lib/losses.c), after their ufsm sources. Phase labels are codes 0..251 per turn, >= 252
   unknown; logits, targets and masks [N][C][spatial...] / [N][spatial...] unless stated. */
/* per (sample, channel): BCE_nc = sum m [pw p softplus(-x) + (1 - p) softplus(x)] / sum m, dice_nc = 1 - (2 sum s p + 1) / (sum s +
   sum p + 1) over m > 0 (s = sigmoid x); the mean of BCE_nc + dice_w dice_nc over the (n, c) with sum m >= 1. p in [0, 1]; m: weights
   (null: 1). The phasor, n n^T, density and recto heads all train with it (ufsm nn_loss.cu loss_stats_k / loss_grad_v). */
nt nt_soft_bce_dice(nt logits, nt target, nt mask, double pos_w, double dice_w);
/* phasor targets [N][2][...]: 0.5 + 0.5 cos / sin(2 pi phase / 252) as bytes / 255; mask: known 0 / 1 (nn_elem.cu phase_tg_k) */
nt nt_phasor_targets(nt phase, nt *mask);
/* phase [N][D][H][W] -> [N][7][D][H][W]: sign-free n n^T (n_z^2, n_y^2, n_x^2, 0.5 + n_z n_y, 0.5 + n_z n_x, 0.5 + n_y n_x) and density
   (code 0: min(1, x), 1: x / (1 + x), x = dscale rho), n and rho from the wrapped central phase differences over +-s voxels, as bytes /
   255; mask: all 7 codes known and rho >= 1e-3, times the packed-sheet weight (packed_w <= 1: none) (nn_elem.cu unwrap_tg_k) */
nt nt_unwrap_targets(nt phase, int s, double dscale, int code, double um, double packed_um, double packed_w, nt *mask);
/* wind4: logits a, b predict 0.5 + 0.5 cos / sin(2 pi W / 4); w4 codes (< 252) the target angle 2 pi w4 / 252, comp the gauge
   component (0..254; 255 none), m weights (null: 1). Per component the soft BCE at the best of the four quarter-turn gauges; the sum
   over components / (2 sum m) (nn_loss.cu w4_stats_k / w4_fin_k) */
nt nt_wind4_loss(nt a, nt b, nt w4, nt comp, nt m);
/* count loss: segments idx I32 [K][L - 1] of voxels of dens_logits, true turns tg [K], valid [K] 0 / 1: mean over valid segments of
   |log((Tp + .05) / (tg + .05))|, Tp = sum exp(min(logit, 20)) / dscale (nn_loss.cu count_seg_k); nt_count_segments draws them
   (count_seg_k on the host, no strata) from phase codes [D][H][W] and returns how many are valid */
nt nt_count_loss(nt dens_logits, nt idx, nt tg, nt valid, double dscale);
int nt_count_segments(const uint8_t *phase, int D, int H, int W, int s, int K, int L, uint64_t seed, int32_t *idx, float *tg, float *valid);
/* phase wavenumber loss over voxel pairs (i, j) of the cos / sin phase logits: a, b the phasors 2 sigmoid - 1, u = exp(2 pi i dW);
   sum w (1 - Re(b conj(a) conj(u)) / (|a| |b| + .05)) / sum w (|.| + 1e-6) (nn_loss.cu pgrad_k); nt_phase_pairs picks the pairs of
   a window (pgrad_k on the host): writes up to cap, returns the count */
nt nt_phase_pair_loss(nt lc, nt ls, nt i, nt j, nt dW, nt w);
int64_t nt_phase_pairs(const uint8_t *phase, const uint8_t *wm, int D, int H, int W, int s, const float *dist, int nd, int mask,
                       int32_t *i, int32_t *j, float *dW, float *w, int64_t cap);
/* shift-invariant phase loss: sum w Huber_delta((ph - mean_c ph) - (tg - mean_c tg)) / sum w, means per component c (comp 0: no label,
   ids < ncomp), w = pw (null: 1) where comp != 0 (ufsm nn_vwt.cu vt_losses phase); the density loss: sum wd Huber_delta(inc[k] -
   (tg[k] - tg[k - 1])) / sum wd along the last axis where comp[k] == comp[k - 1] != 0, wd = min(w[k], w[k - 1]) (vt_losses density) */
nt nt_phase_shift_loss(nt ph, nt tg, nt comp, nt pw, double delta, int64_t ncomp);
nt nt_phase_density_loss(nt inc, nt tg, nt comp, nt pw, double delta);
/* mean Huber_delta(r - mean r) (ufsm vwt_mv.c, villa multiview consistency) */
nt nt_shift_huber(nt r, double delta);

/* 3D augmentation (lib/aug.c), as ordinary tensor ops: x [N][C][D][H][W], labels I32 [N][D][H][W] or null. Every random
   draw is per sample and a pure function of seed. Geometry (flips, axis permutation, affine, elastic) is one sampling-coordinate
   map, trilinear for x and nearest for labels, borders replicated; intensity (gamma, scale, shift) and noise touch x only.
   A zero field turns its step off. flip_p: chance of each axis flipping; permute needs D = H = W. */
typedef struct {
    double flip_p;
    int permute;
    double rot;                 /* max rotation about each axis, radians */
    double scale;               /* zoom factor in [1 - scale, 1 + scale] */
    double elastic_alpha;       /* displacement scale, voxels (rms of the smoothed field) */
    int elastic_k;              /* smoothing: box kernel width, voxels (odd, default 7) */
    double gamma;               /* gamma = exp(u g), u in [-1, 1], on x rescaled to [0, 1] per sample */
    double int_scale, int_shift;/* x * (1 + u int_scale) + u int_shift */
    double noise_std;           /* additive gaussian */
} nt_aug_cfg;
nt nt_aug(nt x, nt labels, uint64_t seed, const nt_aug_cfg *cfg, nt *labels_out);
/* point labels pts [N][P][3] (voxel coordinates d h w of x's [D][H][W] = S) moved as nt_aug moves x's voxels, with the same
   seed and cfg (flips, permutation, rotation, zoom; not elastic) */
nt nt_aug_points(nt pts, uint64_t seed, const nt_aug_cfg *cfg, const int64_t S[3]);

typedef struct {
    int kind;   /* NT_SGD, NT_ADAMW, NT_MUON, NT_NORMUON */
    double adam_lr;             /* NT_MUON: lr of the AdamW fallback (parameters of rank < 2; betas, eps use the fields below) */
    double lr, momentum, beta1, beta2, eps, wd;
    int n;
    nt *p, *m, *v, *r;          /* r: NT_NORMUON's per-matrix EMA of |g|_F^2 */
    int64_t t;
    int bits;                   /* NT_ADAMW, 8 (NWC_ADAMW8=1 at nt_opt_init): m and v as u8 codes, NT_OPT8_BLOCK a scale (optim.c) */
    nt *ms, *vs;                /* (bits 8: the blocks' scales; null: that parameter's moments in f32, too small or not whole blocks) */
    int mbf;                    /* bf16 master weights (NWC_MASTER_BF16=1 at nt_opt_init): parameters of at least 1024 elements stored as
                                   bf16 (nt_param_bf16), each update rounded to bf16 stochastically (unbiased; a uniform a step) */
} nt_opt;
/* NT_MUON: parameters of rank >= 2 get Muon (nesterov momentum = `momentum`, default 0.95, Newton-Schulz, decoupled wd, lr);
   the rest AdamW with adam_lr.
   NT_NORMUON: ultra's NorMuon (~/trex-deps/ultra src/opt.c, kind 1; NETSPEC 6), a relative step for weight-standardised convs.
   Matrices (rank >= 2, [Co][K], Co <= K): nesterov momentum 0.95, x / (|x|_F + 1e-7), 5 Newton-Schulz iterations, rows divided by
   sqrt of the EMA (0.95, no bias correction) of their mean square, rescaled to element RMS 1 over the non-zero rows, row c times
   the population std of weight row c, the matrix times q = min(1, 0.05 |x|_F / sqrt(vhat)), vhat the bias-corrected EMA (beta2)
   of |g|_F^2; p -= lr u, so lr is the update / weight ratio per step. Other parameters: Adam (no wd) with adam_lr.
   Init sets beta2 = 0.99 (ultra's) for it. */
enum { NT_SGD, NT_ADAMW, NT_MUON, NT_NORMUON };
void nt_opt_init(nt_opt *, int kind, int n, const nt *params);   /* defaults: lr 1e-3, momentum 0, betas .9 .999, eps 1e-8, wd 0 */
void nt_opt_step(nt_opt *, const nt *grads);                     /* builds the update as nt_assign of each parameter */
void nt_opt_free(nt_opt *);
/* checkpoints: every persistent tensor (params and optimiser state) by name; f32 values. Load matches by name, fails on a
   shape mismatch, warns and skips names the program has no tensor for. Both return 0 on success, -1 if the file cannot be
   opened or is malformed (nwc_fail on shape mismatch). The _opt forms also store the host-side optimiser state (step count
   t, lr, momentum, beta1, beta2, eps, wd) as metadata, and load restores it into the given nt_opt (null = tensors only);
   a file without that metadata leaves the optimiser as it is. nt_save(p) is nt_save_opt(p, nullptr).
   A save goes to path.part first and takes path's place when it is whole, so a run that dies in it keeps the checkpoint before; it
   needs host memory for the state once, and its compressor's (NWC_CKPT_RAW=1: a tensor at a time, not compressed). -1 too if the
   file cannot be written to its end: check it. On Windows see the README on memory. */
int nt_save_opt(const char *path, const nt_opt *o);
int nt_load_opt(const char *path, nt_opt *o);
int nt_save_safetensors_opt(const char *path, const nt_opt *o);
int nt_load_safetensors_opt(const char *path, nt_opt *o);
/* the precision the weights were trained in (f32, bf16, fp8, mx4): this process's training (NWC_PREC's choice, NWC_ACT), else
   the last loaded checkpoint's (its "nwc.prec.train" metadata, saved by nt_save*; untagged / torch: f32). NWC_PREC's inference
   search compares candidates against inference at the loaded weights' precision */
const char *nt_prec_trained(void);
/* the net's name in the precision table (examples/nets' NET_NAME, examples/winding.c): a table line of this name and mode (this
   device's or any device's) that no graph of the process matched is reported at exit - orphaned by a graph change - and under
   NWC_PREC_STRICT=1 (the gate's smoke jobs) fails the process */
void nt_prec_net(const char *name);
/* the NWC_PREC_SET file of the steps built from here on, whatever the environment says: "" none and no line of the precision
   table (NWC_PREC=auto's rules alone); "=LINE;LINE.." these lines, no file; null: the environment's again. For a process whose nets take different formats: a net is
   built, and its file read, at every step. path is kept, not copied */
void nt_prec_file(const char *path);
/* 1: the inference steps built from here on keep their large buffers (0.1 MB or more) in bf16 and run Winograd convs' products in
   f16, where they compute in 16 bits (on the GPU, not NWC_PREC=off's f32) and the environment (NWC_STORE_BF16, NWC_WINO_F16) does
   not say otherwise: for a net judged so, its values well inside f16's range. NT_S16_MX: also as a net of residual blocks with 8-bit
   convs runs fastest (NWC_EPI_ALL=1, NWC_GNFUSE_MX=1, NWC_SQ=0: each conv writes the map after it, adds up its group norm's
   statistics and reads its 8-bit input as stored once). 0: as before */
enum { NT_S16 = 1, NT_S16_MX = 2 };
void nt_store16(int on);
static inline int nt_save(const char *path) { return nt_save_opt(path, nullptr); }
static inline int nt_load(const char *path) { return nt_load_opt(path, nullptr); }
static inline int nt_save_safetensors(const char *path) { return nt_save_safetensors_opt(path, nullptr); }
static inline int nt_load_safetensors(const char *path) { return nt_load_safetensors_opt(path, nullptr); }
/* a PyTorch checkpoint (torch.save zip, or that zip zstd-compressed: x.pt.zst; read without torch; src/ptload.c): the tensors
   of the top-level dict `key` ("model", "ema", ...; null: the top level is the state dict) into the persistent tensors of the
   same name ("_orig_mod." / "module." removed, then `strip` if it begins the name); f32 / bf16 / f16 / f64, any strides. Returns
   the count loaded, -1 if the file is not a torch checkpoint; a shape mismatch fails. NWC_PT_VERBOSE=1 lists names on either
   side without a match. */
int nt_load_pt(const char *path, const char *key, const char *strip);
int nt_pt_loaded(nt p);   /* 1: an nt_load_pt filled the parameter p (0: it keeps its initial values) */
/* the top-level value `key` of a PyTorch checkpoint (null: the whole pickle) as JSON text (malloc'd; free it): dicts, lists,
   tuples, strings, numbers, booleans; tensors and opaque objects as null. Null if the file is not a torch checkpoint. */
char *nt_pt_json(const char *path, const char *key);
/* the trainable parameters as a PyTorch checkpoint torch.load reads (weights_only too): {key: {name: f32 tensor}}, key null:
   the state dict itself; base (a .pt, or null): its tensors under the same key that the program has no parameter for come
   along (buffers, modules not built), as f32. 0, or -1 (cannot write or read base, or 4 GB and more: no zip64) */
int nt_save_pt(const char *path, const char *key, const char *base);
void nt_ema(int n, const nt *params, const nt *avg, double decay);

#ifdef __cplusplus
}
#endif
