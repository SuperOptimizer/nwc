#pragma once
/* nwc internals: the graph every nt_* call builds, the passes over it and the test registry. */
#include <stddef.h>
#include <stdint.h>
#include "nt.h"

typedef enum {
    /* leaves */
    OP_INPUT, OP_PARAM, OP_CONST, OP_ARANGE, OP_RAND,
    /* unary */
    OP_NEG, OP_EXP, OP_LOG, OP_SQRT, OP_RECIP, OP_RELU, OP_SIGMOID, OP_TANH, OP_ABS, OP_SIN, OP_COS, OP_FLOOR, OP_ERF,
    OP_CAST, OP_QUANT,
    /* binary */
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MAX, OP_MIN, OP_LT, OP_EQ,
    /* ternary */
    OP_WHERE,
    /* reductions (keepdim) */
    OP_SUM, OP_AMAX,
    /* movement */
    OP_RESHAPE, OP_PERMUTE, OP_EXPAND, OP_SLICE, OP_PAD, OP_FLIP, OP_GATHER, OP_SCATTER_ADD,
    /* data parallel (dp.c): the mean of a gradient over the replicas, a[0] of them */
    OP_ALLREDUCE,
    /* compute */
    OP_MATMUL, OP_CONV, OP_CONV_BWD_DATA, OP_CONV_BWD_WEIGHT,
    /* attention as one node (nwc_attention): q, k, v[, mask] -> [.., Sq, Dv + 1], the last column the rows' log-sum-exp;
       its gradient: q, k, v, the forward node, dO[, mask] -> [.., Sq D + Sk D + Sk Dv], dq | dk | dv a batch entry */
    OP_ATTN, OP_ATTN_BWD,
    OP_COUNT
} nwc_op;

extern const char *const nwc_op_name[OP_COUNT];

/* OP_MUL a[0] = NWC_MUL_STE: in[0] times the 0 / 1 mask in[1], the gradient to in[0] unmasked (straight through); a[1] the
   axis + 1 the mask is 2:4 along (nt_sparse24); a[2] NWC_SP_T: 2:4 along axes 0 and 1 both (nt_sparse24t, a[1] 2),
   NWC_SP_PAIR: pair-wise 4:8 (nt_sparse48p). A conv whose weights are one along axis 1 (input channels) gets a[0] NWC_CSP_*:
   its direct conv forward (and with NWC_CSP_CO its data gradient, a[0] NWC_CSP_CI there) runs on the sparse mma (conv_cu.c) */
/* OP_MUL a[0] = NWC_MUL_NORM: a norm's x^ = c * rstd (lib/nn.c nt_group_norm: c = v - mean over axis 2 of [N][G][M], rstd
   expanded): its gradient to v in closed form, rstd (g - mean(g) - x^ mean(g x^)), two sums of one pass (grad.c) */
enum { NWC_MUL_STE = 1, NWC_MUL_NORM = 2 };
/* OP_ADD a[0] = NWC_ADD_NORMAFF: a norm's affine x^ g + b (nt_group_norm; in[0] the MUL of the
   reshaped NWC_MUL_NORM node by g expanded, in[1] b expanded): its gradients to v, g and b from the same two sums (grad.c) */
enum { NWC_ADD_NORMAFF = 1 };
enum { NWC_SP_T = 1, NWC_SP_PAIR = 2 };
enum { NWC_CSP_CI = 1, NWC_CSP_CO = 2, NWC_CSP_PAIR = 4 };   /* (conv a[0] bits: 2:4 along Ci, along Co too, pair-wise 4:8 along Ci) */

enum { NODE_STEP, NODE_PERSIST };

typedef struct nt_node {
    nwc_op op;
    nt_dtype dt;
    int rank;
    int64_t shape[NT_MAXDIM];
    int nin;
    struct nt_node *in[7];
    /* attributes by op: axes mask (SUM, AMAX, FLIP), perm (PERMUTE), start / lo in a, stop / hi in b (SLICE, PAD),
       format (QUANT a[0]; a[1] axis + 1 of a stored format, a[2] its rounding seed), n (SCATTER_ADD a[0]), seed (RAND a[0]),
       ATTN*: a[0] 1 causal (key j <= query i), a[1] window radius + 1 (|i - j| <= radius; 0 none), a[2] 1 a mask */
    int64_t a[NT_MAXDIM], b[NT_MAXDIM];
    int cv[11];               /* CONV*: stride[3], pad[3] (both sides), dilation[3], groups, spatial axes */
    double c;                 /* CONST value */
    int kind;                 /* NODE_STEP, NODE_PERSIST */
    int trainable;            /* PARAM made by nt_param */
    const char *name;
    uint64_t id;              /* creation order within its lifetime: a topological order of the graph */
    double *val;              /* the reference value (realised), numel doubles; persistent for PARAM */
    int pbf;                  /* PARAM: stored as bf16 (nt_param_bf16): its copies 2 bytes an element, val rounded to bf16 */
    int pinit;                /* PARAM: an initialisation not yet made in val (graph.c nwc_param_fill): 1 normal, 2 uniform */
    double pin_a, pin_b;      /* ... its std (normal) or its range (uniform) */
    uint64_t pin_seed;
    struct nt_node *pnext;    /* the list of persistent nodes */
    struct nt_node *gacc;     /* grad.c: the gradient being summed (null outside nt_grad) */
    struct nt_node *det;      /* nt_detach's node of this one (a step node's: one detach a tensor, not one a call) */
    int gneed;                /* grad.c: 1 when the node depends on a tensor a gradient is asked for */
    int lix;                  /* lower.c: the node's index in the graph being lowered, -1 outside it */
    void *raw;                /* INPUT: the host data in its own type */
    int rawref;               /* INPUT: raw is the caller's (nt_input_ref), not freed */
    float *hbuf;              /* PARAM: the CPU backend's copy */
    void *dbuf;               /* PARAM: the GPU backend's copy */
    int fresh;                /* PARAM: which copies are current: NWC_F_VAL | NWC_F_H | NWC_F_D */
    void *xbuf;               /* a step node realised by a compiled program (nt_read): its buffer */
    int xdev;                 /* xbuf is device memory */
    size_t xdbytes;           /* (its bytes then: the device accounting, nwc_dev_held) */
    void *rep;                /* PARAM: the copies of replicas 1.. (dp.c) */
    struct nt_node *smask;    /* CONV under nt_sparse_begin: its block mask [N][1][nb][nb][nb] (not an edge: the conv's one user, a
                                 MUL by the mask upsampled, reads it); the direct conv skips the blocks' tiles where it is 0 */
    int sblk[3];              /* ... the blocks' extent in output voxels */
    struct nt_node *asave;    /* ATTN: what its backward reads, o and the log-sum-exp, stored bf16 (nwc_attention, NWC_ATTN_SAVE) */
    struct nt_node *qz;       /* RELU: the stored format (NWC_ACT) a direct conv reads it through (graph.c nt_conv); its gradient's mask
                                 reads that, not an f32 copy of the input (grad.c) */
} nt_node;

/* graph.c */
int64_t nwc_numel(const nt_node *);
nt_node *nwc_persist_head(void);
void nwc_step_abort(void);   /* frees the open step's tensors without running it */   /* newest first, linked by pnext */
nt_node *nwc_node(nwc_op op, nt_dtype dt, int rank, const int64_t *shape, int nin, nt_node *const *in);
void nwc_fail(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));
const char *nwc_shape_str(const nt_node *, char *buf, size_t n);
/* the step's pending outputs and assignments */
typedef struct { nt_node *t; float *dst; } nwc_out;
typedef struct { nt_node *p, *v; } nwc_assign;
typedef struct {
    nwc_out *out;
    int nout, capout;
    nwc_assign *as;
    int nas, capas;
    int open;
} nwc_step;
extern nwc_step nwc_cur;

nt nwc_conv_bwd_data(const nt_node *f, nt g, nt w);
nt nwc_conv_bwd_weight(const nt_node *f, nt x, nt g);
nt nwc_conv_bwd_weight_ci(const nt_node *f, nt x, nt g, int64_t ci);   /* graph.c: over ci input channels (0: all) */
/* NWC_ACT=f32|bf16|fp8|mx4: a conv operand (an activation; grad 1: an output gradient, stochastically rounded under
   NWC_ACT_SR=1) stored in that format: an OP_QUANT with a[1] = axis + 1 (the channels, 1), a[2] the rounding seed (0 nearest) */
nt nwc_act_quant(nt x, int grad);
/* NWC_ACT placed at the producers (the default; NWC_ACT_AT=in: at every conv operand): a conv output a group norm reads is stored
   (nwc_act_store_out; the conv's epilogue writes it), an operand computed from stored tensors only is not stored again (its
   group norm and activation are evaluated in the conv's staging), and in the backward pass the data gradient of such an operand
   is stored, the output gradient computed from it not. a[3] of a stored OP_QUANT: 1 a gradient's, 2 staged. */
int nwc_act_out(void);
double nwc_act_eps(void);   /* the unit roundoff of NWC_ACT's format (bf16 2^-8, fp8's e4m3 2^-4, mx4's e2m1 2^-2; 0: f32): the
                               tests' tolerances in a mode */
static inline float nwc_wgrid(int64_t k) { return (float)(k == 5 ? 6 : k == -5 ? -6 : k) / 16; }   /* k in -5 .. 5: a test's
   weight, k / 16 with 5 as 6 (on e2m1's grid under any block scale, as bf16's and e4m3's: the block-scaled mma's rounding of the
   weights, which the reference does not emulate, exact in every NWC_ACT mode) */
extern int nwc_act_hold;   /* > 0: convs built now keep f32 operands whatever NWC_ACT / NWC_PREC say (aug.c's smoothing of a
                              displacement field: data, not a net's activations) */
nt nwc_act_store_out(nt y);
size_t nwc_param_bytes(const nt_node *p);   /* a persistent tensor's bytes: numel times 4, 2 stored as bf16, 1 a u8 state (jit.c) */
int nwc_param_sdt(const nt_node *p);         /* the dtype of its buffers: ST_BF16 (jit.h) stored as bf16, else its dtype (jit.c) */
void nwc_param_round(nt_node *p);            /* stored as bf16: its double value rounded to bf16, nearest even (graph.c) */
/* bf16 bits of a float, nearest even (a NaN stays a NaN); the float of bf16 bits */
static inline uint16_t nwc_f2bf(float f)
{
    union { float f; uint32_t u; } v = {f};
    if ((v.u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)(v.u >> 16 | 0x40);
    return (uint16_t)((v.u + 0x7fffu + (v.u >> 16 & 1)) >> 16);
}
static inline float nwc_bf2f(uint16_t b)
{
    union { uint32_t u; float f; } v = {(uint32_t)b << 16};
    return v.f;
}
int nwc_stored_fed(const nt_node *x, int grad);   /* (x itself stored counts) */
/* such an operand (grad 1: an output gradient, stochastically rounded under NWC_ACT_SR=1) under fp8 / mx4: rounded as stored
   (a[3] = 2), but by the conv's staging (the block-scaled mma's operand), never written; the weight gradient reads the unrounded
   operand */
nt nwc_act_staged(nt x, int grad);
int nwc_conv_fp8(void);   /* NWC_CONV_FP8=1: graph.c */
int nwc_is_stored(const nt_node *x);   /* a stored OP_QUANT, not a staged one */
int nwc_stage_reads(const nt_node *x);   /* reads of stored tensors per value of an expression staged (graph.c) */
int nwc_wg_gexpr(const nt_node *t);   /* a bf16 weight gradient whose g is better stored first (grad.c, prec.c: NWC_WG_GSTORE) */
int nwc_wg_xexpr(const nt_node *t);   /* and whose x is (grad.c: NWC_WG_XSTORE) */
int nwc_conv_direct(const nt_node *conv);   /* an OP_CONV of a direct conv's shape (stride 1, ...) */
/* softmax(q k^T / sqrt D + mask) v as one OP_ATTN node (q [.., Sq, D], k [.., Sk, D], v [.., Sk, Dv], batch axes broadcast;
   mask additive, broadcast to [.., Sq, Sk], or null; causal: key j <= query i; win > 0: |i - j| < win) */
nt nwc_attention(nt q, nt k, nt v, nt mask, int causal, int64_t win);
int nwc_attn_fused(nt q, nt v);   /* nt_attention takes nwc_attention: NWC_ATTN=1, or the GPU with NWC_GEMM=bf16 or 2^24 scores or more (2^26 past head dim 96) (NWC_ATTN=0: never) */
nt nwc_attn_bwd(const nt_node *f, nt dO);
nt nwc_quant_store(nt x, int fmt, uint64_t seed);
/* NWC_PREC=search (prec.c): each place NWC_ACT would store a tensor is a site (its OP_QUANT's a[4] = the site's number from
   1, a[5] = 1 a gradient's), and so is each direct conv's weight operand (OP_CONV's a[4]; its gradients' convs carry it too);
   at the step's end the graph is rewritten in place to each site's format: a stored one, none (f32, readers read the input),
   or for a weight a[5] = NWC_W_* */
/* NWC_W_DEF: on the block-scaled mma when the input is MX (e2m1 on an e2m1 input, kind::mxf4; else e4m3), else bf16;
   NWC_W_E4M3: e4m3 on the block-scaled mma, an e2m1 input widened to e4m3 (as NWC_MXF4=0); bf16 mma; f32 FMA */
enum { NWC_W_DEF, NWC_W_BF16, NWC_W_F32, NWC_W_E4M3, NWC_W_NV4 };   /* (NV4: a GEMM site's nvfp4, prec.c 'n') */
int nwc_prec_on(void);
int nwc_prec_auto(void);
int nwc_prec_nofit(void);   /* (prec.c: NWC_PREC=search found no room for its f32 program) */
uint64_t nwc_dev_key(void);   /* the GPU's class: its name and SM count hashed (the tuner's shipped picks, the precision table) */
int nwc_wg_mx_ok(const nt_node *wgrad);
void nwc_site_late(nt_node *t);   /* graph.c: t a late precision site (NWC_PREC on) */
int64_t nwc_psite_last(void);   /* graph.c: the step's last precision site number */
void nwc_mm_tag(int64_t site, int role, int64_t parent);   /* a GEMM site's role (1 data gradient, 2 weight gradient) and forward site */
int nwc_mm_role(int64_t site, int64_t *parent);            /* (0 forward / untagged) */
int nwc_gemm_mx_ok(void);   /* graph.c: OP_MATMULs are precision sites (the block-scaled GEMM runs their formats) */   /* graph.c: an OP_CONV_BWD_WEIGHT the block-scaled mma may run (NWC_PREC's sites decide it) */
double nwc_gemm_eps(void);   /* tests: the GPU GEMM operands' rounding unit in this mode (bf16 2^-8, tf32 2^-11, f32 0) */   /* NWC_PREC=auto, or unset on the GPU with NWC_ACT unset and NWC_GEMM unset or bf16: the table / rules */
/* the step's graph with each site's format (searched, or cached per graph key); the roots to run (malloc'd) */
nt_node **nwc_prec_roots(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets);
nt_node *const *nwc_step_nodes(size_t *n);   /* the open step's nodes, in creation order */
void *nwc_prec_plain(int nr, nt_node **roots);   /* every site f32 until nwc_prec_undo (nt_read's graph break) */
void nwc_prec_undo(void *);
void nwc_prec_reset(void);                        /* nt_free_all: the choices kept in memory forgotten */
const char *nwc_prec_last(int *searches);         /* tests: the last step's choice, the searches run so far */
uint64_t nwc_prec_last_sig(void);                 /* tests: NWC_PREC auto's last graph signature (prec.c's table key) */
uint64_t nwc_prec_last_ssig(void);                /* tests: its site signature (the table's other key: batch-invariant) */

enum { NWC_F_VAL = 1, NWC_F_H = 2, NWC_F_D = 4, NWC_F_R = 8 };   /* F_R: the replicas' copies equal replica 0's (dp.c) */
/* dp.c: data parallel replicas */
nt nwc_slice_dyn_grad(const nt_node *t, nt g);   /* graph.c: the gradient of an nt_slice_dyn */
nt nwc_allreduce(nt g);   /* the mean over the replicas (identity with one) */
void nwc_dp_free_node(nt_node *);
/* mnode.c: multi-node sync data parallel: gradients get an all-reduce node even with one local replica, and the runtime
   hands each to the network as its kernel finishes (dp.c) */
extern int nwc_net_sync;
void nwc_net_ar_begin(int nar, const int64_t *numel);   /* a step's all-reduces, in kernel order */
void nwc_net_ar_post(int a, const float *g);            /* gradient a (the mean over the local replicas) is ready */
void nwc_net_ar_wait(int a, float *g);                  /* its mean over the nodes, into g */

/* ckpt.c: checkpoints as bytes, and extra host state in them */
typedef struct { const char *name; int64_t n; float *data; } nwc_ckpt_extra;
void nwc_ckpt_extras(int n, const nwc_ckpt_extra *x);   /* saved as rank-1 tensors; loaded back into data */
void nwc_ckpt_meta_set(const char *k, const char *v);   /* saved key / value (v null: removed) */
const char *nwc_ckpt_meta_get(const char *k);           /* from the last load */
const char *nwc_ckpt_trained(void);                     /* the last loaded checkpoint's training precision (f32 untagged) */
void nwc_ckpt_loaded_prec(const char *p);               /* (set it: null or unknown f32) */
const char *nwc_prec_train_fmt(void);                   /* prec.c: this process's training precision (null: none trained) */
void *nwc_ckpt_blob(const nt_opt *o, size_t *len);      /* nt_save_opt's bytes, uncompressed */
void *nwc_ckpt_pack(const void *blob, size_t len, size_t *zlen);   /* its file form: shuffled + zstd (NWC_CKPT_RAW=1: as it is) */
int nwc_pt_each(const char *path, const char *key, void (*fn)(void *u, const char *name, int rank, const int64_t *shape, const float *v), void *u);   /* each float tensor of a .pt dict, as f32; -1: not a checkpoint */
int nwc_ckpt_load_blob(const void *b, size_t len, nt_opt *o, const char *what);
const char *nwc_ckpt_path(const char *path, int wr, char *buf, size_t cap);   /* a checkpoint path, or under MCUDA_DRY its stand-in in /tmp (ckpt.c) */

/* ref.c: realise the given nodes (and everything they need) with the reference interpreter, in double */
void nwc_ref_run(int n, nt_node *const *roots);
int nwc_rulegen(int argc, char **argv);   /* gopt_gen.c: `nwc rulegen` */
int nwc_fuzz_main(int argc, char **argv);   /* gfuzz.c: `nwc fuzz` */
int nwc_fuzz_here(uint64_t seed, int n, int k, int grad, int cnet);   /* n of its programs in this process: how many differ */
/* NWC_GRAPHOPT=0|1|search (gopt.c, docs/graphopt.md): the step's graph rewritten by equality saturation and extraction by
   cost, before the precision search and lowering; a plan cached per graph */
int nwc_graphopt_mode(void);
nt_node **nwc_graphopt_roots(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets);
void nwc_graphopt_reset(void);
const char *nwc_graphopt_last(int *searches);   /* tests: the last report, the searches run so far */
uint64_t nwc_hash(uint64_t seed, uint64_t i);
/* stochastic rounding's step: the uniforms keyed by (step, site seed, flat index). The step is the run's number among the runs
   of its program (jit.c run_gpu, dp.c; the reference: of its graph, graph.c), so a graph's first run on any backend rounds
   alike; set before each run (nwc_sr_set). nwc_sr_step: it (0: the seed as it is; NWC_SR_STEP=0 always 0, the same uniforms
   every step, as before); nwc_sr_seed: a seed salted with it (mxq.inc nwc_srs on the device, from the word the run uploads:
   jit.c nwc_sr_upload). The CPU backend's kernels keep the seed as it is */
uint64_t nwc_sr_step(void);
uint64_t nwc_sr_seed(uint64_t seed);
void nwc_sr_set(uint64_t step);
void nwc_sr_reset(void);
void nwc_ref_quant_store(const nt_node *q, const double *x, double *o);   /* x stored as the OP_QUANT q (a[0..2]) stores it */
double nwc_quant(double v, int fmt);   /* one value to bf16, f16, e4m3 or e5m2 (round to nearest) */

/* tests: NWC_TEST(name) after "static int test_name(void)" (0 = pass, NWC_SKIP = skipped, prints why); NWC_TEST_F(name,
   flags) with NWC_T_* (main.c run_tests: each test a process of its own, several at once under -j) */
#define NWC_SKIP 77
int nwc_test_room(int64_t host, int64_t card);   /* main.c: is there so much memory (bytes)? Prints what is short */
enum {
    NWC_T_SOLO = 1,    /* runs with no other test beside it (many processes, wall-clock timing, much memory) */
    NWC_T_TUNE = 2,    /* tests the tuner or the schedule search: NWC_TUNE / NWC_SEARCH left as the user set them (others: 0) */
    NWC_T_QUICK = 4,   /* in `nwc test --quick`, the inner-loop tier */
    NWC_T_PLAIN = 8,   /* runs with NWC_ACT* and NWC_GEMM unset, NWC_PREC=f32, whatever the suite's mode (inherently f32: grad's finite differences);
                          NWC_TEST_NOPLAIN=1 runs it in the mode anyway */
    NWC_T_HW = 16,     /* needs a GPU feature only some have (tcgen05: sm_100a / sm_103a): its skip elsewhere is not a failure
                          under NWC_TEST_REQUIRE_GPU */
    NWC_T_BIG = 32,    /* needs about 10 GB of the GPU: runs holding the GPU's big-test lock (/tmp/nwc-bigtest-<CUDA_VISIBLE_DEVICES>.lock),
                          so concurrent `nwc test` runs on one GPU (scripts/testmodes.sh's modes) take turns at it */
};
typedef struct { const char *name; int (*fn)(void); int flags; const char *file; } nwc_test;   /* file: its area (`nwc test --area`) */
#define NWC_TEST_F(n, f) __attribute__((used, section("nwc_tests"))) static const nwc_test nwc_test_##n = {#n, test_##n, f, __FILE__}
#define NWC_TEST(n) NWC_TEST_F(n, 0)
