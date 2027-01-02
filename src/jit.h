#pragma once
/* The compiler's middle: a step graph is lowered into kernels, each a loop nest over its output (and a reduction domain)
   around one scalar expression DAG; the emitters turn kernels into C or CUDA C. */
#include "nwc.h"

/* ---- scalar expressions (expr.c) ---- */
typedef enum { TY_F, TY_I } xty;   /* float (a real), int64 (integers, indices, 0 / 1 truth values) */
typedef enum { X_CF, X_CI, X_VAR, X_LOAD, X_UN, X_BIN, X_SEL, X_CAST, X_RAND, X_QUANT } xkind;
typedef enum { U_NEG, U_EXP, U_LOG, U_SQRT, U_RECIP, U_RELU, U_SIGMOID, U_TANH, U_ABS, U_SIN, U_COS, U_FLOOR, U_ERF } xun;
typedef enum { B_ADD, B_SUB, B_MUL, B_DIV, B_MOD, B_MAX, B_MIN, B_LT, B_EQ, B_AND } xbin;   /* integer DIV / MOD floor */

typedef struct {
    uint8_t k, ty;
    uint16_t op;          /* UN, BIN: the operation; CAST: target nt_dtype; QUANT: nt_fmt */
    int32_t a, b, c;      /* children; LOAD: a buffer slot, b index; VAR: a the variable; RAND: b the flat index */
    double f;             /* CF */
    int64_t i;            /* CI, RAND seed */
    int64_t lo, hi;       /* TY_I bounds (inclusive) */
} xn;

typedef struct {
    xn *x;
    int n, cap;
    int *ht;              /* hash-consing table of node ids + 1 */
    int htcap;
    int64_t vext[2 * NT_MAXDIM + 4];   /* the extent of each variable */
    const struct jprog *prog;          /* for buffer sizes */
} xpool;

int x_cf(xpool *, double);
int x_ci(xpool *, int64_t);
int x_var(xpool *, int v);
int x_fvar(xpool *, int v);   /* a float variable (a conv epilogue's per-voxel sum, lower.c add_vstats) */
int x_load(xpool *, int slot, int index);
int x_un(xpool *, xun, int a);
int x_bin(xpool *, xbin, int a, int b);
int x_sel(xpool *, int c, int a, int b);
int x_cast(xpool *, int a, nt_dtype to);
int x_rand(xpool *, uint64_t seed, int index);
int x_quant(xpool *, int a, int fmt);
void x_free(xpool *);
void x_clone(xpool *dst, const xpool *src);     /* every node at its index */
void x_remap(xpool *dst, const xpool *src, const int *map);   /* ... its loads' slots mapped */
int x_subst(xpool *, int e, int v, int with);   /* e with variable v replaced */
int x_node(xpool *, xn);                         /* the node as given, unsimplified */

/* ---- programs (lower.c) ---- */
#define NWC_PV_SR 0x5352737465705057ull   /* a kernel's lifted parameter that is the step word's address (jit.c klift, marker P) */
void nwc_sr_upload(void *stream);         /* jit.c: the step (graph.c nwc_sr_step) to the current device's step word */
#define NWC_DV 9   /* a direct conv's variant parameters (conv_cu.c plan) */
typedef enum { SB_TEMP, SB_INPUT, SB_PARAM, SB_EXT } sbkind;
/* slot storage besides nt_dtype (NWC_ACT): bf16; e4m3 bytes or e2m1 nibbles (element i in byte i / 2, bits 4 (i & 1)), then one
   ue8m0 scale byte per block of nwc_slot_bw elements from byte nwc_slot_so. Always channels-last (cl: C padded to 4, past 32 to
   a multiple of 32, so a block is a channel run of one position). mxq.inc has the codecs. */
enum { ST_BF16 = 16, ST_MX8, ST_MX4 };
typedef struct {
    sbkind kind;
    nt_dtype dt;          /* or ST_* */
    int64_t numel;
    nt_node *node;        /* INPUT, PARAM, EXT: the node at lowering (the program re-binds each run); TEMP: the node it holds */
    size_t off;           /* TEMP: byte offset in the arena */
    int64_t cl;           /* TEMP: 0 row-major; else a 5D [N][C][D][H][W] stored channels-last, [N][D][H][W][cl], C padded to cl */
    int wr;               /* PARAM: an assignment's writer stores it in place (lower.c assign_inplace) */
} jslot;

typedef enum { K_MAP, K_SCATTER, K_MX4, K_GEMM, K_CONV, K_CONVW, K_QST, K_ATTN } kkind;
typedef enum { R_NONE, R_SUM, R_MAX } kred;
/* a GEMM epilogue's row statistic (kern rs): the max or sum of an expression of the product (and of the column, loads ready
   before the GEMM); the sum of exp(g - M) with M the max of g; the max of an expression comparing g with its max M (an argmax) */
typedef enum { RS_MAX, RS_SUM, RS_SEXP, RS_SELMAX } rskind;
typedef struct {
    kkind kind;
    int out;                          /* slot */
    int rank, nred;
    int64_t shape[NT_MAXDIM];         /* output domain: variables 0 .. rank-1 */
    int64_t red[NT_MAXDIM + 4];       /* reduction domain: variables rank .. rank+nred-1 */
    kred redop;
    xpool p;
    int root;                         /* value (MAP, SCATTER) */
    int aux;                          /* SCATTER: the target index; MX4: the input slot */
    /* GEMM: out[O(b, m, n)] = sum over k of A(b, m, k) B(b, k, n); variables 0 b, 1 m, 2 n, 3 k */
    int64_t gb, gm, gn, gk;
    int ga, gbx, gout;
    int gsym;                         /* GEMM (GPU): the product symmetric (X X^T, or A A of such an A): the tiles below the diagonal
                                         skipped, the others also storing their mirror where it falls in a skipped tile */
    /* CONV (conv_cu.c, the GPU's direct conv): dc the geometry; ga the input X(v0 n, v1 ci, v2 z, v3 y, v4 x), wgrad gbx the
       output gradient g(v5 n, v6 co, v7..v9 z y x), forward form aux the packed weights a CONVW kernel (root: Wt(v0 co, v1 ci,
       v2..v4 taps)) writes */
    int64_t dc[16];
    /* CONV forward form, one phase of a strided conv's data gradient (lower.c dconv_kernel): output voxel o of the phase is
       voxel S o + R of the full output F (dph S[3], R[3], F[3]); S[0] 0: not a phase */
    int64_t dph[9];
    int bd;                           /* CONV forward form: a data gradient (the profile's name) */
    int fast;                         /* MAP (GPU, no reduction): the domain variable + 1 consecutive threads step along (0: the last) */
    int fastf;                        /* MAP (GPU, a short reduction a thread): with fast, consecutive threads step along fastf of
                                         that variable's values, then the others (x fastest), then its fastf-groups (lower.c cl_fast) */
    int rperm;                        /* MAP, one reduction axis of extent R (GPU block reduction): its index q taken in the order
                                         (q % F) (R / F) + q / F, F = rperm (0: q), so consecutive threads read adjacent bytes of a
                                         channels-last operand whose channels are the axis' outer factor (a group norm's sums) */
    int dfma;                         /* CONV, CONVW: f32 FMA under NWC_GEMM=bf16 (a tiny channel count, schedule SC_FMA) */
    int gmx;                          /* GEMM: its operands on the block-scaled mma, 1 e4m3, 2 e2m1 (MX: ue8m0 per 32 along K, K
                                         innermost; an operand stored ST_MX8 / ST_MX4 read as it is, else rounded in staging, nearest,
                                         a gradient operand stochastically under sqseed); 0 bf16 / NWC_GEMM's. From the GEMM's site
                                         (graph.c nwc_gemm_mx_ok, prec.c) or NWC_GEMM_MX=8|4 (every GEMM) */
    int grole;                        /* GEMM: its prec site's role (graph.c nwc_mm_role: 0 forward, 1 data, 2 weight gradient), for NWC_PROFILE */
    int gfa, gfb;                     /* GEMM, gmx 1: each operand's grid in its e4m3 codes (1 e4m3, 2 e2m1, 3 e5m2: two mantissa
                                         bits) - a site's mixed choice (prec.c: x y e f g); 0: gmx's */
    int tsplit;                       /* MAP (GPU): its domain refactored so it tiles (lower.c tmap_split), the rank it had */
    int dw;                           /* MAP (GPU): a depthwise conv as a tiled stencil (emit.c emit_dw; geometry dc): 1 the forward
                                         form (input ga at v0..v4, weight gbx at v1 and taps v6..v8), 2 the weight gradient (x ga,
                                         output gradient gbx at v5, v0, v6..v8 = n, c, z, y, x; taps added into a zeroed output) */
    int wpart;                        /* dw 2: slot + 1 of its partials [tile][taps], each tile's sums stored there (a MAP after it
                                         sums them in order: lower.c dw_partials); 0: added atomically into the output. CONV weight
                                         gradient: [chunk][weights], wpartn rows (its chunks at most; lower.c conv_partials) */
    int wpartn;
    int wsw;                          /* CONV weight gradient: g and x in each other's places (lower.c wg_swaps): dc with them so, the
                                         sums' output and input channel and taps turned back as they are stored (conv_cu.c wg_store) */
    int wzn, wzs;                     /* wgq: the pair's z-chunk wzs of wzn (lower.c NWC_WGQ_ZCAP; conv_cu.c wq_zc), 0 0 the whole volume */
    int wxd;                          /* wgq (CONVW prep and its CONV): x read by the CONV itself from its stored e4m3 slot (its ga), rounded
                                         along x in shared memory; the prep rounds g only (conv_cu.c nwc_wgq_xdirect) */
    int dv[NWC_DV];                   /* CONV: the variant of its plan the tuner picked (conv_cu.c dvar), zeros the default */
    int whf;                          /* CONV, CONVW: Winograd's products in f16 (lower.c nwc_wino_f16) */
    int phf;                          /* ATTN: the bf16 forward's products in f16, their sums in f16 a tile of 64 keys (or a head's dims), f32 across the tiles (NWC_ATTN_F16) */
    int wino;                         /* CONVW: its conv's dv[8] (0 the default, 1 direct, 2 Winograd, 3 tcgen05, 4 taps in K: the packed weights' layout);
                                         CONV: 1 direct only (schedule SC_DIRECT) */
    int ar;                           /* MAP: a copy whose output the replicas all-reduce in place, their number (dp.c) */
    int64_t slo, sn;                  /* SCATTER, exact sums (part): the targets [slo, slo + sn) it adds (lower.c scatter_chunks; sn 0: all) */
    int nxo, xo[8], xr[8];            /* MAP without a reduction, row-major: further outputs, slots xo stored xr at the output's index
                                         (lower.c absorb: an optimiser's moments with its parameter); a reduction (lower.c redfuse):
                                         sibling reductions over the same domain, xr reduced by xop[j] (R_SUM / R_MAX) */
    int xop[8];
    int xi[8];                        /* QST: xo[j]'s value xr[j] stored at the index xi[j] (lower.c find_qabs: the map it computes) */
    /* CONV forward form: per-voxel sums over the channels its epilogue stores (lower.c add_vstats): xo[j] the [N][1][spatial] slot,
       xr[j] the summand (as st's), vsk[j] -1 a plain sum, else the plain sum j' whose voxel total the summand reads as the float
       variable 15 + j' (conv_cu.c fwd_vstats) */
    int vsk[8];
    /* GEMM (GPU): row statistics in its epilogue, not its product stored (lower.c gemm_rowstats): its product's only readers were
       rs reductions along its rows (a large head's max, sum of exp(x - max), argmax, logsumexp, a target's logit), now xo[j] the
       slot of statistic j, xr[j] its summand in this pool (the product var 4, statistic i's row value var 5 + i), rsk[j] its kind
       (RS_*), rsd[j] the max it depends on; out the partials [row][n tile][rspf] a finish (<name>_f) combines */
    int rs, rsk[8], rsd[8], rsf[8], rspf;
    /* QST (a stored format's writer): domain [N][spatial...][blocks], v[rank] the channel in the block (red[0] values); root the
       value; dc[0] the format, dc[1] the rounding seed, dc[2] C, dc[3] the spatial size */
    /* CONV forward form: group statistics its epilogue adds up (lower.c stat_of): st[i] the summand, an expression of the output
       value (the load epi) at v10..v14 (n, co, z, y, x), into slot sts[i] of [N][stg[i]] sums; CONVW: sts the slots it zeroes.
       stk[i]: 0 a plain sum, 1 / 2 a variance's sum of x - c / (x - c)^2 (lower.c add_m2; c the thread's first value, then the
       group's mean: conv_cu.c stats_*). The sums are exact (128-bit fixed point), so the same in every run whatever order the
       blocks finish in; the last block writes them out (part) */
    int nst, st[3], sts[6], stk[3], epi;
    int part;                         /* a deterministic reduction's scratch slot + 1 (0: none): CONV the statistics' exact sums,
                                         non-finite flags and a counter (conv_cu.c stats_part); MAP, a block reduction split over
                                         blocks (emit.c nwc_cu_split): their partial sums and counters */
    int dmx;                          /* CONV forward form and its CONVW: the input stored e4m3 (ST_MX8), on the block-scaled mma */
    int w8;                           /* ... e4m3 weights, an e2m1 input widened (NWC_W_E4M3, NWC_PREC) */
    int dsp;                          /* CONV forward form (a data gradient's of transposable weights) and its CONVW: NWC_CSP_CI
                                         weights 2:4 along the input channels (nt_sparse24 / 24t: bf16 m16n8k32, e4m3 k64),
                                         NWC_CSP_PAIR pair-wise 4:8 (nt_sparse48p: e2m1 k128), on the sparse mma; the CONVW
                                         kernel compressing them */
    int qo;                           /* CONV forward form: its output slot a stored format (ST_*) its epilogue writes (lower.c fq) */
    int64_t gpair;                    /* GEMM: its columns paired (lower.c find_gpairs): B's column n is the original's n / 2 + (n % 2) gpair,
                                         a thread's even / odd accumulators (the loads epi / epi2 of oex) give the stored value oex at
                                         column v2 = n / 2 of the gpair-wide output; 0: none */
    int epi2;
    int64_t gsplit;                   /* GEMM: its epilogue stores two values a column (lower.c find_gsplits): oex at gout, column v2, and
                                         oex2 at gout2, column v2 + gsplit, of a 2 gsplit wide output, both expressions of the accumulator
                                         (the load epi) and same-row buffers; 0: none */
    int oex2, gout2;
    int oex;                          /* CONV forward form: the value it stores, an expression of its output (the load epi) at v10..v14
                                         (n, co, z, y, x) and of small or same-shaped buffers (lower.c find_epis); 0: the output itself */
    int nos;                          /* CONV forward form, vn: its value oex not stored (lower.c find_qcat: read only through its stored
                                         format q2), only q2 */
    int vn;                           /* CONV forward form: its epilogue value oex reads its per-voxel sums' totals (v15 + j; lower.c
                                         find_vnorm: a channel norm applied in the epilogue), its sums of the accumulator itself */
    int q2, q2x;                      /* ... and a stored format of a function of that value (q2x: of the load epi, v10..v14), slot q2 + 1
                                         (0: none), written by the same epilogue (lower.c find_epis; seed qseed) */
    uint64_t qseed;                   /* ... with this rounding seed (0 nearest) */
    int qx;                           /* ... the value it stores: an expression (node + 1) of the conv's output (load epi) at v10..v14, a data
                                         gradient's elementwise reader (lower.c dg_epi); 0: the output itself */
    int stnb;                         /* CONV: bit i, group statistic i summed over the batch too (a [stg[i]] buffer, not [N][stg[i]]) */
    uint64_t sqseed;                  /* CONV, dmx 3 / 4: the staged rounding's seed (0 nearest; else keyed by the flat index) */
    int sxl;                          /* CONV, dmx 3 / 4: its expression's one stored (MX, else bf16; channels-last) load at the input's own
                                         position and channel, node + 1: staged 8 channels a vector load (0: per element) */
    int64_t stg[3];
    int msk;                          /* CONV forward form: a block mask's slot + 1 (nt_sparse_begin; 0 none): tiles of blocks where it
                                         is 0 skip their sums; mblk the blocks' extent in output voxels, mnb the mask's extent */
    int64_t mblk[3], mnb[3];
    /* a shift slot [N][shg] the epilogue's shifted sums read (the first value any block stores for the group, so a group's
       variance does not cancel: lower.c add_m2): shs1 its slot + 1 (0: none), shx the index token of its load in the summands, shf
       the value to take it from (the summands' operand, an expression of the output value) */
    int shs1, shx, shf;
    int64_t shg;
    /* ATTN (OP_ATTN, OP_ATTN_BWD; attn_cu.c on the GPU under bf16, else the scalar kernel of emit.c): dc[0] batch entries,
       [1] Sq, [2] Sk, [3] D, [4] Dv, [5] causal, [6] window radius + 1, [7] 1 backward, [8] the fp8 kernel; at[] the operands'
       expressions at v0 the batch entry, v1 query i, v2 key j, v3 q / k column d, v4 v column e: at[0] q(v0, v1, v3),
       [1] k(v0, v2, v3), [2] v(v0, v2, v4), [3] mask(v0, v1, v2) or -1, backward [4] o(v0, v1, v4), [5] its log-sum-exp
       (v0, v1), [6] dO(v0, v1, v4), [7] rowsum(dO o)(v0, v1) or -1 (nwc_attn_fa2: the q and atomic modes); the kernel's tasks: shape[0] (rank 1) */
    int at[8];
    /* roofline accounting (lower.c, at lowering): DRAM bytes (every slot the kernel reads or writes, once, by dtype), multiply-adds,
       and whether a conv runs on the bf16 tensor cores */
    double rbytes, rmacs;
    int s2d;        /* CONV: its input a space-to-depth (lower.c s2d_x), never a plain load of a buffer */
    int zs;         /* CONVW: only the zeroing of its conv's statistics (out and sts): the weights packed by another (lower.c pack_split) */
    int cs[3];      /* CONV forward form, natively strided (lower.c s2d_native): its stride along z, y, x (0 or 1: none) */
    double tmacs;   /* CONV: the multiply-adds of the conv it stands for, when it does more (a space-to-depth's zero taps) */
    int rbf;
    int hm, *hsl;                     /* GPU, a map: hm > 1 the kernels of hm identical maps fused horizontally (lower.c hfuse), member m
                                         at blockIdx.y m; hsl their buffers, member-major, in the order of the leader's (nwc_kslots) */
    int untuned;    /* a trial's GEMM / conv the tuner has no choice cached for: at its default schedule (jit.c tune_cached) */
    char *lop;      /* NWC_PERFLINT: the net op it computes (perflint.c nwc_lint_op), malloc'd */
    uint64_t lid;   /* ... its trace node's id + 1 */
    uint64_t *pv;   /* GPU: the values of its sizes, the arguments after its buffers (emit.c lift_on, jit.c klift), npv of them */
    int npv;
} kern;

/* a GEMM schedule (emit.c): the GPU tile and the instruction it computes with */
typedef enum { GP_F32, GP_TF32, GP_BF16, GP_TC5 } gprec;   /* GP_TC5: bf16 on tcgen05 (sm_100a / sm_103a) */
typedef struct { int bm, bn, bk, tm, tn, aord, bord; gprec prec; int split, qs; } gcfg;   /* aord / bord: 1 loads along k first;
                                                                                             split: k ranges added atomically; qs: the
                                                                                             block-scaled ring's stages, 0 its rule */

typedef struct { int slot; int kind; nt_node *target; } jroot;   /* kind 0 out, 1 assign (target the parameter), 2 read */

/* a step's schedule beyond tiles (lower.c consults it, jit.c's search picks it): bits that change how big ops lower */
enum {
    SC_GEMM_FWD = 1,   /* forward / data-gradient convs the direct conv would take run as the implicit GEMM */
    SC_GEMM_WG = 2,    /* weight-gradient convs likewise */
    SC_FMA = 4,        /* NWC_GEMM=bf16: direct convs with 8 or fewer in or out channels on f32 FMA instead of the tensor cores */
    SC_MAT = 8,        /* a direct conv's operand expressions materialised by an elementwise kernel (not recomputed in staging) */
    SC_ROWMAJOR = 16,  /* no channels-last buffers */
    SC_NOGN = 32,      /* group-norm sums as reductions of their own, not in the conv epilogue */
    SC_STORE = 64,     /* elementwise nodes with several users stored, not recomputed in each (lower.c recompute) */
    SC_DIRECT = 128,   /* no Winograd: forward-form 3^3 convs on the direct conv's plans only (conv_cu.c) */
    SC_NBITS = 8
};
/* GPU, one launch of a program (jit.c plan_gpu): grid, block, shared bytes, the argument slots, the slot to clear first */
typedef struct glaunch {
    const char *name;
    unsigned grid[3], block[3];
    size_t shm;
    int ns, *sl;             /* the slots of the arguments */
    int zero;                /* slot to clear first, or -1 */
    size_t zbytes;
    const char *fname;       /* a kernel to run after it on the same buffers (conv_cu.c stats_fin, emit.c emit_cu_gemm_fin), or null */
    unsigned fgrid[3], fblock[3];   /* its launch shape */
    const char *pname;       /* a kernel to run before it (after the clearing) on the same buffers (emit.c emit_cu_gemm_pre, attn_cu.c attn_prep), or null */
    unsigned pgrid[3], pblock[3];
    const char *aname;       /* a kernel before pname (emit.c emit_cu_gemm_amax: nvfp4's per-tensor maxima), or null */
    unsigned agrid[3];
} glaunch;
/* plan.c: a copy between the arena and host memory before kernel `at` (dir 0 down, 1 up) */
/* the transfers' state on one device: NWC_MEM_OVERLAP's copy streams (downloads, uploads: both directions at once), each
   transfer's start and done events, and the host memory they go to (pinned) */
typedef struct { void *xcs[2], **xev, *xhost; size_t xhn; int xreg; } jxstate;   /* (xreg: xhost mapped here and registered, nwc_pin_alloc) */
typedef struct { int at, dir, slot; size_t hoff, bytes; int join; } jxfer;   /* join >= 0 (NWC_MEM_OVERLAP): on the copy stream, the
                                                                             kernels waiting for it before kernel `join` (nk: the step's end) */
typedef struct jprog {
    char *key;
    uint64_t hash;
    int backend;
    int sched;                        /* SC_* */
    jslot *slot;
    int nslot;
    kern *k;
    int nk;
    jroot *root;
    int nroot;
    size_t arena_bytes;
    /* plan.c: offloaded buffers' transfers (xfi[i]: the first before kernel i), their host memory, the plan's numbers */
    jxfer *xf;
    jxstate xs;                       /* their state on the device (data parallel: replica 0's; dp.c holds the others') */
    int nxf, *xfi;
    size_t host_bytes;
    nt_mem_info mem;
    /* built (jit.c) */
    void *so;                         /* CPU: dlopen handle */
    void (**cfn)(void *const *, int64_t, int64_t);
    char *ptx;                        /* GPU */
    const char **kn;                  /* GPU: each kernel's name, from its text (nwc_kcanon), interned */
    void **kmod;                      /* GPU: each kernel's module (struct __mcuda_module *: the program in parts, compiled side by side) */
    /* GPU, a cold build's first run overlapped with its precompile (jit.c ov_*): each kernel's part, each part's range of the
       workers' sequence numbers and whether it is loaded; novq parts still pending (0: none), the precompile stamp to write */
    int *ovk, *ovq, novq;
    unsigned char *ovld;
    char *ovst;
    void *arena;
    int ashared;                      /* GPU: arena is the shared one (jit.c sharena), not its own */
    gcfg *cfg;                        /* GPU: the schedule of each GEMM kernel */
    /* GPU, replay (jit.c): the launches' arguments worked out once; pinned buffers the outputs are copied to; the step's
       kernels and copies captured as a CUDA graph, valid while the buffers it was captured with are the ones bound */
    struct glaunch *plan;
    void **ostage;                    /* per root: pinned host copy of an output (kind 0) */
    void **oside;                     /* per root: a big output's device copy, downloaded on the copy stream while the next step runs (NWC_OUT_OVERLAP) */
    void **istage;                    /* per slot: its page-locked host stage (a pageable source's upload does not overlap the kernels) */
    void **iside;                     /* per slot: a big input's device copy, uploaded on the input stream while the step before runs (NWC_IN_OVERLAP) */
    int ifull;                        /* an iside was refused: the device is full */
    int tail, tailk, tailmiss;        /* GPU: the next step's inputs into the arena at tailo once kernel tailk is reached (jit.c tail_find; tail 0: not looked, -1: no) */
    size_t tailo;
    void *gexec;                      /* cudaGraphExec_t */
    void **gB, **gdst;                /* the bindings it was captured with */
    void *gxh;                        /* and the host room its transfers used (nwc_plan_xhost) */
    uint64_t gfree;                   /* and how many allocations had been freed then (jit.c nwc_gfreed) */
    int gruns, gcaptures, nograph;
    /* GPU, a program that assigns nothing: its kernels of parameters alone (jit.c konst_find) and the buffers they write, kept
       between runs and made again when a parameter changed (kver: nwc_pver at the last time; kpar: the parameters' addresses then) */
    char *kon;                        /* per kernel; null: none or not looked for (konst: 0 not yet, 1 looked) */
    int konst;
    int64_t *koff;                    /* per slot: its offset in kbuf, or -1 */
    void *kbuf, **kpar;
    size_t kbytes;
    uint64_t kver;
    uint64_t srn;   /* its runs so far: stochastic rounding's step (nwc.h nwc_sr_set) */
    int nrep;                         /* data parallel: the replicas its all-reduces span (0: none) */
    void *dp;                         /* their state (dp.c) */
    struct jprog *next;
    uint64_t shash;                   /* the structure's hash (nwc_graph_skey; the program-churn guard, jit.c churn) */
    uint64_t lastrun;                 /* the run that last used it */
    char *ishape;                     /* its inputs' shapes, for the guard's warning */
} jprog;

/* lower a step: roots[i] with kinds; slots for the leaves come out in a canonical order so the key is the program's identity */
jprog *nwc_lower(int n, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend, const char *key, int sched);
char *nwc_graph_key(int n, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend);
char *nwc_graph_skey(int n, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend);   /* ... the structure alone, no sizes */
char *nwc_graph_shkey(int n, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend);   /* ... sizes, no constants or conv attributes */
char *nwc_sched_share_path(int n, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend);   /* the search's winner for siblings (null: NWC_SEARCH_SHARE=0) */
void nwc_prog_free(jprog *);
size_t nwc_slot_bytes(const jslot *);
int nwc_slot_bw(const jslot *);       /* ST_MX*: the block */
int64_t nwc_slot_so(const jslot *);   /* ST_MX*: the scales' first byte */

/* emit.c */
char *nwc_emit_c(const jprog *);
char *nwc_emit_cu(const jprog *);
char *nwc_emit_cu_range(const jprog *, int k0, int k1);
char *nwc_kcanon(const char *body, const char *name, const char **canon, uint64_t **pv, int *npv);   /* pv: its sizes' values (emit.c lift_on; nullptr: none allowed) */
uint64_t nwc_udiv_magic(uint64_t d);
char *nwc_kc_lits(char *src);   /* the size markers (emit.c lift_on) written as literals, src freed */   /* body renamed to its content's name */   /* the kernels k0 .. k1 - 1 alone */
char *nwc_kc_ids(const char *src);        /* its numbered names (b<slot>, t<node>, v<i>) renumbered as they first appear (jit.c) */
char *nwc_kc_ids_free(char *src);         /* ... and src freed */
/* one GEMM kernel under a given schedule, named name (the tuner's candidates) */
char *nwc_emit_cu_gemm(const jprog *, int ki, const gcfg *, const char *name);
int nwc_gemm_candidates(const kern *, gprec, int sms, gcfg *out, int max);
int nwc_gemm_short(const kern *, const gcfg *, int nc, int sms);   /* a short-k GEMM's untuned schedule, -1 none (emit.c) */
void nwc_gemm_grid(const kern *, const gcfg *, unsigned grid[3], unsigned block[3]);
int nwc_gemm_ok(const kern *, const gcfg *);
/* the GPU launch shape of kernel i: block-per-output reduction or thread-per-output */
int nwc_cu_blockred(const kern *);
extern int nwc_q8_requant;   /* (mx_test: the fp8 stores quantize then encode, as before enc(q(y)) = enc(y) was used) */
int nwc_q4_requant(void);   /* (and the e2m1 stores: nwc_q8_requant or NWC_Q4_REQUANT=1) */
int nwc_cu_warpred(const kern *);                               /* a reduction, a warp an output (emit.c) */
int nwc_cu_colred(const kern *);                                /* a reduction, 32 outputs a block (emit.c) */
int nwc_cu_chred(const jprog *, const kern *);                   /* a reduction to a channels-last operand's channels, a block all of them (emit.c) */
int nwc_cu_unrolled(const kern *);                              /* a map 4 elements a thread (emit.c) */
extern int nwc_brick_n;   /* emit.c nwc_cu_brick: maps written brick by brick */
int64_t nwc_cu_cloop(const kern *);                             /* an unrolled map a thread looping the channels: its threads (emit.c) */
int nwc_cu_tmap(const kern *, int *vo, int *vi);                /* a layout-changing map, tiled (emit.c) */
int nwc_cu_tmap_cut(const kern *, int vo);                      /* ... its tile pass's node (the rest after it), or -1 */
int64_t nwc_cu_tmap_tiles(const kern *, int vo, int vi);        /* its blocks */
int64_t nwc_cu_dw_tiles(const kern *);                          /* a depthwise conv's blocks (emit.c emit_dw) */
int64_t nwc_ieval(const xpool *, int e, const int64_t *v);     /* an integer expression at the variables v (0 where it cannot) */
int nwc_first_load(const xpool *, int e, int depth);           /* the first buffer load under e, -1 if none */
int nwc_cu_split(const jprog *, const kern *);
char *nwc_emit_cu_one(const jprog *, int ki);   /* one kernel's CUDA source, without the prelude */   /* blocks per output of a split block reduction */
int64_t nwc_qst_tiles(const kern *);              /* QST on the GPU: its blocks, 32 positions of one channel block each */

/* conv_cu.c: the direct conv kernels (CONV, CONVW) as CUDA C, their launch shape (zero: the runtime zeroes the output
   first), a description for the profile */
char *nwc_emit_cu_conv(const jprog *, int ki, const char *name);   /* name: nullptr for k<ki> */
int nwc_conv_params(const kern *, int vals[NWC_DV][8]);           /* the tuner's values of each variant parameter (kern dv) */
int nwc_conv_variant(const kern *, const int dv[NWC_DV], char *sig, size_t n);   /* 0: no such plan; else its signature */
double nwc_conv_model(const kern *, const int dv[NWC_DV], int sms, int thr_sm, size_t smem_sm, int *fam, double feat[3]);   /* the tuner's cost model (lower: faster) */
uint64_t nwc_conv_geom(const kern *, int sp);   /* its geometry, not its text (sp 0: nor its batch and extents): the key of the tuner's shipped picks */
const char *nwc_srseed(uint64_t seed);   /* emit.c: a GPU kernel's stochastic-rounding seed, salted with the step at run time */
int nwc_emit_lift(int on);   /* emit.c: its sizes as markers (lift_on), the old value */
int nwc_cu_load_text(char *buf, size_t n, const jprog *p, int s, int i);   /* emit.c: slot s's load at t<i> as an expression writes it */
extern _Atomic int nwc_wgvec_multi;   /* weight-gradient parts staged with several vector loads (conv_cu.c wg_vec_loads; a test's count) */
extern int nwc_conv_cands_done;   /* NWC_CONV_CANDS=1: the convs' candidates compiled so far (jit.c nwc_conv_cands_cc) */
int nwc_conv_pack(const kern *);                                  /* CONV: its weights' packing (1 direct, 2 Winograd, 3 tcgen05) */
int nwc_wino_default(int64_t ci, int64_t co);                /* a 3^3 conv of ci -> co channels runs Winograd where it can, untuned */
int nwc_conv_wino(const kern *);                                  /* CONV: its plan is Winograd F(2,3) */
void nwc_conv_grid(const kern *, unsigned grid[3], unsigned block[3], size_t *smem, int *zero);
int64_t nwc_conv_chunks(const kern *);
void nwc_conv_desc(const kern *, char *buf, size_t n);
int nwc_gemm_nv(const kern *);                                    /* <name>_a before <name>_p: nvfp4's operand maxima */
int nwc_gemm_pre(const kern *);                                   /* <name>_p before it: the block-scaled GEMM's operands rounded once */
void nwc_gemm_pre_grid(const kern *, unsigned grid[3], unsigned block[3]);
int nwc_conv_fin(const kern *);   /* its statistics finished by a kernel of their own after it, k<i>_f (glaunch fname) */
int64_t nwc_conv_wgq_bytes(const kern *);
int nwc_conv_wgq_check(const kern *, const uint8_t *, int64_t[5]);
int nwc_wgq_xdirect(const jprog *, const kern *);   /* the wgq prep k's x: read by its CONV directly (kern wxd) */   /* the mxf4 weight gradient's CONVW: its rounded operands' bytes */
int nwc_sms(void);   /* the device's SMs (conv_cu.c) */
int64_t nwc_gemm_tiles(const kern *, const gcfg *);   /* a GEMM's output tiles under a schedule (emit.c) */
int nwc_scatter_fin(const kern *);                    /* a scatter's exact sums: k<i>_f joins them (emit.c) */
int nwc_scatter_sh(const jprog *, const kern *);      /* ... added up a block in shared memory: its blocks, or 0 (emit.c) */
int nwc_gemm_fin(const kern *, const gcfg *);         /* split-K, deterministic: its sums by a kernel after it, k<i>_f */
unsigned nwc_gemm_shm(const kern *, const gcfg *);   /* a GEMM schedule's dynamic shared bytes (emit.c) */
int64_t nwc_conv_wsize(const kern *, nt_dtype *dt);   /* CONVW: the packed weights' elements and type */
/* attn_cu.c: the flash-attention kernels on the tensor cores (NWC_GEMM=bf16), their launch shape */
int nwc_attn_tc(const kern *);                                  /* 0: the scalar kernel of emit.c */
int nwc_attn_simt(const kern *);                                /* the f32 tiled forward (attn_cu.c) */
int nwc_attn_fa2(int64_t Sk, int64_t D, int64_t Dv);                       /* the backward with rowsum(dO o) an input, dq by atomics */
int nwc_attn_zero(const kern *);                                /* its mode: 2 float atomics (its output zeroed before it), 3 fixed point */
int nwc_attn_pre(const kern *);                                  /* the bf16 forward on k and v rounded once: k<i>_p, k<i> on k->part (emit_fwd2) */
int nwc_attn_fixed(const kern *);                               /* the backward v3: k<i>_p, k<i>, k<i>_f on k->part (attn_cu.c emit_bwd3) */
size_t nwc_attn_part_bytes(const kern *, size_t *zb);
/* staging helpers (emit.c), for the GEMM and conv emitters: a 16-byte cp.async (bytes read of it, the rest zeros), the
   commit / wait (pending >= 0: wait_group pending), an ldmatrix x4 (trans: .trans) at base + off; b an emitter's sbuf */
void nwc_cu_cpasync(void *b, const char *dst, const char *src, const char *bytes, const char *ind);
void nwc_cu_cpasync_wait(void *b, int commit, int pending, const char *ind);
void nwc_cu_ldsm4(void *b, int trans, const char *r0, const char *r1, const char *r2, const char *r3, const char *base, int off, const char *ind);           /* its scratch bytes, the first zb of them cleared */
void nwc_attn_prep_grid(const kern *, unsigned g[3]);           /* k<i>_p's grid (256 threads a block) */
int nwc_attn_f8(const kern *);                                  /* the fp8 forward kernel */
char *nwc_emit_cu_attn(const jprog *, int ki);
void nwc_attn_grid(const kern *, unsigned grid[3], unsigned block[3], size_t *smem);

/* emit.c, for conv_cu.c: the statements of the subexpression at root (names t<id>, variables v<i>) */
char *nwc_cu_sub(const kern *, int root, int ind);
int nwc_x_picks(const kern *, int root, int v);   /* whether root chooses between expressions by variable v itself */
char *nwc_cu_sub_each(const kern *, int root, int v, int n, int *id, int ind);   /* root at variable v = 0 .. n - 1 (value i: t<id[i]>) */
enum { NWC_KSLOTS = 256 };   /* the most buffers a kernel touches (callers' int sl[NWC_KSLOTS]) */
int nwc_kslots(const jprog *, const kern *, int *s);
int nwc_same_index(const kern *, int slot);
/* (an allocation asked of the driver keeps its size for the message where it is refused: nwc_asked.h, ck in jit.c and dp.c) */
extern thread_local size_t nwc_asked;
[[noreturn]] void nwc_refused(const char *what);
long long nwc_host_avail(void);       /* the host's memory to be had, bytes (-1: not known) */
int nwc_host_room(size_t n);          /* n bytes of host memory can be had now */

/* cc.c: compile source text through the cache; returns the path of the built artefact (.so or .ptx), malloc'd */
char *nwc_cc(const char *src, int cuda);
char *nwc_read_ptx(const char *path, long *len);   /* a cached PTX, zstd or plain, NUL-terminated (malloc'd); null if unreadable */
char **nwc_cc_many(char *const *srcs, int n, int cuda);   /* side by side; each result malloc'd */
const char *nwc_mcc_path(void);
/* the GPU code is made for, ten times its compute capability (1200 Blackwell RTX 50xx, 890 Ada, 860 / 800 Ampere): NWC_CUDA_ARCH's
   number, else device 0's; 1200 on mcuda's CPU emulator. Gates what the kernels use (nwc_gpu_has) */
int nwc_gpu_arch(void);
void nwc_set_gpu_arch(int arch);   /* code for that GPU from now on, not this machine's (only compiled then: nwc_freeze_dry); 0: this machine's again */
const char *nwc_cuda_arch_flag(void);   /* mcc's --cuda-arch=N[a] for it (NWC_CUDA_ARCH verbatim if set) */
uint64_t nwc_mcc_id(void);   /* the compiler's identity (a hash of its bytes; 0: no compiler), in the caches' keys */
enum { GPU_MXMMA, GPU_F8MMA, GPU_F8CVT, GPU_F4CVT, GPU_TC5 };
int nwc_gpu_has(int feature);   /* block-scaled mma (sm_120a); fp8 mma, fp8 conversions (sm_89+); fp4 conversions (sm_100a+) */
/* the most shared memory a block may have (bytes): the device's opt-in limit, at most 99 KB (what the kernels are planned for:
   NVIDIA's since Ampere; an AMD GPU has 64 KB); 99 KB on mcuda's CPU emulator */
int nwc_gpu_smem(void);

/* jit.c */
enum { BK_REF, BK_CPU, BK_GPU };
int nwc_backend(void);
int nwc_backend_default(void);   /* NWC_BACKEND, else gpu when there is one, else cpu */
extern int nwc_plan_last_rp, nwc_plan_last_rpg;
extern int nwc_gemm_mxst_last;   /* lower.c gemm_mx_store: the last lowering's paired GEMM outputs stored MX e4m3 (tests) */
extern int nwc_gemm_bf16_last;   /* lower.c gemm_bf16_store: the last lowering's tensors stored bf16 for bf16 GEMMs */   /* the last plan's recomputes given partials of their own, of them GEMMs (plan.c re_part; tests) */
extern int nwc_plan_hf_remaps;   /* hfused kernels whose buffers a plan remapped, since the start (plan.c; tests) */
void nwc_dev_held(char *buf, size_t n);   /* (jit.c: the device memory held besides the persistent tensors, a line) */
int64_t nwc_shared_arena_bytes(void);   /* (jit.c: the arena the GPU programs share, its bytes: reused by the next program) */
int nwc_arena_share(void);   /* (jit.c: the GPU programs share one arena, NWC_MEM_SHARE) */
void nwc_dev_calib_reset(void);   /* tests: the device's clock and bandwidth measured again (from NWC_CACHE, else the device) */
extern int nwc_plan_last_cmpexact;   /* the last plan's compressed buffers offloaded instead: read by a recomputation or an equality (plan.c; tests) */
extern int nwc_plan_last_cmpshare;   /* the last plan's compressed slots sharing bytes with a buffer live at their copy (plan.c; tests) */
extern int nwc_plan_last_bd, nwc_plan_last_rsplit, nwc_plan_last_written;   /* the last plan's recomputed data-gradient convs, block-split reductions, candidates refused as written again (plan.c; tests) */
extern int nwc_in_tail_n;   /* jit.c tail_find: the steps whose inputs went up into the arena (tests) */
void nwc_set_backend(int);
void nwc_ht_step_begin(void);
void nwc_jit_run(int n, nt_node *const *roots, const int *kinds, nt_node *const *targets, float *const *dst);
void nwc_jit_reset(void);
void nwc_gpu_plan(jprog *);           /* the launches of a GPU program (grid, block, arguments), worked out once */
/* freeze.c: nt_freeze_begin turns on nwc_freeze_on; jit.c then tells it each run's program and its bound leaves */
extern int nwc_freeze_on;
extern int nwc_freeze_dry;   /* 1: a step is compiled and noted, not run, its outputs zeros (export.c: another GPU's code) */
void nwc_freeze_note(jprog *, nt_node *const *leaf, int nleaf, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets);
void nwc_freeze_reset(void);          /* the programs are going away */
/* prec.c: trial programs (not cached; schedule 0, cached kernel tiles), run as a step or timed (kernels only, seconds) */
jprog *nwc_jit_trial(int n, nt_node *const *roots, const int *kinds, nt_node *const *targets);
int nwc_jit_trial_fits(int n, nt_node *const *roots, const int *kinds, nt_node *const *targets, int sched, double gb[2]);
jprog *nwc_jit_trial_sched(int n, nt_node *const *roots, const int *kinds, nt_node *const *targets, int sched);
extern int nwc_trial_tune;   /* nonzero: trials tune their kernels (as a step does), not only the tuner's cached choices */
void nwc_jit_time_kernels(jprog *, int n, nt_node *const *roots, double *kt, int reps);   /* joint.c: each kernel's time (GPU) */
void nwc_jit_exec(jprog *, int n, nt_node *const *roots, const int *kinds, nt_node *const *targets, float *const *dst);
double nwc_jit_time(jprog *, int n, nt_node *const *roots);
void nwc_jit_drop(jprog *);
char *nwc_prec_path(const char *key);     /* <cache>/prec/<hash of the key and the device> (malloc'd) */
char *nwc_cache_dev_path(const char *sub, const char *key);   /* <cache>/<sub>/<hash of the key and the device> */
char *nwc_gopt_path(const char *key);     /* <cache>/graphopt/<hash of the key and the device> (malloc'd) */
void nwc_roofline(double *bw, double rate[3]);   /* bytes / s, MACs / s (f32, bf16, e4m3) of the device (gopt.c) */
float *nwc_param_host(nt_node *p);         /* a parameter's host copy, current */
void nwc_param_host_written(nt_node *p);   /* ... written: every other copy is stale */
void nwc_sync_val(nt_node *p);        /* a parameter's double value current (for the reference) */
void nwc_param_dirty_val(nt_node *p); /* the double value was written: every other copy is stale */
void nwc_param_fill(nt_node *p);      /* a parameter's initialisation (nt_init_*: made when first read) made in its double value */
void nwc_param_fill_all(void);        /* ... of every parameter */
void nwc_param_take(nt_node *p, float *h); /* h (malloc'd, numel floats) is the parameter's value from now: its host copy, the double
                                              value made from it when read (nwc_sync_val) */
void nwc_jit_free_node(nt_node *);
/* input buffers: reused across steps (no page faults each step), page-locked under the GPU backend (fast uploads) */
void *nwc_raw_alloc(size_t bytes);
void nwc_raw_free(void *);
typedef struct { int programs, compiles, runs, evicted; } nwc_jit_stats;   /* evicted: programs the churn guard freed */
nwc_jit_stats nwc_jit_get_stats(void);
/* NWC_JIT_TIMES=1: where the compile / tune time goes, printed at exit */
typedef struct { double mcc, pre, tload, tgemm, tgl, tconv, tcl, srch, build, first, tgcc, tgpre, newp; long nwarm, nmcc, nccache, npre, nprek, ngemm, ngl, nconv, ncl, nrounds, nbuild, nship, nnewp; } nwc_jt_t;
extern nwc_jt_t nwc_jt;
void nwc_jit_log(const char *fmt, ...);
double nwc_wall(void);
int nwc_cpus(void);
#include <stdio.h>
#include <sys/types.h>
pid_t nwc_spawn(const char *path, char *const *argv, char *const *envp, int quiet);   /* without copying this process */
pid_t nwc_spawn_io(const char *path, char *const *argv, char *const *envp, int quiet, int in, int out);   /* in / out: its stdin / stdout (-1: ours) */
int nwc_cc_cached(const char *src, int cuda);
FILE *nwc_cache_wopen(const char *path, char *tmp, size_t n);   /* a cache file written under a temporary name ... */
void nwc_cache_wclose(FILE *, const char *tmp, const char *path);   /* ... and renamed to path (atomic) */
const char *nwc_cache_dir(void);   /* NWC_CACHE, else ~/.cache/nwc (made if missing) */
typedef struct nwc_ccjob nwc_ccjob;
nwc_ccjob *nwc_cc_begin(const char *src, int cuda);   /* one compile, not waited for */
char *nwc_cc_poll(nwc_ccjob *, int wait);              /* its path when done (the job freed), else nullptr */   /* whether nwc_cc has it already */   /* the cores this process may use (affinity, cgroup quota) */

/* jit.c, for dp.c: the pieces of a run */
void *nwc_dev_copy(nt_node *);
float *nwc_host_copy(nt_node *);
void nwc_gpu_launch(jprog *, int i, void **B, void *stream);
void nwc_cpu_kernel(jprog *, int i, void **B);
nt_node **nwc_leaves(int nr, nt_node *const *roots, int *n);   /* the leaves in binding order, malloc'd */
struct __mcuda_module *nwc_cu_module(char *src);
/* dp.c: data parallel (NWC_DEVICES, nt_set_devices): a program with all-reduces runs once per replica */
void nwc_dp_run(jprog *, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, float *const *dst);
void nwc_dp_free_prog(jprog *);

/* plan.c: buffer offsets from live ranges; under a memory budget, recomputation and host offload (after lowering) */
void nwc_plan(jprog *);
void nwc_plan_xfer(jprog *, int i, void **B, void *stream);   /* the transfers before kernel i */
void nwc_plan_xfer_on(jprog *, int i, void **B, void *stream, jxstate *);   /* (dp.c: a replica's, its own state) */
double nwc_kern_floor(const kern *);   /* a kernel's roofline floor on this GPU, seconds (a lower bound; 0: no GPU) */
double nwc_kern_rated(const kern *);   /* the same at the driver's own clocks: what a kernel run again is told to cost (plan.c) */
int nwc_plan_jointime(void);   /* NWC_JOIN_TIME: each overlapped transfer's join timed (uncaptured) */
void *nwc_plan_xhost(jprog *);   /* the host room its transfers use now (the shared one fetched, grown if need be) */
void nwc_gfreed(const void *p, size_t n);   /* called before memory a captured graph may hold is freed (jit.c) */
void nwc_plan_xstate_free(const jprog *, jxstate *);
size_t nwc_plan_pin_bytes(void);   /* (the offloads' pinned host rooms held, bytes: NWC_HOST_REPORT) */
void nwc_host_report(void);   /* (jit.c, NWC_HOST_REPORT: after a step) */
void nwc_plan_free(jprog *);
double nwc_pcie_bw(void);          /* the host link, bytes a second (measured once: jit.c) */
int64_t nwc_vram_budget(void);      /* the planner's: the one set, else on the GPU from its free memory */
int64_t nwc_vram_set_bytes(void);   /* the one set (nt_set_vram, NWC_VRAM), 0 none */
int64_t nwc_persist_bytes(void);
int64_t nwc_parse_bytes(const char *);
extern int nwc_plan_nobudget;
int64_t nwc_vram_room(void);   /* what a program may take, parameters included: the free memory, the parameters there, the shared arena (0: no GPU) */
extern int64_t nwc_vram_free_test;   /* tests: the free device memory the automatic budget sees (-1: cudaMemGetInfo) */

/* pool.c */
int nwc_threads(void);
void nwc_pfor(int64_t n, int64_t grain, void (*fn)(void *, int64_t, int64_t), void *ctx);
void nwc_copy(void *dst, const void *src, size_t n);   /* memcpy, on the pool when large */

/* perflint.c: NWC_PERFLINT=1, remarks on slower paths taken, ranked by the time they cost at exit (from the profile) */
int nwc_perflint(void);
int nwc_mem_report(void);   /* NWC_MEM_REPORT=1: plan.c reports what the step's memory holds at its peak */
extern int nwc_mem_inplace_last;   /* lower.c assign_inplace: the assignments the last program stores in place */
void nwc_perflint_set(int on);   /* (tests: on or off whatever NWC_PERFLINT says) */
/* nwc-remark v1 (docs/internals.md#remarks): a remark from any layer. layer: a token (lower, emit, conv, gemm, attn, prec, tune,
   search, plan, mem, dp, arch, run, ...); tier 1 a fallback (a slower path taken), 2 measured, 3 static advice; p, k the kernel
   (k < 0 or p null: none yet), t the trace node it is about (or null: the kernel's); cat a fixed token naming the case; frac the
   fraction of the kernel's time it costs (< 0 unknown: its share of the kernel's gap to the floor); fix what to change, in the
   net or in nwc. Costs nothing unless NWC_PERFLINT, NWC_REMARKS or NWC_EXPLAIN is set */
void nwc_remark(const char *layer, int tier, const jprog *p, int k, const nt_node *t, const char *cat, double frac, const char *fix, const char *fmt, ...)
    __attribute__((format(printf, 9, 10)));
/* a step's remark, not a kernel's: ms, its measured cost a step */
void nwc_remark_ms(const char *layer, int tier, const char *cat, double ms, const char *fix, const char *fmt, ...);
int nwc_explain_main(int argc, char **argv);   /* `nwc explain` */
void nwc_prof_join(const char *prof, const char *remarks);   /* mcuda-prof v1's low-occupancy kernels appended to a remarks file */
/* a remark on kernel k of p: its category (a fixed token), the fraction of the kernel's time it costs (< 0: unknown, its gap to the
   floor), the net op (nwc_lint_op), the fix, and what (printf) */
void nwc_lint(const jprog *p, int k, const char *cat, double frac, const char *op, const char *fix, const char *fmt, ...) __attribute__((format(printf, 7, 8)));
const char *nwc_lint_op(const nt_node *t, char *buf, size_t n);
int nwc_lint_count(const char *cat);   /* the remarks recorded (cat null: all) */
void nwc_lint_clear(void);
void nwc_lint_link(const jprog *p, int k, int id, const char *kn);
void nwc_lint_forget(const jprog *p);
void nwc_lint_kernel(int id, const char *what, const char *kn, double t, double floor, long n);
void nwc_lint_report(void);
void nwc_conv_lint(const jprog *p, int ki);   /* conv_cu.c: a built conv's remarks */
void nwc_gemm_lint(const jprog *p, int ki);   /* emit.c: a built GEMM's remarks (its schedule p->cfg[ki]) */
/* the top 53 bits of h as a fraction, rounded once (to even) to a float, in 32-bit integers: h moved up so that its first bit leads,
   the upper half with the lower one's bits as one sticky bit made a float, times 2^-(32 + z). NWC_CLZ(0) is 32: what is left then
   has 21 bits and is exact. Here for emit.c's text and for the test */
#define NWC_UNIT_BODY { h &= ~0x7ffull; const int z = NWC_CLZ((unsigned)(h >> 32)); h <<= z; \
    return (float)((unsigned)(h >> 32) | (unsigned)((unsigned)h != 0u)) * nwc_float((uint32_t)(95 - z) << 23); }
