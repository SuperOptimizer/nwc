/* The GPU's direct 3D convolution (lower.c dconv_kernel): stride 1, dilation 1, kernels up to 3^3, as CUDA C.
   Forward form (forward conv and data gradient): a block owns an output tile of TZ x 8 x 8 voxels and BM output channels;
   per chunk of CK input channels it stages the input tile and its halo once into shared memory (channels-last, the input's
   fused expression evaluated on the way), and every tap is a compile-time offset into it. bf16: mma m16n8k16, weights
   (packed into fragment order by a CONVW kernel) read straight into registers, the input by ldmatrix, fp32 sums. f32: FMA,
   a thread a row of 8 voxels x CPT channels, its weights float4 broadcasts.
   An input stored e4m3 (NWC_ACT=fp8) under bf16: m16n8k32 kind::mxf8f6f4 block-scaled mma, the input's codes and scales staged
   as stored, the weights rounded to e4m3 per 32 input channels by the CONVW kernel (emit_fwd_mx, emit_pack_mx); stored e2m1
   (mx4): m16n8k64 kind::mxf4, 64 channels a chunk with two scales, the weights rounded to e2m1 (emit_pack_mx4).
   Weight gradient: a block owns BM x BN channels and every tap (a warp per (tz, ty), its KW taps in registers), walks a
   chunk of voxel tiles staging g (channels-first) and the input halo, and adds its sums into the output atomically.
   Winograd F(2x2, 3x3) in y, x (bf16 forward form, 3^3; emit_fwd_wino2, emit_pack_wino): the same staging, the halo transformed
   in shared memory, 16 point-wise products a z tap on the mma, the output transform folded into the sums. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "jit.h"

typedef struct { char *s; size_t n, cap; } sbuf;
/* the fp8 stores without stochastic rounding encode y itself: enc(q_e4m3(y)) = enc(dec(enc(y))) = enc(y), for every float
   (mx_test.c mx_codec; all 2^32 under NWC_ENCCHK_ALL=1). nwc_q8_requant (mx_test's byte check): the quantize first, as before */
int nwc_q8_requant;
/* (an e2m1 store's quantize kept too, as before: NWC_Q4_REQUANT=1 - an A/B of encoding once) */
int nwc_q4_requant(void)
{
    static int e = -1;
    if (e < 0) e = getenv("NWC_Q4_REQUANT") && atoi(getenv("NWC_Q4_REQUANT"));
    return nwc_q8_requant || e;
}
#define Q8A (nwc_q8_requant ? "nwc_q_e4m3(" : "(")
#define Q8B (nwc_q8_requant ? ", 0.0f, 0)" : ")")

static void sb(sbuf *b, const char *fmt, ...)
{
    va_list ap;
    for (;;) {
        va_start(ap, fmt);
        const int k = vsnprintf(b->s ? b->s + b->n : nullptr, b->s ? b->cap - b->n : 0, fmt, ap);
        va_end(ap);
        if (b->s && b->n + (size_t)k < b->cap) { b->n += (size_t)k; return; }
        b->cap = b->cap * 2 + (size_t)k + 4096;
        b->s = realloc(b->s, b->cap);
        if (!b->s) nwc_fail("out of memory");
    }
}
static int64_t rup(int64_t a, int64_t m) { return (a + m - 1) / m * m; }
static int64_t cdiv(int64_t a, int64_t m) { return (a + m - 1) / m; }
/* sizes lifted (nwc_emit_cu_conv): the text emitted with markers where a size divides (nwc_udiv's magic, a 'D' marker) */
static _Thread_local int clift;
static const char *cq(const char *x, int64_t d, int mod)   /* x / d (mod: x % d), x unsigned below 2^31 */
{
    static _Thread_local char r[16][128];
    static _Thread_local unsigned n;
    char *s = r[n++ & 15];
    if (mod) snprintf(s, 128, "nwc_umod(%s, \001D%llx\002, \001u%llx\002)", x, (unsigned long long)d, (unsigned long long)d);
    else snprintf(s, 128, "nwc_udiv(%s, \001D%llx\002)", x, (unsigned long long)d);
    return s;
}

static int sms(void)
{
    static int n;
    if (!n) {
        struct cudaDeviceProp dp;
        n = cudaGetDeviceProperties(&dp, 0) || dp.multiProcessorCount < 1 ? 32 : dp.multiProcessorCount;
    }
    return n;
}
int nwc_sms(void) { return sms(); }

/* ---- the plan of a kernel: tiles, warps, shared memory ----
   The variant (kern dv, the tuner's pick in jit.c among nwc_conv_variants; zeros the default) changes the kernel's schedule,
   never the packed weights' layout (Cip, Cop: the default's). Forward bf16 / mx: dv[0] TZ, [1] warps along m, [2] CK,
   [3] stages, [4] blocks an SM (launch bounds), [5] warps, [6] BM. Forward f32: [2] CK, [3] stages, [4] blocks an SM.
   Weight gradient: [0] TZ, [1] bf16 m tiles, [2] bf16 n tiles, [3] stages, [4] blocks an SM, [7] blocks an SM the voxel
   chunks aim for, [6] bf16 warp sets along n. */
typedef struct {
    int wg, bf, mx, sp;          /* mx: block-scaled mma (kern dmx): 1 e4m3 x e4m3 (32 channels a chunk), 2 e2m1 x e2m1 (64); else as bf;
                                    sp: 2:4 weights on the sparse mma (kern dsp): bf16 m16n8k32; mx 1 e4m3 m16n8k64 (64 channels a
                                    chunk, one scale for them: emit_mxsp_fix); mx 2 pair-wise 4:8 e2m1 m16n8k128 on tap pairs */
    int qo;                      /* the output a stored format the epilogue writes (kern qo) */
    int vs;                      /* per-voxel channel sums in the epilogue (kern nxo, fwd_vstats): every channel in one warp */
    int msk, mblk;               /* block sparsity with blocks of whole tiles (lower.c mask_exact): the blocks' z extent */
    int sq;                      /* the input an expression the staging rounds to e4m3 (3) / e2m1 (4) blocks (kern dmx 3, 4): mx only */
    int w4;                      /* an e2m1 input (dmx 2, 4) widened to e4m3 in staging onto the e4m3 mma (mx 1; NWC_MXF4=0) */
    int64_t N, Ci, Co, X[3], O[3], K[3], P[3];
    int T, TZ, TY, TX, R;        /* taps; the voxel tile; its rows of TX voxels */
    int BM, BN, CK, CPT, NG;     /* channels a block (out, in), the input chunk, f32: out channels a thread, groups of them */
    int64_t Cip, Cop;            /* channels padded: in to CK (forward) , out to BM */
    int MT, NT, WM, WN;          /* bf16: m tiles, n tiles a warp; warps along m, n */
    int WS;                      /* bf16 weight gradient: warp sets along n (each its NT n tiles of the block's BN) */
    int bal;                     /* ... a warp owns one (m, n) tile pair, a tap plane and its rows: MT NT KD warps (12 at 3^3, 3 to each of an SM's
                                    4 tensor cores), not a tap row with every tile (9 warps: 3, 2, 2, 2): emit_wg_bal */
    int nthr, ST, MB, U;         /* threads; stages of the shared ring; blocks an SM (launch bounds); staging batch */
    int PZ, PY, PX, PXs;         /* the halo tile (PXs: rows padded) */
    int S[3], str, PXE;          /* natively strided (kern cs; the bf16 forward form): the stride along z, y, x, any > 1; along a
                                    strided x the halo row's even positions first (PXE of them), then the odd: the mma's 8 rows of
                                    a tap 2 positions apart are 8 consecutive ones, conflict free */
    int SW, PS, CS, GS, XS;      /* shared strides in words */
    size_t smem, sbuf;           /* shared bytes in all, a stage's */
    int f8;                      /* mx on a GPU without block-scaled mma (Ada): plain e4m3 mma, the scales applied to its sums */
    int64_t nt[3], ntile;        /* tiles along z, y, x; in all */
    int64_t tpc, chunks;         /* weight gradient: tiles a block, blocks along the voxels */
    int64_t cbm;                 /* blocks along the output channels */
    int wino, TT, VW;            /* Winograd: columns a block (an output z, a 2x2 tile), V's words a point */
    int hf;                      /* Winograd: its products in f16 (kern whf) */
    int64_t Cipw, Copw;          /* Winograd: the packed U's channels (in to 32, out to 64: any BM, CK fit) */
    size_t hbytes;               /* Winograd: the halo's bytes (V after it) */
    int wgq;                     /* the weight gradient on kind::mxf4 (kern dmx 2 on a weight gradient: emit_wgq_*) */
    int64_t za, zb, zx0, zxn, zxm;   /* wgq z-chunk: output planes za..zb, the workspace's planes zx0.. (zxn of them; zxm the most of any chunk) */
    int wo;                      /* wgq at z pad 0: 1 (its planes w = output z + 1, x's input plane w: below), else 0 */
    int64_t NP, nu, nys, nzs, ys;   /* ... K-units (64 voxels e2m1, 32 e4m3) a row; the conv's units, along y, z; rows a unit */
    int t5;                      /* bf16 on tcgen05 (sm_100a / sm_103a; emit_fwd_t5, emit_pack_t5) */
    int tk;                      /* bf16 forward, 1 input channel (a stem; a 1-channel head's data gradient): the taps are the mma's K
                                    (2 steps of 16 for up to 32 taps, the weights in registers) and not 16 padded channels a tap;
                                    bf16 weight gradient, 1 input channel: a warp's x taps are its n tile's columns (wg_grp_bf16) */
    int kq, NS;                  /* bf16 forward, chunks of CK = 8 (mod 16) channels (24, 40; 72 as three 24s): the mma's K steps of 16 run
                                    across the taps, 8 channels each half (the halves' ldmatrix rows a lane apart), not CK padded to 16
                                    a tap: n2i's 24 x 24 convs ran 27 x 2 steps a chunk, a quarter zeros; NS the K steps a chunk */
    int sw;                      /* bf16 forward, 8 output channels or fewer: the mma's 16 rows are 16 voxels (two rows of x, as ldmatrix
                                    brings them) and its 8 columns the output channels, not 16 rows for 8 channels: half as many mma */
    int tp, TU;                  /* mx 2, input channels an odd number of 32-blocks: K 64 = a pair of taps x 32 channels (ultra's conv.cu),
                                    chunks of 32 channels, 16 bytes a position; TU the K units a chunk (tap pairs; else the taps) */
} dplan;
static size_t stats_smem(const kern *k, const dplan *c);
static int qx_pad(const kern *k, const dplan *c);
static size_t qx_et(const dplan *c) { return ((size_t)c->R * c->TX * 33 + 1) / 2 * 2; }   /* fwd_store_qx's staged floats (8-byte aligned after) */

/* the block-scaled weight gradient's rounding kernel (emit_wgq_prep): its zero slot of 32 floats in shared memory */
enum { WQ_ZS = 130 * 33 };
/* wgq_xraw: x's stored rows in the CONV (kern wxd), 2 slots x 6 planes x 34 positions of 32 e4m3 codes, then their scale bytes */
enum { WXD_POS = 34, WXD_CODES = 2 * 6 * WXD_POS * 32, WXD_RAW = (WXD_CODES + 2 * 6 * WXD_POS + 127) / 128 * 128 };
static int plan_ok(const dplan *c)
{
    if (c->vs && (c->wg || !c->bf || c->wino || c->t5 || c->WM != 1 || c->Cop != c->BM || c->BM != 16 * c->MT)) return 0;
    if (c->wgq) return !c->str;
    if (c->str && (!c->bf || c->mx > 1 || c->sp || c->wino || c->t5 || c->tp || c->sq || c->S[0] > 2 || c->S[1] > 2 || c->S[2] > 2)) return 0;
    if (c->t5)
        return c->smem <= 227 * 1024 && c->ST >= 2 && c->ST <= 6 && (c->TZ == 1 || c->TZ == 2 || c->TZ == 4) && (!c->qo || c->qo == ST_BF16 || c->Co > 32);
    if ((c->sq && !c->mx) || (c->tp && (c->mx != 2 || c->CK != 32)) || (c->sp && (c->CK % 32 || c->wg || !c->bf || (c->mx && (c->CK != 64 || c->tp || c->f8 || c->w4))))) return 0;
    if (c->msk && !c->wg && (c->mblk % c->TZ || c->TY != 8 || c->TX != 8)) return 0;   /* (block sparsity: a tile within a block) */
    if (c->smem > (size_t)nwc_gpu_smem() || c->nthr > 1024 || c->nthr < 32 || c->ST < 1 || c->ST > 2 || c->MB < 1 || c->MB > 4) return 0;
    /* a stored output: each block of channels (32, or all of them up to 32) within one warp's tiles */
    if (c->qo && c->qo != ST_BF16 && !c->wg && !((c->Co > 32 && c->BM % 32 == 0 && c->MT % 2 == 0) || (c->WM == 1 && c->cbm == 1))) return 0;
    if (c->wino)
        return c->MT >= 1 && c->NT >= 1 && c->WM * c->WN * 32 == c->nthr && c->TT % (8 * c->WN) == 0 && c->TT / 8 / c->WN == c->NT &&
               (c->CK == 16 || c->CK == 32) && c->Cip % c->CK == 0 && c->Cop % c->BM == 0 && c->BM == 16 * c->MT * c->WM &&
               (c->TZ == 1 || c->TZ == 2 || c->TZ == 4);
    if (!c->wg && c->bf)
        return c->MT >= 1 && c->NT >= 2 && c->NT % 2 == 0 && c->WM * c->WN * 32 == c->nthr && c->R % c->WN == 0 && c->CK % 16 == 0 &&
               c->NT <= c->TY && c->TY % c->NT == 0 && c->Cip % c->CK == 0 && c->cbm * c->BM <= c->Cop && c->BM % (16 * c->WM) == 0 && (!c->mx || c->CK == (c->tp ? 32 : c->sp ? 64 : 32 * c->mx));
    if (c->wg && c->bf) return c->MT >= 1 && c->MT <= 4 && c->NT >= 1 && c->NT <= 4 && c->TZ >= 1 && c->WS >= 1 && c->nthr <= 1024;
    if (c->wg && (c->BM % 16 || c->BM > 32 || c->BN % 16 || c->BN > 32)) return 0;
    return c->TZ >= 1 && (c->wg || (c->Cip % c->CK == 0 && c->ST == 1));
}

static int any_dv(const int *dv)
{
    int a = 0;
    for (int i = 0; i < NWC_DV; i++) a |= dv[i];
    return a;
}

/* Winograd's products in f16 with f16 sums within a chunk of input channels (kern whf: NWC_WINO_F16=1, nt_store16), f32 across the chunks: a GeForce runs
   mma with f16 sums at 434 MACs a clock an SM, with f32 sums (bf16 or f16 operands) at 231 (RTX 5060 Ti, every SM busy, own SASS:
   36.8 against 19.6 TMAC/s at 2355 MHz). RMS error 1.6e-3 on random data against bf16's 4.4e-3 (test wino_accuracy); reader5 64.4 ->
   63.1 ms a tile. Not the default: past f16's range (|V| = 4 |x| or a chunk's sum over 65504) it overflows where bf16 does not */
/* Winograd by default (no variant chosen, the tuner's starting point): where it measured faster, 48 or more channels in and
   out (RTX 5060 Ti, tuned, 3^3 x 64 at 128^3: 9.75 -> 8.06 ms, x 128 at 64^3: 4.87 -> 3.74; x 48 at 64^3, untuned: 1.13 -> 1.01,
   at 128^3 8.80 -> 8.11; at 16 and 32 the direct conv wins). NWC_WINO=1: every eligible conv, 0: none (nor in the tuner) */
int nwc_wino_default(int64_t ci, int64_t co)
{
    const char *e = getenv("NWC_WINO");
    if (e) return strcmp(e, "0") != 0;
    return ci >= 48 && co >= 48;
}

/* Ada's own shapes for the bf16 weight gradient (one n tile a warp at 32 input channels and fewer, half the voxel chunks: 35 -> 28 ms
   of a cube net's 132 ms step on an RTX 4070 Ti Super). Every other default is sm_120's: the ones the tuner picked on an RTX 4090
   under earlier code (Winograd 4 planes a block, 16-channel convs 2, GEMM tiles of at most 64 x 128) cost reader5@v5 a fifth of
   its time (docs/internals.md, "Tuning on Ada and Ampere"). Ampere takes none: the same step on an RTX
   3090 went 135.8 -> 139.2 ms with these. NWC_ARCH_TILES=0: sm_120's on Ada too */
static int sm8x_wg(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("NWC_ARCH_TILES");
        const int a = nwc_gpu_arch();
        v = a >= 890 && a < 1000 && !(e && !strcmp(e, "0"));
    }
    return v;
}

/* the tcgen05 forward form (sm_100a / sm_103a; plan t5) for a conv of mx (0 bf16, 1 e4m3, 2 e2m1 x e2m1): dv[8] 3, the default
   where 64 or more channels in and out; NWC_TC5=0 never, =1 always where eligible. A stored input (mx) read whole from a slot of
   32-channel blocks, a 3D conv (N 128 voxels at least). The packing kernel follows its conv's choice (kern wino 3) */
static int t5_elig(const kern *k, const int *dv, int mx)
{
    const int64_t *d = k->dc;
    const char *t5e = getenv("NWC_TC5"), *gm = getenv("NWC_GEMM");
    const int wd = k->kind == K_CONVW || k->wino == 1 ? k->wino : dv[8];
    if (d[0] || !gm || strcmp(gm, "bf16") || k->dfma || k->dsp || k->msk || k->dmx >= 3 || !nwc_gpu_has(GPU_TC5) || (t5e && !strcmp(t5e, "0"))) return 0;
    if (mx) {
        if (d[2] % 32 || d[7] <= 1) return 0;
        if (k->kind == K_CONV) {
            const xn *x = &k->p.x[k->ga];
            const jslot *q = x->k == X_LOAD ? &k->p.prog->slot[x->a] : nullptr;
            if (!q || (int)q->dt != (mx == 2 ? ST_MX4 : ST_MX8) || q->cl != d[2] || k->s2d) return 0;
        }
    }
    return wd ? wd == 3 : (t5e && !strcmp(t5e, "1")) || (d[2] >= 64 && d[3] >= 64);
}
/* the outputs the Winograd epilogue writes: f32 or bf16 (kern qo), the sums or a map of them (find_epis: kern oex, qx); not an
   MX format's blocks, a second stored format (q2) or a channel norm (vn). NWC_WINO_OUT=0: f32 sums only */
static int wino_out(const kern *k, int qo)
{
    const char *e = getenv("NWC_WINO_OUT");
    if (e && !strcmp(e, "0")) return !qo && !k->oex;
    return (!qo || qo == ST_BF16) && !k->q2 && !k->vn;
}
int nwc_conv_flat_n;   /* (plans made for flat convs on small maps: tests) */
static void plan(const kern *k, dplan *c)
{
    memset(c, 0, sizeof *c);
    const int64_t *d = k->dc;
    static const int dv0[NWC_DV];
    const int *dv = k->kind == K_CONV ? k->dv : dv0;
    const char *e = getenv("NWC_GEMM");
    c->hf = k->whf;
    c->wg = (int)d[0], c->bf = e && !strcmp(e, "bf16") && !k->dfma, c->sq = k->dmx >= 3 ? k->dmx : 0;
    /* kern dmx: 1 stored e4m3, 2 stored e2m1, 3 / 4 the same rounded in staging; e2m1 meets e2m1 weights on the kind::mxf4 mma
       (mx 2) unless NWC_MXF4=0 (or the weights e4m3, kern w8: NWC_PREC; or a GPU without block-scaled mma, Ada: the plain e4m3
       mma, f8) widens it to e4m3 (mx 1, w4) */
    const char *f4e = getenv("NWC_MXF4");
    c->w4 = (k->dmx == 2 || k->dmx == 4) && ((f4e && !strcmp(f4e, "0")) || k->w8 || (!nwc_gpu_has(GPU_MXMMA) && !t5_elig(k, dv, 2)));
    c->mx = !k->dmx ? 0 : (k->dmx == 2 || k->dmx == 4) && !c->w4 ? 2 : 1;
    c->qo = k->kind == K_CONV ? (k->qo ? k->qo : k->q2 ? (int)k->p.prog->slot[k->q2 - 1].dt : 0) : 0;
    c->vs = k->kind == K_CONV && !d[0] && k->nxo > 0;
    c->msk = k->kind == K_CONV && k->msk && k->mblk[0] % 8 == 0 && k->mblk[1] % 8 == 0 && k->mblk[2] % 8 == 0, c->mblk = (int)k->mblk[0];
    if (c->qo && (!c->bf || c->wg)) nwc_fail("conv: a stored output needs the bf16 forward form");
    c->N = d[1], c->Ci = d[2], c->Co = d[3];
    for (int i = 0; i < 3; i++) c->X[i] = d[4 + i], c->O[i] = d[7 + i], c->K[i] = d[10 + i], c->P[i] = d[13 + i];
    for (int i = 0; i < 3; i++) c->S[i] = k->kind == K_CONV && k->cs[i] > 1 ? k->cs[i] : 1, c->str |= c->S[i] > 1;
    c->T = (int)(c->K[0] * c->K[1] * c->K[2]);
    c->TY = 8, c->TX = 8;
    c->ST = dv[3] ? dv[3] : 1, c->MB = dv[4] ? dv[4] : 2;
    c->U = c->wg ? (dv[5] ? dv[5] : 2) : dv[7] ? dv[7] : 4;
    const int KD = (int)c->K[0], KH = (int)c->K[1], KW = (int)c->K[2];
    if (c->wg && (k->dmx == 1 || k->dmx == 2)) {   /* the weight gradient on the block-scaled mma (emit_wgq_*): its own plan */
        c->mx = k->dmx, c->wgq = 1, c->bf = 1;
        c->NP = cdiv(c->O[2], 32 * c->mx);
        c->Cip = rup(c->Ci, 32), c->Cop = rup(c->Co, 32);   /* (graph.c wg_mx: padded to 32 with zero channels) */
        /* a z-chunk (kern wzn > 1): output planes za..zb (4-plane units), g and x's views stored for planes zx0.. (the chunk and a
           plane either side, the volume's planes only). At z pad 0 (wo: x has D + 2 planes) the planes counted w = z + 1 over
           the D + 2 of x, as a pad-1 conv of D + 2 planes whose g is zero in its first and last: x's view of plane w, g's of
           output plane w - 1 (emit_wgq_prep), the same kernels otherwise */
        c->wo = c->P[0] == 0;
        {
            const int64_t D = c->O[0] + 2 * c->wo, zn = k->wzn > 1 ? k->wzn : 1, dc = rup(cdiv(D, zn), 4);
            c->za = k->wzn > 1 ? k->wzs * dc : 0, c->zb = k->wzn > 1 && c->za + dc < D ? c->za + dc : D;
            c->zx0 = k->wzn > 1 && c->za > 0 ? c->za - 1 : 0, c->zxn = (k->wzn > 1 && c->zb < D ? c->zb + 1 : D) - c->zx0;
            c->zxm = k->wzn > 1 ? (dc + 2 < D ? dc + 2 : D) : D;
        }
        if (k->kind == K_CONVW) {
            c->nthr = 128, c->smem = (size_t)(WQ_ZS + 32) * 4;
            return;
        }
        c->nthr = 576, c->MB = 1, c->smem = (size_t)(4 * 18 + 2 * 4) * (1024 + 32 * c->mx);   /* (rings of x and g rows) */
        if (k->wxd) c->smem += WXD_RAW;   /* (and x's stored rows: wgq_xraw) */
        /* chunks: the count whose blocks (pairs of 32-channel blocks each) fill their waves best within three waves (ultra
           nchunk: one block an SM); a unit is 4 planes x a pair x ys rows, ys halved while a chunk has fewer than 4 units */
        const int64_t pr = c->Cip / 32 * (c->Cop / 32), n = sms(), km = 512 / pr < 1 ? 1 : 512 / pr;
        int64_t best = 1;
        double be = 0;
        for (int64_t q = 1; q <= km && (q == 1 || pr * q <= 3 * n); q++) {
            const double e = (double)pr * q / ((double)cdiv(pr * q, n) * n);
            if (e > be + 1e-9) be = e, best = q;
        }
        c->nzs = cdiv(c->zb - c->za, 4), c->ys = c->O[1];
        while (c->ys > 8 && c->N * c->nzs * c->NP * cdiv(c->O[1], c->ys) < 4 * best) c->ys = (c->ys + 1) / 2;
        c->nys = cdiv(c->O[1], c->ys), c->nu = c->N * c->nzs * c->nys * c->NP;
        c->chunks = best < c->nu ? best : c->nu;
        if (k->wpart && c->chunks > k->wpartn) c->chunks = k->wpartn;   /* (its partials' rows) */
        return;
    }
    /* Winograd F(2x2, 3x3) (forward form, bf16, 3^3, not the block-scaled mma): dv[8] 1 direct, 2 Winograd, 0 the default
       (nwc_wino_default); SC_DIRECT (kern wino 1) direct; the packing kernel follows its conv's choice (kern wino, set by jit.c).
       Not with what only the direct kernels do: 2:4 weights (dsp), an MX stored output (wino_out), a block mask, a phase, a
       space-to-depth */
    const int wd = k->kind == K_CONVW || k->wino == 1 ? k->wino : dv[8];
    const char *we = getenv("NWC_WINO");
    c->t5 = t5_elig(k, dv, c->mx) && !c->w4 && !c->vs && !c->str;
    c->wino = !c->t5 && !c->vs && !c->wg && c->bf && !c->mx && !k->dsp && !(k->kind == K_CONV && !wino_out(k, c->qo)) && !k->msk && !k->dph[0] && !k->s2d && !c->str && KD == 3 && KH == 3 && KW == 3 && !(we && !strcmp(we, "0")) && (wd ? wd == 2 : nwc_wino_default(c->Ci, c->Co));
    if (c->t5) {   /* 128 output channels x TZ 8 8 voxels a block; 8 warps as the bf16 form's 2 x 4 for its epilogue */
        c->BM = 128, c->CK = c->mx == 2 ? 256 : c->mx ? 128 : 64, c->WM = 2, c->WN = 4, c->MT = 4, c->nthr = 256, c->MB = 1;
        c->TZ = c->O[0] == 1 ? 1 : 2;
        if (dv[0]) c->TZ = dv[0];
        if (c->mx && c->TZ < 2) c->TZ = 2;
        c->ST = dv[3] ? dv[3] : 3;
        c->R = c->TZ * c->TY, c->NT = c->R / c->WN;
        c->Cip = rup(c->Ci, c->CK), c->Cop = rup(c->Co, 128);
    } else if (c->wino) {
        c->BM = c->Co <= 16 ? 16 : c->Co <= 32 ? 32 : 64;
        c->TZ = 2, c->CK = 16;
        int nw = 8;
        /* (48 output channels a block where 64 would pad more, 4 planes, 12 warps: x 96 at 128^3 on the RTX 5060 Ti 28.7 -> 26.8 ms,
           x 48 at 64^3 1.04 -> 1.01, reader5's 96 at 4x96x96 n2 .77 -> .71. NWC_WINO48=0: not) */
        if (!any_dv(dv) && rup(c->Co, 48) < rup(c->Co, 64) && c->Co > 32 && c->O[0] % 4 == 0 && !(getenv("NWC_WINO48") && !strcmp(getenv("NWC_WINO48"), "0"))) c->BM = 48, c->TZ = 4, nw = 12;
        if (dv[6]) c->BM = dv[6];
        if (dv[0]) c->TZ = dv[0];
        if (dv[2]) c->CK = dv[2];
        /* (96 and 192 channels in blocks of 96, two channel tiles a warp: the input is transformed once for 96, not for two blocks of
           48. Studio in 16 bits on an RTX 5080 Laptop, batch 4: 96 x 96 to 16 x 128 x 128, ten of them, 95 -> 80 ms, 192 x 192 56 -> 53;
           384 loses 2 %, blocks of 128 lose half and more. An RTX 4070 Ti Super loses 1 % of Studio: not there. NWC_WINO96=0, 1) */
        const char *w96 = getenv("NWC_WINO96");
        const int b96 = !any_dv(dv) && (c->Co == 96 || c->Co == 192) && c->O[0] % 4 == 0 && (w96 ? strcmp(w96, "0") != 0 : nwc_gpu_arch() >= 1000);
        if (b96) c->BM = 96, c->TZ = 4, nw = 12;
        c->TT = c->TZ * 16;
        c->WM = b96 ? 3 : c->BM / 16;
        if (c->WM * c->TT / 8 < nw) nw = c->WM * c->TT / 8;
        if (dv[5]) nw = dv[5];
        if (dv[1]) c->WM = dv[1];
        c->MT = c->BM / 16 / (c->WM ? c->WM : 1);
        c->WN = c->WM ? nw / c->WM : 0;
        c->NT = c->WN ? c->TT / 8 / c->WN : 0;
        c->nthr = 32 * nw;
        c->Cip = rup(c->Ci, c->CK), c->Cop = rup(c->Co, c->BM);
        c->Cipw = rup(c->Ci, 32), c->Copw = rup(c->Co, 64);
        c->T = 48;   /* 3 z taps x 16 points */
        c->R = c->TZ * c->TY;
        c->SW = c->CK / 2 + 2;   /* (read a word at a time: no ldmatrix alignment) */
        c->VW = (c->TZ + 2) * 16 * c->CK / 2;
        if (!dv[4]) c->MB = c->TZ == 2 && c->CK == 16 && c->ST == 1 ? 2 : 1;
    } else if (!c->wg && c->bf) {
        c->BM = c->Co <= 16 ? 16 : c->Co <= 32 ? 32 : c->Co <= 48 ? 48 : 64;
        /* tap pairs (mx 2): where 64-channel chunks would pad a 32-channel block (32 x 32: half the mma's K zeros). NWC_MXTP=0 off */
        const char *tpe = getenv("NWC_MXTP");
        c->tp = c->mx == 2 && rup(c->Ci, 32) % 64 == 32 && !(tpe && !strcmp(tpe, "0"));
        /* the sparse kinds: bf16 and e4m3 on 2:4 weights, e2m1 (kind::mxf4nvf4) on pair-wise 4:8 ones; e4m3 and e2m1 in
           64-channel chunks (not with an e2m1 input widened, tap pairs of 32 channels, Ada's unscaled mma) */
        const int f8 = c->mx && !nwc_gpu_has(GPU_MXMMA), cpi = !c->w4 && !c->tp && !f8 && rup(c->Ci, 32) % 64 == 0;
        c->sp = !c->mx ? !!(k->dsp & NWC_CSP_CI) : c->mx == 1 ? cpi && (k->dsp & NWC_CSP_CI) : cpi && (k->dsp & NWC_CSP_PAIR);
        /* (bf16: 16-channel chunks where 32-channel ones would pad the last with 16 zeros - n2i's 48 -> 16 full-resolution conv
           ran as 64 -> 16, a quarter of its mma on zeros. NWC_CK16=0: 32) */
        const char *k16 = getenv("NWC_CK16");
        const int ck16 = !c->mx && !c->sp && c->Ci > 16 && rup(c->Ci, 16) % 32 == 16 && !(k16 && !strcmp(k16, "0"));
        c->CK = c->mx ? (c->tp ? 32 : c->sp ? 64 : 32 * c->mx) : (c->Ci <= 16 || ck16) && !c->sp ? 16 : 32;
        c->Cip = c->mx ? rup(c->Ci, c->CK) : c->sp ? rup(c->Ci, 32) : rup(c->Ci, c->CK), c->Cop = rup(c->Co, c->BM);
        c->TZ = c->BM == 16 && c->CK == 16 ? 8 : 4;
        c->WM = c->BM == 64 ? 2 : 1;
        int nw = 8;
        /* (e4m3 block-scaled 3^3 on sm_120: an mma a quarter of bf16's time left 8 warps of 4 x 8 x 8 voxels at x2.7-3.9 their
           floor on winding infer 192^3 (RTX 5060 Ti, own SASS). Four warps where the weights are many (Ci > 48 or BM >= 48:
           64 x 48 15.1 -> 10.1 ms, 65 x 32 14.4 -> 10.2), else 8 z planes (32 x 32 5.8 -> 4.0, 48 x 32 9.7 -> 6.1, staged
           32 x 32 8.5 -> 7.3); a staged 48 x 48 stays (20.0; 21.8 and 22.2 so). NWC_MX_SHAPE=0: not) */
        const char *mse = getenv("NWC_MX_SHAPE");
        if (c->mx == 1 && !c->tp && !c->sp && !c->w4 && KD * KH * KW == 27 && !k->bd && !k->dph[0] && !any_dv(dv) && c->O[0] % 8 == 0 && c->O[1] % 8 == 0 && c->O[2] % 8 == 0 &&
            nwc_gpu_has(GPU_MXMMA) && !(mse && !strcmp(mse, "0"))) {   /* (whole tiles: 4 warps on a partial one went wrong, act_quant_tp) */
            /* (4 warps only where a warp's n tiles stay in one z plane, NT <= TY: the epilogues and ldmatrix rows take row j at
               (rz, ry + j); at BM 64 (2 warps along m) a warp had 16 rows, two planes - the GN statistics read the shift's operand
               outside the tile: norm_repeat's runs differed under fp8) */
            /* (not at 32 output channels from more than 48: the ink net's 64 x 32 at 256^3 26.8 -> 18.8 ms on 8 warps of 4 planes,
               winding's 65 x 32 9.5 -> 9.8) */
            if (!c->sq && c->BM >= 48) { if (c->TZ * c->WM <= 4) nw = 4; }
            else if (c->BM <= 32 && (c->sq || c->Ci <= 48)) c->TZ = 8;
        }
        if (c->O[0] == 1) c->TZ = 1, nw = 4 * c->WM;   /* depth 1 (a 2D conv, graph.c nt_conv): no z rows to waste */
        /* natively strided: a halo (S (T - 1) + K)^2 a plane, about 3x a stride-1 one's: 1 plane, 16 channels a chunk (megadv's
           stride-2 32 -> 64 at 192^3 n2 8.76 -> 6.46 ms, n1 4.28 -> 3.15; 64 -> 128 at 96^3 n2 4.03 -> 3.08, n1 2.00 -> 1.72 against
           2 planes; the tuner's picks were 8.40 / 4.09 / 4.03 / 1.98; NWC_STR_TZ=n: n planes) */
        if (c->str && c->O[0] > 1) {
            const char *stz = getenv("NWC_STR_TZ");
            /* (e4m3, lower.c str_mx: 32-channel chunks; 2 planes from 64 input channels, the tuner's pick - convbench -e fwd fp8,
               RTX 5060 Ti: 64 -> 128 from 96^3 0.858 -> 0.659 ms, 128 -> 256 from 48^3 0.371 -> 0.279; 32 -> 64 from 192^3 stays at 1
               plane: 1.49 against 1.68. Strides (1, 2, 2), whose planes share their halo: 4 - Studio's 48 -> 96 to 16 x 128 x 128,
               batch 4, RTX 5080 Laptop: 10.7 -> 5.6 ms) */
            c->TZ = stz && atoi(stz) > 0 ? atoi(stz) : c->mx && c->S[0] == 1 && c->O[0] >= 4 ? 4 : c->mx && c->Ci >= 64 ? 2 : 1, c->CK = c->mx ? 32 : 16;
            if (c->TZ * c->TY % (2 * (nw / c->WM))) c->TZ = 2;   /* (whole n tile pairs a warp: a small output's few rows) */
        }
        /* flat convs of many channels (a U-Net's lower levels): a few blocks an SM, whose time is the wait for the weights, 10 us a
           32-channel chunk whatever the card. So the next chunk is staged while one is multiplied, one block an SM; at 3^2 half the output
           channels a block (twice the blocks), at 1^2 chunks of 64. RTX 5080 Laptop: 3^2 640 x 320 at 24^2 .225 -> .074 ms, 512 x 256 at 48^2
           .196 -> .132, 256 x 256 .101 -> .078 (at batch 4 .32 -> .26), 256 x 128 at 96^2 .161 -> .125, but no gain at batch 4 nor at 128 x 64; 1^2
           1152 x 384 at 24^2 .104 -> .055, 640 x 256 at 48^2 .111 -> .078. NWC_CONV_FLAT=0: not */
        const char *fle = getenv("NWC_CONV_FLAT");
        if (k->kind == K_CONV && c->O[0] == 1 && KD == 1 && KH == KW && (KH == 1 || KH == 3) && !c->str && !c->mx && !c->sp && !c->vs && !k->s2d && !k->dph[0] && !any_dv(dv) && c->BM == 64 && c->CK == 32 &&
            !(fle && !strcmp(fle, "0"))) {
            const int few = c->N * cdiv(c->O[1], 8) * cdiv(c->O[2], 8) * cdiv(c->Co, 64) <= 5 * (int64_t)sms();
            if (KH == 1 ? few && c->Ci >= 384 && c->Cip % 64 == 0 : c->Ci >= (few ? 128 : 256)) {
                if (KH == 1) c->CK = 64;
                else c->BM = 32;
                c->ST = 2, c->MB = 1, nwc_conv_flat_n++;   /* (Cip, Cop stay the packed weights') */
            }
        }
        /* blocks of 96 output channels, three warps of 32, where blocks of 64 would pad: 96 channels ran as 128, a quarter of the mma
           on zeros. Studio, batch 4, RTX 5080 Laptop, e4m3: 96 x 96 to 16 x 128 x 128, ten of them, 66.9 -> 44.4 ms, 48 x 96 at strides
           (1, 2, 2) 6.4 -> 3.3; in bf16 that one 11.7 -> 6.5 on an RTX 4070 Ti Super. At 1^3 in bf16 the mma is short and each block
           reads its input again: blocks of 128 or 96 of one plane, a warp for 32 channels. RTX 4070 Ti Super: 192 x 96 at 16 x 128 x 128
           batch 4 4.4 -> 2.0 and 2.5 ms, 384 x 192 1.9 -> 1.1; the ink net's training step on the laptop: 256 x 1024 at 32^3 1.27 -> .74 ms at
           the same clock, all its 1^3 convs a third less, WSM's a quarter. The same bits in
           a conv's sums; a norm's statistics are added up in another order. NWC_BM96=0: not */
        const char *b96 = getenv("NWC_BM96");
        if (k->kind == K_CONV && c->BM == 64 && !any_dv(dv) && !c->sp && !c->w4 && !c->tp && !c->vs && !c->msk && !k->msk && !k->s2d && !k->dph[0] && !(b96 && !strcmp(b96, "0"))) {
            if (c->T == 1 && !c->mx && !c->str && c->ST == 1 && (c->Co % 128 == 0 || c->Co % 96 == 0)) c->BM = c->Co % 128 ? 96 : 128, c->WM = c->BM / 32, c->TZ = 1, nw = c->WM;
            else if (c->Co % 96 == 0 && c->Co % 64 && c->O[0] % 4 == 0 && (!c->str || c->S[0] == 1)) c->BM = 96, c->WM = 3, c->TZ = 4, nw = 12;
        }
        if (dv[6]) c->BM = dv[6];
        if (dv[0]) c->TZ = dv[0];
        if (dv[1]) c->WM = dv[1];
        if (dv[2]) c->CK = dv[2];
        if (dv[5]) nw = dv[5];
        if (c->vs) c->WM = 1;   /* (fwd_vstats: a voxel's channels in one warp) */
        /* taps in K: one input channel ran 16 padded channels a tap, 27 mma steps of 1/16 use (1 x 32 at 192^3 x4.2 its memory
           floor). The packing kernel follows its conv's choice (kern wino 4, nwc_conv_pack). NWC_CONV_TK=0: not */
        const char *tke = getenv("NWC_CONV_TK");
        c->tk = k->kind == K_CONVW ? k->wino == 4
                                   : !c->mx && !c->sp && !c->str && c->Ci == 1 && c->T > 1 && c->T <= 32 && !k->s2d && !k->dph[0] && !c->msk &&
                                         !(tke && !strcmp(tke, "0"));
        if (c->tk) c->ST = 1, c->CK = 16;   /* (its one chunk) */
        c->MT = c->BM / 16 / c->WM;
        c->WN = nw / c->WM;
        c->R = c->TZ * c->TY;
        c->NT = c->R / c->WN;
        c->nthr = 32 * nw;
        c->SW = c->CK / 2 + 4;
        if (c->mx && c->NT % 2) c->mx = c->tp = c->sp = 0;
        /* K quilting (kq): input channels 8 more than a multiple of 16. The packing kernel follows its conv's choice (kern wino 5).
           A chunk of CK channels: CK / 2 words a position (8 rows CK / 2 = 4 mod 8 words apart: conflict-free ldmatrix). NWC_CONV_KQ=0:
           not */
        {
            const char *kqe = getenv("NWC_CONV_KQ"), *kqs = getenv("NWC_CONV_KQ_STR");
            c->kq = k->kind == K_CONVW ? k->wino == 5
                                       : !c->mx && !c->sp && !(c->str && kqs && !strcmp(kqs, "0")) && !c->tk && !k->s2d && !k->dph[0] && !c->msk && !dv[2] && c->Ci % 16 == 8 &&
                                             (c->Ci <= 40 || c->Ci % 24 == 0) && !(kqe && !strcmp(kqe, "0"));
            if (c->kq) {
                c->CK = c->Ci <= 40 ? (int)c->Ci : 24, c->Cip = c->Ci, c->SW = c->CK / 2;
                c->NS = (c->T * (c->CK / 8) + 1) / 2;
            }
        }
        /* (a plain epilogue: fwd_epilogue_sw. NWC_CONV_SW=0: not) */
        const char *swe = getenv("NWC_CONV_SW");
        c->sw = k->kind == K_CONV && c->Co <= 8 && c->BM == 16 && c->WM == 1 && c->NT % 2 == 0 && !c->mx && !c->sp && !c->tk && !c->vs && !c->msk && !k->msk && !k->dph[0] && !k->vn && !k->nos &&
                !(swe && !strcmp(swe, "0"));
        /* (any other epilogue - a stored format, group statistics - takes the sums in the plain form's layout: fwd_sw_turn. NWC_CONV_SW=1: not) */
        if (c->sw && (c->kq || c->qo || k->nst || k->q2)) c->sw = swe && !strcmp(swe, "1") ? 0 : c->qo || k->nst || k->q2 ? 2 : 1;
        /* (17 to 24 output channels: a pair of n tiles as the 16 rows, three products of 8 columns instead of four of 8 - the two m tiles hold
           8 channels of zeros -, the sums turned as above, whatever the epilogue. NWC_CONV_SW24=0: not) */
        const char *s24 = getenv("NWC_CONV_SW24");
        if (k->kind == K_CONV && c->Co > 16 && c->Co <= 24 && c->BM == 32 && c->MT == 2 && c->NT % 2 == 0 && !c->mx && !c->sp && !c->tk && !c->vs && !c->msk && !k->msk && !k->dph[0] && !k->vn &&
            !k->nos && !(s24 && !strcmp(s24, "0")))
            c->sw = 3;
        if (c->sq && !c->mx && !any_dv(dv)) nwc_fail("conv: a staged rounding needs the block-scaled kernel (%d n tiles)", c->NT);
        c->f8 = c->mx && !nwc_gpu_has(GPU_MXMMA);
        /* the block-scaled kernel at 128 registers spills (2x slower); tap pairs do not (32x32 at 128^3 with a stored output and its
           statistics: 1.77 -> 1.21 ms on the RTX 5060 Ti) */
        /* (two blocks an SM at 48 channels or fewer each side: their main loop is short, so one block's epilogue - its stored
           formats, its GN statistics - left the SM idle. Winding at 192^3 on the RTX 5060 Ti: 48 x 48 53.7 -> 40.9 ms, the
           32 x 32 data gradient 18.4 -> 14.6; at 56 channels and more, or 65, the second block lost (32 x 65 +11 ms, 480 x 480
           +6). NWC_MX_MB2=0: one; =all: two at any width) */
        const char *mb2 = getenv("NWC_MX_MB2");
        /* (and two at any input width where a block owns 32 output channels or fewer: with the staging's addresses made
           once (mx4_copy) the main loop fits 128 registers, the epilogue spilling a little. S2's 64 x 32 at 66x512^2 on the
           RTX 5090: 7.7 -> 4.8 ms, 96 x 32 at 256^3 5.5 -> 4.5; kernels -33 ms a step, job 1517. NWC_MX_MB2=all: two at any
           width) */
        const int mb2a = mb2 && !strcmp(mb2, "all"), mb2o = !(mb2 && !strcmp(mb2, "0"));
        if (c->mx && !dv[4]) c->MB = c->tp || mb2a || (mb2o && ((c->Ci <= 48 && c->Co <= 48) || c->BM <= 32)) ? 2 : 1;
    } else if (!c->wg) {
        c->BM = c->Co <= 16 ? 16 : c->Co <= 32 ? 32 : 64;
        c->CPT = c->BM == 64 ? 8 : 4;
        c->NG = c->BM / c->CPT;
        c->R = 256 / c->NG;
        c->TZ = c->R / c->TY;
        c->nthr = 256;
        c->Cop = rup(c->Co, c->BM);
    } else if (c->bf) {
        c->MT = c->Co <= 16 ? 1 : 2, c->NT = c->Ci <= 8 ? 1 : 2, c->TZ = c->O[0] == 1 ? 1 : 4;
        /* (a shallow map that tiles of 4 planes fit badly: of 1 or 2, no row of a tile is waste. RTX 5080 Laptop, 20 cubes, medians of 4
           rounds in turns: 128 x 128 at 6x64x64 12.9 -> 12.3 ms, 256 x 128 27.9 -> 25.3, 192 x 192 at 3x32x32 3.12 -> 2.68; 384 x 192
           lost, 7.0 -> 8.0. NWC_WG_TZ=4: tiles of 4) */
        const char *tze = getenv("NWC_WG_TZ");
        if (c->O[0] > 1 && c->O[0] <= 6 && c->O[0] % 4 && c->Ci <= 256 && !(tze && atoi(tze) == 4)) c->TZ = c->O[0] % 2 ? 1 : 2;
        if (c->Ci <= 32 && sm8x_wg()) c->NT = 1;   /* (one 8-channel n tile a warp at 16 and 32 input channels; without the chunks below a loss) */
        /* few taps (a space-to-depth's 2^3: 4 warps) and many input channels: wider n tiles (256 -> 64 at 64^3 2.3x faster;
           at 3^3 they are slower) */
        if (KD * KH <= 4 && c->Ci >= 128) c->NT = 4;
        /* (a few output channels, as a 3-class head's 32 -> 3: all 32 input channels a block, x staged once) */
        if (c->Co <= 16 && c->Ci > 16 && c->Ci <= 32) c->NT = 4;   /* (2.11 -> 1.76 ms at 128^3, mx4 x) */
        /* (a space-to-depth's 2^3: 4 warps a block of 4 n tiles each, too few to hide the staging; two sets of 2 n tiles on the
           same staged tile. megadv M3 on the RTX 5060 Ti: 256 x 64 at 96^3 23.5 -> 8.1 ms, 512 x 128 at 48^3 11.7 -> 4.4, 1024 x
           256 at 24^3 5.3 -> 2.6, the step 4163 -> 4104 ms; 4 sets 8.5 / 4.4 / 2.2. NWC_WG_WS: the sets, 1 off) */
        const char *wse = getenv("NWC_WG_WS");
        const int ws0 = wse ? atoi(wse) : 2;
        c->WS = 1;
        if (ws0 > 1 && KD * KH <= 4 && c->NT % ws0 == 0) c->WS = ws0, c->NT /= c->WS;
        /* natively strided (lower.c s2d_native): the halo about 4x a stride-1 one's (17 x 17 a plane at stride 2^3, 3^3), staged
           for as many output channels as fit (convbench -e, RTX 5060 Ti: 32 -> 64 from 192^3 7.30 -> 3.22 ms, 64 -> 128 from 96^3
           3.54 -> 1.89, 128 -> 256 from 48^3 1.94 -> 0.86; the space-to-depth's were 10.9, 6.1, 2.7). One plane a tile: 2 lost
           at 48^3 (2.56) and were within 5 % elsewhere */
        if (c->str) c->TZ = 1, c->MT = c->Co >= 64 ? 4 : c->Co > 32 ? 3 : c->Co > 16 ? 2 : 1, c->NT = 1;
        /* the balanced form (emit_wg_bal) for 3^3 taps: a warp an (m tile, n tile, tap plane), 12 warps and more, not one a tap row, 9 of them,
           which a SM's four schedulers share 3 2 2 2. So n tiles cost warps, not registers: 24 input channels in blocks of 24 (not 2 of 16), 64
           and 96 in blocks of 32. RTX 5080 Laptop, three rounds in turns: 24 x 24 at 256^3 25.5 - 28.8 -> 19.4 - 20.4 ms (blocks of 16: 23.0 -
           24.7), 64 x 64 at 128^3 12.3 - 13.5 -> 9.2 - 11.6 (10.7 - 12.0), 96 x 96 at 64^3 2.72 - 3.01 -> 2.63 - 2.65, 128 x 128 at 32^3 .79 ->
           .74 - .85, 160 x 160 .20 -> .19; blocks of 32 at 128 and 160 lost 10 and 25 %. NWC_WG_BAL=0: not */
        const char *bale = getenv("NWC_WG_BAL");
        c->bal = (dv[8] ? dv[8] == 2 : !(bale && !strcmp(bale, "0"))) && c->WS == 1 && !dv[6] && !c->str && KD == 3 && KH == 3;
        if (c->bal) c->NT = c->Ci > 16 && c->Ci <= 24 ? 3 : c->Ci == 64 || c->Ci == 96 ? 4 : c->NT;
        if (dv[0]) c->TZ = dv[0];
        if (dv[1]) c->MT = dv[1];
        if (dv[2]) c->NT = dv[2];
        if (dv[6]) c->WS = dv[6];
        c->BM = 16 * c->MT, c->BN = 8 * c->NT * c->WS, c->R = c->TZ * c->TY;
        c->nthr = 32 * KD * KH * c->WS;
        if (c->bal && (32 * c->MT * c->NT * KD > 1024 || (!dv[8] && c->NT != 3 && c->MT * c->NT * KD % 4))) c->bal = 0;
        if (c->bal) c->nthr = 32 * c->MT * c->NT * KD;
        {   /* one input channel: column g of the n tile is tap x g, not channel g (7 of 8 zeros), one mma a group, not KW */
            const char *tke = getenv("NWC_CONV_TK");
            c->tk = c->Ci == 1 && c->NT == 1 && c->WS == 1 && !c->str && KW > 1 && KW <= 8 && !(tke && !strcmp(tke, "0"));
        }
        c->Cop = rup(c->Co, c->BM);
    } else {
        c->BM = dv[1] ? dv[1] : 16, c->BN = dv[2] ? dv[2] : 16, c->CPT = 4;   /* a thread BM / 4 output x BN / 8 input channels */
        c->TZ = dv[0] ? dv[0] : 2, c->R = c->TZ * c->TY;
        c->nthr = 32 * KD * KH;
        c->Cop = rup(c->Co, c->BM);
    }
    c->TU = c->tp || (c->sp && c->mx == 2) ? (c->T + 1) / 2 : c->T;
    c->PZ = c->S[0] * (c->TZ - 1) + KD, c->PY = c->S[1] * (c->TY - 1) + KH, c->PX = c->S[2] * (c->TX - 1) + KW;
    c->PXE = c->S[2] > 1 ? (c->PX + 1) / 2 : c->PX;
    c->nt[0] = cdiv(c->O[0], c->TZ), c->nt[1] = cdiv(c->O[1], c->TY), c->nt[2] = cdiv(c->O[2], c->TX);
    c->ntile = c->N * c->nt[0] * c->nt[1] * c->nt[2];
    c->cbm = c->Cop / c->BM;
    if (k->kind == K_CONV && !c->wg && !c->wino && !c->t5 && c->bf) c->cbm = cdiv(c->Co, c->BM);   /* (Cop is the packed weights': a block of other size than theirs need not run their zeros) */
    if (c->t5) {   /* a stage: the weights (128 rows of 128 bytes), the voxels (TZ 64 rows); the sums staged as floats after */
        c->sbuf = (size_t)(128 + c->R * c->TX) * 128;
        if (c->mx) c->sbuf = (size_t)rup((int64_t)c->sbuf + 512 * c->mx * (1 + c->R * c->TX / 128), 1024);   /* (the scales: 512 bytes a 128 rows and 4 blocks) */
        const size_t ft = (size_t)128 * (c->R * c->TX + 1) * 4;
        c->smem = (c->sbuf * (size_t)c->ST > ft ? c->sbuf * (size_t)c->ST : ft) + 1024;
    } else if (c->wino) {
        c->hbytes = (size_t)c->PZ * c->PY * c->PX * c->SW * 4;
        c->sbuf = c->hbytes;
        c->smem = c->hbytes * (size_t)c->ST + (size_t)16 * c->VW * 4;
    } else if (c->mx) {   /* a position: 32 e4m3 bytes in 12 words (conflict-free ldmatrix), its scale byte after them all; tp: 16
                             bytes (8 positions a matrix: 128 bytes in a row) and one scale byte */
        c->SW = c->tp ? 4 : c->mx == 1 && c->sp ? 20 : 12;   /* (sp e4m3: 64 bytes in 20 words, two scales) */
        c->sbuf = (size_t)rup((int64_t)c->PZ * c->PY * c->PX * (c->SW * 4 + (c->tp ? 1 : c->sp ? 2 : c->mx)), 16);
        c->smem = c->sbuf * (size_t)c->ST;
        if (c->smem < (size_t)c->BM * 8) c->smem = (size_t)c->BM * 8;
    } else if (!c->wg && c->bf) {
        c->sbuf = (size_t)c->PZ * c->PY * c->PX * c->SW * 4;
        c->smem = c->sbuf * (size_t)c->ST;
    } else if (!c->wg) {
        c->PS = c->PX * c->PY;
        while (c->PS % 32 != 8) c->PS++;
        c->CS = c->PZ * c->PS;
        c->CK = 16;
        while (c->CK > 1 && (size_t)c->CK * c->CS * 4 > 49152) c->CK /= 2;
        c->Cip = rup(c->Ci, c->CK);
        if (dv[2] && c->Cip % dv[2] == 0) c->CK = dv[2];
        c->sbuf = (size_t)c->CK * c->CS * 4;
        c->smem = c->sbuf * (size_t)c->ST;
    } else {
        if (c->bf) {
            /* (along a strided x the halo row's even positions first, PXE slots rounded up to even, then the odd: the mma's
               voxel pairs S apart side by side, wg_grp_bf16) */
            if (c->S[2] > 1) c->PXE = (int)rup(c->PXE, 2), c->PXs = (int)rup(c->PXE + c->PX / 2, 2);
            else c->PXs = (int)rup(c->PX, 2);
            c->GS = c->R * 4 + 4;
            c->XS = c->PZ * c->PY * c->PXs / 2;
            while (c->XS % 8 != 4) c->XS++;
        } else {
            c->PXs = (int)rup(c->PX, 4);
            c->GS = c->R * 8;
            c->XS = c->PZ * c->PY * c->PXs;
            while (c->XS % 32 != 4) c->XS++;
        }
        c->sbuf = (size_t)(c->BM * c->GS + c->BN * c->XS) * 4;
        c->smem = c->sbuf * (size_t)c->ST;
        if (!dv[4]) c->MB = c->bf ? 2 : c->smem > 50000 ? 1 : 2;
        const int64_t cb = c->cbm * cdiv(c->Ci, c->BN);
        /* (Ada: half the voxel chunks, fewer atomics, -17 % on the nets' weight gradients; the RTX A5000's tuner picks it too, but
           on its nets it was neutral) */
        int m = dv[7] ? dv[7] : sm8x_wg() ? 2 : 4;
        /* (up to four times as many where their partial sums, a row of weights a chunk written and read, stay under 1 / 32 of the
           input: the chunks left over when most SMs are done then weigh less. 16 x 8 at 256^3 6.7 -> 4.6 ms) */
        if (!dv[7] && c->bf)
            for (const double in = (double)c->N * ((double)c->Ci * (double)(c->X[0] * c->X[1] * c->X[2]) + (double)c->Co * (double)(c->O[0] * c->O[1] * c->O[2]));
                 m < 16 && 64. * 2 * m * sms() / (double)cb * (double)(c->Ci * c->Co * c->T) <= in;) m *= 2;
        int64_t ch = cdiv(m * sms(), cb);
        if (!dv[7]) {   /* (whole waves of its blocks, MB an SM: papyrus' 48x16 at 256^3 was 330 blocks on 164 places, a third wave of 2) */
            const int64_t sl = (int64_t)c->MB * sms(), w = ch * cb / sl;
            if (w >= 1 && w * sl / cb >= 1) ch = w * sl / cb;
        }
        ch = ch < 1 ? 1 : ch > c->ntile ? c->ntile : ch;
        c->tpc = cdiv(c->ntile, ch);
        c->chunks = cdiv(c->ntile, c->tpc);
        if (k->wpart && c->chunks > k->wpartn) c->tpc = cdiv(c->ntile, k->wpartn), c->chunks = cdiv(c->ntile, c->tpc);   /* (its partials' rows) */
    }
    if (k->kind == K_CONV && !c->wg && !c->wino && k->qx && (k->qo == ST_MX4 || k->qo == ST_MX8) && !k->dph[0]) {   /* (fwd_store_qx's tile) */
        const size_t e = qx_et(c) * 4 + (k->nst && !qx_pad(k, c) ? stats_smem(k, c) : 0);   /* (its staged tile, then the warps' sums) */
        if (c->smem < e) c->smem = e;
    }
    if (k->kind == K_CONV && k->nst && !c->wg && c->smem < stats_smem(k, c)) c->smem = stats_smem(k, c);   /* (the block's exact sums: stats_init) */
    /* less shared memory a block than the tiles were planned for (an AMD GPU's 64 KB): tiles half as deep */
    if (k->kind == K_CONV && !dv[0] && !c->wgq && c->TZ > 1 && c->smem > (size_t)nwc_gpu_smem()) {
        kern t = *k;
        dplan v;
        t.dv[0] = c->TZ / 2;
        plan(&t, &v);
        if (v.smem < c->smem) *c = v;
        return;
    }
    /* experiments: NWC_DCV="d0,d1,..,d8" a variant for every conv kernel that has none (ignored where it does not fit) */
    const char *ov = getenv("NWC_DCV");
    int any = 0;
    for (int i = 0; i < NWC_DV; i++) any |= dv[i];
    if (ov && k->kind == K_CONV && !any) {
        kern t = *k;
        int n = sscanf(ov, "%d,%d,%d,%d,%d,%d,%d,%d,%d", &t.dv[0], &t.dv[1], &t.dv[2], &t.dv[3], &t.dv[4], &t.dv[5], &t.dv[6], &t.dv[7], &t.dv[8]);
        for (int i = n < 0 ? 0 : n; i < NWC_DV; i++) t.dv[i] = 0;
        any = 0;
        for (int i = 0; i < NWC_DV; i++) any |= t.dv[i];
        if (any) {
            dplan v;
            plan(&t, &v);
            if (plan_ok(&v)) *c = v;
        }
    }
}

/* the packed weights' elements under plan c */
static int64_t pack_elems(const dplan *c)
{
    /* mx: fragments (32 lanes x 4 words), then the scales (a word a lane); sp: the compressed fragments, then the metadata
       (mx sp: fragments, scales, metadata) */
    if (c->t5) return c->Cop / 128 * c->T * (c->Cip / c->CK) * (4096 + 128 * c->mx);
    if (c->mx) return c->Cop / 16 * c->TU * (c->Cip / c->CK) * (c->sp ? 192 : 160);
    if (c->sp) return c->Cop / 16 * c->T * (c->Cip / 32) * 160;
    if (c->wino) return c->Copw / 16 * c->T * (c->Cipw / 16) * 128;
    if (c->kq) return c->Cop / 16 * (c->Cip / c->CK) * c->NS * 128;
    return c->bf ? c->Cop / 16 * c->T * (c->Cip / 16) * 128 : c->Cop * c->Cip * c->T;
}
/* the buffer: room for the direct and the Winograd layouts where either may be picked after lowering (the tuner), and K quilting's
   (kern wino 5: its conv's choice, made later - a 1^3 conv of 120 channels takes 5 chunks of 2 K steps, 10 to the default's 8:
   winding's transposed 2^3 conv wrote past its buffer, its gradients 1e5 off) */
int64_t nwc_conv_wsize(const kern *k, nt_dtype *dt)
{
    dplan c;
    plan(k, &c);
    *dt = c.bf ? NT_I32 : NT_F32;
    int64_t n = pack_elems(&c);
    for (int w = 1; w <= 5; w++) {
        if (w == 4 || (w == 5 && c.Ci % 16 != 8)) continue;
        kern t = *k;
        t.wino = w;
        dplan v;
        plan(&t, &v);
        const int64_t m = pack_elems(&v);
        if (m > n) n = m;
    }
    return n;
}
int nwc_conv_wino(const kern *k)
{
    dplan c;
    plan(k, &c);
    return c.wino;
}
int nwc_conv_pack(const kern *k)
{
    dplan c;
    plan(k, &c);
    return c.wino ? 2 : c.t5 ? 3 : c.tk ? 4 : c.kq ? 5 : 1;
}

/* a direct conv weight gradient's chunks (blocks along the voxels whose sums add up): 0 for other kernels */
int64_t nwc_conv_chunks(const kern *k)
{
    if (k->kind != K_CONV || !k->dc[0]) return 0;
    dplan c;
    plan(k, &c);
    return c.chunks;
}

void nwc_conv_grid(const kern *k, unsigned grid[3], unsigned block[3], size_t *smem, int *zero)
{
    dplan c;
    plan(k, &c);
    grid[1] = grid[2] = 1, block[1] = block[2] = 1, *smem = 0, *zero = 0;
    if (c.wgq) {
        block[0] = (unsigned)c.nthr, *smem = c.smem;
        if (k->kind == K_CONVW) grid[0] = (unsigned)(c.N * c.zxn * c.O[1] * cdiv(c.O[2], 64)), grid[1] = (unsigned)((k->wxd || c.Cop > c.Cip ? c.Cop : c.Cip) / 32);
        else grid[0] = (unsigned)c.chunks, grid[1] = (unsigned)(c.Cip / 32), grid[2] = (unsigned)(c.Cop / 32), *zero = c.chunks > 1 && !c.za;   /* (a later z-chunk adds) */
        return;
    }
    if (k->zs) {   /* (the sums' zeros: blocks of 256 threads for the largest) */
        int64_t m = k->p.prog->slot[k->out].numel;
        for (int j = 0; j < k->nst; j++) m = k->p.prog->slot[k->sts[j]].numel > m ? k->p.prog->slot[k->sts[j]].numel : m;
        m = cdiv(m, 256);
        grid[0] = (unsigned)(m < 1 ? 1 : m > 1024 ? 1024 : m), block[0] = 256;
        return;
    }
    if (k->kind == K_CONVW) {
        nt_dtype dt;
        (void)dt;
        const int64_t n = c.mx ? cdiv(c.Cop * c.TU * (c.Cip / c.CK), 256) : c.sp ? cdiv(c.Cop / 16 * c.T * (c.Cip / 32) * 32, 256)
                          : c.wino ? cdiv(pack_elems(&c) / 16, 256) : cdiv(pack_elems(&c), 256);
        grid[0] = (unsigned)(n < 1 ? 1 : n > 4096 ? 4096 : n), block[0] = 256;
        return;
    }
    block[0] = (unsigned)c.nthr, *smem = c.smem;
    if (c.wg) grid[0] = (unsigned)c.chunks, grid[1] = (unsigned)(c.cbm * cdiv(c.Ci, c.BN)), *zero = c.chunks > 1;
    else grid[0] = (unsigned)c.ntile, grid[1] = (unsigned)c.cbm;
}

int nwc_conv_bf(const kern *k)
{
    dplan c;
    plan(k, &c);
    return c.mx ? 1 + c.mx : c.bf;
}

void nwc_conv_desc(const kern *k, char *buf, size_t n)
{
    dplan c;
    if (k->zs) {
        snprintf(buf, n, "zero %d", k->nst + 1);
        return;
    }
    plan(k, &c);
    snprintf(buf, n, "%s %s %lldx%lld %lldx%lldx%lld n%lld", k->kind == K_CONVW ? (c.wgq ? "wgq" : "convw") : c.wg ? "dconv-wgrad" : k->bd ? (k->dph[0] ? "dgrad-ph" : "dgrad") : "dconv",
             c.mx == 2 ? (c.sq ? (c.tp ? "mxf4tpq" : c.sp ? "mxf4spq" : "mxf4q") : c.tp ? "mxf4tp" : c.sp ? "mxf4sp" : "mxf4") : c.mx && c.w4 ? (c.sq ? "mx4q" : "mx4f8") : c.mx ? (c.sq ? (c.sp ? "mxf8spq" : "mxf8q") : c.sp ? "mxf8sp" : "mxf8") : c.sp ? "bf16sp" : c.wino ? "wino-bf16" : c.bf ? "bf16" : "f32",
             (long long)c.Ci, (long long)c.Co, (long long)c.O[0], (long long)c.O[1], (long long)c.O[2],
             (long long)c.N);
}

/* ---- emitting ---- */
static const char *ctype(nt_dtype dt)
{
    return dt == NT_F32 ? "float" : dt == NT_I32 ? "int32_t" : (int)dt == ST_BF16 ? "uint16_t" : "uint8_t";
}

static _Thread_local const char *kname;   /* (per thread: jit.c build emits side by side) the kernel's name when not k<i> (the tuner's candidates) */
static void header(sbuf *b, const jprog *p, int ki, int nthr, int minb)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = nwc_kslots(p, k, sl);
    sb(b, "#ifndef NWC_DC\n#define NWC_DC\n"
          "F uint32_t dc_pk(float lo, float hi) {\n"
          "    uint32_t d;\n"
          "    asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%2;\" : \"=r\"(d) : \"f\"(hi), \"f\"(lo));\n"
          "    return d; }\n"
          "#define DC_MMA(d, a, b0, b1) asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%0,%%1,%%2,%%3}, "
          "{%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3};\" : \"+f\"(d##_0), \"+f\"(d##_1), \"+f\"(d##_2), \"+f\"(d##_3) : "
          "\"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1))\n"
          /* 2:4 sparse A (16 x 32 compressed to 16 x 16), metadata e (sparsity selector 0: lanes 4g, 4g + 1 give it) */
          "#define DC_SPMMA(d, a, b0, b1, b2, b3, e) asm volatile(\"mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 "
          "{%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9,%%10,%%11}, {%%0,%%1,%%2,%%3}, %%12, 0x0;\" : \"+f\"(d##_0), \"+f\"(d##_1), "
          "\"+f\"(d##_2), \"+f\"(d##_3) : \"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1), \"r\"(b2), \"r\"(b3), \"r\"(e))\n"
          "#define DC_LD4(p) (*(const float4 *)(p))\n"
          /* Winograd: D = A B + C (C another accumulator), F(2,3)'s G[a][t] */
          "#define DC_MMAC(d, a, b0, b1, c) asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%0,%%1,%%2,%%3}, "
          "{%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%10,%%11,%%12,%%13};\" : \"=f\"(d##_0), \"=f\"(d##_1), \"=f\"(d##_2), \"=f\"(d##_3) : "
          "\"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1), \"f\"(c##_0), \"f\"(c##_1), \"f\"(c##_2), \"f\"(c##_3))\n"
          /* the same products in f16 with f16 sums (kern whf): D and C two f16x2 registers each, (row g, columns 2t, 2t + 1), row g + 8 */
          "F uint32_t dc_ph(float lo, float hi) {\n"
          "    uint32_t d;\n"
          "    asm(\"{ .reg .b16 l, h; .reg .b32 u, v; cvt.rn.f16.f32 l, %%1; cvt.rn.f16.f32 h, %%2; cvt.u32.u16 u, l; cvt.u32.u16 v, h; shl.b32 v, v, 16; or.b32 %%0, u, v; }\" : \"=r\"(d) : \"f\"(lo), \"f\"(hi));\n"
          "    return d; }\n"
          "F float2 dc_uh(uint32_t c) {\n"
          "    float2 r;\n"
          "    asm(\"{ .reg .b16 l, h; mov.b32 {l, h}, %%2; cvt.f32.f16 %%0, l; cvt.f32.f16 %%1, h; }\" : \"=f\"(r.x), \"=f\"(r.y) : \"r\"(c));\n"
          "    return r; }\n"
          "#define DC_MMAH(d, a, b0, b1, c) asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%%0,%%1}, {%%2,%%3,%%4,%%5}, "
          "{%%6,%%7}, {%%8,%%9};\" : \"=r\"(d##_0), \"=r\"(d##_1) : \"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1), "
          "\"r\"(c##_0), \"r\"(c##_1))\n"
          "F float dc_wg(int a, int t) { return a == 0 ? (t == 0 ? 1.0f : 0.0f) : a == 3 ? (t == 2 ? 1.0f : 0.0f) : a == 2 && t == 1 ? -0.5f : 0.5f; }\n"
          /* group statistics, exactly (stats_*): v 2^48 as a 128-bit integer (p[0] the low word, p[1] the high) added into p:
             integer adds, so the sum is the same whatever order the blocks and warps come in. |v| < 2^78; v 2^48's fraction
             dropped (2^-48 = 3.6e-15 a value); a value past the range or not finite makes the flag *f a NaN (the outputs' too) */
          "F void dc_xadd2(unsigned long long *p, unsigned long long lo, unsigned long long hi) {\n"
          "    const unsigned long long o = atomicAdd(&p[0], lo);\n"
          "    atomicAdd(&p[1], hi + (o + lo < o ? 1ull : 0ull)); }\n"
          "F void dc_x128(double v, float *f, unsigned long long *lo, unsigned long long *hi) {\n"
          "    if (!(fabs(v) < 0x1p78)) *(volatile float *)f = __int_as_float(0x7fc00000);\n"
          "    const double s = fabs(v) < 0x1p78 ? v * 0x1p-16 : 0.0, h = floor(s);\n"
          "    *lo = (unsigned long long)((s - h) * 0x1p64), *hi = (unsigned long long)(long long)h; }\n"
          "F void dc_xadd(unsigned long long *p, double v, float *f) {\n"
          "    if (!(fabs(v) < 0x1p78)) *(volatile float *)f = __int_as_float(0x7fc00000);\n"
          "    const double s = fabs(v) < 0x1p78 ? v * 0x1p-16 : 0.0, h = floor(s);\n"
          "    dc_xadd2(p, (unsigned long long)((s - h) * 0x1p64), (unsigned long long)(long long)h); }\n"
          /* a block's sum into the program's: its 128 bits as 4 32-bit digits, each added into a 64-bit word of its own (no carries
             between words, so no atomic waits for another's result: fire-and-forget reductions; 2^32 blocks before a word wraps),
             dc_xget joining them */
          "F void dc_xred(unsigned long long *p, unsigned long long lo, unsigned long long hi) {\n"
          "    atomicAdd(&p[0], lo & 0xffffffffull), atomicAdd(&p[1], lo >> 32), atomicAdd(&p[2], hi & 0xffffffffull);\n"
          "    atomicAdd(&p[3], (unsigned long long)((long long)hi >> 32)); }\n"
          "F double dc_xgetn(const unsigned long long *p, int R, long long xo, long long st) {\n"
          "    const volatile unsigned long long *q = (const volatile unsigned long long *)p;\n"
          "    unsigned long long d0 = q[0], d1 = q[1], d2 = q[2], d3 = q[3];\n"
          "    for (int r = 1; r < R; r++) {\n"
          "        const volatile unsigned long long *u = q + xo + (r - 1) * st;\n"
          "        d0 += u[0], d1 += u[1], d2 += u[2], d3 += u[3];\n    }\n"
          "    unsigned long long lo = d0 + (d1 << 32), hi = (d1 >> 32) + (lo < d0 ? 1ull : 0ull) + d2 + (d3 << 32);\n"
          "    const int neg = (long long)hi < 0;\n"
          "    if (neg) lo = ~lo + 1ull, hi = ~hi + (lo == 0ull ? 1ull : 0ull);\n"
          "    const double r = ((double)hi * 0x1p64 + (double)lo) * 0x1p-48;\n"
          "    return neg ? -r : r; }\n"
          "#define dc_xget(p) dc_xgetn(p, 1, 0ll, 0ll)\n"
          /* the codecs of mxq.inc as instructions (nwc_enc_e4m3 = cvt.rn.satfinite.e4m3x2.f32, nwc_e2m1 = ... e2m1x2): branch free;
             mxq.inc's software codecs on a GPU without them (e4m3 before sm_89, e2m1 before sm_100a) */
          /* nwc_mx_ftz as one instruction (a subnormal to its signed zero: x + -0, flushed) */
          "F float dc_ftz(float x) { float y; asm(\"add.rn.ftz.f32 %%0, %%1, 0f80000000;\" : \"=f\"(y) : \"f\"(x)); return y; }\n"
          "#if __CUDA_ARCH__ >= 890\n"
          "F uint32_t dc_e4m3x2(float lo, float hi) {\n"
          "    uint32_t d;\n"
          "    asm(\"{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %%1, %%2; cvt.u32.u16 %%0, t; }\" : \"=r\"(d) : \"f\"(hi), \"f\"(lo));\n"
          "    return d; }\n"
          /* two e4m3 codes (the low 16 bits) as floats: through f16, exact */
          "F float2 dc_d_e4m3x2(uint32_t c) {\n"
          "    float2 r;\n"
          "    asm(\"{ .reg .b16 t, l, h; .reg .b32 f, g; cvt.u16.u32 t, %%2; cvt.rn.f16x2.e4m3x2 f, t; cvt.u16.u32 l, f; shr.b32 g, f, 16; cvt.u16.u32 h, g; cvt.f32.f16 %%0, l; cvt.f32.f16 %%1, h; }\" : \"=f\"(r.x), \"=f\"(r.y) : \"r\"(c));\n"
          "    return r; }\n"
          "#else\n"
          "F uint32_t dc_e4m3x2(float lo, float hi) { return nwc_enc_e4m3(lo) | nwc_enc_e4m3(hi) << 8; }\n"
          "F float2 dc_d_e4m3x2(uint32_t c) { return make_float2(nwc_dec_e4m3(c & 0xffu), nwc_dec_e4m3(c >> 8 & 0xffu)); }\n"
          "#endif\n"
          "#if __CUDA_ARCH__ >= 1000\n"
          "F uint32_t dc_e2m1x2(float lo, float hi) {\n"
          "    uint32_t d;\n"
          "    asm(\"{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %%1, %%2; cvt.u32.u8 %%0, t; }\" : \"=r\"(d) : \"f\"(hi), \"f\"(lo));\n"
          "    return d; }\n"
          "#else\n"
          "F uint32_t dc_e2m1x2(float lo, float hi) { return nwc_e2m1(lo) | nwc_e2m1(hi) << 4; }\n"
          "#endif\n"
          /* Ada (sm_89): plain e4m3 mma into zeroed sums, each scaled into the accumulator by its row's and column's scales
             (s<r><c>: rows g / g + 8, columns 2t / 2t + 1), exact powers of two */
          "#define DC_F8MMA(d, a, b0, b1, s00, s01, s10, s11) do { float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;"
          " asm volatile(\"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3};\""
          " : \"+f\"(q0), \"+f\"(q1), \"+f\"(q2), \"+f\"(q3) : \"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1));"
          " d##_0 = fmaf(q0, s00, d##_0), d##_1 = fmaf(q1, s01, d##_1), d##_2 = fmaf(q2, s10, d##_2), d##_3 = fmaf(q3, s11, d##_3); } while (0)\n"
          "#define DC_MXMMA(d, a, b0, b1, sa, sb) asm volatile(\"mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
          "{%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3}, %%10, {0, 0}, %%11, {0, 0};\" : \"+f\"(d##_0), \"+f\"(d##_1), \"+f\"(d##_2), "
          "\"+f\"(d##_3) : \"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1), \"r\"(sa), \"r\"(sb))\n"
          /* e2m1 x e2m1, K 64: two ue8m0 scales a row / column (bytes 0, 1: K 0..31, 32..63) */
          "#define DC_MX4MMA(d, a, b0, b1, sa, sb) asm volatile(\"mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
          "{%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3}, %%10, {0, 0}, %%11, {0, 0};\" : \"+f\"(d##_0), \"+f\"(d##_1), \"+f\"(d##_2), "
          "\"+f\"(d##_3) : \"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1), \"r\"(sa), \"r\"(sb))\n"
          /* the sparse block-scaled ones (A compressed, e its metadata from all lanes: lane 4g + t row g + 8 (t & 1), groups
             8 (t >> 1) .. + 7): e4m3 K 64 under one scale a row / column (scale_vec::1X); e2m1 pair-wise 4:8, K 128, a scale every
             32 (mxf4nvf4 scale_vec::4X, ue8m0: four bytes a row / column). B: two k32 (k64) fragments, K 0.. and 32.. (64..) */
          "#define DC_MXSPMMA(d, a, b0, b1, b2, b3, e, sa, sb) asm volatile(\"mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
          "{%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9,%%10,%%11}, {%%0,%%1,%%2,%%3}, %%12, 0x0, %%13, {0, 0}, %%14, {0, 0};\" : \"+f\"(d##_0), \"+f\"(d##_1), \"+f\"(d##_2), "
          "\"+f\"(d##_3) : \"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1), \"r\"(b2), \"r\"(b3), \"r\"(e), \"r\"(sa), \"r\"(sb))\n"
          "#define DC_MX4SPMMA(d, a, b0, b1, b2, b3, e, sa, sb) asm volatile(\"mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0 "
          "{%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9,%%10,%%11}, {%%0,%%1,%%2,%%3}, %%12, 0x0, %%13, {0, 0}, %%14, {0, 0};\" : \"+f\"(d##_0), \"+f\"(d##_1), \"+f\"(d##_2), "
          "\"+f\"(d##_3) : \"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1), \"r\"(b2), \"r\"(b3), \"r\"(e), \"r\"(sa), \"r\"(sb))\n"
          /* four e4m3 codes times 2^-n (n > 0), rounded again (emit_mxsp_fix) */
          "F uint32_t dc_e4m3_shr(uint32_t w, int n) {\n"
          "    if (n > 15) return 0u;\n"
          "    const float m = nwc_float((uint32_t)(127 - n) << 23);\n"
          "    const float2 a = dc_d_e4m3x2(w), c = dc_d_e4m3x2(w >> 16);\n"
          "    return dc_e4m3x2(a.x * m, a.y * m) | dc_e4m3x2(c.x * m, c.y * m) << 16; }\n"
          "#endif\n");
    if (kname) sb(b, "extern \"C\" __global__ void __launch_bounds__(%d, %d) %s(", nthr, minb, kname);
    else sb(b, "extern \"C\" __global__ void __launch_bounds__(%d, %d) k%d(", nthr, minb, ki);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n");
}

/* the value of expression root at the variables set before, into dst */
static void value(sbuf *b, const kern *k, int root, const char *dst, int ind)
{
    char *s = nwc_cu_sub(k, root, ind + 4);
    sb(b, "%*s{\n%s%*s%s = t%d;\n%*s}\n", ind, "", s, ind + 4, "", dst, root, ind, "");
    free(s);
}

/* ... with each occurrence of the text tok (a load as emit.c writes it) replaced by rep */
static void value_sub(sbuf *b, const kern *k, int root, const char *dst, int ind, const char *tok, const char *rep)
{
    if (!tok) {
        value(b, k, root, dst, ind);
        return;
    }
    char *s = nwc_cu_sub(k, root, ind + 4);
    const size_t tl = strlen(tok);
    sb(b, "%*s{\n", ind, "");
    for (const char *q = s; *q;) {
        const char *h = strstr(q, tok);
        if (!h) {
            sb(b, "%s", q);
            break;
        }
        sb(b, "%.*s%s", (int)(h - q), q, rep);
        q = h + tl;
    }
    sb(b, "%*s%s = t%d;\n%*s}\n", ind + 4, "", dst, root, ind, "");
    free(s);
}

/* nwc_cu_sub's text of root with each occurrence of tok replaced by rep (tok null: as it is) */
static char *sub_text(const kern *k, int root, int ind, const char *tok, const char *rep)
{
    char *s = nwc_cu_sub(k, root, ind);
    if (!tok) return s;
    sbuf o = {0};
    sb(&o, "%s", "");
    const size_t tl = strlen(tok);
    for (const char *q = s; *q;) {
        const char *h = strstr(q, tok);
        if (!h) {
            sb(&o, "%s", q);
            break;
        }
        sb(&o, "%.*s%s", (int)(h - q), q, rep);
        q = h + tl;
    }
    free(s);
    return o.s;
}
/* hoisting what depends on the channel alone out of a staging loop (mxq_stage: a thread's 8 channels the same in every
   iteration): the statements of text s ("const T tN = ...;" a line) whose operands are hoisted temporaries, the channel
   variable cv, the kernel's buffers and sizes, literals and pure functions go to *pre, their temporaries renamed px<tN> (and cv
   px<cv>); the rest, its uses of them renamed, is returned. Anything not of that form stays (and what reads it). nh: the
   statements hoisted */
static int hz_ok(const char *id, size_t n)
{
    static const char *const ok[] = {"float", "int", "int64_t", "uint32_t", "uint64_t", "unsigned", "long", "double", "expf", "logf", "sqrtf",
                                     "rsqrtf", "fmaxf", "fminf", "fabsf", "tanhf", "floorf", "ceilf", "__expf", "__fdividef", "__frsqrt_rn", "erff", "powf"};
    if (n >= 4 && !strncmp(id, "nwc", 3)) return 1;   /* (nwcP sizes, nwc_ helpers) */
    if (id[0] == 'b' && n > 1 && id[1] >= '0' && id[1] <= '9') {
        for (size_t i = 1; i < n; i++)
            if (id[i] < '0' || id[i] > '9') return 0;
        return 1;
    }
    for (size_t i = 0; i < sizeof ok / sizeof *ok; i++)
        if (strlen(ok[i]) == n && !strncmp(ok[i], id, n)) return 1;
    return 0;
}
static char *hoist_chan(const char *s, const char *cv, const char *px, sbuf *pre, int *nh)
{
    sbuf o = {0};
    sb(&o, "%s", "");
    int cap = 64, *hz = calloc((size_t)cap, sizeof *hz);
    *nh = 0;
    for (const char *ln = s; *ln;) {
        const char *e = strchr(ln, '\n');
        const size_t L = e ? (size_t)(e - ln) + 1 : strlen(ln);
        const char *q = ln;
        while (*q == ' ') q++;
        int tn = -1, hoist = 0;
        const char *rhs = nullptr;
        if (!strncmp(q, "const ", 6)) {   /* const <type> t<N> = <rhs>; */
            const char *a = q + 6, *sp = strchr(a, ' ');
            if (sp && sp < ln + L && sp[1] == 't' && sscanf(sp + 2, "%d", &tn) == 1 && tn >= 0) {
                const char *eq = strstr(sp, " = ");
                if (eq && eq < ln + L && ln[L - (e ? 2 : 1)] == ';') rhs = eq + 3, hoist = 1;
            }
        }
        for (const char *r = rhs; hoist && r < ln + L - 1;) {   /* (each identifier of the right side) */
            if (*r == '\001') {   /* (a size, emit.c's marker \001<type><hex>\002: a literal; read as an identifier it stopped the hoist) */
                const char *m = memchr(r, '\002', (size_t)(ln + L - r));
                if (!m) hoist = 0;
                r = m ? m + 1 : r + 1;
            } else if ((*r | 32) >= 'a' && (*r | 32) <= 'z') {
                const char *b0 = r;
                while (r < ln + L && (*r == '_' || ((*r | 32) >= 'a' && (*r | 32) <= 'z') || (*r >= '0' && *r <= '9'))) r++;
                const size_t n = (size_t)(r - b0);
                int ti;
                if (b0[0] == 't' && n > 1 && b0[1] >= '0' && b0[1] <= '9' && sscanf(b0 + 1, "%d", &ti) == 1) hoist = ti < cap && hz[ti];
                else if (strlen(cv) == n && !strncmp(b0, cv, n)) continue;
                else hoist = hz_ok(b0, n);
            } else if (*r >= '0' && *r <= '9') {   /* (a literal, its suffix with it) */
                while (r < ln + L && (*r == '.' || *r == '_' || ((*r | 32) >= 'a' && (*r | 32) <= 'z') || (*r >= '0' && *r <= '9'))) r++;
            } else if (*r == '_') {
                const char *b0 = r;
                while (r < ln + L && (*r == '_' || ((*r | 32) >= 'a' && (*r | 32) <= 'z') || (*r >= '0' && *r <= '9'))) r++;
                hoist = hz_ok(b0, (size_t)(r - b0));
            } else r++;
        }
        if (hoist && tn >= cap) {
            const int oc = cap;
            while (tn >= cap) cap *= 2;
            hz = realloc(hz, (size_t)cap * sizeof *hz);
            memset(hz + oc, 0, (size_t)(cap - oc) * sizeof *hz);
        }
        if (hoist) hz[tn] = 1, ++*nh;
        /* the line, its hoisted temporaries (and in a hoisted line the channel variable) renamed */
        sbuf *dst = hoist ? pre : &o;
        for (const char *r = ln; r < ln + L;) {
            if ((r == ln || !(r[-1] == '_' || ((r[-1] | 32) >= 'a' && (r[-1] | 32) <= 'z') || (r[-1] >= '0' && r[-1] <= '9'))) && *r == 't' && r[1] >= '0' && r[1] <= '9') {
                int ti, w = 0;
                sscanf(r + 1, "%d%n", &ti, &w);
                const char nx = r[1 + w];
                if (ti < cap && hz[ti] && !(nx == '_' || ((nx | 32) >= 'a' && (nx | 32) <= 'z') || (nx >= '0' && nx <= '9'))) {
                    sb(dst, "%st%d", px, ti), r += 1 + w;
                    continue;
                }
            }
            const size_t cl = strlen(cv);
            if (hoist && !strncmp(r, cv, cl) && (r == ln || !(r[-1] == '_' || ((r[-1] | 32) >= 'a' && (r[-1] | 32) <= 'z') || (r[-1] >= '0' && r[-1] <= '9'))) &&
                !(r[cl] == '_' || ((r[cl] | 32) >= 'a' && (r[cl] | 32) <= 'z') || (r[cl] >= '0' && r[cl] <= '9'))) {
                sb(dst, "%s%s", px, cv), r += cl;
                continue;
            }
            sb(dst, "%c", *r++);
        }
        ln += L;
    }
    free(hz);
    return o.s;
}

/* ... in fast math (__expf, __fdividef for the sigmoid): for an operand the kernel rounds to bf16 before any use (the bf16 weight
   gradient's staging: 2 ulp of f32 under bf16's half ulp, rarely a different bf16), where nothing emulates the value bit for bit.
   The sigmoid's exact expf and division were most of the staging of a GN + SiLU operand. NWC_WG_FAST=0: exact */
static void value_fast(sbuf *b, const kern *k, int root, const char *dst, int ind)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_WG_FAST") && !strcmp(getenv("NWC_WG_FAST"), "0");
    if (off) {
        value(b, k, root, dst, ind);
        return;
    }
    char *s = nwc_cu_sub(k, root, ind + 4);
    static const char *const from[2] = {"1.0f / (1.0f + expf(", "expf("}, *const to[2] = {"__fdividef(1.0f, 1.0f + __expf(", "__expf("};
    sb(b, "%*s{\n", ind, "");
    for (const char *q = s; *q;) {
        int hit = 0;
        for (int i = 0; i < 2 && !hit; i++)
            if (!strncmp(q, from[i], strlen(from[i])) && (q == s || !(q[-1] == '_' || ((q[-1] | 32) >= 'a' && (q[-1] | 32) <= 'z')))) sb(b, "%s", to[i]), q += strlen(from[i]), hit = 1;
        if (!hit) sb(b, "%c", *q++);
    }
    sb(b, "%*s%s = t%d;\n%*s}\n", ind + 4, "", dst, root, ind, "");
    free(s);
}

/* expression root reads a channels-last buffer (lower.c lower_layout) */
static int reads_cl(const jprog *p, const kern *k, int root)
{
    char *u = calloc((size_t)k->p.n + 1, 1);
    int *st = malloc(sizeof *st * (size_t)(3 * k->p.n + 1)), top = 0, r = 0;
    st[top++] = root;
    while (top) {
        const int e = st[--top];
        if (e < 0 || u[e]) continue;
        u[e] = 1;
        const xn *x = &k->p.x[e];
        if (x->k == X_LOAD && p->slot[x->a].cl) r = 1;
        const int un = x->k == X_UN || x->k == X_CAST || x->k == X_QUANT || x->k == X_BIN || x->k == X_SEL;
        const int ch[3] = {x->k == X_LOAD || x->k == X_RAND ? x->b : un ? x->a : -1, x->k == X_BIN || x->k == X_SEL ? x->b : -1,
                           x->k == X_SEL ? x->c : -1};
        for (int i = 0; i < 3; i++)
            if (ch[i] >= 0 && !u[ch[i]]) st[top++] = ch[i];
    }
    free(u), free(st);
    return r;
}

/* a staging loop's element e as a position (of npos) and a channel (of nch): positions fastest, or for a channels-last
   source runs of 8 channels fastest (32 bytes of a position read together) */
static void split_e(sbuf *b, int cl, int npos, int nch, const char *pos, const char *ch, int ind)
{
    if (!cl) {
        sb(b, "%*sconst int %s = e %% %d, %s = e / %d;\n", ind, "", pos, npos, ch, npos);
        return;
    }
    int cb = nch < 8 ? nch : 8;
    while (nch % cb && cb > 1) cb /= 2;   /* (kq's 24-channel chunk: 12 pairs in runs of 4) */
    if (nch % cb) nwc_fail("conv: %d channels in runs of %d", nch, cb);
    sb(b, "%*sconst int %s = e / %d %% %d, %s = e / %d * %d + e %% %d;\n", ind, "", pos, cb, npos, ch, cb * npos, cb, cb);
}

/* the forward form's input a plain channels-last buffer: staged 4 channels (16 bytes) a load. Its slot, or -1 */
static int cl_plain(const jprog *p, const kern *k)
{
    const xn *x = &k->p.x[k->ga];
    return !k->s2d && x->k == X_LOAD && p->slot[x->a].cl && p->slot[x->a].dt == NT_F32 ? x->a : -1;
}
/* load the 4 channels ch.. at halo position (iz, iy, ix) of the plain input into u, zero outside */
static void cl_load4(sbuf *b, const jprog *p, const kern *k, const dplan *c, int bfree, int ind)
{
    const int s = cl_plain(p, k);
    const long long Ci = (long long)c->Ci, cl = (long long)p->slot[s].cl;
    if (!bfree) {   /* (the f32 kernel's staging: measured a little faster this way) */
        sb(b, "%*sfloat4 u = make_float4(0.f, 0.f, 0.f, 0.f);\n", ind, "");
        sb(b, "%*sif (inb && ch < %lld) {\n", ind, "", Ci);
        sb(b, "%*s    u = __ldg((const float4 *)(b%d + (((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + ch));\n", ind, "", s, (long long)c->X[0],
           (long long)c->X[1], (long long)c->X[2], cl);
        if (c->Ci % 4)   /* the padding: whatever its writer left there */
            sb(b, "%*s    if (ch + 1 >= %lld) u.y = 0.f;\n%*s    if (ch + 2 >= %lld) u.z = 0.f;\n%*s    if (ch + 3 >= %lld) u.w = 0.f;\n", ind, "", Ci, ind,
               "", Ci, ind, "", Ci);
        sb(b, "%*s}\n", ind, "");
        return;
    }
    /* branch free: the load at the position and channel clamped into the buffer, the lanes selected after */
    sb(b, "%*sconst int ok = inb && ch < %lld;\n", ind, "", Ci);
    sb(b, "%*sconst int cz = iz < 0 ? 0 : iz < %lld ? iz : %lld, cy = iy < 0 ? 0 : iy < %lld ? iy : %lld, cx = ix < 0 ? 0 : ix < %lld ? ix : %lld;\n",
       ind, "", (long long)c->X[0], (long long)c->X[0] - 1, (long long)c->X[1], (long long)c->X[1] - 1, (long long)c->X[2], (long long)c->X[2] - 1);
    sb(b, "%*sfloat4 u = __ldg((const float4 *)(b%d + (((n * %lld + cz) * %lld + cy) * %lld + cx) * %lld + (ch < %lld ? ch : %lld)));\n", ind, "", s,
       (long long)c->X[0], (long long)c->X[1], (long long)c->X[2], cl, cl, cl - 4);
    /* the padding past Ci: whatever its writer left there */
    for (int i = 0; i < 4; i++)
        if (i == 0 || c->Ci % 4) sb(b, "%*su.%c = ok && ch + %d < %lld ? u.%c : 0.f;\n", ind, "", "xyzw"[i], i, Ci, "xyzw"[i]);
        else sb(b, "%*su.%c = ok ? u.%c : 0.f;\n", ind, "", "xyzw"[i], "xyzw"[i]);
}

/* what the epilogue can take as known (NWC_EPI_WHOLE=0: nothing, as before): every voxel of a tile inside the output (its extents
   are multiples of the tile's), every channel of a block below Co */
static int epi_known(void)
{
    const char *e = getenv("NWC_EPI_WHOLE");
    return !(e && !atoi(e));
}
/* "the voxel (oz, oy, ox) is inside the output" with the axes that need no test left out; 1 when none does */
static const char *vox_in(char *s, size_t n, const dplan *c)
{
    const int T[3] = {c->TZ, c->TY, c->TX};
    int l = 0;
    s[0] = 0;
    for (int a = 0; a < 3; a++)
        if (!epi_known() || c->TX != 8 || c->O[a] % T[a]) l += snprintf(s + l, n - (size_t)l, "%so%c < %lld", l ? " && " : "", "zyx"[a], (long long)c->O[a]);
    return l ? s : "1";
}
static int chan_whole(const dplan *c) { return epi_known() && c->Cop == c->Co && c->Co % c->BM == 0; }
/* the text of b from at on: "NAME < NUM" for a name starting with co (a channel of the block), its bound met by every one of
   them (chan_whole), is 1 */
static void co_known(sbuf *b, size_t at)
{
    char *w = b->s + at;
    for (const char *q = b->s + at; *q;) {
        const int st = q == b->s || !(q[-1] == '_' || (q[-1] >= '0' && q[-1] <= '9') || ((q[-1] | 32) >= 'a' && (q[-1] | 32) <= 'z'));
        if (st && q[0] == 'c' && q[1] == 'o') {
            const char *e = q + 2;
            while (*e >= '0' && *e <= '9') e++;
            if (!strncmp(e, " < ", 3) && e[3] >= '0' && e[3] <= '9') {
                e += 3;
                while (*e >= '0' && *e <= '9') e++;
                *w++ = '1', q = e;
                continue;
            }
        }
        *w++ = *q++;
    }
    *w = 0, b->n = (size_t)(w - b->s);
}
/* the epilogue text e's loads that depend on the channel alone ("const int tK = v11;" ... "const float tN = bM[tK];", a norm's
   scale and shift): one load a channel of the thread's, made before its voxels (the names lcN_ih, declared into b), not one a value
   - the stores between them kept the compiler from sharing them, and each value waited for its own. NUM of them; the text with
   the names at ih in place of the loads: chan_text */
static int chan_loads(const char *e, int *tn, int *bm, int cap)
{
    int n = 0;
    for (const char *q = e; (q = strstr(q, "const float t")); q++) {
        int N, M, K, len = 0;
        if (sscanf(q, "const float t%d = b%d[t%d];%n", &N, &M, &K, &len) != 3 || !len || n == cap) continue;
        char d[64];
        snprintf(d, sizeof d, "const int t%d = v11;", K);
        if (strstr(e, d)) tn[n] = N, bm[n++] = M;
    }
    return n;
}
static char *chan_text(const char *e, const int *tn, const int *bm, int n, int i, int h)
{
    sbuf o = {0};
    sb(&o, "%s", "");
    for (const char *q = e; *q;) {
        int hit = 0;
        for (int j = 0; j < n && !hit; j++) {
            char d[64];
            const int l = snprintf(d, sizeof d, "const float t%d = b%d[", tn[j], bm[j]);
            if (strncmp(q, d, (size_t)l)) continue;
            sb(&o, "const float t%d = lc%d_%d%d;", tn[j], tn[j], i, h), q = strchr(q, ';') + 1, hit = 1;
        }
        if (!hit) sb(&o, "%c", *q++);
    }
    return o.s;
}

/* statistic i's summand at the variables set before, the output value ev and the group's shift sc, added to acc */
static int idch(char c) { return c == '_' || (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z'); }
static char *stat_text(const kern *k, int root, int ind)
{
    char *s = nwc_cu_sub(k, root, ind), tok[2][64];
    const int e = k->p.x[k->epi].b;   /* (the output's load as emit.c writes it: decoded when stored) */
    const int tl[2] = {nwc_cu_load_text(tok[0], sizeof tok[0], k->p.prog, k->out, e), k->shs1 ? snprintf(tok[1], sizeof tok[1], "b%d[t%d]", k->shs1 - 1, k->shx) : 0};
    sbuf o = {0};
    sb(&o, "%s", "");
    for (const char *q = s; *q;) {
        int hit = 0;
        for (int j = 0; j < 2 && !hit; j++)
            if (tl[j] && !strncmp(q, tok[j], (size_t)tl[j]) && (q == s || !idch(q[-1]))) sb(&o, j ? "sc" : "ev"), q += tl[j], hit = 1;
        if (!hit) sb(&o, "%c", *q++);
    }
    free(s);
    return o.s;
}
static void stat_add(sbuf *b, const kern *k, int i, const char *acc, int ind)
{
    char *o = stat_text(k, k->st[i], ind + 4);
    sb(b, "%*s{\n%s%*s%s += t%d;\n%*s}\n", ind, "", o, ind + 4, "", acc, k->st[i], ind, "");
    free(o);
}
/* Group statistics, the same in every run (no float atomics, whose order varies with the blocks'): each thread sums its values
   of a channel in floats (a variance's x - sc and (x - sc)^2 about sc, its own first value of the channel: nothing cancels when
   the mean is far from the spread; and their count nv), turns them into doubles (sums of x and x^2: stats_fold), adds them up
   with its lanes in a fixed order into its warp's slot of the channel in shared memory (one lane a slot: plain adds, in program
   order; floats where the kernel has plain sums only, doubles with a variance); the block adds its warps' slots in a fixed order
   and those exactly (dc_x128: 128-bit fixed point) into the program's sums (the part slot), with integer atomics, so the
   blocks' order does not matter (stats_flush); a kernel after the conv's turns them into the output's sums (stats_fin): a
   plain sum as it is; a variance's about the group's mean c, which it writes as the shift (the m2 kernel, lower.c, finishes
   sum (x - m)^2 from those).
   Accumulators a < nst the statistics, a = nst a variance's count. The part slot (lower.c): 4 words a sum (dc_xred), then a flag a sum
   (a float: 0, or NaN when a value was not finite), then 2 unused */
static int st_nacc(const kern *k) { return k->nst + (k->shs1 ? 1 : 0); }
static int64_t st_groups(const kern *k, int a) { return a < k->nst ? k->stg[a] : k->shg; }
static int st_nb(const kern *k, int a) { return a < k->nst && k->stnb >> a & 1; }   /* summed over the batch too: one row */
static int64_t st_off(const kern *k, int a)   /* accumulator a's first sum */
{
    int64_t o = 0;
    for (int i = 0; i < a; i++) o += (st_nb(k, i) ? 1 : k->dc[1]) * st_groups(k, i);
    return o;
}
/* replicas of the exact sums (NWC_ST_REP, default 16; 1: one copy): block b adds into copy b % R, the stats_fin kernel adds the
   copies' digit words (exact: the same totals whatever R) - one copy took every block's 128 atomics onto the same 128 words (mega2
   at 512^3: 262144 blocks a conv, 7 % of the step). Copy 0 where it was; copies 1.. after the flags and counter, 8 E floats each */
static int st_rep(void)   /* (read each time: plan_test pins it per test) */
{
    const char *e = getenv("NWC_ST_REP");
    return e && atoi(e) > 0 ? atoi(e) : 16;
}
static int64_t st_xo(const kern *k) { return (9 * st_off(k, st_nacc(k)) + 3) / 2; }   /* (copy 1's first word, in 64-bit words) */
int64_t nwc_conv_part_floats(const kern *k)
{
    const int64_t E = st_off(k, st_nacc(k));
    return st_rep() > 1 ? 2 * st_xo(k) + (st_rep() - 1) * 8 * E : 9 * E + 2;
}
/* the block's copy of the sums (A: the slot's first word) */
/* the statistics epilogue's loop over a thread's rows, r: a block of its own where there is one row. mcc does not unroll
   a loop of one trip that holds another loop (the warps' w), so ql[r] / qh[r] took a variable index and stayed in local
   memory - a 48-byte frame and its stores and copies (sassy: 122 register copies against ptxas's 20) in 13 of mega2
   a4's 370 kernels, every GroupNorm-statistics conv */
static void rfor(sbuf *b, int R)
{
    if (R == 1) sb(b, "        {\n            const int r = 0;\n");
    else sb(b, "        for (int r = 0; r < %d; r++) {\n", R);
}
static void st_copy(sbuf *b, const kern *k)
{
    if (st_rep() > 1)
        sb(b, "        A += blockIdx.x %% %d ? %lldll + (int64_t)(blockIdx.x %% %d - 1) * %lldll : 0ll;\n", st_rep(), (long long)st_xo(k), st_rep(),
           (long long)(4 * st_off(k, st_nacc(k))));
}
static int st_dbl(const kern *k);
/* fwd_store_qx: the warps' float slots fit its staged tile's unused 33rd column (a shared memory footprint as before them: the
   blocks an SM stay) */
static int qx_pad(const kern *k, const dplan *c) { return !st_dbl(k) && (int64_t)c->R * c->TX >= (int64_t)(c->nthr / 32) * st_nacc(k) * c->BM; }
static int st_dbl(const kern *k) { return k->shs1 != 0; }   /* (a variance: its sums of x and x^2 as doubles) */
static const char *st_ty(const kern *k) { return st_dbl(k) ? "double" : "float"; }
static size_t stats_smem(const kern *k, const dplan *c)
{
    return (size_t)(c->nthr / 32) * (size_t)st_nacc(k) * (size_t)c->BM * (st_dbl(k) ? 8 : 4);
}
/* the thread's sums of a channel: sc its first value of the variance's operand (shf), nv its values */
static void shift_decl(sbuf *b, const kern *k, int ind)
{
    if (k->shs1) sb(b, "%*sfloat sc = 0.f, nv = 0.f;\n%*sint hv = 0;\n", ind, "", ind, "");
}
/* NWC_ST_LDHOIST=1: the shift's operand made before "if (!hv)", not in it. It is what the sums after it read again, so made
   where it is reached on every way, its loads dominate theirs and mcc's GVN keeps one (the bias b4[co] of mega2's mxf4 convs:
   two LDGs an element, 60 a thread, where ptxas, hoisting the load out of the branch, has 32). Off by default until timed */
static int st_ldhoist(void)
{
    static int on = -1;
    if (on < 0) on = getenv("NWC_ST_LDHOIST") && atoi(getenv("NWC_ST_LDHOIST")) > 0;
    return on;
}
static void shift_get(sbuf *b, const kern *k, const dplan *c, int ind)
{
    (void)c;
    if (!k->shs1) return;
    char *o = stat_text(k, k->shf, ind + 4);
    if (st_ldhoist())
        sb(b, "%*s{\n%s%*sif (!hv) {\n%*ssc = t%d;\n%*shv = 1;\n%*s}\n%*s}\n%*snv += 1.f;\n", ind, "", o, ind + 4, "", ind + 8, "", k->shf, ind + 8,
           "", ind + 4, "", ind, "", ind, "");
    else
        sb(b, "%*sif (!hv) {\n%s%*ssc = t%d;\n%*shv = 1;\n%*s}\n%*snv += 1.f;\n", ind, "", o, ind + 4, "", k->shf, ind + 4, "", ind, "", ind, "");
    free(o);
}
/* the thread's float sums u[i] of a channel as doubles d[a]: a variance's as sums of x and x^2 (and the count) */
static void stats_fold(sbuf *b, const kern *k, char u[][16], char d[][16], int ind)
{
    int i1 = 0;
    for (int i = 0; i < k->nst; i++)
        if (k->stk[i] == 1) i1 = i;
    for (int i = 0; i < k->nst; i++)
        if (k->stk[i] == 1) sb(b, "%*s%s = (double)nv * sc + %s;\n", ind, "", d[i], u[i]);
        else if (k->stk[i] == 2) sb(b, "%*s%s = ((double)nv * sc + 2.0 * %s) * sc + %s;\n", ind, "", d[i], u[i1], u[i]);
        else sb(b, "%*s%s = %s;\n", ind, "", d[i], u[i]);
    if (k->shs1) sb(b, "%*s%s = nv;\n", ind, "", d[k->nst]);
}
/* a variance's block sums in floats (st_bf, set by the lanes4 sites): each warp's slot of a channel holds its float sums about
   its own shift, its count and that shift; the block merges its warps in order in floats (the shift moved as the lanes' are),
   then makes doubles and 128-bit fixed point once a channel and sum. Doubles in each lane's slots and the warps' adds, 1/64
   rate on a GeForce, were the most of the GN statistics' cost in winding's forward convs at 192^3 (64 x 48: 14.5 ms with
   them, 8.0 without). NWC_ST_BLKF=0: the doubles */
static _Thread_local int st_bf;
static int st_blkf(const kern *k)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_ST_BLKF") && !strcmp(getenv("NWC_ST_BLKF"), "0"));
    return on && k->shs1 != 0;
}
static int st_nslot(const kern *k) { return st_nacc(k) + (st_bf ? 1 : 0); }   /* (st_bf: the shift after the count) */
static _Thread_local int st_stride = 1;   /* (per thread: jit.c build emits side by side)  slot i at ssw[i * st_stride] (fwd_store_qx: 33, in its staged tile's unused column) */
/* a lane's value v of accumulator a (an expression), channel co (an expression: in this block), into its warp's slot */
static void stats_add(sbuf *b, const kern *k, const dplan *c, const char *a, const char *co, const char *v, int ind)
{
    sb(b, "%*sssw[(((threadIdx.x >> 5) * %d + (%s)) * %d + (int)((%s) - (int64_t)cb * %d)) * %d] += (%s)(%s);\n", ind, "", st_nslot(k), a, c->BM, co,
       c->BM, st_stride, st_bf ? "float" : st_ty(k), v);
}
/* a variance's lanes added in floats about one shift before the doubles (the doubles' adds and shuffles a lane, 1/64 rate on
   a GeForce, were a third of the winding encoder's 32 x 32 conv at 192^3). NWC_ST_LANEF=0: the doubles a lane */
static int st_lane_f(void)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_ST_LANEF") && !strcmp(getenv("NWC_ST_LANEF"), "0"));
    return on;
}
/* sites with 4 lanes (t) a channel: float sums s0.. of the channel co, then the doubles, added over the lanes, into the block's sums */
static void stats_lanes4(sbuf *b, const kern *k, const dplan *c)
{
    char u[3][16], d[4][16];
    for (int i = 0; i < 3; i++) snprintf(u[i], sizeof u[i], "s%d", i);
    for (int a = 0; a < 4; a++) snprintf(d[a], sizeof d[a], "d%d", a);
    sb(b, "        %s d0 = 0, d1 = 0, d2 = 0, d3 = 0;\n", st_ty(k));
    if (k->shs1 && st_lane_f()) {   /* a variance: the 4 lanes' float sums about one shift, added in floats, folded once */
        int i1 = -1, i2 = -1;
        for (int i = 0; i < k->nst; i++)
            if (k->stk[i] == 1) i1 = i;
            else if (k->stk[i] == 2) i2 = i;
        /* the shift: the first of the lanes' (in lane order) that has values; each lane's sums moved to it (sc - S: a difference of
           the channel's own values, nothing cancels) */
        sb(b, "        {\n            float S = sc;\n            int hS = hv;\n");
        for (int m = 1; m <= 2; m <<= 1)
            sb(b, "            { const float So = __shfl_xor_sync(0xffffffffu, S, %d); const int ho = __shfl_xor_sync(0xffffffffu, hS, %d);\n"
                  "              if (t & %d ? ho : !hS) S = So, hS = ho; }\n", m, m, m);
        sb(b, "            const float dl = sc - S;\n");
        if (i2 >= 0) sb(b, "            s%d += dl * (2.f * %s + nv * dl);\n", i2, i1 >= 0 ? u[i1] : "0.f");
        if (i1 >= 0) sb(b, "            s%d += nv * dl;\n", i1);
        sb(b, "            sc = S;\n        }\n");
        for (int i = 0; i < k->nst; i++) sb(b, "        s%d += __shfl_xor_sync(0xffffffffu, s%d, 1);\n        s%d += __shfl_xor_sync(0xffffffffu, s%d, 2);\n", i, i, i, i);
        sb(b, "        nv += __shfl_xor_sync(0xffffffffu, nv, 1);\n        nv += __shfl_xor_sync(0xffffffffu, nv, 2);\n");
        if (st_bf) {   /* (the lane's float sums about its shift, its count and the shift: stats_flush merges the warps) */
            for (int a = 0; a <= k->nst + 1; a++) {
                char av[8], v[16];
                snprintf(av, sizeof av, "%d", a);
                snprintf(v, sizeof v, "%s", a < k->nst ? u[a] : a == k->nst ? "nv" : "sc");
                sb(b, "        if (t == 0 && co < %lld)\n", (long long)c->Co);
                stats_add(b, k, c, av, "co", v, 12);
            }
            return;
        }
        stats_fold(b, k, u, d, 8);
        for (int a = 0; a < st_nacc(k); a++) {
            char av[8];
            snprintf(av, sizeof av, "%d", a);
            sb(b, "        if (t == 0 && co < %lld)\n", (long long)c->Co);
            stats_add(b, k, c, av, "co", d[a], 12);
        }
        return;
    }
    stats_fold(b, k, u, d, 8);
    for (int a = 0; a < st_nacc(k); a++) {
        char av[8];
        snprintf(av, sizeof av, "%d", a);
        sb(b, "        d%d += __shfl_xor_sync(0xffffffffu, d%d, 1);\n        d%d += __shfl_xor_sync(0xffffffffu, d%d, 2);\n", a, a, a, a);
        sb(b, "        if (t == 0 && co < %lld)\n", (long long)c->Co);
        stats_add(b, k, c, av, "co", d[a], 12);
    }
}
static void stats_init(sbuf *b, const kern *k, const dplan *c)
{
    const char *ty = st_bf ? "float" : st_ty(k);
    sb(b, "    __syncthreads();\n    %s *const ssw = (%s *)xs;\n", ty, ty);
    sb(b, "    for (int e = threadIdx.x; e < %d; e += %d) ssw[e] = 0;\n    __syncthreads();\n    const int64_t v10 = n;\n", c->nthr / 32 * st_nslot(k) * c->BM,
       c->nthr);
}
static void stats_flush(sbuf *b, const kern *k, const dplan *c)
{
    const int ps = k->part - 1;
    const int64_t E = st_off(k, st_nacc(k));
    const int NA = st_nacc(k), NW = c->nthr / 32;
    if (st_bf) {
        /* a thread a channel: its warps' float slots merged in warp order about the first one's shift that has values, the sums
           then as doubles (stats_fold: of x and x^2, about that shift) and 128-bit fixed point, into xq (after all have read ssw);
           the group's thread adds those as below */
        const int NS = st_nslot(k), R = (c->BM + c->nthr - 1) / c->nthr;
        int i1 = -1, i2 = -1;
        for (int i = 0; i < k->nst; i++)
            if (k->stk[i] == 1) i1 = i;
            else if (k->stk[i] == 2) i2 = i;
        sb(b, "    __syncthreads();\n    {\n        unsigned long long *A = (unsigned long long *)b%d, *const xq = (unsigned long long *)ssw;\n", ps);
        st_copy(b, k);
        sb(b, "        unsigned long long ql[%d][%d], qh[%d][%d];\n", R, NA, R, NA);
        rfor(b, R);
        sb(b, "            const int e = threadIdx.x + r * %d;\n", c->nthr);
        sb(b, "            for (int a = 0; a < %d; a++) ql[r][a] = qh[r][a] = 0ull;\n", NA);
        sb(b, "            if (e < %d && (int64_t)cb * %d + e < %lld) {\n", c->BM, c->BM, (long long)c->Co);
        sb(b, "                float S = 0.f, nv = 0.f;\n                int hS = 0;\n");
        for (int i = 0; i < k->nst; i++) sb(b, "                float s%d = 0.f;\n", i);
        sb(b, "                for (int w = 0; w < %d; w++) {\n", NW);
        sb(b, "                    const float *const q = ssw + w * %d * %d + e;\n", NS, c->BM);
        sb(b, "                    const float nw = q[%d * %d], sw = q[%d * %d];\n", k->nst, c->BM, k->nst + 1, c->BM);
        sb(b, "                    if (nw == 0.f) continue;\n                    if (!hS) S = sw, hS = 1;\n                    const float dl = sw - S;\n");
        {   /* (s2 moved with the warp's own s1, q[i1]) */
            char s1w[32];
            if (i1 >= 0) snprintf(s1w, sizeof s1w, "q[%d * %d]", i1, c->BM);
            else snprintf(s1w, sizeof s1w, "0.f");
            if (i2 >= 0) sb(b, "                    s%d += q[%d * %d] + dl * (2.f * %s + nw * dl);\n", i2, i2, c->BM, s1w);
        }
        for (int i = 0; i < k->nst; i++)
            if (i == i1) sb(b, "                    s%d += q[%d * %d] + nw * dl;\n", i, i, c->BM);
            else if (i != i2) sb(b, "                    s%d += q[%d * %d];\n", i, i, c->BM);
        sb(b, "                    nv += nw;\n                }\n");
        sb(b, "                const float sc = S;\n");
        char u[3][16], d[4][16];
        for (int i = 0; i < 3; i++) snprintf(u[i], sizeof u[i], "s%d", i);
        for (int a = 0; a < 4; a++) snprintf(d[a], sizeof d[a], "d%d", a);
        sb(b, "                double d0 = 0, d1 = 0, d2 = 0, d3 = 0;\n");
        stats_fold(b, k, u, d, 16);
        for (int a = 0; a < NA; a++)
            sb(b, "                dc_x128(d%d, (float *)b%d + %lldll + %s * %lldll + ((int64_t)cb * %d + e) / %lld, &ql[r][%d], &qh[r][%d]);\n", a, ps,
               (long long)(8 * E + st_off(k, a)), st_nb(k, a) ? "0" : "n", (long long)st_groups(k, a), c->BM, (long long)(c->Co / st_groups(k, a)), a, a);
        sb(b, "            }\n        }\n        __syncthreads();\n");
        rfor(b, R);
        sb(b, "            const int e = threadIdx.x + r * %d;\n            if (e < %d)\n", c->nthr, c->BM);
        sb(b, "                for (int a = 0; a < %d; a++) xq[2 * (a * %d + e)] = ql[r][a], xq[2 * (a * %d + e) + 1] = qh[r][a];\n        }\n        __syncthreads();\n",
           NA, c->BM, c->BM);
        for (int a = 0; a < NA; a++) {
            const int64_t G = st_groups(k, a), Cg = c->Co / G;
            sb(b, "        for (int c = threadIdx.x; c < %d; c += %d) {\n", c->BM, c->nthr);
            sb(b, "            const int64_t co = (int64_t)cb * %d + c;\n", c->BM);
            sb(b, "            if (co < %lld && (c == 0 || co %% %lld == 0)) {\n", (long long)c->Co, (long long)Cg);
            sb(b, "                const int64_t gi = co / %lld;\n                unsigned long long lo = 0ull, hi = 0ull;\n", (long long)Cg);
            sb(b, "                for (int e = c; e < %d && (int64_t)cb * %d + e < %lld && ((int64_t)cb * %d + e) / %lld == gi; e++) {\n", c->BM, c->BM,
               (long long)c->Co, c->BM, (long long)Cg);
            sb(b, "                    const unsigned long long l2 = xq[2 * (%d + e)], h2 = xq[2 * (%d + e) + 1];\n", a * c->BM, a * c->BM);
            sb(b, "                    lo += l2;\n                    hi += h2 + (lo < l2 ? 1ull : 0ull);\n                }\n");
            sb(b, "                dc_xred(A + 4 * (%lldll + %s * %lldll + gi), lo, hi);\n            }\n        }\n", (long long)st_off(k, a), st_nb(k, a) ? "0" : "n",
               (long long)G);
        }
        sb(b, "    }\n");
        return;
    }
    if (st_lane_f() && st_stride == 1 && NW >= (st_dbl(k) ? 2 : 4)) {
        /* a thread a channel and accumulator: its warps' slots added and made fixed point side by side (a group's thread doing
           its channels' one after another, doubles at 1/64 rate, was the conv's tail), then over ssw (read by then) as 128-bit
           pairs; the group's thread adds those (integers: exact, in any order) */
        sb(b, "    __syncthreads();\n    {\n        unsigned long long *A = (unsigned long long *)b%d, *const xq = (unsigned long long *)ssw;\n", ps);
        st_copy(b, k);
        sb(b, "        unsigned long long ql[%d], qh[%d];\n", (NA * c->BM + c->nthr - 1) / c->nthr, (NA * c->BM + c->nthr - 1) / c->nthr);
        rfor(b, (NA * c->BM + c->nthr - 1) / c->nthr);
        sb(b, "            const int q = threadIdx.x + r * %d;\n            ql[r] = qh[r] = 0ull;\n", c->nthr);
        sb(b, "            if (q < %d) {\n                const int a = q / %d, e = q %% %d;\n", NA * c->BM, c->BM, c->BM);
        sb(b, "                if ((int64_t)cb * %d + e < %lld) {\n", c->BM, (long long)c->Co);
        sb(b, "                    double v = 0.0;\n                    for (int w = 0; w < %d; w++) v += (double)ssw[(w * %d + a) * %d + e];\n", NW, NA, c->BM);
        /* (each accumulator its own groups: the flag's place as below) */
        sb(b, "                    int64_t fo = 0, ng = 0;\n");
        for (int a = 0; a < NA; a++)
            sb(b, "                    if (a == %d) fo = %lldll + %s * %lldll, ng = %lld;\n", a, (long long)(8 * E + st_off(k, a)), st_nb(k, a) ? "0" : "n",
               (long long)st_groups(k, a), (long long)(c->Co / st_groups(k, a)));
        sb(b, "                    dc_x128(v, (float *)b%d + fo + ((int64_t)cb * %d + e) / ng, &ql[r], &qh[r]);\n", ps, c->BM);
        sb(b, "                }\n            }\n        }\n        __syncthreads();\n");
        rfor(b, (NA * c->BM + c->nthr - 1) / c->nthr);
        sb(b, "            const int q = threadIdx.x + r * %d;\n            if (q < %d) xq[2 * q] = ql[r], xq[2 * q + 1] = qh[r];\n        }\n        __syncthreads();\n",
           c->nthr, NA * c->BM);
        for (int a = 0; a < NA; a++) {
            const int64_t G = st_groups(k, a), Cg = c->Co / G;
            sb(b, "        for (int c = threadIdx.x; c < %d; c += %d) {\n", c->BM, c->nthr);
            sb(b, "            const int64_t co = (int64_t)cb * %d + c;\n", c->BM);
            sb(b, "            if (co < %lld && (c == 0 || co %% %lld == 0)) {\n", (long long)c->Co, (long long)Cg);
            sb(b, "                const int64_t gi = co / %lld;\n                unsigned long long lo = 0ull, hi = 0ull;\n", (long long)Cg);
            sb(b, "                for (int e = c; e < %d && (int64_t)cb * %d + e < %lld && ((int64_t)cb * %d + e) / %lld == gi; e++) {\n", c->BM, c->BM,
               (long long)c->Co, c->BM, (long long)Cg);
            sb(b, "                    const unsigned long long l2 = xq[2 * (%d + e)], h2 = xq[2 * (%d + e) + 1];\n", a * c->BM, a * c->BM);
            sb(b, "                    lo += l2;\n                    hi += h2 + (lo < l2 ? 1ull : 0ull);\n                }\n");
            sb(b, "                dc_xred(A + 4 * (%lldll + %s * %lldll + gi), lo, hi);\n            }\n        }\n", (long long)st_off(k, a), st_nb(k, a) ? "0" : "n",
               (long long)G);
        }
        sb(b, "    }\n");
        return;
    }
    sb(b, "    __syncthreads();\n    {\n        unsigned long long *A = (unsigned long long *)b%d;\n", ps);
    st_copy(b, k);
    for (int a = 0; a < st_nacc(k); a++) {
        const int64_t G = st_groups(k, a), Cg = c->Co / G;
        sb(b, "        for (int c = threadIdx.x; c < %d; c += %d) {\n", c->BM, c->nthr);
        sb(b, "            const int64_t co = (int64_t)cb * %d + c;\n", c->BM);
        sb(b, "            if (co < %lld && (c == 0 || co %% %lld == 0)) {\n", (long long)c->Co, (long long)Cg);
        sb(b, "                const int64_t gi = co / %lld;\n                unsigned long long lo = 0ull, hi = 0ull;\n", (long long)Cg);
        sb(b, "                for (int e = c; e < %d && (int64_t)cb * %d + e < %lld && ((int64_t)cb * %d + e) / %lld == gi; e++) {\n", c->BM, c->BM,
           (long long)c->Co, c->BM, (long long)Cg);
        sb(b, "                    double v = 0.0;\n                    for (int w = 0; w < %d; w++) v += (double)ssw[((w * %d + %d) * %d + e) * %d];\n", c->nthr / 32,
           st_nacc(k), a, c->BM, st_stride);
        sb(b, "                    unsigned long long l2, h2;\n                    dc_x128(v, (float *)b%d + %lldll + %s * %lldll + gi, &l2, &h2);\n", ps,
           (long long)(8 * E + st_off(k, a)), st_nb(k, a) ? "0" : "n", (long long)G);
        sb(b, "                    lo += l2;\n                    hi += h2 + (lo < l2 ? 1ull : 0ull);\n                }\n");
        sb(b, "                dc_xred(A + 4 * (%lldll + %s * %lldll + gi), lo, hi);\n            }\n        }\n", (long long)st_off(k, a), st_nb(k, a) ? "0" : "n",
           (long long)G);
    }
    sb(b, "    }\n");
}
/* the sums out, by a kernel of its own after the conv's (k<i>_f, one block: jit.c plan_gpu): the conv's blocks add theirs and
   go, none waiting for its writes to land as a last block would */
static void stats_fin(sbuf *b, const jprog *p, int ki, const char *name)
{
    const kern *k = &p->k[ki];
    const int ps = k->part - 1, T = 256;
    const int64_t E = st_off(k, st_nacc(k));
    char nm[64];
    if (name) snprintf(nm, sizeof nm, "%s_f", name);
    else snprintf(nm, sizeof nm, "k%d_f", ki);
    const char *k0 = kname;
    kname = nm;
    header(b, p, ki, T, 1);
    kname = k0;
    sb(b, "    const unsigned long long *const A = (const unsigned long long *)b%d;\n", ps);
    sb(b, "#define DC_XG(i) dc_xgetn(A + 4 * (i), %d, %lldll, %lldll)\n", st_rep(), (long long)st_xo(k), (long long)(4 * E));   /* (the copies' sum: st_rep) */
    sb(b, "    const float *const fl = (const float *)b%d + %lldll;\n", ps, (long long)(8 * E));
    int i1 = -1, i2 = -1;
    for (int i = 0; i < k->nst; i++)
        if (k->stk[i] == 1) i1 = i;
        else if (k->stk[i] == 2) i2 = i;
        else
            sb(b, "    for (int e = threadIdx.x; e < %lld; e += %d) b%d[e] += (float)DC_XG(%lldll + e) + fl[%lldll + e];\n",
               (long long)((st_nb(k, i) ? 1 : k->dc[1]) * k->stg[i]), T, k->sts[i], (long long)st_off(k, i), (long long)st_off(k, i));
    if (i1 >= 0) {   /* a variance's: about c, the group's mean as a float (the shift the m2 kernel reads) */
        const long long o1 = st_off(k, i1), o2 = st_off(k, i2), on = st_off(k, k->nst);
        sb(b, "    for (int e = threadIdx.x; e < %lld; e += %d) {\n", (long long)(k->dc[1] * k->shg), T);
        sb(b, "        const double s1 = DC_XG(%lldll + e), s2 = DC_XG(%lldll + e), m = DC_XG(%lldll + e);\n", o1, o2, on);
        sb(b, "        const float f = fl[%lldll + e] + fl[%lldll + e] + fl[%lldll + e], c = m > 0.0 ? (float)(s1 / m) : 0.f;\n", o1, o2, on);
        sb(b, "        b%d[e] = (float)(s1 - m * (double)c) + f;\n", k->sts[i1]);
        sb(b, "        b%d[e] = (float)(s2 - (double)c * (2.0 * s1 - m * (double)c)) + f;\n", k->sts[i2]);
        sb(b, "        b%d[e] = c + f;\n    }\n", k->shs1 - 1);
    }
    sb(b, "#undef DC_XG\n}\n");
}
int nwc_conv_fin(const kern *k) { return k->kind == K_CONV && k->nst && k->part; }

/* the block's voxel tile from t (an int64_t expression): n, z0, y0, x0 */
static void tile_lift(sbuf *b, const dplan *c, const char *t, int ind)   /* (lifted: 32 bits, the counts' magic) */
{
    sb(b, "%*sunsigned bt = (unsigned)(%s);\n", ind, "", t);
    sb(b, "%*sconst int x0 = (int)%s * %d; bt = %s;\n", ind, "", cq("bt", c->nt[2], 1), c->TX, cq("bt", c->nt[2], 0));
    sb(b, "%*sconst int y0 = (int)%s * %d; bt = %s;\n", ind, "", cq("bt", c->nt[1], 1), c->TY, cq("bt", c->nt[1], 0));
    sb(b, "%*sconst int z0 = (int)%s * %d; bt = %s;\n", ind, "", cq("bt", c->nt[0], 1), c->TZ, cq("bt", c->nt[0], 0));
    sb(b, "%*sconst int64_t n = bt;\n", ind, "");
}
static void tile_of(sbuf *b, const dplan *c, const char *t)
{
    if (clift && c->ntile < (1ll << 31)) {
        tile_lift(b, c, t, 4);
        return;
    }
    sb(b, c->ntile < (1ll << 31) ? "    unsigned bt = (unsigned)(%s);\n" : "    int64_t bt = %s;\n", t);   /* (as wg_tile) */
    sb(b, "    const int x0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", (long long)c->nt[2], c->TX, (long long)c->nt[2]);
    sb(b, "    const int y0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", (long long)c->nt[1], c->TY, (long long)c->nt[1]);
    sb(b, "    const int z0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", (long long)c->nt[0], c->TZ, (long long)c->nt[0]);
    sb(b, "    const int64_t n = bt;\n");
}

/* act: the block's tile meets an active block of the mask (nt_sparse_begin; always without one). An inactive tile skips its
   sums (0) and runs only the epilogue: its output is multiplied by the mask's 0 after */
static void mask_act(sbuf *b, const kern *k, const dplan *c)
{
    if (!k->msk) {
        sb(b, "    const int act = 1;\n");
        return;
    }
    const int ext[3] = {c->TZ, c->TY, c->TX};
    static const char *const nm[3] = {"z", "y", "x"};
    sb(b, "    int act = 0;\n    {\n");
    for (int a = 0; a < 3; a++)
        sb(b, "        const int l%s = %s0 / %lld, h%s = (%s0 + %d - 1 < %lld ? %s0 + %d - 1 : %lld) / %lld;\n", nm[a], nm[a], (long long)k->mblk[a], nm[a],
           nm[a], ext[a], (long long)c->O[a], nm[a], ext[a], (long long)c->O[a] - 1, (long long)k->mblk[a]);
    sb(b, "        for (int bz = lz; bz <= hz && bz < %lld; bz++)\n            for (int by = ly; by <= hy && by < %lld; by++)\n"
          "                for (int bx = lx; bx <= hx && bx < %lld; bx++) act |= b%d[((n * %lldll + bz) * %lld + by) * %lld + bx] != 0.f;\n    }\n",
       (long long)k->mnb[0], (long long)k->mnb[1], (long long)k->mnb[2], k->msk - 1, (long long)k->mnb[0], (long long)k->mnb[1], (long long)k->mnb[2]);
}

static void emit_pack(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int64_t total = pack_elems(c);
    const int KH = (int)c->K[1], KW = (int)c->K[2];
    if (total > p->slot[k->out].numel)   /* (nwc_conv_wsize sized it for every layout the conv may take) */
        nwc_fail("conv pack: %lld elements, its buffer %lld (layout %d)", (long long)total, (long long)p->slot[k->out].numel, k->wino);
    header(b, p, ki, 256, 1);
    sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) {\n", (long long)total);
    if (c->tk) {   /* (taps in K: fragments [m tile][K step of 16 taps][lane][4], channel 0) */
        sb(b, "        if (e >= %lldll) break;\n", (long long)(c->Cop / 16 * 2 * 128));
        sb(b, "        const int r = (int)(e & 3), l = (int)(e >> 2 & 31);\n");
        sb(b, "        const int64_t f = e >> 7, ks = f & 1, mt = f >> 1;\n");
        sb(b, "        const int64_t co = mt * 16 + (l >> 2) + (r & 1) * 8, tk = ks * 16 + 2 * (l & 3) + (r >> 1) * 8;\n");
        sb(b, "        float lo = 0.0f, hi = 0.0f;\n");
        sb(b, "        if (co < %lld) {\n            const int64_t v0 = co, v1 = 0;\n", (long long)c->Co);
        for (int h = 0; h < 2; h++) {
            sb(b, "            if (tk + %d < %d) {\n", h, c->T);
            sb(b, "                const int64_t tap = tk + %d, v2 = tap / %d, v3 = tap / %d %% %d, v4 = tap %% %d;\n", h, KH * KW, KW, KH, KW);
            value(b, k, k->root, h ? "hi" : "lo", 16);
            sb(b, "            }\n");
        }
        sb(b, "        }\n        b%d[e] = (int32_t)dc_pk(lo, hi);\n    }\n", k->out);
        for (int i = 0; i < k->nst; i++)
            sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
               (long long)p->slot[k->sts[i]].numel, k->sts[i]);
        sb(b, "}\n");
        return;
    }
    if (c->kq) {   /* (fragments [m tile][chunk][K step][lane][4]; step s's K half h the 8-channel group 2 s + h of the chunk's taps x groups) */
        const int NGR = c->CK / 8, NG = c->T * NGR;
        const int64_t STOT = c->Cip / c->CK * c->NS;
        sb(b, "        const int r = (int)(e & 3), l = (int)(e >> 2 & 31);\n");
        sb(b, "        const int64_t f = e >> 7, sa = f %% %lld, mt = f / %lld, ch = sa / %d, q = sa %% %d * 2 + (r >> 1);\n", (long long)STOT, (long long)STOT,
           c->NS, c->NS);
        sb(b, "        const int64_t co = mt * 16 + (l >> 2) + (r & 1) * 8, tap = q / %d, ci = ch * %d + q %% %d * 8 + 2 * (l & 3);\n", NGR, c->CK, NGR);
        sb(b, "        float lo = 0.0f, hi = 0.0f;\n");
        sb(b, "        if (co < %lld && q < %d) {\n", (long long)c->Co, NG);
        sb(b, "            const int64_t v0 = co, v2 = tap / %d, v3 = tap / %d %% %d, v4 = tap %% %d;\n", KH * KW, KW, KH, KW);
        for (int h = 0; h < 2; h++) {
            sb(b, "            {\n                const int64_t v1 = ci + %d;\n", h);
            value(b, k, k->root, h ? "hi" : "lo", 16);
            sb(b, "            }\n");
        }
        sb(b, "        }\n        b%d[e] = (int32_t)dc_pk(lo, hi);\n    }\n", k->out);
        for (int i = 0; i < k->nst; i++)
            sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
               (long long)p->slot[k->sts[i]].numel, k->sts[i]);
        sb(b, "}\n");
        return;
    }
    if (c->bf) {
        const int64_t KC = c->Cip / 16;
        sb(b, "        const int r = (int)(e & 3), l = (int)(e >> 2 & 31);\n");
        sb(b, "        const int64_t f = e >> 7, kc = f %% %lld, tap = f / %lld %% %d, mt = f / %lld;\n", (long long)KC, (long long)KC, c->T,
           (long long)(KC * c->T));
        sb(b, "        const int64_t co = mt * 16 + (l >> 2) + (r & 1) * 8, ci = kc * 16 + 2 * (l & 3) + (r >> 1) * 8;\n");
    } else {
        sb(b, "        const int64_t j = e %% %d, tap = e / %d %% %d, ci = e / %d %% %lld, co = e / %lld * %d + j;\n", c->BM, c->BM, c->T,
           c->BM * c->T, (long long)c->Cip, (long long)(c->BM * c->T * c->Cip), c->BM);
    }
    sb(b, "        float lo = 0.0f, hi = 0.0f;\n");
    sb(b, "        if (co < %lld) {\n", (long long)c->Co);
    sb(b, "            const int64_t v0 = co, v2 = tap / %d, v3 = tap / %d %% %d, v4 = tap %% %d;\n", KH * KW, KW, KH, KW);
    sb(b, "            if (ci < %lld) {\n                const int64_t v1 = ci;\n", (long long)c->Ci);
    value(b, k, k->root, "lo", 16);
    sb(b, "            }\n");
    if (c->bf) {
        sb(b, "            if (ci + 1 < %lld) {\n                const int64_t v1 = ci + 1;\n", (long long)c->Ci);
        value(b, k, k->root, "hi", 16);
        sb(b, "            }\n");
    }
    sb(b, "        }\n");
    if (c->bf) sb(b, "        b%d[e] = (int32_t)dc_pk(lo, hi);\n", k->out);
    else sb(b, "        b%d[e] = lo;\n", k->out);
    sb(b, "    }\n");
    for (int i = 0; i < k->nst; i++)   /* the sums the conv adds its group statistics into */
        sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
           (long long)p->slot[k->sts[i]].numel, k->sts[i]);
    sb(b, "}\n");
}

/* sp: the weights (2:4 along the input channels, nt_sparse24) compressed into m16n8k32 sparse A fragments: a thread a lane of a
   (16-row tile, tap, 32-channel chunk). Register q: row g + 8 (q & 1), 4-channel group t + 4 (q >> 1), its two nonzeros (bf16,
   the lower index low); the metadata word after all fragments: the groups 4 (t & 1) .. + 3 of row g in nibbles 0..3, of row
   g + 8 in 4..7, each nibble the two indices (low: the lower). A group with fewer than 2 nonzeros names zeros too */
static void emit_pack_sp(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KH = (int)c->K[1], KW = (int)c->K[2];
    const int64_t KC = c->Cip / 32, nf = c->Cop / 16 * c->T * KC;
    header(b, p, ki, 256, 1);
    sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) {\n", (long long)nf * 32);
    sb(b, "        const int l = (int)(e & 31), g = l >> 2, t = l & 3;\n");
    sb(b, "        const int64_t f = e >> 5, kc = f %% %lld, tap = f / %lld %% %d, mt = f / %lld;\n", (long long)KC, (long long)KC, c->T,
       (long long)(KC * c->T));
    sb(b, "        uint32_t A[4], meta = 0;\n");
    sb(b, "        for (int q = 0; q < 12; q++) {\n");
    sb(b, "            const int row = q < 4 ? g + 8 * (q & 1) : g + 8 * ((q - 4) >> 2), gr = q < 4 ? t + 4 * (q >> 1) : 4 * (t & 1) + ((q - 4) & 3);\n");
    sb(b, "            const int64_t co = mt * 16 + row;\n            float w[4];\n");
    sb(b, "            for (int j = 0; j < 4; j++) {\n                float x = 0.0f;\n                const int64_t ci = kc * 32 + gr * 4 + j;\n");
    sb(b, "                if (co < %lld && ci < %lld) {\n", (long long)c->Co, (long long)c->Ci);
    sb(b, "                    const int64_t v0 = co, v1 = ci, v2 = tap / %d, v3 = tap / %d %% %d, v4 = tap %% %d;\n", KH * KW, KW, KH, KW);
    value(b, k, k->root, "x", 20);
    sb(b, "                }\n                w[j] = x;\n            }\n");
    sb(b, "            int i0 = -1, i1 = -1;\n");
    sb(b, "            for (int j = 0; j < 4; j++)\n                if (w[j] != 0.0f) { if (i0 < 0) i0 = j; else if (i1 < 0) i1 = j; }\n");
    sb(b, "            if (i0 < 0) i0 = 0, i1 = 1;\n            else if (i1 < 0) { if (i0 == 3) i0 = 2, i1 = 3; else i1 = i0 + 1; }\n");
    sb(b, "            if (q < 4) A[q] = dc_pk(w[i0], w[i1]);\n            else meta |= (uint32_t)(i0 | i1 << 2) << (4 * (q - 4));\n        }\n");
    sb(b, "        ((uint4 *)b%d)[e] = make_uint4(A[0], A[1], A[2], A[3]);\n", k->out);
    sb(b, "        ((uint32_t *)b%d)[%lldll + e] = meta;\n    }\n", k->out, (long long)nf * 128);
    for (int i = 0; i < k->nst; i++)
        sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
           (long long)p->slot[k->sts[i]].numel, k->sts[i]);
    sb(b, "}\n");
}

/* Winograd: U = G g G^T per (co, ci) and transform point xi = (a, b, c) (G rows 1 0 0 | .5 .5 .5 | .5 -.5 .5 | 0 0 1), negated
   at c = 3 (the conv's x fold, emit_fwd_wino), bf16 pairs in the m16n8k16 A fragment order of emit_pack with the 64 points as
   taps, channels padded (Copw, Cipw) so any of the conv's BM, CK fit */
static void emit_pack_wino(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int64_t KC = c->Cipw / 16;
    /* a thread a lane word (co, ci and ci + 1) of a (16-row tile, z tap, 16-channel chunk): the 9 y, x taps of each channel
       loaded once, U = G g G^T separably, its 16 points stored (each a coalesced row of 128 words); was a thread a point,
       summing all 27 taps (10x its floor) */
    header(b, p, ki, 256, 1);
    sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) {\n", (long long)(pack_elems(c) / 16));
    sb(b, "        const int r = (int)(e & 3), l = (int)(e >> 2 & 31);\n");
    sb(b, "        const int64_t f = e >> 7, kc = f %% %lld, wz = f / %lld %% 3, mt = f / %lld;\n", (long long)KC, (long long)KC, (long long)(KC * 3));
    sb(b, "        const int64_t co = mt * 16 + (l >> 2) + (r & 1) * 8, ci = kc * 16 + 2 * (l & 3) + (r >> 1) * 8;\n");
    sb(b, "        float g[2][9];\n");
    for (int h = 0; h < 2; h++)
        for (int q = 0; q < 9; q++) {
            sb(b, "        g[%d][%d] = 0.0f;\n        if (co < %lld && ci + %d < %lld) {\n", h, q, (long long)c->Co, h, (long long)c->Ci);
            sb(b, "            const int64_t v0 = co, v1 = ci + %d, v2 = wz, v3 = %d, v4 = %d;\n            float x;\n", h, q / 3, q % 3);
            value(b, k, k->root, "x", 12);
            sb(b, "            g[%d][%d] = x;\n        }\n", h, q);
        }
    sb(b, "        float u[2][16];\n");
    sb(b, "        for (int h = 0; h < 2; h++) {\n");
    sb(b, "            float t[4][3];\n");
    sb(b, "            for (int x = 0; x < 3; x++) {\n");
    sb(b, "                const float a = g[h][x], bb = g[h][3 + x], cc = g[h][6 + x];\n");
    sb(b, "                t[0][x] = a, t[1][x] = 0.5f * (a + bb + cc), t[2][x] = 0.5f * (a - bb + cc), t[3][x] = cc;\n            }\n");
    sb(b, "            for (int y = 0; y < 4; y++) {\n");
    sb(b, "                const float a = t[y][0], bb = t[y][1], cc = t[y][2];\n");
    sb(b, "                u[h][4 * y] = a, u[h][4 * y + 1] = 0.5f * (a + bb + cc), u[h][4 * y + 2] = 0.5f * (a - bb + cc), u[h][4 * y + 3] = -cc;\n");
    sb(b, "            }\n        }\n");
    sb(b, "        int32_t *const o = b%d + ((mt * %d + wz * 16) * %lld + kc) * 128 + (e & 127);\n", k->out, c->T, (long long)KC);
    sb(b, "        for (int j = 0; j < 16; j++) o[(int64_t)j * %lld] = (int32_t)%s(u[0][j], u[1][j]);\n    }\n", (long long)(KC * 128), k->whf ? "dc_ph" : "dc_pk");
    for (int i = 0; i < k->nst; i++)
        sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
           (long long)p->slot[k->sts[i]].numel, k->sts[i]);
    sb(b, "}\n");
}

/* mx: the weights rounded to e4m3 with one scale per row (output channel) and 32 input channels of a tap, in m16n8k32 A fragment
   order: a thread a row of a (16-row tile, tap, 32-channel chunk); its values, their scale, then each code into its lane's
   register byte (row g / g + 8: words 0 / 1, K 16.. words 2 / 3, K 4t.. 4t + 3 lane 4g + t) and the scale into lane 4g (+1) */
static void emit_pack_mx4(sbuf *b, const jprog *p, int ki, const dplan *c);
static void emit_pack_mx(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    if (c->mx == 2) {
        emit_pack_mx4(b, p, ki, c);
        return;
    }
    const kern *k = &p->k[ki];
    const int KH = (int)c->K[1], KW = (int)c->K[2];
    const int64_t KC = c->Cip / 32, nf = c->Cop / 16 * c->T * KC, rows = c->Cop * c->T * KC;
    header(b, p, ki, 256, 1);
    sb(b, "    uint8_t *const wb = (uint8_t *)b%d;\n    uint32_t *const ws = (uint32_t *)b%d + %lldll;\n", k->out, k->out, (long long)nf * 128);
    sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) {\n", (long long)rows);
    sb(b, "        const int r = (int)(e & 15);\n        const int64_t f = e >> 4, kc = f %% %lld, tap = f / %lld %% %d, mt = f / %lld;\n",
       (long long)KC, (long long)KC, c->T, (long long)(KC * c->T));
    sb(b, "        const int64_t co = mt * 16 + r;\n        float w[32];\n        uint32_t am = 0;\n");
    sb(b, "        for (int j = 0; j < 32; j++) {\n            float x = 0.0f;\n            const int64_t ci = kc * 32 + j;\n");
    sb(b, "            if (co < %lld && ci < %lld) {\n", (long long)c->Co, (long long)c->Ci);
    sb(b, "                const int64_t v0 = co, v1 = ci, v2 = tap / %d, v3 = tap / %d %% %d, v4 = tap %% %d;\n", KH * KW, KW, KH, KW);
    value(b, k, k->root, "x", 16);
    sb(b, "            }\n            w[j] = nwc_mx_ftz(x);\n            am = (nwc_bits(w[j]) & 0x7fffffffu) > am ? nwc_bits(w[j]) & 0x7fffffffu : am;\n        }\n");
    sb(b, "        const int qe = nwc_mx_e(am, 0), g = r & 7, h = r >> 3;\n        const float m = nwc_float((uint32_t)(127 - qe) << 23);\n");
    sb(b, "        for (int j = 0; j < 32; j++) wb[((f * 32 + 4 * g + (j & 15) / 4) * 4 + (j >> 4) * 2 + h) * 4 + (j & 3)] = (uint8_t)nwc_enc_e4m3(%sw[j] * m%s);\n", Q8A, Q8B);
    sb(b, "        ws[f * 32 + 4 * g + h] = (uint32_t)(qe + 127);\n        if (!h) ws[f * 32 + 4 * g + 2] = ws[f * 32 + 4 * g + 3] = 0;\n    }\n");
    for (int i = 0; i < k->nst; i++)
        sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
           (long long)p->slot[k->sts[i]].numel, k->sts[i]);
    sb(b, "}\n");
}

/* mx 2: the weights rounded to e2m1 with one scale per row and 32 input channels of a tap, in m16n8k64 A fragment order: a
   thread a row of a (16-row tile, tap, 64-channel chunk); code j (K) of row g / g + 8 in register (j >> 5) 2 + h, lane
   4 g + (j & 31) / 8, nibble j & 7 (element 2i the low one); the two scales (bytes 0, 1) into lane 4 g (+1). tp: a (tile, tap
   pair u, 32-channel chunk), K j of tap 2 u + j / 32 (zero past the taps), channel 32 kc + j % 32: the same blocks, the same codes */
static void emit_pack_mx4(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KH = (int)c->K[1], KW = (int)c->K[2];
    const int64_t KC = c->Cip / c->CK, nf = c->Cop / 16 * c->TU * KC, rows = c->Cop * c->TU * KC;
    header(b, p, ki, 256, 1);
    sb(b, "    uint8_t *const wb = (uint8_t *)b%d;\n    uint32_t *const ws = (uint32_t *)b%d + %lldll;\n", k->out, k->out, (long long)nf * 128);
    sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) {\n", (long long)rows);
    sb(b, "        const int r = (int)(e & 15);\n        const int64_t f = e >> 4, kc = f %% %lld, tu = f / %lld %% %d, mt = f / %lld;\n",
       (long long)KC, (long long)KC, c->TU, (long long)(KC * c->TU));
    sb(b, "        const int64_t co = mt * 16 + r;\n        float w[64];\n        uint32_t am0 = 0, am1 = 0;\n");
    sb(b, "        for (int j = 0; j < 64; j++) {\n            float x = 0.0f;\n");
    if (c->tp) sb(b, "            const int64_t tap = 2 * tu + (j >> 5), ci = kc * 32 + (j & 31);\n");
    else sb(b, "            const int64_t tap = tu, ci = kc * 64 + j;\n");
    sb(b, "            if (co < %lld && ci < %lld && tap < %d) {\n", (long long)c->Co, (long long)c->Ci, c->T);
    sb(b, "                const int64_t v0 = co, v1 = ci, v2 = tap / %d, v3 = tap / %d %% %d, v4 = tap %% %d;\n", KH * KW, KW, KH, KW);
    value(b, k, k->root, "x", 16);
    sb(b, "            }\n            w[j] = nwc_mx_ftz(x);\n            const uint32_t a = nwc_bits(w[j]) & 0x7fffffffu;\n");
    sb(b, "            if (j < 32) am0 = a > am0 ? a : am0;\n            else am1 = a > am1 ? a : am1;\n        }\n");
    sb(b, "        const int q0 = nwc_mx_e(am0, 1), q1 = nwc_mx_e(am1, 1), g = r & 7, h = r >> 3;\n");
    sb(b, "        const float m0 = nwc_float((uint32_t)(127 - q0) << 23), m1 = nwc_float((uint32_t)(127 - q1) << 23);\n");
    sb(b, "        for (int j = 0; j < 64; j += 2) {\n            const float m = j < 32 ? m0 : m1;\n");
    sb(b, "            wb[((f * 32 + 4 * g + (j & 31) / 8) * 4 + (j >> 5) * 2 + h) * 4 + (j & 7) / 2] = (uint8_t)(nwc_e2m1(w[j] * m) | nwc_e2m1(w[j + 1] * m) << 4);\n");
    sb(b, "        }\n        ws[f * 32 + 4 * g + h] = (uint32_t)(q0 + 127) | (uint32_t)(q1 + 127) << 8;\n");
    sb(b, "        if (!h) ws[f * 32 + 4 * g + 2] = ws[f * 32 + 4 * g + 3] = 0;\n    }\n");
    for (int i = 0; i < k->nst; i++)
        sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
           (long long)p->slot[k->sts[i]].numel, k->sts[i]);
    sb(b, "}\n");
}

/* mx sp: the weights compressed into sparse block-scaled A fragments, a thread a row of a (16-row tile, unit u, 64-channel
   chunk): e4m3 (mx 1, 2:4, groups of 4): K j channel 64 kc + j at tap u, one scale for all 64; e2m1 (mx 2, pair-wise 4:8,
   groups of 8 kept by pairs): K j < 128 at tap 2 u + j / 64 (zero past the taps), channel 64 kc + j % 64, a scale every 32
   (byte j / 32 of the word). Group q of row g + 8 h: its two kept units (elements; pairs, the lower element low) in bytes
   2 (q & 1), + 1 of register 2 (q >> 3) + h of lane 4 g + (q & 7) / 2; its two indices (the lower low) in nibble q & 7 of the
   metadata word of lane 4 g + h + 2 (q >> 3) (after the scales). A group with fewer than two nonzero units names zeros too */
static void emit_pack_mxsp(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KH = (int)c->K[1], KW = (int)c->K[2], f4 = c->mx == 2, K = f4 ? 128 : 64;
    const int64_t KC = c->Cip / 64, nf = c->Cop / 16 * c->TU * KC, rows = c->Cop * c->TU * KC;
    header(b, p, ki, 256, 1);
    sb(b, "    uint8_t *const wb = (uint8_t *)b%d;\n    uint32_t *const ws = (uint32_t *)b%d + %lldll, *const wm = ws + %lldll;\n", k->out, k->out,
       (long long)nf * 128, (long long)nf * 32);
    sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) {\n", (long long)rows);
    sb(b, "        const int r = (int)(e & 15);\n        const int64_t f = e >> 4, kc = f %% %lld, u = f / %lld %% %d, mt = f / %lld;\n",
       (long long)KC, (long long)KC, c->TU, (long long)(KC * c->TU));
    sb(b, "        const int64_t co = mt * 16 + r;\n        float w[%d];\n        uint32_t am[4] = {0, 0, 0, 0};\n", K);
    sb(b, "        for (int j = 0; j < %d; j++) {\n            float x = 0.0f;\n", K);
    if (f4) sb(b, "            const int64_t tap = 2 * u + (j >> 6), ci = kc * 64 + (j & 63);\n");
    else sb(b, "            const int64_t tap = u, ci = kc * 64 + j;\n");
    sb(b, "            if (co < %lld && ci < %lld && tap < %d) {\n", (long long)c->Co, (long long)c->Ci, c->T);
    sb(b, "                const int64_t v0 = co, v1 = ci, v2 = tap / %d, v3 = tap / %d %% %d, v4 = tap %% %d;\n", KH * KW, KW, KH, KW);
    value(b, k, k->root, "x", 16);
    sb(b, "            }\n            w[j] = nwc_mx_ftz(x);\n            const uint32_t a = nwc_bits(w[j]) & 0x7fffffffu;\n");
    sb(b, "            am[%s] = a > am[%s] ? a : am[%s];\n        }\n", f4 ? "j >> 5" : "0", f4 ? "j >> 5" : "0", f4 ? "j >> 5" : "0");
    sb(b, "        const int g = r & 7, h = r >> 3;\n        int qe[4];\n        float m[4];\n");
    sb(b, "        for (int i = 0; i < %d; i++) qe[i] = nwc_mx_e(am[i], %d), m[i] = nwc_float((uint32_t)(127 - qe[i]) << 23);\n", f4 ? 4 : 1, f4);
    sb(b, "        uint32_t me[2] = {0, 0};\n");
    sb(b, "        for (int q = 0; q < 16; q++) {\n            int i0 = -1, i1 = -1;\n");
    sb(b, "            for (int j = 0; j < 4; j++)\n                if (%s) { if (i0 < 0) i0 = j; else if (i1 < 0) i1 = j; }\n",
       f4 ? "w[q * 8 + 2 * j] != 0.0f || w[q * 8 + 2 * j + 1] != 0.0f" : "w[q * 4 + j] != 0.0f");
    sb(b, "            if (i0 < 0) i0 = 0, i1 = 1;\n            else if (i1 < 0) { if (i0 == 3) i0 = 2, i1 = 3; else i1 = i0 + 1; }\n");
    sb(b, "            uint8_t *const o = wb + ((f * 32 + 4 * g + (q & 7) / 2) * 4 + (q >> 3) * 2 + h) * 4 + 2 * (q & 1);\n");
    if (f4) {
        sb(b, "            const float s = m[q >> 2];\n");
        sb(b, "            o[0] = (uint8_t)(nwc_e2m1(w[q * 8 + 2 * i0] * s) | nwc_e2m1(w[q * 8 + 2 * i0 + 1] * s) << 4);\n");
        sb(b, "            o[1] = (uint8_t)(nwc_e2m1(w[q * 8 + 2 * i1] * s) | nwc_e2m1(w[q * 8 + 2 * i1 + 1] * s) << 4);\n");
    } else {
        sb(b, "            o[0] = (uint8_t)nwc_enc_e4m3(%sw[q * 4 + i0] * m[0]%s);\n", Q8A, Q8B);
        sb(b, "            o[1] = (uint8_t)nwc_enc_e4m3(%sw[q * 4 + i1] * m[0]%s);\n", Q8A, Q8B);
    }
    sb(b, "            me[q >> 3] |= (uint32_t)(i0 | i1 << 2) << (4 * (q & 7));\n        }\n");
    sb(b, "        wm[f * 32 + 4 * g + h] = me[0], wm[f * 32 + 4 * g + h + 2] = me[1];\n");
    if (f4) sb(b, "        ws[f * 32 + 4 * g + h] = (uint32_t)(qe[0] + 127) | (uint32_t)(qe[1] + 127) << 8 | (uint32_t)(qe[2] + 127) << 16 | (uint32_t)(qe[3] + 127) << 24;\n");
    else sb(b, "        ws[f * 32 + 4 * g + h] = (uint32_t)(qe[0] + 127);\n");
    sb(b, "        if (!h) ws[f * 32 + 4 * g + 2] = ws[f * 32 + 4 * g + 3] = 0;\n    }\n");
    for (int i = 0; i < k->nst; i++)
        sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
           (long long)p->slot[k->sts[i]].numel, k->sts[i]);
    sb(b, "}\n");
}

/* staging the forward form's input chunk: q a halo position (pz, py, px), the channel(s) c0 + ... */
static void halo_pos(sbuf *b, const dplan *c, const char *q, int ind)
{
    if (c->S[2] > 1)   /* (the row's even positions, then its odd: dplan PXE) */
        sb(b, "%*sconst int qx = %s %% %d, px = qx < %d ? 2 * qx : 2 * (qx - %d) + 1, py = %s / %d %% %d, pz = %s / %d;\n", ind, "", q, c->PX, c->PXE, c->PXE, q,
           c->PX, c->PY, q, c->PX * c->PY);
    else sb(b, "%*sconst int px = %s %% %d, py = %s / %d %% %d, pz = %s / %d;\n", ind, "", q, c->PX, q, c->PX, c->PY, q, c->PX * c->PY);
    if (c->str)
        sb(b, "%*sconst int iz = %d * z0 + pz - %d, iy = %d * y0 + py - %d, ix = %d * x0 + px - %d;\n", ind, "", c->S[0], (int)c->P[0], c->S[1], (int)c->P[1],
           c->S[2], (int)c->P[2]);
    else sb(b, "%*sconst int iz = z0 + pz - %d, iy = y0 + py - %d, ix = x0 + px - %d;\n", ind, "", (int)c->P[0], (int)c->P[1], (int)c->P[2]);
    sb(b, "%*sconst int inb = iz >= 0 && iz < %lld && iy >= 0 && iy < %lld && ix >= 0 && ix < %lld;\n", ind, "", (long long)c->X[0],
       (long long)c->X[1], (long long)c->X[2]);
}

/* the forward form's output in a stored format (NWC_ACT, kern qo): a lane holds channels g, g + 8 of each 16-row tile for the
   voxels 2t, 2t + 1 of each 8-voxel row, so a block's scale is the shuffled maximum over the 8 lanes g of a t (its tiles in the
   lane's registers, plan_ok); then each value is rounded (mxq.inc, stochastically keyed by its row-major index under a seed),
   its code stored (e2m1: the pair's other nibble from lane g ^ 1), and the accumulator replaced by the stored value for the
   group statistics after. kern qx (a data gradient's elementwise reader the format stores, lower.c dg_epi; or a forward
   conv's bias / mask / ReLU, fq_conv): the value stored is that expression of the accumulator ev at v10..v14 (n, co, z, y, x;
   clamped into the output), and the accumulator becomes it, unrounded (the statistics after: its channel sums). o: the slot
   (the output, or kern q2's), qo its format */
/* (qxe: the expression of the accumulator stored, +1, 0 the accumulator; wb: the accumulator becomes the stored value, rounded.
   The output's store passes kern qx and !qx; a further output's (kern q2) after a rounded bf16 output (NWC_STORE_BF16 with an
   epilogue map) its own q2x of that map's value - it was qx again, and the second call redeclared cw: mcc refused wsmb's fp8 up-res) */
static void fwd_store_q(sbuf *b, const jprog *p, const kern *k, const dplan *c, int o, int qo, int qxe, int wb)
{
    const jslot *q = &p->slot[o];
    const int f4 = qo == ST_MX4, bf = qo == ST_BF16;
    const long long cl = (long long)q->cl, bw = q->cl ? nwc_slot_bw(q) : 32, so = nwc_slot_so(q), Co = (long long)c->Co, Cop = (long long)c->Cop;   /* (a row-major bf16 buffer: no blocks) */
    const long long O0 = (long long)c->O[0], O1 = (long long)c->O[1], O2 = (long long)c->O[2];
    const unsigned long long seed = (unsigned long long)k->qseed;
    const char *qf = f4 ? "e2m1" : "e4m3";
    /* a phase (kern dph) stores at S o + R of the full output */
    const long long F0 = k->dph[0] ? (long long)k->dph[6] : O0, F1 = k->dph[0] ? (long long)k->dph[7] : O1, F2 = k->dph[0] ? (long long)k->dph[8] : O2;
    char c3[3][64];
    for (int i = 0; i < 3; i++)
        if (k->dph[0]) snprintf(c3[i], sizeof c3[i], "(int64_t)o%c * %lld + %lld", "zyx"[i], (long long)k->dph[i], (long long)k->dph[3 + i]);
        else snprintf(c3[i], sizeof c3[i], "(int64_t)o%c", "zyx"[i]);
    sb(b, "    {\n    const int64_t cw = (int64_t)cb * %d + wm * %d;\n", c->BM, c->MT * 16);
    /* (a row-major bf16 output: a lane's two voxels 2t, 2t + 1 of a row are adjacent, so their values are stored as one 32-bit
       word at the even voxel - the 16-bit stores took twice the instructions, each with its own 64-bit index, and half
       filled every sector: S2's 32 x 32 data gradient at 68x512^2 x2.7 its floor where the same conv storing e2m1 was x1.9.
       Needs an even row, no phase. NWC_BF_PAIR=0: not) */
    const char *bpe = getenv("NWC_BF_PAIR");
    const int pair = bf && !cl && !k->dph[0] && F2 % 2 == 0 && !(bpe && !strcmp(bpe, "0"));
    const int kw = chan_whole(c);
    char vb[128];
    const char *const vin = vox_in(vb, sizeof vb, c);
    const size_t at = b->n;
    int ltn[8], lbm[8], nl = 0;
    if (qxe && epi_known()) {
        char *e = stat_text(k, qxe - 1, 16);
        nl = chan_loads(e, ltn, lbm, 8);
        for (int i = 0; nl && i < c->MT; i++)
            for (int h = 0; h < 2; h++) {
                sb(b, "    const int64_t co%d%d_ = cw + %d + g;\n", i, h, i * 16 + h * 8);
                for (int a = 0; a < nl; a++) {
                    if (kw) sb(b, "    const float lc%d_%d%d = b%d[co%d%d_];\n", ltn[a], i, h, lbm[a], i, h);
                    else sb(b, "    const float lc%d_%d%d = b%d[co%d%d_ < %lld ? co%d%d_ : %lld];\n", ltn[a], i, h, lbm[a], i, h, Co, i, h, Co - 1);
                }
            }
        free(e);
    }
    for (int j = 0; j < c->NT; j++)
        for (int x = 0; x < 2; x++) {
            if (pair && !x) {
                sb(b, "    {\n        int pok = 0;\n");
                for (int i = 0; i < c->MT; i++) sb(b, "        uint32_t pw%d0 = 0u, pw%d1 = 0u;\n", i, i);
            }
            sb(b, "    {\n        const int oz = z0 + rz, oy = y0 + ry + %d, ox = x0 + 2 * t + %d;\n", j, x);
            sb(b, "        const int ok = %s;\n", vin);
            sb(b, "        const int64_t pz = %s, py = %s, px = %s;\n", c3[0], c3[1], c3[2]);
            sb(b, "        const int64_t pos = ((n * %lld + pz) * %lld + py) * %lld + px;\n", F0, F1, F2);
            if (seed) sb(b, "        const uint64_t qi = (uint64_t)(n * %lld * %lld + (pz * %lld + py) * %lld + px);\n", Co, F0 * F1 * F2, F1, F2);
            if (qxe)
                sb(b, "        const int64_t v10 = n, v12 = oz < %lld ? oz : %lld, v13 = oy < %lld ? oy : %lld, v14 = ox < %lld ? ox : %lld;\n", O0, O0 - 1, O1, O1 - 1,
                   O2, O2 - 1);
            for (int a = 0; qxe && k->vn && a < k->nxo; a++)   /* (lower.c find_vnorm: the sums' totals the stored value reads) */
                sb(b, "        const float v%d = vt%d_%d_%d;\n        (void)v%d;\n", 15 + a, a, j, x, 15 + a);
            for (int i0 = 0; i0 < c->MT;) {
                int i1 = i0 + 1;
                while (i1 < c->MT && (i1 * 16) / bw == (i0 * 16) / bw) i1++;
                sb(b, "        {\n");
                for (int i = i0; i < i1; i++)
                    for (int h = 0; h < 2; h++) {
                        sb(b, "            const int64_t co%d%d = cw + %d + g;\n", i, h, i * 16 + h * 8);
                        if (qxe) {
                            char *e = stat_text(k, qxe - 1, 16);
                            if (nl) {
                                char *l = chan_text(e, ltn, lbm, nl, i, h);
                                free(e), e = l;
                            }
                            sb(b, "            float fv%d%d;\n            {\n                const int64_t v11 = co%d%d < %lld ? co%d%d : %lld;\n", i, h, i, h, Co, i, h, Co - 1);
                            sb(b, "                const float ev = d%d_%d_%d;\n%s", i, j, 2 * h + x, e);
                            sb(b, "                fv%d%d = ok && co%d%d < %lld ? t%d : 0.f;\n            }\n            d%d_%d_%d = fv%d%d;\n", i, h, i, h, Co, qxe - 1, i, j,
                               2 * h + x, i, h);
                            free(e);
                        } else sb(b, "            float fv%d%d = co%d%d < %lld ? d%d_%d_%d : 0.f;\n", i, h, i, h, Co, i, j, 2 * h + x);
                    }
                if (bf && pair) {
                    if (!x) sb(b, "            pok = ok;\n");
                    else sb(b, "            const int64_t pr = (n * %lld + cw + g) * %lld + (pz * %lld + py) * %lld + px - 1;\n", Co, F0 * F1 * F2, F1, F2);
                    for (int i = i0; i < i1; i++)
                        for (int h = 0; h < 2; h++) {
                            sb(b, "            { const uint16_t u = nwc_stbf(fv%d%d);%s\n", i, h, wb ? "" : " (void)0;");
                            if (wb) sb(b, "              d%d_%d_%d = nwc_float((uint32_t)u << 16);\n", i, j, 2 * h + x);
                            if (!x) sb(b, "              pw%d%d = u; }\n", i, h);
                            else {
                                sb(b, "              pw%d%d |= (uint32_t)u << 16;\n", i, h);
                                sb(b, "              if (pok && co%d%d < %lld) { uint16_t *const pp = b%d + pr + %lldll;\n", i, h, Co, o, (long long)(i * 16 + h * 8) * F0 * F1 * F2);
                                sb(b, "                if (ok) *(uint32_t *)pp = pw%d%d; else *pp = (uint16_t)pw%d%d; } }\n", i, h, i, h);
                            }
                        }
                    sb(b, "        }\n");
                    i0 = i1;
                    continue;
                }
                if (bf) {
                    for (int i = i0; i < i1; i++)
                        for (int h = 0; h < 2; h++) {
                            if (!wb) sb(b, "            { const uint16_t u = nwc_stbf(fv%d%d);\n", i, h);
                            else sb(b, "            { const uint16_t u = nwc_stbf(fv%d%d); d%d_%d_%d = nwc_float((uint32_t)u << 16);\n", i, h, i, j, 2 * h + x);
                            if (cl) sb(b, "              if (ok && co%d%d < %lld) b%d[pos * %lld + co%d%d] = u; }\n", i, h, cl, o, cl, i, h);
                            else   /* (a row-major buffer: NWC_STORE_BF16's) */
                                sb(b, "              if (ok && co%d%d < %lld) b%d[(n * %lld + co%d%d) * %lld + (pz * %lld + py) * %lld + px] = u; }\n", i, h, Co, o, Co, i, h,
                                   F0 * F1 * F2, F1, F2);
                        }
                    sb(b, "        }\n");
                    i0 = i1;
                    continue;
                }
                sb(b, "            uint32_t am = 0;\n");
                for (int i = i0; i < i1; i++)
                    for (int h = 0; h < 2; h++)
                        sb(b, "            fv%d%d = %s(fv%d%d); am = (nwc_bits(fv%d%d) & 0x7fffffffu) > am ? nwc_bits(fv%d%d) & 0x7fffffffu : am;\n", i, h, epi_known() ? "dc_ftz" : "nwc_mx_ftz", i, h, i, h, i, h);
                for (int m = 4; m < 32; m <<= 1) sb(b, "            { const uint32_t a = __shfl_xor_sync(0xffffffffu, am, %d); am = a > am ? a : am; }\n", m);
                sb(b, "            const int qe = nwc_mx_e(am, %d);\n", f4);
                sb(b, "            const float qm = nwc_float((uint32_t)(127 - qe) << 23), qs = nwc_float((uint32_t)(127 + qe) << 23);\n");
                const int cwk = kw && cl == Co;   /* (every block's first channel below cl) */
                for (int i = i0; i < i1; i++)
                    for (int h = 0; h < 2; h++) {
                        if (seed) sb(b, "            const float g%d%d = nwc_q_%s(fv%d%d * qm, nwc_sr_uc(%s, qi, co%d%d, %lldull), 1);\n", i, h, qf, i, h, nwc_srseed(seed), i, h, F0 * F1 * F2);
                        else if (!f4 && !nwc_q8_requant)   /* (encoded once: enc(q(y)) = enc(y), mx_test.c mx_codec; q(y) = dec(enc(y))) */
                            {
                            sb(b, "            const unsigned e%d%d = nwc_enc_e4m3(fv%d%d * qm);\n", i, h, i, h);
                            if (wb) sb(b, "            const float g%d%d = nwc_dec_e4m3(e%d%d);\n", i, h, i, h);
                        }
                        else sb(b, "            const float g%d%d = nwc_q_%s(fv%d%d * qm, 0.0f, 0);\n", i, h, qf, i, h);
                        if (wb) sb(b, "            d%d_%d_%d = g%d%d * qs;\n", i, j, 2 * h + x, i, h);
                        if (f4) {
                            sb(b, "            { const unsigned e = nwc_e2m1(g%d%d), f = __shfl_xor_sync(0xffffffffu, e, 4);\n", i, h);
                            sb(b, "              if (ok && !(g & 1) && co%d%d < %lld) b%d[(pos * %lld + co%d%d) >> 1] = (uint8_t)(e | f << 4);\n", i, h, cl, o, cl, i, h);
                            if (Cop < cl) sb(b, "              if (ok && !(g & 1) && cw + %d == %lld && co%d%d + 16 < %lld) b%d[(pos * %lld + co%d%d + 16) >> 1] = 0; }\n", i * 16 + 16, Cop, i, h, cl, o, cl, i, h);
                            else sb(b, "            }\n");
                        } else {
                            sb(b, "            if (ok && co%d%d < %lld) b%d[pos * %lld + co%d%d] = (uint8_t)%s%d%d%s;\n", i, h, cl, o, cl, i, h, !seed && !nwc_q8_requant ? "e" : "nwc_enc_e4m3(g", i, h, !seed && !nwc_q8_requant ? "" : ")");
                            if (Cop < cl) sb(b, "            if (ok && cw + %d == %lld && co%d%d + 16 < %lld) b%d[pos * %lld + co%d%d + 16] = 0;\n", i * 16 + 16, Cop, i, h, cl, o, cl, i, h);
                        }
                    }
                sb(b, "            if (ok && g == 0 && (%d || cw + %d < %lld)) b%d[%lldll + pos * %lld + (cw + %d) / %lld] = (uint8_t)(qe + 127);\n", cwk, i0 * 16, cl, o, so, cl / bw, i0 * 16, bw);
                sb(b, "        }\n");
                i0 = i1;
            }
            sb(b, "    }\n");
            if (pair && x) sb(b, "    }\n");
        }
    if (kw) co_known(b, at);
    sb(b, "    }\n");
}
/* kern qx onto an MX format (a data gradient's fused reader, lower.c dg_epi): the sums go through shared memory a 32-channel
   slice at a time ([voxel][33]), then a thread a voxel evaluates the expression for the slice's channels (its other operands read
   along x: coalesced), rounds the block (the same scale rule, keys and codes as fwd_store_q and the QST kernel) and stores its
   16 / 32 code bytes and scale; the channel sums (find_qsums' SUM) by warp shuffles into ss after the tile */
static int qx_tiled(const jprog *p, const kern *k) { return k->qx && (k->qo == ST_MX4 || k->qo == ST_MX8) && !k->dph[0] && !k->vn; }   /* (vn: fwd_store_q, the sums' totals at hand) */
static void fwd_store_qx(sbuf *b, const jprog *p, const kern *k, const dplan *c)
{
    const jslot *q = &p->slot[k->out];
    const int f4 = k->qo == ST_MX4, o = k->out, NV = c->R * c->TX, NSL = (c->BM + 31) / 32;
    const long long cl = (long long)q->cl, bw = nwc_slot_bw(q), so = nwc_slot_so(q), Co = (long long)c->Co;
    const long long O0 = (long long)c->O[0], O1 = (long long)c->O[1], O2 = (long long)c->O[2], F = O0 * O1 * O2;
    const unsigned long long seed = (unsigned long long)k->qseed;
    const char *qf = f4 ? "e2m1" : "e4m3";
    char *ex = stat_text(k, k->qx - 1, 16);
    sb(b, "    __syncthreads();\n    float *const et = (float *)xs;\n");
    if (k->nst && qx_pad(k, c)) {   /* (the warps' slots in the tile's 33rd column, which the staging leaves alone) */
        st_stride = 33;
        sb(b, "    float *const ssw = et + 32;\n    for (int e = threadIdx.x; e < %d; e += %d) ssw[e * 33] = 0.f;\n", c->nthr / 32 * st_nacc(k) * c->BM, c->nthr);
    } else if (k->nst)
        sb(b, "    %s *const ssw = (%s *)(et + %lld);\n    for (int e = threadIdx.x; e < %d; e += %d) ssw[e] = 0;\n", st_ty(k), st_ty(k),
           (long long)qx_et(c), c->nthr / 32 * st_nacc(k) * c->BM, c->nthr);
    for (int cs = 0; cs < NSL; cs++) {
        const int W = c->BM - 32 * cs < 32 ? c->BM - 32 * cs : 32;
        for (int i = 0; i < c->MT; i++)
            for (int h = 0; h < 2; h++) {
                sb(b, "    {\n        const int cr = (wm * %d + %d) * 16 + %d + g - %d;\n        if (cr >= 0 && cr < %d) {\n", c->MT, i, 8 * h, 32 * cs, W);
                for (int j = 0; j < c->NT; j++)
                    sb(b, "            et[((rz * %d + ry + %d) * 8 + 2 * t) * 33 + cr] = d%d_%d_%d, et[((rz * %d + ry + %d) * 8 + 2 * t + 1) * 33 + cr] = d%d_%d_%d;\n", c->TY,
                       j, i, j, 2 * h, c->TY, j, i, j, 2 * h + 1);
                sb(b, "        }\n    }\n");
            }
        sb(b, "    __syncthreads();\n    for (int vi = threadIdx.x; vi < %d; vi += %d) {\n", NV, c->nthr);
        sb(b, "        const int oz = z0 + vi / %d, oy = y0 + vi / 8 %% %d, ox = x0 + vi %% 8, ok = oz < %lld && oy < %lld && ox < %lld;\n", 8 * c->TY, c->TY, O0,
           O1, O2);
        sb(b, "        const int64_t v10 = n, v12 = oz < %lld ? oz : %lld, v13 = oy < %lld ? oy : %lld, v14 = ox < %lld ? ox : %lld;\n", O0, O0 - 1, O1, O1 - 1, O2,
           O2 - 1);
        sb(b, "        const int64_t co0 = (int64_t)cb * %d + %d, pos = ((n * %lld + v12) * %lld + v13) * %lld + v14;\n", c->BM, 32 * cs, O0, O1, O2);
        sb(b, "        float w0");   /* (scalars, straight-line code: no local memory) */
        for (int ch = 1; ch < 32; ch++) sb(b, ", w%d", ch);
        sb(b, ";\n        uint32_t am = 0;\n");
        for (int ch = 0; ch < 32; ch++) {
            if (ch >= W) {
                sb(b, "        w%d = 0.f;\n", ch);
                continue;
            }
            sb(b, "        {\n            const int64_t co = co0 + %d, v11 = co < %lld ? co : %lld;\n            const float ev = et[vi * 33 + %d];\n%s", ch, Co, Co - 1, ch, ex);
            sb(b, "            w%d = ok && co < %lld ? t%d : 0.f;\n        }\n", ch, Co, k->qx - 1);
        }
        if (k->nst) {   /* (whole warps: NV a multiple of 32) the warp's sums of its 32 channels by a butterfly that halves the values a
                           lane holds at each step (31 shuffles, a fixed order), lane l ending with channel l's: each lane its slot */
            sb(b, "        {\n            const int up = threadIdx.x & 16;\n");
            for (int i = 0; i < 16; i++)
                sb(b, "            float r%d = (up ? w%d : w%d) + __shfl_xor_sync(0xffffffffu, up ? w%d : w%d, 16);\n", i, i + 16, i, i, i + 16);
            for (int h = 8, o = 8; h >= 1; h /= 2, o /= 2) {
                sb(b, "            {\n                const int u = threadIdx.x & %d;\n", o);
                for (int i = 0; i < h; i++)
                    sb(b, "                r%d = (u ? r%d : r%d) + __shfl_xor_sync(0xffffffffu, u ? r%d : r%d, %d);\n", i, i + h, i, i, i + h, o);
                sb(b, "            }\n");
            }
            sb(b, "            const int ch = threadIdx.x & 31;\n            if (ch < %d && co0 + ch < %lld)\n", W, Co);
            stats_add(b, k, c, "0", "co0 + ch", "r0", 16);
            sb(b, "        }\n");
        }
        for (int i = 0; i < 32; i++)
            sb(b, "        w%d = nwc_mx_ftz(w%d);\n        { const uint32_t a = nwc_bits(w%d) & 0x7fffffffu; am = a > am ? a : am; }\n", i, i, i);
        sb(b, "        if (ok && co0 < %lld) {\n", cl);
        sb(b, "            const int qe = nwc_mx_e(am, %d);\n            const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n", f4);
        sb(b, "            b%d[%lldll + pos * %lld + co0 / %lld] = (uint8_t)(qe + 127);\n", o, so, cl / bw, bw);
        if (seed) sb(b, "            const uint64_t qi = (uint64_t)(n * %lld * %lld + (v12 * %lld + v13) * %lld + v14) + (uint64_t)co0 * %lldull;\n", Co, F, O1, O2, F);
        for (int wd = 0, per = f4 ? 8 : 4; wd < 32 / per; wd++) {   /* (a word's codes at a time: few values live) */
            sb(b, "            uint32_t u%d = 0u;\n", wd);
            for (int i = per * wd; i < per * wd + per; i++) {
                if (seed) sb(b, "            { const float g = nwc_q_%s(w%d * qm, nwc_sr_uc(%s, qi, %d, %lldull), 1);", qf, i, nwc_srseed(seed), i, (long long)F);
                else if (f4 ? !nwc_q4_requant() : !nwc_q8_requant) sb(b, "            { const float g = w%d * qm;", i); /* (only encoded: enc(q(y)) = enc(y), mx_test.c mx_codec) */
                else sb(b, "            { const float g = nwc_q_%s(w%d * qm, 0.0f, 0);", qf, i);
                sb(b, " u%d |= (uint32_t)%s(g) << %d; }\n", wd, f4 ? "nwc_e2m1" : "nwc_enc_e4m3", f4 ? 4 * (i - per * wd) : 8 * (i - per * wd));
            }
        }
        const int nb = f4 ? 16 : 32;   /* the block's code bytes */
        if (cl % 32 == 0) {
            sb(b, "            uint4 *const dst = (uint4 *)(b%d + (pos * %lld + co0)%s);\n", o, cl, f4 ? " / 2" : "");
            sb(b, "            dst[0] = make_uint4(u0, u1, u2, u3);\n");
            if (!f4) sb(b, "            dst[1] = make_uint4(u4, u5, u6, u7);\n");
        } else   /* (fewer channels than a block: byte by byte, the channels-last row's own) */
            for (int i = 0; i < nb; i++)
                sb(b, "            if (co0 + %d < %lld) b%d[(pos * %lld + co0)%s + %d] = (uint8_t)(u%d >> %d);\n", i * (f4 ? 2 : 1), cl, o, cl, f4 ? " / 2" : "", i, i >> 2,
                   8 * (i & 3));
        sb(b, "        }\n    }\n    __syncthreads();\n");
    }
    free(ex);
    if (k->nst) stats_flush(b, k, c);
    st_stride = 1;
}
/* the forward form's output offset of voxel (oz, oy, ox) (expressions; x0 for ox in the f32 kernel), channel co: in the
   output's layout, for a phase (kern dph) at S o + R of the full output */
static void out_at(char *buf, size_t n, const jprog *p, const kern *k, const dplan *c, const char *oz, const char *oy, const char *ox)
{
    const int64_t cl = p->slot[k->out].cl, *S = k->dph, *R = k->dph + 3;
    const int64_t F[3] = {k->dph[0] ? k->dph[6] : c->O[0], k->dph[0] ? k->dph[7] : c->O[1], k->dph[0] ? k->dph[8] : c->O[2]};
    char a[3][96];
    const char *v[3] = {oz, oy, ox};
    for (int i = 0; i < 3; i++)
        if (S[0]) snprintf(a[i], sizeof a[i], "((%s) * %lld + %lld)", v[i], (long long)S[i], (long long)R[i]);
        else snprintf(a[i], sizeof a[i], "(%s)", v[i]);
    if (cl)
        snprintf(buf, n, "(((n * %lld + %s) * %lld + %s) * %lld + %s) * %lld + co", (long long)F[0], a[0], (long long)F[1], a[1], (long long)F[2], a[2],
                 (long long)cl);
    else
        snprintf(buf, n, "(((n * %lld + co) * %lld + %s) * %lld + %s) * %lld + %s", (long long)c->Co, (long long)F[0], a[0], (long long)F[1], a[1],
                 (long long)F[2], a[2]);
}
/* the step between voxels x and x + 1 of a row in the output */
static int64_t out_dx(const jprog *p, const kern *k)
{
    const int64_t cl = p->slot[k->out].cl;
    return (cl ? cl : 1) * (k->dph[0] ? k->dph[2] : 1);
}

/* the per-voxel sums over the channels (lower.c add_vstats; plan: the block's channels all in one warp, WM 1, one block of
   them): for each of the thread's voxels, its summands added over its channels (i, h), then over the 8 lanes g holding the
   voxel's other channels (a butterfly: every lane the total, in the same order every run); a sum reading another's total (a
   variance about the mean) after it, the total as the float v<15 + j>; lane g 0 stores them. The epilogue's value ev: the
   conv's, through its epilogue expression (oex) when it has one */
static void fwd_vstats(sbuf *b, const jprog *p, const kern *k, const dplan *c)
{
    if (!c->vs) return;
    char *ot = k->oex && !k->vn ? stat_text(k, k->oex, 20) : nullptr, *xt[8];   /* (vn: the sums of the accumulator; oex reads their totals) */
    if (k->vn)
        for (int a = 0; a < k->nxo; a++)
            for (int j = 0; j < c->NT; j++) sb(b, "    float vt%d_%d_0, vt%d_%d_1;\n", a, j, a, j);
    for (int a = 0; a < k->nxo; a++) {
        if ((int)p->slot[k->xo[a]].dt != NT_F32) nwc_fail("conv: a per-voxel sum stored %d", (int)p->slot[k->xo[a]].dt);
        xt[a] = stat_text(k, k->xr[a], 24);
    }
    const int64_t O0 = c->O[0], O1 = c->O[1], O2 = c->O[2];
    char vb[128];
    const char *const vin = vox_in(vb, sizeof vb, c);
    const size_t at = b->n;
    for (int j = 0; j < c->NT; j++)
        for (int x = 0; x < 2; x++) {
            sb(b, "    {\n        const int oz = z0 + rz, oy = y0 + ry + %d, ox = x0 + 2 * t + %d;\n", j, x);
            sb(b, "        const int in = %s;\n        const int64_t v10 = n, v12 = oz, v13 = oy, v14 = ox;\n", vin);
            for (int pass = 0; pass < 2; pass++)
                for (int a = 0; a < k->nxo; a++) {
                    if ((k->vsk[a] >= 0) != pass) continue;
                    sb(b, "        float vs%d = 0.f;\n", a);
                    for (int i = 0; i < c->MT; i++)
                        for (int h = 0; h < 2; h++) {
                            sb(b, "        {\n            const int64_t co = cb * %d + (wm * %d + %d) * 16 + g + %d;\n", c->BM, c->MT, i, h * 8);
                            sb(b, "            if (in && co < %lld) {\n                const int64_t v11 = co;\n", (long long)c->Co);
                            if (ot) sb(b, "                float vv;\n                {\n                    const float ev = d%d_%d_%d;\n%s                    vv = t%d;\n                }\n", i, j,
                                       2 * h + x, ot, k->oex);
                            else sb(b, "                const float vv = d%d_%d_%d;\n", i, j, 2 * h + x);
                            sb(b, "                {\n                    const float ev = vv;\n");
                            for (int q = 0; q < a; q++)
                                if (k->vsk[a] == q) sb(b, "                    const float v%d = vs%d;\n", 15 + q, q);
                            sb(b, "%s                    vs%d += t%d;\n                }\n            }\n        }\n", xt[a], a, k->xr[a]);
                        }
                    for (int m = 4; m <= 16; m *= 2) sb(b, "        vs%d += __shfl_xor_sync(0xffffffffu, vs%d, %d);\n", a, a, m);
                }
            const int64_t cl = p->slot[k->xo[0]].cl;
            for (int a = 0; k->vn && a < k->nxo; a++) sb(b, "        vt%d_%d_%d = vs%d;\n", a, j, x, a);
            for (int a = 0; a < k->nxo; a++) {
                const int64_t ca = p->slot[k->xo[a]].cl;
                sb(b, "        if (g == 0 && in) b%d[(((int64_t)n * %lld + oz) * %lld + oy) * %lldll * %lld + (int64_t)ox * %lld] = vs%d;\n", k->xo[a], (long long)O0, (long long)O1,
                   (long long)O2, (long long)(ca ? ca : 1), (long long)(ca ? ca : 1), a);
            }
            (void)cl;
            sb(b, "    }\n");
        }
    if (chan_whole(c)) co_known(b, at);
    for (int a = 0; a < k->nxo; a++) free(xt[a]);
    free(ot);
}
/* The epilogue's coordinates - the lane's, the warp's, the block's tile - made again from the block and thread ids, read
   afresh (asm volatile: mcc and our SASS would take the prologue's values, alive across the whole MMA block): with
   them alive the block's registers ran out (n2i's 16->16 encoder conv at 126 of 128, five spilled to local memory and
   loaded back amid the HMMAs, 2.0x its floor; made again, none). The same expressions as the kernel's prologue (wmod:
   its warps along M; mx: its pb / pc). NWC_EPI_RELOAD=0: the prologue's, as before. Opens a block the epilogue closes */
static int epi_reload(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("NWC_EPI_RELOAD") || strcmp(getenv("NWC_EPI_RELOAD"), "0");
    return on;
}
static void tile_of(sbuf *b, const dplan *c, const char *t);
static void epi_coords(sbuf *b, const dplan *c, int wmod, int mx)
{
    if (!epi_reload()) return;
    sb(b, "    {   /* (the coordinates made again for the epilogue) */\n");
    sb(b, "    unsigned etx, ebx, eby;\n");
    sb(b, "    asm volatile(\"mov.u32 %%0, %%%%tid.x;\" : \"=r\"(etx));\n");
    sb(b, "    asm volatile(\"mov.u32 %%0, %%%%ctaid.x;\" : \"=r\"(ebx));\n");
    sb(b, "    asm volatile(\"mov.u32 %%0, %%%%ctaid.y;\" : \"=r\"(eby));\n");
    sb(b, "    const int w = (int)(etx >> 5), l = (int)(etx & 31), g = l >> 2, t = l & 3, wm = w %% %d, wn = w / %d;\n", wmod, wmod);
    tile_of(b, c, "ebx");
    sb(b, "    const int cb = (int)eby, r0 = wn * %d, rz = r0 / %d, ry = r0 %% %d;\n", c->NT, c->TY, c->TY);
    if (mx) {
        sb(b, "    const int pb = (rz * %d + ry) * %d + g;\n", c->PY, c->PX);
        if (c->f8) sb(b, "    const int pc = pb - g + 2 * t;\n");
    }
    sb(b, "    (void)w, (void)l, (void)g, (void)t, (void)wm, (void)wn, (void)cb, (void)r0, (void)rz, (void)ry, (void)x0, (void)y0, (void)z0, (void)n;\n");
}
/* the forward form's epilogue (bf16 and mx: the m16n8 accumulators): the output, the group statistics */
static void fwd_epilogue(sbuf *b, const jprog *p, const kern *k, const dplan *c, int wmod, int mx)
{
    epi_coords(b, c, wmod, mx);
    /* the sums: c0 c1 (row g, cols 2t, 2t + 1), c2 c3 (row g + 8) */
    const int64_t cl = p->slot[k->out].cl;
    const int pair = c->O[2] % 2 == 0 && !cl && !k->dph[0];
    char oi[512];
    out_at(oi, sizeof oi, p, k, c, "oz", "oy", "ox");
    fwd_vstats(b, p, k, c);   /* (first: the stores below may round the accumulators to a stored format) */
    if (qx_tiled(p, k)) fwd_store_qx(b, p, k, c);
    else if (k->qo) fwd_store_q(b, p, k, c, k->out, k->qo, k->qx, !k->qx);
    for (int i = 0; !k->qo && i < c->MT; i++)
        for (int j = 0; j < c->NT; j++)
            for (int h = 0; h < 2; h++) {
                sb(b, "    {\n        const int64_t co = cb * %d + (wm * %d + %d) * 16 + g + %d;\n", c->BM, c->MT, i, h * 8);
                sb(b, "        const int oz = z0 + rz, oy = y0 + ry + %d, ox = x0 + 2 * t;\n", j);
                sb(b, "        if (co < %lld && oz < %lld && oy < %lld && ox < %lld) {\n", (long long)c->Co, (long long)c->O[0], (long long)c->O[1],
                   (long long)c->O[2]);
                sb(b, "            const int64_t o = %s;\n", oi);
                if (k->oex) {   /* (lower.c find_epis: the stored value an expression of the accumulator, ev) */
                    char *ot = stat_text(k, k->oex, 16), *qt = k->q2 ? stat_text(k, k->q2x, 20) : nullptr;
                    /* (pair: both columns' values, then one 8-byte store - two 4-byte ones a column apart half-filled the
                       sectors each. NWC_EPI_PAIR=0: not) */
                    const int ep2 = pair && !k->nos && (int)p->slot[k->out].dt == NT_F32 && !(getenv("NWC_EPI_PAIR") && !strcmp(getenv("NWC_EPI_PAIR"), "0"));
                    if (ep2) sb(b, "            float zp0, zp1;\n");
                    for (int x = 0; x < 2; x++) {
                        if (x && !ep2) sb(b, "            if (ox + 1 < %lld) {\n", (long long)c->O[2]);
                        else sb(b, "            {\n");
                        sb(b, "                const int64_t v10 = n, v11 = co, v12 = oz, v13 = oy, v14 = ox + %d;\n", x);
                        for (int a = 0; k->vn && a < k->nxo; a++) sb(b, "                const float v%d = vt%d_%d_%d;\n                (void)v%d;\n", 15 + a, a, j, x, 15 + a);
                        sb(b, "                const float ev = d%d_%d_%d;\n%s", i, j, 2 * h + x, ot);
                        if (k->nos) ;   /* (lower.c find_qcat: only its stored format, q2) */
                        else if (ep2) sb(b, "                zp%d = t%d;\n", x, k->oex);
                        else sb(b, "                b%d[o + %lld] = t%d;\n", k->out, x ? (long long)out_dx(p, k) : 0ll, k->oex);
                        /* (the statistics below are the stored value's: lower.c stat_epi) */
                        if (k->nst && !qt) sb(b, "                d%d_%d_%d = t%d;\n", i, j, 2 * h + x, k->oex);
                        /* (the stored format's value, from this one: quantised after the loop by fwd_store_q) */
                        if (qt) sb(b, "                {\n                    const float ev = t%d;\n%s                    d%d_%d_%d = t%d;\n                }\n", k->oex, qt, i, j, 2 * h + x, k->q2x);
                        sb(b, "            }\n");
                    }
                    if (ep2) sb(b, "            *(float2 *)&b%d[o] = make_float2(zp0, zp1);\n", k->out);
                    free(ot), free(qt);
                } else if (pair) sb(b, "            *(float2 *)&b%d[o] = make_float2(d%d_%d_%d, d%d_%d_%d);\n", k->out, i, j, 2 * h, i, j, 2 * h + 1);
                else
                    sb(b, "            b%d[o] = d%d_%d_%d;\n            if (ox + 1 < %lld) b%d[o + %lld] = d%d_%d_%d;\n", k->out, i, j, 2 * h,
                       (long long)c->O[2], k->out, (long long)out_dx(p, k), i, j, 2 * h + 1);
                sb(b, "        }\n    }\n");
            }
    /* (after a rounded bf16 output with an expression (qo, qx: the accumulators hold that map's value) its own q2x; otherwise
       as the output's store) */
    if (k->q2) fwd_store_q(b, p, k, c, k->q2 - 1, (int)p->slot[k->q2 - 1].dt, k->qo && k->qx ? k->q2x + 1 : k->qx, k->qo && k->qx ? 1 : !k->qx);
    if (k->nst && !qx_tiled(p, k)) {
        char vb[128];
        const char *const vin = vox_in(vb, sizeof vb, c);
        st_bf = st_lane_f() && st_blkf(k) && c->BM <= c->nthr;
        stats_init(b, k, c);
        for (int i = 0; i < c->MT; i++)
            for (int h = 0; h < 2; h++) {
                sb(b, "    {\n        const int64_t co = cb * %d + (wm * %d + %d) * 16 + g + %d;\n", c->BM, c->MT, i, h * 8);
                sb(b, "        float s0 = 0.f, s1 = 0.f, s2 = 0.f;\n");
                shift_decl(b, k, 8);
                if (chan_whole(c)) sb(b, "        {\n            const int64_t v11 = co;\n");
                else sb(b, "        if (co < %lld) {\n            const int64_t v11 = co;\n", (long long)c->Co);
                for (int j = 0; j < c->NT; j++)
                    for (int x = 0; x < 2; x++) {
                        sb(b, "            {\n                const int oz = z0 + rz, oy = y0 + ry + %d, ox = x0 + 2 * t + %d;\n", j, x);
                        sb(b, "                if (%s) {\n", vin);
                        sb(b, "                    const int64_t v12 = oz, v13 = oy, v14 = ox;\n                    const float ev = d%d_%d_%d;\n", i, j, 2 * h + x);
                        shift_get(b, k, c, 20);
                        for (int st = 0; st < k->nst; st++) stat_add(b, k, st, st == 0 ? "s0" : st == 1 ? "s1" : "s2", 20);
                        sb(b, "                }\n            }\n");
                    }
                sb(b, "        }\n");
                stats_lanes4(b, k, c);
                sb(b, "    }\n");
            }
        stats_flush(b, k, c);
        st_bf = 0;
    }
    if (epi_reload()) sb(b, "    }\n");
    sb(b, "}\n");
}

/* plan sw: value 2 h + x of fragment j is voxel (rz, ry + 2 j + h, g), channel 2 t + x */
static void fwd_epilogue_sw(sbuf *b, const jprog *p, const kern *k, const dplan *c)
{
    epi_coords(b, c, 1, 0);
    char oi[512];
    out_at(oi, sizeof oi, p, k, c, "oz", "oy", "ox");
    for (int j = 0; j < c->NT / 2; j++)
        for (int h = 0; h < 2; h++)
            for (int x = 0; x < 2; x++) {
                sb(b, "    {\n        const int64_t co = 2 * t + %d;\n        const int oz = z0 + rz, oy = y0 + ry + %d, ox = x0 + g;\n", x, 2 * j + h);
                sb(b, "        if (co < %lld && oz < %lld && oy < %lld && ox < %lld) {\n            const int64_t o = %s;\n", (long long)c->Co, (long long)c->O[0], (long long)c->O[1],
                   (long long)c->O[2], oi);
                if (k->oex) {
                    char *ot = stat_text(k, k->oex, 16);
                    sb(b, "            const int64_t v10 = n, v11 = co, v12 = oz, v13 = oy, v14 = ox;\n            const float ev = d0_%d_%d;\n%s", j, 2 * h + x, ot);
                    sb(b, "            b%d[o] = t%d;\n", k->out, k->oex);
                    free(ot);
                } else sb(b, "            b%d[o] = d0_%d_%d;\n", k->out, j, 2 * h + x);
                sb(b, "        }\n    }\n");
            }
    if (epi_reload()) sb(b, "    }\n");
    sb(b, "}\n");
}

/* the bf16 forward form's staging: element e of the chunk at channel c0 (an expression) into the words at dst. Mode 0 loads and
   stores; 1 loads into registers suffixed j (declared before, s<j> the word to store or -1); 2 stores them. A plain channels-last
   f32 input goes 4 channels a load (u: 2 words), any other 2 channels (lo, hi: a word) */
static void fst_el(sbuf *b, const jprog *p, const kern *k, const dplan *c, const char *c0, const char *dst, int j, int mode, int ind)
{
    const int NPOS = c->PZ * c->PY * c->PX, plain = cl_plain(p, k) >= 0;
    if (mode == 2) {
        if (plain) sb(b, "%*sif (s%d >= 0) *(uint2 *)&%s[s%d] = make_uint2(dc_pk(u%d.x, u%d.y), dc_pk(u%d.z, u%d.w));\n", ind, "", j, dst, j, j, j, j, j);
        else sb(b, "%*sif (s%d >= 0) %s[s%d] = dc_pk(lo%d, hi%d);\n", ind, "", j, dst, j, j, j);
        return;
    }
    if (plain) {
        sb(b, "%*s{\n", ind, "");
        if (c->tk && !c->wino) sb(b, "%*s    const int q = e, c4 = 0, ch = %s;\n", ind, "", c0);   /* (taps in K: channel 0 only, fst_total) */
        else sb(b, "%*s    const int q = e / %d, c4 = e %% %d, ch = %s + 4 * c4;\n", ind, "", c->CK / 4, c->CK / 4, c0);
        halo_pos(b, c, "q", ind + 4);
        cl_load4(b, p, k, c, 1, ind + 4);
        if (mode == 0) sb(b, "%*s    *(uint2 *)&%s[q * %d + 2 * c4] = make_uint2(dc_pk(u.x, u.y), dc_pk(u.z, u.w));\n", ind, "", dst, c->SW);
        else sb(b, "%*s    u%d = u, s%d = q * %d + 2 * c4;\n", ind, "", j, j, c->SW);
        sb(b, "%*s}\n", ind, "");
        return;
    }
    /* branch free (as wg_el): evaluated at the clamped coordinates, selected after */
    sb(b, "%*s{\n", ind, "");
    if (c->tk && !c->wino) sb(b, "%*s    const int q = e, cp = 0;\n", ind, "");   /* (taps in K: the mma reads channel 0 alone, the rest never staged) */
    else split_e(b, reads_cl(p, k, k->ga), NPOS, c->CK / 2, "q", "cp", ind + 4);
    halo_pos(b, c, "q", ind + 4);
    sb(b, "%*s    const int ch = %s + 2 * cp;\n", ind, "", c0);
    sb(b, "%*s    const int64_t v0 = n, v2 = iz < 0 ? 0 : iz < %lld ? iz : %lld, v3 = iy < 0 ? 0 : iy < %lld ? iy : %lld, v4 = ix < 0 ? 0 : ix < %lld ? ix : %lld;\n",
       ind, "", (long long)c->X[0], (long long)c->X[0] - 1, (long long)c->X[1], (long long)c->X[1] - 1, (long long)c->X[2], (long long)c->X[2] - 1);
    sb(b, "%*s    float lo, hi;\n", ind, "");
    for (int h = 0; h < 2; h++) {
        sb(b, "%*s    {\n%*s        const int64_t v1 = ch + %d < %lld ? ch + %d : %lld;\n", ind, "", ind, "", h, (long long)c->Ci, h, (long long)c->Ci - 1);
        value(b, k, k->ga, h ? "hi" : "lo", ind + 8);
        sb(b, "%*s    }\n%*s    %s = inb && ch + %d < %lld ? %s : 0.0f;\n", ind, "", ind, "", h ? "hi" : "lo", h, (long long)c->Ci, h ? "hi" : "lo");
    }
    if (mode == 0) sb(b, "%*s    %s[q * %d + cp] = dc_pk(lo, hi);\n", ind, "", dst, c->SW);
    else sb(b, "%*s    lo%d = lo, hi%d = hi, s%d = q * %d + cp;\n", ind, "", j, j, j, c->SW);
    sb(b, "%*s}\n", ind, "");
}
static int fst_total(const jprog *p, const kern *k, const dplan *c)
{
    return c->PZ * c->PY * c->PX * (c->tk && !c->wino ? 1 : cl_plain(p, k) >= 0 ? c->CK / 4 : c->CK / 2);
}
/* element threadIdx.x + off into registers suffixed j, branch free: past the end it loads the last one and stores nothing (s<j>
   -1), as it does unless ok (an expression) */
static void fst_piece(sbuf *b, const jprog *p, const kern *k, const dplan *c, const char *c0, int j, int off, const char *ok, int ind)
{
    const int tot = fst_total(p, k, c);
    if (cl_plain(p, k) >= 0) sb(b, "%*sfloat4 u%d;\n", ind, "", j);
    else sb(b, "%*sfloat lo%d, hi%d;\n", ind, "", j, j);
    sb(b, "%*sint s%d;\n%*s{\n", ind, "", j, ind, "");
    if (off + c->nthr <= tot) sb(b, "%*s    const int e = threadIdx.x + %d;\n", ind, "", off);
    else sb(b, "%*s    const int e0 = threadIdx.x + %d, e = e0 < %d ? e0 : %d;\n", ind, "", off, tot, tot - 1);
    fst_el(b, p, k, c, c0, "", j, 1, ind + 4);
    if (off + c->nthr > tot) sb(b, "%*s    if (e0 >= %d) s%d = -1;\n", ind, "", tot, j);
    if (ok) sb(b, "%*s    if (!(%s)) s%d = -1;\n", ind, "", ok, j);
    sb(b, "%*s}\n", ind, "");
}
/* a conv of one chunk whose input is an expression over row-major buffers: a thread stages a position with all its channels, each
   channel put into the expression as the text is written (emit.c nwc_cu_sub_each). An element a pair of channels chose the piece of
   a concatenation at run time and loaded a byte twice, once for the grey and once for whether there is any: ~100 instructions a
   value in the winding net's first conv, over half its time. Only such a choice: with one piece there is nothing to fold, and the
   16-channel convs of Reader V5 at 384^2 on a norm and a ReLU staged so took 1.2 to 2.1 x their time by pairs (five kernels, 2.1 ms of
   its volumetric step's 42, RTX 5080 Laptop). NWC_STAGE_POS=0: not */
enum { SPOS = 32 };
static int stage_pos(void)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_STAGE_POS") && !strcmp(getenv("NWC_STAGE_POS"), "0"));
    return on;
}
static int fst_pos_ok(const jprog *p, const kern *k, const dplan *c)
{
    return stage_pos() && c->ST == 1 && c->Cip <= c->CK && c->Ci <= SPOS && !c->tk && !c->wino && cl_plain(p, k) < 0 && !reads_cl(p, k, k->ga) &&
           nwc_x_picks(k, k->ga, 1);
}
static void fst_pos(sbuf *b, const kern *k, const dplan *c, const char *dst, int ind)
{
    const int NPOS = c->PZ * c->PY * c->PX, ni = (NPOS + c->nthr - 1) / c->nthr, W = c->CK / 2, U = 2, vw = c->SW % 4 || W % 4 ? c->SW % 2 || W % 2 ? 1 : 2 : 4;
    int id[SPOS];
    char *tx = nwc_cu_sub_each(k, k->ga, 1, (int)c->Ci, id, ind + 12);
    for (int j0 = 0; j0 < ni; j0 += U) {
        sb(b, "%*s{\n", ind, "");
        for (int j = j0; j < ni && j < j0 + U; j++) {
            sb(b, "%*s    uint32_t", ind, "");
            for (int w = 0; w < W; w++) sb(b, "%s w%d_%d = 0u", w ? "," : "", j, w);
            sb(b, ";\n%*s    const int e%d = threadIdx.x + %d;\n%*s    ", ind, "", j, j * c->nthr, ind, "");
            if ((j + 1) * c->nthr > NPOS) sb(b, "if (e%d < %d) ", j, NPOS);   /* (the last piece: nothing evaluated past the end) */
            sb(b, "{\n%*s        const int q = e%d;\n", ind, "", j);
            halo_pos(b, c, "q", ind + 8);
            sb(b, "%*s        const int64_t v0 = n, v2 = iz < 0 ? 0 : iz < %lld ? iz : %lld, v3 = iy < 0 ? 0 : iy < %lld ? iy : %lld, v4 = ix < 0 ? 0 : ix < %lld ? ix : %lld;\n", ind, "",
               (long long)c->X[0], (long long)c->X[0] - 1, (long long)c->X[1], (long long)c->X[1] - 1, (long long)c->X[2], (long long)c->X[2] - 1);
            sb(b, "%*s        {\n%s", ind, "", tx);
            for (int w = 0; w < W && 2 * w < c->Ci; w++) {
                sb(b, "%*s            w%d_%d = dc_pk(inb ? t%d : 0.0f, ", ind, "", j, w, id[2 * w]);
                if (2 * w + 1 < c->Ci) sb(b, "inb ? t%d : 0.0f);\n", id[2 * w + 1]);
                else sb(b, "0.0f);\n");
            }
            sb(b, "%*s        }\n%*s    }\n", ind, "", ind, "");
        }
        for (int j = j0; j < ni && j < j0 + U; j++) {
            sb(b, "%*s    if (e%d < %d) {\n%*s        uint32_t *const o = &%s[e%d * %d];\n", ind, "", j, NPOS, ind, "", dst, j, c->SW);
            for (int w = 0; w < W; w += vw) {
                if (vw == 1) sb(b, "%*s        o[%d] = w%d_%d;\n", ind, "", w, j, w);
                else if (vw == 2) sb(b, "%*s        *(uint2 *)&o[%d] = make_uint2(w%d_%d, w%d_%d);\n", ind, "", w, j, w, j, w + 1);
                else sb(b, "%*s        *(uint4 *)&o[%d] = make_uint4(w%d_%d, w%d_%d, w%d_%d, w%d_%d);\n", ind, "", w, j, w, j, w + 1, j, w + 2, j, w + 3);
            }
            sb(b, "%*s    }\n", ind, "");
        }
        sb(b, "%*s}\n", ind, "");
    }
    free(tx);
}
/* the whole chunk at c0 into dst: unrolled, the loads of a batch of U elements, then their stores */
static void fst_all(sbuf *b, const jprog *p, const kern *k, const dplan *c, const char *c0, const char *dst, int ind)
{
    if (fst_pos_ok(p, k, c)) {
        fst_pos(b, k, c, dst, ind);
        return;
    }
    const int tot = fst_total(p, k, c), ni = (tot + c->nthr - 1) / c->nthr, U = c->U;
    for (int j0 = 0; j0 < ni; j0 += U) {
        sb(b, "%*s{\n", ind, "");
        for (int j = j0; j < ni && j < j0 + U; j++) fst_piece(b, p, k, c, c0, j, j * c->nthr, nullptr, ind + 4);
        for (int j = j0; j < ni && j < j0 + U; j++) fst_el(b, p, k, c, c0, dst, j, 2, ind + 4);
        sb(b, "%*s}\n", ind, "");
    }
}

/* the tail chunk (a 16-channel last step: 65 channels in 32-channel chunks pad to 96, the last chunk's upper 16 all zeros): its
   upper step's groups skipped at run time (a uniform branch: a peeled copy of the unrolled chunk slowed the 48 x 48 3^3 at 192^3
   25 %, the instruction cache), the packed weights' layout unchanged. Two or three chunks only: winding's 48 x 48, 48 x 32 at
   192^3 11-13 % faster, 65 x 32 4 %; its 112 x 56 at 96^3 (four chunks) 14 % slower (RTX PRO 4500). NWC_FWD_TAIL=0 off */
static int fwd_tail(const dplan *c)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_FWD_TAIL") && !strcmp(getenv("NWC_FWD_TAIL"), "0"));
    return on && c->ST == 1 && !c->sp && c->CK == 32 && c->Cip > 32 && c->Cip <= 96 && rup(c->Ci, 16) % 32 == 16;
}
/* the bf16 forward form's compute on one chunk (staged at c0): groups (16-channel step kc, tap) of
   mma, the ldmatrix base lb; between groups, the pieces of the next chunk's staging (stages 2): piece i's loads before group
   i * G / NI, its stores lag groups after (the last group at the latest) */
/* the shared slot of halo x position x (dplan PXE: along a strided x, the even positions first) */
static int halo_x(const dplan *c, int x) { return c->S[2] > 1 ? (x & 1 ? c->PXE : 0) + x / 2 : x; }
/* kq: the byte offset of 8-channel group q (tap q / (CK / 8), channels 8 (q % (CK / 8)) ..) for n tile j's rows; past the taps' groups,
   group q - 1's (the step's half 0: its weights zero) */
static uint32_t kq_off(const dplan *c, int q, int j)
{
    const int NGR = c->CK / 8, KH = (int)c->K[1], KW = (int)c->K[2];
    if (q >= c->T * NGR) q--;
    const int tap = q / NGR, cg = q % NGR, tz = tap / (KH * KW), ty = tap / KW % KH, tx = tap % KW;
    return (uint32_t)((((tz * c->PY + ty + c->S[1] * j) * c->PX + halo_x(c, tx)) * c->SW + cg * 4) * 4);
}
/* plan sw: the rows' two halves of K as an A fragment, the packed weights' rows 0 .. 7 (sw 3: 8 .. 15 and the second m tile's 0 .. 7
   too) as a B one */
static void fwd_sw_mma(sbuf *b, const dplan *c, int jj, int ind)
{
    sb(b, "%*s      const uint4 av = make_uint4(b0, b2, b1, b3); DC_MMA(%s0_%d, av, a0.x, a0.z);\n", ind, "", c->sw >= 2 ? "e" : "d", jj);
    if (c->sw == 3) sb(b, "%*s      DC_MMA(e1_%d, av, a0.y, a0.w); DC_MMA(e2_%d, av, a1.x, a1.z);\n", ind, "", jj, jj);
}
static void fwd_chunk(sbuf *b, const jprog *p, const kern *k, const dplan *c, int64_t KC, int ind)
{
    const int KH = (int)c->K[1], KW = (int)c->K[2], KS = c->sp ? 32 : 16, G = c->kq ? c->NS : c->CK / KS * c->T, tail = fwd_tail(c);
    const int NI = (fst_total(p, k, c) + c->nthr - 1) / c->nthr;
    sb(b, "%*s__syncthreads();\n", ind, "");
    if (c->ST == 1) {
        fst_all(b, p, k, c, "c0", "xs", ind);
        sb(b, "%*s__syncthreads();\n%*sconst uint32_t lb = lb0;\n", ind, "", ind, "");
    } else {
        sb(b, "%*sconst uint32_t lb = lb0 + (uint32_t)(it & 1) * %zuu;\n", ind, "", c->sbuf);
        sb(b, "%*suint32_t *const xn = xs + ((it + 1) & 1) * %zu;\n%*sconst int nx = c0 + %d < %lld, c1 = c0 + %d;\n", ind, "", c->sbuf / 4, ind,
           "", c->CK, (long long)c->Cip, c->CK);
    }
    /* kq: step s's halves h the chunk's 8-channel groups 2 s + h (tap, group), their rows' offsets apart by D: the lanes of half 1
       (lh) at lb + D, one register a distinct D (a group past the taps': half 0's rows, its weights zero) */
    int nkd = 0;
    uint32_t kd[64];
    if (c->kq) {
        sb(b, "%*sconst uint4 *wc = wa + it * %d;\n", ind, "", c->NS * 32);
        for (int s = 0; s < c->NS; s++) {
            const uint32_t d = kq_off(c, 2 * s + 1, 0) - kq_off(c, 2 * s, 0);
            int f = 0;
            for (int i = 0; i < nkd; i++) f |= kd[i] == d;
            if (!f) {
                if (nkd == 64) nwc_fail("conv kq: offsets");
                kd[nkd++] = d;
            }
        }
        for (int i = 0; i < nkd; i++) sb(b, "%*sconst uint32_t lq%d = lb + lh * %uu;\n", ind, "", i, kd[i]);
    } else
    sb(b, "%*sconst uint4 *wc = wa + (c0 >> %d) * 32;\n", ind, "", c->sp ? 5 : 4);
    if (c->sp) sb(b, "%*sconst uint32_t *ec = we + (c0 >> 5) * 32;\n", ind, "");
    const int lag = 2;
    for (int gi = 0, pl = 0, ps = 0; gi < G; gi++) {
        const int kc = gi / c->T, tap = gi % c->T, tz = tap / (KH * KW), ty = tap / KW % KH, tx = tap % KW;
        for (; c->ST == 2 && pl < NI && pl * G / NI <= gi; pl++) fst_piece(b, p, k, c, "c1", pl, pl * c->nthr, "nx", ind);
        if (tail && gi == c->T) sb(b, "%*sif (c0 < %lld) {\n", ind, "", (long long)(c->Cip - c->CK));
        sb(b, "%*s{\n", ind, "");
        if (c->kq) {
            const int64_t STOT = c->Cip / c->CK * c->NS;
            for (int i = 0; i < c->MT; i++) sb(b, "%*s    const uint4 a%d = __ldg(wc + %lld);\n", ind, "", i, (long long)((int64_t)i * STOT + gi) * 32);
            const uint32_t d = kq_off(c, 2 * gi + 1, 0) - kq_off(c, 2 * gi, 0);
            int li = 0;
            while (kd[li] != d) li++;
            for (int j = 0; j < c->NT; j += 2) {
                sb(b, "%*s    { uint32_t b0, b1, b2, b3;\n", ind, "");
                sb(b, "%*s      asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%u];\" : \"=r\"(b0), \"=r\"(b1), \"=r\"(b2), \"=r\"(b3) : \"r\"(lq%d));\n",
                   ind, "", kq_off(c, 2 * gi, j), li);
                if (c->sw) fwd_sw_mma(b, c, j / 2, ind);
                for (int i = 0; !c->sw && i < c->MT; i++)
                    sb(b, "%*s      DC_MMA(d%d_%d, a%d, b0, b1); DC_MMA(d%d_%d, a%d, b2, b3);\n", ind, "", i, j, i, i, j + 1, i);
                sb(b, "%*s    }\n", ind, "");
            }
            sb(b, "%*s}\n", ind, "");
            for (; c->ST == 2 && ps < pl && (ps * G / NI + lag <= gi || gi == G - 1); ps++) fst_el(b, p, k, c, "c1", "xn", ps, 2, ind);
            continue;
        }
        for (int i = 0; i < c->MT; i++)
            sb(b, "%*s    const uint4 a%d = __ldg(wc + %lld);\n", ind, "", i, (long long)(((int64_t)i * c->T + tap) * KC + kc) * 32);
        for (int i = 0; c->sp && i < c->MT; i++)
            sb(b, "%*s    const uint32_t e%d = __ldg(ec + %lld);\n", ind, "", i, (long long)(((int64_t)i * c->T + tap) * KC + kc) * 32);
        for (int j = 0; c->sp && j < c->NT; j += 2) {   /* B: channels 0..15 then 16..31 of the step, two ldmatrix */
            const int off = (((tz * c->PY + ty + c->S[1] * j) * c->PX + halo_x(c, tx)) * c->SW + kc * 16) * 4;
            sb(b, "%*s    { uint32_t b0, b1, b2, b3, h0, h1, h2, h3;\n", ind, "");
            sb(b, "%*s      asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b0), \"=r\"(b1), \"=r\"(b2), \"=r\"(b3) : \"r\"(lb));\n", ind, "", off);
            sb(b, "%*s      asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(h0), \"=r\"(h1), \"=r\"(h2), \"=r\"(h3) : \"r\"(lb));\n", ind, "", off + 32);
            for (int i = 0; i < c->MT; i++)
                sb(b, "%*s      DC_SPMMA(d%d_%d, a%d, b0, b1, h0, h1, e%d); DC_SPMMA(d%d_%d, a%d, b2, b3, h2, h3, e%d);\n", ind, "", i, j, i, i, i, j + 1, i, i);
            sb(b, "%*s    }\n", ind, "");
        }
        for (int j = 0; !c->sp && j < c->NT; j += 2) {
            const int off = (((tz * c->PY + ty + c->S[1] * j) * c->PX + halo_x(c, tx)) * c->SW + kc * 8) * 4;
            sb(b, "%*s    { uint32_t b0, b1, b2, b3;\n", ind, "");
            sb(b, "%*s      asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b0), \"=r\"(b1), \"=r\"(b2), \"=r\"(b3) : \"r\"(lb));\n", ind, "", off);
            if (c->sw)   /* (the rows' two halves of K as an A fragment; the packed weights' rows 0 .. 7 as a B one) */
                fwd_sw_mma(b, c, j / 2, ind);
            for (int i = 0; !c->sw && i < c->MT; i++)
                sb(b, "%*s      DC_MMA(d%d_%d, a%d, b0, b1); DC_MMA(d%d_%d, a%d, b2, b3);\n", ind, "", i, j, i, i, j + 1, i);
            sb(b, "%*s    }\n", ind, "");
        }
        sb(b, "%*s}\n", ind, "");
        for (; c->ST == 2 && ps < pl && (ps * G / NI + lag <= gi || gi == G - 1); ps++) fst_el(b, p, k, c, "c1", "xn", ps, 2, ind);
        if (tail && gi == G - 1) sb(b, "%*s}\n", ind, "");
    }
}
/* tk: one input channel, the taps the mma's K. The staged halo as fst_all leaves it (channel 0 the low half of a position's
   first word); B's K 2t, 2t + 1, 2t + 8, 2t + 9 (+ 16 the second step) at voxel g are the input at those taps, each lane's 8 taps'
   offsets computed once (a tap past T: tap 0, its weight zero); A, every m tile's 2 steps, in registers */
static void fwd_tk(sbuf *b, const jprog *p, const kern *k, const dplan *c)
{
    const int KH = (int)c->K[1], KW = (int)c->K[2];
    sb(b, "    const uint4 *wt = (const uint4 *)b%d + (int64_t)(cb * %d + wm * %d) * 64 + l;\n", k->aux, c->BM / 16, c->MT);
    for (int i = 0; i < c->MT; i++) sb(b, "    const uint4 a%d_0 = __ldg(wt + %d), a%d_1 = __ldg(wt + %d);\n", i, i * 64, i, i * 64 + 32);
    sb(b, "    const uint16_t *xh = (const uint16_t *)xs + ((rz * %d + ry) * %d + g) * %d;\n", c->PY, c->PX, c->SW * 2);
    for (int q = 0; q < 8; q++) {
        char kk[32];
        snprintf(kk, sizeof kk, "(%d + 2 * t + %d)", (q >> 2) * 16 + (q >> 1 & 1) * 8, q & 1);
        sb(b, "    const int o%d = %s < %d ? (((%s / %d) * %d + %s / %d %% %d) * %d + %s %% %d) * %d : 0;\n", q, kk, c->T, kk, KH * KW, c->PY, kk,
           KW, KH, c->PX, kk, KW, c->SW * 2);
    }
    sb(b, "    if (act) {\n        const int c0 = 0;\n        (void)c0;\n");
    fst_all(b, p, k, c, "c0", "xs", 8);
    sb(b, "        __syncthreads();\n");
    for (int j = 0; j < c->NT; j++) {
        const int jo = j * c->PX * c->SW * 2;
        sb(b, "        {\n");
        for (int s2 = 0; s2 < 2; s2++)
            sb(b, "            const uint32_t b%d_0 = (uint32_t)xh[o%d + %d] | (uint32_t)xh[o%d + %d] << 16, b%d_1 = (uint32_t)xh[o%d + %d] | (uint32_t)xh[o%d + %d] << 16;\n",
               s2, 4 * s2, jo, 4 * s2 + 1, jo, s2, 4 * s2 + 2, jo, 4 * s2 + 3, jo);
        for (int i = 0; i < c->MT; i++) sb(b, "            DC_MMA(d%d_%d, a%d_0, b0_0, b0_1); DC_MMA(d%d_%d, a%d_1, b1_0, b1_1);\n", i, j, i, i, j, i);
        sb(b, "        }\n");
    }
    sb(b, "    }\n");
}
/* plan sw 2: the sums (e: voxel g of tiles 2 j + h, channel 2 t + x, fwd_epilogue_sw) in the plain form's layout (d of tile j: channel
   g, voxel 2 t + x; its channels 8 .. 15 are none): lane (g, t)'s value x is channel g % 2 of lane (2 t + x, g / 2) */
_Atomic int nwc_sw_turns;   /* (such kernels emitted: conv_test.c) */
static void fwd_sw_turn(sbuf *b, const dplan *c)
{
    nwc_sw_turns++;
    sb(b, "    const int sl0 = (l & 3) << 3 | l >> 3, sl1 = sl0 + 4;\n");
    for (int j = 0; j < c->NT; j++)
        for (int r = 0; r < 4 * c->MT; r++) {   /* (r: m tile r / 4, its channels 8 (r / 2 % 2) + g, voxel 2 t + r % 2) */
            const int e = r / 2, x = r % 2;
            if (e >= (c->sw == 3 ? 3 : 1)) {
                sb(b, "    float d%d_%d_%d = 0.f;\n", r / 4, j, r % 4);
                continue;
            }
            sb(b, "    float d%d_%d_%d;\n    {\n        const float p0 = __shfl_sync(0xffffffffu, e%d_%d_%d, sl%d), p1 = __shfl_sync(0xffffffffu, e%d_%d_%d, sl%d);\n", r / 4, j, r % 4, e, j / 2,
               2 * (j % 2), x, e, j / 2, 2 * (j % 2) + 1, x);
            sb(b, "        d%d_%d_%d = l >> 2 & 1 ? p1 : p0;\n    }\n", r / 4, j, r % 4);
        }
}
static void emit_fwd_bf16(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KS = c->sp ? 32 : 16;   /* channels an mma step (sp: m16n8k32 on 2:4 weights) */
    const int64_t KC = c->Cip / KS;
    header(b, p, ki, c->nthr, c->MB);
    sb(b, "    extern __shared__ uint32_t xs[];\n");
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3, wm = w %% %d, wn = w / %d;\n", c->WM, c->WM);
    tile_of(b, c, "blockIdx.x");
    mask_act(b, k, c);
    sb(b, "    const int cb = blockIdx.y, r0 = wn * %d, rz = r0 / %d, ry = r0 %% %d;\n", c->NT, c->TY, c->TY);
    /* ldmatrix x4: matrix m = l >> 3 is n tile (m >> 1) of the pair, k half (m & 1); row l & 7 the voxel */
    if (c->str && c->kq)
        sb(b, "    const uint32_t lh = l >> 3 & 1, lb0 = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)((((%d * rz * %d + %d * (ry + (l >> 4 & 1))) * %d + (l & 7)) * %d) * 4);\n",
           c->S[0], c->PY, c->S[1], c->PX, c->SW);
    else if (c->str)   /* (row l & 7 of a tap: x position S (l & 7), the halo slot l & 7 along a strided x: dplan PXE) */
        sb(b, "    const uint32_t lb0 = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)((((%d * rz * %d + %d * (ry + (l >> 4 & 1))) * %d + (l & 7)) * %d + (l >> 3 & 1) * 4) * 4);\n",
           c->S[0], c->PY, c->S[1], c->PX, c->SW);
    else if (c->kq)   /* (the K half a lane's row is in: added per step, lh) */
        sb(b, "    const uint32_t lh = l >> 3 & 1, lb0 = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)((((rz * %d + ry + (l >> 4 & 1)) * %d + (l & 7)) * %d) * 4);\n",
           c->PY, c->PX, c->SW);
    else
        sb(b, "    const uint32_t lb0 = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)((((rz * %d + ry + (l >> 4 & 1)) * %d + (l & 7)) * %d + (l >> 3 & 1) * 4) * 4);\n",
           c->PY, c->PX, c->SW);
    sb(b, "    const uint4 *wa = (const uint4 *)b%d + ((int64_t)(cb * %d + wm * %d) * %lld) * 32 + l;\n", k->aux, c->BM / 16, c->MT,
       (long long)(c->kq ? c->Cip / c->CK * c->NS : c->T * KC));
    if (c->sp)   /* the metadata: a word a lane after the fragments */
        sb(b, "    const uint32_t *we = (const uint32_t *)b%d + %lldll + ((int64_t)(cb * %d + wm * %d) * %lld) * 32 + l;\n", k->aux,
           (long long)(c->Cop / 16 * c->T * KC * 128), c->BM / 16, c->MT, (long long)(c->T * KC));
    for (int i = 0; i < (c->sw == 3 ? 3 : c->MT); i++)
        for (int j = 0; j < (c->sw ? c->NT / 2 : c->NT); j++)
            for (int r = 0; r < 4; r++) sb(b, "%s%c%d_%d_%d = 0.f%s", r ? ", " : "    float ", c->sw >= 2 ? 'e' : 'd', i, j, r, r == 3 ? ";\n" : "");
    if (c->tk) {
        fwd_tk(b, p, k, c);
        fwd_epilogue(b, p, k, c, c->WM, 0);
        return;
    }
    sb(b, "    if (act) {\n");
    if (c->ST == 2) fst_all(b, p, k, c, "0", "xs", 4);
    sb(b, "    for (int c0 = 0, it = 0; c0 < %lld; c0 += %d, it++) {\n", (long long)c->Cip, c->CK);
    fwd_chunk(b, p, k, c, KC, 8);
    sb(b, "    }\n    }\n");
    if (c->sw >= 2) fwd_sw_turn(b, c);
    if (c->sw == 1) fwd_epilogue_sw(b, p, k, c);
    else fwd_epilogue(b, p, k, c, c->WM, 0);
}
/* mx with an input stored e2m1 (NWC_ACT=mx4; cl a multiple of 8): every e2m1 value is an e4m3 one under the same block scale, so
   staging widens the codes (8 nibbles a word load, a byte permute through the 8 magnitudes and the sign bits) and the kernel is
   the e4m3 one: chunk cc's codes into the stage at byte offset bo, zero outside */
/* (the batched copy's addresses, the same for every chunk, made once before the chunk loop: each of a thread's words its
   byte offset from the tile's corner in 32 bits, ~0 outside - per chunk each load took ~90 instructions of 64-bit index
   arithmetic on the shape's parameters and a branch, the stage at x3.2 the mma's floor in S2's 64 x 32 at 66x512^2.
   NWC_W4_HOIST=0: not) */
static int w4_hoist(const dplan *c, int64_t cl)
{
    const char *e = getenv("NWC_W4_HOIST");
    const int NI = (c->PZ * c->PY * c->PX * 4 + c->nthr - 1) / c->nthr;
    const int64_t span = ((int64_t)(c->PZ + 1) * c->X[1] * c->X[2] + (int64_t)(c->PY + 1) * c->X[2] + c->PX + 1) * (cl / 2) + cl;
    const char *be = getenv("NWC_W4_BATCH");
    return !(e && !strcmp(e, "0")) && !(be && !strcmp(be, "0")) && NI <= 16 && c->ST == 1 && cl % 8 == 0 && span < (1ll << 31);
}
static void mx4_hoist(sbuf *b, const dplan *c, int s, int64_t cl, int ind)
{
    const int NPOS = c->PZ * c->PY * c->PX, NE = NPOS * 4, NI = (NE + c->nthr - 1) / c->nthr;
    const int sz = c->str ? c->S[0] : 1, sy = c->str ? c->S[1] : 1, sx = c->str ? c->S[2] : 1;
    sb(b, "%*sconst uint8_t *const w4b = b%d + (((n * %lld + (%d * z0 - %d)) * %lld + (%d * y0 - %d)) * %lld + (%d * x0 - %d)) * %lld;\n", ind, "", s,
       (long long)c->X[0], sz, (int)c->P[0], (long long)c->X[1], sy, (int)c->P[1], (long long)c->X[2], sx, (int)c->P[2], (long long)(cl / 2));
    for (int r = 0; r < NI; r++) {
        sb(b, "%*suint32_t w4o%d = ~0u;\n%*s{\n%*s    const int e = threadIdx.x + %d, q = e >> 2, wd = e & 3;\n", ind, "", r, ind, "", ind, "", r * c->nthr);
        halo_pos(b, c, "q", ind + 4);
        sb(b, "%*s    if (e < %d && inb) w4o%d = ((uint32_t)(pz * %lld + py) * %lldu + (uint32_t)px) * %lldu + 4u * (uint32_t)wd;\n", ind, "", NE, r,
           (long long)c->X[1], (long long)c->X[2], (long long)(cl / 2));
        sb(b, "%*s}\n", ind, "");
    }
}
static void mx4_copy(sbuf *b, const dplan *c, int s, int64_t cl, const char *cc, const char *bo, int ind)
{
    const int NPOS = c->PZ * c->PY * c->PX, NE = NPOS * 4, NI = (NE + c->nthr - 1) / c->nthr;
    if (w4_hoist(c, cl)) {
        sb(b, "%*s{\n", ind, "");
        for (int r = 0; r < NI; r++)
            sb(b, "%*s    const uint32_t w4r%d = w4o%d != ~0u && %s + 8 * ((threadIdx.x + %d) & 3) < %lld ? __ldg((const uint32_t *)(w4b + w4o%d + (%s >> 1))) : 0u;\n",
               ind, "", r, r, cc, r * c->nthr, (long long)cl, r, cc);
        for (int r = 0; r < NI; r++) {
            sb(b, "%*s    {\n%*s        const int e = threadIdx.x + %d, q = e >> 2, wd = e & 3;\n", ind, "", ind, "", r * c->nthr);
            sb(b, "%*s        uint32_t x = w4r%d, w0, w1;\n", ind, "", r);
            sb(b, "%*s        asm(\"prmt.b32 %%0, %%1, %%2, %%3;\" : \"=r\"(w0) : \"r\"(0x3c383000u), \"r\"(0x4c484440u), \"r\"(x & 0x7777u));\n", ind, "");
            sb(b, "%*s        asm(\"prmt.b32 %%0, %%1, %%2, %%3;\" : \"=r\"(w1) : \"r\"(0x3c383000u), \"r\"(0x4c484440u), \"r\"(x >> 16 & 0x7777u));\n", ind, "");
            sb(b, "%*s        w0 |= (x & 0x8u) << 4 | (x & 0x80u) << 8 | (x & 0x800u) << 12 | (x & 0x8000u) << 16;\n", ind, "");
            sb(b, "%*s        x >>= 16;\n%*s        w1 |= (x & 0x8u) << 4 | (x & 0x80u) << 8 | (x & 0x800u) << 12 | (x & 0x8000u) << 16;\n", ind, "", ind, "");
            sb(b, "%*s        if (e < %d) *(uint2 *)((uint8_t *)xs + %s + (uint32_t)(q * %d + 2 * wd) * 4u) = make_uint2(w0, w1);\n%*s    }\n", ind, "", NE, bo, c->SW, ind, "");
        }
        sb(b, "%*s}\n", ind, "");
        return;
    }
    /* (a thread's words all loaded before any is widened and stored: the loop took one load's latency an element, the stage's
       copy at x4.7 the e4m3 mma's floor - store-only mode's 64 x 32 at 512^3. NWC_W4_BATCH=0: one after another) */
    const char *be = getenv("NWC_W4_BATCH");
    if (!(be && !strcmp(be, "0")) && NI <= 16) {
        sb(b, "%*s{\n", ind, "");
        for (int r = 0; r < NI; r++) {
            sb(b, "%*s    uint32_t w4r%d = 0u;\n%*s    {\n%*s        const int e = threadIdx.x + %d, q = e >> 2, wd = e & 3;\n", ind, "", r, ind, "", ind, "", r * c->nthr);
            halo_pos(b, c, "q", ind + 8);
            sb(b, "%*s        if (e < %d && inb && %s + 8 * wd < %lld) w4r%d = __ldg((const uint32_t *)(b%d + ((((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + %s + 8 * wd) / 2));\n",
               ind, "", NE, cc, (long long)cl, r, s, (long long)c->X[0], (long long)c->X[1], (long long)c->X[2], (long long)cl, cc);
            sb(b, "%*s    }\n", ind, "");
        }
        for (int r = 0; r < NI; r++) {
            sb(b, "%*s    {\n%*s        const int e = threadIdx.x + %d, q = e >> 2, wd = e & 3;\n", ind, "", ind, "", r * c->nthr);
            sb(b, "%*s        uint32_t x = w4r%d, w0, w1;   /* (w4r: x0 is the tile's) */\n", ind, "", r);
            sb(b, "%*s        asm(\"prmt.b32 %%0, %%1, %%2, %%3;\" : \"=r\"(w0) : \"r\"(0x3c383000u), \"r\"(0x4c484440u), \"r\"(x & 0x7777u));\n", ind, "");
            sb(b, "%*s        asm(\"prmt.b32 %%0, %%1, %%2, %%3;\" : \"=r\"(w1) : \"r\"(0x3c383000u), \"r\"(0x4c484440u), \"r\"(x >> 16 & 0x7777u));\n", ind, "");
            sb(b, "%*s        w0 |= (x & 0x8u) << 4 | (x & 0x80u) << 8 | (x & 0x800u) << 12 | (x & 0x8000u) << 16;\n", ind, "");
            sb(b, "%*s        x >>= 16;\n%*s        w1 |= (x & 0x8u) << 4 | (x & 0x80u) << 8 | (x & 0x800u) << 12 | (x & 0x8000u) << 16;\n", ind, "", ind, "");
            sb(b, "%*s        if (e < %d) *(uint2 *)((uint8_t *)xs + %s + (uint32_t)(q * %d + 2 * wd) * 4u) = make_uint2(w0, w1);\n%*s    }\n", ind, "", NE, bo, c->SW, ind, "");
        }
        sb(b, "%*s}\n", ind, "");
        return;
    }
    sb(b, "%*sfor (int e = threadIdx.x; e < %d; e += %d) {\n", ind, "", NE, c->nthr);
    sb(b, "%*s    const int q = e >> 2, wd = e & 3;\n", ind, "");
    halo_pos(b, c, "q", ind + 4);
    sb(b, "%*s    const int ok = inb && %s + 8 * wd < %lld;\n", ind, "", cc, (long long)cl);
    sb(b, "%*s    uint32_t x = ok ? __ldg((const uint32_t *)(b%d + ((((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + %s + 8 * wd) / 2)) : 0u, w0, w1;\n", ind,
       "", s, (long long)c->X[0], (long long)c->X[1], (long long)c->X[2], (long long)cl, cc);
    sb(b, "%*s    asm(\"prmt.b32 %%0, %%1, %%2, %%3;\" : \"=r\"(w0) : \"r\"(0x3c383000u), \"r\"(0x4c484440u), \"r\"(x & 0x7777u));\n", ind, "");
    sb(b, "%*s    asm(\"prmt.b32 %%0, %%1, %%2, %%3;\" : \"=r\"(w1) : \"r\"(0x3c383000u), \"r\"(0x4c484440u), \"r\"(x >> 16 & 0x7777u));\n", ind, "");
    sb(b, "%*s    w0 |= (x & 0x8u) << 4 | (x & 0x80u) << 8 | (x & 0x800u) << 12 | (x & 0x8000u) << 16;\n", ind, "");
    sb(b, "%*s    x >>= 16;\n%*s    w1 |= (x & 0x8u) << 4 | (x & 0x80u) << 8 | (x & 0x800u) << 12 | (x & 0x8000u) << 16;\n", ind, "", ind, "");
    sb(b, "%*s    *(uint2 *)((uint8_t *)xs + %s + (uint32_t)(q * %d + 2 * wd) * 4u) = make_uint2(w0, w1);\n%*s}\n", ind, "", bo, c->SW, ind, "");
}

/* mx with an expression the staging rounds (kern dmx 3: e4m3, 4: e2m1, as nwc_act_staged's reference stores it): 4 lanes a
   halo position, 8 channels each, evaluate it, their block's scale from the shuffled maximum (mxq.inc nwc_mxq), the rounded
   values' e4m3 codes (e2m1 values are e4m3 ones) and the scale byte straight into the stage at byte offset bo; zero outside.
   mx 2 (e2m1 on the kind::mxf4 mma): 8 lanes a position (64 channels), a word of 8 e2m1 codes each as a stored e2m1 tensor
   lies, the two blocks' scales (lanes 0..3, 4..7) the position's 16-bit word; tp: 4 lanes (32 channels), 16 bytes and a scale
   byte a position */
/* mxq_stage's prefetch: element e's (an expression of e: %d the threads) stored codes and scale byte into pf_u, pf_s, as its
   loop loads them */
static void mxq_stage_ld(sbuf *b, const kern *k, const dplan *c, const char *cc, const char *ef, int LP, int NPOS, int ind)
{
    const xn *ld = &k->p.x[k->sxl - 1];
    const jslot *q = &k->p.prog->slot[ld->a];
    const int s = ld->a, bw = (int)q->dt == ST_BF16 ? 1 : nwc_slot_bw(q);
    const long long so = (long long)nwc_slot_so(q), cl = (long long)q->cl;
    char e[64];
    snprintf(e, sizeof e, ef, c->nthr);
    sb(b, "%*sconst int q0 = %s / %d, part = %s %% %d, q = q0 < %d ? q0 : %d;\n", ind, "", e, LP, e, LP, NPOS, NPOS - 1);
    halo_pos(b, c, "q", ind);
    sb(b, "%*sconst int64_t v0 = n, v2 = iz < 0 ? 0 : iz < %lld ? iz : %lld, v3 = iy < 0 ? 0 : iy < %lld ? iy : %lld, v4 = ix < 0 ? 0 : ix < %lld ? ix : %lld;\n",
       ind, "", (long long)c->X[0], (long long)c->X[0] - 1, (long long)c->X[1], (long long)c->X[1] - 1, (long long)c->X[2], (long long)c->X[2] - 1);
    sb(b, "%*sconst int c8 = %s + 8 * part, o8 = c8 < %lld;\n", ind, "", cc, cl);
    sb(b, "%*sconst int64_t i8 = (((v0 * %lld + v2) * %lld + v3) * %lld + v4) * %lld + (o8 ? c8 : 0);\n", ind, "", (long long)c->X[0], (long long)c->X[1],
       (long long)c->X[2], cl);
    if ((int)q->dt == ST_BF16) sb(b, "%*spf_u = o8 ? __ldg((const uint4 *)(b%d + i8)) : make_uint4(0u, 0u, 0u, 0u);\n", ind, "", s);
    else {
        sb(b, "%*spf_s = o8 ? (uint32_t)b%d[%lldll + i8 / %d] : 127u;\n", ind, "", s, so, bw);
        if ((int)q->dt == ST_MX4) sb(b, "%*spf_u = o8 ? __ldg((const uint32_t *)(b%d + i8 / 2)) : 0u;\n", ind, "", s);
        else sb(b, "%*spf_u = o8 ? __ldg((const uint2 *)(b%d + i8)) : make_uint2(0u, 0u);\n", ind, "", s);
    }
}
static void mxq_stage(sbuf *b, const kern *k, const dplan *c, const char *cc, const char *bo, int ind)
{
    /* (fewer channels than a chunk: LP = 4, 2 or 1 lanes a position, the rest of its 32 bytes zeros) */
    const int f4 = c->mx == 2, LP = c->Ci <= 8 ? 1 : c->Ci <= 16 ? 2 : c->Ci <= 32 || (!f4 && !c->sp) || c->tp ? 4 : 8, NPOS = c->PZ * c->PY * c->PX, NE = (int)rup((int64_t)NPOS * LP, 32);
    const long long Ci = (long long)c->Ci;
    /* (what depends on the channel alone - a GN's mean, rstd, gamma, beta, a bias: 5 loads an element - computed once before
       the loop: a thread's part, so its 8 channels, are the same in every iteration where the threads are a multiple of LP.
       The ink net's at 192^3 / 96^3, RTX 5060 Ti: 32 x 32 6.71 -> 5.73 ms, 64 x 64 3.74 -> 3.06, 64 x 256 4.07 -> 3.65, the
       same bits. NWC_MXQ_HOIST=0: not) */
    const char *hze = getenv("NWC_MXQ_HOIST");
    const int hoist = c->nthr % LP == 0 && !(hze && !strcmp(hze, "0"));
    char tok[64] = "";
    if (k->sxl) nwc_cu_load_text(tok, sizeof tok, k->p.prog, k->p.x[k->sxl - 1].a, k->p.x[k->sxl - 1].b);
    char *body[8] = {0};
    if (hoist) {
        sbuf pre = {0};
        int any = 0;
        sb(&pre, "%s", "");
        for (int j = 0; j < 8; j++) {
            char rep[8], px[8];
            snprintf(rep, sizeof rep, "xd%d", j), snprintf(px, sizeof px, "h%d_", j);
            char *t = sub_text(k, k->ga, ind + 12, k->sxl ? tok : nullptr, rep);
            sb(&pre, "%*s    const int64_t h%d_v1 = %s + 8 * (threadIdx.x %% %d) + %d < %lld ? %s + 8 * (threadIdx.x %% %d) + %d : %lld;\n", ind, "", j, cc, LP, j, Ci, cc, LP, j, Ci - 1);
            int nh;
            body[j] = hoist_chan(t, "v1", px, &pre, &nh);
            any |= nh > 0;
            free(t);
        }
        if (any) sb(b, "%s", pre.s);   /* (in the caller's scope: a stage's block, one staging in it) */
        else
            for (int j = 0; j < 8; j++) free(body[j]), body[j] = nullptr;
        free(pre.s);
    }
    const int hz = body[0] != nullptr;
    /* (a stored input: each iteration's codes and scale loaded an iteration ahead - the loop otherwise waits on every load, 2
       blocks an SM. NWC_MXQ_PF=0: not) */
    const char *pfe = getenv("NWC_MXQ_PF");
    const int pf = k->sxl && !(pfe && !strcmp(pfe, "0"));
    const xn *sld = k->sxl ? &k->p.x[k->sxl - 1] : nullptr;
    const jslot *sq = sld ? &k->p.prog->slot[sld->a] : nullptr;
    const char *pft = !sq ? "" : (int)sq->dt == ST_BF16 ? "uint4" : (int)sq->dt == ST_MX4 ? "uint32_t" : "uint2";
    if (pf) {
        const char *pfz = !strcmp(pft, "uint4") ? "make_uint4(0u, 0u, 0u, 0u)" : !strcmp(pft, "uint2") ? "make_uint2(0u, 0u)" : "0u";
        sb(b, "%*s%s pf_u = %s;\n%*suint32_t pf_s = 127u;\n", ind, "", pft, pfz, ind, "");
        sb(b, "%*sif (threadIdx.x < %d) {\n", ind, "", NE);
        mxq_stage_ld(b, k, c, cc, "threadIdx.x", LP, NPOS, ind + 4);
        sb(b, "%*s}\n", ind, "");
    }
    sb(b, "%*sfor (int e = threadIdx.x; e < %d; e += %d) {\n", ind, "", NE, c->nthr);   /* (whole warps: the shuffles) */
    if (pf) {
        sb(b, "%*s    const %s u8 = pf_u;\n%*s    const uint32_t s8b = pf_s;\n", ind, "", pft, ind, "");
        sb(b, "%*s    if (e + %d < %d) {\n", ind, "", c->nthr, NE);
        mxq_stage_ld(b, k, c, cc, "(e + %d)", LP, NPOS, ind + 8);
        sb(b, "%*s    }\n", ind, "");
    }
    sb(b, "%*s    const int q0 = e / %d, part = e %% %d, q = q0 < %d ? q0 : %d;\n", ind, "", LP, LP, NPOS, NPOS - 1);
    halo_pos(b, c, "q", ind + 4);
    sb(b, "%*s    const int64_t v0 = n, v2 = iz < 0 ? 0 : iz < %lld ? iz : %lld, v3 = iy < 0 ? 0 : iy < %lld ? iy : %lld, v4 = ix < 0 ? 0 : ix < %lld ? ix : %lld;\n",
       ind, "", (long long)c->X[0], (long long)c->X[0] - 1, (long long)c->X[1], (long long)c->X[1] - 1, (long long)c->X[2], (long long)c->X[2] - 1);
    sb(b, "%*s    float x0, x1, x2, x3, x4, x5, x6, x7;\n%*s    uint32_t am = 0;\n", ind, "", ind, "");
    if (k->sxl) {   /* the stored load: 8 codes (a word or two) and their scale, decoded as nwc_ld8 / nwc_ld4 */
        const xn *ld = &k->p.x[k->sxl - 1];
        const jslot *q = &k->p.prog->slot[ld->a];
        const int f4 = (int)q->dt == ST_MX4, s = ld->a, bw = (int)q->dt == ST_BF16 ? 1 : nwc_slot_bw(q);
        const long long so = (long long)nwc_slot_so(q), cl = (long long)q->cl;
        if (!pf) {
            sb(b, "%*s    const int c8 = %s + 8 * part, o8 = c8 < %lld;\n", ind, "", cc, cl);
            sb(b, "%*s    const int64_t i8 = (((v0 * %lld + v2) * %lld + v3) * %lld + v4) * %lld + (o8 ? c8 : 0);\n", ind, "", (long long)c->X[0],
               (long long)c->X[1], (long long)c->X[2], cl);
        }
        if ((int)q->dt == ST_BF16) {   /* (8 bf16: a 16-byte load) */
            if (!pf) sb(b, "%*s    const uint4 u8 = o8 ? __ldg((const uint4 *)(b%d + i8)) : make_uint4(0u, 0u, 0u, 0u);\n", ind, "", s);
            for (int j = 0; j < 8; j++)
                sb(b, "%*s    const float xd%d = nwc_float(%s);\n", ind, "", j, (const char *[]){"u8.x << 16", "u8.x & 0xffff0000u", "u8.y << 16", "u8.y & 0xffff0000u",
                                                                                   "u8.z << 16", "u8.z & 0xffff0000u", "u8.w << 16", "u8.w & 0xffff0000u"}[j]);
        } else {
            if (pf) sb(b, "%*s    const float s8 = nwc_mx_scale(s8b);\n", ind, "");
            else sb(b, "%*s    const float s8 = nwc_mx_scale(o8 ? b%d[%lldll + i8 / %d] : 127u);\n", ind, "", s, so, bw);
            if (f4) {
                if (!pf) sb(b, "%*s    const uint32_t u8 = o8 ? __ldg((const uint32_t *)(b%d + i8 / 2)) : 0u;\n", ind, "", s);
                for (int j = 0; j < 8; j++) sb(b, "%*s    const float xd%d = nwc_e2m1_dec(u8 >> %d & 15u) * s8;\n", ind, "", j, 4 * j);
            } else {
                if (!pf) sb(b, "%*s    const uint2 u8 = o8 ? __ldg((const uint2 *)(b%d + i8)) : make_uint2(0u, 0u);\n", ind, "", s);
                for (int j = 0; j < 8; j += 2)
                    sb(b, "%*s    const float2 xp%d = dc_d_e4m3x2(u8.%c >> %d);\n%*s    const float xd%d = xp%d.x * s8, xd%d = xp%d.y * s8;\n", ind, "", j,
                       j < 4 ? 'x' : 'y', 8 * (j % 4), ind, "", j, j, j + 1, j);
            }
        }
    }
    sb(b, "%*s    if (%s + 8 * part < %lld) {   /* (a block past the channels: zeros, nothing evaluated) */\n", ind, "", cc, Ci);
    for (int j = 0; j < 8; j++) {
        char dst[8], rep[8];
        snprintf(dst, sizeof dst, "x%d", j), snprintf(rep, sizeof rep, "xd%d", j);
        sb(b, "%*s    {\n%*s        const int ch = %s + 8 * part + %d;\n", ind, "", ind, "", cc, j);
        sb(b, "%*s        const int64_t v1 = ch < %lld ? ch : %lld;\n", ind, "", Ci, Ci - 1);
        if (hz) {
            sb(b, "%*s        {\n%s%*s            %s = t%d;\n%*s        }\n", ind, "", body[j], ind, "", dst, k->ga, ind, "");
            free(body[j]);
        } else value_sub(b, k, k->ga, dst, ind + 8, k->sxl ? tok : nullptr, rep);
        sb(b, "%*s        x%d = nwc_mx_ftz(inb && ch < %lld ? x%d : 0.0f);\n", ind, "", j, Ci, j);
        sb(b, "%*s        const uint32_t a = nwc_bits(x%d) & 0x7fffffffu;\n%*s        am = a > am ? a : am;\n%*s    }\n", ind, "", j, ind, "", ind, "");
    }
    sb(b, "%*s    } else x0 = x1 = x2 = x3 = x4 = x5 = x6 = x7 = 0.0f;\n", ind, "");
    for (int m = 1; m < LP && (m < 4 || (c->sp && !f4)); m <<= 1)   /* (sp e4m3: the 64 channels one block, scale_vec::1X) */
        sb(b, "%*s    { const uint32_t a = __shfl_xor_sync(0xffffffffu, am, %d); am = a > am ? a : am; }\n", ind, "", m);
    sb(b, "%*s    const int qe = nwc_mx_e(am, %d);\n%*s    const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n", ind, "", c->sq == 4, ind, "");
    sb(b, "%*s    float y0 = x0 * qm, y1 = x1 * qm, y2 = x2 * qm, y3 = x3 * qm, y4 = x4 * qm, y5 = x5 * qm, y6 = x6 * qm, y7 = x7 * qm;\n", ind, "");
    if (k->sqseed) {   /* stochastic rounding (a gradient): element (n, ch, z, y, x)'s uniform keyed by its row-major flat index */
        sb(b, "%*s    const uint64_t fi = (uint64_t)((((v0 * %lld + %s + 8 * part) * %lld + v2) * %lld + v3) * %lld + v4);\n", ind, "", Ci, cc,
           (long long)c->X[0], (long long)c->X[1], (long long)c->X[2]);
        for (int j = 0; j < 8; j++)
            sb(b, "%*s    y%d = nwc_q_%s(y%d, nwc_sr_uc(%s, fi, %d, %lldull), 1);\n", ind, "", j, c->sq == 4 ? "e2m1" : "e4m3", j,
               nwc_srseed(k->sqseed), j, (long long)c->X[0] * c->X[1] * c->X[2]);
    }
    if (f4) {   /* e2m1 codes as they are */
        sb(b, "%*s    const uint32_t xq = dc_e2m1x2(y0, y1) | dc_e2m1x2(y2, y3) << 8 | dc_e2m1x2(y4, y5) << 16 | dc_e2m1x2(y6, y7) << 24;\n", ind, "");
        sb(b, "%*s    if (q0 < %d) {\n", ind, "", NPOS);
        sb(b, "%*s        uint8_t *const xp = (uint8_t *)xs + %s + (uint32_t)q * %du;\n", ind, "", bo, c->SW * 4);
        sb(b, "%*s        ((uint32_t *)xp)[part] = xq;\n", ind, "");
        if (c->tp) {   /* (16 bytes: words past LP zero; the scale a byte) */
            if (LP < 4) sb(b, "%*s        if (part == %d) { ((uint32_t *)xp)[%d] = 0u;%s }\n", ind, "", LP - 1, LP, LP == 1 ? " ((uint32_t *)xp)[2] = ((uint32_t *)xp)[3] = 0u;" : " ((uint32_t *)xp)[3] = 0u;");
            sb(b, "%*s        if (!part) ((uint8_t *)xs)[%s + %d + q] = (uint8_t)(qe + 127);\n%*s    }\n%*s}\n", ind, "", bo, NPOS * c->SW * 4, ind, "", ind, "");
            return;
        }
        if (LP < 8) {
            sb(b, "%*s        if (part == %d) {\n", ind, "", LP - 1);
            if (LP == 1) sb(b, "%*s            ((uint32_t *)xp)[1] = 0u;\n", ind, "");
            if (LP <= 2) sb(b, "%*s            *(uint2 *)(xp + 8) = make_uint2(0u, 0u);\n", ind, "");
            sb(b, "%*s            *(uint4 *)(xp + 16) = make_uint4(0u, 0u, 0u, 0u);\n%*s        }\n", ind, "", ind, "");
        }
        if (LP < 8) /* (the second block past the channels: 1.0) */
            sb(b, "%*s        if (!part) ((uint16_t *)((uint8_t *)xs + %s + %d))[q] = (uint16_t)(qe + 127 | 127 << 8);\n", ind, "", bo, NPOS * c->SW * 4);
        else sb(b, "%*s        if (!(part & 3)) ((uint8_t *)xs)[%s + %d + 2 * q + (part >> 2)] = (uint8_t)(qe + 127);\n", ind, "", bo, NPOS * c->SW * 4);
        sb(b, "%*s    }\n%*s}\n", ind, "", ind, "");
        return;
    }
    if (c->sq == 4) {   /* the e2m1 codes widened to e4m3 ones, as mx4_copy does */
        sb(b, "%*s    const uint32_t xq = dc_e2m1x2(y0, y1) | dc_e2m1x2(y2, y3) << 8 | dc_e2m1x2(y4, y5) << 16 | dc_e2m1x2(y6, y7) << 24;\n", ind, "");
        sb(b, "%*s    uint32_t w0, w1, xh = xq;\n", ind, "");
        sb(b, "%*s    asm(\"prmt.b32 %%0, %%1, %%2, %%3;\" : \"=r\"(w0) : \"r\"(0x3c383000u), \"r\"(0x4c484440u), \"r\"(xh & 0x7777u));\n", ind, "");
        sb(b, "%*s    asm(\"prmt.b32 %%0, %%1, %%2, %%3;\" : \"=r\"(w1) : \"r\"(0x3c383000u), \"r\"(0x4c484440u), \"r\"(xh >> 16 & 0x7777u));\n", ind, "");
        sb(b, "%*s    w0 |= (xh & 0x8u) << 4 | (xh & 0x80u) << 8 | (xh & 0x800u) << 12 | (xh & 0x8000u) << 16;\n", ind, "");
        sb(b, "%*s    xh >>= 16;\n%*s    w1 |= (xh & 0x8u) << 4 | (xh & 0x80u) << 8 | (xh & 0x800u) << 12 | (xh & 0x8000u) << 16;\n", ind, "", ind, "");
    } else
        sb(b, "%*s    const uint32_t w0 = dc_e4m3x2(y0, y1) | dc_e4m3x2(y2, y3) << 16, w1 = dc_e4m3x2(y4, y5) | dc_e4m3x2(y6, y7) << 16;\n", ind, "");
    sb(b, "%*s    if (q0 < %d) {\n", ind, "", NPOS);
    sb(b, "%*s        *(uint2 *)((uint8_t *)xs + %s + (uint32_t)(q * %d + 2 * part) * 4u) = make_uint2(w0, w1);\n", ind, "", bo, c->SW);
    if (LP == 1) sb(b, "%*s        *(uint2 *)((uint8_t *)xs + %s + (uint32_t)(q * %d + 2) * 4u) = make_uint2(0u, 0u);\n", ind, "", bo, c->SW);
    if (LP < 4) sb(b, "%*s        if (part == %d) *(uint4 *)((uint8_t *)xs + %s + (uint32_t)(q * %d + 4) * 4u) = make_uint4(0u, 0u, 0u, 0u);\n", ind, "", LP - 1, bo, c->SW);
    if (c->sp) /* (sp: 64 channels, 8 lanes a position, two scale bytes: emit_fwd_mx's MX_SPFIX makes them one) */
        sb(b, "%*s        if (!(part & 3)) ((uint8_t *)xs)[%s + %d + 2 * q + (part >> 2)] = (uint8_t)(qe + 127);\n%*s    }\n%*s}\n", ind, "", bo, NPOS * c->SW * 4, ind, "", ind, "");
    else sb(b, "%*s        if (!part) ((uint8_t *)xs)[%s + %d + q] = (uint8_t)(qe + 127);\n%*s    }\n%*s}\n", ind, "", bo, NPOS * c->SW * 4, ind, "", ind, "");
}

/* mx: the forward form on m16n8k32 e4m3 block-scaled mma. The input (stored e4m3, channels-last, cl channels a position)
   is staged a 32-channel block at a time as it lies: 8 words a position and its scale byte, zero outside; B is column g = the
   voxel, K 4t.. and 16 + 4t.. its channels, scale lane 4g. The epilogue is the bf16 kernel's. mx 2 (e2m1): the same 32 bytes
   a position are 64 channels (K 8t.. and 32 + 8t..), its two scale bytes a 16-bit word. tp (mx 2, ultra's conv.cu): a chunk
   is 32 channels, 16 bytes and a scale byte a position, and a K unit a pair of taps (a, b): B's K 0..31 the position at tap
   a, 32..63 at tap b (ldmatrix matrices 1 and 3 read the rows of tap b), its scales those two positions' bytes. */
static void emit_fwd_mx(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int NPOS = c->PZ * c->PY * c->PX, KH = (int)c->K[1], KW = (int)c->K[2], KD = (int)c->K[0];
    const int64_t KC = c->Cip / c->CK, nf = c->Cop / 16 * c->TU * KC;
    const int f4 = c->mx == 2, tp = c->tp, sh = (f4 && !tp) || c->sp ? 6 : 5;   /* e2m1, sp: 64 channels a chunk, two scales a position */
    const int sp8 = c->sp && !f4, WP = tp ? 4 : sp8 ? 16 : 8, sc2 = (f4 && !tp) || c->sp;   /* words a staged position; two scale bytes a position */
    const int fix = sp8 && !c->sq;   /* (sq: the staging scales the 64 channels as one block: nothing to fix) */
    const jslot q0 = {0}, *q = c->sq ? &q0 : &p->slot[k->p.x[k->ga].a];   /* (staged: an expression, no slot) */
    const int s = c->sq ? -1 : k->p.x[k->ga].a, bw = c->sq ? 32 : nwc_slot_bw(q);
    const int64_t cl = q->cl, so = c->sq ? 0 : nwc_slot_so(q), BP = f4 ? cl / 2 : cl;   /* bytes a position */
    const int vw = BP % 16 ? 1 : 4, NE = NPOS * WP / vw, NS = c->sq ? 0 : (NPOS + c->nthr - 1) / c->nthr;   /* words a copy: 16 bytes when the runs allow */
    const int w4 = c->w4 && !c->sq;   /* (stored e2m1 widened in staging: mx4_copy) */
    header(b, p, ki, c->nthr, c->MB);
    sb(b, "    extern __shared__ uint32_t xs[];\n");
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3, wm = w %% %d, wn = w / %d;\n", c->WM, c->WM);
    tile_of(b, c, "blockIdx.x");
    mask_act(b, k, c);
    /* (natively strided, lower.c str_mx: tile row (rz, ry) at halo plane S0 rz, row S1 ry; an n tile's x positions consecutive
       slots, dplan PXE; a tap's x its slot halo_x, the next n tile S1 halo rows on) */
    const int RS = c->S[1] * c->PX;   /* (the halo's slots from an n tile's row to the next's) */
    if (c->str)
        sb(b, "    const int cb = blockIdx.y, r0 = wn * %d, rz = r0 / %d, ry = r0 %% %d, pb = (%d * rz * %d + %d * ry) * %d + g;\n", c->NT, c->TY, c->TY, c->S[0],
           c->PY, c->S[1], c->PX);
    else sb(b, "    const int cb = blockIdx.y, r0 = wn * %d, rz = r0 / %d, ry = r0 %% %d, pb = (rz * %d + ry) * %d + g;\n", c->NT, c->TY, c->TY, c->PY, c->PX);
    if (c->f8) sb(b, "    const int pc = pb - g + 2 * t;   /* (the voxels of this lane's sums: columns 2t, 2t + 1) */\n");
    sb(b, "    const int64_t f0 = (int64_t)(cb * %d + wm * %d) * %lld;\n", c->BM / 16, c->MT, (long long)(c->TU * KC));
    sb(b, "    const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(xs);\n");
    if (tp) sb(b, "    const uint32_t hb = l >> 3 & 1, lb0 = xs0 + (uint32_t)(((rz * %d + ry + (l >> 4 & 1)) * %d + (l & 7)) * 16);\n", c->PY, c->PX);
    else if (c->str)
        sb(b, "    const uint32_t lb0 = xs0 + (uint32_t)((((%d * rz * %d + %d * (ry + (l >> 4 & 1))) * %d + (l & 7)) * %d + (l >> 3 & 1) * 4) * 4);\n", c->S[0], c->PY,
           c->S[1], c->PX, c->SW);
    else sb(b, "    const uint32_t lb0 = xs0 + (uint32_t)((((rz * %d + ry + (l >> 4 & 1)) * %d + (l & 7)) * %d + (l >> 3 & 1) * 4) * 4);\n", c->PY, c->PX, c->SW);
    sb(b, "    const uint4 *wa = (const uint4 *)b%d + f0 * 32 + l;\n    const uint32_t *wsa = (const uint32_t *)b%d + %lldll + f0 * 32 + %s;\n", k->aux, k->aux,
       (long long)nf * 128, c->f8 ? "4 * g" : "l");   /* (f8: rows g, g + 8's scales, lanes 4g, 4g + 1) */
    if (c->sp) sb(b, "    const uint32_t *wme = wsa + %lldll;   /* (the metadata, a word a lane after the scales) */\n", (long long)nf * 32);
    for (int i = 0; i < c->MT; i++)
        for (int j = 0; j < c->NT; j++) sb(b, "    float d%d_%d_0 = 0.f, d%d_%d_1 = 0.f, d%d_%d_2 = 0.f, d%d_%d_3 = 0.f;\n", i, j, i, j, i, j, i, j);
    /* sp e4m3: one scale for a position's 64 channels (scale_vec::1X at K 64): the block of the smaller scale rounded again under
       the larger, in the stage at byte offset bo once its copies have landed (the kernel reads the larger of the two bytes) */
#define MX_SPFIX(bo, ind)                                                                                                             \
    do {                                                                                                                              \
        if (!fix) break;                                                                                                              \
        sb(b, "%*sfor (int e = threadIdx.x; e < %d; e += %d) {\n", ind, "", NPOS * 16, c->nthr);                                       \
        sb(b, "%*s    const uint32_t sw = ((const uint16_t *)((const uint8_t *)xs + %s + %d))[e >> 4];\n", ind, "", bo, NPOS * c->SW * 4); \
        sb(b, "%*s    const int n = (e & 8) ? (int)(sw & 255u) - (int)(sw >> 8) : (int)(sw >> 8) - (int)(sw & 255u);\n", ind, "");          \
        sb(b, "%*s    if (n > 0) { uint32_t *const pw = (uint32_t *)((uint8_t *)xs + %s) + (e >> 4) * %d + (e & 15); *pw = dc_e4m3_shr(*pw, n); }\n", \
           ind, "", bo, c->SW);                                                                                                       \
        sb(b, "%*s}\n", ind, "");                                                                                                     \
    } while (0)
    /* staging the chunk at channel cc into the stage at byte offset bo: the codes by cp.async (zero filled outside), the scales
       (127: 1.0 outside) through registers sc<j>, stored by mx_scales */
#define MX_COPY(cc, bo, ind)                                                                                                          \
    do {                                                                                                                              \
        if (c->sq) { mxq_stage(b, k, c, cc, bo, ind); break; }                                                                       \
        if (w4) { mx4_copy(b, c, s, cl, cc, bo, ind); break; }                                                                        \
        sb(b, "%*sfor (int e = threadIdx.x; e < %d; e += %d) {\n", ind, "", NE, c->nthr);                                            \
        sb(b, "%*s    const int q = e / %d, wd = e %% %d * %d;\n", ind, "", WP / vw, WP / vw, vw);                                       \
        halo_pos(b, c, "q", ind + 4);                                                                                                 \
        sb(b, "%*s    const int ok = inb && (%s >> %d) + 4 * wd < %lld;\n", ind, "", cc, f4, (long long)BP);                             \
        sb(b, "%*s    const uint8_t *src = b%d + (ok ? (((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + (%s >> %d) + 4 * wd : 0);\n", ind, "", \
           s, (long long)c->X[0], (long long)c->X[1], (long long)c->X[2], (long long)BP, cc, f4);                                    \
        sb(b, "%*s    asm volatile(\"cp.async.%s.shared.global [%%0], [%%1], %d, %%2;\" :: \"r\"(xs0 + %s + (uint32_t)(q * %d + wd) * 4u), \"l\"(src), \"r\"(ok ? %d : 0));\n", \
           ind, "", vw == 4 ? "cg" : "ca", 4 * vw, bo, c->SW, 4 * vw);                                                                \
        sb(b, "%*s}\n", ind, "");                                                                                                     \
    } while (0)
#define MX_SCLOAD(cc, ind)                                                                                                            \
    do {                                                                                                                              \
        for (int j = 0; j < NS; j++) {                                                                                                \
            sb(b, "%*suint32_t sc%d = 127u;\n%*s{\n", ind, "", j, ind, "");                                                        \
            sb(b, "%*s    const int q = threadIdx.x + %d < %d ? threadIdx.x + %d : %d;\n", ind, "", j * c->nthr, NPOS, j * c->nthr, NPOS - 1); \
            halo_pos(b, c, "q", ind + 4);                                                                                             \
            sb(b, "%*s    if (inb) sc%d = b%d[%lldll + (((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + %s / %d];\n", ind, "", j, s,       \
               (long long)so, (long long)c->X[0], (long long)c->X[1], (long long)c->X[2], (long long)(cl / bw), cc, bw);              \
            if (sc2) /* the chunk's second block: 1.0 past the channels */                                                           \
                sb(b, "%*s    sc%d |= (inb && %s + 32 < %lld ? (uint32_t)b%d[%lldll + (((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + %s / %d + 1] : 127u) << 8;\n", \
                   ind, "", j, cc, (long long)cl, s, (long long)so, (long long)c->X[0], (long long)c->X[1], (long long)c->X[2],          \
                   (long long)(cl / bw), cc, bw);                                                                                    \
            sb(b, "%*s}\n", ind, "");                                                                                                 \
        }                                                                                                                             \
    } while (0)
#define MX_SCSTORE(bo, cond, ind)                                                                                                     \
    do {                                                                                                                              \
        for (int j = 0; j < NS; j++)                                                                                                  \
            sb(b, "%*sif (%sthreadIdx.x + %d < %d) ((%s *)((uint8_t *)xs + %s + %d))[threadIdx.x + %d] = (%s)sc%d;\n", ind, "", cond,  \
               j * c->nthr, NPOS, sc2 ? "uint16_t" : "uint8_t", bo, NPOS * c->SW * 4, j * c->nthr, sc2 ? "uint16_t" : "uint8_t", j); \
    } while (0)
    sb(b, "    if (act) {\n");
    if (w4 && w4_hoist(c, cl)) mx4_hoist(b, c, s, cl, 4);
    if (c->ST == 2) {
        sb(b, "    {\n");
        MX_COPY("0", "0u", 8);
        MX_SCLOAD("0", 8);
        MX_SCSTORE("0u", "", 8);
        sb(b, "        asm volatile(\"cp.async.wait_all;\" ::: \"memory\");\n");
        if (fix) sb(b, "        __syncthreads();\n");
        MX_SPFIX("0u", 8);
        sb(b, "    }\n");
    }
    sb(b, "    for (int c0 = 0, it = 0; c0 < %lld; c0 += %d, it++) {\n        __syncthreads();\n", (long long)c->Cip, c->CK);
    const char *const sct = sc2 ? "uint16_t" : "uint8_t";
    if (c->ST == 1) {
        sb(b, "        const uint32_t lb = lb0;\n        const %s *const xsc = (const %s *)((const uint8_t *)xs + %d);\n", sct, sct, NPOS * c->SW * 4);
        MX_COPY("c0", "0u", 8);
        MX_SCLOAD("c0", 8);
        MX_SCSTORE("0u", "", 8);
        sb(b, "        asm volatile(\"cp.async.wait_all;\" ::: \"memory\");\n        __syncthreads();\n");
        MX_SPFIX("0u", 8);
        if (fix) sb(b, "        __syncthreads();\n");
    } else {
        sb(b, "        const uint32_t bc = (uint32_t)(it & 1) * %zuu, bn = (uint32_t)(~it & 1) * %zuu;\n", c->sbuf, c->sbuf);
        sb(b, "        const uint32_t lb = lb0 + bc;\n        const %s *const xsc = (const %s *)((const uint8_t *)xs + bc + %d);\n", sct, sct, NPOS * c->SW * 4);
        sb(b, "        const int nx = c0 + %d < %lld, c1 = c0 + %d;\n", c->CK, (long long)c->Cip, c->CK);
        sb(b, "        if (nx) {\n");
        MX_COPY("c1", "bn", 12);
        sb(b, "        }\n");
        MX_SCLOAD("(nx ? c1 : c0)", 8);
    }
    sb(b, "        const int64_t kc = c0 >> %d;\n", sh);
    for (int u = 0; c->sp && f4 && u < c->TU; u++) {   /* e2m1 sp: K 128 = taps a = 2u, b = 2u + 1 (past the taps: a's rows, zero weights) x 64 channels */
        const int ta = 2 * u, tb = 2 * u + 1 < c->T ? 2 * u + 1 : ta;
        const int oa = ((ta / (KH * KW)) * c->PY + ta / KW % KH) * c->PX + ta % KW, ob = ((tb / (KH * KW)) * c->PY + tb / KW % KH) * c->PX + tb % KW;
        sb(b, "        {\n");
        for (int i = 0; i < c->MT; i++) {
            const int o = (int)(((int64_t)i * c->TU + u) * KC);
            sb(b, "            const uint4 a%d = __ldg(wa + ((%d + kc) * 32));\n            const uint32_t sa%d = __ldg(wsa + ((%d + kc) * 32)), e%d = __ldg(wme + ((%d + kc) * 32));\n",
               i, o, i, o, i, o);
        }
        for (int j = 0; j < c->NT; j += 2) {   /* ldmatrix x4 at tap a, at tap b: matrices (j, K 0..31), (j, 32..63), (j + 1, ..) */
            const int off = oa + j * c->PX, d = ob - oa;
            sb(b, "            { uint32_t b0, b1, b2, b3, h0, h1, h2, h3;\n");
            sb(b, "              asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b0), \"=r\"(b1), \"=r\"(b2), \"=r\"(b3) : \"r\"(lb));\n",
               off * c->SW * 4);
            sb(b, "              asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(h0), \"=r\"(h1), \"=r\"(h2), \"=r\"(h3) : \"r\"(lb));\n",
               (off + d) * c->SW * 4);
            sb(b, "              const uint32_t s0 = xsc[pb + %d] | (uint32_t)xsc[pb + %d] << 16, s1 = xsc[pb + %d] | (uint32_t)xsc[pb + %d] << 16;\n", off, off + d,
               off + c->PX, off + c->PX + d);
            for (int i = 0; i < c->MT; i++)
                sb(b, "              DC_MX4SPMMA(d%d_%d, a%d, b0, b1, h0, h1, e%d, sa%d, s0); DC_MX4SPMMA(d%d_%d, a%d, b2, b3, h2, h3, e%d, sa%d, s1);\n", i, j, i, i, i,
                   i, j + 1, i, i, i);
            sb(b, "            }\n");
        }
        sb(b, "        }\n");
    }
    for (int tz = 0; sp8 && tz < KD; tz++)   /* e4m3 sp: K 64 channels a tap */
        for (int ty = 0; ty < KH; ty++)
            for (int tx = 0; tx < KW; tx++) {
                const int tap = (tz * KH + ty) * KW + tx;
                sb(b, "        {\n");
                for (int i = 0; i < c->MT; i++) {
                    const int o = (int)(((int64_t)i * c->T + tap) * KC);
                    sb(b, "            const uint4 a%d = __ldg(wa + ((%d + kc) * 32));\n            const uint32_t sa%d = __ldg(wsa + ((%d + kc) * 32)), e%d = __ldg(wme + ((%d + kc) * 32));\n",
                       i, o, i, o, i, o);
                }
                for (int j = 0; j < c->NT; j += 2) {   /* two ldmatrix x4: K 0..31, 32..63 of rows j, j + 1 */
                    const int off = (tz * c->PY + ty + j) * c->PX + tx;
                    sb(b, "            { uint32_t b0, b1, b2, b3, h0, h1, h2, h3;\n");
                    sb(b, "              asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b0), \"=r\"(b1), \"=r\"(b2), \"=r\"(b3) : \"r\"(lb));\n",
                       off * c->SW * 4);
                    sb(b, "              asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(h0), \"=r\"(h1), \"=r\"(h2), \"=r\"(h3) : \"r\"(lb));\n",
                       off * c->SW * 4 + 32);
                    sb(b, "              const uint32_t x0 = xsc[pb + %d], x1 = xsc[pb + %d], s0 = max(x0 & 255u, x0 >> 8), s1 = max(x1 & 255u, x1 >> 8);\n", off, off + c->PX);
                    for (int i = 0; i < c->MT; i++)
                        sb(b, "              DC_MXSPMMA(d%d_%d, a%d, b0, b1, h0, h1, e%d, sa%d, s0); DC_MXSPMMA(d%d_%d, a%d, b2, b3, h2, h3, e%d, sa%d, s1);\n", i, j, i, i, i,
                           i, j + 1, i, i, i);
                    sb(b, "            }\n");
                }
                sb(b, "        }\n");
            }
    for (int u = 0; tp && u < c->TU; u++) {   /* tap pairs: taps a = 2u, b = 2u + 1 (past the taps: a's rows, zero weights) */
        const int ta = 2 * u, tb = 2 * u + 1 < c->T ? 2 * u + 1 : ta;
        const int oa = ((ta / (KH * KW)) * c->PY + ta / KW % KH) * c->PX + ta % KW, ob = ((tb / (KH * KW)) * c->PY + tb / KW % KH) * c->PX + tb % KW;
        sb(b, "        {\n            const uint32_t lu = lb + hb * %du;\n", (ob - oa) * 16);
        for (int i = 0; i < c->MT; i++) {
            const int o = (int)(((int64_t)i * c->TU + u) * KC);
            sb(b, "            const uint4 a%d = __ldg(wa + ((%d + kc) * 32));\n            const uint32_t sa%d = __ldg(wsa + ((%d + kc) * 32));\n", i, o, i, o);
        }
        for (int j = 0; j < c->NT; j += 2) {   /* ldmatrix x4: matrices (row j, tap a), (j, b), (j + 1, a), (j + 1, b) */
            const int off = oa + j * c->PX, d = ob - oa;
            sb(b, "            { uint32_t b0, b1, b2, b3;\n");
            sb(b, "              asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b0), \"=r\"(b1), \"=r\"(b2), \"=r\"(b3) : \"r\"(lu));\n",
               off * 16);
            sb(b, "              const uint32_t s0 = xsc[pb + %d] | (uint32_t)xsc[pb + %d] << 8, s1 = xsc[pb + %d] | (uint32_t)xsc[pb + %d] << 8;\n", off, off + d,
               off + c->PX, off + c->PX + d);
            for (int i = 0; i < c->MT; i++)
                sb(b, "              DC_MX4MMA(d%d_%d, a%d, b0, b1, sa%d, s0); DC_MX4MMA(d%d_%d, a%d, b2, b3, sa%d, s1);\n", i, j, i, i, i, j + 1, i, i);
            sb(b, "            }\n");
        }
        sb(b, "        }\n");
    }
    /* (the weights a tap ahead: each tap's 16-byte weight loads were issued just before its mma, whose latency then stood
       in every tap - at e4m3 the mma is a quarter of bf16's time and could not cover it: winding's 192^3 convs x2.8 their
       floor. NWC_MX_WPF=0: not) */
    const char *wpe = getenv("NWC_MX_WPF");
    const int wpf = !tp && !c->sp && !c->f8 && !(wpe && !strcmp(wpe, "0"));
    if (wpf)
        for (int i = 0; i < c->MT; i++) {
            const int o = (int)((int64_t)i * c->T * KC);
            sb(b, "        uint4 an%d = __ldg(wa + ((%d + kc) * 32));\n        uint32_t sn%d = __ldg(wsa + ((%d + kc) * 32));\n", i, o, i, o);
        }
    /* (the activations a step ahead: a step (a tap, an n tile pair) took its ldmatrix and scale bytes just before its mma,
       and the asm statements keep their order, so every step waited out the shared-memory latency in front of its mma -
       S2's 64 x 32 at 66x512^2 x3.2 its floor. Here the next step's fragments and scales are loaded before this step's
       mma. Off by default: our SASS scheduler orders them itself. NWC_MX_BPF=1: on) */
    const char *bpe = getenv("NWC_MX_BPF");
    const int bpf = !tp && !c->sp && !c->f8 && bpe && !strcmp(bpe, "1");
    const int nstep = KD * KH * KW * (c->NT / 2);
#define MX_STEP_OFF(st) ((((st) / (c->NT / 2)) / (KH * KW) * c->PY + ((st) / (c->NT / 2)) / KW % KH) * c->PX + ((st) % (c->NT / 2)) * 2 * RS + \
                         halo_x(c, ((st) / (c->NT / 2)) % KW))
#define MX_STEP_LD(st, ind)                                                                                                           \
    sb(b, "%*sasm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(bn0), \"=r\"(bn1), \"=r\"(bn2), \"=r\"(bn3) : \"r\"(lb));\n" \
          "%*sxn0 = xsc[pb + %d], xn1 = xsc[pb + %d];\n", ind, "", MX_STEP_OFF(st) * c->SW * 4, ind, "", MX_STEP_OFF(st), MX_STEP_OFF(st) + RS)
    if (bpf) {
        sb(b, "        uint32_t bn0, bn1, bn2, bn3, xn0, xn1;\n");
        MX_STEP_LD(0, 8);
    }
    for (int tz = 0; !tp && !c->sp && tz < KD; tz++)
        for (int ty = 0; ty < KH; ty++)
            for (int tx = 0; tx < KW; tx++) {
                const int tap = (tz * KH + ty) * KW + tx;
                sb(b, "        {\n");
                for (int i = 0; wpf && i < c->MT; i++) {
                    sb(b, "            const uint4 a%d = an%d;\n            const uint32_t sa%d = sn%d;\n", i, i, i, i);
                    if (tap + 1 < c->T) {
                        const int o = (int)(((int64_t)i * c->T + tap + 1) * KC);
                        sb(b, "            an%d = __ldg(wa + ((%d + kc) * 32));\n            sn%d = __ldg(wsa + ((%d + kc) * 32));\n", i, o, i, o);
                    }
                }
                for (int i = 0; !wpf && i < c->MT; i++) {
                    const int o = (int)(((int64_t)i * c->T + tap) * KC);
                    sb(b, "            const uint4 a%d = __ldg(wa + ((%d + kc) * 32));\n", i, o);
                    if (c->f8)
                        sb(b, "            const float fa%d_0 = nwc_float(__ldg(wsa + ((%d + kc) * 32)) << 23), fa%d_1 = nwc_float(__ldg(wsa + ((%d + kc) * 32) + 1) << 23);\n",
                           i, o, i, o);
                    else sb(b, "            const uint32_t sa%d = __ldg(wsa + ((%d + kc) * 32));\n", i, o);
                }
                for (int j = 0; j < c->NT; j += 2) {   /* ldmatrix x4: matrices (j, K 0..15), (j, 16..31), (j + 1, ..) */
                    const int off = (tz * c->PY + ty) * c->PX + j * RS + halo_x(c, tx);
                    if (bpf) {
                        const int st = tap * (c->NT / 2) + j / 2;
                        sb(b, "            { const uint32_t b0 = bn0, b1 = bn1, b2 = bn2, b3 = bn3, s0 = xn0, s1 = xn1;\n");
                        if (st + 1 < nstep) MX_STEP_LD(st + 1, 14);
                        for (int i = 0; i < c->MT; i++)
                            sb(b, "              DC_MX%sMMA(d%d_%d, a%d, b0, b1, sa%d, s0); DC_MX%sMMA(d%d_%d, a%d, b2, b3, sa%d, s1);\n", f4 ? "4" : "", i, j, i, i,
                               f4 ? "4" : "", i, j + 1, i, i);
                        sb(b, "            }\n");
                        continue;
                    }
                    sb(b, "            { uint32_t b0, b1, b2, b3;\n");
                    sb(b, "              asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b0), \"=r\"(b1), \"=r\"(b2), \"=r\"(b3) : \"r\"(lb));\n",
                       off * c->SW * 4);
                    if (c->f8) {
                        sb(b, "              const float fb0 = nwc_float((uint32_t)xsc[pc + %d] << 23), fb1 = nwc_float((uint32_t)xsc[pc + %d] << 23);\n", off, off + 1);
                        sb(b, "              const float fb2 = nwc_float((uint32_t)xsc[pc + %d] << 23), fb3 = nwc_float((uint32_t)xsc[pc + %d] << 23);\n", off + RS,
                           off + RS + 1);
                        for (int i = 0; i < c->MT; i++)
                            sb(b, "              DC_F8MMA(d%d_%d, a%d, b0, b1, fa%d_0 * fb0, fa%d_0 * fb1, fa%d_1 * fb0, fa%d_1 * fb1);"
                                  " DC_F8MMA(d%d_%d, a%d, b2, b3, fa%d_0 * fb2, fa%d_0 * fb3, fa%d_1 * fb2, fa%d_1 * fb3);\n",
                               i, j, i, i, i, i, i, i, j + 1, i, i, i, i, i);
                    } else {
                        sb(b, "              const uint32_t s0 = xsc[pb + %d], s1 = xsc[pb + %d];\n", off, off + RS);
                        for (int i = 0; i < c->MT; i++)
                            sb(b, "              DC_MX%sMMA(d%d_%d, a%d, b0, b1, sa%d, s0); DC_MX%sMMA(d%d_%d, a%d, b2, b3, sa%d, s1);\n", f4 ? "4" : "", i, j, i, i,
                               f4 ? "4" : "", i, j + 1, i, i);
                    }
                    sb(b, "            }\n");
                }
                sb(b, "        }\n");
            }
    if (c->ST == 2) {
        MX_SCSTORE("bn", "nx && ", 8);
        sb(b, "        asm volatile(\"cp.async.wait_all;\" ::: \"memory\");\n");
        if (fix) {
            sb(b, "        if (nx) {\n        __syncthreads();\n");
            MX_SPFIX("bn", 8);
            sb(b, "        }\n");
        }
    }
#undef MX_SPFIX
#undef MX_STEP_OFF
#undef MX_STEP_LD
#undef MX_COPY
#undef MX_SCLOAD
#undef MX_SCSTORE
    sb(b, "    }\n    }\n");
    fwd_epilogue(b, p, k, c, c->WM, 1);
}

static void emit_fwd_f32(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KH = (int)c->K[1], KW = (int)c->K[2], KD = (int)c->K[0], CPT = c->CPT, NX = c->TX + KW - 1;
    header(b, p, ki, c->nthr, c->MB);
    sb(b, "    extern __shared__ float xs[];\n");
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, cg = w %% %d, r = w / %d * 32 + l, rz = r / %d, ry = r %% %d;\n", c->NG,
       c->NG, c->TY, c->TY);
    tile_of(b, c, "blockIdx.x");
    mask_act(b, k, c);
    sb(b, "    const int cb = blockIdx.y;\n");
    sb(b, "    const float4 *wf = (const float4 *)b%d + ((int64_t)cb * %lld + cg * %d) / 4;\n", k->aux, (long long)(c->Cip * c->T * c->BM), CPT);
    sb(b, "    const float *xr = xs + rz * %d + ry;\n", c->PS);
    for (int j = 0; j < CPT; j++)
        for (int x = 0; x < c->TX; x++) sb(b, "    float a%d_%d = 0.f;\n", j, x);
    sb(b, "    if (act)\n    for (int c0 = 0; c0 < %lld; c0 += %d) {\n", (long long)c->Cip, c->CK);
    sb(b, "        __syncthreads();\n");
    const int npos = c->PZ * c->PY * c->PX;
    if (cl_plain(p, k) >= 0 && c->CK % 4 == 0) {
        sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", npos * (c->CK / 4));
        sb(b, "            const int q = e / %d, c4 = e %% %d, ch = c0 + 4 * c4;\n", c->CK / 4, c->CK / 4);
        halo_pos(b, c, "q", 12);
        cl_load4(b, p, k, c, 0, 12);
        sb(b, "            float *d = xs + 4 * c4 * %d + pz * %d + px * %d + py;\n", c->CS, c->PS, c->PY);
        sb(b, "            d[0] = u.x, d[%d] = u.y, d[%d] = u.z, d[%d] = u.w;\n        }\n", c->CS, 2 * c->CS, 3 * c->CS);
    } else {
    sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", npos * c->CK);
    split_e(b, reads_cl(p, k, k->ga), npos, c->CK, "q", "cl", 12);
    halo_pos(b, c, "q", 12);
    sb(b, "            float val = 0.0f;\n");
    sb(b, "            if (inb && c0 + cl < %lld) {\n", (long long)c->Ci);
    sb(b, "                const int64_t v0 = n, v1 = c0 + cl, v2 = iz, v3 = iy, v4 = ix;\n");
    value(b, k, k->ga, "val", 16);
    sb(b, "            }\n");
    sb(b, "            xs[cl * %d + pz * %d + px * %d + py] = val;\n        }\n", c->CS, c->PS, c->PY);
    }
    sb(b, "        __syncthreads();\n");
    int U = 4;   /* channels a pass of the loop */
    while (c->CK % U) U--;
    sb(b, "        for (int cu = 0; cu < %d; cu += %d) {\n", c->CK, U);
    for (int u = 0; u < U; u++) {
    sb(b, "          {\n            const int cc = cu + %d;\n", u);
    sb(b, "            const float *xc = xr + cc * %d;\n", c->CS);
    sb(b, "            const float4 *wc = wf + (int64_t)(c0 + cc) * %d;\n", c->T * c->BM / 4);
    for (int tz = 0; tz < KD; tz++)
        for (int ty = 0; ty < KH; ty++) {
            sb(b, "            {\n");
            for (int i = 0; i < NX; i++) sb(b, "                const float x%d = xc[%d];\n", i, tz * c->PS + i * c->PY + ty);
            for (int tx = 0; tx < KW; tx++) {
                const int tap = (tz * KH + ty) * KW + tx;
                sb(b, "                {\n");
                for (int m = 0; m < CPT / 4; m++) sb(b, "                    const float4 w%d = __ldg(wc + %d);\n", m, tap * c->BM / 4 + m);
                for (int j = 0; j < CPT; j++)
                    for (int x = 0; x < c->TX; x++)
                        sb(b, "                    a%d_%d = fmaf(w%d.%c, x%d, a%d_%d);\n", j, x, j / 4, "xyzw"[j % 4], x + tx, j, x);
                sb(b, "                }\n");
            }
            sb(b, "            }\n");
        }
    sb(b, "          }\n");
    }
    sb(b, "        }\n    }\n");
    const int64_t cl = p->slot[k->out].cl;
    const int quad = c->O[2] % 4 == 0 && !cl && !k->dph[0];
    char oi[512];
    out_at(oi, sizeof oi, p, k, c, "oz", "oy", "x0");
    sb(b, "    const int oz = z0 + rz, oy = y0 + ry;\n");
    sb(b, "    if (oz < %lld && oy < %lld) {\n", (long long)c->O[0], (long long)c->O[1]);
    for (int j = 0; j < CPT; j++) {
        sb(b, "        {\n            const int64_t co = (int64_t)cb * %d + cg * %d + %d;\n", c->BM, CPT, j);
        sb(b, "            if (co < %lld) {\n", (long long)c->Co);
        sb(b, "                float *o = b%d + %s;\n", k->out, oi);
        if (quad) {
            sb(b, "                *(float4 *)o = make_float4(a%d_0, a%d_1, a%d_2, a%d_3);\n", j, j, j, j);
            sb(b, "                if (x0 + 4 < %lld) *(float4 *)(o + 4) = make_float4(a%d_4, a%d_5, a%d_6, a%d_7);\n", (long long)c->O[2], j, j, j, j);
        } else
            for (int x = 0; x < c->TX; x++)
                sb(b, "                if (x0 + %d < %lld) o[%lld] = a%d_%d;\n", x, (long long)c->O[2], (long long)(x * out_dx(p, k)), j, x);
        sb(b, "            }\n        }\n");
    }
    sb(b, "    }\n");
    if (k->nst) {
        /* a warp's lanes share its channels: each lane's sums r(st CPT + j), then a butterfly that halves the values a lane
           holds at each step (m - 1 shuffles for m values, not 5 m), lane l ending with the warp's sum of value idx */
        stats_init(b, k, c);
        int m = 1;
        while (m < CPT * st_nacc(k)) m *= 2;   /* (a power of two for the butterfly; the values past the sums stay 0) */
        for (int i = 0; i < m; i++) sb(b, "    double r%d = 0.0;\n", i);
        for (int j = 0; j < CPT; j++) {
            sb(b, "    {\n        const int64_t co = (int64_t)cb * %d + cg * %d + %d;\n", c->BM, CPT, j);
            sb(b, "        if (co < %lld && oz < %lld && oy < %lld) {\n", (long long)c->Co, (long long)c->O[0], (long long)c->O[1]);
            sb(b, "            const int64_t v11 = co, v12 = oz, v13 = oy;\n            float u0 = 0.f, u1 = 0.f, u2 = 0.f;\n");
            shift_decl(b, k, 12);
            for (int x = 0; x < c->TX; x++) {
                sb(b, "            if (x0 + %d < %lld) {\n                const int64_t v14 = x0 + %d;\n                const float ev = a%d_%d;\n", x,
                   (long long)c->O[2], x, j, x);
                shift_get(b, k, c, 16);
                for (int st = 0; st < k->nst; st++) {
                    char acc[16];
                    snprintf(acc, sizeof acc, "u%d", st);
                    stat_add(b, k, st, acc, 16);
                }
                sb(b, "            }\n");
            }
            char u[3][16], d[4][16];
            for (int i = 0; i < 3; i++) snprintf(u[i], sizeof u[i], "u%d", i);
            for (int a = 0; a < 4; a++) snprintf(d[a], sizeof d[a], "r%d", a * CPT + j);
            stats_fold(b, k, u, d, 12);
            sb(b, "        }\n    }\n");
        }
        int h = m, o = 16;
        sb(b, "    int idx = 0;\n");
        for (; h > 1 && o > 0; o >>= 1) {
            h /= 2;
            sb(b, "    {\n        const int up = l & %d;\n", o);
            for (int i = 0; i < h; i++)
                sb(b, "        const double q%d = __shfl_xor_sync(0xffffffffu, up ? r%d : r%d, %d);\n        r%d = (up ? r%d : r%d) + q%d;\n", i, i, i + h, o,
                   i, i + h, i, i);
            sb(b, "        idx += up ? %d : 0;\n    }\n", h);
        }
        int rest = 0;
        for (; o > 0; o >>= 1) sb(b, "    r0 += __shfl_xor_sync(0xffffffffu, r0, %d);\n", o), rest |= o;
        sb(b, "    {\n        const int st = idx / %d, j = idx %% %d;\n", CPT, CPT);
        sb(b, "        const int64_t co = (int64_t)cb * %d + cg * %d + j;\n        if (!(l & %d) && st < %d && co < %lld)\n", c->BM, CPT, rest, st_nacc(k), (long long)c->Co);
        stats_add(b, k, c, "st", "co", "r0", 8);
        sb(b, "    }\n");
        stats_flush(b, k, c);
    }
    sb(b, "}\n");
}

/* the weight gradient's staging of one voxel tile (n, z0, y0, x0 set before): g rows (BM channels x R * 8 voxels; bf16 pairs of
   voxels) into gd, the input halo (BN channels, rows of PXs; bf16 pairs of positions) into xd. Element e of part x (0 g, 1 the
   halo); mode 0 loads and stores, 1 loads into registers suffixed j (s<j> the word to store or -1), 2 stores them */
/* the bf16 kernel's staging of a part (0 g, 1 the input halo) whose expression has one stored load (bf16, e4m3, e2m1 blocks;
   channels-last, a multiple of 8 channels) at the part's own (n, c, z, y, x): an element is 8 channels at a position pair, the
   16 codes from two vector loads (and a scale each), the index once, the expression per channel with the load replaced by
   its decoded value (it was two scalar loads, a scale and the whole index a word). The load's node, or -1. NWC_WG_VEC=0: not.
   Up to WGV_MAX such loads at the same coordinates (a LeakyReLU's backward over a norm's apply reads the gradient and the
   conv output: megadv's 16x16 at 256^3 weight gradient staged them as scalar loads, 12.8 ms against 7.3 with one plain operand) */
_Atomic int nwc_wgvec_multi;
enum { WGV_MAX = 4 };   /* (the most stored loads a wg_vec part takes: a LeakyReLU's backward reads its gradient and its input) */
static int wg_vec_loads(const jprog *p, const kern *k, const dplan *c, int x, int *lds)
{
    const char *e = getenv("NWC_WG_VEC");
    if ((e && !strcmp(e, "0")) || !c->bf || (x ? c->BN : c->BM) % 8) return 0;
    const xpool *xp = &k->p;
    const int root = x ? k->ga : k->gbx;
    int nl = 0, bad = 0, *st = malloc(sizeof *st * (size_t)(3 * xp->n + 1)), top = 0;
    char *u = calloc((size_t)xp->n + 1, 1);
    st[top++] = root;
    while (top) {
        const int i = st[--top];
        if (i < 0 || u[i]) continue;
        u[i] = 1;
        const xn *n = &xp->x[i];
        if (n->k == X_LOAD && p->slot[n->a].cl) {
            const int dt = (int)p->slot[n->a].dt;
            if (nl < WGV_MAX && (dt == ST_MX8 || dt == ST_MX4 || dt == ST_BF16)) lds[nl++] = i;
            else bad = 1;
        }
        if (n->k == X_LOAD || n->k == X_RAND) st[top++] = n->b;
        if (n->k == X_UN || n->k == X_CAST || n->k == X_QUANT || n->k == X_BIN || n->k == X_SEL) st[top++] = n->a;
        if (n->k == X_BIN || n->k == X_SEL) st[top++] = n->b;
        if (n->k == X_SEL) st[top++] = n->c;
    }
    free(st), free(u);
    if (bad || !nl) return 0;
    /* (several: of one format and channel count, each at the part's own coordinates; a second's two vector loads more, its
       scalar loads gone) */
    const int64_t cl0 = p->slot[xp->x[lds[0]].a].cl;
    for (int j = 0; j < nl; j++) {
        const xn *ld = &xp->x[lds[j]];
        const jslot *q = &p->slot[ld->a];
        if (q->cl % 8 || q->cl != cl0 || q->dt != p->slot[xp->x[lds[0]].a].dt) return 0;
        /* (at the part's own coordinates: g's v5 n, v6 co, v7.. the output position; the halo's v0 n, v1 ci, v2.. the input position) */
        const int vb = x ? 0 : 5;
        const int64_t *D = x ? c->X : c->O, C = x ? c->Ci : c->Co;
        const int64_t pts[][5] = {{0, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 0}, {0, 0, 0, 0, 1}, {c->N - 1, C - 1, D[0] - 1, D[1] - 1, D[2] - 1},
                                  {c->N > 1, C / 2, D[0] / 2, 1, D[2] - 2}};
        for (size_t i = 0; i < sizeof pts / sizeof *pts; i++) {
            int64_t v[2 * NT_MAXDIM + 12] = {0};
            for (int d = 0; d < 5; d++) v[vb + d] = pts[i][d] < 0 ? 0 : pts[i][d];
            const int64_t want = (((v[vb] * D[0] + v[vb + 2]) * D[1] + v[vb + 3]) * D[2] + v[vb + 4]) * q->cl + v[vb + 1];
            if (nwc_ieval(xp, ld->b, v) != want) return 0;
        }
    }
    return nl;
}
static int wg_vec(const jprog *p, const kern *k, const dplan *c, int x)
{
    int lds[WGV_MAX];
    return wg_vec_loads(p, k, c, x, lds) ? lds[0] : -1;
}
/* the same for an operand that lies row-major ([n][c][z][y][x], bf16 or f32: a training step's maps, which its norms' sums read a
   channel at a time): an element is a row of the part (g: 8 voxels; the halo: its PX positions) of one channel, loaded 16 bytes at a
   time from x0 on, the few positions before x0 and after the last whole run by themselves, and a norm's numbers of the channel once.
   It was a 2-byte load a value, and the channel's five numbers loaded again for every two values (24 x 64 of stride 2 at 128^3, RTX
   5080 Laptop: 14.2, 15.9 -> 12.9, 12.5 ms; 3^3 ones, whose products hide it, no different). The loads at the part's own coordinates, or 0; every other load small. NWC_WG_ROW=0: not.
   one[i]: load i is of a map of one channel (a mask over the voxels) that every channel reads at its voxel */
_Atomic int nwc_wgrow_n;
static int wg_row_loads(const jprog *p, const kern *k, const dplan *c, int x, int *lds, char *one)
{
    const char *e = getenv("NWC_WG_ROW");
    const int64_t *D = x ? c->X : c->O, C = x ? c->Ci : c->Co;
    if ((e && !strcmp(e, "0")) || !c->bf || D[2] % 8 || D[2] < 8 || (x && c->P[2] > 7)) return 0;
    const xpool *xp = &k->p;
    const int root = x ? k->ga : k->gbx, vb = x ? 0 : 5;
    const int64_t pts[][5] = {{0, 0, 0, 0, 0}, {0, 1, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 0}, {0, 0, 0, 0, 1}, {c->N - 1, C - 1, D[0] - 1, D[1] - 1, D[2] - 1},
                              {c->N > 1, C / 2, D[0] / 2, D[1] > 1, D[2] - 2}};
    int nl = 0, bad = 0, *st = malloc(sizeof *st * (size_t)(3 * xp->n + 1)), top = 0;
    char *u = calloc((size_t)xp->n + 1, 1);
    st[top++] = root;
    while (top && !bad) {
        const int i = st[--top];
        if (i < 0 || u[i]) continue;
        u[i] = 1;
        const xn *n = &xp->x[i];
        if (n->k == X_LOAD) {
            const jslot *q = &p->slot[n->a];
            const int64_t nv = c->N * D[0] * D[1] * D[2];
            const int m1 = C > 1 && q->numel == nv;
            int own = !q->cl && ((int)q->dt == ST_BF16 || q->dt == NT_F32) && (m1 || q->numel == nv * C);
            for (size_t j = 0; own && j < sizeof pts / sizeof *pts; j++) {
                int64_t v[2 * NT_MAXDIM + 12] = {0};
                for (int d = 0; d < 5; d++) v[vb + d] = pts[j][d] < 0 || pts[j][d] >= (int64_t[]){c->N, C, D[0], D[1], D[2]}[d] ? 0 : pts[j][d];
                own = nwc_ieval(xp, n->b, v) == (((m1 ? v[vb] : v[vb] * C + v[vb + 1]) * D[0] + v[vb + 2]) * D[1] + v[vb + 3]) * D[2] + v[vb + 4];
            }
            if (own && nl < WGV_MAX) one[nl] = (char)m1, lds[nl++] = i;
            else if (own || q->numel > 65536) bad = 1;
        }
        if (n->k == X_LOAD || n->k == X_RAND) st[top++] = n->b;
        if (n->k == X_UN || n->k == X_CAST || n->k == X_QUANT || n->k == X_BIN || n->k == X_SEL) st[top++] = n->a;
        if (n->k == X_BIN || n->k == X_SEL) st[top++] = n->b;
        if (n->k == X_SEL) st[top++] = n->c;
    }
    free(st), free(u);
    return bad ? 0 : nl;
}
/* how part x is staged: 1 runs of channels (wg_vec), 2 rows (wg_row_loads), 0 a word at a time */
static int wg_mode(const jprog *p, const kern *k, const dplan *c, int x)
{
    int lds[WGV_MAX];
    char one[WGV_MAX];
    return wg_vec(p, k, c, x) >= 0 ? 1 : wg_row_loads(p, k, c, x, lds, one) ? 2 : 0;
}
static int wg_rows(const dplan *c, int x) { return x ? c->PZ * c->PY : c->R; }
static int wg_rwords(const dplan *c, int x) { return x ? c->PXs / 2 : 4; }
/* the registers of element j (wg_el, modes 1 and 2) */
static void wg_decl(sbuf *b, const dplan *c, int x, int mode, int j, int ind)
{
    if (mode == 2) {
        sb(b, "%*suint32_t ", ind, "");
        for (int i = 0; i < wg_rwords(c, x); i++) sb(b, "%sr%d_%d", i ? ", " : "", j, i);
        sb(b, ";\n%*sint s%d;\n", ind, "", j);
    } else if (mode) sb(b, "%*suint4 w%d_0, w%d_1;\n%*sint s%d;\n", ind, "", j, j, ind, "", j);
    else sb(b, "%*sfloat lo%d, hi%d;\n%*sint s%d;\n", ind, "", j, j, ind, "", j);
}
/* root's value into dst, the text tok replaced by rep, in fast math as value_fast */
static void value_sub_fast(sbuf *b, const kern *k, int root, const char *dst, int ind, int nt, char (*tok)[96], char (*rep)[96])
{
    char *s = nwc_cu_sub(k, root, ind + 4);
    static const char *const from[2] = {"1.0f / (1.0f + expf(", "expf("}, *const to[2] = {"__fdividef(1.0f, 1.0f + __expf(", "__expf("};
    sb(b, "%*s{\n", ind, "");
    for (const char *q = s; *q;) {
        int hit = 0;
        for (int i = 0; i < nt && !hit; i++)
            if (!strncmp(q, tok[i], strlen(tok[i]))) sb(b, "%s", rep[i]), q += strlen(tok[i]), hit = 1;
        if (hit) continue;
        for (int i = 0; i < 2 && !hit; i++)
            if (!strncmp(q, from[i], strlen(from[i])) && (q == s || !(q[-1] == '_' || ((q[-1] | 32) >= 'a' && (q[-1] | 32) <= 'z')))) sb(b, "%s", to[i]), q += strlen(from[i]), hit = 1;
        if (!hit) sb(b, "%c", *q++);
    }
    sb(b, "%*s%s = t%d;\n%*s}\n", ind + 4, "", dst, root, ind, "");
    free(s);
}
/* the weight gradient's halo slots px, px + 1 (px even): pv0, pv1 whether they hold positions, xx0, xx1 their input x (dplan
   PXE: along a strided x the even positions first, then the odd) */
static void wg_halo_x(sbuf *b, const dplan *c, int ind)
{
    const int P = (int)c->P[2];
    if (c->S[2] > 1) {
        const int ne = (c->PX + 1) / 2, no = c->PX / 2;
        sb(b, "%*sconst int hx = px < %d, pxo = hx ? 2 * px : 2 * (px - %d) + 1;\n", ind, "", c->PXE, c->PXE);
        sb(b, "%*sconst int pv0 = hx ? px < %d : px - %d < %d, pv1 = hx ? px + 1 < %d : px + 1 - %d < %d;\n", ind, "", ne, c->PXE, no, ne, c->PXE, no);
        sb(b, "%*sconst int xx0 = %d * x0 + pxo - %d, xx1 = xx0 + 2;\n", ind, "", c->S[2], P);
    } else sb(b, "%*sconst int pv0 = px < %d, pv1 = px + 1 < %d, xx0 = x0 + px - %d, xx1 = xx0 + 1;\n", ind, "", c->PX, c->PX, P);
    sb(b, "%*s(void)pv1, (void)xx1;\n", ind, "");
}
/* one wg_vec element of part x into registers w<j> (8 words, a uint4 pair) and s<j> (the first word's place); mode 2 stores them */
static void wg_vec_el(sbuf *b, const jprog *p, const kern *k, const dplan *c, int x, int ld, const char *dst, int j, int mode, int ind)
{
    const int S = x ? c->XS : c->GS;
    if (mode == 2) {
        sb(b, "%*sif (s%d >= 0) {\n", ind, "", j);
        for (int q = 0; q < 8; q++) sb(b, "%*s    %s[s%d + %d] = w%d_%d.%c;\n", ind, "", dst, j, q * S, j, q / 4, "xyzw"[q % 4]);
        sb(b, "%*s}\n", ind, "");
        return;
    }
    (void)ld;
    int lds[WGV_MAX];
    const int nl = wg_vec_loads(p, k, c, x, lds);
    if (nl > 1) nwc_wgvec_multi++;
    const xn *l = &k->p.x[lds[0]];
    const jslot *q = &p->slot[l->a];
    const int dt = (int)q->dt, root = x ? k->ga : k->gbx, vb = x ? 0 : 5;
    const long long cl = (long long)q->cl;
    const int64_t *D = x ? c->X : c->O;
    const long long C = (long long)(x ? c->Ci : c->Co);
    char tok[WGV_MAX][96], rep[WGV_MAX][96];
    for (int i = 0; i < nl; i++) nwc_cu_load_text(tok[i], sizeof tok[i], p, k->p.x[lds[i]].a, k->p.x[lds[i]].b);
    sb(b, "%*s{\n", ind, "");
    ind += 4;
    if (x) {
        const int np = c->PZ * c->PY * c->PXs / 2;
        sb(b, "%*sconst int pp = e %% %d, cg = e / %d, qq = pp * 2;\n", ind, "", np, np);
        sb(b, "%*sconst int px = qq %% %d, py = qq / %d %% %d, pz = qq / %d;\n", ind, "", c->PXs, c->PXs, c->PY, c->PXs * c->PY);
        sb(b, "%*sconst int pa = %d * z0 + pz - %d, pb = %d * y0 + py - %d, c0 = ci0 + cg * 8;\n", ind, "", c->S[0], (int)c->P[0], c->S[1], (int)c->P[1]);
        wg_halo_x(b, c, ind);
        sb(b, "%*sconst int ok = c0 < %lld && pa >= 0 && pa < %lld && pb >= 0 && pb < %lld;\n", ind, "", C, (long long)D[0], (long long)D[1]);
        sb(b, "%*sconst int ok0 = ok && pv0 && xx0 >= 0 && xx0 < %lld, ok1 = ok && pv1 && xx1 >= 0 && xx1 < %lld;\n", ind, "", (long long)D[2], (long long)D[2]);
        sb(b, "%*ss%d = cg * %d + pp;\n", ind, "", j, 8 * S);
    } else {
        sb(b, "%*sconst int pp = e %% %d, cg = e / %d, qq = pp * 2;\n", ind, "", c->R * 4, c->R * 4);
        sb(b, "%*sconst int pa = z0 + qq / %d, pb = y0 + qq / 8 %% %d, xx0 = x0 + qq %% 8, xx1 = xx0 + 1, c0 = co0 + cg * 8;\n", ind, "", 8 * c->TY, c->TY);
        sb(b, "%*sconst int ok = c0 < %lld && pa < %lld && pb < %lld;\n", ind, "", C, (long long)D[0], (long long)D[1]);
        sb(b, "%*sconst int ok0 = ok && xx0 < %lld, ok1 = ok && xx0 + 1 < %lld;\n", ind, "", (long long)D[2], (long long)D[2]);
        sb(b, "%*ss%d = cg * %d + pp;\n", ind, "", j, 8 * S);
    }
    sb(b, "%*sconst int ca = pa < 0 ? 0 : pa < %lld ? pa : %lld, cb = pb < 0 ? 0 : pb < %lld ? pb : %lld, cc = c0 < %lld ? c0 : 0;\n", ind, "",
       (long long)D[0], (long long)D[0] - 1, (long long)D[1], (long long)D[1] - 1, C);
    sb(b, "%*sconst int cx0 = xx0 < 0 ? 0 : xx0 < %lld ? xx0 : %lld, cx1 = xx1 < 0 ? 0 : xx1 < %lld ? xx1 : %lld;\n", ind, "", (long long)D[2],
       (long long)D[2] - 1, (long long)D[2], (long long)D[2] - 1);
    sb(b, "%*sconst int64_t rb = ((n * %lldll + ca) * %lld + cb) * %lld, i0 = (rb + cx0) * %lld + cc, i1 = (rb + cx1) * %lld + cc;\n", ind, "",
       (long long)D[0], (long long)D[1], (long long)D[2], cl, cl);
    /* the codes and the scale at each position */
    for (int i = 0; i < nl; i++)   /* (load i at position h: u<2i + h>, m<2i + h>) */
        for (int h = 0; h < 2; h++) {
            const jslot *qi = &p->slot[k->p.x[lds[i]].a];
            const int s = k->p.x[lds[i]].a, u = 2 * i + h;
            const long long so = (long long)nwc_slot_so(qi), bw = nwc_slot_bw(qi);
            if (dt == ST_BF16) sb(b, "%*sconst uint4 u%d = __ldg((const uint4 *)(b%d + i%d));\n", ind, "", u, s, h);
            else if (dt == ST_MX8)
                sb(b, "%*sconst uint2 u%d = __ldg((const uint2 *)(b%d + i%d));\n%*sconst float m%d = nwc_mx_scale(b%d[%lldll + i%d / %lld]);\n", ind, "", u, s, h,
                   ind, "", u, s, so, h, bw);
            else
                sb(b, "%*sconst uint32_t u%d = __ldg((const uint32_t *)(b%d + i%d / 2));\n%*sconst float m%d = nwc_mx_scale(b%d[%lldll + i%d / %lld]);\n", ind,
                   "", u, s, h, ind, "", u, s, so, h, bw);
        }
    for (int ch = 0; ch < 8; ch++) {
        sb(b, "%*s{\n", ind, "");
        sb(b, "%*s    const int64_t v%d = n, v%d = cc + %d < %lld ? cc + %d : %lld, v%d = ca, v%d = cb;\n", ind, "", vb, vb + 1, ch, C, ch, C - 1, vb + 2, vb + 3);
        sb(b, "%*s    float lo = 0.0f, hi = 0.0f;\n", ind, "");
        for (int h = 0; h < 2; h++) {
            for (int i = 0; i < nl; i++) {
                const int u = 2 * i + h;
                if (dt == ST_BF16) snprintf(rep[i], sizeof rep[i], "__uint_as_float(u%d.%c %s)", u, "xyzw"[ch / 2], ch % 2 ? "& 0xffff0000u" : "<< 16");
                else if (dt == ST_MX8) snprintf(rep[i], sizeof rep[i], "(nwc_dec_e4m3(u%d.%c >> %d & 255u) * m%d)", u, ch < 4 ? 'x' : 'y', 8 * (ch % 4), u);
                else snprintf(rep[i], sizeof rep[i], "(nwc_e2m1_dec(u%d >> %d & 15u) * m%d)", u, 4 * ch, u);
            }
            sb(b, "%*s    {\n%*s        const int64_t v%d = cx%d;\n", ind, "", ind, "", vb + 4, h);
            value_sub_fast(b, k, root, h ? "hi" : "lo", ind + 8, nl, tok, rep);
            sb(b, "%*s    }\n", ind, "");
        }
        sb(b, "%*s    w%d_%d.%c = dc_pk(ok0 && c0 + %d < %lld ? lo : 0.0f, ok1 && c0 + %d < %lld ? hi : 0.0f);\n%*s}\n", ind, "", j, ch / 4, "xyzw"[ch % 4], ch, C, ch, C, ind, "");
    }
    ind -= 4;
    sb(b, "%*s}\n", ind, "");
}
/* one row element (wg_row_loads) of part x into r<j>_<word> and s<j> (the first word's place); mode 2 stores them */
static void wg_row_el(sbuf *b, const jprog *p, const kern *k, const dplan *c, int x, const char *dst, int j, int mode, int ind)
{
    const int nw = wg_rwords(c, x), nr = wg_rows(c, x);
    if (mode == 2) {
        sb(b, "%*sif (s%d >= 0) {\n", ind, "", j);
        for (int q = 0; q < nw; q++) sb(b, "%*s    %s[s%d + %d] = r%d_%d;\n", ind, "", dst, j, q, j, q);
        sb(b, "%*s}\n", ind, "");
        return;
    }
    int lds[WGV_MAX];
    char one[WGV_MAX];
    const int nl = wg_row_loads(p, k, c, x, lds, one), root = x ? k->ga : k->gbx, vb = x ? 0 : 5;
    const int64_t *D = x ? c->X : c->O;
    const long long C = (long long)(x ? c->Ci : c->Co), D2 = (long long)D[2];
    const int P = x ? (int)c->P[2] : 0, S = x ? c->S[2] : 1, np = x ? c->PX : 8;   /* (positions S x0 - P .. + np) */
    nwc_wgrow_n++;
    char tok[WGV_MAX][96], rep[WGV_MAX][96];
    for (int i = 0; i < nl; i++) nwc_cu_load_text(tok[i], sizeof tok[i], p, k->p.x[lds[i]].a, k->p.x[lds[i]].b);
    sb(b, "%*s{\n", ind, "");
    ind += 4;
    sb(b, "%*sconst int rr = e %% %d, cl = e / %d, ch = %s + cl, x00 = %d * x0;\n", ind, "", nr, nr, x ? "ci0" : "co0", S);
    if (x)
        sb(b, "%*sconst int py = rr %% %d, pz = rr / %d, pa = %d * z0 + pz - %d, pb = %d * y0 + py - %d;\n", ind, "", c->PY, c->PY, c->S[0], (int)c->P[0], c->S[1], (int)c->P[1]);
    else sb(b, "%*sconst int pa = z0 + rr / %d, pb = y0 + rr %% %d;\n", ind, "", c->TY, c->TY);
    sb(b, "%*ss%d = cl * %d + rr * %d;\n", ind, "", j, x ? c->XS : c->GS, nw);
    sb(b, "%*sconst int ok = ch < %lld && pa >= 0 && pa < %lld && pb >= 0 && pb < %lld;\n", ind, "", C, (long long)D[0], (long long)D[1]);
    sb(b, "%*sconst int64_t v%d = n, v%d = ch < %lld ? ch : %lld, v%d = pa < 0 ? 0 : pa < %lld ? pa : %lld, v%d = pb < 0 ? 0 : pb < %lld ? pb : %lld;\n", ind, "", vb, vb + 1, C, C - 1, vb + 2,
       (long long)D[0], (long long)D[0] - 1, vb + 3, (long long)D[1], (long long)D[1] - 1);
    sb(b, "%*sconst int64_t rb = (((v%d * %lldll + v%d) * %lld + v%d) * %lld + v%d) * %lld;\n", ind, "", vb, C, vb + 1, (long long)D[0], vb + 2, (long long)D[1], vb + 3, D2);
    int any1 = 0;
    for (int i = 0; i < nl; i++) any1 |= one[i];
    if (any1) sb(b, "%*sconst int64_t rb1 = ((v%d * %lldll + v%d) * %lld + v%d) * %lld;\n", ind, "", vb, (long long)D[0], vb + 2, (long long)D[1], vb + 3, D2);
    /* whole runs of 8 from x00 where three or more of their positions are asked, the others one by one; each place clamped into the row */
    const int nrun = (np - P) / 8 + ((np - P) % 8 >= 3);
    for (int q = 0; q < nrun; q++) sb(b, "%*sconst int q%d = x00 + %d <= %lld ? x00 + %d : %lld;\n", ind, "", q, 8 * q, D2 - 8, 8 * q, D2 - 8);
    for (int i = 0; i < nl; i++) {
        const int sl = k->p.x[lds[i]].a, bf = (int)p->slot[sl].dt == ST_BF16;
        for (int q = 0; q < nrun; q++)
            if (bf) sb(b, "%*sconst uint4 u%d_%d = __ldg((const uint4 *)(b%d + %s + q%d));\n", ind, "", i, q, sl, one[i] ? "rb1" : "rb", q);
            else
                sb(b, "%*sconst float4 u%d_%d = __ldg((const float4 *)(b%d + %s + q%d)), y%d_%d = __ldg((const float4 *)(b%d + %s + q%d) + 1);\n", ind, "", i, q, sl, one[i] ? "rb1" : "rb", q, i, q,
                   sl, one[i] ? "rb1" : "rb", q);
    }
    for (int a = 0; a < np; a++) {
        const int o = a - P;
        sb(b, "%*sfloat f%d = 0.0f;\n%*s{\n", ind, "", a, ind, "");
        sb(b, "%*s    const int xx = x00 + %d;\n%*s    const int64_t v%d = xx < 0 ? 0 : xx < %lld ? xx : %lld;\n", ind, "", o, ind, "", vb + 4, D2, D2 - 1);
        for (int i = 0; i < nl; i++) {
            const int sl = k->p.x[lds[i]].a, bf = (int)p->slot[sl].dt == ST_BF16, q = o >= 0 ? o / 8 : -1, h = o & 7;
            if (q < 0 || q >= nrun) {
                if (bf) sb(b, "%*s    const uint32_t z%d = (uint32_t)__ldg(b%d + %s + v%d) << 16;\n", ind, "", i, sl, one[i] ? "rb1" : "rb", vb + 4), snprintf(rep[i], sizeof rep[i], "__uint_as_float(z%d)", i);
                else sb(b, "%*s    const float z%d = __ldg(b%d + %s + v%d);\n", ind, "", i, sl, one[i] ? "rb1" : "rb", vb + 4), snprintf(rep[i], sizeof rep[i], "z%d", i);
            } else if (bf) snprintf(rep[i], sizeof rep[i], "__uint_as_float(u%d_%d.%c %s)", i, q, "xyzw"[h / 2], h % 2 ? "& 0xffff0000u" : "<< 16");
            else snprintf(rep[i], sizeof rep[i], "%c%d_%d.%c", h < 4 ? 'u' : 'y', i, q, "xyzw"[h % 4]);
        }
        sb(b, "%*s    float tv;\n", ind, "");
        value_sub_fast(b, k, root, "tv", ind + 4, nl, tok, rep);
        sb(b, "%*s    f%d = ok && xx >= 0 && xx < %lld ? tv : 0.0f;\n%*s}\n", ind, "", a, D2, ind, "");
    }
    for (int w = 0; w < nw; w++) {   /* (word w: slots 2w, 2w + 1, the positions wg_halo_x gives them) */
        int at[2];
        for (int h = 0; h < 2; h++) {
            const int px = 2 * w + h, ne = (c->PX + 1) / 2, no = c->PX / 2;
            at[h] = !x ? px : S > 1 ? (px < c->PXE ? (px < ne ? 2 * px : -1) : px - c->PXE < no ? 2 * (px - c->PXE) + 1 : -1) : px < c->PX ? px : -1;
        }
        char v[2][16];
        for (int h = 0; h < 2; h++) at[h] < 0 ? snprintf(v[h], sizeof v[h], "0.0f") : snprintf(v[h], sizeof v[h], "f%d", at[h]);
        sb(b, "%*sr%d_%d = dc_pk(%s, %s);\n", ind, "", j, w, v[0], v[1]);
    }
    sb(b, "%*s}\n", ind - 4, "");
}
static int wg_count(const dplan *c, int x)
{
    return x ? c->BN * (c->PZ * c->PY * c->PXs / (c->bf ? 2 : 1)) : c->BM * c->R * 8 / (c->bf ? 2 : 1);
}
/* (a part's elements: words, or under wg_vec runs of 8 channels at a position pair) */
static int wg_cnt(const jprog *p, const kern *k, const dplan *c, int x)
{
    const int m = wg_mode(p, k, c, x);
    if (m == 2) return (x ? c->BN : c->BM) * wg_rows(c, x);
    return !m ? wg_count(c, x) : x ? c->BN / 8 * (c->PZ * c->PY * c->PXs / 2) : c->BM / 8 * c->R * 4;
}
static void wg_el(sbuf *b, const jprog *p, const kern *k, const dplan *c, int x, const char *dst, int j, int mode, int ind)
{
    const int bf = c->bf, vl = wg_vec(p, k, c, x);
    if (vl < 0 && wg_mode(p, k, c, x) == 2) {
        wg_row_el(b, p, k, c, x, dst, j, mode, ind);
        return;
    }
    if (vl >= 0) {
        wg_vec_el(b, p, k, c, x, vl, dst, j, mode, ind);
        return;
    }
    if (mode == 2) {
        if (bf) sb(b, "%*sif (s%d >= 0) %s[s%d] = dc_pk(lo%d, hi%d);\n", ind, "", j, dst, j, j, j);
        else sb(b, "%*sif (s%d >= 0) %s[s%d] = lo%d;\n", ind, "", j, dst, j, j);
        return;
    }
    /* branch free: the operand is evaluated at the coordinates clamped into its domain (every load in bounds), the value
       selected after, so the loads of consecutive elements can be in flight together */
    sb(b, "%*s{\n", ind, "");
    ind += 4;
    if (!x) {
        const int NV = c->R * 8;
        split_e(b, reads_cl(p, k, k->gbx), NV / (bf ? 2 : 1), c->BM, "pp", "cl", ind);
        sb(b, "%*sconst int v = pp * %d;\n", ind, "", bf ? 2 : 1);
        sb(b, "%*sconst int oz = z0 + v / %d, oy = y0 + v / 8 %% %d, ox = x0 + v %% 8;\n", ind, "", 8 * c->TY, c->TY);
        sb(b, "%*sconst int co = co0 + cl, ok = co < %lld && oz < %lld && oy < %lld;\n", ind, "", (long long)c->Co, (long long)c->O[0], (long long)c->O[1]);
        sb(b, "%*sconst int64_t v5 = n, v6 = co < %lld ? co : %lld, v7 = oz < %lld ? oz : %lld, v8 = oy < %lld ? oy : %lld;\n", ind, "", (long long)c->Co,
           (long long)c->Co - 1, (long long)c->O[0], (long long)c->O[0] - 1, (long long)c->O[1], (long long)c->O[1] - 1);
        sb(b, "%*sfloat lo, hi = 0.0f;\n", ind, "");
        sb(b, "%*s{\n%*s    const int64_t v9 = ox < %lld ? ox : %lld;\n", ind, "", ind, "", (long long)c->O[2], (long long)c->O[2] - 1);
        (bf ? value_fast : value)(b, k, k->gbx, "lo", ind + 4);
        sb(b, "%*s    lo = ok && ox < %lld ? lo : 0.0f;\n%*s}\n", ind, "", (long long)c->O[2], ind, "");
        if (bf) {
            sb(b, "%*s{\n%*s    const int64_t v9 = ox + 1 < %lld ? ox + 1 : %lld;\n", ind, "", ind, "", (long long)c->O[2], (long long)c->O[2] - 1);
            (bf ? value_fast : value)(b, k, k->gbx, "hi", ind + 4);
            sb(b, "%*s    hi = ok && ox + 1 < %lld ? hi : 0.0f;\n%*s}\n", ind, "", (long long)c->O[2], ind, "");
        }
        if (mode == 0) sb(b, "%*s%s[cl * %d + pp] = %s;\n", ind, "", dst, c->GS, bf ? "dc_pk(lo, hi)" : "lo");
        else sb(b, "%*slo%d = lo, hi%d = hi, s%d = cl * %d + pp;\n", ind, "", j, j, j, c->GS);
    } else {
        const int np = c->PZ * c->PY * c->PXs / (bf ? 2 : 1);
        split_e(b, reads_cl(p, k, k->ga), np, c->BN, "pp", "cl", ind);
        sb(b, "%*sconst int q = pp * %d;\n", ind, "", bf ? 2 : 1);
        sb(b, "%*sconst int px = q %% %d, py = q / %d %% %d, pz = q / %d;\n", ind, "", c->PXs, c->PXs, c->PY, c->PXs * c->PY);
        sb(b, "%*sconst int iz = %d * z0 + pz - %d, iy = %d * y0 + py - %d;\n", ind, "", c->S[0], (int)c->P[0], c->S[1], (int)c->P[1]);
        wg_halo_x(b, c, ind);
        sb(b, "%*sconst int ci = ci0 + cl, ok = ci < %lld && iz >= 0 && iz < %lld && iy >= 0 && iy < %lld;\n", ind, "", (long long)c->Ci,
           (long long)c->X[0], (long long)c->X[1]);
        sb(b, "%*sconst int64_t v0 = n, v1 = ci < %lld ? ci : %lld, v2 = iz < 0 ? 0 : iz < %lld ? iz : %lld, v3 = iy < 0 ? 0 : iy < %lld ? iy : %lld;\n",
           ind, "", (long long)c->Ci, (long long)c->Ci - 1, (long long)c->X[0], (long long)c->X[0] - 1, (long long)c->X[1], (long long)c->X[1] - 1);
        sb(b, "%*sfloat lo, hi = 0.0f;\n", ind, "");
        for (int h = 0; h < 1 + bf; h++) {
            sb(b, "%*s{\n%*s    const int xx = xx%d;\n", ind, "", ind, "", h);
            sb(b, "%*s    const int64_t v4 = xx < 0 ? 0 : xx < %lld ? xx : %lld;\n", ind, "", (long long)c->X[2], (long long)c->X[2] - 1);
            (bf ? value_fast : value)(b, k, k->ga, h ? "hi" : "lo", ind + 4);
            sb(b, "%*s    %s = ok && pv%d && xx >= 0 && xx < %lld ? %s : 0.0f;\n%*s}\n", ind, "", h ? "hi" : "lo", h, (long long)c->X[2], h ? "hi" : "lo", ind, "");
        }
        if (mode == 0) sb(b, "%*s%s[cl * %d + pp] = %s;\n", ind, "", dst, c->XS, bf ? "dc_pk(lo, hi)" : "lo");
        else sb(b, "%*slo%d = lo, hi%d = hi, s%d = cl * %d + pp;\n", ind, "", j, j, j, c->XS);
    }
    sb(b, "%*s}\n", ind - 4, "");
}
/* element threadIdx.x + off of part x into registers suffixed j, branch free: past the end it loads the last one and stores
   nothing (s<j> -1), as it does unless ok (an expression) */
static void wg_piece(sbuf *b, const jprog *p, const kern *k, const dplan *c, int x, int j, int off, const char *ok, int ind)
{
    const int tot = wg_cnt(p, k, c, x);
    sb(b, "%*s{\n", ind, "");
    if (off + c->nthr <= tot) sb(b, "%*s    const int e = threadIdx.x + %d;\n", ind, "", off);
    else sb(b, "%*s    const int e0 = threadIdx.x + %d, e = e0 < %d ? e0 : %d;\n", ind, "", off, tot, tot - 1);
    wg_el(b, p, k, c, x, "", j, 1, ind + 4);
    if (off + c->nthr > tot) sb(b, "%*s    if (e0 >= %d) s%d = -1;\n", ind, "", tot, j);
    if (ok) sb(b, "%*s    if (!(%s)) s%d = -1;\n", ind, "", ok, j);
    sb(b, "%*s}\n", ind, "");
}
/* the whole tile: unrolled, every element's loads first (registers suffixed with the element), then their stores, in batches */
static int wg_count(const dplan *c, int x);
static void wg_stage(sbuf *b, const jprog *p, const kern *k, const dplan *c, const char *gd, const char *xd, int ind)
{
    const int U = c->U;
    for (int x = 0; x < 2; x++) {
        const int tot = wg_cnt(p, k, c, x), ni = (tot + c->nthr - 1) / c->nthr, gv = wg_mode(p, k, c, x);
        for (int j0 = 0; j0 < ni; j0 += U) {
            sb(b, "%*s{\n", ind, "");
            for (int j = j0; j < ni && j < j0 + U; j++) {
                wg_decl(b, c, x, gv, j, ind + 4);
                wg_piece(b, p, k, c, x, j, j * c->nthr, nullptr, ind + 4);
            }
            for (int j = j0; j < ni && j < j0 + U; j++) wg_el(b, p, k, c, x, x ? xd : gd, j, 2, ind + 4);
            sb(b, "%*s}\n", ind, "");
        }
    }
}
/* tile t's coordinates n, z0, y0, x0 */
static void wg_tile(sbuf *b, const dplan *c, const char *t, int ind)
{
    if (clift && c->ntile < (1ll << 31)) {
        tile_lift(b, c, t, ind);
        return;
    }
    /* (sizes written in: a tile count below 2^31 is divided in 32 bits - each 64-bit division by a constant is a 64-bit
       multiply-high, about ten instructions, three a tile in the loop of winding's weight-gradient kernels) */
    sb(b, c->ntile < (1ll << 31) ? "%*sunsigned bt = (unsigned)(%s);\n" : "%*sint64_t bt = %s;\n", ind, "", t);
    sb(b, "%*sconst int x0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", ind, "", (long long)c->nt[2], c->TX, (long long)c->nt[2]);
    sb(b, "%*sconst int y0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", ind, "", (long long)c->nt[1], c->TY, (long long)c->nt[1]);
    sb(b, "%*sconst int z0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", ind, "", (long long)c->nt[0], c->TZ, (long long)c->nt[0]);
    sb(b, "%*sconst int64_t n = bt;\n", ind, "");
}

static void wg_head(sbuf *b, const dplan *c, const char *ty)
{
    sb(b, "    extern __shared__ %s sm[];\n    %s *const gs0 = sm, *const xs0 = sm + %d;\n", ty, ty, c->BM * c->GS);
    const int kt = (int)(c->K[0] * c->K[1]);   /* (warp w: tap row w % kt, warp set w / kt) */
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, wz = w %% %d / %d, wy = w %% %d, ws = w / %d;\n", kt, (int)c->K[1], (int)c->K[1], kt);
    sb(b, "    (void)ws;\n");
    sb(b, "    const int co0 = (int)(blockIdx.y %% %lld) * %d, ci0 = (int)(blockIdx.y / %lld) * %d;\n", (long long)c->cbm, c->BM, (long long)c->cbm, c->BN);
}

/* the loop over the block's tiles: stages 1 stage each tile, then compute; stages 2 stage tile t + 1 into the other buffer while
   computing tile t, piece i of it loading before group i * G / NI of the G compute groups and storing lag groups later. The
   compute group gi is emitted by grp(b, c, gi) and reads gs, xs (this tile's buffers) */
typedef void wg_grp(sbuf *, const dplan *, int gi);
static void wg_loop(sbuf *b, const jprog *p, const kern *k, const dplan *c, int G, wg_grp *grp, const char *ty)
{
    sb(b, "    const int64_t tb = (int64_t)blockIdx.x * %lld, te = tb + %lld < %lld ? tb + %lld : %lld;\n", (long long)c->tpc, (long long)c->tpc,
       (long long)c->ntile, (long long)c->tpc, (long long)c->ntile);
    if (c->ST == 1) {
        sb(b, "    for (int64_t tile = tb; tile < te; tile++) {\n        %s *const gs = gs0, *const xs = xs0;\n", ty);
        sb(b, "        {\n");
        wg_tile(b, c, "tile", 12);
        sb(b, "            __syncthreads();\n");
        wg_stage(b, p, k, c, "gs", "xs", 12);
        sb(b, "        }\n        __syncthreads();\n");
        for (int gi = 0; gi < G; gi++) grp(b, c, gi);
        sb(b, "    }\n");
        return;
    }
    const int n0 = (wg_cnt(p, k, c, 0) + c->nthr - 1) / c->nthr, n1 = (wg_cnt(p, k, c, 1) + c->nthr - 1) / c->nthr, NI = n0 + n1, lag = 2;
    const int gv[2] = {wg_mode(p, k, c, 0), wg_mode(p, k, c, 1)};
    const size_t bw = c->sbuf / 4;
    sb(b, "    {\n");
    wg_tile(b, c, "tb", 8);
    wg_stage(b, p, k, c, "gs0", "xs0", 8);
    sb(b, "    }\n");
    sb(b, "    for (int64_t tile = tb, it = 0; tile < te; tile++, it++) {\n        __syncthreads();\n");
    sb(b, "        %s *const gs = gs0 + (it & 1) * %zu, *const xs = xs0 + (it & 1) * %zu;\n", ty, bw, bw);
    sb(b, "        %s *const gn = gs0 + (~it & 1) * %zu, *const xn = xs0 + (~it & 1) * %zu;\n", ty, bw, bw);
    sb(b, "        const int nx = tile + 1 < te;\n");
    wg_tile(b, c, "nx ? tile + 1 : tile", 8);   /* the last tile stages itself again, stores nothing */
    for (int gi = 0, pl = 0, ps = 0; gi < G; gi++) {
        for (; pl < NI && pl * G / NI <= gi; pl++) {
            const int x = pl >= n0, e = x ? pl - n0 : pl;
            wg_decl(b, c, x, gv[x], pl, 8);
            wg_piece(b, p, k, c, x, pl, e * c->nthr, "nx", 8);
        }
        grp(b, c, gi);
        for (; ps < pl && (ps * G / NI + lag <= gi || gi == G - 1); ps++) wg_el(b, p, k, c, ps >= n0, ps >= n0 ? "xn" : "gn", ps, 2, 8);
    }
    sb(b, "    }\n");
}

static void wg_store(sbuf *b, const kern *k, const dplan *c, const char *co, const char *ci, const char *tx, const char *v)
{
    if (k->wsw) {   /* (W[ci][co][K - 1 - tap]) */
        char at[384];
        const long long K0 = c->K[0], K1 = c->K[1], K2 = c->K[2], w = c->Co * c->Ci * K0 * K1 * K2;
        snprintf(at, sizeof at, "((%s * %lld + %s) * %lld + (%lld - wz)) * %lld + (%lld - wy) * %lld + (%lld - %s)", ci, (long long)c->Co, co, K0, K0 - 1, K1 * K2, K1 - 1, K2, K2 - 1, tx);
        sb(b, "    if (%s < %lld && %s < %lld) ", co, (long long)c->Co, ci, (long long)c->Ci);
        if (k->wpart) sb(b, "b%d[(int64_t)blockIdx.x * %lldll + %s] = %s;\n", k->wpart - 1, w, at, v);
        else if (c->chunks > 1) sb(b, "atomicAdd(&b%d[%s], %s);\n", k->out, at, v);
        else sb(b, "b%d[%s] = %s;\n", k->out, at, v);
        return;
    }
    char at[256];
    snprintf(at, sizeof at, "b%d[((%s * %lld + %s) * %lld + wz) * %lld + wy * %lld + %s]", k->out, co, (long long)c->Ci, ci, (long long)c->K[0],
             (long long)(c->K[1] * c->K[2]), (long long)c->K[2], tx);
    if (k->wpart)   /* (chunk blockIdx.x's row of the partials) */
        sb(b, "    if (%s < %lld && %s < %lld) b%d[(int64_t)blockIdx.x * %lldll + ((%s * %lld + %s) * %lld + wz) * %lld + wy * %lld + %s] = %s;\n", co,
           (long long)c->Co, ci, (long long)c->Ci, k->wpart - 1, (long long)(c->Co * c->Ci * c->K[0] * c->K[1] * c->K[2]), co, (long long)c->Ci, ci,
           (long long)c->K[0], (long long)(c->K[1] * c->K[2]), (long long)c->K[2], tx, v);
    else if (c->chunks > 1) sb(b, "    if (%s < %lld && %s < %lld) atomicAdd(&%s, %s);\n", co, (long long)c->Co, ci, (long long)c->Ci, at, v);
    else sb(b, "    if (%s < %lld && %s < %lld) %s = %s;\n", co, (long long)c->Co, ci, (long long)c->Ci, at, v);
}

/* bf16: group s is voxel rows 2s, 2s + 1 (k 16 = two rows of 8): A = g by ldmatrix, B = the halo row at each tap x */
static void wg_grp_bf16(sbuf *b, const dplan *c, int s)
{
    const int KW = (int)c->K[2], r0 = 2 * s, r1 = r0 + 1;
    const int p0 = (c->S[0] * (r0 / c->TY) * c->PY + c->S[1] * (r0 % c->TY)) * c->PXs, p1 = (c->S[0] * (r1 / c->TY) * c->PY + c->S[1] * (r1 % c->TY)) * c->PXs;
    sb(b, "        {\n");
    sb(b, "            const uint32_t ga = (uint32_t)__cvta_generic_to_shared(gs) + gl;\n            const uint32_t *const xb = xs + xo;\n");
    for (int i = 0; i < c->MT; i++)
        sb(b, "            uint4 a%d; asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(a%d.x), \"=r\"(a%d.y), \"=r\"(a%d.z), \"=r\"(a%d.w) : \"r\"(ga));\n",
           i, (i * 16 * c->GS + 8 * s) * 4, i, i, i, i);
    if (c->tk) {   /* (column g: the row at tap x g, xo's half-word shift gp; p0, p1 even) */
        sb(b, "            { const uint32_t b0 = __funnelshift_r(xb[%d], xb[%d], gp), b1 = __funnelshift_r(xb[%d], xb[%d], gp);\n", p0 / 2, p0 / 2 + 1, p1 / 2,
           p1 / 2 + 1);
        for (int i = 0; i < c->MT; i++) sb(b, "              DC_MMA(d0_%d_0, a%d, b0, b1);\n", i, i);
        sb(b, "            }\n        }\n");
        return;
    }
    for (int x = 0; x < KW; x++)
        for (int j = 0; j < c->NT; j++) {
            const int sx = c->S[2] > 1 ? (x & 1 ? c->PXE : 0) + x / 2 : x;   /* (tap x's slot: dplan PXE) */
            const int o0 = j * 8 * c->XS + (p0 + sx) / 2, o1 = j * 8 * c->XS + (p1 + sx) / 2;
            if (sx % 2 == 0) sb(b, "            { const uint32_t b0 = xb[%d], b1 = xb[%d];\n", o0, o1);
            else
                sb(b, "            { const uint32_t b0 = __byte_perm(xb[%d], xb[%d], 0x5432), b1 = __byte_perm(xb[%d], xb[%d], 0x5432);\n", o0, o0 + 1, o1,
                   o1 + 1);
            for (int i = 0; i < c->MT; i++) sb(b, "              DC_MMA(d%d_%d_%d, a%d, b0, b1);\n", x, i, j, i);
            sb(b, "            }\n");
        }
    sb(b, "        }\n");
}

/* the balanced form (dplan bal): warp w takes m tile w % MT, n tile w / MT % NT and tap plane w / (MT NT), its products the
   plane's KH x KW taps. Group s as wg_grp_bf16's: A = the m tile's g, B = the halo's rows at tap rows ky (two voxel rows, so
   KH + 1 rows of the halo a group, each loaded once) */
static void wg_grp_bal(sbuf *b, const dplan *c, int s)
{
    const int KH = (int)c->K[1], KW = (int)c->K[2], r0 = 2 * s, nw = KW / 2 + 1;
    sb(b, "        {\n            const uint32_t ga = (uint32_t)__cvta_generic_to_shared(gs) + gl;\n            const uint32_t *const xb = xs + xo;\n");
    sb(b, "            uint4 a; asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(a.x), \"=r\"(a.y), \"=r\"(a.z), \"=r\"(a.w) : \"r\"(ga));\n", 8 * s * 4);
    const int R0 = (r0 / c->TY * c->PY + r0 % c->TY) * c->PXs / 2;   /* (r0 even: r0 + 1 in its plane) */
    for (int r = 0; r <= KH; r++)
        for (int q = 0; q < nw; q++) sb(b, "            const uint32_t h%d_%d = xb[%d];\n", r, q, R0 + r * c->PXs / 2 + q);
    for (int y = 0; y < KH; y++)
        for (int x = 0; x < KW; x++) {
            if (x % 2 == 0) sb(b, "            DC_MMA(d%d_%d, a, h%d_%d, h%d_%d);\n", y, x, y, x / 2, y + 1, x / 2);
            else
                sb(b, "            { const uint32_t b0 = __byte_perm(h%d_%d, h%d_%d, 0x5432), b1 = __byte_perm(h%d_%d, h%d_%d, 0x5432); DC_MMA(d%d_%d, a, b0, b1); }\n", y, x / 2, y, x / 2 + 1,
                   y + 1, x / 2, y + 1, x / 2 + 1, y, x);
        }
    sb(b, "        }\n");
}
_Atomic int nwc_wgbal_n;   /* (such kernels emitted: conv_test.c) */
static void emit_wg_bal(sbuf *b, const jprog *p, const kern *k, const dplan *c)
{
    nwc_wgbal_n++;
    const int KH = (int)c->K[1], KW = (int)c->K[2], Q = c->MT * c->NT;
    sb(b, "    const int g = l >> 2, t = l & 3, mt = w %% %d, nt = w / %d %% %d, wz = w / %d;\n", c->MT, c->MT, c->NT, Q);
    sb(b, "    const uint32_t gl = (uint32_t)(((mt * 16 + (l & 7) + (l >> 3 & 1) * 8) * %d + (l >> 4) * 4) * 4);\n", c->GS);
    sb(b, "    const int xo = (nt * 8 + g) * %d + t + wz * %d;\n", c->XS, c->PY * c->PXs / 2);
    for (int y = 0; y < KH; y++)
        for (int x = 0; x < KW; x++) sb(b, "    float d%d_%d_0 = 0.f, d%d_%d_1 = 0.f, d%d_%d_2 = 0.f, d%d_%d_3 = 0.f;\n", y, x, y, x, y, x, y, x);
    wg_loop(b, p, k, c, c->R / 2, wg_grp_bal, "uint32_t");
    for (int y = 0; y < KH; y++) {
        sb(b, "    { const int wy = %d;\n", y);
        for (int x = 0; x < KW; x++)
            for (int q = 0; q < 4; q++) {
                char co[64], ci[64], v[32], tx[8];
                snprintf(co, sizeof co, "(int64_t)(co0 + mt * 16 + %d + g)", (q >> 1) * 8);
                snprintf(ci, sizeof ci, "(int64_t)(ci0 + nt * 8 + %d + 2 * t)", q & 1);
                snprintf(v, sizeof v, "d%d_%d_%d", y, x, q);
                snprintf(tx, sizeof tx, "%d", x);
                wg_store(b, k, c, co, ci, tx, v);
            }
        sb(b, "    }\n");
    }
    sb(b, "}\n");
}

static void emit_wg_bf16(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KW = (int)c->K[2];
    header(b, p, ki, c->nthr, c->MB);
    if (c->bal) {
        sb(b, "    extern __shared__ uint32_t sm[];\n    uint32_t *const gs0 = sm, *const xs0 = sm + %d;\n", c->BM * c->GS);
        sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;\n");
        sb(b, "    const int co0 = (int)(blockIdx.y %% %lld) * %d, ci0 = (int)(blockIdx.y / %lld) * %d;\n", (long long)c->cbm, c->BM, (long long)c->cbm, c->BN);
        emit_wg_bal(b, p, k, c);
        return;
    }
    wg_head(b, c, "uint32_t");
    sb(b, "    const int g = l >> 2, t = l & 3;\n");
    /* ldmatrix x4 of g: matrix m = l >> 3 is rows (m & 1) * 8.. (channels), k half m >> 1 */
    sb(b, "    const uint32_t gl = (uint32_t)((((l & 7) + (l >> 3 & 1) * 8) * %d + (l >> 4) * 4) * 4);\n", c->GS);
    if (c->tk) {   /* (lane g: tap x g's row, channel 0; past KW tap 0, its sums not stored) */
        sb(b, "    const int gx = g < %d ? g : 0, gp = (gx & 1) * 16;\n", KW);
        sb(b, "    const int xo = t + (gx >> 1) + (wz * %d + wy) * %d;\n", c->PY, c->PXs / 2);
        for (int i = 0; i < c->MT; i++) sb(b, "    float d0_%d_0_0 = 0.f, d0_%d_0_1 = 0.f, d0_%d_0_2 = 0.f, d0_%d_0_3 = 0.f;\n", i, i, i, i);
        wg_loop(b, p, k, c, c->R / 2, wg_grp_bf16, "uint32_t");
        for (int i = 0; i < c->MT; i++)
            for (int q = 0; q < 4; q++) {   /* (value q: column 2 t + (q & 1), the tap x; a column past KW: ci 1, not stored) */
                char co[64], ci[64], v[32], tx[32];
                snprintf(co, sizeof co, "(int64_t)(co0 + %d + g)", i * 16 + (q >> 1) * 8);
                snprintf(ci, sizeof ci, "(int64_t)(2 * t + %d < %d ? 0 : 1)", q & 1, KW);
                snprintf(v, sizeof v, "d0_%d_0_%d", i, q);
                snprintf(tx, sizeof tx, "(2 * t + %d)", q & 1);
                wg_store(b, k, c, co, ci, tx, v);
            }
        sb(b, "}\n");
        return;
    }
    sb(b, "    const int xo = g * %d + t + (wz * %d + wy) * %d + ws * %d;\n", c->XS, c->PY, c->PXs / 2, c->NT * 8 * c->XS);
    for (int x = 0; x < KW; x++)
        for (int i = 0; i < c->MT; i++)
            for (int j = 0; j < c->NT; j++)
                sb(b, "    float d%d_%d_%d_0 = 0.f, d%d_%d_%d_1 = 0.f, d%d_%d_%d_2 = 0.f, d%d_%d_%d_3 = 0.f;\n", x, i, j, x, i, j, x, i, j, x, i, j);
    wg_loop(b, p, k, c, c->R / 2, wg_grp_bf16, "uint32_t");
    for (int x = 0; x < KW; x++)
        for (int i = 0; i < c->MT; i++)
            for (int j = 0; j < c->NT; j++)
                for (int q = 0; q < 4; q++) {
                    char co[64], ci[64], v[32], tx[8];
                    snprintf(co, sizeof co, "(int64_t)(co0 + %d + g)", i * 16 + (q >> 1) * 8);
                    snprintf(ci, sizeof ci, "(int64_t)(ci0 + ws * %d + %d + 2 * t)", c->NT * 8, j * 8 + (q & 1));
                    snprintf(v, sizeof v, "d%d_%d_%d_%d", x, i, j, q);
                    snprintf(tx, sizeof tx, "%d", x);
                    wg_store(b, k, c, co, ci, tx, v);
                }
    sb(b, "}\n");
}

/* f32: group row is one voxel row: g (4 channels x 8 voxels) and the halo row (BN / 8 channels) as float4, KW taps */
static void wg_grp_f32(sbuf *b, const dplan *c, int row)
{
    const int KW = (int)c->K[2], NX = c->PXs / 4, rz = row / c->TY, ry = row % c->TY;
    sb(b, "        {\n");
    for (int j = 0; j < c->BM / 4; j++)
        sb(b, "            const float4 g%d_0 = DC_LD4(&gs[(cgo * %d + %d) * %d + %d]), g%d_1 = DC_LD4(&gs[(cgo * %d + %d) * %d + %d]);\n", j, c->BM / 4,
           j, c->GS, row * 8, j, c->BM / 4, j, c->GS, row * 8 + 4);
    sb(b, "            const float *xh = xs + ((%d + wz) * %d + %d + wy) * %d;\n", rz, c->PY, ry, c->PXs);
    for (int i = 0; i < c->BN / 8; i++)
        for (int m = 0; m < NX; m++) sb(b, "            const float4 x%d_%d = DC_LD4(&xh[(cgi * %d + %d) * %d + %d]);\n", i, m, c->BN / 8, i, c->XS, 4 * m);
    for (int x = 0; x < KW; x++)
        for (int j = 0; j < c->BM / 4; j++)
            for (int i = 0; i < c->BN / 8; i++)
                for (int v = 0; v < 8; v++) {
                    const int xi = v + x;
                    sb(b, "            a%d_%d_%d = fmaf(g%d_%d.%c, x%d_%d.%c, a%d_%d_%d);\n", x, j, i, j, v / 4, "xyzw"[v % 4], i, xi / 4, "xyzw"[xi % 4], x, j, i);
                }
    sb(b, "        }\n");
}

static void emit_wg_f32(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KW = (int)c->K[2];
    header(b, p, ki, c->nthr, c->MB);
    wg_head(b, c, "float");
    sb(b, "    const int cgo = l >> 3, cgi = l & 7;\n");
    for (int x = 0; x < KW; x++)
        for (int j = 0; j < c->BM / 4; j++)
            for (int i = 0; i < c->BN / 8; i++) sb(b, "    float a%d_%d_%d = 0.f;\n", x, j, i);
    wg_loop(b, p, k, c, c->R, wg_grp_f32, "float");
    for (int x = 0; x < KW; x++)
        for (int j = 0; j < c->BM / 4; j++)
            for (int i = 0; i < c->BN / 8; i++) {
                char co[64], ci[64], v[32], tx[8];
                snprintf(co, sizeof co, "(int64_t)(co0 + cgo * %d + %d)", c->BM / 4, j);
                snprintf(ci, sizeof ci, "(int64_t)(ci0 + cgi * %d + %d)", c->BN / 8, i);
                snprintf(v, sizeof v, "a%d_%d_%d", x, j, i);
                snprintf(tx, sizeof tx, "%d", x);
                wg_store(b, k, c, co, ci, tx, v);
            }
    sb(b, "}\n");
}

/* ---- Winograd F(2x2, 3x3) in y, x, the z taps direct (the forward form, bf16; kern dv[8] 2). A block owns TZ x 8 x 8 output
   voxels (TZ x 16 columns: an output z and a 2x2 tile) and BM output channels. Per chunk of CK input channels the halo is
   staged as the direct conv stages it (fst_all, the operand's expression evaluated on the way); every input z-slice of it is
   transformed once, V = B^T d B along y, x (B^T rows 1 0 -1 0 | 0 1 1 0 | 0 -1 1 0 | 0 1 0 -1, in f32) into bf16
   V[point][z][tile][channel] (16-byte chunks of a row swizzled: ldmatrix conflict free); the 16 products U[kz][point] V run
   as m16n8k16 mma (co x column, K the chunk) summed over the 3 z taps, U packed by emit_pack_wino. A^T (1 1 1 0 | 0 1 -1 -1)
   is folded in per chunk: along x by the accumulators' mma chain (m1 seeds both outputs, U negated at c = 3), along y by adds
   into 4 sums per (co, column). 27 -> 12 multiplies an output; a full 3D F(2,3) (8) measured slower here: its fold and
   transform cost more than the multiplies saved. ---- */
static const int wino_bt[4][2][2] = {{{0, 1}, {2, -1}}, {{1, 1}, {2, 1}}, {{2, 1}, {1, -1}}, {{1, 1}, {3, -1}}};   /* rows of B^T */
static const int wino_at[2][4] = {{1, 1, 1, 0}, {0, 1, -1, -1}};

static void wino2_transform(sbuf *b, const dplan *c, int ind)
{
    const int CK2 = c->CK / 2, RPL = 128 / (c->CK * 2), NCH = c->CK / 8, items = c->PZ * 16 * CK2, ni = (items + c->nthr - 1) / c->nthr;
    for (int it = 0; it < ni; it++) {
        sb(b, "%*s{\n", ind, "");
        sb(b, "%*s    const int it = threadIdx.x + %d;\n", ind, "", it * c->nthr);
        if ((it + 1) * c->nthr > items) sb(b, "%*s    if (it < %d) {\n", ind, "", items);
        else sb(b, "%*s    {\n", ind, "");
        const int in = ind + 8;
        sb(b, "%*sconst int cp = it %% %d, t2 = it / %d %% 16, zi = it / %d;\n", in, "", CK2, CK2, CK2 * 16);
        sb(b, "%*sconst uint32_t *hp = xh + ((zi * %d + t2 / 4 * 2) * %d + t2 %% 4 * 2) * %d + cp;\n", in, "", c->PY, c->PX, c->SW);
        sb(b, "%*suint32_t *vp = vs + (zi * 16 + t2) * %d + ((((cp >> 2) ^ (t2 / %d %% %d)) << 2) | (cp & 3));\n", in, "", CK2, RPL, NCH);
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++) {
                sb(b, "%*sconst uint32_t u%d%d = hp[%d];\n", in, "", y, x, (y * c->PX + x) * c->SW);
                sb(b, "%*sconst float e%d%d_0 = nwc_float(u%d%d << 16), e%d%d_1 = nwc_float(u%d%d & 0xffff0000u);\n", in, "", y, x, y, x, y, x, y, x);
            }
        for (int x = 0; x < 4; x++)
            for (int h = 0; h < 2; h++)
                for (int j = 0; j < 4; j++)
                    sb(b, "%*sconst float f%d%d_%d = e%d%d_%d %c e%d%d_%d;\n", in, "", j, x, h, wino_bt[j][0][0], x, h, wino_bt[j][1][1] > 0 ? '+' : '-',
                       wino_bt[j][1][0], x, h);
        for (int bb = 0; bb < 4; bb++)
            for (int h = 0; h < 2; h++)
                for (int j = 0; j < 4; j++)
                    sb(b, "%*sconst float g%d%d_%d = f%d%d_%d %c f%d%d_%d;\n", in, "", bb, j, h, bb, wino_bt[j][0][0], h, wino_bt[j][1][1] > 0 ? '+' : '-', bb,
                       wino_bt[j][1][0], h);
        for (int bb = 0; bb < 4; bb++)
            for (int cc = 0; cc < 4; cc++) sb(b, "%*svp[%d] = %s(g%d%d_0, g%d%d_1);\n", in, "", (bb * 4 + cc) * c->PZ * 16 * CK2, c->hf ? "dc_ph" : "dc_pk", bb, cc, bb, cc);
        sb(b, "%*s    }\n%*s}\n", ind, "", ind, "");
    }
}

/* the outputs of value r of fragment (i, j) (the column n = (wn NT + j) 8 + 2 t + (r & 1): oz n / 16, the tile n % 16) */
static void wino2_cols(sbuf *b, const dplan *c, int j, int x)
{
    sb(b, "            {\n                const int nn = (wn * %d + %d) * 8 + 2 * t + %d, t2 = nn %% 16;\n", c->NT, j, x);
    sb(b, "                const int bz = z0 + nn / 16, by = y0 + t2 / 4 * 2, bx = x0 + t2 %% 4 * 2;\n");
}
_Atomic int nwc_wino_outs;   /* (the Winograd kernels emitted with a bf16 output or a map: conv_test.c) */
static void wino2_epilogue(sbuf *b, const jprog *p, const kern *k, const dplan *c)
{
    const int64_t cl = p->slot[k->out].cl;
    const int pair = c->O[2] % 2 == 0 && !cl;
    /* the stored value: the sums, or the epilogue's map of them (kern oex, or qx of a bf16 output), which the statistics after
       take too; bf16 (kern qo) rounds the sums where it stores (a map's statistics read it unrounded), as fwd_store_q */
    const int bf = k->qo == ST_BF16, ex = k->qx ? k->qx - 1 : k->oex ? k->oex : -1;
    char odd[48];
    snprintf(odd, sizeof odd, "if (ox + 1 < %lld) ", (long long)c->O[2]);
    nwc_wino_outs += bf || ex >= 0;
    char *et = ex >= 0 ? stat_text(k, ex, 24) : nullptr;
    for (int i = 0; i < c->MT; i++)
        for (int h = 0; h < 2; h++) {
            sb(b, "    {\n        const int64_t co = cb * %d + (wm * %d + %d) * 16 + g + %d;\n", c->BM, c->MT, i, h * 8);
            sb(b, "        if (co < %lld) {\n", (long long)c->Co);
            for (int j = 0; j < c->NT; j++)
                for (int x = 0; x < 2; x++) {
                    wino2_cols(b, c, j, x);
                    for (int oy = 0; oy < 2; oy++) {
                        sb(b, "                if (bz < %lld && by + %d < %lld && bx < %lld) {\n", (long long)c->O[0], oy, (long long)c->O[1], (long long)c->O[2]);
                        sb(b, "                    const int oz = bz, oy = by + %d, ox = bx;\n", oy);
                        if (cl)
                            sb(b, "                    const int64_t o = (((n * %lld + oz) * %lld + oy) * %lld + ox) * %lld + co;\n", (long long)c->O[0], (long long)c->O[1],
                               (long long)c->O[2], (long long)cl);
                        else
                            sb(b, "                    const int64_t o = (((n * %lld + co) * %lld + oz) * %lld + oy) * %lld + ox;\n", (long long)c->Co, (long long)c->O[0],
                               (long long)c->O[1], (long long)c->O[2]);
                        for (int e = 0; et && e < 2; e++) {
                            sb(b, "                    %s{\n                        const int64_t v10 = n, v11 = co, v12 = oz, v13 = oy, v14 = ox + %d;\n", e && !pair ? odd : "", e);
                            sb(b, "                        const float ev = y%d_%d_%d_%d;\n%s                        y%d_%d_%d_%d = t%d;\n                    }\n", i, j, 2 * oy + e, 2 * h + x,
                               et, i, j, 2 * oy + e, 2 * h + x, ex);
                        }
                        if (bf) {
                            for (int e = 0; e < 2; e++) sb(b, "                    const uint16_t u%d = nwc_stbf(y%d_%d_%d_%d);\n", e, i, j, 2 * oy + e, 2 * h + x);
                            for (int e = 0; !et && e < 2; e++) sb(b, "                    y%d_%d_%d_%d = nwc_float((uint32_t)u%d << 16);\n", i, j, 2 * oy + e, 2 * h + x, e);
                            if (pair) sb(b, "                    *(uint32_t *)&b%d[o] = (uint32_t)u0 | (uint32_t)u1 << 16;\n", k->out);
                            else sb(b, "                    b%d[o] = u0;\n                    if (ox + 1 < %lld) b%d[o + %lld] = u1;\n", k->out, (long long)c->O[2], k->out, (long long)(cl ? cl : 1));
                        } else if (pair)
                            sb(b, "                    *(float2 *)&b%d[o] = make_float2(y%d_%d_%d_%d, y%d_%d_%d_%d);\n", k->out, i, j, 2 * oy, 2 * h + x, i, j, 2 * oy + 1,
                               2 * h + x);
                        else
                            sb(b, "                    b%d[o] = y%d_%d_%d_%d;\n                    if (ox + 1 < %lld) b%d[o + %lld] = y%d_%d_%d_%d;\n", k->out, i, j, 2 * oy,
                               2 * h + x, (long long)c->O[2], k->out, (long long)(cl ? cl : 1), i, j, 2 * oy + 1, 2 * h + x);
                        sb(b, "                }\n");
                    }
                    sb(b, "            }\n");
                }
            sb(b, "        }\n    }\n");
        }
    free(et);
    if (k->nst) {
        st_bf = st_lane_f() && st_blkf(k) && c->BM <= c->nthr;
        stats_init(b, k, c);
        for (int i = 0; i < c->MT; i++)
            for (int h = 0; h < 2; h++) {
                sb(b, "    {\n        const int64_t co = cb * %d + (wm * %d + %d) * 16 + g + %d;\n", c->BM, c->MT, i, h * 8);
                sb(b, "        float s0 = 0.f, s1 = 0.f, s2 = 0.f;\n");
                shift_decl(b, k, 8);
                sb(b, "        if (co < %lld) {\n            const int64_t v11 = co;\n", (long long)c->Co);
                for (int j = 0; j < c->NT; j++)
                    for (int x = 0; x < 2; x++) {
                        wino2_cols(b, c, j, x);
                        for (int o = 0; o < 4; o++) {
                            sb(b, "                if (bz < %lld && by + %d < %lld && bx + %d < %lld) {\n", (long long)c->O[0], o >> 1, (long long)c->O[1], o & 1,
                               (long long)c->O[2]);
                            sb(b, "                    const int64_t v12 = bz, v13 = by + %d, v14 = bx + %d;\n                    const float ev = y%d_%d_%d_%d;\n", o >> 1,
                               o & 1, i, j, o, 2 * h + x);
                            shift_get(b, k, c, 20);
                            for (int st = 0; st < k->nst; st++) stat_add(b, k, st, st == 0 ? "s0" : st == 1 ? "s1" : "s2", 20);
                            sb(b, "                }\n");
                        }
                        sb(b, "            }\n");
                    }
                sb(b, "        }\n");
                stats_lanes4(b, k, c);
                sb(b, "    }\n");
            }
        stats_flush(b, k, c);
        st_bf = 0;
    }
    sb(b, "}\n");
}

/* the products: steps s = (point b, c, tap kz) in chain order (c 1, 0, 3, 2 per b), each MT A fragments (U, global, loaded PF
   steps ahead) and NT B fragments (V, ldmatrix), KS k steps; the next chunk's halo staged in pieces between steps (stages 2) */
static void emit_fwd_wino2(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int CK2 = c->CK / 2, KS = c->CK / 16, RPL = 128 / (c->CK * 2), NCH = c->CK / 8, S = 48, PF = 2, hf = k->whf;
    const int64_t KCW = c->Cipw / 16;
    const int HW = (int)(c->hbytes / 4), NI = (fst_total(p, k, c) + c->nthr - 1) / c->nthr;
    header(b, p, ki, c->nthr, c->MB);
    sb(b, "    extern __shared__ uint32_t xs[];\n    uint32_t *const vs = xs + %d;\n", HW * c->ST);
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3, wm = w %% %d, wn = w / %d;\n", c->WM, c->WM);
    tile_of(b, c, "blockIdx.x");
    sb(b, "    const int cb = blockIdx.y;\n");
    sb(b, "    const int hs = (l >> 3 & 1) ^ ((l & 7) / %d %% %d);\n", RPL, NCH);
    sb(b, "    const uint32_t vb = (uint32_t)__cvta_generic_to_shared(vs) + (uint32_t)((((wn * %d + (l >> 4 & 1)) * 8 + (l & 7)) * %d) * 4);\n", c->NT, CK2);
    for (int kc = 0; kc < KS; kc++) sb(b, "    const uint32_t lb%d = vb + (uint32_t)(((%d ^ hs) * 4) * 4);\n", kc, 2 * kc);
    sb(b, "    const uint4 *wa = (const uint4 *)b%d + ((int64_t)(cb * %d + wm * %d) * %lld) * 32 + l;\n", k->aux, c->BM / 16, c->MT, (long long)(48 * KCW));
    sb(b, hf ? "    const uint32_t zf_0 = 0, zf_1 = 0;\n" : "    const float zf_0 = 0.f, zf_1 = 0.f, zf_2 = 0.f, zf_3 = 0.f;\n");
    for (int i = 0; i < c->MT; i++)
        for (int j = 0; j < c->NT; j++)
            for (int o = 0; o < 4; o++) sb(b, "    float y%d_%d_%d_0 = 0.f, y%d_%d_%d_1 = 0.f, y%d_%d_%d_2 = 0.f, y%d_%d_%d_3 = 0.f;\n", i, j, o, i, j, o, i, j, o, i, j, o);
    if (c->ST == 2) fst_all(b, p, k, c, "0", "xs", 4);
    sb(b, "    for (int c0 = 0, it = 0; c0 < %lld; c0 += %d, it++) {\n", (long long)c->Cip, c->CK);
    sb(b, "        __syncthreads();\n");
    if (c->ST == 1) {
        sb(b, "        const uint32_t *const xh = xs;\n");
        fst_all(b, p, k, c, "c0", "xs", 8);
        sb(b, "        __syncthreads();\n");
    } else {
        sb(b, "        const uint32_t *const xh = xs + (it & 1) * %d;\n", HW);
        sb(b, "        uint32_t *const xn = xs + (~it & 1) * %d;\n        const int nx = c0 + %d < %lld, c1 = c0 + %d;\n", HW, c->CK, (long long)c->Cip, c->CK);
    }
    sb(b, "        const uint4 *wc = wa + (c0 >> 4) * 32;\n");
    static const int order[4] = {1, 0, 3, 2};
    int st[48][3];   /* step: b, c, kz */
    for (int s = 0; s < S; s++) st[s][0] = s / 12, st[s][1] = order[s / 3 % 4], st[s][2] = s % 3;
#define WINO_LOADA(s)                                                                                                                 \
    for (int i = 0; i < c->MT; i++)                                                                                                    \
        for (int kc = 0; kc < KS; kc++)                                                                                                \
            sb(b, "        const uint4 a%d_%d_%d = __ldg(wc + %lld);\n", s, i, kc,                                                    \
               (long long)((((int64_t)i * 48 + st[s][2] * 16 + st[s][0] * 4 + st[s][1]) * KCW + kc) * 32))
    for (int s = 0; s < PF && s < S; s++) WINO_LOADA(s);
    wino2_transform(b, c, 8);
    sb(b, "        __syncthreads();\n");
    for (int s = 0, pl = 0, ps = 0; s < S; s++) {
        const int bb = st[s][0], cc = st[s][1], kz = st[s][2], xi = bb * 4 + cc;
        if (s % 12 == 0)
            for (int i = 0; i < c->MT; i++)
                for (int j = 0; j < c->NT; j++)
                    if (hf) sb(b, "        uint32_t t%d_%d_%d_0, t%d_%d_%d_1, p%d_%d_%d_0, p%d_%d_%d_1, q%d_%d_%d_0, q%d_%d_%d_1;\n", bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j);
                    else sb(b, "        float t%d_%d_%d_0, t%d_%d_%d_1, t%d_%d_%d_2, t%d_%d_%d_3, p%d_%d_%d_0, p%d_%d_%d_1, p%d_%d_%d_2, p%d_%d_%d_3, q%d_%d_%d_0, q%d_%d_%d_1, q%d_%d_%d_2, q%d_%d_%d_3;\n",
                       bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j, bb, i, j);
        for (; c->ST == 2 && pl < NI && pl * S / NI <= s; pl++) fst_piece(b, p, k, c, "c1", pl, pl * c->nthr, "nx", 8);
        if (s + PF < S) WINO_LOADA(s + PF);
        const char *dst = cc == 1 || cc == 2 ? "t" : cc == 0 ? "p" : "q";
        sb(b, "        {\n");
        for (int kc = 0; kc < KS; kc++)
            for (int j = 0; j < c->NT; j += 2) {
                const int off = (((xi * c->PZ + kz) * 16 + j * 8) * CK2) * 4;
                if (j + 1 < c->NT) {
                    sb(b, "            uint32_t b%d_%d_0, b%d_%d_1, b%d_%d_0, b%d_%d_1;\n", j, kc, j, kc, j + 1, kc, j + 1, kc);
                    sb(b, "            asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b%d_%d_0), \"=r\"(b%d_%d_1), \"=r\"(b%d_%d_0), \"=r\"(b%d_%d_1) : \"r\"(lb%d));\n",
                       off, j, kc, j, kc, j + 1, kc, j + 1, kc, kc);
                } else {
                    sb(b, "            uint32_t b%d_%d_0, b%d_%d_1;\n", j, kc, j, kc);
                    sb(b, "            asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%0,%%1}, [%%2+%d];\" : \"=r\"(b%d_%d_0), \"=r\"(b%d_%d_1) : \"r\"(lb%d));\n", off, j, kc,
                       j, kc, kc);
                }
            }
        for (int i = 0; i < c->MT; i++)
            for (int j = 0; j < c->NT; j++)
                for (int kc = 0; kc < KS; kc++) {
                    char a[32];
                    snprintf(a, sizeof a, "a%d_%d_%d", s, i, kc);
                    if (kz == 0 && kc == 0) {   /* the chain's first: t = m1, p = m0 + t, q = t - m3 (U negated), t = m2 */
                        char s0[32];
                        if (cc == 1 || cc == 2) snprintf(s0, sizeof s0, "zf");
                        else snprintf(s0, sizeof s0, "t%d_%d_%d", bb, i, j);
                        sb(b, "            DC_MMA%s(%s%d_%d_%d, %s, b%d_%d_0, b%d_%d_1, %s);\n", hf ? "H" : "C", dst, bb, i, j, a, j, kc, j, kc, s0);
                    } else if (hf)
                        sb(b, "            DC_MMAH(%s%d_%d_%d, %s, b%d_%d_0, b%d_%d_1, %s%d_%d_%d);\n", dst, bb, i, j, a, j, kc, j, kc, dst, bb, i, j);
                    else
                        sb(b, "            DC_MMA(%s%d_%d_%d, %s, b%d_%d_0, b%d_%d_1);\n", dst, bb, i, j, a, j, kc, j, kc);
                }
        sb(b, "        }\n");
        if (s % 12 == 11)   /* the point's chain done: p, q folded along y into the sums */
            for (int i = 0; i < c->MT; i++)
                for (int j = 0; j < c->NT; j++) {
                    if (hf)   /* (the point's f16 sums to f32: the folds and the sums over the chunks) */
                        for (int h = 0; h < 2; h++) {
                            sb(b, "        const float2 ft%d_%d_%d_%d = dc_uh(t%d_%d_%d_%d);\n", bb, i, j, h, bb, i, j, h);
                            sb(b, "        float2 fp%d_%d_%d_%d = dc_uh(p%d_%d_%d_%d), fq%d_%d_%d_%d = dc_uh(q%d_%d_%d_%d);\n", bb, i, j, h, bb, i, j, h, bb, i, j, h, bb, i, j, h);
                            for (int e = 0; e < 2; e++) {
                                const char xy = "xy"[e];
                                sb(b, "        fp%d_%d_%d_%d.%c += ft%d_%d_%d_%d.%c; fq%d_%d_%d_%d.%c -= ft%d_%d_%d_%d.%c;\n", bb, i, j, h, xy, bb, i, j, h, xy, bb, i, j, h, xy, bb, i, j, h, xy);
                                for (int oy = 0; oy < 2; oy++) {
                                    const int sg = wino_at[oy][bb];
                                    if (sg)
                                        sb(b, "        y%d_%d_%d_%d %c= fp%d_%d_%d_%d.%c; y%d_%d_%d_%d %c= fq%d_%d_%d_%d.%c;\n", i, j, 2 * oy, 2 * h + e, sg > 0 ? '+' : '-', bb, i, j, h, xy,
                                           i, j, 2 * oy + 1, 2 * h + e, sg > 0 ? '+' : '-', bb, i, j, h, xy);
                                }
                            }
                        }
                    for (int r = 0; r < 4 && !hf; r++) {
                        sb(b, "        p%d_%d_%d_%d += t%d_%d_%d_%d; q%d_%d_%d_%d -= t%d_%d_%d_%d;\n", bb, i, j, r, bb, i, j, r, bb, i, j, r, bb, i, j, r);
                        for (int oy = 0; oy < 2; oy++) {
                            const int sg = wino_at[oy][bb];
                            if (sg)
                                sb(b, "        y%d_%d_%d_%d %c= p%d_%d_%d_%d; y%d_%d_%d_%d %c= q%d_%d_%d_%d;\n", i, j, 2 * oy, r, sg > 0 ? '+' : '-', bb, i, j, r, i, j,
                                   2 * oy + 1, r, sg > 0 ? '+' : '-', bb, i, j, r);
                        }
                    }
                }
        for (; c->ST == 2 && ps < pl && (ps * S / NI + 2 <= s || s == S - 1); ps++) fst_el(b, p, k, c, "c1", "xn", ps, 2, 8);
    }
#undef WINO_LOADA
    sb(b, "    }\n");
    wino2_epilogue(b, p, k, c);
}

/* ---- the weight gradient on the block-scaled mma (graph.c wg_mx, after ultra's wgrad.cu) ----
   3^3, stride and pad 1, channels in and out multiples of 32 or padded to them with zeros; mx 2: e2m1 on kind::mxf4 m16n8k64, mx 1: e4m3 on kind::mxf8f6f4
   m16n8k32. The CONVW kernel (emit_wgq_prep) evaluates g and x (their expressions) for a row (n, z, y), a segment of 64 x and a
   block of 32 channels into shared memory, then re-blocks them along the voxels: g rounded per (channel, 32 x) (stochastically
   under the node's seed: ref.c wg_mx), and the three views v_k[x] = x[x + k - 1] of x likewise, nearest. The reduction runs in
   K-units of 32 channels (a pair of 32-voxel blocks for e2m1, one block for e4m3): 1024 bytes, word k (8 e2m1 / 4 e4m3 values)
   of channel c at u32 (q >> 1) 128 + ((c & 7) 4 + k') 4 + (g) 2h + (q & 1), (x) 2 (q & 1) + h, q = c >> 3, (e2m1) k' = k and h
   the block, (e4m3) k' = k & 3, h = k >> 2: so a lane of an mma reads its A fragment of m-tile m as the uint4 at 512 m + 16 lane
   and its B fragments of n-tiles 2j, 2j + 1 as the uint4 at 512 j + 16 lane; the scale byte of channel c (block h) at 32 h +
   (c & 7) 4 + q of the unit's 32 SB after all units. The buffer: g's units, then x's three views. */
static int wq_sb(const dplan *c) { return c->mx == 2 ? 2 : 1; }   /* scale bytes a unit and channel */
static int wq_blk(const dplan *c) { return 1024 + 32 * wq_sb(c); }
static int64_t wq_ku(const dplan *c) { return c->N * c->zxm * c->O[1] * c->NP; }   /* (a plane's units: zxm planes, a z-chunk's most) */
static int64_t wgq_xoff(const dplan *c) { return wq_ku(c) * c->Cop * (32 + wq_sb(c)); }
int64_t nwc_conv_wgq_bytes(const kern *k)
{
    dplan c;
    plan(k, &c);
    return wgq_xoff(&c) + (k->wxd ? 0 : 3 * wq_ku(&c) * c.Cip * (32 + wq_sb(&c)));
}
/* NWC_NANCHECK: a wgq prep's workspace (host copy w) checked over the units its chunk wrote: n[0..3] its g codes, g scales, x
   codes, x scales that are NaN (e4m3 S1111111; a scale byte 0xff), n[4] its largest scale byte; 0, or -1 if not a wgq workspace */
int nwc_conv_wgq_check(const kern *k, const uint8_t *w, int64_t n[5])
{
    dplan c;
    plan(k, &c);
    if (!c.wgq) return -1;
    const int SB = wq_sb(&c);
    const int64_t KU = wq_ku(&c), nu = c.N * c.zxn * c.O[1] * c.NP, VST = KU * c.Cip * (32 + SB);
    for (int i = 0; i < 5; i++) n[i] = 0;
    for (int x = 0; x < (k->wxd ? 1 : 4); x++) {
        const int64_t C = x ? c.Cip : c.Cop, base = x ? wgq_xoff(&c) + (x - 1) * VST : 0;
        const uint8_t *cd = w + base, *sc = w + base + KU * C * 32;
        if (c.mx == 1)
            for (int64_t i = 0; i < nu * C * 32; i++) n[x ? 2 : 0] += (cd[i] & 0x7f) == 0x7f;
        for (int64_t i = 0; i < nu * C * SB; i++) {
            n[x ? 3 : 1] += sc[i] == 0xff;
            if (sc[i] != 0xff && sc[i] > n[4]) n[4] = sc[i];
        }
    }
    return 0;
}
/* the prep's operand (x: ga at v0..v4, else g: gbx at v5..v9) a plain load of a channels-last e2m1 or e4m3 slot whose
   32-channel blocks are 16 or 32 aligned bytes (index c + 32-aligned base, the block's scale one byte): the load node, else -1. Such
   an operand is read a position a thread, one or two uint4 and a scale byte decoded to its 32 channels, not a byte and a scale byte
   per value (the same values). NWC_WGQ_VEC=0: never; 4: e2m1 only */
static int wq_fast(const jprog *p, const kern *k, int x)
{
    const char *e = getenv("NWC_WGQ_VEC");
    if (e && !strcmp(e, "0")) return -1;
    const int r = x ? k->ga : k->gbx;
    const xn *l = &k->p.x[r];
    const int dt = (int)p->slot[l->a].dt;
    if (l->k != X_LOAD || (dt != ST_MX4 && !(dt == ST_MX8 && !(e && !strcmp(e, "4")))) || nwc_slot_bw(&p->slot[l->a]) != 32) return -1;
    const int vn = x ? 0 : 5, vc = vn + 1;
    static const int64_t pts[3][4] = {{0, 0, 0, 0}, {0, 1, 2, 3}, {0, 2, 1, 5}};
    for (int t = 0; t < 3; t++) {
        int64_t v[2 * NT_MAXDIM + 4] = {0};
        v[vn] = pts[t][0], v[vn + 2] = pts[t][1], v[vn + 3] = pts[t][2], v[vn + 4] = pts[t][3];
        const int64_t i0 = nwc_ieval(&k->p, l->b, v);
        if (i0 % 32) return -1;
        for (int ch = 1; ch < 32; ch++) {
            v[vc] = ch;
            if (nwc_ieval(&k->p, l->b, v) != i0 + ch) return -1;
        }
    }
    return r;
}
/* the prep's operand x as an expression (a norm's apply and its activation, or their backward, fused) over stored loads, each of
   one block of 32 channels at the operand's own position, as wq_fast's: their nodes into lds, the number; 0: not so. Every
   other load may depend on the channel and n only (a scale, a shift, a statistic). All of them are loaded whether their value is
   used or not, so none may stand under a select (a concat's arms, c < C1 ? a[c] : b[c - C1]: mega2_v32cat read past b, CUDA
   719); without one the scalar staging reads the same elements. NWC_WGQ_VEC=0 or 1: not (1: bare loads only) */
static int wq_vexpr(const jprog *p, const kern *k, int x, int *lds)
{
    const char *e = getenv("NWC_WGQ_VEC");
    if (e && (!strcmp(e, "0") || !strcmp(e, "1") || !strcmp(e, "4"))) return 0;
    const xpool *xp = &k->p;
    const int vn = x ? 0 : 5, vc = vn + 1;
    static const int64_t pts[4][4] = {{0, 0, 0, 0}, {0, 1, 2, 3}, {0, 2, 1, 5}, {0, 1, 1, 1}};
    int nl = 0, bad = 0, top = 0, *st = malloc(sizeof *st * (size_t)(3 * xp->n + 1));
    char *u = calloc((size_t)xp->n + 1, 1);
    st[top++] = x ? k->ga : k->gbx;
    while (top && !bad) {
        const int i = st[--top];
        if (i < 0 || u[i]) continue;
        u[i] = 1;
        const xn *n = &xp->x[i];
        if (n->k == X_RAND || n->k == X_SEL) bad = 1;
        if (n->k == X_LOAD) {
            const jslot *q = &p->slot[n->a];
            const int dt = (int)q->dt;
            int64_t at[4][32];
            for (int t = 0; t < 4; t++)
                for (int ch = 0; ch < 32; ch++) {
                    int64_t v[2 * NT_MAXDIM + 12] = {0};
                    v[vn] = pts[t][0], v[vc] = ch, v[vn + 2] = pts[t][1], v[vn + 3] = pts[t][2], v[vn + 4] = pts[t][3];
                    at[t][ch] = nwc_ieval(xp, n->b, v);
                }
            int run = 1, still = 1;
            for (int t = 0; t < 4; t++)
                for (int ch = 0; ch < 32; ch++) run &= at[t][0] % 32 == 0 && at[t][ch] == at[t][0] + ch, still &= at[t][ch] == at[0][ch];
            if (still) continue;
            if (!run || !q->cl || !(dt == ST_BF16 || ((dt == ST_MX8 || dt == ST_MX4) && nwc_slot_bw(q) == 32)) || nl == WGV_MAX) bad = 1;
            else lds[nl++] = i;
            continue;   /* (its index is loaded at the block's first channel) */
        }
        if (n->k == X_UN || n->k == X_CAST || n->k == X_QUANT || n->k == X_BIN) st[top++] = n->a;
        if (n->k == X_BIN) st[top++] = n->b;
    }
    free(st), free(u);
    return bad ? 0 : nl;
}
_Atomic int nwc_wgq_vexpr_n;   /* (operands staged so: the tests ask) */
/* the f32 loads of wq_vexpr's expression that depend on the channel (and n) only: their nodes into cs, their index's distance from
   the block's first channel's into dl; those whose distances are the same in every block and row n. (The index is written with
   launch parameters, clift: the compiler does not see that a group's channels read one statistic.) */
enum { WGV_CMAX = 16 };
static int wq_cloads(const jprog *p, const kern *k, int x, int *cs, int64_t (*dl)[32])
{
    const xpool *xp = &k->p;
    const int vn = x ? 0 : 5;
    int nc = 0, top = 0, *st = malloc(sizeof *st * (size_t)(3 * xp->n + 1));
    char *u = calloc((size_t)xp->n + 1, 1);
    st[top++] = x ? k->ga : k->gbx;
    while (top) {
        const int i = st[--top];
        if (i < 0 || u[i]) continue;
        u[i] = 1;
        const xn *n = &xp->x[i];
        if (n->k == X_LOAD) {
            if (p->slot[n->a].cl || (int)p->slot[n->a].dt != NT_F32 || nc == WGV_CMAX) continue;
            int ok = 1;
            for (int t = 0; t < 6 && ok; t++)   /* (n 0, 1; blocks 0, 1, 2) */
                for (int ch = 0; ch < 32; ch++) {
                    int64_t v[2 * NT_MAXDIM + 12] = {0}, v0[2 * NT_MAXDIM + 12] = {0};
                    v[vn] = v0[vn] = t / 3, v[vn + 1] = t % 3 * 32 + ch, v0[vn + 1] = t % 3 * 32;
                    const int64_t d = nwc_ieval(xp, n->b, v) - nwc_ieval(xp, n->b, v0);
                    if (!t) dl[nc][ch] = d;
                    else ok &= d == dl[nc][ch];
                }
            if (ok) cs[nc++] = i;
            continue;
        }
        if (n->k == X_UN || n->k == X_CAST || n->k == X_QUANT || n->k == X_BIN || n->k == X_SEL) st[top++] = n->a;
        if (n->k == X_BIN || n->k == X_SEL) st[top++] = n->b;
        if (n->k == X_SEL) st[top++] = n->c;
    }
    free(st), free(u);
    return nc;
}
/* the wgq prep k's x read by its CONV itself (kern wxd: wgq_xraw, wgq_xq): an e4m3 weight gradient whose x is a stored e4m3 slot
   read plainly (wq_fast), Ci a multiple of 32, the rings and the raw rows within shared memory. The x views' bytes (3 per value
   written by the prep, read again by the CONV) become one read of the stored slot; the same rounding. Off unless NWC_WGQ_XD=1: on
   mega ft (job 785, 5060 Ti) the prep's 64x32 192^3 went 8.2 -> 4.8 ms but its CONV 9.8 -> 16.6 (the rounding, 32 decodes a thread
   a row, outweighs the 48 mmas a warp a row): 449 -> 460 ms of kernels a step. (Each thread decoding its 34 values once for all
   three views, and a hardware e4m3x2 decode, would be the next try) */
int nwc_wgq_xdirect(const jprog *p, const kern *k)
{
    const char *e = getenv("NWC_WGQ_XD");
    if (!(e && !strcmp(e, "1")) || k->kind != K_CONVW || k->dmx != 1) return 0;
    dplan c;
    plan(k, &c);
    if (!c.wgq || c.wo || c.Ci % 32 || (size_t)(4 * 18 + 2 * 4) * 1056 + WXD_RAW > (size_t)nwc_gpu_smem()) return 0;   /* (not at z pad 0) */
    const int r = wq_fast(p, k, 1);
    return r >= 0 && (int)p->slot[k->p.x[r].a].dt == ST_MX8;
}
/* the fast load of operand x's position i (of the shared slots from s0) for the prep */
static void wq_vload(sbuf *b, const jprog *p, const kern *k, int x, const char *i, int s0, int ind, int wo)   /* (wo: dplan's; g at gz) */
{
    const long long W = k->dc[9];
    const int r = x ? k->ga : k->gbx, s = k->p.x[r].a;
    int lds[WGV_MAX];
    const int ve = wq_fast(p, k, x) < 0 ? wq_vexpr(p, k, x, lds) : 0;
    sb(b, "%*s{\n%*s    const int xx = x0 %s+ %s, ok = xx >= 0 && xx < %lld%s;\n", ind, "", ind, "", x ? "- 1 " : "", i, W, wo && !x ? " && gok" : "");
    if (x) sb(b, "%*s    const int64_t v0 = n, v1 = j * 32, v2 = z, v3 = y, v4 = xx < 0 ? 0 : xx < %lld ? xx : %lld;\n", ind, "", W, W - 1);
    else if (wo) sb(b, "%*s    const int64_t v5 = n, v6 = j * 32, v7 = gz < 0 ? 0 : gz < %lld ? gz : %lld, v8 = y, v9 = xx < %lld ? xx : %lld;\n", ind, "", k->dc[7],
                    k->dc[7] - 1, W, W - 1);   /* (clamped as the scalar staging's: its load is under ok) */
    else sb(b, "%*s    const int64_t v5 = n, v6 = j * 32, v7 = z, v8 = y, v9 = xx < %lld ? xx : %lld;\n", ind, "", W, W - 1);
    if (ve) {   /* (a position's 32 channels in one thread: each stored load a vector and its scale, then the expression by channel) */
        char tok[WGV_MAX + WGV_CMAX][96], rep[WGV_MAX + WGV_CMAX][96];
        int cs[WGV_CMAX];
        int64_t dl[WGV_CMAX][32];
        const int nc = wq_cloads(p, k, x, cs, dl);
        nwc_wgq_vexpr_n++;
        sb(b, "%*s    float *const d = fs + (%d + %s) * 33;\n%*s    if (ok) {\n", ind, "", s0, i, ind, "");
        for (int l = 0; l < ve; l++) {
            const xn *n = &k->p.x[lds[l]];
            const jslot *q = &p->slot[n->a];
            const int dt = (int)q->dt, nv = dt == ST_BF16 ? 4 : dt == ST_MX8 ? 2 : 1;
            nwc_cu_load_text(tok[l], sizeof tok[l], p, n->a, n->b);
            sb(b, "%*s        int64_t base%d;\n", ind, "", l);
            char bn[16];
            snprintf(bn, sizeof bn, "base%d", l);
            value(b, k, n->b, bn, ind + 8);
            for (int u = 0; u < nv; u++)
                sb(b, "%*s        const uint4 w%d_%d = *(const uint4 *)((const uint8_t *)b%d + (base%d %s) + %d);\n", ind, "", l, u, n->a, l,
                   dt == ST_BF16 ? "* 2" : dt == ST_MX8 ? "* 1" : ">> 1", 16 * u);
            if (dt != ST_BF16) sb(b, "%*s        const float sc%d = nwc_mx_scale(b%d[%lldll + (base%d >> 5)]);\n", ind, "", l, n->a, (long long)nwc_slot_so(q), l);
        }
        for (int l = 0; l < nc; l++) {
            const xn *n = &k->p.x[cs[l]];
            char in[16];
            nwc_cu_load_text(tok[ve + l], sizeof tok[0], p, n->a, n->b);
            snprintf(in, sizeof in, "ci%d", l);
            sb(b, "%*s        int64_t %s;\n", ind, "", in);
            value(b, k, n->b, in, ind + 8);
        }
        /* (CH channels at a time: their parameters, each value once, then the expressions, then the stores - a store may alias the
           loads, so one between two of them orders both. All 32 at once took 126 registers and a frame) */
        const char *che = getenv("NWC_WGQ_CH");
        const int CH = che && atoi(che) > 0 && 32 % atoi(che) == 0 ? atoi(che) : 8;
        for (int g = 0; g < 32; g += CH) {
            sb(b, "%*s        {\n%*s        float ", ind, "", ind, "");
            for (int c = g; c < g + CH; c++) sb(b, "%sr%d", c > g ? ", " : "", c);
            sb(b, ";\n");
            for (int l = 0; l < nc; l++)
                for (int c = g; c < g + CH; c++) {
                    int c0 = g;
                    while (dl[l][c0] != dl[l][c]) c0++;
                    if (c0 == c) sb(b, "%*s        const float cv%d_%d = b%d[ci%d + %lld];\n", ind, "", l, c, k->p.x[cs[l]].a, l, (long long)dl[l][c]);
                }
            for (int c = g; c < g + CH; c++) {
                for (int l = 0; l < nc; l++) {
                    int c0 = g;
                    while (dl[l][c0] != dl[l][c]) c0++;
                    snprintf(rep[ve + l], sizeof rep[0], "cv%d_%d", l, c0);
                }
                for (int l = 0; l < ve; l++) {
                    const int dt = (int)p->slot[k->p.x[lds[l]].a].dt;
                    if (dt == ST_BF16) snprintf(rep[l], sizeof rep[l], "__uint_as_float(w%d_%d.%c %s)", l, c / 8, "xyzw"[c % 8 / 2], c % 2 ? "& 0xffff0000u" : "<< 16");
                    else if (dt == ST_MX8) snprintf(rep[l], sizeof rep[l], "(nwc_dec_e4m3(w%d_%d.%c >> %d & 255u) * sc%d)", l, c / 16, "xyzw"[c % 16 / 4], 8 * (c % 4), l);
                    else snprintf(rep[l], sizeof rep[l], "(nwc_e2m1_dec(w%d_0.%c >> %d & 15u) * sc%d)", l, "xyzw"[c / 8], 4 * (c % 8), l);
                }
                sb(b, "%*s        {\n%*s            const int64_t v%d = j * 32 + %d;\n", ind, "", ind, "", x ? 1 : 6, c);
                char dst[16];
                snprintf(dst, sizeof dst, "r%d", c);
                value_sub_fast(b, k, r, dst, ind + 12, ve + nc, tok, rep);
                sb(b, "%*s        }\n", ind, "");
            }
            for (int c = g; c < g + CH; c++) sb(b, "%*s        d[%d] = r%d;\n", ind, "", c, c);
            sb(b, "%*s        }\n", ind, "");
        }
        sb(b, "%*s    } else\n%*s        for (int c = 0; c < 32; c++) d[c] = 0.f;\n%*s}\n", ind, "", ind, "", ind, "");
        return;
    }
    sb(b, "%*s    int64_t base;\n", ind, "");
    value(b, k, k->p.x[r].b, "base", ind + 4);
    sb(b, "%*s    float *const d = fs + (%d + %s) * 33;\n", ind, "", s0, i);
    static const char *const wc[4] = {"x", "y", "z", "w"};
    if ((int)p->slot[s].dt == ST_MX8) {   /* (e4m3: 32 bytes, two uint4) */
        sb(b, "%*s    if (ok) {\n%*s        const uint4 w0 = *(const uint4 *)(b%d + base), w1 = *(const uint4 *)(b%d + base + 16);\n", ind, "", ind, "", s, s);
        sb(b, "%*s        const float sc = nwc_mx_scale(b%d[%lldll + (base >> 5)]);\n", ind, "", s, (long long)nwc_slot_so(&p->slot[s]));
        for (int u = 0; u < 2; u++)
            for (int q = 0; q < 4; q++)
                for (int h = 0; h < 4; h++)
                    sb(b, "%*s        d[%d] = nwc_dec_e4m3(w%d.%s >> %d & 255u) * sc;\n", ind, "", 16 * u + 4 * q + h, u, wc[q], 8 * h);
    } else {
        sb(b, "%*s    if (ok) {\n%*s        const uint4 w = *(const uint4 *)(b%d + (base >> 1));\n", ind, "", ind, "", s);
        sb(b, "%*s        const float sc = nwc_mx_scale(b%d[%lldll + (base >> 5)]);\n", ind, "", s, (long long)nwc_slot_so(&p->slot[s]));
        for (int q = 0; q < 4; q++)
            for (int h = 0; h < 8; h++) sb(b, "%*s        d[%d] = nwc_e2m1_dec(w.%s >> %d & 15u) * sc;\n", ind, "", 8 * q + h, wc[q], 4 * h);
    }
    sb(b, "%*s    } else\n%*s        for (int c = 0; c < 32; c++) d[c] = 0.f;\n%*s}\n", ind, "", ind, "", ind, "");
}

/* NWC_WQ_LANE=1: a wgq gather iteration wholly inside the tile (128 (jj + 1) <= ne) takes its channel as the lane, c =
   threadIdx.x & 31, not e & 31 of the clamped e = min(e0, ne - 1): the same in every iteration, so the per-channel loads of the
   fused operand (GroupNorm's scale and shift, the bias, the statistics: b4[t0], b5[t0], ... b14[t5]) are the same addresses in
   all 16 of a thread's elements and mcc keeps one of each. The clamp hid that: 128 of mega2 a4's wgq q138bae8c77d8784a's 194
   LDGs a thread, in own SASS and ptxas alike: 74 with it, 76 registers for 126. Job 1382 (vast, own SASS): mega2 a4 step
   712.5 -> 696.7 ms (-2.2%), q3 1683.3 -> 1681.3. NWC_WQ_LANE=0: the clamped form */
static int wq_lane(void)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_WQ_LANE") && !strcmp(getenv("NWC_WQ_LANE"), "0"));
    return on;
}
static void emit_wgq_prep(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int f4 = c->mx == 2, SB = wq_sb(c);
    const long long CO = c->Co, CI = c->Ci, COP = c->Cop, CIP = c->Cip, D = c->O[0], H = c->O[1], W = c->O[2], NP = c->NP, NS = cdiv(c->O[2], 64), KU = wq_ku(c);
    const long long ZX = c->zxn;   /* (a z-chunk's rows: its planes from zx0) */
    char zo[32] = "";
    if (c->zx0) snprintf(zo, sizeof zo, " + %lld", (long long)c->zx0);
    header(b, p, ki, 128, 4);
    sb(b, "    extern __shared__ float fs[];\n");
    if (clift) {
        sb(b, "    const int64_t R = %s;\n", cq("blockIdx.x", NS, 0));
        sb(b, "    const int sg = (int)%s, x0 = sg * 64, j = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;\n", cq("blockIdx.x", NS, 1));
        sb(b, "    const int64_t n = %s;\n    const int z = (int)%s%s, y = (int)%s;\n", cq("(unsigned)R", ZX * H, 0), cq(cq("(unsigned)R", H, 0), ZX, 1), zo, cq("(unsigned)R", H, 1));
    } else {
        sb(b, "    const int64_t R = blockIdx.x / %lld;\n", NS);
        sb(b, "    const int sg = (int)(blockIdx.x %% %lld), x0 = sg * 64, j = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;\n", NS);
        sb(b, "    const int64_t n = R / %lld;\n    const int z = (int)(R / %lld %% %lld)%s, y = (int)(R %% %lld);\n", ZX * H, H, ZX, zo, H);
    }
    sb(b, "    if (threadIdx.x < 32) fs[%d + threadIdx.x] = 0.f;\n", WQ_ZS);
    if (c->wo) sb(b, "    const int gz = z - 1, gok = gz >= 0 && gz < %lld;   /* (g's output plane: zeros past its planes) */\n", D);
    /* slots of 33 floats: g at x0 + i in slot i (64), x at x0 - 1 + i in slot 64 + i (66), then a zero slot; consecutive threads
       along the channels of a channels-last operand, else along x */
    int vl[WGV_MAX];
    const int fg = CO % 32 == 0 && (wq_fast(p, k, 0) >= 0 || wq_vexpr(p, k, 0, vl)), nx = !k->wxd;
    const int fx = CI % 32 == 0 && (wq_fast(p, k, 1) >= 0 || (nx && wq_vexpr(p, k, 1, vl)));   /* (wxd: g only) */
    if (fg && fx && nx) {   /* both fast: g's 64 positions and x's 66 over the 128 threads */
        sb(b, "    for (int i = threadIdx.x; i < 130; i += 128) {\n");
        sb(b, "        if (i < 64) {\n            if (j < %lld) {\n", COP / 32);
        wq_vload(b, p, k, 0, "i", 0, 16, c->wo);
        sb(b, "            }\n        } else if (j < %lld) {\n            const int i1 = i - 64;\n", CIP / 32);
        wq_vload(b, p, k, 1, "i1", 64, 12, c->wo);
        sb(b, "        }\n    }\n");
    }
    for (int x = 0; x < 2; x++) {   /* (unrolled, 8 elements' loads in flight before their stores) */
        if ((fg && fx && nx) || (x && !nx)) break;
        if (x ? fx : fg) {
            sb(b, "    if (j < %lld)\n        for (int i = threadIdx.x; i < %d; i += 128)\n", (x ? CIP : COP) / 32, x ? 66 : 64);
            wq_vload(b, p, k, x, "i", x ? 64 : 0, 12, c->wo);
            continue;
        }
        const int cl = reads_cl(p, k, x ? k->ga : k->gbx), nv = x ? 66 : 64, ne = nv * 32, ni = (ne + 127) / 128;
        const long long CR = x ? CI : CO, CM = CR % 32;   /* (a last block of CM < 32 real channels: only those evaluated) */
        sb(b, "    if (j < %lld) {\n", (x ? CIP : COP) / 32);
        if (CM) sb(b, "        const int cj = j < %lld ? 32 : %lld, nej = %d * cj;\n", CR / 32, CM, nv);
        for (int j0 = 0; j0 < ni; j0 += 8) {
            sb(b, "        {\n");
            for (int jj = j0; jj < ni && jj < j0 + 8; jj++) {
                if (CM) {   /* (the iteration skipped by the whole block past nej; the padding's slots read as zero: below) */
                    sb(b, "            float val%d = 0.0f;\n            int sl%d = -1;\n            if (%d < nej) {\n", jj, jj, 128 * jj);
                    sb(b, "                const int e0 = threadIdx.x + %d, e = e0 < nej ? e0 : nej - 1;\n", 128 * jj);
                    if (cl) sb(b, "                const int i = cj == 32 ? e >> 5 : e / %lld, c = cj == 32 ? e & 31 : e %% %lld;\n", CM, CM);
                    else sb(b, "                const int i = e %% %d, c = e / %d;\n", nv, nv);
                } else {
                    sb(b, "            float val%d;\n            int sl%d;\n            {\n", jj, jj);
                    if (cl && wq_lane() && 128 * (jj + 1) <= ne)
                        sb(b, "                const int e0 = threadIdx.x + %d, i = (threadIdx.x >> 5) + %d, c = threadIdx.x & 31;\n", 128 * jj, 4 * jj);
                    else sb(b, "                const int e0 = threadIdx.x + %d, e = e0 < %d ? e0 : %d;\n", 128 * jj, ne, ne - 1);
                    if (cl && wq_lane() && 128 * (jj + 1) <= ne) {
                    } else if (cl) sb(b, "                const int i = e >> 5, c = e & 31;\n");
                    else sb(b, "                const int i = e %% %d, c = e / %d;\n", nv, nv);
                }
                sb(b, "                const int cc = j * 32 + c, xx = x0 %s+ i, ok = xx >= 0 && xx < %lld%s;\n", x ? "- 1 " : "", W, c->wo && !x ? " && gok" : "");
                if (x) sb(b, "                const int64_t v0 = n, v1 = cc, v2 = z, v3 = y, v4 = xx < 0 ? 0 : xx < %lld ? xx : %lld;\n", W, W - 1);
                /* (wo: g's plane gz clamped into its D planes like xx: the value is masked by gok, but value_fast loads it
                   eagerly, and gz = D (a z-chunk's last plane past g's) read a plane beyond g's buffer - a GPU fault (CUDA 719) at
                   P1024 wherever the plan put g at the arena's end: mega2 q3 + MEGA2_LOSS=x, wgq qe4b95df64a27477f) */
                else if (c->wo) sb(b, "                const int64_t v5 = n, v6 = cc, v7 = gz < 0 ? 0 : gz < %lld ? gz : %lld, v8 = y, v9 = xx < %lld ? xx : %lld;\n", D, D - 1, W, W - 1);
                else sb(b, "                const int64_t v5 = n, v6 = cc, v7 = z, v8 = y, v9 = xx < %lld ? xx : %lld;\n", W, W - 1);
                char dst[16];
                snprintf(dst, sizeof dst, "val%d", jj);
                value_fast(b, k, x ? k->ga : k->gbx, dst, 16);   /* (rounded to e2m1 / e4m3 after: value_fast's 2 ulp rarely move it) */
                if (CM) sb(b, "                val%d = ok ? val%d : 0.0f, sl%d = e0 < nej ? (%si) * 33 + c : -1;\n            }\n", jj, jj, jj, x ? "64 + " : "");
                else sb(b, "                val%d = ok ? val%d : 0.0f, sl%d = e0 < %d ? (%si) * 33 + c : -1;\n            }\n", jj, jj, jj, ne, x ? "64 + " : "");
            }
            for (int jj = j0; jj < ni && jj < j0 + 8; jj++) sb(b, "            if (sl%d >= 0) fs[sl%d] = val%d;\n", jj, jj, jj);
            sb(b, "        }\n");
        }
        sb(b, "    }\n");
    }
    sb(b, "    __syncthreads();\n");
    if (nx) sb(b, "    if (warp == 0 ? j >= %lld : j >= %lld) return;\n", COP / 32, CIP / 32);
    else sb(b, "    if (warp != 0 || j >= %lld) return;\n", COP / 32);
    sb(b, "    const int isg = warp == 0, kx = warp - 1, q = lane >> 3;\n");
    /* (a lane past the block's real channels reads the zero slot) */
    if (CO % 32 || CI % 32) sb(b, "    const int lz = lane >= (isg ? (j < %lld ? 32 : %lld) : (j < %lld ? 32 : %lld));\n", CO / 32, CO % 32 ? CO % 32 : 32, CI / 32, CI % 32 ? CI % 32 : 32);
    if (f4) sb(b, "    uint32_t pk0_0, pk0_1, pk0_2, pk0_3, pk1_0, pk1_1, pk1_2, pk1_3;\n");
    sb(b, "    const int64_t C = isg ? %lld : %lld;\n", COP, CIP);
    sb(b, "    uint8_t *const o = (uint8_t *)b%d + (isg ? 0 : %lldll + (int64_t)kx * %lldll);\n", k->out, (long long)wgq_xoff(c), KU * CIP * (32 + SB));
    for (int h = 0; h < 2; h++) {
        /* the unit: e2m1 the segment's pair (block h its half), e4m3 block 2 sg + h (none past the row) */
        char cond[64] = "1";
        if (!f4 && h) snprintf(cond, sizeof cond, "2 * sg + 1 < %lld", NP);
        sb(b, "    if (%s) {\n", cond);
        sb(b, "        const int64_t pq = R * %lld + %s;\n", NP, f4 ? "sg" : h ? "2 * sg + 1" : "2 * sg");
        sb(b, "        uint32_t *const ow = (uint32_t *)(o + (pq * C + j * 32) * 32) + (q >> 1) * 128 + (lane & 7) * 16;\n");
        sb(b, "        const int lim = %lld - 32 * (2 * sg + %d);\n        uint32_t am = 0;\n", W, h);
        for (int i = 0; i < 32; i++) {
            sb(b, "        const float f%d = nwc_mx_ftz(fs[(%d < lim%s ? (isg ? %d : %d + kx) : %d) * 33 + lane]);\n", i, i, CO % 32 || CI % 32 ? " && !lz" : "", 32 * h + i, 64 + 32 * h + i, 130);
            sb(b, "        { const uint32_t a = nwc_bits(f%d) & 0x7fffffffu; am = a > am ? a : am; }\n", i);
        }
        sb(b, "        const int qe = nwc_mx_e(am, %d);\n        const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n", f4);
        for (int i = 0; i < 32; i++) sb(b, "        float y%d = f%d * qm;\n", i, i);
        if (k->qseed) {
            /* (value i of the block's uniform: 16 bits of the hash of (block, i / 4), ref.c wg_mx) */
            sb(b, "        if (isg) {\n            const uint64_t fb = (uint64_t)(((((n * %lld + j * 32 + lane) * %lld + %s) * %lld + y) * %lld + 2 * sg + %d) * 8);\n", CO, D,
               c->wo ? "gz" : "z", H, (long long)cdiv(c->O[2], 32), h);
            for (int i = 0; i < 32; i++) {
                if (i % 4 == 0) sb(b, "            const uint64_t h%d = nwc_hash(%s, fb + %d);\n", i / 4, nwc_srseed(k->qseed), i / 4);
                sb(b, "            y%d = nwc_q_%s(y%d, (float)(uint32_t)(h%d >> %d & 0xffffu) * 0x1p-16f, 1);\n", i, f4 ? "e2m1" : "e4m3", i, i / 4, 16 * (i % 4));
            }
            sb(b, "        }\n");
        }
        if (f4)   /* (packed, stored after both halves: wgq_store4) */
            for (int w = 0; w < 4; w++)
                sb(b, "        pk%d_%d = dc_e2m1x2(y%d, y%d) | dc_e2m1x2(y%d, y%d) << 8 | dc_e2m1x2(y%d, y%d) << 16 | dc_e2m1x2(y%d, y%d) << 24;\n", h, w,
                   8 * w, 8 * w + 1, 8 * w + 2, 8 * w + 3, 8 * w + 4, 8 * w + 5, 8 * w + 6, 8 * w + 7);
        else
            for (int w = 0; w < 8; w++)
                sb(b, "        ow[%d + (isg ? %d + (q & 1) : 2 * (q & 1) + %d)] = dc_e4m3x2(y%d, y%d) | dc_e4m3x2(y%d, y%d) << 16;\n", 4 * (w & 3), 2 * (w >> 2),
                   w >> 2, 4 * w, 4 * w + 1, 4 * w + 2, 4 * w + 3);
        sb(b, "        o[%lldll * C + (pq * C + j * 32) * %d + %d + (lane & 7) * 4 + q] = (uint8_t)(qe + 127);\n    }\n", KU * 32, SB, f4 ? 32 * h : 0);
    }
    if (f4) {
        /* the unit's 16 words of lane pair (l, l ^ 8) (its channels' word w, half h at 4 w + 2 h + (q & 1) for g, 4 w + 2 (q & 1) + h
           for x): words 0-7 to the even lane, 8-15 to the odd one (a shuffle of w 2, 3 against w 0, 1), stored as 2 uint4 */
        sb(b, "    {\n        const int par = q & 1;\n");
        sb(b, "        uint32_t *const ow = (uint32_t *)(o + ((R * %lld + sg) * C + j * 32) * 32) + (q >> 1) * 128 + (lane & 7) * 16 + par * 8;\n", NP);
        for (int w = 0; w < 2; w++) {
            sb(b, "        {\n");
            for (int h = 0; h < 2; h++) {
                sb(b, "            const uint32_t r%d = __shfl_xor_sync(0xffffffffu, par ? pk%d_%d : pk%d_%d, 8);\n", h, h, w, h, w + 2);
                sb(b, "            const uint32_t m0%d = par ? r%d : pk%d_%d, m1%d = par ? pk%d_%d : r%d;\n", h, h, h, w, h, h, w + 2, h);
            }
            sb(b, "            *(uint4 *)(ow + %d) = isg ? make_uint4(m00, m10, m01, m11) : make_uint4(m00, m01, m10, m11);\n        }\n", 4 * w);
        }
        sb(b, "    }\n");
    }
    sb(b, "}\n");
}
/* the products: a block owns 32 x 32 channels and all 27 taps; a unit is 4 output planes z0.., one K-unit p of x and rows
   y0..y1 - 1 swept in y, the x rows of planes z0 - 1 .. z0 + 4 (3 views) in a ring of 4 slots and the g rows in one of 2, row r + 2
   loaded (cp.async) during row r's products. Warp (kz, ky, half) takes x row y + ky - 1 at the planes + kz - 1, the 3 views and
   n-tiles 2 half, 2 half + 1: 18 warps. Its sums go to the output (atomically when the units are split over chunks) */
static void wgq_load(sbuf *b, const dplan *c, const char *r)
{
    const int SB = wq_sb(c), BLK = wq_blk(c), XROW = 18 * BLK, GROW = 4 * BLK, NC = BLK / 16;
    const long long CO = c->Cop, CI = c->Cip, D = c->O[0] + 2 * c->wo, H = c->O[1], NP = c->NP, VST = wq_ku(c) * c->Cip * (32 + SB);   /* (D: the planes w) */
    sb(b, "        {\n            const int r = %s, lx = r <= y1, lg = r - 1 >= y0 && r - 1 < y1;\n", r);
    sb(b, "            const uint32_t xr = xs0 + (uint32_t)((r + 4) & 3) * %du, gr = xs0 + %du + (uint32_t)((r + 1) & 1) * %du;\n", XROW, 4 * XROW, GROW);
    sb(b, "            for (int i = threadIdx.x; i < %d; i += 576) {\n", XROW / 16 + GROW / 16);
    sb(b, "                if (i < %d) {\n                    if (!lx) continue;\n", XROW / 16);
    sb(b, "                    const int bk = i / %d, w = i - bk * %d, pl = bk / 3, k = bk - pl * 3, zw = z0 - 1 + pl;\n", NC, NC);
    sb(b, "                    const int ok = r >= 0 && r < %lld && zw >= 0 && zw < %lld;\n", H, D);
    sb(b, "                    const int64_t bq = ok ? ((n * %lld + zw - %lld) * %lld + r) * %lld + p : 0;\n", (long long)c->zxn, (long long)c->zx0, H, NP);
    sb(b, "                    const uint8_t *src = w < 64 ? xd + k * %lldll + bq * %lld + w * 16 : xsc + k * %lldll + bq * %lld + (w - 64) * 16;\n", VST, CI * 32, VST, CI * SB);
    sb(b, "                    asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(xr + (uint32_t)(bk * %d + w * 16)), \"l\"(src), \"r\"(ok ? 16 : 0));\n", BLK);
    sb(b, "                } else {\n                    if (!lg) break;\n");
    sb(b, "                    const int jj = i - %d, bk = jj / %d, w = jj - bk * %d, z = z0 + bk, ok = z < %lld;\n", XROW / 16, NC, NC, D);
    sb(b, "                    const int64_t bq = ok ? ((n * %lld + z - %lld) * %lld + r - 1) * %lld + p : 0;\n", (long long)c->zxn, (long long)c->zx0, H, NP);
    sb(b, "                    const uint8_t *src = w < 64 ? gd + bq * %lld + w * 16 : gsc + bq * %lld + (w - 64) * 16;\n", CO * 32, CO * SB);
    sb(b, "                    asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(gr + (uint32_t)(bk * %d + w * 16)), \"l\"(src), \"r\"(ok ? 16 : 0));\n", BLK);
    sb(b, "                }\n            }\n            asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n        }\n");
}
/* kern wxd: x's stored rows in the CONV. Row r of the unit's 6 planes z0 - 1 + pl, positions 32 p - 1 + i (i < 34, the three
   views' span), 32 channels of block cbi: their e4m3 codes by cp.async into raw slot (r + 2) & 1 (thread < 408: a half of a
   position's 32 bytes; zeros outside the volume), their scale bytes (thread < 204: a position) into register xsa, stored by
   wgq_xsst before the rounding (a row later, the load's latency behind a row of products); and g's row r - 1 as wgq_load */
static void wgq_xraw(sbuf *b, const jprog *p, const kern *k, const dplan *c, const char *r)
{
    const int SB = wq_sb(c), BLK = wq_blk(c), XROW = 18 * BLK, GROW = 4 * BLK, NC = BLK / 16, xl = wq_fast(p, k, 1), xs = k->p.x[xl].a;
    const long long CO = c->Cop, D = c->O[0], H = c->O[1], W = c->O[2], NP = c->NP;
    sb(b, "        {\n            const int r = %s, lx = r <= y1, lg = r - 1 >= y0 && r - 1 < y1;\n", r);
    sb(b, "            const uint32_t xr = xs0 + %du + (uint32_t)((r + 2) & 1) * %du, gr = xs0 + %du + (uint32_t)((r + 1) & 1) * %du;\n", 4 * XROW + 2 * GROW,
       6 * WXD_POS * 32, 4 * XROW, GROW);
    sb(b, "            if (lx && threadIdx.x < %d) {\n", 6 * WXD_POS * 2);
    sb(b, "                const int i = threadIdx.x, pl = i / %d, ps = (i - pl * %d) >> 1, hf = i & 1, zw = z0 - 1 + pl, xp = p * 32 - 1 + ps;\n", 2 * WXD_POS, 2 * WXD_POS);
    sb(b, "                const int ok = r >= 0 && r < %lld && zw >= 0 && zw < %lld && xp >= 0 && xp < %lld;\n", H, D, W);
    sb(b, "                const int64_t v0 = n, v1 = cbi * 32, v2 = ok ? zw : 0, v3 = ok ? r : 0, v4 = ok ? xp : 0;\n                int64_t base;\n");
    value(b, k, k->p.x[xl].b, "base", 16);
    sb(b, "                asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(xr + (uint32_t)((pl * %d + ps) * 32 + hf * 16)), \"l\"(b%d + base + hf * 16), \"r\"(ok ? 16 : 0));\n",
       WXD_POS, xs);
    sb(b, "                if (i < %d) {\n", 6 * WXD_POS);
    sb(b, "                    const int pl2 = i / %d, ps2 = i - pl2 * %d, zw2 = z0 - 1 + pl2, xp2 = p * 32 - 1 + ps2;\n", WXD_POS, WXD_POS);
    sb(b, "                    const int ok2 = r >= 0 && r < %lld && zw2 >= 0 && zw2 < %lld && xp2 >= 0 && xp2 < %lld;\n", H, D, W);
    sb(b, "                    const int64_t v0 = n, v1 = cbi * 32, v2 = ok2 ? zw2 : 0, v3 = ok2 ? r : 0, v4 = ok2 ? xp2 : 0;\n                    int64_t base;\n");
    value(b, k, k->p.x[xl].b, "base", 20);
    sb(b, "                    xsa = ok2 ? b%d[%lldll + (base >> 5)] : 0u;\n                }\n            }\n", xs, (long long)nwc_slot_so(&p->slot[xs]));
    sb(b, "            for (int i = threadIdx.x; lg && i < %d; i += 576) {\n", GROW / 16);
    sb(b, "                const int bk = i / %d, w = i - bk * %d, z = z0 + bk, ok = z < %lld;\n", NC, NC, D);
    sb(b, "                const int64_t bq = ok ? ((n * %lld + z - %lld) * %lld + r - 1) * %lld + p : 0;\n", (long long)c->zxn, (long long)c->zx0, H, NP);
    sb(b, "                const uint8_t *src = w < 64 ? gd + bq * %lld + w * 16 : gsc + bq * %lld + (w - 64) * 16;\n", CO * 32, CO * SB);
    sb(b, "                asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(gr + (uint32_t)(bk * %d + w * 16)), \"l\"(src), \"r\"(ok ? 16 : 0));\n", BLK);
    sb(b, "            }\n            asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n        }\n");
}
/* row r's scale bytes (wgq_xraw's xsa) into its raw slot */
static void wgq_xsst(sbuf *b, const dplan *c, const char *r, const char *reg)
{
    const int XROW = 18 * wq_blk(c), GROW = 4 * wq_blk(c);
    sb(b, "        if (threadIdx.x < %d) wsm[%d + ((%s + 2) & 1) * %d + threadIdx.x] = (uint8_t)%s;\n", 6 * WXD_POS, 4 * XROW + 2 * GROW + WXD_CODES, r,
       6 * WXD_POS, reg);
}
/* row r of x rounded along x into its ring slot, as the prep's views (emit_wgq_prep): thread (plane pl, view kv, channel lane) the
   32 values x[32 p + i + kv - 1] (zero past the row's end or outside the volume), their e4m3 block, in the K-unit's layout */
static void wgq_xq(sbuf *b, const dplan *c, const char *r)
{
    const int BLK = wq_blk(c), XROW = 18 * BLK, GROW = 4 * BLK, RAW0 = 4 * XROW + 2 * GROW;
    sb(b, "        {\n            const int r = %s, pl = threadIdx.x / 96, kv = (threadIdx.x >> 5) %% 3, q = lane >> 3, lim = %lld - 32 * p;\n", r, (long long)c->O[2]);
    sb(b, "            const uint8_t *const rc = wsm + %d + ((r + 2) & 1) * %d + pl * %d + kv * 32 + lane, *const rs = wsm + %d + ((r + 2) & 1) * %d + pl * %d + kv;\n",
       RAW0, 6 * WXD_POS * 32, WXD_POS * 32, RAW0 + WXD_CODES, 6 * WXD_POS, WXD_POS);
    sb(b, "            uint32_t am = 0;\n");
    for (int i = 0; i < 32; i++) {
        sb(b, "            const float f%d = %d < lim ? nwc_mx_ftz(nwc_dec_e4m3(rc[%d]) * nwc_mx_scale(rs[%d])) : 0.0f;\n", i, i, 32 * i, i);
        sb(b, "            { const uint32_t a = nwc_bits(f%d) & 0x7fffffffu; am = a > am ? a : am; }\n", i);
    }
    sb(b, "            const int qe = nwc_mx_e(am, 0);\n            const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n");
    sb(b, "            uint8_t *const o = wsm + ((r + 4) & 3) * %d + (pl * 3 + kv) * %d;\n", XROW, BLK);
    sb(b, "            uint32_t *const ow = (uint32_t *)o + (q >> 1) * 128 + (lane & 7) * 16 + 2 * (q & 1);\n");
    for (int w = 0; w < 8; w++)
        sb(b, "            ow[%d] = dc_e4m3x2(f%d * qm, f%d * qm) | dc_e4m3x2(f%d * qm, f%d * qm) << 16;\n", 4 * (w & 3) + (w >> 2), 4 * w, 4 * w + 1, 4 * w + 2, 4 * w + 3);
    sb(b, "            o[1024 + (lane & 7) * 4 + q] = (uint8_t)(qe + 127);\n        }\n");
}
static void emit_wgq_mm(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int f4 = c->mx == 2, SB = wq_sb(c), BLK = wq_blk(c), XROW = 18 * BLK, GROW = 4 * BLK;
    const long long CO = c->Cop, CI = c->Cip, CR = c->Ci, H = c->O[1], NP = c->NP, KU = wq_ku(c);   /* (CO, CI: 32-padded; CR the real Ci) */
    header(b, p, ki, 576, 1);
    sb(b, "    extern __shared__ __align__(16) uint8_t wsm[];\n");
    sb(b, "    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n");
    sb(b, "    const int w9 = warp %% 9, nh = warp / 9, dz = w9 / 3 - 1, dy = w9 %% 3 - 1, cbi = blockIdx.y, cbo = blockIdx.z;\n");
    sb(b, "    const uint8_t *const gq = (const uint8_t *)b%d, *const xq = gq + %lldll;\n", k->aux, (long long)wgq_xoff(c));
    sb(b, "    const uint8_t *const gd = gq + cbo * 1024, *const gsc = gq + %lldll + cbo * %d;\n", KU * CO * 32, 32 * SB);
    if (k->wxd) sb(b, "    uint32_t xsa = 0;\n");
    else sb(b, "    const uint8_t *const xd = xq + cbi * 1024, *const xsc = xq + %lldll + cbi * %d;\n", KU * CI * 32, 32 * SB);
    sb(b, "    const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(wsm);\n");
    for (int x = 0; x < 3; x++)
        for (int m = 0; m < 2; m++)
            for (int j = 0; j < 2; j++) sb(b, "    float d%d_%d_%d_0 = 0.f, d%d_%d_%d_1 = 0.f, d%d_%d_%d_2 = 0.f, d%d_%d_%d_3 = 0.f;\n", x, m, j, x, m, j, x, m, j, x, m, j);
    sb(b, "    for (int u = blockIdx.x; u < %lld; u += %lld) {\n", (long long)c->nu, (long long)c->chunks);
    if (clift) {
        sb(b, "        const int p = (int)%s, ysg = (int)%s, zsg = (int)%s;\n", cq("(unsigned)u", NP, 1), cq(cq("(unsigned)u", NP, 0), c->nys, 1),
           cq(cq("(unsigned)u", NP * c->nys, 0), c->nzs, 1));
        sb(b, "        const int64_t n = %s;\n", cq("(unsigned)u", NP * c->nys * c->nzs, 0));
    } else {
        sb(b, "        const int p = u %% %lld, ysg = u / %lld %% %lld, zsg = u / %lld %% %lld;\n", NP, NP, (long long)c->nys, NP * c->nys, (long long)c->nzs);
        sb(b, "        const int64_t n = u / %lld;\n", NP * c->nys * c->nzs);
    }
    sb(b, "        const int z0 = %lld + zsg * 4, y0 = ysg * %lld, y1 = y0 + %lld < %lld ? y0 + %lld : %lld;\n", (long long)c->za, (long long)c->ys, (long long)c->ys, H, (long long)c->ys, H);
    if (k->wxd) {   /* (x's rows rounded here: wgq_xraw, wgq_xq; two barriers a row) */
        sb(b, "        __syncthreads();\n");
        wgq_xraw(b, p, k, c, "y0 - 1");
        wgq_xsst(b, c, "y0 - 1", "xsa");
        wgq_xraw(b, p, k, c, "y0");
        wgq_xsst(b, c, "y0", "xsa");
        sb(b, "        asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n        __syncthreads();\n");
        wgq_xq(b, c, "y0 - 1");
        wgq_xq(b, c, "y0");
        sb(b, "        __syncthreads();\n");
        wgq_xraw(b, p, k, c, "y0 + 1");
        sb(b, "        for (int yy = y0; yy < y1; yy++) {\n");
        sb(b, "            asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n");
        wgq_xsst(b, c, "yy + 1", "xsa");
        sb(b, "            __syncthreads();\n");
        wgq_xq(b, c, "yy + 1");
        wgq_xraw(b, p, k, c, "yy + 2");
        sb(b, "            __syncthreads();\n");
    } else {
        sb(b, "        __syncthreads();\n        for (int r0 = y0 - 1; r0 <= y0 + 1; r0++)\n");
        wgq_load(b, c, "r0");
        sb(b, "        for (int yy = y0; yy < y1; yy++) {\n");
        sb(b, "            asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n            __syncthreads();\n");
        wgq_load(b, c, "yy + 2");
    }
    sb(b, "            const uint8_t *const xr = wsm + ((yy + dy + 4) & 3) * %d + lane * 16, *const gr = wsm + %d + (yy & 1) * %d + lane * 16;\n", XROW, 4 * XROW, GROW);
    for (int i = 0; i < 4; i++) {
        sb(b, "            {\n                const uint8_t *const ap = gr + %d;\n", i * BLK);
        sb(b, "                const uint4 a0 = *(const uint4 *)ap, a1 = *(const uint4 *)(ap + 512);\n");
        if (f4) {
            sb(b, "                const uint32_t S0 = *(const uint32_t *)(ap - lane * 16 + 1024 + g * 4), S1 = *(const uint32_t *)(ap - lane * 16 + 1056 + g * 4);\n");
            sb(b, "                const uint32_t sa0 = __byte_perm(S0, S1, (t & 1) | ((t & 1) + 4) << 4), sa1 = __byte_perm(S0, S1, (2 + (t & 1)) | (6 + (t & 1)) << 4);\n");
        } else {
            sb(b, "                const uint32_t S0 = *(const uint32_t *)(ap - lane * 16 + 1024 + g * 4);\n");
            sb(b, "                const uint32_t sa0 = __byte_perm(S0, 0u, (t & 1) | 0x4440), sa1 = __byte_perm(S0, 0u, (2 + (t & 1)) | 0x4440);\n");
        }
        sb(b, "                const uint8_t *const bp = xr + (%d + dz) * %d;\n", i + 1, 3 * BLK);
        for (int x = 0; x < 3; x++) {
            sb(b, "                {\n                    const uint4 B = *(const uint4 *)(bp + %d + nh * 512);\n", x * BLK);
            if (f4)
                sb(b, "                    const uint32_t T0 = *(const uint32_t *)(bp - lane * 16 + %d + g * 4), T1 = *(const uint32_t *)(bp - lane * 16 + %d + g * 4);\n",
                   x * BLK + 1024, x * BLK + 1056);
            else sb(b, "                    const uint32_t T0 = *(const uint32_t *)(bp - lane * 16 + %d + g * 4);\n", x * BLK + 1024);
            for (int j = 0; j < 2; j++) {
                if (f4) sb(b, "                    { const int nt = 2 * nh + %d; const uint32_t sbv = __byte_perm(T0, T1, nt | (nt + 4) << 4);\n", j);
                else sb(b, "                    { const uint32_t sbv = __byte_perm(T0, 0u, (2 * nh + %d) | 0x4440);\n", j);
                for (int m = 0; m < 2; m++)
                    sb(b, "                      DC_MX%sMMA(d%d_%d_%d, a%d, B.%c, B.%c, sa%d, sbv);\n", f4 ? "4" : "", x, m, j, m, j ? 'z' : 'x', j ? 'w' : 'y', m);
                sb(b, "                    }\n");
            }
            sb(b, "                }\n");
        }
        sb(b, "            }\n");
    }
    sb(b, "        }\n        asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n    }\n");
    for (int x = 0; x < 3; x++)
        for (int m = 0; m < 2; m++)
            for (int j = 0; j < 2; j++)
                for (int q = 0; q < 4; q++) {
                    if (c->Co % 32 || c->Ci % 32)   /* (a padded channel's sum: not stored) */
                        sb(b, "    if (cbo * 32 + %d + g < %lld && cbi * 32 + (2 * nh + %d) * 8 + 2 * t + %d < %lld)", m * 16 + 8 * (q >> 1), (long long)c->Co, j, q & 1, CR);
                    if (k->wpart) sb(b, "    { float *const o = b%d + (int64_t)blockIdx.x * %lldll + ((int64_t)(cbo * 32 + %d + g) * %lld + cbi * 32 + (2 * nh + %d) * 8 + 2 * t + %d) * 27 + w9 * 3 + %d;",
                                    k->wpart - 1, (long long)(c->Co * CR * 27), m * 16 + 8 * (q >> 1), CR, j, q & 1, x);
                    else sb(b, "    { float *const o = b%d + ((int64_t)(cbo * 32 + %d + g) * %lld + cbi * 32 + (2 * nh + %d) * 8 + 2 * t + %d) * 27 + w9 * 3 + %d;", k->out,
                       m * 16 + 8 * (q >> 1), CR, j, q & 1, x);
                    if (k->wpart || c->chunks == 1) sb(b, " *o %s= d%d_%d_%d_%d; }\n", c->za ? "+" : "", x, m, j, q);   /* (a later z-chunk adds) */
                    else sb(b, " atomicAdd(o, d%d_%d_%d_%d); }\n", x, m, j, q);
                }
    sb(b, "}\n");
}

/* ---- tcgen05 (sm_100a / sm_103a; plan t5): the forward conv as an implicit GEMM, M the 128 output channels of a block, N its
   TZ x 8 x 8 voxels, K a (64-channel chunk, tap) pair at a time, the sums in tensor memory ---- */

/* the weights for it: a (128-row block, tap, 64-channel chunk) tile of 16 KB, in the K-major layout with the 128-byte swizzle
   (row r at r 128 bytes, its 16-byte chunk q at (q ^ r % 8) 16), the tiles (row block, tap, chunk) row-major: a 32-bit word
   (two channels) a thread */
static void emit_pack_t5mx(sbuf *b, const jprog *p, int ki, const dplan *c);
static void emit_pack_t5(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    if (c->mx) {
        emit_pack_t5mx(b, p, ki, c);
        return;
    }
    const kern *k = &p->k[ki];
    const int64_t total = pack_elems(c), KC = c->Cip / 64;
    const int KH = (int)c->K[1], KW = (int)c->K[2];
    header(b, p, ki, 256, 1);
    sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) {\n", (long long)total);
    sb(b, "        const int w = (int)(e & 4095), r = w >> 5, kk = (((w >> 2) & 7) ^ (r & 7)) * 8 + (w & 3) * 2;\n");
    sb(b, "        const int64_t f = e >> 12, kc = f %% %lld, tap = f / %lld %% %d, cb = f / %lld;\n", (long long)KC, (long long)KC, c->T, (long long)(KC * c->T));
    sb(b, "        const int64_t co = cb * 128 + r, ci = kc * 64 + kk;\n");
    sb(b, "        float lo = 0.0f, hi = 0.0f;\n");
    sb(b, "        if (co < %lld) {\n", (long long)c->Co);
    sb(b, "            const int64_t v0 = co, v2 = tap / %d, v3 = tap / %d %% %d, v4 = tap %% %d;\n", KH * KW, KW, KH, KW);
    sb(b, "            if (ci < %lld) {\n                const int64_t v1 = ci;\n", (long long)c->Ci);
    value(b, k, k->root, "lo", 16);
    sb(b, "            }\n");
    sb(b, "            if (ci + 1 < %lld) {\n                const int64_t v1 = ci + 1;\n", (long long)c->Ci);
    value(b, k, k->root, "hi", 16);
    sb(b, "            }\n        }\n");
    sb(b, "        b%d[e] = (int32_t)dc_pk(lo, hi);\n    }\n", k->out);
    for (int i = 0; i < k->nst; i++)
        sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
           (long long)p->slot[k->sts[i]].numel, k->sts[i]);
    sb(b, "}\n");
}

/* mx (e4m3 on kind::mxf8f6f4, mx 2 e2m1 on kind::mxf4: 128 bytes of a row a step, 128 / 256 channels): a (128-row block, tap,
   chunk) tile of 16 KB of codes in the same layout (e2m1: the even channel in the low nibble), then 512 bytes of scales a 4 blocks
   (ue8m0, a row and 32 channels: block j at chunk j / 4, byte (r % 32) 16 + (r / 32) 4 + j % 4, tcgen05.cp 32x128b.warpx4's); a
   thread a row and 32-channel block, rounded as emit_pack_mx */
static void emit_pack_t5mx(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KH = (int)c->K[1], KW = (int)c->K[2];
    const int f4 = c->mx == 2, NBK = c->CK / 32;
    const int64_t KC = c->Cip / c->CK, rows = c->Cop * c->T * KC * NBK;
    header(b, p, ki, 256, 1);
    sb(b, "    uint8_t *const wb = (uint8_t *)b%d;\n", k->out);
    sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) {\n", (long long)rows);
    sb(b, "        const int j = (int)(e %% %d), r = (int)(e / %d %% 128);\n", NBK, NBK);
    sb(b, "        const int64_t fq = e / %d;\n", NBK * 128);
    sb(b, "        const int64_t f = fq, kc = f %% %lld, tap = f / %lld %% %d, cb = f / %lld, co = cb * 128 + r;\n", (long long)KC, (long long)KC, c->T,
       (long long)(KC * c->T));
    sb(b, "        uint8_t *const tb = wb + f * %d;\n        float w[32];\n        uint32_t am = 0;\n", 16384 + 512 * c->mx);
    sb(b, "        for (int i = 0; i < 32; i++) {\n            float x = 0.0f;\n            const int64_t ci = kc * %d + j * 32 + i;\n", c->CK);
    sb(b, "            if (co < %lld && ci < %lld) {\n", (long long)c->Co, (long long)c->Ci);
    sb(b, "                const int64_t v0 = co, v1 = ci, v2 = tap / %d, v3 = tap / %d %% %d, v4 = tap %% %d;\n", KH * KW, KW, KH, KW);
    value(b, k, k->root, "x", 16);
    sb(b, "            }\n            w[i] = nwc_mx_ftz(x);\n            am = (nwc_bits(w[i]) & 0x7fffffffu) > am ? nwc_bits(w[i]) & 0x7fffffffu : am;\n        }\n");
    sb(b, "        const int qe = nwc_mx_e(am, %d);\n        const float m = nwc_float((uint32_t)(127 - qe) << 23);\n", f4);
    if (f4) {
        sb(b, "        for (int i = 0; i < 32; i += 2) {\n            const int kb = (j * 32 + i) >> 1;\n");
        sb(b, "            tb[r * 128 + (((kb >> 4) ^ (r & 7)) << 4) + (kb & 15)] = (uint8_t)(nwc_e2m1(w[i] * m) | nwc_e2m1(w[i + 1] * m) << 4);\n        }\n");
    } else {
        sb(b, "        for (int i = 0; i < 32; i++) {\n            const int kk = j * 32 + i;\n");
        sb(b, "            tb[r * 128 + (((kk >> 4) ^ (r & 7)) << 4) + (kk & 15)] = (uint8_t)nwc_enc_e4m3(%sw[i] * m%s);\n        }\n", Q8A, Q8B);
    }
    sb(b, "        tb[16384 + (j >> 2) * 512 + (r & 31) * 16 + (r >> 5) * 4 + (j & 3)] = (uint8_t)(qe + 127);\n    }\n");
    for (int i = 0; i < k->nst; i++)
        sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
           (long long)p->slot[k->sts[i]].numel, k->sts[i]);
    sb(b, "}\n");
}

/* the input as the tcgen05 conv stages it: a channels-last bf16 slot read whole moves in 16-byte cp.async copies (zero outside),
   its slot; -1 any other (its expression, element by element) */
static int t5_src(const jprog *p, const kern *k, const dplan *c)
{
    const xn *x = &k->p.x[k->ga];
    if (x->k != X_LOAD || k->s2d || c->Ci % 8) return -1;
    const jslot *s = &p->slot[x->a];
    return s->cl && (int)s->dt == ST_BF16 && s->cl % 8 == 0 && s->cl >= c->Ci ? x->a : -1;
}

/* the forward conv on tcgen05. 8 warps stage a ring of ST stages, each a (chunk, tap) step: the weights' packed tile (cp.async,
   16 KB) and the voxels' (N rows of 64 channels: (z, y, x) shifted by the tap, zero outside, in the same swizzled layout); a
   stage arrives on its `full` mbarrier one step later (its copies done), thread 0 then issues its 4 mma (K 16) and commits them
   to its `empty` one, which the stagers wait for before they write it again. The sums: from tensor memory (32x32b: warp w lanes
   32 (w % 4) .., half the columns) through shared memory into the bf16 form's m16n8 accumulators (warps 2 x 4), whose
   epilogue (fwd_epilogue: the output, a stored format, the group statistics) follows */
static void emit_fwd_t5(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KH = (int)c->K[1], KW = (int)c->K[2], N = c->R * c->TX, ST = c->ST, TB = (int)c->sbuf, NB = N * 8 / 256, FS = N + 1, mx = c->mx;
    const int64_t KC = c->Cip / c->CK, NK = KC * c->T;
    /* mx: e4m3 (format 0) A and B, mx 2 e2m1 (1 at bits 7, 10); ue8m0 scales (bit 23), the scale ids (A 29, B 4): the mma's first
       32-channel block in its 4-byte word */
    const uint32_t idesc = mx ? 1u << 23 | (mx == 2 ? 1u << 7 | 1u << 10 : 0u) | (uint32_t)(N >> 3) << 17 | (uint32_t)(128 >> 4) << 24
                              : 1u << 4 | 1u << 7 | 1u << 10 | (uint32_t)(N >> 3) << 17 | (uint32_t)(128 >> 4) << 24;
    /* tensor memory: the sums (N columns), mx the scales after them (two sets: A's 4 columns, B's 4 a 128 rows) */
    const int NCH = mx, NSC = 4 * NCH * (1 + N / 128), NCOL = mx ? (N + 2 * NSC <= 256 ? 256 : 512) : N;
    const int src = mx ? k->p.x[k->ga].a : t5_src(p, k, c);
    header(b, p, ki, 256, 1);
    sb(b, "    extern __shared__ __align__(1024) uint32_t xs[];\n    __shared__ __align__(8) uint64_t t5full[%d], t5empty[%d], t5done;\n    __shared__ uint32_t t5tmem;\n", ST, ST);
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3, wm = w %% 2, wn = w / 2;\n");
    tile_of(b, c, "blockIdx.x");
    mask_act(b, k, c);
    sb(b, "    const int cb = blockIdx.y, r0 = wn * %d, rz = r0 / %d, ry = r0 %% %d;\n", c->NT, c->TY, c->TY);
    sb(b, "    uint8_t *const t5s = (uint8_t *)(((uintptr_t)xs + 1023) & ~(uintptr_t)1023);\n");
    sb(b, "    const uint32_t t5s0 = (uint32_t)__cvta_generic_to_shared(t5s), t5f0 = (uint32_t)__cvta_generic_to_shared(t5full), "
          "t5e0 = (uint32_t)__cvta_generic_to_shared(t5empty), t5d = (uint32_t)__cvta_generic_to_shared(&t5done);\n");
    sb(b, "    if (w == 0) {\n        asm volatile(\"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%%0], %d;\" :: \"r\"((uint32_t)__cvta_generic_to_shared(&t5tmem)));\n"
          "        asm volatile(\"tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\");\n    }\n", NCOL);
    sb(b, "    if (threadIdx.x == 0) {\n        for (int i = 0; i < %d; i++) {\n", ST);
    sb(b, "            asm volatile(\"mbarrier.init.shared::cta.b64 [%%0], 256;\" :: \"r\"(t5f0 + 8u * i));\n");
    sb(b, "            asm volatile(\"mbarrier.init.shared::cta.b64 [%%0], 1;\" :: \"r\"(t5e0 + 8u * i));\n        }\n");
    sb(b, "        asm volatile(\"mbarrier.init.shared::cta.b64 [%%0], 1;\" :: \"r\"(t5d));\n        asm volatile(\"fence.mbarrier_init.release.cluster;\");\n    }\n");
    sb(b, "    asm volatile(\"tcgen05.fence::before_thread_sync;\");\n    __syncthreads();\n    asm volatile(\"tcgen05.fence::after_thread_sync;\");\n");
    sb(b, "    const uint32_t t5tm = t5tmem;\n");
    sb(b, "#define T5WAIT(A5_, P5_) do { uint32_t ok_; do asm volatile(\"{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%%1], %%2;\\n selp.u32 %%0, 1, 0, p;\\n}\" : \"=r\"(ok_) : \"r\"(A5_), \"r\"((uint32_t)(P5_)) : \"memory\"); while (!ok_); } while (0)\n");
    const int WC = 1024 + 32 * mx;   /* a weight tile's 16-byte chunks */
    sb(b, "    const uint4 *const t5w = (const uint4 *)b%d + (int64_t)cb * %lld;\n", k->aux, (long long)(c->T * KC * WC));
    sb(b, "    for (int it = 0; it <= %lld; it++) {\n", (long long)NK);
    sb(b, "        if (it < %lld) {\n", (long long)NK);
    sb(b, "            const int s_ = it %% %d;\n            if (it >= %d) T5WAIT(t5e0 + 8u * s_, ((it / %d) - 1) & 1);\n", ST, ST, ST);
    sb(b, "            const int kc = it / %d, tap = it %% %d, tz = tap / %d, ty = tap / %d %% %d, tx = tap %% %d;\n", c->T, c->T, KH * KW, KW, KH, KW);
    sb(b, "            const uint32_t sa_ = t5s0 + (uint32_t)s_ * %du, sb_ = sa_ + 16384u;\n", TB);
    /* the weights: 1024 16-byte chunks of tile (cb, tap, kc) */
    sb(b, "            const uint4 *const wt = t5w + ((int64_t)tap * %lld + kc) * %d;\n", (long long)KC, WC);
    if (mx) sb(b, "            const uint32_t sc_ = sb_ + %du;\n", N * 128);
    sb(b, "            for (int i = threadIdx.x; i < %d; i += 256)\n", WC);
    sb(b, "                asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16;\" :: \"r\"(%s), \"l\"(wt + i) : \"memory\");\n",
       mx ? "i < 1024 ? sa_ + 16u * i : sc_ + 16u * (i - 1024)" : "sa_ + 16u * i");
    /* the voxels: N rows x 8 chunks, 8 threads a row (128 bytes together) */
    sb(b, "            for (int i = 0; i < %d; i++) {\n", NB);
    sb(b, "                const int e = threadIdx.x + i * 256, nn = e >> 3, q = e & 7;\n");
    sb(b, "                const int iz = z0 + nn / 64 + tz - %d, iy = y0 + (nn >> 3 & 7) + ty - %d, ix = x0 + (nn & 7) + tx - %d, ch = kc * %d + q * %d;\n",
       (int)c->P[0], (int)c->P[1], (int)c->P[2], c->CK, mx == 2 ? 32 : mx ? 16 : 8);
    sb(b, "                const int ok = iz >= 0 && iz < %lld && iy >= 0 && iy < %lld && ix >= 0 && ix < %lld && ch < %lld;\n", (long long)c->X[0],
       (long long)c->X[1], (long long)c->X[2], (long long)c->Ci);
    sb(b, "                const uint32_t d_ = sb_ + (uint32_t)nn * 128u + (uint32_t)((q ^ (nn & 7)) << 4);\n");
    if (mx) {   /* 16 / 32 codes a copy */
        sb(b, "                const uint8_t *const s5 = ok ? b%d + ((((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + ch)%s : b%d;\n", src, (long long)c->X[0],
           (long long)c->X[1], (long long)c->X[2], (long long)p->slot[src].cl, mx == 2 ? " / 2" : "", src);
        sb(b, "                asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(d_), \"l\"(s5), \"r\"(ok ? 16 : 0) : \"memory\");\n");
    } else if (src >= 0) {
        sb(b, "                const uint16_t *const s5 = ok ? b%d + (((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + ch : b%d;\n", src, (long long)c->X[0],
           (long long)c->X[1], (long long)c->X[2], (long long)p->slot[src].cl, src);
        sb(b, "                asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(d_), \"l\"(s5), \"r\"(ok ? 16 : 0) : \"memory\");\n");
    } else {   /* (as fst_el: evaluated at the clamped coordinates, selected after) */
        sb(b, "                const int64_t v0 = n, v2 = iz < 0 ? 0 : iz < %lld ? iz : %lld, v3 = iy < 0 ? 0 : iy < %lld ? iy : %lld, v4 = ix < 0 ? 0 : ix < %lld ? ix : %lld;\n",
           (long long)c->X[0], (long long)c->X[0] - 1, (long long)c->X[1], (long long)c->X[1] - 1, (long long)c->X[2], (long long)c->X[2] - 1);
        sb(b, "                float f_[8];\n");
        for (int h = 0; h < 8; h++) {
            char dst[16];
            snprintf(dst, sizeof dst, "f_[%d]", h);
            sb(b, "                {\n                    const int64_t v1 = ch + %d < %lld ? ch + %d : %lld;\n", h, (long long)c->Ci, h, (long long)c->Ci - 1);
            value(b, k, k->ga, dst, 20);
            sb(b, "                    f_[%d] = ok && ch + %d < %lld ? f_[%d] : 0.0f;\n                }\n", h, h, (long long)c->Ci, h);
        }
        sb(b, "                asm volatile(\"st.shared.v4.b32 [%%0], {%%1, %%2, %%3, %%4};\" :: \"r\"(d_), \"r\"(dc_pk(f_[0], f_[1])), \"r\"(dc_pk(f_[2], f_[3])), "
              "\"r\"(dc_pk(f_[4], f_[5])), \"r\"(dc_pk(f_[6], f_[7])) : \"memory\");\n");
    }
    sb(b, "            }\n");
    if (mx) {   /* the voxels' scales: a row's 4 bytes (1.0 outside: its codes are zero) */
        sb(b, "            for (int nn = threadIdx.x; nn < %d; nn += 256) {\n", N);
        sb(b, "                const int iz = z0 + nn / 64 + tz - %d, iy = y0 + (nn >> 3 & 7) + ty - %d, ix = x0 + (nn & 7) + tx - %d;\n", (int)c->P[0], (int)c->P[1], (int)c->P[2]);
        sb(b, "                const int inb = iz >= 0 && iz < %lld && iy >= 0 && iy < %lld && ix >= 0 && ix < %lld;\n", (long long)c->X[0], (long long)c->X[1], (long long)c->X[2]);
        sb(b, "                const int64_t sp_ = %lldll + (((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + kc * %d;\n", (long long)nwc_slot_so(&p->slot[src]),
           (long long)c->X[0], (long long)c->X[1], (long long)c->X[2], (long long)(c->Ci / 32), 4 * NCH);
        sb(b, "                for (int h = 0; h < %d; h++) {\n                    uint32_t u_ = 0;\n", NCH);
        sb(b, "                    for (int j = 0; j < 4; j++) u_ |= (uint32_t)(inb && kc * %d + (h * 4 + j) * 32 < %lld ? b%d[sp_ + h * 4 + j] : 127) << 8 * j;\n",
           c->CK, (long long)c->Ci, src);
        sb(b, "                    asm volatile(\"st.shared.b32 [%%0], %%1;\" :: \"r\"(sc_ + (uint32_t)(%d + h * %d + (nn >> 7)) * 512u + (uint32_t)(nn & 31) * 16u + (uint32_t)(nn >> 5 & 3) * 4u), \"r\"(u_) : \"memory\");\n                }\n",
           NCH, N / 128);
        sb(b, "            }\n");
    }
    sb(b, "        }\n");
    sb(b, "        asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n");
    /* the step before: its copies done */
    sb(b, "        if (it) {\n            const int s1 = (it - 1) %% %d;\n", ST);
    sb(b, "            if (it < %lld) asm volatile(\"cp.async.wait_group 1;\" ::: \"memory\");\n            else asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n", (long long)NK);
    sb(b, "            asm volatile(\"fence.proxy.async.shared::cta;\" ::: \"memory\");\n");
    sb(b, "            asm volatile(\"mbarrier.arrive.shared::cta.b64 _, [%%0];\" :: \"r\"(t5f0 + 8u * s1) : \"memory\");\n");
    sb(b, "            if (threadIdx.x == 0) {\n                T5WAIT(t5f0 + 8u * s1, ((it - 1) / %d) & 1);\n", ST);
    sb(b, "                asm volatile(\"tcgen05.fence::after_thread_sync;\");\n");
    sb(b, "                const uint32_t sa_ = t5s0 + (uint32_t)s1 * %du, sb_ = sa_ + 16384u;\n", TB);
    if (mx) {   /* the scales into tensor memory first (set (it - 1) & 1: the mma before may still read the other) */
        sb(b, "                const uint32_t sf_ = t5tm + %du + (uint32_t)(((it - 1) & 1) * %d), sc_ = sb_ + %du;\n", N, NSC, N * 128);
        sb(b, "                for (int h = 0; h < %d; h++)\n", NCH * (1 + N / 128));
        sb(b, "                    asm volatile(\"tcgen05.cp.cta_group::1.32x128b.warpx4 [%%0], %%1;\" :: \"r\"(sf_ + 4u * h), \"l\"((uint64_t)(((sc_ + 512u * h) >> 4) & 0x3fffu) | 8ull << 16 | 8ull << 32 | 1ull << 46));\n");
    }
    sb(b, "                for (int j_ = 0; j_ < 4; j_++) {\n");
    sb(b, "                    const uint64_t da_ = (uint64_t)(((sa_ + j_ * 32u) >> 4) & 0x3fffu) | 1ull << 16 | 64ull << 32 | 1ull << 46 | 2ull << 61;\n");
    sb(b, "                    const uint64_t db_ = (uint64_t)(((sb_ + j_ * 32u) >> 4) & 0x3fffu) | 1ull << 16 | 64ull << 32 | 1ull << 46 | 2ull << 61;\n");
    if (mx == 2)   /* (K 64: blocks 2 j, 2 j + 1, of word j / 2) */
        sb(b, "                    asm volatile(\"{\\n .reg .pred p;\\n setp.ne.b32 p, %%4, 0;\\n tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X [%%0], %%1, %%2, %%3, [%%5], [%%6], p;\\n}\" :: \"r\"(t5tm), \"l\"(da_), \"l\"(db_), \"r\"(%uu | (uint32_t)(j_ & 1) << 5 | (uint32_t)(j_ & 1) << 30), \"r\"((int)(it > 1 || j_)), \"r\"(sf_ + 4u * (j_ >> 1)), \"r\"(sf_ + %du + %du * (j_ >> 1)));\n",
           idesc, 4 * NCH, 4 * (N / 128));
    else if (mx)
        sb(b, "                    asm volatile(\"{\\n .reg .pred p;\\n setp.ne.b32 p, %%4, 0;\\n tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%%0], %%1, %%2, %%3, [%%5], [%%6], p;\\n}\" :: \"r\"(t5tm), \"l\"(da_), \"l\"(db_), \"r\"(%uu | (uint32_t)j_ << 4 | (uint32_t)j_ << 29), \"r\"((int)(it > 1 || j_)), \"r\"(sf_), \"r\"(sf_ + 4u));\n", idesc);
    else
        sb(b, "                    asm volatile(\"{\\n .reg .pred p;\\n setp.ne.b32 p, %%4, 0;\\n tcgen05.mma.cta_group::1.kind::f16 [%%0], %%1, %%2, %%3, p;\\n}\" :: \"r\"(t5tm), \"l\"(da_), \"l\"(db_), \"r\"(%uu), \"r\"((int)(it > 1 || j_)));\n", idesc);
    sb(b, "                }\n                asm volatile(\"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%%0];\" :: \"r\"(t5e0 + 8u * s1));\n");
    sb(b, "                if (it == %lld) asm volatile(\"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%%0];\" :: \"r\"(t5d));\n", (long long)NK);
    sb(b, "            }\n        }\n    }\n");
    /* the sums: tensor memory -> shared (row co, column the voxel; FS floats a row) -> the m16n8 accumulators */
    sb(b, "    T5WAIT(t5d, 0);\n    asm volatile(\"tcgen05.fence::after_thread_sync;\");\n");
    sb(b, "    float *const ft = (float *)t5s;\n    {\n        const int co = (w & 3) * 32 + l, h0 = (w >> 2) * %d;\n", N / 2);
    sb(b, "        for (int c0 = 0; c0 < %d; c0 += 32) {\n            uint32_t q[32];\n            asm volatile(\"tcgen05.ld.sync.aligned.32x32b.x32.b32 {", N / 2);
    for (int j = 0; j < 32; j++) sb(b, "%s%%%d", j ? "," : "", j);
    sb(b, "}, [%%32];\"\n                : ");
    for (int j = 0; j < 32; j++) sb(b, "%s\"=r\"(q[%d])", j ? ", " : "", j);
    sb(b, "\n                : \"r\"(t5tm + ((uint32_t)((w & 3) * 32) << 16) + (uint32_t)(h0 + c0)));\n");
    sb(b, "            asm volatile(\"tcgen05.wait::ld.sync.aligned;\" ::: \"memory\");\n");
    sb(b, "            for (int j = 0; j < 32; j++) ft[co * %d + h0 + c0 + j] = __uint_as_float(q[j]);\n        }\n    }\n", FS);
    sb(b, "    asm volatile(\"tcgen05.fence::before_thread_sync;\");\n    __syncthreads();\n");
    sb(b, "    if (w == 0) asm volatile(\"tcgen05.dealloc.cta_group::1.sync.aligned.b32 %%0, %d;\" :: \"r\"(t5tm));\n", NCOL);
    for (int i = 0; i < c->MT; i++)
        for (int j = 0; j < c->NT; j++)
            for (int h = 0; h < 2; h++)
                sb(b, "    float d%d_%d_%d = ft[((wm * %d + %d) * 16 + g + %d) * %d + (r0 + %d) * 8 + 2 * t], d%d_%d_%d = ft[((wm * %d + %d) * 16 + g + %d) * %d + (r0 + %d) * 8 + 2 * t + 1];\n",
                   i, j, 2 * h, c->MT, i, 8 * h, FS, j, i, j, 2 * h + 1, c->MT, i, 8 * h, FS, j);
    sb(b, "    __syncthreads();\n    (void)act;\n#undef T5WAIT\n");
    fwd_epilogue(b, p, k, c, 2, 0);
}

/* ---- sizes as arguments (as emit.c's maps: jit.c klift). A conv's text is emitted twice, for its kern and for a shadow of it
   whose batch and spatial extents differ (conv_shadow), and compared token by token: where the two have the same tokens but
   numbers, each number that differs is a size (an extent, a bound, a tile count, a stride or offset of them, a statistic's
   count) and becomes a marker of its literal's type (int, unsigned, long long, float). The kernel with its own values passed is
   then its literal text exactly, whatever generator wrote it; kernels that differ only in those numbers are one text, compiled
   once. Kept literal: divisors (the spatial ones are written as nwc_udiv's magic: tile_lift, cq), array extents, shared
   memory, launch bounds, preprocessor lines, case labels, an unrolled loop's header, doubles. Texts whose structure differs
   (a size that changes the plan) are tried with the batch kept, then keep their numbers. The operands' expressions are emitted
   with emit.c's lifting on (their strides and constants as markers). NWC_CONV_LIFT=0 (or NWC_NO_LIFT=1): literals as before;
   NWC_CONV_LIFT_V=1: the numbers kept and the texts whose structure differs, NWC_CONV_LIFT_CHECK=1: each lifted text checked
   against the one it was lifted from */
enum { CT_SP, CT_NUM, CT_MARK, CT_STR, CT_ID, CT_PUN };
static size_t ctok(const char *s, int *kind)
{
    const char *q = s;
    if (*q == '\001') {
        while (*q && *q != '\002') q++;
        return *kind = CT_MARK, (size_t)(q - s) + (*q ? 1 : 0);
    }
    if (*q == ' ' || *q == '\n' || *q == '\t') {
        while (*q == ' ' || *q == '\n' || *q == '\t') q++;
        return *kind = CT_SP, (size_t)(q - s);
    }
    if (*q == '"' || *q == '\'') {
        const char e = *q++;
        while (*q && *q != e) q += *q == '\\' && q[1] ? 2 : 1;
        return *kind = CT_STR, (size_t)(q - s) + (*q ? 1 : 0);
    }
    if ((*q >= '0' && *q <= '9') || (*q == '.' && q[1] >= '0' && q[1] <= '9')) {
        const int hex = q[0] == '0' && (q[1] | 32) == 'x';
        while (idch(*q) || *q == '.' || ((*q == '+' || *q == '-') && ((q[-1] | 32) == (hex ? 'p' : 'e')))) q++;
        return *kind = CT_NUM, (size_t)(q - s);
    }
    if (idch(*q)) {
        while (idch(*q)) q++;
        return *kind = CT_ID, (size_t)(q - s);
    }
    return *kind = CT_PUN, 1;
}
/* a number's marker (its type and value), 0 if it stays literal (a double, an octal) */
static int num_marker(const char *t, size_t n, char *m, size_t mn)
{
    char buf[64];
    if (n >= sizeof buf) return 0;
    memcpy(buf, t, n), buf[n] = 0;
    const int hex = n > 1 && buf[0] == '0' && (buf[1] | 32) == 'x';
    if (strchr(buf, '.') || (hex ? strpbrk(buf, "pP") != nullptr : strpbrk(buf, "eE") != nullptr)) {
        if ((buf[n - 1] | 32) != 'f') return 0;
        buf[n - 1] = 0;
        const float f = strtof(buf, nullptr);
        uint32_t u;
        memcpy(&u, &f, 4);
        return snprintf(m, mn, "\001f%x\002", u), 1;
    }
    if (buf[0] == '0' && n > 1 && !hex) return 0;
    char *e;
    const unsigned long long v = strtoull(buf, &e, 0);
    int nu = 0, nl = 0;
    for (; *e; e++) nu += (*e | 32) == 'u', nl += (*e | 32) == 'l';
    const char ty = nu && nl ? 'L' : nl ? 'l' : nu ? 'u' : v <= 0x7fffffffull ? 'i' : hex && v <= 0xffffffffull ? 'u' : 'l';
    return snprintf(m, mn, "\001%c%llx\002", ty, v), 1;
}
static _Thread_local int clift_refused;   /* (NWC_CONV_LIFT_V: the numbers that differ but stay literal) */
static char *clift_diff(const char *a, const char *b)
{
    sbuf o = {0};
    sb(&o, "%s", "");
    char p1 = 0, p2 = 0, pid[32] = "";   /* the last two punctuation marks, the last identifier (significant tokens) */
    int last = CT_SP, lb = 0, shared = 0, pre = 0, unroll = 0, fordepth = 0, bol = 1;
    const char *v = getenv("NWC_CONV_LIFT_V");
    while (*a || *b) {
        int ka, kb;
        const size_t la = ctok(a, &ka), lb2 = ctok(b, &kb);
        if (ka != kb || (ka != CT_NUM && ka != CT_MARK && (la != lb2 || memcmp(a, b, la)))) {
            if (v) fprintf(stderr, "conv lift: the texts part at\n  %.160s\n  %.160s\n", a, b);
            return free(o.s), nullptr;
        }
        if (bol && ka == CT_PUN && *a == '#') pre = 1;
        if (ka == CT_NUM && (la != lb2 || memcmp(a, b, la))) {
            const char *nx = a + la;
            while (*nx == ' ') nx++;
            const int keep = pre || lb || shared || (fordepth > 0) || (last == CT_PUN && (p1 == '/' || p1 == '%' || (p1 == '[' && *nx == ']') || (p1 == '=' && (p2 == '/' || p2 == '%')))) ||
                             (last == CT_ID && !strcmp(pid, "case"));
            char m[48];
            if (!keep && num_marker(a, la, m, sizeof m)) sb(&o, "%s", m);
            else {
                sb(&o, "%.*s", (int)la, a);
                clift_refused++;
                if (v) fprintf(stderr, "conv lift: kept %.*s (shadow %.*s): %.80s\n", (int)la, a, (int)lb2, b, a);
            }
        } else sb(&o, "%.*s", (int)la, a);
        /* the context */
        if (ka == CT_SP) {
            for (size_t i = 0; i < la; i++)
                if (a[i] == '\n') pre = 0, bol = 1;
        } else bol = 0;
        if (ka == CT_ID) {
            snprintf(pid, sizeof pid, "%.*s", (int)(la < 31 ? la : 31), a);
            if (!strcmp(pid, "__launch_bounds__")) lb = -1;
            if (!strcmp(pid, "__shared__")) shared = 1;
            if (pre && !strcmp(pid, "unroll")) unroll = 1;   /* (#pragma unroll: the next for's header) */
            if (!strcmp(pid, "for") && unroll == 1) unroll = 2;
        }
        if (ka == CT_PUN) {
            if (*a == '(' && lb) lb = lb < 0 ? 1 : lb + 1;
            else if (*a == ')' && lb > 0) lb--;
            if (*a == '(' && unroll == 2) fordepth = 1, unroll = 3;
            else if (*a == '(' && fordepth) fordepth++;
            else if (*a == ')' && fordepth && !--fordepth) unroll = 0;
            if (*a == ';' && !fordepth) shared = 0;
            p2 = last == CT_PUN ? p1 : 0, p1 = *a;
        }
        if (ka != CT_SP) last = ka;
        a += la, b += lb2;
    }
    return o.s;
}
/* the shadow: one more batch entry (nb), each spatial axis longer than one voxel 32 longer (a phase's full output 32 of its
   steps longer) */
static void conv_shadow(kern *t, int nb)
{
    int64_t *d = t->dc;
    if (nb) d[1]++;
    for (int i = 0; i < 3; i++)
        if (d[7 + i] > 1) {
            d[4 + i] += 32, d[7 + i] += 32;
            if (t->dph[0]) t->dph[6 + i] += 32 * t->dph[i];
        }
}
/* NWC_PERFLINT: the remarks on a built conv kernel (its plan as tuned) */
static int wg_mode(const jprog *p, const kern *k, const dplan *c, int x);
/* (a weight gradient's operand expression: its loads and float operations) */
static void wg_ops(const kern *k, int root, int *nl, int *no, int *ld1)
{
    *nl = *no = 0, *ld1 = -1;
    if (root < 0) return;
    char *u = calloc((size_t)root + 1, 1);
    u[root] = 1;
    for (int e = root; e >= 0; e--) {
        if (!u[e]) continue;
        const xn *x = &k->p.x[e];
        switch (x->k) {
        case X_LOAD: (*nl)++, *ld1 = x->a, u[x->b] = 1; break;
        case X_RAND: u[x->b] = 1; break;
        case X_UN: case X_CAST: case X_QUANT: *no += x->ty == TY_F, u[x->a] = 1; break;
        case X_BIN: *no += x->ty == TY_F, u[x->a] = u[x->b] = 1; break;
        case X_SEL: *no += x->ty == TY_F, u[x->a] = u[x->b] = u[x->c] = 1; break;
        default: break;
        }
    }
    free(u);
}
void nwc_conv_lint(const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
    dplan c;
    plan(k, &c);
    if (k->kind == K_CONV && c.wg) {   /* the weight gradient's path: its mma, how g and x are staged, g stored or recomputed */
        int gl, go, gs, xl, xo, xs;
        wg_ops(k, k->gbx, &gl, &go, &gs), wg_ops(k, k->ga, &xl, &xo, &xs);
        const int gst = gl == 1 && !go && gs >= 0 && (int)p->slot[gs].dt >= ST_BF16, gv = c.bf && wg_mode(p, k, &c, 0), xv = c.bf && wg_mode(p, k, &c, 1);
        char g[160], x[160];
        if (gst) snprintf(g, sizeof g, "g read from %s store%s", (int)p->slot[gs].dt == ST_BF16 ? "a bf16" : (int)p->slot[gs].dt == ST_MX8 ? "an e4m3" : "an e2m1",
                          (int)p->slot[gs].dt == ST_BF16 ? " (grad.c NWC_WG_GSTORE: its expression computed once)" : "");
        else snprintf(g, sizeof g, "g recomputed in staging (%d loads, %d float ops an element; no store: g a stored format's reader, 16 channels or fewer, or NWC_WG_GSTORE=0)", gl, go);
        snprintf(x, sizeof x, "x %d loads, %d float ops an element", xl, xo);
        const char *mma = c.mx ? (c.mx == 2 ? "block-scaled e2m1 mma (wgq)" : "block-scaled e4m3 mma (wgq)") : c.bf ? "bf16 mma, direct" : "f32 FMA";
        const int slow = !c.mx && (!gst || (c.bf && (!gv || !xv)));
        nwc_remark("conv", slow ? 1 : 3, p, ki, nullptr, "wgrad-path", slow ? -1 : 0,
                   slow ? "g stored once (bf16) and staged 8 channels a vector load (its one channels-last load at its own position: NWC_WG_VEC)" : nullptr,
                   "weight gradient %lld -> %lld: %s; %s, staged %s; %s, staged %s", (long long)c.Ci, (long long)c.Co, mma, g,
                   c.mx ? "block-scaled" : gv ? "8 channels a vector load" : "an element at a time", x, c.mx ? "block-scaled" : xv ? "8 channels a vector load" : "an element at a time");
    }
    if (k->kind == K_CONV && !c.wg) {
        const int64_t ci = c.wino ? c.Cipw : c.Cip, co = c.wino ? c.Copw : c.Cop;
        const double fr = ci > 0 && co > 0 ? 1 - (double)(c.Ci * c.Co) / (double)(ci * co) : 0;
        if (fr > 0.05)
            nwc_lint(p, ki, "conv-pad", fr, nullptr,
                     c.Ci % 32 ? "in channels a multiple of 32 in the net (the staging's channel chunk), e.g. a concat's extra channel folded into a bias or dropped"
                               : "out channels a multiple of the tile (16 / 32 / 64)",
                     "%lld -> %lld channels run as %lld -> %lld (zero channels: %.0f%% of the multiply-adds)", (long long)c.Ci, (long long)c.Co, (long long)ci,
                     (long long)co, 100 * fr);
        const char *gm = getenv("NWC_GEMM");
        if (!c.bf && !c.mx && !c.t5 && gm && !strcmp(gm, "bf16"))
            nwc_lint(p, ki, "conv-fma", -1, nullptr, k->dfma ? "more than 8 in and out channels, or the search's SC_FMA off; NWC_PREC: its weights' site not f32" : "",
                     "on f32 FMA, not the tensor cores (%s)", k->dfma ? "a tiny channel count under SC_FMA, or f32 weights (NWC_PREC)" : "f32");
    }
}
static char *emit_conv(const jprog *p, int ki, const char *name);
char *nwc_emit_cu_conv(const jprog *p, int ki, const char *name)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("NWC_CONV_LIFT"), *n = getenv("NWC_NO_LIFT");
        on = !(e && !strcmp(e, "0")) && !(n && strcmp(n, "0"));
    }
    /* (a weight gradient keeps its sizes: lifted, its tiles' loop ran 4-8 % slower on wind96, ufsm_tiny, papyrus and dino_train) */
    if (!on || (p->k[ki].kind == K_CONV && p->k[ki].dc[0])) return emit_conv(p, ki, name);
    const int l0 = nwc_emit_lift(1), c0 = clift;
    clift = 1;
    char *a = emit_conv(p, ki, name), *r = nullptr;
    kern *kk = malloc(sizeof *kk * (size_t)(ki + 1));   /* (only k[ki] read: the emitters see their own kernel) */
    jprog q = *p;
    q.k = kk;
    for (int nb = 1; nb >= 0 && !r; nb--) {
        kk[ki] = p->k[ki];
        conv_shadow(&kk[ki], nb);
        char *b = emit_conv(&q, ki, name);
        r = clift_diff(a, b);
        free(b);
    }
    free(kk);
    clift = c0, nwc_emit_lift(l0);
    if (!r) {
        if (getenv("NWC_CONV_LIFT_V")) fprintf(stderr, "conv lift: kernel %d kind %d: the shadow's structure differs\n", ki, p->k[ki].kind);
        return a;
    }
    if (getenv("NWC_CONV_LIFT_CHECK")) {   /* (the lifted text with its values is the text it was lifted from) */
        char *x = nwc_kc_lits(strdup(r)), *y = nwc_kc_lits(strdup(a));
        if (strcmp(x, y)) {
            size_t i = 0;
            while (x[i] == y[i]) i++;
            fprintf(stderr, "conv lift check: kernel %d differs at %zu:\n  %.120s\n  %.120s\n", ki, i, x + (i > 60 ? i - 60 : 0), y + (i > 60 ? i - 60 : 0));
        }
        free(x), free(y);
    }
    free(a);
    return r;
}
static char *emit_conv(const jprog *p, int ki, const char *name)
{
    const kern *k = &p->k[ki];
    dplan c;
    plan(k, &c);
    sbuf b = {0};
    sb(&b, "%s", "");
    kname = name;
    if (k->zs) {
        header(&b, p, ki, 256, 1);
        for (int i = -1; i < k->nst; i++) {
            const int s = i < 0 ? k->out : k->sts[i];
            sb(&b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n", (long long)p->slot[s].numel, s);
        }
        sb(&b, "}\n");
        return b.s;
    }
    if (c.wgq) (k->kind == K_CONVW ? emit_wgq_prep : emit_wgq_mm)(&b, p, ki, &c);
    else if (k->kind == K_CONVW) (c.t5 ? emit_pack_t5 : c.mx ? (c.sp ? emit_pack_mxsp : emit_pack_mx) : c.sp ? emit_pack_sp : c.wino ? emit_pack_wino : emit_pack)(&b, p, ki, &c);
    else if (c.wg) (c.bf ? emit_wg_bf16 : emit_wg_f32)(&b, p, ki, &c);
    else (c.t5 ? emit_fwd_t5 : c.mx ? emit_fwd_mx : c.wino ? emit_fwd_wino2 : c.bf ? emit_fwd_bf16 : emit_fwd_f32)(&b, p, ki, &c);
    if (nwc_conv_fin(k)) stats_fin(&b, p, ki, name);
    kname = nullptr;
    return b.s;
}

/* ---- the tuner's search space (jit.c tune_conv): the values each variant parameter may take (0 ends a list) ---- */
int nwc_conv_params(const kern *k, int vals[NWC_DV][8])
{
    dplan c;
    plan(k, &c);
    memset(vals, 0, sizeof(int[NWC_DV][8]));
    if (k->kind != K_CONV || c.wgq) return 0;
    /* forward bf16: the direct conv's values and Winograd's ([8] 1 direct, 2 Winograd; under Winograd [0] TZ 2 / 4, [2] CK
       16 / 32, [5] warps, [6] BM, [1] warps along m, [4] blocks an SM, [7] the staging batch; TZ 1: a strided conv's halo,
       which the tuner missed without it - megadv's 32 -> 64 at 192^3 n1 picked 4.09 ms where 1 plane is 3.15) */
    static const int fb[NWC_DV][8] = {{1, 2, 4, 8}, {1, 2, 4}, {16, 32, 64}, {1, 2}, {1, 2}, {4, 8}, {16, 32, 48, 64}, {2, 4, 8, 16}, {1, 2}};
    static const int ff[NWC_DV][8] = {{0}, {0}, {4, 8, 16}, {0}, {1, 2}};
    static const int wb[NWC_DV][8] = {{1, 2, 4, 8}, {1, 2, 4}, {1, 2, 4}, {1, 2}, {1, 2, 3}, {1, 2, 4, 8}, {1, 2, 4}, {1, 2, 4, 8}};
    static const int wf[NWC_DV][8] = {{1, 2, 4}, {16, 32}, {16, 32}, {1, 2}, {1, 2}, {1, 2, 4, 8}, {0}, {1, 2, 4, 8}};
    memcpy(vals, c.wg ? (c.bf ? wb : wf) : c.bf ? fb : ff, sizeof(int[NWC_DV][8]));
    kern t = *k;
    t.dv[8] = 2;
    dplan v;
    plan(&t, &v);
    const char *we = getenv("NWC_WINO");
    const int wok = v.wino && !(we && !strcmp(we, "0"));   /* Winograd eligible and not off (nor SC_DIRECT) */
    t.dv[8] = 3;
    plan(&t, &v);
    int nv = 0;   /* [8]: 1 direct, 2 Winograd, 3 tcgen05 (its [0] TZ 1 / 2 / 4, [3] stages); none where direct is all there is */
    memset(vals[8], 0, sizeof vals[8]);
    if (wok || v.t5) vals[8][nv++] = 1;
    if (wok) vals[8][nv++] = 2;
    if (v.t5) vals[8][nv++] = 3;
    const char *t5e = getenv("NWC_TC5");
    if (v.t5 && t5e && !strcmp(t5e, "1")) vals[8][0] = 3, vals[8][1] = vals[8][2] = 0;   /* (tcgen05 alone) */
    return 1;
}

/* the variant's plan: 0 when it does not fit, else 1 and its signature (the plan's knobs: equal for variants that emit the
   same kernel) */
int nwc_conv_variant(const kern *k, const int dv[NWC_DV], char *sig, size_t n)
{
    kern t = *k;
    memcpy(t.dv, dv, sizeof t.dv);
    dplan c;
    plan(&t, &c);
    if (!plan_ok(&c)) return 0;
    snprintf(sig, n, "%d %d %d %d %d %d %d %d %d %d %d %d %lld %d %d", c.wino + 4 * c.t5, c.TZ, c.BM, c.BN, c.CK, c.MT, c.NT, c.WM, c.nthr, c.ST, c.MB, c.U, (long long)c.tpc, c.WS, c.bal);
    return 1;
}

/* a conv's geometry, for the tuner's shipped picks (jit.c "shipped picks"): what its plans depend on - its kind and dimensions
   (dc), precisions, stored formats, sparsity, the weights' packing - and not its text, so a pick serves the conv in another
   net, with another epilogue or input expression, under another compiler or emitter */
uint64_t nwc_conv_geom(const kern *k, int sp)   /* sp 0: without its batch and spatial extents (but which axes are longer than one) */
{
    kern t = *k;
    memset(t.dv, 0, sizeof t.dv);
    dplan c;
    plan(&t, &c);
    const int64_t f[] = {k->kind, c.wg, c.bf, c.mx, c.sp, c.qo, c.msk, c.mblk, c.sq, c.w4, c.f8, k->dfma, k->wino, k->s2d, k->dsp, k->w8, k->dmx};
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < sizeof f / sizeof *f; i++) h = (h ^ (uint64_t)f[i]) * 1099511628211ull;
    for (int i = 0; i < 16; i++) h = (h ^ (uint64_t)(!sp && (i == 1 || (i >= 4 && i <= 9)) ? 0 : k->dc[i])) * 1099511628211ull;
    if (!sp) h = (h ^ (uint64_t)(0x100 | (k->dc[7] > 1) | (k->dc[8] > 1) << 1 | (k->dc[9] > 1) << 2)) * 1099511628211ull;
    return h;
}

/* ---- the tuner's cost model (jit.c tune_convs): a variant's estimated time relative to others of the same conv, from its
   launch alone (no compile): the waves its blocks make over the SMs (blocks an SM by threads, shared memory and its launch
   bounds), the warps an SM keeps (latency hiding), and the tile's padding of the channels and voxels. Lower is faster.
   fam / feat: its family (direction and precision) and shape (log channels in, out, voxels), for neighbours' picks ---- */
double nwc_conv_model(const kern *k, const int dv[NWC_DV], int sms, int thr_sm, size_t smem_sm, int *fam, double feat[3])
{
    kern t = *k;
    memcpy(t.dv, dv, sizeof t.dv);
    dplan c;
    plan(&t, &c);
    if (fam) *fam = c.wg | c.bf << 1 | (c.mx & 3) << 3 | c.sp << 5 | (k->kind == K_CONVW) << 6 | c.wgq << 7;
    if (feat) feat[0] = log2((double)c.Ci + 1), feat[1] = log2((double)c.Co + 1), feat[2] = log2((double)c.N * c.O[0] * c.O[1] * c.O[2] + 1);
    if (!plan_ok(&c)) return 1e30;
    unsigned g[3], b[3];
    size_t sm = 0;
    int zero = 0;
    nwc_conv_grid(&t, g, b, &sm, &zero);
    const double blocks = (double)g[0] * g[1] * g[2], thr = (double)b[0] * b[1] * b[2];
    if (blocks <= 0 || thr <= 0) return 1e30;
    double bps = floor(thr_sm / thr);
    if (sm > 0 && floor((double)smem_sm / (double)(sm + 1024)) < bps) bps = floor((double)smem_sm / (double)(sm + 1024));
    if (c.MB > 0 && c.MB < bps) bps = c.MB;
    if (bps > 32) bps = 32;
    if (bps < 1) return 1e30;
    const double slots = bps * sms, waves = ceil(blocks / slots), eff = blocks / (waves * slots);
    const double warps = bps * thr / 32, occ = warps >= 16 ? 1 : 0.4 + 0.6 * warps / 16;
    double pad = 1;
    if (c.BM > 0 && c.Co > 0) pad *= (double)cdiv(c.Co, c.BM) * c.BM / (double)c.Co;
    if (c.ntile > 0 && c.TZ > 0) {
        const double vox = (double)c.O[0] * c.O[1] * c.O[2], tv = (double)c.ntile * c.TZ * (c.TY > 0 ? c.TY : 1) * (c.TX > 0 ? c.TX : 1);
        if (vox > 0 && tv >= vox) pad *= tv / vox;
    }
    return pad / (eff * occ);
}
