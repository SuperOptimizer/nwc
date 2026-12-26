/* The GPU's flash attention on the tensor cores (lower.c attn_kernel; NWC_GEMM=bf16, head dims up to 128).
   Forward: a block of 4 warps owns 64 queries of one batch entry (a warp 16), their q in registers as bf16 mma fragments; per
   tile of 64 keys it stages k and v (their fused expressions evaluated on the way, rounded to bf16) into shared memory,
   S = q k^T by mma m16n8k16, scaled, masked (the mask's expression evaluated per score), softmaxed online in registers
   (base 2, the running max and sum per row), and P, rounded to bf16 straight from the accumulators, times v into the output
   accumulators. Out: o / l and the row's log-sum-exp. Nothing of S x S is stored.
   fp8 forward (kern dc[8]: NWC_ACT=fp8, 2 NWC_ATTN_FP8=1): q and k rounded to e4m3 with a ue8m0 scale per row and 32 head
   columns, v per column and 32 keys (MX blocks along the mma's K, so the blocks' scales are the block-scaled m16n8k32
   kind::mxf8f6f4 mma's own), straight from the operands' expressions into shared memory (a thread 8 values, the block's
   maximum by shuffles); v transposed (keys along a row, in the order the S accumulators give P's fragments in), P x 256 to
   e4m3. Every key a block's query tiles see is staged once and stays resident (keys 1 byte a value, so a few hundred fit),
   the block (up to 16 warps) walking several query tiles; longer key ranges a 64-key tile at a time (emit_fwd8).
   Backward (FA2, no atomics): blocks of two kinds in one launch. A key block (64 keys, a warp 16) keeps its k and v in
   registers and walks the query tiles: S^T = k q^T, P^T from the forward's log-sum-exp, dV += P^T dO, dP^T = v dO^T,
   dS^T = P^T (dP^T - rowsum(dO o)), dK += dS^T q. A query block walks the key tiles: S, P, dP = dO v^T, dS, dQ += dS k. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "jit.h"

typedef struct { char *s; size_t n, cap; } sbuf;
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
static int rup(int a, int m) { return (a + m - 1) / m * m; }

/* the tile geometry */
typedef struct {
    int bwd;
    int64_t B, Sq, Sk, D, Dv, causal, win;
    int Dp, Dvp, QS, KS, VS;   /* head dims padded to 16; shared row strides in bf16 elements */
    int64_t nqt, nkt;          /* query tiles, key tiles of 64 */
    size_t smem;
    /* fp8: the head dim in 32-column blocks (KC; half: the last one 16 columns), q / k rows KB bytes apart; KR keys staged
       (res: every key a block's query tiles see, staged once; else a 64-key tile at a time), v^T rows VB bytes apart; a block
       G query tiles of a batch entry (NG groups); the shared offsets */
    int f8, KC, half, KB, KR, VB, res, G, NG;
    int NW, QT;   /* warps a block, queries a tile (16 a warp) */
    int BK, DB;   /* emit_bwd3: keys a block (128, or 64 NWC_ATTN_BK: 8 or 4 warps), q and dO double-buffered (not NWC_ATTN_DB=0) */
    int f8k;      /* f8b and dK, dQ in e4m3 too (NWC_ATTN_FP8_BWD=2): dS's rows a scale a 32-query block for dK; dS / its row bound to
                     shared memory for dQ; q^T and k^T tiles */
    int f8b, KCv, KBv;   /* backward v3 with dV and dP in block-scaled e4m3 (NWC_ATTN_FP8_BWD=1; S, dK, dQ bf16): v and dO rows, dO^T tiles */
    int qkb;      /* fp8 forward on rounded keys: Q K^T in bf16 (NWC_ATTN_FP8_SPLIT=pv: only P V block-scaled e4m3; k as bf16 rows) */
    int pvb;      /* fp8 forward on rounded keys: P V in bf16 (NWC_ATTN_FP8_SPLIT=qk: only Q K^T block-scaled e4m3) */
    int minb;     /* emit_fwd8b: the blocks an SM its registers must allow (NWC_ATTN_MINB) */
    int pp;       /* emit_fwd8b: the next tile's scores computed before this tile's softmax (NWC_ATTN_PP=1; slower so far), a ring of 4 */
    int preq;     /* emit_fwd8b: q rounded to e4m3 by k<i>_p too (its expression evaluated there, the main kernel copying 64-row records) */
    int pre, NS;  /* forward: k and v rounded to bf16 rows once by k<i>_p into k->part, a ring of NS key tiles by cp.async (emit_fwd2) */
    int fa2;      /* backward with rowsum(dO o) an input (at[7]; emit_bwd2): 1 dq by query blocks, 2 key blocks only, dq added
                     by float atomics, 3 likewise in fixed point (k->part; k<i>_f converts) */
    size_t oksc, ovt, ovsc, oqs, oqsc;
} aplan;

static int sms(void)
{
    static int n;
    if (!n) {
        struct cudaDeviceProp dp;
        n = cudaGetDeviceProperties(&dp, 0) || dp.multiProcessorCount < 1 ? 32 : dp.multiProcessorCount;
    }
    return n;
}
static size_t r16(size_t a) { return (a + 15) / 16 * 16; }

/* fp8: the shared memory with KR keys staged */
static size_t f8_smem(aplan *c, int KR)
{
    c->KR = KR, c->VB = KR + 16;   /* (KR a multiple of 64: rows 16 bytes apart mod 128, conflict-free ldmatrix) */
    c->oksc = (size_t)KR * c->KB, c->ovt = r16(c->oksc + (size_t)KR * c->KC), c->ovsc = c->ovt + (size_t)c->Dvp * c->VB;
    c->oqs = r16(c->ovsc + (size_t)c->Dvp * (KR / 32)), c->oqsc = c->oqs + (size_t)c->QT * c->KB;
    return r16(c->oqsc + (size_t)c->QT * c->KC);
}
static void f8_plan(aplan *c)
{
    const int D16 = rup((int)c->D, 16);
    c->KC = (int)(c->D + 31) / 32, c->half = D16 % 32 != 0, c->KB = D16 / 16 % 2 ? D16 : D16 + 16;
    /* warps a block: resident keys 16 (RTX 5080, vwt: 0.43 / 0.38 ms at 384 / 256 keys against 0.53 / 0.45 with 4), else 8
       (dinovol's 4101 keys: 0.37 ms, 4 warps 0.52, 16 0.43); fewer where the queries are fewer or the blocks too few */
    const char *ew = getenv("NWC_ATTN_FP8_NW"), *e = getenv("NWC_ATTN_FP8_RES");   /* (forced, for the tests) */
    const int nores = e && !strcmp(e, "0");
    c->res = 0;
    for (int nw = 16; nw >= 4 && !c->res && !nores; nw /= 2) {
        c->QT = 16 * nw;
        c->res = f8_smem(c, rup((int)c->Sk, 64)) <= (size_t)nwc_gpu_smem(), c->NW = nw;
    }
    if (!c->res) c->NW = 8;
    while (c->NW > 1 && 8 * c->NW >= c->Sq) c->NW /= 2;
    while (c->NW > 4 && c->B * ((c->Sq + 16 * c->NW - 1) / (16 * c->NW)) < 2 * sms()) c->NW /= 2;
    if (ew) c->NW = atoi(ew);
    c->QT = 16 * c->NW, c->nqt = (c->Sq + c->QT - 1) / c->QT;
    c->smem = f8_smem(c, c->res ? rup((int)c->Sk, 64) : 64);
    if (c->smem > (size_t)nwc_gpu_smem()) c->res = 0, c->smem = f8_smem(c, 64);
    /* resident keys are staged once for G query tiles: as many as leave 2 blocks an SM */
    const char *eg = getenv("NWC_ATTN_FP8_G");
    int64_t G = !c->res ? 1 : eg ? atoi(eg) : c->B * c->nqt / (2 * sms());
    G = G < 1 ? 1 : G > c->nqt ? c->nqt : G;
    c->NG = (int)((c->nqt + G - 1) / G), c->G = (int)((c->nqt + c->NG - 1) / c->NG);
}

/* fp8 on rounded keys (emit_fwd8b): a 64-key tile record (k->part, and a ring slot in shared memory): k's rows (D16 bytes
   in the record, KB in shared memory), their scales [64][KC], v^T rows of 64 keys (VB apart in shared memory), their scales
   [Dvp][2]; q and its scales before the ring */
static size_t f8_rec(const aplan *c, int sm, size_t *ok, size_t *ov, size_t *ovs)
{
    const int D16 = rup((int)c->D, 16);
    const size_t a = c->qkb ? (size_t)64 * 2 * (sm ? c->KS : c->Dp) : r16((size_t)64 * (sm ? c->KB : D16)), b = a + (c->qkb ? 0 : r16((size_t)64 * c->KC));
    /* (pvb: v as 64 bf16 rows, VS apart in shared memory, no scales) */
    const size_t d = b + (c->pvb ? (size_t)64 * 2 * (sm ? c->VS : c->Dvp) : (size_t)c->Dvp * (sm ? c->VB : 64));
    if (ok) *ok = a, *ov = b, *ovs = d;
    return r16(d + (c->pvb ? 0 : r16((size_t)c->Dvp * 2)));
}
static size_t f8_slot(const aplan *c) { return f8_rec(c, 1, nullptr, nullptr, nullptr); }
static size_t f8_qrec(const aplan *c) { return r16((size_t)64 * rup((int)c->D, 16)) + r16((size_t)64 * c->KC); }   /* (preq: 64 q rows, their scales) */
static size_t f8_qbytes(const aplan *c) { return c->qkb ? r16((size_t)c->QT * c->QS * 2) : r16((size_t)c->QT * c->KB) + r16((size_t)c->QT * c->KC); }

/* 0 none, 1 q, 2 atomic, 3 fixed (v3). NWC_ATTN_FA2 unset: by the keys - v3 past 3072 of them, q up to. The backward alone, d48,
   q / v3 ms, RTX 5090: S1733 B40 0.558 / 0.811, S2048 B40 0.759 / 1.035, S3072 B30 1.314 / 1.562, S4096 B20 3.68 / 1.55,
   S6144 B20 3.50 / 3.12; RTX 5060 Ti: 2.86 / 3.43, 3.70 / 4.38, 6.48 / 6.28, 7.17 / 7.01, 16.5 / 14.2 (coord jobs 333, 334;
   was v3 from 1536 keys, before the forward and the v3 pre-pass changed). Older, train step of the
   attention alone, d48, RTX 5060 Ti, v3 / q ms: S256 BH3072 23.6 / 15.4, S384 BH2048 25.6 / 19.9, S1024 BH256 11.7 / 10.7,
   S2048 BH64 8.49 / 9.07, S4096 BH16 7.00 / 8.25, winding's S13829 BH10 42.1 / 53.4 (forlindesk2 /data/ovs/ab3.log). (v3's
   NaN in vwt's train under NWC_ACT=fp8 was the redfuse read-before-write, fixed in a414cbf, not v3's) */
static int attn_bmode(int64_t Sk)
{
    const char *e = getenv("NWC_ATTN_FA2");
    if (!e || !*e) return Sk > 3072 ? 3 : 1;
    return !strcmp(e, "q") ? 1 : !strcmp(e, "1") ? 3 : !strcmp(e, "0") ? 0 : !strcmp(e, "atomic") ? 2 : 1;
}
#define ATTN_NKB(c) (((c).Sk + 127) / 128 * 128 / (c).BK)
static int b3_smem(const aplan *c, int *oV, int *oQ, int *oG, int *oR, int *oD, int *oS);

static void plan(const kern *k, aplan *c)
{
    memset(c, 0, sizeof *c);
    c->B = k->dc[0], c->Sq = k->dc[1], c->Sk = k->dc[2], c->D = k->dc[3], c->Dv = k->dc[4], c->causal = k->dc[5], c->win = k->dc[6];
    c->bwd = (int)k->dc[7];
    c->Dp = rup((int)c->D, 16), c->Dvp = rup((int)c->Dv, 16);
    c->QS = c->Dp + 8, c->KS = c->Dp + 8, c->VS = c->Dvp + 8;   /* (rows 16 bytes apart mod 128: conflict-free ldmatrix) */
    c->QT = 64, c->NW = 4, c->nqt = (c->Sq + 63) / 64, c->nkt = (c->Sk + 63) / 64;
    /* forward: q, k, v tiles; backward: q, dO, k, v tiles and per query its log-sum-exp and rowsum(dO o) */
    c->smem = (size_t)64 * 2 * (c->QS + c->KS + c->VS);
    if (c->bwd) c->smem = (size_t)64 * 2 * (c->QS + c->KS + 2 * c->VS) + 64 * 8;
    c->f8b = c->bwd && (int)k->dc[8] && nwc_gpu_has(GPU_MXMMA), c->f8k = c->f8b && k->dc[8] == 3;
    c->KCv = (int)(c->Dv + 31) / 32, c->KBv = c->Dvp / 16 % 2 ? c->Dvp : c->Dvp + 16;
    if (c->bwd && k->part && attn_bmode(c->Sk) == 3) {   /* (emit_bwd3: 8 warps, a key tile of 128) */
        const char *ek = getenv("NWC_ATTN_BK"), *ed = getenv("NWC_ATTN_DB");
        c->fa2 = 3, c->BK = ek && atoi(ek) == 64 ? 64 : 128, c->NW = c->BK / 16, c->DB = !(ed && !strcmp(ed, "0"));
        /* (winding's 13829 x 13829 d48 b10, a launch own / ptxas: RTX PRO 4500 128 double 11.2 / 9.0 ms, 128 single 11.6 /
           8.9, 64 single 14.3 / 13.2; RTX 5060 Ti 128 double 29.6 / 25.0, 64 single 28.0 / 24.9, 64 double 41.9 / 35.6.
           64 keys a block: twice the blocks adding to every query's dq) */
        c->smem = (size_t)b3_smem(c, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        /* (within the device's shared memory a block: the double buffers first, then the key tile - primus' head dim
           128 at 128 keys wanted 110 KB, sm_120 gives 99; 64 keys single-buffered is 78 KB) */
        while (c->smem > (size_t)nwc_gpu_smem() && (c->DB || c->BK > 64)) {
            if (c->DB) c->DB = 0;
            else c->BK = 64, c->NW = 4, c->DB = !(ed && !strcmp(ed, "0"));
            if (c->BK == 64 && c->DB && (size_t)b3_smem(c, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) > (size_t)nwc_gpu_smem()) c->DB = 0;
            c->smem = (size_t)b3_smem(c, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
    } else if (c->bwd && k->at[7] >= 0) {
        c->fa2 = attn_bmode(c->Sk) == 2 ? 2 : 1;
        /* (dS of a tile, keys x queries, for dq; where that passes the device's shared memory, dq by query blocks: the
           gfx1036's 64 KB refused attn_fused's 60672 + 9472 bytes at launch) */
        if (c->fa2 == 2 && c->smem + 64 * 72 * 2 + 64 * 4 > (size_t)nwc_gpu_smem()) c->fa2 = 1;
        if (c->fa2 == 2) c->smem += 64 * 72 * 2 + 64 * 4;
    }
    c->f8 = !c->bwd && (int)k->dc[8] && nwc_gpu_has(GPU_MXMMA);   /* (block-scaled mma: sm_120a only; else bf16) */
    /* (fewer 64-query tiles than 2 an SM: bf16, its blocks smaller; dinovol's 517 x 517 x 10: 0.026 ms against fp8's 0.048) */
    if (k->dc[8] == 1 && c->B * c->nqt < 2 * sms()) c->f8 = 0;   /* (dc[8] 2: NWC_ATTN_FP8=1, fp8 regardless) */
    if (c->f8) {
        f8_plan(c);
        /* (keys past what stays resident: k and v rounded to e4m3 once by k<i>_p, in tile records walked through a ring of
           NS by cp.async; NWC_ATTN_PRE=0: each block rounds every tile itself) */
        const char *ep = getenv("NWC_ATTN_PRE"), *es = getenv("NWC_ATTN_NS");
        if (!c->res && (!ep || atoi(ep))) {
            /* (4 warps, a ring of 2 and registers for 4 blocks an SM: 16 warps an SM where 8 warps and a ring of 3 gave 2
               blocks; winding's 13829^2 d48 b10 4.39 -> 4.23 ms own SASS, 3.92 -> 3.71 ptxas, RTX 5060 Ti) */
            c->pre = 1, c->NW = 4, c->QT = 64;
            const char *ew = getenv("NWC_ATTN_FP8_NW");
            if (ew) c->NW = atoi(ew), c->QT = 16 * c->NW;
            c->nqt = (c->Sq + c->QT - 1) / c->QT, c->G = 1, c->NG = (int)c->nqt;
            c->KR = 64, c->VB = 80;
            const char *esp = getenv("NWC_ATTN_FP8_SPLIT");
            c->pvb = esp && !strcmp(esp, "qk"), c->qkb = esp && !strcmp(esp, "pv");
            const char *epp = getenv("NWC_ATTN_PP");
            c->pp = !c->qkb && !c->pvb && epp && atoi(epp);   /* (opt-in: 13829^2 d48 b10 3.92 -> 5.03 ms ptxas, 4.49 -> 6.53 own, RTX 5060 Ti) */
            c->NS = es ? atoi(es) : c->pp ? 4 : c->NW == 4 ? 2 : 3;
            for (;; c->NS--) {
                c->smem = f8_qbytes(c) + (size_t)c->NS * f8_slot(c);
                if (c->smem <= (size_t)nwc_gpu_smem() || c->NS == 2) break;
            }
            if (c->NS < 3) c->pp = 0;
            const char *emb = getenv("NWC_ATTN_MINB");
            c->minb = emb ? atoi(emb) : c->NW == 4 && c->NS == 2 && !c->pp ? 4 : 1;
            /* (q rounded once by k<i>_p, not in the main kernel's prologue: winding's q RMSNorm + RoPE, cosf / sinf an element, took
               the main kernel 4.67 -> 4.87 ms when q's expression fused in. NWC_ATTN_PREQ=0: in the main kernel) */
            const char *eq = getenv("NWC_ATTN_PREQ");
            c->preq = !c->qkb && !c->pvb && c->QT == 64 && !(eq && !strcmp(eq, "0"));
        }
    }
    else if (!c->bwd) {
        /* the bf16 forward: 128 queries (8 warps) a block where that still gives every SM two blocks, each key tile staged once
           for twice the queries (winding's 13829^2 d48 b10: 4.81 -> 4.49 ms, RTX PRO 4500). NWC_ATTN_QT=64 / 128: forced */
        const char *eq = getenv("NWC_ATTN_QT");
        const size_t sm = (size_t)2 * (128 * c->QS + 64 * c->KS + 64 * c->VS);
        const int q128 = eq ? atoi(eq) == 128 : c->B * ((c->Sq + 127) / 128) >= 2 * sms();
        if (q128 && sm <= (size_t)nwc_gpu_smem()) c->QT = 128, c->NW = 8, c->nqt = (c->Sq + 127) / 128, c->smem = sm;
        /* (NWC_ATTN_PRE=0: the keys' tiles staged from their expressions by every query block) */
        const char *ep = getenv("NWC_ATTN_PRE"), *es = getenv("NWC_ATTN_NS");
        c->pre = !ep || atoi(ep);
        if (c->pre) {
            c->NS = es ? atoi(es) : 3;
            /* (q staged once into the ring's last slot, read into registers before that slot's first fill: within it when
               it fits) */
            const size_t qb = (size_t)2 * c->QT * c->QS, sb_ = (size_t)2 * 64 * (c->KS + c->VS);
            for (;; c->NS--) {
                c->smem = (size_t)c->NS * sb_ + (qb > sb_ ? qb - sb_ : 0);
                if (c->smem <= (size_t)nwc_gpu_smem() || c->NS == 2) break;
            }
            if (c->smem > (size_t)nwc_gpu_smem()) c->pre = 0, c->smem = (size_t)2 * (c->QT * c->QS + 64 * c->KS + 64 * c->VS);
        }
    }
}

/* the tensor-core backward with rowsum(dO o) computed once (a reduction before it, graph.c nwc_attn_bwd), not by every key
   block for every query tile it sees (its O tile loaded and summed each time: the winding encoder's backward 23.6 -> 18.8
   ms own SASS, 20.2 -> 15.8 ptxas, RTX PRO 4500), and dq added by the key blocks (FlashAttention-2's: 5 products, not
   the query blocks' 7). NWC_ATTN_FA2: 1 dq in 64-bit fixed point, a query's scale from a bound on its row (graph.c),
   the same bits in every run; unset or q the query blocks' dq; atomic float atomics (not the same bits run to run); 0 summed in
   the kernel, the query blocks' dq */
static int attn_tc_off(void);
/* the tensor-core kernels' heads: at most 128, and the backward's q, dO, k, v tiles (plan()) within the device's shared memory
   (the gfx1036's 64 KB holds them to head 112; NVIDIA's 99 KB all of them) */
static int attn_tc_dims(int64_t D, int64_t Dv)
{
    return D <= 128 && Dv <= 128 && (size_t)64 * 2 * (2 * (rup((int)D, 16) + 8) + 2 * (rup((int)Dv, 16) + 8)) + 64 * 8 <= (size_t)nwc_gpu_smem();
}
int nwc_attn_fa2(int64_t Sk, int64_t D, int64_t Dv)   /* (the q and atomic modes' rowsum(dO o) input; v3 computes its own: attn_prep) */
{
    const char *g = getenv("NWC_GEMM");
    const int m = attn_bmode(Sk);
    return g && !strcmp(g, "bf16") && !attn_tc_off() && attn_tc_dims(D, Dv) && (m == 1 || m == 2);
}
int nwc_attn_fixed(const kern *k) { return k->kind == K_ATTN && k->dc[7] && nwc_attn_tc(k) && attn_bmode(k->dc[2]) == 3; }
int nwc_attn_pre(const kern *k)
{
    if (k->kind != K_ATTN || k->dc[7] || !nwc_attn_tc(k)) return 0;
    aplan c;
    plan(k, &c);
    return c.pre;
}
int nwc_attn_zero(const kern *k)
{
    if (k->kind != K_ATTN || !k->dc[7] || k->at[7] < 0 || !nwc_attn_tc(k)) return 0;
    aplan c;
    plan(k, &c);
    return c.fa2;
}

/* NWC_ATTN_TC=0: the attention on the f32 kernels whatever NWC_GEMM says (the reference a bf16 run's attention is checked against) */
static int attn_tc_off(void)
{
    const char *t = getenv("NWC_ATTN_TC");
    return t && !strcmp(t, "0");
}
int nwc_attn_tc(const kern *k)
{
    const char *g = getenv("NWC_GEMM");
    return k->kind == K_ATTN && g && !strcmp(g, "bf16") && !attn_tc_off() && attn_tc_dims(k->dc[3], k->dc[4]);
}

int nwc_attn_f8(const kern *k)
{
    aplan c;
    plan(k, &c);
    return c.f8;
}

typedef struct splan_s {
    int QT, NT, NJ, QS, KS, VS, PS, D, D4, Dv; int64_t B, Sq, Sk, nqt, causal, win; size_t smem; int NB;
    int bwd, W, TX, Dv4, SD, SV; int64_t nkt;   /* backward: walked tiles of W rows (TX = W / 4 threads across), row strides */
} splan;
static void splan_of(const kern *k, splan *c)
{
    memset(c, 0, sizeof *c);
    c->B = k->dc[0], c->Sq = k->dc[1], c->Sk = k->dc[2], c->D = (int)k->dc[3], c->Dv = (int)k->dc[4], c->causal = k->dc[5], c->win = k->dc[6];
    c->bwd = (int)k->dc[7];
    if (c->bwd) {
        /* owned tiles of 64 rows (a thread 4), walked tiles of W rows; shared: the owned operands transposed (rows 68 apart),
           the walked ones row major (rows SD / SV apart, 4 mod 8: conflict-free float4 reads), P / dS (W x 68), a walked tile's
           log-sum-exp and rowsum(dO o) (128). W 64 where two blocks fit an SM, else 32 (NWC_ATTN_SIMT_W forces) */
        c->D4 = rup(c->D, 4), c->Dv4 = rup(c->Dv, 4), c->SD = rup(c->D4, 8) + 4, c->SV = rup(c->Dv4, 8) + 4;
        const char *ew = getenv("NWC_ATTN_SIMT_W");
        for (c->W = ew && atoi(ew) == 32 ? 32 : 64;; c->W = 32) {
            c->smem = sizeof(float) * ((size_t)68 * (c->D4 + c->Dv4) + (size_t)c->W * (c->SD + c->SV + 68) + 128);
            if (ew || c->W == 32 || c->smem <= 48 * 1024) break;
        }
        c->TX = c->W / 4, c->NT = 16 * c->TX, c->QT = 64;
        c->nqt = (c->Sq + 63) / 64, c->nkt = (c->Sk + 63) / 64;
        c->NB = (int)(100 * 1024 / (c->smem + 1024));
        c->NB = c->NB < 1 ? 1 : c->NB > 1024 / c->NT ? 1024 / c->NT : c->NB;
        const char *eb = getenv("NWC_ATTN_SIMT_NB");
        if (eb) c->NB = atoi(eb);
        return;
    }
    c->NJ = (c->Dv + 15) / 16, c->VS = 68, c->D4 = rup(c->D, 4), c->KS = c->D4 + 4;   /* (k rows: float4 loads of 8 rows conflict free) */
    for (c->QT = 64; c->QT >= 32; c->QT /= 2) {
        c->QS = c->QT + 4, c->PS = c->QT + 4, c->NT = c->QT / 4 * 16;
        const size_t kp = c->KS > c->PS ? (size_t)c->KS : (size_t)c->PS;   /* (P over k: 2 blocks an SM) */
        c->smem = sizeof(float) * ((size_t)c->D4 * c->QS + 64 * kp + 16 * (size_t)c->NJ * c->VS);
        if (c->smem <= (size_t)nwc_gpu_smem()) break;
    }
    c->NB = (int)(100 * 1024 / (c->smem + 1024));   /* blocks an SM (the register cap) */
    c->NB = c->NB < 1 ? 1 : c->NB > 1536 / c->NT ? 1536 / c->NT : c->NB;
    const char *eb = getenv("NWC_ATTN_SIMT_NB");
    if (eb) c->NB = atoi(eb);
    c->nqt = (c->Sq + c->QT - 1) / c->QT;
}
int nwc_attn_simt(const kern *k)
{
    const char *e = getenv("NWC_ATTN_SIMT");
    if (k->kind != K_ATTN || nwc_attn_tc(k) || k->dc[3] > 128 || k->dc[4] > 128 || (e && !strcmp(e, "0"))) return 0;
    if (k->dc[7] && e && !strcmp(e, "fwd")) return 0;   /* (the backward on the scalar kernel) */
    splan c;
    splan_of(k, &c);
    return c.smem <= (size_t)nwc_gpu_smem();   /* (an AMD GPU: 64 KB) */
}
void nwc_attn_grid(const kern *k, unsigned grid[3], unsigned block[3], size_t *smem)
{
    if (nwc_attn_simt(k)) {
        splan s;
        splan_of(k, &s);
        grid[0] = (unsigned)(s.B * (s.bwd ? s.nqt + s.nkt : s.nqt)), grid[1] = grid[2] = 1, block[0] = (unsigned)s.NT, block[1] = block[2] = 1, *smem = s.smem;
        return;
    }
    aplan c;
    plan(k, &c);
    const int64_t n = c.B * (c.fa2 == 3 ? ATTN_NKB(c) : c.fa2 == 2 ? c.nkt : c.bwd ? c.nqt + c.nkt : c.f8 ? c.NG : c.nqt);
    grid[0] = (unsigned)n, grid[1] = grid[2] = 1, block[0] = 32 * c.NW, block[1] = block[2] = 1, *smem = c.smem;
}

static const char *ctype(nt_dtype dt)
{
    return dt == NT_F32 ? "float" : dt == NT_I32 ? "int32_t" : (int)dt == ST_BF16 ? "uint16_t" : "uint8_t";
}

/* the value of expression root at the variables set before, into the statement prefix dst ("x =") */
static void value(sbuf *b, const kern *k, int root, const char *dst, int ind)
{
    char *s = nwc_cu_sub(k, root, ind + 4);
    sb(b, "%*s{\n%s%*s%s t%d;\n%*s}\n", ind, "", s, ind + 4, "", dst, root, ind, "");
    free(s);
}

/* stage rows r0.. (64 of them, those past n zero) of an operand's columns (cols, padded to cp) into shared tile sm (row
   stride st) as bf16 pairs: row variable rv, column variable cv. In two halves for a prefetch: stage_ld the values into
   registers <px><u>_0/1 (declared there when decl, else by the caller), stage_st them into shared memory. */
static int stage_n(int cp) { return (64 * cp / 2 + 127) / 128; }
/* (stage_ldr / stage_str / stager: R rows by NT threads; stage_ld / stage_st / stage: 64 by 128) */
static void stage_ldr(sbuf *b, const kern *k, int root, int cp, int64_t cols, const char *r0, int64_t n, const char *rv, const char *cv, int ind,
                      const char *px, int decl, int R, int NT)
{
    /* unrolled, every value loaded before any is stored (the loads' latencies overlap). A tile wholly inside the rows
       loads without the row tests (and without the column tests where the padded width is the width): own SASS kept the
       64-bit tests and their predicates between the loads, each new one waiting for loads in flight (the winding
       encoder's attention, 19.9 -> 13.5 ms with mcc 23fe540). NWC_ATTN_STAGEALL=1: every tile tested */
    const int N = R * cp / 2, U = (N + NT - 1) / NT, full = !getenv("NWC_ATTN_STAGEALL");
    for (int u = 0; u < U; u++) sb(b, "%*s%s%s%d_0 = 0.0f, %s%d_1 = 0.0f;\n", ind, "", decl ? "float " : "", px, u, px, u);
    for (int f = full ? 1 : 0; f >= 0; f--) {
        if (full) sb(b, f ? "%*sif (%s + %d <= %lldll) {\n" : "%*s} else {\n", ind, "", r0, R, (long long)n);
        const int in = ind + (full ? 4 : 0);
        for (int u = 0; u < U; u++) {
            sb(b, "%*s{\n%*s    const int e = threadIdx.x + %d, r = e / %d, c = e %% %d * 2;\n%*s    const int64_t %s = %s + r;\n", in, "", in, "", NT * u,
               cp / 2, cp / 2, in, "", rv, r0);
            sb(b, "%*s    if (", in, "");
            if ((u + 1) * NT > N) sb(b, "e < %d && ", N);
            if (f) sb(b, "1) {\n");
            else sb(b, "%s < %lldll) {\n", rv, (long long)n);
            const int ct = !f || cols < cp;   /* (the column tests) */
            char d[32];
            if (ct) sb(b, "%*s        if (c < %lld) {\n", in, "", (long long)cols);
            else sb(b, "%*s        {\n", in, "");
            sb(b, "%*s            const int64_t %s = c;\n", in, "", cv);
            snprintf(d, sizeof d, "%s%d_0 =", px, u);
            value(b, k, root, d, in + 12);
            if (ct) sb(b, "%*s        }\n%*s        if (c + 1 < %lld) {\n", in, "", in, "", (long long)cols);
            else sb(b, "%*s        }\n%*s        {\n", in, "", in, "");
            sb(b, "%*s            const int64_t %s = c + 1;\n", in, "", cv);
            snprintf(d, sizeof d, "%s%d_1 =", px, u);
            value(b, k, root, d, in + 12);
            sb(b, "%*s        }\n%*s    }\n%*s}\n", in, "", in, "", in, "");
        }
    }
    if (full) sb(b, "%*s}\n", ind, "");
}
static void stage_ld(sbuf *b, const kern *k, int root, int cp, int64_t cols, const char *r0, int64_t n, const char *rv, const char *cv, int ind,
                     const char *px, int decl)
{
    stage_ldr(b, k, root, cp, cols, r0, n, rv, cv, ind, px, decl, 64, 128);
}
/* the kernel being written has f16 products (kern phf, the bf16 forward): how its staged pairs are rounded */
static _Thread_local int AHF;
#define fpk (AHF ? "fa_ph" : "fa_pk")
static void stage_str(sbuf *b, const char *sm, int st, int cp, const char *px, int ind, int R, int NT)
{
    const int N = R * cp / 2, U = (N + NT - 1) / NT;
    for (int u = 0; u < U; u++) {
        sb(b, "%*s{ const int e = threadIdx.x + %d; ", ind, "", NT * u);
        if ((u + 1) * NT > N) sb(b, "if (e < %d) ", N);
        sb(b, "*(uint32_t *)(%s + e / %d * %d + e %% %d * 2) = %s(%s%d_0, %s%d_1); }\n", sm, cp / 2, st, cp / 2, fpk, px, u, px, u);
    }
}
static void stage_st(sbuf *b, const char *sm, int st, int cp, const char *px, int ind) { stage_str(b, sm, st, cp, px, ind, 64, 128); }
static void stager(sbuf *b, const kern *k, int root, const char *sm, int st, int cp, int64_t cols, const char *r0, int64_t n, const char *rv,
                   const char *cv, int ind, int R, int NT)
{
    sb(b, "%*s{\n", ind, "");
    stage_ldr(b, k, root, cp, cols, r0, n, rv, cv, ind + 4, "sx", 1, R, NT);
    stage_str(b, sm, st, cp, "sx", ind + 4, R, NT);
    sb(b, "%*s}\n", ind, "");
}
static void stage(sbuf *b, const kern *k, int root, const char *sm, int st, int cp, int64_t cols, const char *r0, int64_t n, const char *rv,
                  const char *cv, int ind)
{
    sb(b, "%*s{\n", ind, "");
    stage_ld(b, k, root, cp, cols, r0, n, rv, cv, ind + 4, "sx", 1);
    stage_st(b, sm, st, cp, "sx", ind + 4);
    sb(b, "%*s}\n", ind, "");
}

static void b3_scale_fn(sbuf *b);
static int hdr_minb = 1;   /* (the blocks an SM a kernel's registers must allow: emit_fwd's 128-query tiles) */
static void header(sbuf *b, const jprog *p, int ki, int nthr)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = nwc_kslots(p, k, sl);
    sb(b, "#ifndef NWC_FA\n#define NWC_FA\n"
          "F uint32_t fa_pk(float lo, float hi) {\n"
          "    uint32_t d;\n"
          "    asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%2;\" : \"=r\"(d) : \"f\"(hi), \"f\"(lo));\n"
          "    return d; }\n"
          "#define FA_MMA(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1) asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3};\" : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3) : "
          "\"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1))\n"
          "#define FA_LDM4(r0, r1, r2, r3, a) asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4];\" : "
          "\"=r\"(r0), \"=r\"(r1), \"=r\"(r2), \"=r\"(r3) : \"r\"(a))\n"
          "#define FA_LDM2(r0, r1, a) asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%0,%%1}, [%%2];\" : \"=r\"(r0), \"=r\"(r1) : \"r\"(a))\n"
          "#define FA_LDM4T(r0, r1, r2, r3, a) asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%0,%%1,%%2,%%3}, [%%4];\" : "
          "\"=r\"(r0), \"=r\"(r1), \"=r\"(r2), \"=r\"(r3) : \"r\"(a))\n"
          /* the products in f16 with f16 sums (kern phf): D and C two f16x2 registers, (row g, columns 2t, 2t + 1) and row g + 8 */
          "%s"
          "F float fa_ex2(float x) { float y; asm(\"ex2.approx.ftz.f32 %%0, %%1;\" : \"=f\"(y) : \"f\"(x)); return y; }\n"
          "#if __CUDA_ARCH__ >= 890\n"   /* (the fp8 forward runs on sm_120a only: nwc_gpu_has, plan) */
          "F uint32_t fa_e4(float lo, float hi) {\n"
          "    unsigned short d;\n"
          "    asm(\"cvt.rn.satfinite.e4m3x2.f32 %%0, %%1, %%2;\" : \"=h\"(d) : \"f\"(hi), \"f\"(lo));\n"
          "    return d; }\n"
          "#endif\n"
          "#define FA_MX8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb) asm volatile(\"mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
          "{%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3}, %%10, {0, 0}, %%11, {0, 0};\" : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3) : "
          "\"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1), \"r\"((uint32_t)(sa)), \"r\"((uint32_t)(sb)))\n"
          "#endif\n", k->phf ?
          "F uint32_t fa_ph(float lo, float hi) {\n"
          "    uint32_t d;\n"
          "    asm(\"{ .reg .b16 l, h; .reg .b32 u, v; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; cvt.u32.u16 u, l; cvt.u32.u16 v, h; shl.b32 v, v, 16; or.b32 %0, u, v; }\" : \"=r\"(d) : \"f\"(lo), \"f\"(hi));\n"
          "    return d; }\n"
          "F float2 fa_uh(uint32_t c) {\n"
          "    float2 r;\n"
          "    asm(\"{ .reg .b16 l, h; .reg .b32 g; cvt.u16.u32 l, %2; shr.b32 g, %2, 16; cvt.u16.u32 h, g; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }\" : \"=f\"(r.x), \"=f\"(r.y) : \"r\"(c));\n"
          "    return r; }\n"
          "#define FA_MMAH(d0, d1, a0, a1, a2, a3, b0, b1) asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\" "
          ": \"+r\"(d0), \"+r\"(d1) : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1))\n" : "");
    sb(b, "extern \"C\" __global__ void __launch_bounds__(%d, %d) k%d(", nthr, hdr_minb, ki);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n");
    sb(b, "    extern __shared__ uint16_t fa_sm[];\n");
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3;\n");
}

/* the visibility of key jx from query ix (causal, window) as a condition */
static void vis(sbuf *b, const aplan *c, const char *ix, const char *jx)
{
    sb(b, "%s < %lldll && %s < %lldll", jx, (long long)c->Sk, ix, (long long)c->Sq);
    if (c->causal) sb(b, " && %s <= %s", jx, ix);
    if (c->win) sb(b, " && %s - %s < %lldll && %s - %s < %lldll", ix, jx, (long long)c->win, jx, ix, (long long)c->win);
}

/* the key tiles [jlo, jhi) query tile i0 sees (causal, window); the query tiles [ilo, ihi) key tile j0 is seen from */
static void key_range(sbuf *b, const aplan *c, const char *i0, int ind)
{
    sb(b, "%*sint64_t jlo = 0, jhi = %lldll;\n", ind, "", (long long)c->Sk);
    if (c->causal) sb(b, "%*sif (jhi > %s + %d) jhi = %s + %d;\n", ind, "", i0, c->QT, i0, c->QT);
    if (c->win) {
        sb(b, "%*sif (jhi > %s + %d + %lldll) jhi = %s + %d + %lldll;\n", ind, "", i0, c->QT - 1, (long long)c->win, i0, c->QT - 1, (long long)c->win);
        sb(b, "%*sif (%s - %lldll + 1 > 0) jlo = (%s - %lldll + 1) / 64 * 64;\n", ind, "", i0, (long long)c->win, i0, (long long)c->win);
    }
}
static void query_range(sbuf *b, const aplan *c, const char *j0, int ind)
{
    sb(b, "%*sint64_t ilo = 0, ihi = %lldll;\n", ind, "", (long long)c->Sq);
    if (c->causal) sb(b, "%*silo = %s;\n", ind, "", j0);
    if (c->win) {
        sb(b, "%*sif (ihi > %s + 63 + %lldll) ihi = %s + 63 + %lldll;\n", ind, "", j0, (long long)c->win, j0, (long long)c->win);
        sb(b, "%*sif (%s - %lldll + 1 > ilo) ilo = (%s - %lldll + 1) / 64 * 64;\n", ind, "", j0, (long long)c->win, j0, (long long)c->win);
    }
}

/* a tile (a warp's 16 rows x 64 columns) <s><n>_<0..3> = A (fragments <a><kc>_0..3 in registers, kd columns) times the 64
   rows of shared tile at sm (row stride st) as the B operand (ldmatrix: rows are the columns of the result) */
static void s_tile(sbuf *b, const char *s, const char *a, const char *sm, int st, int kd)
{
    if (AHF) {   /* (the tile's sums in f16, widened after the last chunk of columns) */
        for (int n = 0; n < 8; n++) sb(b, "        uint32_t %sh%d_0 = 0u, %sh%d_1 = 0u;\n", s, n, s, n);
        for (int kc = 0; kc < kd / 16; kc++)
            for (int n = 0; n < 8; n += 2) {
                sb(b, "        { uint32_t b0, b1, b2, b3;\n");
                sb(b, "          FA_LDM4(b0, b1, b2, b3, %s + (uint32_t)(((%d + (l & 7) + (l >> 4) * 8) * %d + %d + (l >> 3 & 1) * 8) * 2));\n", sm, n * 8, st, kc * 16);
                for (int h = 0; h < 2; h++)
                    sb(b, "          FA_MMAH(%sh%d_0, %sh%d_1, %s%d_0, %s%d_1, %s%d_2, %s%d_3, b%d, b%d);\n", s, n + h, s, n + h, a, kc, a, kc, a, kc, a, kc, 2 * h, 2 * h + 1);
                sb(b, "        }\n");
            }
        for (int n = 0; n < 8; n++) {
            for (int h = 0; h < 2; h++) sb(b, "        const float2 %sw%d_%d = fa_uh(%sh%d_%d);\n", s, n, h, s, n, h);
            sb(b, "        float %s%d_0 = %sw%d_0.x, %s%d_1 = %sw%d_0.y, %s%d_2 = %sw%d_1.x, %s%d_3 = %sw%d_1.y;\n", s, n, s, n, s, n, s, n, s, n, s, n, s, n, s, n);
        }
        return;
    }
    for (int n = 0; n < 8; n++) sb(b, "        float %s%d_0 = 0.f, %s%d_1 = 0.f, %s%d_2 = 0.f, %s%d_3 = 0.f;\n", s, n, s, n, s, n, s, n);
    for (int kc = 0; kc < kd / 16; kc++)
        for (int n = 0; n < 8; n += 2) {
            sb(b, "        { uint32_t b0, b1, b2, b3;\n");
            sb(b, "          FA_LDM4(b0, b1, b2, b3, %s + (uint32_t)(((%d + (l & 7) + (l >> 4) * 8) * %d + %d + (l >> 3 & 1) * 8) * 2));\n", sm, n * 8, st,
               kc * 16);
            sb(b, "          FA_MMA(%s%d_0, %s%d_1, %s%d_2, %s%d_3, %s%d_0, %s%d_1, %s%d_2, %s%d_3, b0, b1);\n", s, n, s, n, s, n, s, n, a, kc, a, kc, a, kc,
               a, kc);
            sb(b, "          FA_MMA(%s%d_0, %s%d_1, %s%d_2, %s%d_3, %s%d_0, %s%d_1, %s%d_2, %s%d_3, b2, b3); }\n", s, n + 1, s, n + 1, s, n + 1, s,
               n + 1, a, kc, a, kc, a, kc, a, kc);
        }
}

/* A fragments of a warp's 16 rows (from row r0 of the shared tile at sm) of kd columns into <nm><kc>_<0..3> */
static void a_frags(sbuf *b, const char *nm, const char *sm, const char *r0, int st, int kd, int ind)
{
    for (int kc = 0; kc < kd / 16; kc++) {
        sb(b, "%*suint32_t %s%d_0, %s%d_1, %s%d_2, %s%d_3;\n", ind, "", nm, kc, nm, kc, nm, kc, nm, kc);
        sb(b, "%*sFA_LDM4(%s%d_0, %s%d_1, %s%d_2, %s%d_3, %s + (uint32_t)(((%s + (l & 15)) * %d + %d + (l >> 4) * 8) * 2));\n", ind, "", nm, kc, nm,
           kc, nm, kc, nm, kc, sm, r0, st, kc * 16);
    }
}

/* acc<n> (n < nn 8-column tiles) += A (16 x 64: fragments pa<kk>_0..3) times the 64 rows of the shared tile at sm (row stride
   st; transposed loads: its rows are the k index) */
static void pv_tile(sbuf *b, const char *acc, const char *pa, const char *sm, int st, int nn)
{
    if (AHF) {   /* (the 64 keys' sums in f16, then added to the f32 ones) */
        for (int n = 0; n < nn; n++) sb(b, "        uint32_t %sh%d_0 = 0u, %sh%d_1 = 0u;\n", acc, n, acc, n);
        for (int kk = 0; kk < 4; kk++)
            for (int n = 0; n < nn; n += 2) {
                sb(b, "        { uint32_t b0, b1, b2, b3;\n");
                sb(b, "          FA_LDM4T(b0, b1, b2, b3, %s + (uint32_t)(((%d + (l & 7) + (l >> 3 & 1) * 8) * %d + %d + (l >> 4) * 8) * 2));\n", sm, kk * 16, st, n * 8);
                for (int h = 0; h < 2; h++)
                    sb(b, "          FA_MMAH(%sh%d_0, %sh%d_1, %s%d_0, %s%d_1, %s%d_2, %s%d_3, b%d, b%d);\n", acc, n + h, acc, n + h, pa, kk, pa, kk, pa, kk, pa, kk, 2 * h, 2 * h + 1);
                sb(b, "        }\n");
            }
        for (int n = 0; n < nn; n++)
            sb(b, "        { const float2 u_ = fa_uh(%sh%d_0), v_ = fa_uh(%sh%d_1); %s%d_0 += u_.x, %s%d_1 += u_.y, %s%d_2 += v_.x, %s%d_3 += v_.y; }\n", acc, n, acc, n, acc, n, acc, n, acc, n, acc, n);
        return;
    }
    for (int kk = 0; kk < 4; kk++)
        for (int n = 0; n < nn; n += 2) {
            sb(b, "        { uint32_t b0, b1, b2, b3;\n");
            sb(b, "          FA_LDM4T(b0, b1, b2, b3, %s + (uint32_t)(((%d + (l & 7) + (l >> 3 & 1) * 8) * %d + %d + (l >> 4) * 8) * 2));\n", sm, kk * 16,
               st, n * 8);
            sb(b, "          FA_MMA(%s%d_0, %s%d_1, %s%d_2, %s%d_3, %s%d_0, %s%d_1, %s%d_2, %s%d_3, b0, b1);\n", acc, n, acc, n, acc, n, acc, n, pa, kk, pa,
               kk, pa, kk, pa, kk);
            sb(b, "          FA_MMA(%s%d_0, %s%d_1, %s%d_2, %s%d_3, %s%d_0, %s%d_1, %s%d_2, %s%d_3, b2, b3); }\n", acc, n + 1, acc, n + 1, acc, n + 1, acc,
               n + 1, pa, kk, pa, kk, pa, kk, pa, kk);
        }
}

/* the accumulators <s><n>_<c> as bf16 A fragments <pa><kk>_0..3 (16 x 64, k chunks of 16) */
static void s_to_a(sbuf *b, const char *s, const char *pa)
{
    const char *f = AHF ? "fa_ph" : "fa_pk";
    for (int kk = 0; kk < 4; kk++) {
        const int n0 = 2 * kk, n1 = 2 * kk + 1;
        sb(b, "        const uint32_t %s%d_0 = %s(%s%d_0, %s%d_1), %s%d_1 = %s(%s%d_2, %s%d_3), %s%d_2 = %s(%s%d_0, %s%d_1), "
              "%s%d_3 = %s(%s%d_2, %s%d_3);\n",
           pa, kk, f, s, n0, s, n0, pa, kk, f, s, n0, s, n0, pa, kk, f, s, n1, s, n1, pa, kk, f, s, n1, s, n1);
    }
}

/* the scores s<n>_<e> of a warp tile (rows rb + g + 8 (e >> 1), columns cb + 8 n + 2 t + (e & 1); tr 0: rows are queries,
   columns keys; 1: rows keys) scaled to base 2 and masked; hidden ones -1e30 */
static void s_mask(sbuf *b, const kern *k, const aplan *c, const char *rb, const char *cb, int tr)
{
    const double sc = 1 / sqrt((double)c->D) * 1.4426950408889634;
    /* (rows are queries, no causal or window limit and no added mask: a key tile wholly inside the keys hides nothing and
       is only scaled - a query row past the end scores zero against every key, its tile staged as zeros, and is not
       stored. The masks are 32 64-bit compares a tile, kept in the loop by own SASS: the winding encoder's attention
       22.0 -> 19.9 ms with mcc 23fe540. NWC_ATTN_MASKALL=1: every tile masked) */
    const int fast = !tr && !c->causal && !c->win && k->at[3] < 0 && !getenv("NWC_ATTN_MASKALL");
    if (fast) {
        sb(b, "        if (%s + 64 <= %lldll) {\n", cb, (long long)c->Sk);
        for (int n = 0; n < 8; n++) sb(b, "            s%d_0 *= %af, s%d_1 *= %af, s%d_2 *= %af, s%d_3 *= %af;\n", n, sc, n, sc, n, sc, n, sc);
        sb(b, "        } else {\n");
    }
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) {
            sb(b, "        {\n            const int64_t rr = %s + g + %d, cc = %s + %d + 2 * t;\n", rb, (e >> 1) * 8, cb, n * 8 + (e & 1));
            sb(b, "            const int64_t v1 = %s, v2 = %s;\n            float x = s%d_%d * %af;\n            if (", tr ? "cc" : "rr", tr ? "rr" : "cc", n, e,
               sc);
            vis(b, c, "v1", "v2");
            sb(b, ") {\n");
            if (k->at[3] >= 0) {
                sb(b, "                float mv;\n");
                value(b, k, k->at[3], "mv =", 16);
                sb(b, "                x = fmaxf(x + mv * 1.44269504f, -1e30f);\n");
            }
            sb(b, "            } else x = -1e30f;\n            s%d_%d = x;\n        }\n", n, e);
        }
    if (fast) sb(b, "        }\n");
}

static void zero_acc(sbuf *b, const char *nm, int nn, int ind)
{
    for (int n = 0; n < nn; n++) sb(b, "%*sfloat %s%d_0 = 0.f, %s%d_1 = 0.f, %s%d_2 = 0.f, %s%d_3 = 0.f;\n", ind, "", nm, n, nm, n, nm, n, nm, n);
}

/* store accumulators <acc><n>_<e> (n < nn) of rows r (r + 8) to dst[row * rs + col] for rows < nr, columns < nc, times f (an
   expression) */
static void store_acc(sbuf *b, const char *acc, int nn, const char *base, const char *ra, int64_t rs, int64_t nr, int64_t nc, const char *f0,
                      const char *f1)
{
    for (int n = 0; n < nn; n++)
        for (int e = 0; e < 4; e++) {
            const int col = n * 8 + (e & 1);
            sb(b, "    if (%s + %d < %lldll && %d + 2 * t < %lld) %s[(%s + %d) * %lldll + %d + 2 * t] = %s%d_%d * %s;\n", ra, (e >> 1) * 8, (long long)nr, col,
               (long long)nc, base, ra, (e >> 1) * 8, (long long)rs, col, acc, n, e, e >> 1 ? f1 : f0);
        }
}

/* NWC_ATTN_PF=0: the forward stages each key tile after the previous one's products (no prefetch into registers) */
static int attn_pf(void)
{
    static int v = -1;
    if (v < 0) v = !getenv("NWC_ATTN_PF") || atoi(getenv("NWC_ATTN_PF"));
    return v;
}

static void emit_fwd(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    const int NO = c->Dvp / 8, NT = 32 * c->NW;
    /* (128 queries: NWC_ATTN_MINB=2 asks the registers to allow two blocks an SM - 128 a thread, its 162 spilled: winding's
       13829^2 d48 b10 5.85 -> 9.12 ms, RTX PRO 4000; one, the default) */
    const char *mb = getenv("NWC_ATTN_MINB");
    hdr_minb = c->QT == 128 && mb ? atoi(mb) > 1 ? atoi(mb) : 1 : 1;
    header(b, p, ki, NT);
    hdr_minb = 1;
    sb(b, "    const int64_t v0 = blockIdx.x / %lldll, i0 = blockIdx.x %% %lldll * %d;\n", (long long)c->nqt, (long long)c->nqt, c->QT);
    sb(b, "    uint16_t *const qs = fa_sm, *const ks = qs + %d, *const vs = ks + %d;\n", c->QT * c->QS, 64 * c->KS);
    sb(b, "    const uint32_t qa = (uint32_t)__cvta_generic_to_shared(qs), ka = qa + %du, va = ka + %du;\n", 2 * c->QT * c->QS, 128 * c->KS);
    stager(b, k, k->at[0], "qs", c->QS, c->Dp, c->D, "i0", c->Sq, "v1", "v3", 4, c->QT, NT);
    sb(b, "    __syncthreads();\n");
    a_frags(b, "qf", "qa", "w * 16", c->QS, c->Dp, 4);
    zero_acc(b, "o", NO, 4);
    sb(b, "    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;\n");
    key_range(b, c, "i0", 4);
    if (attn_pf()) {
        /* the next key tile's k and v loaded into registers while this one's products run (their latency behind the tile's
           mma and softmax), stored to shared memory at the top of the next iteration */
        stage_ldr(b, k, k->at[1], c->Dp, c->D, "jlo", c->Sk, "v2", "v3", 4, "kx", 1, 64, NT);
        stage_ldr(b, k, k->at[2], c->Dvp, c->Dv, "jlo", c->Sk, "v2", "v4", 4, "vx", 1, 64, NT);
        sb(b, "    for (int64_t j0 = jlo; j0 < jhi; j0 += 64) {\n        __syncthreads();\n");
        stage_str(b, "ks", c->KS, c->Dp, "kx", 8, 64, NT);
        stage_str(b, "vs", c->VS, c->Dvp, "vx", 8, 64, NT);
        sb(b, "        __syncthreads();\n        if (j0 + 64 < jhi) {\n            const int64_t jn = j0 + 64;\n");
        stage_ldr(b, k, k->at[1], c->Dp, c->D, "jn", c->Sk, "v2", "v3", 12, "kx", 0, 64, NT);
        stage_ldr(b, k, k->at[2], c->Dvp, c->Dv, "jn", c->Sk, "v2", "v4", 12, "vx", 0, 64, NT);
        sb(b, "        }\n");
    } else {
        sb(b, "    for (int64_t j0 = jlo; j0 < jhi; j0 += 64) {\n        __syncthreads();\n");
        stager(b, k, k->at[1], "ks", c->KS, c->Dp, c->D, "j0", c->Sk, "v2", "v3", 8, 64, NT);
        stager(b, k, k->at[2], "vs", c->VS, c->Dvp, c->Dv, "j0", c->Sk, "v2", "v4", 8, 64, NT);
        sb(b, "        __syncthreads();\n");
    }
    s_tile(b, "s", "qf", "ka", c->KS, c->Dp);
    s_mask(b, k, c, "i0 + w * 16", "j0", 0);
    sb(b, "        float x0 = s0_0, x1 = s0_2;\n");
    for (int n = 0; n < 8; n++) sb(b, "        x0 = fmaxf(x0, fmaxf(s%d_0, s%d_1)), x1 = fmaxf(x1, fmaxf(s%d_2, s%d_3));\n", n, n, n, n);
    sb(b, "        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));\n");
    sb(b, "        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));\n");
    sb(b, "        x0 = fmaxf(m0, x0), x1 = fmaxf(m1, x1);\n");
    sb(b, "        const float z0 = x0 > -1e29f ? x0 : 0.f, z1 = x1 > -1e29f ? x1 : 0.f, c0 = fa_ex2(m0 - z0), c1 = fa_ex2(m1 - z1);\n");
    sb(b, "        m0 = x0, m1 = x1, l0 *= c0, l1 *= c1;\n");
    for (int n = 0; n < 8; n++) {
        sb(b, "        s%d_0 = fa_ex2(s%d_0 - z0), s%d_1 = fa_ex2(s%d_1 - z0), s%d_2 = fa_ex2(s%d_2 - z1), s%d_3 = fa_ex2(s%d_3 - z1);\n", n, n, n, n, n, n, n,
           n);
        sb(b, "        l0 += s%d_0 + s%d_1, l1 += s%d_2 + s%d_3;\n", n, n, n, n);
    }
    /* (always: rescaling only when a row's max rose somewhere in the warp, __any_sync, cost more than the multiplies it saved:
       winding's 13829^2 d48 b10 4.49 -> 4.76 ms, RTX PRO 4500) */
    for (int n = 0; n < NO; n++) sb(b, "        o%d_0 *= c0, o%d_1 *= c0, o%d_2 *= c1, o%d_3 *= c1;\n", n, n, n, n);
    s_to_a(b, "s", "pa");
    pv_tile(b, "o", "pa", "va", c->VS, NO);
    sb(b, "    }\n");
    sb(b, "    l0 += __shfl_xor_sync(0xffffffffu, l0, 1), l1 += __shfl_xor_sync(0xffffffffu, l1, 1);\n");
    sb(b, "    l0 += __shfl_xor_sync(0xffffffffu, l0, 2), l1 += __shfl_xor_sync(0xffffffffu, l1, 2);\n");
    sb(b, "    const float r0 = l0 > 0.f ? 1.f / l0 : 0.f, r1 = l1 > 0.f ? 1.f / l1 : 0.f;\n");
    sb(b, "    const int64_t ia = i0 + w * 16 + g;\n    float *const y = b%d + v0 * %lldll;\n", k->out, (long long)(c->Sq * (c->Dv + 1)));
    store_acc(b, "o", NO, "y", "ia", c->Dv + 1, c->Sq, c->Dv, "r0", "r1");
    sb(b, "    if (t == 0) {\n");
    sb(b, "        if (ia < %lldll) y[ia * %lldll + %lld] = l0 > 0.f ? (m0 + log2f(l0)) * 0.693147181f : nwc_float(0xff800000u);\n", (long long)c->Sq,
       (long long)(c->Dv + 1), (long long)c->Dv);
    sb(b, "        if (ia + 8 < %lldll) y[(ia + 8) * %lldll + %lld] = l1 > 0.f ? (m1 + log2f(l1)) * 0.693147181f : nwc_float(0xff800000u);\n    }\n}\n",
       (long long)c->Sq, (long long)(c->Dv + 1), (long long)c->Dv);
}

/* the forward's k<i>_p (emit_fwd2): a thread a column pair of a key row (consecutive threads along a row: the loads and
   stores coalesced), k and v as bf16 rows padded to Dp / Dvp, the keys to whole tiles of 64 (zeros) */
static void fwd_prep(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = nwc_kslots(p, k, sl);
    const int64_t Skp = (c->Sk + 63) / 64 * 64, nk = c->B * Skp * c->Dp / 2, nv = c->B * Skp * c->Dvp / 2;
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) k%d_p(", ki);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n    const int64_t f = (int64_t)blockIdx.x * 256 + threadIdx.x;\n    if (f >= %lldll) return;\n", (long long)(nk + nv));
    sb(b, "    uint32_t *const d_ = (uint32_t *)b%d;\n    float x0 = 0.f, x1 = 0.f;\n", k->part - 1);
    for (int o = 0; o < 2; o++) {
        const int cp = o ? c->Dvp : c->Dp;
        const long long n = o ? (long long)c->Dv : (long long)c->D;
        const char *cv = o ? "v4" : "v3";
        sb(b, o ? "    else {\n        const int64_t h = f - %lldll" : "    if (f < %lldll) {\n        const int64_t h = f", o ? (long long)nk : (long long)nk);
        sb(b, ", r = h / %d, c_ = h %% %d * 2, v0 = r / %lldll, v2 = r %% %lldll;\n        (void)v0;\n", cp / 2, cp / 2, (long long)Skp, (long long)Skp);
        sb(b, "        if (v2 < %lldll && c_ < %lld) {\n            const int64_t %s = c_;\n", (long long)c->Sk, n, cv);
        value(b, k, k->at[1 + o], "x0 =", 12);
        sb(b, "        }\n        if (v2 < %lldll && c_ + 1 < %lld) {\n            const int64_t %s = c_ + 1;\n", (long long)c->Sk, n, cv);
        value(b, k, k->at[1 + o], "x1 =", 12);
        sb(b, "        }\n    }\n");
    }
    sb(b, "    d_[f] = %s(x0, x1);\n}\n", fpk);
}

/* the bf16 forward on rounded keys (c->pre): k<i>_p writes k and v once as bf16 rows (fwd_prep), and a block walks them through
   a ring of NS key tiles in shared memory filled by cp.async NS - 1 tiles ahead (one barrier a tile, no registers holding a
   prefetch); the scores' scale folded into the exponent's FMA (the max on the raw scores) */
static void emit_fwd2(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    const int NO = c->Dvp / 8, NT = 32 * c->NW, NS = c->NS, CQ = c->Dp / 8, CG = c->Dvp / 8;
    const int64_t Skp = (c->Sk + 63) / 64 * 64;
    const double sc2 = 1 / sqrt((double)c->D) * 1.4426950408889634;
    const char *mb = getenv("NWC_ATTN_MINB");
    hdr_minb = mb && atoi(mb) > 1 ? atoi(mb) : 1;
    b3_scale_fn(b);   /* (FA_CP) */
    header(b, p, ki, NT);
    hdr_minb = 1;
    const int KB = 64 * c->KS * 2, VB = 64 * c->VS * 2, SB = KB + VB;   /* (a slot: k then v) */
    sb(b, "    const int64_t v0 = blockIdx.x / %lldll, i0 = blockIdx.x %% %lldll * %d;\n", (long long)c->nqt, (long long)c->nqt, c->QT);
    sb(b, "    uint16_t *const qs = fa_sm + %d;\n", (NS - 1) * SB / 2);
    sb(b, "    const uint32_t kb_ = (uint32_t)__cvta_generic_to_shared(fa_sm), vb_ = kb_ + %du, qa = kb_ + %du;\n", KB, (NS - 1) * SB);
    sb(b, "    const uint16_t *const kg = (const uint16_t *)b%d + v0 * %lldll, *const vg = (const uint16_t *)b%d + %lldll + v0 * %lldll;\n", k->part - 1,
       (long long)(Skp * c->Dp), k->part - 1, (long long)(c->B * Skp * c->Dp), (long long)(Skp * c->Dvp));
    key_range(b, c, "i0", 4);
    sb(b, "#define FA_ISSUE(s_, j_) { \\\n");
    sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(kb_ + (uint32_t)(s_) * %du + (uint32_t)((e / %d * %d + e %% %d * 8) * 2), kg + ((j_) + e / %d) * %d + e %% %d * 8); \\\n",
       64 * CQ, NT, SB, CQ, c->KS, CQ, CQ, c->Dp, CQ);
    sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(vb_ + (uint32_t)(s_) * %du + (uint32_t)((e / %d * %d + e %% %d * 8) * 2), vg + ((j_) + e / %d) * %d + e %% %d * 8); }\n",
       64 * CG, NT, SB, CG, c->VS, CG, CG, c->Dvp, CG);
    for (int st = 0; st < NS - 1; st++)
        sb(b, "    if (jlo + %d < jhi) FA_ISSUE(%d, jlo + %d);\n    asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n", 64 * st, st, 64 * st);
    stager(b, k, k->at[0], "qs", c->QS, c->Dp, c->D, "i0", c->Sq, "v1", "v3", 4, c->QT, NT);
    sb(b, "    __syncthreads();\n");
    a_frags(b, "qf", "qa", "w * 16", c->QS, c->Dp, 4);
    zero_acc(b, "o", NO, 4);
    sb(b, "    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;\n    int sl_ = 0;\n");
    sb(b, "    for (int64_t j0 = jlo; j0 < jhi; j0 += 64) {\n");
    sb(b, "        asm volatile(\"cp.async.wait_group %d;\" ::: \"memory\");\n        __syncthreads();\n", NS - 2);
    sb(b, "        { const int64_t jn = j0 + %d; int sn = sl_ + %d; if (sn >= %d) sn -= %d; if (jn < jhi) FA_ISSUE(sn, jn); }\n", 64 * (NS - 1), NS - 1, NS, NS);
    sb(b, "        asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n");
    sb(b, "        const uint32_t ka = kb_ + (uint32_t)sl_ * %du, va = vb_ + (uint32_t)sl_ * %du;\n        if (++sl_ == %d) sl_ = 0;\n", SB, SB, NS);
    s_tile(b, "s", "qf", "ka", c->KS, c->Dp);
    /* the scores stay raw (the max on them; sc2 > 0); a tile past the keys' end, causal, window or mask: hidden ones -1e30,
       an added mask in raw units (mv log2 e / sc2) */
    const int fast = !c->causal && !c->win && k->at[3] < 0;
    if (fast) sb(b, "        if (j0 + 64 > %lldll) {\n", (long long)c->Sk);
    else sb(b, "        {\n");
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) {
            sb(b, "            {\n                const int64_t v1 = i0 + w * 16 + g + %d, v2 = j0 + %d + 2 * t;\n                float x = s%d_%d;\n                if (", (e >> 1) * 8,
               n * 8 + (e & 1), n, e);
            vis(b, c, "v1", "v2");
            sb(b, ") {\n");
            if (k->at[3] >= 0) {
                sb(b, "                    float mv;\n");
                value(b, k, k->at[3], "mv =", 20);
                sb(b, "                    x = fmaxf(x + mv * %af, -1e30f);\n", 1.4426950408889634 / sc2);
            }
            sb(b, "                } else x = -1e30f;\n                s%d_%d = x;\n            }\n", n, e);
        }
    sb(b, "        }\n");
    sb(b, "        float x0 = s0_0, x1 = s0_2;\n");
    for (int n = 0; n < 8; n++) sb(b, "        x0 = fmaxf(x0, fmaxf(s%d_0, s%d_1)), x1 = fmaxf(x1, fmaxf(s%d_2, s%d_3));\n", n, n, n, n);
    sb(b, "        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));\n");
    sb(b, "        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));\n");
    sb(b, "        x0 = fmaxf(m0, x0), x1 = fmaxf(m1, x1);\n");
    sb(b, "        const float z0 = x0 > -1e29f ? x0 * %af : 0.f, z1 = x1 > -1e29f ? x1 * %af : 0.f;\n", sc2, sc2);
    sb(b, "        const float c0 = fa_ex2(fmaf(m0, %af, -z0)), c1 = fa_ex2(fmaf(m1, %af, -z1));\n", sc2, sc2);
    sb(b, "        m0 = x0, m1 = x1, l0 *= c0, l1 *= c1;\n");
    for (int n = 0; n < 8; n++) {
        sb(b, "        s%d_0 = fa_ex2(fmaf(s%d_0, %af, -z0)), s%d_1 = fa_ex2(fmaf(s%d_1, %af, -z0)), s%d_2 = fa_ex2(fmaf(s%d_2, %af, -z1)), s%d_3 = fa_ex2(fmaf(s%d_3, %af, -z1));\n",
           n, n, sc2, n, n, sc2, n, n, sc2, n, n, sc2);
        sb(b, "        l0 += s%d_0 + s%d_1, l1 += s%d_2 + s%d_3;\n", n, n, n, n);
    }
    for (int n = 0; n < NO; n++) sb(b, "        o%d_0 *= c0, o%d_1 *= c0, o%d_2 *= c1, o%d_3 *= c1;\n", n, n, n, n);
    s_to_a(b, "s", "pa");
    pv_tile(b, "o", "pa", "va", c->VS, NO);
    sb(b, "    }\n#undef FA_ISSUE\n");
    sb(b, "    asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n");
    sb(b, "    l0 += __shfl_xor_sync(0xffffffffu, l0, 1), l1 += __shfl_xor_sync(0xffffffffu, l1, 1);\n");
    sb(b, "    l0 += __shfl_xor_sync(0xffffffffu, l0, 2), l1 += __shfl_xor_sync(0xffffffffu, l1, 2);\n");
    sb(b, "    const float r0 = l0 > 0.f ? 1.f / l0 : 0.f, r1 = l1 > 0.f ? 1.f / l1 : 0.f;\n");
    sb(b, "    const int64_t ia = i0 + w * 16 + g;\n    float *const y = b%d + v0 * %lldll;\n", k->out, (long long)(c->Sq * (c->Dv + 1)));
    store_acc(b, "o", NO, "y", "ia", c->Dv + 1, c->Sq, c->Dv, "r0", "r1");
    sb(b, "    if (t == 0) {\n");
    sb(b, "        if (ia < %lldll) y[ia * %lldll + %lld] = l0 > 0.f ? (m0 * %af + log2f(l0)) * 0.693147181f : nwc_float(0xff800000u);\n", (long long)c->Sq,
       (long long)(c->Dv + 1), (long long)c->Dv, sc2);
    sb(b, "        if (ia + 8 < %lldll) y[(ia + 8) * %lldll + %lld] = l1 > 0.f ? (m1 * %af + log2f(l1)) * 0.693147181f : nwc_float(0xff800000u);\n    }\n}\n",
       (long long)c->Sq, (long long)(c->Dv + 1), (long long)c->Dv, sc2);
    fwd_prep(b, p, ki, c);
}

/* backward: stage a query tile i0 (q, dO) and its rows' base-2 log-sum-exp (1e30 for a row with every key hidden) and
   rowsum(dO o) (two threads a row) */
static void bwd_qtile(sbuf *b, const kern *k, const aplan *c, int ind)
{
    stage(b, k, k->at[0], "qs", c->QS, c->Dp, c->D, "i0", c->Sq, "v1", "v3", ind);
    stage(b, k, k->at[6], "gs", c->VS, c->Dvp, c->Dv, "i0", c->Sq, "v1", "v4", ind);
    sb(b, "%*s{\n%*s    const int r = threadIdx.x >> 1;\n%*s    const int64_t v1 = i0 + r;\n%*s    float ls = 1e30f, ds = 0.f;\n", ind, "", ind, "", ind, "",
       ind, "");
    sb(b, "%*s    if (v1 < %lldll) {\n", ind, "", (long long)c->Sq);
    /* (unrolled, the loads first) */
    const int U = (int)(c->Dv + 1) / 2;
    for (int u = 0; u < U; u++) {
        sb(b, "%*s        float rx%d = 0.f, ry%d = 0.f;\n%*s        {\n%*s            const int64_t v4 = (threadIdx.x & 1) + %d;\n", ind, "", u, u, ind, "",
           ind, "", 2 * u);
        if (2 * u + 1 >= c->Dv) sb(b, "%*s            if (v4 < %lldll) {\n", ind, "", (long long)c->Dv);
        char d[32];
        snprintf(d, sizeof d, "rx%d =", u);
        value(b, k, k->at[6], d, ind + 12);
        snprintf(d, sizeof d, "ry%d =", u);
        value(b, k, k->at[4], d, ind + 12);
        if (2 * u + 1 >= c->Dv) sb(b, "%*s            }\n", ind, "");
        sb(b, "%*s        }\n", ind, "");
    }
    for (int u = 0; u < U; u++) sb(b, "%*s        ds += rx%d * ry%d;\n", ind, "", u, u);
    sb(b, "%*s        float lse;\n", ind, "");
    value(b, k, k->at[5], "lse =", ind + 8);
    sb(b, "%*s        if (lse > -1e30f) ls = lse * 1.44269504f;\n%*s    }\n", ind, "", ind, "");
    sb(b, "%*s    ds += __shfl_xor_sync(0xffffffffu, ds, 1);\n", ind, "");
    sb(b, "%*s    if (!(threadIdx.x & 1)) lse2[r] = ls, dsum[r] = ds;\n%*s}\n", ind, "", ind, "");
}

/* bwd_qtile with rowsum(dO o) an input (at[7]): a query's log-sum-exp in base 2 (threads 0..63) and its rowsum (64..127);
   past the queries 1e30 (P 0) and 0 */
/* fixed point (fa2 3): a query's dq scale tp / bd from its bound bd (graph.c nwc_attn_bwd), capped, so a tiny bound is no
   overflow (k<i>_f divides by the same). The bound takes sum_j P_ij <= 1, true only of an lse from the backward's own
   scores: the forward's (an fp8 forward's e4m3 q and k, a differently rounded operand) can put sum P above it. So a key
   block's partial may be 2^10 times its share of the bound (b3_lim: the partials' limit, 2^62 over the key blocks rounded
   up to a power of 2, so their sum never wraps; tp = lim 2^-10), and one past the limit flags its row (NaN). (At 13829 keys, 64 a block: tp 2^44, the rounding 2^-36 bd, far under bf16's.) */
#define ATTN_DQS "(bd_ > 0.f ? fminf(tp / bd_, 0x1p100f) : 0.f)"
static double b3_lim(const aplan *c)
{
    const int64_t nb = (c->Sk + c->BK - 1) / c->BK;
    double l = 0x1p62;
    for (int64_t n = 1; n < nb; n *= 2) l /= 2;
    return l;
}
static void bwd_qtile2(sbuf *b, const kern *k, const aplan *c, int ind)
{
    stage(b, k, k->at[0], "qs", c->QS, c->Dp, c->D, "i0", c->Sq, "v1", "v3", ind);
    stage(b, k, k->at[6], "gs", c->VS, c->Dvp, c->Dv, "i0", c->Sq, "v1", "v4", ind);
    sb(b, "%*s{\n%*s    const int r = threadIdx.x & 63;\n%*s    const int64_t v1 = i0 + r;\n%*s    float x = threadIdx.x < 64 ? 1e30f : 0.f;\n", ind, "",
       ind, "", ind, "", ind, "");
    sb(b, "%*s    if (v1 < %lldll) {\n%*s        if (threadIdx.x < 64) {\n%*s            float lse;\n", ind, "", (long long)c->Sq, ind, "", ind, "");
    value(b, k, k->at[5], "lse =", ind + 12);
    sb(b, "%*s            if (lse > -1e30f) x = lse * 1.44269504f;\n%*s        } else {\n", ind, "", ind, "");
    value(b, k, k->at[7], "x =", ind + 12);
    sb(b, "%*s        }\n%*s    }\n%*s    (threadIdx.x < 64 ? lse2 : dsum)[r] = x;\n%*s}\n", ind, "", ind, "", ind, "", ind, "");
}

/* the backward's query blocks (after the B nkt key blocks): a 64-query tile's dq over the key tiles it sees */
static void bwd_qblocks(sbuf *b, const kern *k, const aplan *c)
{
    const int NQ = c->Dp / 8;
    const double sc = 1 / sqrt((double)c->D);
    const long long W = (long long)(c->Sq * c->D + c->Sk * c->D + c->Sk * c->Dv);
    sb(b, "    const int64_t bq = blockIdx.x - %lldll, v0 = bq / %lldll, i0 = bq %% %lldll * 64;\n", (long long)(c->B * c->nkt), (long long)c->nqt,
       (long long)c->nqt);
    if (c->fa2) bwd_qtile2(b, k, c, 4);
    else bwd_qtile(b, k, c, 4);
    sb(b, "    __syncthreads();\n");
    a_frags(b, "qf", "qa", "w * 16", c->QS, c->Dp, 4);
    a_frags(b, "gf", "ga", "w * 16", c->VS, c->Dvp, 4);
    sb(b, "    const float L0 = lse2[w * 16 + g], L1 = lse2[w * 16 + g + 8], D0 = dsum[w * 16 + g], D1 = dsum[w * 16 + g + 8];\n");
    zero_acc(b, "dq", NQ, 4);
    key_range(b, c, "i0", 4);
    sb(b, "    for (int64_t j0 = jlo; j0 < jhi; j0 += 64) {\n        __syncthreads();\n");
    stage(b, k, k->at[1], "ks", c->KS, c->Dp, c->D, "j0", c->Sk, "v2", "v3", 8);
    stage(b, k, k->at[2], "vs", c->VS, c->Dvp, c->Dv, "j0", c->Sk, "v2", "v4", 8);
    sb(b, "        __syncthreads();\n");
    s_tile(b, "s", "qf", "ka", c->KS, c->Dp);
    s_mask(b, k, c, "i0 + w * 16", "j0", 0);
    for (int n = 0; n < 8; n++)
        sb(b, "        s%d_0 = fa_ex2(s%d_0 - L0), s%d_1 = fa_ex2(s%d_1 - L0), s%d_2 = fa_ex2(s%d_2 - L1), s%d_3 = fa_ex2(s%d_3 - L1);\n", n, n, n, n, n, n, n, n);
    s_tile(b, "dp", "gf", "va", c->VS, c->Dvp);
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) sb(b, "        dp%d_%d = s%d_%d * (dp%d_%d - %s) * %af;\n", n, e, n, e, n, e, e >> 1 ? "D1" : "D0", sc);
    s_to_a(b, "dp", "da");
    pv_tile(b, "dq", "da", "ka", c->KS, NQ);
    sb(b, "    }\n");
    sb(b, "    const int64_t ia = i0 + w * 16 + g;\n    float *const dq = out + v0 * %lldll;\n", W);
    store_acc(b, "dq", NQ, "dq", "ia", c->D, c->Sq, c->D, "1.f", "1.f");
}

static void emit_bwd(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    const int NO = c->Dvp / 8, NQ = c->Dp / 8;
    const double sc = 1 / sqrt((double)c->D);
    const long long W = (long long)(c->Sq * c->D + c->Sk * c->D + c->Sk * c->Dv);
    header(b, p, ki, 128);
    sb(b, "    uint16_t *const qs = fa_sm, *const gs = qs + %d, *const ks = gs + %d, *const vs = ks + %d;\n", 64 * c->QS, 64 * c->VS, 64 * c->KS);
    sb(b, "    float *const lse2 = (float *)(vs + %d), *const dsum = lse2 + 64;\n", 64 * c->VS);
    sb(b, "    const uint32_t qa = (uint32_t)__cvta_generic_to_shared(qs), ga = qa + %du, ka = ga + %du, va = ka + %du;\n", 128 * c->QS, 128 * c->VS,
       128 * c->KS);
    sb(b, "    float *const out = b%d;\n", k->out);
    /* ---- key blocks ---- */
    sb(b, "    if (blockIdx.x < %lldu) {\n", (long long)(c->B * c->nkt));
    sb(b, "    const int64_t v0 = blockIdx.x / %lldll, j0 = blockIdx.x %% %lldll * 64;\n", (long long)c->nkt, (long long)c->nkt);
    stage(b, k, k->at[1], "ks", c->KS, c->Dp, c->D, "j0", c->Sk, "v2", "v3", 4);
    stage(b, k, k->at[2], "vs", c->VS, c->Dvp, c->Dv, "j0", c->Sk, "v2", "v4", 4);
    sb(b, "    __syncthreads();\n");
    a_frags(b, "kf", "ka", "w * 16", c->KS, c->Dp, 4);
    a_frags(b, "vf", "va", "w * 16", c->VS, c->Dvp, 4);
    zero_acc(b, "dv", NO, 4);
    zero_acc(b, "dk", NQ, 4);
    query_range(b, c, "j0", 4);
    sb(b, "    for (int64_t i0 = ilo; i0 < ihi; i0 += 64) {\n        __syncthreads();\n");
    bwd_qtile(b, k, c, 8);
    sb(b, "        __syncthreads();\n");
    s_tile(b, "s", "kf", "qa", c->QS, c->Dp);
    s_mask(b, k, c, "j0 + w * 16", "i0", 1);
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) sb(b, "        s%d_%d = fa_ex2(s%d_%d - lse2[%d + 2 * t]);\n", n, e, n, e, n * 8 + (e & 1));
    s_to_a(b, "s", "pa");
    pv_tile(b, "dv", "pa", "ga", c->VS, NO);
    s_tile(b, "dp", "vf", "ga", c->VS, c->Dvp);
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) sb(b, "        dp%d_%d = s%d_%d * (dp%d_%d - dsum[%d + 2 * t]) * %af;\n", n, e, n, e, n, e, n * 8 + (e & 1), sc);
    s_to_a(b, "dp", "da");
    pv_tile(b, "dk", "da", "qa", c->QS, NQ);
    sb(b, "    }\n");
    sb(b, "    const int64_t ja = j0 + w * 16 + g;\n");
    sb(b, "    float *const dk = out + v0 * %lldll + %lldll, *const dv = dk + %lldll;\n", W, (long long)(c->Sq * c->D), (long long)(c->Sk * c->D));
    store_acc(b, "dk", NQ, "dk", "ja", c->D, c->Sk, c->D, "1.f", "1.f");
    store_acc(b, "dv", NO, "dv", "ja", c->Dv, c->Sk, c->Dv, "1.f", "1.f");
    sb(b, "    } else {\n");
    bwd_qblocks(b, k, c);
    sb(b, "    }\n}\n");
}

/* the backward with rowsum(dO o) an input (nwc_attn_fa2): a key block a key tile of 64 (a warp 16 keys), walking the query
   tiles that see it: S = K Q^T, P, dV += P dO, dP = V dO^T, dS = P (dP - D), dK += dS Q; then the query blocks' dq
   (bwd_qblocks). fa2 2 (atomic): key blocks only, adding dQ = dS^T K of the tile's queries (a warp 16 of them, dS through
   shared memory) to the output by float atomics, the output zeroed before it (nwc_attn_zero) */
static void emit_bwd2(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    const int NO = c->Dvp / 8, NQ = c->Dp / 8;
    const double sc = 1 / sqrt((double)c->D);
    const long long W = (long long)(c->Sq * c->D + c->Sk * c->D + c->Sk * c->Dv);
    header(b, p, ki, 128);
    sb(b, "    uint16_t *const qs = fa_sm, *const gs = qs + %d, *const ks = gs + %d, *const vs = ks + %d;\n", 64 * c->QS, 64 * c->VS, 64 * c->KS);
    sb(b, "    float *const lse2 = (float *)(vs + %d), *const dsum = lse2 + 64;\n    uint16_t *const dss = (uint16_t *)(dsum + 64);\n", 64 * c->VS);
    sb(b, "    const uint32_t qa = (uint32_t)__cvta_generic_to_shared(qs), ga = qa + %du, ka = ga + %du, va = ka + %du;\n", 128 * c->QS, 128 * c->VS,
       128 * c->KS);
    sb(b, "    const uint32_t dsa_ = (uint32_t)__cvta_generic_to_shared(dss);\n");
    sb(b, "    float *const out = b%d;\n", k->out);
    const int at = c->fa2 == 2;
    if (!at) sb(b, "    if (blockIdx.x < %lldu) {\n", (long long)(c->B * c->nkt));
    sb(b, "    const int64_t v0 = blockIdx.x / %lldll, j0 = blockIdx.x %% %lldll * 64;\n", (long long)c->nkt, (long long)c->nkt);
    sb(b, "    float *const dqp = out + v0 * %lldll;\n", W);
    stage(b, k, k->at[1], "ks", c->KS, c->Dp, c->D, "j0", c->Sk, "v2", "v3", 4);
    stage(b, k, k->at[2], "vs", c->VS, c->Dvp, c->Dv, "j0", c->Sk, "v2", "v4", 4);
    sb(b, "    __syncthreads();\n");
    a_frags(b, "kf", "ka", "w * 16", c->KS, c->Dp, 4);
    a_frags(b, "vf", "va", "w * 16", c->VS, c->Dvp, 4);
    zero_acc(b, "dv", NO, 4);
    zero_acc(b, "dk", NQ, 4);
    query_range(b, c, "j0", 4);
    sb(b, "    for (int64_t i0 = ilo; i0 < ihi; i0 += 64) {\n        __syncthreads();\n");
    bwd_qtile2(b, k, c, 8);
    sb(b, "        __syncthreads();\n");
    s_tile(b, "s", "kf", "qa", c->QS, c->Dp);
    s_mask(b, k, c, "j0 + w * 16", "i0", 1);
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) sb(b, "        s%d_%d = fa_ex2(s%d_%d - lse2[%d + 2 * t]);\n", n, e, n, e, n * 8 + (e & 1));
    s_to_a(b, "s", "pa");
    pv_tile(b, "dv", "pa", "ga", c->VS, NO);
    s_tile(b, "dp", "vf", "ga", c->VS, c->Dvp);
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) sb(b, "        dp%d_%d = s%d_%d * (dp%d_%d - dsum[%d + 2 * t]) * %af;\n", n, e, n, e, n, e, n * 8 + (e & 1), sc);
    s_to_a(b, "dp", "da");
    pv_tile(b, "dk", "da", "qa", c->QS, NQ);
    if (!at) goto kend;
    /* dS (keys x queries, 72 apart) into shared memory; a warp's 16 queries of it as transposed A fragments */
    for (int kk = 0; kk < 4; kk++)
        sb(b, "        *(uint32_t *)(dss + (w * 16 + g) * 72 + %d + 2 * t) = da%d_0, *(uint32_t *)(dss + (w * 16 + g + 8) * 72 + %d + 2 * t) = da%d_1, "
              "*(uint32_t *)(dss + (w * 16 + g) * 72 + %d + 2 * t) = da%d_2, *(uint32_t *)(dss + (w * 16 + g + 8) * 72 + %d + 2 * t) = da%d_3;\n",
           16 * kk, kk, 16 * kk, kk, 16 * kk + 8, kk, 16 * kk + 8, kk);
    sb(b, "        __syncthreads();\n");
    for (int kk = 0; kk < 4; kk++)
        sb(b, "        uint32_t ta%d_0, ta%d_1, ta%d_2, ta%d_3;\n        FA_LDM4T(ta%d_0, ta%d_1, ta%d_2, ta%d_3, dsa_ + (uint32_t)(((%d + (l >> 4) * 8 + (l & 7)) * 72 + "
              "w * 16 + (l >> 3 & 1) * 8) * 2));\n",
           kk, kk, kk, kk, kk, kk, kk, kk, 16 * kk);
    for (int n = 0; n < NQ; n++) sb(b, "        float dq%d_0 = 0.f, dq%d_1 = 0.f, dq%d_2 = 0.f, dq%d_3 = 0.f;\n", n, n, n, n);
    pv_tile(b, "dq", "ta", "ka", c->KS, NQ);
    sb(b, "        {\n            const int64_t ia = i0 + w * 16 + g;\n");
    sb(b, "            float *const d0 = dqp + ia * %lldll, *const d1 = d0 + %lldll;\n", (long long)c->D, 8 * (long long)c->D);
    for (int n = 0; n < NQ; n++)
        for (int e = 0; e < 4; e++) {
            const int col = n * 8 + (e & 1);
            sb(b, "            if (ia + %d < %lldll", (e >> 1) * 8, (long long)c->Sq);
            if (col + 7 >= c->D) sb(b, " && %d + 2 * t < %lld", col, (long long)c->D);
            sb(b, ") atomicAdd(d%d + %d + 2 * t, dq%d_%d);\n", e >> 1, col, n, e);
        }
    sb(b, "        }\n");
kend:
    sb(b, "    }\n");
    sb(b, "    const int64_t ja = j0 + w * 16 + g;\n");
    sb(b, "    float *const dk = out + v0 * %lldll + %lldll, *const dv = dk + %lldll;\n", W, (long long)(c->Sq * c->D), (long long)(c->Sk * c->D));
    store_acc(b, "dk", NQ, "dk", "ja", c->D, c->Sk, c->D, "1.f", "1.f");
    store_acc(b, "dv", NO, "dv", "ja", c->Dv, c->Sk, c->Dv, "1.f", "1.f");
    if (at) sb(b, "}\n");
    else {
        sb(b, "    } else {\n");
        bwd_qblocks(b, k, c);
        sb(b, "    }\n}\n");
    }
}

/* fp8: the block scale of xq0..7 and the 3 lanes beside (their largest magnitude): qe, the multiplier m */
static void f8_quant(sbuf *b, int ind)
{
    sb(b, "%*suint32_t am = nwc_bits(fmaxf(fmaxf(fmaxf(fabsf(xq0), fabsf(xq1)), fmaxf(fabsf(xq2), fabsf(xq3))), "
          "fmaxf(fmaxf(fabsf(xq4), fabsf(xq5)), fmaxf(fabsf(xq6), fabsf(xq7)))));\n", ind, "");
    sb(b, "%*s{ uint32_t o = __shfl_xor_sync(0xffffffffu, am, 1); am = o > am ? o : am; o = __shfl_xor_sync(0xffffffffu, am, 2); am = o > am ? o : am; }\n",
       ind, "");
    sb(b, "%*sconst int qe = nwc_mx_e(am, 0);\n%*sconst float m = nwc_float((uint32_t)(127 - qe) << 23);\n", ind, "", ind, "");
}

/* fp8: rows row0 + r (r < NR; past lim or n: zero) of an operand's D columns into e4m3 rows of the shared bytes at dst (KB
   apart) with a ue8m0 scale per row and 32 columns into sc[r KC + block]: a thread 8 columns, the 4 lanes of a block
   shuffling their largest magnitude; row variable rv, column variable cv */
static void f8_rows(sbuf *b, const kern *k, const aplan *c, int root, const char *dst, const char *sc, int NR, const char *row0, const char *lim,
                    int64_t n, const char *rv, const char *cv, int ind)
{
    const int D16 = rup((int)c->D, 16);
    sb(b, "%*sfor (int e = threadIdx.x; e < %d; e += %d) {\n", ind, "", NR * c->KC * 4, 32 * c->NW);
    sb(b, "%*s    const int r = e / %d, gq = e %% %d, d0 = gq * 8;\n", ind, "", c->KC * 4, c->KC * 4);
    sb(b, "%*s    const int64_t %s = %s + r;\n%*s    float xq0 = 0.f, xq1 = 0.f, xq2 = 0.f, xq3 = 0.f, xq4 = 0.f, xq5 = 0.f, xq6 = 0.f, xq7 = 0.f;\n", ind, "", rv, row0, ind, "");
    sb(b, "%*s    if (r < %s && %s < %lldll) {\n", ind, "", lim, rv, (long long)n);
    for (int j = 0; j < 8; j++) {
        char dst2[16];
        snprintf(dst2, sizeof dst2, "xq%d =", j);
        sb(b, "%*s        if (d0 + %d < %lld) {\n%*s            const int64_t %s = d0 + %d;\n", ind, "", j, (long long)c->D, ind, "", cv, j);
        value(b, k, root, dst2, ind + 12);
        sb(b, "%*s        }\n", ind, "");
    }
    sb(b, "%*s    }\n", ind, "");
    f8_quant(b, ind + 4);
    sb(b, "%*s    if (d0 < %d) *(uint2 *)(%s + r * %d + d0) = make_uint2(fa_e4(xq0 * m, xq1 * m) | fa_e4(xq2 * m, xq3 * m) << 16, "
          "fa_e4(xq4 * m, xq5 * m) | fa_e4(xq6 * m, xq7 * m) << 16);\n", ind, "", D16, dst, c->KB);
    sb(b, "%*s    if (!(gq & 3)) %s[r * %d + (gq >> 2)] = (uint8_t)(qe + 127);\n%*s}\n", ind, "", sc, c->KC, ind, "");
}

/* fp8: v's keys row0 + r (r < NR; past lim or Sk: zero) transposed into the shared v^T rows (a column of v a row, VB bytes
   apart), in 32-key blocks with a ue8m0 scale each (vsc[col (NR / 32) + block]). Within a block key 8 n + 2 t + e lies at
   byte (n >> 1) 16 + 4 t + (n & 1) 2 + e: the order the S accumulators give P's A fragments in. A thread 8 keys of a column. */
static void f8_vt(sbuf *b, const kern *k, const aplan *c, int NR, const char *row0, const char *lim, int ind)
{
    sb(b, "%*sfor (int e = threadIdx.x; e < %d; e += %d) {\n", ind, "", c->Dvp * NR / 8, 32 * c->NW);
    sb(b, "%*s    const int kq = e & 3, col = (e >> 2) %% %d, kch = (e >> 2) / %d, r0 = kch * 32 + kq * 8;\n", ind, "", c->Dvp, c->Dvp);
    sb(b, "%*s    float xq0 = 0.f, xq1 = 0.f, xq2 = 0.f, xq3 = 0.f, xq4 = 0.f, xq5 = 0.f, xq6 = 0.f, xq7 = 0.f;\n%*s    if (col < %lld) {\n", ind, "", ind, "", (long long)c->Dv);
    for (int j = 0; j < 8; j++) {
        char dst2[16];
        snprintf(dst2, sizeof dst2, "xq%d =", j);
        sb(b, "%*s        if (r0 + %d < %s && %s + r0 + %d < %lldll) {\n", ind, "", j, lim, row0, j, (long long)c->Sk);
        sb(b, "%*s            const int64_t v2 = %s + r0 + %d, v4 = col;\n", ind, "", row0, j);
        value(b, k, k->at[2], dst2, ind + 12);
        sb(b, "%*s        }\n", ind, "");
    }
    sb(b, "%*s    }\n", ind, "");
    f8_quant(b, ind + 4);
    sb(b, "%*s    uint8_t *const d = vt + col * %d + kch * 32 + (kq >> 1) * 16 + (kq & 1) * 2;\n", ind, "", c->VB);
    for (int j = 0; j < 8; j += 2) sb(b, "%*s    *(uint16_t *)(d + %d) = (uint16_t)fa_e4(xq%d * m, xq%d * m);\n", ind, "", 2 * j, j, j + 1);
    sb(b, "%*s    if (!kq) vsc[col * %d + kch] = (uint8_t)(qe + 127);\n%*s}\n", ind, "", NR / 32, ind, "");
}

/* fp8 forward. A block: batch entry v0, G query tiles qlo.. of QT (a warp 16 queries). Keys staged as e4m3 rows with a scale
   per 32 columns (k) and transposed with a scale per 32 keys (v): resident (every key the block's tiles see, once) or a
   64-key tile at a time. Per query tile q is staged likewise, then per 64 keys S = q k^T (m16n8k32 block-scaled, the
   blocks' scales as the mma's), the online softmax, P x 256 to e4m3 straight from the accumulators (scale 2^-8), o += P v. */
static void emit_fwd8(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    const int NO = c->Dvp / 8, KC = c->KC, KB = c->KB;
    header(b, p, ki, 32 * c->NW);
    sb(b, "    const int64_t v0 = blockIdx.x / %d, qlo = blockIdx.x %% %d * %lldll;\n", c->NG, c->NG, (long long)c->G * c->QT);
    sb(b, "    const int64_t qhi = qlo + %lldll < %lldll ? qlo + %lldll : %lldll;\n", (long long)c->G * c->QT, (long long)c->Sq, (long long)c->G * c->QT,
       (long long)c->Sq);
    sb(b, "    uint8_t *const ks = (uint8_t *)fa_sm, *const ksc = ks + %zu, *const vt = ks + %zu, *const vsc = ks + %zu, *const qs = ks + %zu, "
          "*const qsc = ks + %zu;\n", c->oksc, c->ovt, c->ovsc, c->oqs, c->oqsc);
    sb(b, "    const uint32_t ka = (uint32_t)__cvta_generic_to_shared(ks), va = ka + %zuu, qa = ka + %zuu;\n", c->ovt, c->oqs);
    sb(b, "    float *const y = b%d + v0 * %lldll;\n", k->out, (long long)(c->Sq * (c->Dv + 1)));
    sb(b, "    int64_t ulo = 0;\n");
    if (c->res) {   /* the keys of the block's tiles: from the first one's lowest to the last one's highest */
        sb(b, "    int64_t uhi;\n    {\n");
        key_range(b, c, "qlo", 8);
        sb(b, "        ulo = jlo;\n    }\n    {\n        const int64_t ql = qlo + (qhi - 1 - qlo) / %d * %d;\n", c->QT, c->QT);
        key_range(b, c, "ql", 8);
        sb(b, "        uhi = jhi;\n    }\n    {\n        const int nk = (int)(uhi - ulo);\n");
        f8_rows(b, k, c, k->at[1], "ks", "ksc", c->KR, "ulo", "nk", c->Sk, "v2", "v3", 8);
        f8_vt(b, k, c, c->KR, "ulo", "nk", 8);
        sb(b, "    }\n");
    }
    sb(b, "    for (int64_t i0 = qlo; i0 < qhi; i0 += %d) {\n        __syncthreads();\n", c->QT);
    char qt[16];
    snprintf(qt, sizeof qt, "%d", c->QT);
    f8_rows(b, k, c, k->at[0], "qs", "qsc", c->QT, "i0", qt, c->Sq, "v1", "v3", 8);
    sb(b, "        __syncthreads();\n");
    for (int kc = 0; kc < KC; kc++) {
        sb(b, "        uint32_t qf%d_0, qf%d_1, qf%d_2 = 0u, qf%d_3 = 0u;\n", kc, kc, kc, kc);
        if (c->half && kc == KC - 1)
            sb(b, "        FA_LDM2(qf%d_0, qf%d_1, qa + (uint32_t)((w * 16 + (l & 15)) * %d + %d));\n", kc, kc, KB, kc * 32);
        else
            sb(b, "        FA_LDM4(qf%d_0, qf%d_1, qf%d_2, qf%d_3, qa + (uint32_t)((w * 16 + (l & 15)) * %d + %d + (l >> 4) * 16));\n", kc, kc, kc, kc, KB,
               kc * 32);
        sb(b, "        const uint32_t sa%d = t == 0 ? qsc[(w * 16 + g) * %d + %d] : t == 1 ? qsc[(w * 16 + g + 8) * %d + %d] : 0u;\n", kc, KC, kc, KC, kc);
    }
    zero_acc(b, "o", NO, 8);
    sb(b, "        float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;\n");
    key_range(b, c, "i0", 8);
    sb(b, "        for (int64_t j0 = jlo; j0 < jhi; j0 += 64) {\n");
    if (!c->res) {
        sb(b, "            __syncthreads();\n");
        f8_rows(b, k, c, k->at[1], "ks", "ksc", 64, "j0", "64", c->Sk, "v2", "v3", 12);
        f8_vt(b, k, c, 64, "j0", "64", 12);
        sb(b, "            __syncthreads();\n");
    }
    sb(b, c->res ? "            const int jr = (int)(j0 - ulo);\n" : "            const int jr = 0;\n");
    /* S = q k^T */
    for (int n = 0; n < 8; n++) sb(b, "            float s%d_0 = 0.f, s%d_1 = 0.f, s%d_2 = 0.f, s%d_3 = 0.f;\n", n, n, n, n);
    for (int kc = 0; kc < KC; kc++)
        for (int n = 0; n < 8; n += 2) {
            sb(b, "            { uint32_t b0, b1 = 0u, b2, b3 = 0u;\n");
            sb(b, "              const uint32_t kb0 = ksc[(jr + %d + g) * %d + %d], kb1 = ksc[(jr + %d + g) * %d + %d];\n", n * 8, KC, kc, n * 8 + 8, KC, kc);
            if (c->half && kc == KC - 1)
                sb(b, "              FA_LDM2(b0, b2, ka + (uint32_t)((jr + %d + (l & 7) + (l >> 3 & 1) * 8) * %d + %d));\n", n * 8, KB, kc * 32);
            else
                sb(b, "              FA_LDM4(b0, b1, b2, b3, ka + (uint32_t)((jr + %d + (l & 7) + (l >> 4) * 8) * %d + %d + (l >> 3 & 1) * 16));\n", n * 8, KB,
                   kc * 32);
            sb(b, "              FA_MX8(s%d_0, s%d_1, s%d_2, s%d_3, qf%d_0, qf%d_1, qf%d_2, qf%d_3, b0, b1, sa%d, kb0);\n", n, n, n, n, kc, kc, kc, kc, kc);
            sb(b, "              FA_MX8(s%d_0, s%d_1, s%d_2, s%d_3, qf%d_0, qf%d_1, qf%d_2, qf%d_3, b2, b3, sa%d, kb1); }\n", n + 1, n + 1, n + 1, n + 1, kc,
               kc, kc, kc, kc);
        }
    s_mask(b, k, c, "i0 + w * 16", "j0", 0);
    sb(b, "            float x0 = s0_0, x1 = s0_2;\n");
    for (int n = 0; n < 8; n++) sb(b, "            x0 = fmaxf(x0, fmaxf(s%d_0, s%d_1)), x1 = fmaxf(x1, fmaxf(s%d_2, s%d_3));\n", n, n, n, n);
    sb(b, "            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));\n");
    sb(b, "            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));\n");
    sb(b, "            x0 = fmaxf(m0, x0), x1 = fmaxf(m1, x1);\n");
    sb(b, "            const float z0 = x0 > -1e29f ? x0 : 0.f, z1 = x1 > -1e29f ? x1 : 0.f, c0 = fa_ex2(m0 - z0), c1 = fa_ex2(m1 - z1);\n");
    sb(b, "            m0 = x0, m1 = x1, l0 *= c0, l1 *= c1;\n");
    for (int n = 0; n < 8; n++) {
        sb(b, "            s%d_0 = fa_ex2(s%d_0 - z0), s%d_1 = fa_ex2(s%d_1 - z0), s%d_2 = fa_ex2(s%d_2 - z1), s%d_3 = fa_ex2(s%d_3 - z1);\n", n, n, n, n, n, n,
           n, n);
        sb(b, "            l0 += s%d_0 + s%d_1, l1 += s%d_2 + s%d_3;\n", n, n, n, n);
    }
    for (int n = 0; n < NO; n++) sb(b, "            o%d_0 *= c0, o%d_1 *= c0, o%d_2 *= c1, o%d_3 *= c1;\n", n, n, n, n);
    /* P (x 256, scale 2^-8) as e4m3 A fragments: 32-key block kk is tiles 4 kk .. 4 kk + 3 */
    for (int kk = 0; kk < 2; kk++) {
        const int a = 4 * kk;
        sb(b, "            { const uint32_t pa0 = fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) | fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) << 16;\n", a, a, a + 1, a + 1);
        sb(b, "              const uint32_t pa1 = fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) | fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) << 16;\n", a, a, a + 1, a + 1);
        sb(b, "              const uint32_t pa2 = fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) | fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) << 16;\n", a + 2, a + 2, a + 3,
           a + 3);
        sb(b, "              const uint32_t pa3 = fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) | fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) << 16;\n", a + 2, a + 2, a + 3,
           a + 3);
        for (int n = 0; n < NO; n += 2) {
            sb(b, "              { uint32_t b0, b1, b2, b3;\n");
            sb(b, "                const uint32_t vb0 = vsc[(%d + g) * %d + (jr >> 5) + %d], vb1 = vsc[(%d + g) * %d + (jr >> 5) + %d];\n", n * 8, c->KR / 32, kk,
               n * 8 + 8, c->KR / 32, kk);
            sb(b, "                FA_LDM4(b0, b1, b2, b3, va + (uint32_t)((%d + (l & 7) + (l >> 4) * 8) * %d + jr + %d + (l >> 3 & 1) * 16));\n", n * 8, c->VB,
               kk * 32);
            sb(b, "                FA_MX8(o%d_0, o%d_1, o%d_2, o%d_3, pa0, pa1, pa2, pa3, b0, b1, 119u, vb0);\n", n, n, n, n);
            sb(b, "                FA_MX8(o%d_0, o%d_1, o%d_2, o%d_3, pa0, pa1, pa2, pa3, b2, b3, 119u, vb1); }\n", n + 1, n + 1, n + 1, n + 1);
        }
        sb(b, "            }\n");
    }
    sb(b, "        }\n");
    sb(b, "        l0 += __shfl_xor_sync(0xffffffffu, l0, 1), l1 += __shfl_xor_sync(0xffffffffu, l1, 1);\n");
    sb(b, "        l0 += __shfl_xor_sync(0xffffffffu, l0, 2), l1 += __shfl_xor_sync(0xffffffffu, l1, 2);\n");
    sb(b, "        const float r0 = l0 > 0.f ? 1.f / l0 : 0.f, r1 = l1 > 0.f ? 1.f / l1 : 0.f;\n");
    sb(b, "        const int64_t ia = i0 + w * 16 + g;\n");
    store_acc(b, "o", NO, "y", "ia", c->Dv + 1, c->Sq, c->Dv, "r0", "r1");
    sb(b, "        if (t == 0) {\n");
    sb(b, "            if (ia < %lldll) y[ia * %lldll + %lld] = l0 > 0.f ? (m0 + log2f(l0)) * 0.693147181f : nwc_float(0xff800000u);\n", (long long)c->Sq,
       (long long)(c->Dv + 1), (long long)c->Dv);
    sb(b, "            if (ia + 8 < %lldll) y[(ia + 8) * %lldll + %lld] = l1 > 0.f ? (m1 + log2f(l1)) * 0.693147181f : nwc_float(0xff800000u);\n        }\n",
       (long long)c->Sq, (long long)(c->Dv + 1), (long long)c->Dv);
    sb(b, "    }\n}\n");
}

/* emit_fwd8b's k<i>_p, coalesced: threads [0, NK) 8 columns of a key row each (consecutive threads along the row), the 4 of a
   32-column block sharing its largest magnitude by shuffles (f8_quant: the block's ue8m0 scale, mxq.inc nwc_mx_e), k as e4m3
   (NK a multiple of 32: no warp straddles the halves); then one a column and 32 keys of v (consecutive threads consecutive
   columns), transposed into the tile's v^T row in the order the S accumulators give P's fragments in (f8_vt) */
static void fwd8_prep(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = nwc_kslots(p, k, sl), D16 = rup((int)c->D, 16), G = c->KC * 4;
    const int64_t Skp = (c->Sk + 63) / 64 * 64, nk0 = c->B * Skp * (c->qkb ? c->Dp / 2 : G), nk = (nk0 + 31) / 32 * 32, nv = c->B * Skp / 32 * c->Dvp;
    size_t ok, ov, ovs;
    const size_t RB = f8_rec(c, 0, &ok, &ov, &ovs);
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) k%d_p(", ki);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n    const int64_t f = (int64_t)blockIdx.x * 256 + threadIdx.x;\n");
    sb(b, "    uint8_t *const P_ = (uint8_t *)b%d;\n", k->part - 1);
    if (c->qkb) {   /* (k as bf16 rows: a thread a column pair) */
        sb(b, "    if (f < %lldll) {\n        if (f < %lldll) {\n        const int64_t r_ = f / %d, col = f %% %d * 2, v0 = r_ / %lldll, v2 = r_ %% %lldll;\n", (long long)nk, (long long)nk0,
           c->Dp / 2, c->Dp / 2, (long long)Skp, (long long)Skp);
        sb(b, "        float x0 = 0.f, x1 = 0.f;\n");
        sb(b, "        if (v2 < %lldll && col < %lld) {\n            const int64_t v3 = col;\n", (long long)c->Sk, (long long)c->D);
        value(b, k, k->at[1], "x0 =", 12);
        sb(b, "        }\n        if (v2 < %lldll && col + 1 < %lld) {\n            const int64_t v3 = col + 1;\n", (long long)c->Sk, (long long)c->D);
        value(b, k, k->at[1], "x1 =", 12);
        sb(b, "        }\n        *(uint32_t *)(P_ + (v0 * %lldll + v2 / 64) * %zull + (v2 %% 64) * %d + col * 2) = fa_pk(x0, x1);\n        }\n", (long long)(Skp / 64), RB,
           c->Dp * 2);
    } else {
    sb(b, "    if (f < %lldll) {\n        const int64_t rr = f / %d, v0 = rr / %lldll, v2 = rr %% %lldll;\n        const int gq = (int)(f %% %d), d0 = gq * 8;\n", (long long)nk, G,
       (long long)Skp, (long long)Skp, G);
    sb(b, "        float xq0 = 0.f, xq1 = 0.f, xq2 = 0.f, xq3 = 0.f, xq4 = 0.f, xq5 = 0.f, xq6 = 0.f, xq7 = 0.f;\n");
    sb(b, "        if (f < %lldll && v2 < %lldll) {\n", (long long)nk0, (long long)c->Sk);
    for (int j = 0; j < 8; j++) {
        char d2[16];
        snprintf(d2, sizeof d2, "xq%d =", j);
        sb(b, "            if (d0 + %d < %lld) {\n                const int64_t v3 = d0 + %d;\n", j, (long long)c->D, j);
        value(b, k, k->at[1], d2, 16);
        sb(b, "            }\n");
    }
    sb(b, "        }\n");
    f8_quant(b, 8);   /* (every thread of the warp: the shuffles) */
    sb(b, "        if (f < %lldll) {\n", (long long)nk0);
    sb(b, "            uint8_t *const rec = P_ + (v0 * %lldll + v2 / 64) * %zull;\n", (long long)(Skp / 64), RB);
    sb(b, "            if (d0 < %d) *(uint2 *)(rec + v2 %% 64 * %d + d0) = make_uint2(fa_e4(xq0 * m, xq1 * m) | fa_e4(xq2 * m, xq3 * m) << 16, "
          "fa_e4(xq4 * m, xq5 * m) | fa_e4(xq6 * m, xq7 * m) << 16);\n", D16, D16);
    sb(b, "            if (!(gq & 3)) rec[%zu + v2 %% 64 * %d + (gq >> 2)] = (uint8_t)(qe + 127);\n        }\n", ok, c->KC);
    }
    if (c->pvb) {   /* (v as bf16 rows: a thread a column pair) */
        const int64_t nvb = c->B * Skp * c->Dvp / 2;
        sb(b, "    } else if (f < %lldll) {\n        const int64_t h = f - %lldll, r_ = h / %d, col = h %% %d * 2, v0 = r_ / %lldll, v2 = r_ %% %lldll;\n", (long long)(nk + nvb), (long long)nk,
           c->Dvp / 2, c->Dvp / 2, (long long)Skp, (long long)Skp);
        sb(b, "        float x0 = 0.f, x1 = 0.f;\n");
        sb(b, "        if (v2 < %lldll && col < %lld) {\n            const int64_t v4 = col;\n", (long long)c->Sk, (long long)c->Dv);
        value(b, k, k->at[2], "x0 =", 12);
        sb(b, "        }\n        if (v2 < %lldll && col + 1 < %lld) {\n            const int64_t v4 = col + 1;\n", (long long)c->Sk, (long long)c->Dv);
        value(b, k, k->at[2], "x1 =", 12);
        sb(b, "        }\n        *(uint32_t *)(P_ + (v0 * %lldll + v2 / 64) * %zull + %zu + (v2 %% 64) * %d + col * 2) = fa_pk(x0, x1);\n    }\n}\n", (long long)(Skp / 64), RB, ov,
           c->Dvp * 2);
        return;
    }
    sb(b, "    } else if (f < %lldll) {\n        const int64_t h = f - %lldll, col = h %% %d, kb = h / %d, v0 = kb / %lldll, k0 = kb %% %lldll * 32;\n",
       (long long)(nk + nv), (long long)nk, c->Dvp, c->Dvp, (long long)(Skp / 32), (long long)(Skp / 32));
    sb(b, "        uint8_t *const rec = P_ + (v0 * %lldll + k0 / 64) * %zull, *const vd = rec + %zu + col * 64 + k0 %% 64;\n", (long long)(Skp / 64), RB, ov);
    for (int r = 0; r < 32; r++) sb(b, "        float x%d = 0.f;\n", r);
    sb(b, "        if (col < %lld) {\n", (long long)c->Dv);
    for (int r = 0; r < 32; r++) {
        char d2[16];
        snprintf(d2, sizeof d2, "x%d =", r);
        sb(b, "            if (k0 + %d < %lldll) {\n                const int64_t v2 = k0 + %d, v4 = col;\n", r, (long long)c->Sk, r);
        value(b, k, k->at[2], d2, 16);
        sb(b, "            }\n");
    }
    sb(b, "        }\n        float am = 0.f;\n");
    for (int r = 0; r < 32; r++) sb(b, "        am = fmaxf(am, fabsf(x%d));\n", r);
    sb(b, "        const int qe = nwc_mx_e(nwc_bits(am), 0);\n        const float m = nwc_float((uint32_t)(127 - qe) << 23);\n");
    /* key 8 n + 2 t + e at byte (n >> 1) 16 + 4 t + (n & 1) 2 + e: 4-byte words of 2 pairs (n even, n + 1) */
    for (int n = 0; n < 4; n += 2)
        for (int t = 0; t < 4; t++) {
            const int r0 = 8 * n + 2 * t, r1 = 8 * (n + 1) + 2 * t;
            sb(b, "        *(uint32_t *)(vd + %d) = fa_e4(x%d * m, x%d * m) | fa_e4(x%d * m, x%d * m) << 16;\n", (n >> 1) * 16 + 4 * t, r0, r0 + 1, r1, r1 + 1);
        }
    sb(b, "        rec[%zu + col * 2 + k0 %% 64 / 32] = (uint8_t)(qe + 127);\n    }\n", ovs);
    if (c->preq) {   /* (q: a thread 8 columns of a row, as f8_rows rounds them, into 64-row records after the key tiles') */
        const long long nq0 = (long long)(c->B * c->nqt * 64 * G), nq = (nq0 + 31) / 32 * 32, oq = (long long)(c->B * Skp / 64) * (long long)RB;
        sb(b, "    else if (f < %lldll) {\n        const int64_t h = f - %lldll, rr = h / %d, qt = rr / 64, rq = rr %% 64, v0 = qt / %lldll, v1 = qt %% %lldll * 64 + rq;\n",
           (long long)(nk + nv) + nq, (long long)(nk + nv), G, (long long)c->nqt, (long long)c->nqt);
        sb(b, "        const int gq = (int)(h %% %d), d0 = gq * 8;\n", G);
        sb(b, "        float xq0 = 0.f, xq1 = 0.f, xq2 = 0.f, xq3 = 0.f, xq4 = 0.f, xq5 = 0.f, xq6 = 0.f, xq7 = 0.f;\n");
        sb(b, "        if (h < %lldll && v1 < %lldll) {\n", nq0, (long long)c->Sq);
        for (int j = 0; j < 8; j++) {
            char d2[16];
            snprintf(d2, sizeof d2, "xq%d =", j);
            sb(b, "            if (d0 + %d < %lld) {\n                const int64_t v3 = d0 + %d;\n", j, (long long)c->D, j);
            value(b, k, k->at[0], d2, 16);
            sb(b, "            }\n");
        }
        sb(b, "        }\n");
        f8_quant(b, 8);
        sb(b, "        if (h < %lldll) {\n            uint8_t *const rec = P_ + %lldll + qt * %zull;\n", nq0, oq, f8_qrec(c));
        sb(b, "            if (d0 < %d) *(uint2 *)(rec + rq * %d + d0) = make_uint2(fa_e4(xq0 * m, xq1 * m) | fa_e4(xq2 * m, xq3 * m) << 16, "
              "fa_e4(xq4 * m, xq5 * m) | fa_e4(xq6 * m, xq7 * m) << 16);\n", D16, D16);
        sb(b, "            if (!(gq & 3)) rec[%zu + rq * %d + (gq >> 2)] = (uint8_t)(qe + 127);\n        }\n    }\n", r16((size_t)64 * D16), c->KC);
    }
    sb(b, "}\n");
}

/* fp8 forward on rounded keys: k<i>_p writes each 64-key tile once as a record of e4m3 codes and scales (fwd8_prep); a block
   of QT queries rounds its q into shared memory, then walks the key tiles through a ring of NS records filled by cp.async
   NS - 1 tiles ahead: S = q k^T (block-scaled m16n8k32), the online softmax (the scale in the exponent's FMA), P x 256 to
   e4m3, o += P v */
/* emit_fwd8b: S = q k^T of the 64-key tile whose k rows are at shared address ka (scales ksc) into the accumulators <s>n_e
   (declared here, zeroed) */
static void f8_qk(sbuf *b, const aplan *c, const char *s, const char *ka, const char *ksc)
{
    const int KC = c->KC, KB = c->KB;
    for (int n = 0; n < 8; n++) sb(b, "        float %s%d_0 = 0.f, %s%d_1 = 0.f, %s%d_2 = 0.f, %s%d_3 = 0.f;\n", s, n, s, n, s, n, s, n);
    for (int kc = 0; kc < KC; kc++)
        for (int n = 0; n < 8; n += 2) {
            sb(b, "        { uint32_t b0, b1 = 0u, b2, b3 = 0u;\n");
            sb(b, "          const uint32_t kb0 = %s[(%d + g) * %d + %d], kb1 = %s[(%d + g) * %d + %d];\n", ksc, n * 8, KC, kc, ksc, n * 8 + 8, KC, kc);
            if (c->half && kc == KC - 1)
                sb(b, "          FA_LDM2(b0, b2, %s + (uint32_t)((%d + (l & 7) + (l >> 3 & 1) * 8) * %d + %d));\n", ka, n * 8, KB, kc * 32);
            else
                sb(b, "          FA_LDM4(b0, b1, b2, b3, %s + (uint32_t)((%d + (l & 7) + (l >> 4) * 8) * %d + %d + (l >> 3 & 1) * 16));\n", ka, n * 8, KB, kc * 32);
            sb(b, "          FMXS(%s%d_0, %s%d_1, %s%d_2, %s%d_3, qf%d_0, qf%d_1, qf%d_2, qf%d_3, b0, b1, sa%d, kb0);\n", s, n, s, n, s, n, s, n, kc, kc, kc, kc, kc);
            sb(b, "          FMXS(%s%d_0, %s%d_1, %s%d_2, %s%d_3, qf%d_0, qf%d_1, qf%d_2, qf%d_3, b2, b3, sa%d, kb1); }\n", s, n + 1, s, n + 1, s, n + 1, s, n + 1, kc, kc, kc, kc, kc);
        }
}
static void emit_fwd8b(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    const int NO = c->Dvp / 8, KC = c->KC, KB = c->KB, NT = 32 * c->NW, NS = c->NS, D16 = rup((int)c->D, 16);
    const int64_t Skp = (c->Sk + 63) / 64 * 64;
    const double sc2 = 1 / sqrt((double)c->D) * 1.4426950408889634;
    size_t gk, gv, gvs, sk, sv, svs;
    const size_t RB = f8_rec(c, 0, &gk, &gv, &gvs), SB = f8_rec(c, 1, &sk, &sv, &svs), QB = f8_qbytes(c);
    b3_scale_fn(b);   /* (FA_CP) */
    {   /* (NWC_ATTN_DBG, timing probes only, wrong results: 1 ex2 an FMA, 2 the e4m3 pack integer shifts, 4 no QK mma, 8 no PV mma) */
        const int dg = getenv("NWC_ATTN_DBG") ? atoi(getenv("NWC_ATTN_DBG")) : 0;
        sb(b, "#undef FX2\n#undef FE4\n#undef FE4X\n#undef FMXS\n#undef FMXP\n");
        sb(b, dg & 1 ? "#define FX2(x) fmaf((x), 0.03125f, 1.f)\n" : "#define FX2(x) fa_ex2(x)\n");
        sb(b, dg & 2 ? "#define FE4(a, b_) ((nwc_bits(a) >> 24) | (nwc_bits(b_) >> 24 << 8))\n" : "#define FE4(a, b_) fa_e4(a, b_)\n");
        sb(b, dg & 2 ? "#define FE4X(a, b_, c_, d_) (FE4(a, b_) | FE4(c_, d_) << 16)\n" : "#define FE4X(a, b_, c_, d_) (fa_e4(a, b_) | fa_e4(c_, d_) << 16)\n");
        sb(b, dg & 4 ? "#define FMXS(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb) (d0 += nwc_float(b0 & 0x3f), d1 += nwc_float(b1 & 0x3f))\n" : "#define FMXS FA_MX8\n");
        if (dg & 16) sb(b, "#undef FA_CP\n#define FA_CP(d, s) ((void)(d), (void)(s))\n");   /* (16: no key tile copies) */
        sb(b, dg & 8 ? "#define FMXP(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb) (d0 += nwc_float(a0 & 0x3f), d1 += nwc_float(b1 & 0x3f))\n" : "#define FMXP FA_MX8\n");
    }
    hdr_minb = c->minb > 1 ? c->minb : 1;
    header(b, p, ki, NT);
    hdr_minb = 1;
    sb(b, "    const int64_t v0 = blockIdx.x / %lldll, i0 = blockIdx.x %% %lldll * %d;\n", (long long)c->nqt, (long long)c->nqt, c->QT);
    sb(b, "    uint8_t *const qs = (uint8_t *)fa_sm, *const qsc = qs + %zu;\n", r16((size_t)c->QT * KB));
    sb(b, "    const uint32_t qa = (uint32_t)__cvta_generic_to_shared(qs), rb_ = qa + %zuu;\n", QB);
    sb(b, "    const uint8_t *const rg = (const uint8_t *)b%d + v0 * %lldll;\n", k->part - 1, (long long)(Skp / 64 * RB));
    sb(b, "    float *const y = b%d + v0 * %lldll;\n", k->out, (long long)(c->Sq * (c->Dv + 1)));
    key_range(b, c, "i0", 4);
    /* a record into slot s_: k rows (D16 / 16 chunks each), k scales, v^T rows (4 chunks), v scales */
    const int CK = c->qkb ? c->Dp / 8 : D16 / 16, nk = 64 * CK, nks = c->qkb ? 0 : (int)(r16((size_t)64 * KC) / 16), nv = c->pvb ? 64 * c->Dvp / 8 : c->Dvp * 4, nvs = c->pvb ? 0 : (int)(r16((size_t)c->Dvp * 2) / 16), CV = c->Dvp / 8;
    sb(b, "#define FA_ISSUE(s_, j_) { \\\n        const uint32_t d_ = rb_ + (uint32_t)(s_) * %zuu; const uint8_t *const g_ = rg + (j_) / 64 * %zull; \\\n", SB, RB);
    sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) { \\\n", nk + nks + nv + nvs, NT);
    sb(b, "            if (e < %d) FA_CP(d_ + (uint32_t)(e / %d * %d + e %% %d * 16), g_ + e * 16); \\\n", nk, CK, c->qkb ? c->KS * 2 : KB, CK);
    sb(b, "            else if (e < %d) FA_CP(d_ + %zuu + (uint32_t)(e - %d) * 16u, g_ + %zu + (e - %d) * 16); \\\n", nk + nks, sk, nk, gk, nk);
    if (c->pvb)
        sb(b, "            else if (e < %d) FA_CP(d_ + %zuu + (uint32_t)((e - %d) / %d * %d + (e - %d) %% %d * 16), g_ + %zu + (e - %d) * 16); \\\n", nk + nks + nv, sv,
           nk + nks, CV, c->VS * 2, nk + nks, CV, gv, nk + nks);
    else
        sb(b, "            else if (e < %d) FA_CP(d_ + %zuu + (uint32_t)((e - %d) / 4 * %d + (e - %d) %% 4 * 16), g_ + %zu + (e - %d) * 16); \\\n", nk + nks + nv, sv, nk + nks,
           c->VB, nk + nks, gv, nk + nks);
    sb(b, "            else FA_CP(d_ + %zuu + (uint32_t)(e - %d) * 16u, g_ + %zu + (e - %d) * 16); } }\n", svs, nk + nks + nv, gvs, nk + nks + nv);
    for (int st = 0; st < NS - 1; st++)
        sb(b, "    if (jlo + %d < jhi) FA_ISSUE(%d, jlo + %d);\n    asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n", 64 * st, st, 64 * st);
    if (c->qkb) {
        sb(b, "    uint16_t *const qs16 = (uint16_t *)fa_sm;\n    (void)qsc;\n");
        stager(b, k, k->at[0], "qs16", c->QS, c->Dp, c->D, "i0", c->Sq, "v1", "v3", 4, c->QT, NT);
        sb(b, "    __syncthreads();\n");
        a_frags(b, "qf", "qa", "w * 16", c->QS, c->Dp, 4);
    } else {
    char qt[16];
    snprintf(qt, sizeof qt, "%d", c->QT);
    if (c->preq) {   /* (q's record from k<i>_p: rows D16 bytes apart into rows KB apart, then the scales) */
        const long long oq = (long long)(c->B * Skp / 64) * (long long)RB;
        const int CQ = D16 / 16, nqs = (int)(r16((size_t)64 * KC) / 16);
        sb(b, "    {\n        const uint8_t *const gq_ = (const uint8_t *)b%d + %lldll + (v0 * %lldll + i0 / 64) * %zull;\n", k->part - 1, oq, (long long)c->nqt, f8_qrec(c));
        sb(b, "        for (int e = threadIdx.x; e < %d; e += %d)\n", 64 * CQ + nqs, NT);
        sb(b, "            if (e < %d) *(uint4 *)(qs + e / %d * %d + e %% %d * 16) = *(const uint4 *)(gq_ + e * 16);\n", 64 * CQ, CQ, KB, CQ);
        sb(b, "            else *(uint4 *)(qsc + (e - %d) * 16) = *(const uint4 *)(gq_ + %zu + (e - %d) * 16);\n    }\n", 64 * CQ, r16((size_t)64 * D16), 64 * CQ);
    } else
    f8_rows(b, k, c, k->at[0], "qs", "qsc", c->QT, "i0", qt, c->Sq, "v1", "v3", 4);
    sb(b, "    __syncthreads();\n");
    for (int kc = 0; kc < KC; kc++) {
        sb(b, "    uint32_t qf%d_0, qf%d_1, qf%d_2 = 0u, qf%d_3 = 0u;\n", kc, kc, kc, kc);
        if (c->half && kc == KC - 1)
            sb(b, "    FA_LDM2(qf%d_0, qf%d_1, qa + (uint32_t)((w * 16 + (l & 15)) * %d + %d));\n", kc, kc, KB, kc * 32);
        else
            sb(b, "    FA_LDM4(qf%d_0, qf%d_1, qf%d_2, qf%d_3, qa + (uint32_t)((w * 16 + (l & 15)) * %d + %d + (l >> 4) * 16));\n", kc, kc, kc, kc, KB, kc * 32);
        sb(b, "    const uint32_t sa%d = t == 0 ? qsc[(w * 16 + g) * %d + %d] : t == 1 ? qsc[(w * 16 + g + 8) * %d + %d] : 0u;\n", kc, KC, kc, KC, kc);
    }
    }
    zero_acc(b, "o", NO, 4);
    sb(b, "    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;\n    int sl_ = 0;\n");
    if (c->pp) {   /* (tile jlo's scores before the loop) */
        sb(b, "    asm volatile(\"cp.async.wait_group %d;\" ::: \"memory\");\n    __syncthreads();\n", NS - 2);
        sb(b, "    float s0_0 = 0.f");
        for (int n = 0; n < 8; n++)
            for (int e = 0; e < 4; e++)
                if (n || e) sb(b, ", s%d_%d = 0.f", n, e);
        sb(b, ";\n    if (jlo < jhi) {\n        const uint32_t ka = rb_;\n        const uint8_t *const ksc = qs + %zu;\n", QB + sk);
        f8_qk(b, c, "t", "ka", "ksc");
        for (int n = 0; n < 8; n++) sb(b, "        s%d_0 = t%d_0, s%d_1 = t%d_1, s%d_2 = t%d_2, s%d_3 = t%d_3;\n", n, n, n, n, n, n, n, n);
        sb(b, "    }\n");
    }
    sb(b, "    for (int64_t j0 = jlo; j0 < jhi; j0 += 64) {\n");
    sb(b, "        asm volatile(\"cp.async.wait_group %d;\" ::: \"memory\");\n        __syncthreads();\n", c->pp ? NS - 3 : NS - 2);
    sb(b, "        { const int64_t jn = j0 + %d; int sn = sl_ + %d; if (sn >= %d) sn -= %d; if (jn < jhi) FA_ISSUE(sn, jn); }\n", 64 * (NS - 1), NS - 1, NS, NS);
    sb(b, "        asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n");
    if (c->pp) {   /* (this tile's v; the next tile's scores now, their mma overlapping this tile's softmax) */
        sb(b, "        const uint32_t va = rb_ + (uint32_t)sl_ * %zuu + %zuu;\n        const uint8_t *const vsc = qs + %zu + (size_t)sl_ * %zu;\n", SB, sv, QB + svs, SB);
        sb(b, "        if (++sl_ == %d) sl_ = 0;\n", NS);
        sb(b, "        const uint32_t ka = rb_ + (uint32_t)sl_ * %zuu;\n        const uint8_t *const ksc = qs + %zu + (size_t)sl_ * %zu;\n", SB, QB + sk, SB);
        f8_qk(b, c, "t", "ka", "ksc");   /* (past the last tile: a slot's stale or zero bytes, never used) */
    } else {
    sb(b, "        const uint32_t ka = rb_ + (uint32_t)sl_ * %zuu, va = ka + %zuu;\n", SB, sv);
    sb(b, "        const uint8_t *const ksc = qs + %zu + (size_t)sl_ * %zu, *const vsc = qs + %zu + (size_t)sl_ * %zu;\n        (void)vsc;\n        if (++sl_ == %d) sl_ = 0;\n", QB + sk, SB,
       QB + svs, SB, NS);
    if (c->qkb) {
        sb(b, "        (void)ksc;\n");
        s_tile(b, "s", "qf", "ka", c->KS, c->Dp);
    } else f8_qk(b, c, "s", "ka", "ksc");
    }
    const int fast = !c->causal && !c->win && k->at[3] < 0;
    if (fast) sb(b, "        if (j0 + 64 > %lldll) {\n", (long long)c->Sk);
    else sb(b, "        {\n");
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) {
            sb(b, "            {\n                const int64_t v1 = i0 + w * 16 + g + %d, v2 = j0 + %d + 2 * t;\n                float x = s%d_%d;\n                if (", (e >> 1) * 8,
               n * 8 + (e & 1), n, e);
            vis(b, c, "v1", "v2");
            sb(b, ") {\n");
            if (k->at[3] >= 0) {
                sb(b, "                    float mv;\n");
                value(b, k, k->at[3], "mv =", 20);
                sb(b, "                    x = fmaxf(x + mv * %af, -1e30f);\n", 1.4426950408889634 / sc2);
            }
            sb(b, "                } else x = -1e30f;\n                s%d_%d = x;\n            }\n", n, e);
        }
    sb(b, "        }\n");
    sb(b, "        float x0 = s0_0, x1 = s0_2;\n");
    for (int n = 0; n < 8; n++) sb(b, "        x0 = fmaxf(x0, fmaxf(s%d_0, s%d_1)), x1 = fmaxf(x1, fmaxf(s%d_2, s%d_3));\n", n, n, n, n);
    sb(b, "        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));\n");
    sb(b, "        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2)), x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));\n");
    sb(b, "        x0 = fmaxf(m0, x0), x1 = fmaxf(m1, x1);\n");
    /* (P x 256 to e4m3, scale 2^-8: the 8 folded into the exponent, z - 8) */
    sb(b, "        const float z0 = x0 > -1e29f ? x0 * %af : 0.f, z1 = x1 > -1e29f ? x1 * %af : 0.f;\n", sc2, sc2);
    sb(b, "        const float c0 = x0 == m0 ? 1.f : FX2(fmaf(m0, %af, -z0)), c1 = x1 == m1 ? 1.f : FX2(fmaf(m1, %af, -z1)), y0 = z0 - %d.f, y1 = z1 - %d.f;\n", sc2, sc2, c->pvb ? 0 : 8, c->pvb ? 0 : 8);
    sb(b, "        const int rs_ = __any_sync(0xffffffffu, x0 != m0 || x1 != m1);\n");   /* (no max of the warp moved: no rescale) */
    sb(b, "        m0 = x0, m1 = x1, l0 *= c0, l1 *= c1;\n");
    for (int n = 0; n < 8; n++) {
        sb(b, "        s%d_0 = FX2(fmaf(s%d_0, %af, -y0)), s%d_1 = FX2(fmaf(s%d_1, %af, -y0)), s%d_2 = FX2(fmaf(s%d_2, %af, -y1)), s%d_3 = FX2(fmaf(s%d_3, %af, -y1));\n",
           n, n, sc2, n, n, sc2, n, n, sc2, n, n, sc2);
        sb(b, "        l0 += s%d_0 + s%d_1, l1 += s%d_2 + s%d_3;\n", n, n, n, n);
    }
    sb(b, "        if (rs_) {\n");
    for (int n = 0; n < NO; n++) sb(b, "        o%d_0 *= c0, o%d_1 *= c0, o%d_2 *= c1, o%d_3 *= c1;\n", n, n, n, n);
    sb(b, "        }\n");
    if (c->pvb) {
        s_to_a(b, "s", "pa");
        pv_tile(b, "o", "pa", "va", c->VS, NO);
    }
    for (int kk = 0; kk < 2 && !c->pvb; kk++) {
        const int a = 4 * kk;
        sb(b, "        { const uint32_t pa0 = FE4X(s%d_0, s%d_1, s%d_0, s%d_1);\n", a, a, a + 1, a + 1);
        sb(b, "          const uint32_t pa1 = FE4X(s%d_2, s%d_3, s%d_2, s%d_3);\n", a, a, a + 1, a + 1);
        sb(b, "          const uint32_t pa2 = FE4X(s%d_0, s%d_1, s%d_0, s%d_1);\n", a + 2, a + 2, a + 3, a + 3);
        sb(b, "          const uint32_t pa3 = FE4X(s%d_2, s%d_3, s%d_2, s%d_3);\n", a + 2, a + 2, a + 3, a + 3);
        for (int n = 0; n < NO; n += 2) {
            sb(b, "          { uint32_t b0, b1, b2, b3;\n");
            sb(b, "            const uint32_t vb0 = vsc[(%d + g) * 2 + %d], vb1 = vsc[(%d + g) * 2 + %d];\n", n * 8, kk, n * 8 + 8, kk);
            sb(b, "            FA_LDM4(b0, b1, b2, b3, va + (uint32_t)((%d + (l & 7) + (l >> 4) * 8) * %d + %d + (l >> 3 & 1) * 16));\n", n * 8, c->VB, kk * 32);
            sb(b, "            FMXP(o%d_0, o%d_1, o%d_2, o%d_3, pa0, pa1, pa2, pa3, b0, b1, 119u, vb0);\n", n, n, n, n);
            sb(b, "            FMXP(o%d_0, o%d_1, o%d_2, o%d_3, pa0, pa1, pa2, pa3, b2, b3, 119u, vb1); }\n", n + 1, n + 1, n + 1, n + 1);
        }
        sb(b, "        }\n");
    }
    if (c->pp)
        for (int n = 0; n < 8; n++) sb(b, "        s%d_0 = t%d_0, s%d_1 = t%d_1, s%d_2 = t%d_2, s%d_3 = t%d_3;\n", n, n, n, n, n, n, n, n);
    sb(b, "    }\n#undef FA_ISSUE\n    asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n");
    /* (l summed the scaled P: x 256) */
    sb(b, "    l0 += __shfl_xor_sync(0xffffffffu, l0, 1), l1 += __shfl_xor_sync(0xffffffffu, l1, 1);\n");
    sb(b, "    l0 += __shfl_xor_sync(0xffffffffu, l0, 2), l1 += __shfl_xor_sync(0xffffffffu, l1, 2);\n");
    sb(b, "    const float r0 = l0 > 0.f ? %d.f / l0 : 0.f, r1 = l1 > 0.f ? %d.f / l1 : 0.f;\n", c->pvb ? 1 : 256, c->pvb ? 1 : 256);
    sb(b, "    const int64_t ia = i0 + w * 16 + g;\n");
    store_acc(b, "o", NO, "y", "ia", c->Dv + 1, c->Sq, c->Dv, "r0", "r1");
    sb(b, "    if (t == 0) {\n");
    sb(b, "        if (ia < %lldll) y[ia * %lldll + %lld] = l0 > 0.f ? (m0 * %af + log2f(l0) - %d.f) * 0.693147181f : nwc_float(0xff800000u);\n", (long long)c->Sq,
       (long long)(c->Dv + 1), (long long)c->Dv, sc2, c->pvb ? 0 : 8);
    sb(b, "        if (ia + 8 < %lldll) y[(ia + 8) * %lldll + %lld] = l1 > 0.f ? (m1 * %af + log2f(l1) - %d.f) * 0.693147181f : nwc_float(0xff800000u);\n    }\n}\n",
       (long long)c->Sq, (long long)(c->Dv + 1), (long long)c->Dv, sc2, c->pvb ? 0 : 8);
    fwd8_prep(b, p, ki, c);
}

/* ---- f32 attention without tensor cores (NWC_GEMM f32 / tf32): the forward as a tiled flash attention on FMAs. A block of
   QT / 4 x 16 threads owns QT queries (64, or 32 when the head dims make the tiles too big), a thread 4 query rows x 4 keys of
   each 64-key tile and the same 4 rows x NJ output columns (tx + 16 j). q and k are staged transposed (head dim major), v row
   major, P transposed, all f32 in shared memory; the scores and the online softmax (base 2) in registers, a row's 64 keys over
   16 threads (shuffles). (Before, a thread a query row reading k and v from global memory: dinovol's 13829 tokens 36x off the
   FMA floor.) ---- */
static void stage32(sbuf *b, const kern *k, int root, const char *dst, int st, int R, int c4, int cols, const char *r0, int64_t n,
                    const char *rv, const char *cv, int tr, int nt, int ind);
static void mm_stx(sbuf *b, const char *acc, const char *at, int sat, const char *bt, int sbt, int c4, int tx, int nj);
static void emit_fwd32(sbuf *b, const jprog *p, int ki, const splan *c)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = nwc_kslots(p, k, sl);
    const double sc = 1 / sqrt((double)c->D) * 1.4426950408889634;
    sb(b, "#ifndef NWC_FA32\n#define NWC_FA32\nF float fs_ex2(float x) { float y; asm(\"ex2.approx.ftz.f32 %%0, %%1;\" : \"=f\"(y) : \"f\"(x)); return y; }\n#endif\n");
    sb(b, "extern \"C\" __global__ void __launch_bounds__(%d, %d) k%d(", c->NT, c->NB, ki);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n    extern __shared__ float fs_sm[];\n");
    sb(b, "    float *const qt = fs_sm, *const kt = qt + %d, *const pt = kt, *const vs = kt + %d;\n", c->D4 * c->QS, 64 * (c->KS > c->PS ? c->KS : c->PS));
    sb(b, "    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;\n");
    sb(b, "    const int64_t v0 = blockIdx.x / %lldll, i0 = blockIdx.x %% %lldll * %d;\n", (long long)c->nqt, (long long)c->nqt, c->QT);
    /* q transposed: element e is row e % QT, column e / QT */
    stage32(b, k, k->at[0], "qt", c->QS, c->QT, c->D4, c->D, "i0", c->Sq, "v1", "v3", 1, c->NT, 4);
    for (int i = 0; i < 4; i++) {   /* (scalars: mcc keeps a local array in local memory) */
        sb(b, "    float m%d = -1e30f, l%d = 0.f", i, i);
        for (int j = 0; j < c->NJ; j++) sb(b, ", o%d_%d = 0.f", i, j);
        sb(b, ";\n");
    }
    aplan a = {.Sq = c->Sq, .Sk = c->Sk, .causal = c->causal, .win = c->win, .QT = c->QT};
    key_range(b, &a, "i0", 4);
    sb(b, "    for (int64_t j0 = jlo; j0 < jhi; j0 += 64) {\n        __syncthreads();\n");
    stage32(b, k, k->at[1], "kt", c->KS, 64, c->D4, c->D, "j0", c->Sk, "v2", "v3", 0, c->NT, 8);
    stage32(b, k, k->at[2], "vs", c->VS, 64, 16 * c->NJ, c->Dv, "j0", c->Sk, "v2", "v4", 1, c->NT, 8);   /* (v transposed) */
    sb(b, "        __syncthreads();\n");
    for (int i = 0; i < 4; i++) sb(b, "        float s%d_0 = 0.f, s%d_1 = 0.f, s%d_2 = 0.f, s%d_3 = 0.f;\n", i, i, i, i);
    /* 4 head columns at a time: q rows ty * 4 + i, keys tx + 16 j */
    mm_stx(b, "s", "qt", c->QS, "kt", c->KS, c->D4, 16, 4);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            sb(b, "        {\n            const int64_t v1 = i0 + ty * 4 + %d, v2 = j0 + tx + %d;\n            float x = s%d_%d * %af;\n            if (", i, 16 * j,
               i, j, sc);
            vis(b, &a, "v1", "v2");
            sb(b, ") {\n");
            if (k->at[3] >= 0) {
                sb(b, "                float mv;\n");
                value(b, k, k->at[3], "mv =", 16);
                sb(b, "                x = fmaxf(x + mv * 1.44269504f, -1e30f);\n");
            }
            sb(b, "            } else x = -1e30f;\n            s%d_%d = x;\n        }\n", i, j);
        }
    /* the online softmax: a row's max over its 16 threads */
    for (int i = 0; i < 4; i++) {
        sb(b, "        { float x = fmaxf(fmaxf(s%d_0, s%d_1), fmaxf(s%d_2, s%d_3));\n", i, i, i, i);
        for (int d = 1; d < 16; d *= 2) sb(b, "          x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, %d));\n", d);
        sb(b, "          x = fmaxf(m%d, x);\n          const float z = x > -1e29f ? x : 0.f, cf = fs_ex2(m%d - z);\n          m%d = x, l%d *= cf;\n", i, i,
           i, i);
        for (int j = 0; j < c->NJ; j++) sb(b, "          o%d_%d *= cf;\n", i, j);
        for (int j = 0; j < 4; j++) sb(b, "          s%d_%d = fs_ex2(s%d_%d - z), l%d += s%d_%d;\n", i, j, i, j, i, i, j);
        sb(b, "        }\n");
    }
    sb(b, "        __syncthreads();\n");   /* (every k read before P overwrites it) */
    for (int j = 0; j < 4; j++)
        sb(b, "        *(float4 *)(pt + (tx + %d) * %d + ty * 4) = make_float4(s0_%d, s1_%d, s2_%d, s3_%d);\n", 16 * j, c->PS, j, j, j, j);
    sb(b, "        __syncthreads();\n");
    mm_stx(b, "o", "pt", c->PS, "vs", c->VS, 64, 16, c->NJ);
    sb(b, "    }\n");
    sb(b, "    float *const y = b%d + v0 * %lldll;\n", k->out, (long long)(c->Sq * (c->Dv + 1)));
    for (int i = 0; i < 4; i++) {
        sb(b, "    { float lv = l%d;\n", i);
        for (int d = 1; d < 16; d *= 2) sb(b, "      lv += __shfl_xor_sync(0xffffffffu, lv, %d);\n", d);
        sb(b, "      const int64_t ia = i0 + ty * 4 + %d;\n      if (ia < %lldll) {\n        const float r = lv > 0.f ? 1.f / lv : 0.f;\n", i, (long long)c->Sq);
        for (int j = 0; j < c->NJ; j++)
            sb(b, "        if (tx + %d < %d) y[ia * %lldll + tx + %d] = o%d_%d * r;\n", 16 * j, c->Dv, (long long)(c->Dv + 1), 16 * j, i, j);
        sb(b, "        if (tx == 0) y[ia * %lldll + %d] = lv > 0.f ? (m%d + log2f(lv)) * 0.693147181f : nwc_float(0xff800000u);\n      }\n    }\n",
           (long long)(c->Dv + 1), c->Dv, i);
    }
    sb(b, "}\n");
}

/* ---- the f32 backward on FMAs, deterministic (each output element summed by one thread in a fixed order, no atomics): blocks
   of two kinds in one launch, as emit_bwd. A key block owns 64 keys (k, v transposed in shared memory) and walks the query
   tiles (W queries: q and dO row major, their log-sum-exp and rowsum(dO o)): S^T = k q^T, P^T from the forward's
   log-sum-exp, dP^T = v dO^T (a thread 4 keys x 4 queries tx + TX j), dS^T = P^T (dP^T - rowsum(dO o)) / sqrt D; P, then
   dS, through shared memory into dV += P^T dO, dK += dS^T q (a thread 4 keys x 4 adjacent columns in each group of 4 TX).
   A query block owns 64 queries (q, dO transposed; their log-sum-exp and rowsum in registers) and walks the key tiles (k, v
   row major): S, P, dP = dO v^T, dS, dQ += dS k. ---- */

/* rows r0 + r (R of them; those past n zero) of an operand's columns (cols, padded to c4) into shared memory: tr, transposed
   (element (r, c) at dst[c * st + r]); else row major (dst[r * st + c]) */
static void stage32(sbuf *b, const kern *k, int root, const char *dst, int st, int R, int c4, int cols, const char *r0, int64_t n,
                    const char *rv, const char *cv, int tr, int nt, int ind)
{
    /* unrolled, every value loaded before any is stored (the loads' latencies overlap); past 32 a thread, in rounds */
    const int N = R * c4, U = (N + nt - 1) / nt, RU = U > 32 ? 32 : U;
    sb(b, "%*sfor (int e0 = 0; e0 < %d; e0 += %d) {\n", ind, "", N, RU * nt);
    for (int u = 0; u < RU; u++) {
        sb(b, "%*s    float sx%d = 0.f;\n%*s    {\n%*s        const int e = e0 + threadIdx.x + %d;\n", ind, "", u, ind, "", ind, "", nt * u);
        if (tr) sb(b, "%*s        const int r = e %% %d, cc = e / %d;\n", ind, "", R, R);
        else sb(b, "%*s        const int r = e / %d, cc = e %% %d;\n", ind, "", c4, c4);
        sb(b, "%*s        const int64_t %s = %s + r, %s = cc;\n%*s        if (", ind, "", rv, r0, cv, ind, "");
        if (N % (RU * nt) || (u + 1) * nt > N) sb(b, "e < %d && ", N);
        sb(b, "%s < %lldll && cc < %d) {\n", rv, (long long)n, cols);
        char d[32];
        snprintf(d, sizeof d, "sx%d =", u);
        value(b, k, root, d, ind + 12);
        sb(b, "%*s        }\n%*s    }\n", ind, "", ind, "");
    }
    for (int u = 0; u < RU; u++) {
        sb(b, "%*s    { const int e = e0 + threadIdx.x + %d; ", ind, "", nt * u);
        if (N % (RU * nt) || (u + 1) * nt > N) sb(b, "if (e < %d) ", N);
        if (tr) sb(b, "%s[e / %d * %d + e %% %d] = sx%d; }\n", dst, R, st, R, u);
        else sb(b, "%s[e / %d * %d + e %% %d] = sx%d; }\n", dst, c4, st, c4, u);
    }
    sb(b, "%*s}\n", ind, "");
}

/* the base-2 log-sum-exp (1e30 for a row with every key hidden) and rowsum(dO o) of queries r0 + r (nrow of them, tpr threads
   a row) into ls[r], ds[r] */
static void rowstats32(sbuf *b, const kern *k, const splan *c, int nrow, int tpr, const char *r0, int pf, int ind)
{
    sb(b, "%*s{\n%*s    const int r = threadIdx.x / %d, h = threadIdx.x %% %d;\n", ind, "", ind, "", tpr, tpr);
    sb(b, "%*s    const int64_t v1 = %s + r;\n%*s    float ls = 1e30f, ds = 0.f;\n%*s    if (v1 < %lldll) {\n", ind, "", r0, ind, "", ind, "",
       (long long)c->Sq);
    sb(b, "%*s        for (int64_t v4 = h; v4 < %dll; v4 += %d) {\n%*s            float x, y;\n", ind, "", c->Dv, tpr, ind, "");
    value(b, k, k->at[6], "x =", ind + 12);
    value(b, k, k->at[4], "y =", ind + 12);
    sb(b, "%*s            ds = fmaf(x, y, ds);\n%*s        }\n%*s        float lse;\n", ind, "", ind, "", ind, "");
    value(b, k, k->at[5], "lse =", ind + 8);
    sb(b, "%*s        if (lse > -1e30f) ls = lse * 1.44269504f;\n%*s    }\n", ind, "", ind, "");
    for (int d = 1; d < tpr; d *= 2) sb(b, "%*s    ds += __shfl_xor_sync(0xffffffffu, ds, %d);\n", ind, "", d);
    if (pf) sb(b, "%*s    rls = ls, rds = ds;\n%*s}\n", ind, "", ind, "");   /* (prefetched: rowput32 stores them) */
    else sb(b, "%*s    if (h == 0 && r < %d) fs_ls[r] = ls, fs_ds[r] = ds;\n%*s}\n", ind, "", nrow, ind, "");
}
static void rowput32(sbuf *b, int tpr, int ind)
{
    sb(b, "%*sif (threadIdx.x %% %d == 0) fs_ls[threadIdx.x / %d] = rls, fs_ds[threadIdx.x / %d] = rds;\n", ind, "", tpr, tpr, tpr);
}

/* the walked tiles prefetched: rows r0 + r (R of them, those past n zero) of an operand's columns (cols, padded to c4), row
   major, into registers <pf><u> (ld32; their declarations pfdecl32), then into shared memory at dst (row stride st: st32) */
static int pfn32(int R, int c4, int nt) { return (R * c4 + nt - 1) / nt; }
static void pfdecl32(sbuf *b, const char *pf, int R, int c4, int nt)
{
    sb(b, "    float %s0 = 0.f", pf);
    for (int u = 1; u < pfn32(R, c4, nt); u++) sb(b, ", %s%d = 0.f", pf, u);
    sb(b, ";\n");
}
static void ld32(sbuf *b, const kern *k, int root, const char *pf, int R, int c4, int cols, const char *r0, int64_t n, const char *rv, const char *cv,
                 int nt, int ind)
{
    for (int u = 0; u < pfn32(R, c4, nt); u++) {
        sb(b, "%*s{\n%*s    const int e = threadIdx.x + %d, r = e / %d, cc = e %% %d;\n", ind, "", ind, "", nt * u, c4, c4);
        sb(b, "%*s    const int64_t %s = %s + r, %s = cc;\n%*s    float x = 0.f;\n", ind, "", rv, r0, cv, ind, "");
        sb(b, "%*s    if (", ind, "");
        if ((u + 1) * nt > R * c4) sb(b, "e < %d && ", R * c4);
        sb(b, "%s < %lldll && cc < %d) {\n", rv, (long long)n, cols);
        value(b, k, root, "x =", ind + 8);
        sb(b, "%*s    }\n%*s    %s%d = x;\n%*s}\n", ind, "", ind, "", pf, u, ind, "");
    }
}
static void st32(sbuf *b, const char *pf, const char *dst, int st, int R, int c4, int nt, int ind)
{
    for (int u = 0; u < pfn32(R, c4, nt); u++) {
        sb(b, "%*s{ const int e = threadIdx.x + %d; ", ind, "", nt * u);
        if ((u + 1) * nt > R * c4) sb(b, "if (e < %d) ", R * c4);
        sb(b, "%s[e / %d * %d + e %% %d] = %s%d; }\n", dst, c4, st, c4, pf, u);
    }
}

/* acc<i>_<j> (rows ty * 4 + i, columns tx + TX j) += sum over x < c4 of at[x * 68 + row] bt[col * sbt + x]; unrolled by
   uf steps of 4, each step's loads first (ptxas schedules within the straight-line body) */
static int unroll32(int dflt)
{
    const char *e = getenv("NWC_ATTN_SIMT_U");
    return e ? atoi(e) : dflt;
}
static void mm_stx(sbuf *b, const char *acc, const char *at, int sat, const char *bt, int sbt, int c4, int tx, int nj)
{
    static const char xyzw[] = "xyzw";
    int uf = unroll32(4);
    while (uf > 1 && (c4 / 4) % uf) uf--;
    sb(b, "        for (int kk = 0; kk < %d; kk += %d) {\n", c4, 4 * uf);
    for (int s = 0; s < uf; s++) {
        for (int j = 0; j < nj; j++)
            sb(b, "            const float4 b%d_%d = *(const float4 *)(%s + (tx + %d) * %d + kk + %d);\n", s, j, bt, tx * j, sbt, 4 * s);
        for (int u = 0; u < 4; u++) sb(b, "            const float4 a%d_%d = *(const float4 *)(%s + (kk + %d) * %d + ty * 4);\n", s, u, at, 4 * s + u, sat);
    }
    for (int s = 0; s < uf; s++)
        for (int u = 0; u < 4; u++)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < nj; j++)
                    sb(b, "            %s%d_%d = fmaf(a%d_%d.%c, b%d_%d.%c, %s%d_%d);\n", acc, i, j, s, u, xyzw[i], s, j, xyzw[u], acc, i, j);
    sb(b, "        }\n");
}
static void mm_st(sbuf *b, const char *acc, const char *at, const char *bt, int sbt, int c4, int tx) { mm_stx(b, acc, at, 68, bt, sbt, c4, tx, 4); }

/* the columns of c4 a thread owns in the contiguous products: G0 full groups (tx * 4 + 4 TX g, 4 each), then where c4 leaves
   2 TX a half group (4 TX G0 + tx * 2, 2 each), else a guarded group of 4; their accumulators */
typedef struct { int G0, half, part, nacc; } cgrp;
static cgrp cgrp_of(int c4, int tx)
{
    cgrp g = {.G0 = c4 / (4 * tx)};
    const int rem = c4 - 4 * tx * g.G0;
    g.half = rem && rem == 2 * tx, g.part = rem && !g.half;
    g.nacc = 4 * g.G0 + (g.half ? 2 : g.part ? 4 : 0);
    return g;
}

/* acc<i>_<n> (rows ty * 4 + i, the thread's columns n, cgrp_of) += sum over x < w of at[x * 68 + row] bm[x * sbm + col] */
static void mm_ct(sbuf *b, const char *acc, const char *at, const char *bm, int sbm, int w, int c4, int tx)
{
    static const char xyzw[] = "xyzw";
    const cgrp G = cgrp_of(c4, tx);
    int uf = unroll32(4);
    while (uf > 1 && w % uf) uf--;
    sb(b, "        for (int x = 0; x < %d; x += %d) {\n", w, uf);
    for (int u = 0; u < uf; u++) {
        sb(b, "            const float4 a%d = *(const float4 *)(%s + (x + %d) * 68 + ty * 4);\n", u, at, u);
        for (int g = 0; g < G.G0; g++) sb(b, "            const float4 m%d_%d = *(const float4 *)(%s + (x + %d) * %d + tx * 4 + %d);\n", u, g, bm, u, sbm, 4 * tx * g);
        if (G.half) sb(b, "            const float2 h%d = *(const float2 *)(%s + (x + %d) * %d + tx * 2 + %d);\n", u, bm, u, sbm, 4 * tx * G.G0);
    }
    for (int u = 0; u < uf; u++) {
        for (int g = 0; g < G.G0; g++)
            for (int i = 0; i < 4; i++)
                for (int jj = 0; jj < 4; jj++)
                    sb(b, "            %s%d_%d = fmaf(a%d.%c, m%d_%d.%c, %s%d_%d);\n", acc, i, 4 * g + jj, u, xyzw[i], u, g, xyzw[jj], acc, i, 4 * g + jj);
        if (G.half)
            for (int i = 0; i < 4; i++)
                for (int jj = 0; jj < 2; jj++)
                    sb(b, "            %s%d_%d = fmaf(a%d.%c, h%d.%c, %s%d_%d);\n", acc, i, 4 * G.G0 + jj, u, xyzw[i], u, xyzw[jj], acc, i, 4 * G.G0 + jj);
        if (G.part) {
            sb(b, "            if (tx * 4 + %d < %d) {\n                const float4 m = *(const float4 *)(%s + (x + %d) * %d + tx * 4 + %d);\n", 4 * tx * G.G0, c4, bm,
               u, sbm, 4 * tx * G.G0);
            for (int i = 0; i < 4; i++)
                for (int jj = 0; jj < 4; jj++)
                    sb(b, "                %s%d_%d = fmaf(a%d.%c, m.%c, %s%d_%d);\n", acc, i, 4 * G.G0 + jj, u, xyzw[i], xyzw[jj], acc, i, 4 * G.G0 + jj);
            sb(b, "            }\n");
        }
    }
    sb(b, "        }\n");
}

static void zero32(sbuf *b, const char *nm, int ncol)
{
    for (int i = 0; i < 4; i++) {
        sb(b, "    float %s%d_0 = 0.f", nm, i);
        for (int j = 1; j < ncol; j++) sb(b, ", %s%d_%d = 0.f", nm, i, j);
        sb(b, ";\n");
    }
}

/* store acc<i>_<n> (the thread's columns, cgrp_of) to dst[(r0 + ty * 4 + i) * rs + col] for rows < nr, columns < cols */
static void store32(sbuf *b, const char *acc, const char *dst, const char *r0, int64_t rs, int64_t nr, int cols, int c4, int tx)
{
    const cgrp G = cgrp_of(c4, tx);
    for (int i = 0; i < 4; i++) {
        sb(b, "    if (%s + ty * 4 + %d < %lldll) {\n        float *const y = %s + (%s + ty * 4 + %d) * %lldll;\n", r0, i, (long long)nr, dst, r0, i,
           (long long)rs);
        for (int n = 0; n < G.nacc; n++) {
            const int g = n / 4, jj = n % 4;
            if (g < G.G0 || G.part) sb(b, "        if (tx * 4 + %d < %d) y[tx * 4 + %d] = %s%d_%d;\n", 4 * tx * g + jj, cols, 4 * tx * g + jj, acc, i, n);
            else sb(b, "        if (tx * 2 + %d < %d) y[tx * 2 + %d] = %s%d_%d;\n", 4 * tx * g + jj, cols, 4 * tx * g + jj, acc, i, n);
        }
        sb(b, "    }\n");
    }
}

/* the scores s<i>_<j> (rows ty * 4 + i, columns tx + TX j; tr 0: rows queries; 1: rows keys) to P (base 2, masked, from the
   log-sum-exp L(i, j)) and dp<i>_<j> to dS = P (dP - D(i, j)) / sqrt D */
static void ds32(sbuf *b, const kern *k, const splan *c, const char *rb, const char *cb, int tr, const char *L, const char *Dd)
{
    const double sc2 = 1 / sqrt((double)c->D) * 1.4426950408889634, sc = 1 / sqrt((double)c->D);
    aplan a = {.Sq = c->Sq, .Sk = c->Sk, .causal = c->causal, .win = c->win};
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            sb(b, "        {\n            const int64_t rr = %s + ty * 4 + %d, cc = %s + tx + %d;\n", rb, i, cb, c->TX * j);
            sb(b, "            const int64_t v1 = %s, v2 = %s;\n            float x = s%d_%d * %af;\n            if (", tr ? "cc" : "rr", tr ? "rr" : "cc", i, j,
               sc2);
            vis(b, &a, "v1", "v2");
            sb(b, ") {\n");
            if (k->at[3] >= 0) {
                sb(b, "                float mv;\n");
                value(b, k, k->at[3], "mv =", 16);
                sb(b, "                x = fmaxf(x + mv * 1.44269504f, -1e30f);\n");
            }
            char l[64], d[64];
            snprintf(l, sizeof l, L, tr ? c->TX * j : i), snprintf(d, sizeof d, Dd, tr ? c->TX * j : i);
            sb(b, "            } else x = -1e30f;\n            s%d_%d = fs_ex2(x - %s);\n", i, j, l);
            sb(b, "            dp%d_%d = s%d_%d * (dp%d_%d - %s) * %af;\n        }\n", i, j, i, j, i, j, d, sc);
        }
}

/* acc<i>_<j> (rows ty * 4 + i, columns tx + TX j) into x[col * 68 + row] (float4s) */
static void put32(sbuf *b, const char *acc, const char *x, int tx)
{
    for (int j = 0; j < 4; j++)
        sb(b, "        *(float4 *)(%s + (tx + %d) * 68 + ty * 4) = make_float4(%s0_%d, %s1_%d, %s2_%d, %s3_%d);\n", x, tx * j, acc, j, acc, j, acc, j, acc, j);
}

static void emit_bwd32(sbuf *b, const jprog *p, int ki, const splan *c)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = nwc_kslots(p, k, sl);
    const int TX = c->TX, W = c->W, NT = c->NT, D4 = c->D4, Dv4 = c->Dv4;
    const int GD = cgrp_of(D4, TX).nacc, GV = cgrp_of(Dv4, TX).nacc;   /* (accumulator columns) */
    const long long Wo = (long long)(c->Sq * c->D + c->Sk * c->D + c->Sk * c->Dv);
    sb(b, "#ifndef NWC_FA32\n#define NWC_FA32\nF float fs_ex2(float x) { float y; asm(\"ex2.approx.ftz.f32 %%0, %%1;\" : \"=f\"(y) : \"f\"(x)); return y; }\n#endif\n");
    sb(b, "extern \"C\" __global__ void __launch_bounds__(%d, %d) k%d(", NT, c->NB, ki);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n    extern __shared__ float fs_sm[];\n");
    /* owned transposed: ot (D4 x 68), og (Dv4 x 68); walked row major: wa (W x SD), wb (W x SV); xs (W x 68); fs_ls, fs_ds */
    sb(b, "    float *const ot = fs_sm, *const og = ot + %d, *const wa = og + %d, *const wb = wa + %d, *const xs = wb + %d;\n", 68 * D4, 68 * Dv4,
       W * c->SD, W * c->SV);
    sb(b, "    float *const fs_ls = xs + %d, *const fs_ds = fs_ls + 64;\n", W * 68);
    sb(b, "    const int tx = threadIdx.x %% %d, ty = threadIdx.x / %d;\n    float *const out = b%d;\n", TX, TX, k->out);
    aplan a = {.Sq = c->Sq, .Sk = c->Sk, .causal = c->causal, .win = c->win, .QT = 64};
    /* ---- key blocks ---- */
    sb(b, "    if (blockIdx.x < %lldu) {\n", (long long)(c->B * c->nkt));
    sb(b, "    const int64_t v0 = blockIdx.x / %lldll, j0 = blockIdx.x %% %lldll * 64;\n", (long long)c->nkt, (long long)c->nkt);
    stage32(b, k, k->at[1], "ot", 68, 64, D4, c->D, "j0", c->Sk, "v2", "v3", 1, NT, 4);
    stage32(b, k, k->at[2], "og", 68, 64, Dv4, c->Dv, "j0", c->Sk, "v2", "v4", 1, NT, 4);
    zero32(b, "dk", GD);
    zero32(b, "dv", GV);
    query_range(b, &a, "j0", 4);
    /* (the next query tile loaded into registers while this one is computed) */
    pfdecl32(b, "pa", W, D4, NT), pfdecl32(b, "pb", W, Dv4, NT);
    sb(b, "    float rls = 0.f, rds = 0.f;\n    if (ilo < ihi) {\n        const int64_t i0 = ilo;\n");
    ld32(b, k, k->at[0], "pa", W, D4, c->D, "i0", c->Sq, "v1", "v3", NT, 8);
    ld32(b, k, k->at[6], "pb", W, Dv4, c->Dv, "i0", c->Sq, "v1", "v4", NT, 8);
    rowstats32(b, k, c, W, NT / W, "i0", 1, 8);
    sb(b, "    }\n");
    sb(b, "    for (int64_t i0 = ilo; i0 < ihi; i0 += %d) {\n        __syncthreads();\n", W);
    st32(b, "pa", "wa", c->SD, W, D4, NT, 8);
    st32(b, "pb", "wb", c->SV, W, Dv4, NT, 8);
    rowput32(b, NT / W, 8);
    sb(b, "        __syncthreads();\n");
    sb(b, "        if (i0 + %d < ihi) {\n            const int64_t i1 = i0 + %d;\n", W, W);
    ld32(b, k, k->at[0], "pa", W, D4, c->D, "i1", c->Sq, "v1", "v3", NT, 12);
    ld32(b, k, k->at[6], "pb", W, Dv4, c->Dv, "i1", c->Sq, "v1", "v4", NT, 12);
    rowstats32(b, k, c, W, NT / W, "i1", 1, 12);
    sb(b, "        }\n");
    for (int i = 0; i < 4; i++) sb(b, "        float s%d_0 = 0.f, s%d_1 = 0.f, s%d_2 = 0.f, s%d_3 = 0.f, dp%d_0 = 0.f, dp%d_1 = 0.f, dp%d_2 = 0.f, dp%d_3 = 0.f;\n", i, i, i, i, i, i, i, i);
    mm_st(b, "s", "ot", "wa", c->SD, D4, TX);
    mm_st(b, "dp", "og", "wb", c->SV, Dv4, TX);
    ds32(b, k, c, "j0", "i0", 1, "fs_ls[tx + %d]", "fs_ds[tx + %d]");
    put32(b, "s", "xs", TX);
    sb(b, "        __syncthreads();\n");
    mm_ct(b, "dv", "xs", "wb", c->SV, W, Dv4, TX);
    sb(b, "        __syncthreads();\n");
    put32(b, "dp", "xs", TX);
    sb(b, "        __syncthreads();\n");
    mm_ct(b, "dk", "xs", "wa", c->SD, W, D4, TX);
    sb(b, "    }\n");
    sb(b, "    float *const dkp = out + v0 * %lldll + %lldll, *const dvp = dkp + %lldll;\n", Wo, (long long)(c->Sq * c->D), (long long)(c->Sk * c->D));
    store32(b, "dk", "dkp", "j0", c->D, c->Sk, c->D, D4, TX);
    store32(b, "dv", "dvp", "j0", c->Dv, c->Sk, c->Dv, Dv4, TX);
    /* ---- query blocks ---- */
    sb(b, "    } else {\n");
    sb(b, "    const int64_t bq = blockIdx.x - %lldll, v0 = bq / %lldll, i0 = bq %% %lldll * 64;\n", (long long)(c->B * c->nkt), (long long)c->nqt,
       (long long)c->nqt);
    stage32(b, k, k->at[0], "ot", 68, 64, D4, c->D, "i0", c->Sq, "v1", "v3", 1, NT, 4);
    stage32(b, k, k->at[6], "og", 68, 64, Dv4, c->Dv, "i0", c->Sq, "v1", "v4", 1, NT, 4);
    rowstats32(b, k, c, 64, NT / 64, "i0", 0, 4);
    sb(b, "    __syncthreads();\n");
    for (int i = 0; i < 4; i++) sb(b, "    const float L%d = fs_ls[ty * 4 + %d], E%d = fs_ds[ty * 4 + %d];\n", i, i, i, i);
    zero32(b, "dq", GD);
    key_range(b, &a, "i0", 4);
    pfdecl32(b, "pa", W, D4, NT), pfdecl32(b, "pb", W, Dv4, NT);
    sb(b, "    if (jlo < jhi) {\n        const int64_t j0 = jlo;\n");
    ld32(b, k, k->at[1], "pa", W, D4, c->D, "j0", c->Sk, "v2", "v3", NT, 8);
    ld32(b, k, k->at[2], "pb", W, Dv4, c->Dv, "j0", c->Sk, "v2", "v4", NT, 8);
    sb(b, "    }\n");
    sb(b, "    for (int64_t j0 = jlo; j0 < jhi; j0 += %d) {\n        __syncthreads();\n", W);
    st32(b, "pa", "wa", c->SD, W, D4, NT, 8);
    st32(b, "pb", "wb", c->SV, W, Dv4, NT, 8);
    sb(b, "        __syncthreads();\n");
    sb(b, "        if (j0 + %d < jhi) {\n            const int64_t j1 = j0 + %d;\n", W, W);
    ld32(b, k, k->at[1], "pa", W, D4, c->D, "j1", c->Sk, "v2", "v3", NT, 12);
    ld32(b, k, k->at[2], "pb", W, Dv4, c->Dv, "j1", c->Sk, "v2", "v4", NT, 12);
    sb(b, "        }\n");
    for (int i = 0; i < 4; i++) sb(b, "        float s%d_0 = 0.f, s%d_1 = 0.f, s%d_2 = 0.f, s%d_3 = 0.f, dp%d_0 = 0.f, dp%d_1 = 0.f, dp%d_2 = 0.f, dp%d_3 = 0.f;\n", i, i, i, i, i, i, i, i);
    mm_st(b, "s", "ot", "wa", c->SD, D4, TX);
    mm_st(b, "dp", "og", "wb", c->SV, Dv4, TX);
    ds32(b, k, c, "i0", "j0", 0, "L%d", "E%d");
    put32(b, "dp", "xs", TX);
    sb(b, "        __syncthreads();\n");
    mm_ct(b, "dq", "xs", "wa", c->SD, W, D4, TX);
    sb(b, "    }\n");
    sb(b, "    float *const dqp = out + v0 * %lldll;\n", Wo);
    store32(b, "dq", "dqp", "i0", c->D, c->Sq, c->D, D4, TX);
    sb(b, "    }\n}\n");
}

/* ---- the backward v3 (fa2 3: NWC_ATTN_FA2=1 under NWC_GEMM=bf16): three kernels on one scratch buffer (k->part) ----
   k<i>_p, a warp a row: q, dO, k, v as bf16 rows padded to Dp / Dvp (and to whole tiles: the queries to 64, the keys to
   128, zeros), and of each query its log-sum-exp in base 2 (1e30 none: P 0), rowsum(dO o) and |dO|; of each batch entry
   max |k| and max |v_j|^2 (atomic maxima of the float bits: any order the same). k<i>: a block of 8 warps a key tile of 128
   (a warp 16 keys), k and v staged once and each query tile of 64 (q, dO and its rows' values) by cp.async a tile ahead:
   S = K Q^T, P, dV += P dO, dP = V dO^T, dS = P (dP - D), dK += dS Q, dS to shared memory, then dQ = dS^T K (a warp 16
   queries by half the head dims) added in 64-bit fixed point, a query's scale from a bound on its dq row,
   sc max|k| (|dO_i| max|v_j| + |D_i|): integer adds in any order the same. k<i>_f: dq from them (a row past its bound or
   not finite: NaN). The clearing: the sums, the flags, the maxima */
typedef struct { int64_t Sqp, Skp, nkb; size_t odq, ofl, omx, zb, orl, oq, og, ok, ov, og8, ogs8, ogt, ogts, ov8, ovs8, oqt, oqts, okt, okts, total; } b3lay;
static void b3_lay(const aplan *c, b3lay *L)
{
    L->Sqp = (c->Sq + 63) / 64 * 64, L->Skp = (c->Sk + 127) / 128 * 128, L->nkb = L->Skp / 128;
    size_t o = 0;
    L->odq = o, o += (size_t)(8 * c->B * c->Sq * c->D);
    L->ofl = o, o += (size_t)(4 * c->B * c->Sq);
    L->omx = o, o += (size_t)(8 * c->B);
    L->zb = o = r16(o);
    L->orl = o, o += r16((size_t)(12 * c->B * L->Sqp));   /* ([B][Sqp / 64][3][64]: lse2, D, |dO| of a tile's queries together) */
    L->oq = o, o += r16((size_t)(2 * c->B * L->Sqp * c->Dp));
    L->og = o, o += r16((size_t)(2 * c->B * L->Sqp * c->Dvp));
    L->ok = o, o += r16((size_t)(2 * c->B * L->Skp * c->Dp));
    L->ov = o, o += r16((size_t)(2 * c->B * L->Skp * c->Dvp));
    if (c->f8b) {   /* (e4m3: dO rows [B Sqp][Dvp] and their scales [B Sqp][KCv], dO^T a 64-query tile [Dvp][64] (P's fragment order)
                       and its scales [Dvp][2], v rows [B Skp][Dvp] and scales [B Skp][KCv]) */
        L->og8 = o, o += r16((size_t)(c->B * L->Sqp * c->Dvp));
        L->ogs8 = o, o += r16((size_t)(c->B * L->Sqp * c->KCv));
        L->ogt = o, o += r16((size_t)(c->B * L->Sqp * c->Dvp));
        L->ogts = o, o += r16((size_t)(c->B * L->Sqp / 64 * c->Dvp * 2));
        L->ov8 = o, o += r16((size_t)(c->B * L->Skp * c->Dvp));
        L->ovs8 = o, o += r16((size_t)(c->B * L->Skp * c->KCv));
    }
    if (c->f8k) {   /* (q^T a 64-query tile [Dp][64] in P's fragment order, scales [Dp][2]; k^T a BK-key tile [Dp][BK] in key order, scales
                       [Dp][BK / 32]) */
        L->oqt = o, o += r16((size_t)(c->B * L->Sqp * c->Dp));
        L->oqts = o, o += r16((size_t)(c->B * L->Sqp / 32 * c->Dp));
        L->okt = o, o += r16((size_t)(c->B * L->Skp * c->Dp));
        L->okts = o, o += r16((size_t)(c->B * L->Skp / 32 * c->Dp));
    }
    L->total = o;
}
/* the dq scale (the backward and k<i>_f alike: no contraction) */
static void b3_scale_fn(sbuf *b)
{
    sb(b, "#ifndef NWC_FA3\n#define NWC_FA3\n"
          "F float fa_dqs(float rn, float rd, float mk, float mv, float sc, float tp) {\n"
          "    const float bd_ = __fmul_rn(__fmul_rn(sc, mk), __fadd_rn(__fmul_rn(rn, mv), fabsf(rd)));\n"
          "    return " ATTN_DQS "; }\n"
          "F float fa_dqb(float rn, float rd, float mk, float mv, float sc) { return __fmul_rn(__fmul_rn(sc, mk), __fadd_rn(__fmul_rn(rn, mv), fabsf(rd))); }\n"
          "#define FA_CP(d, s) asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16;\" :: \"r\"(d), \"l\"(s) : \"memory\")\n"
          "#define FA_LDM2T(r0, r1, a) asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%%0,%%1}, [%%2];\" : \"=r\"(r0), \"=r\"(r1) : \"r\"(a))\n"
          "#endif\n");
}
static void b3_params(sbuf *b, const jprog *p, const kern *k, int *sl, int ns)
{
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    (void)k;
}

/* (a warp a row, its lanes column pairs 64 apart: the loads and stores coalesced; the row's sums and maxima by shuffles) */
/* the warps of the pre-pass's transposed sections (b3_tsec) */
static long long b3_twarps(const aplan *c, const b3lay *L)
{
    long long w = 0;
    if (c->f8b) w += (c->B * L->Sqp / 32 * c->Dvp + 31) / 32;
    if (c->f8k) w += (c->B * L->Sqp / 32 * c->Dp + 31) / 32 + (c->B * L->Skp / 32 * c->Dp + 31) / 32;
    return w;
}
/* the pre-pass's transposed e4m3 tiles: from warp e0 on, a thread a column and 32 rows of an operand (root, row variable rv, column
   variable cv; rows past nr and columns past nc zero) into its tile's row (TR rows a tile, ncp columns padded): in P's fragment order
   (pf: f8_vt) or in row order, a ue8m0 scale a column and 32 rows; returns the next section's first warp */
static long long b3_tsec(sbuf *b, const kern *k, int root, const char *rv, const char *cv, int64_t nr, int64_t nc, int ncp, int64_t nrp, int TR, int pf,
                         size_t od, size_t os, long long e0)
{
    const long long cnt = (long long)(k->dc[0] * nrp / 32 * ncp), NT = nrp / TR;
    sb(b, "    else if (e < %lldll) {\n        const int64_t f = (e - %lldll) * 32 + ln;\n        if (f < %lldll) {\n", e0 + (cnt + 31) / 32, e0, cnt);
    sb(b, "        const int64_t col = f %% %d, rb = f / %d, v0 = rb / %lldll, r0 = rb %% %lldll * 32;\n", ncp, ncp, nrp / 32, nrp / 32);
    sb(b, "        uint8_t *const vd = P_ + %zu + (v0 * %lldll + r0 / %d) * %d + col * %d + r0 %% %d;\n", od, NT, TR, ncp * TR, TR, TR);
    for (int r = 0; r < 32; r++) sb(b, "        float x%d = 0.f;\n", r);
    sb(b, "        if (col < %lld) {\n", (long long)nc);
    for (int r = 0; r < 32; r++) {
        char d2[16];
        snprintf(d2, sizeof d2, "x%d =", r);
        sb(b, "            if (r0 + %d < %lldll) {\n                const int64_t %s = r0 + %d, %s = col;\n", r, (long long)nr, rv, r, cv);
        value(b, k, root, d2, 16);
        sb(b, "            }\n");
    }
    sb(b, "        }\n        float am = 0.f;\n");
    for (int r = 0; r < 32; r++) sb(b, "        am = fmaxf(am, fabsf(x%d));\n", r);
    sb(b, "        const int qe = nwc_mx_e(nwc_bits(am), 0);\n        const float m = nwc_float((uint32_t)(127 - qe) << 23);\n");
    if (pf)
        for (int nn_ = 0; nn_ < 4; nn_ += 2)
            for (int t = 0; t < 4; t++) {
                const int a0 = 8 * nn_ + 2 * t, a1 = 8 * (nn_ + 1) + 2 * t;
                sb(b, "        *(uint32_t *)(vd + %d) = fa_e4(x%d * m, x%d * m) | fa_e4(x%d * m, x%d * m) << 16;\n", (nn_ >> 1) * 16 + 4 * t, a0, a0 + 1, a1, a1 + 1);
            }
    else
        for (int r = 0; r < 32; r += 4)
            sb(b, "        *(uint32_t *)(vd + %d) = fa_e4(x%d * m, x%d * m) | fa_e4(x%d * m, x%d * m) << 16;\n", r, r, r + 1, r + 2, r + 3);
    sb(b, "        (P_ + %zu)[(v0 * %lldll + r0 / %d) * %d + col * %d + r0 %% %d / 32] = (uint8_t)(qe + 127);\n        }\n    }\n", os, NT, TR, ncp * TR / 32, TR / 32, TR);
    return e0 + (cnt + 31) / 32;
}

static void b3_q8(sbuf *b, const char *row, const char *scl, int ind)
{
    /* (a lane's column pair c_ of a row into e4m3 at row, the 16 lanes of a 32-column block sharing its largest magnitude: its
       ue8m0 scale into scl) */
    sb(b, "%*s{ uint32_t am_ = nwc_bits(fmaxf(fabsf(x0), fabsf(x1)));\n", ind, "");
    sb(b, "%*s  for (int o_ = 1; o_ < 16; o_ <<= 1) { const uint32_t u_ = __shfl_xor_sync(0xffffffffu, am_, o_); am_ = u_ > am_ ? u_ : am_; }\n", ind, "");
    sb(b, "%*s  const int qe_ = nwc_mx_e(am_, 0);\n%*s  const float m_ = nwc_float((uint32_t)(127 - qe_) << 23);\n", ind, "", ind, "");
    sb(b, "%*s  if (cv_) { *(uint16_t *)(%s + c_) = (uint16_t)fa_e4(x0 * m_, x1 * m_); if (!(ln & 15)) %s[c_ >> 5] = (uint8_t)(qe_ + 127); } }\n", ind, "", row, scl);
}

static void attn_prep(sbuf *b, const jprog *p, int ki, const aplan *c, const b3lay *L)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = nwc_kslots(p, k, sl);
    const long long nq = (long long)(c->B * L->Sqp), n = nq + (long long)(c->B * L->Skp), nw = n + b3_twarps(c, L);
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) k%d_p(", ki);
    b3_params(b, p, k, sl, ns);
    sb(b, ") {\n    const int64_t e = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);\n    const int ln = threadIdx.x & 31;\n    __shared__ unsigned mxs[8][3];\n    if (ln == 0) mxs[threadIdx.x >> 5][0] = ~0u;\n    unsigned char *const P_ = (unsigned char *)b%d;\n    if (e >= %lldll) {\n    } else if (e < %lldll) {\n", k->part - 1, nw, nq);
    sb(b, "        const int64_t v0 = e / %lldll, v1 = e %% %lldll;\n", (long long)L->Sqp, (long long)L->Sqp);
    sb(b, "        uint32_t *const qd = (uint32_t *)(P_ + %zu) + e * %d, *const gd = (uint32_t *)(P_ + %zu) + e * %d;\n", L->oq, c->Dp / 2, L->og, c->Dvp / 2);
    sb(b, "        float dd = 0.f, nn = 0.f, rl = 1e30f;\n        const int in_ = v1 < %lldll;\n", (long long)c->Sq);
    sb(b, "        for (int c_ = 2 * ln; c_ < %d; c_ += 64) {\n            float x0 = 0.f, x1 = 0.f;\n", c->Dp);
    sb(b, "            if (in_ && c_ < %lld) {\n                const int64_t v3 = c_;\n", (long long)c->D);
    value(b, k, k->at[0], "x0 =", 16);
    sb(b, "            }\n            if (in_ && c_ + 1 < %lld) {\n                const int64_t v3 = c_ + 1;\n", (long long)c->D);
    value(b, k, k->at[0], "x1 =", 16);
    sb(b, "            }\n            qd[c_ >> 1] = fa_pk(x0, x1);\n        }\n");
    if (c->f8b) sb(b, "        uint8_t *const g8 = P_ + %zu + e * %d, *const gs8 = P_ + %zu + e * %d;\n", L->og8, c->Dvp, L->ogs8, c->KCv);
    /* (every lane through the same iterations: the shuffles of b3_q8) */
    sb(b, "        for (int it_ = 0; it_ < %d; it_++) {\n            const int c_ = 2 * ln + 64 * it_, cv_ = c_ < %d;\n            float x0 = 0.f, x1 = 0.f, o0 = 0.f, o1 = 0.f;\n", (c->Dvp + 63) / 64, c->Dvp);
    sb(b, "            if (in_ && c_ < %lld) {\n                const int64_t v4 = c_;\n", (long long)c->Dv);
    value(b, k, k->at[6], "x0 =", 16);
    value(b, k, k->at[4], "o0 =", 16);
    sb(b, "            }\n            if (in_ && c_ + 1 < %lld) {\n                const int64_t v4 = c_ + 1;\n", (long long)c->Dv);
    value(b, k, k->at[6], "x1 =", 16);
    value(b, k, k->at[4], "o1 =", 16);
    sb(b, "            }\n            if (cv_) gd[c_ >> 1] = fa_pk(x0, x1);\n            dd += x0 * o0 + x1 * o1, nn += x0 * x0 + x1 * x1;\n");
    if (c->f8b) b3_q8(b, "g8", "gs8", 12);
    sb(b, "        }\n");
    sb(b, "        for (int o_ = 16; o_; o_ >>= 1) dd += __shfl_xor_sync(0xffffffffu, dd, o_), nn += __shfl_xor_sync(0xffffffffu, nn, o_);\n");
    sb(b, "        if (in_ && ln == 0) {\n            float lse;\n");
    value(b, k, k->at[5], "lse =", 12);
    sb(b, "            if (lse > -1e30f) rl = lse * 1.44269504f;\n        }\n");
    sb(b, "        float *const rw = (float *)(P_ + %zu) + v0 * %lldll + v1 / 64 * 192 + v1 %% 64;\n", L->orl, (long long)(3 * L->Sqp));
    sb(b, "        if (ln == 0) rw[0] = rl, rw[64] = in_ ? dd : 0.f, rw[128] = in_ ? sqrtf(nn) : 0.f;\n    } else if (e < %lldll) {\n", n);
    sb(b, "        const int64_t f = e - %lldll, v0 = f / %lldll, v2 = f %% %lldll;\n", nq, (long long)L->Skp, (long long)L->Skp);
    sb(b, "        uint32_t *const kd = (uint32_t *)(P_ + %zu) + f * %d, *const vd = (uint32_t *)(P_ + %zu) + f * %d;\n", L->ok, c->Dp / 2, L->ov, c->Dvp / 2);
    sb(b, "        float mk = 0.f, mv = 0.f;\n        int nan_ = 0;\n        const int in_ = v2 < %lldll;\n", (long long)c->Sk);
    sb(b, "        for (int c_ = 2 * ln; c_ < %d; c_ += 64) {\n            float x0 = 0.f, x1 = 0.f;\n", c->Dp);
    sb(b, "            if (in_ && c_ < %lld) {\n                const int64_t v3 = c_;\n", (long long)c->D);
    value(b, k, k->at[1], "x0 =", 16);
    sb(b, "            }\n            if (in_ && c_ + 1 < %lld) {\n                const int64_t v3 = c_ + 1;\n", (long long)c->D);
    value(b, k, k->at[1], "x1 =", 16);
    sb(b, "            }\n            kd[c_ >> 1] = fa_pk(x0, x1);\n            mk = fmaxf(mk, fmaxf(fabsf(x0), fabsf(x1)));\n");
    sb(b, "            nan_ |= x0 != x0 || x1 != x1;\n        }\n");   /* (NaN: kept, its bits above any number's) */
    if (c->f8b) sb(b, "        uint8_t *const v8 = P_ + %zu + f * %d, *const vs8 = P_ + %zu + f * %d;\n", L->ov8, c->Dvp, L->ovs8, c->KCv);
    sb(b, "        for (int it_ = 0; it_ < %d; it_++) {\n            const int c_ = 2 * ln + 64 * it_, cv_ = c_ < %d;\n            float x0 = 0.f, x1 = 0.f;\n", (c->Dvp + 63) / 64, c->Dvp);
    sb(b, "            if (in_ && c_ < %lld) {\n                const int64_t v4 = c_;\n", (long long)c->Dv);
    value(b, k, k->at[2], "x0 =", 16);
    sb(b, "            }\n            if (in_ && c_ + 1 < %lld) {\n                const int64_t v4 = c_ + 1;\n", (long long)c->Dv);
    value(b, k, k->at[2], "x1 =", 16);
    sb(b, "            }\n            if (cv_) vd[c_ >> 1] = fa_pk(x0, x1);\n            mv += x0 * x0 + x1 * x1;\n");
    if (c->f8b) b3_q8(b, "v8", "vs8", 12);
    sb(b, "        }\n");
    /* (the maxima over the warp: fmaxf drops a NaN, the flag keeps it; the row's sum of squares in a fixed order) */
    sb(b, "        for (int o_ = 16; o_; o_ >>= 1) mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, o_)), mv += __shfl_xor_sync(0xffffffffu, mv, o_), "
          "nan_ |= __shfl_xor_sync(0xffffffffu, nan_, o_);\n");
    sb(b, "        if (in_ && ln == 0) mxs[threadIdx.x >> 5][0] = (unsigned)v0, mxs[threadIdx.x >> 5][1] = nan_ ? 0x7fc00000u : nwc_bits(mk), "
          "mxs[threadIdx.x >> 5][2] = mv != mv ? 0x7fc00000u : nwc_bits(mv);\n    }\n");
    long long e0 = n;
    if (c->f8b) e0 = b3_tsec(b, k, k->at[6], "v1", "v4", c->Sq, c->Dv, c->Dvp, L->Sqp, 64, 1, L->ogt, L->ogts, e0);
    if (c->f8k) {
        e0 = b3_tsec(b, k, k->at[0], "v1", "v3", c->Sq, c->D, c->Dp, L->Sqp, 64, 1, L->oqt, L->oqts, e0);
        e0 = b3_tsec(b, k, k->at[1], "v2", "v3", c->Sk, c->D, c->Dp, L->Skp, c->BK, 0, L->okt, L->okts, e0);
    }
    /* (the block's 8 rows' maxima: one atomic a batch entry a block, not one a row - 13829 rows on one address) */
    sb(b, "    __syncthreads();\n    if (threadIdx.x == 0) {\n        unsigned c0 = ~0u, a1 = 0u, a2 = 0u;\n");
    sb(b, "        for (int w_ = 0; w_ < 8; w_++) {\n            const unsigned v_ = mxs[w_][0];\n            if (v_ == ~0u) continue;\n");
    sb(b, "            if (v_ != c0) {\n                if (c0 != ~0u) atomicMax((unsigned *)(P_ + %zu) + 2 * c0, a1), atomicMax((unsigned *)(P_ + %zu) + 2 * c0 + 1, a2);\n", L->omx, L->omx);
    sb(b, "                c0 = v_, a1 = 0u, a2 = 0u;\n            }\n            a1 = max(a1, mxs[w_][1]), a2 = max(a2, mxs[w_][2]);\n        }\n");
    sb(b, "        if (c0 != ~0u) atomicMax((unsigned *)(P_ + %zu) + 2 * c0, a1), atomicMax((unsigned *)(P_ + %zu) + 2 * c0 + 1, a2);\n    }\n}\n", L->omx, L->omx);
}

static void attn_fin3(sbuf *b, const jprog *p, int ki, const aplan *c, const b3lay *L)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = nwc_kslots(p, k, sl);
    const long long W = (long long)(c->Sq * c->D + c->Sk * c->D + c->Sk * c->Dv), n = (long long)(c->B * c->Sq * c->D);
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) k%d_f(", ki);
    b3_params(b, p, k, sl, ns);
    sb(b, ") {\n    const int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x;\n    if (e >= %lldll) return;\n", n);
    sb(b, "    const int64_t v0 = e / %lldll, v1 = e / %lldll %% %lldll, d = e %% %lldll;\n", (long long)(c->Sq * c->D), (long long)c->D, (long long)c->Sq,
       (long long)c->D);
    sb(b, "    const unsigned char *const P_ = (const unsigned char *)b%d;\n", k->part - 1);
    sb(b, "    const float *const rw = (const float *)(P_ + %zu) + v0 * %lldll + v1 / 64 * 192 + v1 %% 64;\n", L->orl, (long long)(3 * L->Sqp));
    sb(b, "    const unsigned *const mx = (const unsigned *)(P_ + %zu) + 2 * v0;\n", L->omx);
    sb(b, "    const float mk = nwc_float(mx[0]), mv = sqrtf(nwc_float(mx[1])), sc = %af;\n", 1 / sqrt((double)c->D));
    sb(b, "    const float bd_ = fa_dqb(rw[128], rw[64], mk, mv, sc), s = fa_dqs(rw[128], rw[64], mk, mv, sc, %af);\n", b3_lim(c) / 1024);
    sb(b, "    const int bad = ((const unsigned *)(P_ + %zu))[v0 * %lldll + v1] || !(bd_ < 3.4e38f);\n", L->ofl, (long long)c->Sq);
    sb(b, "    b%d[v0 * %lldll + v1 * %lldll + d] = bad ? __int_as_float(0x7fc00000) : s > 0.f ? (float)(long long)((const unsigned long long *)(P_ + %zu))[e] / s : 0.f;\n}\n",
       k->out, W, (long long)c->D, L->odq);
}

/* dq of a warp's 16 queries (rows q0.. of A = dS^T: the shared tile at dsa_, its rows the BK keys, 72 apart) by its n tiles
   [n0, n1) over the keys of the shared tile at ka (row stride st); A a k step at a time (its fragments 4 registers, not
   the 4 BK / 16 of the whole: own SASS spilled with them all live) */
static void b3_dq(sbuf *b, int n0, int n1, int st, int BK, const char *q0)
{
    for (int n = n0; n < n1; n++) sb(b, "        float dq%d_0 = 0.f, dq%d_1 = 0.f, dq%d_2 = 0.f, dq%d_3 = 0.f;\n", n, n, n, n);
    for (int kk = 0; kk < BK / 16; kk++) {
        sb(b, "        {\n        uint32_t ta0, ta1, ta2, ta3;\n        FA_LDM4T(ta0, ta1, ta2, ta3, dsa_ + (uint32_t)(((%d + (l >> 4) * 8 + (l & 7)) * 72 + %s + (l >> 3 & 1) * 8) * 2));\n",
           16 * kk, q0);
        for (int n = n0; n < n1; n += 2) {
            if (n + 1 < n1) {
                sb(b, "        { uint32_t b0, b1, b2, b3;\n          FA_LDM4T(b0, b1, b2, b3, ka + (uint32_t)(((%d + (l & 7) + (l >> 3 & 1) * 8) * %d + %d + (l >> 4) * 8) * 2));\n",
                   kk * 16, st, n * 8);
                sb(b, "          FA_MMA(dq%d_0, dq%d_1, dq%d_2, dq%d_3, ta0, ta1, ta2, ta3, b0, b1);\n", n, n, n, n);
                sb(b, "          FA_MMA(dq%d_0, dq%d_1, dq%d_2, dq%d_3, ta0, ta1, ta2, ta3, b2, b3); }\n", n + 1, n + 1, n + 1, n + 1);
            } else {
                sb(b, "        { uint32_t b0, b1;\n          FA_LDM2T(b0, b1, ka + (uint32_t)(((%d + (l & 7) + (l >> 3 & 1) * 8) * %d + %d) * 2));\n", kk * 16, st, n * 8);
                sb(b, "          FA_MMA(dq%d_0, dq%d_1, dq%d_2, dq%d_3, ta0, ta1, ta2, ta3, b0, b1); }\n", n, n, n, n);
            }
        }
        sb(b, "        }\n");
    }
}

/* f8k's dq of a warp's 16 queries by its n tiles [n0, n1): A the e4m3 dS / bound rows at sm offset od (scale 2^-8), B k^T rows at
   ok (KT apart) with a scale a dim and 32 keys at oks */
static void b3_dq8(sbuf *b, int n0, int n1, int KT, int BK, int od, int ok, int oks)
{
    for (int n = n0; n < n1; n++) sb(b, "        float dq%d_0 = 0.f, dq%d_1 = 0.f, dq%d_2 = 0.f, dq%d_3 = 0.f;\n", n, n, n, n);
    sb(b, "        { const uint8_t *const kts_ = sm8 + %d;\n", oks);
    for (int kc = 0; kc < BK / 32; kc++) {
        sb(b, "        { uint32_t a0, a1, a2, a3;\n          FA_LDM4(a0, a1, a2, a3, sa + %du + (uint32_t)((((w & 3) * 16 + (l & 15)) * %d + %d + (l >> 4) * 16)));\n", od, KT, kc * 32);
        for (int n = n0; n < n1; n += 2) {
            if (n + 1 < n1) {
                sb(b, "          { uint32_t b0, b1, b2, b3;\n            const uint32_t kb0 = kts_[(%d + g) * %d + %d], kb1 = kts_[(%d + g) * %d + %d];\n", n * 8, BK / 32, kc, n * 8 + 8, BK / 32, kc);
                sb(b, "            FA_LDM4(b0, b1, b2, b3, sa + %du + (uint32_t)((%d + (l & 7) + (l >> 4) * 8) * %d + %d + (l >> 3 & 1) * 16));\n", ok, n * 8, KT, kc * 32);
                sb(b, "            FA_MX8(dq%d_0, dq%d_1, dq%d_2, dq%d_3, a0, a1, a2, a3, b0, b1, 119u, kb0);\n", n, n, n, n);
                sb(b, "            FA_MX8(dq%d_0, dq%d_1, dq%d_2, dq%d_3, a0, a1, a2, a3, b2, b3, 119u, kb1); }\n", n + 1, n + 1, n + 1, n + 1);
            } else {
                sb(b, "          { uint32_t b0, b1;\n            const uint32_t kb0 = kts_[(%d + g) * %d + %d];\n", n * 8, BK / 32, kc);
                sb(b, "            FA_LDM2(b0, b1, sa + %du + (uint32_t)((%d + (l & 7)) * %d + %d + (l >> 3 & 1) * 16));\n", ok, n * 8, KT, kc * 32);
                sb(b, "            FA_MX8(dq%d_0, dq%d_1, dq%d_2, dq%d_3, a0, a1, a2, a3, b0, b1, 119u, kb0); }\n", n, n, n, n);
            }
        }
        sb(b, "        }\n");
    }
    sb(b, "        }\n");
}

/* the shared bytes of emit_bwd3: k, v (BK rows), q and dO (64 rows; twice when double-buffered), their rows' values ([3][64]
   floats, likewise), dS (BK x 72), the rows' scales */
static int b3_smem(const aplan *c, int *oV, int *oQ, int *oG, int *oR, int *oD, int *oS)
{
    const int nb = c->DB ? 2 : 1, KB = c->BK * c->KS * 2, QB = 64 * c->QS * 2;
    /* (f8b: v rows e4m3 KBv apart and their scales; a dO buffer: rows, scales, dO^T 80 apart, its scales) */
    const int VB = c->f8b ? (int)(r16((size_t)c->BK * c->KBv) + r16((size_t)c->BK * c->KCv)) : c->BK * c->VS * 2;
    const int GB = (c->f8b ? (int)(r16((size_t)64 * c->KBv) + r16((size_t)64 * c->KCv) + (size_t)c->Dvp * 80 + r16((size_t)c->Dvp * 2)) : 64 * c->VS * 2) +
                   (c->f8k ? c->Dp * 80 + (int)r16((size_t)c->Dp * 2) : 0);
    /* (f8k: dS / its row bound as e4m3 rows of the 64 queries, BK + 16 apart, not bf16 dS; the scales, then the row bounds' inverses;
       then k^T [Dp][BK + 16] and its scales) */
    const int v = KB, q = v + VB, g = q + nb * QB, r = g + nb * GB, d = r + nb * 768, sc = d + (c->f8k ? 64 * (c->BK + 16) : c->BK * 72 * 2);
    if (oV) *oV = v, *oQ = q, *oG = g, *oR = r, *oD = d, *oS = sc;
    return c->f8k ? sc + 512 + c->Dp * (c->BK + 16) + (int)r16((size_t)c->Dp * c->BK / 32) : sc + 256;
}

static void emit_bwd3(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    b3lay L;
    b3_lay(c, &L);
    const int BK = c->BK, NT = 32 * c->NW, DB = c->DB, nkb = (int)(L.Skp / BK);
    const int NO = c->Dvp / 8, NQ = c->Dp / 8, CQ = c->Dp / 8, CG = c->Dvp / 8;   /* (n tiles; 16-byte chunks a row) */
    const double sc = 1 / sqrt((double)c->D), sc2 = sc * 1.4426950408889634;
    const long long W = (long long)(c->Sq * c->D + c->Sk * c->D + c->Sk * c->Dv);
    const int GB8 = c->f8b ? (int)(r16((size_t)64 * c->KBv) + r16((size_t)64 * c->KCv) + (size_t)c->Dvp * 80 + r16((size_t)c->Dvp * 2)) : 64 * c->VS * 2;
    const int QB = 64 * c->QS * 2, GB = GB8 + (c->f8k ? c->Dp * 80 + (int)r16((size_t)c->Dp * 2) : 0), KT = BK + 16;
    const int KCv = c->KCv, KBv = c->KBv, CV8 = c->Dvp / 16, hv = c->Dvp % 32 != 0;
    const size_t gsc = r16((size_t)64 * KBv), gt = gsc + r16((size_t)64 * KCv), gts = gt + (size_t)c->Dvp * 80, vsc = r16((size_t)BK * KBv);
    int oV, oQ, oG, oR, oD, oS;
    b3_smem(c, &oV, &oQ, &oG, &oR, &oD, &oS);
    const int oK = oS + 512, oKs = oK + c->Dp * KT;   /* (f8k: k^T and its scales) */
    b3_scale_fn(b);
    header(b, p, ki, NT);
    sb(b, "    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(fa_sm), ka = sa, va = sa + %du, dsa_ = sa + %du;\n", oV, oD);
    sb(b, "    unsigned char *const sm8 = (unsigned char *)fa_sm;\n    uint16_t *const dss = (uint16_t *)(sm8 + %d);\n    float *const scl = (float *)(sm8 + %d);\n",
       oD, oS);
    sb(b, "    float *const out = b%d;\n    unsigned char *const P_ = (unsigned char *)b%d;\n", k->out, k->part - 1);
    sb(b, "    const int64_t v0 = blockIdx.x / %dll, j0 = blockIdx.x %% %dll * %d;\n", nkb, nkb, BK);
    sb(b, "    const uint16_t *const qg = (const uint16_t *)(P_ + %zu) + v0 * %lldll, *const gg = (const uint16_t *)(P_ + %zu) + v0 * %lldll;\n", L.oq,
       (long long)(L.Sqp * c->Dp), L.og, (long long)(L.Sqp * c->Dvp));
    sb(b, "    const uint16_t *const kg = (const uint16_t *)(P_ + %zu) + (v0 * %lldll + j0) * %d, *const vg = (const uint16_t *)(P_ + %zu) + (v0 * %lldll + j0) * %d;\n",
       L.ok, (long long)L.Skp, c->Dp, L.ov, (long long)L.Skp, c->Dvp);
    sb(b, "    const float *const rg = (const float *)(P_ + %zu) + v0 * %lldll;\n", L.orl, (long long)(3 * L.Sqp));
    sb(b, "    const unsigned *const mx = (const unsigned *)(P_ + %zu) + 2 * v0;\n", L.omx);
    sb(b, "    const float mk = nwc_float(mx[0]), mv = sqrtf(nwc_float(mx[1]));\n");
    sb(b, "    unsigned long long *const dq64 = (unsigned long long *)(P_ + %zu) + v0 * %lldll;\n    unsigned *const flg = (unsigned *)(P_ + %zu) + v0 * %lldll;\n", L.odq,
       (long long)(c->Sq * c->D), L.ofl, (long long)c->Sq);
    /* k and v, once */
    sb(b, "    for (int e = threadIdx.x; e < %d; e += %d) FA_CP(ka + (uint32_t)((e / %d * %d + e %% %d * 8) * 2), kg + e / %d * %d + e %% %d * 8);\n", BK * CQ, NT, CQ,
       c->KS, CQ, CQ, c->Dp, CQ);
    if (c->f8b) {
        sb(b, "    const uint8_t *const vg8 = P_ + %zu + (v0 * %lldll + j0) * %d, *const vs8 = P_ + %zu + (v0 * %lldll + j0) * %d;\n", L.ov8, (long long)L.Skp, c->Dvp, L.ovs8,
           (long long)L.Skp, KCv);
        sb(b, "    const uint8_t *const gg8 = P_ + %zu + v0 * %lldll, *const gs8 = P_ + %zu + v0 * %lldll;\n", L.og8, (long long)(L.Sqp * c->Dvp), L.ogs8, (long long)(L.Sqp * KCv));
        sb(b, "    const uint8_t *const gt8 = P_ + %zu + v0 * %lldll, *const gts8 = P_ + %zu + v0 * %lldll;\n", L.ogt, (long long)(L.Sqp * c->Dvp), L.ogts,
           (long long)(L.Sqp / 64 * c->Dvp * 2));
        sb(b, "    for (int e = threadIdx.x; e < %d; e += %d) FA_CP(va + (uint32_t)(e / %d * %d + e %% %d * 16), vg8 + e * 16);\n", BK * CV8, NT, CV8, KBv, CV8);
        sb(b, "    for (int e = threadIdx.x; e < %d; e += %d) FA_CP(va + %zuu + (uint32_t)e * 16u, vs8 + e * 16);\n", BK * KCv / 16, NT, vsc);
    } else
        sb(b, "    for (int e = threadIdx.x; e < %d; e += %d) FA_CP(va + (uint32_t)((e / %d * %d + e %% %d * 8) * 2), vg + e / %d * %d + e %% %d * 8);\n", BK * CG, NT, CG,
           c->VS, CG, CG, c->Dvp, CG);
    if (c->f8k) {
        sb(b, "    const uint8_t *const qtg = P_ + %zu + v0 * %lldll, *const qtsg = P_ + %zu + v0 * %lldll;\n", L.oqt, (long long)(L.Sqp * c->Dp), L.oqts, (long long)(L.Sqp / 32 * c->Dp));
        sb(b, "    { const uint8_t *const ktg = P_ + %zu + (v0 * %lldll + j0 / %d) * %d, *const ktsg = P_ + %zu + (v0 * %lldll + j0 / %d) * %d;\n", L.okt, (long long)(L.Skp / BK), BK,
           c->Dp * BK, L.okts, (long long)(L.Skp / BK), BK, c->Dp * BK / 32);
        sb(b, "      for (int e = threadIdx.x; e < %d; e += %d) FA_CP(sa + %du + (uint32_t)(e / %d * %d + e %% %d * 16), ktg + e * 16);\n", c->Dp * BK / 16, NT, oK, BK / 16, KT, BK / 16);
        sb(b, "      for (int e = threadIdx.x; e < %d; e += %d) FA_CP(sa + %du + (uint32_t)e * 16u, ktsg + e * 16); }\n", c->Dp * BK / 32 / 16, NT, oKs);
    }
    /* the query tiles that see the key tile */
    sb(b, "    int64_t ilo = 0, ihi = %lldll;\n", (long long)c->Sq);
    if (c->causal) sb(b, "    ilo = j0;\n");
    if (c->win) {
        sb(b, "    if (ihi > j0 + %d + %lldll) ihi = j0 + %d + %lldll;\n", BK - 1, (long long)c->win, BK - 1, (long long)c->win);
        sb(b, "    if (j0 - %lldll + 1 > ilo) ilo = (j0 - %lldll + 1) / 64 * 64;\n", (long long)c->win, (long long)c->win);
    }
    /* a query tile into buffer bf_: q, dO, its rows' values */
    sb(b, "#define FA_ISSUE(bf_, i_) { \\\n");
    sb(b, "        const uint32_t qa_ = sa + %du + (bf_) * %du, ga_ = sa + %du + (bf_) * %du, ra_ = sa + %du + (bf_) * 768u; \\\n", oQ, QB, oG, GB, oR);
    sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(qa_ + (uint32_t)((e / %d * %d + e %% %d * 8) * 2), qg + (i_) * %d + e / %d * %d + e %% %d * 8); \\\n",
       64 * CQ, NT, CQ, c->QS, CQ, c->Dp, CQ, c->Dp, CQ);
    if (c->f8b) {
        sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(ga_ + (uint32_t)(e / %d * %d + e %% %d * 16), gg8 + (i_) * %d + e * 16); \\\n", 64 * CV8, NT, CV8, KBv, CV8,
           c->Dvp);
        sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(ga_ + %zuu + (uint32_t)e * 16u, gs8 + (i_) * %d + e * 16); \\\n", 64 * KCv / 16, NT, gsc, KCv);
        sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(ga_ + %zuu + (uint32_t)(e / 4 * 80 + e %% 4 * 16), gt8 + (i_) * %d + e * 16); \\\n", c->Dvp * 4, NT, gt,
           c->Dvp);
        sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(ga_ + %zuu + (uint32_t)e * 16u, gts8 + (i_) / 64 * %d + e * 16); \\\n", c->Dvp * 2 / 16, NT, gts,
           c->Dvp * 2);
    } else
        sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(ga_ + (uint32_t)((e / %d * %d + e %% %d * 8) * 2), gg + (i_) * %d + e / %d * %d + e %% %d * 8); \\\n",
           64 * CG, NT, CG, c->VS, CG, c->Dvp, CG, c->Dvp, CG);
    if (c->f8k) {
        sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(ga_ + %du + (uint32_t)(e / 4 * 80 + e %% 4 * 16), qtg + (i_) * %d + e * 16); \\\n", c->Dp * 4, NT, GB8, c->Dp);
        sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) FA_CP(ga_ + %du + (uint32_t)e * 16u, qtsg + (i_) / 32 * %d + e * 16); \\\n", c->Dp * 2 / 16, NT, GB8 + c->Dp * 80, c->Dp);
    }
    sb(b, "        if (threadIdx.x < 48) FA_CP(ra_ + threadIdx.x * 16u, rg + (i_) * 3 + threadIdx.x * 4); }\n");
    sb(b, "    if (ilo < ihi) FA_ISSUE(0, ilo);\n    asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n");
    sb(b, "    asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n    __syncthreads();\n");
    a_frags(b, "kf", "ka", "w * 16", c->KS, c->Dp, 4);
    if (c->f8b) {
        sb(b, "    const uint8_t *const vsc_ = sm8 + %d + %zu;\n", oV, vsc);
        for (int kc = 0; kc < KCv; kc++) {
            sb(b, "    uint32_t vf%d_0, vf%d_1, vf%d_2 = 0u, vf%d_3 = 0u;\n", kc, kc, kc, kc);
            if (hv && kc == KCv - 1)
                sb(b, "    FA_LDM2(vf%d_0, vf%d_1, va + (uint32_t)((w * 16 + (l & 15)) * %d + %d));\n", kc, kc, KBv, kc * 32);
            else
                sb(b, "    FA_LDM4(vf%d_0, vf%d_1, vf%d_2, vf%d_3, va + (uint32_t)((w * 16 + (l & 15)) * %d + %d + (l >> 4) * 16));\n", kc, kc, kc, kc, KBv, kc * 32);
            sb(b, "    const uint32_t vsa%d = t == 0 ? vsc_[(w * 16 + g) * %d + %d] : t == 1 ? vsc_[(w * 16 + g + 8) * %d + %d] : 0u;\n", kc, KCv, kc, KCv, kc);
        }
    } else
        a_frags(b, "vf", "va", "w * 16", c->VS, c->Dvp, 4);
    zero_acc(b, "dv", NO, 4);
    zero_acc(b, "dk", NQ, 4);
    const int fastk = !c->causal && !c->win && k->at[3] < 0 && !getenv("NWC_ATTN_MASKALL");
    sb(b, "    int bf = 0;\n    for (int64_t i0 = ilo; i0 < ihi; i0 += 64%s) {\n", DB ? ", bf ^= 1" : "");
    /* (double-buffered: the next tile's copies issued now, a whole tile ahead; single: once this tile's q and dO are read,
       after dK - over the dq products and adds) */
    if (DB) sb(b, "        if (i0 + 64 < ihi) FA_ISSUE(bf ^ 1, i0 + 64);\n        asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n");
    sb(b, "        const uint32_t qa = sa + %du + bf * %du, ga = sa + %du + bf * %du;\n", oQ, QB, oG, GB);
    sb(b, "        const float *const lse2 = (const float *)(sm8 + %d + bf * 768), *const dsum = lse2 + 64;\n", oR);
    if (c->f8k) {   /* (dS's bound a row: sc (|dO| max|v| + |D|) - P <= 1; dS / it to e4m3 x 256, dq times it) */
        sb(b, "        if (threadIdx.x < 64) { const float bd = %af * (lse2[128 + threadIdx.x] * mv + fabsf(dsum[threadIdx.x]));\n", sc);
        sb(b, "          scl[threadIdx.x] = fa_dqs(lse2[128 + threadIdx.x], dsum[threadIdx.x], mk, mv, %af, %af) * fmaxf(bd, 1e-30f); }\n", sc,
           b3_lim(c) / 1024);
    } else
        sb(b, "        if (threadIdx.x < 64) scl[threadIdx.x] = fa_dqs(lse2[128 + threadIdx.x], dsum[threadIdx.x], mk, mv, %af, %af);\n", sc, b3_lim(c) / 1024);
    s_tile(b, "s", "kf", "qa", c->QS, c->Dp);
    /* (a key tile wholly inside the keys, no causal or window limit, no mask: only scaled; queries past the end have lse2
       1e30, P 0) */
    if (fastk) {
        sb(b, "        if (j0 + %d <= %lldll) {\n", BK, (long long)c->Sk);
        for (int n = 0; n < 8; n++) sb(b, "            s%d_0 *= %af, s%d_1 *= %af, s%d_2 *= %af, s%d_3 *= %af;\n", n, sc2, n, sc2, n, sc2, n, sc2);
        sb(b, "        } else {\n");
    }
    s_mask(b, k, c, "j0 + w * 16", "i0", 1);
    if (fastk) sb(b, "        }\n");
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) sb(b, "        s%d_%d = fa_ex2(s%d_%d - lse2[%d + 2 * t]);\n", n, e, n, e, n * 8 + (e & 1));
    s_to_a(b, "s", "pa");
    if (c->f8b) {
        /* dV += P dO: P x 256 in e4m3 (scale 2^-8), dO^T rows of the tile with a scale a column and 32 queries */
        sb(b, "        const uint8_t *const gs_ = sm8 + %d + bf * %d + %zu, *const gts_ = sm8 + %d + bf * %d + %zu;\n", oG, GB, gsc, oG, GB, gts);
        for (int kk = 0; kk < 2; kk++) {
            const int a4 = 4 * kk;
            sb(b, "        { const uint32_t pa0 = fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) | fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) << 16;\n", a4, a4, a4 + 1, a4 + 1);
            sb(b, "          const uint32_t pa1 = fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) | fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) << 16;\n", a4, a4, a4 + 1, a4 + 1);
            sb(b, "          const uint32_t pa2 = fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) | fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) << 16;\n", a4 + 2, a4 + 2, a4 + 3, a4 + 3);
            sb(b, "          const uint32_t pa3 = fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) | fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) << 16;\n", a4 + 2, a4 + 2, a4 + 3, a4 + 3);
            for (int n = 0; n < NO; n += 2) {
                sb(b, "          { uint32_t b0, b1, b2, b3;\n");
                sb(b, "            const uint32_t vb0 = gts_[(%d + g) * 2 + %d], vb1 = gts_[(%d + g) * 2 + %d];\n", n * 8, kk, n * 8 + 8, kk);
                sb(b, "            FA_LDM4(b0, b1, b2, b3, ga + %zuu + (uint32_t)((%d + (l & 7) + (l >> 4) * 8) * 80 + %d + (l >> 3 & 1) * 16));\n", gt, n * 8, kk * 32);
                sb(b, "            FA_MX8(dv%d_0, dv%d_1, dv%d_2, dv%d_3, pa0, pa1, pa2, pa3, b0, b1, 119u, vb0);\n", n, n, n, n);
                sb(b, "            FA_MX8(dv%d_0, dv%d_1, dv%d_2, dv%d_3, pa0, pa1, pa2, pa3, b2, b3, 119u, vb1); }\n", n + 1, n + 1, n + 1, n + 1);
            }
            sb(b, "        }\n");
        }
        /* dP = V dO^T: v's rows (A) and dO's rows (B), e4m3 with a scale a row and 32 head dims */
        for (int n = 0; n < 8; n++) sb(b, "        float dp%d_0 = 0.f, dp%d_1 = 0.f, dp%d_2 = 0.f, dp%d_3 = 0.f;\n", n, n, n, n);
        for (int kc = 0; kc < KCv; kc++)
            for (int n = 0; n < 8; n += 2) {
                sb(b, "        { uint32_t b0, b1 = 0u, b2, b3 = 0u;\n");
                sb(b, "          const uint32_t kb0 = gs_[(%d + g) * %d + %d], kb1 = gs_[(%d + g) * %d + %d];\n", n * 8, KCv, kc, n * 8 + 8, KCv, kc);
                if (hv && kc == KCv - 1)
                    sb(b, "          FA_LDM2(b0, b2, ga + (uint32_t)((%d + (l & 7) + (l >> 3 & 1) * 8) * %d + %d));\n", n * 8, KBv, kc * 32);
                else
                    sb(b, "          FA_LDM4(b0, b1, b2, b3, ga + (uint32_t)((%d + (l & 7) + (l >> 4) * 8) * %d + %d + (l >> 3 & 1) * 16));\n", n * 8, KBv, kc * 32);
                sb(b, "          FA_MX8(dp%d_0, dp%d_1, dp%d_2, dp%d_3, vf%d_0, vf%d_1, vf%d_2, vf%d_3, b0, b1, vsa%d, kb0);\n", n, n, n, n, kc, kc, kc, kc, kc);
                sb(b, "          FA_MX8(dp%d_0, dp%d_1, dp%d_2, dp%d_3, vf%d_0, vf%d_1, vf%d_2, vf%d_3, b2, b3, vsa%d, kb1); }\n", n + 1, n + 1, n + 1, n + 1, kc, kc, kc, kc, kc);
            }
    } else {
        pv_tile(b, "dv", "pa", "ga", c->VS, NO);
        s_tile(b, "dp", "vf", "ga", c->VS, c->Dvp);
    }
    for (int n = 0; n < 8; n++)
        for (int e = 0; e < 4; e++) sb(b, "        dp%d_%d = s%d_%d * (dp%d_%d - dsum[%d + 2 * t]) * %af;\n", n, e, n, e, n, e, n * 8 + (e & 1), sc);
    if (c->f8k) {
        /* dK += dS Q: dS's rows e4m3 with a scale a 32-query block (a quad's largest magnitude), q^T of the tile */
        sb(b, "        { const uint8_t *const qts_ = sm8 + %d + bf * %d + %d;\n", oG, GB, GB8 + c->Dp * 80);
        for (int kk = 0; kk < 2; kk++) {
            const int a4 = 4 * kk;
            sb(b, "        { float a0_ = 0.f, a1_ = 0.f;\n");
            for (int n = a4; n < a4 + 4; n++) sb(b, "          a0_ = fmaxf(a0_, fmaxf(fabsf(dp%d_0), fabsf(dp%d_1))), a1_ = fmaxf(a1_, fmaxf(fabsf(dp%d_2), fabsf(dp%d_3)));\n", n, n, n, n);
            sb(b, "          a0_ = fmaxf(a0_, __shfl_xor_sync(0xffffffffu, a0_, 1)), a1_ = fmaxf(a1_, __shfl_xor_sync(0xffffffffu, a1_, 1));\n");
            sb(b, "          a0_ = fmaxf(a0_, __shfl_xor_sync(0xffffffffu, a0_, 2)), a1_ = fmaxf(a1_, __shfl_xor_sync(0xffffffffu, a1_, 2));\n");
            sb(b, "          const int e0_ = nwc_mx_e(nwc_bits(a0_), 0), e1_ = nwc_mx_e(nwc_bits(a1_), 0);\n");
            sb(b, "          const float m0_ = nwc_float((uint32_t)(127 - e0_) << 23), m1_ = nwc_float((uint32_t)(127 - e1_) << 23);\n");
            sb(b, "          const uint32_t sa_ = t == 0 ? (uint32_t)(e0_ + 127) : t == 1 ? (uint32_t)(e1_ + 127) : 0u;\n");
            sb(b, "          const uint32_t pa0 = fa_e4(dp%d_0 * m0_, dp%d_1 * m0_) | fa_e4(dp%d_0 * m0_, dp%d_1 * m0_) << 16;\n", a4, a4, a4 + 1, a4 + 1);
            sb(b, "          const uint32_t pa1 = fa_e4(dp%d_2 * m1_, dp%d_3 * m1_) | fa_e4(dp%d_2 * m1_, dp%d_3 * m1_) << 16;\n", a4, a4, a4 + 1, a4 + 1);
            sb(b, "          const uint32_t pa2 = fa_e4(dp%d_0 * m0_, dp%d_1 * m0_) | fa_e4(dp%d_0 * m0_, dp%d_1 * m0_) << 16;\n", a4 + 2, a4 + 2, a4 + 3, a4 + 3);
            sb(b, "          const uint32_t pa3 = fa_e4(dp%d_2 * m1_, dp%d_3 * m1_) | fa_e4(dp%d_2 * m1_, dp%d_3 * m1_) << 16;\n", a4 + 2, a4 + 2, a4 + 3, a4 + 3);
            for (int n = 0; n < NQ; n += 2) {
                sb(b, "          { uint32_t b0, b1, b2, b3;\n");
                sb(b, "            const uint32_t vb0 = qts_[(%d + g) * 2 + %d], vb1 = qts_[(%d + g) * 2 + %d];\n", n * 8, kk, n * 8 + 8, kk);
                sb(b, "            FA_LDM4(b0, b1, b2, b3, ga + %du + (uint32_t)((%d + (l & 7) + (l >> 4) * 8) * 80 + %d + (l >> 3 & 1) * 16));\n", GB8, n * 8, kk * 32);
                sb(b, "            FA_MX8(dk%d_0, dk%d_1, dk%d_2, dk%d_3, pa0, pa1, pa2, pa3, b0, b1, sa_, vb0);\n", n, n, n, n);
                sb(b, "            FA_MX8(dk%d_0, dk%d_1, dk%d_2, dk%d_3, pa0, pa1, pa2, pa3, b2, b3, sa_, vb1); }\n", n + 1, n + 1, n + 1, n + 1);
            }
            sb(b, "        }\n");
        }
        /* dS / its row bound x 256 as e4m3 into the queries' rows (dQ's A, scale 2^-8) */
        /* (the bounds from the tile's rows' values here, not scl: written by two warps at the tile's start, no barrier between) */
        sb(b, "        uint8_t *const ds8 = sm8 + %d;\n", oD);
        for (int n = 0; n < 8; n++)
            for (int e = 0; e < 2; e++)
                sb(b, "        const float bq%d_%d = __fdividef(256.f, fmaxf(%af * (lse2[128 + %d + 2 * t] * mv + fabsf(dsum[%d + 2 * t])), 1e-30f));\n", n, e, sc, n * 8 + e, n * 8 + e);
        for (int n = 0; n < 8; n++)
            for (int e = 0; e < 4; e++)
                sb(b, "        ds8[(%d + 2 * t) * %d + w * 16 + g + %d] = (uint8_t)fa_e4(dp%d_%d * bq%d_%d, 0.f);\n", n * 8 + (e & 1), KT, (e >> 1) * 8, n, e, n, e & 1);
        sb(b, "        }\n");
    } else {
    s_to_a(b, "dp", "da");
    pv_tile(b, "dk", "da", "qa", c->QS, NQ);
    }
    for (int kk = 0; kk < 4 && !c->f8k; kk++)
        sb(b, "        *(uint32_t *)(dss + (w * 16 + g) * 72 + %d + 2 * t) = da%d_0, *(uint32_t *)(dss + (w * 16 + g + 8) * 72 + %d + 2 * t) = da%d_1, "
              "*(uint32_t *)(dss + (w * 16 + g) * 72 + %d + 2 * t) = da%d_2, *(uint32_t *)(dss + (w * 16 + g + 8) * 72 + %d + 2 * t) = da%d_3;\n",
           16 * kk, kk, 16 * kk, kk, 16 * kk + 8, kk, 16 * kk + 8, kk);
    sb(b, "        __syncthreads();\n");
    if (!DB) sb(b, "        if (i0 + 64 < ihi) FA_ISSUE(0, i0 + 64);\n        asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n");
    /* dq: warp w queries (w & 3) 16..; 8 warps: n tiles of its half (w >> 2) */
    const int nh = c->NW / 4, h = NQ / nh;
    for (int half = 0; half < nh; half++) {
        const int n0 = half * h, n1 = half == nh - 1 ? NQ : n0 + h;
        if (nh > 1) sb(b, "        %sif ((w >> 2) == %d) {\n", half ? "else " : "", half);
        else sb(b, "        {\n");
        if (c->f8k) b3_dq8(b, n0, n1, KT, BK, oD, oK, oKs);
        else b3_dq(b, n0, n1, c->KS, BK, "(w & 3) * 16");
        sb(b, "        {\n            const int64_t ia = i0 + (w & 3) * 16 + g;\n");
        sb(b, "            unsigned long long *const d0 = dq64 + ia * %lldll, *const d1 = d0 + %lldll;\n", (long long)c->D, 8 * (long long)c->D);
        sb(b, "            const float s0 = scl[(w & 3) * 16 + g], s1 = scl[(w & 3) * 16 + g + 8];\n            int bad0 = 0, bad1 = 0;\n");
        for (int n = n0; n < n1; n++)
            for (int e = 0; e < 4; e++) {
                const int col = n * 8 + (e & 1), hh = e >> 1;
                sb(b, "            if (ia + %d < %lldll", hh * 8, (long long)c->Sq);
                if (col + 7 >= c->D) sb(b, " && %d + 2 * t < %lld", col, (long long)c->D);
                sb(b, ") { const float x_ = dq%d_%d * s%d; if (fabsf(x_) < %af) atomicAdd(d%d + %d + 2 * t, (unsigned long long)(long long)x_); else bad%d = 1; }\n",
                   n, e, hh, b3_lim(c), hh, col, hh);
            }
        sb(b, "            if (bad0) atomicOr(flg + ia, 1u);\n            if (bad1) atomicOr(flg + ia + 8, 1u);\n        }\n        }\n");
    }
    sb(b, "        asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n        __syncthreads();\n    }\n#undef FA_ISSUE\n");
    sb(b, "    const int64_t ja = j0 + w * 16 + g;\n");
    sb(b, "    float *const dk = out + v0 * %lldll + %lldll, *const dv = dk + %lldll;\n", W, (long long)(c->Sq * c->D), (long long)(c->Sk * c->D));
    store_acc(b, "dk", NQ, "dk", "ja", c->D, c->Sk, c->D, "1.f", "1.f");
    store_acc(b, "dv", NO, "dv", "ja", c->Dv, c->Sk, c->Dv, "1.f", "1.f");
    sb(b, "}\n");
    attn_prep(b, p, ki, c, &L);
    attn_fin3(b, p, ki, c, &L);
}
size_t nwc_attn_part_bytes(const kern *k, size_t *zb)
{
    aplan c;
    plan(k, &c);
    if (!c.bwd) {   /* (emit_fwd2: k and v as bf16 rows, nothing cleared) */
        const int64_t Skp = (c.Sk + 63) / 64 * 64;
        if (zb) *zb = 0;
        if (c.f8) return (size_t)(c.B * Skp / 64) * f8_rec(&c, 0, nullptr, nullptr, nullptr) + (c.preq ? (size_t)(c.B * c.nqt) * f8_qrec(&c) : 0);
        return (size_t)(2 * c.B * Skp * (c.Dp + c.Dvp));
    }
    b3lay L;
    c.fa2 = 3;
    b3_lay(&c, &L);
    if (zb) *zb = L.zb;
    return L.total;
}
void nwc_attn_prep_grid(const kern *k, unsigned g[3])
{
    aplan c;
    plan(k, &c);
    if (!c.bwd) {   /* (bf16: a thread a column pair; fp8: 8 columns of k, then a column and 32 keys of v) */
        const int64_t Skp = (c.Sk + 63) / 64 * 64, n = c.f8 ? (c.B * Skp * (c.qkb ? c.Dp / 2 : c.KC * 4) + 31) / 32 * 32 + (c.pvb ? c.B * Skp * c.Dvp / 2 : c.B * Skp / 32 * c.Dvp) : c.B * Skp * (c.Dp + c.Dvp) / 2;
        const int64_t nq = c.f8 && c.preq ? (c.B * c.nqt * 64 * c.KC * 4 + 31) / 32 * 32 : 0;
        g[0] = (unsigned)((n + nq + 255) / 256), g[1] = g[2] = 1;
        return;
    }
    b3lay L;
    b3_lay(&c, &L);
    g[0] = (unsigned)((c.B * (L.Sqp + L.Skp) + b3_twarps(&c, &L) + 7) / 8), g[1] = g[2] = 1;   /* (a warp a row; f8b: then a thread a dO^T column of 32 queries) */
}

char *nwc_emit_cu_attn(const jprog *p, int ki)
{
    if (nwc_attn_simt(&p->k[ki])) {
        splan s;
        splan_of(&p->k[ki], &s);
        sbuf b = {0};
        if (s.bwd) emit_bwd32(&b, p, ki, &s);
        else emit_fwd32(&b, p, ki, &s);
        return b.s;
    }
    aplan c;
    plan(&p->k[ki], &c);
    sbuf b = {0};
    AHF = p->k[ki].phf && !c.f8 && !c.bwd;
    if (c.fa2 == 3) emit_bwd3(&b, p, ki, &c);
    else if (c.fa2) emit_bwd2(&b, p, ki, &c);
    else if (c.bwd) emit_bwd(&b, p, ki, &c);
    else if (c.f8 && c.pre && p->k[ki].part) emit_fwd8b(&b, p, ki, &c);
    else if (c.f8) emit_fwd8(&b, p, ki, &c);
    else if (c.pre && p->k[ki].part) emit_fwd2(&b, p, ki, &c);
    else emit_fwd(&b, p, ki, &c);
    return b.s;
}
