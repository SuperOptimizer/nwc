/* The GPU's flash attention on the tensor cores (lower.c attn_kernel; NWC_GEMM=bf16, head dims up to 128).
   Forward: a block of 4 warps owns 64 queries of one batch entry (a warp 16), their q in registers as bf16 mma fragments; per
   tile of 64 keys it stages k and v (their fused expressions evaluated on the way, rounded to bf16) into shared memory,
   S = q k^T by mma m16n8k16, scaled, masked (the mask's expression evaluated per score), softmaxed online in registers
   (base 2, the running max and sum per row), and P, rounded to bf16 straight from the accumulators, times v into the output
   accumulators. Out: o / l and the row's log-sum-exp. Nothing of S x S is stored.
   fp8 forward (kern dc[8]: NWC_ACT=fp8): q and k rows rounded to e4m3 with a ue8m0 scale per row (over the head dim), v per
   key tile with one scale, transposed into shared memory (keys along a row, in the order of the m16n8k32 fragments the
   accumulators give P in); S and P v on the block-scaled m16n8k32 kind::mxf8f6f4 mma, P scaled by 256 into e4m3. The
   operands are staged as bf16 into a scratch tile first (the scales need a row's / the tile's largest value).
   Backward (FA2, no atomics): blocks of two kinds in one launch. A key block (64 keys, a warp 16) keeps its k and v in
   registers and walks the query tiles: S^T = k q^T, P^T from the forward's log-sum-exp, dV += P^T dO, dP^T = v dO^T,
   dS^T = P^T (dP^T - rowsum(dO o)), dK += dS^T q. A query block walks the key tiles: S, P, dP = dO v^T, dS, dQ += dS k. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
    int f8, Dp8, QB, VB, SS, two;   /* fp8: head dim padded to 32; q / k, v^T row strides in bytes; the scratch's in bf16;
                                       k and v their own scratch */
} aplan;

static void plan(const kern *k, aplan *c)
{
    memset(c, 0, sizeof *c);
    c->B = k->dc[0], c->Sq = k->dc[1], c->Sk = k->dc[2], c->D = k->dc[3], c->Dv = k->dc[4], c->causal = k->dc[5], c->win = k->dc[6];
    c->bwd = (int)k->dc[7];
    c->Dp = rup((int)c->D, 16), c->Dvp = rup((int)c->Dv, 16);
    c->QS = c->Dp + 8, c->KS = c->Dp + 8, c->VS = c->Dvp + 8;   /* (rows 16 bytes apart mod 128: conflict-free ldmatrix) */
    c->nqt = (c->Sq + 63) / 64, c->nkt = (c->Sk + 63) / 64;
    /* forward: q, k, v tiles; backward: q, dO, k, v tiles and per query its log-sum-exp and rowsum(dO o) */
    c->smem = (size_t)64 * 2 * (c->QS + c->KS + c->VS);
    if (c->bwd) c->smem = (size_t)64 * 2 * (c->QS + c->KS + 2 * c->VS) + 64 * 8;
    c->f8 = !c->bwd && (int)k->dc[8];
    if (c->f8) {
        c->Dp8 = rup((int)c->D, 32), c->QB = c->Dp8 + 16, c->VB = 64 + 16;
        c->SS = (c->Dp8 > c->Dvp ? c->Dp8 : c->Dvp) + 8;
        const size_t base = (size_t)64 * c->QB * 2 + (size_t)c->Dvp * c->VB + 64 * 4 * 2 + 16, scr = (size_t)64 * c->SS * 2;
        c->two = base + 2 * scr <= 48 * 1024;
        c->smem = base + scr * (c->two ? 2 : 1);
    }
}

int nwc_attn_tc(const kern *k)
{
    const char *g = getenv("NWC_GEMM");
    return k->kind == K_ATTN && g && !strcmp(g, "bf16") && k->dc[3] <= 128 && k->dc[4] <= 128;
}

void nwc_attn_grid(const kern *k, unsigned grid[3], unsigned block[3], size_t *smem)
{
    aplan c;
    plan(k, &c);
    const int64_t n = c.B * (c.bwd ? c.nqt + c.nkt : c.nqt);
    grid[0] = (unsigned)n, grid[1] = grid[2] = 1, block[0] = 128, block[1] = block[2] = 1, *smem = c.smem;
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
   stride st) as bf16 pairs: row variable rv, column variable cv */
static void stage(sbuf *b, const kern *k, int root, const char *sm, int st, int cp, int64_t cols, const char *r0, int64_t n, const char *rv,
                  const char *cv, int ind)
{
    sb(b, "%*sfor (int e = threadIdx.x; e < %d; e += 128) {\n", ind, "", 64 * cp / 2);
    sb(b, "%*s    const int r = e / %d, c = e %% %d * 2;\n%*s    const int64_t %s = %s + r;\n", ind, "", cp / 2, cp / 2, ind, "", rv, r0);
    sb(b, "%*s    float x0 = 0.0f, x1 = 0.0f;\n%*s    if (%s < %lldll) {\n", ind, "", ind, "", rv, (long long)n);
    sb(b, "%*s        if (c < %lld) {\n%*s            const int64_t %s = c;\n", ind, "", (long long)cols, ind, "", cv);
    value(b, k, root, "x0 =", ind + 12);
    sb(b, "%*s        }\n%*s        if (c + 1 < %lld) {\n%*s            const int64_t %s = c + 1;\n", ind, "", ind, "", (long long)cols, ind, "", cv);
    value(b, k, root, "x1 =", ind + 12);
    sb(b, "%*s        }\n%*s    }\n%*s    *(uint32_t *)(%s + r * %d + c) = fa_pk(x0, x1);\n%*s}\n", ind, "", ind, "", ind, "", sm, st, ind, "");
}

static void header(sbuf *b, const jprog *p, int ki)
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
          "#define FA_LDM4T(r0, r1, r2, r3, a) asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%0,%%1,%%2,%%3}, [%%4];\" : "
          "\"=r\"(r0), \"=r\"(r1), \"=r\"(r2), \"=r\"(r3) : \"r\"(a))\n"
          "F float fa_ex2(float x) { float y; asm(\"ex2.approx.ftz.f32 %%0, %%1;\" : \"=f\"(y) : \"f\"(x)); return y; }\n"
          "F uint32_t fa_e4(float lo, float hi) {\n"
          "    unsigned short d;\n"
          "    asm(\"cvt.rn.satfinite.e4m3x2.f32 %%0, %%1, %%2;\" : \"=h\"(d) : \"f\"(hi), \"f\"(lo));\n"
          "    return d; }\n"
          "#define FA_MX8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb) asm volatile(\"mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
          "{%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3}, %%10, {0, 0}, %%11, {0, 0};\" : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3) : "
          "\"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1), \"r\"((uint32_t)(sa)), \"r\"((uint32_t)(sb)))\n"
          "#endif\n");
    sb(b, "extern \"C\" __global__ void __launch_bounds__(128, 1) k%d(", ki);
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
    if (c->causal) sb(b, "%*sif (jhi > %s + 64) jhi = %s + 64;\n", ind, "", i0, i0);
    if (c->win) {
        sb(b, "%*sif (jhi > %s + 63 + %lldll) jhi = %s + 63 + %lldll;\n", ind, "", i0, (long long)c->win, i0, (long long)c->win);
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
    for (int kk = 0; kk < 4; kk++) {
        const int n0 = 2 * kk, n1 = 2 * kk + 1;
        sb(b, "        const uint32_t %s%d_0 = fa_pk(%s%d_0, %s%d_1), %s%d_1 = fa_pk(%s%d_2, %s%d_3), %s%d_2 = fa_pk(%s%d_0, %s%d_1), "
              "%s%d_3 = fa_pk(%s%d_2, %s%d_3);\n",
           pa, kk, s, n0, s, n0, pa, kk, s, n0, s, n0, pa, kk, s, n1, s, n1, pa, kk, s, n1, s, n1);
    }
}

/* the scores s<n>_<e> of a warp tile (rows rb + g + 8 (e >> 1), columns cb + 8 n + 2 t + (e & 1); tr 0: rows are queries,
   columns keys; 1: rows keys) scaled to base 2 and masked; hidden ones -1e30 */
static void s_mask(sbuf *b, const kern *k, const aplan *c, const char *rb, const char *cb, int tr)
{
    const double sc = 1 / sqrt((double)c->D) * 1.4426950408889634;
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

static void emit_fwd(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    const int NO = c->Dvp / 8;
    header(b, p, ki);
    sb(b, "    const int64_t v0 = blockIdx.x / %lldll, i0 = blockIdx.x %% %lldll * 64;\n", (long long)c->nqt, (long long)c->nqt);
    sb(b, "    uint16_t *const qs = fa_sm, *const ks = qs + %d, *const vs = ks + %d;\n", 64 * c->QS, 64 * c->KS);
    sb(b, "    const uint32_t qa = (uint32_t)__cvta_generic_to_shared(qs), ka = qa + %du, va = ka + %du;\n", 128 * c->QS, 128 * c->KS);
    stage(b, k, k->at[0], "qs", c->QS, c->Dp, c->D, "i0", c->Sq, "v1", "v3", 4);
    sb(b, "    __syncthreads();\n");
    a_frags(b, "qf", "qa", "w * 16", c->QS, c->Dp, 4);
    zero_acc(b, "o", NO, 4);
    sb(b, "    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;\n");
    key_range(b, c, "i0", 4);
    sb(b, "    for (int64_t j0 = jlo; j0 < jhi; j0 += 64) {\n        __syncthreads();\n");
    stage(b, k, k->at[1], "ks", c->KS, c->Dp, c->D, "j0", c->Sk, "v2", "v3", 8);
    stage(b, k, k->at[2], "vs", c->VS, c->Dvp, c->Dv, "j0", c->Sk, "v2", "v4", 8);
    sb(b, "        __syncthreads();\n");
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

/* backward: stage a query tile i0 (q, dO) and its rows' base-2 log-sum-exp (1e30 for a row with every key hidden) and
   rowsum(dO o) (two threads a row) */
static void bwd_qtile(sbuf *b, const kern *k, const aplan *c, int ind)
{
    stage(b, k, k->at[0], "qs", c->QS, c->Dp, c->D, "i0", c->Sq, "v1", "v3", ind);
    stage(b, k, k->at[6], "gs", c->VS, c->Dvp, c->Dv, "i0", c->Sq, "v1", "v4", ind);
    sb(b, "%*s{\n%*s    const int r = threadIdx.x >> 1;\n%*s    const int64_t v1 = i0 + r;\n%*s    float ls = 1e30f, ds = 0.f;\n", ind, "", ind, "", ind, "",
       ind, "");
    sb(b, "%*s    if (v1 < %lldll) {\n", ind, "", (long long)c->Sq);
    sb(b, "%*s        for (int64_t v4 = threadIdx.x & 1; v4 < %lldll; v4 += 2) {\n%*s            float x, y;\n", ind, "", (long long)c->Dv, ind, "");
    value(b, k, k->at[6], "x =", ind + 12);
    value(b, k, k->at[4], "y =", ind + 12);
    sb(b, "%*s            ds += x * y;\n%*s        }\n%*s        float lse;\n", ind, "", ind, "", ind, "");
    value(b, k, k->at[5], "lse =", ind + 8);
    sb(b, "%*s        if (lse > -1e30f) ls = lse * 1.44269504f;\n%*s    }\n", ind, "", ind, "");
    sb(b, "%*s    ds += __shfl_xor_sync(0xffffffffu, ds, 1);\n", ind, "");
    sb(b, "%*s    if (!(threadIdx.x & 1)) lse2[r] = ls, dsum[r] = ds;\n%*s}\n", ind, "", ind, "");
}

static void emit_bwd(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    const int NO = c->Dvp / 8, NQ = c->Dp / 8;
    const double sc = 1 / sqrt((double)c->D);
    const long long W = (long long)(c->Sq * c->D + c->Sk * c->D + c->Sk * c->Dv);
    header(b, p, ki);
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
    /* ---- query blocks ---- */
    sb(b, "    } else {\n");
    sb(b, "    const int64_t bq = blockIdx.x - %lldll, v0 = bq / %lldll, i0 = bq %% %lldll * 64;\n", (long long)(c->B * c->nkt), (long long)c->nqt,
       (long long)c->nqt);
    bwd_qtile(b, k, c, 4);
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
    sb(b, "    }\n}\n");
}

/* fp8: the scratch's 64 rows (cols bf16 columns) to e4m3 rows of dst (stride QB bytes), a ue8m0 scale each into sc[] (two
   threads a row) */
static void f8_rows(sbuf *b, const aplan *c, const char *scr, const char *dst, const char *sc, int ind)
{
    sb(b, "%*s{\n%*s    const int r = threadIdx.x >> 1, h = threadIdx.x & 1;\n", ind, "", ind, "");
    sb(b, "%*s    const uint32_t *const sr = (const uint32_t *)(%s + r * %d);\n%*s    uint32_t am = 0;\n", ind, "", scr, c->SS, ind, "");
    sb(b, "%*s    for (int q = h; q < %d; q += 2) {\n", ind, "", c->Dp8 / 2);
    sb(b, "%*s        const uint32_t u = sr[q], a = (u << 16) & 0x7fffffffu, e = u & 0x7fff0000u;\n", ind, "");
    sb(b, "%*s        am = a > am ? a : am, am = e > am ? e : am;\n%*s    }\n", ind, "", ind, "");
    sb(b, "%*s    { const uint32_t o = __shfl_xor_sync(0xffffffffu, am, 1); am = o > am ? o : am; }\n", ind, "");
    sb(b, "%*s    const int qe = nwc_mx_e(am, 0);\n%*s    const float m = nwc_float((uint32_t)(127 - qe) << 23);\n", ind, "", ind, "");
    sb(b, "%*s    for (int q = h; q < %d; q += 2) {\n        const uint32_t u = sr[q];\n", ind, "", c->Dp8 / 2);
    sb(b, "%*s        *(uint16_t *)(%s + r * %d + 2 * q) = (uint16_t)fa_e4(nwc_float(u << 16) * m, nwc_float(u & 0xffff0000u) * m);\n%*s    }\n", ind,
       "", dst, c->QB, ind, "");
    sb(b, "%*s    if (!h) %s[r] = qe + 127;\n%*s}\n", ind, "", sc, ind, "");
}

/* fp8: S (8 tiles s<n>) = q (fragments qf<kc>, row scales sa) k^T (k8 at shared ka, its key scales kb<n>) */
static void f8_s_tile(sbuf *b, const aplan *c)
{
    for (int n = 0; n < 8; n++) sb(b, "        float s%d_0 = 0.f, s%d_1 = 0.f, s%d_2 = 0.f, s%d_3 = 0.f;\n", n, n, n, n);
    for (int kc = 0; kc < c->Dp8 / 32; kc++)
        for (int n = 0; n < 8; n += 2) {
            sb(b, "        { uint32_t b0, b1, b2, b3;\n");
            sb(b, "          FA_LDM4(b0, b1, b2, b3, ka + (uint32_t)((%d + (l & 7) + (l >> 4) * 8) * %d + %d + (l >> 3 & 1) * 16));\n", n * 8, c->QB, kc * 32);
            sb(b, "          FA_MX8(s%d_0, s%d_1, s%d_2, s%d_3, qf%d_0, qf%d_1, qf%d_2, qf%d_3, b0, b1, sa, kb%d);\n", n, n, n, n, kc, kc, kc, kc, n);
            sb(b, "          FA_MX8(s%d_0, s%d_1, s%d_2, s%d_3, qf%d_0, qf%d_1, qf%d_2, qf%d_3, b2, b3, sa, kb%d); }\n", n + 1, n + 1, n + 1, n + 1, kc, kc,
               kc, kc, n + 1);
        }
}

static void emit_fwd8(sbuf *b, const jprog *p, int ki, const aplan *c)
{
    const kern *k = &p->k[ki];
    const int NO = c->Dvp / 8, Q8 = 64 * c->QB, VT = c->Dvp * c->VB, SC = 64 * c->SS;
    header(b, p, ki);
    sb(b, "    const int64_t v0 = blockIdx.x / %lldll, i0 = blockIdx.x %% %lldll * 64;\n", (long long)c->nqt, (long long)c->nqt);
    sb(b, "    uint8_t *const q8 = (uint8_t *)fa_sm, *const k8 = q8 + %d, *const vt = k8 + %d;\n", Q8, Q8);
    sb(b, "    uint16_t *const sk = (uint16_t *)(vt + %d), *const sv = sk + %d;\n", VT, c->two ? SC : 0);
    sb(b, "    int *const qsc = (int *)(sk + %d), *const ksc = qsc + 64;\n    uint32_t *const vmx = (uint32_t *)(ksc + 64);\n", c->two ? 2 * SC : SC);
    sb(b, "    const uint32_t qa = (uint32_t)__cvta_generic_to_shared(q8), ka = qa + %du, va = ka + %du;\n", Q8, Q8);
    stage(b, k, k->at[0], "sk", c->SS, c->Dp8, c->D, "i0", c->Sq, "v1", "v3", 4);
    sb(b, "    __syncthreads();\n");
    f8_rows(b, c, "sk", "q8", "qsc", 4);
    sb(b, "    __syncthreads();\n");
    for (int kc = 0; kc < c->Dp8 / 32; kc++) {
        sb(b, "    uint32_t qf%d_0, qf%d_1, qf%d_2, qf%d_3;\n", kc, kc, kc, kc);
        sb(b, "    FA_LDM4(qf%d_0, qf%d_1, qf%d_2, qf%d_3, qa + (uint32_t)((w * 16 + (l & 15)) * %d + %d + (l >> 4) * 16));\n", kc, kc, kc, kc, c->QB, kc * 32);
    }
    sb(b, "    const int sa = t == 0 ? qsc[w * 16 + g] : t == 1 ? qsc[w * 16 + g + 8] : 0;\n");
    zero_acc(b, "o", NO, 4);
    sb(b, "    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;\n");
    key_range(b, c, "i0", 4);
    sb(b, "    for (int64_t j0 = jlo; j0 < jhi; j0 += 64) {\n        __syncthreads();\n        if (threadIdx.x == 0) *vmx = 0;\n");
    stage(b, k, k->at[1], "sk", c->SS, c->Dp8, c->D, "j0", c->Sk, "v2", "v3", 8);
    if (!c->two) {
        sb(b, "        __syncthreads();\n");
        f8_rows(b, c, "sk", "k8", "ksc", 8);
        sb(b, "        __syncthreads();\n");
    }
    stage(b, k, k->at[2], "sv", c->SS, c->Dvp, c->Dv, "j0", c->Sk, "v2", "v4", 8);
    sb(b, "        __syncthreads();\n");
    if (c->two) f8_rows(b, c, "sk", "k8", "ksc", 8);
    /* v: the tile's largest magnitude, then transposed into vt: key r of the 32-key chunk r >> 5 at fragment position
       (n >> 1) 16 + 4 t + (n & 1) 2 + e, where r & 31 = 8 n + 2 t + e */
    sb(b, "        {\n            uint32_t am = 0;\n            for (int e = threadIdx.x; e < %d; e += 128) {\n", 64 * c->Dvp / 2);
    sb(b, "                const uint32_t u = ((const uint32_t *)sv)[e / %d * %d + e %% %d], a = (u << 16) & 0x7fffffffu, h = u & 0x7fff0000u;\n", c->Dvp / 2,
       c->SS / 2, c->Dvp / 2);
    sb(b, "                am = a > am ? a : am, am = h > am ? h : am;\n            }\n");
    sb(b, "            for (int o = 16; o; o >>= 1) { const uint32_t x = __shfl_xor_sync(0xffffffffu, am, o); am = x > am ? x : am; }\n");
    sb(b, "            if (l == 0) atomicMax(vmx, am);\n        }\n        __syncthreads();\n");
    sb(b, "        const int ve = nwc_mx_e(*vmx, 0);\n        {\n            const float m = nwc_float((uint32_t)(127 - ve) << 23);\n");
    sb(b, "            for (int e = threadIdx.x; e < %d; e += 128) {\n", 64 * c->Dvp);
    sb(b, "                const int col = e >> 6, r = e & 63, rr = r & 31, n = rr >> 3;\n");
    sb(b, "                const int pos = (r >> 5) * 32 + (n >> 1) * 16 + ((rr & 7) >> 1) * 4 + (n & 1) * 2 + (rr & 1);\n");
    sb(b, "                vt[col * %d + pos] = (uint8_t)fa_e4(nwc_float((uint32_t)sv[r * %d + col] << 16) * m, 0.f);\n            }\n        }\n", c->VB, c->SS);
    sb(b, "        __syncthreads();\n");
    for (int n = 0; n < 8; n++) sb(b, "        const int kb%d = ksc[%d + g];\n", n, n * 8);
    f8_s_tile(b, c);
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
    for (int n = 0; n < NO; n++) sb(b, "        o%d_0 *= c0, o%d_1 *= c0, o%d_2 *= c1, o%d_3 *= c1;\n", n, n, n, n);
    /* P (x 256, scale 2^-8) as e4m3 A fragments: chunk kk of 32 keys is tiles 4 kk .. 4 kk + 3 */
    for (int kk = 0; kk < 2; kk++) {
        const int a = 4 * kk;
        sb(b, "        const uint32_t pa%d_0 = fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) | fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) << 16;\n", kk, a, a, a + 1, a + 1);
        sb(b, "        const uint32_t pa%d_1 = fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) | fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) << 16;\n", kk, a, a, a + 1, a + 1);
        sb(b, "        const uint32_t pa%d_2 = fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) | fa_e4(s%d_0 * 256.f, s%d_1 * 256.f) << 16;\n", kk, a + 2, a + 2, a + 3,
           a + 3);
        sb(b, "        const uint32_t pa%d_3 = fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) | fa_e4(s%d_2 * 256.f, s%d_3 * 256.f) << 16;\n", kk, a + 2, a + 2, a + 3,
           a + 3);
        for (int n = 0; n < NO; n += 2) {
            sb(b, "        { uint32_t b0, b1, b2, b3;\n");
            sb(b, "          FA_LDM4(b0, b1, b2, b3, va + (uint32_t)((%d + (l & 7) + (l >> 4) * 8) * %d + %d + (l >> 3 & 1) * 16));\n", n * 8, c->VB, kk * 32);
            sb(b, "          FA_MX8(o%d_0, o%d_1, o%d_2, o%d_3, pa%d_0, pa%d_1, pa%d_2, pa%d_3, b0, b1, 119, ve + 127);\n", n, n, n, n, kk, kk, kk, kk);
            sb(b, "          FA_MX8(o%d_0, o%d_1, o%d_2, o%d_3, pa%d_0, pa%d_1, pa%d_2, pa%d_3, b2, b3, 119, ve + 127); }\n", n + 1, n + 1, n + 1, n + 1, kk, kk,
               kk, kk);
        }
    }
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

char *nwc_emit_cu_attn(const jprog *p, int ki)
{
    aplan c;
    plan(&p->k[ki], &c);
    sbuf b = {0};
    if (c.bwd) emit_bwd(&b, p, ki, &c);
    else if (c.f8) emit_fwd8(&b, p, ki, &c);
    else emit_fwd(&b, p, ki, &c);
    return b.s;
}
