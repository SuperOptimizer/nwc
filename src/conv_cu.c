/* The GPU's direct 3D convolution (lower.c dconv_kernel): stride 1, dilation 1, kernels up to 3^3, as CUDA C.
   Forward form (forward conv and data gradient): a block owns an output tile of TZ x 8 x 8 voxels and BM output channels;
   per chunk of CK input channels it stages the input tile and its halo once into shared memory (channels-last, the input's
   fused expression evaluated on the way), and every tap is a compile-time offset into it. bf16: mma m16n8k16, weights
   (packed into fragment order by a CONVW kernel) read straight into registers, the input by ldmatrix, fp32 sums. f32: FMA,
   a thread a row of 8 voxels x CPT channels, its weights float4 broadcasts.
   An input stored e4m3 (NWC_ACT=fp8) under bf16: m16n8k32 kind::mxf8f6f4 block-scaled mma, the input's codes and scales staged
   as stored, the weights rounded to e4m3 per 32 input channels by the CONVW kernel (emit_fwd_mx, emit_pack_mx).
   Weight gradient: a block owns BM x BN channels and every tap (a warp per (tz, ty), its KW taps in registers), walks a
   chunk of voxel tiles staging g (channels-first) and the input halo, and adds its sums into the output atomically. */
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
static int64_t rup(int64_t a, int64_t m) { return (a + m - 1) / m * m; }
static int64_t cdiv(int64_t a, int64_t m) { return (a + m - 1) / m; }

static int sms(void)
{
    static int n;
    if (!n) {
        struct cudaDeviceProp dp;
        n = cudaGetDeviceProperties(&dp, 0) || dp.multiProcessorCount < 1 ? 32 : dp.multiProcessorCount;
    }
    return n;
}

/* ---- the plan of a kernel: tiles, warps, shared memory ---- */
typedef struct {
    int wg, bf, mx;              /* mx: e4m3 x e4m3 block-scaled mma (kern dmx), else as bf */
    int64_t N, Ci, Co, X[3], O[3], K[3], P[3];
    int T, TZ, TY, TX, R;        /* taps; the voxel tile; its rows of TX voxels */
    int BM, BN, CK, CPT, NG;     /* channels a block (out, in), the input chunk, f32: out channels a thread, groups of them */
    int64_t Cip, Cop;            /* channels padded: in to CK (forward) , out to BM */
    int MT, NT, WM, WN;          /* bf16: m tiles, n tiles a warp; warps along m, n */
    int nthr;
    int PZ, PY, PX, PXs;         /* the halo tile (PXs: rows padded) */
    int SW, PS, CS, GS, XS;      /* shared strides in words */
    size_t smem;
    int64_t nt[3], ntile;        /* tiles along z, y, x; in all */
    int64_t tpc, chunks;         /* weight gradient: tiles a block, blocks along the voxels */
    int64_t cbm;                 /* blocks along the output channels */
} dplan;

static void plan(const kern *k, dplan *c)
{
    memset(c, 0, sizeof *c);
    const int64_t *d = k->dc;
    const char *e = getenv("NWC_GEMM");
    c->wg = (int)d[0], c->bf = e && !strcmp(e, "bf16"), c->mx = k->dmx;
    c->N = d[1], c->Ci = d[2], c->Co = d[3];
    for (int i = 0; i < 3; i++) c->X[i] = d[4 + i], c->O[i] = d[7 + i], c->K[i] = d[10 + i], c->P[i] = d[13 + i];
    c->T = (int)(c->K[0] * c->K[1] * c->K[2]);
    c->TY = 8, c->TX = 8;
    const int KD = (int)c->K[0], KH = (int)c->K[1], KW = (int)c->K[2];
    if (!c->wg && c->bf) {
        c->BM = c->Co <= 16 ? 16 : c->Co <= 32 ? 32 : c->Co <= 48 ? 48 : 64;
        c->CK = c->Ci <= 16 && !c->mx ? 16 : 32;
        c->TZ = c->BM == 16 && c->CK == 16 ? 8 : 4;
        c->WM = c->BM == 64 ? 2 : 1;
        c->MT = c->BM / 16 / c->WM;
        c->WN = 8 / c->WM;
        c->R = c->TZ * c->TY;
        c->NT = c->R / c->WN;
        c->nthr = 256;
        c->SW = c->CK / 2 + 4;
        if (c->mx && c->NT % 2) c->mx = 0;
    } else if (!c->wg) {
        c->BM = c->Co <= 16 ? 16 : c->Co <= 32 ? 32 : 64;
        c->CPT = c->BM == 64 ? 8 : 4;
        c->NG = c->BM / c->CPT;
        c->R = 256 / c->NG;
        c->TZ = c->R / c->TY;
        c->nthr = 256;
    } else if (c->bf) {
        c->MT = c->Co <= 16 ? 1 : 2, c->BM = 16 * c->MT;
        c->NT = c->Ci <= 8 ? 1 : 2, c->BN = 8 * c->NT;
        c->TZ = 4, c->R = c->TZ * c->TY;
        c->nthr = 32 * KD * KH;
    } else {
        c->BM = 16, c->BN = 16, c->CPT = 4;
        c->TZ = 2, c->R = c->TZ * c->TY;
        c->nthr = 32 * KD * KH;
    }
    c->PZ = c->TZ + KD - 1, c->PY = c->TY + KH - 1, c->PX = c->TX + KW - 1;
    c->nt[0] = cdiv(c->O[0], c->TZ), c->nt[1] = cdiv(c->O[1], c->TY), c->nt[2] = cdiv(c->O[2], c->TX);
    c->ntile = c->N * c->nt[0] * c->nt[1] * c->nt[2];
    c->Cop = rup(c->Co, c->BM);
    c->cbm = c->Cop / c->BM;
    if (c->mx) {   /* a position: 32 e4m3 bytes in 12 words (conflict-free ldmatrix), its scale byte after them all */
        c->Cip = rup(c->Ci, 32);
        c->SW = 12;
        c->smem = (size_t)c->PZ * c->PY * c->PX * (c->SW * 4 + 1);
        if (c->smem < (size_t)c->BM * 8) c->smem = (size_t)c->BM * 8;
    } else if (!c->wg && c->bf) {
        c->Cip = rup(c->Ci, c->CK);
        c->smem = (size_t)c->PZ * c->PY * c->PX * c->SW * 4;
    } else if (!c->wg) {
        c->PS = c->PX * c->PY;
        while (c->PS % 32 != 8) c->PS++;
        c->CS = c->PZ * c->PS;
        c->CK = 16;
        while (c->CK > 1 && (size_t)c->CK * c->CS * 4 > 49152) c->CK /= 2;
        c->Cip = rup(c->Ci, c->CK);
        c->smem = (size_t)c->CK * c->CS * 4;
    } else {
        if (c->bf) {
            c->PXs = (int)rup(c->PX, 2);
            c->GS = c->R * 4 + 4;
            c->XS = c->PZ * c->PY * c->PXs / 2;
            while (c->XS % 8 != 4) c->XS++;
        } else {
            c->PXs = (int)rup(c->PX, 4);
            c->GS = c->R * 8;
            c->XS = c->PZ * c->PY * c->PXs;
            while (c->XS % 32 != 4) c->XS++;
        }
        c->smem = (size_t)(c->BM * c->GS + c->BN * c->XS) * 4;
        const int64_t cb = c->cbm * cdiv(c->Ci, c->BN);
        int64_t ch = cdiv(4 * sms(), cb);
        ch = ch < 1 ? 1 : ch > c->ntile ? c->ntile : ch;
        c->tpc = cdiv(c->ntile, ch);
        c->chunks = cdiv(c->ntile, c->tpc);
    }
}

int64_t nwc_conv_wsize(const kern *k, nt_dtype *dt)
{
    dplan c;
    plan(k, &c);
    *dt = c.bf ? NT_I32 : NT_F32;
    if (c.mx) return c.Cop / 16 * c.T * (c.Cip / 32) * 160;   /* fragments (32 lanes x 4 words), then the scales (a word a lane) */
    return c.bf ? c.Cop / 16 * c.T * (c.Cip / 16) * 128 : c.Cop * c.Cip * c.T;
}

void nwc_conv_grid(const kern *k, unsigned grid[3], unsigned block[3], size_t *smem, int *zero)
{
    dplan c;
    plan(k, &c);
    grid[1] = grid[2] = 1, block[1] = block[2] = 1, *smem = 0, *zero = 0;
    if (k->kind == K_CONVW) {
        nt_dtype dt;
        const int64_t n = c.mx ? cdiv(c.Cop * c.T * (c.Cip / 32), 256) : cdiv(nwc_conv_wsize(k, &dt), 256);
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
    return c.mx ? 2 : c.bf;
}

void nwc_conv_desc(const kern *k, char *buf, size_t n)
{
    dplan c;
    plan(k, &c);
    snprintf(buf, n, "%s %s %lldx%lld %lldx%lldx%lld n%lld", k->kind == K_CONVW ? "convw" : c.wg ? "dconv-wgrad" : "dconv",
             c.mx ? "mxf8" : c.bf ? "bf16" : "f32", (long long)c.Ci, (long long)c.Co, (long long)c.O[0], (long long)c.O[1], (long long)c.O[2],
             (long long)c.N);
}

/* ---- emitting ---- */
static const char *ctype(nt_dtype dt)
{
    return dt == NT_F32 ? "float" : dt == NT_I32 ? "int32_t" : (int)dt == ST_BF16 ? "uint16_t" : "uint8_t";
}

static void header(sbuf *b, const jprog *p, int ki, int nthr, int minb)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = nwc_kslots(p, k, sl);
    sb(b, "#ifndef NWC_DC\n#define NWC_DC\n"
          "F uint32_t dc_pk(float lo, float hi) {\n"
          "    uint32_t a = nwc_bits(lo), c = nwc_bits(hi);\n"
          "    a = (a & 0x7fffffffu) > 0x7f800000u ? a : a + 0x7fffu + (a >> 16 & 1u);\n"
          "    c = (c & 0x7fffffffu) > 0x7f800000u ? c : c + 0x7fffu + (c >> 16 & 1u);\n"
          "    return (a >> 16) | (c & 0xffff0000u); }\n"
          "#define DC_MMA(d, a, b0, b1) asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%%0,%%1,%%2,%%3}, "
          "{%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3};\" : \"+f\"(d##_0), \"+f\"(d##_1), \"+f\"(d##_2), \"+f\"(d##_3) : "
          "\"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1))\n"
          "#define DC_LD4(p) (*(const float4 *)(p))\n"
          /* a group's shift: the first value any block offers (0: none yet, a zero value offers 1), the same for all of them */
          "F float dc_shift(float *p, float v) {\n"
          "    unsigned *q = (unsigned *)p, u = *(volatile unsigned *)q;\n"
          "    if (!u) {\n"
          "        const unsigned c = v == 0.f ? 0x3f800000u : nwc_bits(v), o = atomicCAS(q, 0u, c);\n"
          "        u = o ? o : c;\n"
          "    }\n"
          "    return nwc_float(u); }\n"
          "#define DC_MXMMA(d, a, b0, b1, sa, sb) asm volatile(\"mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
          "{%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3}, %%10, {0, 0}, %%11, {0, 0};\" : \"+f\"(d##_0), \"+f\"(d##_1), \"+f\"(d##_2), "
          "\"+f\"(d##_3) : \"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"r\"(b0), \"r\"(b1), \"r\"(sa), \"r\"(sb))\n"
          "#endif\n");
    sb(b, "extern \"C\" __global__ void __launch_bounds__(%d, %d) k%d(", nthr, minb, ki);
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
    const int cb = nch < 8 ? nch : 8;
    if (nch % cb) nwc_fail("conv: %d channels in runs of %d", nch, cb);
    sb(b, "%*sconst int %s = e / %d %% %d, %s = e / %d * %d + e %% %d;\n", ind, "", pos, cb, npos, ch, cb * npos, cb, cb);
}

/* the forward form's input a plain channels-last buffer: staged 4 channels (16 bytes) a load. Its slot, or -1 */
static int cl_plain(const jprog *p, const kern *k)
{
    const xn *x = &k->p.x[k->ga];
    return x->k == X_LOAD && p->slot[x->a].cl && p->slot[x->a].dt == NT_F32 ? x->a : -1;
}
/* load the 4 channels ch.. at halo position (iz, iy, ix) of the plain input into u, zero outside */
static void cl_load4(sbuf *b, const jprog *p, const kern *k, const dplan *c, int ind)
{
    const int s = cl_plain(p, k);
    const long long Ci = (long long)c->Ci;
    sb(b, "%*sfloat4 u = make_float4(0.f, 0.f, 0.f, 0.f);\n", ind, "");
    sb(b, "%*sif (inb && ch < %lld) {\n", ind, "", Ci);
    sb(b, "%*s    u = __ldg((const float4 *)(b%d + (((n * %lld + iz) * %lld + iy) * %lld + ix) * %lld + ch));\n", ind, "", s, (long long)c->X[0],
       (long long)c->X[1], (long long)c->X[2], (long long)p->slot[s].cl);
    if (c->Ci % 4)   /* the padding: whatever its writer left there */
        sb(b, "%*s    if (ch + 1 >= %lld) u.y = 0.f;\n%*s    if (ch + 2 >= %lld) u.z = 0.f;\n%*s    if (ch + 3 >= %lld) u.w = 0.f;\n", ind, "", Ci, ind,
           "", Ci, ind, "", Ci);
    sb(b, "%*s}\n", ind, "");
}

/* statistic i's summand at the variables set before, the output value ev and the group's shift sc, added to acc */
static int idch(char c) { return c == '_' || (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z'); }
static char *stat_text(const kern *k, int root, int ind)
{
    char *s = nwc_cu_sub(k, root, ind), tok[2][48];
    const int tl[2] = {snprintf(tok[0], sizeof tok[0], "b%d[t%d]", k->out, k->p.x[k->epi].b),
                       k->shs1 ? snprintf(tok[1], sizeof tok[1], "b%d[t%d]", k->shs1 - 1, k->shx) : 0};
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
/* the shift sc of the group of output channel co: fetched at the first value this thread has for the channel (the summand's operand shf at it) */
static void shift_decl(sbuf *b, const kern *k, int ind)
{
    if (k->shs1) sb(b, "%*sfloat sc = 0.f;\n%*sint hv = 0;\n", ind, "", ind, "");
}
static void shift_get(sbuf *b, const kern *k, const dplan *c, int ind)
{
    if (!k->shs1) return;
    char *o = stat_text(k, k->shf, ind + 4);
    sb(b, "%*sif (!hv) {\n%s%*ssc = dc_shift(&b%d[n * %lld + co / %lld], t%d);\n%*shv = 1;\n%*s}\n", ind, "", o, ind + 4, "", k->shs1 - 1,
       (long long)k->shg, (long long)(c->Co / k->shg), k->shf, ind + 4, "", ind, "");
    free(o);
}

/* group statistics: the block's sums per output channel in shared memory (the staging buffer's), then per group into the
   output's sums */
static void stats_init(sbuf *b, const kern *k, const dplan *c)
{
    sb(b, "    __syncthreads();\n    float *ss = (float *)xs;\n");
    sb(b, "    for (int e = threadIdx.x; e < %d; e += %d) ss[e] = 0.f;\n    __syncthreads();\n    const int64_t v10 = n;\n", k->nst * c->BM, c->nthr);
}
static void stats_flush(sbuf *b, const kern *k, const dplan *c)
{
    sb(b, "    __syncthreads();\n");
    for (int i = 0; i < k->nst; i++) {
        const int64_t Cg = c->Co / k->stg[i];
        sb(b, "    for (int c = threadIdx.x; c < %d; c += %d) {\n", c->BM, c->nthr);
        sb(b, "        const int64_t co = (int64_t)cb * %d + c;\n", c->BM);
        sb(b, "        if (co < %lld && (c == 0 || co %% %lld == 0)) {\n", (long long)c->Co, (long long)Cg);
        sb(b, "            const int64_t gi = co / %lld;\n            float a = 0.f;\n", (long long)Cg);
        sb(b, "            for (int e = c; e < %d && (int64_t)cb * %d + e < %lld && ((int64_t)cb * %d + e) / %lld == gi; e++) a += ss[%d + e];\n",
           c->BM, c->BM, (long long)c->Co, c->BM, (long long)Cg, i * c->BM);
        sb(b, "            atomicAdd(&b%d[n * %lld + gi], a);\n        }\n    }\n", k->sts[i], (long long)k->stg[i]);
    }
}

/* the block's voxel tile from t (an int64_t expression): n, z0, y0, x0 */
static void tile_of(sbuf *b, const dplan *c, const char *t)
{
    sb(b, "    int64_t bt = %s;\n", t);
    sb(b, "    const int x0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", (long long)c->nt[2], c->TX, (long long)c->nt[2]);
    sb(b, "    const int y0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", (long long)c->nt[1], c->TY, (long long)c->nt[1]);
    sb(b, "    const int z0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", (long long)c->nt[0], c->TZ, (long long)c->nt[0]);
    sb(b, "    const int64_t n = bt;\n");
}

static void emit_pack(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    nt_dtype dt;
    const int64_t total = nwc_conv_wsize(k, &dt);
    const int KH = (int)c->K[1], KW = (int)c->K[2];
    header(b, p, ki, 256, 1);
    sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) {\n", (long long)total);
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

/* mx: the weights rounded to e4m3 with one scale per row (output channel) and 32 input channels of a tap, in m16n8k32 A fragment
   order: a thread a row of a (16-row tile, tap, 32-channel chunk); its values, their scale, then each code into its lane's
   register byte (row g / g + 8: words 0 / 1, K 16.. words 2 / 3, K 4t.. 4t + 3 lane 4g + t) and the scale into lane 4g (+1) */
static void emit_pack_mx(sbuf *b, const jprog *p, int ki, const dplan *c)
{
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
    sb(b, "        for (int j = 0; j < 32; j++) wb[((f * 32 + 4 * g + (j & 15) / 4) * 4 + (j >> 4) * 2 + h) * 4 + (j & 3)] = (uint8_t)nwc_enc_e4m3(nwc_q_e4m3(w[j] * m, 0.0f, 0));\n");
    sb(b, "        ws[f * 32 + 4 * g + h] = (uint32_t)(qe + 127);\n        if (!h) ws[f * 32 + 4 * g + 2] = ws[f * 32 + 4 * g + 3] = 0;\n    }\n");
    for (int i = 0; i < k->nst; i++)
        sb(b, "    for (int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x; e < %lldll; e += (int64_t)gridDim.x * 256) b%d[e] = 0.f;\n",
           (long long)p->slot[k->sts[i]].numel, k->sts[i]);
    sb(b, "}\n");
}

/* staging the forward form's input chunk: q a halo position (pz, py, px), the channel(s) c0 + ... */
static void halo_pos(sbuf *b, const dplan *c, const char *q, int ind)
{
    sb(b, "%*sconst int px = %s %% %d, py = %s / %d %% %d, pz = %s / %d;\n", ind, "", q, c->PX, q, c->PX, c->PY, q, c->PX * c->PY);
    sb(b, "%*sconst int iz = z0 + pz - %d, iy = y0 + py - %d, ix = x0 + px - %d;\n", ind, "", (int)c->P[0], (int)c->P[1], (int)c->P[2]);
    sb(b, "%*sconst int inb = iz >= 0 && iz < %lld && iy >= 0 && iy < %lld && ix >= 0 && ix < %lld;\n", ind, "", (long long)c->X[0],
       (long long)c->X[1], (long long)c->X[2]);
}

/* the forward form's epilogue (bf16 and mx: the m16n8 accumulators): the output, the group statistics */
static void fwd_epilogue(sbuf *b, const jprog *p, const kern *k, const dplan *c)
{
    /* the sums: c0 c1 (row g, cols 2t, 2t + 1), c2 c3 (row g + 8) */
    const int64_t cl = p->slot[k->out].cl;
    const int pair = c->O[2] % 2 == 0 && !cl;
    for (int i = 0; i < c->MT; i++)
        for (int j = 0; j < c->NT; j++)
            for (int h = 0; h < 2; h++) {
                sb(b, "    {\n        const int64_t co = cb * %d + (wm * %d + %d) * 16 + g + %d;\n", c->BM, c->MT, i, h * 8);
                sb(b, "        const int oz = z0 + rz, oy = y0 + ry + %d, ox = x0 + 2 * t;\n", j);
                sb(b, "        if (co < %lld && oz < %lld && oy < %lld && ox < %lld) {\n", (long long)c->Co, (long long)c->O[0], (long long)c->O[1],
                   (long long)c->O[2]);
                if (cl)
                    sb(b, "            const int64_t o = (((n * %lld + oz) * %lld + oy) * %lld + ox) * %lld + co;\n", (long long)c->O[0],
                       (long long)c->O[1], (long long)c->O[2], (long long)cl);
                else
                    sb(b, "            const int64_t o = (((n * %lld + co) * %lld + oz) * %lld + oy) * %lld + ox;\n", (long long)c->Co,
                       (long long)c->O[0], (long long)c->O[1], (long long)c->O[2]);
                if (pair) sb(b, "            *(float2 *)&b%d[o] = make_float2(d%d_%d_%d, d%d_%d_%d);\n", k->out, i, j, 2 * h, i, j, 2 * h + 1);
                else
                    sb(b, "            b%d[o] = d%d_%d_%d;\n            if (ox + 1 < %lld) b%d[o + %lld] = d%d_%d_%d;\n", k->out, i, j, 2 * h,
                       (long long)c->O[2], k->out, (long long)(cl ? cl : 1), i, j, 2 * h + 1);
                sb(b, "        }\n    }\n");
            }
    if (k->nst) {
        stats_init(b, k, c);
        for (int i = 0; i < c->MT; i++)
            for (int h = 0; h < 2; h++) {
                sb(b, "    {\n        const int64_t co = cb * %d + (wm * %d + %d) * 16 + g + %d;\n", c->BM, c->MT, i, h * 8);
                sb(b, "        float s0 = 0.f, s1 = 0.f, s2 = 0.f;\n");
                shift_decl(b, k, 8);
                sb(b, "        if (co < %lld) {\n            const int64_t v11 = co;\n", (long long)c->Co);
                for (int j = 0; j < c->NT; j++)
                    for (int x = 0; x < 2; x++) {
                        sb(b, "            {\n                const int oz = z0 + rz, oy = y0 + ry + %d, ox = x0 + 2 * t + %d;\n", j, x);
                        sb(b, "                if (oz < %lld && oy < %lld && ox < %lld) {\n", (long long)c->O[0], (long long)c->O[1], (long long)c->O[2]);
                        sb(b, "                    const int64_t v12 = oz, v13 = oy, v14 = ox;\n                    const float ev = d%d_%d_%d;\n", i, j, 2 * h + x);
                        shift_get(b, k, c, 20);
                        for (int st = 0; st < k->nst; st++) stat_add(b, k, st, st == 0 ? "s0" : st == 1 ? "s1" : "s2", 20);
                        sb(b, "                }\n            }\n");
                    }
                sb(b, "        }\n");
                for (int st = 0; st < k->nst; st++) {
                    sb(b, "        s%d += __shfl_xor_sync(0xffffffffu, s%d, 1);\n        s%d += __shfl_xor_sync(0xffffffffu, s%d, 2);\n", st, st, st, st);
                    sb(b, "        if (t == 0 && co < %lld) atomicAdd(&ss[%d + (int)(co - cb * %d)], s%d);\n", (long long)c->Co, st * c->BM, c->BM, st);
                }
                sb(b, "    }\n");
            }
        stats_flush(b, k, c);
    }
    sb(b, "}\n");
}

static void emit_fwd_bf16(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int NPOS = c->PZ * c->PY * c->PX, KH = (int)c->K[1], KW = (int)c->K[2], KD = (int)c->K[0];
    const int64_t KC = c->Cip / 16;
    header(b, p, ki, 256, 2);
    sb(b, "    extern __shared__ uint32_t xs[];\n");
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3, wm = w %% %d, wn = w / %d;\n", c->WM, c->WM);
    tile_of(b, c, "blockIdx.x");
    sb(b, "    const int cb = blockIdx.y, r0 = wn * %d, rz = r0 / %d, ry = r0 %% %d;\n", c->NT, c->TY, c->TY);
    /* ldmatrix x4: matrix m = l >> 3 is n tile (m >> 1) of the pair, k half (m & 1); row l & 7 the voxel */
    sb(b, "    const uint32_t lb = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)((((rz * %d + ry + (l >> 4 & 1)) * %d + (l & 7)) * %d + (l >> 3 & 1) * 4) * 4);\n",
       c->PY, c->PX, c->SW);
    sb(b, "    const uint4 *wa = (const uint4 *)b%d + ((int64_t)(cb * %d + wm * %d) * %lld) * 32 + l;\n", k->aux, c->BM / 16, c->MT,
       (long long)(c->T * KC));
    for (int i = 0; i < c->MT; i++)
        for (int j = 0; j < c->NT; j++) sb(b, "    float d%d_%d_0 = 0.f, d%d_%d_1 = 0.f, d%d_%d_2 = 0.f, d%d_%d_3 = 0.f;\n", i, j, i, j, i, j, i, j);
    sb(b, "    for (int c0 = 0; c0 < %lld; c0 += %d) {\n", (long long)c->Cip, c->CK);
    sb(b, "        __syncthreads();\n");
    if (cl_plain(p, k) >= 0) {
        sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", NPOS * (c->CK / 4));
        sb(b, "            const int q = e / %d, c4 = e %% %d, ch = c0 + 4 * c4;\n", c->CK / 4, c->CK / 4);
        halo_pos(b, c, "q", 12);
        cl_load4(b, p, k, c, 12);
        sb(b, "            *(uint2 *)&xs[q * %d + 2 * c4] = make_uint2(dc_pk(u.x, u.y), dc_pk(u.z, u.w));\n        }\n", c->SW);
    } else {
    sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", NPOS * (c->CK / 2));
    split_e(b, reads_cl(p, k, k->ga), NPOS, c->CK / 2, "q", "cp", 12);
    halo_pos(b, c, "q", 12);
    sb(b, "            float lo = 0.0f, hi = 0.0f;\n");
    sb(b, "            if (inb) {\n");
    sb(b, "                const int64_t v0 = n, v2 = iz, v3 = iy, v4 = ix;\n                const int ch = c0 + 2 * cp;\n");
    sb(b, "                if (ch < %lld) {\n                    const int64_t v1 = ch;\n", (long long)c->Ci);
    value(b, k, k->ga, "lo", 20);
    sb(b, "                }\n                if (ch + 1 < %lld) {\n                    const int64_t v1 = ch + 1;\n", (long long)c->Ci);
    value(b, k, k->ga, "hi", 20);
    sb(b, "                }\n            }\n");
    sb(b, "            xs[q * %d + cp] = dc_pk(lo, hi);\n        }\n", c->SW);
    }
    sb(b, "        __syncthreads();\n");
    sb(b, "        const uint4 *wc = wa + (c0 >> 4) * 32;\n");
    for (int kc = 0; kc < c->CK / 16; kc++)
        for (int tz = 0; tz < KD; tz++)
            for (int ty = 0; ty < KH; ty++)
                for (int tx = 0; tx < KW; tx++) {
                    const int tap = (tz * KH + ty) * KW + tx;
                    sb(b, "        {\n");
                    for (int i = 0; i < c->MT; i++)
                        sb(b, "            const uint4 a%d = __ldg(wc + %lld);\n", i, (long long)(((int64_t)i * c->T + tap) * KC + kc) * 32);
                    for (int j = 0; j < c->NT; j += 2) {
                        const int off = (((tz * c->PY + ty + j) * c->PX + tx) * c->SW + kc * 8) * 4;
                        sb(b, "            { uint32_t b0, b1, b2, b3;\n");
                        sb(b, "              asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b0), \"=r\"(b1), \"=r\"(b2), \"=r\"(b3) : \"r\"(lb));\n", off);
                        for (int i = 0; i < c->MT; i++)
                            sb(b, "              DC_MMA(d%d_%d, a%d, b0, b1); DC_MMA(d%d_%d, a%d, b2, b3);\n", i, j, i, i, j + 1, i);
                        sb(b, "            }\n");
                    }
                    sb(b, "        }\n");
                }
    sb(b, "    }\n");
    fwd_epilogue(b, p, k, c);
}

/* mx: the forward form on m16n8k32 e4m3 block-scaled mma. The input (stored e4m3, channels-last, cl channels a position)
   is staged a 32-channel block at a time as it lies: 8 words a position and its scale byte, zero outside; B is column g = the
   voxel, K 4t.. and 16 + 4t.. its channels, scale lane 4g. The epilogue is the bf16 kernel's. */
static void emit_fwd_mx(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int NPOS = c->PZ * c->PY * c->PX, KH = (int)c->K[1], KW = (int)c->K[2], KD = (int)c->K[0];
    const int64_t KC = c->Cip / 32, nf = c->Cop / 16 * c->T * KC;
    const jslot *q = &p->slot[k->p.x[k->ga].a];
    const int s = k->p.x[k->ga].a, bw = nwc_slot_bw(q);
    const int64_t cl = q->cl, so = nwc_slot_so(q);
    header(b, p, ki, 256, 2);
    sb(b, "    extern __shared__ uint32_t xs[];\n    uint8_t *const xsc = (uint8_t *)(xs + %d);\n", NPOS * c->SW);
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3, wm = w %% %d, wn = w / %d;\n", c->WM, c->WM);
    tile_of(b, c, "blockIdx.x");
    sb(b, "    const int cb = blockIdx.y, r0 = wn * %d, rz = r0 / %d, ry = r0 %% %d, pb = (rz * %d + ry) * %d + g;\n", c->NT, c->TY, c->TY, c->PY, c->PX);
    sb(b, "    const int64_t f0 = (int64_t)(cb * %d + wm * %d) * %lld;\n", c->BM / 16, c->MT, (long long)(c->T * KC));
    sb(b, "    const uint32_t lb = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)((((rz * %d + ry + (l >> 4 & 1)) * %d + (l & 7)) * %d + (l >> 3 & 1) * 4) * 4);\n",
       c->PY, c->PX, c->SW);
    sb(b, "    const uint4 *wa = (const uint4 *)b%d + f0 * 32 + l;\n    const uint32_t *wsa = (const uint32_t *)b%d + %lldll + f0 * 32 + l;\n", k->aux, k->aux,
       (long long)nf * 128);
    for (int i = 0; i < c->MT; i++)
        for (int j = 0; j < c->NT; j++) sb(b, "    float d%d_%d_0 = 0.f, d%d_%d_1 = 0.f, d%d_%d_2 = 0.f, d%d_%d_3 = 0.f;\n", i, j, i, j, i, j, i, j);
    sb(b, "    for (int c0 = 0; c0 < %lld; c0 += 32) {\n        __syncthreads();\n", (long long)c->Cip);
    const int vw = cl % 16 ? 1 : 4;   /* words a load: 16 bytes when the channel runs allow */
    sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", NPOS * 8 / vw);
    sb(b, "            const int q = e / %d, wd = e %% %d * %d;\n", 8 / vw, 8 / vw, vw);
    halo_pos(b, c, "q", 12);
    sb(b, "            const int64_t gp = ((n * %lld + iz) * %lld + iy) * %lld + ix;\n", (long long)c->X[0], (long long)c->X[1], (long long)c->X[2]);
    if (vw == 4) {
        sb(b, "            uint4 u = make_uint4(0u, 0u, 0u, 0u);\n");
        sb(b, "            if (inb && c0 + 4 * wd < %lld) u = __ldg((const uint4 *)(b%d + gp * %lld + c0 + 4 * wd));\n", (long long)cl, s, (long long)cl);
        sb(b, "            *(uint4 *)&xs[q * %d + wd] = u;\n", c->SW);
    } else {
        sb(b, "            uint32_t u = 0;\n            if (inb && c0 + 4 * wd < %lld) u = __ldg((const uint32_t *)(b%d + gp * %lld + c0 + 4 * wd));\n",
           (long long)cl, s, (long long)cl);
        sb(b, "            xs[q * %d + wd] = u;\n", c->SW);
    }
    sb(b, "            if (wd == 0) xsc[q] = inb ? b%d[%lldll + gp * %lld + c0 / %d] : (uint8_t)127;\n        }\n", s, (long long)so,
       (long long)(cl / bw), bw);
    sb(b, "        __syncthreads();\n        const int64_t kc = c0 >> 5;\n");
    for (int tz = 0; tz < KD; tz++)
        for (int ty = 0; ty < KH; ty++)
            for (int tx = 0; tx < KW; tx++) {
                const int tap = (tz * KH + ty) * KW + tx;
                sb(b, "        {\n");
                for (int i = 0; i < c->MT; i++)
                    sb(b, "            const uint4 a%d = __ldg(wa + ((%d + kc) * 32));\n            const uint32_t sa%d = __ldg(wsa + ((%d + kc) * 32));\n", i,
                       (int)(((int64_t)i * c->T + tap) * KC), i, (int)(((int64_t)i * c->T + tap) * KC));
                for (int j = 0; j < c->NT; j += 2) {   /* ldmatrix x4: matrices (j, K 0..15), (j, 16..31), (j + 1, ..) */
                    const int off = (tz * c->PY + ty + j) * c->PX + tx;
                    sb(b, "            { uint32_t b0, b1, b2, b3;\n");
                    sb(b, "              asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b0), \"=r\"(b1), \"=r\"(b2), \"=r\"(b3) : \"r\"(lb));\n",
                       off * c->SW * 4);
                    sb(b, "              const uint32_t s0 = xsc[pb + %d], s1 = xsc[pb + %d];\n", off, off + c->PX);
                    for (int i = 0; i < c->MT; i++)
                        sb(b, "              DC_MXMMA(d%d_%d, a%d, b0, b1, sa%d, s0); DC_MXMMA(d%d_%d, a%d, b2, b3, sa%d, s1);\n", i, j, i, i, i, j + 1, i, i);
                    sb(b, "            }\n");
                }
                sb(b, "        }\n");
            }
    sb(b, "    }\n");
    fwd_epilogue(b, p, k, c);
}

static void emit_fwd_f32(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KH = (int)c->K[1], KW = (int)c->K[2], KD = (int)c->K[0], CPT = c->CPT, NX = c->TX + KW - 1;
    header(b, p, ki, 256, 2);
    sb(b, "    extern __shared__ float xs[];\n");
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, cg = w %% %d, r = w / %d * 32 + l, rz = r / %d, ry = r %% %d;\n", c->NG,
       c->NG, c->TY, c->TY);
    tile_of(b, c, "blockIdx.x");
    sb(b, "    const int cb = blockIdx.y;\n");
    sb(b, "    const float4 *wf = (const float4 *)b%d + ((int64_t)cb * %lld + cg * %d) / 4;\n", k->aux, (long long)(c->Cip * c->T * c->BM), CPT);
    sb(b, "    const float *xr = xs + rz * %d + ry;\n", c->PS);
    for (int j = 0; j < CPT; j++)
        for (int x = 0; x < c->TX; x++) sb(b, "    float a%d_%d = 0.f;\n", j, x);
    sb(b, "    for (int c0 = 0; c0 < %lld; c0 += %d) {\n", (long long)c->Cip, c->CK);
    sb(b, "        __syncthreads();\n");
    const int npos = c->PZ * c->PY * c->PX;
    if (cl_plain(p, k) >= 0 && c->CK % 4 == 0) {
        sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", npos * (c->CK / 4));
        sb(b, "            const int q = e / %d, c4 = e %% %d, ch = c0 + 4 * c4;\n", c->CK / 4, c->CK / 4);
        halo_pos(b, c, "q", 12);
        cl_load4(b, p, k, c, 12);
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
    const int quad = c->O[2] % 4 == 0 && !cl;
    sb(b, "    const int oz = z0 + rz, oy = y0 + ry;\n");
    sb(b, "    if (oz < %lld && oy < %lld) {\n", (long long)c->O[0], (long long)c->O[1]);
    for (int j = 0; j < CPT; j++) {
        sb(b, "        {\n            const int64_t co = (int64_t)cb * %d + cg * %d + %d;\n", c->BM, CPT, j);
        sb(b, "            if (co < %lld) {\n", (long long)c->Co);
        if (cl)
            sb(b, "                float *o = b%d + (((n * %lld + oz) * %lld + oy) * %lld + x0) * %lld + co;\n", k->out, (long long)c->O[0],
               (long long)c->O[1], (long long)c->O[2], (long long)cl);
        else
            sb(b, "                float *o = b%d + (((n * %lld + co) * %lld + oz) * %lld + oy) * %lld + x0;\n", k->out, (long long)c->Co,
               (long long)c->O[0], (long long)c->O[1], (long long)c->O[2]);
        if (quad) {
            sb(b, "                *(float4 *)o = make_float4(a%d_0, a%d_1, a%d_2, a%d_3);\n", j, j, j, j);
            sb(b, "                if (x0 + 4 < %lld) *(float4 *)(o + 4) = make_float4(a%d_4, a%d_5, a%d_6, a%d_7);\n", (long long)c->O[2], j, j, j, j);
        } else
            for (int x = 0; x < c->TX; x++)
                sb(b, "                if (x0 + %d < %lld) o[%lld] = a%d_%d;\n", x, (long long)c->O[2], (long long)(x * (cl ? cl : 1)), j, x);
        sb(b, "            }\n        }\n");
    }
    sb(b, "    }\n");
    if (k->nst) {
        /* a warp's lanes share its channels: each lane's sums r(st CPT + j), then a butterfly that halves the values a lane
           holds at each step (m - 1 shuffles for m values, not 5 m), lane l ending with the warp's sum of value idx */
        stats_init(b, k, c);
        int m = 1;
        while (m < CPT * k->nst) m *= 2;   /* (a power of two for the butterfly; the values past the sums stay 0) */
        for (int i = 0; i < m; i++) sb(b, "    float r%d = 0.f;\n", i);
        for (int j = 0; j < CPT; j++) {
            sb(b, "    {\n        const int64_t co = (int64_t)cb * %d + cg * %d + %d;\n", c->BM, CPT, j);
            sb(b, "        if (co < %lld && oz < %lld && oy < %lld) {\n", (long long)c->Co, (long long)c->O[0], (long long)c->O[1]);
            sb(b, "            const int64_t v11 = co, v12 = oz, v13 = oy;\n");
            shift_decl(b, k, 12);
            for (int x = 0; x < c->TX; x++) {
                sb(b, "            if (x0 + %d < %lld) {\n                const int64_t v14 = x0 + %d;\n                const float ev = a%d_%d;\n", x,
                   (long long)c->O[2], x, j, x);
                shift_get(b, k, c, 16);
                for (int st = 0; st < k->nst; st++) {
                    char acc[16];
                    snprintf(acc, sizeof acc, "r%d", st * CPT + j);
                    stat_add(b, k, st, acc, 16);
                }
                sb(b, "            }\n");
            }
            sb(b, "        }\n    }\n");
        }
        int h = m, o = 16;
        sb(b, "    int idx = 0;\n");
        for (; h > 1 && o > 0; o >>= 1) {
            h /= 2;
            sb(b, "    {\n        const int up = l & %d;\n", o);
            for (int i = 0; i < h; i++)
                sb(b, "        const float q%d = __shfl_xor_sync(0xffffffffu, up ? r%d : r%d, %d);\n        r%d = (up ? r%d : r%d) + q%d;\n", i, i, i + h, o,
                   i, i + h, i, i);
            sb(b, "        idx += up ? %d : 0;\n    }\n", h);
        }
        int rest = 0;
        for (; o > 0; o >>= 1) sb(b, "    r0 += __shfl_xor_sync(0xffffffffu, r0, %d);\n", o), rest |= o;
        sb(b, "    {\n        const int st = idx / %d, j = idx %% %d;\n", CPT, CPT);
        sb(b, "        if (!(l & %d) && st < %d && (int64_t)cb * %d + cg * %d + j < %lld) atomicAdd(&ss[st * %d + cg * %d + j], r0);\n    }\n", rest, k->nst, c->BM, CPT,
           (long long)c->Co, c->BM, CPT);
        stats_flush(b, k, c);
    }
    sb(b, "}\n");
}

/* the weight gradient's staging of one voxel tile: g rows (BM channels x R * 8 voxels), the input halo (BN channels) */
static void wg_stage(sbuf *b, const jprog *p, const kern *k, const dplan *c)
{
    const int bf = c->bf, NV = c->R * 8;
    /* g: bf16 pairs of voxels (v = 2 pp), f32 single voxels */
    sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) {\n", c->BM * NV / (bf ? 2 : 1), c->nthr);
    split_e(b, reads_cl(p, k, k->gbx), NV / (bf ? 2 : 1), c->BM, "pp", "cl", 12);
    sb(b, "            const int v = pp * %d;\n", bf ? 2 : 1);
    sb(b, "            const int oz = z0 + v / %d, oy = y0 + v / 8 %% %d, ox = x0 + v %% 8;\n", 8 * c->TY, c->TY);
    sb(b, "            const int64_t co = (int64_t)co0 + cl;\n");
    sb(b, "            float lo = 0.0f, hi = 0.0f;\n");
    sb(b, "            if (co < %lld && oz < %lld && oy < %lld) {\n", (long long)c->Co, (long long)c->O[0], (long long)c->O[1]);
    sb(b, "                const int64_t v5 = n, v6 = co, v7 = oz, v8 = oy;\n");
    sb(b, "                if (ox < %lld) {\n                    const int64_t v9 = ox;\n", (long long)c->O[2]);
    value(b, k, k->gbx, "lo", 20);
    sb(b, "                }\n");
    if (bf) {
        sb(b, "                if (ox + 1 < %lld) {\n                    const int64_t v9 = ox + 1;\n", (long long)c->O[2]);
        value(b, k, k->gbx, "hi", 20);
        sb(b, "                }\n");
    }
    sb(b, "            }\n");
    if (bf) sb(b, "            gs[cl * %d + pp] = dc_pk(lo, hi);\n        }\n", c->GS);
    else sb(b, "            gs[cl * %d + pp] = lo;\n        }\n", c->GS);
    /* the input halo: rows of PXs (bf16 pairs of positions) */
    const int np = c->PZ * c->PY * c->PXs / (bf ? 2 : 1);
    sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) {\n", c->BN * np, c->nthr);
    split_e(b, reads_cl(p, k, k->ga), np, c->BN, "pp", "cl", 12);
    sb(b, "            const int q = pp * %d;\n", bf ? 2 : 1);
    sb(b, "            const int px = q %% %d, py = q / %d %% %d, pz = q / %d;\n", c->PXs, c->PXs, c->PY, c->PXs * c->PY);
    sb(b, "            const int iz = z0 + pz - %d, iy = y0 + py - %d, ix = x0 + px - %d;\n", (int)c->P[0], (int)c->P[1], (int)c->P[2]);
    sb(b, "            const int64_t ci = (int64_t)ci0 + cl;\n");
    sb(b, "            float lo = 0.0f, hi = 0.0f;\n");
    sb(b, "            if (ci < %lld && iz >= 0 && iz < %lld && iy >= 0 && iy < %lld) {\n", (long long)c->Ci, (long long)c->X[0], (long long)c->X[1]);
    sb(b, "                const int64_t v0 = n, v1 = ci, v2 = iz, v3 = iy;\n");
    sb(b, "                if (px < %d && ix >= 0 && ix < %lld) {\n                    const int64_t v4 = ix;\n", c->PX, (long long)c->X[2]);
    value(b, k, k->ga, "lo", 20);
    sb(b, "                }\n");
    if (bf) {
        sb(b, "                if (px + 1 < %d && ix + 1 >= 0 && ix + 1 < %lld) {\n                    const int64_t v4 = ix + 1;\n", c->PX,
           (long long)c->X[2]);
        value(b, k, k->ga, "hi", 20);
        sb(b, "                }\n");
    }
    sb(b, "            }\n");
    if (bf) sb(b, "            xs[cl * %d + pp] = dc_pk(lo, hi);\n        }\n", c->XS);
    else sb(b, "            xs[cl * %d + pp] = lo;\n        }\n", c->XS);
}

static void wg_head(sbuf *b, const dplan *c, const char *ty)
{
    sb(b, "    extern __shared__ %s sm[];\n    %s *gs = sm, *xs = sm + %d;\n", ty, ty, c->BM * c->GS);
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, wz = w / %d, wy = w %% %d;\n", (int)c->K[1], (int)c->K[1]);
    sb(b, "    const int co0 = (int)(blockIdx.y %% %lld) * %d, ci0 = (int)(blockIdx.y / %lld) * %d;\n", (long long)c->cbm, c->BM, (long long)c->cbm, c->BN);
}

static void wg_loop(sbuf *b, const jprog *p, const kern *k, const dplan *c)
{
    sb(b, "    const int64_t tb = (int64_t)blockIdx.x * %lld, te = tb + %lld < %lld ? tb + %lld : %lld;\n", (long long)c->tpc, (long long)c->tpc,
       (long long)c->ntile, (long long)c->tpc, (long long)c->ntile);
    sb(b, "    for (int64_t tile = tb; tile < te; tile++) {\n");
    sb(b, "    int64_t bt = tile;\n");
    sb(b, "    const int x0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", (long long)c->nt[2], c->TX, (long long)c->nt[2]);
    sb(b, "    const int y0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", (long long)c->nt[1], c->TY, (long long)c->nt[1]);
    sb(b, "    const int z0 = (int)(bt %% %lld) * %d; bt /= %lld;\n", (long long)c->nt[0], c->TZ, (long long)c->nt[0]);
    sb(b, "    const int64_t n = bt;\n");
    sb(b, "        __syncthreads();\n");
    wg_stage(b, p, k, c);
    sb(b, "        __syncthreads();\n");
}

static void wg_store(sbuf *b, const kern *k, const dplan *c, const char *co, const char *ci, const char *tx, const char *v)
{
    char at[256];
    snprintf(at, sizeof at, "b%d[((%s * %lld + %s) * %lld + wz) * %lld + wy * %lld + %s]", k->out, co, (long long)c->Ci, ci, (long long)c->K[0],
             (long long)(c->K[1] * c->K[2]), (long long)c->K[2], tx);
    if (c->chunks > 1) sb(b, "    if (%s < %lld && %s < %lld) atomicAdd(&%s, %s);\n", co, (long long)c->Co, ci, (long long)c->Ci, at, v);
    else sb(b, "    if (%s < %lld && %s < %lld) %s = %s;\n", co, (long long)c->Co, ci, (long long)c->Ci, at, v);
}

static void emit_wg_bf16(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KW = (int)c->K[2];
    header(b, p, ki, c->nthr, 2);
    wg_head(b, c, "uint32_t");
    sb(b, "    const int g = l >> 2, t = l & 3;\n");
    /* ldmatrix x4 of g: matrix m = l >> 3 is rows (m & 1) * 8.. (channels), k half m >> 1 */
    sb(b, "    const uint32_t ga = (uint32_t)__cvta_generic_to_shared(gs) + (uint32_t)((((l & 7) + (l >> 3 & 1) * 8) * %d + (l >> 4) * 4) * 4);\n", c->GS);
    sb(b, "    const uint32_t *xb = xs + g * %d + t + (wz * %d + wy) * %d;\n", c->XS, c->PY, c->PXs / 2);
    for (int x = 0; x < KW; x++)
        for (int i = 0; i < c->MT; i++)
            for (int j = 0; j < c->NT; j++)
                sb(b, "    float d%d_%d_%d_0 = 0.f, d%d_%d_%d_1 = 0.f, d%d_%d_%d_2 = 0.f, d%d_%d_%d_3 = 0.f;\n", x, i, j, x, i, j, x, i, j, x, i, j);
    wg_loop(b, p, k, c);
    for (int s = 0; s < c->R / 2; s++) {
        const int r0 = 2 * s, r1 = r0 + 1;
        const int p0 = ((r0 / c->TY) * c->PY + r0 % c->TY) * c->PXs, p1 = ((r1 / c->TY) * c->PY + r1 % c->TY) * c->PXs;
        sb(b, "        {\n");
        for (int i = 0; i < c->MT; i++)
            sb(b, "            uint4 a%d; asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(a%d.x), \"=r\"(a%d.y), \"=r\"(a%d.z), \"=r\"(a%d.w) : \"r\"(ga));\n",
               i, (i * 16 * c->GS + 8 * s) * 4, i, i, i, i);
        for (int x = 0; x < KW; x++)
            for (int j = 0; j < c->NT; j++) {
                const int o0 = j * 8 * c->XS + (p0 + x) / 2, o1 = j * 8 * c->XS + (p1 + x) / 2;
                if (x % 2 == 0) sb(b, "            { const uint32_t b0 = xb[%d], b1 = xb[%d];\n", o0, o1);
                else
                    sb(b, "            { const uint32_t b0 = __byte_perm(xb[%d], xb[%d], 0x5432), b1 = __byte_perm(xb[%d], xb[%d], 0x5432);\n", o0, o0 + 1,
                       o1, o1 + 1);
                for (int i = 0; i < c->MT; i++) sb(b, "              DC_MMA(d%d_%d_%d, a%d, b0, b1);\n", x, i, j, i);
                sb(b, "            }\n");
            }
        sb(b, "        }\n");
    }
    sb(b, "    }\n");
    for (int x = 0; x < KW; x++)
        for (int i = 0; i < c->MT; i++)
            for (int j = 0; j < c->NT; j++)
                for (int q = 0; q < 4; q++) {
                    char co[64], ci[64], v[32], tx[8];
                    snprintf(co, sizeof co, "(int64_t)(co0 + %d + g)", i * 16 + (q >> 1) * 8);
                    snprintf(ci, sizeof ci, "(int64_t)(ci0 + %d + 2 * t)", j * 8 + (q & 1));
                    snprintf(v, sizeof v, "d%d_%d_%d_%d", x, i, j, q);
                    snprintf(tx, sizeof tx, "%d", x);
                    wg_store(b, k, c, co, ci, tx, v);
                }
    sb(b, "}\n");
}

static void emit_wg_f32(sbuf *b, const jprog *p, int ki, const dplan *c)
{
    const kern *k = &p->k[ki];
    const int KW = (int)c->K[2], NX = c->PXs / 4;
    header(b, p, ki, c->nthr, c->smem > 50000 ? 1 : 2);
    wg_head(b, c, "float");
    sb(b, "    const int cgo = l >> 3, cgi = l & 7;\n");
    for (int x = 0; x < KW; x++)
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < c->BN / 8; i++) sb(b, "    float a%d_%d_%d = 0.f;\n", x, j, i);
    wg_loop(b, p, k, c);
    sb(b, "        for (int row = 0; row < %d; row++) {\n", c->R);
    sb(b, "            const int rz = row / %d, ry = row %% %d;\n", c->TY, c->TY);
    for (int j = 0; j < 4; j++)
        sb(b, "            const float4 g%d_0 = DC_LD4(&gs[(cgo * 4 + %d) * %d + row * 8]), g%d_1 = DC_LD4(&gs[(cgo * 4 + %d) * %d + row * 8 + 4]);\n",
           j, j, c->GS, j, j, c->GS);
    sb(b, "            const float *xh = xs + ((rz + wz) * %d + ry + wy) * %d;\n", c->PY, c->PXs);
    for (int i = 0; i < c->BN / 8; i++)
        for (int m = 0; m < NX; m++) sb(b, "            const float4 x%d_%d = DC_LD4(&xh[(cgi * %d + %d) * %d + %d]);\n", i, m, c->BN / 8, i, c->XS, 4 * m);
    for (int x = 0; x < KW; x++)
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < c->BN / 8; i++)
                for (int v = 0; v < 8; v++) {
                    const int xi = v + x;
                    sb(b, "            a%d_%d_%d = fmaf(g%d_%d.%c, x%d_%d.%c, a%d_%d_%d);\n", x, j, i, j, v / 4, "xyzw"[v % 4], i, xi / 4, "xyzw"[xi % 4], x, j, i);
                }
    sb(b, "        }\n    }\n");
    for (int x = 0; x < KW; x++)
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < c->BN / 8; i++) {
                char co[64], ci[64], v[32], tx[8];
                snprintf(co, sizeof co, "(int64_t)(co0 + cgo * 4 + %d)", j);
                snprintf(ci, sizeof ci, "(int64_t)(ci0 + cgi * %d + %d)", c->BN / 8, i);
                snprintf(v, sizeof v, "a%d_%d_%d", x, j, i);
                snprintf(tx, sizeof tx, "%d", x);
                wg_store(b, k, c, co, ci, tx, v);
            }
    sb(b, "}\n");
}

char *nwc_emit_cu_conv(const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
    dplan c;
    plan(k, &c);
    sbuf b = {0};
    sb(&b, "%s", "");
    if (k->kind == K_CONVW) (c.mx ? emit_pack_mx : emit_pack)(&b, p, ki, &c);
    else if (c.wg) (c.bf ? emit_wg_bf16 : emit_wg_f32)(&b, p, ki, &c);
    else (c.mx ? emit_fwd_mx : c.bf ? emit_fwd_bf16 : emit_fwd_f32)(&b, p, ki, &c);
    return b.s;
}
