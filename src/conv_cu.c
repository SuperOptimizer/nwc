/* The GPU's direct 3D convolution (lower.c dconv_kernel): stride 1, dilation 1, kernels up to 3^3, as CUDA C.
   Forward form (forward conv and data gradient): a block owns an output tile of TZ x 8 x 8 voxels and BM output channels;
   per chunk of CK input channels it stages the input tile and its halo once into shared memory (channels-last, the input's
   fused expression evaluated on the way), and every tap is a compile-time offset into it. bf16: mma m16n8k16, weights
   (packed into fragment order by a CONVW kernel) read straight into registers, the input by ldmatrix, fp32 sums. f32: FMA,
   a thread a row of 8 voxels x CPT channels, its weights float4 broadcasts.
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

/* mcuda's CPU run time computes the f32 kernels wrong (its x86-64 translation of their loops: MCUDA_JIT=0,
   MCUDA_JIT_NOLOOP=1 or MCUDA_JIT_NOCACHE=1 get them right), so there f32 convs keep the GEMM */
const char *mcuda_backend(void);
int nwc_conv_direct_ok(void)
{
    const char *e = getenv("NWC_GEMM");
    return (e && !strcmp(e, "bf16")) || !strcmp(mcuda_backend(), "gpu");
}

/* ---- the plan of a kernel: tiles, warps, shared memory ---- */
typedef struct {
    int wg, bf;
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
    c->wg = (int)d[0], c->bf = e && !strcmp(e, "bf16");
    c->N = d[1], c->Ci = d[2], c->Co = d[3];
    for (int i = 0; i < 3; i++) c->X[i] = d[4 + i], c->O[i] = d[7 + i], c->K[i] = d[10 + i], c->P[i] = d[13 + i];
    c->T = (int)(c->K[0] * c->K[1] * c->K[2]);
    c->TY = 8, c->TX = 8;
    const int KD = (int)c->K[0], KH = (int)c->K[1], KW = (int)c->K[2];
    if (!c->wg && c->bf) {
        c->BM = c->Co <= 16 ? 16 : c->Co <= 32 ? 32 : c->Co <= 48 ? 48 : 64;
        c->CK = c->Ci <= 16 ? 16 : 32;
        c->TZ = c->BM == 16 && c->CK == 16 ? 8 : 4;
        c->WM = c->BM == 64 ? 2 : 1;
        c->MT = c->BM / 16 / c->WM;
        c->WN = 8 / c->WM;
        c->R = c->TZ * c->TY;
        c->NT = c->R / c->WN;
        c->nthr = 256;
        c->SW = c->CK / 2 + 4;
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
    if (!c->wg && c->bf) {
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
    return c.bf ? c.Cop / 16 * c.T * (c.Cip / 16) * 128 : c.Cop * c.Cip * c.T;
}

void nwc_conv_grid(const kern *k, unsigned grid[3], unsigned block[3], size_t *smem, int *zero)
{
    dplan c;
    plan(k, &c);
    grid[1] = grid[2] = 1, block[1] = block[2] = 1, *smem = 0, *zero = 0;
    if (k->kind == K_CONVW) {
        nt_dtype dt;
        const int64_t n = cdiv(nwc_conv_wsize(k, &dt), 256);
        grid[0] = (unsigned)(n < 1 ? 1 : n > 4096 ? 4096 : n), block[0] = 256;
        return;
    }
    block[0] = (unsigned)c.nthr, *smem = c.smem;
    if (c.wg) grid[0] = (unsigned)c.chunks, grid[1] = (unsigned)(c.cbm * cdiv(c.Ci, c.BN)), *zero = c.chunks > 1;
    else grid[0] = (unsigned)c.ntile, grid[1] = (unsigned)c.cbm;
}

void nwc_conv_desc(const kern *k, char *buf, size_t n)
{
    dplan c;
    plan(k, &c);
    snprintf(buf, n, "%s %s %lldx%lld %lldx%lldx%lld n%lld", k->kind == K_CONVW ? "convw" : c.wg ? "dconv-wgrad" : "dconv",
             c.bf ? "bf16" : "f32", (long long)c.Ci, (long long)c.Co, (long long)c.O[0], (long long)c.O[1], (long long)c.O[2],
             (long long)c.N);
}

/* ---- emitting ---- */
static const char *ctype(nt_dtype dt) { return dt == NT_F32 ? "float" : dt == NT_I32 ? "int32_t" : "uint8_t"; }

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
    sb(b, "    }\n}\n");
}

/* staging the forward form's input chunk: q a halo position (pz, py, px), the channel(s) c0 + ... */
static void halo_pos(sbuf *b, const dplan *c, const char *q, int ind)
{
    sb(b, "%*sconst int px = %s %% %d, py = %s / %d %% %d, pz = %s / %d;\n", ind, "", q, c->PX, q, c->PX, c->PY, q, c->PX * c->PY);
    sb(b, "%*sconst int iz = z0 + pz - %d, iy = y0 + py - %d, ix = x0 + px - %d;\n", ind, "", (int)c->P[0], (int)c->P[1], (int)c->P[2]);
    sb(b, "%*sconst int inb = iz >= 0 && iz < %lld && iy >= 0 && iy < %lld && ix >= 0 && ix < %lld;\n", ind, "", (long long)c->X[0],
       (long long)c->X[1], (long long)c->X[2]);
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
    sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", NPOS * (c->CK / 2));
    sb(b, "            const int q = e %% %d, cp = e / %d;\n", NPOS, NPOS);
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
    /* the sums: c0 c1 (row g, cols 2t, 2t + 1), c2 c3 (row g + 8) */
    const int pair = c->O[2] % 2 == 0;
    for (int i = 0; i < c->MT; i++)
        for (int j = 0; j < c->NT; j++)
            for (int h = 0; h < 2; h++) {
                sb(b, "    {\n        const int64_t co = cb * %d + (wm * %d + %d) * 16 + g + %d;\n", c->BM, c->MT, i, h * 8);
                sb(b, "        const int oz = z0 + rz, oy = y0 + ry + %d, ox = x0 + 2 * t;\n", j);
                sb(b, "        if (co < %lld && oz < %lld && oy < %lld && ox < %lld) {\n", (long long)c->Co, (long long)c->O[0], (long long)c->O[1],
                   (long long)c->O[2]);
                sb(b, "            const int64_t o = (((n * %lld + co) * %lld + oz) * %lld + oy) * %lld + ox;\n", (long long)c->Co,
                   (long long)c->O[0], (long long)c->O[1], (long long)c->O[2]);
                if (pair) sb(b, "            *(float2 *)&b%d[o] = make_float2(d%d_%d_%d, d%d_%d_%d);\n", k->out, i, j, 2 * h, i, j, 2 * h + 1);
                else
                    sb(b, "            b%d[o] = d%d_%d_%d;\n            if (ox + 1 < %lld) b%d[o + 1] = d%d_%d_%d;\n", k->out, i, j, 2 * h,
                       (long long)c->O[2], k->out, i, j, 2 * h + 1);
                sb(b, "        }\n    }\n");
            }
    sb(b, "}\n");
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
    sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", npos * c->CK);
    sb(b, "            const int q = e %% %d, cl = e / %d;\n", npos, npos);
    halo_pos(b, c, "q", 12);
    sb(b, "            float val = 0.0f;\n");
    sb(b, "            if (inb && c0 + cl < %lld) {\n", (long long)c->Ci);
    sb(b, "                const int64_t v0 = n, v1 = c0 + cl, v2 = iz, v3 = iy, v4 = ix;\n");
    value(b, k, k->ga, "val", 16);
    sb(b, "            }\n");
    sb(b, "            xs[cl * %d + pz * %d + px * %d + py] = val;\n        }\n", c->CS, c->PS, c->PY);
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
    const int quad = c->O[2] % 4 == 0;
    sb(b, "    const int oz = z0 + rz, oy = y0 + ry;\n");
    sb(b, "    if (oz < %lld && oy < %lld) {\n", (long long)c->O[0], (long long)c->O[1]);
    for (int j = 0; j < CPT; j++) {
        sb(b, "        {\n            const int64_t co = (int64_t)cb * %d + cg * %d + %d;\n", c->BM, CPT, j);
        sb(b, "            if (co < %lld) {\n", (long long)c->Co);
        sb(b, "                float *o = b%d + (((n * %lld + co) * %lld + oz) * %lld + oy) * %lld + x0;\n", k->out, (long long)c->Co,
           (long long)c->O[0], (long long)c->O[1], (long long)c->O[2]);
        if (quad) {
            sb(b, "                *(float4 *)o = make_float4(a%d_0, a%d_1, a%d_2, a%d_3);\n", j, j, j, j);
            sb(b, "                if (x0 + 4 < %lld) *(float4 *)(o + 4) = make_float4(a%d_4, a%d_5, a%d_6, a%d_7);\n", (long long)c->O[2], j, j, j, j);
        } else
            for (int x = 0; x < c->TX; x++) sb(b, "                if (x0 + %d < %lld) o[%d] = a%d_%d;\n", x, (long long)c->O[2], x, j, x);
        sb(b, "            }\n        }\n");
    }
    sb(b, "    }\n}\n");
}

/* the weight gradient's staging of one voxel tile: g rows (BM channels x R * 8 voxels), the input halo (BN channels) */
static void wg_stage(sbuf *b, const kern *k, const dplan *c)
{
    const int bf = c->bf, NV = c->R * 8;
    /* g: bf16 pairs of voxels (v = 2 pp), f32 single voxels */
    sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) {\n", c->BM * NV / (bf ? 2 : 1), c->nthr);
    sb(b, "            const int pp = e %% %d, cl = e / %d, v = pp * %d;\n", NV / (bf ? 2 : 1), NV / (bf ? 2 : 1), bf ? 2 : 1);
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
    sb(b, "            const int pp = e %% %d, cl = e / %d, q = pp * %d;\n", np, np, bf ? 2 : 1);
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

static void wg_loop(sbuf *b, const kern *k, const dplan *c)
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
    wg_stage(b, k, c);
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
    wg_loop(b, k, c);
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
    wg_loop(b, k, c);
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
    if (k->kind == K_CONVW) emit_pack(&b, p, ki, &c);
    else if (c.wg) (c.bf ? emit_wg_bf16 : emit_wg_f32)(&b, p, ki, &c);
    else (c.bf ? emit_fwd_bf16 : emit_fwd_f32)(&b, p, ki, &c);
    return b.s;
}
