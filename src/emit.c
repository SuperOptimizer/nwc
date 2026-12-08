/* Emitters: kernels as C (a function per kernel over a slice of its outermost loops, run by the thread pool) or as CUDA C
   (a __global__ per kernel). Every expression node is one statement, placed in the innermost loop it depends on. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdint.h>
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

/* helpers both targets share; F marks a function (static inline, and __device__ in CUDA) */
static const char prelude[] =
    "typedef union { float f; uint32_t u; } nwc_fu;\n"
    "F uint32_t nwc_bits(float f) { nwc_fu x; x.f = f; return x.u; }\n"
    "F float nwc_float(uint32_t u) { nwc_fu x; x.u = u; return x.f; }\n"
    "F int nwc_fin(float f) { return (nwc_bits(f) & 0x7f800000u) != 0x7f800000u; }\n"
    "F int64_t nwc_fdiv(int64_t a, int64_t n) { int64_t q = a / n; return q * n > a ? q - 1 : q; }\n"
    "F int64_t nwc_fmod(int64_t a, int64_t n) { return a - nwc_fdiv(a, n) * n; }\n"
    "F uint64_t nwc_hash(uint64_t seed, uint64_t i) {\n"
    "    uint64_t z = seed ^ (i + 1) * 0x9e3779b97f4a7c15ull;\n"
    "    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }\n"
    "F float nwc_rand(uint64_t seed, uint64_t i) { return (float)((double)(nwc_hash(seed, i) >> 11) * 0x1p-53); }\n"
    "F int64_t nwc_f2i(float x, int u8) {\n"
    "    if (!nwc_fin(x)) return 0;\n"
    "    float t = truncf(x);\n"
    "    if (u8) { int64_t v = t > 4e18f ? 0 : t < -4e18f ? 0 : (int64_t)t; return nwc_fmod(v, 256); }\n"
    "    return t > 2147483647.f ? 2147483647 : t < -2147483648.f ? -2147483648ll : (int64_t)t; }\n"
    "F int64_t nwc_i2u8(int64_t v) { return nwc_fmod(v, 256); }\n"
    "F int64_t nwc_i2i32(int64_t v) { return v > 2147483647 ? 2147483647 : v < -2147483648ll ? -2147483648ll : v; }\n"
    /* round to nearest even in a format of m fraction bits, least normal exponent emin, largest finite maxv */
    "F float nwc_q(float v, int m, int emin, float maxv, int sat) {\n"
    "    uint32_t u = nwc_bits(v);\n"
    "    if (!nwc_fin(v) || (u & 0x7fffffffu) == 0) return v;\n"
    "    int e = (int)((u >> 23) & 255u) - 127;\n"
    "    if (e < emin) e = emin;\n"
    "    float q = nwc_float((uint32_t)(e - m + 127) << 23), a = nwc_float(u & 0x7fffffffu);\n"
    "    float r = rintf(a / q) * q;\n"
    "    if (r > maxv) r = sat ? maxv : nwc_float(0x7f800000u);\n"
    "    return nwc_float(nwc_bits(r) | (u & 0x80000000u)); }\n"
    "F float nwc_bf16(float v) {\n"
    "    uint32_t u = nwc_bits(v);\n"
    "    if ((u & 0x7fffffffu) > 0x7f800000u) return v;\n"
    "    return nwc_float(((u + 0x7fffu + (u >> 16 & 1u)) >> 16) << 16); }\n"
    /* MX4 (mx.h, round to nearest): one block of 32 */
    /* (the GPU: the instruction, branch free; NaN gives 6 as here) */
    "#ifdef NWC_HW_CODEC\n"
    "F unsigned nwc_e2m1(float x) {\n"
    "    uint32_t d;\n"
    "    asm(\"{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }\" : \"=r\"(d) : \"f\"(0.0f), \"f\"(x));\n"
    "    return x != x ? 7u : d & 15u; }\n"
    "#else\n"
    "F unsigned nwc_e2m1(float x) {\n"
    "    uint32_t u = nwc_bits(x), s = (u >> 28) & 8u, a = u & 0x7fffffffu;\n"
    "    if (a > 0x7f800000u) return 7u;\n"
    "    if (a > 0x40a00000u) return s | 7u;\n"
    "    if (a >= 0x3f800000u) return s | (((a + 0x1fffffu + ((a >> 22) & 1u)) >> 22) - 252u);\n"
    "    if (a <= 0x3e800000u) return s;\n"
    "    if (a < 0x3f400000u) return s | 1u;\n"
    "    return s | 2u; }\n"
    "#endif\n"
    /* (magnitude m = 2 e + mantissa: 2^(e-1) (1 + mantissa / 2) is the float of bits (m + 252) << 22 for m >= 2; 0, 0.5 below) */
    "F float nwc_e2m1_dec(unsigned n) {\n"
    "    const uint32_t m = n & 7u;\n"
    "    return nwc_float((m > 1u ? (m + 252u) << 22 : m * 0x3f000000u) | (n & 8u) << 28); }\n"
    "F void nwc_mx4(const float *in, float *out) {\n"
    "    float v[32]; uint32_t am = 0;\n"
    "    for (int i = 0; i < 32; i++) {\n"
    "        uint32_t b = nwc_bits(in[i]) & 0x7fffffffu; v[i] = in[i];\n"
    "        if (b < 0x00800000u) v[i] = nwc_float(nwc_bits(in[i]) & 0x80000000u), b = 0;\n"
    "        am = b > am ? b : am; }\n"
    "    uint32_t q = nwc_bits(nwc_float(am) * (1.f / 6.f));\n"
    "    int e;\n"
    "    if ((q & 0x7fffffffu) >= 0x7f800000u) e = 128;\n"
    "    else { e = (int)((q >> 23) & 0xff) - 127 + ((q & 0x7fffff) != 0); e = e < -126 ? -126 : e > 126 ? 126 : e; }\n"
    "    float m = nwc_float((uint32_t)(127 - e) << 23), sc = nwc_float((uint32_t)(e + 127) << 23);\n"
    "    for (int i = 0; i < 32; i++) out[i] = nwc_e2m1_dec(nwc_e2m1(v[i] * m)) * sc; }\n";

/* the stored formats' codecs, shared with the reference */
static const char mxq_src[] = {
#embed "mxq.inc"
    , 0};

static const char cpu_gemm_prelude[];
static const char *ctype(nt_dtype dt)
{
    return dt == NT_F32 ? "float" : dt == NT_I32 ? "int32_t" : (int)dt == ST_BF16 ? "uint16_t" : "uint8_t";
}
/* the value at index t<i> of slot s, decoded from its storage */
static void load(sbuf *b, const jprog *p, int s, int i)
{
    const jslot *q = &p->slot[s];
    switch ((int)q->dt) {
    case ST_BF16: sb(b, "nwc_ldbf(b%d, t%d)", s, i); break;
    case ST_MX8: case ST_MX4:
        sb(b, "nwc_ld%c(b%d, t%d, %lldll, %d)", (int)q->dt == ST_MX8 ? '8' : '4', s, i, (long long)nwc_slot_so(q), nwc_slot_bw(q));
        break;
    default: sb(b, "b%d[t%d]", s, i);
    }
}

/* ---- levels: the loop each expression node belongs in ---- */
typedef struct {
    const kern *k;
    int *lvl;          /* by node; -1 unreachable */
    int *varlvl;       /* by variable */
    int nlvl;
} lv;

static int level(lv *L, int e)
{
    if (L->lvl[e] != -2) return L->lvl[e];
    const xn *x = &L->k->p.x[e];
    int l = 0;
    int ch[3] = {-1, -1, -1};
    switch (x->k) {
    case X_VAR: l = L->varlvl[x->a]; break;
    case X_LOAD: case X_RAND: ch[0] = x->b; break;
    case X_UN: case X_CAST: case X_QUANT: ch[0] = x->a; break;
    case X_BIN: ch[0] = x->a, ch[1] = x->b; break;
    case X_SEL: ch[0] = x->a, ch[1] = x->b, ch[2] = x->c; break;
    default: break;
    }
    for (int i = 0; i < 3; i++)
        if (ch[i] >= 0) {
            const int c = level(L, ch[i]);
            l = c > l ? c : l;
        }
    return L->lvl[e] = l;
}

static void lit_f(sbuf *b, double v)
{
    const float f = (float)v;
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) sb(b, "nwc_float(0x%08xu)", u);
    else sb(b, "%af", (double)f);
}

static void stmt(sbuf *b, const kern *k, int e, int ind)
{
    const xn *x = &k->p.x[e];
    /* integers whose bounds fit 32 bits compute in 32 (the GPU's 64-bit division is a long subroutine) */
    sb(b, "%*sconst %s t%d = ", ind, "", x->ty == TY_F ? "float" : x->lo >= INT32_MIN && x->hi <= INT32_MAX ? "int" : "int64_t", e);
    const xn *A = x->k == X_UN || x->k == X_BIN || x->k == X_CAST || x->k == X_QUANT ? &k->p.x[x->a] : nullptr;
    switch (x->k) {
    case X_CF: lit_f(b, x->f); break;
    case X_CI: sb(b, "%lldll", (long long)x->i); break;
    case X_VAR: sb(b, "v%d", x->a); break;
    case X_LOAD:
        if (x->ty == TY_F) load(b, k->p.prog, x->a, x->b);
        else sb(b, "(int64_t)b%d[t%d]", x->a, x->b);
        break;
    case X_RAND: sb(b, "nwc_rand(%lluull, (uint64_t)t%d)", (unsigned long long)x->i, x->b); break;
    case X_UN:
        if (x->ty == TY_I) {
            static const char *const f[] = {[U_NEG] = "-t%d", [U_ABS] = "t%1$d < 0 ? -t%1$d : t%1$d", [U_RELU] = "t%1$d > 0 ? t%1$d : 0"};
            sb(b, f[x->op], x->a);
            break;
        }
        switch ((xun)x->op) {
        case U_NEG: sb(b, "-t%d", x->a); break;
        case U_EXP: sb(b, "expf(t%d)", x->a); break;
        case U_LOG: sb(b, "logf(t%d)", x->a); break;
        case U_SQRT: sb(b, "sqrtf(t%d)", x->a); break;
        case U_RECIP: sb(b, "1.0f / t%d", x->a); break;
        case U_RELU: sb(b, "t%d > 0.0f ? t%d : 0.0f", x->a, x->a); break;
        case U_SIGMOID: sb(b, "1.0f / (1.0f + expf(-t%d))", x->a); break;
        case U_TANH: sb(b, "tanhf(t%d)", x->a); break;
        case U_ABS: sb(b, "fabsf(t%d)", x->a); break;
        case U_SIN: sb(b, "sinf(t%d)", x->a); break;
        case U_COS: sb(b, "cosf(t%d)", x->a); break;
        case U_FLOOR: sb(b, "floorf(t%d)", x->a); break;
        }
        break;
    case X_BIN: {
        const int a = x->a, c = x->b;
        switch ((xbin)x->op) {
        case B_ADD: sb(b, "t%d + t%d", a, c); break;
        case B_SUB: sb(b, "t%d - t%d", a, c); break;
        case B_MUL: sb(b, "t%d * t%d", a, c); break;
        case B_DIV:
            if (A->ty == TY_F) sb(b, "t%d / t%d", a, c);
            else if (A->lo >= 0) sb(b, "t%d / t%d", a, c);
            else sb(b, "nwc_fdiv(t%d, t%d)", a, c);
            break;
        case B_MOD:
            if (A->lo >= 0) sb(b, "t%d %% t%d", a, c);
            else sb(b, "nwc_fmod(t%d, t%d)", a, c);
            break;
        case B_MAX: sb(b, "t%d >= t%d ? t%d : t%d", a, c, a, c); break;
        case B_MIN: sb(b, "t%d <= t%d ? t%d : t%d", a, c, a, c); break;
        case B_LT: sb(b, "(int64_t)(t%d < t%d)", a, c); break;
        case B_EQ: sb(b, "(int64_t)(t%d == t%d)", a, c); break;
        case B_AND: sb(b, "(int64_t)(t%d && t%d)", a, c); break;
        }
        break;
    }
    case X_SEL: sb(b, "t%d ? t%d : t%d", x->a, x->b, x->c); break;
    case X_CAST:
        if (x->op == NT_F32) sb(b, "(float)t%d", x->a);
        else if (A->ty == TY_F) sb(b, "nwc_f2i(t%d, %d)", x->a, x->op == NT_U8);
        else sb(b, x->op == NT_U8 ? "nwc_i2u8(t%d)" : "nwc_i2i32(t%d)", x->a);
        break;
    case X_QUANT:
        switch (x->op) {
        case NT_FMT_BF16: sb(b, "nwc_bf16(t%d)", x->a); break;
        case NT_FMT_F16: sb(b, "nwc_q(t%d, 10, -14, 65504.f, 0)", x->a); break;
        case NT_FMT_E4M3: sb(b, "nwc_q(t%d, 3, -6, 448.f, 1)", x->a); break;
        default: sb(b, "nwc_q(t%d, 2, -14, 57344.f, 1)", x->a); break;
        }
        break;
    }
    sb(b, ";\n");
}

static void emit_level(sbuf *b, lv *L, int l, int ind)
{
    for (int e = 0; e < L->k->p.n; e++)
        if (L->lvl[e] == l) stmt(b, L->k, e, ind);
}

/* mark the nodes the kernel uses (-2: to be levelled), the rest -1 */
static void mark(lv *L, int e)
{
    if (e < 0 || L->lvl[e] != -1) return;
    L->lvl[e] = -2;
    const xn *x = &L->k->p.x[e];
    switch (x->k) {
    case X_LOAD: case X_RAND: mark(L, x->b); break;
    case X_UN: case X_CAST: case X_QUANT: mark(L, x->a); break;
    case X_BIN: mark(L, x->a), mark(L, x->b); break;
    case X_SEL: mark(L, x->a), mark(L, x->b), mark(L, x->c); break;
    default: break;
    }
}
static void lv_init(lv *L, const kern *k)
{
    L->k = k;
    L->lvl = malloc((size_t)(k->p.n ? k->p.n : 1) * sizeof *L->lvl);
    L->varlvl = calloc((size_t)(k->rank + k->nred + 1), sizeof *L->varlvl);
    for (int e = 0; e < k->p.n; e++) L->lvl[e] = -1;
    if (k->kind != K_MX4) mark(L, k->root);
    for (int j = 0; j < k->nxo; j++) mark(L, k->xr[j]);
    if (k->kind == K_SCATTER) mark(L, k->aux);
}
static void lv_place(lv *L)
{
    for (int e = 0; e < L->k->p.n; e++)
        if (L->lvl[e] == -2) level(L, e);
}
static void lv_free(lv *L) { free(L->lvl), free(L->varlvl); }

/* the slots a kernel reads or writes, ascending */
static int kslots(const jprog *p, const kern *k, int *s)
{
    char *u = calloc((size_t)p->nslot, 1);
    u[k->out] = 1;
    for (int j = 0; j < k->nxo; j++) u[k->xo[j]] = 1;
    if (k->kind == K_MX4 || (k->kind == K_CONV && k->aux >= 0)) u[k->aux] = 1;
    for (int e = 0; e < k->p.n; e++)
        if (k->p.x[e].k == X_LOAD) u[k->p.x[e].a] = 1;
    int n = 0;
    for (int i = 0; i < p->nslot; i++)
        if (u[i]) s[n++] = i;
    free(u);
    return n;
}

static int64_t prod(const int64_t *s, int a, int b)
{
    int64_t n = 1;
    for (int i = a; i < b; i++) n *= s[i];
    return n;
}

/* C: the outermost P output axes are split over the threads */
int nwc_c_split(const kern *k)
{
    if (k->kind == K_SCATTER) return k->rank;
    const int64_t want = 8 * (int64_t)nwc_threads();
    int P = 0;
    while (P < k->rank && prod(k->shape, 0, P) < want) P++;
    return P;
}

static void out_index(sbuf *b, const kern *k)
{
    int any = 0;
    for (int d = 0; d < k->rank; d++)
        if (k->shape[d] > 1) sb(b, "%s(int64_t)v%d * %lldll", any++ ? " + " : "", d, (long long)prod(k->shape, d + 1, k->rank));
    if (!any) sb(b, "0");
}

static void unravel_vars(sbuf *b, const kern *k, int v0, int v1, const int64_t *ext, const char *flat, int ind)
{
    int64_t s = 1;
    for (int d = v1 - 1; d >= v0; d--) {
        const int64_t e = ext[d - v0];
        if (e > 1) sb(b, "%*sconst int64_t v%d = (%s / %lldll) %% %lldll;\n", ind, "", d, flat, (long long)s, (long long)e);
        s *= e;
    }
    (void)k;
}

static void acc_init(sbuf *b, const kern *k, const char *ty, int ind)
{
    if (k->redop == R_SUM) sb(b, "%*s%s acc = 0;\n", ind, "", ty);
    else sb(b, "%*s%s acc = %s;\n", ind, "", ty, !strcmp(ty, "float") ? "-0x1.fffffep127f" : "(int64_t)-0x7fffffffffffffffll");
}
static void acc_add(sbuf *b, const kern *k, int root, int ind)
{
    if (k->redop == R_SUM) sb(b, "%*sacc += t%d;\n", ind, "", root);
    else sb(b, "%*sacc = t%d > acc ? t%d : acc;\n", ind, "", root, root);
}

static void emit_c_gemm(sbuf *b, const jprog *p, int ki);

/* a stored format's writer (lower.c qst_kernel): blocks p (bw channels at one position) of the domain [N][spatial...][nb] */
int64_t nwc_qst_tiles(const kern *k) { const int64_t nb = k->shape[k->rank - 1]; return (prod(k->shape, 0, k->rank) / nb + 31) / 32 * nb; }
static void emit_qst(sbuf *b, const jprog *p, int ki, int cu)
{
    const kern *k = &p->k[ki];
    const jslot *q = &p->slot[k->out];
    int sl[256];
    const int ns = kslots(p, k, sl), r = k->rank, bw = (int)k->red[0], o = k->out, dt = (int)q->dt;
    const int64_t total = prod(k->shape, 0, r), nb = k->shape[r - 1], C = k->dc[2], S = k->dc[3], np = total / nb, so = nwc_slot_so(q);
    const unsigned long long seed = (unsigned long long)k->dc[1];
    if (cu) {
        sb(b, "extern \"C\" __global__ void k%d(", ki);
        for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
        sb(b, ") {\n");
    } else {
        sb(b, "static void k%d(void *const *B, int64_t lo, int64_t hi) {\n", ki);
        for (int i = 0; i < ns; i++) sb(b, "    %s *const b%d = (%s *)B[%d];\n", ctype(p->slot[sl[i]].dt), sl[i], ctype(p->slot[sl[i]].dt), sl[i]);
    }
    lv L;
    lv_init(&L, k);
    for (int d = 0; d < r; d++) L.varlvl[d] = 1;
    L.varlvl[r] = cu ? 1 : 2;
    lv_place(&L);
    emit_level(b, &L, 0, 4);
    if (!cu) {   /* a block a thread: its values, then the codec */
        sb(b, "    for (int64_t p = lo; p < hi; p++) {\n");
        unravel_vars(b, k, 0, r, k->shape, "p", 8);
        emit_level(b, &L, 1, 8);
        sb(b, "        float qv[32];\n        for (int64_t v%d = 0; v%d < %d; v%d++) {\n", r, r, bw, r);
        emit_level(b, &L, 2, 12);
        sb(b, "            qv[v%d] = t%d;\n        }\n", r, k->root);
        if (dt == ST_BF16) sb(b, "        for (int j = 0; j < %d; j++) b%d[p * %d + j] = nwc_stbf(qv[j]);\n", bw, o, bw);
        else {   /* the flat index of the block's first value in the row-major tensor keys the rounding */
            sb(b, "        const int64_t qp = p / %lldll, qi = ((qp / %lldll) * %lldll + (p %% %lldll) * %d) * %lldll + qp %% %lldll;\n", (long long)nb,
               (long long)S, (long long)C, (long long)nb, bw, (long long)S, (long long)S);
            sb(b, "        nwc_st%c(qv, %d, b%d, p, %lldll, %lluull, (uint64_t)qi, %lldull);\n", dt == ST_MX8 ? '8' : '4', bw, o, (long long)so, seed,
               (long long)S);
        }
        sb(b, "    }\n}\n");
        lv_free(&L);
        return;
    }
    /* GPU: a thread block per tile of 32 positions x one channel block. The values go through shared memory, read along the
       positions (coalesced for a row-major source); then 8 threads a position, cpt channels each, find the block's scale with
       shuffles and store their run of codes. */
    const int cpt = (bw + 15) / 16 * 2;
    sb(b, "    __shared__ float qt[%d];\n", 32 * bw);
    sb(b, "    for (int64_t tb = blockIdx.x; tb < %lldll; tb += gridDim.x) {\n", (long long)nwc_qst_tiles(k));
    sb(b, "        const int64_t blk = tb %% %lldll, pos0 = tb / %lldll * 32;\n", (long long)nb, (long long)nb);
    sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", 32 * bw);
    sb(b, "            const int pl = e & 31;\n            float val = 0.0f;\n");
    sb(b, "            if (pos0 + pl < %lldll) {\n", (long long)np);
    sb(b, "                const int64_t p = (pos0 + pl) * %lldll + blk, v%d = e >> 5;\n", (long long)nb, r);
    unravel_vars(b, k, 0, r, k->shape, "p", 16);
    emit_level(b, &L, 1, 16);
    sb(b, "                val = t%d;\n            }\n            qt[e] = val;\n        }\n        __syncthreads();\n", k->root);
    sb(b, "        {\n            const int pl = threadIdx.x >> 3, j0 = (threadIdx.x & 7) * %d;\n", cpt);
    sb(b, "            const int64_t pos = pos0 + pl, p = pos * %lldll + blk;\n", (long long)nb);
    for (int i = 0; i < cpt; i++) sb(b, "            float w%d = j0 + %d < %d ? qt[(j0 + %d) * 32 + pl] : 0.0f;\n", i, i, bw, i);
    if (dt != ST_BF16) {
        sb(b, "            uint32_t am = 0;\n");
        for (int i = 0; i < cpt; i++) sb(b, "            w%d = nwc_mx_ftz(w%d);\n            am = (nwc_bits(w%d) & 0x7fffffffu) > am ? nwc_bits(w%d) & 0x7fffffffu : am;\n", i, i, i, i);
        for (int m = 1; m < 8; m <<= 1) sb(b, "            { const uint32_t o = __shfl_xor_sync(0xffffffffu, am, %d); am = o > am ? o : am; }\n", m);
    }
    sb(b, "            if (pos < %lldll && j0 < %d) {\n", (long long)np, bw);
    if (dt == ST_BF16) {
        for (int i = 0; i < cpt; i++) sb(b, "                if (j0 + %d < %d) b%d[p * %d + j0 + %d] = nwc_stbf(w%d);\n", i, bw, o, bw, i, i);
    } else {
        const int f4 = dt == ST_MX4;
        sb(b, "                const int qe = nwc_mx_e(am, %d);\n                const float m = nwc_float((uint32_t)(127 - qe) << 23);\n", f4);
        sb(b, "                if (j0 == 0) b%d[%lldll + p] = (uint8_t)(qe + 127);\n", o, (long long)so);
        if (seed) sb(b, "                const uint64_t qi = (uint64_t)(((pos / %lldll) * %lldll + blk * %d + j0) * %lldll + pos %% %lldll);\n", (long long)S,
                     (long long)C, bw, (long long)S, (long long)S);
        for (int i = 0; i < cpt; i++) {
            if (seed) sb(b, "                const float g%d = nwc_q_%s(w%d * m, nwc_sr_u(%lluull, qi + %dull * %lldull), 1);\n", i, f4 ? "e2m1" : "e4m3", i, seed, i, (long long)S);
            else sb(b, "                const float g%d = nwc_q_%s(w%d * m, 0.0f, 0);\n", i, f4 ? "e2m1" : "e4m3", i);
        }
        for (int i = 0; i < cpt; i += f4 ? 2 : 1) {
            sb(b, "                if (j0 + %d < %d) ", i, bw);
            if (f4) sb(b, "b%d[(p * %d + j0 + %d) >> 1] = (uint8_t)(nwc_e2m1(g%d) | nwc_e2m1(g%d) << 4);\n", o, bw, i, i, i + 1);
            else sb(b, "b%d[p * %d + j0 + %d] = (uint8_t)nwc_enc_e4m3(g%d);\n", o, bw, i, i);
        }
    }
    sb(b, "            }\n        }\n        __syncthreads();\n    }\n}\n");
    lv_free(&L);
}

static void emit_cu_gemm_body(sbuf *b, const jprog *p, int ki, const gcfg *c, const char *name);

static void emit_attn(sbuf *b, const jprog *p, int ki, int cu);
static void emit_sub(sbuf *b, const kern *k, int root, int ind);
static void emit_c_kernel(sbuf *b, const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
    if (k->kind == K_GEMM) { emit_c_gemm(b, p, ki); return; }
    if (k->kind == K_QST) { emit_qst(b, p, ki, 0); return; }
    if (k->kind == K_ATTN) { emit_attn(b, p, ki, 0); return; }
    int sl[256];
    const int ns = kslots(p, k, sl);
    sb(b, "static void k%d(void *const *B, int64_t lo, int64_t hi) {\n", ki);
    for (int i = 0; i < ns; i++) sb(b, "    %s *const b%d = (%s *)B[%d];\n", ctype(p->slot[sl[i]].dt), sl[i], ctype(p->slot[sl[i]].dt), sl[i]);
    if (k->kind == K_MX4) {
        sb(b, "    for (int64_t q = lo; q < hi; q++) nwc_mx4(b%d + 32 * q, b%d + 32 * q);\n}\n", k->aux, k->out);
        return;
    }
    lv L;
    lv_init(&L, k);
    const int P = nwc_c_split(k);
    /* levels: 0 entry, 1 the split axes, then one per remaining output axis and per reduction axis of extent > 1 */
    int nl = 2;
    for (int d = 0; d < P; d++) L.varlvl[d] = 1;
    for (int d = P; d < k->rank; d++) L.varlvl[d] = k->shape[d] > 1 ? nl++ : 1;
    const int lout = nl - 1;
    for (int r = 0; r < k->nred; r++) L.varlvl[k->rank + r] = k->red[r] > 1 ? nl++ : lout;
    lv_place(&L);
    const xty rty = k->p.x[k->root].ty;
    const char *aty = rty == TY_F ? "float" : "int64_t";
    emit_level(b, &L, 0, 4);
    sb(b, "    for (int64_t p = lo; p < hi; p++) {\n");
    unravel_vars(b, k, 0, P, k->shape, "p", 8);
    emit_level(b, &L, 1, 8);
    int ind = 8, l = 2;
    for (int d = P; d < k->rank; d++)
        if (k->shape[d] > 1) {
            sb(b, "%*sfor (int64_t v%d = 0; v%d < %lldll; v%d++) {\n", ind, "", d, d, (long long)k->shape[d], d);
            ind += 4;
            emit_level(b, &L, l++, ind);
        }
    if (k->kind == K_SCATTER) {
        sb(b, "%*sif (t%d >= 0 && t%d < %lldll) b%d[t%d] += t%d;\n", ind, "", k->aux, k->aux, (long long)p->slot[k->out].numel, k->out,
           k->aux, k->root);
    } else if (k->redop != R_NONE) {
        acc_init(b, k, aty, ind);
        const int ind0 = ind;
        for (int r = 0; r < k->nred; r++)
            if (k->red[r] > 1) {
                const int v = k->rank + r;
                sb(b, "%*sfor (int64_t v%d = 0; v%d < %lldll; v%d++) {\n", ind, "", v, v, (long long)k->red[r], v);
                ind += 4;
                emit_level(b, &L, l++, ind);
            }
        acc_add(b, k, k->root, ind);
        while (ind > ind0) ind -= 4, sb(b, "%*s}\n", ind, "");
        sb(b, "%*sb%d[", ind, "", k->out), out_index(b, k), sb(b, "] = (%s)acc;\n", ctype(p->slot[k->out].dt));
    } else {
        sb(b, "%*sb%d[", ind, "", k->out), out_index(b, k), sb(b, "] = (%s)t%d;\n", ctype(p->slot[k->out].dt), k->root);
        for (int j = 0; j < k->nxo; j++) sb(b, "%*sb%d[", ind, "", k->xo[j]), out_index(b, k), sb(b, "] = (%s)t%d;\n", ctype(p->slot[k->xo[j]].dt), k->xr[j]);
    }
    while (ind > 8) ind -= 4, sb(b, "%*s}\n", ind, "");
    sb(b, "    }\n}\n");
    lv_free(&L);
}


/* ---- attention without tensor cores (lower.c attn_kernel): a task a query row (forward; backward: its dq) or a key row
   (backward: its dk, dv), the scores recomputed and softmaxed online, nothing of S x S stored. The CPU's, and the GPU's
   under f32 (a thread a task). ---- */
static void asub(sbuf *b, const kern *k, int root, const char *dst, int ind)
{
    sb(b, "%*s{\n", ind, "");
    emit_sub(b, k, root, ind + 4);
    sb(b, "%*s%s t%d;\n%*s}\n", ind + 4, "", dst, root, ind, "");
}
/* the visibility of key v2 from query v1 (causal, window) as a condition, or null */
static void attn_vis(sbuf *b, const kern *k)
{
    sb(b, "1");
    if (k->dc[5]) sb(b, " && v2 <= v1");
    if (k->dc[6]) sb(b, " && v1 - v2 < %lldll && v2 - v1 < %lldll", (long long)k->dc[6], (long long)k->dc[6]);
}
static void attn_score(sbuf *b, const kern *k, const char *qd, const char *kd, int ind)
{
    const long long D = (long long)k->dc[3];
    sb(b, "%*sfloat s = 0.0f;\n%*sfor (v3 = 0; v3 < %lldll; v3++) {\n", ind, "", ind, "", D);
    if (qd) sb(b, "%*s    float a = %s;\n", ind, "", qd);
    else sb(b, "%*s    float a;\n", ind, ""), asub(b, k, k->at[0], "a =", ind + 4);
    if (kd) sb(b, "%*s    float c = %s;\n", ind, "", kd);
    else sb(b, "%*s    float c;\n", ind, ""), asub(b, k, k->at[1], "c =", ind + 4);
    sb(b, "%*s    s += a * c;\n%*s}\n%*ss *= %af;\n", ind, "", ind, "", ind, "", (double)(float)(1 / sqrt((double)D)));
    if (k->at[3] >= 0) asub(b, k, k->at[3], "s +=", ind);
}
static void emit_attn(sbuf *b, const jprog *p, int ki, int cu)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = kslots(p, k, sl);
    const long long B = (long long)k->dc[0], Sq = (long long)k->dc[1], Sk = (long long)k->dc[2], D = (long long)k->dc[3], Dv = (long long)k->dc[4];
    const long long W = Sq * D + Sk * D + Sk * Dv;
    if (cu) {
        sb(b, "extern \"C\" __global__ void k%d(", ki);
        for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
        sb(b, ") {\n    for (int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; p < %lldll; p += (int64_t)gridDim.x * blockDim.x) {\n",
           (long long)k->shape[0]);
    } else {
        sb(b, "static void k%d(void *const *B, int64_t lo, int64_t hi) {\n", ki);
        for (int i = 0; i < ns; i++) sb(b, "    %s *const b%d = (%s *)B[%d];\n", ctype(p->slot[sl[i]].dt), sl[i], ctype(p->slot[sl[i]].dt), sl[i]);
        sb(b, "    for (int64_t p = lo; p < hi; p++) {\n");
    }
    sb(b, "        int64_t v0, v1, v2, v3, v4;\n        float r0[%lld], r1[%lld], r2[%lld];\n", D > Dv ? D : Dv, D > Dv ? D : Dv, D > Dv ? D : Dv);
    if (!k->dc[7]) {
        sb(b, "        v0 = p / %lldll, v1 = p %% %lldll;\n", Sq, Sq);
        sb(b, "        for (v3 = 0; v3 < %lldll; v3++) {\n", D), asub(b, k, k->at[0], "r0[v3] =", 12), sb(b, "        }\n");
        sb(b, "        for (v4 = 0; v4 < %lldll; v4++) r1[v4] = 0.0f;\n        float m = -1e30f, l = 0.0f;\n", Dv);
        sb(b, "        for (v2 = 0; v2 < %lldll; v2++) {\n            if (!(", Sk), attn_vis(b, k), sb(b, ")) continue;\n");
        attn_score(b, k, "r0[v3]", nullptr, 12);
        sb(b, "            if (!(s > -1e30f)) continue;\n");
        sb(b, "            if (s > m) {\n                const float c = l > 0.0f ? expf(m - s) : 0.0f;\n                l *= c;\n");
        sb(b, "                for (v4 = 0; v4 < %lldll; v4++) r1[v4] *= c;\n                m = s;\n            }\n", Dv);
        sb(b, "            const float e = expf(s - m);\n            l += e;\n            for (v4 = 0; v4 < %lldll; v4++) {\n", Dv);
        sb(b, "                float x;\n"), asub(b, k, k->at[2], "x =", 16), sb(b, "                r1[v4] += e * x;\n            }\n        }\n");
        sb(b, "        float *const y = b%d + p * %lldll;\n", k->out, Dv + 1);
        sb(b, "        for (v4 = 0; v4 < %lldll; v4++) y[v4] = l > 0.0f ? r1[v4] / l : 0.0f;\n", Dv);
        sb(b, "        y[%lld] = l > 0.0f ? m + logf(l) : nwc_float(0xff800000u);\n    }\n}\n", Dv);
        return;
    }
    const float sc = (float)(1 / sqrt((double)D));
    /* dq of query row (v0, v1): dS K over the keys */
    sb(b, "        if (p < %lldll) {\n            v0 = p / %lldll, v1 = p %% %lldll;\n            float lse, di = 0.0f;\n", B * Sq, Sq, Sq);
    asub(b, k, k->at[5], "lse =", 12);
    sb(b, "            for (v4 = 0; v4 < %lldll; v4++) {\n                float g, o;\n", Dv);
    asub(b, k, k->at[6], "g =", 16), asub(b, k, k->at[4], "o =", 16);
    sb(b, "                r1[v4] = g, di += g * o;\n            }\n");
    sb(b, "            for (v3 = 0; v3 < %lldll; v3++) {\n", D), asub(b, k, k->at[0], "r0[v3] =", 16), sb(b, "                r2[v3] = 0.0f;\n            }\n");
    sb(b, "            if (lse > -1e30f)\n            for (v2 = 0; v2 < %lldll; v2++) {\n                if (!(", Sk), attn_vis(b, k), sb(b, ")) continue;\n");
    attn_score(b, k, "r0[v3]", nullptr, 16);
    sb(b, "                const float e = expf(s - lse);\n                float dp = 0.0f;\n                for (v4 = 0; v4 < %lldll; v4++) {\n", Dv);
    sb(b, "                    float x;\n"), asub(b, k, k->at[2], "x =", 20), sb(b, "                    dp += r1[v4] * x;\n                }\n");
    sb(b, "                const float ds = e * (dp - di) * %af;\n                for (v3 = 0; v3 < %lldll; v3++) {\n", (double)sc, D);
    sb(b, "                    float x;\n"), asub(b, k, k->at[1], "x =", 20), sb(b, "                    r2[v3] += ds * x;\n                }\n            }\n");
    sb(b, "            for (v3 = 0; v3 < %lldll; v3++) b%d[v0 * %lldll + v1 * %lldll + v3] = r2[v3];\n", D, k->out, W, D);
    /* dk, dv of key row (v0, v2): over the queries */
    sb(b, "        } else {\n            const int64_t pp = p - %lldll;\n            v0 = pp / %lldll, v2 = pp %% %lldll;\n", B * Sq, Sk, Sk);
    sb(b, "            float dk[%lld], dv[%lld];\n", D, Dv);
    sb(b, "            for (v3 = 0; v3 < %lldll; v3++) {\n", D), asub(b, k, k->at[1], "r0[v3] =", 16), sb(b, "                dk[v3] = 0.0f;\n            }\n");
    sb(b, "            for (v4 = 0; v4 < %lldll; v4++) {\n", Dv), asub(b, k, k->at[2], "r1[v4] =", 16), sb(b, "                dv[v4] = 0.0f;\n            }\n");
    sb(b, "            for (v1 = 0; v1 < %lldll; v1++) {\n                if (!(", Sq), attn_vis(b, k), sb(b, ")) continue;\n                float lse;\n");
    asub(b, k, k->at[5], "lse =", 16);
    sb(b, "                if (!(lse > -1e30f)) continue;\n");
    attn_score(b, k, nullptr, "r0[v3]", 16);
    sb(b, "                const float e = expf(s - lse);\n                float di = 0.0f, dp = 0.0f;\n");
    sb(b, "                for (v4 = 0; v4 < %lldll; v4++) {\n                    float g, o;\n", Dv);
    asub(b, k, k->at[6], "g =", 20), asub(b, k, k->at[4], "o =", 20);
    sb(b, "                    di += g * o, dp += g * r1[v4], dv[v4] += e * g;\n                }\n");
    sb(b, "                const float ds = e * (dp - di) * %af;\n                for (v3 = 0; v3 < %lldll; v3++) {\n", (double)sc, D);
    sb(b, "                    float x;\n"), asub(b, k, k->at[0], "x =", 20), sb(b, "                    dk[v3] += ds * x;\n                }\n            }\n");
    sb(b, "            for (v3 = 0; v3 < %lldll; v3++) b%d[v0 * %lldll + %lldll + v2 * %lldll + v3] = dk[v3];\n", D, k->out, W, Sq * D, D);
    sb(b, "            for (v4 = 0; v4 < %lldll; v4++) b%d[v0 * %lldll + %lldll + v2 * %lldll + v4] = dv[v4];\n        }\n    }\n}\n", Dv, k->out, W,
       Sq * D + Sk * D, Dv);
}

char *nwc_emit_c(const jprog *p)
{
    sbuf b = {0};
    /* a shared object loaded into a static program can import only the GNU C library's table (microc dl.c), so the math it
       needs comes through a table the runtime fills (jit.c) */
    sb(&b, "/* generated by nwc */\n#include <stdint.h>\n#include <math.h>\n"
           "struct nwc_libm { float (*expf)(float), (*logf)(float), (*sqrtf)(float), (*tanhf)(float), (*sinf)(float), (*cosf)(float),\n"
           "    (*floorf)(float), (*truncf)(float), (*rintf)(float); };\n"
           "struct nwc_libm nwc_libm;\n"
           "#define expf nwc_libm.expf\n#define logf nwc_libm.logf\n#define sqrtf nwc_libm.sqrtf\n#define tanhf nwc_libm.tanhf\n"
           "#define sinf nwc_libm.sinf\n#define cosf nwc_libm.cosf\n#define floorf nwc_libm.floorf\n#define truncf nwc_libm.truncf\n"
           "#define rintf nwc_libm.rintf\n"
           "#define F static inline\n%s\n"
           "#define fabsf(x) nwc_float(nwc_bits(x) & 0x7fffffffu)\n%s%s", prelude, mxq_src, cpu_gemm_prelude);
    for (int i = 0; i < p->nk; i++) emit_c_kernel(&b, p, i);
    sb(&b, "void (*const nwc_kernels[])(void *const *, int64_t, int64_t) = {");
    for (int i = 0; i < p->nk; i++) sb(&b, "k%d, ", i);
    sb(&b, "0};\n");
    return b.s;
}

/* ---- CUDA ---- */
int nwc_cu_blockred(const kern *k)
{
    return k->kind == K_MAP && k->redop != R_NONE && prod(k->shape, 0, k->rank) <= 4096 && prod(k->red, 0, k->nred) >= 512;
}

/* a block reduction over few outputs and a long domain splits each output over S blocks that add their partial sums
   atomically (into an output the runtime zeroes); sums into f32 / i32 only */
int nwc_cu_split(const jprog *p, const kern *k)
{
    if (!nwc_cu_blockred(k) || k->redop != R_SUM || (p->slot[k->out].dt != NT_F32 && p->slot[k->out].dt != NT_I32)) return 1;
    const int64_t total = prod(k->shape, 0, k->rank), red = prod(k->red, 0, k->nred);
    int64_t S = red / (256 * 32);
    const int64_t want = (512 + total - 1) / total;
    if (S > want) S = want;
    if (S * total > 65535) S = 65535 / total;
    return S < 1 ? 1 : (int)S;
}

static void emit_cu_kernel(sbuf *b, const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
    if (k->kind == K_CONV || k->kind == K_CONVW) {
        char *s = nwc_emit_cu_conv(p, ki, nullptr);
        sb(b, "%s", s);
        free(s);
        return;
    }
    if (k->kind == K_QST) {
        emit_qst(b, p, ki, 1);
        return;
    }
    if (k->kind == K_ATTN) {
        if (nwc_attn_tc(k)) {
            char *s = nwc_emit_cu_attn(p, ki);
            sb(b, "%s", s);
            free(s);
        } else emit_attn(b, p, ki, 1);
        return;
    }
    if (k->kind == K_GEMM) {
        char name[32];
        snprintf(name, sizeof name, "k%d", ki);
        emit_cu_gemm_body(b, p, ki, &p->cfg[ki], name);
        return;
    }
    int sl[256];
    const int ns = kslots(p, k, sl);
    sb(b, "extern \"C\" __global__ void k%d(", ki);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n");
    const char *gtid = "(int64_t)blockIdx.x * blockDim.x + threadIdx.x", *gstride = "(int64_t)gridDim.x * blockDim.x";
    if (k->kind == K_MX4) {
        sb(b, "    for (int64_t q = %s; q < %lldll; q += %s) nwc_mx4(b%d + 32 * q, b%d + 32 * q);\n}\n", gtid,
           (long long)(p->slot[k->out].numel / 32), gstride, k->aux, k->out);
        return;
    }
    lv L;
    lv_init(&L, k);
    const int br = nwc_cu_blockred(k);
    /* levels: 0 entry, 1 the output element, 2.. reduction axes (thread loops) or 2 the strided reduction (block) */
    for (int d = 0; d < k->rank; d++) L.varlvl[d] = 1;
    int nl = 2;
    for (int r = 0; r < k->nred; r++) L.varlvl[k->rank + r] = br ? 2 : k->red[r] > 1 ? nl++ : 1;
    lv_place(&L);
    const xty rty = k->p.x[k->root].ty;
    const char *aty = rty == TY_F ? "float" : "int64_t";
    const int64_t total = prod(k->shape, 0, k->rank);
    emit_level(b, &L, 0, 4);
    if (br) {
        sb(b, "    __shared__ %s sh[256];\n", aty);
        const int S = nwc_cu_split(p, k);
        if (S > 1) sb(b, "    for (int64_t p = blockIdx.x / %d, part = blockIdx.x %% %d; p < %lldll; p += %lldll) {\n", S, S, (long long)total, (long long)total);
        else sb(b, "    for (int64_t p = blockIdx.x, part = 0; p < %lldll; p += gridDim.x) {\n", (long long)total);
        unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
        emit_level(b, &L, 1, 8);
        acc_init(b, k, aty, 8);
        sb(b, "        for (int64_t q = part * 256 + threadIdx.x; q < %lldll; q += %d) {\n", (long long)prod(k->red, 0, k->nred), 256 * S);
        if (k->rperm) sb(b, "            const int64_t qp = q %% %d * %lldll + q / %d;\n", k->rperm, (long long)(k->red[0] / k->rperm), k->rperm);   /* (lower.c red_perm) */
        unravel_vars(b, k, k->rank, k->rank + k->nred, k->red, k->rperm ? "qp" : "q", 12);
        emit_level(b, &L, 2, 12);
        acc_add(b, k, k->root, 12);
        sb(b, "        }\n        sh[threadIdx.x] = acc;\n        __syncthreads();\n");
        sb(b, "        for (int s = 128; s > 0; s >>= 1) {\n            if ((int)threadIdx.x < s) ");
        if (k->redop == R_SUM) sb(b, "sh[threadIdx.x] += sh[threadIdx.x + s];\n");
        else sb(b, "sh[threadIdx.x] = sh[threadIdx.x + s] > sh[threadIdx.x] ? sh[threadIdx.x + s] : sh[threadIdx.x];\n");
        sb(b, "            __syncthreads();\n        }\n");
        if (S > 1) sb(b, "        if (threadIdx.x == 0) atomicAdd(&b%d[", k->out), out_index(b, k), sb(b, "], (%s)sh[0]);\n", ctype(p->slot[k->out].dt));
        else sb(b, "        if (threadIdx.x == 0) b%d[", k->out), out_index(b, k), sb(b, "] = (%s)sh[0];\n", ctype(p->slot[k->out].dt));
        sb(b, "        __syncthreads();\n    }\n}\n");
        lv_free(&L);
        return;
    }
    sb(b, "    for (int64_t p = %s; p < %lldll; p += %s) {\n", gtid, (long long)total, gstride);
    if (k->fast && k->redop == R_NONE && k->kind == K_MAP) {   /* threads along another axis than the last (lower.c: loads coalesce) */
        const int f = k->fast - 1;
        int64_t s = k->shape[f];
        sb(b, "        const int64_t v%d = p %% %lldll;\n", f, (long long)s);
        for (int d = k->rank - 1; d >= 0; d--)
            if (d != f && k->shape[d] > 1) sb(b, "        const int64_t v%d = (p / %lldll) %% %lldll;\n", d, (long long)s, (long long)k->shape[d]), s *= k->shape[d];
    } else unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
    emit_level(b, &L, 1, 8);
    int ind = 8, l = 2;
    if (k->kind == K_SCATTER) {
        sb(b, "%*sif (t%d >= 0 && t%d < %lldll) atomicAdd(&b%d[t%d], t%d);\n", ind, "", k->aux, k->aux, (long long)p->slot[k->out].numel,
           k->out, k->aux, k->root);
    } else if (k->redop != R_NONE) {
        acc_init(b, k, aty, ind);
        for (int r = 0; r < k->nred; r++)
            if (k->red[r] > 1) {
                const int v = k->rank + r;
                sb(b, "%*sfor (int64_t v%d = 0; v%d < %lldll; v%d++) {\n", ind, "", v, v, (long long)k->red[r], v);
                ind += 4;
                emit_level(b, &L, l++, ind);
            }
        acc_add(b, k, k->root, ind);
        while (ind > 8) ind -= 4, sb(b, "%*s}\n", ind, "");
        sb(b, "%*sb%d[", ind, "", k->out), out_index(b, k), sb(b, "] = (%s)acc;\n", ctype(p->slot[k->out].dt));
    } else {
        sb(b, "%*sb%d[", ind, "", k->out), out_index(b, k), sb(b, "] = (%s)t%d;\n", ctype(p->slot[k->out].dt), k->root);
        for (int j = 0; j < k->nxo; j++) sb(b, "%*sb%d[", ind, "", k->xo[j]), out_index(b, k), sb(b, "] = (%s)t%d;\n", ctype(p->slot[k->xo[j]].dt), k->xr[j]);
    }
    sb(b, "    }\n}\n");
    lv_free(&L);
}

char *nwc_emit_cu(const jprog *p)
{
    sbuf b = {0};
    sb(&b, "/* generated by nwc */\n#include <stdint.h>\n#define F __device__ static inline\n#define NWC_HW_CODEC 1\n%s%s\n", prelude, mxq_src);
    for (int i = 0; i < p->nk; i++) emit_cu_kernel(&b, p, i);
    return b.s;
}

/* exported for the runtime */
int nwc_kslots(const jprog *p, const kern *k, int *s) { return kslots(p, k, s); }

/* ======== GEMM kernels ======== */
static void emit_sub(sbuf *b, const kern *k, int root, int ind);
char *nwc_cu_sub(const kern *k, int root, int ind)
{
    sbuf b = {0};
    sb(&b, "%s", "");
    emit_sub(&b, k, root, ind);
    return b.s;
}

/* the statements of the subexpression at root, in a block of their own (so names t<id> never collide), its value t<root> */
static void mark_reach(const kern *k, int e, char *u)
{
    if (e < 0 || u[e]) return;
    u[e] = 1;
    const xn *x = &k->p.x[e];
    switch (x->k) {
    case X_LOAD: case X_RAND: mark_reach(k, x->b, u); break;
    case X_UN: case X_CAST: case X_QUANT: mark_reach(k, x->a, u); break;
    case X_BIN: mark_reach(k, x->a, u), mark_reach(k, x->b, u); break;
    case X_SEL: mark_reach(k, x->a, u), mark_reach(k, x->b, u), mark_reach(k, x->c, u); break;
    default: break;
    }
}
static void emit_sub(sbuf *b, const kern *k, int root, int ind)
{
    char *u = calloc((size_t)k->p.n + 1, 1);
    mark_reach(k, root, u);
    for (int e = 0; e < k->p.n; e++)
        if (u[e]) stmt(b, k, e, ind);
    free(u);
}

/* ---- CPU: tasks of MC x NB outputs; B packed KC x NB, A packed KC x 6, an AVX2 6 x 16 microkernel ---- */
/* MR 5: 10 accumulators, 2 B vectors and a broadcast fill the 13 vector registers mcc allocates (3 are its scratch) */
enum { G_MC = 80, G_KC = 256, G_MR = 5 };
int nwc_c_gemm_nb(const kern *k)
{
    const int64_t mt = (k->gm + G_MC - 1) / G_MC, t64 = k->gb * mt * ((k->gn + 63) / 64);
    return t64 >= 3 * nwc_threads() ? 64 : 16;
}
/* split-K when the output tiles are too few for the threads: each split at least two KC blocks */
int nwc_c_gemm_ks(const kern *k)
{
    const int nb = nwc_c_gemm_nb(k);
    const int64_t t = k->gb * ((k->gm + G_MC - 1) / G_MC) * ((k->gn + nb - 1) / nb), T = nwc_threads();
    if (t >= 2 * T) return 1;
    int64_t ks = (4 * T + t - 1) / t;
    const int64_t mx = k->gk / (2 * G_KC);
    if (ks > mx) ks = mx;
    return ks < 1 ? 1 : (int)ks;
}
int64_t nwc_c_gemm_tasks(const kern *k)
{
    const int nb = nwc_c_gemm_nb(k);
    return k->gb * ((k->gm + G_MC - 1) / G_MC) * ((k->gn + nb - 1) / nb) * nwc_c_gemm_ks(k);
}

static const char cpu_gemm_prelude[] =
    "#include <immintrin.h>\n"
    "#include <stdlib.h>\n"
    /* c[5][16] (row stride ldc) += a[kc][5] b[kc][16] */
    "static inline void nwc_ukr(int64_t kc, const float *a, const float *b, float *c, int ldc) {\n"
    "    __m256 c00 = _mm256_loadu_ps(c + 0 * ldc), c01 = _mm256_loadu_ps(c + 0 * ldc + 8);\n"
    "    __m256 c10 = _mm256_loadu_ps(c + 1 * ldc), c11 = _mm256_loadu_ps(c + 1 * ldc + 8);\n"
    "    __m256 c20 = _mm256_loadu_ps(c + 2 * ldc), c21 = _mm256_loadu_ps(c + 2 * ldc + 8);\n"
    "    __m256 c30 = _mm256_loadu_ps(c + 3 * ldc), c31 = _mm256_loadu_ps(c + 3 * ldc + 8);\n"
    "    __m256 c40 = _mm256_loadu_ps(c + 4 * ldc), c41 = _mm256_loadu_ps(c + 4 * ldc + 8);\n"
    "    for (int64_t k = 0; k < kc; k++, b += 16, a += 5) {\n"
    "        const __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8);\n"
    "        __m256 x = _mm256_broadcast_ss(a + 0); c00 = _mm256_fmadd_ps(x, b0, c00); c01 = _mm256_fmadd_ps(x, b1, c01);\n"
    "        x = _mm256_broadcast_ss(a + 1); c10 = _mm256_fmadd_ps(x, b0, c10); c11 = _mm256_fmadd_ps(x, b1, c11);\n"
    "        x = _mm256_broadcast_ss(a + 2); c20 = _mm256_fmadd_ps(x, b0, c20); c21 = _mm256_fmadd_ps(x, b1, c21);\n"
    "        x = _mm256_broadcast_ss(a + 3); c30 = _mm256_fmadd_ps(x, b0, c30); c31 = _mm256_fmadd_ps(x, b1, c31);\n"
    "        x = _mm256_broadcast_ss(a + 4); c40 = _mm256_fmadd_ps(x, b0, c40); c41 = _mm256_fmadd_ps(x, b1, c41);\n"
    "    }\n"
    "    _mm256_storeu_ps(c + 0 * ldc, c00); _mm256_storeu_ps(c + 0 * ldc + 8, c01);\n"
    "    _mm256_storeu_ps(c + 1 * ldc, c10); _mm256_storeu_ps(c + 1 * ldc + 8, c11);\n"
    "    _mm256_storeu_ps(c + 2 * ldc, c20); _mm256_storeu_ps(c + 2 * ldc + 8, c21);\n"
    "    _mm256_storeu_ps(c + 3 * ldc, c30); _mm256_storeu_ps(c + 3 * ldc + 8, c31);\n"
    "    _mm256_storeu_ps(c + 4 * ldc, c40); _mm256_storeu_ps(c + 4 * ldc + 8, c41);\n"
    "}\n"
    "static inline void nwc_addf(float *p, float v) {\n"
    "    uint32_t o = __atomic_load_n((uint32_t *)p, __ATOMIC_RELAXED), n;\n"
    "    do { n = nwc_bits(nwc_float(o) + v); } while (!__atomic_compare_exchange_n((uint32_t *)p, &o, n, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));\n"
    "}\n";

/* CPU operand packing: the nodes of an operand's expression split by what they depend on, the row variable r and k (v3):
   row-only nodes are computed once per task into arrays over the rows, k-only ones once per k, the rest per element */
typedef struct { char *u, *dr, *dk, *fr, *fk; } cpack;
static int is_const_var(const xn *x) { return x->k == X_CF || x->k == X_CI || x->k == X_VAR; }
static void cp_init(cpack *c, const kern *k, int root, int rv)
{
    const int n = k->p.n + 1;
    c->u = calloc((size_t)n, 1), c->dr = calloc((size_t)n, 1), c->dk = calloc((size_t)n, 1), c->fr = calloc((size_t)n, 1), c->fk = calloc((size_t)n, 1);
    mark_reach(k, root, c->u);
    for (int e = 0; e < k->p.n; e++) {
        const xn *x = &k->p.x[e];
        int ch[3] = {-1, -1, -1};
        switch (x->k) {
        case X_VAR: c->dr[e] = x->a == rv, c->dk[e] = x->a == 3; continue;
        case X_LOAD: case X_RAND: ch[0] = x->b; break;
        case X_UN: case X_CAST: case X_QUANT: ch[0] = x->a; break;
        case X_BIN: ch[0] = x->a, ch[1] = x->b; break;
        case X_SEL: ch[0] = x->a, ch[1] = x->b, ch[2] = x->c; break;
        default: continue;
        }
        for (int i = 0; i < 3; i++)
            if (ch[i] >= 0) c->dr[e] |= c->dr[ch[i]], c->dk[e] |= c->dk[ch[i]];
    }
    /* frontiers: hoisted nodes used by a per-element node, and the root itself when it does not depend on k */
    if (c->dr[root] && !c->dk[root] && !is_const_var(&k->p.x[root])) c->fr[root] = 1;
    for (int e = 0; e < k->p.n; e++) {
        if (!c->u[e] || !(c->dr[e] && c->dk[e])) continue;
        const xn *x = &k->p.x[e];
        const int ch[3] = {x->k == X_LOAD || x->k == X_RAND ? x->b : x->a, x->k == X_BIN || x->k == X_SEL ? x->b : -1, x->k == X_SEL ? x->c : -1};
        if (is_const_var(x)) continue;
        for (int i = 0; i < 3; i++) {
            const int q = ch[i];
            if (q < 0 || is_const_var(&k->p.x[q])) continue;
            if (c->dr[q] && !c->dk[q]) c->fr[q] = 1;
            if (c->dk[q] && !c->dr[q]) c->fk[q] = 1;
        }
    }
}
static void cp_free(cpack *c) { free(c->u), free(c->dr), free(c->dk), free(c->fr), free(c->fk); }
static const char *ity(const xn *x) { return x->ty == TY_F ? "float" : x->lo >= INT32_MIN && x->hi <= INT32_MAX ? "int" : "int64_t"; }
/* the nodes of one class: 0 row-only (and constants), 1 k-only (and constants), 2 per element (and constants) */
static void cp_emit(sbuf *b, const kern *k, const cpack *c, int cls, int ind)
{
    for (int e = 0; e < k->p.n; e++) {
        if (!c->u[e]) continue;
        const xn *x = &k->p.x[e];
        const int r = c->dr[e], q = c->dk[e];
        const int mine = cls == 0 ? r && !q : cls == 1 ? q && !r : r && q;
        if (mine || (!r && !q) || (cls == 2 && x->k == X_VAR)) stmt(b, k, e, ind);
        else if (cls == 2 && c->fr[e]) sb(b, "%*sconst %s t%d = hr%d[j];\n", ind, "", ity(x), e, e);
    }
}
/* the per-row arrays of a pack, filled for rows 0..nr-1 (rows past the edge clamped to the last) */
static void cp_rows(sbuf *b, const kern *k, const cpack *c, const char *rv, const char *row0, const char *nvalid, int nr, int ind)
{
    for (int e = 0; e < k->p.n; e++)
        if (c->fr[e]) sb(b, "%*s%s hr%d[%d];\n", ind, "", ity(&k->p.x[e]), e, nr);
    sb(b, "%*sfor (int j = 0; j < %d; j++) {\n", ind, "", nr);
    sb(b, "%*s    const int64_t %s = %s + (j < %s ? j : %s - 1);\n", ind, "", rv, row0, nvalid, nvalid);
    cp_emit(b, k, c, 0, ind + 4);
    for (int e = 0; e < k->p.n; e++)
        if (c->fr[e]) sb(b, "%*s    hr%d[j] = t%d;\n", ind, "", e, e);
    sb(b, "%*s}\n", ind, "");
}

/* a task: one MC x NB output tile over one k split; tasks run n-tile fastest so a thread's consecutive tasks share their
   A. Per KC block: B packed into 16-column panels (each 16 KB, kept in L1 while every 5-row block of A passes it). A is
   packed for the whole k split at once when that fits 8 MB, once per (batch, m tile, split) a thread meets */
static void emit_c_gemm(sbuf *b, const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = kslots(p, k, sl), NB = nwc_c_gemm_nb(k), KS = nwc_c_gemm_ks(k);
    const long long M = k->gm, N = k->gn, K = k->gk, nmt = (k->gm + G_MC - 1) / G_MC, nnt = (k->gn + NB - 1) / NB;
    const long long chunk = ((K + KS - 1) / KS + G_KC - 1) / G_KC * G_KC, nkb = chunk / G_KC;
    const int acache = (double)nkb * G_MC * G_KC * 4 <= 8e6;
    const long long asz = acache ? nkb * G_MC * G_KC : G_MC * G_KC;
    cpack ca, cbp;
    cp_init(&ca, k, k->ga, 1), cp_init(&cbp, k, k->gbx, 2);
    sb(b, "static void k%d(void *const *B, int64_t lo, int64_t hi) {\n", ki);
    for (int i = 0; i < ns; i++) sb(b, "    %s *const b%d = (%s *)B[%d];\n", ctype(p->slot[sl[i]].dt), sl[i], ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, "    float *const ws = malloc(sizeof(float) * (%dll + %lldll + %dll));\n", G_KC * NB, asz, G_MC * NB);
    sb(b, "    float *const bp = ws, *const apc = ws + %d, *const cb = ws + %lldll + %d;\n", G_KC * NB, asz, G_KC * NB);
    sb(b, "    int64_t pa = -1;\n");
    sb(b, "    for (int64_t task = lo; task < hi; task++) {\n");
    sb(b, "        const int64_t nt = task %% %lldll, t2 = task / %lldll, ks = t2 %% %d, t3 = t2 / %d;\n", nnt, nnt, KS, KS);
    sb(b, "        const int64_t v0 = t3 / %lldll, mt = t3 %% %lldll;\n", nmt, nmt);
    sb(b, "        const int64_t m0 = mt * %d, n0 = nt * %d, kbeg = ks * %lldll, kend = kbeg + %lldll < %lldll ? kbeg + %lldll : %lldll;\n", G_MC,
       NB, chunk, chunk, K, chunk, K);
    sb(b, "        const int mc = m0 + %d <= %lldll ? %d : (int)(%lldll - m0), nc = n0 + %d <= %lldll ? %d : (int)(%lldll - n0);\n", G_MC, M,
       G_MC, M, NB, N, NB, N);
    sb(b, "        for (int i = 0; i < %d; i++) cb[i] = 0;\n", G_MC * NB);
    /* A: apc[kblock][rowblock][kk][6] */
    if (acache) {
    sb(b, "        if (pa != t2) {\n            pa = t2;\n");
    sb(b, "            for (int j = 0; j < (mc + 4) / 5 * 5; j++) {\n");
    sb(b, "                const int64_t v1 = m0 + (j < mc ? j : mc - 1);\n");
    cp_emit(b, k, &ca, 0, 16);
    sb(b, "                for (int64_t v3 = kbeg; v3 < kend; v3++) {\n");
    sb(b, "                    const int64_t kb = (v3 - kbeg) / %d, kk = (v3 - kbeg) %% %d;\n", G_KC, G_KC);
    sb(b, "                    float val = 0.0f;\n                    if (j < mc) {\n");
    /* in the A pack the row is the outer loop: k-only and per-element nodes both per element */
    for (int e = 0; e < k->p.n; e++)
        if (ca.u[e] && ca.dk[e]) stmt(b, k, e, 24);
        else if (ca.u[e] && !ca.dr[e]) stmt(b, k, e, 24);
    sb(b, "                        val = t%d;\n                    }\n", k->ga);
    sb(b, "                    apc[kb * %d + (j / 5) * %d + kk * 5 + j %% 5] = val;\n                }\n            }\n        }\n", G_MC * G_KC, G_KC * G_MR);
    }
    /* B row arrays, once per task */
    cp_rows(b, k, &cbp, "v2", "n0", "nc", NB, 8);
    sb(b, "        for (int64_t k0 = kbeg; k0 < kend; k0 += %d) {\n", G_KC);
    sb(b, "            const int kc = k0 + %d <= kend ? %d : (int)(kend - k0);\n", G_KC, G_KC);
    if (!acache) {   /* A for this block only */
        sb(b, "            for (int j = 0; j < (mc + 4) / 5 * 5; j++) {\n                const int64_t v1 = m0 + (j < mc ? j : mc - 1);\n");
        cp_emit(b, k, &ca, 0, 16);
        sb(b, "                for (int kk = 0; kk < kc; kk++) {\n                    const int64_t v3 = k0 + kk;\n                    float val = 0.0f;\n");
        sb(b, "                    if (j < mc) {\n");
        for (int e = 0; e < k->p.n; e++)
            if (ca.u[e] && (ca.dk[e] || !ca.dr[e])) stmt(b, k, e, 24);
        sb(b, "                        val = t%d;\n                    }\n                    apc[(j / 5) * %d + kk * 5 + j %% 5] = val;\n                }\n            }\n",
           k->ga, G_KC * G_MR);
    }
    /* pack B: bp[panel][kk][16] */
    sb(b, "            for (int kk = 0; kk < kc; kk++) {\n                const int64_t v3 = k0 + kk;\n");
    cp_emit(b, k, &cbp, 1, 16);
    sb(b, "                for (int j = 0; j < %d; j++) {\n                    const int64_t v2 = n0 + j;\n                    float val = 0.0f;\n", NB);
    sb(b, "                    if (j < nc) {\n");
    cp_emit(b, k, &cbp, 2, 24);
    sb(b, "                        val = t%d;\n                    }\n                    bp[(j >> 4) * %d + kk * 16 + (j & 15)] = val;\n                }\n            }\n",
       k->gbx, G_KC * 16);
    if (acache) sb(b, "            const float *const ap = apc + (k0 - kbeg) / %d * %d;\n", G_KC, G_MC * G_KC);
    else sb(b, "            const float *const ap = apc;\n");
    sb(b, "            for (int jp = 0; jp < (nc + 15) / 16; jp++)\n");
    sb(b, "                for (int i0 = 0; i0 < mc; i0 += 5) nwc_ukr(kc, ap + (i0 / 5) * %d, bp + jp * %d, cb + i0 * %d + jp * 16, %d);\n", G_KC * G_MR,
       G_KC * 16, NB, NB);
    sb(b, "        }\n");
    /* store (split-K: added atomically into the output the runtime zeroed) */
    sb(b, "        for (int i = 0; i < mc; i++) {\n            const int64_t v1 = m0 + i;\n");
    sb(b, "            for (int j = 0; j < nc; j++) {\n                const int64_t v2 = n0 + j;\n");
    emit_sub(b, k, k->gout, 16);
    if (KS > 1) sb(b, "                nwc_addf(&b%d[t%d], cb[i * %d + j]);\n", k->out, k->gout, NB);
    else sb(b, "                b%d[t%d] = cb[i * %d + j];\n", k->out, k->gout, NB);
    sb(b, "            }\n        }\n    }\n    free(ws);\n}\n");
    cp_free(&ca), cp_free(&cbp);
}

/* ---- GPU ---- */
static void unroll_note(sbuf *b) { (void)b; }

/* the global -> shared loads of one operand: e over rows x BK, order 1 walks k fastest. Each thread loads the same
   (row, k offset) pairs every k step, so when they are few (cnt) the load is rewritten with k = h BK + kk (h the
   k tile, kk the offset in it: fresh variables vh, vk) and its nodes split three ways: those free of h are computed
   once per (thread, j) before the k loop (ld_pre) into registers h<tag><node>_<j> (the row and kk are fixed there),
   those on h alone once per k step, and only those on h and (the row or kk) per element (ld_loop) */
typedef struct {
    const kern *k;
    int root, rows, bk, ord, nthr, cnt, vh, vk, n, lit;   /* n: the pool size its arrays cover; lit: kk = j (one row a thread) */
    const char *rv, *row0, *tag;
    int64_t rext;
    char *u, *lv, *it, *fr, *sp;   /* reached, level (0 pre, 1 per k step, 2 per element), computed per k step, frontier,
                                      per element: 1 a range test, 2 a select of a load, 3 folded into one of those */
} ldop;

static int ld_ch(const xn *x, int c)
{
    switch (x->k) {
    case X_LOAD: case X_RAND: return c ? -1 : x->b;
    case X_UN: case X_CAST: case X_QUANT: return c ? -1 : x->a;
    case X_BIN: return c == 0 ? x->a : c == 1 ? x->b : -1;
    case X_SEL: return c == 0 ? x->a : c == 1 ? x->b : x->c;
    default: return -1;
    }
}

/* the level of every node: 1 on vh (and in lit mode vk), 2 also on the row or vk, 0 on neither */
static void ld_levels(const xpool *p, int vh, int vk, int rvi, int lit, char *lv)
{
    char *dh = calloc((size_t)p->n + 1, 1), *dr = calloc((size_t)p->n + 1, 1);
    for (int e = 0; e < p->n; e++) {   /* children come before parents */
        const xn *x = &p->x[e];
        if (x->k == X_VAR) dh[e] = x->a == vh || x->a == 3 || (lit && x->a == vk), dr[e] = x->a == rvi || x->a == vk || x->a == 3;
        for (int c = 0; c < 3; c++) {
            const int q = ld_ch(x, c);
            if (q >= 0) dh[e] |= dh[q], dr[e] |= dr[q];
        }
        lv[e] = dh[e] ? dr[e] ? 2 : 1 : 0;
    }
    free(dh), free(dr);
}

/* the expression rebuilt with each integer sum regrouped by level, ((level 1 terms) + (level 0 terms + constant)) +
   level 2 terms, so the parts on h alone and those before the loop are each one hoisted value */
typedef struct { xpool *p; const char *lv; int *m; } ldra;
static int ld_flat(const xpool *p, int e, int *lf, int nl)
{
    const xn *x = &p->x[e];
    if (x->k == X_BIN && x->op == B_ADD && x->ty == TY_I && nl < 60) return ld_flat(p, x->b, lf, ld_flat(p, x->a, lf, nl));
    lf[nl] = e;
    return nl + 1;
}
static int ld_add(xpool *p, int a, int b) { return a < 0 ? b : b < 0 ? a : x_node(p, (xn){.k = X_BIN, .ty = TY_I, .op = B_ADD, .a = a, .b = b}); }
static int ld_ra(ldra *R, int e)
{
    if (R->m[e] >= 0) return R->m[e];
    xn x = R->p->x[e];
    int r = e;
    if (x.k == X_BIN && x.op == B_ADD && x.ty == TY_I) {
        int lf[64], g[3] = {-1, -1, -1};
        const int nl = ld_flat(R->p, e, lf, 0);
        int64_t c = 0;
        for (int i = 0; i < nl; i++) {
            if (R->p->x[lf[i]].k == X_CI) {
                c += R->p->x[lf[i]].i;
                continue;
            }
            const int l = R->lv[lf[i]], t = ld_ra(R, lf[i]);
            g[l] = ld_add(R->p, g[l], t);
        }
        if (c) {
            const int l = g[0] >= 0 ? 0 : g[1] >= 0 ? 1 : 2;
            g[l] = ld_add(R->p, g[l], x_ci(R->p, c));
        }
        r = ld_add(R->p, ld_add(R->p, g[1], g[0]), g[2]);
    } else if (x.k != X_CF && x.k != X_CI && x.k != X_VAR) {
        if (x.k == X_LOAD || x.k == X_RAND) x.b = ld_ra(R, x.b);
        else {
            x.a = ld_ra(R, x.a);
            if (x.k == X_BIN || x.k == X_SEL) x.b = ld_ra(R, x.b);
            if (x.k == X_SEL) x.c = ld_ra(R, x.c);
        }
        r = x_node(R->p, x);
    }
    return R->m[e] = r;
}

static void ld_init(ldop *o, const kern *k, int root, int rows, int bk, int ord, int nthr, int rvi, const char *rv, const char *row0,
                    int64_t rext, const char *tag)
{
    *o = (ldop){k, root, rows, bk, ord, nthr, 0, -1, -1, 0, 0, rv, row0, tag, rext, nullptr, nullptr, nullptr, nullptr, nullptr};
    const int per = rows * bk / nthr;
    if (rows * bk % nthr || per > 32) return;
    /* fresh variables per BK, so nodes hash-consed with the bounds of one tile size never meet another's */
    int lg = 0;
    while (lg < 7 && (1 << lg) < bk) lg++;
    xpool *p = (xpool *)&k->p;
    const int vh = 4 + 2 * lg, vk = vh + 1;
    p->vext[vh] = (k->gk + bk - 1) / bk, p->vext[vk] = bk;
    const int lit = !ord && nthr == rows;
    int r = x_subst(p, root, 3, x_bin(p, B_ADD, x_bin(p, B_MUL, x_var(p, vh), x_ci(p, bk)), x_var(p, vk)));
    {
        const int n1 = p->n;
        char *lv = calloc((size_t)n1 + 1, 1);
        int *m = malloc(((size_t)n1 + 1) * sizeof *m);
        for (int e = 0; e < n1; e++) m[e] = -1;
        ld_levels(p, vh, vk, rvi, lit, lv);
        r = ld_ra(&(ldra){p, lv, m}, r);
        free(lv), free(m);
    }
    const int n = p->n;
    o->u = calloc((size_t)n + 1, 1), o->lv = calloc((size_t)n + 1, 1), o->it = calloc((size_t)n + 1, 1), o->fr = calloc((size_t)n + 1, 1);
    mark_reach(k, r, o->u);
    ld_levels(p, vh, vk, rvi, lit, o->lv);
    if (o->lv[r] != 2) return;
    for (int e = 0; e < n; e++)
        if (o->u[e] && o->lv[e] == 2)
            for (int c = 0; c < 3; c++) {
                const int q = ld_ch(&p->x[e], c);
                if (q >= 0 && o->lv[q] == 1) mark_reach(k, q, o->it);
            }
    int nf = 0;
    for (int e = 0; e < n; e++)
        if (o->u[e] && o->lv[e] == 2)
            for (int c = 0; c < 3; c++) {
                const int q = ld_ch(&p->x[e], c);
                if (q < 0 || o->lv[q] || o->it[q]) continue;
                const int qk = p->x[q].k;
                if (qk == X_CF || qk == X_CI || qk == X_VAR) continue;
                nf += !o->fr[q], o->fr[q] = 1;
            }
    /* per element, -1 < x && x < n is one unsigned compare, and a select of a load (clamped into bounds) loads only
       where it is kept */
    o->sp = calloc((size_t)n + 1, 1);
    int *nu = calloc((size_t)n + 1, sizeof *nu);
    for (int e = 0; e < n; e++)
        if (o->u[e])
            for (int c = 0; c < 3; c++)
                if (ld_ch(&p->x[e], c) >= 0) nu[ld_ch(&p->x[e], c)]++;
    for (int e = 0; e < n; e++) {
        const xn *x = &p->x[e];
        if (!o->u[e] || o->lv[e] != 2 || (x->k != X_BIN && x->k != X_SEL)) continue;
        const int one2a = nu[x->a] == 1 && o->lv[x->a] == 2, one2b = nu[x->b] == 1 && o->lv[x->b] == 2;
        if (x->k == X_BIN && x->op == B_AND && one2a && one2b) {
            const xn *A = &p->x[x->a], *B = &p->x[x->b];
            if (A->k == X_BIN && A->op == B_LT && B->k == X_BIN && B->op == B_LT && A->b == B->a && p->x[A->a].k == X_CI && p->x[A->a].i == -1 &&
                p->x[B->b].k == X_CI && p->x[B->b].i > 0)
                o->sp[e] = 1, o->sp[x->a] = o->sp[x->b] = 3;
        }
        if (x->k == X_SEL && x->ty == TY_F && one2b && p->x[x->b].k == X_LOAD && p->x[x->b].ty == TY_F) {
            o->sp[e] = 2, o->sp[x->b] = 3;
            const int i = p->x[x->b].b;
            const xn *mn = &p->x[i], *mx = mn->k == X_BIN && mn->op == B_MIN ? &p->x[mn->a] : nullptr;
            if (mx && nu[i] == 1 && o->lv[i] == 2 && mx->k == X_BIN && mx->op == B_MAX && nu[mn->a] == 1 && o->lv[mn->a] == 2 &&
                p->x[mx->b].k == X_CI && p->x[mx->b].i == 0)
                o->sp[i] = o->sp[mn->a] = 3;
        }
    }
    free(nu);
    /* lit: the row is the thread's for every j and kk the literal j, so what depends on kk is folded per element and
       what is hoisted is one set of registers */
    if (nf * (lit ? 1 : per) <= 96) o->cnt = per, o->root = r, o->vh = vh, o->vk = vk, o->n = n, o->lit = lit;
}
static void ld_free(ldop *o) { free(o->u), free(o->lv), free(o->it), free(o->fr), free(o->sp); }

static const char *ld_ty(const xn *x) { return x->ty == TY_F ? "float" : x->lo >= INT32_MIN && x->hi <= INT32_MAX ? "int" : "int64_t"; }

static void ld_rk(sbuf *b, const ldop *o, int j, int ind)
{
    if (o->lit) {
        sb(b, "%*sconst int kk = %d, rr = threadIdx.x;\n", ind, "", j);
        return;
    }
    sb(b, "%*sconst int e = threadIdx.x + %d;\n", ind, "", j * o->nthr);
    if (o->ord) sb(b, "%*sconst int kk = e %% %d, rr = e / %d;\n", ind, "", o->bk, o->bk);
    else sb(b, "%*sconst int rr = e %% %d, kk = e / %d;\n", ind, "", o->rows, o->rows);
}

static void ld_pre(sbuf *b, const ldop *o)
{
    if (!o->cnt) return;
    const kern *k = o->k;
    for (int e = 0; e < o->n; e++)
        if (o->fr[e])
            for (int j = 0; j < (o->lit ? 1 : o->cnt); j++) sb(b, "    %s h%s%d_%d;\n", ld_ty(&k->p.x[e]), o->tag, e, j);
    for (int j = 0; j < (o->lit ? 1 : o->cnt); j++) {
        sb(b, "    {\n");
        ld_rk(b, o, j, 8);
        /* past the edge the row is clamped (its loads stay in bounds); the loop masks it */
        sb(b, "        const int64_t %s = %s + rr < %lldll ? %s + rr : %lldll, v%d = kk;\n", o->rv, o->row0, (long long)o->rext, o->row0,
           (long long)(o->rext - 1), o->vk);
        for (int e = 0; e < o->n; e++)
            if (o->u[e] && !o->lv[e]) stmt(b, k, e, 8);
        for (int e = 0; e < o->n; e++)
            if (o->fr[e]) sb(b, "        h%s%d_%d = t%d;\n", o->tag, e, j, e);
        sb(b, "    }\n");
    }
}

static void ld_loop(sbuf *b, const ldop *o, const char *store)
{
    const kern *k = o->k;
    if (!o->cnt) {
        sb(b, "        for (int e = threadIdx.x; e < %d; e += %d) {\n", o->rows * o->bk, o->nthr);
        if (o->ord) sb(b, "            const int kk = e %% %d, rr = e / %d;\n", o->bk, o->bk);
        else sb(b, "            const int rr = e %% %d, kk = e / %d;\n", o->rows, o->rows);
        sb(b, "            const int64_t %s = %s + rr, v3 = k0 + kk;\n            float val = 0.0f;\n", o->rv, o->row0);
        sb(b, "            if (%s < %lldll && v3 < kend) {\n", o->rv, (long long)o->rext);
        emit_sub(b, k, o->root, 16);
        sb(b, "                val = t%d;\n            }\n", o->root);
        sb(b, "%s", store);
        sb(b, "        }\n");
        return;
    }
    sb(b, "        {\n            const int v%d = (int)(k0 / %d);\n", o->vh, o->bk);
    for (int e = 0; e < o->n; e++)
        if (o->it[e]) stmt(b, k, e, 12);
    for (int j = 0; j < o->cnt; j++) {
        sb(b, "        {\n");
        ld_rk(b, o, j, 12);
        sb(b, "            const int64_t %s = %s + rr, v3 = k0 + kk, v%d = kk;\n            float val = 0.0f;\n", o->rv, o->row0, o->vk);
        sb(b, "            if (%s < %lldll && v3 < kend) {\n", o->rv, (long long)o->rext);
        for (int e = 0; e < o->n; e++)
            if (o->fr[e]) sb(b, "                const %s t%d = h%s%d_%d;\n", ld_ty(&k->p.x[e]), e, o->tag, e, o->lit ? 0 : j);
        for (int e = 0; e < o->n; e++) {
            if (!o->u[e] || o->fr[e] || o->it[e] || o->sp[e] == 3) continue;
            const xn *x = &k->p.x[e];
            if (o->sp[e] == 1) {
                const xn *v = &k->p.x[k->p.x[x->a].b];
                const int w = v->lo >= INT32_MIN && v->hi <= INT32_MAX;
                sb(b, "                const int t%d = (%s)t%d < %lldu;\n", e, w ? "uint32_t" : "uint64_t", k->p.x[x->a].b,
                   (long long)k->p.x[k->p.x[x->b].b].i);
            } else if (o->sp[e] == 2) {
                const xn *l = &k->p.x[x->b];
                const int i = o->sp[l->b] == 3 ? k->p.x[k->p.x[l->b].a].a : l->b;
                sb(b, "                const float t%d = t%d ? ", e, x->a), load(b, k->p.prog, l->a, i), sb(b, " : t%d;\n", x->c);
            } else if (o->lv[e] == 2 || x->k == X_CF || x->k == X_CI || x->k == X_VAR) stmt(b, k, e, 16);
        }
        sb(b, "                val = t%d;\n            }\n", o->root);
        sb(b, "%s", store);
        sb(b, "        }\n");
    }
    sb(b, "        }\n");
}

void nwc_gemm_grid(const kern *k, const gcfg *c, unsigned grid[3], unsigned block[3])
{
    grid[0] = (unsigned)((k->gn + c->bn - 1) / c->bn), grid[1] = (unsigned)((k->gm + c->bm - 1) / c->bm), grid[2] = (unsigned)(k->gb * c->split);
    if (k->gb * c->split > 65535) grid[0] *= grid[2], grid[2] = 1;   /* (gridDim.z stops at 65535: batch x split folded into x) */
    block[0] = c->prec == GP_F32 ? (unsigned)((c->bm / c->tm) * (c->bn / c->tn)) : (unsigned)(32 * c->tm * c->tn), block[1] = block[2] = 1;
}

static void emit_cu_gemm_body(sbuf *b, const jprog *p, int ki, const gcfg *c, const char *name)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = kslots(p, k, sl);
    sb(b, "extern \"C\" __global__ void %s(", name);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n");
    const int BM = c->bm, BN = c->bn, BK = c->bk;
    {   /* split-K: blockIdx.z covers batch x split; each split a range of k in whole tiles */
        const int64_t chunk = ((k->gk + c->split - 1) / c->split + BK - 1) / BK * BK;
        const int64_t nx = (k->gn + BN - 1) / BN;
        if (k->gb * c->split > 65535) sb(b, "    const int64_t bz = blockIdx.x / %lldll, bx = blockIdx.x %% %lldll;\n", (long long)nx, (long long)nx);
        else sb(b, "    const int64_t bz = blockIdx.z, bx = blockIdx.x;\n");
        sb(b, "    const int64_t v0 = bz / %d, m0 = (int64_t)blockIdx.y * %d, n0 = bx * %d;\n", c->split, BM, BN);
        sb(b, "    const int64_t kbeg = (int64_t)(bz %% %d) * %lldll, kend = kbeg + %lldll < %lldll ? kbeg + %lldll : %lldll;\n", c->split,
           (long long)chunk, (long long)chunk, (long long)k->gk, (long long)chunk, (long long)k->gk);
    }
    const char *stor = c->split > 1 ? "            atomicAdd(&b%d[t%d], %s);\n" : "            b%d[t%d] = %s;\n";
    if (c->prec == GP_F32) {
        const int TM = c->tm, TN = c->tn, RY = BM / TM, RX = BN / TN, NT = RY * RX;
        sb(b, "    __shared__ float As[%d][%d], Bs[%d][%d];\n", BK, BM + 4, BK, BN + 4);
        sb(b, "    const int tr = threadIdx.x / %d, tc = threadIdx.x %% %d;\n", RX, RX);
        for (int i = 0; i < TM; i++)
            for (int j = 0; j < TN; j++) sb(b, "    float c%d_%d = 0.0f;\n", i, j);
        ldop la, lb;
        ld_init(&la, k, k->ga, BM, BK, c->aord, NT, 1, "v1", "m0", k->gm, "a");
        ld_init(&lb, k, k->gbx, BN, BK, c->bord, NT, 2, "v2", "n0", k->gn, "b");
        ld_pre(b, &la), ld_pre(b, &lb);
        sb(b, "    for (int64_t k0 = kbeg; k0 < kend; k0 += %d) {\n", BK);
        ld_loop(b, &la, "            As[kk][rr] = val;\n");
        ld_loop(b, &lb, "            Bs[kk][rr] = val;\n");
        ld_free(&la), ld_free(&lb);
        sb(b, "        __syncthreads();\n");
        for (int kk = 0; kk < BK; kk++) {
            sb(b, "        {\n");
            for (int i = 0; i < TM; i++) sb(b, "            const float a%d = As[%d][tr + %d];\n", i, kk, i * RY);
            for (int j = 0; j < TN; j++) sb(b, "            const float b%d = Bs[%d][tc + %d];\n", j, kk, j * RX);
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) sb(b, "            c%d_%d += a%d * b%d;\n", i, j, i, j);
            sb(b, "        }\n");
        }
        sb(b, "        __syncthreads();\n    }\n");
        for (int i = 0; i < TM; i++)
            for (int j = 0; j < TN; j++) {
                sb(b, "    {\n        const int64_t v1 = m0 + tr + %d, v2 = n0 + tc + %d;\n", i * RY, j * RX);
                sb(b, "        if (v1 < %lldll && v2 < %lldll) {\n", (long long)k->gm, (long long)k->gn);
                emit_sub(b, k, k->gout, 12);
                char v[24];
                snprintf(v, sizeof v, "c%d_%d", i, j);
                sb(b, stor, k->out, k->gout, v);
                sb(b, "        }\n    }\n");
            }
        sb(b, "}\n");
        return;
    }
    /* tensor cores: warps WY x WX (tm, tn), each a (BM / WY) x (BN / WX) tile of 16 x 8 mma tiles */
    const int WY = c->tm, WX = c->tn, NW = WY * WX, WM = BM / WY, WN = BN / WX, MT = WM / 16, NTL = WN / 8;
    const int bf = c->prec == GP_BF16, ks = bf ? 16 : 8, pad = bf ? 8 : 4;
    if (bf) sb(b, "    __shared__ uint16_t As[%d][%d], Bs[%d][%d];\n", BM, BK + pad, BN, BK + pad);
    else sb(b, "    __shared__ uint32_t As[%d][%d], Bs[%d][%d];\n", BM, BK + pad, BN, BK + pad);
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3;\n");
    sb(b, "    const int wm = (w / %d) * %d, wn = (w %% %d) * %d;\n", WX, WM, WX, WN);
    for (int i = 0; i < MT; i++)
        for (int j = 0; j < NTL; j++) sb(b, "    float d%d_%d_0 = 0.f, d%d_%d_1 = 0.f, d%d_%d_2 = 0.f, d%d_%d_3 = 0.f;\n", i, j, i, j, i, j, i, j);
    ldop la, lb;
    ld_init(&la, k, k->ga, BM, BK, c->aord, 32 * NW, 1, "v1", "m0", k->gm, "a");
    ld_init(&lb, k, k->gbx, BN, BK, c->bord, 32 * NW, 2, "v2", "n0", k->gn, "b");
    ld_pre(b, &la), ld_pre(b, &lb);
    sb(b, "    for (int64_t k0 = kbeg; k0 < kend; k0 += %d) {\n", BK);
    const char *cv = bf ? "            { uint32_t u; asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%1;\" : \"=r\"(u) : \"f\"(val)); %s[rr][kk] = (uint16_t)u; }\n"
                        : "            { uint32_t u; asm(\"cvt.rna.tf32.f32 %%0, %%1;\" : \"=r\"(u) : \"f\"(val)); %s[rr][kk] = u; }\n";
    char st[512];
    snprintf(st, sizeof st, cv, "As");
    ld_loop(b, &la, st);
    snprintf(st, sizeof st, cv, "Bs");
    ld_loop(b, &lb, st);
    ld_free(&la), ld_free(&lb);
    sb(b, "        __syncthreads();\n");
    for (int kk = 0; kk < BK; kk += ks) {
        sb(b, "        {\n");
        for (int i = 0; i < MT; i++) {
            const int r = i * 16;
            if (bf) {
                sb(b, "            const uint32_t a%d_0 = *(const uint32_t *)&As[wm + %d + g][%d + 2 * t];\n", i, r, kk);
                sb(b, "            const uint32_t a%d_1 = *(const uint32_t *)&As[wm + %d + g][%d + 2 * t];\n", i, r + 8, kk);
                sb(b, "            const uint32_t a%d_2 = *(const uint32_t *)&As[wm + %d + g][%d + 2 * t];\n", i, r, kk + 8);
                sb(b, "            const uint32_t a%d_3 = *(const uint32_t *)&As[wm + %d + g][%d + 2 * t];\n", i, r + 8, kk + 8);
            } else {
                sb(b, "            const uint32_t a%d_0 = As[wm + %d + g][%d + t], a%d_1 = As[wm + %d + g][%d + t];\n", i, r, kk, i, r + 8, kk);
                sb(b, "            const uint32_t a%d_2 = As[wm + %d + g][%d + t], a%d_3 = As[wm + %d + g][%d + t];\n", i, r, kk + 4, i, r + 8, kk + 4);
            }
        }
        for (int j = 0; j < NTL; j++) {
            const int cn = j * 8;
            if (bf) {
                sb(b, "            const uint32_t b%d_0 = *(const uint32_t *)&Bs[wn + %d + g][%d + 2 * t];\n", j, cn, kk);
                sb(b, "            const uint32_t b%d_1 = *(const uint32_t *)&Bs[wn + %d + g][%d + 2 * t];\n", j, cn, kk + 8);
            } else {
                sb(b, "            const uint32_t b%d_0 = Bs[wn + %d + g][%d + t], b%d_1 = Bs[wn + %d + g][%d + t];\n", j, cn, kk, j, cn, kk + 4);
            }
        }
        for (int i = 0; i < MT; i++)
            for (int j = 0; j < NTL; j++)
                sb(b, "            asm volatile(\"mma.sync.aligned.%s.row.col.f32.%s.%s.f32 {%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3};\"\n"
                      "                : \"+f\"(d%d_%d_0), \"+f\"(d%d_%d_1), \"+f\"(d%d_%d_2), \"+f\"(d%d_%d_3)\n"
                      "                : \"r\"(a%d_0), \"r\"(a%d_1), \"r\"(a%d_2), \"r\"(a%d_3), \"r\"(b%d_0), \"r\"(b%d_1));\n",
                   bf ? "m16n8k16" : "m16n8k8", bf ? "bf16" : "tf32", bf ? "bf16" : "tf32", i, j, i, j, i, j, i, j, i, i, i, i, j, j);
        sb(b, "        }\n");
    }
    sb(b, "        __syncthreads();\n    }\n");
    for (int i = 0; i < MT; i++)
        for (int j = 0; j < NTL; j++)
            for (int q = 0; q < 4; q++) {
                sb(b, "    {\n        const int64_t v1 = m0 + wm + %d + g + %d, v2 = n0 + wn + %d + 2 * t + %d;\n", i * 16, q >= 2 ? 8 : 0, j * 8, q & 1);
                sb(b, "        if (v1 < %lldll && v2 < %lldll) {\n", (long long)k->gm, (long long)k->gn);
                emit_sub(b, k, k->gout, 12);
                char v[24];
                snprintf(v, sizeof v, "d%d_%d_%d", i, j, q);
                sb(b, stor, k->out, k->gout, v);
                sb(b, "        }\n    }\n");
            }
    sb(b, "}\n");
    unroll_note(b);
}

char *nwc_emit_cu_gemm(const jprog *p, int ki, const gcfg *c, const char *name)
{
    sbuf b = {0};
    emit_cu_gemm_body(&b, p, ki, c, name);
    return b.s;
}

/* split-K when the output tiles alone leave the device idle: aim at 4 blocks per SM, each split at least 16 k-tiles */
static int ksplit(const kern *k, const gcfg *c, int sms)
{
    const int64_t blocks = ((k->gm + c->bm - 1) / c->bm) * ((k->gn + c->bn - 1) / c->bn) * k->gb;
    int64_t s = (4 * sms + blocks - 1) / blocks;
    const int64_t mx = k->gk / (16 * c->bk);
    if (s > mx) s = mx;
    if (s * k->gb > 65535) s = 65535 / k->gb;
    return s < 1 ? 1 : (int)s;
}
int nwc_gemm_candidates(const kern *k, gprec prec, int sms, gcfg *out, int max)
{
    int n = 0;
    if (prec == GP_F32) {
        static const int t[][5] = {{64, 64, 8, 4, 4}, {128, 64, 8, 8, 4}, {64, 128, 8, 4, 8}, {128, 128, 8, 8, 8}, {32, 64, 8, 2, 4}, {32, 32, 8, 2, 2}};
        for (size_t i = 0; i < sizeof t / sizeof *t; i++)
            for (int o = 0; o < 4 && n < max; o++)
                out[n] = (gcfg){t[i][0], t[i][1], t[i][2], t[i][3], t[i][4], o & 1, o >> 1, prec, 1}, out[n].split = ksplit(k, &out[n], sms), n++;
    } else {
        static const int t[][4] = {{64, 64, 2, 2}, {128, 64, 2, 2}, {64, 128, 2, 2}, {128, 128, 2, 4}, {32, 64, 1, 2}, {64, 32, 2, 1}};
        for (size_t i = 0; i < sizeof t / sizeof *t; i++)
            for (int o = 0; o < 4 && n < max; o++)
                out[n] = (gcfg){t[i][0], t[i][1], 32, t[i][2], t[i][3], o & 1, o >> 1, prec, 1}, out[n].split = ksplit(k, &out[n], sms), n++;
    }
    return n;
}
