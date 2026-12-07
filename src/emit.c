/* Emitters: kernels as C (a function per kernel over a slice of its outermost loops, run by the thread pool) or as CUDA C
   (a __global__ per kernel). Every expression node is one statement, placed in the innermost loop it depends on. */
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
    "F unsigned nwc_e2m1(float x) {\n"
    "    uint32_t u = nwc_bits(x), s = (u >> 28) & 8u, a = u & 0x7fffffffu;\n"
    "    if (a > 0x7f800000u) return 7u;\n"
    "    if (a > 0x40a00000u) return s | 7u;\n"
    "    if (a >= 0x3f800000u) return s | (((a + 0x1fffffu + ((a >> 22) & 1u)) >> 22) - 252u);\n"
    "    if (a <= 0x3e800000u) return s;\n"
    "    if (a < 0x3f400000u) return s | 1u;\n"
    "    return s | 2u; }\n"
    "F float nwc_e2m1_dec(unsigned n) {\n"
    "    float g = (n & 7u) == 0 ? 0.f : (n & 7u) == 1 ? .5f : (n & 7u) == 2 ? 1.f : (n & 7u) == 3 ? 1.5f : (n & 7u) == 4 ? 2.f :\n"
    "              (n & 7u) == 5 ? 3.f : (n & 7u) == 6 ? 4.f : 6.f;\n"
    "    return nwc_float(nwc_bits(g) | (n & 8u) << 28); }\n"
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

static const char *ctype(nt_dtype dt) { return dt == NT_F32 ? "float" : dt == NT_I32 ? "int32_t" : "uint8_t"; }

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
    sb(b, "%*sconst %s t%d = ", ind, "", x->ty == TY_F ? "float" : "int64_t", e);
    const xn *A = x->k == X_UN || x->k == X_BIN || x->k == X_CAST || x->k == X_QUANT ? &k->p.x[x->a] : nullptr;
    switch (x->k) {
    case X_CF: lit_f(b, x->f); break;
    case X_CI: sb(b, "%lldll", (long long)x->i); break;
    case X_VAR: sb(b, "v%d", x->a); break;
    case X_LOAD: sb(b, x->ty == TY_F ? "b%d[t%d]" : "(int64_t)b%d[t%d]", x->a, x->b); break;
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
    if (k->kind == K_MX4) u[k->aux] = 1;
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

static void emit_c_kernel(sbuf *b, const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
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
    }
    while (ind > 8) ind -= 4, sb(b, "%*s}\n", ind, "");
    sb(b, "    }\n}\n");
    lv_free(&L);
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
           "#define fabsf(x) nwc_float(nwc_bits(x) & 0x7fffffffu)\n", prelude);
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

static void emit_cu_kernel(sbuf *b, const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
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
        sb(b, "    for (int64_t p = blockIdx.x; p < %lldll; p += gridDim.x) {\n", (long long)total);
        unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
        emit_level(b, &L, 1, 8);
        acc_init(b, k, aty, 8);
        sb(b, "        for (int64_t q = threadIdx.x; q < %lldll; q += blockDim.x) {\n", (long long)prod(k->red, 0, k->nred));
        unravel_vars(b, k, k->rank, k->rank + k->nred, k->red, "q", 12);
        emit_level(b, &L, 2, 12);
        acc_add(b, k, k->root, 12);
        sb(b, "        }\n        sh[threadIdx.x] = acc;\n        __syncthreads();\n");
        sb(b, "        for (int s = 128; s > 0; s >>= 1) {\n            if ((int)threadIdx.x < s) ");
        if (k->redop == R_SUM) sb(b, "sh[threadIdx.x] += sh[threadIdx.x + s];\n");
        else sb(b, "sh[threadIdx.x] = sh[threadIdx.x + s] > sh[threadIdx.x] ? sh[threadIdx.x + s] : sh[threadIdx.x];\n");
        sb(b, "            __syncthreads();\n        }\n");
        sb(b, "        if (threadIdx.x == 0) b%d[", k->out), out_index(b, k), sb(b, "] = (%s)sh[0];\n", ctype(p->slot[k->out].dt));
        sb(b, "        __syncthreads();\n    }\n}\n");
        lv_free(&L);
        return;
    }
    sb(b, "    for (int64_t p = %s; p < %lldll; p += %s) {\n", gtid, (long long)total, gstride);
    unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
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
    }
    sb(b, "    }\n}\n");
    lv_free(&L);
}

char *nwc_emit_cu(const jprog *p)
{
    sbuf b = {0};
    sb(&b, "/* generated by nwc */\n#include <stdint.h>\n#define F __device__ static inline\n%s\n", prelude);
    for (int i = 0; i < p->nk; i++) emit_cu_kernel(&b, p, i);
    return b.s;
}

/* exported for the runtime */
int nwc_kslots(const jprog *p, const kern *k, int *s) { return kslots(p, k, s); }
