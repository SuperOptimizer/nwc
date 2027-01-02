/* Emitters: kernels as C (a function per kernel over a slice of its outermost loops, run by the thread pool) or as CUDA C
   (a __global__ per kernel). Every expression node is one statement, placed in the innermost loop it depends on. */
#include <math.h>
#include <stdarg.h>
#include <ctype.h>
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
#define UNIT_STR1(...) #__VA_ARGS__
#define UNIT_STR(...) UNIT_STR1(__VA_ARGS__)
static const char prelude[] =
    "typedef union { float f; uint32_t u; } nwc_fu;\n"
    "F uint32_t nwc_bits(float f) { nwc_fu x; x.f = f; return x.u; }\n"
    "F float nwc_float(uint32_t u) { nwc_fu x; x.u = u; return x.f; }\n"
    "F int nwc_fin(float f) { return (nwc_bits(f) & 0x7f800000u) != 0x7f800000u; }\n"
    "F int64_t nwc_fdiv(int64_t a, int64_t n) { int64_t q = a / n; return q * n > a ? q - 1 : q; }\n"
    "F int64_t nwc_fmod(int64_t a, int64_t n) { return a - nwc_fdiv(a, n) * n; }\n"
    /* x / d for x < 2^31 by d's magic m | l << 32 (jit.c klift): (mulhi(x, m) + x) >> l; and x % d */
    "F unsigned nwc_udiv(unsigned x, unsigned long long m) { return (unsigned)((((unsigned long long)x * (unsigned)m) >> 32) + x) >> (unsigned)(m >> 32); }\n"
    "F unsigned nwc_umod(unsigned x, unsigned long long m, unsigned d) { return x - nwc_udiv(x, m) * d; }\n"
    "F uint64_t nwc_hash(uint64_t seed, uint64_t i) {\n"
    "    uint64_t z = seed ^ (i + 1) * 0x9e3779b97f4a7c15ull;\n"
    "    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }\n"
    /* (float)((double)(h >> 11) * 0x1p-53). A consumer GPU does doubles at a 64th of its rate - the three operations were most of a
       random field's kernel - so there the same rounding in integers, NWC_UNIT_BODY */
    "#ifdef NWC_HW_CODEC\n#define NWC_CLZ __clz\nF float nwc_unit(uint64_t h) " UNIT_STR(NWC_UNIT_BODY) "\n"
    "#else\nF float nwc_unit(uint64_t h) { return (float)((double)(h >> 11) * 0x1p-53); }\n#endif\n"
    "F float nwc_rand(uint64_t seed, uint64_t i) { return nwc_unit(nwc_hash(seed, i)); }\n"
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
    /* (the GPU: the instruction where it has it (sm_100a on), branch free; NaN gives 6 as here) */
    "#if defined(NWC_HW_CODEC) && __CUDA_ARCH__ >= 1000\n"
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
    /* (the GPU: through f16, exact - -0 too (code 8); NWC_HW_E2M1_DEC=0: the integer form, as before) */
    "#if defined(NWC_HW_CODEC) && __CUDA_ARCH__ >= 1000 && !defined(NWC_NO_HW_E2M1_DEC)\n"
    "F float nwc_e2m1_dec(unsigned n) {\n"
    "    float r;\n"
    "    asm(\"{ .reg .b8 t; .reg .b32 f; .reg .b16 l; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 f, t; cvt.u16.u32 l, f; cvt.f32.f16 %0, l; }\" : \"=f\"(r) : \"r\"(n & 15u));\n"
    "    return r; }\n"
    "#else\n"
    "F float nwc_e2m1_dec(unsigned n) {\n"
    "    const uint32_t m = n & 7u;\n"
    "    return nwc_float((m > 1u ? (m + 252u) << 22 : m * 0x3f000000u) | (n & 8u) << 28); }\n"
    "#endif\n"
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
static const char *ctype(nt_dtype dt);
/* a store's conversion, %svalue%s with stend: a bf16 slot's nwc_stbf(value) (nearest even, mxq.inc), else a cast to the slot's type */
static const char *stcast(nt_dtype dt), *stend(nt_dtype dt);
static const char *ctype(nt_dtype dt)
{
    return dt == NT_F32 ? "float" : dt == NT_I32 ? "int32_t" : (int)dt == ST_BF16 ? "uint16_t" : "uint8_t";
}
static const char *stcast(nt_dtype dt) { return (int)dt == ST_BF16 ? "nwc_stbf(" : dt == NT_F32 ? "(float)" : dt == NT_I32 ? "(int32_t)" : "(uint8_t)"; }
static const char *stend(nt_dtype dt) { return (int)dt == ST_BF16 ? ")" : ""; }
/* ---- shapes as arguments ----
   A GPU map's sizes, strides and counts, and its expressions' constants, are printed as markers \001<type><hex>\002 that the
   build turns into kernel parameters (jit.c klift): kernels that differ only in their shapes are then one text, compiled
   once. Types: i int, l long long, u unsigned, L unsigned long long, f float (its bits), D the magic of a divisor of an
   unsigned value below 2^31 (nwc_udiv). Outside the maps (lift_on 0: the convs, GEMMs, attention and the CPU's kernels) the
   numbers are printed as before. */
static _Thread_local int lift_on;   /* (per thread, as the ring: jit.c build emits side by side) */
int nwc_emit_lift(int on)   /* lift_on set for the expressions a conv's text holds (conv_cu.c conv_lift), the old value */
{
    const int o = lift_on;
    lift_on = on;
    return o;
}
static char *ring(void)
{
    static _Thread_local char r[256][160];
    static _Thread_local unsigned n;
    return r[n++ & 255];
}
static void lit_f(sbuf *b, double v);
static const char *num(char ty, int64_t v)
{
    char *s = ring();
    if (lift_on) snprintf(s, 160, "\001%c%llx\002", ty, (unsigned long long)v);
    else
        switch (ty) {
        case 'i': snprintf(s, 160, "%lld", (long long)v); break;
        case 'u': snprintf(s, 160, "%lluu", (unsigned long long)v); break;
        case 'L': snprintf(s, 160, "%lluull", (unsigned long long)v); break;
        default: snprintf(s, 160, "%lldll", (long long)v); break;
        }
    return s;
}
/* a stochastic rounding's seed in a GPU kernel's text: salted with the step at run time (mxq.inc nwc_srs) from the step word,
   whose address is a parameter (the marker P: jit.c klift, its value the device's word at each launch, nwc_gpu_launch) */
const char *nwc_srseed(uint64_t seed)
{
    char *s = ring();
    snprintf(s, 160, "nwc_srs(%lluull, \001P0\002)", (unsigned long long)seed);
    return s;
}
/* the salted seeds of the GPU kernels in b from byte at on, each made once at its kernel's head (nwc_sk<i>): written where they
   are used, the step word was loaded and hashed again for every element (a store may alias it) */
static void srseed_hoist(sbuf *b, size_t at)
{
    static const char pre[] = "nwc_srs(";
    if (!b->s || at >= b->n || !strstr(b->s + at, pre)) return;
    char *src = strdup(b->s + at);
    b->n = at, b->s[at] = 0;
    for (char *k = src, *next; *k; k = next) {   /* (a piece: up to the next kernel's start) */
        next = strstr(k + 1, "extern \"C\" __global__");
        if (!next) next = k + strlen(k);
        const char keep = *next;
        *next = 0;
        char sd[8][170];
        int n = 0;
        char *body = strstr(k, "__global__") ? strstr(k, ") {\n") : nullptr;
        for (const char *q = body; q && (q = strstr(q, pre)); q++) {
            const char *e = strchr(q, ')');
            if (!e || e - q > 160) { n = 0; break; }
            int j = 0;
            while (j < n && (strncmp(sd[j], q, (size_t)(e + 1 - q)) || sd[j][e + 1 - q])) j++;
            if (j == n) {
                if (n == 8) { n = 0; break; }
                snprintf(sd[n++], sizeof sd[0], "%.*s", (int)(e + 1 - q), q);
            }
        }
        if (!n) sb(b, "%s", k);
        else {
            sb(b, "%.*s", (int)(body + 4 - k), k);
            for (int j = 0; j < n; j++) sb(b, "    const uint64_t nwc_sk%d = %s;\n", j, sd[j]);
            for (const char *q = body + 4; *q;) {
                const char *h = strstr(q, pre);
                if (!h) { sb(b, "%s", q); break; }
                int j = 0;
                while (strncmp(sd[j], h, strlen(sd[j]))) j++;
                sb(b, "%.*snwc_sk%d", (int)(h - q), q, j);
                q = h + strlen(sd[j]);
            }
        }
        *next = keep;
    }
    free(src);
}
static const char *numf(double v)   /* a float constant */
{
    const float f = (float)v;
    uint32_t u;
    memcpy(&u, &f, 4);
    if (lift_on) {
        char *s = ring();
        snprintf(s, 160, "\001f%x\002", u);
        return s;
    }
    sbuf t = {0};
    lit_f(&t, v);
    char *s = ring();
    snprintf(s, 160, "%s", t.s);
    free(t.s);
    return s;
}
/* x / d and x % d of an unsigned 32-bit x below 2^31 (x an expression of type unsigned) */
static int lg2(int64_t d) { int l = 0; while ((1ll << l) < d) l++; return l; }
/* (a power of two lifted as a shift or a mask: the text then says only that it is one, and a runtime shift costs what a
   constant one does, where the general fast division is three instructions; mednext's maps were 13% slower without) */
static void udiv_ok(int64_t d)   /* (the magic's range: a lifted divisor in [1, 2^31); the dividend's, below 2^31, is the caller's) */
{
    if (lift_on && (d < 1 || d >= (1ll << 31))) nwc_fail("emit: a lifted divisor %lld", (long long)d);
}
static const char *udiv(const char *x, int64_t d)
{
    udiv_ok(d);
    char *s = ring();
    if (lift_on && d > 0 && !(d & (d - 1))) snprintf(s, 160, "(%s >> \001u%x\002)", x, lg2(d));
    else if (lift_on) snprintf(s, 160, "nwc_udiv(%s, \001D%llx\002)", x, (unsigned long long)d);
    else snprintf(s, 160, "(%s / %lluu)", x, (unsigned long long)d);
    return s;
}
static const char *umod(const char *x, int64_t d)
{
    udiv_ok(d);
    char *s = ring();
    if (lift_on && d > 0 && !(d & (d - 1))) snprintf(s, 160, "(%s & \001u%llx\002)", x, (unsigned long long)(d - 1));
    else if (lift_on) snprintf(s, 160, "nwc_umod(%s, \001D%llx\002, \001u%llx\002)", x, (unsigned long long)d, (unsigned long long)d);
    else snprintf(s, 160, "(%s %% %lluu)", x, (unsigned long long)d);
    return s;
}

/* the value at index t<i> of slot s, decoded from its storage */
static void load(sbuf *b, const jprog *p, int s, int i)
{
    const jslot *q = &p->slot[s];
    switch ((int)q->dt) {
    case ST_BF16: sb(b, "nwc_ldbf(b%d, t%d)", s, i); break;
    case ST_MX8: case ST_MX4:
        sb(b, "nwc_ld%c(b%d, t%d, %s, %d)", (int)q->dt == ST_MX8 ? '8' : '4', s, i, num('l', nwc_slot_so(q)), nwc_slot_bw(q));
        break;
    default: sb(b, "b%d[t%d]", s, i);
    }
}

/* the load of slot s at t<i> as an expression's text writes it (conv_cu.c finds it there and puts a value in its place) */
int nwc_cu_load_text(char *buf, size_t n, const jprog *p, int s, int i)
{
    sbuf t = {0};
    load(&t, p, s, i);
    const int l = snprintf(buf, n, "%s", t.s);
    free(t.s);
    return l;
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

/* loads whose text is given (emit.c's channel reductions: an index affine in the position, not unravelled): node xov_n[i] is
   the text xov_t[i] (per thread) */
static _Thread_local int xov_c, xov_n[8], fast_on;   /* (fast_on: exp, the sigmoid in fast math: __expf, __fdividef) */
static _Thread_local const char *xov_t[8];
/* a float load read only by one select as its value (a piece of a concatenation along a dimension, its padding the other
   value) is loaded under the select's condition, in it, not eagerly before it: mega2's level-1 GroupNorm statistics at P1024
   read the 16 z-slabs of their input as a sum of 16 selects, each loading every slab's value for every position - 16 loads
   where one counts, 89 ms a reduction, 70x its floor (job 1311). Where a kernel has 4 such loads or more (a concatenation's
   pieces; a padded input's one load stays eager). NWC_SEL_LOAD=0: eager. */
static _Thread_local const kern *dfk;
static _Thread_local const xn *dfx;
static _Thread_local int dfn;
static _Thread_local uint8_t *dfm;
static int sel_load(const kern *k, int e)
{
    if (k != dfk || k->p.x != dfx || k->p.n != dfn) {
        dfk = k, dfx = k->p.x, dfn = k->p.n;
        free(dfm);
        dfm = calloc((size_t)dfn + 1, 1);
        const char *ev = getenv("NWC_SEL_LOAD");
        if ((k->kind != K_MAP && k->kind != K_QST) || (ev && !strcmp(ev, "0"))) return 0;
        int *ref = calloc((size_t)dfn + 1, sizeof *ref), *sref = calloc((size_t)dfn + 1, sizeof *sref);
        for (int i = 0; i < dfn; i++) {
            const xn *x = &k->p.x[i];
            switch (x->k) {
            case X_LOAD: case X_RAND: ref[x->b]++; break;
            case X_UN: case X_CAST: case X_QUANT: ref[x->a]++; break;
            case X_BIN: ref[x->a]++, ref[x->b]++; break;
            case X_SEL: ref[x->a]++, ref[x->b]++, ref[x->c]++, sref[x->b]++, sref[x->c]++; break;
            default: break;
            }
        }
        ref[k->root]++;   /* (a value named by number elsewhere - the kernel's value, its further outputs - stays a statement) */
        for (int j = 0; j < k->nxo && j < 8; j++)
            if (k->xr[j] >= 0 && k->xr[j] < dfn) ref[k->xr[j]]++;
        int nd = 0;
        for (int i = 0; i < dfn; i++) {
            const xn *x = &k->p.x[i];
            if (x->k == X_LOAD && x->ty == TY_F && ref[i] == 1 && sref[i] == 1) dfm[i] = 1, nd++;
        }
        if (nd < 4) memset(dfm, 0, (size_t)dfn);
        free(ref), free(sref);
    }
    for (int j = 0; j < xov_c; j++)
        if (xov_n[j] == e) return 0;   /* (a load given as text: emitted as such) */
    return e >= 0 && e < dfn && dfm[e];
}
static void sel_val(sbuf *b, const kern *k, int c)   /* (a select's value: its load in place where deferred) */
{
    if (k->p.x[c].k == X_LOAD && sel_load(k, c)) load(b, k->p.prog, k->p.x[c].a, k->p.x[c].b);
    else sb(b, "t%d", c);
}
static void stmt(sbuf *b, const kern *k, int e, int ind)
{
    const xn *x = &k->p.x[e];
    if (x->k == X_LOAD && sel_load(k, e)) return;   /* (in its select: below) */
    /* integers whose bounds fit 32 bits compute in 32 (the GPU's 64-bit division is a long subroutine) */
    sb(b, "%*sconst %s t%d = ", ind, "", x->ty == TY_F ? "float" : x->lo >= INT32_MIN && x->hi <= INT32_MAX ? "int" : "int64_t", e);
    const xn *A = x->k == X_UN || x->k == X_BIN || x->k == X_CAST || x->k == X_QUANT ? &k->p.x[x->a] : nullptr;
    switch (x->k) {
    case X_CF: sb(b, "%s", numf(x->f)); break;
    case X_CI: sb(b, "%s", num('l', x->i)); break;
    case X_VAR: sb(b, "v%d", x->a); break;
    case X_LOAD:
        for (int i = 0; i < xov_c; i++)
            if (xov_n[i] == e) {
                sb(b, "%s;\n", xov_t[i]);
                return;
            }
        if (x->ty == TY_F) load(b, k->p.prog, x->a, x->b);
        else sb(b, "(int64_t)b%d[t%d]", x->a, x->b);
        break;
    case X_RAND: sb(b, "nwc_rand(%s, (uint64_t)t%d)", num('L', x->i), x->b); break;
    case X_UN:
        if (x->ty == TY_I) {
            static const char *const f[] = {[U_NEG] = "-t%d", [U_ABS] = "t%1$d < 0 ? -t%1$d : t%1$d", [U_RELU] = "t%1$d > 0 ? t%1$d : 0"};
            sb(b, f[x->op], x->a);
            break;
        }
        switch ((xun)x->op) {
        case U_NEG: sb(b, "-t%d", x->a); break;
        case U_EXP: sb(b, fast_on ? "__expf(t%d)" : "expf(t%d)", x->a); break;
        case U_LOG: sb(b, "logf(t%d)", x->a); break;
        case U_SQRT: sb(b, "sqrtf(t%d)", x->a); break;
        case U_RECIP: sb(b, "1.0f / t%d", x->a); break;
        case U_RELU: sb(b, "t%d > 0.0f ? t%d : 0.0f", x->a, x->a); break;
        case U_SIGMOID: sb(b, fast_on ? "__fdividef(1.0f, 1.0f + __expf(-t%d))" : "1.0f / (1.0f + expf(-t%d))", x->a); break;
        case U_TANH: sb(b, "tanhf(t%d)", x->a); break;
        case U_ABS: sb(b, "fabsf(t%d)", x->a); break;
        case U_SIN: sb(b, "sinf(t%d)", x->a); break;
        case U_COS: sb(b, "cosf(t%d)", x->a); break;
        case U_FLOOR: sb(b, "floorf(t%d)", x->a); break;
        case U_ERF: sb(b, "erff(t%d)", x->a); break;
        }
        break;
    case X_BIN: {
        const int a = x->a, c = x->b;
        const xn *C = &k->p.x[c];
        /* a lifted divisor: the fast division where the dividend is a 31-bit unsigned value */
        const int fdv = lift_on && A->ty == TY_I && C->k == X_CI && C->i >= 1 && C->i < (1ll << 31) && A->lo >= 0 && A->hi < (1ll << 31);
        char ta[24];
        snprintf(ta, sizeof ta, "(unsigned)t%d", a);
        if (fdv && (x->op == B_DIV || x->op == B_MOD)) {
            sb(b, "(int64_t)%s", x->op == B_DIV ? udiv(ta, C->i) : umod(ta, C->i));
            break;
        }
        if ((x->op == B_DIV || x->op == B_MOD) && A->ty == TY_I && C->k == X_CI) {
            /* (a divisor the fast path does not take, a negative dividend's floor division: a literal, so the compiler
               divides by a constant, not the subroutine a variable takes; mednext's depthwise maps were 4 times slower) */
            const long long dv = (long long)C->i;
            /* (in the type the variable had: a 32-bit dividend's division stays 32-bit, as before) */
            const int w32 = A->lo >= INT32_MIN && A->hi <= INT32_MAX && C->lo >= INT32_MIN && C->hi <= INT32_MAX;
            char lit[32];
            snprintf(lit, sizeof lit, w32 ? "%lld" : "%lldll", dv);
            if (x->op == B_DIV) sb(b, A->lo >= 0 ? "t%d / %s" : "nwc_fdiv(t%d, %s)", a, lit);
            else sb(b, A->lo >= 0 ? "t%d %% %s" : "nwc_fmod(t%d, %s)", a, lit);
            break;
        }
        /* (an integer whose bounds pass 32 bits from operands whose bounds do not: widened before the operation, or C computes it
           in 32 bits and it wraps; a flat index into 2^31 or more elements is such a sum) */
        const int wide = x->ty == TY_I && !(x->lo >= INT32_MIN && x->hi <= INT32_MAX);
        const char *w = wide ? "(int64_t)" : "";
        switch ((xbin)x->op) {
        case B_ADD: sb(b, "%st%d + t%d", w, a, c); break;
        case B_SUB: sb(b, "%st%d - t%d", w, a, c); break;
        case B_MUL: sb(b, "%st%d * t%d", w, a, c); break;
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
    case X_SEL: sb(b, "t%d ? ", x->a), sel_val(b, k, x->b), sb(b, " : "), sel_val(b, k, x->c); break;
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
    if (k->kind == K_QST)
        for (int j = 0; j < k->nxo; j++) mark(L, k->xi[j]);
    if (k->kind == K_SCATTER) mark(L, k->aux);
}
static void lv_place(lv *L)
{
    for (int e = 0; e < L->k->p.n; e++)
        if (L->lvl[e] == -2) level(L, e);
}
static void lv_free(lv *L) { free(L->lvl), free(L->varlvl); }

static int cmp_int_ks(const void *a, const void *b) { return (*(const int *)a > *(const int *)b) - (*(const int *)a < *(const int *)b); }
/* the slots a kernel reads or writes, ascending */
static int kslots(const jprog *p, const kern *k, int *s)
{
    if (k->hm > 1) {   /* (fused: every member's buffers, its own first; emit_cu_kernel's parameters) */
        const int n = k->hm * k->hsl[-1];
        memcpy(s, k->hsl, sizeof *s * (size_t)n);
        return n;
    }
    /* (the kernel's own slots gathered, sorted and made unique: not a mark per slot of the program - with ~4600 kernels
       and the planner asking again for each of its mixes, that scan was 57 % of a dry winding train's first step) */
    int m = 0, cap = 8 + k->nxo + k->p.n, sm[256], *t = cap <= 256 ? sm : malloc(sizeof *t * (size_t)cap);
    t[m++] = k->out;
    for (int j = 0; j < k->nxo; j++) t[m++] = k->xo[j];
    if (k->kind == K_MX4 || (k->kind == K_CONV && k->aux >= 0)) t[m++] = k->aux;
    if (k->kind == K_CONV && k->q2) t[m++] = k->q2 - 1;
    if (k->part) t[m++] = k->part - 1;
    for (int e = 0; e < k->p.n; e++)
        if (k->p.x[e].k == X_LOAD) t[m++] = k->p.x[e].a;
    if (m > 48) qsort(t, (size_t)m, sizeof *t, cmp_int_ks);
    else
        for (int i = 1; i < m; i++)   /* (insertion: a kernel's few dozen) */
            for (int j = i; j > 0 && t[j - 1] > t[j]; j--) { const int x = t[j]; t[j] = t[j - 1], t[j - 1] = x; }
    int n = 0;
    for (int i = 0; i < m; i++)
        if (!i || t[i] != t[i - 1]) {
            if (n == NWC_KSLOTS) nwc_fail("a kernel (kind %d, %d expressions, %d extra outputs) touches over %d buffers", k->kind, k->p.n, k->nxo, NWC_KSLOTS);
            s[n++] = t[i];
        }
    if (t != sm) free(t);
    (void)p;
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
        if (k->shape[d] > 1) {
            const int64_t st = prod(k->shape, d + 1, k->rank);
            if (st == 1) sb(b, "%s(int64_t)v%d", any++ ? " + " : "", d);   /* (the last axis longer than 1: which one is the shape's structure) */
            else sb(b, "%s(int64_t)v%d * %s", any++ ? " + " : "", d, num('l', st));
        }
    if (!any) sb(b, "0");
}
/* ... at flat, the domain's row-major index of total elements: when the domain is the output's shape, flat itself (with
   lifted strides the sum of products is 64-bit multiplies the compiler cannot fold, 10% of a streaming map) */
static void out_index_flat(sbuf *b, const kern *k, const char *flat, int64_t total)
{
    if (lift_on && total == prod(k->shape, 0, k->rank)) sb(b, "(int64_t)%s", flat);
    else out_index(b, k);
}

static void unravel32(sbuf *b, int v0, int v1, const int64_t *ext, const char *flat, int ind);
static void unravel_vars(sbuf *b, const kern *k, int v0, int v1, const int64_t *ext, const char *flat, int ind)
{
    if (lift_on && prod(ext, 0, v1 - v0) < (1ll << 31)) {   /* (a flat index below 2^31: the fast divisions, the variables 64-bit) */
        sbuf t = {0};
        unravel32(&t, v0, v1, ext, flat, ind);
        if (t.s) {   /* (const int v -> const int64_t v: as wide as before) */
            const char *q = t.s, *h;
            while ((h = strstr(q, "const int v"))) sb(b, "%.*sconst int64_t v", (int)(h - q), q), q = h + 11;
            sb(b, "%s", q);
            free(t.s);
        }
        return;
    }
    int64_t s = 1;
    for (int d = v1 - 1; d >= v0; d--) {
        const int64_t e = ext[d - v0];
        if (e > 1) sb(b, "%*sconst int64_t v%d = (%s / %lldll) %% %lldll;\n", ind, "", d, flat, (long long)s, (long long)e);
        s *= e;
    }
    (void)k;
}

/* the same in 32 bits, the flat index below 2^31 (no 64-bit division by a constant: a long sequence on the GPU) */
static void unravel32(sbuf *b, int v0, int v1, const int64_t *ext, const char *flat, int ind)
{
    int64_t s = 1, n = prod(ext, 0, v1 - v0);
    if (n >= (1ll << 31)) nwc_fail("emit: a 32-bit index of %lld elements", (long long)n);   /* (the casts to unsigned below) */
    char x[64];
    snprintf(x, sizeof x, "(unsigned)%s", flat);
    for (int d = v1 - 1; d >= v0; d--) {
        const int64_t e = ext[d - v0];
        if (e <= 1) continue;
        if (s == 1 && e == n) sb(b, "%*sconst int v%d = %s;\n", ind, "", d, flat);
        else if (s == 1) sb(b, "%*sconst int v%d = (int)%s;\n", ind, "", d, umod(x, e));
        else if (s * e == n) sb(b, "%*sconst int v%d = (int)%s;\n", ind, "", d, udiv(x, s));
        else sb(b, "%*sconst int v%d = (int)%s;\n", ind, "", d, umod(udiv(x, s), e));
        s *= e;
    }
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
static int qst_wide(const kern *k);
static int qst_small(const kern *k);
static int qst_v32(const kern *k, int *lds);
static int qst_pt(const kern *k);
static int qst_all(const kern *k);
static int qst_reg(const kern *k);
static void mark_reach(const kern *k, int e, char *u);
static int chop_uses(const kern *k, int e, int d);
int64_t nwc_qst_tiles(const kern *k)   /* (blocks of 256 threads) */
{
    if (qst_small(k) || qst_v32(k, nullptr)) return (prod(k->shape, 0, k->rank) + 255) / 256;
    if (qst_reg(k)) return ((prod(k->shape, 0, k->rank - 1) + 31) / 32 * k->shape[k->rank - 1] + 7) / 8;   /* (8 warps a block of threads) */
    if (qst_all(k)) return (prod(k->shape, 0, k->rank) / k->shape[k->rank - 1] + 31) / 32;
    const int64_t nb = k->shape[k->rank - 1], G = qst_wide(k), T = 32 * qst_pt(k);
    return (prod(k->shape, 0, k->rank) / nb + T - 1) / T * (G ? (nb + G - 1) / G : nb);
}
static int big_load(const kern *k, int e, int64_t *best, int depth);
/* the elements read by the loads under e whose index moves by more than one element along the block's channel (a row-major
   source: a channel a plane apart), each load counted as often as the expression reads it - a fused 2x trilinear upsample of a
   coarse [C][D][H][W] source reads it 8 times a value */
static int64_t xstride_reads(const kern *k, int e, int *bud, int depth)
{
    if (e < 0 || depth > 64 || --*bud < 0) return 0;
    const xn *x = &k->p.x[e];
    int64_t s = 0;
    if (x->k == X_LOAD && k->p.prog) {
        int64_t v[2 * NT_MAXDIM + 4] = {0};
        const int64_t i0 = nwc_ieval(&k->p, x->b, v);
        v[k->rank] = 1;
        const int64_t d = nwc_ieval(&k->p, x->b, v) - i0;
        if (d != 0 && d != 1) s += k->p.prog->slot[x->a].numel;
    }
    const int ch[3] = {x->k == X_UN || x->k == X_CAST || x->k == X_QUANT || x->k == X_BIN || x->k == X_SEL ? x->a : -1,
                       x->k == X_BIN || x->k == X_SEL ? x->b : -1, x->k == X_SEL ? x->c : -1};
    for (int i = 0; i < 3; i++) s += xstride_reads(k, ch[i], bud, depth + 1);
    return s;
}
/* NWC_QST_XOST=1: a writer's other outputs (find_qabs: xo, at xi) stored a channel a plane apart count with xstride_reads in
   qst_cl's choice: lanes along the channels store 32 sectors for one value each. mega2 a4's store-mx4 q0e8cfd1e1c57cedb
   (channels-last mx4 in, a row-major f32 copy out) 62 ms at x10.3 its floor. Job 1386 (vast, own SASS): mega2 a4 step
   695.4 -> 630.4 ms (-9.3%), kernels 3368 -> 2926 ms; q3 1680.3 both. NWC_QST_XOST=0: not counted */
static int64_t xstride_xo(const kern *k)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_QST_XOST") && !strcmp(getenv("NWC_QST_XOST"), "0"));
    int64_t s = 0;
    if (!on || !k->p.prog) return 0;
    for (int j = 0; j < k->nxo; j++) {
        int64_t v[2 * NT_MAXDIM + 4] = {0};
        const int64_t i0 = nwc_ieval(&k->p, k->xi[j], v);
        v[k->rank] = 1;
        const int64_t d = nwc_ieval(&k->p, k->xi[j], v) - i0;
        if (d != 0 && d != 1) s += k->p.prog->slot[k->xo[j]].numel;
    }
    return s;
}
/* a stored format's writer whose largest operand is contiguous along the block's channels (channels-last), 256 a multiple of
   its channels: a thread one channel throughout (its tile read along the channels), what depends on the channel alone (a
   norm's scale, shift, mean; the activation's constants) computed once, out of the loop over the tiles */
/* (...and not when operands read a channel a plane apart move half as many elements or more, counting each read (xstride_reads):
   lanes along the channels then read 32 lines for one value each. mega2's level-0 concat writer with its inline upsample
   (NWC_UP_MAT=0) of a row-major f32 level-1 output: x30 its floor. NWC_QST_CL=1: channels-last on the largest operand alone) */
static int qst_cl(const kern *k)
{
    const char *e = getenv("NWC_QST_CL");
    if ((e && !strcmp(e, "0")) || 256 % k->red[0]) return 0;
    int64_t best = 0;
    const int l = big_load(k, k->root, &best, 0);
    if (l < 0) return 0;
    int64_t v[2 * NT_MAXDIM + 4] = {0};
    const int ix = k->p.x[l].b;
    const int64_t i0 = nwc_ieval(&k->p, ix, v);
    v[k->rank] = 1;
    if (nwc_ieval(&k->p, ix, v) - i0 != 1) return 0;
    if (e && !strcmp(e, "1")) return 1;
    int bud = 4096;
    return xstride_reads(k, k->root, &bud, 0) * 2 + xstride_xo(k) * 2 < best;
}
/* the GPU writer's other form (not qst_cl): a thread one position of the tile throughout, what depends on the position alone
   (the unravelled index, each operand's offset) once, the channels in a loop: it was all evaluated for every value (winding's
   decoder writers 5x their floor, instruction bound). NWC_QST_POS=0: not */
static int qst_pf(const kern *k)
{
    const char *e = getenv("NWC_QST_POS");
    return !(e && !strcmp(e, "0")) && k->red[0] <= 32;
}
/* the GPU writer's thread-a-position form (qst_pf) over PT sub-tiles of 32 positions between its barriers, not one: their
   loads in flight together (a tile's values, a barrier, its codes, a barrier: mega2's level-0 inline-upsample concat writer
   waited out a load round trip a 32-position tile). NWC_QST_PT=n, default 1: job 928 (RTX PRO 6000, P512) level 0's writer
   36.6 -> 28.6 ms at 2 and 4, level 1's 7.3 -> 21.5 / 15.8 (8: 41.9 / 15.2); not with channel sums or a value's index (nst, nxo) */
static int qst_pt(const kern *k)
{
    static int pt = -1;
    if (pt < 0) pt = getenv("NWC_QST_PT") ? atoi(getenv("NWC_QST_PT")) : 1, pt = pt < 1 ? 1 : pt > 8 ? 8 : pt;
    if (pt == 1 || k->kind != K_QST || k->nst || k->nxo || qst_small(k) || qst_v32(k, nullptr) || qst_wide(k) || qst_cl(k) || !qst_pf(k)) return 1;
    return pt;
}
/* the writer of a row-major source without the tile's shared memory: a warp 32 positions of one block, a thread one position, its
   channels in registers - their loads all in flight, no barrier, the codes stored in words of 16 bytes. The ink net's training step
   at 512^3, RTX 5080 Laptop: its bf16 writers 39.3 -> 35.9 ms of 350, none slower; Studio's e4m3 writers 7 % less where a block reads
   one tensor, but a concat's 1.5 to 2.5 times slower (32 channels' code for each piece: 3.9 -> 6.7 ms), so not there.
   NWC_QST_REG=0: the tile through shared memory, 1: a concat's e4m3 writers too */
static int qst_reg(const kern *k)
{
    const char *e = getenv("NWC_QST_REG");
    if ((e && !atoi(e)) || k->kind != K_QST || !k->p.prog || k->p.prog->backend != BK_GPU || k->nst || k->nxo || k->rank < 2) return 0;
    const int dt = (int)k->p.prog->slot[k->out].dt, bw = (int)k->red[0];
    if (!(dt == ST_MX8 && bw == 32) && !(dt == ST_BF16 && (bw == 8 || bw == 16 || bw == 32))) return 0;
    if (qst_small(k) || qst_v32(k, nullptr) || qst_wide(k) || qst_all(k) || qst_cl(k) || !qst_pf(k)) return 0;
    if (e || dt == ST_BF16) return 1;
    int one = 1;   /* (no select on the channel: a concat's) */
    char *u = calloc((size_t)k->p.n + 1, 1);
    mark_reach(k, k->root, u);
    for (int i = 0; i < k->p.n && one; i++) one = !u[i] || k->p.x[i].k != X_SEL || (!chop_uses(k, k->p.x[i].a, k->rank) && !chop_uses(k, k->p.x[i].a, k->rank - 1));
    free(u);
    return one;
}
/* a bf16 writer of narrow channel blocks (a channels-last tensor padded to 4: 4 channels a block): a tile G blocks of its 32
   positions (G * bw = 32 channels) instead of one, so that a position's run of 64 bytes is stored by 8 neighbouring threads
   - one block a tile left half the threads idle and stored 8 bytes a position, 136 apart. A warp a block: its position's
   terms once, then its channels, each select's arms as branches. winding's 65-channel concat writers 22.2 -> 8.7 ms
   (floor 3.5). G (0: not). NWC_QST_WIDE=0: not */
static int qst_cl(const kern *k);
static int qst_pf(const kern *k);
static void emit_sub(sbuf *b, const kern *k, int root, int ind);
static _Thread_local const int *sub_lvl;
static _Thread_local int sub_cut = -1;
static _Thread_local int sub_extra = -1, sub_min = 2;   /* (a second root emitted with it; sub_lvl's nodes below level sub_min skipped) */   /* (>= 0: that node's value there already, its subexpression not emitted; emit_sub) */   /* (set: the nodes of a level below 2 are there already, not emitted again; emit_sub) */
/* an MX writer of 4- or 8-channel blocks (a 1-channel input padded to 4: a stem's): a thread a block, its values in registers,
   one 4- or 8-byte store of its codes - the tile of 32 positions left 7 of 8 warps idle and synchronised twice a tile: mega's
   ink input writer at x6.0 its floor (0.85 ms). NWC_QST_SMALL=0: not */
/* (...and mx4 of 4-channel blocks, two bytes of codes a block: mega2 P1024's input writers ([69][1024][1024], 1 channel padded
   to 4) took the tile of 32 positions, a warp's 8 threads a position. NWC_QST_SMALL4=0: not) */
static int qst_small4(void)
{
    const char *e = getenv("NWC_QST_SMALL4");
    return !(e && !atoi(e));
}
static int qst_small(const kern *k)
{
    const char *e = getenv("NWC_QST_SMALL");   /* (read each time: mx_test qst_absorb turns it off) */
    if ((e && !atoi(e)) || k->kind != K_QST || !k->p.prog || k->p.prog->backend != BK_GPU || k->nst || k->nxo) return 0;
    const int dt = (int)k->p.prog->slot[k->out].dt;
    return (dt == ST_MX8 && (k->red[0] == 4 || k->red[0] == 8)) || (dt == ST_MX4 && (k->red[0] == 8 || (k->red[0] == 4 && qst_small4())));
}
/* an e4m3 writer of 32-channel blocks whose operands of the tensor's size are all channels-last e4m3 or bf16 slots read at the
   block's own 32 channels (a norm's apply of stored conv outputs, a gradient's expression of stored ones): a thread a block, each
   such operand two (four) uint4 and a scale byte, its 32 values decoded from registers, the block's codes two uint4 - the tile
   of 32 positions read a byte (two) and a scale byte a value through shared memory, 2.1-2.6x its floor on mega ft's writers.
   The same values. lds (WV32 at most): those loads' nodes. NWC_QST_V32=0: not */
enum { WV32 = 4 };
/* NWC_QST_V32F4=1: qst_v32 for mx4 too - an mx4 writer, and mx4 operands (one uint4 and a scale byte a block). mega2 a4's
   store-mx4 writers of stored mx4 conv outputs (q710f78bcbf7ac9d7: a tile of 32 positions through shared memory, a nibble a
   load, two barriers a tile) ran at 4-6x their floor. Job 1398 (vast, own SASS): mega2 a4 step 736.0 -> 719.4 ms (-2.3%),
   kernels 2577 -> 2490 ms; q3 1681.5 -> 1679.6. NWC_QST_V32F4=0: the tile form */
static int qst_v32f4(void)
{
    const char *e = getenv("NWC_QST_V32F4");   /* (read each time, as NWC_QST_V32) */
    return !(e && !atoi(e));
}
/* whether node tgt is read by e at the variables v: a select's condition evaluated, its other arm not entered (bud: a budget
   of nodes visited, below 0 when spent) */
static _Thread_local int v32_dead[WV32];   /* (of qst_v32's last loads: not read at some point, a concat's arm) */
int nwc_v32cat_n, nwc_v32gather_n;   /* (and those of a select chain's arms read as one: NWC_QST_V32_GATHER) */   /* (v32 writers emitted with such a load: mx_test qst_cat) */
static int v32_live(const kern *k, int e, int tgt, int64_t *v, int *bud)
{
    if (e < 0 || --*bud < 0) return 0;
    if (e == tgt) return 1;
    const xn *x = &k->p.x[e];
    switch (x->k) {
    case X_LOAD: case X_RAND: return v32_live(k, x->b, tgt, v, bud);
    case X_UN: case X_CAST: case X_QUANT: return v32_live(k, x->a, tgt, v, bud);
    case X_BIN: return v32_live(k, x->a, tgt, v, bud) || v32_live(k, x->b, tgt, v, bud);
    case X_SEL:
        if (v32_live(k, x->a, tgt, v, bud)) return 1;
        return v32_live(k, nwc_ieval(&k->p, x->a, v) ? x->b : x->c, tgt, v, bud);
    default: return 0;
    }
}
static void mark_reach(const kern *k, int e, char *u);
static int chop_uses(const kern *k, int e, int d);
/* NWC_QST_V32_GATHER (default on): more than WV32 block loads that are a select chain's arms - each block reads one of them
   at most (a slab concat: mega2 P1024's [32][512^3] writer of 16 z slabs, qfd9f5ea, x28 its floor in the tile form) - as
   one: the live arm's vector, its slot and index chosen by the selects' conditions (uniform over the block: they do not
   read the channel), the first's block clamped when none is. v32_gn: the group's loads (lds), 0 when none */
enum { WG32 = 32 };
static _Thread_local int v32_gn, v32_gl[WG32];
/* ---- the v32 writer's per-channel operands, read once a thread (NWC_QST_V32_HOIST=0: in each channel's code, as before) ----
   An f32 load whose index reads only the block and the channel (a GroupNorm's per-channel or per-group statistics, a
   bias): the 32 channels' values in float4 registers, each loaded before the first channel reading it, where at every block
   the offsets from channel 0's index are the same, channel 0's index is a multiple of 4, and every float4 is in the slot.
   (The decision is this shape's: a text built from it encodes it, so a kernel sharing the text decided the same.) */
static int v32_ix_ok(const xpool *p, int e, int depth)   /* (an index nwc_ieval evaluates: constants, variables, integer ops) */
{
    if (e < 0 || depth > 64) return 0;
    const xn *x = &p->x[e];
    switch (x->k) {
    case X_CI: case X_VAR: return 1;
    case X_SEL: return v32_ix_ok(p, x->a, depth + 1) && v32_ix_ok(p, x->b, depth + 1) && v32_ix_ok(p, x->c, depth + 1);
    case X_BIN:
        switch (x->op) {
        case B_ADD: case B_SUB: case B_MUL: case B_DIV: case B_MOD: case B_MAX: case B_MIN: case B_LT: case B_EQ: case B_AND:
            return v32_ix_ok(p, x->a, depth + 1) && v32_ix_ok(p, x->b, depth + 1);
        default: return 0;
        }
    default: return 0;
    }
}
static int64_t v32_ieval_t(const xpool *p, int e, const int64_t *v)   /* (nwc_ieval with C's division: the two agree or no hoist) */
{
    const xn *x = &p->x[e];
    switch (x->k) {
    case X_CI: return x->i;
    case X_VAR: return v[x->a];
    case X_SEL: return v32_ieval_t(p, x->a, v) ? v32_ieval_t(p, x->b, v) : v32_ieval_t(p, x->c, v);
    case X_BIN: {
        const int64_t a = v32_ieval_t(p, x->a, v), b = v32_ieval_t(p, x->b, v);
        switch (x->op) {
        case B_ADD: return a + b;
        case B_SUB: return a - b;
        case B_MUL: return a * b;
        case B_DIV: return b ? a / b : 0;
        case B_MOD: return b ? a % b : 0;
        case B_MAX: return a > b ? a : b;
        case B_MIN: return a < b ? a : b;
        case B_LT: return a < b;
        case B_EQ: return a == b;
        case B_AND: return a && b;
        default: return 0;
        }
    }
    default: return 0;
    }
}
static int v32_path_ch(const kern *k, const char *rch, int tgt, int *sel, int *arm, int *n, int chonly);
enum { VH = 24 };
typedef struct {
    int n, e[VH], off[VH][32], nv[VH];   /* the loads, each channel's offset from channel 0's index, float4s */
} v32hoist;
int nwc_v32hoist_n;   /* (writers with per-channel operands read once a thread: mx_test, mega2_test) */
static void v32_hoist_find(const jprog *p, const kern *k, const int *skip, int nskip, v32hoist *h)
{
    h->n = 0;
    const char *ev = getenv("NWC_QST_V32_HOIST");
    if (ev && !strcmp(ev, "0")) return;
    const int r = k->rank;
    const int64_t nb = k->shape[r - 1];
    if (r < 1 || nb > 4096) return;
    char *rch = calloc((size_t)k->p.n + 1, 1);
    mark_reach(k, k->root, rch);
    for (int e = 0; e < k->p.n && h->n < VH; e++) {
        const xn *x = &k->p.x[e];
        if (!rch[e] || x->k != X_LOAD || p->slot[x->a].dt != NT_F32) continue;
        int sk = 0;
        for (int i = 0; i < nskip; i++) sk |= skip[i] == e;
        if (sk || !v32_ix_ok(&k->p, x->b, 0)) continue;
        int ok = 1;
        for (int d = 0; d < r - 1 && ok; d++) ok = !chop_uses(k, x->b, d);
        /* (a load under a select's arm - a concat's - is read only where the arm is taken: its offsets matter there alone; its
           index elsewhere, clamped, need only be inside the slot) */
        int sel = -1, arm = 0, ns = 0;
        if (!(ok && v32_path_ch(k, rch, e, &sel, &arm, &ns, 1) && ns == 1)) sel = -1;
        const int64_t ne = p->slot[x->a].numel;
        int off[32], has[32] = {0}, mo = 0;
        for (int64_t bk = 0; bk < nb && ok; bk++) {
            int64_t v[2 * NT_MAXDIM + 4] = {0}, b0 = 0;
            v[r - 1] = bk;
            for (int c = 0; c < 32 && ok; c++) {
                v[r] = c;
                const int64_t a = nwc_ieval(&k->p, x->b, v);
                ok = a == v32_ieval_t(&k->p, x->b, v) && a >= 0 && a < ne;
                if (!c) b0 = a, ok = ok && !(b0 & 3);
                int live = 1;
                if (sel >= 0) {
                    const int64_t cv = nwc_ieval(&k->p, k->p.x[sel].a, v);
                    ok = ok && cv == v32_ieval_t(&k->p, k->p.x[sel].a, v);
                    live = !cv == !arm;
                }
                const int64_t o = a - b0;
                if (!live) continue;
                if (!has[c]) ok = ok && o >= 0 && o < 32, off[c] = (int)o, has[c] = 1, mo = (int)o > mo ? (int)o : mo;
                else ok = ok && o == off[c];
            }
        }
        for (int c = 0; c < 32; c++)
            if (!has[c]) off[c] = 0;   /* (never read: any register) */
        for (int64_t bk = 0; bk < nb && ok; bk++) {   /* (every block's float4s inside the slot, the arm taken or not) */
            int64_t v[2 * NT_MAXDIM + 4] = {0};
            v[r - 1] = bk;
            ok = nwc_ieval(&k->p, x->b, v) + (mo | 3) < ne;
        }
        if (!ok) continue;
        int dup = 0;   /* (the same slot and index text: one) */
        for (int j = 0; j < h->n && !dup; j++) dup = k->p.x[h->e[j]].a == x->a && k->p.x[h->e[j]].b == x->b;
        if (dup) continue;
        h->e[h->n] = e, h->nv[h->n] = mo / 4 + 1;
        memcpy(h->off[h->n], off, sizeof off);
        h->n++;
    }
    free(rch);
}

/* (the nodes reached from e, not through node skip) */
static void v32_reach_skip(const kern *k, int e, int skip, char *u)
{
    if (e < 0 || e == skip || u[e]) return;
    u[e] = 1;
    const xn *x = &k->p.x[e];
    switch (x->k) {
    case X_LOAD: case X_RAND: v32_reach_skip(k, x->b, skip, u); break;
    case X_UN: case X_CAST: case X_QUANT: v32_reach_skip(k, x->a, skip, u); break;
    case X_BIN: v32_reach_skip(k, x->a, skip, u), v32_reach_skip(k, x->b, skip, u); break;
    case X_SEL: v32_reach_skip(k, x->a, skip, u), v32_reach_skip(k, x->b, skip, u), v32_reach_skip(k, x->c, skip, u); break;
    default: break;
    }
}
/* a select every path from the root to load tgt goes through, by one arm (not its condition): sel and arm (1 the true arm, 0
   the false), n 1 - the load is read only where that select takes that arm. 0 when there is none (rch: what the root reaches) */
static int v32_path_ch(const kern *k, const char *rch, int tgt, int *sel, int *arm, int *n, int chonly);
static int v32_path(const kern *k, const char *rch, int tgt, int *sel, int *arm, int *n) { return v32_path_ch(k, rch, tgt, sel, arm, n, 0); }
/* (chonly: a select whose condition reads the block and the channel alone, nwc_ieval's) */
static int v32_path_ch(const kern *k, const char *rch, int tgt, int *sel, int *arm, int *n, int chonly)
{
    *n = 0;
    char *u = calloc((size_t)k->p.n + 1, 1);
    int found = 0;
    for (int s = 0; s < k->p.n && !found; s++) {
        const xn *x = &k->p.x[s];
        if (!rch[s] || x->k != X_SEL) continue;
        if (chonly) {
            int cok = v32_ix_ok(&k->p, x->a, 0);
            for (int d = 0; d < k->rank - 1 && cok; d++) cok = !chop_uses(k, x->a, d);
            if (!cok) continue;
        }
        int in[3];
        for (int a = 0; a < 3; a++) {
            memset(u, 0, (size_t)k->p.n + 1);
            v32_reach_skip(k, a == 0 ? x->a : a == 1 ? x->b : x->c, -1, u);
            in[a] = u[tgt];
        }
        if (in[0] || in[1] == in[2]) continue;
        memset(u, 0, (size_t)k->p.n + 1);
        v32_reach_skip(k, k->root, s, u);
        if (u[tgt]) continue;
        sel[0] = s, arm[0] = in[1], *n = 1, found = 1;
    }
    free(u);
    if (!found && !chonly && getenv("NWC_QST_V32_WHY")) fprintf(stderr, "v32_path: node %d under no select's arm alone\n", tgt);
    return found;
}
static int qst_v32(const kern *k, int *lds)
{
    const char *ev = getenv("NWC_QST_V32");   /* (read each time: mx_test qst_v32 turns it off) */
    const int off = ev && !atoi(ev), f4 = qst_v32f4();
    const jprog *p = k->p.prog;
    if (off || k->kind != K_QST || !p || p->backend != BK_GPU || k->nst || k->nxo ||
        ((int)p->slot[k->out].dt != ST_MX8 && !(f4 && (int)p->slot[k->out].dt == ST_MX4)) || k->red[0] != 32 ||
        k->rank < 1 || k->rank > NT_MAXDIM) {
        if (getenv("NWC_QST_V32_WHY") && k->kind == K_QST && p)
            fprintf(stderr, "qst_v32 s%d: nst %d nxo %d out dt %d red %lld rank %d\n", k->out, k->nst, k->nxo, (int)p->slot[k->out].dt, (long long)k->red[0], k->rank);
        return 0;
    }
    const int r = k->rank;
    const int64_t total = prod(k->shape, 0, r);
    int nl = 0, dummy[WV32];
    if (!lds) lds = dummy;
    /* (the loads the root reaches: a slab's concat leaves the other arms' loads in the kernel's nodes, not read - mega2 P1024's
       level-0 GN/SiLU backward writers had 15 such and went to the tile form for "more than 4"; NWC_QST_V32_REACH=0: every
       load counted) */
    int cl[WG32], cd[WG32];
    char *rch = calloc((size_t)k->p.n + 1, 1);
    const char *re = getenv("NWC_QST_V32_REACH");
    if (re && !strcmp(re, "0")) memset(rch, 1, (size_t)k->p.n);
    else mark_reach(k, k->root, rch);
    for (int e = 0; e < k->p.n; e++) {
        const xn *l = &k->p.x[e];
        if (l->k != X_LOAD || !rch[e]) continue;
        const jslot *q = &p->slot[l->a];
        const int dt = (int)q->dt;
        const int64_t sz = q->numel;
        if (!q->cl || (dt != ST_MX8 && dt != ST_BF16 && !(f4 && dt == ST_MX4)) || ((dt == ST_MX8 || dt == ST_MX4) && nwc_slot_bw(q) != 32)) {
            if (sz >= total * 4) {   /* (a big operand read otherwise: not this writer's) */
                if (getenv("NWC_QST_V32_WHY")) fprintf(stderr, "qst_v32 s%d: load s%d dt %d cl %lld numel %lld\n", k->out, l->a, dt, (long long)q->cl, (long long)sz);
                goto no;
            }
            continue;
        }
        /* (at the block's own channels: index c + a 32-aligned base, at a few points of the position - where the load is
           read there: a concat's arm under a select on the block (v32_live) is skipped where it is not, the same for the
           block's 32 channels; NWC_QST_V32_CAT=0: not) */
        const char *ce = getenv("NWC_QST_V32_CAT");
        const int cat = !(ce && !strcmp(ce, "0"));
        int dead = 0;
        for (int t = 0; t < 3; t++) {
            int64_t v[2 * NT_MAXDIM + 4] = {0};
            for (int d = 0; d < r; d++) v[d] = t == 0 ? 0 : t == 1 ? (k->shape[d] > 1) : k->shape[d] - 1;
            uint32_t lc = 0xffffffffu;   /* (the channels it is read on) */
            if (cat) {
                int nl1 = 0;
                for (int c = 0; c < 32; c++) {
                    int bud = 4096;
                    v[r] = c;
                    const int on = v32_live(k, k->root, e, v, &bud);
                    if (!on) lc &= ~(1u << c);
                    nl1 += on;
                    if (bud < 0) nl1 = -64;
                }
                v[r] = 0;
                /* (some of them alone: the tensor's last block, 48 channels padded to 64 - whole blocks in the buffer, so the others
                   are read and not used) */
                if (nl1 < 0 || (nl1 && nl1 != 32 && (q->cl % 32 || !(lc & 1)))) {
                    if (getenv("NWC_QST_V32_WHY")) fprintf(stderr, "qst_v32 s%d: load s%d read on some of the block's channels (point %d)\n", k->out, l->a, t);
                    goto no;
                }
                if (!nl1) {
                    dead = 1;
                    continue;
                }
            }
            const int64_t i0 = nwc_ieval(&k->p, l->b, v);
            int bad = i0 % 32 != 0;
            for (int c = 1; c < 32 && !bad; c++) {
                v[r] = c;
                bad = (lc >> c & 1) && nwc_ieval(&k->p, l->b, v) != i0 + c;
            }
            if (bad) {
                if (getenv("NWC_QST_V32_WHY")) fprintf(stderr, "qst_v32 s%d: load s%d not at the block's channels (point %d)\n", k->out, l->a, t);
                goto no;
            }
        }
        if (nl == WG32) {
            if (getenv("NWC_QST_V32_WHY")) fprintf(stderr, "qst_v32 s%d: more than %d block loads\n", k->out, WG32);
            goto no;
        }
        cd[nl] = dead;
        cl[nl++] = e;
    }
    v32_gn = 0;
    int gok = 0;
    if (nl >= 2) {   /* (NWC_QST_V32_GATHER: one select chain's arms, of one format, read as one; 4 at most read as they are else) */
        const char *ge = getenv("NWC_QST_V32_GATHER");
        int ok = !(ge && !strcmp(ge, "0")) && !(nl <= WV32 && ge && !strcmp(ge, "big"));
        static _Thread_local int ps[WG32][64], pa[WG32][64], pn[WG32];
        for (int j = 0; j < nl && ok; j++) {
            ok = v32_path(k, rch, cl[j], ps[j], pa[j], &pn[j]) && p->slot[k->p.x[cl[j]].a].dt == p->slot[k->p.x[cl[0]].a].dt &&
                 ((int)p->slot[k->p.x[cl[j]].a].dt == ST_MX4 || (int)p->slot[k->p.x[cl[j]].a].dt == ST_MX8);
            if (!ok && getenv("NWC_QST_V32_WHY")) fprintf(stderr, "qst_v32 s%d: load %d not a select's arm, or another format\n", k->out, j);
        }
        /* (one live at a time: the conditions read one position variable - a slab concat's z - each of its values tried) */
        int dv = -1, mx = 0;
        for (int j = 0; j < nl && ok; j++)
            for (int i = 0; i < pn[j] && ok; i++)
                for (int d = 0; d < r && ok; d++)
                    if (chop_uses(k, k->p.x[ps[j][i]].a, d)) ok = dv < 0 || dv == d, dv = d;
        ok = ok && dv >= 0 && k->shape[dv] <= 65536;
        for (int64_t z = 0; ok && z < k->shape[dv]; z++) {   /* (at the block's first and last channel alike: a condition on the channel
                                                              uniform over the block, as a concat of channel blocks') */
            int64_t v[2 * NT_MAXDIM + 4] = {0};
            v[dv] = z;
            int nlv = 0;
            for (int j = 0; j < nl && ok; j++) {
                int lv[2] = {1, 1};
                for (int c = 0; c < 2; c++) {
                    v[r] = c ? 31 : 0;
                    for (int i = 0; i < pn[j] && lv[c]; i++) lv[c] = !nwc_ieval(&k->p, k->p.x[ps[j][i]].a, v) == !pa[j][i];
                }
                v[r] = 0;
                ok = lv[0] == lv[1];
                nlv += lv[0];
            }
            mx = nlv > mx ? nlv : mx;
            ok = ok && nlv <= 1;
        }
        if (getenv("NWC_QST_V32_WHY")) fprintf(stderr, "qst_v32 s%d: %d loads, conditions on variable %d, at most %d live\n", k->out, nl, dv, mx);
        if (!ok && nl > WV32) {
            if (getenv("NWC_QST_V32_WHY")) fprintf(stderr, "qst_v32 s%d: more than %d block loads, not one select chain's arms\n", k->out, WV32);
            goto no;
        }
        gok = ok;
    }
    if (gok) {
        v32_gn = nl;
        for (int j = 0; j < nl; j++) v32_gl[j] = cl[j];
        nl = 1;   /* (one vector: the group's) */
        cd[0] = 1;
    }
    free(rch);
    for (int j = 0; j < nl; j++) v32_dead[j] = cd[j], lds[j] = cl[j];
    if (!nl && getenv("NWC_QST_V32_WHY")) fprintf(stderr, "qst_v32 s%d: no block load\n", k->out);
    return nl;
no:
    free(rch);
    return 0;
}
/* a bf16 writer of 8- or 16-channel blocks, all the tensor's channels (at most 128) one tile: 32 positions x every block, a warp's
   lanes the positions, the warps the channels in turn (a block's own channel c each), the position's index terms again a block;
   then 16-byte stores of the tile's contiguous run (positions x channels). The one-block tile of 32 positions (qst_pf) stored 2 bytes
   a thread, half its threads idle: n2i's 72-channel concat writer with its inline upsample at x2.1 its floor, now x1.4 (41.0 -> 28.0 ms,
   RTX 5060 Ti, job 1148). NWC_QST_ALL=0: not */
static int qst_all(const kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_QST_ALL") && !atoi(getenv("NWC_QST_ALL"));
    if (off || k->kind != K_QST || !k->p.prog || k->p.prog->backend != BK_GPU || (int)k->p.prog->slot[k->out].dt != ST_BF16 || k->nst || k->nxo ||
        k->red[0] % 8 || k->red[0] > 32 || qst_cl(k) || !qst_pf(k))
        return 0;
    const int64_t nb = k->shape[k->rank - 1];
    return nb * k->red[0] <= 128 ? (int)nb : 0;   /* (n2i's 144-channel writer, 16-channel blocks: 7.1 -> 11.3 ms, job 1148) */
}
static int qst_wide(const kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_QST_WIDE") && !atoi(getenv("NWC_QST_WIDE"));
    if (off || k->kind != K_QST || !k->p.prog || k->p.prog->backend != BK_GPU || (int)k->p.prog->slot[k->out].dt != ST_BF16 || k->nst || k->nxo ||
        k->red[0] > 4 || 32 % k->red[0] || qst_cl(k) || !qst_pf(k))   /* (a warp a block: 16-channel blocks, two a tile, left six
                                                                              warps idle - papyrus' writer 9.8 -> 18.7 ms) */
        return 0;
    const int64_t nb = k->shape[k->rank - 1];
    const int G = 32 / (int)k->red[0];
    return nb > 1 ? (int)(nb < G ? nb : G) : 0;
}
static void qst_xo(sbuf *b, const jprog *p, const kern *k, int ind)   /* (lower.c find_qabs: the map it computes, at its own index) */
{
    for (int j = 0; j < k->nxo; j++)
        sb(b, "%*sb%d[t%d] = %st%d%s;\n", ind, "", k->xo[j], k->xi[j], stcast(p->slot[k->xo[j]].dt), k->xr[j], stend(p->slot[k->xo[j]].dt));
}
/* ---- the writer's channel loop, a copy a run of blocks (NWC_QST_RUNS=0: one loop, its selects branched, as before) ----
   A select whose condition is the block's alone - a concat's piece, where the pieces are whole blocks: the same at each of the
   block's channels, tried at every one - is decided once, outside the loop. Inside it the piece's loads are then straight code,
   issued together for the thread's channels; a branch a channel made each channel wait for its own.
   kr[g]: k with those selects replaced by the arm the blocks below to[g] (from to[g - 1]) take; the caller frees kr[g].p.x.
   0: no such select, or more than QST_RUNS runs */
static int only_vars(const xpool *p, int e, int v0, int v1)   /* (of an index v32_ix_ok took) */
{
    const xn *x = &p->x[e];
    if (x->k == X_VAR) return x->a == v0 || x->a == v1;
    if (x->k == X_BIN) return only_vars(p, x->a, v0, v1) && only_vars(p, x->b, v0, v1);
    if (x->k == X_SEL) return only_vars(p, x->a, v0, v1) && only_vars(p, x->b, v0, v1) && only_vars(p, x->c, v0, v1);
    return 1;
}
static int has_load(const kern *k, int e)
{
    char *u = calloc((size_t)k->p.n + 1, 1);
    mark_reach(k, e, u);
    int l = 0;
    for (int i = 0; i < k->p.n && !l; i++) l = u[i] && k->p.x[i].k == X_LOAD;
    free(u);
    return l;
}
enum { QST_RUNS = 4 };
static int qst_runs(const kern *k, int r, int64_t nb, int bw, kern *kr, int64_t *to)
{
    const char *ev = getenv("NWC_QST_RUNS");
    if ((ev && !atoi(ev)) || r < 1 || nb < 2 || nb > 256 || k->shape[r - 1] != nb) return 0;
    const int n = k->p.n;
    int sel[16], ns = 0;
    char *u = calloc((size_t)n + 1, 1), pat[256][16];
    mark_reach(k, k->root, u);
    for (int e = 0; e < n && ns < 16; e++) {
        const xn *x = &k->p.x[e];
        if (!u[e] || x->k != X_SEL || !v32_ix_ok(&k->p, x->a, 0) || !only_vars(&k->p, x->a, r - 1, r) || !(has_load(k, x->b) || has_load(k, x->c))) continue;
        int same = 1;
        int64_t v[2 * NT_MAXDIM + 4] = {0};
        for (int64_t q = 0; q < nb && same; q++)
            for (int c = 0; c < bw && same; c++) {
                v[r - 1] = q, v[r] = c;
                const char t = v32_ieval_t(&k->p, x->a, v) != 0;
                if (!c) pat[q][ns] = t;
                same = t == pat[q][ns];
            }
        if (same) sel[ns++] = e;
    }
    free(u);
    int nr = 0;
    for (int64_t q = 0; q < nb && ns; q++) {
        if (q && !memcmp(pat[q], pat[q - 1], (size_t)ns)) {
            to[nr - 1] = q + 1;
            continue;
        }
        if (nr == QST_RUNS) {
            for (int g = 0; g < nr; g++) free(kr[g].p.x);
            return 0;
        }
        kr[nr] = *k;
        xn *x = kr[nr].p.x = malloc(sizeof(xn) * (size_t)n);
        memcpy(x, k->p.x, sizeof(xn) * (size_t)n);
        int *at = malloc(sizeof(int) * (size_t)n);   /* (the node in a node's place: a select's arm, itself resolved, for its ids are lower) */
        for (int e = 0, i = 0; e < n; e++) {
            xn *y = &x[e];
            switch (y->k) {
            case X_LOAD: case X_RAND: y->b = at[y->b]; break;
            case X_UN: case X_CAST: case X_QUANT: y->a = at[y->a]; break;
            case X_BIN: y->a = at[y->a], y->b = at[y->b]; break;
            case X_SEL: y->a = at[y->a], y->b = at[y->b], y->c = at[y->c]; break;
            default: break;
            }
            at[e] = i < ns && sel[i] == e ? pat[q][i++] ? y->b : y->c : e;
        }
        kr[nr].root = at[k->root];
        free(at);
        to[nr++] = q + 1;
    }
    return nr;
}
static void emit_qst(sbuf *b, const jprog *p, int ki, int cu)
{
    const kern *k = &p->k[ki];
    const jslot *q = &p->slot[k->out];
    int sl[256];
    const int ns = kslots(p, k, sl), r = k->rank, bw = (int)k->red[0], o = k->out, dt = (int)q->dt;
    const int64_t total = prod(k->shape, 0, r), nb = k->shape[r - 1], C = k->dc[2], S = k->dc[3], np = total / nb, so = nwc_slot_so(q);
    const unsigned long long seed = (unsigned long long)k->dc[1];
    if (cu) {
        /* (the wide writer: 4 blocks an SM asked, 64 registers - at 78, 3 blocks, its loads too few in flight: winding's 65-channel
           writers 7.8 -> 6.6 ms; 6 and 8 blocks slower. NWC_QST_MINB=n: n, 0 none) */
        static int mb = -1;
        if (mb < 0) mb = getenv("NWC_QST_MINB") ? atoi(getenv("NWC_QST_MINB")) : 4;
        if (mb > 0 && qst_wide(k)) sb(b, "extern \"C\" __global__ void __launch_bounds__(256, %d) k%d(", mb, ki);
        else sb(b, "extern \"C\" __global__ void __launch_bounds__(256) k%d(", ki);
        for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
        sb(b, ") {\n");
    } else {
        sb(b, "static void k%d(void *const *B, int64_t lo, int64_t hi) {\n", ki);
        for (int i = 0; i < ns; i++) sb(b, "    %s *const b%d = (%s *)B[%d];\n", ctype(p->slot[sl[i]].dt), sl[i], ctype(p->slot[sl[i]].dt), sl[i]);
    }
    lv L;
    lv_init(&L, k);
    const int sm = cu && qst_small(k), cl = cu && !sm && qst_cl(k), pf = cu && !sm && !cl && qst_pf(k);
    for (int d = 0; d < r; d++) L.varlvl[d] = cl ? 2 : 1;
    L.varlvl[r] = cl ? 1 : cu && !pf && !sm ? 1 : 2;
    lv_place(&L);
    emit_level(b, &L, 0, 4);
    int vl[WV32];
    const int nv = cu && !sm ? qst_v32(k, vl) : 0;
    if (nv) {   /* (qst_v32: a thread a block, its operands' vectors in registers) */
        sb(b, "    for (int64_t tb = blockIdx.x; tb < %s; tb += gridDim.x) {\n", num('l', nwc_qst_tiles(k)));
        sb(b, "        const int64_t p = tb * 256 + threadIdx.x;\n        if (p < %s) {\n", num('l', total));
        unravel_vars(b, k, 0, r, k->shape, "p", 12);
        char (*tok)[160] = malloc(sizeof *tok * WG32), rep[WV32][32][96];
        int tri[WG32], ntok = 0;
        for (int j = 0; j < nv; j++)
            if (v32_dead[j]) {
                nwc_v32cat_n++;
                break;
            }
        if (v32_gn) {   /* (NWC_QST_V32_GATHER: the live arm's slot and index; the first's block, clamped, when none is) */
            const int g4 = (int)p->slot[k->p.x[v32_gl[0]].a].dt == ST_MX4;
            for (int m = 0; m < v32_gn; m++) {
                const xn *l = &k->p.x[v32_gl[m]];
                sb(b, "            int64_t i%d;\n            {\n                const int64_t v%d = 0;\n", m, r);
                char *t = nwc_cu_sub(k, l->b, 16);
                sb(b, "%s                i%d = t%d;\n            }\n", t, m, l->b);
                free(t);
                int ps[64], pa[64], pn = 0;
                char *rch = calloc((size_t)k->p.n + 1, 1);
                mark_reach(k, k->root, rch);
                v32_path(k, rch, v32_gl[m], ps, pa, &pn);
                free(rch);
                sb(b, "            int g%d = 1;\n", m);
                for (int i = 0; i < pn; i++) {
                    const int c = k->p.x[ps[i]].a;
                    sb(b, "            {\n                const int64_t v%d = 0;\n", r);
                    t = nwc_cu_sub(k, c, 16);
                    sb(b, "%s                g%d = g%d && %s(t%d);\n            }\n", t, m, m, pa[i] ? "" : "!", c);
                    free(t);
                }
                nwc_cu_load_text(tok[m], sizeof tok[m], p, l->a, l->b);
                tri[m] = 0;
            }
            const jslot *q0 = &p->slot[k->p.x[v32_gl[0]].a];
            sb(b, "            i0 = i0 & ~31ll;\n            i0 = i0 < 0 ? 0 : i0 > %s ? %s : i0;\n", num('l', q0->numel - 32), num('l', q0->numel - 32));
            sb(b, "            const uint8_t *gq = b%d + i0%s, *gs = b%d + %s + i0 / 32;\n", k->p.x[v32_gl[0]].a, g4 ? " / 2" : "", k->p.x[v32_gl[0]].a,
               num('l', nwc_slot_so(q0)));
            for (int m = 0; m < v32_gn; m++) {
                const int a = k->p.x[v32_gl[m]].a;
                sb(b, "            if (g%d) gq = b%d + i%d%s, gs = b%d + %s + i%d / 32;\n", m, a, m, g4 ? " / 2" : "", a, num('l', nwc_slot_so(&p->slot[a])), m);
            }
            if (g4) {
                sb(b, "            const uint4 qa0 = __ldg((const uint4 *)gq);\n            const float qs0 = nwc_mx_scale(*gs);\n");
                for (int c = 0; c < 32; c++) snprintf(rep[0][c], sizeof rep[0][c], "(nwc_e2m1_dec(qa0.%c >> %d & 15u) * qs0)", "xyzw"[c / 8], 4 * (c % 8));
            } else {
                sb(b, "            const uint4 qa0 = __ldg((const uint4 *)gq), qb0 = __ldg((const uint4 *)gq + 1);\n            const float qs0 = nwc_mx_scale(*gs);\n");
                for (int c = 0; c < 32; c++) snprintf(rep[0][c], sizeof rep[0][c], "(nwc_dec_e4m3(q%c0.%c >> %d & 255u) * qs0)", c < 16 ? 'a' : 'b', "xyzw"[c % 16 / 4], 8 * (c % 4));
            }
            ntok = v32_gn;
            nwc_v32gather_n++;
        }
        for (int j = 0; j < nv && !v32_gn; j++) {
            tri[ntok++] = j;
            const xn *l = &k->p.x[vl[j]];
            const jslot *qj = &p->slot[l->a];
            sb(b, "            int64_t i%d;\n            {\n                const int64_t v%d = 0;\n", j, r);
            char *t = nwc_cu_sub(k, l->b, 16);
            sb(b, "%s                i%d = t%d;\n            }\n", t, j, l->b);
            free(t);
            /* (a concat's arm where it is not read: its index anywhere in the slot or past it - its block's start, clamped) */
            if (v32_dead[j]) sb(b, "            i%d = i%d & ~31ll;\n            i%d = i%d < 0 ? 0 : i%d > %s ? %s : i%d;\n", j, j, j, j, j, num('l', qj->numel - 32), num('l', qj->numel - 32), j);
            nwc_cu_load_text(tok[j], sizeof tok[j], p, l->a, l->b);
            if ((int)qj->dt == ST_MX4) {
                sb(b, "            const uint4 qa%d = __ldg((const uint4 *)(b%d + i%d / 2));\n", j, l->a, j);
                sb(b, "            const float qs%d = nwc_mx_scale(b%d[%s + i%d / 32]);\n", j, l->a, num('l', nwc_slot_so(qj)), j);
                for (int c = 0; c < 32; c++)
                    snprintf(rep[j][c], sizeof rep[j][c], "(nwc_e2m1_dec(qa%d.%c >> %d & 15u) * qs%d)", j, "xyzw"[c / 8], 4 * (c % 8), j);
            } else if ((int)qj->dt == ST_MX8) {
                sb(b, "            const uint4 qa%d = __ldg((const uint4 *)(b%d + i%d)), qb%d = __ldg((const uint4 *)(b%d + i%d + 16));\n", j, l->a, j, j, l->a, j);
                sb(b, "            const float qs%d = nwc_mx_scale(b%d[%s + i%d / 32]);\n", j, l->a, num('l', nwc_slot_so(qj)), j);
                for (int c = 0; c < 32; c++)
                    snprintf(rep[j][c], sizeof rep[j][c], "(nwc_dec_e4m3(q%c%d.%c >> %d & 255u) * qs%d)", c < 16 ? 'a' : 'b', j, "xyzw"[c % 16 / 4], 8 * (c % 4), j);
            } else {
                for (int u = 0; u < 4; u++) sb(b, "            const uint4 q%d_%d = __ldg((const uint4 *)(b%d + i%d) + %d);\n", j, u, l->a, j, u);
                for (int c = 0; c < 32; c++)
                    snprintf(rep[j][c], sizeof rep[j][c], "__uint_as_float(q%d_%d.%c %s)", j, c / 8, "xyzw"[c % 8 / 2], c % 2 ? "& 0xffff0000u" : "<< 16");
            }
        }
        static _Thread_local v32hoist H;
        {
            int skip[WG32 + WV32], nsk = 0;
            for (int j = 0; j < v32_gn; j++) skip[nsk++] = v32_gl[j];
            for (int j = 0; j < nv && !v32_gn; j++) skip[nsk++] = vl[j];
            v32_hoist_find(p, k, skip, nsk, &H);
        }
        char (*htok)[160] = malloc(sizeof *htok * VH);
        unsigned hl[VH] = {0};   /* (the float4s loaded so far, by bit) */
        for (int j = 0; j < H.n; j++) {
            const xn *l = &k->p.x[H.e[j]];
            sb(b, "            int64_t h%d;\n            {\n                const int64_t v%d = 0;\n", j, r);
            char *t = nwc_cu_sub(k, l->b, 16);
            sb(b, "%s                h%d = t%d;\n            }\n", t, j, l->b);
            free(t);
            nwc_cu_load_text(htok[j], sizeof htok[j], p, l->a, l->b);
        }
        if (H.n) nwc_v32hoist_n++;
        sb(b, "            float w[32];\n");
        for (int c = 0; c < 32; c++) {
            for (int j = 0; j < H.n; j++) {
                const int u = H.off[j][c] / 4;
                if (!(hl[j] >> u & 1)) {
                    hl[j] |= 1u << u;
                    sb(b, "            const float4 hv%d_%d = __ldg((const float4 *)(b%d + h%d) + %d);\n", j, u, k->p.x[H.e[j]].a, j, u);
                }
            }
            sb(b, "            {\n                const int64_t v%d = %d;\n", r, c);
            char *t = nwc_cu_sub(k, k->root, 16);
            for (const char *q = t; *q;) {
                int hit = 0;
                for (int j = 0; j < ntok && !hit; j++)
                    if (!strncmp(q, tok[j], strlen(tok[j]))) sb(b, "%s", rep[tri[j]][c]), q += strlen(tok[j]), hit = 1;
                for (int j = 0; j < H.n && !hit; j++)
                    if (!strncmp(q, htok[j], strlen(htok[j])) && !isalnum((unsigned char)q[strlen(htok[j])]))
                        sb(b, "hv%d_%d.%c", j, H.off[j][c] / 4, "xyzw"[H.off[j][c] % 4]), q += strlen(htok[j]), hit = 1;
                if (!hit) sb(b, "%c", *q++);
            }
            free(t);
            sb(b, "                w[%d] = t%d;\n            }\n", c, k->root);
        }
        free(tok), free(htok);
        sb(b, "            uint32_t am = 0;\n            #pragma unroll\n            for (int c = 0; c < 32; c++) {\n                w[c] = nwc_mx_ftz(w[c]);\n"
              "                am = (nwc_bits(w[c]) & 0x7fffffffu) > am ? nwc_bits(w[c]) & 0x7fffffffu : am;\n            }\n");
        const int o4 = dt == ST_MX4;
        sb(b, "            const int qe = nwc_mx_e(am, %d);\n            const float m = nwc_float((uint32_t)(127 - qe) << 23);\n", o4);
        sb(b, "            b%d[%s + p] = (uint8_t)(qe + 127);\n", o, num('l', so));
        if (seed) sb(b, "            const int64_t pos = (int64_t)%s, blk = (int64_t)%s;\n            const uint64_t qi = (uint64_t)(((int64_t)%s * %s + blk * 32) * %s + (int64_t)%s);\n",
                     udiv("(unsigned)p", nb), umod("(unsigned)p", nb), udiv("(unsigned)pos", S), num('l', C), num('l', S), umod("(unsigned)pos", S));
        if (o4) {   /* (mx4: 8 codes a word, the lower nibble first, one uint4 a block) */
            sb(b, "            uint32_t cw[4];\n            #pragma unroll\n            for (int c = 0; c < 4; c++) {\n");
            sb(b, "                uint32_t u = 0;\n                #pragma unroll\n                for (int i = 0; i < 8; i++) {\n");
            if (seed) sb(b, "                    const float g0 = nwc_q_e2m1(w[8 * c + i] * m, nwc_sr_uc(%s, qi, 8 * c + i, %s), 1);\n", nwc_srseed(seed), num('L', S));
            else if (!nwc_q4_requant()) sb(b, "                    const float g0 = w[8 * c + i] * m;\n");   /* (only encoded: enc(q(y)) = enc(y)) */
            else sb(b, "                    const float g0 = nwc_q_e2m1(w[8 * c + i] * m, 0.0f, 0);\n");
            sb(b, "                    u |= (uint32_t)nwc_e2m1(g0) << (4 * i);\n                }\n                cw[c] = u;\n            }\n");
            sb(b, "            *(uint4 *)(b%d + p * 16) = make_uint4(cw[0], cw[1], cw[2], cw[3]);\n        }\n    }\n}\n", o);
            lv_free(&L);
            return;
        }
        sb(b, "            uint32_t cw[8];\n            #pragma unroll\n            for (int c = 0; c < 8; c++) {\n");
        sb(b, "                uint32_t u = 0;\n                #pragma unroll\n                for (int i = 0; i < 4; i++) {\n");
        if (seed) sb(b, "                    const float g0 = nwc_q_e4m3(w[4 * c + i] * m, nwc_sr_uc(%s, qi, 4 * c + i, %s), 1);\n", nwc_srseed(seed), num('L', S));
        else if (!nwc_q8_requant) sb(b, "                    const float g0 = w[4 * c + i] * m;\n");
        else sb(b, "                    const float g0 = nwc_q_e4m3(w[4 * c + i] * m, 0.0f, 0);\n");
        sb(b, "                    u |= (uint32_t)nwc_enc_e4m3(g0) << (8 * i);\n                }\n                cw[c] = u;\n            }\n");
        sb(b, "            *(uint4 *)(b%d + p * 32) = make_uint4(cw[0], cw[1], cw[2], cw[3]);\n", o);
        sb(b, "            *(uint4 *)(b%d + p * 32 + 16) = make_uint4(cw[4], cw[5], cw[6], cw[7]);\n", o);
        sb(b, "        }\n    }\n}\n");
        lv_free(&L);
        return;
    }
    if (sm) {   /* (qst_small: a thread a block) */
        const int f4 = dt == ST_MX4;
        sb(b, "    for (int64_t tb = blockIdx.x; tb < %s; tb += gridDim.x) {\n", num('l', nwc_qst_tiles(k)));
        sb(b, "        const int64_t p = tb * 256 + threadIdx.x;\n        if (p < %s) {\n", num('l', total));
        unravel_vars(b, k, 0, r, k->shape, "p", 12);
        emit_level(b, &L, 1, 12);
        sb(b, "            float w[%d];\n            #pragma unroll\n            for (int c = 0; c < %d; c++) {\n                const int64_t v%d = c;\n", bw, bw, r);
        emit_level(b, &L, 2, 16);
        sb(b, "                w[c] = t%d;\n            }\n            uint32_t am = 0;\n", k->root);
        sb(b, "            #pragma unroll\n            for (int c = 0; c < %d; c++) {\n                w[c] = nwc_mx_ftz(w[c]);\n"
              "                am = (nwc_bits(w[c]) & 0x7fffffffu) > am ? nwc_bits(w[c]) & 0x7fffffffu : am;\n            }\n", bw);
        sb(b, "            const int qe = nwc_mx_e(am, %d);\n            const float m = nwc_float((uint32_t)(127 - qe) << 23);\n", f4);
        sb(b, "            b%d[%s + p] = (uint8_t)(qe + 127);\n", o, num('l', so));
        if (seed) sb(b, "            const int64_t pos = (int64_t)%s, blk = (int64_t)%s;\n            const uint64_t qi = (uint64_t)(((int64_t)%s * %s + blk * %d) * %s + (int64_t)%s);\n",
                     udiv("(unsigned)p", nb), umod("(unsigned)p", nb), udiv("(unsigned)pos", S), num('l', C), bw, num('l', S), umod("(unsigned)pos", S));
        const int nw = f4 ? (bw + 7) / 8 : bw / 4, ni = f4 && bw == 4 ? 2 : 4;   /* (32-bit words of codes; bytes in one) */
        sb(b, "            uint32_t cw[%d];\n            #pragma unroll\n            for (int c = 0; c < %d; c++) {\n", nw, nw);
        sb(b, "                uint32_t u = 0;\n                #pragma unroll\n                for (int i = 0; i < %d; i++) {\n", ni);
        for (int h = 0; h < (f4 ? 2 : 1); h++) {
            const char *wi = f4 ? (h ? "w[8 * c + 2 * i + 1]" : "w[8 * c + 2 * i]") : "w[4 * c + i]";
            const char *ix = f4 ? (h ? "(8 * c + 2 * i + 1)" : "(8 * c + 2 * i)") : "(4 * c + i)";
            if (seed) sb(b, "                    const float g%d = nwc_q_%s(%s * m, nwc_sr_uc(%s, qi, %s, %s), 1);\n", h, f4 ? "e2m1" : "e4m3", wi,
                         nwc_srseed(seed), ix, num('L', S));
            else if (f4 ? !nwc_q4_requant() : !nwc_q8_requant) sb(b, "                    const float g%d = %s * m;\n", h, wi);
            else sb(b, "                    const float g%d = nwc_q_%s(%s * m, 0.0f, 0);\n", h, f4 ? "e2m1" : "e4m3", wi);
        }
        if (f4) sb(b, "                    u |= (uint32_t)(nwc_e2m1(g0) | nwc_e2m1(g1) << 4) << (8 * i);\n");
        else sb(b, "                    u |= (uint32_t)nwc_enc_e4m3(g0) << (8 * i);\n");
        sb(b, "                }\n                cw[c] = u;\n            }\n");
        /* (the codes: bw bytes (e4m3) or bw / 2 (e2m1) at block p) */
        if (ni == 2) sb(b, "            *(uint16_t *)(b%d + p * 2) = (uint16_t)cw[0];\n", o);
        else if (nw == 1) sb(b, "            *(uint32_t *)(b%d + p * 4) = cw[0];\n", o);
        else sb(b, "            *(uint2 *)(b%d + p * 8) = make_uint2(cw[0], cw[1]);\n", o);
        sb(b, "        }\n    }\n}\n");
        lv_free(&L);
        return;
    }
    if (!cu) {   /* a block a thread: its values, then the codec */
        sb(b, "    for (int64_t p = lo; p < hi; p++) {\n");
        unravel_vars(b, k, 0, r, k->shape, "p", 8);
        emit_level(b, &L, 1, 8);
        sb(b, "        float qv[32];\n        for (int64_t v%d = 0; v%d < %d; v%d++) {\n", r, r, bw, r);
        emit_level(b, &L, 2, 12);
        sb(b, "            qv[v%d] = t%d;\n", r, k->root);
        qst_xo(b, p, k, 12);
        sb(b, "        }\n");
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
    if (qst_reg(k)) {
        const int64_t nt = (np + 31) / 32 * nb;
        sb(b, "    for (int64_t tb = blockIdx.x; tb < %s; tb += gridDim.x) {\n", num('l', nwc_qst_tiles(k)));
        sb(b, "        const int64_t wt = tb * 8 + (threadIdx.x >> 5), blk = (int64_t)%s, pos = (int64_t)%s * 32 + (threadIdx.x & 31);\n",
           umod("(unsigned)wt", nb), udiv("(unsigned)wt", nb));
        sb(b, "        if (wt < %s && pos < %s) {\n            const int64_t p = pos * %s + blk;\n", num('l', nt), num('l', np), num('l', nb));
        unravel_vars(b, k, 0, r, k->shape, "p", 12);
        emit_level(b, &L, 1, 12);
        sb(b, "            float w[%d];\n", bw);
        int64_t to[QST_RUNS];
        kern kr[QST_RUNS];
        const int nr = qst_runs(k, r, nb, bw, kr, to);
        for (int g = 0; g < (nr ? nr : 1); g++) {
            const kern *const kg = nr ? &kr[g] : k;
            if (nr > 1) sb(b, g == nr - 1 ? "            else {\n" : "            %sif (blk < %s) {\n", g ? "else " : "", num('l', to[g]));
            /* (what depends on the block and the channel alone - a norm's gain and bias - in float4s, as qst_v32) */
            static _Thread_local v32hoist H;
            v32_hoist_find(p, kg, nullptr, 0, &H);
            char (*htok)[160] = malloc(sizeof *htok * VH);
            unsigned hl[VH] = {0};
            for (int j = 0; j < H.n; j++) {
                const xn *l = &kg->p.x[H.e[j]];
                sb(b, "            int64_t h%d;\n            {\n                const int64_t v%d = 0;\n", j, r);
                char *t = nwc_cu_sub(kg, l->b, 16);
                sb(b, "%s                h%d = t%d;\n            }\n", t, j, l->b);
                free(t);
                nwc_cu_load_text(htok[j], sizeof htok[j], p, l->a, l->b);
            }
            for (int c = 0; c < bw; c++) {
                for (int j = 0; j < H.n; j++) {
                    const int u = H.off[j][c] / 4;
                    if (!(hl[j] >> u & 1)) {
                        hl[j] |= 1u << u;
                        sb(b, "            const float4 hv%d_%d = __ldg((const float4 *)(b%d + h%d) + %d);\n", j, u, kg->p.x[H.e[j]].a, j, u);
                    }
                }
                sbuf s = {0};
                sub_lvl = L.lvl;
                emit_sub(&s, kg, kg->root, 16);
                sub_lvl = nullptr;
                sb(b, "            {\n                const int64_t v%d = %d;\n", r, c);
                for (const char *q = s.s ? s.s : ""; *q;) {
                    int hit = 0;
                    for (int j = 0; j < H.n && !hit; j++)
                        if (!strncmp(q, htok[j], strlen(htok[j])) && !isalnum((unsigned char)q[strlen(htok[j])]))
                            sb(b, "hv%d_%d.%c", j, H.off[j][c] / 4, "xyzw"[H.off[j][c] % 4]), q += strlen(htok[j]), hit = 1;
                    if (!hit) sb(b, "%c", *q++);
                }
                free(s.s);
                sb(b, "                w[%d] = t%d;\n            }\n", c, kg->root);
            }
            free(htok);
            if (nr > 1) sb(b, "            }\n");
            if (nr) free(kr[g].p.x);
        }
        if (dt == ST_BF16) {
            for (int c = 0; c < bw; c += 8) {
                sb(b, "            *(uint4 *)&b%d[p * %d + %d] = make_uint4(", o, bw, c);
                for (int i = 0; i < 8; i += 2) sb(b, "%s(uint32_t)nwc_stbf(w[%d]) | (uint32_t)nwc_stbf(w[%d]) << 16", i ? ", " : "", c + i, c + i + 1);
                sb(b, ");\n");
            }
        } else {
            sb(b, "            uint32_t am = 0;\n            #pragma unroll\n            for (int c = 0; c < %d; c++) {\n                w[c] = nwc_mx_ftz(w[c]);\n"
                  "                am = (nwc_bits(w[c]) & 0x7fffffffu) > am ? nwc_bits(w[c]) & 0x7fffffffu : am;\n            }\n", bw);
            sb(b, "            const int qe = nwc_mx_e(am, 0);\n            const float m = nwc_float((uint32_t)(127 - qe) << 23);\n");
            sb(b, "            b%d[%s + p] = (uint8_t)(qe + 127);\n", o, num('l', so));
            if (seed) sb(b, "            const uint64_t qi = (uint64_t)(((int64_t)%s * %s + blk * %d) * %s + (int64_t)%s);\n", udiv("(unsigned)pos", S), num('l', C), bw, num('l', S),
                         umod("(unsigned)pos", S));
            sb(b, "            uint32_t cw[%d];\n            #pragma unroll\n            for (int c = 0; c < %d; c++) {\n                uint32_t u = 0;\n"
                  "                #pragma unroll\n                for (int i = 0; i < 4; i++) {\n", bw / 4, bw / 4);
            if (seed) sb(b, "                    const float g0 = nwc_q_e4m3(w[4 * c + i] * m, nwc_sr_uc(%s, qi, 4 * c + i, %s), 1);\n", nwc_srseed(seed), num('L', S));
            else if (!nwc_q8_requant) sb(b, "                    const float g0 = w[4 * c + i] * m;\n");
            else sb(b, "                    const float g0 = nwc_q_e4m3(w[4 * c + i] * m, 0.0f, 0);\n");
            sb(b, "                    u |= (uint32_t)nwc_enc_e4m3(g0) << (8 * i);\n                }\n                cw[c] = u;\n            }\n");
            for (int c = 0; c < bw / 4; c += 4) sb(b, "            *(uint4 *)(b%d + p * %d + %d) = make_uint4(cw[%d], cw[%d], cw[%d], cw[%d]);\n", o, bw, 4 * c, c, c + 1, c + 2, c + 3);
        }
        sb(b, "        }\n    }\n}\n");
        lv_free(&L);
        return;
    }
    const int GA = cu ? qst_all(k) : 0;
    if (GA) {
        const int CW = GA * bw;   /* (the tile's channels: a position's run of CW bf16, 16 bytes a store) */
        sb(b, "    __shared__ float qt[%d];\n", 33 * CW);
        sb(b, "    for (int64_t tb = blockIdx.x; tb < %s; tb += gridDim.x) {\n", num('l', nwc_qst_tiles(k)));
        sb(b, "        const int64_t pos0 = tb * 32;\n        const int pl = threadIdx.x & 31, ok = pos0 + pl < %s;\n", num('l', np));
        sb(b, "        #pragma unroll\n        for (int g = 0; g < %d; g++) {\n", GA);
        sb(b, "            const int64_t p = (ok ? pos0 + pl : %s) * %d + g;\n", num('l', np - 1), GA);
        unravel_vars(b, k, 0, r, k->shape, "p", 12);
        emit_level(b, &L, 1, 12);
        sb(b, "            #pragma unroll\n            for (int i = 0; i < %d; i++) {\n                const int c = (int)(threadIdx.x >> 5) + 8 * i;\n", (bw + 7) / 8);
        sb(b, "                const int64_t v%d = c;\n", r);
        sub_lvl = L.lvl;
        emit_sub(b, k, k->root, 16);
        sub_lvl = nullptr;
        sb(b, "                qt[(g * %d + c) * 33 + pl] = ok ? t%d : 0.0f;\n            }\n        }\n        __syncthreads();\n", bw, k->root);
        sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", 32 * CW / 8);
        sb(b, "            const int ql = e / %d, j = e %% %d * 8;\n            const int64_t pos = pos0 + ql;\n", CW / 8, CW / 8);
        sb(b, "            if (pos < %s) {\n", num('l', np));
        sb(b, "                uint4 u;\n");
        for (int i = 0; i < 4; i++)
            sb(b, "                u.%c = (uint32_t)nwc_stbf(qt[(j + %d) * 33 + ql]) | (uint32_t)nwc_stbf(qt[(j + %d) * 33 + ql]) << 16;\n", "xyzw"[i], 2 * i, 2 * i + 1);
        sb(b, "                *(uint4 *)&b%d[pos * %d + j] = u;\n            }\n        }\n        __syncthreads();\n    }\n}\n", o, CW);
        lv_free(&L);
        return;
    }
    const int G = cu ? qst_wide(k) : 0;
    if (G) {
        const int CW = G * bw;   /* (channels a tile; a lane of 8 a position stores CW / 8) */
        sb(b, "    __shared__ float qt[%d];\n", 33 * CW);
        sb(b, "    for (int64_t tb = blockIdx.x; tb < %s; tb += gridDim.x) {\n", num('l', nwc_qst_tiles(k)));
        sb(b, "        const int64_t blk0 = (int64_t)%s * %d, pos0 = (int64_t)%s * 32;\n", umod("(unsigned)tb", (nb + G - 1) / G), G,
           udiv("(unsigned)tb", (nb + G - 1) / G));
        sb(b, "        const int pl = threadIdx.x & 31, ok = pos0 + pl < %s;\n", num('l', np));
        /* (the warps take the tile's (block, channel) pairs in turn: one block's few channels a loop left half of them idle) */
        sb(b, "        for (int g = (int)(threadIdx.x >> 5); g < %d; g += 8) {\n", G);
        sb(b, "            const int64_t blk = blk0 + g;\n");
        sb(b, "            const int64_t p = (ok && blk < %s ? pos0 + pl : %s) * %s + (blk < %s ? blk : %s);\n", num('l', nb), num('l', np - 1),
           num('l', nb), num('l', nb), num('l', nb - 1));
        unravel_vars(b, k, 0, r, k->shape, "p", 12);
        emit_level(b, &L, 1, 12);
        sb(b, "            #pragma unroll\n            for (int c = 0; c < %d; c++) {\n                const int64_t v%d = c;\n", bw, r);
        if (!(getenv("NWC_QST_LAZY") && !atoi(getenv("NWC_QST_LAZY")))) {   /* (a select's arms as branches: a concat's three
                                                                               pieces each loaded for every channel. NWC_QST_LAZY=0: not) */
            sub_lvl = L.lvl;
            emit_sub(b, k, k->root, 16);
            sub_lvl = nullptr;
        } else emit_level(b, &L, 2, 16);
        sb(b, "                qt[(g * %d + c) * 33 + pl] = ok && blk < %s ? t%d : 0.0f;\n            }\n        }\n        __syncthreads();\n", bw,
           num('l', nb), k->root);
        sb(b, "        {\n            const int ql = threadIdx.x >> 3, j0 = (threadIdx.x & 7) * %d;\n", CW / 8);
        sb(b, "            const int64_t pos = pos0 + ql;\n");
        sb(b, "            if (pos < %s) {\n", num('l', np));
        if (CW / 8 == 4 && nb * bw % 4 == 0 && !(getenv("NWC_QST_PACK") && !atoi(getenv("NWC_QST_PACK")))) {   /* (a thread's 4 values, 8 bytes
                                                                    aligned: one store, not four of 2 bytes. winding's 8.6 -> 7.8 ms) */
            sb(b, "                if (blk0 * %d + j0 + 3 < %s) *(uint2 *)&b%d[(pos * %s + blk0) * %d + j0] = make_uint2((uint32_t)nwc_stbf(qt[j0 * 33 + ql]) | "
                  "(uint32_t)nwc_stbf(qt[(j0 + 1) * 33 + ql]) << 16, (uint32_t)nwc_stbf(qt[(j0 + 2) * 33 + ql]) | (uint32_t)nwc_stbf(qt[(j0 + 3) * 33 + ql]) << 16);\n"
                  "                else\n", bw, num('l', nb * bw), o, num('l', nb), bw);
            sb(b, "                for (int i = 0; i < 4; i++) if (blk0 * %d + j0 + i < %s) b%d[(pos * %s + blk0) * %d + j0 + i] = nwc_stbf(qt[(j0 + i) * 33 + ql]);\n",
               bw, num('l', nb * bw), o, num('l', nb), bw);
        } else
        for (int i = 0; i < CW / 8; i++)
            sb(b, "                if (blk0 * %d + j0 + %d < %s) b%d[(pos * %s + blk0) * %d + j0 + %d] = nwc_stbf(qt[(j0 + %d) * 33 + ql]);\n", bw, i,
               num('l', nb * bw), o, num('l', nb), bw, i, i);
        sb(b, "            }\n        }\n        __syncthreads();\n    }\n}\n");
        lv_free(&L);
        return;
    }
    /* GPU: a thread block per tile of 32 positions x one channel block. The values go through shared memory, read along the
       positions (coalesced for a row-major source); then 8 threads a position, cpt channels each, find the block's scale with
       shuffles and store their run of codes. */
    const int cpt = (bw + 15) / 16 * 2, PT = pf ? qst_pt(k) : 1;
    sb(b, "    __shared__ float qt[%d];\n", 33 * bw * PT);   /* ([channel][33 positions]: conflict-free along either) */
    if (cl) {
        sb(b, "    const int64_t v%d = (int)threadIdx.x %% %d;\n", r, bw);
        emit_level(b, &L, 1, 4);
    }
    sb(b, "    for (int64_t tb = blockIdx.x; tb < %s; tb += gridDim.x) {\n", num('l', nwc_qst_tiles(k)));
    if (PT > 1) sb(b, "        const int64_t blk = (int64_t)%s, pos00 = (int64_t)%s * %d;\n        #pragma unroll\n        for (int u = 0; u < %d; u++) {\n"
                      "        const int64_t pos0 = pos00 + u * 32;\n        float *const qtu = qt + u * %d;\n", umod("(unsigned)tb", nb), udiv("(unsigned)tb", nb),
                  32 * PT, PT, 33 * bw);
    else sb(b, "        const int64_t blk = (int64_t)%s, pos0 = (int64_t)%s * 32;\n", umod("(unsigned)tb", nb), udiv("(unsigned)tb", nb));
    if (pf) {   /* (qst_pf: a thread one position of the tile, its index terms once, then the channels 8 apart) */
        sb(b, "        {\n            const int pl = threadIdx.x & 31, ok = pos0 + pl < %s;\n", num('l', np));
        sb(b, "            const int64_t p = (ok ? pos0 + pl : %s) * %s + blk;\n", num('l', np - 1), num('l', nb));
        unravel_vars(b, k, 0, r, k->shape, "p", 12);
        emit_level(b, &L, 1, 12);
        int64_t to[QST_RUNS];
        kern kr[QST_RUNS];
        const int nr = k->nxo ? 0 : qst_runs(k, r, nb, bw, kr, to);
        for (int g = 0; g < (nr ? nr : 1); g++) {
        const kern *const kg = nr ? &kr[g] : k;
        if (nr > 1) sb(b, g == nr - 1 ? "            else {\n" : "            %sif (blk < %s) {\n", g ? "else " : "", num('l', to[g]));
        sb(b, "            #pragma unroll\n            for (int i = 0; i < %d; i++) {\n                const int c = (int)(threadIdx.x >> 5) + 8 * i;\n", (bw + 7) / 8);
        if (bw % 8) sb(b, "                if (c >= %d) break;\n", bw);
        sb(b, "                const int64_t v%d = c;\n", r);
        if (k->nxo) {   /* (find_qabs: the map's value and its index, then its store) */
            sub_lvl = L.lvl, sub_extra = k->xi[0];
            emit_sub(b, k, k->root, 16);
            sub_lvl = nullptr, sub_extra = -1;
            sb(b, "                if (ok) ");
            qst_xo(b, p, k, 0);
        } else if (!(getenv("NWC_QST_LAZY_POS") && !atoi(getenv("NWC_QST_LAZY_POS")))) {   /* (lazy selects here too: the channel is uniform
                                                                               in a warp, so is a concat's piece - winding's
                                                                               decoder writers loaded all three, 4.9x their floor.
                                                                               NWC_QST_LAZY_POS=0: not) */
            sub_lvl = L.lvl;
            emit_sub(b, kg, kg->root, 16);
            sub_lvl = nullptr;
        } else emit_level(b, &L, 2, 16);
        sb(b, "                %s[c * 33 + pl] = ok ? t%d : 0.0f;\n            }\n", PT > 1 ? "qtu" : "qt", kg->root);
        if (nr > 1) sb(b, "            }\n");
        if (nr) free(kr[g].p.x);
        }
        sb(b, "        }\n%s        __syncthreads();\n", PT > 1 ? "        }\n" : "");
    } else {
    sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", 32 * bw);
    if (cl) sb(b, "            const int pl = e / %d;\n            float val = 0.0f;\n", bw);
    else sb(b, "            const int pl = e & 31;\n            float val = 0.0f;\n");
    sb(b, "            if (pos0 + pl < %s) {\n", num('l', np));
    char vch[16];
    snprintf(vch, sizeof vch, "v%d", r);
    if (cl) sb(b, "                const int64_t p = (pos0 + pl) * %s + blk;\n", num('l', nb));
    else sb(b, "                const int64_t p = (pos0 + pl) * %s + blk, v%d = e >> 5;\n", num('l', nb), r);
    unravel_vars(b, k, 0, r, k->shape, "p", 16);
    emit_level(b, &L, cl ? 2 : 1, 16);
    qst_xo(b, p, k, 16);
    sb(b, "                val = t%d;\n            }\n            qt[%s * 33 + pl] = val;\n        }\n        __syncthreads();\n", k->root, cl ? vch : "(e >> 5)");
    }
    if (k->nst)   /* the value's channel sums (lower.c find_qsums), into a zeroed buffer: [C], or [N][C] (stg[0] positions an entry) */
        sb(b, "        if (threadIdx.x < %d && blk * %d + threadIdx.x < %s) {\n            float s = 0.0f;\n"
              "            for (int j = 0; j < 32; j++) s += qt[threadIdx.x * 33 + j];\n"
              "            atomicAdd(&b%d[(int64_t)%s * %s + blk * %d + threadIdx.x], s);\n        }\n",
           bw, bw, num('l', C), k->sts[0], udiv("(unsigned)pos0", k->stg[0] ? k->stg[0] : np + 32), num('l', C), bw);
    if (PT > 1) sb(b, "        #pragma unroll\n        for (int u = 0; u < %d; u++) {\n        const int64_t pos0 = pos00 + u * 32;\n        const float *const qtu = qt + u * %d;\n",
                   PT, 33 * bw);
    sb(b, "        {\n            const int pl = threadIdx.x >> 3, j0 = (threadIdx.x & 7) * %d;\n", cpt);
    sb(b, "            const int64_t pos = pos0 + pl, p = pos * %s + blk;\n", num('l', nb));
    for (int i = 0; i < cpt; i++) sb(b, "            float w%d = j0 + %d < %d ? %s[(j0 + %d) * 33 + pl] : 0.0f;\n", i, i, bw, PT > 1 ? "qtu" : "qt", i);
    if (dt != ST_BF16) {
        sb(b, "            uint32_t am = 0;\n");
        for (int i = 0; i < cpt; i++) sb(b, "            w%d = nwc_mx_ftz(w%d);\n            am = (nwc_bits(w%d) & 0x7fffffffu) > am ? nwc_bits(w%d) & 0x7fffffffu : am;\n", i, i, i, i);
        for (int m = 1; m < 8; m <<= 1) sb(b, "            { const uint32_t o = __shfl_xor_sync(0xffffffffu, am, %d); am = o > am ? o : am; }\n", m);
    }
    sb(b, "            if (pos < %s && j0 < %d) {\n", num('l', np), bw);
    /* (a thread's codes 4 or 2 in one store, not one each. NWC_QST_PACK=0: one each) */
    const int pk = dt == ST_MX4 || (getenv("NWC_QST_PACK") && !atoi(getenv("NWC_QST_PACK"))) ? 0 : cpt % 4 == 0 && bw % 4 == 0 ? 4 : bw % 2 == 0 ? 2 : 0;
    if (dt == ST_BF16 && pk) {
        for (int i = 0; i < cpt; i += pk) {
            if (i) sb(b, "                if (j0 + %d < %d)\n    ", i, bw);
            if (pk == 4) sb(b, "                *(uint2 *)&b%d[p * %d + j0 + %d] = make_uint2((uint32_t)nwc_stbf(w%d) | (uint32_t)nwc_stbf(w%d) << 16, (uint32_t)nwc_stbf(w%d) | (uint32_t)nwc_stbf(w%d) << 16);\n",
                            o, bw, i, i, i + 1, i + 2, i + 3);
            else sb(b, "                *(uint32_t *)&b%d[p * %d + j0 + %d] = (uint32_t)nwc_stbf(w%d) | (uint32_t)nwc_stbf(w%d) << 16;\n", o, bw, i, i, i + 1);
        }
    } else if (dt == ST_BF16) {
        for (int i = 0; i < cpt; i++) sb(b, "                if (j0 + %d < %d) b%d[p * %d + j0 + %d] = nwc_stbf(w%d);\n", i, bw, o, bw, i, i);
    } else {
        const int f4 = dt == ST_MX4;
        sb(b, "                const int qe = nwc_mx_e(am, %d);\n                const float m = nwc_float((uint32_t)(127 - qe) << 23);\n", f4);
        sb(b, "                if (j0 == 0) b%d[%s + p] = (uint8_t)(qe + 127);\n", o, num('l', so));
        if (seed) sb(b, "                const uint64_t qi = (uint64_t)(((int64_t)%s * %s + blk * %d + j0) * %s + (int64_t)%s);\n", udiv("(unsigned)pos", S),
                     num('l', C), bw, num('l', S), umod("(unsigned)pos", S));
        if (seed && cpt % 4) sb(b, "                const uint64_t qj = (uint64_t)j0 * %s;\n", num('L', S));   /* (a hash's four channels span two threads: from the block's start) */
        for (int i = 0; i < cpt; i++) {
            if (seed) sb(b, "                const float g%d = nwc_q_%s(w%d * m, nwc_sr_uc(%s, qi%s, %s%d, %s), 1);\n", i, f4 ? "e2m1" : "e4m3", i, nwc_srseed(seed), cpt % 4 ? " - qj" : "", cpt % 4 ? "j0 + " : "", i, num('L', S));
            else if (f4 ? !nwc_q4_requant() : !nwc_q8_requant) sb(b, "                const float g%d = w%d * m;\n", i, i); /* (only encoded: enc(q(y)) = enc(y), mx_test.c mx_codec) */
            else sb(b, "                const float g%d = nwc_q_%s(w%d * m, 0.0f, 0);\n", i, f4 ? "e2m1" : "e4m3", i);
        }
        for (int i = 0; i < cpt; i += f4 ? 2 : pk ? pk : 1) {
            if (pk) {
                if (i) sb(b, "                if (j0 + %d < %d)\n    ", i, bw);
                if (pk == 4) sb(b, "                *(uint32_t *)(b%d + p * %d + j0 + %d) = (uint32_t)nwc_enc_e4m3(g%d) | (uint32_t)nwc_enc_e4m3(g%d) << 8 | (uint32_t)nwc_enc_e4m3(g%d) << 16 | (uint32_t)nwc_enc_e4m3(g%d) << 24;\n",
                                o, bw, i, i, i + 1, i + 2, i + 3);
                else sb(b, "                *(uint16_t *)(b%d + p * %d + j0 + %d) = (uint16_t)((uint32_t)nwc_enc_e4m3(g%d) | (uint32_t)nwc_enc_e4m3(g%d) << 8);\n", o, bw, i, i, i + 1);
                continue;
            }
            sb(b, "                if (j0 + %d < %d) ", i, bw);
            if (f4) sb(b, "b%d[(p * %d + j0 + %d) >> 1] = (uint8_t)(nwc_e2m1(g%d) | nwc_e2m1(g%d) << 4);\n", o, bw, i, i, i + 1);
            else sb(b, "b%d[p * %d + j0 + %d] = (uint8_t)nwc_enc_e4m3(g%d);\n", o, bw, i, i);
        }
    }
    sb(b, "            }\n        }\n%s        __syncthreads();\n    }\n}\n", PT > 1 ? "        }\n" : "");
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
    /* a sum in double: a thread adds up a whole reduction (a group norm's 4e5 values of mean 1e3 in a float lost the mean to
       the sum's steps of 32) */
    const char *aty = rty == TY_F ? (k->redop == R_SUM ? "double" : "float") : "int64_t";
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
        sb(b, "%*sb%d[", ind, "", k->out), out_index(b, k), sb(b, "] = %sacc%s;\n", stcast(p->slot[k->out].dt), stend(p->slot[k->out].dt));
    } else {
        sb(b, "%*sb%d[", ind, "", k->out), out_index(b, k), sb(b, "] = %st%d%s;\n", stcast(p->slot[k->out].dt), k->root, stend(p->slot[k->out].dt));
        for (int j = 0; j < k->nxo; j++) sb(b, "%*sb%d[", ind, "", k->xo[j]), out_index(b, k), sb(b, "] = %st%d%s;\n", stcast(p->slot[k->xo[j]].dt), k->xr[j], stend(p->slot[k->xo[j]].dt));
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
        sb(b, "extern \"C\" __global__ void __launch_bounds__(256) k%d(", ki);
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
           "    (*floorf)(float), (*truncf)(float), (*rintf)(float), (*erff)(float); };\n"
           "struct nwc_libm nwc_libm;\n"
           "#define expf nwc_libm.expf\n#define logf nwc_libm.logf\n#define sqrtf nwc_libm.sqrtf\n#define tanhf nwc_libm.tanhf\n"
           "#define sinf nwc_libm.sinf\n#define cosf nwc_libm.cosf\n#define floorf nwc_libm.floorf\n#define truncf nwc_libm.truncf\n"
           "#define rintf nwc_libm.rintf\n#define erff nwc_libm.erff\n"
           "#define F static inline\n%s\n"
           "#define fabsf(x) nwc_float(nwc_bits(x) & 0x7fffffffu)\n%s%s", prelude, mxq_src, cpu_gemm_prelude);
    for (int i = 0; i < p->nk; i++) emit_c_kernel(&b, p, i);
    sb(&b, "void (*const nwc_kernels[])(void *const *, int64_t, int64_t) = {");
    for (int i = 0; i < p->nk; i++) sb(&b, "k%d, ", i);
    sb(&b, "0};\n");
    return b.s;
}

/* ---- CUDA ---- */
/* a depthwise conv (lower.c dw_setup): a block a tile of TZ x 8 x 32 outputs of one (n, c) plane, its input (and halo) staged in
   shared memory, a thread the TZ outputs of one (y, x) column with the weights in registers; each staged value read once per
   (ky, kx) and added to the outputs it touches */
static void emit_sub(sbuf *b, const kern *k, int root, int ind);
#define DW_TZ(OD) ((OD) < 8 ? (int)(OD) : 8)
int64_t nwc_cu_dw_tiles(const kern *k)
{
    const int64_t *d = k->dc;
    return d[1] * d[2] * ((d[7] + DW_TZ(d[7]) - 1) / DW_TZ(d[7])) * ((d[8] + 7) / 8) * ((d[9] + 31) / 32);
}
static void emit_dw(sbuf *b, const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
    const int64_t *d = k->dc, N = d[1], C = d[2], OD = d[7], OH = d[8], OW = d[9];
    const int KD = (int)d[10], KH = (int)d[11], KW = (int)d[12], TZ = DW_TZ(OD), TY = 8, TX = 32;
    const int PZ = TZ + KD - 1, PY = TY + KH - 1, PX = TX + KW - 1;
    const int64_t ntx = (OW + TX - 1) / TX, nty = (OH + TY - 1) / TY, ntz = (OD + TZ - 1) / TZ, nt = nwc_cu_dw_tiles(k);
    (void)N, (void)C;
    sb(b, "    __shared__ float xs[%d][%d][%d];\n", PZ, PY, PX);
    if (k->dw == 2) sb(b, "    __shared__ float rs[8][%d];\n", KD * KH * KW);
    sb(b, "    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;\n");
    sb(b, "    for (int64_t tile = blockIdx.x; tile < %s; tile += gridDim.x) {\n", num('l', nt));
    sb(b, "        const int x0 = (int)%s * %d, y0 = (int)%s * %d, z0 = (int)%s * %d;\n", umod("(unsigned)tile", ntx), TX,
       umod(udiv("(unsigned)tile", ntx), nty), TY, umod(udiv("(unsigned)tile", ntx * nty), ntz), TZ);
    sb(b, "        const int64_t nc = (int64_t)%s, n = (int64_t)%s, c = (int64_t)%s;\n", udiv("(unsigned)tile", ntx * nty * ntz), udiv("(unsigned)nc", C),
       umod("(unsigned)nc", C));
    if (k->dw == 2) {   /* weight gradient: the output gradient of this thread's column */
        for (int z = 0; z < TZ; z++) {
            sb(b, "        float g%d = 0.0f;\n        if (z0 + %d < %s && y0 + ty < %s && x0 + tx < %s) {\n", z, z, num('l', OD), num('l', OH), num('l', OW));
            sb(b, "            const int64_t v5 = n, v0 = c, v6 = z0 + %d, v7 = y0 + ty, v8 = x0 + tx;\n", z);
            emit_sub(b, k, k->gbx, 12);
            sb(b, "            g%d = t%d;\n        }\n", z, k->gbx);
        }
    } else
        for (int z = 0; z < KD; z++)
            for (int y = 0; y < KH; y++)
                for (int x = 0; x < KW; x++) {
                    sb(b, "        float w%d_%d_%d;\n        {\n            const int64_t v1 = c, v6 = %d, v7 = %d, v8 = %d;\n", z, y, x, z, y, x);
                    emit_sub(b, k, k->gbx, 12);
                    sb(b, "            w%d_%d_%d = t%d;\n        }\n", z, y, x, k->gbx);
                }
    sb(b, "        __syncthreads();\n");
    sb(b, "        for (int e = threadIdx.x; e < %d; e += 256) {\n", PZ * PY * PX);
    sb(b, "            const int px = e %% %d, py = e / %d %% %d, pz = e / %d;\n", PX, PX, PY, PX * PY);
    sb(b, "            const int iz = z0 + pz - %s, iy = y0 + py - %s, ix = x0 + px - %s;\n", num('i', d[13]), num('i', d[14]), num('i', d[15]));
    sb(b, "            const int inb = iz >= 0 && iz < %s && iy >= 0 && iy < %s && ix >= 0 && ix < %s;\n", num('l', OD), num('l', OH), num('l', OW));
    sb(b, "            float val;\n            {\n");
    /* (the weight gradient's map: n, c, z, y, x are its variables 5, 0, 6, 7, 8, the extents its domain gives them) */
    const char *const vn[5] = {k->dw == 2 ? "v5" : "v0", k->dw == 2 ? "v0" : "v1", k->dw == 2 ? "v6" : "v2", k->dw == 2 ? "v7" : "v3", k->dw == 2 ? "v8" : "v4"};
    sb(b, "                const int64_t %s = n, %s = c, %s = iz < 0 ? 0 : iz < %s ? iz : %s, %s = iy < 0 ? 0 : iy < %s ? iy : %s, %s = ix < 0 ? 0 : ix < %s ? ix : %s;\n",
       vn[0], vn[1], vn[2], num('l', OD), num('l', OD - 1), vn[3], num('l', OH), num('l', OH - 1), vn[4], num('l', OW), num('l', OW - 1));
    emit_sub(b, k, k->ga, 16);
    sb(b, "                val = t%d;\n            }\n", k->ga);
    sb(b, "            xs[pz][py][px] = inb ? val : 0.0f;\n        }\n        __syncthreads();\n");
    if (k->dw == 2) {   /* tap (kz, ky, kx): the column's sum of g . x, the warp's, then the block's, added to dW[c][tap] */
        const int T = KD * KH * KW;
        for (int z = 0; z < KD; z++)
            for (int y = 0; y < KH; y++)
                for (int x = 0; x < KW; x++) {
                    const int t = (z * KH + y) * KW + x;
                    sb(b, "        {\n            float a = 0.0f");
                    for (int oz = 0; oz < TZ; oz++) sb(b, " + g%d * xs[%d][ty + %d][tx + %d]", oz, oz + z, y, x);
                    sb(b, ";\n            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);\n");
                    sb(b, "            if (tx == 0) rs[ty][%d] = a;\n        }\n", t);
                }
        sb(b, "        __syncthreads();\n");
        sb(b, "        if (threadIdx.x < %d) {\n            float s = 0.0f;\n            for (int w = 0; w < 8; w++) s += rs[w][threadIdx.x];\n", T);
        if (k->wpart) sb(b, "            b%d[tile * %d + threadIdx.x] = s;\n        }\n    }\n}\n", k->wpart - 1, T);
        else sb(b, "            atomicAdd(&b%d[c * %d + threadIdx.x], s);\n        }\n    }\n}\n", k->out, T);
        return;
    }
    for (int z = 0; z < TZ; z++) sb(b, "        float a%d = 0.0f;\n", z);
    for (int y = 0; y < KH; y++)
        for (int x = 0; x < KW; x++)
            for (int pz = 0; pz < PZ; pz++) {
                sb(b, "        {\n            const float u = xs[%d][ty + %d][tx + %d];\n", pz, y, x);
                for (int z = 0; z < TZ; z++)
                    if (pz - z >= 0 && pz - z < KD) sb(b, "            a%d += u * w%d_%d_%d;\n", z, pz - z, y, x);
                sb(b, "        }\n");
            }
    sb(b, "        if (y0 + ty < %s && x0 + tx < %s) {\n", num('l', OH), num('l', OW));
    sb(b, "            float *o = b%d + ((nc * %s + z0) * %s + y0 + ty) * %s + x0 + tx;\n", k->out, num('l', OD), num('l', OH), num('l', OW));
    for (int z = 0; z < TZ; z++) sb(b, "            if (z0 + %d < %s) o[%s] = a%d;\n", z, num('l', OD), z ? num('l', z * OH * OW) : "0", z);
    sb(b, "        }\n    }\n}\n");
}

/* an integer expression's value at the variables v (0 for any it cannot evaluate) */
int64_t nwc_ieval(const xpool *p, int e, const int64_t *v)
{
    const xn *x = &p->x[e];
    switch (x->k) {
    case X_CI: return x->i;
    case X_VAR: return v[x->a];
    case X_SEL: return nwc_ieval(p, x->a, v) ? nwc_ieval(p, x->b, v) : nwc_ieval(p, x->c, v);
    case X_BIN: {
        const int64_t a = nwc_ieval(p, x->a, v), b = nwc_ieval(p, x->b, v);
        switch (x->op) {
        case B_ADD: return a + b;
        case B_SUB: return a - b;
        case B_MUL: return a * b;
        case B_DIV: return b ? (a - ((a % b + b) % b)) / b : 0;
        case B_MOD: return b ? (a % b + b) % b : 0;
        case B_MAX: return a > b ? a : b;
        case B_MIN: return a < b ? a : b;
        case B_LT: return a < b;
        case B_EQ: return a == b;
        case B_AND: return a && b;
        }
        return 0;
    }
    default: return 0;
    }
}
/* the first buffer load of an operand (depth first), -1 if none */
int nwc_first_load(const xpool *p, int e, int depth)
{
    if (e < 0 || depth > 64) return -1;
    const xn *x = &p->x[e];
    if (x->k == X_LOAD) return e;
    const int ch[3] = {x->k == X_UN || x->k == X_CAST || x->k == X_QUANT || x->k == X_BIN || x->k == X_SEL ? x->a : -1,
                       x->k == X_BIN || x->k == X_SEL ? x->b : -1, x->k == X_SEL ? x->c : -1};
    for (int i = 0; i < 3; i++) {
        const int r = nwc_first_load(p, ch[i], depth + 1);
        if (r >= 0) return r;
    }
    return -1;
}
/* the load of the largest buffer under root (the operand that sets a kernel's memory traffic), -1 if none */
static int big_load(const kern *k, int e, int64_t *best, int depth)
{
    if (e < 0 || depth > 64) return -1;
    const xn *x = &k->p.x[e];
    int r = -1;
    if (x->k == X_LOAD && k->p.prog && k->p.prog->slot[x->a].numel > *best) *best = k->p.prog->slot[x->a].numel, r = e;
    const int ch[3] = {x->k == X_UN || x->k == X_CAST || x->k == X_QUANT || x->k == X_BIN || x->k == X_SEL ? x->a : -1,
                       x->k == X_BIN || x->k == X_SEL ? x->b : -1, x->k == X_SEL ? x->c : -1};
    for (int i = 0; i < 3; i++) {
        const int c = big_load(k, ch[i], best, depth + 1);
        if (c >= 0) r = c;
    }
    return r;
}
/* a reduction whose largest operand lies along the innermost reduced axis (a row sum, a softmax over a contiguous last axis):
   a warp an output, its lanes reading consecutive elements, not a thread an output reading a row each (the threads of a warp
   then a row apart); NWC_NO_WARPRED=1: not. Rows of NWC_WARPRED_MIN (32) or more */
int nwc_cu_warpred(const kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_NO_WARPRED") && strcmp(getenv("NWC_NO_WARPRED"), "0");
    /* (rows of 32 or more: a ViT head's 48-wide q / k RMSNorm sum of squares, a thread a row, ran at ~100 GB/s; NWC_WARPRED_MIN=n) */
    static int64_t mn = 0;
    if (!mn) mn = getenv("NWC_WARPRED_MIN") && atoi(getenv("NWC_WARPRED_MIN")) > 0 ? atoi(getenv("NWC_WARPRED_MIN")) : 32;
    if (off || k->kind != K_MAP || k->redop == R_NONE || nwc_cu_blockred(k) || prod(k->red, 0, k->nred) < mn) return 0;
    int64_t best = 0;
    const int l = big_load(k, k->root, &best, 0);
    int rv = -1, ov = -1;
    for (int r = 0; r < k->nred; r++)
        if (k->red[r] > 1) rv = k->rank + r;
    for (int d = 0; d < k->rank; d++)
        if (k->shape[d] > 1) ov = d;
    if (l < 0 || rv < 0) return 0;
    int64_t v[2 * NT_MAXDIM + 4] = {0};
    const int ix = k->p.x[l].b;
    const int64_t i0 = nwc_ieval(&k->p, ix, v);
    v[rv] = 1;
    const int64_t dr = nwc_ieval(&k->p, ix, v) - i0;
    v[rv] = 0;
    int64_t dout = 0;
    if (ov >= 0) v[ov] = 1, dout = nwc_ieval(&k->p, ix, v) - i0;
    return dr == 1 && dout != 1;
}

/* an elementwise map whose largest operand runs along another axis than the output (a layout change: row-major to
   channels-last and back, a permute): the output's last axis o and the axis i the operand is contiguous along, both at
   least 8 long; 0 if not such a map. NWC_NO_TMAP=1: none */
static void loads_of(const kern *k, int e, int *ls, int *n, int cap, int depth)
{
    if (e < 0 || depth > 64 || *n >= cap) return;
    const xn *x = &k->p.x[e];
    if (x->k == X_LOAD) {
        for (int i = 0; i < *n; i++)
            if (ls[i] == e) return;
        ls[(*n)++] = e;
    }
    const int ch[3] = {x->k == X_UN || x->k == X_CAST || x->k == X_QUANT || x->k == X_BIN || x->k == X_SEL ? x->a : -1,
                       x->k == X_BIN || x->k == X_SEL ? x->b : -1, x->k == X_SEL ? x->c : -1};
    for (int i = 0; i < 3; i++) loads_of(k, ch[i], ls, n, cap, depth + 1);
}
/* (also where some large operands are read along the output, if at least as many are contiguous along another axis: a
   group norm of a channels-last conv output plus a row-major residual, written row-major - the channels-last loads
   coalesce through the tile, the row-major ones hit L1 across it. NWC_TMAP_MIX=0: not) */
static int tmap_mix(void)
{
    static int v = -1;
    if (v < 0) v = !getenv("NWC_TMAP_MIX") || atoi(getenv("NWC_TMAP_MIX"));
    return v;
}
/* a load of such a map: 1 a large operand read along the output's last axis o, 2 one contiguous along another axis (*ax, at
   least 8 long), 0 neither (a small operand, a strided one) */
static int tmap_cls(const kern *k, int o, int e, int *ax)
{
    const xn *x = &k->p.x[e];
    const int64_t total = prod(k->shape, 0, k->rank);
    if (k->p.prog->slot[x->a].numel * 4 < total) return 0;
    int64_t v[2 * NT_MAXDIM + 4] = {0};
    for (int d = 0; d < k->rank; d++) v[d] = k->shape[d] / 2;
    const int64_t i0 = nwc_ieval(&k->p, x->b, v);
    v[o]++;
    const int64_t so = nwc_ieval(&k->p, x->b, v) - i0;
    v[o]--;
    if (so == 1) return 1;
    for (int d = 0; d < k->rank; d++) {
        if (d == o || k->shape[d] < 8) continue;
        v[d]++;
        const int64_t sd = nwc_ieval(&k->p, x->b, v) - i0;
        v[d]--;
        if (sd == 1) return *ax = d, 2;
    }
    return 0;
}
static int tmap_cut(const kern *k, int o);
/* (more large operands read along the output than across it, tiled all the same when tmap_cut finds the subexpression of the
   loads across it: the others read in the store pass, coalesced. winding's SiLU gradient after a group norm, an fp8 channels-last
   activation and two row-major gradients, was strided, its activation's 32 channels each a pass over the volume: 2.3x its floor.
   NWC_TMAP_CUTMIX=0: not) */
static int tmap_cutmix(void)
{
    static int v = -1;
    if (v < 0) v = !getenv("NWC_TMAP_CUTMIX") || atoi(getenv("NWC_TMAP_CUTMIX"));
    return v;
}
/* (a sum of 4 or fewer terms an output too: the adjoint of a 2x upsample's axis pass, an expand's sum of 2, read a
   channels-last fp8 data gradient a 64-byte position apart a lane and wrote it row-major - mega2's level-0 one x5.7 its floor
   on the RTX PRO 6000. Its outputs may pass 2^31 (64-bit indices where the ranges need them). NWC_TMAP_RED=0: not) */
static int tmap_red(const kern *k)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_TMAP_RED") && !strcmp(getenv("NWC_TMAP_RED"), "0"));
    return on && k->redop == R_SUM && k->nred == 1 && k->red[0] >= 2 && k->red[0] <= 4;
}
int nwc_cu_tmap(const kern *k, int *vo, int *vi)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_NO_TMAP") && strcmp(getenv("NWC_NO_TMAP"), "0");
    const int64_t total = prod(k->shape, 0, k->rank);
    const int red = tmap_red(k);
    if (off || k->kind != K_MAP || (k->redop != R_NONE && !red) || k->fast || k->dw || k->nxo || k->p.x[k->root].ty != TY_F ||
        total >= (red ? 1ll << 40 : 1ll << 31) || !k->p.prog)
        return 0;
    int o = -1;
    for (int d = 0; d < k->rank; d++)
        if (k->shape[d] > 1) o = d;
    if (o < 0 || k->shape[o] < 8) return 0;
    /* the strides of each large operand (a quarter of the output or more) at the middle of the domain (selects such as a
       concat's pick their operand there, not at the origin) */
    int ls[64], nl = 0, cnt[NT_MAXDIM] = {0}, co = 0;
    loads_of(k, k->root, ls, &nl, 64, 0);
    for (int i = 0; i < nl; i++) {
        int ax;
        const int c = tmap_cls(k, o, ls[i], &ax);
        if (c == 1) {   /* read along the output already */
            if (!tmap_mix()) return 0;
            co++;
        } else if (c == 2) cnt[ax]++;
    }
    int bi = -1;
    for (int d = 0; d < k->rank; d++)
        if (cnt[d] && (bi < 0 || cnt[d] > cnt[bi])) bi = d;
    if (bi < 0 || (cnt[bi] < co && (red || !(tmap_cutmix() && tmap_cut(k, o) >= 0)))) return 0;
    if (red && nwc_cu_tmap_tiles(k, o, bi) >= (1ll << 31)) return 0;
    *vo = o, *vi = bi;
    return 1;
}
/* the tiles of such a map: 32 x 32 of (i, o) a block at each value of the other axes */
int64_t nwc_cu_tmap_tiles(const kern *k, int vo, int vi)
{
    return prod(k->shape, 0, k->rank) / k->shape[vo] / k->shape[vi] * ((k->shape[vo] + 31) / 32) * ((k->shape[vi] + 31) / 32);
}
/* the node whose value the tile holds when the map also reads large operands along the output: the largest float subexpression
   with every load along i and none along o (computed with the threads along i; the rest of the expression, those loads
   with it, with the threads along o, so they coalesce too, not just hit L1 across the tile: a group norm's gradient plus a
   row-major residual 2.3x its floor). -1: the whole expression a tile (none such, or NWC_TMAP_CUT=0) */
static void mark_reach(const kern *k, int e, char *u);
static void mark_reach_to(const kern *k, int e, char *u, const char *stop);
static int tmap_cut(const kern *k, int o);
int nwc_cu_tmap_cut(const kern *k, int vo) { return tmap_cut(k, vo); }
static int tmap_cut(const kern *k, int o)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_TMAP_CUT") && !strcmp(getenv("NWC_TMAP_CUT"), "0");
    if (off) return -1;
    int ls[64], nl = 0, cls[64], ax, no = 0, ni = 0;
    loads_of(k, k->root, ls, &nl, 64, 0);
    for (int i = 0; i < nl; i++) cls[i] = tmap_cls(k, o, ls[i], &ax), no += cls[i] == 1, ni += cls[i] == 2;
    if (!no || !ni || nl >= 64) return -1;
    const int n = k->p.n;
    char *u = malloc((size_t)n + 1);
    int best = -1, bsz = 0;
    for (int e = 0; e < k->root; e++) {
        if (k->p.x[e].ty != TY_F || k->p.x[e].k == X_CF) continue;
        memset(u, 0, (size_t)n + 1);
        mark_reach(k, e, u);
        int ok = 1, sz = 0;
        for (int i = 0; i < nl && ok; i++) ok = cls[i] == 1 ? !u[ls[i]] : cls[i] == 2 ? u[ls[i]] : 1;
        if (!ok) continue;
        for (int j = 0; j < n; j++) sz += u[j];
        if (sz <= bsz) continue;
        /* (and every path from the root to those loads through it: else the second pass would read them again, strided - a
           SiLU's gradient uses its argument and its sigmoid as well as their product) */
        char *c = calloc((size_t)n + 1, 1), *r = calloc((size_t)n + 1, 1);
        c[e] = 1;
        mark_reach_to(k, k->root, r, c);
        for (int i = 0; i < nl && ok; i++) ok = cls[i] != 2 || !r[ls[i]];
        free(c), free(r);
        if (ok && sz > bsz) best = e, bsz = sz;
    }
    free(u);
    return best;
}
/* a block a tile: the values computed with the threads along i (the operand's loads coalesce) into shared memory, then
   stored with the threads along o (the output's stores coalesce) */
static void emit_tmap(sbuf *b, const jprog *p, const kern *k, int vo, int vi)
{
    const int64_t EO = k->shape[vo], EI = k->shape[vi], no = (EO + 31) / 32, ni = (EI + 31) / 32, nt = nwc_cu_tmap_tiles(k, vo, vi);
    int64_t rest[NT_MAXDIM];
    for (int d = 0; d < k->rank; d++) rest[d] = d == vo || d == vi ? 1 : k->shape[d];
    const int red = k->redop != R_NONE, cut = red ? -1 : tmap_cut(k, vo);
    sb(b, "    __shared__ float tl[32][33];\n    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;\n");
    sb(b, "    for (int tile = blockIdx.x; tile < %s; tile += gridDim.x) {\n", num('i', nt));
    sb(b, "        const int o0 = (int)%s * 32, i0 = (int)%s * 32, r = (int)%s;\n", umod("(unsigned)tile", no), umod(udiv("(unsigned)tile", no), ni),
       udiv("(unsigned)tile", no * ni));
    static int unr = -1;   /* (the four rows a thread unrolled, their loads in flight together; NWC_TMAP_UNROLL=0: a loop) */
    if (unr < 0) unr = !(getenv("NWC_TMAP_UNROLL") && !strcmp(getenv("NWC_TMAP_UNROLL"), "0"));
    for (int ph = 0; ph < 2; ph++) {
        if (unr) sb(b, "        #pragma unroll\n        for (int jj = 0; jj < 4; jj++) {\n            const int j = ty + 8 * jj;\n");
        else sb(b, "        for (int j = ty; j < 32; j += 8) {\n");
        sb(b, "            const int v%d = %s, v%d = %s;\n", vo, ph ? "o0 + tx" : "o0 + j", vi, ph ? "i0 + j" : "i0 + tx");
        unravel32(b, 0, k->rank, rest, "r", 12);
        sb(b, "            if (v%d < %s && v%d < %s) {\n", vo, num('l', EO), vi, num('l', EI));
        if (!ph && red) {   /* (the sum's terms in order, as the thread-an-output form adds them) */
            sb(b, "                float acc = 0;\n                #pragma unroll\n                for (int v%d = 0; v%d < %d; v%d++) {\n", k->rank, k->rank,
               (int)k->red[0], k->rank);
            emit_sub(b, k, k->root, 20);
            sb(b, "                    acc += t%d;\n                }\n                tl[j][tx] = acc;\n", k->root);
        } else if (!ph) {
            emit_sub(b, k, cut >= 0 ? cut : k->root, 16);
            sb(b, "                tl[j][tx] = t%d;\n", cut >= 0 ? cut : k->root);
        } else if (cut >= 0) {   /* (the rest of the expression, its loads along the output) */
            sb(b, "                const float t%d = tl[tx][j];\n", cut);
            sub_cut = cut;
            emit_sub(b, k, k->root, 16);
            sub_cut = -1;
            sb(b, "                b%d[", k->out), out_index(b, k), sb(b, "] = %st%d%s;\n", stcast(p->slot[k->out].dt), k->root, stend(p->slot[k->out].dt));
        } else sb(b, "                b%d[", k->out), out_index(b, k), sb(b, "] = %stl[tx][j]%s;\n", stcast(p->slot[k->out].dt), stend(p->slot[k->out].dt));
        sb(b, "            }\n        }\n        __syncthreads();\n");
    }
    sb(b, "    }\n}\n");
}

/* a reduction over a long strided axis to too few outputs for a thread each to fill the device (a sum over 8192 channels at
   32^3 voxels: 128 blocks): a block 32 outputs, its 8 warps each an eighth of the reduction, the lanes along the outputs
   (their loads coalesce), the partial results combined in shared memory. NWC_NO_COLRED=1: not */
int nwc_cu_colred(const kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_NO_COLRED") && strcmp(getenv("NWC_NO_COLRED"), "0");
    const int64_t total = prod(k->shape, 0, k->rank);
    return !off && k->kind == K_MAP && k->redop != R_NONE && !nwc_cu_blockred(k) && !nwc_cu_warpred(k) && total <= (1 << 20) &&
           prod(k->red, 0, k->nred) >= 64;
}

/* a reduction to more outputs than a block reduction over the channels takes (256) whose largest operand runs along the
   outputs, not the reduction (a [tokens][384] activation summed over the tokens: a LayerNorm's weight gradient, a bias'):
   a column reduction (nwc_cu_colred, split over blocks along the reduction: nwc_cu_split), not a block an output reading its
   column 4 bytes a sector (attention's 128 such sums 3.4x their floor). NWC_COLRED_WIDE=0: block reductions */
static int col_wide(const kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_COLRED_WIDE") && !strcmp(getenv("NWC_COLRED_WIDE"), "0");
    if (off || k->kind != K_MAP || k->redop == R_NONE || prod(k->shape, 0, k->rank) <= 256) return 0;
    int64_t best = 0;
    const int l = big_load(k, k->root, &best, 0);
    int rv = -1, ov = -1;
    for (int r = 0; r < k->nred; r++)
        if (k->red[r] > 1) rv = k->rank + r;
    for (int d = 0; d < k->rank; d++)
        if (k->shape[d] > 1) ov = d;
    if (l < 0 || rv < 0 || ov < 0) return 0;
    int64_t v[2 * NT_MAXDIM + 4] = {0};
    const int ix = k->p.x[l].b;
    const int64_t i0 = nwc_ieval(&k->p, ix, v);
    v[rv] = 1;
    const int64_t dr = nwc_ieval(&k->p, ix, v) - i0;
    v[rv] = 0, v[ov] = 1;
    const int64_t dout = nwc_ieval(&k->p, ix, v) - i0;
    return dout == 1 && dr != 1 && dr != -1;
}
int nwc_cu_blockred(const kern *k)
{
    return k->kind == K_MAP && k->redop != R_NONE && prod(k->shape, 0, k->rank) <= 4096 && prod(k->red, 0, k->nred) >= 512 && !col_wide(k);
}

/* a block reduction to at most 256 outputs along one axis that is the contiguous one of its largest operand (a channel sum
   of a channels-last tensor: a norm's statistics, a bias gradient): a block all the outputs, thread t output t % T and
   position t / T of the J = 256 / T a step, the blocks along the positions (nwc_cu_split of them), so a warp reads whole
   positions and no block reads what another does. Each block's sums a row of partials, the last block adds the rows in a fixed
   order. Before, a block an output (and part) read each sector T times over for one value of it (papyrus' 16-channel
   statistics at 256^3: 14x their floor). NWC_NO_CHRED=1: not */
/* a channel reduction's load whose index is affine in the position s of its loop (q = s G + f, lower.c red_perm's permutation,
   the reduction's variables unravelled from it): idx(o, s, f) = idx(o, 0, f) + s S at sampled o, f, s. Its S, else 0 */
static void chred_vars(const kern *k, int64_t q, int64_t *v)
{
    if (k->rperm) q = q % k->rperm * (k->red[0] / k->rperm) + q / k->rperm;
    for (int d = k->nred - 1; d >= 0; d--) v[k->rank + d] = q % k->red[d], q /= k->red[d];
}
static int64_t chred_lin(const kern *k, int ix, int *inv)
{
    *inv = 0;
    const int64_t T = prod(k->shape, 0, k->rank), G = k->rperm ? k->rperm : 1, NS = prod(k->red, 0, k->nred) / G, R = k->red[k->nred - 1];
    if (NS < 4) return 0;
    const int64_t ss[] = {1, 2, R - 1, R, R + 1, NS / 2 + 3, NS - 1};
    int64_t S = 0;
    for (int64_t oi = 0; oi < 2; oi++)
        for (int64_t fi = 0; fi < 2; fi++) {
            int64_t v[2 * NT_MAXDIM + 4] = {0};
            int64_t o = oi ? T - 1 : 0;
            for (int d = k->rank - 1; d >= 0; d--) v[d] = o % k->shape[d], o /= k->shape[d];
            const int64_t f = fi ? G - 1 : 0;
            chred_vars(k, f, v);
            const int64_t i0 = nwc_ieval(&k->p, ix, v);
            for (size_t j = 0; j < sizeof ss / sizeof *ss; j++) {
                if (ss[j] < 1 || ss[j] >= NS) continue;
                chred_vars(k, ss[j] * G + f, v);
                const int64_t d = nwc_ieval(&k->p, ix, v) - i0;
                if (j == 0 && oi == 0 && fi == 0) S = d;
                if (d != ss[j] * S) return 0;
            }
        }
    *inv = S == 0;
    return S;
}
/* an output's values in one run but for clamps: a concat's parts, each read at min(i, its last) or max(i - its first, 0), and nothing of
   it where the element is the other's (chred_lin takes no such index). Looked at in the middle and at the ends of the reduction */
static int chred_run(const kern *k, int ix)
{
    const int64_t T = prod(k->shape, 0, k->rank), NS = prod(k->red, 0, k->nred), R = k->red[k->nred - 1];
    if (R < 4) return 0;
    const int64_t ss[] = {0, R / 2, NS / 4 / R * R, NS / 2 / R * R + R / 2, NS / 4 * 3 / R * R + 1, NS - 2};
    int one = 0;
    for (int e = 0; e < 3; e++) {
        int64_t v[2 * NT_MAXDIM + 4] = {0}, o = e == 2 ? T - 1 : e ? T / 2 : 0;
        for (int d = k->rank - 1; d >= 0; d--) v[d] = o % k->shape[d], o /= k->shape[d];
        for (size_t j = 0; j < sizeof ss / sizeof *ss; j++) {
            chred_vars(k, ss[j], v);
            const int64_t i0 = nwc_ieval(&k->p, ix, v);
            chred_vars(k, ss[j] + 1, v);
            const int64_t d = nwc_ieval(&k->p, ix, v) - i0;
            if (d != 0 && d != 1) return 0;
            one |= d == 1;
        }
    }
    return one;
}
int nwc_cu_chred(const jprog *p, const kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_NO_CHRED") && strcmp(getenv("NWC_NO_CHRED"), "0");
    if (off || !nwc_cu_blockred(k) || p->slot[k->out].dt != NT_F32 || k->p.x[k->root].ty != TY_F || (k->redop != R_SUM && k->redop != R_MAX) || k->hm > 1) return 0;
    const int64_t T = prod(k->shape, 0, k->rank), F = k->rperm ? k->rperm : 1;
    if (T < 2 || T * F > 256) return 0;
    int64_t best = 0;
    const int l = big_load(k, k->root, &best, 0);
    int ov = -1, n1 = 0;
    for (int d = 0; d < k->rank; d++)
        if (k->shape[d] > 1) ov = d, n1++;
    /* (outputs along several axes, no channel groups: a 1x1 conv's weight gradient, [Co][Ci] - mega2's 16 -> 8 head, a block
       an output reading its column of a channels-last operand a byte a sector, 10x its floor; NWC_CHRED_ND=0: not. An output's
       values in one run, a norm's sums over [batch][channels] of a row-major operand, are read whole by a block an output: a
       block all of them read 8 bytes a sector, 9x the floor in the 9 um reader's training; NWC_CHRED_ND=1: those too) */
    const int nd = getenv("NWC_CHRED_ND") ? atoi(getenv("NWC_CHRED_ND")) : 2;   /* (read each time: the test compiles both) */
    if (l >= 0 && n1 > 1 && nd && F == 1 && T >= 16) {
        /* (its own run: the index moves along every output axis. A 1x1 conv's weight gradient of row-major operands has a
           run an input channel that all the output channels read: a block all of them reads it once) */
        int inv, own = 1;
        int64_t w[2 * NT_MAXDIM + 4] = {0};
        const int64_t j0 = nwc_ieval(&k->p, k->p.x[l].b, w);
        for (int d = 0; d < k->rank; d++)
            if (k->shape[d] > 1) w[d] = 1, own &= nwc_ieval(&k->p, k->p.x[l].b, w) != j0, w[d] = 0;
        if (nd == 1 || (own && chred_lin(k, k->p.x[l].b, &inv) == 1)) return nd == 1;
        /* (a concat's sums, a group norm's after a U-Net's skip: Studio at 4 windows of 256 px, [4][32] sums of 3 M values each, 41.8 and
           46.5 ms a block all of them, of 410 a step. Its index may stand still at the first output: looked at from the last one too) */
        int own1 = 1;
        int64_t z[2 * NT_MAXDIM + 4] = {0};
        for (int d = 0; d < k->rank; d++) z[d] = k->shape[d] - 1;
        for (int r = 0; r < k->nred; r++) z[k->rank + r] = k->red[r] - 1;
        const int64_t j1 = nwc_ieval(&k->p, k->p.x[l].b, z);
        for (int d = 0; d < k->rank; d++)
            if (k->shape[d] > 1) z[d]--, own1 &= nwc_ieval(&k->p, k->p.x[l].b, z) != j1, z[d]++;
        return !((own || own1) && chred_run(k, k->p.x[l].b));
    }
    if (l < 0 || n1 != 1) return 0;
    int64_t v[2 * NT_MAXDIM + 4] = {0};
    const int ix = k->p.x[l].b;
    const int64_t i0 = nwc_ieval(&k->p, ix, v);
    v[ov] = 1;
    return nwc_ieval(&k->p, ix, v) - i0 == F;   /* (rperm: an output F channels, its group's, lower.c red_perm) */
}

/* chv: a channel reduction over 32 channels (T F = 32: a norm's statistics or backward sums of a channels-last tensor of 32)
   whose operands are read along the channel contiguously (idx(c, s) = I0 + c + s S, I0 and S multiples of 32): 4 lanes a
   position, a lane 8 channels, its operands' 8 values one 4 B (mx4) / 8 B (mx8) / 16 B (bf16) / 32 B (f32) load and their
   scale, decoded in registers, the 8 channels' parameters and output-side values hoisted out of the loop. Before, a lane a
   channel: each value its own byte load, nibble select, scale load and index arithmetic, ~75 instructions an element (mega2's
   GN backward sums 6-7x their floor). The loads (at most 8), their I0 and S; 0: not. NWC_CHV=0: not */
enum { CHV_MAX = 8 };
static int chv_loads(const jprog *p, const kern *k, int *ls, int64_t *I0, int64_t *SS)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_CHV") && !strcmp(getenv("NWC_CHV"), "0");
    if (off || !p || p->backend != BK_GPU || !nwc_cu_chred(p, k)) return 0;
    const int64_t T = prod(k->shape, 0, k->rank), G = k->rperm ? k->rperm : 1, NR = 1 + k->nxo;
    if (getenv("NWC_CHV_WHY")) fprintf(stderr, "chv k s%d: T %lld G %lld NR %lld NS %lld\n", k->out, (long long)T, (long long)G, (long long)NR, (long long)(prod(k->red, 0, k->nred) / G));
    if (T * G != 32 || NR > 4 || prod(k->red, 0, k->nred) / G < 64 * 64) return 0;
    int all[64], na = 0, nv = 0;
    loads_of(k, k->root, all, &na, 64, 0);
    for (int r = 0; r < k->nxo; r++) loads_of(k, k->xr[r], all, &na, 64, 0);
    for (int i = 0; i < na; i++) {
        const xn *x = &k->p.x[all[i]];
        if (x->ty != TY_F) continue;
        const jslot *q = &p->slot[x->a];
        const int dt = (int)q->dt;
        if (!(dt == ST_BF16 || dt == NT_F32 || ((dt == ST_MX8 || dt == ST_MX4) && nwc_slot_bw(q) == 32))) continue;
        int inv;
        const int64_t S = chred_lin(k, x->b, &inv);
        if (!S || inv || S % 32) continue;
        /* (every channel c = o G + f at position 0: I0 + c) */
        int64_t i0 = 0;
        int bad = 0;
        for (int c = 0; c < 32 && !bad; c++) {
            int64_t v[2 * NT_MAXDIM + 4] = {0}, o = c / G;
            for (int d = k->rank - 1; d >= 0; d--) v[d] = o % k->shape[d], o /= k->shape[d];
            chred_vars(k, c % G, v);
            const int64_t ix = nwc_ieval(&k->p, x->b, v);
            if (!c) i0 = ix, bad = ix % 32 != 0;
            else bad = ix != i0 + c;
        }
        if (getenv("NWC_CHV_WHY")) fprintf(stderr, "chv   load s%d dt %d S %lld i0 %lld bad %d\n", x->a, dt, (long long)S, (long long)i0, bad);
        if (bad || nv == CHV_MAX) continue;
        ls[nv] = all[i], I0[nv] = i0, SS[nv] = S, nv++;
    }
    return nv;
}
/* (text with t<e> of a level-1 node and the output variables v<d> (d < rank) suffixed _<u>: the per-channel copies) */
static void chv_ren(sbuf *b, const char *s, const lv *L, int rank, int u)
{
    for (const char *q = s; *q;) {
        const int bnd = q == s || !(isalnum((unsigned char)q[-1]) || q[-1] == '_');
        if (bnd && (*q == 't' || *q == 'v') && isdigit((unsigned char)q[1])) {
            const char *e = q + 1;
            long id = 0;
            while (isdigit((unsigned char)*e)) id = id * 10 + (*e++ - '0');
            if (!(isalnum((unsigned char)*e) || *e == '_') && (*q == 't' ? id < L->k->p.n && L->lvl[id] == 1 : id < rank)) {
                sb(b, "%.*s_%d", (int)(e - q), q, u);
                q = e;
                continue;
            }
            sb(b, "%.*s", (int)(e - q), q);
            q = e;
            continue;
        }
        sb(b, "%c", *q++);
    }
}

/* a block reduction over few outputs and a long domain splits each output over S blocks that add their partial sums
   atomically (into an output the runtime zeroes); sums into f32 / i32 only */
int nwc_cu_split(const jprog *p, const kern *k)
{
    if (nwc_cu_chred(p, k)) {   /* blocks along the reduction, a thread at least 64 positions (a function of the shape alone) */
        /* (chv's blocks too: lower.c sizes the partials from this before the slots' formats are final) */
        const int64_t T = prod(k->shape, 0, k->rank), F = k->rperm ? k->rperm : 1, J = 256 / (T * F), R = prod(k->red, 0, k->nred) / F;
        const int64_t S = R / (J * 64);
        return S < 1 ? 1 : S > 1024 ? 1024 : (int)S;
    }
    if (col_wide(k) && nwc_cu_colred(k)) {   /* (about 512 blocks, a warp at least 64 rows) */
        const int64_t nb = (prod(k->shape, 0, k->rank) + 31) / 32, R = prod(k->red, 0, k->nred);
        if (k->redop != R_SUM || p->slot[k->out].dt != NT_F32 || R >= (1ll << 31)) return 1;
        int64_t S = (512 + nb - 1) / nb;
        if (S > R / (8 * 64)) S = R / (8 * 64);
        if (S * nb > 65535) S = 65535 / nb;
        return S < 1 ? 1 : S > 1024 ? 1024 : (int)S;
    }
    /* (a max into an f32 output splits too, its partials maxed in order by the last block (lower.c gives every f32 split its
       partials: no atomics); before, it stayed one block: megadv's amax over the iBOT head's 67M weights, one block of 256
       threads, 603x its floor and 180 ms of a 1.15 s training step on a 5090) */
    const int mx = k->redop == R_MAX && p->slot[k->out].dt == NT_F32 && !k->nxo;
    if (!nwc_cu_blockred(k) || (k->redop != R_SUM && !mx) || (p->slot[k->out].dt != NT_F32 && p->slot[k->out].dt != NT_I32)) return 1;
    const int64_t total = prod(k->shape, 0, k->rank), red = prod(k->red, 0, k->nred);
    int64_t S = red / (256 * 32);
    const int64_t want = (512 + total - 1) / total;
    if (S > want) S = want;
    if (S * total > 65535) S = 65535 / total;
    return S < 1 ? 1 : (int)S;
}

/* the domain variables of a map's flat index p, 32 bits (f: the variable consecutive threads step along, -1 the last) */
static void unravel_i32(sbuf *b, const kern *k, int64_t total, int f, int ind)
{
    int64_t s = 1;
    if (f >= 0 && k->fastf > 1) {   /* (lower.c cl_fast: fastf of v_f, the others, then v_f's groups) */
        sb(b, "%*sconst int f_ = (int)%s;\n", ind, "", umod("(unsigned)p", k->fastf));
        s = k->fastf;
    } else if (f >= 0) {
        sb(b, "%*sconst int v%d = (int)%s;\n", ind, "", f, umod("(unsigned)p", k->shape[f]));
        s = k->shape[f];
    }
    for (int d = k->rank - 1; d >= 0; d--) {
        if (d == f || k->shape[d] <= 1) continue;
        if (s * k->shape[d] == total) sb(b, "%*sconst int v%d = (int)%s;\n", ind, "", d, udiv("(unsigned)p", s));
        else if (s == 1) sb(b, "%*sconst int v%d = (int)%s;\n", ind, "", d, umod("(unsigned)p", k->shape[d]));
        else sb(b, "%*sconst int v%d = (int)%s;\n", ind, "", d, umod(udiv("(unsigned)p", s), k->shape[d]));
        s *= k->shape[d];
    }
    if (f >= 0 && k->fastf > 1)
        sb(b, "%*sconst int v%d = (int)%s * %d + f_;\n", ind, "", f, s * (k->shape[f] / k->fastf) == total ? udiv("(unsigned)p", s) : umod(udiv("(unsigned)p", s), k->shape[f] / k->fastf), k->fastf);
}
/* does e read the output's place (a variable)? */
static int has_var(const kern *k, int e, int depth)
{
    if (e < 0 || depth > 64) return 0;
    const xn *x = &k->p.x[e];
    if (x->k == X_VAR) return 1;
    if (x->k == X_LOAD || x->k == X_RAND) return has_var(k, x->b, depth + 1);
    return (x->k == X_UN || x->k == X_CAST || x->k == X_QUANT || x->k == X_BIN || x->k == X_SEL ? has_var(k, x->a, depth + 1) : 0) ||
           (x->k == X_BIN || x->k == X_SEL ? has_var(k, x->b, depth + 1) : 0) || (x->k == X_SEL ? has_var(k, x->c, depth + 1) : 0);
}
/* A map that gathers: a large buffer read at places other buffers hold (a window turned and stretched out of a volume, a warp). In
   the output's own order a volume turned about reads a sector of 32 bytes for each byte: its neighbours are wanted a plane later, when
   they have long left the cache. So the threads take the last three axes brick by brick, 32 x 32 rows of 64: what lies together in
   the output lies together in the source, whichever way it is turned. The same elements in another order, nothing else.
   RTX 5060 Ti: bignet's windows made on the card, 1024^3 out of 1032^3 bytes, 157 -> 57 ms (rows of 128: 63, of 32: 54); 768^3 bytes
   gathered along the source's own axes 6.1 -> 8.1 ms, turned the two other ways 81 -> 9.1 and 11.3 -> 7.9 (rows of 256: 8.0, 11.9, 11.0).
   e: the brick's sides (z, y, x). NWC_BRICK=0: not */
int nwc_brick_n;   /* (kernels written so: tests) */
int nwc_cu_brick(const jprog *p, const kern *k, int e[3])
{
    const char *en = getenv("NWC_BRICK");
    if ((en && !strcmp(en, "0")) || k->kind != K_MAP || k->redop != R_NONE || k->dw || k->fast || k->rank < 3 || p->slot[k->out].cl) return 0;
    const int64_t total = prod(k->shape, 0, k->rank);
    if (total < (1 << 20) || total >= (1ll << 31)) return 0;
    for (int a = 0; a < 3; a++) {
        const int64_t d = k->shape[k->rank - 3 + a];
        for (e[a] = a == 2 ? 64 : 32; d % e[a]; e[a] /= 2) {}
        if (d < 64 || e[a] < (a == 2 ? 32 : 8)) return 0;
    }
    int ls[64], n = 0;
    loads_of(k, k->root, ls, &n, 64, 0);
    for (int j = 0; j < k->nxo; j++) loads_of(k, k->xr[j], ls, &n, 64, 0);
    for (int i = 0; i < n; i++) {
        const xn *x = &k->p.x[ls[i]];
        if (p->slot[x->a].numel < (1 << 20)) continue;
        int in[16], m = 0;
        loads_of(k, x->b, in, &m, 16, 0);
        for (int j = 0; j < m; j++)
            if (has_var(k, k->p.x[in[j]].b, 0)) return 1;
    }
    return 0;
}
/* const int TO = the element that step FROM of the bricks is, of an output whose last three axes are d */
static void emit_brick(sbuf *b, const int64_t d[3], const int e[3], const char *from, const char *to, int ind)
{
    const int ex = __builtin_ctz((unsigned)e[2]), ey = __builtin_ctz((unsigned)e[1]), ez = __builtin_ctz((unsigned)e[0]);
    sb(b, "%*sconst unsigned bq_ = (unsigned)%s, bk_ = bq_ >> %d, br_ = %s;\n", ind, "", from, ex + ey + ez, udiv("bk_", d[2] / e[2]));
    sb(b, "%*sconst unsigned bs_ = %s;\n", ind, "", udiv("br_", d[1] / e[1]));
    sb(b, "%*sconst unsigned bx_ = %s << %d | (bq_ & %du), by_ = %s << %d | (bq_ >> %d & %du);\n", ind, "", umod("bk_", d[2] / e[2]), ex, e[2] - 1,
       umod("br_", d[1] / e[1]), ey, ex, e[1] - 1);
    sb(b, "%*sconst int %s = (int)(((bs_ << %d | (bq_ >> %d & %du)) * %s + by_) * %s + bx_);\n", ind, "", to, ez, ex + ey, e[0] - 1, num('u', d[1]), num('u', d[2]));
}
/* an elementwise map unrolled 4 times (emit_cu_kernel; NWC_NO_MAP_UNROLL=1: not) */
int nwc_cu_unrolled(const kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_NO_MAP_UNROLL") && strcmp(getenv("NWC_NO_MAP_UNROLL"), "0");
    const int64_t total = prod(k->shape, 0, k->rank);
    int vo, vi;
    return !off && k->kind == K_MAP && k->redop == R_NONE && !k->dw && total >= (1 << 22) && total < (1ll << 30) && !getenv("NWC_MAP_I64") &&
           !nwc_cu_tmap(k, &vo, &vi);
}

/* an unrolled map whose channels a thread loops over (emit_cu_kernel1; NWC_MAP_CLOOP=0: not): its threads, else 0 */
int64_t nwc_cu_cloop(const kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_MAP_CLOOP") && !strcmp(getenv("NWC_MAP_CLOOP"), "0");
    if (off || !nwc_cu_unrolled(k) || k->rank < 3 || k->shape[1] < 4 || k->shape[1] > 256 || k->shape[1] % 4 || prod(k->shape, 2, k->rank) < 64) return 0;
    if (k->fast && (k->redop == R_NONE || k->fastf)) return 0;   /* (a map with threads along another axis: emit_cu_kernel1's f32) */
    return prod(k->shape, 0, k->rank) / k->shape[1];
}
/* chop: a channel reduction whose outputs lie along two axes and whose summand is the product of a factor on one of them and a
   factor on the other (a 1x1 conv's weight gradient [Co][Ci], sum over the positions of g[co] x[ci]): a thread a TA x TB tile of
   outputs, each position's TA + TB factors made once and their TA TB products summed in registers, the block's 256 / P groups
   (P threads cover the outputs) along the positions. Before (the lane-an-output body), each output made both factors itself, a
   load, a decode and its index arithmetic a factor an output a position: mega2 train 3 256's [16][16] weight gradient was its
   largest kernel, x14 its floor in mx4 (qa01447cd69b8cc2c, 70 ms) and x69 in bf16 mode (q1d40ec3852879ef1, 415 ms). The factors,
   their axes, the tile; 0: not. Job 1424 (vast 5060 Ti, own SASS): mega2 train 3 256 a4 step 541 -> 489 ms (-9.6%; the kernel 61.0 ->
   8.1 ms, x1.6), q3 1507 -> 1159 ms (-23%; 367 -> 19.3 ms, x3.2). NWC_CHOP=0: not; NWC_CHOP_T: the tile's side (8; 1, 2, 4 or 8; at most 16 outputs a thread
   unless a warp holds whole groups, 64 then). Job 1433 (vast 5060 Ti): 8x8 against 4x4, the kernel a4 8.1 -> 6.2 ms (x1.2), q3 18.4 -> 7.1 ms (x1.2) */
typedef struct { int fa, fb, da, db, ta, tb; } chop_t;
int nwc_chop_n;   /* (kernels emitted so: mx_test chop) */
static void mark_reach(const kern *k, int e, char *u);
static int chop_uses(const kern *k, int e, int d)
{
    char *u = calloc((size_t)k->p.n + 1, 1);
    mark_reach(k, e, u);
    int r = 0;
    for (int i = 0; i < k->p.n && !r; i++) r = u[i] && k->p.x[i].k == X_VAR && k->p.x[i].a == d;
    free(u);
    return r;
}
static int chop_of(const jprog *p, const kern *k, chop_t *c)
{
    const char *e = getenv("NWC_CHOP");
    if ((e && !strcmp(e, "0")) || !p || p->backend != BK_GPU || k->redop != R_SUM || k->nxo || k->rperm) return 0;
    const xn *x = &k->p.x[k->root];
    if (x->k != X_BIN || x->op != B_MUL || x->ty != TY_F) return 0;
    int ax[2], n = 0;
    for (int d = 0; d < k->rank; d++)
        if (k->shape[d] > 1) {
            if (n == 2) return 0;
            ax[n++] = d;
        }
    if (n != 2) return 0;
    int fa = x->a, fb = x->b;
    const int a0 = chop_uses(k, fa, ax[0]), a1 = chop_uses(k, fa, ax[1]), b0 = chop_uses(k, fb, ax[0]), b1 = chop_uses(k, fb, ax[1]);
    if (a0 && !a1 && !b0 && b1) c->da = ax[0], c->db = ax[1];
    else if (!a0 && a1 && b0 && !b1) c->da = ax[1], c->db = ax[0];
    else return 0;
    c->fa = fa, c->fb = fb;
    const char *te = getenv("NWC_CHOP_T");
    const int T0 = te ? atoi(te) : 8;
    if (T0 != 1 && T0 != 2 && T0 != 4 && T0 != 8) return 0;
    const int64_t NA = k->shape[c->da], NB = k->shape[c->db];
    c->ta = T0, c->tb = T0;
    while (c->ta > 1 && NA % c->ta) c->ta /= 2;
    while (c->tb > 1 && NB % c->tb) c->tb /= 2;
    /* (64 outputs a thread where a warp holds whole groups - P <= 32: its sums across them by shuffles, a warp's into shared
       memory; else 16, every group's there) */
    while (c->ta * c->tb > 64) c->ta > c->tb ? (c->ta /= 2) : (c->tb /= 2);
    const char *we = getenv("NWC_CHOP_WV");
    while (c->ta * c->tb > 16 && (NA / c->ta * (NB / c->tb) > 32 || (we && !strcmp(we, "0")))) c->ta > c->tb ? (c->ta /= 2) : (c->tb /= 2);
    const int64_t P = NA / c->ta * (NB / c->tb), T = NA * NB;
    if (P < 1 || P > 256 || 256 % P || T > 256 || c->ta * c->tb < 2) return 0;
    if (getenv("NWC_CHOP_LOG")) fprintf(stderr, "chop: s%d: [%lld][%lld], tiles %d x %d, %lld positions\n", k->out, (long long)NA, (long long)NB, c->ta, c->tb, (long long)prod(k->red, 0, k->nred));
    return 1;
}
/* chop's body: the block's sums of an output in sh[0][o], o < T (0 above: the lane-an-output body's sum of sh[0][j T + o] over j) */
static void emit_chop(sbuf *b, const kern *k, const chop_t *c, int64_t R, int cfast)
{
    const int64_t NA = k->shape[c->da], NB = k->shape[c->db], T = prod(k->shape, 0, k->rank), NBT = NB / c->tb, P = NA / c->ta * NBT,
                  NG = 256 / P, SA = prod(k->shape, c->da + 1, k->rank), SB = prod(k->shape, c->db + 1, k->rank);
    const char *we = getenv("NWC_CHOP_WV");
    const int ta = c->ta, tb = c->tb, wv = P <= 32 && ta * tb > 16 && !(we && !strcmp(we, "0"));   /* (wv: the groups of a warp summed by shuffles,
       where the tile is too big for every group's sums in shared memory - with 4x4 that was 2.5% slower; NWC_CHOP_WV=0: not) */
    sb(b, "    __shared__ float shp[%lld][%lld];\n", wv ? 8ll : (long long)NG, (long long)T);
    sb(b, "    {\n        const int g = (int)threadIdx.x / %lld, tt = (int)threadIdx.x %% %lld, ca = tt / %lld * %d, cb = tt %% %lld * %d;\n", (long long)P,
       (long long)P, (long long)NBT, ta, (long long)NBT, tb);
    for (int i = 0; i < ta; i++)
        for (int j = 0; j < tb; j++) sb(b, "        float c%d_%d = 0;\n", i, j);
    sb(b, "        for (int64_t s = (int64_t)blockIdx.x * %lld + g; s < %s; s += (int64_t)%lld * gridDim.x) {\n            const int64_t q = s;\n",
       (long long)NG, num('l', R), (long long)NG);
    unravel_vars(b, k, k->rank, k->rank + k->nred, k->red, "q", 12);
    fast_on = cfast;
    for (int side = 0; side < 2; side++) {
        const int n = side ? tb : ta, f = side ? c->fb : c->fa, d = side ? c->db : c->da;
        for (int i = 0; i < n; i++) {
            sb(b, "            float %c%d;\n            {\n                const int64_t v%d = %s + %d;\n", side ? 'y' : 'x', i, d, side ? "cb" : "ca", i);
            emit_sub(b, k, f, 16);
            sb(b, "                %c%d = t%d;\n            }\n", side ? 'y' : 'x', i, f);
        }
    }
    fast_on = 0;
    for (int i = 0; i < ta; i++)
        for (int j = 0; j < tb; j++) sb(b, "            c%d_%d += x%d * y%d;\n", i, j, i, j);
    sb(b, "        }\n");
    if (wv) {
        for (int i = 0; i < ta; i++)
            for (int j = 0; j < tb; j++)
                for (int64_t m = P; m < 32; m *= 2) sb(b, "        c%d_%d += __shfl_xor_sync(0xffffffffu, c%d_%d, %lld);\n", i, j, i, j, (long long)m);
        sb(b, "        if (((int)threadIdx.x & 31) < %lld) {\n", (long long)P);
    }
    for (int i = 0; i < ta; i++)
        for (int j = 0; j < tb; j++)
            sb(b, "        shp[%s][(ca + %d) * %lld + (cb + %d) * %lld] = c%d_%d;\n", wv ? "threadIdx.x >> 5" : "g", i, (long long)SA, j, (long long)SB, i, j);
    if (wv) sb(b, "        }\n");
    sb(b, "    }\n    __syncthreads();\n    {\n        float a = 0;\n        if ((int)threadIdx.x < %lld)\n", (long long)T);
    sb(b, "            for (int i = 0; i < %lld; i++) a += shp[i][threadIdx.x];\n        sh[0][threadIdx.x] = a;\n    }\n", wv ? 8ll : (long long)NG);
}
static void emit_cu_kernel1(sbuf *b, const jprog *p, int ki);
/* chv_loads' body (see there): its sums into sh[r][w TF + c] (w the warp, TF = 32), as the lane-a-channel body leaves them */
static void emit_chv(sbuf *b, const jprog *p, const kern *k, lv *L, int NR, const int *roots, const char *aty, const char *ini, int sum,
                     int64_t NS, int nv, const int *vl, const int64_t *I0, const int64_t *SS)
{
    const int rank = k->rank;
    sb(b, "    const int c0 = ((int)threadIdx.x & 3) * 8, jj = (int)threadIdx.x >> 2;\n");
    for (int r = 0; r < NR; r++)
        for (int u = 0; u < 8; u++) sb(b, "    %s a%d_%d = %s;\n", aty, r, u, ini);
    /* the 8 channels' output-side values (level 1) */
    for (int u = 0; u < 8; u++) {
        sbuf t = {0};
        char fl[32];
        snprintf(fl, sizeof fl, "pc%d", u);
        sb(&t, "    const int64_t pc%d = (int64_t)((c0 + %d) / G);\n", u, u);
        unravel_vars(&t, k, 0, rank, k->shape, fl, 4);
        emit_level(&t, L, 1, 4);
        chv_ren(b, t.s, L, rank, u);
        free(t.s);
    }
    /* a channel's parameters (a load at level 2 the same at every position, lv in the other body): once a channel */
    int hl[CHV_MAX], nh = 0;
    {
        int ls[64], nl = 0;
        loads_of(k, k->root, ls, &nl, 64, 0);
        for (int r = 1; r < NR; r++) loads_of(k, roots[r], ls, &nl, 64, 0);
        for (int i = 0; i < nl && nv + nh < CHV_MAX; i++) {
            const xn *x = &k->p.x[ls[i]];
            int inv;
            if (L->lvl[ls[i]] != 2 || x->ty != TY_F || chred_lin(k, x->b, &inv) || !inv) continue;
            for (int u = 0; u < 8; u++) {
                sbuf t = {0}, lt = {0};
                sb(&t, "    float hv%d_%d;\n    {\n        const int64_t pc = (int64_t)((c0 + %d) / G), q = (c0 + %d) %% G;\n", nh, u, u, u);
                unravel_vars(&t, k, 0, rank, k->shape, "pc", 8);
                if (k->rperm) sb(&t, "        const int64_t qp = (int64_t)%s * %s + (int64_t)%s;\n", umod("(unsigned)q", k->rperm),
                                 num('l', k->red[0] / k->rperm), udiv("(unsigned)q", k->rperm));
                unravel_vars(&t, k, rank, rank + k->nred, k->red, k->rperm ? "qp" : "q", 8);
                char *s = nwc_cu_sub(k, x->b, 8);
                load(&lt, p, x->a, x->b);
                sb(&t, "%s        hv%d_%d = %s;\n    }\n", s, nh, u, lt.s);
                free(s), free(lt.s);
                sb(b, "%s", t.s);
                free(t.s);
            }
            hl[nh++] = ls[i];
        }
    }
    sb(b, "    const int64_t st = (int64_t)64 * gridDim.x;\n");
    sb(b, "    for (int64_t s = (int64_t)blockIdx.x * 64 + jj; s < %s; s += st) {\n", num('l', NS));
    static _Thread_local char xt[CHV_MAX][96];
    for (int j = 0; j < nv; j++) {
        const xn *x = &k->p.x[vl[j]];
        const jslot *q = &p->slot[x->a];
        const int dt = (int)q->dt;
        sb(b, "        const int64_t ci%d = %s + s * %s + c0;\n", j, num('l', I0[j]), num('l', SS[j]));
        if (dt == ST_MX4) sb(b, "        const uint32_t cw%d = __ldg((const uint32_t *)(b%d + (ci%d >> 1)));\n", j, x->a, j);
        else if (dt == ST_MX8) sb(b, "        const uint2 cw%d = __ldg((const uint2 *)(b%d + ci%d));\n", j, x->a, j);
        else if (dt == ST_BF16) sb(b, "        const uint4 cw%d = __ldg((const uint4 *)(b%d + ci%d));\n", j, x->a, j);
        else sb(b, "        const float4 cw%d_0 = __ldg((const float4 *)(b%d + ci%d)), cw%d_1 = __ldg((const float4 *)(b%d + ci%d) + 1);\n", j, x->a, j, j, x->a, j);
        if (dt == ST_MX4 || dt == ST_MX8) sb(b, "        const float cz%d = nwc_mx_scale(b%d[%s + (ci%d >> 5)]);\n", j, x->a, num('l', nwc_slot_so(q)), j);
    }
    for (int u = 0; u < 8; u++) {
        for (int j = 0; j < nv; j++) {
            const int dt = (int)p->slot[k->p.x[vl[j]].a].dt;
            if (dt == ST_MX4) snprintf(xt[j], sizeof xt[j], "(nwc_e2m1_dec(cw%d >> %d & 15u) * cz%d)", j, 4 * u, j);
            else if (dt == ST_MX8) snprintf(xt[j], sizeof xt[j], "(nwc_dec_e4m3(cw%d.%c >> %d & 255u) * cz%d)", j, u < 4 ? 'x' : 'y', 8 * (u % 4), j);
            else if (dt == ST_BF16) snprintf(xt[j], sizeof xt[j], "__uint_as_float(cw%d.%c %s)", j, "xyzw"[u / 2], u % 2 ? "& 0xffff0000u" : "<< 16");
            else snprintf(xt[j], sizeof xt[j], "cw%d_%d.%c", j, u / 4, "xyzw"[u % 4]);
            xov_n[j] = vl[j], xov_t[j] = xt[j];
        }
        for (int h = 0; h < nh; h++) {
            snprintf(xt[nv + h], sizeof xt[nv + h], "hv%d_%d", h, u);
            xov_n[nv + h] = hl[h], xov_t[nv + h] = xt[nv + h];
        }
        sbuf t = {0};
        sb(&t, "        {\n            const int64_t q = s * G + (c0 + %d) %% G;\n", u);
        if (k->rperm) sb(&t, "            const int64_t qp = (int64_t)%s * %s + (int64_t)%s;\n", umod("(unsigned)q", k->rperm), num('l', k->red[0] / k->rperm),
                         udiv("(unsigned)q", k->rperm));
        unravel_vars(&t, k, rank, rank + k->nred, k->red, k->rperm ? "qp" : "q", 12);
        xov_c = nv + nh, fast_on = !(getenv("NWC_CHRED_FAST") && !strcmp(getenv("NWC_CHRED_FAST"), "0"));
        emit_level(&t, L, 2, 12);
        xov_c = 0, fast_on = 0;
        for (int r = 0; r < NR; r++)
            if (sum) sb(&t, "            a%d_%d += t%d;\n", r, u, roots[r]);
            else sb(&t, "            a%d_%d = t%d > a%d_%d ? t%d : a%d_%d;\n", r, u, roots[r], r, u, roots[r], r, u);
        sb(&t, "        }\n");
        chv_ren(b, t.s, L, rank, u);
        free(t.s);
    }
    sb(b, "    }\n");
    /* the warp's 8 positions of each channel (lanes c0 / 8 + 4 i) in a fixed order, then lanes 0-3 its row of the 32 */
    for (int r = 0; r < NR; r++)
        for (int u = 0; u < 8; u++)
            for (int m = 4; m < 32; m *= 2)
                if (sum) sb(b, "    a%d_%d += __shfl_xor_sync(0xffffffffu, a%d_%d, %d);\n", r, u, r, u, m);
                else sb(b, "    { const %s w = __shfl_xor_sync(0xffffffffu, a%d_%d, %d); a%d_%d = w > a%d_%d ? w : a%d_%d; }\n", aty, r, u, m, r, u, r, u, r, u);
    sb(b, "    if (((int)threadIdx.x & 31) < 4) {\n");
    for (int r = 0; r < NR; r++)
        for (int u = 0; u < 8; u++) sb(b, "        sh[%d][((int)threadIdx.x >> 5) * 32 + c0 + %d] = a%d_%d;\n", r, u, r, u);
    sb(b, "    }\n");
}
static void emit_cu_map(sbuf *b, const jprog *p, int ki, int ns, const int *sl);
/* a fused kernel (kern hm): the leader's text, its buffers chosen by blockIdx.y among the members' (parameters h<m>_<o>) */
/* a scatter of many sources into at most 1,024 targets (an embedding table's gradient): a block adds its sources up in shared
   memory and the card's once a target. Every source did two 64-bit atomics on the card's memory, all on a few addresses: 8 M
   sources 88 times their bytes' time. The blocks, 8192 sources each (32,768 at most: emit_scatter_sh's pieces), or 0: not.
   NWC_SCATTER_SHARED=0: never */
int nwc_scatter_sh(const jprog *p, const kern *k)
{
    const char *e = getenv("NWC_SCATTER_SHARED");
    if (k->kind != K_SCATTER || !k->part || k->sn || k->hm > 1 || p->slot[k->out].numel > 1024 || (e && !strcmp(e, "0"))) return 0;
    const int64_t n = prod(k->shape, 0, k->rank), g = (n + 8191) / 8192;
    return n >= 1 << 18 && n >= 64 * p->slot[k->out].numel && g <= 65535 ? (int)g : 0;
}
/* |v|'s 24 bits at their place in the 128-bit sum (64 of them fraction): at most three of its eight 16-bit pieces, each added
   with v's sign to an int of the block's; 32,768 such adds fit one. Bits under 2^-64 are dropped; 2^62 and up, or not finite:
   the float beside the sum, as without */
static void emit_scatter_sh(sbuf *b, const jprog *p, const kern *k)
{
    sb(b, "        if (t%d >= 0 && t%d < %s) {\n", k->aux, k->aux, num('l', p->slot[k->out].numel));
    sb(b, "            const float v_ = t%d;\n            const int i_ = (int)t%d;\n", k->root, k->aux);
    sb(b, "            if (fabsf(v_) < 0x1p62f) {\n"
          "                const unsigned u_ = __float_as_uint(v_), e_ = u_ >> 23 & 255;\n"
          "                unsigned m_ = e_ ? (u_ & 0x7fffffu) | 0x800000u : 0u;\n"
          "                int s_ = (int)e_ - 86;\n"
          "                if (s_ < 0) m_ = s_ > -24 ? m_ >> -s_ : 0u, s_ = 0;\n"
          "                const unsigned long long x_ = (unsigned long long)m_ << (s_ & 15);\n"
          "                const int a_ = (int)(x_ & 0xffff), b_ = (int)(x_ >> 16 & 0xffff), c_ = (int)(x_ >> 32), n_ = (int)u_ >> 31;\n"
          "                int *const h_ = sh_ + 8 * i_ + (s_ >> 4);\n"
          "                if (a_) atomicAdd(h_, (a_ ^ n_) - n_);\n"
          "                if (b_) atomicAdd(h_ + 1, (b_ ^ n_) - n_);\n"
          "                if (c_) atomicAdd(h_ + 2, (c_ ^ n_) - n_);\n");
    sb(b, "            } else atomicAdd((float *)((unsigned long long *)b%d + 3 * i_ + 2), v_);\n        }\n", k->part - 1);
}
static void emit_scatter_sh_end(sbuf *b, const jprog *p, const kern *k)
{
    sb(b, "    __syncthreads();\n    for (int i = threadIdx.x; i < %d; i += blockDim.x) {\n", (int)p->slot[k->out].numel);
    sb(b, "        long long c = 0;\n        unsigned long long w[2] = {0, 0};\n"
          "        for (int j = 0; j < 8; j++) c += sh_[8 * i + j], w[j >> 2] |= (unsigned long long)(c & 0xffff) << 16 * (j & 3), c >>= 16;\n"
          "        if (!(w[0] | w[1])) continue;\n");
    sb(b, "        unsigned long long *const q = (unsigned long long *)b%d + 3 * i;\n"
          "        const unsigned long long o = atomicAdd(q, w[0]);\n"
          "        atomicAdd(q + 1, w[1] + (o + w[0] < o ? 1ull : 0ull));\n    }\n", k->part - 1);
}

static void emit_cu_kernel(sbuf *b, const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
    const size_t at = b->n;
    if (k->hm <= 1) {
        emit_cu_kernel1(b, p, ki);
        srseed_hoist(b, at);
        return;
    }
    /* the program with this kernel unfused: a copy of all the kernels (the emitter reads others than k[ki]: a pointer to
       a lone copy, &one - ki, made those reads land on the stack, and a fused kernel's text name another's buffer, b4223
       undeclared in fiber's) */
    kern *kk = malloc(sizeof *kk * (size_t)p->nk);
    if (!kk) nwc_fail("out of memory");
    memcpy(kk, p->k, sizeof *kk * (size_t)p->nk);
    kk[ki].hm = 0;
    jprog q = *p;
    q.k = kk;
    sbuf t = {0};
    emit_cu_kernel1(&t, &q, ki);
    free(kk);
    const char *body = strstr(t.s, ") {\n");
    if (!body) nwc_fail("hfuse: no kernel body");
    const int no = k->hsl[-1];
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) k%d(", ki);
    for (int m = 0; m < k->hm; m++)
        for (int o = 0; o < no; o++) sb(b, "%s%s *h%d_%d", m || o ? ", " : "", ctype(p->slot[k->hsl[o]].dt), m, o);
    sb(b, ") {\n    const int hy = blockIdx.y;\n");
    for (int o = 0; o < no; o++) {
        sb(b, "    %s *const b%d = ", ctype(p->slot[k->hsl[o]].dt), k->hsl[o]);
        for (int m = 1; m < k->hm; m++) sb(b, "hy == %d ? h%d_%d : ", m, m, o);
        sb(b, "h0_%d;\n", o);
    }
    sb(b, "%s", body + 4);
    free(t.s);
    srseed_hoist(b, at);
}
char *nwc_emit_cu_one(const jprog *p, int ki)
{
    sbuf b = {0};
    sb(&b, "%s", "");
    emit_cu_kernel(&b, p, ki);
    return b.s;
}

static int lift_eq(void)   /* (NWC_LIFT_EQ=1: a slot of 2^31 elements lifted too - job 925, RTX PRO 6000 P512: no change) */
{
    static int on = -1;
    if (on < 0) on = getenv("NWC_LIFT_EQ") && !strcmp(getenv("NWC_LIFT_EQ"), "1");
    return on;
}
/* a GPU map's sizes as its arguments (lift_on) unless an index could pass 2^31 (the fast divisions' range); NWC_NO_LIFT=1: never */
static int lift_ok(const jprog *p, const kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_NO_LIFT") && strcmp(getenv("NWC_NO_LIFT"), "0");
    if (off || prod(k->shape, 0, k->rank) >= (1ll << 31) || prod(k->red, 0, k->nred) >= (1ll << 31)) return 0;
    /* stencils keep their shapes: a depthwise conv's weight gradient (emit_dw) and a reduction over a small window (a
       depthwise conv or a pool as a map) do index arithmetic an element that literals fold (mednext: 25-40% slower each,
       16% of its step, lifted) */
    if (k->dw || (k->redop != R_NONE && prod(k->red, 0, k->nred) <= 64)) return 0;
    int sl[NWC_KSLOTS];
    const int ns = kslots(p, k, sl);
    for (int i = 0; i < ns; i++)
        if (p->slot[sl[i]].numel > (1ll << 31) || (p->slot[sl[i]].numel == (1ll << 31) && !lift_eq())) return 0;   /* (2^31 exactly: its last index 2^31 - 1 still fits - mega2 P512's
                                                                level-0 16-channel tensors, their GroupNorm sums 64-bit, x9 their floor) */
    return 1;
}
static void emit_cu_kernel1(sbuf *b, const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
    if (k->kind == K_CONV || k->kind == K_CONVW) {
        char *s = nwc_emit_cu_conv(p, ki, nullptr);
        sb(b, "%s", s);
        free(s);
        return;
    }
    if (k->kind == K_QST) {
        const int lift0 = lift_on;
        lift_on = lift_ok(p, k);
        emit_qst(b, p, ki, 1);
        lift_on = lift0;
        return;
    }
    if (k->kind == K_ATTN) {
        if (nwc_attn_tc(k) || nwc_attn_simt(k)) {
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
    const int lift0 = lift_on;
    lift_on = lift_ok(p, k);
    emit_cu_map(b, p, ki, ns, sl);
    lift_on = lift0;
}
static void emit_cu_map(sbuf *b, const jprog *p, int ki, int ns, const int *sl)
{
    const kern *k = &p->k[ki];
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) k%d(", ki);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n");
    const char *gtid = "(int64_t)blockIdx.x * blockDim.x + threadIdx.x", *gstride = "(int64_t)gridDim.x * blockDim.x";
    if (k->kind == K_MX4) {
        sb(b, "    for (int64_t q = %s; q < %s; q += %s) nwc_mx4(b%d + 32 * q, b%d + 32 * q);\n}\n", gtid,
           num('l', p->slot[k->out].numel / 32), gstride, k->aux, k->out);
        return;
    }
    if (k->dw) {
        emit_dw(b, p, ki);
        return;
    }
    int tvo, tvi;
    if (nwc_cu_tmap(k, &tvo, &tvi)) {
        emit_tmap(b, p, k, tvo, tvi);
        return;
    }
    lv L;
    lv_init(&L, k);
    const int br = nwc_cu_blockred(k), wr = nwc_cu_warpred(k), cr = nwc_cu_colred(k);
    /* levels: 0 entry, 1 the output element, 2.. reduction axes (thread loops) or 2 the strided reduction (block, warp) */
    for (int d = 0; d < k->rank; d++) L.varlvl[d] = 1;
    int nl = 2;
    for (int r = 0; r < k->nred; r++) L.varlvl[k->rank + r] = br || wr || cr ? 2 : k->red[r] > 1 ? nl++ : 1;
    lv_place(&L);
    const xty rty = k->p.x[k->root].ty;
    const char *aty = rty == TY_F ? "float" : "int64_t";
    const int64_t total = prod(k->shape, 0, k->rank);
    emit_level(b, &L, 0, 4);
    const int shs = nwc_scatter_sh(p, k);
    if (shs) sb(b, "    __shared__ int sh_[%d];\n    for (int i = threadIdx.x; i < %d; i += blockDim.x) sh_[i] = 0;\n    __syncthreads();\n", 8 * (int)p->slot[k->out].numel, 8 * (int)p->slot[k->out].numel);
    if (br && nwc_cu_chred(p, k)) {   /* (nwc_cu_chred: a block all T outputs, J positions a step; lower.c redfuse: NR values, outputs) */
        const int S = nwc_cu_split(p, k), part = S > 1 && k->part, NR = 1 + k->nxo;
        const int64_t R = prod(k->red, 0, k->nred);
        const char *cmb = k->redop == R_SUM ? "a += u;" : "a = u > a ? u : a;", *ini = k->redop == R_SUM ? "0" : "-0x1.fffffep127f";
        int roots[9], outs[9];
        roots[0] = k->root, outs[0] = k->out;
        for (int r = 1; r < NR; r++) roots[r] = k->xr[r - 1], outs[r] = k->xo[r - 1];
        sb(b, "    __shared__ %s sh[%d][256];\n", aty, NR);
        const int64_t F = k->rperm ? k->rperm : 1;   /* (rperm: an output's F channels, adjacent; position s, channel f is q = s F + f) */
        sb(b, "    const int T = %s, G = %s, TF = T * G, J = 256 / TF, o = (int)threadIdx.x %% TF / G, f = (int)threadIdx.x %% G, j = (int)threadIdx.x / TF;\n",
           num('i', total), num('i', F));
        int cvl[CHV_MAX];
        int64_t cI0[CHV_MAX], cS[CHV_MAX];
        const int ncv = chv_loads(p, k, cvl, cI0, cS);
        chop_t chp;
        if (ncv) emit_chv(b, p, k, &L, NR, roots, aty, ini, k->redop == R_SUM, R / F, ncv, cvl, cI0, cS);
        else if (chop_of(p, k, &chp)) {
            const char *cfe = getenv("NWC_CHRED_FAST");
            emit_chop(b, k, &chp, R, !(cfe && !strcmp(cfe, "0")));
            nwc_chop_n++;
        } else {
        for (int r = 0; r < NR; r++) sb(b, "    %s acc%d = %s;\n", aty, r, ini);
        sb(b, "    if (j < J) {\n        const int64_t p = o;\n");
        unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
        emit_level(b, &L, 1, 8);
        /* loads at an index affine in the position: their offset at s = 0 once, then lb + s S, not the variables unravelled
           from q each time (the reduction's index arithmetic; NWC_CHRED_LIN=0: not) */
        int nlin = 0;
        /* (the summands in fast math: a norm's backward sums of a recomputed activation's gradient, exp and the sigmoid most of
           the instructions; NWC_CHRED_FAST=0: exact) */
        const char *cfe = getenv("NWC_CHRED_FAST");
        const int cfast = !(cfe && !strcmp(cfe, "0"));
        static _Thread_local char lint[8][160];
        {
            const char *le = getenv("NWC_CHRED_LIN");
            int ls[64], nl = 0;
            if (!(le && !strcmp(le, "0"))) loads_of(k, k->root, ls, &nl, 64, 0);
            for (int r = 1; r < NR; r++) loads_of(k, roots[r], ls, &nl, 64, 0);
            for (int i = 0; i < nl && nlin < 8; i++) {   /* (lin: 8 at most) */
                const xn *x = &k->p.x[ls[i]];
                if (L.lvl[ls[i]] != 2 || x->ty != TY_F) continue;
                int inv;
                const int64_t S = chred_lin(k, x->b, &inv);
                if (!S && !inv) continue;
                /* (32-bit where the slot and the steps fit: 64-bit products cost the loop more than the unravelling saved) */
                const int w32 = (p->slot[x->a].numel < (1ll << 31) || (p->slot[x->a].numel == (1ll << 31) && lift_eq())) && (R / F + 1) * (S < 0 ? -S : S) < (1ll << 31);
                sb(b, "        %s lb%d;\n        {\n            const int64_t q = f;\n", w32 ? "int" : "int64_t", nlin);
                if (k->rperm) sb(b, "            const int64_t qp = (int64_t)%s * %s + (int64_t)%s;\n", umod("(unsigned)q", k->rperm), num('l', k->red[0] / k->rperm),
                                 udiv("(unsigned)q", k->rperm));
                unravel_vars(b, k, k->rank, k->rank + k->nred, k->red, k->rperm ? "qp" : "q", 12);
                char *t = nwc_cu_sub(k, x->b, 12);
                sb(b, "%s            lb%d = (%s)t%d;\n        }\n", t, nlin, w32 ? "int" : "int64_t", x->b);
                free(t);
                if (inv) {   /* (the same element every step, a channel's parameter: loaded once) */
                    sbuf lt = {0};
                    load(&lt, p, x->a, x->b);
                    char ti[24], *h;
                    snprintf(ti, sizeof ti, "t%d", x->b);
                    h = strstr(lt.s, ti);
                    if (h) sb(b, "        const float lv%d = %.*slb%d%s;\n", nlin, (int)(h - lt.s), lt.s, nlin, h + strlen(ti));
                    free(lt.s);
                    if (!h) continue;
                    snprintf(lint[nlin], sizeof lint[nlin], "lv%d", nlin);
                    xov_n[nlin] = ls[i], xov_t[nlin] = lint[nlin], nlin++;
                    continue;
                }
                sbuf lt = {0};
                load(&lt, p, x->a, x->b);
                char ti[24], *h;
                snprintf(ti, sizeof ti, "t%d,", x->b);
                if (!(h = strstr(lt.s, ti))) snprintf(ti, sizeof ti, "t%d]", x->b), h = strstr(lt.s, ti);
                if (!h) snprintf(ti, sizeof ti, "t%d)", x->b), h = strstr(lt.s, ti);
                if (!h) { free(lt.s); continue; }
                snprintf(lint[nlin], sizeof lint[nlin], w32 ? "%.*s(lb%d + (int)s * %s)%s" : "%.*s(lb%d + s * %s)%s", (int)(h - lt.s), lt.s, nlin, num(w32 ? 'i' : 'l', S), h + strlen(ti) - 1);
                free(lt.s);
                xov_n[nlin] = ls[i], xov_t[nlin] = lint[nlin], nlin++;
            }
        }
        /* (4 positions a trip, each in its own scope, in order: their loads in flight together; the same sums as one at a time) */
        sb(b, "        const int64_t st = (int64_t)J * gridDim.x, se = %s;\n        int64_t s0 = (int64_t)blockIdx.x * J + j;\n", num('l', R / F));
        for (int pass = 0; pass < 2; pass++) {
            const int U = pass ? 1 : 4;
            sb(b, "        for (; s0 + %d * st < se; s0 += %d * st) {\n", U - 1, U);
            for (int u = 0; u < U; u++) {
                sb(b, "          {\n            const int64_t s = s0 + %d * st, q = s * G + f;\n", u);
                if (k->rperm) sb(b, "            const int64_t qp = (int64_t)%s * %s + (int64_t)%s;\n", umod("(unsigned)q", k->rperm), num('l', k->red[0] / k->rperm),
                                 udiv("(unsigned)q", k->rperm));   /* (lower.c red_perm) */
                unravel_vars(b, k, k->rank, k->rank + k->nred, k->red, k->rperm ? "qp" : "q", 12);
                xov_c = nlin, fast_on = cfast;
                emit_level(b, &L, 2, 12);
                xov_c = 0, fast_on = 0;
                for (int r = 0; r < NR; r++)
                    if (k->redop == R_SUM) sb(b, "            acc%d += t%d;\n", r, roots[r]);
                    else sb(b, "            acc%d = t%d > acc%d ? t%d : acc%d;\n", r, roots[r], r, roots[r], r);
                sb(b, "          }\n");
            }
            sb(b, "        }\n");
        }
        sb(b, "    }\n");
        for (int r = 0; r < NR; r++) sb(b, "    sh[%d][threadIdx.x] = acc%d;\n", r, r);
        }
        sb(b, "    __syncthreads();\n");
        /* the block's J G sums of an output in order, then (split) its row of partials and the last block's sum of the rows */
        sb(b, "    if ((int)threadIdx.x < T) {\n        const int64_t p = threadIdx.x;\n");
        unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
        for (int r = 0; r < NR; r++) {
            sb(b, "        {\n            %s a = sh[%d][threadIdx.x * G];\n", aty, r);
            sb(b, "            for (int i = 1; i < J * G; i++) { const %s u = sh[%d][i / G * TF + threadIdx.x * G + i %% G]; %s }\n", aty, r, cmb);
            if (part) sb(b, "            ((volatile float *)b%d)[T + ((int64_t)%d * T + threadIdx.x) * gridDim.x + blockIdx.x] = a;\n", k->part - 1, r);
            else sb(b, "            b%d[", outs[r]), out_index(b, k), sb(b, "] = %sa%s;\n", stcast(p->slot[outs[r]].dt), stend(p->slot[outs[r]].dt));
            sb(b, "        }\n");
        }
        sb(b, "    }\n");
        if (!part) {
            sb(b, "}\n");
            lv_free(&L);
            return;
        }
        const int ps = k->part - 1;   /* (lower.c: counters [T] (the first one used), then the partials [NR][T][S]) */
        sb(b, "    __shared__ int last;\n    __threadfence();\n    __syncthreads();\n");
        sb(b, "    if (threadIdx.x == 0) last = atomicAdd((unsigned *)&b%d[0], 1u) == gridDim.x - 1;\n    __syncthreads();\n", ps);
        sb(b, "    if (!last) return;\n    __threadfence();\n");
        /* output o's S partials: thread (o, j) rows j, j + J, .., then the J of them in order */
        sb(b, "    {\n        const int fo = (int)threadIdx.x %% T, fj = (int)threadIdx.x / T, FJ = 256 / T;\n");
        for (int r = 0; r < NR; r++) {
            sb(b, "        {\n            %s a = %s;\n", aty, ini);
            sb(b, "            if (fj < FJ)\n                for (int i = fj; i < (int)gridDim.x; i += FJ) { const %s u = ((volatile float *)b%d)[T + ((int64_t)%d * T + fo) * gridDim.x + i]; %s }\n",
               aty, ps, r, cmb);
            sb(b, "            sh[%d][threadIdx.x] = a;\n        }\n", r);
        }
        sb(b, "    }\n    __syncthreads();\n");
        sb(b, "    if ((int)threadIdx.x < T) {\n        const int64_t p = threadIdx.x;\n");
        unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
        for (int r = 0; r < NR; r++) {
            sb(b, "        {\n            %s a = sh[%d][threadIdx.x];\n", aty, r);
            sb(b, "            for (int i = 1; i < 256 / T; i++) { const %s u = sh[%d][i * T + threadIdx.x]; %s }\n", aty, r, cmb);
            sb(b, "            b%d[", outs[r]), out_index(b, k), sb(b, "] = %sa%s;\n        }\n", stcast(p->slot[outs[r]].dt), stend(p->slot[outs[r]].dt));
        }
        sb(b, "    }\n}\n");
        lv_free(&L);
        return;
    }
    if (br) {
        /* (lower.c redfuse: NR sums of the same domain, outputs out and xo[]: each its accumulator, its tree, its partials) */
        const int NR = 1 + k->nxo;
        sb(b, "    __shared__ %s sh[%d][256];\n", aty, NR);
        const int S = nwc_cu_split(p, k);
        if (S > 1) sb(b, "    for (int64_t p = (int64_t)%s, part = (int64_t)%s; p < %s; p += %s) {\n", udiv("blockIdx.x", S), umod("blockIdx.x", S),
                      num('l', total), num('l', total));
        else sb(b, "    for (int64_t p = blockIdx.x, part = 0; p < %s; p += gridDim.x) {\n", num('l', total));
        unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
        emit_level(b, &L, 1, 8);
        acc_init(b, k, aty, 8);
        for (int j = 0; j < k->nxo; j++) sb(b, "        %s acc_x%d = 0;\n", aty, j);
        if (lift_on)   /* (32-bit, its step a literal: a lifted bound and step cost the loop a third of its speed in 64 bits) */
            sb(b, "        for (int q = (int)part * 256 + (int)threadIdx.x; q < %s; q += %d) {\n", num('i', prod(k->red, 0, k->nred)), 256 * S);
        else sb(b, "        for (int64_t q = part * 256 + threadIdx.x; q < %s; q += %s) {\n", num('l', prod(k->red, 0, k->nred)), num('i', 256 * S));
        if (k->rperm) sb(b, "            const int64_t qp = (int64_t)%s * %s + (int64_t)%s;\n", umod("(unsigned)q", k->rperm), num('l', k->red[0] / k->rperm),
                         udiv("(unsigned)q", k->rperm));   /* (lower.c red_perm) */
        unravel_vars(b, k, k->rank, k->rank + k->nred, k->red, k->rperm ? "qp" : "q", 12);
        emit_level(b, &L, 2, 12);
        acc_add(b, k, k->root, 12);
        for (int j = 0; j < k->nxo; j++) sb(b, "            acc_x%d += t%d;\n", j, k->xr[j]);
        sb(b, "        }\n        sh[0][threadIdx.x] = acc;\n");
        for (int j = 0; j < k->nxo; j++) sb(b, "        sh[%d][threadIdx.x] = acc_x%d;\n", j + 1, j);
        sb(b, "        __syncthreads();\n");
        sb(b, "        for (int s = 128; s > 0; s >>= 1) {\n            if ((int)threadIdx.x < s) {\n");
        for (int r = 0; r < NR; r++)
            if (k->redop == R_SUM) sb(b, "                sh[%d][threadIdx.x] += sh[%d][threadIdx.x + s];\n", r, r);
            else sb(b, "                sh[%d][threadIdx.x] = sh[%d][threadIdx.x + s] > sh[%d][threadIdx.x] ? sh[%d][threadIdx.x + s] : sh[%d][threadIdx.x];\n", r, r, r, r, r);
        sb(b, "            }\n            __syncthreads();\n        }\n");
        if (S > 1 && k->part) {   /* (lower.c: a counter an output, then the partials [NR][total][S]; the last of its S blocks sums them in order) */
            const int ps = k->part - 1;
            sb(b, "        __shared__ int last;\n        if (threadIdx.x == 0) {\n");
            for (int r = 0; r < NR; r++)
                sb(b, "            ((volatile float *)b%d)[%s + (%s + p) * %s + part] = sh[%d][0];\n", ps, num('l', total), num('l', (int64_t)r * total), num('i', S), r);
            sb(b, "            __threadfence();\n");
            sb(b, "            last = atomicAdd((unsigned *)&b%d[p], 1u) == %s;\n        }\n        __syncthreads();\n", ps, num('u', S - 1));
            sb(b, "        if (last) {\n            __threadfence();\n");
            for (int r = 0; r < NR; r++) {
                const int o = r ? k->xo[r - 1] : k->out;
                if (k->redop == R_MAX) {   /* (the partials' max, in the same tree) */
                    sb(b, "            {\n                %s a = -0x1.fffffep127f;\n", aty);
                    sb(b, "                for (int j = threadIdx.x; j < %s; j += 256) { const float u = ((volatile float *)b%d)[%s + (%s + p) * %s + j]; a = u > a ? u : a; }\n",
                       num('i', S), ps, num('l', total), num('l', (int64_t)r * total), num('i', S));
                    sb(b, "                __syncthreads();\n                sh[0][threadIdx.x] = a;\n                __syncthreads();\n");
                    sb(b, "                for (int s = 128; s > 0; s >>= 1) {\n                    if ((int)threadIdx.x < s) sh[0][threadIdx.x] = sh[0][threadIdx.x + s] > sh[0][threadIdx.x] ? sh[0][threadIdx.x + s] : sh[0][threadIdx.x];\n"
                          "                    __syncthreads();\n                }\n");
                } else {
                sb(b, "            {\n                %s a = 0;\n", aty);
                sb(b, "                for (int j = threadIdx.x; j < %s; j += 256) a += ((volatile float *)b%d)[%s + (%s + p) * %s + j];\n", num('i', S), ps,
                   num('l', total), num('l', (int64_t)r * total), num('i', S));
                sb(b, "                __syncthreads();\n                sh[0][threadIdx.x] = a;\n                __syncthreads();\n");
                sb(b, "                for (int s = 128; s > 0; s >>= 1) {\n                    if ((int)threadIdx.x < s) sh[0][threadIdx.x] += sh[0][threadIdx.x + s];\n"
                      "                    __syncthreads();\n                }\n");
                }
                sb(b, "                if (threadIdx.x == 0) b%d[", o), out_index(b, k), sb(b, "] = %ssh[0][0]%s;\n            }\n", stcast(p->slot[o].dt), stend(p->slot[o].dt));
            }
            sb(b, "        }\n");
        } else if (S > 1) sb(b, "        if (threadIdx.x == 0) atomicAdd(&b%d[", k->out), out_index(b, k), sb(b, "], (%s)sh[0][0]);\n", ctype(p->slot[k->out].dt));
        else
            for (int r = 0; r < NR; r++) {
                const int o = r ? k->xo[r - 1] : k->out;
                sb(b, "        if (threadIdx.x == 0) b%d[", o), out_index(b, k), sb(b, "] = %ssh[%d][0]%s;\n", stcast(p->slot[o].dt), r, stend(p->slot[o].dt));
            }
        sb(b, "        __syncthreads();\n    }\n}\n");
        lv_free(&L);
        return;
    }
    if (cr) {   /* 32 outputs a block, a warp an eighth of the reduction each */
        const int64_t R = prod(k->red, 0, k->nred), nb = (total + 31) / 32;
        const int S = k->part ? nwc_cu_split(p, k) : 1;   /* (S > 1: S blocks each, the partials summed in order by the last) */
        sb(b, "    __shared__ %s sh[8][33];\n    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;\n", aty);
        if (S > 1) {
            sb(b, "    __shared__ int last;\n");
            sb(b, "    for (int64_t blk = %s, part = %s; blk < %s; blk += %s) {\n", udiv("blockIdx.x", S), umod("blockIdx.x", S), num('l', nb), num('l', nb));
        } else sb(b, "    for (int64_t blk = blockIdx.x; blk < %s; blk += gridDim.x) {\n", num('l', nb));
        sb(b, "        const int p = (int)blk * 32 + lane;\n");
        acc_init(b, k, aty, 8);
        sb(b, "        if (p < %s) {\n", num('l', total));
        unravel32(b, 0, k->rank, k->shape, "p", 12);
        emit_level(b, &L, 1, 12);
        if (S > 1) {
            sb(b, "            for (int q = (int)part * 8 + w; q < %s; q += %d) {\n", num('i', R), 8 * S);
            unravel32(b, k->rank, k->rank + k->nred, k->red, "q", 16);
        } else if (R < (1ll << 31)) {
            sb(b, "            for (int q = w; q < %s; q += 8) {\n", num('i', R));
            unravel32(b, k->rank, k->rank + k->nred, k->red, "q", 16);
        } else {
            sb(b, "            for (int64_t q = w; q < %s; q += 8) {\n", num('l', R));
            unravel_vars(b, k, k->rank, k->rank + k->nred, k->red, "q", 16);
        }
        emit_level(b, &L, 2, 16);
        acc_add(b, k, k->root, 16);
        sb(b, "            }\n        }\n        sh[w][lane] = acc;\n        __syncthreads();\n");
        sb(b, "        if (w == 0) {\n            for (int j = 1; j < 8; j++) {\n                const %s u = sh[j][lane];\n", aty);
        if (k->redop == R_SUM) sb(b, "                acc += u;\n");
        else sb(b, "                acc = u > acc ? u : acc;\n");
        if (S > 1) {   /* (lower.c: the counters, then the partials [total][S]) */
            const int ps = k->part - 1;
            sb(b, "            }\n            if (p < %s) ((volatile float *)b%d)[%s + (int64_t)p * %d + part] = acc;\n            __threadfence();\n        }\n",
               num('l', total), ps, num('l', total), S);
            sb(b, "        __syncthreads();\n        if (threadIdx.x == 0) last = atomicAdd((unsigned *)&b%d[blk], 1u) == %s;\n        __syncthreads();\n", ps,
               num('u', S - 1));
            sb(b, "        if (last && w == 0 && p < %s) {\n            __threadfence();\n            float a = 0;\n", num('l', total));
            sb(b, "            for (int j = 0; j < %d; j++) a += ((volatile float *)b%d)[%s + (int64_t)p * %d + j];\n", S, ps, num('l', total), S);
            unravel32(b, 0, k->rank, k->shape, "p", 12);
            sb(b, "            b%d[", k->out), out_index(b, k), sb(b, "] = %sa%s;\n        }\n", stcast(p->slot[k->out].dt), stend(p->slot[k->out].dt));
        } else {
            sb(b, "            }\n            if (p < %s) {\n", num('l', total));
            unravel32(b, 0, k->rank, k->shape, "p", 16);
            sb(b, "                b%d[", k->out), out_index(b, k), sb(b, "] = %sacc%s;\n            }\n        }\n", stcast(p->slot[k->out].dt), stend(p->slot[k->out].dt));
        }
        sb(b, "        __syncthreads();\n    }\n}\n");
        lv_free(&L);
        return;
    }
    if (wr) {   /* a warp an output: lanes along the reduction, then a butterfly over the warp */
        const int64_t R = prod(k->red, 0, k->nred);
        const int w32 = total < (1ll << 26) && R < (1ll << 31);
        sb(b, "    const int lane = threadIdx.x & 31;\n");
        if (w32) {
            sb(b, "    for (int p = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; p < %s; p += (gridDim.x * blockDim.x) >> 5) {\n", num('i', total));
            unravel32(b, 0, k->rank, k->shape, "p", 8);
        } else {
            sb(b, "    for (int64_t p = (%s) >> 5; p < %s; p += (%s) >> 5) {\n", gtid, num('l', total), gstride);
            unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
        }
        emit_level(b, &L, 1, 8);
        acc_init(b, k, aty, 8);
        for (int j = 0; j < k->nxo; j++)   /* (lower.c redfuse: sibling reductions, each by its op) */
            sb(b, "        %s acc_x%d = %s;\n", aty, j, k->xop[j] == R_SUM ? "0" : "-0x1.fffffep127f");
        if (w32) {
            sb(b, "        for (int q = lane; q < %s; q += 32) {\n", num('i', R));
            unravel32(b, k->rank, k->rank + k->nred, k->red, "q", 12);
        } else {
            sb(b, "        for (int64_t q = lane; q < %s; q += 32) {\n", num('l', R));
            unravel_vars(b, k, k->rank, k->rank + k->nred, k->red, "q", 12);
        }
        emit_level(b, &L, 2, 12);
        acc_add(b, k, k->root, 12);
        for (int j = 0; j < k->nxo; j++)
            if (k->xop[j] == R_SUM) sb(b, "            acc_x%d += t%d;\n", j, k->xr[j]);
            else sb(b, "            acc_x%d = t%d > acc_x%d ? t%d : acc_x%d;\n", j, k->xr[j], j, k->xr[j], j);
        sb(b, "        }\n        for (int o = 16; o > 0; o >>= 1) {\n            const %s u = __shfl_xor_sync(0xffffffffu, acc, o);\n", aty);
        if (k->redop == R_SUM) sb(b, "            acc += u;\n");
        else sb(b, "            acc = u > acc ? u : acc;\n");
        for (int j = 0; j < k->nxo; j++) {
            sb(b, "            const %s u%d = __shfl_xor_sync(0xffffffffu, acc_x%d, o);\n", aty, j, j);
            if (k->xop[j] == R_SUM) sb(b, "            acc_x%d += u%d;\n", j, j);
            else sb(b, "            acc_x%d = u%d > acc_x%d ? u%d : acc_x%d;\n", j, j, j, j, j);
        }
        sb(b, "        }\n        if (lane == 0) {\n            b%d[", k->out), out_index(b, k), sb(b, "] = %sacc%s;\n", stcast(p->slot[k->out].dt), stend(p->slot[k->out].dt));
        for (int j = 0; j < k->nxo; j++)
            sb(b, "            b%d[", k->xo[j]), out_index(b, k), sb(b, "] = %sacc_x%d%s;\n", stcast(p->slot[k->xo[j]].dt), j, stend(p->slot[k->xo[j]].dt));
        sb(b, "        }\n    }\n}\n");
        lv_free(&L);
        return;
    }
    /* 32-bit indices where they fit (64-bit division by a constant is a multi-word multiply on the GPU) */
    const int i32 = total < (1ll << 30) && !getenv("NWC_MAP_I64");
    const int f32 = k->fast && (k->redop == R_NONE || k->fastf) && k->kind == K_MAP ? k->fast - 1 : -1;
    /* an elementwise map of a large domain: a thread 4 elements a grid stride apart, all 4 values computed before any store
       (their loads in flight together: one load a thread at a time left a streaming map at half the bandwidth) */
    /* a map over [N][C][..] row-major with a few channels (C a multiple of 4, up to 256): a thread a position of the other axes,
       its coordinates unravelled once, the channels in a loop 4 at a time (their loads in flight together) - not five divisions
       an element, and what does not depend on the channel (a norm's per-voxel statistics) read once a position by the compiler's
       hoisting or the L1. NWC_MAP_CLOOP=0: not */
    const int ca = 1;
    int be[3];
    const int brick = nwc_cu_brick(p, k, be);
    nwc_brick_n += brick;
    const int64_t *const bd = k->shape + k->rank - 3;
    if (nwc_cu_cloop(k) && f32 < 0 && lift_on) {
        const int64_t E = k->shape[ca], inner = prod(k->shape, ca + 1, k->rank), qt = total / E;
        sb(b, "    const int st = gridDim.x * blockDim.x;\n");
        const int cbrick = brick && k->rank >= 5;   /* (the channels are not of the three) */
        sb(b, "    for (int %s = blockIdx.x * blockDim.x + threadIdx.x; %s < %s; %s += st) {\n", cbrick ? "q0_" : "q", cbrick ? "q0_" : "q", num('i', qt), cbrick ? "q0_" : "q");
        if (cbrick) emit_brick(b, bd, be, "q0_", "q", 8);
        /* (q's coordinates: the axes after C from q % inner, those before from q / inner) */
        sb(b, "        const int qi = (int)%s, qo = (int)%s;\n", umod("(unsigned)q", inner), udiv("(unsigned)q", inner));
        int64_t s1 = 1;
        for (int d = k->rank - 1; d > ca; d--) {
            if (k->shape[d] <= 1) continue;
            if (s1 * k->shape[d] == inner) sb(b, "        const int v%d = (int)%s;\n", d, udiv("(unsigned)qi", s1));
            else if (s1 == 1) sb(b, "        const int v%d = (int)%s;\n", d, umod("(unsigned)qi", k->shape[d]));
            else sb(b, "        const int v%d = (int)%s;\n", d, umod(udiv("(unsigned)qi", s1), k->shape[d]));
            s1 *= k->shape[d];
        }
        int64_t s0 = 1;
        const int64_t outer = qt / inner;
        for (int d = ca - 1; d >= 0; d--) {
            if (k->shape[d] <= 1) continue;
            if (s0 * k->shape[d] == outer) sb(b, "        const int v%d = (int)%s;\n", d, udiv("(unsigned)qo", s0));
            else if (s0 == 1) sb(b, "        const int v%d = (int)%s;\n", d, umod("(unsigned)qo", k->shape[d]));
            else sb(b, "        const int v%d = (int)%s;\n", d, umod(udiv("(unsigned)qo", s0), k->shape[d]));
            s0 *= k->shape[d];
        }
        sb(b, "        const int pb = qo * %s + qi;\n", num('i', E * inner));
        sb(b, "        for (int c0 = 0; c0 < %s; c0 += 4) {\n", num('i', E));
        for (int u = 0; u < 4; u++) {
            sb(b, "            %s r%d;\n", aty, u);
            sb(b, "            {\n                const int v%d = c0 + %d, p = pb + v%d * %s;\n                (void)p;\n", ca, u, ca, num('i', inner));
            emit_level(b, &L, 1, 16);
            sb(b, "                r%d = t%d;\n", u, k->root);
            for (int j = 0; j < k->nxo; j++) sb(b, "                b%d[(int64_t)p] = %st%d%s;\n", k->xo[j], stcast(p->slot[k->xo[j]].dt), k->xr[j], stend(p->slot[k->xo[j]].dt));
            sb(b, "            }\n");
        }
        for (int u = 0; u < 4; u++)
            sb(b, "            b%d[(int64_t)(pb + (c0 + %d) * %s)] = %sr%d%s;\n", k->out, u, num('i', inner), stcast(p->slot[k->out].dt), u, stend(p->slot[k->out].dt));
        sb(b, "        }\n    }\n}\n");
        lv_free(&L);
        return;
    }
    if (nwc_cu_unrolled(k)) {
        sb(b, "    const int st = gridDim.x * blockDim.x;\n");
        sb(b, "    for (int p0 = blockIdx.x * blockDim.x + threadIdx.x; p0 < %s; p0 += 4 * st) {\n", num('i', total));
        sb(b, "        if (p0 + 3 * st < %s) {\n", num('i', total));
        for (int u = 0; u < 4; u++) {
            sb(b, "            %s r%d;\n            int64_t o%d;\n", aty, u, u);
            sb(b, "            {\n                const int %s = p0 + %d * st;\n", brick ? "pq_" : "p", u);
            if (brick) emit_brick(b, bd, be, "pq_", "p", 16);
            unravel_i32(b, k, total, f32, 16);
            emit_level(b, &L, 1, 16);
            sb(b, "                r%d = t%d;\n                o%d = ", u, k->root, u), out_index_flat(b, k, "p", f32 < 0 ? total : -1), sb(b, ";\n");
            for (int j = 0; j < k->nxo; j++) sb(b, "                b%d[o%d] = %st%d%s;\n", k->xo[j], u, stcast(p->slot[k->xo[j]].dt), k->xr[j], stend(p->slot[k->xo[j]].dt));
            sb(b, "            }\n");
        }
        for (int u = 0; u < 4; u++) sb(b, "            b%d[o%d] = %sr%d%s;\n", k->out, u, stcast(p->slot[k->out].dt), u, stend(p->slot[k->out].dt));
        const char *const pn = brick ? "pq_" : "p";
        sb(b, "        } else\n            for (int %s = p0; %s < %s; %s += st) {\n", pn, pn, num('i', total), pn);
        if (brick) emit_brick(b, bd, be, "pq_", "p", 16);
        unravel_i32(b, k, total, f32, 16);
        emit_level(b, &L, 1, 16);
        for (int j = 0; j < k->nxo; j++) sb(b, "                b%d[", k->xo[j]), out_index_flat(b, k, "p", f32 < 0 ? total : -1), sb(b, "] = %st%d%s;\n", stcast(p->slot[k->xo[j]].dt), k->xr[j], stend(p->slot[k->xo[j]].dt));
        sb(b, "                b%d[", k->out), out_index_flat(b, k, "p", f32 < 0 ? total : -1), sb(b, "] = %st%d%s;\n            }\n    }\n}\n", stcast(p->slot[k->out].dt), k->root, stend(p->slot[k->out].dt));
        lv_free(&L);
        return;
    }
    const char *const pn = brick ? "pq_" : "p";
    if (i32) {
        sb(b, "    for (int %s = blockIdx.x * blockDim.x + threadIdx.x; %s < %s; %s += gridDim.x * blockDim.x) {\n", pn, pn, num('i', total), pn);
        if (brick) emit_brick(b, bd, be, "pq_", "p", 8);
        unravel_i32(b, k, total, f32, 8);
    } else {
        sb(b, "    for (int64_t %s = %s; %s < %s; %s += %s) {\n", pn, gtid, pn, num('l', total), pn, gstride);
        if (brick) emit_brick(b, bd, be, "pq_", "p", 8);
    }
    if (i32) {
    } else if (k->fast && k->redop == R_NONE && k->kind == K_MAP) {   /* threads along another axis than the last (lower.c: loads coalesce) */
        const int f = k->fast - 1;
        int64_t s = k->shape[f];
        sb(b, "        const int64_t v%d = p %% %s;\n", f, num('l', s));
        for (int d = k->rank - 1; d >= 0; d--)
            if (d != f && k->shape[d] > 1) sb(b, "        const int64_t v%d = (p / %s) %% %s;\n", d, num('l', s), num('l', k->shape[d])), s *= k->shape[d];
    } else unravel_vars(b, k, 0, k->rank, k->shape, "p", 8);
    if (k->kind == K_SCATTER && !(getenv("NWC_SCATTER_LAZY") && !strcmp(getenv("NWC_SCATTER_LAZY"), "0"))) {
        /* (a select's arms as branches: a scatter of a 12-piece concat loaded every piece's index and value, 20x its floor.
           NWC_SCATTER_LAZY=0: not) */
        sub_lvl = L.lvl, sub_min = 1, sub_extra = k->aux;
        emit_sub(b, k, k->root, 8);
        sub_lvl = nullptr, sub_min = 2, sub_extra = -1;
    } else emit_level(b, &L, 1, 8);
    int ind = 8, l = 2;
    if (shs) emit_scatter_sh(b, p, k);
    else if (k->kind == K_SCATTER && k->part) {
        /* deterministic: the value into its output's 128-bit fixed point (integer part, then 64 bits of fraction: every f32 in
           [2^-41, 2^62) exactly), integer adds in any order the same sum; past that range (or not finite) a float added apart.
           k<i>_f joins them */
        if (k->sn)   /* (a chunk of the targets: lower.c scatter_chunks) */
            sb(b, "%*sif (t%d >= %s && t%d < %s) {\n", ind, "", k->aux, num('l', k->slo), k->aux, num('l', k->slo + k->sn));
        else sb(b, "%*sif (t%d >= 0 && t%d < %s) {\n", ind, "", k->aux, k->aux, num('l', p->slot[k->out].numel));
        sb(b, "%*s    const float v_ = t%d;\n%*s    unsigned long long *q_ = (unsigned long long *)b%d + 3 * (t%d - %s);\n", ind, "", k->root, ind, "",
           k->part - 1, k->aux, num('l', k->slo));
        sb(b, "%*s    if (fabsf(v_) < 0x1p62f) {\n"
              "%*s        const double h_ = floor((double)v_);\n"
              "%*s        const unsigned long long l_ = (unsigned long long)(((double)v_ - h_) * 0x1p64), o_ = atomicAdd(q_, l_);\n"
              "%*s        atomicAdd(q_ + 1, (unsigned long long)(long long)h_ + (o_ + l_ < o_ ? 1ull : 0ull));\n"
              "%*s    } else atomicAdd((float *)(q_ + 2), v_);\n%*s}\n", ind, "", ind, "", ind, "", ind, "", ind, "", ind, "");
    } else if (k->kind == K_SCATTER) {
        sb(b, "%*sif (t%d >= 0 && t%d < %s) atomicAdd(&b%d[t%d], t%d);\n", ind, "", k->aux, k->aux, num('l', p->slot[k->out].numel),
           k->out, k->aux, k->root);
    } else if (k->redop != R_NONE) {
        acc_init(b, k, aty, ind);
        for (int r = 0; r < k->nred; r++)
            if (k->red[r] > 1) {
                const int v = k->rank + r;
                if (k->red[r] <= 16) sb(b, "%*sfor (int v%d = 0; v%d < %d; v%d++) {\n", ind, "", v, v, (int)k->red[r], v);   /* (short: unrolled, its bound a literal) */
                else if (k->red[r] < (1ll << 31)) sb(b, "%*sfor (int v%d = 0; v%d < %s; v%d++) {\n", ind, "", v, v, num('i', k->red[r]), v);
                else sb(b, "%*sfor (int64_t v%d = 0; v%d < %s; v%d++) {\n", ind, "", v, v, num('l', k->red[r]), v);
                ind += 4;
                emit_level(b, &L, l++, ind);
            }
        acc_add(b, k, k->root, ind);
        while (ind > 8) ind -= 4, sb(b, "%*s}\n", ind, "");
        sb(b, "%*sb%d[", ind, "", k->out), out_index(b, k), sb(b, "] = %sacc%s;\n", stcast(p->slot[k->out].dt), stend(p->slot[k->out].dt));
    } else {
        sb(b, "%*sb%d[", ind, "", k->out), out_index(b, k), sb(b, "] = %st%d%s;\n", stcast(p->slot[k->out].dt), k->root, stend(p->slot[k->out].dt));
        for (int j = 0; j < k->nxo; j++) sb(b, "%*sb%d[", ind, "", k->xo[j]), out_index(b, k), sb(b, "] = %st%d%s;\n", stcast(p->slot[k->xo[j]].dt), k->xr[j], stend(p->slot[k->xo[j]].dt));
    }
    sb(b, "    }\n");
    if (shs) emit_scatter_sh_end(b, p, k);
    sb(b, "}\n");
    lv_free(&L);
    if (k->kind == K_SCATTER && k->part) {   /* (jit.c plan_gpu: after it, an output a thread) */
        sb(b, "extern \"C\" __global__ void __launch_bounds__(256) k%d_f(", ki);
        for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
        sb(b, ") {\n    const int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x;\n    if (e >= %s) return;\n", num('l', k->sn ? k->sn : p->slot[k->out].numel));
        sb(b, "    const unsigned long long *q = (const unsigned long long *)b%d + 3 * e;\n", k->part - 1);
        sb(b, "    b%d[e + %s] = (float)((double)(long long)q[1] + (double)q[0] * 0x1p-64) + *(const float *)(q + 2);\n}\n", k->out, num('l', k->slo));
    }
}
int nwc_scatter_fin(const kern *k) { return k->kind == K_SCATTER && k->part; }

char *nwc_emit_cu_range(const jprog *p, int k0, int k1)
{
    sbuf b = {0};
    const char *hd = getenv("NWC_HW_E2M1_DEC");
    sb(&b, "/* generated by nwc */\n#include <stdint.h>\n#define F __device__ static inline\n#define FI __device__ static __forceinline__\n#define NWC_HW_CODEC 1\n%s%s%s\n",
       hd && !strcmp(hd, "0") ? "#define NWC_NO_HW_E2M1_DEC 1\n" : "", prelude, mxq_src);
    for (int i = k0; i < k1; i++) emit_cu_kernel(&b, p, i);
    return b.s;
}
char *nwc_emit_cu(const jprog *p) { return nwc_emit_cu_range(p, 0, p->nk); }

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

/* ... of root with variable v at 0 .. n - 1, all in one block: what two of the values share is there once (a voxel's grey and whether
   there is any, two channels of one byte), and what depends on v alone is folded (which piece of a concatenation, its clamps).
   Value i is t<id[i]> */
char *nwc_cu_sub_each(const kern *k, int root, int v, int n, int *id, int ind)
{
    kern *c = malloc(sizeof *c);
    if (!c) nwc_fail("out of memory");
    *c = *k;
    x_clone(&c->p, &k->p);
    int all = -1;
    for (int i = 0; i < n; i++) {
        id[i] = x_subst(&c->p, root, v, x_ci(&c->p, i));
        all = all < 0 ? id[i] : x_node(&c->p, (xn){.k = X_BIN, .ty = TY_F, .op = B_ADD, .a = all, .b = id[i]});   /* (one root over all of them; the sum itself is dead) */
    }
    dfk = nullptr;
    char *s = nwc_cu_sub(c, all, ind);
    dfk = nullptr;
    x_free(&c->p), free(c);
    return s;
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
/* whether root chooses between two expressions by variable v itself, not by anything loaded: the pieces of a concatenation along v */
int nwc_x_picks(const kern *k, int root, int v)
{
    char *u = calloc((size_t)k->p.n + 1, 1), *w = malloc((size_t)k->p.n + 1);
    if (!u || !w) nwc_fail("out of memory");
    mark_reach(k, root, u);
    int y = 0;
    for (int e = 0; e < k->p.n && !y; e++) {
        if (!u[e] || k->p.x[e].k != X_SEL) continue;
        memset(w, 0, (size_t)k->p.n + 1), mark_reach(k, k->p.x[e].a, w);
        int has = 0, ld = 0;
        for (int i = 0; i < k->p.n; i++) has |= w[i] && k->p.x[i].k == X_VAR && k->p.x[i].a == v, ld |= w[i] && k->p.x[i].k == X_LOAD;
        y = has && !ld;
    }
    free(u), free(w);
    return y;
}
/* ... not entering the nodes stop marks */
static void mark_reach_to(const kern *k, int e, char *u, const char *stop)
{
    if (e < 0 || u[e] || stop[e]) return;
    u[e] = 1;
    const xn *x = &k->p.x[e];
    switch (x->k) {
    case X_LOAD: case X_RAND: mark_reach_to(k, x->b, u, stop); break;
    case X_UN: case X_CAST: case X_QUANT: mark_reach_to(k, x->a, u, stop); break;
    case X_BIN: mark_reach_to(k, x->a, u, stop), mark_reach_to(k, x->b, u, stop); break;
    case X_SEL: mark_reach_to(k, x->a, u, stop), mark_reach_to(k, x->b, u, stop), mark_reach_to(k, x->c, u, stop); break;
    default: break;
    }
}
/* ... reaching from e, not through the edge from node s to its child ch */
static void mark_reach_cut(const kern *k, int e, char *u, int s, int ch)
{
    if (e < 0 || u[e]) return;
    u[e] = 1;
    const xn *x = &k->p.x[e];
    int c[3] = {-1, -1, -1};
    switch (x->k) {
    case X_LOAD: case X_RAND: c[0] = x->b; break;
    case X_UN: case X_CAST: case X_QUANT: c[0] = x->a; break;
    case X_BIN: c[0] = x->a, c[1] = x->b; break;
    case X_SEL: c[0] = x->a, c[1] = x->b, c[2] = x->c; break;
    default: break;
    }
    for (int i = 0; i < 3; i++)
        if (!(e == s && c[i] == ch)) mark_reach_cut(k, c[i], u, s, ch);
}
/* lazy selects: an arm's statements no other use needs (own[e] = 2 * select + arm + 1, the innermost) emitted in a branch of
   their own, so only the taken arm loads (a decoder's concat staged by a conv evaluated its three pieces' loads, a GroupNorm and
   a SiLU at every channel). NWC_LAZY_SEL=0: every statement, selects as ?: */
static int lazy_sel(void)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_LAZY_SEL") && !strcmp(getenv("NWC_LAZY_SEL"), "0"));
    return on;
}
static int lazy_pos(void)
{
    static int on = -1;
    if (on < 0) on = getenv("NWC_LAZY_POS") && !strcmp(getenv("NWC_LAZY_POS"), "1");
    return on;
}
static void emit_owned(sbuf *b, const kern *k, const char *u, const int *own, int key, int ind)
{
    for (int e = 0; e < k->p.n; e++) {
        if (!u[e] || own[e] != key) continue;
        const xn *x = &k->p.x[e];
        int lz = 0;
        for (int e2 = 0; x->k == X_SEL && e2 < e && !lz; e2++) lz = u[e2] && (own[e2] == 2 * e + 1 || own[e2] == 2 * e + 2);
        if (!lz) {
            stmt(b, k, e, ind);
            continue;
        }
        sb(b, "%*s%s t%d;\n%*sif (t%d) {\n", ind, "", x->ty == TY_F ? "float" : x->lo >= INT32_MIN && x->hi <= INT32_MAX ? "int" : "int64_t", e, ind, "", x->a);
        emit_owned(b, k, u, own, 2 * e + 1, ind + 4);
        sb(b, "%*s    t%d = ", ind, "", e), sel_val(b, k, x->b), sb(b, ";\n%*s} else {\n", ind, "");
        emit_owned(b, k, u, own, 2 * e + 2, ind + 4);
        sb(b, "%*s    t%d = ", ind, "", e), sel_val(b, k, x->c), sb(b, ";\n%*s}\n", ind, "");
    }
}
static void emit_sub(sbuf *b, const kern *k, int root, int ind)
{
    const int n = k->p.n;
    char *u = calloc((size_t)n + 1, 1);
    if (sub_cut >= 0) {
        char *c = calloc((size_t)n + 1, 1);
        c[sub_cut] = 1;   /* (not entered: marked already) */
        mark_reach_to(k, root, u, c);
        free(c);
    } else mark_reach(k, root, u);
    if (sub_extra >= 0) mark_reach(k, sub_extra, u);
    if (sub_lvl)
        for (int e = 0; e < n; e++)
            if (u[e] && sub_lvl[e] >= 0 && sub_lvl[e] < sub_min) u[e] = 0;
    int nsel = 0;
    for (int e = 0; e < n; e++) nsel += u[e] && k->p.x[e].k == X_SEL;
    if (!nsel || !lazy_sel()) {
        for (int e = 0; e < n; e++)
            if (u[e]) stmt(b, k, e, ind);
        free(u);
        return;
    }
    int *own = calloc((size_t)n + 1, sizeof *own);
    char *ra = malloc((size_t)n + 1), *rc = malloc((size_t)n + 1);
    for (int s = n - 1; s >= 0; s--) {   /* (outer selects first: an inner one's arms are within its arm) */
        const xn *x = &k->p.x[s];
        if (!u[s] || x->k != X_SEL) continue;
        /* (a condition evaluated outside, on the position alone (a fused upsample's or pad's edge guard): ?:, its arms' clamped
           loads issued together - branches serialised mega2's inline-upsample concat writer's 8 loads a value. NWC_LAZY_POS=1: branched) */
        if (sub_lvl && sub_lvl[x->a] >= 0 && sub_lvl[x->a] < sub_min && !lazy_pos()) continue;
        memset(ra, 0, (size_t)n + 1);
        mark_reach(k, x->a, ra);
        int nv = 0;   /* (the condition's variables) */
        for (int e = 0; e < n; e++) nv += ra[e] && k->p.x[e].k == X_VAR;
        for (int arm = 0; arm < 2; arm++) {
            const int a = arm ? x->c : x->b;
            if (a == x->a || a == (arm ? x->b : x->c)) continue;
            memset(ra, 0, (size_t)n + 1), memset(rc, 0, (size_t)n + 1);
            mark_reach(k, a, ra);
            mark_reach_cut(k, root, rc, s, a);
            if (sub_extra >= 0) mark_reach_cut(k, sub_extra, rc, s, a);
            int ld = 0;   /* (loads, a transcendental 2) */
            for (int e = 0; e < n; e++) {
                const xn *y = &k->p.x[e];
                if (ra[e] && !rc[e]) ld += y->k == X_LOAD ? 1 : y->k == X_UN && y->ty == TY_F && y->op != U_NEG && y->op != U_ABS && y->op != U_RELU ? 2 : 0;
            }
            /* (a load alone under a condition of several variables, as a pad's guard on the position: ?:, predicated; a branch made
               winding's 256 x 64 at 96^3 14 % slower. On one variable, as a concat's on the channel, it pays: its 64 x 48 at 192^3 15 %) */
            if (ld < 2 && (ld < 1 || nv > 1)) continue;
            for (int e = 0; e < n; e++)
                if (ra[e] && !rc[e]) own[e] = 2 * s + 1 + arm;
        }
    }
    emit_owned(b, k, u, own, 0, ind);
    free(ra), free(rc), free(own), free(u);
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
    "extern int sched_yield(void);\n"
    "static inline void nwc_turn(int *t, int me) {\n"   /* (until the splits before this one have stored) */
    "    for (int n = 0; __atomic_load_n(t, __ATOMIC_ACQUIRE) != me; n++) if (n >= 256) sched_yield();\n"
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
    if (KS > 1) sb(b, "static int turn%d[%lld];\n", ki, (long long)k->gb * nmt * nnt);   /* (a tile's split to store next) */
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
    /* store (split-K: added into the output the runtime zeroed, a tile's splits in order, so a sum does not depend on which
       thread finished first; the earlier splits' tasks were taken before this one, so the wait ends) */
    if (KS > 1) sb(b, "        const int64_t tile = t3 * %lldll + nt;\n        nwc_turn(&turn%d[tile], (int)ks);\n", nnt, ki);
    sb(b, "        for (int i = 0; i < mc; i++) {\n            const int64_t v1 = m0 + i;\n");
    sb(b, "            for (int j = 0; j < nc; j++) {\n                const int64_t v2 = n0 + j;\n");
    emit_sub(b, k, k->gout, 16);
    if (KS > 1) sb(b, "                b%d[t%d] += cb[i * %d + j];\n", k->out, k->gout, NB);
    else sb(b, "                b%d[t%d] = cb[i * %d + j];\n", k->out, k->gout, NB);
    sb(b, "            }\n        }\n");
    if (KS > 1) sb(b, "        __atomic_store_n(&turn%d[tile], ks == %d ? 0 : (int)ks + 1, __ATOMIC_RELEASE);\n", ki, KS - 1);   /* (the last: ready for the next run) */
    sb(b, "    }\n    free(ws);\n}\n");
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
    int pr;                                               /* elements 2 i and 2 i + 1 at kk and kk + 1 of a row (one 32-bit store) */
    int vec;                                              /* a plain f32 load read 4 elements a float4 (pipelined bf16 GEMM): 4 along k
                                                             (ord 1: elements 4 g .. 4 g + 3 at kk .. kk + 3), or 8 = 4 rows x 2 k
                                                             (ord 0: element 8 g + 2 r + h at row rr + r, kk + h) */
    int bfv;                                              /* (vec of a bf16 slot: a register holds its 32-bit word of two values,
                                                             decoded where it is stored (ld_r), so the load's first use stays
                                                             after the tile's mma: decoded at the load, own SASS waited for it there,
                                                             winding's fc1 1.8x slower) */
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
    *o = (ldop){k, root, rows, bk, ord, nthr, 0, -1, -1, 0, 0, 0, 0, 0, rv, row0, tag, rext, nullptr, nullptr, nullptr, nullptr, nullptr};
    const int per = rows * bk / nthr;
    if (rows * bk % nthr || per > 32) return;
    /* fresh variables per BK, so nodes hash-consed with the bounds of one tile size never meet another's */
    int lg = 0;
    while (lg < 7 && (1 << lg) < bk) lg++;
    xpool *p = (xpool *)&k->p;
    const int vh = 4 + 2 * lg, vk = vh + 1;
    p->vext[vh] = (k->gk + bk - 1) / bk, p->vext[vk] = bk;
    /* (not for a plain load of a bf16 slot: a 2-byte load a row a thread, winding's fc1 weight gradient 3.9 -> 10 ms with its
       input bf16; its rows four a vector instead, ld_vec) */
    const xn *rx = &k->p.x[root];
    const int lit = !ord && nthr == rows && !(rx->k == X_LOAD && (int)k->p.prog->slot[rx->a].dt == ST_BF16);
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

/* element j's value as its register holds it: a bf16 word's half (bfv: ord 1 element 4 g + i in word i / 2, half i % 2; ord 0
   element 8 g + 2 i + h in word i / 2, half i % 2), else the float */
static const char *ld_r(char *s, size_t n, const ldop *o, int j)
{
    if (!o->bfv) snprintf(s, n, "r%s_%d", o->tag, j);
    else snprintf(s, n, (o->vec == 4 ? j & 1 : (j >> 1) & 1) ? "__uint_as_float(__float_as_uint(r%s_%d) & 0xffff0000u)" : "__uint_as_float(__float_as_uint(r%s_%d) << 16)",
                  o->tag, j);
    return s;
}
static void ld_rk(sbuf *b, const ldop *o, int j, int ind)
{
    if (o->vec == 4) {
        sb(b, "%*sconst int e = threadIdx.x + %d;\n", ind, "", j / 4 * o->nthr);
        sb(b, "%*sconst int kk = e %% %d * 4 + %d, rr = e / %d;\n", ind, "", o->bk / 4, j & 3, o->bk / 4);
        return;
    }
    if (o->vec == 8) {
        sb(b, "%*sconst int e = threadIdx.x + %d;\n", ind, "", j / 8 * o->nthr);
        sb(b, "%*sconst int rr = e %% %d * 4 + %d, kk = e / %d * 2 + %d;\n", ind, "", o->rows / 4, (j >> 1) & 3, o->rows / 4, j & 1);
        return;
    }
    if (o->lit) {
        sb(b, "%*sconst int kk = %d, rr = threadIdx.x;\n", ind, "", j);
        return;
    }
    if (o->pr) {   /* pair e of rows x BK / 2 */
        sb(b, "%*sconst int e = threadIdx.x + %d;\n", ind, "", j / 2 * o->nthr);
        if (o->ord) sb(b, "%*sconst int kk = e %% %d * 2 + %d, rr = e / %d;\n", ind, "", o->bk / 2, j & 1, o->bk / 2);
        else sb(b, "%*sconst int rr = e %% %d, kk = e / %d * 2 + %d;\n", ind, "", o->rows, o->rows, j & 1);
        return;
    }
    sb(b, "%*sconst int e = threadIdx.x + %d;\n", ind, "", j * o->nthr);
    if (o->ord) sb(b, "%*sconst int kk = e %% %d, rr = e / %d;\n", ind, "", o->bk, o->bk);
    else sb(b, "%*sconst int rr = e %% %d, kk = e / %d;\n", ind, "", o->rows, o->rows);
}

/* whether ld_loop tests a row against the end with the bits ok<tag> (bit j: element j's row is inside) taken before the
   k loop: the 64-bit rows were otherwise kept through it (own SASS spilled them: the winding encoder's 480-row GEMM, 19
   reloads a k step), as ptxas keeps such tests in one register. NWC_GEMM_ROWBITS=0: compared each k step */
static int ld_bits(const ldop *o)
{
    const char *e = getenv("NWC_GEMM_ROWBITS");
    return o->cnt && o->cnt <= 32 && !(e && !strcmp(e, "0"));
}

static void ld_pre(sbuf *b, const ldop *o)
{
    if (!o->cnt) return;
    const kern *k = o->k;
    if (ld_bits(o)) {
        sb(b, "    uint32_t ok%s = 0u;\n", o->tag);
        for (int j = 0; j < o->cnt; j++) {
            if (o->vec && (o->vec == 4 ? j % 4 : j % 8 > 1)) continue;
            sb(b, "    {\n");
            ld_rk(b, o, j, 8);
            sb(b, "        if (%s + rr < %lldll) ok%s |= %uu;\n    }\n", o->row0, (long long)o->rext, o->tag, 1u << j);
        }
    }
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

static void ld_loop(sbuf *b, const ldop *o, const char *store, int jst)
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
        if (o->vec && (o->vec == 4 ? j % 4 : j % 8 > 1)) continue;   /* (vec: the group's first element loads it) */
        sb(b, "        {\n");
        ld_rk(b, o, j, 12);
        sb(b, "            const int64_t %s = %s + rr, v3 = k0 + kk, v%d = kk;\n            %s;\n", o->rv, o->row0, o->vk,
           o->bfv ? "uint2 u4 = make_uint2(0u, 0u)" : o->vec ? "float4 q4 = make_float4(0.f, 0.f, 0.f, 0.f)" : "float val = 0.0f");
        if (ld_bits(o)) sb(b, "            if ((ok%s & %uu) && v3 < kend) {\n", o->tag, 1u << j);
        else sb(b, "            if (%s < %lldll && v3 < kend) {\n", o->rv, (long long)o->rext);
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
            } else if (o->vec && e == o->root) continue;
            else if (o->lv[e] == 2 || x->k == X_CF || x->k == X_CI || x->k == X_VAR) stmt(b, k, e, 16);
        }
        if (o->vec) {
            const xn *l = &k->p.x[o->root];
            static const char *const qc[4] = {"x", "y", "z", "w"};
            if (o->bfv) {
                sb(b, "                u4 = *(const uint2 *)&b%d[t%d];\n            }\n", l->a, l->b);
                for (int i = 0; i < 4; i++) sb(b, "            r%s_%d = __uint_as_float(u4.%s);\n", o->tag, o->vec == 4 ? j + i : j + 2 * i, qc[i / 2]);
            } else {
                sb(b, "                q4 = *(const float4 *)&b%d[t%d];\n            }\n", l->a, l->b);
                for (int i = 0; i < 4; i++) sb(b, "            r%s_%d = q4.%s;\n", o->tag, o->vec == 4 ? j + i : j + 2 * i, qc[i]);
            }
            sb(b, "        }\n");
            continue;
        }
        sb(b, "                val = t%d;\n            }\n", o->root);
        if (jst) sb(b, store, j);
        else sb(b, "%s", store);
        sb(b, "        }\n");
    }
    sb(b, "        }\n");
}
/* the pipelined bf16 GEMM: the registers r<tag>_<j> of a k tile into shared buffer buf, two bf16 a 32-bit store */
static void ld_store2(sbuf *b, const ldop *o, const char *dst, int row)
{
    /* (a thread's own row, its k consecutive - o->lit - eight a 16-byte store where the row's start allows: ptxas joined the
       32-bit ones itself, own SASS did not, 24 STS for 8) */
    if (o->lit && o->cnt % 8 == 0 && row % 8 == 0) {
        for (int j = 0; j < o->cnt; j += 8) {
            sb(b, "        {\n");
            ld_rk(b, o, j, 12);
            for (int i = 0; i < 4; i++) {
                char r0[96], r1[96];
                sb(b, "            uint32_t u%d; asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%2;\" : \"=r\"(u%d) : \"f\"(%s), \"f\"(%s));\n", i, i,
                   ld_r(r1, sizeof r1, o, j + 2 * i + 1), ld_r(r0, sizeof r0, o, j + 2 * i));
            }
            sb(b, "            *(uint4 *)&%s[rr][kk] = make_uint4(u0, u1, u2, u3);\n        }\n", dst);
        }
        return;
    }
    /* (a vec 4 operand: a thread's four consecutive k an 8-byte store where the row's start allows: ptxas joined the 32-bit
       ones itself, own SASS did not - dinovol_vit's bf16 GEMMs, 24 STS a k step for ptxas's 16. NWC_GEMM_ST4=0: 32-bit) */
    if (o->vec == 4 && o->cnt % 4 == 0 && row % 4 == 0 && !(getenv("NWC_GEMM_ST4") && !atoi(getenv("NWC_GEMM_ST4")))) {
        for (int j = 0; j < o->cnt; j += 4) {
            sb(b, "        {\n");
            ld_rk(b, o, j, 12);
            for (int i = 0; i < 2; i++) {
                char r0[96], r1[96];
                if (o->bfv) /* (the pair one word as loaded) */
                    sb(b, "            const uint32_t u%d = __float_as_uint(r%s_%d);\n", i, o->tag, j + 2 * i);
                else
                    sb(b, "            uint32_t u%d; asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%2;\" : \"=r\"(u%d) : \"f\"(%s), \"f\"(%s));\n", i, i,
                       ld_r(r1, sizeof r1, o, j + 2 * i + 1), ld_r(r0, sizeof r0, o, j + 2 * i));
            }
            sb(b, "            *(uint2 *)&%s[rr][kk] = make_uint2(u0, u1);\n        }\n", dst);
        }
        return;
    }
    for (int j = 0; j < o->cnt; j += 2) {
        sb(b, "        {\n");
        ld_rk(b, o, j, 12);
        char r0[96], r1[96];
        if (o->bfv && o->vec == 4)   /* (the pair one word as loaded) */
            sb(b, "            const uint32_t u = __float_as_uint(r%s_%d);\n", o->tag, j);
        else
            sb(b, "            uint32_t u; asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%2;\" : \"=r\"(u) : \"f\"(%s), \"f\"(%s));\n", ld_r(r1, sizeof r1, o, j + 1),
               ld_r(r0, sizeof r0, o, j));
        sb(b, "            *(uint32_t *)&%s[rr][kk] = u;\n        }\n", dst);
    }
}

/* the block-scaled GEMM (gemm_mx): a k tile of 32 rounded to e4m3 under one ue8m0 scale a row (mxq.inc nwc_mxq, nearest even) into
   codes dst[rr][kk] and the scale byte sc[rr]; a vec 4 operand: the 8 lanes of a row (e % 8) hold its 32 values, the scale from
   their shuffled maximum */
static void ld_store_mx(sbuf *b, const ldop *o, const char *dst, const char *sc, int f4)
{
    for (int j = 0; j < o->cnt; j += 4) {
        sb(b, "        {\n");
        ld_rk(b, o, j, 12);
        char r0[96], r1[96], r2[96], r3[96];
        sb(b, "            float x0 = nwc_mx_ftz(%s), x1 = nwc_mx_ftz(%s), x2 = nwc_mx_ftz(%s), x3 = nwc_mx_ftz(%s);\n", ld_r(r0, sizeof r0, o, j),
           ld_r(r1, sizeof r1, o, j + 1), ld_r(r2, sizeof r2, o, j + 2), ld_r(r3, sizeof r3, o, j + 3));
        sb(b, "            uint32_t am = max(max(nwc_bits(x0) & 0x7fffffffu, nwc_bits(x1) & 0x7fffffffu), max(nwc_bits(x2) & 0x7fffffffu, nwc_bits(x3) & 0x7fffffffu));\n");
        sb(b, "            am = max(am, __shfl_xor_sync(0xffffffffu, am, 1)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 2)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 4));\n");
        sb(b, "            const int qe = nwc_mx_e(am, %d);\n            const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n", f4);
        if (f4) /* (e2m1 values are e4m3 ones: the grid's, its codes widened) */
            sb(b, "            x0 = nwc_q_e2m1(x0 * qm, 0.f, 0), x1 = nwc_q_e2m1(x1 * qm, 0.f, 0), x2 = nwc_q_e2m1(x2 * qm, 0.f, 0), x3 = nwc_q_e2m1(x3 * qm, 0.f, 0);\n");
        else sb(b, "            x0 *= qm, x1 *= qm, x2 *= qm, x3 *= qm;\n");
        sb(b, "            *(uint32_t *)&%s[rr][kk] = nwc_enc_e4m3(x0) | nwc_enc_e4m3(x1) << 8 | nwc_enc_e4m3(x2) << 16 | nwc_enc_e4m3(x3) << 24;\n", dst);
        sb(b, "            if (!(kk & 31)) %s[rr] = (uint8_t)(qe + 127);\n        }\n", sc);
    }
}
/* ... any other operand: its k tile's floats into the shared f (ld_f), then (after a barrier) rows of 32 from there, 8 lanes a
   row, as above (ld_q) */
static void ld_f(sbuf *b, const ldop *o, const char *f)
{
    for (int j = 0; j < o->cnt; j++) {
        sb(b, "        {\n");
        ld_rk(b, o, j, 12);
        char r0[96];
        sb(b, "            %s[rr][kk] = %s;\n        }\n", f, ld_r(r0, sizeof r0, o, j));
    }
}
static void ld_q(sbuf *b, int rows, int nthr, const char *f, const char *dst, const char *sc, int f4)
{
    for (int i = 0; i < rows * 8; i += nthr) {
        sb(b, "        {\n            const int e = threadIdx.x + %d, rr = e >> 3, kk = (e & 7) * 4;\n", i);
        sb(b, "            const float4 v = *(const float4 *)&%s[rr][kk];\n", f);
        sb(b, "            float x0 = nwc_mx_ftz(v.x), x1 = nwc_mx_ftz(v.y), x2 = nwc_mx_ftz(v.z), x3 = nwc_mx_ftz(v.w);\n");
        sb(b, "            uint32_t am = max(max(nwc_bits(x0) & 0x7fffffffu, nwc_bits(x1) & 0x7fffffffu), max(nwc_bits(x2) & 0x7fffffffu, nwc_bits(x3) & 0x7fffffffu));\n");
        sb(b, "            am = max(am, __shfl_xor_sync(0xffffffffu, am, 1)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 2)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 4));\n");
        sb(b, "            const int qe = nwc_mx_e(am, %d);\n            const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n", f4);
        if (f4) /* (e2m1 values are e4m3 ones: the grid's, its codes widened) */
            sb(b, "            x0 = nwc_q_e2m1(x0 * qm, 0.f, 0), x1 = nwc_q_e2m1(x1 * qm, 0.f, 0), x2 = nwc_q_e2m1(x2 * qm, 0.f, 0), x3 = nwc_q_e2m1(x3 * qm, 0.f, 0);\n");
        else sb(b, "            x0 *= qm, x1 *= qm, x2 *= qm, x3 *= qm;\n");
        sb(b, "            *(uint32_t *)&%s[rr][kk] = nwc_enc_e4m3(x0) | nwc_enc_e4m3(x1) << 8 | nwc_enc_e4m3(x2) << 16 | nwc_enc_e4m3(x3) << 24;\n", dst);
        sb(b, "            if (!kk) %s[rr] = (uint8_t)(qe + 127);\n        }\n", sc);
    }
}
/* a k tile of both operands into stage s (codes As2 / Bs2, scales Sa / Sb) */
static void mx_store(sbuf *b, const ldop *la, const ldop *lb, int BM, int BN, int nthr, const char *s, int f4)
{
    char d[48], c[48];
    if (la->vec != 4) ld_f(b, la, "Fa");
    if (lb->vec != 4) ld_f(b, lb, "Fb");
    if (la->vec != 4 || lb->vec != 4) sb(b, "        __syncthreads();\n");
    snprintf(d, sizeof d, "As2[%s]", s), snprintf(c, sizeof c, "Sa[%s]", s);
    if (la->vec == 4) ld_store_mx(b, la, d, c, f4);
    else ld_q(b, BM, nthr, "Fa", d, c, f4);
    snprintf(d, sizeof d, "Bs2[%s]", s), snprintf(c, sizeof c, "Sb[%s]", s);
    if (lb->vec == 4) ld_store_mx(b, lb, d, c, f4);
    else ld_q(b, BN, nthr, "Fb", d, c, f4);
}
/* the block-scaled GEMM: its operands rounded while staging (k->gmx: 1 e4m3, 2 e2m1; NWC_GEMM_MX=8 / 4), BK 32 (a k tile one
   scale block); else the bf16 kernel */
static int gemm_mx(const kern *k) { return nwc_gpu_has(GPU_MXMMA) ? (k->gmx == 3 ? 2 : k->gmx) : 0; }   /* (nvfp4 staged: as mxfp4, the lint's gemm-mx-staged) */

/* an integer index e over a group of 4 values of variable d, d = 4 t + i (i 0..3): 1 if it is B + c i there for every t, B a
   multiple of g (0: B 0); else 0. Integers are non-negative (indices). Within a group, a division or modulus stays linear
   when B mod m leaves room for the group's 3 c */
static int64_t vg_gcd(int64_t a, int64_t b)
{
    a = a < 0 ? -a : a, b = b < 0 ? -b : b;
    while (b) { const int64_t t = a % b; a = b, b = t; }
    return a;
}
static int vgrp(const xpool *p, int e, int d, int64_t *c, int64_t *g)
{
    const xn *x = &p->x[e];
    if (x->k == X_CI) return *c = 0, *g = x->i < 0 ? -x->i : x->i, 1;
    if (x->k == X_VAR) return x->a == d ? (*c = 1, *g = 4) : (*c = 0, *g = 1), 1;
    if (x->k == X_SEL) {
        int64_t ca, ga, cb, gb, cc, gc;
        if (!vgrp(p, x->a, d, &ca, &ga) || !vgrp(p, x->b, d, &cb, &gb) || !vgrp(p, x->c, d, &cc, &gc) || ca || cb || cc) return 0;
        return *c = 0, *g = 1, 1;   /* (the condition constant in the group: B either side, unknown) */
    }
    if (x->k != X_BIN) return 0;
    int64_t ca, ga, cb, gb;
    if (!vgrp(p, x->a, d, &ca, &ga) || !vgrp(p, x->b, d, &cb, &gb)) return 0;
    switch (x->op) {
    case B_ADD: case B_SUB: return *c = x->op == B_ADD ? ca + cb : ca - cb, *g = vg_gcd(ga, gb), 1;
    case B_MUL:
        if (!ca && !cb) return *c = 0, *g = ga * gb, 1;
        if (cb && p->x[x->a].k == X_CI) return *c = cb * p->x[x->a].i, *g = gb * p->x[x->a].i, 1;
        if (ca && p->x[x->b].k == X_CI) return *c = ca * p->x[x->b].i, *g = ga * p->x[x->b].i, 1;
        return 0;
    case B_DIV: case B_MOD: {
        if (cb || p->x[x->b].k != X_CI || p->x[x->b].i <= 0 || ca < 0) return 0;
        const int64_t m = p->x[x->b].i;
        if (!ca) return *c = 0, *g = x->op == B_MOD ? vg_gcd(ga, m) : (ga && ga % m == 0 ? ga / m : 1), 1;
        /* B mod m a multiple of h = gcd(g, m), at most m - h: the group stays within one block of m when h > 3 c */
        const int64_t h = vg_gcd(ga, m);
        if (h <= 3 * ca) return 0;
        if (x->op == B_MOD) return *c = ca, *g = h, 1;
        return *c = 0, *g = 1, 1;
    }
    default:
        if (!ca && !cb) return *c = 0, *g = 1, 1;
        return 0;
    }
}
/* a bf16 operand stored channels-last (a stored conv input or gradient: its index is the slot's own, lower.c sflat) read as a row-major
   one is: 16 bytes a cp.async, 8 a load. NWC_GEMM_CLDIR=0: value by value, as until 2026-12-27 */
int nwc_gemm_ncldir[2];   /* (tests: operands so read, and gemm_dview's) */
static int gemm_cldir(void)
{
    const char *e = getenv("NWC_GEMM_CLDIR");
    return e ? atoi(e) : 2;
}
/* the vector width an operand's loads take (ldop vec): its root a plain load of an f32 or bf16 buffer whose index, over 4 consecutive
   values of k (order 1) or of the row (order 0) from a multiple of 4, is 4 consecutive 16-byte-aligned elements (vgrp); else
   0. NWC_GEMM_VEC=0: none */
static int ld_vec(const kern *k, const ldop *o, int root, int rvi, int64_t rext)
{
    const char *e = getenv("NWC_GEMM_VEC");
    /* (rows a multiple of 4 only for 4 rows a vector: along k, each vector's row is one, tested as an element's; the winding
       encoder's 13829-row GEMMs loaded A a float at a time) */
    if ((e && !strcmp(e, "0")) || o->lit || !o->cnt || o->bk % 4 || (!o->ord && rext % 4) || o->rows % 4) return 0;
    const xn *l = &k->p.x[root];
    if (l->k != X_LOAD || (k->p.prog->slot[l->a].dt != NT_F32 && (int)k->p.prog->slot[l->a].dt != ST_BF16) ||
        (k->p.prog->slot[l->a].cl && ((int)k->p.prog->slot[l->a].dt != ST_BF16 || !gemm_cldir())))
        return 0;   /* (bf16: 4 values an 8-byte load, lower.c gemm_bf16_store's operands) */
    const int w = o->ord ? 4 : 8, d = o->ord ? 3 : rvi;
    if (o->cnt % w || (o->rows * o->bk / w) % o->nthr) return 0;
    if (o->ord && k->gk % 4) return 0;
    int64_t c, g;
    if (!vgrp(&k->p, l->b, d, &c, &g) || c != 1 || g % 4) return 0;
    return w;
}
/* gridDim.y and .z stop at 65535: rows (m tiles) or batch x split beyond that and the whole grid is folded into x */
static int gemm_fold(const kern *k, const gcfg *c)
{
    return (k->gm + c->bm - 1) / c->bm > 65535 || k->gb * c->split > 65535;
}

void nwc_gemm_grid(const kern *k, const gcfg *c, unsigned grid[3], unsigned block[3])
{
    grid[0] = (unsigned)((k->gn + c->bn - 1) / c->bn), grid[1] = (unsigned)((k->gm + c->bm - 1) / c->bm), grid[2] = (unsigned)(k->gb * c->split);
    if (gemm_fold(k, c)) grid[0] *= grid[1] * grid[2], grid[1] = grid[2] = 1;
    block[0] = c->prec == GP_F32 ? (unsigned)((c->bm / c->tm) * (c->bn / c->tn)) : c->prec == GP_TC5 ? (unsigned)(32 * (c->tm + 1))
                                                                                    : (unsigned)(32 * c->tm * c->tn), block[1] = block[2] = 1;
}
/* a schedule the device can launch: gridDim.x below 2^31 as launched (nwc_gemm_grid: folded into x past gridDim.y / .z's
   65535). Unlaunchable, the kernel never runs and is timed so it looks the fastest */
int nwc_gemm_ok(const kern *k, const gcfg *c)
{
    const int64_t gx = (k->gn + c->bn - 1) / c->bn, gy = (k->gm + c->bm - 1) / c->bm, gz = k->gb * c->split;
    return (gemm_fold(k, c) ? gx * gy * gz : gx) < (1ll << 31);   /* (folded: the whole grid in x) */
}

/* a GEMM's deterministic split-K (emit_cu_gemm_body): its part slot (lower.c), counters for the most output tiles any
   candidate has, then partials for the largest split any has (0: none splits) */
int nwc_gemm_candidates(const kern *k, gprec prec, int sms, gcfg *out, int max);
int64_t nwc_gemm_tiles(const kern *k, const gcfg *c) { return k->gb * ((k->gm + c->bm - 1) / c->bm) * ((k->gn + c->bn - 1) / c->bn); }
static int64_t gemm_tiles(const kern *k, const gcfg *c) { return k->gb * ((k->gm + c->bm - 1) / c->bm) * ((k->gn + c->bn - 1) / c->bn); }
static int64_t gemm_ct(const kern *k)
{
    gcfg cand[64];
    int64_t ct = 0;
    for (int pr = 0; pr < 3; pr++) {
        const int nc = nwc_gemm_candidates(k, (gprec)pr, nwc_sms(), cand, 64);
        for (int i = 0; i < nc; i++)
            if (cand[i].split > 1 && gemm_tiles(k, &cand[i]) > ct) ct = gemm_tiles(k, &cand[i]);
    }
    return (ct + 3) / 4 * 4;
}
typedef struct { int on, tr, s; int64_t c0, bs, ld; int pv, ix; } gdir;   /* (gemm_direct; pv, ix: gemm_dview) */
static gdir gemm_direct(const jprog *p, const kern *k, int root, int rv, int rows, int bk, int nthr);
/* the block-scaled GEMM's operands rounded once (gemm_q): <name>_p before it (jit.c plan_gpu, glaunch pname) rounds A and B
   (rows of K padded to 32, KP) into the part slot after the split-K partials: A's codes [batch][M][KP], their scales
   [batch][KP / 32][Mp] (Mp: M padded to 16, the rows past M scale 2^-126 on zero codes), then (16-byte aligned) B's [batch][N][KP] and
   [batch][KP / 32][Np]; the GEMM copies a k tile's codes as they lie. Rounded in staging
   instead, every tile of one operand was rounded again for each tile of the other (winding's GEMMs 1.6-2x slower than bf16).
   NWC_GEMM_MXQ=0: in staging */
static int gemm_q(const kern *k)
{
    const char *e = getenv("NWC_GEMM_MXQ");
    return k->gmx && nwc_gpu_has(GPU_MXMMA) && !k->gsym && !(e && !strcmp(e, "0"));
}
/* both operands e2m1 (kern gmx 2): packed, two codes a byte, on kind::mxf4's m16n8k64 (twice the e4m3 mma's rate; K padded to
   64, a k step's two scales). NWC_GEMM_F4P=0: e2m1 values as e4m3 codes on the e4m3 mma, as before */
static int gemm_f4p(const kern *k)
{
    const char *e = getenv("NWC_GEMM_F4P");
    return k->gmx == 3 || (k->gmx == 2 && !(e && !strcmp(e, "0")));
}
/* nvfp4 (kern gmx 3, the site's 'n'): e2m1 packed on kind::mxf4nvf4's m16n8k64, a ue4m3 scale a 16 along k (scale_vec::4X) and
   a per-tensor f32 g = amax / (6 * 448) (1 where the operand is all zeros): a block's scale s = e4m3(amax_blk / (6 g)) nearest
   even, its values x / (s g) on e2m1 nearest even; the product times g_a g_b in the epilogue. The operand's amax by <name>_a
   (GQA blocks' maxima), each pre-pass block reducing them */
static int gemm_nv(const kern *k) { return k->gmx == 3; }
/* nvfp4's stochastically rounded operand (kern sqseed, prec.c a[6] under NWC_ACT_SR): the gradient, a data gradient's A (dY W^T),
   a weight gradient's B (X^T dY); element (batch, row, k)'s uniform keyed by its flat index in [batch][R][K]. -1: none */
static int gemm_sr(const kern *k)
{
    const char *e = getenv("NWC_GEMM_NV_SR");   /* (a or b: that operand, whatever its role - jit_test nv_sr_case) */
    if (gemm_nv(k) && e && (*e == 'a' || *e == 'b')) return *e == 'b';
    return !gemm_nv(k) || !k->sqseed ? -1 : k->grole == 1 ? 0 : k->grole == 2 ? 1 : -1;
}
static uint64_t gemm_srseed(const kern *k) { return k->sqseed ? k->sqseed : 0x5eedull; }
enum { GQA = 1024 };   /* (jit.c agrid the same) */   /* (the amax kernel's blocks an operand: 256 were latency bound, 2.5x mxfp4's pre-pass) */
static int gemm_sbk(const kern *k) { return gemm_nv(k) ? 16 : 32; }   /* (k a scale) */
static int gemm_kpb(const kern *k) { return gemm_f4p(k) ? 2 : 1; }   /* (k a code byte) */
static int64_t gemm_kp(const kern *k) { return gemm_f4p(k) ? (k->gk + 63) / 64 * 64 : (k->gk + 31) / 32 * 32; }
static int64_t gemm_rp(int64_t r) { return (r + 15) / 16 * 16; }
/* an operand's bytes: codes [batch][R][KP / kpb], scales [batch][KP / sbk][Rp] (Rp = R padded to 16: a tile's scales one 16-byte
   copy); nvfp4's after B's: the amax kernel's maxima [2][GQA] (uint32 bits), then g_a, g_b */
static int64_t gemm_qob(const kern *k, int64_t r) { return k->gb * (r * (gemm_kp(k) / gemm_kpb(k)) + gemm_kp(k) / gemm_sbk(k) * gemm_rp(r)); }
static int64_t gemm_qb0(const kern *k) { return (gemm_qob(k, k->gm) + 15) / 16 * 16; }   /* (B's codes: 16-byte aligned) */
static int64_t gemm_qgo(const kern *k) { return (gemm_qb0(k) + gemm_qob(k, k->gn) + 15) / 16 * 16; }   /* (nvfp4's maxima) */
static int64_t gemm_qbytes(const kern *k) { return gemm_nv(k) ? gemm_qgo(k) + 4 * (2 * GQA + 2) : gemm_qb0(k) + gemm_qob(k, k->gn); }
int64_t nwc_gemm_part_floats(const jprog *p, const kern *k)
{
    gcfg cand[64];
    int sp = 1;
    for (int pr = 0; pr < 3; pr++) {
        const int nc = nwc_gemm_candidates(k, (gprec)pr, nwc_sms(), cand, 64);
        for (int i = 0; i < nc; i++)
            if (cand[i].split > sp) sp = cand[i].split;
    }
    const int64_t base = sp > 1 ? gemm_ct(k) + (int64_t)sp * p->slot[k->out].numel : 0;
    return gemm_q(k) ? (base + 3) / 4 * 4 + (gemm_qbytes(k) + 3) / 4 : base;   /* (the codes 16-byte aligned: uint4 loads) */
}
static int64_t gemm_qoff(const jprog *p, const kern *k) { return nwc_gemm_part_floats(p, k) - (gemm_qbytes(k) + 3) / 4; }
int nwc_gemm_pre(const kern *k) { return gemm_q(k) && k->part; }
int nwc_gemm_nv(const kern *k) { return nwc_gemm_pre(k) && gemm_nv(k); }
enum { QK = 64, QR = 80 };   /* (emit_gemm_mxq: k a stage (e4m3; packed e2m1 twice), bytes a staged row) */
/* the ring's stages: 4, 3 where 4 would not fit (NWC_GEMM_QS=n: n), in dynamic shared memory (rows of QR code bytes, then
   2 kpb scale rows a stage, an operand's) */
/* A a bf16 slot along k (gemm_direct, rows of k): the ring copies its k tiles as they lie (128 bytes a row, in 144) and the block
   rounds a stage into codes itself, once a column of tiles (the pre-pass rounds B alone): megadv's fc2 input, 27658 x 3456
   bf16, was read and written again by the pre-pass before every GEMM. e4m3 codes (a packed e2m1 GEMM keeps the pre-pass).
   Off (NWC_GEMM_RA=1: on): the rounding is not overlapped with the mma yet, a barrier more a stage and smaller rings - slower
   than the pre-pass on an RTX 5090 (27658 x 480 x 3456 e4m3 0.95 against 0.62 ms, x 1440 0.54 against 0.38) */
enum { RAR = 144 };
static gdir gemm_ra(const kern *k)
{
    const char *e = getenv("NWC_GEMM_RA");
    gdir d = {0};
    if (!(e && !strcmp(e, "1")) || !gemm_q(k) || gemm_f4p(k) || k->gk % 8) return d;   /* (nvfp4 packed too: never) */
    d = gemm_direct(k->p.prog, k, k->ga, 1, 16, 64, 1);
    if (d.tr) d.on = 0;
    return d;
}
/* A stored in the GEMM's format by its producer (prec.c qa_wrap: an ST_MX8 slot, or ST_MX4 for the packed e2m1 GEMM, rows of K):
   the ring copies its codes as they lie and its scales (row-major, a byte a 32) through registers a stage ahead; the pre-pass
   rounds B alone. Element (v0, row, k) at c0 + bs v0 + ld row + k. NWC_GEMM_QD=0: the pre-pass decodes and rounds it again */
static int t5_lin(const xpool *p, int e, int64_t m, int64_t co[4], int64_t *c);
typedef struct { int on, s; int64_t c0, bs, ld, so; } gqd;
static gqd gemm_qd(const kern *k)
{
    const char *e = getenv("NWC_GEMM_QD");
    gqd d = {0};
    const xn *x = &k->p.x[k->ga];
    if ((e && !strcmp(e, "0")) || !gemm_q(k) || gemm_nv(k) || x->k != X_LOAD || k->gk % 32) return d;
    const jslot *q = &k->p.prog->slot[x->a];
    if ((int)q->dt != (gemm_f4p(k) ? ST_MX4 : ST_MX8) || (k->gmx == 1 && k->gfa && k->gfa != 1)) return d;
    int64_t co[4] = {0, 0, 0, 0}, c = 0;
    if (!t5_lin(&k->p, x->b, 1, co, &c) || co[3] != 1 || co[2] || c < 0 || co[0] < 0 || co[1] < k->gk || c % 32 || co[0] % 32 || co[1] % 32) return d;
    if (c + co[0] * (k->gb - 1) + co[1] * (k->gm - 1) + k->gk > q->numel) return d;
    return (gqd){1, x->a, c, co[0], co[1], nwc_slot_so(q)};
}
static int gemm_qs_n(const kern *k, const gcfg *c, int qs)
{
    if (gemm_ra(k).on) return qs * (c->bm * RAR + c->bn * (QR + 2)) + c->bm * (QR + 2);
    return qs * (c->bm + c->bn) * (QR + QK * gemm_kpb(k) / gemm_sbk(k));   /* (a stage's scale rows: 2, packed 4, nvfp4 8) */
}
static int gemm_qs(const kern *k, const gcfg *c)
{
    const char *e = getenv("NWC_GEMM_QS");
    if (e && atoi(e) >= 2) return atoi(e);
    if (c->qs >= 2) return c->qs;   /* (a tuned candidate's) */
    const int cap = nwc_gpu_smem() < 99 * 1024 ? nwc_gpu_smem() : 99 * 1024;
    return gemm_qs_n(k, c, 4) <= cap ? 4 : gemm_qs_n(k, c, 3) <= cap || gemm_qd(k).on ? 3 : 2;   /* (a direct A's scales: 3 at least) */
}
/* the untuned schedule of a short k loop (8 stages at most, A through the ring): the ring's 128 x 128 tile of 4 warps at 2
   stages (42 KB: 2 blocks an SM, one's epilogue under the other's loads and mma), where it fills the GPU twice; -1 none.
   NWC_GEMM_QSK=0: off. The ink ViT's fc1 (13829 x 6912 x 480 e4m3, paired, MX-stored) 1.87-1.91 -> 1.56-1.60 ms against
   128 x 256 at 3 (vast jobs 724, 725) */
int nwc_gemm_short(const kern *k, const gcfg *c, int nc, int sms)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_GEMM_QSK") && !strcmp(getenv("NWC_GEMM_QSK"), "0"));
    if (!on || !nc || c[0].prec != GP_BF16 || !gemm_q(k) || gemm_ra(k).on || gemm_qd(k).on || (k->gk + QK * gemm_kpb(k) - 1) / (QK * gemm_kpb(k)) > 8) return -1;
    for (int i = 0; i < nc; i++)
        if (c[i].qs == 2 && c[i].bm == 128 && c[i].bn == 128 && c[i].tm * c[i].tn == 4 && c[i].split == 1 && nwc_gemm_ok(k, &c[i]) &&
            (double)((k->gm + 127) / 128) * (double)((k->gn + 127) / 128) * (double)k->gb >= 4.0 * sms)
            return i;
    return -1;
}
/* the rounded-once GEMM for this schedule: bf16 tiles whose rows the stage copies split evenly */
static int gemm_mqok(const kern *k, const gcfg *c)
{
    const int NW = c->tm * c->tn, cap = nwc_gpu_smem() < 99 * 1024 ? nwc_gpu_smem() : 99 * 1024;
    return c->prec == GP_BF16 && nwc_gemm_pre(k) && (c->bn / c->tn) % 16 == 0 && c->bm % 16 == 0 && c->bn % 16 == 0 && c->bm / 8 <= 32 * NW &&
           c->bn / 8 <= 32 * NW && gemm_qs_n(k, c, gemm_qs(k, c)) <= cap;
}
void nwc_gemm_pre_grid(const kern *k, unsigned grid[3], unsigned block[3])
{
    const int64_t m = gemm_rp(k->gm > k->gn ? k->gm : k->gn), t = k->gb * m * (gemm_kp(k) / 32) * 8;   /* (nvfp4: a 32's two blocks, 4 lanes each) */
    grid[0] = (unsigned)((t + 255) / 256), grid[1] = 2, grid[2] = 1, block[0] = 256, block[1] = block[2] = 1;
}
/* <name>_p: blockIdx.y 0 A, 1 B; 8 lanes a block of 32 (4 values each), its scale from their shuffled maximum (mxq.inc) */
/* an operand whose loads run along its rows, not k (a weight gradient's X^T and dY^T: k the tokens): the pre-pass reads it a
   row a lane (32 values, its block, a thread), so a warp's loads are 32 adjacent rows; the 8-lanes-a-block form read 4 values
   a thread 3456 floats apart (megadv's wgrads 2.4x the bf16 GEMM). Its first load decides */
static int t5_lin(const xpool *p, int e, int64_t m, int64_t co[4], int64_t *c);
static int x_first_load(const xpool *p, int e, int d)
{
    const xn *x = &p->x[e];
    if (x->k == X_LOAD) return e;
    if (d > 32 || !(x->k == X_UN || x->k == X_BIN || x->k == X_SEL || x->k == X_CAST)) return -1;
    int r = x_first_load(p, x->a, d + 1);
    if (r < 0 && (x->k == X_BIN || x->k == X_SEL)) r = x_first_load(p, x->b, d + 1);
    if (r < 0 && x->k == X_SEL) r = x_first_load(p, x->c, d + 1);
    return r;
}
static int pre_rows_lin(const kern *k, int root, int rv)   /* (its first load along its rows) */
{
    const int l = x_first_load(&k->p, root, 0);
    int64_t co[4] = {0, 0, 0, 0}, c = 0;
    return l >= 0 && t5_lin(&k->p, k->p.x[l].b, 1, co, &c) && co[rv] == 1 && co[3] != 1;
}
static int pre_rows(const kern *k, int root, int rv)
{
    const char *e = getenv("NWC_GEMM_PRE_ROWS");
    if (e && !strcmp(e, "0")) return 0;
    const int l = x_first_load(&k->p, root, 0);
    int64_t co[4] = {0, 0, 0, 0}, c = 0;
    return l >= 0 && t5_lin(&k->p, k->p.x[l].b, 1, co, &c) && co[rv] == 1 && co[3] != 1;
}
typedef struct { int s, bf; int64_t c0, bs, ld; } t5dir;
static int tc5_direct(const jprog *p, const kern *k, int root, int rv, int ov, t5dir *d);
/* <name>_a (nvfp4): blockIdx.y the operand, GQA blocks striding over its elements (the faster of rows and k inner: its loads
   coalesced), each block's largest magnitude to the maxima */
static void emit_cu_gemm_amax(sbuf *b, const jprog *p, int ki, const char *name)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = kslots(p, k, sl);
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) %s_a(", name);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n    __shared__ uint32_t wm[8];\n    uint32_t am = 0;\n");
    sb(b, "    uint32_t *const qm = (uint32_t *)((uint8_t *)(b%d + %lldll) + %lldll);\n", k->part - 1, (long long)gemm_qoff(p, k), (long long)gemm_qgo(k));
    for (int op = 0; op < 2; op++) {
        const int root = op ? k->gbx : k->ga, rv = op ? 2 : 1;
        const long long R = op ? k->gn : k->gm, K = k->gk, T = (long long)k->gb * R * K;
        const int rows = pre_rows_lin(k, root, rv);
        const char *it = T < (1ll << 31) - 4 * GQA * 256 ? "int" : "int64_t";   /* (32-bit index arithmetic where it fits: the divisions a multiply) */
        /* (4 loads in flight a thread: one a trip was latency bound, 2.7x mxfp4's pre-pass) */
        sb(b, "    %sif (blockIdx.y == %d) {\n        for (%s e0 = blockIdx.x * 256 + threadIdx.x; e0 < %lld; e0 += %d) {\n", op ? "else " : "", op, it, T, GQA * 256 * 4);
        for (int u = 0; u < 4; u++) {
            sb(b, "          {\n            const %s e = e0 + %d;\n            if (e < %lld) {\n", it, u * GQA * 256, T);
            if (rows) sb(b, "            const %s v%d = e %% %lld, v3 = e / %lld %% %lld, v0 = e / %lld;\n", it, rv, R, R, K, R * K);
            else sb(b, "            const %s v3 = e %% %lld, v%d = e / %lld %% %lld, v0 = e / %lld;\n", it, K, rv, K, R, R * K);
            emit_sub(b, k, root, 12);
            sb(b, "            am = max(am, nwc_bits(nwc_mx_ftz(t%d)) & 0x7fffffffu);\n            }\n          }\n", root);
        }
        sb(b, "        }\n    }\n");
    }
    sb(b, "    for (int o = 16; o; o >>= 1) am = max(am, __shfl_xor_sync(0xffffffffu, am, o));\n");
    sb(b, "    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = am;\n    __syncthreads();\n");
    sb(b, "    if (threadIdx.x == 0) {\n        for (int w = 1; w < 8; w++) am = max(am, wm[w]);\n        qm[blockIdx.y * %d + blockIdx.x] = am;\n    }\n}\n", GQA);
}
static void emit_cu_gemm_pre(sbuf *b, const jprog *p, int ki, const char *name)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = kslots(p, k, sl);
    if (gemm_nv(k)) emit_cu_gemm_amax(b, p, ki, name);
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) %s_p(", name);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n");
    const long long KP = gemm_kp(k), KB = KP / 32, M = k->gm, N = k->gn, B = k->gb, K = k->gk, KPB = KP / gemm_kpb(k);
    const int pk = gemm_f4p(k), ga = k->gfa ? k->gfa : k->gmx, gb = k->gfb ? k->gfb : k->gmx;   /* (each operand's grid: 1 e4m3, 2 e2m1, 3 e5m2) */
    sb(b, "    uint8_t *const q = (uint8_t *)(b%d + %lldll);\n", k->part - 1, (long long)gemm_qoff(p, k));
    sb(b, "    const int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x, bl = e >> 3, sub = e & 7, kb = bl %% %lld;\n", KB);
    sb(b, "    float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f;\n    uint8_t *cd, *sc;\n");
    if (gemm_sr(k) >= 0) sb(b, "    uint64_t qi = 0;\n");
    const int nv = gemm_nv(k);
    if (nv) {   /* (this operand's g from the amax kernel's maxima, a thread's one; block 0 keeps it for the epilogue) */
        sb(b, "    __shared__ uint32_t gw[8];\n    float g;\n    {\n        uint32_t* const qm = (uint32_t *)(q + %lldll);\n", (long long)gemm_qgo(k));
        sb(b, "        const uint4 a4 = ((const uint4 *)qm)[blockIdx.y * %d + threadIdx.x];\n        uint32_t a = max(max(a4.x, a4.y), max(a4.z, a4.w));\n        for (int o = 16; o; o >>= 1) a = max(a, __shfl_xor_sync(0xffffffffu, a, o));\n", GQA / 4);   /* (256 threads, 4 maxima each) */
        sb(b, "        if ((threadIdx.x & 31) == 0) gw[threadIdx.x >> 5] = a;\n        __syncthreads();\n        a = gw[0];\n        for (int w = 1; w < 8; w++) a = max(a, gw[w]);\n");
        sb(b, "        g = a ? nwc_float(a) / 2688.f : 1.f;\n        if (blockIdx.x == 0 && threadIdx.x == 0) ((float *)(qm + %d))[blockIdx.y] = g;\n    }\n", 2 * GQA);
    }
    if (gemm_ra(k).on || gemm_qd(k).on) sb(b, "    if (blockIdx.y == 0) return;   /* (A rounded by the GEMM itself, gemm_ra, or by its producer, gemm_qd) */\n");
    for (int op = 0; op < 2; op++) {   /* (pre_rows: a row a lane) */
        const int root = op ? k->gbx : k->ga, gr = op ? gb : ga;
        if (!pre_rows(k, root, op ? 2 : 1) || (!op && (gemm_ra(k).on || gemm_qd(k).on))) continue;
        const long long R = op ? N : M, c0 = op ? (long long)gemm_qb0(k) : 0, RP = gemm_rp(R);
        sb(b, "    if (blockIdx.y == %d) {\n        const int64_t r = e %% %lld, kb2 = e / %lld %% %lld, v0 = e / %lld;\n", op, RP, RP, KB, RP * KB);
        sb(b, "        if (v0 >= %lld) return;\n        uint32_t am = 0, am1 = 0;\n", B);
        /* (straight-line, xv0 .. xv31 in registers: an indexed array went to local memory, the pass 4.6x its DRAM floor) */
        for (int jj = 0; jj < 32; jj++) {
            sb(b, "        float xv%d = 0.f;\n        {\n            const int64_t v%d = r, v3 = kb2 * 32 + %d;\n", jj, op ? 2 : 1, jj);
            sb(b, "            if (r < %lld && v3 < %lldll) {\n", R, K);
            emit_sub(b, k, root, 16);
            sb(b, "                xv%d = t%d;\n            }\n        }\n        xv%d = nwc_mx_ftz(xv%d);\n        %s = max(%s, nwc_bits(xv%d) & 0x7fffffffu);\n", jj, root, jj, jj,
               nv && jj >= 16 ? "am1" : "am", nv && jj >= 16 ? "am1" : "am", jj);
        }
        if (nv) {   /* (nvfp4: the 32's two blocks, each its e4m3 scale against g) */
            sb(b, "        const uint32_t s0 = nwc_enc_e4m3(nwc_float(am) / (6.f * g)), s1 = nwc_enc_e4m3(nwc_float(am1) / (6.f * g));\n");
            sb(b, "        const float g0 = nwc_dec_e4m3(s0) * g, g1 = nwc_dec_e4m3(s1) * g;\n");
            sb(b, "        q[%lldll + (v0 * %lld + 2 * kb2) * %lld + r] = (uint8_t)s0, q[%lldll + (v0 * %lld + 2 * kb2 + 1) * %lld + r] = (uint8_t)s1;\n", c0 + B * R * KPB, 2 * KB, RP,
               c0 + B * R * KPB, 2 * KB, RP);
            sb(b, "        if (r >= %lld) return;\n", R);
            for (int jw = 0; jw < 4; jw++) {
                sb(b, "        uint32_t w%d = 0;\n", jw);
                for (int ii = 0; ii < 8; ii++) {
                    const int xi = jw * 8 + ii;
                    if (gemm_sr(k) == op)
                        sb(b, "        w%d |= g%d > 0.f ? (uint32_t)nwc_e2m1(nwc_q_e2m1(xv%d / g%d, nwc_sr_u(%s, ((uint64_t)v0 * %lldull + (uint64_t)r) * %lldull + (uint64_t)kb2 * 32u + %du), 1)) << %d : 0u;\n",
                           jw, xi >= 16, xi, xi >= 16, nwc_srseed(gemm_srseed(k)), R, K, xi, 4 * ii);
                    else sb(b, "        w%d |= g%d > 0.f ? (uint32_t)nwc_e2m1(nwc_q_e2m1(xv%d / g%d, 0.f, 0)) << %d : 0u;\n", jw, xi >= 16, xi, xi >= 16, 4 * ii);
                }
            }
            sb(b, "        *(uint4 *)(q + %lldll + (v0 * %lld + r) * %lld + kb2 * 16) = make_uint4(w0, w1, w2, w3);\n        return;\n    }\n", c0, R, KPB);
            continue;
        }
        sb(b, "        const int qe = nwc_mx_e(am, %d);\n        const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n", gr == 2);
        sb(b, "        q[%lldll + (v0 * %lld + kb2) * %lld + r] = (uint8_t)(qe + 127);\n", c0 + B * R * KPB, KB, RP);
        sb(b, "        if (r >= %lld) return;\n", R);
        for (int jw = 0; jw < (pk ? 4 : 8); jw++) {
            sb(b, "        uint32_t w%d = 0;\n", jw);
            for (int ii = 0; ii < (pk ? 8 : 4); ii++) {
                const int xi = jw * (pk ? 8 : 4) + ii;
                if (gr == 2 && pk) sb(b, "        w%d |= (uint32_t)nwc_e2m1(nwc_q_e2m1(xv%d * qm, 0.f, 0)) << %d;\n", jw, xi, 4 * ii);
                else if (gr == 2) sb(b, "        w%d |= nwc_enc_e4m3(nwc_q_e2m1(xv%d * qm, 0.f, 0)) << %d;\n", jw, xi, 8 * ii);
                else if (gr == 3) sb(b, "        w%d |= nwc_enc_e4m3(nwc_q_e5m2(xv%d * qm)) << %d;\n", jw, xi, 8 * ii);
                else sb(b, "        w%d |= nwc_enc_e4m3(xv%d * qm) << %d;\n", jw, xi, 8 * ii);
            }
        }
        sb(b, "        uint4 *const cd4 = (uint4 *)(q + %lldll + (v0 * %lld + r) * %lld + kb2 * %d);\n", c0, R, KPB, pk ? 16 : 32);
        sb(b, "        cd4[0] = make_uint4(w0, w1, w2, w3);\n");
        if (!pk) sb(b, "        cd4[1] = make_uint4(w4, w5, w6, w7);\n");
        sb(b, "        return;\n    }\n");
    }
    for (int op = 0; op < 2; op++) {
        const long long R = op ? N : M, c0 = op ? (long long)gemm_qb0(k) : 0;
        sb(b, "    %sif (blockIdx.y == %d) {\n", op ? "else " : "", op);
        const long long RP = gemm_rp(R);
        sb(b, "        const int64_t r = bl / %lld %% %lld, v0 = bl / %lld;\n", KB, RP, KB * RP);
        if (nv) sb(b, "        cd = r < %lld ? q + %lldll + (v0 * %lld + r) * %lld + kb * 16 + sub * 2 : 0, sc = q + %lldll + (v0 * %lld + kb * 2 + (sub >> 2)) * %lld + r;\n", R, c0, R,
                   KPB, c0 + B * R * KPB, 2 * KB, RP);
        else sb(b, "        cd = r < %lld ? q + %lldll + (v0 * %lld + r) * %lld + kb * %d + sub * %d : 0, sc = q + %lldll + (v0 * %lld + kb) * %lld + r;\n", R, c0, R, KPB,
           pk ? 16 : 32, pk ? 2 : 4, c0 + B * R * KPB, KB, RP);
        if (gemm_sr(k) == op) sb(b, "        qi = ((uint64_t)v0 * %lldull + (uint64_t)r) * %lldull + (uint64_t)kb * 32u + (uint64_t)sub * 4u;\n", R, K);
        sb(b, "        if (bl < %lldll && r < %lld) {\n", B * RP * KB, R);
        t5dir dd;
        const char *ev = getenv("NWC_GEMM_PRE_VEC");
        if (!(ev && !strcmp(ev, "0")) && tc5_direct(p, k, op ? k->gbx : k->ga, op ? 2 : 1, op ? 1 : 2, &dd)) {
            /* (a plain f32 / bf16 operand along k: its 4 values one 16- or 8-byte load, not 4 scalar ones; k a multiple of 8) */
            sb(b, "            const int64_t kk = kb * 32 + sub * 4;\n            if (kk < %lldll) {\n", K);
            sb(b, "                const int64_t ix = %lldll + v0 * %lldll + r * %lldll + kk;\n", (long long)dd.c0, (long long)dd.bs, (long long)dd.ld);
            if (dd.bf) sb(b, "                const uint2 u = *(const uint2 *)((const uint16_t *)b%d + ix);\n                x0 = nwc_float(u.x << 16), x1 = nwc_float(u.x & 0xffff0000u), x2 = nwc_float(u.y << 16), x3 = nwc_float(u.y & 0xffff0000u);\n", dd.s);
            else sb(b, "                const float4 u = *(const float4 *)((const float *)b%d + ix);\n                x0 = u.x, x1 = u.y, x2 = u.z, x3 = u.w;\n", dd.s);
            sb(b, "            }\n        }\n        if (bl >= %lldll) cd = sc = 0;\n    }\n", B * RP * KB);
            continue;
        }
        for (int i = 0; i < 4; i++) {
            sb(b, "            {\n                const int64_t v%d = r, v3 = kb * 32 + sub * 4 + %d;\n", op ? 2 : 1, i);
            sb(b, "                if (v3 < %lldll) {\n", K);
            emit_sub(b, k, op ? k->gbx : k->ga, 20);
            sb(b, "                    x%d = t%d;\n                }\n            }\n", i, op ? k->gbx : k->ga);
        }
        sb(b, "        }\n        if (bl >= %lldll) cd = sc = 0;\n    }\n", B * RP * KB);
    }
    sb(b, "    x0 = nwc_mx_ftz(x0), x1 = nwc_mx_ftz(x1), x2 = nwc_mx_ftz(x2), x3 = nwc_mx_ftz(x3);\n");
    sb(b, "    uint32_t am = max(max(nwc_bits(x0) & 0x7fffffffu, nwc_bits(x1) & 0x7fffffffu), max(nwc_bits(x2) & 0x7fffffffu, nwc_bits(x3) & 0x7fffffffu));\n");
    if (nv) {   /* (a 16's 4 lanes; s = e4m3(amax / (6 g)), the values x / (s g) on e2m1) */
        sb(b, "    am = max(am, __shfl_xor_sync(0xffffffffu, am, 1)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 2));\n");
        sb(b, "    const uint32_t sc8 = nwc_enc_e4m3(nwc_float(am) / (6.f * g));\n    const float sg = nwc_dec_e4m3(sc8) * g;\n");
        if (gemm_sr(k) >= 0) {
            sb(b, "    const int sr = blockIdx.y == %d;\n", gemm_sr(k));
            sb(b, "    if (sg > 0.f) {\n");
            for (int i = 0; i < 4; i++)
                sb(b, "        x%d = nwc_q_e2m1(x%d / sg, sr ? nwc_sr_u(%s, qi + %du) : 0.f, sr);\n", i, i, nwc_srseed(gemm_srseed(k)), i);
            sb(b, "    }\n");
        } else sb(b, "    if (sg > 0.f) x0 = nwc_q_e2m1(x0 / sg, 0.f, 0), x1 = nwc_q_e2m1(x1 / sg, 0.f, 0), x2 = nwc_q_e2m1(x2 / sg, 0.f, 0), x3 = nwc_q_e2m1(x3 / sg, 0.f, 0);\n");
        sb(b, "    else x0 = x1 = x2 = x3 = 0.f;\n    if (sc && !(sub & 3)) *sc = (uint8_t)sc8;\n");
        sb(b, "    if (cd) *(uint16_t *)cd = (uint16_t)(nwc_e2m1(x0) | nwc_e2m1(x1) << 4 | nwc_e2m1(x2) << 8 | nwc_e2m1(x3) << 12);\n}\n");
        return;
    }
    sb(b, "    am = max(am, __shfl_xor_sync(0xffffffffu, am, 1)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 2)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 4));\n");
    for (int op = 0; op < 2; op++) {
        const int gr = op ? gb : ga;
        if (ga != gb) sb(b, "    %sif (blockIdx.y == %d) {\n", op ? "else " : "", op);
        else if (op) break;
        sb(b, "    const int qe = nwc_mx_e(am, %d);\n    const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n", gr == 2);
        if (gr == 2) sb(b, "    x0 = nwc_q_e2m1(x0 * qm, 0.f, 0), x1 = nwc_q_e2m1(x1 * qm, 0.f, 0), x2 = nwc_q_e2m1(x2 * qm, 0.f, 0), x3 = nwc_q_e2m1(x3 * qm, 0.f, 0);\n");
        else if (gr == 3) sb(b, "    x0 = nwc_q_e5m2(x0 * qm), x1 = nwc_q_e5m2(x1 * qm), x2 = nwc_q_e5m2(x2 * qm), x3 = nwc_q_e5m2(x3 * qm);\n");
        else sb(b, "    x0 *= qm, x1 *= qm, x2 *= qm, x3 *= qm;\n");
        sb(b, "    if (sc && !sub) *sc = (uint8_t)(qe + 127);\n");
        if (ga != gb) sb(b, "    }\n");
    }
    if (pk) sb(b, "    if (cd) *(uint16_t *)cd = (uint16_t)(nwc_e2m1(x0) | nwc_e2m1(x1) << 4 | nwc_e2m1(x2) << 8 | nwc_e2m1(x3) << 12);\n");
    else sb(b, "    if (cd) *(uint32_t *)cd = nwc_enc_e4m3(x0) | nwc_enc_e4m3(x1) << 8 | nwc_enc_e4m3(x2) << 16 | nwc_enc_e4m3(x3) << 24;\n");
    sb(b, "}\n");
}
/* the GEMM on operands rounded once (gemm_q): k tiles of 64 (two k32 mma steps) in a ring of QS stages by cp.async (a stage's
   codes 64 bytes a row in 80: ldmatrix conflict free; its two scale rows), zeros past M / N and kend; one barrier a tile. The
   staged form's k tile of 32 and two buffers through registers was latency bound: the e4m3 mma 4x bf16's rate, one barrier a 16
   mma (winding's 13829 x 480 x 3456 slower than bf16) */
static void gemm_qtile(sbuf *b, const kern *k, int BM, int BN, int QS, int nthr, const char *kt, const char *st)
{
    const int sbk = gemm_sbk(k);
    const long long KP = gemm_kp(k), KB = KP / sbk, N = k->gn, B = k->gb, M = k->gm, KPB = KP / gemm_kpb(k);
    const int kpb = gemm_kpb(k), nbl = QK * kpb / sbk;   /* (scale blocks a stage) */
    const gdir ra = gemm_ra(k);
    for (int op = 0; op < 2; op++) {
        const int rows = op ? BN : BM;
        const long long R = op ? N : M, RP = gemm_rp(R), c0 = op ? (long long)gemm_qb0(k) : 0;
        long long cb = op ? (long long)QS * BM * QR : 0, sb0 = (long long)QS * (BM + BN) * QR + (op ? (long long)QS * nbl * BM : 0);
        const char *r0 = op ? "n0" : "m0";
        if (ra.on && !op) {   /* (A's bf16 k tile as it lies: 8 chunks of 16 bytes a row, zeros past M and kend) */
            for (int j = 0; j < rows * 8; j += nthr) {
                sb(b, "        {\n            const int e = threadIdx.x + %d, rr = e >> 3, ch = e & 7;\n", j);
                if (rows * 8 - j < nthr) sb(b, "            if (e < %d) {\n", rows * 8);
                sb(b, "            const int64_t kk = %s + ch * 8, row = m0 + rr, nb = row < %lldll ? (kend - kk) * 2 : 0;\n", kt, M);
                sb(b, "            const uint32_t d = (uint32_t)__cvta_generic_to_shared(qsm + ((%s) * %d + rr) * %d + ch * 16);\n", st, BM, RAR);
                sb(b, "            asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(d), \"l\"((const uint16_t *)b%d + (nb > 0 ? %lldll + v0 * %lldll + row * %lldll + kk : 0)), \"r\"((int)(nb > 16 ? 16 : nb > 0 ? nb : 0)) : \"memory\");\n",
                   ra.s, (long long)ra.c0, (long long)ra.bs, (long long)ra.ld);
                if (rows * 8 - j < nthr) sb(b, "            }\n");
                sb(b, "        }\n");
            }
            continue;
        }
        if (ra.on) cb = (long long)QS * BM * RAR, sb0 = cb + (long long)QS * BN * QR;
        const gqd qd = gemm_qd(k);
        if (qd.on && !op) {   /* (codes as they lie; the scales by gemm_qdsc) */
            for (int j = 0; j < rows * 4; j += nthr) {
                sb(b, "        {\n            const int e = threadIdx.x + %d, rr = e >> 2, ch = e & 3;\n", j);
                if (rows * 4 - j < nthr) sb(b, "            if (e < %d) {\n", rows * 4);
                sb(b, "            const int64_t kk = %s + ch * %d, row = m0 + rr;\n            const int ok = row < %lldll && kk < kend;\n", kt, 16 * kpb, M);
                sb(b, "            const uint32_t d = (uint32_t)__cvta_generic_to_shared(qsm + ((%s) * %d + rr) * %d + ch * 16);\n", st, rows, QR);
                sb(b, "            asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(d), \"l\"((const uint8_t *)b%d + (ok ? (%lldll + v0 * %lldll + row * %lldll + kk) / %d : 0)), \"r\"(ok ? 16 : 0) : \"memory\");\n",
                   qd.s, (long long)qd.c0, (long long)qd.bs, (long long)qd.ld, kpb);
                if (rows * 4 - j < nthr) sb(b, "            }\n");
                sb(b, "        }\n");
            }
            continue;
        }
        for (int j = 0; j < rows * 4; j += nthr) {   /* codes: 4 chunks of 16 a row */
            sb(b, "        {\n            const int e = threadIdx.x + %d, rr = e >> 2, ch = e & 3;\n", j);
            if (rows * 4 - j < nthr) sb(b, "            if (e < %d) {\n", rows * 4);
            sb(b, "            const int64_t kk = %s + ch * %d, row = %s + rr;\n            const int ok = row < %lldll && kk < kend;\n", kt, 16 * kpb, r0, R);
            sb(b, "            const uint32_t d = (uint32_t)__cvta_generic_to_shared(qsm + %lld + ((%s) * %d + rr) * %d + ch * 16);\n", cb, st, rows, QR);
            sb(b, "            asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(d), \"l\"(qg + %lldll + (v0 * %lldll + (ok ? row : 0)) * %lld + (ok ? kk / %d : 0)), \"r\"(ok ? 16 : 0) : \"memory\");\n",
               c0, R, KPB, kpb);
            if (rows * 4 - j < nthr) sb(b, "            }\n");
            sb(b, "        }\n");
        }
        /* scales: nbl rows (k32 blocks) of rows bytes, 16 a copy */
        for (int j = 0; j < nbl * rows / 16; j += nthr) {   /* (nvfp4's 8 rows: more copies than threads in the small blocks) */
            sb(b, "        if (threadIdx.x + %d < %d) {\n            const int e = threadIdx.x + %d, h = e / %d, c16 = e %% %d;\n", j, nbl * rows / 16, j, rows / 16, rows / 16);
            sb(b, "            const int64_t kb = %s / %d + h;\n            const int ok = kb * %d < kend && %s + c16 * 16 < %lld;\n", kt, sbk, sbk, r0, RP);
            sb(b, "            const uint32_t d = (uint32_t)__cvta_generic_to_shared(qsm + %lld + ((%s) * %d + h) * %d + c16 * 16);\n", sb0, st, nbl, rows);
            sb(b, "            asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(d), \"l\"(qg + %lldll + (v0 * %lld + (ok ? kb : 0)) * %lld + %s + c16 * 16), \"r\"(ok ? 16 : 0) : \"memory\");\n",
               c0 + B * R * KPB, KB, RP, r0);
            sb(b, "        }\n");
        }
    }
    sb(b, "        asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n");
}
/* a direct A's scales of stage kt: rows x nbl bytes, a thread's few into registers qs_<j> (load) or from them into stage st (store) */
static void gemm_qdsc(sbuf *b, const kern *k, int BM, int nbl, int nthr, long long AS, int load, const char *kt, const char *st)
{
    const gqd qd = gemm_qd(k);
    for (int j = 0, n = 0; j < BM * nbl; j += nthr, n++) {
        sb(b, "        {\n            const int e = threadIdx.x + %d, r = e %% %d, h = e / %d;\n", j, BM, BM);
        if (BM * nbl - j < nthr) sb(b, "            if (e < %d)\n", BM * nbl);
        if (load)
            sb(b, "            { const int64_t row = m0 + r, kb = %s / 32 + h; qs_%d = row < %lldll && kb * 32 < kend ? ((const uint8_t *)b%d)[%lldll + (%lldll + v0 * %lldll + row * %lldll) / 32 + kb] : 0; }\n",
               kt, n, (long long)k->gm, qd.s, (long long)qd.so, (long long)qd.c0, (long long)qd.bs, (long long)qd.ld);
        else sb(b, "            qsm[%lld + ((%s) * %d + h) * %d + r] = (uint8_t)qs_%d;\n", AS, st, nbl, BM, n);
        sb(b, "        }\n");
    }
}
static void emit_gemm_mxq(sbuf *b, const jprog *p, const kern *k, const gcfg *c, int NW, int MT, int NTL)
{
    const int BM = c->bm, BN = c->bn, QS = gemm_qs(k, c);
    const int kpb = gemm_kpb(k), pk = gemm_f4p(k), qk = QK * kpb, nbl = qk / gemm_sbk(k), nv = gemm_nv(k);   /* (k a stage, its scale blocks) */
    const gdir ra = gemm_ra(k);
    long long BQ = (long long)QS * BM * QR, AS = (long long)QS * (BM + BN) * QR, BS = AS + (long long)QS * nbl * BM, AC = 0;
    if (ra.on) BQ = (long long)QS * BM * RAR, BS = BQ + (long long)QS * BN * QR, AC = BS + (long long)QS * 2 * BN, AS = AC + (long long)BM * QR;
    sb(b, "    const uint8_t *const qg = (const uint8_t *)(b%d + %lldll);\n", k->part - 1, (long long)gemm_qoff(p, k));
    sb(b, "    extern __shared__ __align__(16) uint8_t qsm[];   /* (%d stages) */\n", QS);
    const int qdo = gemm_qd(k).on;
    /* NWC_GEMM_DUO=1: two 64-k stages an iteration, one wait and one barrier for both (a 64-k stage's barrier per 2 k32 halves
       of mma: the hypothesis behind fc1 / fc2 at x2.4 / x3 their floor). The ring loads the pair just freed, QS - 2 stages
       ahead; an even ring of 4 or more, A through the ring (not a direct A's scales, not the bf16 A rounded in the block) */
    static int pre = -1;   /* (NWC_GEMM_DUO) */
    if (pre < 0) pre = getenv("NWC_GEMM_DUO") && !strcmp(getenv("NWC_GEMM_DUO"), "1");
    const int pr = pre && !qdo && !ra.on && QS >= 4 && QS % 2 == 0;
    /* NWC_GEMM_ABL=bits (measuring only: wrong results): 1 the scales a constant (no shared scale loads), 2 the second k32 half
       reuses the first's operands (half the ldmatrix), 4 no mma, 8 no ring loads in the loop (e4m3, not nv / packed) */
    static int abl = -1;
    if (abl < 0) abl = getenv("NWC_GEMM_ABL") ? atoi(getenv("NWC_GEMM_ABL")) : 0;
    const int ab = nv || pk ? 0 : abl;
    if (qdo) {
        sb(b, "    uint32_t");
        for (int j = 0, n = 0; j < BM * nbl; j += 32 * NW, n++) sb(b, "%s qs_%d = 0", n ? "," : "", n);
        sb(b, ";\n    int qpw = -1;\n");
    }
    for (int s0 = 0; s0 < QS - 1 - pr; s0++) {
        sb(b, "    {\n        const int64_t kt = kbeg + %d;\n", s0 * qk);
        char st[8];
        snprintf(st, sizeof st, "%d", s0);
        gemm_qtile(b, k, BM, BN, QS, 32 * NW, "kt", st);
        if (qdo) gemm_qdsc(b, k, BM, nbl, 32 * NW, AS, 1, "kt", st), gemm_qdsc(b, k, BM, nbl, 32 * NW, AS, 0, "kt", st);
        sb(b, "    }\n");
    }
    if (pr) {   /* (stages s, s + 1 at rs, rs + 1; the pair s - 2, s - 1 freed by the barrier loads s + QS - 2, s + QS - 1) */
        sb(b, "    int rs = 0;\n    for (int64_t k0 = kbeg; k0 < kend; k0 += %d) {\n", 2 * qk);
        sb(b, "        asm volatile(\"cp.async.wait_group %d;\" ::: \"memory\");\n        __syncthreads();\n", QS - 4);
        for (int u = 0; u < 2; u++) {
            sb(b, "        {\n            const int64_t kt = k0 + %d;\n            const int ws = (rs == 0 ? %d : rs - 2) + %d;\n", (QS - 2 + u) * qk, QS - 2, u);
            sb(b, "            if (kt < kend%s) {\n", ab & 8 ? " && 0" : "");
            gemm_qtile(b, k, BM, BN, QS, 32 * NW, "kt", "ws");
            sb(b, "            } else asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n        }\n");
        }
    } else {
    sb(b, "    int rs = 0;\n    for (int64_t k0 = kbeg; k0 < kend; k0 += %d) {\n", qk);
    sb(b, "        asm volatile(\"cp.async.wait_group %d;\" ::: \"memory\");\n        __syncthreads();\n", QS - 2);
    sb(b, "        {\n            const int64_t kt = k0 + %d;\n            const int ws = rs == 0 ? %d : rs - 1;\n", (QS - 1) * qk, QS - 1);
    if (qdo) {   /* (the last stage's scales, loaded an iteration ago, before this barrier's successor reads them) */
        sb(b, "            if (qpw >= 0) {\n");
        gemm_qdsc(b, k, BM, nbl, 32 * NW, AS, 0, "kt", "qpw");
        sb(b, "            }\n            qpw = -1;\n");
    }
    sb(b, "            if (kt < kend%s) {\n", ab & 8 ? " && 0" : "");
    gemm_qtile(b, k, BM, BN, QS, 32 * NW, "kt", "ws");
    if (qdo) gemm_qdsc(b, k, BM, nbl, 32 * NW, AS, 1, "kt", "ws"), sb(b, "            qpw = ws;\n");
    sb(b, "            } else asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n        }\n");
    }
    for (int u = 0; u <= pr; u++) {   /* (pr: stage rs, then rs + 1 where k0 + 64 is in the range) */
    const char *rsx = u ? "(rs + 1)" : "rs";
    if (u) sb(b, "        if (k0 + %d < kend) {\n", qk);
    if (ra.on) {   /* (A's stage rs rounded into the codes and scales: 8 lanes a row's block of 32, 4 values each) */
        const int ga = k->gfa ? k->gfa : k->gmx;
        sb(b, "        for (int i = threadIdx.x; i < %d; i += %d) {\n", BM * 16, 32 * NW);
        sb(b, "            const int r = i >> 4, bl = i >> 3 & 1, sub = i & 7;\n");
        sb(b, "            const uint2 u = *(const uint2 *)(qsm + (rs * %d + r) * %d + (bl * 32 + sub * 4) * 2);\n", BM, RAR);
        sb(b, "            float x0 = nwc_mx_ftz(nwc_float(u.x << 16)), x1 = nwc_mx_ftz(nwc_float(u.x & 0xffff0000u)), x2 = nwc_mx_ftz(nwc_float(u.y << 16)), x3 = nwc_mx_ftz(nwc_float(u.y & 0xffff0000u));\n");
        sb(b, "            uint32_t am = max(max(nwc_bits(x0) & 0x7fffffffu, nwc_bits(x1) & 0x7fffffffu), max(nwc_bits(x2) & 0x7fffffffu, nwc_bits(x3) & 0x7fffffffu));\n");
        sb(b, "            am = max(am, __shfl_xor_sync(0xffffffffu, am, 1)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 2)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 4));\n");
        sb(b, "            const int qe = nwc_mx_e(am, %d);\n            const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n", ga == 2);
        if (ga == 2) sb(b, "            x0 = nwc_q_e2m1(x0 * qm, 0.f, 0), x1 = nwc_q_e2m1(x1 * qm, 0.f, 0), x2 = nwc_q_e2m1(x2 * qm, 0.f, 0), x3 = nwc_q_e2m1(x3 * qm, 0.f, 0);\n");
        else if (ga == 3) sb(b, "            x0 = nwc_q_e5m2(x0 * qm), x1 = nwc_q_e5m2(x1 * qm), x2 = nwc_q_e5m2(x2 * qm), x3 = nwc_q_e5m2(x3 * qm);\n");
        else sb(b, "            x0 *= qm, x1 *= qm, x2 *= qm, x3 *= qm;\n");
        sb(b, "            *(uint32_t *)(qsm + %lld + r * %d + bl * 32 + sub * 4) = nwc_enc_e4m3(x0) | nwc_enc_e4m3(x1) << 8 | nwc_enc_e4m3(x2) << 16 | nwc_enc_e4m3(x3) << 24;\n", AC, QR);
        sb(b, "            if (!sub) qsm[%lld + bl * %d + r] = (uint8_t)(qe + 127);\n        }\n        __syncthreads();\n", AS, BM);
        sb(b, "        const uint32_t sa = (uint32_t)__cvta_generic_to_shared(qsm + %lld + (wm + (l & 15)) * %d + (l >> 4) * 16);\n", AC, QR);
    } else
    sb(b, "        const uint32_t sa = (uint32_t)__cvta_generic_to_shared(qsm + (%s * %d + wm + (l & 15)) * %d + (l >> 4) * 16);\n", rsx, BM, QR);
    sb(b, "        const uint32_t sbb = (uint32_t)__cvta_generic_to_shared(qsm + %lld + (%s * %d + wn + (l & 7) + (l >> 4) * 8) * %d + (l >> 3 & 1) * 16);\n", BQ, rsx, BN, QR);
    sb(b, "        const uint8_t *const qa = qsm + %lld + %s * %d, *const qb = qsm + %lld + %s * %d;\n", AS, ra.on ? "rs" : rsx, ra.on ? 0 : nbl * BM, BS, rsx, nbl * BN);
    for (int h = 0; h < 2 - !!(ab & 2); h++) {
        sb(b, "        {\n");
        for (int i = 0; i < MT; i++) {
            sb(b, "            uint32_t a%d_0, a%d_1, a%d_2, a%d_3;\n            asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(a%d_0), \"=r\"(a%d_1), \"=r\"(a%d_2), \"=r\"(a%d_3) : \"r\"(sa));\n",
               i, i, i, i, i * 16 * QR + h * 32, i, i, i, i);
            if (nv) {   /* (4 scales a k64 step, byte j the 16 j) */
                sb(b, "            const uint32_t sa%d = 0", i);
                for (int q4 = 0; q4 < 4; q4++) sb(b, " | (uint32_t)qa[%d + wm + %d + g + 8 * (t & 1)] << %d", (4 * h + q4) * BM, i * 16, 8 * q4);
                sb(b, ";\n");
            } else if (pk) sb(b, "            const uint32_t sa%d = qa[%d + wm + %d + g + 8 * (t & 1)] | (uint32_t)qa[%d + wm + %d + g + 8 * (t & 1)] << 8;\n", i, 2 * h * BM, i * 16, (2 * h + 1) * BM, i * 16);
            else if (ab & 1) sb(b, "            const uint32_t sa%d = 127u;\n", i);
            else sb(b, "            const uint32_t sa%d = qa[%d + wm + %d + g + 8 * (t & 1)];\n", i, h * BM, i * 16);
        }
        for (int j = 0; j < NTL; j += 2)
            sb(b, "            uint32_t b%d_0, b%d_1, b%d_0, b%d_1;\n            asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b%d_0), \"=r\"(b%d_1), \"=r\"(b%d_0), \"=r\"(b%d_1) : \"r\"(sbb));\n",
               j, j, j + 1, j + 1, j * 8 * QR + h * 32, j, j, j + 1, j + 1);
        for (int j = 0; j < NTL; j++)
            if (nv) {
                sb(b, "            const uint32_t sb%d = 0", j);
                for (int q4 = 0; q4 < 4; q4++) sb(b, " | (uint32_t)qb[%d + wn + %d + g] << %d", (4 * h + q4) * BN, j * 8, 8 * q4);
                sb(b, ";\n");
            } else if (pk) sb(b, "            const uint32_t sb%d = qb[%d + wn + %d + g] | (uint32_t)qb[%d + wn + %d + g] << 8;\n", j, 2 * h * BN, j * 8, (2 * h + 1) * BN, j * 8);
            else if (ab & 1) sb(b, "            const uint32_t sb%d = 127u;\n", j);
            else sb(b, "            const uint32_t sb%d = qb[%d + wn + %d + g];\n", j, h * BN, j * 8);
        for (int rr = 0; rr < 1 + !!(ab & 2); rr++)
        for (int i = 0; !(ab & 4) && i < MT; i++)
            for (int j = 0; j < NTL; j++)
                sb(b, "            asm(\"mma.sync.aligned.%s.block_scale.%s.%s {%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3}, %%10, {0, 0}, %%11, {0, 0};\"\n"
                      "                : \"+f\"(d%d_%d_0), \"+f\"(d%d_%d_1), \"+f\"(d%d_%d_2), \"+f\"(d%d_%d_3)\n"
                      "                : \"r\"(a%d_0), \"r\"(a%d_1), \"r\"(a%d_2), \"r\"(a%d_3), \"r\"(b%d_0), \"r\"(b%d_1), \"r\"(sa%d), \"r\"(sb%d));\n",
                   nv ? "m16n8k64.row.col.kind::mxf4nvf4" : pk ? "m16n8k64.row.col.kind::mxf4" : "m16n8k32.row.col.kind::mxf8f6f4",
                   nv ? "scale_vec::4X.f32.e2m1.e2m1.f32" : pk ? "scale_vec::2X.f32.e2m1.e2m1.f32" : "scale_vec::1X.f32.e4m3.e4m3.f32", nv ? "ue4m3" : "ue8m0",
                   i, j, i, j, i, j, i, j, i, i, i, i, j, j, i, j);
        sb(b, "        }\n");
    }
    if (u) sb(b, "        }\n");
    }
    if (pr) sb(b, "        rs = rs == %d ? 0 : rs + 2;\n    }\n", QS - 2);
    else sb(b, "        rs = rs == %d ? 0 : rs + 1;\n    }\n", QS - 1);
    if (nv) {   /* (the per-tensor scales, the pre-pass's) */
        sb(b, "    {\n        const float *const gq = (const float *)(qg + %lldll);\n        const float gab = gq[0] * gq[1];\n", (long long)gemm_qgo(k) + 4 * 2 * GQA);
        for (int i = 0; i < MT; i++)
            for (int j = 0; j < NTL; j++) sb(b, "        d%d_%d_0 *= gab, d%d_%d_1 *= gab, d%d_%d_2 *= gab, d%d_%d_3 *= gab;\n", i, j, i, j, i, j, i, j);
        sb(b, "    }\n");
    }
}
/* a GEMM's output element (v1, v2) = (e1, e2) of value v; symmetric (kern gsym): also at (v2, v1) when that falls in a tile
   the kernel skips (every element stored once: a skipped tile's elements mirror kept ones) */
static char *gpair_text(const kern *k, int ex, int ind);
static void gemm_store(sbuf *b, const kern *k, const gcfg *c, const char *stor, const char *e1, const char *e2, const char *v, int dsplit)
{
    sb(b, "    {\n        const int64_t v1 = %s, v2 = %s;\n", e1, e2);
    if (k->gsplit) {   /* (lower.c find_gsplits: oex at column v2, oex2 at v2 + gsplit, of the accumulator ev; no partials, ksplit) */
        sb(b, "        if (v1 < %lldll && v2 < %lldll) {\n            const float ev = %s;\n", (long long)k->gm, (long long)k->gn, v);
        for (int h = 0; h < 2; h++) {
            char *ot = gpair_text(k, h ? k->oex2 : k->oex, 20);
            sb(b, "            {\n                float zv;\n                {\n%s                    zv = t%d;\n                }\n", ot, h ? k->oex2 : k->oex);
            free(ot);
            emit_sub(b, k, h ? k->gout2 : k->gout, 16);
            sb(b, stor, k->out, h ? k->gout2 : k->gout, "zv");
            sb(b, "            }\n");
        }
        sb(b, "        }\n    }\n");
        return;
    }
    sb(b, "        if (v1 < %lldll && v2 < %lldll) {\n", (long long)k->gm, (long long)k->gn);
    emit_sub(b, k, k->gout, 12);
    if (dsplit) sb(b, stor, k->gout, v);   /* (a split's partial: emit_cu_gemm_fin sums them, and mirrors) */
    else sb(b, stor, k->out, k->gout, v);
    sb(b, "        }\n");
    if (k->gsym && !dsplit) {
        sb(b, "        if (v1 < %lldll && v2 < %lldll && v2 / %d * %d >= (v1 / %d + 1) * %d) {\n", (long long)k->gm, (long long)k->gn, c->bm, c->bm, c->bn, c->bn);
        sb(b, "            const int64_t w1 = v1;\n            {\n            const int64_t v1 = v2, v2 = w1;\n");
        emit_sub(b, k, k->gout, 12);
        sb(b, stor, k->out, k->gout, v);
        sb(b, "            }\n        }\n");
    }
    sb(b, "    }\n");
}
/* an output stored in pairs: columns 2t, 2t + 1 one 8-byte (bf16: 4-byte) store, where the output's index is the column plus
   multiples of 2 (an f32 or bf16 slot, no split, symmetry or row statistics). NWC_GEMM_ST2=0: element by element */
static int t5_lin(const xpool *p, int e, int64_t m, int64_t co[4], int64_t *c);
static int gemm_st2(const jprog *p, const kern *k, const gcfg *c)
{
    const char *e = getenv("NWC_GEMM_ST2");
    if ((e && !strcmp(e, "0")) || c->split > 1 || k->gsym || k->gpair || k->gsplit || k->rs || k->gn % 2) return 0;
    const int dt = (int)p->slot[k->out].dt;
    if (dt != NT_F32 && dt != ST_BF16) return 0;
    int64_t co[4] = {0, 0, 0, 0}, c0 = 0;
    return t5_lin(&k->p, k->gout, 1, co, &c0) && co[2] == 1 && co[0] % 2 == 0 && co[1] % 2 == 0 && co[3] == 0 && c0 % 2 == 0;
}
static void gemm_store2(sbuf *b, const jprog *p, const kern *k, const char *e1, const char *e2, const char *v, const char *vb)
{
    sb(b, "    {\n        const int64_t v1 = %s, v2 = %s;\n", e1, e2);
    sb(b, "        if (v1 < %lldll && v2 < %lldll) {\n", (long long)k->gm, (long long)k->gn);
    emit_sub(b, k, k->gout, 12);
    if ((int)p->slot[k->out].dt == ST_BF16) sb(b, "            *(uint32_t *)(b%d + t%d) = (uint32_t)nwc_stbf(%s) | (uint32_t)nwc_stbf(%s) << 16;\n", k->out, k->gout, v, vb);
    else   /* (inline: mcc stores a float2 as two words) */
        sb(b, "            asm volatile(\"st.global.v2.f32 [%%0], {%%1, %%2};\" :: \"l\"(b%d + t%d), \"f\"(%s), \"f\"(%s) : \"memory\");\n", k->out, k->gout, v, vb);
    sb(b, "        }\n    }\n");
}
/* a paired GEMM's epilogue (kern gpair, lower.c find_gpairs): the accumulators v (column e2, even) and vb (e2 + 1) are the
   original product's columns e2 / 2 and e2 / 2 + gpair; the stored value oex of them (its loads epi / epi2) at column v2 = e2 / 2 */
static char *gpair_text(const kern *k, int ex, int ind)
{
    char *s = nwc_cu_sub(k, ex, ind), tok[2][64];
    const int tl[2] = {nwc_cu_load_text(tok[0], sizeof tok[0], k->p.prog, k->out, k->p.x[k->epi].b),
                       nwc_cu_load_text(tok[1], sizeof tok[1], k->p.prog, k->out, k->p.x[k->epi2].b)};
    sbuf o = {0};
    sb(&o, "%s", "");
    for (const char *q = s; *q;) {
        int hit = 0;
        for (int j = 0; j < 2 && !hit; j++)
            if (tl[j] > 0 && !strncmp(q, tok[j], (size_t)tl[j]) && (q == s || !(isalnum((unsigned char)q[-1]) || q[-1] == '_'))) sb(&o, j ? "ev2" : "ev"), q += tl[j], hit = 1;
        if (!hit) sb(&o, "%c", *q++);
    }
    free(s);
    return o.s;
}
static void gemm_store_pair(sbuf *b, const kern *k, const char *stor, const char *e1, const char *e2, const char *v, const char *vb)
{
    sb(b, "    {\n        const int64_t v1 = %s, v2 = (%s) / 2;\n", e1, e2);
    sb(b, "        if (v1 < %lldll && v2 < %lldll) {\n            float zv;\n            {\n", (long long)k->gm, (long long)k->gpair);
    char *ot = gpair_text(k, k->oex, 16);
    sb(b, "                const float ev = %s, ev2 = %s;\n%s                zv = t%d;\n            }\n", v, vb, ot, k->oex);
    free(ot);
    emit_sub(b, k, k->gout, 12);
    sb(b, stor, k->out, k->gout, "zv");
    sb(b, "        }\n    }\n");
}
/* a paired GEMM's output stored MX e4m3 (lower.c gemm_mx_store: fc1's SwiGLU product, read only as the A of block-scaled
   GEMMs - fc2 - which then read its codes as they lie, emit.c gemm_qd): the epilogue's values go to a [BM][BN / 2] f32 tile in
   the ring's shared memory (its stages drained), each rounded to bf16 first (the bits the bf16 store and fc2's pre-pass gave;
   NWC_GEMM_MXST_BF=0: not), then 8 lanes a block of 32 columns: their maximum, the block's scale, 4 codes a lane - one 4-byte
   store each, the 8 lanes' 32 bytes adjacent - and the scale byte (row-major, a byte a 32, after the codes) */
static int gemm_mxst(const kern *k) { return k->gpair && k->p.prog && (int)k->p.prog->slot[k->out].dt == ST_MX8; }
static int gemm_mxst_zw(const gcfg *c) { return c->bn / 2 + 4; }   /* (the tile's row: padded a float4) */
static int gemm_mxst_fits(const kern *k, const gcfg *c)
{
    return c->split == 1 && (c->bn / 2) % 32 == 0 && gemm_mqok(k, c) && (int64_t)c->bm * gemm_mxst_zw(c) * 4 <= (int64_t)gemm_qs_n(k, c, gemm_qs(k, c));
}
static void gemm_mxst_pair(sbuf *b, const kern *k, const gcfg *c, const char *e1, const char *e2, const char *v, const char *vb)
{
    static int bfe = -1;
    if (bfe < 0) bfe = !(getenv("NWC_GEMM_MXST_BF") && !strcmp(getenv("NWC_GEMM_MXST_BF"), "0"));
    sb(b, "    {\n        const int64_t v1 = %s, v2 = (%s) / 2;\n", e1, e2);
    sb(b, "        if (v1 < %lldll && v2 < %lldll) {\n            float zv;\n            {\n", (long long)k->gm, (long long)k->gpair);
    char *ot = gpair_text(k, k->oex, 16);
    sb(b, "                const float ev = %s, ev2 = %s;\n%s                zv = t%d;\n            }\n", v, vb, ot, k->oex);
    free(ot);
    sb(b, "            zt[(int)(v1 - m0) * %d + (int)(v2 - n0 / 2)] = %s;\n        }\n    }\n", gemm_mxst_zw(c), bfe ? "nwc_float((uint32_t)nwc_stbf(zv) << 16)" : "zv");
}
static void gemm_mxst_flush(sbuf *b, const kern *k, const gcfg *c, int nthr)
{
    const int ZW = gemm_mxst_zw(c), NB = c->bn / 64, H = (int)k->gpair;
    const long long so = (long long)nwc_slot_so(&k->p.prog->slot[k->out]);
    sb(b, "    __syncthreads();\n");
    sb(b, "    for (int e = threadIdx.x; e < %d; e += %d) {\n", c->bm * NB * 8, nthr);
    sb(b, "        const int sub = e & 7, cb = (e >> 3) %% %d, r = (e >> 3) / %d;\n", NB, NB);
    sb(b, "        const int64_t v1 = m0 + r, v2 = n0 / 2 + cb * 32;\n");
    sb(b, "        const float4 x = *(const float4 *)&zt[r * %d + cb * 32 + sub * 4];\n", ZW);
    sb(b, "        float x0 = nwc_mx_ftz(x.x), x1 = nwc_mx_ftz(x.y), x2 = nwc_mx_ftz(x.z), x3 = nwc_mx_ftz(x.w);\n");
    sb(b, "        uint32_t am = max(max(nwc_bits(x0) & 0x7fffffffu, nwc_bits(x1) & 0x7fffffffu), max(nwc_bits(x2) & 0x7fffffffu, nwc_bits(x3) & 0x7fffffffu));\n");
    sb(b, "        am = max(am, __shfl_xor_sync(0xffffffffu, am, 1)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 2)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 4));\n");
    sb(b, "        const int qe = nwc_mx_e(am, 0);\n        const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n");
    sb(b, "        x0 *= qm, x1 *= qm, x2 *= qm, x3 *= qm;\n");
    sb(b, "        if (v1 < %lldll && v2 < %dll) {\n", (long long)k->gm, H);
    emit_sub(b, k, k->gout, 12);
    sb(b, "            *(uint32_t *)(b%d + t%d + sub * 4) = nwc_enc_e4m3(x0) | nwc_enc_e4m3(x1) << 8 | nwc_enc_e4m3(x2) << 16 | nwc_enc_e4m3(x3) << 24;\n", k->out, k->gout);
    sb(b, "            if (!sub) b%d[%lldll + t%d / 32] = (uint8_t)(qe + 127);\n        }\n    }\n", k->out, so, k->gout);
}
/* ... from registers where a warp's columns are whole blocks (64 accumulator columns: 8 mma tiles, 32 stored columns): row r's
   block of 32 is lanes 4g..4g+3's 8 values each (columns t, t + 4, .. of it); their maximum over the 4 lanes, the codes, then 3
   shuffles hand lane t columns 8t..8t+7 (from each lane its codes of tiles 2t and 2t + 1) - one 8-byte store a lane, the quad's
   32 bytes adjacent; no tile in shared memory, no barrier (the smem form made fc1 2.03 ms a window slower: one block an SM) */
/* (st: NWC_GEMM_EHOIST=1, the stores deferred into st after every call's values, and the pair's expression guarded by the column
   alone where it reads nothing by row: its column operands - fc1's two bias loads an element - the same loads in every call, none
   of them behind a byte store; id the call's number) */
static void gemm_mxst_regs(sbuf *b, const kern *k, int i, int h, int bb, sbuf *st, int id)
{
    static int bfe = -1;
    if (bfe < 0) bfe = !(getenv("NWC_GEMM_MXST_BF") && !strcmp(getenv("NWC_GEMM_MXST_BF"), "0"));
    const long long so = (long long)nwc_slot_so(&k->p.prog->slot[k->out]), H = (long long)k->gpair, M = (long long)k->gm;
    /* NWC_GEMM_EABL=bits (measuring only: wrong results): 1 the pair's expression ev * ev2 (not the net's, SwiGLU), 2 the stores
       kept but never taken */
    static int eab = -1;
    if (eab < 0) eab = getenv("NWC_GEMM_EABL") ? atoi(getenv("NWC_GEMM_EABL")) : 0;
    sb(b, "    {\n        const int64_t v1 = m0 + wm + %d + g, c0 = (n0 + wn + %d) / 2;\n        float z0, z1, z2, z3, z4, z5, z6, z7;\n", i * 16 + 8 * h, bb * 64);
    for (int jj = 0; jj < 8; jj++) {
        sb(b, "        {\n            const int64_t v2 = c0 + %d + t;\n            float zv = 0.0f;\n", 4 * jj);
        static int efa = -1;   /* (NWC_GEMM_EFAST=1: the pair's exp and sigmoid in fast math, __expf / __fdividef: a numerics change) */
        if (efa < 0) efa = getenv("NWC_GEMM_EFAST") && !strcmp(getenv("NWC_GEMM_EFAST"), "1");
        fast_on = efa;
        char *ot = gpair_text(k, k->oex, 16);
        fast_on = 0;
        if (st && !strstr(ot, "v1")) sb(b, "            if (v2 < %lldll) {\n", H);
        else sb(b, "            if (v1 < %lldll && v2 < %lldll) {\n", M, H);
        if (eab & 1) sb(b, "                const float ev = d%d_%d_%d, ev2 = d%d_%d_%d;\n                zv = ev * ev2;\n            }\n", i, bb * 8 + jj, 2 * h, i, bb * 8 + jj, 2 * h + 1);
        else sb(b, "                const float ev = d%d_%d_%d, ev2 = d%d_%d_%d;\n%s                zv = t%d;\n            }\n", i, bb * 8 + jj, 2 * h, i, bb * 8 + jj, 2 * h + 1, ot, k->oex);
        free(ot);
        sb(b, "            z%d = nwc_mx_ftz(%s);\n        }\n", jj, bfe ? "nwc_float((uint32_t)nwc_stbf(zv) << 16)" : "zv");
    }
    sb(b, "        uint32_t am = 0;\n");
    for (int jj = 0; jj < 8; jj++) sb(b, "        am = max(am, nwc_bits(z%d) & 0x7fffffffu);\n", jj);
    sb(b, "        am = max(am, __shfl_xor_sync(0xffffffffu, am, 1)); am = max(am, __shfl_xor_sync(0xffffffffu, am, 2));\n");
    sb(b, "        const int qe = nwc_mx_e(am, 0);\n        const float qm = nwc_float((uint32_t)(127 - qe) << 23);\n");
    for (int pp = 0; pp < 4; pp++) sb(b, "        const uint32_t p%d = nwc_enc_e4m3(z%d * qm) | nwc_enc_e4m3(z%d * qm) << 8;\n", pp, 2 * pp, 2 * pp + 1);
    sb(b, "        uint32_t lo = 0, hi = 0;\n");
    for (int r = 0; r < 4; r++) {   /* (round r: lane s sends its pair for lane s ^ r, receives lane t ^ r's pair for t) */
        sb(b, "        {\n            const int d = t ^ %d;\n            const uint32_t sp = d == 0 ? p0 : d == 1 ? p1 : d == 2 ? p2 : p3;\n", r);
        if (r) sb(b, "            const uint32_t rv = __shfl_xor_sync(0xffffffffu, sp, %d);\n", r);
        else sb(b, "            const uint32_t rv = sp;\n");
        sb(b, "            lo |= (rv & 255u) << (8 * d), hi |= (rv >> 8 & 255u) << (8 * d);\n        }\n");
    }
    if (st) {
        sb(b, "        sl%d = lo, sh%d = hi, sq%d = (uint32_t)qe, sv%d = v1, sc%d = c0;\n    }\n", id, id, id, id, id);
        sb(st, "    if (sv%d < %lldll && sc%d + 8 * t < %lldll) {\n        const int64_t v1 = sv%d, v2 = sc%d + 8 * t;\n", id, M, id, H, id, id);
        emit_sub(st, k, k->gout, 8);
        sb(st, "        *(uint2 *)(b%d + t%d) = make_uint2(sl%d, sh%d);\n        if (!t) b%d[%lldll + t%d / 32] = (uint8_t)(sq%d + 127u);\n    }\n", k->out, k->gout, id, id, k->out,
           so, k->gout, id);
        return;
    }
    sb(b, "        if (v1 < %lldll && c0 + 8 * t < %lldll%s) {\n            const int64_t v2 = c0 + 8 * t;\n", M, H, eab & 2 ? " && (lo ^ hi) == 0x9e3779b9u" : "");
    emit_sub(b, k, k->gout, 12);
    sb(b, "            *(uint2 *)(b%d + t%d) = make_uint2(lo, hi);\n            if (!t) b%d[%lldll + t%d / 32] = (uint8_t)(qe + 127);\n        }\n    }\n", k->out, k->gout, k->out, so, k->gout);
}
/* an operand read straight from its slot (tc5_direct): element (v0, row, k) at c0 + bs v0 + ld row + k of slot s, f32 or bf16
   (t5dir, declared before emit_cu_gemm_pre) */
/* e as a sum of integer multiples of variables 0..3 and a constant (co[v], *c); 0 if it is not one */
static int t5_lin(const xpool *p, int e, int64_t m, int64_t co[4], int64_t *c)
{
    const xn *x = &p->x[e];
    if (x->k == X_CI) return *c += m * x->i, 1;
    if (x->k == X_VAR) return x->a < 4 ? (co[x->a] += m, 1) : 0;
    if (x->k != X_BIN || x->ty != TY_I) return 0;
    if (x->op == B_ADD) return t5_lin(p, x->a, m, co, c) && t5_lin(p, x->b, m, co, c);
    if (x->op == B_SUB) return t5_lin(p, x->a, m, co, c) && t5_lin(p, x->b, -m, co, c);
    if (x->op == B_MUL && p->x[x->b].k == X_CI) return t5_lin(p, x->a, m * p->x[x->b].i, co, c);
    if (x->op == B_MUL && p->x[x->a].k == X_CI) return t5_lin(p, x->b, m * p->x[x->a].i, co, c);
    return 0;
}
/* the operand root (row variable rv, the other operand's ov) a load of an f32 or bf16 slot along k (unit stride), its rows and
   batches 16-byte aligned, k a multiple of 8 (a 16-byte chunk of 8 values is in the k range or out of it): NWC_TC5D=0 never */
static int tc5_direct(const jprog *p, const kern *k, int root, int rv, int ov, t5dir *d)
{
    const char *e = getenv("NWC_TC5D");
    const xn *x = &k->p.x[root];
    if ((e && !strcmp(e, "0")) || x->k != X_LOAD || k->gk % 8) return 0;
    const jslot *q = &p->slot[x->a];
    if (q->dt != NT_F32 && (int)q->dt != ST_BF16) return 0;
    int64_t co[4] = {0, 0, 0, 0}, c = 0;
    if (!t5_lin(&k->p, x->b, 1, co, &c) || co[3] != 1 || co[ov] || c < 0 || co[0] < 0 || co[rv] < 0) return 0;
    const int es = q->dt == NT_F32 ? 4 : 2;
    if ((c * es) % 16 || (co[0] * es) % 16 || (co[rv] * es) % 16) return 0;
    /* every element of the operand's range in the slot */
    if (c + co[0] * (k->gb - 1) + co[rv] * ((rv == 1 ? k->gm : k->gn) - 1) + k->gk > q->numel) return 0;
    *d = (t5dir){x->a, es == 2, c, co[0], co[rv]};
    return 1;
}
/* a direct operand's 16-byte chunks of one k tile into stage buffer dst (rows x 64 bf16, the 128-byte swizzle): chunk c of the
   tile is row c / 8, k chunk c % 8, a thread's every NPT-th; bf16 by cp.async (zeros outside the operand), f32 two 16-byte loads
   rounded to bf16 */
static void tc5_dload(sbuf *b, const t5dir *d, int rows, int npt, const char *row0, int64_t rext, const char *dst)
{
    const int n = rows * 8 / npt;
    sb(b, "        for (int i_ = 0; i_ < %d; i_++) {\n", n);
    sb(b, "            const int c_ = threadIdx.x + i_ * %d, r_ = c_ >> 3, q_ = c_ & 7;\n", npt);
    sb(b, "            const int64_t row_ = %s + r_, kk_ = k0 + q_ * 8;\n            const int ok_ = row_ < %lldll && kk_ < kend;\n", row0, (long long)rext);
    sb(b, "            const uint32_t d_ = %s + (uint32_t)(r_ * 128 + ((q_ ^ (r_ & 7)) << 4));\n", dst);
    sb(b, "            const int64_t o_ = ok_ ? %lldll + v0 * %lldll + row_ * %lldll + kk_ : 0;\n", (long long)d->c0, (long long)d->bs, (long long)d->ld);
    if (d->bf)
        sb(b, "            asm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(d_), \"l\"((const uint16_t *)b%d + o_), \"r\"(ok_ ? 16 : 0) : \"memory\");\n", d->s);
    else {
        sb(b, "            float4 x_ = make_float4(0.f, 0.f, 0.f, 0.f), y_ = x_;\n");
        sb(b, "            if (ok_) { x_ = *(const float4 *)((const float *)b%d + o_); y_ = *(const float4 *)((const float *)b%d + o_ + 4); }\n", d->s, d->s);
        sb(b, "            uint32_t u0_, u1_, u2_, u3_;\n");
        sb(b, "            asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%2;\" : \"=r\"(u0_) : \"f\"(x_.y), \"f\"(x_.x));\n");
        sb(b, "            asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%2;\" : \"=r\"(u1_) : \"f\"(x_.w), \"f\"(x_.z));\n");
        sb(b, "            asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%2;\" : \"=r\"(u2_) : \"f\"(y_.y), \"f\"(y_.x));\n");
        sb(b, "            asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%2;\" : \"=r\"(u3_) : \"f\"(y_.w), \"f\"(y_.z));\n");
        sb(b, "            asm volatile(\"st.shared.v4.b32 [%%0], {%%1, %%2, %%3, %%4};\" :: \"r\"(d_), \"r\"(u0_), \"r\"(u1_), \"r\"(u2_), \"r\"(u3_) : \"memory\");\n");
    }
    sb(b, "        }\n");
}
/* bf16 on the 5th-generation tensor cores (sm_100a / sm_103a, GP_TC5): a 128 x BN tile a block, the sums in tensor memory (BN
   columns: lane = row). Warp specialised: NP warps (cfg tm) stage the operands into a ring of ST stages (cfg tn) of 64 k each, in
   the K-major layout with the 128-byte swizzle (row r at r 128 bytes, its 16-byte chunk q at (q ^ r % 8) 16); warp NP's first
   lane issues the tcgen05.mma (M 128, N BN, K 16; 4 a stage) and commits each stage to its `empty` mbarrier, which the stagers
   wait for before they write it again; they arrive on its `full` one when it is written. An operand that is a plain load of an
   f32 / bf16 slot along k (tc5_direct) moves in 16-byte chunks (bf16: cp.async, its arrival one stage later); any other is
   computed element by element (its expression, rounded to bf16). The epilogue: the stagers read the sums (tcgen05.ld 32x32b:
   warp w lanes 32 (w % 4) .., warps 4.. the second half of the columns). */
static void emit_tc5(sbuf *b, const kern *k, const gcfg *c, int dsplit, const char *stor, const jprog *p)
{
    const int BM = 128, BN = c->bn, BK = 64, NP = c->tm, NPT = 32 * NP, ST = c->tn, TB = (BM + BN) * BK * 2, NCOL = BN < 32 ? 32 : BN;
    const uint32_t idesc = 1u << 4 | 1u << 7 | 1u << 10 | (uint32_t)(BN >> 3) << 17 | (uint32_t)(BM >> 4) << 24;
    t5dir da, db;
    const int dA = tc5_direct(p, k, k->ga, 1, 2, &da), dB = tc5_direct(p, k, k->gbx, 2, 1, &db), cpa = (dA && da.bf) || (dB && db.bf);
    sb(b, "#define T5SW(rr, kk) ((rr) * 64 + ((((kk) >> 3) ^ ((rr) & 7)) << 3) + ((kk) & 7))\n");
    sb(b, "    extern __shared__ __align__(1024) uint8_t t5raw[];\n    __shared__ __align__(8) uint64_t t5full[%d], t5empty[%d], t5done;\n    __shared__ uint32_t t5tmem;\n", ST, ST);
    sb(b, "    uint8_t *const t5s = (uint8_t *)(((uintptr_t)t5raw + 1023) & ~(uintptr_t)1023);\n");
    sb(b, "    const int t5w = threadIdx.x >> 5, t5l = threadIdx.x & 31;\n");
    sb(b, "    const uint32_t t5s0 = (uint32_t)__cvta_generic_to_shared(t5s), t5f0 = (uint32_t)__cvta_generic_to_shared(t5full), "
          "t5e0 = (uint32_t)__cvta_generic_to_shared(t5empty), t5d = (uint32_t)__cvta_generic_to_shared(&t5done);\n");
    sb(b, "    if (t5w == 0) {\n        asm volatile(\"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%%0], %d;\" :: \"r\"((uint32_t)__cvta_generic_to_shared(&t5tmem)));\n"
          "        asm volatile(\"tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\");\n    }\n", NCOL);
    sb(b, "    if (threadIdx.x == 0) {\n        for (int i = 0; i < %d; i++) {\n", ST);
    sb(b, "            asm volatile(\"mbarrier.init.shared::cta.b64 [%%0], %d;\" :: \"r\"(t5f0 + 8u * i));\n", NPT);
    sb(b, "            asm volatile(\"mbarrier.init.shared::cta.b64 [%%0], 1;\" :: \"r\"(t5e0 + 8u * i));\n        }\n");
    sb(b, "        asm volatile(\"mbarrier.init.shared::cta.b64 [%%0], 1;\" :: \"r\"(t5d));\n        asm volatile(\"fence.mbarrier_init.release.cluster;\");\n    }\n");
    sb(b, "    asm volatile(\"tcgen05.fence::before_thread_sync;\");\n    __syncthreads();\n    asm volatile(\"tcgen05.fence::after_thread_sync;\");\n");
    sb(b, "    const uint32_t t5tm = t5tmem;\n    const int t5any = kbeg < kend;\n");
    sb(b, "#define T5WAIT(A5_, P5_) do { uint32_t ok_; do asm volatile(\"{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%%1], %%2;\\n selp.u32 %%0, 1, 0, p;\\n}\" : \"=r\"(ok_) : \"r\"(A5_), \"r\"((uint32_t)(P5_)) : \"memory\"); while (!ok_); } while (0)\n");
    sb(b, "#define T5ARRIVE(A5_) asm volatile(\"mbarrier.arrive.shared::cta.b64 _, [%%0];\" :: \"r\"(A5_) : \"memory\")\n");
    /* the stagers */
    sb(b, "    if (threadIdx.x < %d) {\n", NPT);
    ldop la, lb;
    if (!dA) ld_init(&la, k, k->ga, BM, BK, c->aord, NPT, 1, "v1", "m0", k->gm, "a"), ld_pre(b, &la);
    if (!dB) ld_init(&lb, k, k->gbx, BN, BK, c->bord, NPT, 2, "v2", "n0", k->gn, "b"), ld_pre(b, &lb);
    sb(b, "    int t5it = 0;\n    for (int64_t k0 = kbeg; k0 < kend; k0 += %d, t5it++) {\n", BK);
    sb(b, "        const int s_ = t5it %% %d;\n        if (t5it >= %d) T5WAIT(t5e0 + 8u * s_, ((t5it / %d) - 1) & 1);\n", ST, ST, ST);
    sb(b, "        const uint32_t sa_ = t5s0 + (uint32_t)s_ * %du, sb_ = sa_ + %du;\n", TB, BM * BK * 2);
    sb(b, "        uint16_t *const t5A = (uint16_t *)(t5s + (size_t)s_ * %d), *const t5B = t5A + %d;\n", TB, BM * BK);
    const char *cv = "            { uint32_t u; asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%1;\" : \"=r\"(u) : \"f\"(val)); %s[T5SW(rr, kk)] = (uint16_t)u; }\n";
    char st[512];
    if (dA) tc5_dload(b, &da, BM, NPT, "m0", k->gm, "sa_");
    else snprintf(st, sizeof st, cv, "t5A"), ld_loop(b, &la, st, 0);
    if (dB) tc5_dload(b, &db, BN, NPT, "n0", k->gn, "sb_");
    else snprintf(st, sizeof st, cv, "t5B"), ld_loop(b, &lb, st, 0);
    if (cpa) {   /* this stage's copies in flight; the previous one's done: it is written */
        sb(b, "        asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n");
        sb(b, "        if (t5it) {\n            asm volatile(\"cp.async.wait_group 1;\" ::: \"memory\");\n");
        sb(b, "            asm volatile(\"fence.proxy.async.shared::cta;\" ::: \"memory\");\n            T5ARRIVE(t5f0 + 8u * ((t5it - 1) %% %d));\n        }\n", ST);
    } else sb(b, "        asm volatile(\"fence.proxy.async.shared::cta;\" ::: \"memory\");\n        T5ARRIVE(t5f0 + 8u * s_);\n");
    sb(b, "    }\n");
    if (cpa)
        sb(b, "    if (t5it) {\n        asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n        asm volatile(\"fence.proxy.async.shared::cta;\" ::: \"memory\");\n"
              "        T5ARRIVE(t5f0 + 8u * ((t5it - 1) %% %d));\n    }\n", ST);
    if (!dA) ld_free(&la);
    if (!dB) ld_free(&lb);
    /* the mma issuer */
    sb(b, "    } else if (threadIdx.x == %d) {\n        int t5it = 0;\n", NPT);
    sb(b, "        for (int64_t k0 = kbeg; k0 < kend; k0 += %d, t5it++) {\n", BK);
    sb(b, "            const int s_ = t5it %% %d;\n            T5WAIT(t5f0 + 8u * s_, (t5it / %d) & 1);\n", ST, ST);
    sb(b, "            asm volatile(\"tcgen05.fence::after_thread_sync;\");\n");
    sb(b, "            const uint32_t sa_ = t5s0 + (uint32_t)s_ * %du, sb_ = sa_ + %du;\n", TB, BM * BK * 2);
    sb(b, "            for (int j_ = 0; j_ < 4; j_++) {\n");
    sb(b, "                const uint64_t da_ = (uint64_t)(((sa_ + j_ * 32u) >> 4) & 0x3fffu) | 1ull << 16 | 64ull << 32 | 1ull << 46 | 2ull << 61;\n");
    sb(b, "                const uint64_t db_ = (uint64_t)(((sb_ + j_ * 32u) >> 4) & 0x3fffu) | 1ull << 16 | 64ull << 32 | 1ull << 46 | 2ull << 61;\n");
    sb(b, "                asm volatile(\"{\\n .reg .pred p;\\n setp.ne.b32 p, %%4, 0;\\n tcgen05.mma.cta_group::1.kind::f16 [%%0], %%1, %%2, %%3, p;\\n}\" :: \"r\"(t5tm), \"l\"(da_), \"l\"(db_), \"r\"(%uu), \"r\"((int)(t5it || j_)));\n", idesc);
    sb(b, "            }\n            asm volatile(\"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%%0];\" :: \"r\"(t5e0 + 8u * s_));\n        }\n");
    sb(b, "        asm volatile(\"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%%0];\" :: \"r\"(t5d));\n    }\n");
    /* the epilogue (the last commit covers every mma before it; an empty k range: none, the sums are zero) */
    const int CW = NP >= 8 ? BN / 2 : BN;   /* columns a warp reads */
    sb(b, "    const int t5h = t5w >> 2, t5r = (t5w & 3) * 32 + t5l;\n");
    sb(b, "    if (t5w < %d) {\n    if (t5any) T5WAIT(t5d, 0);\n    asm volatile(\"tcgen05.fence::after_thread_sync;\");\n", NP >= 8 ? 8 : 4);
    for (int c0 = 0; c0 < CW; c0 += 32) {
        sb(b, "    {\n        uint32_t q[32];\n        asm volatile(\"tcgen05.ld.sync.aligned.32x32b.x32.b32 {");
        for (int j = 0; j < 32; j++) sb(b, "%s%%%d", j ? "," : "", j);
        sb(b, "}, [%%32];\"\n            : ");
        for (int j = 0; j < 32; j++) sb(b, "%s\"=r\"(q[%d])", j ? ", " : "", j);
        sb(b, "\n            : \"r\"(t5tm + ((uint32_t)((t5w & 3) * 32) << 16) + (uint32_t)(t5h * %d + %d)));\n", CW, c0);
        sb(b, "        asm volatile(\"tcgen05.wait::ld.sync.aligned;\" ::: \"memory\");\n");
        for (int j = 0; j < 32 && c0 + j < CW; j++) {
            sb(b, "    {\n        const int64_t v1 = m0 + t5r, v2 = n0 + t5h * %d + %d;\n", CW, c0 + j);
            sb(b, "        if (v1 < %lldll && v2 < %lldll) {\n", (long long)k->gm, (long long)k->gn);
            emit_sub(b, k, k->gout, 12);
            char v[48];
            snprintf(v, sizeof v, "(t5any ? __uint_as_float(q[%d]) : 0.f)", j);
            if (dsplit) sb(b, stor, k->gout, v);
            else sb(b, stor, k->out, k->gout, v);
            sb(b, "        }\n    }\n");
        }
        sb(b, "    }\n");
    }
    sb(b, "    }\n    asm volatile(\"tcgen05.fence::before_thread_sync;\");\n    __syncthreads();\n");
    sb(b, "    if (t5w == 0) asm volatile(\"tcgen05.dealloc.cta_group::1.sync.aligned.b32 %%0, %d;\" :: \"r\"(t5tm));\n", NCOL);
    sb(b, "#undef T5SW\n#undef T5WAIT\n#undef T5ARRIVE\n}\n");
}
unsigned nwc_gemm_shm(const kern *k, const gcfg *c)
{
    const char *pe = getenv("NWC_GEMM_SHMPAD");   /* (an experiment: extra shared bytes, fewer blocks an SM) */
    if (c->prec == GP_TC5) return (unsigned)(c->tn * (128 + c->bn) * 64 * 2 + 1024);
    if (!gemm_mqok(k, c)) return 0;
    const unsigned q = (unsigned)gemm_qs_n(k, c, gemm_qs(k, c)), pd = pe ? (unsigned)atoi(pe) : 0;
    return q + pd <= 101376 ? q + pd : q;
}

/* ---- a GEMM's row statistics in its epilogue (kern rs, lower.c gemm_rowstats): the accumulators' (row, column, value) are
   collected where the epilogue stores, then each statistic reduced: a thread its own elements of a row in order, then the
   threads of a row (rs_cid of rs_ncid) in order through shared memory - the same sums in every run. Pass 1 the maxes M (the
   tile's), pass 2 the sums and the maxes against M, then a row of partials per n tile [row][tile][rspf]; <name>_f combines
   a row's tiles in order (emit_cu_gemm_rsfin) ---- */
enum { RS_MAXE = 512 };
static _Thread_local int rs_n;
static _Thread_local char rs_e1[RS_MAXE][96], rs_e2[RS_MAXE][96], rs_v[RS_MAXE][24];
static void rs_add(const char *e1, const char *e2, const char *v)
{
    if (rs_n == RS_MAXE) nwc_fail("GEMM row statistics: over %d accumulators a thread", RS_MAXE);
    snprintf(rs_e1[rs_n], 96, "%s", e1), snprintf(rs_e2[rs_n], 96, "%s", e2), snprintf(rs_v[rs_n], 24, "%s", v), rs_n++;
}
/* the per-thread values rq<g>_<f> of field f (op max or sum) of each row group into rs_res[f]: through rs_sh, the row's
   threads in order */
static void rs_combine(sbuf *b, int ng, const int *grow, int f, int mx, int BM, int ncid, const char *cid, int quad)
{
    for (int g = 0; g < ng; g++) {
        if (quad) {   /* (the mma's 4 lanes of a row first, by shuffles in a fixed pattern: then a warp column one value a row) */
            for (int o = 1; o <= 2; o <<= 1)
                if (mx) sb(b, "        { const float u = __shfl_xor_sync(0xffffffffu, rq%d_%d, %d); rq%d_%d = u > rq%d_%d ? u : rq%d_%d; }\n", g, f, o, g, f, g, f, g, f);
                else sb(b, "        rq%d_%d += __shfl_xor_sync(0xffffffffu, rq%d_%d, %d);\n", g, f, g, f, o);
            sb(b, "        if (t == 0) ");
        } else sb(b, "        ");
        sb(b, "rs_sh[(int)((%s) - m0)][%s] = rq%d_%d;\n", rs_e1[grow[g]], cid, g, f);
    }
    sb(b, "        __syncthreads();\n        for (int r = threadIdx.x; r < %d; r += blockDim.x) {\n            float a = rs_sh[r][0];\n", BM);
    sb(b, "            for (int i = 1; i < %d; i++) a = %s;\n", ncid, mx ? "rs_sh[r][i] > a ? rs_sh[r][i] : a" : "a + rs_sh[r][i]");
    sb(b, "            rs_res[%d][r] = a;\n        }\n        __syncthreads();\n", f);
}
/* one statistic's summand at an element (its own scope: the subexpressions' names are per statistic) into rq<g>_<f> */
static void rs_term(sbuf *b, const kern *k, int j, int h, int g)
{
    const int f = k->rsf[j] + h, mx = k->rsk[j] == RS_MAX || k->rsk[j] == RS_SELMAX;
    sb(b, "                {\n");
    if (h) sb(b, "                const float v%d = __int_as_float(0x7f800000);\n", 5 + k->rsd[j]);
    emit_sub(b, k, k->xr[j], 16);
    if (mx) sb(b, "                rq%d_%d = t%d > rq%d_%d ? t%d : rq%d_%d;\n", g, f, k->xr[j], g, f, k->xr[j], g, f);
    else sb(b, "                rq%d_%d += t%d;\n", g, f, k->xr[j]);
    sb(b, "                }\n");
}
static void emit_rs(sbuf *b, const jprog *p, const kern *k, const gcfg *c, const char *cid, int ncid, int quad)
{
    const int BM = c->bm, BN = c->bn, F = k->rspf;
    const int64_t T = (k->gn + BN - 1) / BN;
    int grow[RS_MAXE], gid[RS_MAXE], ng = 0;   /* (the rows: entries of the same row expression) */
    for (int e = 0; e < rs_n; e++) {
        int g = 0;
        while (g < ng && strcmp(rs_e1[grow[g]], rs_e1[e])) g++;
        if (g == ng) grow[ng++] = e;
        gid[e] = g;
    }
    sb(b, "    {\n        __shared__ float rs_sh[%d][%d], rs_res[%d][%d];\n", BM, ncid, F, BM);
    /* pass 1 the maxes, pass 2 every other statistic: one walk over the accumulators each */
    for (int pass = 1; pass <= 2; pass++) {
        int any = 0;
        for (int j = 0; j < k->rs; j++) any |= (pass == 1) == (k->rsk[j] == RS_MAX);
        if (!any) continue;
        sb(b, "        {\n");
        for (int g = 0; g < ng; g++) {
            for (int j = 0; j < k->rs; j++) {
                if ((pass == 1) != (k->rsk[j] == RS_MAX)) continue;
                const int mx = k->rsk[j] == RS_MAX || k->rsk[j] == RS_SELMAX;
                for (int h = 0; h <= (k->rsk[j] == RS_SELMAX); h++)
                    sb(b, "        float rq%d_%d = %s;\n", g, k->rsf[j] + h, mx ? "-__int_as_float(0x7f800000)" : "0.f");
            }
            if (pass == 2)   /* (a row's tile maxes once, in registers) */
                for (int j = 0; j < k->rs; j++)
                    if (k->rsk[j] == RS_MAX) sb(b, "        const float rm%d_%d = rs_res[%d][(int)((%s) - m0)];\n", g, j, k->rsf[j], rs_e1[grow[g]]);
        }
        for (int e = 0; e < rs_n; e++) {
            sb(b, "        {\n            const int64_t v1 = %s, v2 = %s;\n            const float v4 = %s;\n", rs_e1[e], rs_e2[e], rs_v[e]);
            if (pass == 2)
                for (int j = 0; j < k->rs; j++)
                    if (k->rsk[j] == RS_MAX) sb(b, "            const float v%d = rm%d_%d;\n", 5 + j, gid[e], j);
            sb(b, "            if (v1 < %lldll && v2 < %lldll) {\n", (long long)k->gm, (long long)k->gn);
            for (int j = 0; j < k->rs; j++) {
                if ((pass == 1) != (k->rsk[j] == RS_MAX)) continue;
                for (int h = 0; h <= (k->rsk[j] == RS_SELMAX); h++) rs_term(b, k, j, h, gid[e]);
            }
            sb(b, "            }\n        }\n");
        }
        for (int j = 0; j < k->rs; j++) {
            if ((pass == 1) != (k->rsk[j] == RS_MAX)) continue;
            const int mx = k->rsk[j] == RS_MAX || k->rsk[j] == RS_SELMAX;
            for (int h = 0; h <= (k->rsk[j] == RS_SELMAX); h++) rs_combine(b, ng, grow, k->rsf[j] + h, mx, BM, ncid, cid, quad);
        }
        sb(b, "        }\n");
    }
    sb(b, "        for (int r = threadIdx.x; r < %d; r += blockDim.x)\n            if (m0 + r < %lldll) {\n", BM, (long long)k->gm);
    sb(b, "                float *q = b%d + ((v0 * %lldll + m0 + r) * %lldll + bx) * %d;\n", k->out, (long long)k->gm, (long long)T, F);
    for (int f = 0; f < F; f++) sb(b, "                q[%d] = rs_res[%d][r];\n", f, f);
    sb(b, "            }\n    }\n");
    rs_n = 0;
    (void)p;
}
static void emit_cu_gemm_rsfin(sbuf *b, const jprog *p, int ki, const gcfg *c, const char *name)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = kslots(p, k, sl), F = k->rspf;
    const int64_t T = (k->gn + c->bn - 1) / c->bn, rows = k->gb * k->gm;
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) %s_f(", name);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n    const int64_t r = (int64_t)blockIdx.x * 256 + threadIdx.x;\n    if (r >= %lldll) return;\n", (long long)rows);
    sb(b, "    const float *q = b%d + r * %lldll;\n", k->out, (long long)(T * F));
    for (int j = 0; j < k->rs; j++) {   /* (in order: a statistic's max before those that depend on it) */
        const int f = k->rsf[j], d = k->rsd[j];
        switch (k->rsk[j]) {
        case RS_MAX:
            sb(b, "    float s%d = -__int_as_float(0x7f800000);\n    for (int t = 0; t < %d; t++) s%d = q[t * %d + %d] > s%d ? q[t * %d + %d] : s%d;\n", j, (int)T, j, F, f, j, F,
               f, j);
            break;
        case RS_SUM: sb(b, "    float s%d = 0.f;\n    for (int t = 0; t < %d; t++) s%d += q[t * %d + %d];\n", j, (int)T, j, F, f); break;
        case RS_SEXP:
            sb(b, "    float s%d = 0.f;\n    for (int t = 0; t < %d; t++) {\n        const float u = q[t * %d + %d];\n", j, (int)T, F, f);
            sb(b, "        if (u != 0.f) s%d += u * expf(q[t * %d + %d] - s%d);\n    }\n", j, F, k->rsf[d], d);
            break;
        case RS_SELMAX:
            sb(b, "    float s%d = -__int_as_float(0x7f800000);\n    for (int t = 0; t < %d; t++) {\n", j, (int)T);
            sb(b, "        const float u = q[t * %d + %d] == s%d ? q[t * %d + %d] : q[t * %d + %d];\n        s%d = u > s%d ? u : s%d;\n    }\n", F, k->rsf[d], d, F, f, F,
               f + 1, j, j, j);
            break;
        }
        sb(b, "    b%d[r] = s%d;\n", k->xo[j], j);
    }
    sb(b, "}\n");
}

/* staging helpers shared by the GEMM and conv emitters (jit.h): a 16-byte cp.async of global src to the shared address dst
   (a uint32 expression), bytes of it read (the rest zeros: 0..16, an expression), and the group commit / wait */
void nwc_cu_cpasync(void *b_, const char *dst, const char *src, const char *bytes, const char *ind)
{
    sbuf *const b = b_;
    sb(b, "%sasm volatile(\"cp.async.cg.shared.global [%%0], [%%1], 16, %%2;\" :: \"r\"(%s), \"l\"(%s), \"r\"(%s) : \"memory\");\n", ind, dst, src, bytes);
}
void nwc_cu_cpasync_wait(void *b_, int commit, int pending, const char *ind)
{
    sbuf *const b = b_;
    if (commit) sb(b, "%sasm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n", ind);
    if (pending >= 0) sb(b, "%sasm volatile(\"cp.async.wait_group %d;\" ::: \"memory\");\n", ind, pending);
}
/* ldmatrix x4 (trans: .trans) of the shared address base + off bytes into r0..r3 */
void nwc_cu_ldsm4(void *b_, int trans, const char *r0, const char *r1, const char *r2, const char *r3, const char *base, int off, const char *ind)
{
    sbuf *const b = b_;
    sb(b, "%sasm volatile(\"ldmatrix.sync.aligned.m8n8.x4%s.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(%s), \"=r\"(%s), \"=r\"(%s), \"=r\"(%s) : \"r\"(%s));\n",
       ind, trans ? ".trans" : "", off, r0, r1, r2, r3, base);
}

/* bf16 operands staged by cp.async; NWC_GEMM_CPASYNC=0: every operand through registers (ld_loop / ld_store2). (f32 operands
   stay on registers: staged f32 and rounded at the fragment, winding train 192^3 on the RTX 5060 Ti went 2153.8 -> 2239.0 ms a
   step, its GEMMs 231 -> 257 ms - twice the shared memory a tile, scalar fragment loads and a conversion each) */
static int gemm_cpasync(void)
{
    const char *e = getenv("NWC_GEMM_CPASYNC");
    return !(e && !strcmp(e, "0"));
}
static gdir gemm_dview(const jprog *p, const kern *k, int root, int rv, int rows, int bk, int nthr);
/* a direct bf16 operand of the mma.sync GEMM: a load of a bf16 slot at c0 + bs v0 + ld row + kst k. tr 0: k contiguous (kst 1),
   staged as rows of k ([row][k], as the register path stores it); tr 1: rows contiguous (ld 1, the operand transposed - a weight
   gradient's activations), staged as [k][row] and read by ldmatrix .trans. Every 16-byte chunk aligned; the tile's chunks
   a whole number a thread */
static gdir gemm_direct(const jprog *p, const kern *k, int root, int rv, int rows, int bk, int nthr)
{
    gdir d = {0};
    const xn *x = &k->p.x[root];
    if (x->k != X_LOAD) return d;
    const jslot *q = &p->slot[x->a];
    const int ce = 8;   /* (elements a 16-byte chunk) */
    if ((int)q->dt != ST_BF16 || (q->cl && !gemm_cldir()) || (rows * bk / ce) % nthr) return d;
    int64_t co[4] = {0, 0, 0, 0}, c = 0;
    if (!t5_lin(&k->p, x->b, 1, co, &c)) return gemm_dview(p, k, root, rv, rows, bk, nthr);
    if (co[3 - rv] || c < 0 || co[0] < 0 || co[rv] < 0 || co[3] < 0 || c % ce || co[0] % ce) return d;
    const int64_t R = rv == 1 ? k->gm : k->gn;
    if (co[3] == 1 && co[rv] % ce == 0) d = (gdir){1, 0, x->a, c, co[0], co[rv]};
    else if (co[rv] == 1 && co[3] % ce == 0 && R % ce == 0) d = (gdir){1, 1, x->a, c, co[0], co[3]};
    else return d;
    /* every chunk read in the slot */
    if (c + co[0] * (k->gb - 1) + co[rv] * (R - 1) + co[3] * (k->gk - 1) >= q->numel) d.on = 0;
    if (d.on && q->cl) nwc_gemm_ncldir[0]++;
    return d;
}
/* does e read variable v? */
static int x_reads(const xpool *p, int e, int v)
{
    const xn *x = &p->x[e];
    if (x->k == X_VAR) return x->a == v;
    if (x->k == X_BIN) return x_reads(p, x->a, v) || x_reads(p, x->b, v);
    return x->k != X_CI;
}
/* e as a sum of terms of the row variable alone (kept in r[], at most 32) and of terms without it, each a multiple of 8 */
static int dview_sum(const xpool *p, int e, int rv, int *r, int *nr)
{
    const xn *x = &p->x[e];
    if (x_reads(p, e, 3 - rv) || !v32_ix_ok(p, e, 0)) return 0;
    if (!x_reads(p, e, rv)) {
        int64_t c, g;
        return vgrp(p, e, -1, &c, &g) && g % 8 == 0;
    }
    if (!x_reads(p, e, 0) && !x_reads(p, e, 3)) return *nr < 32 && (r[(*nr)++] = e, 1);
    return x->k == X_BIN && x->op == B_ADD && dview_sum(p, x->a, rv, r, nr) && dview_sum(p, x->b, rv, r, nr);
}
/* a patch view as the operand (a conv of kernel and stride 2 as a GEMM: its rows are channel x position in the patch, the channel
   slowest): rows j + s a, a = 0 .. 7, lie next to each other for each k, s = 8, 4 or 2 (gdir pv). Those 8 are a 16-byte chunk
   staged as neighbours, so the tile's rows stand permuted within each 8 s (gdir_row) and the output is stored by the row a column
   stands for. Every row's place tested, the k part a multiple of 8 */
static gdir gemm_dview(const jprog *p, const kern *k, int root, int rv, int rows, int bk, int nthr)
{
    gdir d = {0};
    const xn *x = &k->p.x[root];
    const int64_t R = rv == 1 ? k->gm : k->gn;
    int r[32], nr = 0;
    if (gemm_cldir() < 2 || k->gpair || k->gsym || k->gsplit || k->rs || R > 1 << 16 || !dview_sum(&k->p, x->b, rv, r, &nr) || !nr) return d;
    int64_t *h = malloc(sizeof(int64_t) * (size_t)R), v[2 * NT_MAXDIM + 4] = {0};
    if (!h) return d;
    for (int64_t i = 0; i < R; i++) {
        h[i] = 0, v[rv] = i;
        for (int j = 0; j < nr; j++) h[i] += nwc_ieval(&k->p, r[j], v);
    }
    for (int s = 8; s >= 2 && !d.on; s /= 2) {
        int ok = R % (8 * s) == 0 && rows % (8 * s) == 0;
        for (int64_t i = 0; i < R && ok; i++) {
            const int64_t i0 = i / (8 * s) * (8 * s) + i % s;
            ok = h[i0] % 8 == 0 && h[i] == h[i0] + (i - i0) / s;
        }
        if (ok) d = (gdir){.on = 1, .tr = 1, .s = x->a, .pv = s, .ix = x->b};
    }
    free(h);
    nwc_gemm_ncldir[1] += d.on;
    return d;
}
/* the row that staged row e of a direct operand is (gemm_dview's permutation; else itself) */
static const char *gdir_row(const gdir *d, const char *e, char *o, size_t n)
{
    if (!d->pv) snprintf(o, n, "%s", e);
    else snprintf(o, n, "(%s) / %d * %d + (%s) / 8 %% %d + (%s) %% 8 * %d", e, 8 * d->pv, 8 * d->pv, e, d->pv, e, d->pv);
    return o;
}
/* the cp.async copies of a direct operand's k tile at k0 into stage buffer buf of smem array sm (tr 0: [rows][bk + 8], tr 1:
   [bk][rows + 8]) */
static void gemm_dload(sbuf *b, const kern *k, int rv, const gdir *d, int rows, int bk, int nthr, const char *row0, int64_t rext, const char *sm, const char *buf)
{
    const int ce = 8, es = 2, n = rows * bk / ce / nthr, cr = d->tr ? rows / ce : bk / ce;   /* (chunks along a stored row) */
    sb(b, "            for (int i_ = 0; i_ < %d; i_++) {\n", n);
    sb(b, "                const int c_ = threadIdx.x + i_ * %d, r_ = c_ / %d, q_ = c_ %% %d;\n", nthr, cr, cr);
    if (d->pv) {   /* (gemm_dview: the chunk's first row's place) */
        sb(b, "                const int64_t kk_ = k0 + r_, row_ = %s + q_ / %d * %d + q_ %% %d;\n", row0, d->pv, 8 * d->pv, d->pv);
        sb(b, "                const int ok_ = kk_ < kend && row_ < %lldll, nb_ = ok_ ? 16 : 0;\n                int64_t o_ = 0;\n", (long long)rext);
        sb(b, "                if (ok_) {\n                    const int64_t v%d = row_, v3 = kk_;\n", rv);
        emit_sub(b, k, d->ix, 20);
        sb(b, "                    o_ = t%d;\n                }\n", d->ix);
    } else if (!d->tr) {
        sb(b, "                const int64_t row_ = %s + r_, kk_ = k0 + q_ * %d;\n", row0, ce);
        sb(b, "                const int64_t nb_ = row_ < %lldll ? (kend - kk_) * %d : 0;\n", (long long)rext, es);
        sb(b, "                const int ok_ = nb_ > 0;\n");
        sb(b, "                const int64_t o_ = ok_ ? %lldll + v0 * %lldll + row_ * %lldll + kk_ : 0;\n", (long long)d->c0, (long long)d->bs, (long long)d->ld);
    } else {
        sb(b, "                const int64_t kk_ = k0 + r_, row_ = %s + q_ * %d;\n", row0, ce);
        sb(b, "                const int64_t nb_ = kk_ < kend ? (%lldll - row_) * %d : 0;\n", (long long)rext, es);
        sb(b, "                const int ok_ = nb_ > 0;\n");
        sb(b, "                const int64_t o_ = ok_ ? %lldll + v0 * %lldll + kk_ * %lldll + row_ : 0;\n", (long long)d->c0, (long long)d->bs, (long long)d->ld);
    }
    sb(b, "                const uint32_t d_ = (uint32_t)__cvta_generic_to_shared(&%s[%s][r_][q_ * %d]);\n", sm, buf, ce);
    char src[64];
    snprintf(src, sizeof src, "(const uint16_t *)b%d + o_", d->s);
    nwc_cu_cpasync(b, "d_", src, "(int)(nb_ > 16 ? 16 : nb_ < 0 ? 0 : nb_)", "                ");
    sb(b, "            }\n");
}

static void emit_cu_gemm_main(sbuf *b, const jprog *p, int ki, const gcfg *c, const char *name)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = kslots(p, k, sl);
    /* (the block's threads stated: own SASS holds the list scheduler and the allocator to the registers that let as many
       blocks run as its plain order does - without it ssl_heads' f32 GEMM took 122 registers, two blocks, 30 ms for
       ptxas's 13; with it 16) */
    unsigned gg_[3], gb_[3];
    nwc_gemm_grid(k, c, gg_, gb_);
    const char *mbe = getenv("NWC_GEMM_MINB");   /* (an experiment: blocks an SM asked of the allocator) */
    if (mbe && atoi(mbe) > 0) sb(b, "extern \"C\" __global__ void __launch_bounds__(%u, %d) %s(", gb_[0], atoi(mbe), name);
    else sb(b, "extern \"C\" __global__ void __launch_bounds__(%u) %s(", gb_[0], name);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n");
    const int BM = c->bm, BN = c->bn, BK = c->bk;
    {   /* split-K: blockIdx.z covers batch x split; each split a range of k in whole tiles */
        const int64_t chunk = ((k->gk + c->split - 1) / c->split + BK - 1) / BK * BK;
        const int64_t nx = (k->gn + BN - 1) / BN;
        const int64_t ny = (k->gm + BM - 1) / BM;
        if (gemm_fold(k, c))
            sb(b, "    const int64_t bx = blockIdx.x %% %lldll, by = blockIdx.x / %lldll %% %lldll, bz = blockIdx.x / %lldll;\n", (long long)nx,
               (long long)nx, (long long)ny, (long long)(nx * ny));
        else sb(b, "    const int64_t bz = blockIdx.z, by = blockIdx.y, bx = blockIdx.x;\n");
        sb(b, "    const int64_t v0 = bz / %d, m0 = by * %d, n0 = bx * %d;\n", c->split, BM, BN);
        sb(b, "    const int64_t kbeg = (int64_t)(bz %% %d) * %lldll, kend = kbeg + %lldll < %lldll ? kbeg + %lldll : %lldll;\n", c->split,
           (long long)chunk, (long long)chunk, (long long)k->gk, (long long)chunk, (long long)k->gk);
        if (k->gsym) sb(b, "    if (m0 >= n0 + %d) return;   /* (symmetric: below the diagonal, stored as the mirror) */\n", BN);
    }
    /* split-K: each split's products into the part slot (gemm_part: counters an output tile, unused, then partials
       [split][out]); a kernel after it adds them in a fixed order (emit_cu_gemm_fin): the same sums in every run */
    const int dsplit = c->split > 1 && k->part;
    if (dsplit && gemm_ct(k) + (int64_t)c->split * p->slot[k->out].numel > p->slot[k->part - 1].numel)
        nwc_fail("GEMM kernel %d (%lld x %lld x %lld, batch %lld, split %d): its split-K scratch holds %lld floats, needs %lld", ki, (long long)k->gm,
                 (long long)k->gn, (long long)k->gk, (long long)k->gb, c->split, (long long)p->slot[k->part - 1].numel,
                 (long long)(gemm_ct(k) + (int64_t)c->split * p->slot[k->out].numel));
    char pstor[160];
    snprintf(pstor, sizeof pstor, "            b%d[%lldll + (bz %%%% %d) * %lldll + t%%d] = %%s;\n", k->part - 1,
             (long long)gemm_ct(k), c->split, (long long)p->slot[k->out].numel);
    const int obf = (int)p->slot[k->out].dt == ST_BF16;   /* (lower.c gemm_bf16_store, NWC_BF16_STORE_MLP: rounded as a map's store) */
    if (obf && !dsplit && c->split > 1) nwc_fail("GEMM kernel %d: a bf16 output split without partials", ki);
    const char *stor = dsplit ? pstor : c->split > 1 ? "            atomicAdd(&b%d[t%d], %s);\n" : obf ? "            b%d[t%d] = nwc_stbf(%s);\n" : "            b%d[t%d] = %s;\n";
    if (c->prec == GP_F32) {
        const int TM = c->tm, TN = c->tn, RY = BM / TM, RX = BN / TN, NT = RY * RX;
        sb(b, "    __shared__ __align__(16) float As[%d][%d];\n    __shared__ __align__(16) float Bs[%d][%d];\n", BK, BM + 4, BK, BN + 4);
        sb(b, "    const int tr = threadIdx.x / %d, tc = threadIdx.x %% %d;\n", RX, RX);
        for (int i = 0; i < TM; i++)
            for (int j = 0; j < TN; j++) sb(b, "    float c%d_%d = 0.0f;\n", i, j);
        ldop la, lb;
        ld_init(&la, k, k->ga, BM, BK, c->aord, NT, 1, "v1", "m0", k->gm, "a");
        ld_init(&lb, k, k->gbx, BN, BK, c->bord, NT, 2, "v2", "n0", k->gn, "b");
        ld_pre(b, &la), ld_pre(b, &lb);
        sb(b, "    for (int64_t k0 = kbeg; k0 < kend; k0 += %d) {\n", BK);
        ld_loop(b, &la, "            As[kk][rr] = val;\n", 0);
        ld_loop(b, &lb, "            Bs[kk][rr] = val;\n", 0);
        ld_free(&la), ld_free(&lb);
        sb(b, "        __syncthreads();\n");
        /* a thread's TM rows and TN columns are contiguous (rows tr TM ..), read 4 (2) floats a shared load: an FMA tile of 4 x 4
           costs 2 loads, not 8 (the scalar loads bound the old interleaved form) */
        const int va = TM % 4 == 0 ? 4 : TM % 2 == 0 ? 2 : 1, vb = TN % 4 == 0 ? 4 : TN % 2 == 0 ? 2 : 1;
        static const char *const vt[5] = {"", "float", "float2", "", "float4"}, *const vc[4] = {".x", ".y", ".z", ".w"};
        for (int kk = 0; kk < BK; kk++) {
            sb(b, "        {\n");
            for (int i = 0; i < TM; i += va) {
                if (va == 1) sb(b, "            const float a%d = As[%d][tr * %d + %d];\n", i, kk, TM, i);
                else {
                    sb(b, "            const %s av%d = *(const %s *)&As[%d][tr * %d + %d];\n", vt[va], i, vt[va], kk, TM, i);
                    for (int q = 0; q < va; q++) sb(b, "            const float a%d = av%d%s;\n", i + q, i, vc[q]);
                }
            }
            for (int j = 0; j < TN; j += vb) {
                if (vb == 1) sb(b, "            const float b%d = Bs[%d][tc * %d + %d];\n", j, kk, TN, j);
                else {
                    sb(b, "            const %s bv%d = *(const %s *)&Bs[%d][tc * %d + %d];\n", vt[vb], j, vt[vb], kk, TN, j);
                    for (int q = 0; q < vb; q++) sb(b, "            const float b%d = bv%d%s;\n", j + q, j, vc[q]);
                }
            }
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) sb(b, "            c%d_%d += a%d * b%d;\n", i, j, i, j);
            sb(b, "        }\n");
        }
        sb(b, "        __syncthreads();\n    }\n");
        for (int i = 0; i < TM; i++)
            for (int j = 0; j < TN; j++) {
                char e1[96], e2[96], v[24];
                snprintf(e1, sizeof e1, "m0 + tr * %d + %d", TM, i), snprintf(e2, sizeof e2, "n0 + tc * %d + %d", TN, j);
                snprintf(v, sizeof v, "c%d_%d", i, j);
                if (k->gpair) {   /* (TN even: columns j, j + 1 a thread's) */
                    char vb[24];
                    snprintf(vb, sizeof vb, "c%d_%d", i, j + 1);
                    if (!(j & 1)) gemm_store_pair(b, k, stor, e1, e2, v, vb);
                } else if (k->rs) rs_add(e1, e2, v);
                else gemm_store(b, k, c, stor, e1, e2, v, dsplit);
            }
        if (k->rs) emit_rs(b, p, k, c, "tc", RX, 0);
        sb(b, "}\n");
        return;
    }
    if (c->prec == GP_TC5) {
        emit_tc5(b, k, c, dsplit, stor, p);
        return;
    }
    /* tensor cores: warps WY x WX (tm, tn), each a (BM / WY) x (BN / WX) tile of 16 x 8 mma tiles */
    const int WY = c->tm, WX = c->tn, NW = WY * WX, WM = BM / WY, WN = BN / WX, MT = WM / 16, NTL = WN / 8;
    int st2 = gemm_st2(p, k, c) && !dsplit;
    const int bf = c->prec == GP_BF16, ks = bf ? 16 : 8, pad = bf ? 8 : 4;
    if (!bf) sb(b, "    __shared__ uint32_t As[%d][%d], Bs[%d][%d];\n", BM, BK + pad, BN, BK + pad);
    sb(b, "    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3;\n");
    sb(b, "    const int wm = (w / %d) * %d, wn = (w %% %d) * %d;\n", WX, WM, WX, WN);
    for (int i = 0; i < MT; i++)
        for (int j = 0; j < NTL; j++) sb(b, "    float d%d_%d_0 = 0.f, d%d_%d_1 = 0.f, d%d_%d_2 = 0.f, d%d_%d_3 = 0.f;\n", i, j, i, j, i, j, i, j);
    if (gemm_mqok(k, c)) {   /* (the operand orders in its text: candidates differing only there one kernel each, as the tuner builds them) */
        sb(b, "    /* ord %d %d */\n", c->aord, c->bord);
        emit_gemm_mxq(b, p, k, c, NW, MT, NTL);
        const char *mse = getenv("NWC_GEMM_MXST_SMEM");   /* (=1: the shared-memory tile even where the registers would do) */
        const int mxr = gemm_mxst(k) && NTL % 8 == 0 && !(mse && !strcmp(mse, "1"));
        const int mxst = gemm_mxst(k) && !mxr;
        static int ehe = -1;
        if (ehe < 0) ehe = getenv("NWC_GEMM_EHOIST") && !strcmp(getenv("NWC_GEMM_EHOIST"), "1");
        if (mxr) {
            sbuf st = {0};
            const int nid = MT * 2 * (NTL / 8);
            if (ehe) {
                sb(b, "    uint32_t");
                for (int n = 0; n < nid; n++) sb(b, "%s sl%d = 0, sh%d = 0, sq%d = 0", n ? "," : "", n, n, n);
                sb(b, ";\n    int64_t");
                for (int n = 0; n < nid; n++) sb(b, "%s sv%d = 0, sc%d = 0", n ? "," : "", n, n);
                sb(b, ";\n");
            }
            for (int i = 0; i < MT; i++)
                for (int h = 0; h < 2; h++)
                    for (int bb = 0; bb < NTL / 8; bb++) gemm_mxst_regs(b, k, i, h, bb, ehe ? &st : nullptr, (i * 2 + h) * (NTL / 8) + bb);
            if (ehe && st.s) sb(b, "%s", st.s);
            free(st.s);
        }
        if (mxst) {   /* (the ring's stages drained: the tile of the stored values in its place) */
            if (!gemm_mxst_fits(k, c)) nwc_fail("GEMM kernel %d: an MX-stored paired output under a schedule without its tile (%d x %d)", ki, c->bm, c->bn);
            sb(b, "    asm volatile(\"cp.async.wait_all;\" ::: \"memory\");\n    __syncthreads();\n    float *const zt = (float *)qsm;\n");
        }
        for (int i = 0; i < MT; i++)
            for (int j = 0; j < NTL; j++)
                for (int q = 0; q < 4; q++) {
                    char e1[96], e2[96], v[24];
                    snprintf(e1, sizeof e1, "m0 + wm + %d + g + %d", i * 16, q >= 2 ? 8 : 0), snprintf(e2, sizeof e2, "n0 + wn + %d + 2 * t + %d", j * 8, q & 1);
                    snprintf(v, sizeof v, "d%d_%d_%d", i, j, q);
                    if (mxr) continue;
                    if (k->gpair) {   /* (q, q + 1: columns 2 t, 2 t + 1) */
                        char vb[24];
                        snprintf(vb, sizeof vb, "d%d_%d_%d", i, j, q + 1);
                        if (!(q & 1)) {
                            if (mxst) gemm_mxst_pair(b, k, c, e1, e2, v, vb);
                            else gemm_store_pair(b, k, stor, e1, e2, v, vb);
                        }
                    } else if (k->rs) rs_add(e1, e2, v);
                    else if (st2) {
                        char vb[24];
                        snprintf(vb, sizeof vb, "d%d_%d_%d", i, j, q + 1);
                        if (!(q & 1)) gemm_store2(b, p, k, e1, e2, v, vb);
                    }
                else gemm_store(b, k, c, stor, e1, e2, v, dsplit);
                }
        if (mxst) gemm_mxst_flush(b, k, c, 32 * NW);
        if (k->rs) {
            char cid[48];
            snprintf(cid, sizeof cid, "(w %% %d)", WX);
            emit_rs(b, p, k, c, cid, WX, 1);
        }
        sb(b, "}\n");
        return;
    }
    if (gemm_mxst(k)) nwc_fail("GEMM kernel %d: an MX-stored paired output off the block-scaled ring (%d x %d prec %d part %d mqok %d)", ki, c->bm, c->bn, (int)c->prec, k->part, gemm_mqok(k, c));
    ldop la, lb;
    ld_init(&la, k, k->ga, BM, BK, c->aord, 32 * NW, 1, "v1", "m0", k->gm, "a");
    ld_init(&lb, k, k->gbx, BN, BK, c->bord, 32 * NW, 2, "v2", "n0", k->gn, "b");
    /* bf16 with both operands' elements fixed per thread: software pipelined. The next k tile's values load into registers
       while the tensor cores work on this one, then go to the other of two shared buffers in bf16 pairs; one barrier a tile */
    const char *ep = getenv("NWC_GEMM_PIPE");
    /* direct operands (gemm_direct): by cp.async into the other stage while the tensor cores work, not through registers */
    gdir da = {0}, db = {0};
    if (bf && gemm_cpasync() && NTL % 2 == 0 && !gemm_mx(k) && !(ep && !strcmp(ep, "0")))
        da = gemm_direct(p, k, k->ga, 1, BM, BK, 32 * NW), db = gemm_direct(p, k, k->gbx, 2, BN, BK, 32 * NW);
    const int pipe = bf && (la.cnt || da.on) && (lb.cnt || db.on) && (da.on || la.cnt % 2 == 0) && (db.on || lb.cnt % 2 == 0) && !(ep && !strcmp(ep, "0"));
    /* (a direct operand only in the pipelined loop: else both load through ld_loop, at their own counts - a direct one's count
       zeroed there printed the pipelined form of its index, at vh / vk the loop never declares: search_inputs' "v4 undeclared") */
    if (!pipe) da = db = (gdir){0};
    if (da.on) la.cnt = 0;
    if (db.on) lb.cnt = 0;
    if (da.pv || db.pv) st2 = 0;
    if (pipe && !da.on) la.vec = ld_vec(k, &la, k->ga, 1, k->gm);
    if (pipe && !db.on) lb.vec = ld_vec(k, &lb, k->gbx, 2, k->gn);
    la.bfv = la.vec && (int)p->slot[k->p.x[k->ga].a].dt == ST_BF16, lb.bfv = lb.vec && (int)p->slot[k->p.x[k->gbx].a].dt == ST_BF16;
    /* (mx 2, e2m1: rounded to its grid, staged as the e4m3 codes of those values, on the e4m3 mma; kind::mxf4's k 64 not yet) */
    const int mx = pipe && !da.on && !db.on && BK == 32 && NTL % 2 == 0 && (la.vec == 4 || BM * 8 % (32 * NW) == 0) && (lb.vec == 4 || BN * 8 % (32 * NW) == 0) ? gemm_mx(k) : 0;
    if (!pipe && bf) sb(b, "    __shared__ uint16_t As[%d][%d], Bs[%d][%d];\n", BM, BK + pad, BN, BK + pad);
    if (mx) {   /* (rows of 32 codes and 16 bytes: ldmatrix conflict free) */
        la.pr = lb.pr = 0;
        sb(b, "    __shared__ __align__(16) uint8_t As2[2][%d][48], Bs2[2][%d][48], Sa[2][%d], Sb[2][%d];\n", BM, BN, BM, BN);
        if (la.vec != 4) sb(b, "    __shared__ __align__(16) float Fa[%d][36];\n", BM);
        if (lb.vec != 4) sb(b, "    __shared__ __align__(16) float Fb[%d][36];\n", BN);
        for (int j = 0; j < la.cnt; j++) sb(b, "    float ra_%d;\n", j);
        for (int j = 0; j < lb.cnt; j++) sb(b, "    float rb_%d;\n", j);
    } else if (pipe) {
        la.pr = !la.lit, lb.pr = !lb.lit;
        if (da.tr) sb(b, "    __shared__ __align__(16) uint16_t As2[2][%d][%d];\n", BK, BM + 8);
        else sb(b, "    __shared__ __align__(16) uint16_t As2[2][%d][%d];\n", BM, BK + pad);
        if (db.tr) sb(b, "    __shared__ __align__(16) uint16_t Bs2[2][%d][%d];\n", BK, BN + 8);
        else sb(b, "    __shared__ __align__(16) uint16_t Bs2[2][%d][%d];\n", BN, BK + pad);
        for (int j = 0; j < la.cnt; j++) sb(b, "    float ra_%d;\n", j);
        for (int j = 0; j < lb.cnt; j++) sb(b, "    float rb_%d;\n", j);
    }
    ld_pre(b, &la), ld_pre(b, &lb);
    if (pipe) {
        sb(b, "    {\n        const int64_t k0 = kbeg;\n");
        if (da.on) gemm_dload(b, k, 1, &da, BM, BK, 32 * NW, "m0", k->gm, "As2", "0");
        if (db.on) gemm_dload(b, k, 2, &db, BN, BK, 32 * NW, "n0", k->gn, "Bs2", "0");
        if (da.on || db.on) nwc_cu_cpasync_wait(b, 1, -1, "        ");
        if (!da.on) ld_loop(b, &la, "            ra_%d = val;\n", 1);
        if (!db.on) ld_loop(b, &lb, "            rb_%d = val;\n", 1);
        sb(b, "    }\n");
        if (mx) mx_store(b, &la, &lb, BM, BN, 32 * NW, "0", mx == 2);
        else {
            if (!da.on) ld_store2(b, &la, "As2[0]", BK + pad);
            if (!db.on) ld_store2(b, &lb, "Bs2[0]", BK + pad);
        }
        if (da.on || db.on) nwc_cu_cpasync_wait(b, 0, 0, "    ");
        sb(b, "    __syncthreads();\n    int buf = 0;\n");
        sb(b, "    for (int64_t k0 = kbeg; k0 < kend; k0 += %d) {\n", BK);
        sb(b, "        const int more = k0 + %d < kend;\n", BK);
        sb(b, "        if (more) {\n            const int64_t k1 = k0 + %d;\n            {\n            const int64_t k0 = k1;\n", BK);
        if (da.on) gemm_dload(b, k, 1, &da, BM, BK, 32 * NW, "m0", k->gm, "As2", "buf ^ 1");
        if (db.on) gemm_dload(b, k, 2, &db, BN, BK, 32 * NW, "n0", k->gn, "Bs2", "buf ^ 1");
        if (da.on || db.on) nwc_cu_cpasync_wait(b, 1, -1, "            ");
        if (!da.on) ld_loop(b, &la, "            ra_%d = val;\n", 1);
        if (!db.on) ld_loop(b, &lb, "            rb_%d = val;\n", 1);
        sb(b, "            }\n        }\n");
        /* fragments by ldmatrix x4: A lane l row l & 15, k half l >> 4; B two n tiles, lane row (l & 7) + 8 (l >> 4), k half l >> 3 & 1.
           Transposed ([k][row]), by .trans: A lane l k row (l & 7) + 8 (l >> 4 & 1), m half l >> 3 & 1; B k row (l & 7) + 8 (l >> 3 & 1),
           n tile l >> 4 */
        if (da.tr) sb(b, "        const uint32_t sa = (uint32_t)__cvta_generic_to_shared(&As2[buf][(l & 7) + (l >> 4 & 1) * 8][wm + (l >> 3 & 1) * 8]);\n");
        else sb(b, "        const uint32_t sa = (uint32_t)__cvta_generic_to_shared(&As2[buf][wm + (l & 15)][(l >> 4) * %d]);\n", mx ? 16 : 8);
        if (db.tr) sb(b, "        const uint32_t sbb = (uint32_t)__cvta_generic_to_shared(&Bs2[buf][(l & 7) + (l >> 3 & 1) * 8][wn + (l >> 4) * 8]);\n");
        else sb(b, "        const uint32_t sbb = (uint32_t)__cvta_generic_to_shared(&Bs2[buf][wn + (l & 7) + (l >> 4) * 8][(l >> 3 & 1) * %d]);\n", mx ? 16 : 8);
    } else
    sb(b, "    for (int64_t k0 = kbeg; k0 < kend; k0 += %d) {\n", BK);
    const char *cv = bf ? "            { uint32_t u; asm(\"cvt.rn.bf16x2.f32 %%0, %%1, %%1;\" : \"=r\"(u) : \"f\"(val)); %s[rr][kk] = (uint16_t)u; }\n"
                        : "            { uint32_t u; asm(\"cvt.rna.tf32.f32 %%0, %%1;\" : \"=r\"(u) : \"f\"(val)); %s[rr][kk] = u; }\n";
    char st[512];
    if (!pipe) {
        snprintf(st, sizeof st, cv, "As");
        ld_loop(b, &la, st, 0);
        snprintf(st, sizeof st, cv, "Bs");
        ld_loop(b, &lb, st, 0);
        sb(b, "        __syncthreads();\n");
    }
    const int ldm = pipe && NTL % 2 == 0;
    if (mx) {   /* m16n8k32 e4m3 block-scaled: A's scale from lanes t 0 / 1 (rows g, g + 8), B's from every lane (column g) */
        sb(b, "        {\n");
        for (int i = 0; i < MT; i++) {
            sb(b, "            uint32_t a%d_0, a%d_1, a%d_2, a%d_3;\n            asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(a%d_0), \"=r\"(a%d_1), \"=r\"(a%d_2), \"=r\"(a%d_3) : \"r\"(sa));\n",
               i, i, i, i, i * 16 * 48, i, i, i, i);
            sb(b, "            const uint32_t sa%d = Sa[buf][wm + %d + g + 8 * (t & 1)];\n", i, i * 16);
        }
        for (int j = 0; j < NTL; j += 2)
            sb(b, "            uint32_t b%d_0, b%d_1, b%d_0, b%d_1;\n            asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%0,%%1,%%2,%%3}, [%%4+%d];\" : \"=r\"(b%d_0), \"=r\"(b%d_1), \"=r\"(b%d_0), \"=r\"(b%d_1) : \"r\"(sbb));\n",
               j, j, j + 1, j + 1, j * 8 * 48, j, j, j + 1, j + 1);
        for (int j = 0; j < NTL; j++) sb(b, "            const uint32_t sb%d = Sb[buf][wn + %d + g];\n", j, j * 8);
        for (int i = 0; i < MT; i++)
            for (int j = 0; j < NTL; j++)
                sb(b, "            asm(\"mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3}, %%10, {0, 0}, %%11, {0, 0};\"\n"
                      "                : \"+f\"(d%d_%d_0), \"+f\"(d%d_%d_1), \"+f\"(d%d_%d_2), \"+f\"(d%d_%d_3)\n"
                      "                : \"r\"(a%d_0), \"r\"(a%d_1), \"r\"(a%d_2), \"r\"(a%d_3), \"r\"(b%d_0), \"r\"(b%d_1), \"r\"(sa%d), \"r\"(sb%d));\n",
                   i, j, i, j, i, j, i, j, i, i, i, i, j, j, i, j);
        sb(b, "        }\n");
    }
    for (int kk = 0; kk < BK && !mx; kk += ks) {
        sb(b, "        {\n");
        if (ldm) {
            for (int i = 0; i < MT; i++) {
                char r[4][16];
                for (int q = 0; q < 4; q++) snprintf(r[q], sizeof r[q], "a%d_%d", i, q);
                sb(b, "            uint32_t a%d_0, a%d_1, a%d_2, a%d_3;\n", i, i, i, i);
                nwc_cu_ldsm4(b, da.tr, r[0], r[1], r[2], r[3], "sa", da.tr ? (kk * (BM + 8) + i * 16) * 2 : (i * 16 * (BK + pad) + kk) * 2, "            ");
            }
            for (int j = 0; j < NTL; j += 2) {
                char r[4][16];
                snprintf(r[0], sizeof r[0], "b%d_0", j), snprintf(r[1], sizeof r[1], "b%d_1", j), snprintf(r[2], sizeof r[2], "b%d_0", j + 1),
                    snprintf(r[3], sizeof r[3], "b%d_1", j + 1);
                sb(b, "            uint32_t b%d_0, b%d_1, b%d_0, b%d_1;\n", j, j, j + 1, j + 1);
                nwc_cu_ldsm4(b, db.tr, r[0], r[1], r[2], r[3], "sbb", db.tr ? (kk * (BN + 8) + j * 8) * 2 : (j * 8 * (BK + pad) + kk) * 2, "            ");
            }
        }
        for (int i = 0; i < MT && !ldm; i++) {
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
        for (int j = 0; j < NTL && !ldm; j++) {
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
                /* (not volatile: a product whose sums nothing stores - a tile's rows past M - is dropped by mcc as by ptxas;
                   papyrus' GEMM of one row ran 32 mma.sync a step where 4 count) */
                sb(b, "            asm(\"mma.sync.aligned.%s.row.col.f32.%s.%s.f32 {%%0,%%1,%%2,%%3}, {%%4,%%5,%%6,%%7}, {%%8,%%9}, {%%0,%%1,%%2,%%3};\"\n"
                      "                : \"+f\"(d%d_%d_0), \"+f\"(d%d_%d_1), \"+f\"(d%d_%d_2), \"+f\"(d%d_%d_3)\n"
                      "                : \"r\"(a%d_0), \"r\"(a%d_1), \"r\"(a%d_2), \"r\"(a%d_3), \"r\"(b%d_0), \"r\"(b%d_1));\n",
                   bf ? "m16n8k16" : "m16n8k8", bf ? "bf16" : "tf32", bf ? "bf16" : "tf32", i, j, i, j, i, j, i, j, i, i, i, i, j, j);
        sb(b, "        }\n");
    }
    if (pipe) {
        sb(b, "        if (more) {\n");
        if (mx) mx_store(b, &la, &lb, BM, BN, 32 * NW, "buf ^ 1", mx == 2);
        else {
            if (!da.on) ld_store2(b, &la, "As2[buf ^ 1]", BK + pad);
            if (!db.on) ld_store2(b, &lb, "Bs2[buf ^ 1]", BK + pad);
        }
        sb(b, "        }\n        buf ^= 1;\n");
        if (da.on || db.on) nwc_cu_cpasync_wait(b, 0, 0, "        ");
    }
    ld_free(&la), ld_free(&lb);
    sb(b, "        __syncthreads();\n    }\n");
    for (int i = 0; i < MT; i++)
        for (int j = 0; j < NTL; j++)
            for (int q = 0; q < 4; q++) {
                char r1[64], r2[64], o1[280], o2[280], e1[300], e2[300], v[24];
                snprintf(r1, sizeof r1, "wm + %d + g + %d", i * 16, q >= 2 ? 8 : 0), snprintf(r2, sizeof r2, "wn + %d + 2 * t + %d", j * 8, q & 1);
                snprintf(e1, sizeof e1, "m0 + %s", gdir_row(&da, r1, o1, sizeof o1)), snprintf(e2, sizeof e2, "n0 + %s", gdir_row(&db, r2, o2, sizeof o2));
                snprintf(v, sizeof v, "d%d_%d_%d", i, j, q);
                if (k->gpair) {   /* (q, q + 1: columns 2 t, 2 t + 1) */
                    char vb[24];
                    snprintf(vb, sizeof vb, "d%d_%d_%d", i, j, q + 1);
                    if (!(q & 1)) gemm_store_pair(b, k, stor, e1, e2, v, vb);
                } else if (k->rs) rs_add(e1, e2, v);
                else if (st2) {
                    char vb[24];
                    snprintf(vb, sizeof vb, "d%d_%d_%d", i, j, q + 1);
                    if (!(q & 1)) gemm_store2(b, p, k, e1, e2, v, vb);
                }
                else gemm_store(b, k, c, stor, e1, e2, v, dsplit);
            }
    if (k->rs) {
        char cid[48];
        snprintf(cid, sizeof cid, "(w %% %d)", WX);
        emit_rs(b, p, k, c, cid, WX, 1);
    }
    sb(b, "}\n");
    unroll_note(b);
}
/* a split GEMM's sum (kern part: emit_cu_gemm_main's partials [split][out]), <name>_f after it (jit.c plan_gpu, glaunch fname):
   an element a thread, its splits added in a fixed order (the same sums in every run); symmetric (kern gsym): an element of a
   tile the GEMM skipped from its mirror's partials */
static void emit_cu_gemm_fin(sbuf *b, const jprog *p, int ki, const gcfg *c, const char *name)
{
    const kern *k = &p->k[ki];
    int sl[256];
    const int ns = kslots(p, k, sl);
    sb(b, "extern \"C\" __global__ void __launch_bounds__(256) %s_f(", name);
    for (int i = 0; i < ns; i++) sb(b, "%s%s *b%d", i ? ", " : "", ctype(p->slot[sl[i]].dt), sl[i]);
    sb(b, ") {\n");
    const long long M = k->gm, N = k->gn, n = (long long)k->gb * M * N;
    sb(b, "    const int64_t e = (int64_t)blockIdx.x * 256 + threadIdx.x;\n    if (e >= %lldll) return;\n", n);
    sb(b, "    const int64_t v0 = e / %lldll, w1 = e / %lldll %% %lldll, w2 = e %% %lldll;\n", M * N, N, M, N);
    if (k->gsym)
        sb(b, "    const int keep = w1 / %d * %d < w2 / %d * %d + %d;\n    const int64_t s1 = keep ? w1 : w2, s2 = keep ? w2 : w1;\n", c->bm, c->bm, c->bn,
           c->bn, c->bn);
    else sb(b, "    const int64_t s1 = w1, s2 = w2;\n");
    sb(b, "    float a = 0.f;\n    {\n        const int64_t v1 = s1, v2 = s2;\n");
    emit_sub(b, k, k->gout, 8);
    sb(b, "        for (int j = 0; j < %d; j++) a += b%d[%lldll + j * %lldll + t%d];\n    }\n", c->split, k->part - 1, (long long)gemm_ct(k),
       (long long)p->slot[k->out].numel, k->gout);
    sb(b, "    {\n        const int64_t v1 = w1, v2 = w2;\n");
    emit_sub(b, k, k->gout, 8);
    sb(b, (int)p->slot[k->out].dt == ST_BF16 ? "        b%d[t%d] = nwc_stbf(a);\n    }\n}\n" : "        b%d[t%d] = a;\n    }\n}\n", k->out, k->gout);
}
int nwc_gemm_fin(const kern *k, const gcfg *c) { return k->rs || (c->split > 1 && k->part); }
/* NWC_PERFLINT: a built GEMM's slower paths, as emit_cu_gemm_main takes them under its schedule */
void nwc_gemm_lint(const jprog *p, int ki)
{
    const kern *k = &p->k[ki];
    const gcfg *c = &p->cfg[ki];
    const char *gm = getenv("NWC_GEMM");
    char d[64];
    snprintf(d, sizeof d, "%lld x %lld x %lld", (long long)k->gm, (long long)k->gn, (long long)k->gk);
    if (c->prec == GP_F32 && gm && strcmp(gm, "f32"))
        nwc_lint(p, ki, "gemm-f32", -1, nullptr, k->dfma ? "nt_matmul, not nt_matmul_f32, where bf16 products suffice" : "a tile the tensor cores take (the tuner's choice; NWC_TUNE=1)",
                 "GEMM %s on f32 FMA, not the tensor cores%s", d, k->dfma ? " (nt_matmul_f32)" : "");
    if (c->prec != GP_BF16) return;
    const int WY = c->tm, WX = c->tn, NW = WY * WX, BM = c->bm, BN = c->bn, BK = c->bk, NTL = BN / WX / 8;
    if (k->gmx && !gemm_mqok(k, c)) {
        const char *why = !nwc_gpu_has(GPU_MXMMA) ? "no block-scaled mma on this GPU" : k->gsym ? "a symmetric product (X X^T)" : !gemm_q(k) ? "NWC_GEMM_MXQ=0"
                        : !k->part ? "no scratch slot for the rounded operands" : "its tile (BN / warps not a multiple of 16, or over 48 KB of stages)";
        nwc_lint(p, ki, "gemm-mx-staged", -1, nullptr, "a tile of multiples of 16 a warp (the tuner's), or bf16 for this GEMM's site",
                 "MX GEMM %s rounds its operands each k step in staging (the slow form), not once: %s", d, why);
    }
    if (k->gmx && !nwc_gpu_has(GPU_MXMMA))
        nwc_lint(p, ki, "prec-site", -1, nullptr, "the site's format bf16 on this GPU", "GEMM %s's MX site runs as bf16: no block-scaled mma", d);
    if (gemm_mqok(k, c)) return;
    ldop la, lb;
    ld_init(&la, k, k->ga, BM, BK, c->aord, 32 * NW, 1, "v1", "m0", k->gm, "a");
    ld_init(&lb, k, k->gbx, BN, BK, c->bord, 32 * NW, 2, "v2", "n0", k->gn, "b");
    const char *ep = getenv("NWC_GEMM_PIPE");
    const int pipe = la.cnt && lb.cnt && la.cnt % 2 == 0 && lb.cnt % 2 == 0 && !(ep && !strcmp(ep, "0"));
    if (!pipe)
        nwc_lint(p, ki, "gemm-nopipe", -1, nullptr, "operands that are plain loads or short expressions (materialise the operand: a buffer)",
                 "GEMM %s not software pipelined: an operand's per-thread elements are not fixed (%s)", d, !la.cnt ? "A" : !lb.cnt ? "B" : "odd count");
    else {
        const int va = ld_vec(k, &la, k->ga, 1, k->gm), vb = ld_vec(k, &lb, k->gbx, 2, k->gn);
        if (!va || !vb)
            nwc_lint(p, ki, "gemm-scalar-load", -1, nullptr, "the operand contiguous along k (or along its rows, 4 at a time), K and the row count multiples of 4",
                     "GEMM %s loads operand %s a float at a time (no float4: not contiguous, or a size not a multiple of 4)", d, !va && !vb ? "A and B" : !va ? "A" : "B");
        if (k->gmx && !(BK == 32 && NTL % 2 == 0 && (va == 4 || BM * 8 % (32 * NW) == 0) && (vb == 4 || BN * 8 % (32 * NW) == 0)))
            nwc_lint(p, ki, "prec-site", -1, nullptr, "a tile with BK 32 and an even count of n tiles a warp (the tuner's)", "GEMM %s's MX site runs as bf16: its tile has no MX form", d);
    }
    ld_free(&la), ld_free(&lb);
}
static void emit_cu_gemm_body(sbuf *b, const jprog *p, int ki, const gcfg *c, const char *name)
{
    emit_cu_gemm_main(b, p, ki, c, name);
    if (p->k[ki].rs) emit_cu_gemm_rsfin(b, p, ki, c, name);
    else if (nwc_gemm_fin(&p->k[ki], c)) emit_cu_gemm_fin(b, p, ki, c, name);
    if (gemm_q(&p->k[ki]) && p->k[ki].part) emit_cu_gemm_pre(b, p, ki, name);
}

char *nwc_emit_cu_gemm(const jprog *p, int ki, const gcfg *c, const char *name)
{
    sbuf b = {0};
    emit_cu_gemm_body(&b, p, ki, c, name);
    return b.s;
}

/* split-K when the output tiles alone leave the device idle: aim at 4 blocks per SM, each split at least 4 k-tiles */
/* NWC_TC5CFG=BN,NP,ST: only that tcgen05 tile (0 any) */
static int tc5_cfg_ok(int bn, int np, int st)
{
    const char *e = getenv("NWC_TC5CFG");
    int b = 0, n = 0, s = 0;
    if (!e || sscanf(e, "%d,%d,%d", &b, &n, &s) < 1) return 1;
    return (!b || b == bn) && (!n || n == np) && (!s || s == st);
}
static int ksplit(const kern *k, const gcfg *c, int sms)
{
    if (k->gpair || k->gsplit) return 1;   /* (a paired or split epilogue stores the value itself, no partials) */
    int64_t blocks = ((k->gm + c->bm - 1) / c->bm) * ((k->gn + c->bn - 1) / c->bn) * k->gb;
    if (k->gsym) {   /* (the tiles it keeps: m0 < n0 + bn) */
        blocks = 0;
        for (int64_t n0 = 0; n0 < k->gn; n0 += c->bn) blocks += ((n0 + c->bn < k->gm ? n0 + c->bn : k->gm) + c->bm - 1) / c->bm;
        blocks *= k->gb;
    }
    int64_t s = (4 * sms + blocks - 1) / blocks;
    const int64_t mx = k->gk / (4 * c->bk);
    if (s > mx) s = mx;
    if (s * k->gb > 65535) s = 65535 / k->gb;
    return s < 1 ? 1 : (int)s;
}
static int gemm_candidates(const kern *k, gprec prec, int sms, gcfg *out, int max);
/* (row statistics, kern rs: tiles of 64 columns or more - the partials' n tiles; no split-K, no tcgen05 tile: emit_rs is in
   the mma and FMA epilogues. Up to 128 x 128: its shared arrays are a row's warp columns (the mma's lanes shuffled first),
   a few KB beside the operands' - capped at 64 x 128 with a slot a lane, the logits GEMM ran 6.3 ms, 2.5x its floor) */
int nwc_gemm_candidates(const kern *k, gprec prec, int sms, gcfg *out, int max)
{
    int n = gemm_candidates(k, prec, sms, out, max);
    if (gemm_mxst(k) && k->part) {   /* (an MX-stored paired output: the block-scaled ring's schedules whose shared memory holds its tile;
                                         lowering sizing the scratch, before the part slot: all of them) */
        int m = 0;
        for (int i = 0; i < n; i++) {
            gcfg q = out[i];
            q.split = 1;
            if (gemm_mxst_fits(k, &q)) out[m++] = q;
        }
        if (!m && prec == GP_BF16) nwc_fail("GEMM %lld x %lld x %lld: an MX-stored paired output and no schedule for it", (long long)k->gm, (long long)k->gn, (long long)k->gk);
        return m;
    }
    if (!k->rs) return n;
    int m = 0;
    for (int i = 0; i < n; i++)
        if (out[i].bn >= 64 && out[i].prec != GP_TC5) out[m] = out[i], out[m++].split = 1;
    return m;
}
static int gemm_candidates(const kern *k, gprec prec, int sms, gcfg *out, int max)
{
    int n = 0;
    if (prec == GP_F32) {
        static const int t[][5] = {{64, 64, 8, 4, 4}, {128, 64, 8, 8, 4}, {64, 128, 8, 4, 8}, {128, 128, 8, 8, 8}, {32, 64, 8, 2, 4}, {32, 32, 8, 2, 2}};
        for (size_t i = 0; i < sizeof t / sizeof *t; i++)
            for (int o = 0; o < 4 && n < max; o++)
                out[n] = (gcfg){t[i][0], t[i][1], t[i][2], t[i][3], t[i][4], o & 1, o >> 1, prec, 1}, out[n].split = ksplit(k, &out[n], sms), n++;
    } else {
        static const int t[][4] = {{64, 64, 2, 2}, {128, 64, 2, 2}, {64, 128, 2, 2}, {128, 128, 2, 4}, {32, 64, 1, 2}, {64, 32, 2, 1}, {16, 64, 1, 2}};
        for (size_t i = 0; i < sizeof t / sizeof *t; i++)
            for (int o = 0; o < 4 && n < max; o++)
                out[n] = (gcfg){t[i][0], t[i][1], 32, t[i][2], t[i][3], o & 1, o >> 1, prec, 1}, out[n].split = ksplit(k, &out[n], sms), n++;
        /* the block-scaled ring's larger tiles (warps of 64 x 64; dynamic shared memory: emit_gemm_mxq), its alone */
        static const int tq[][4] = {{128, 256, 2, 4}, {256, 128, 4, 2}, {128, 128, 2, 2}};
        for (size_t i = 0; i < sizeof tq / sizeof *tq && prec == GP_BF16 && gemm_q(k); i++)
            if (n < max) {
                out[n] = (gcfg){tq[i][0], tq[i][1], 32, tq[i][2], tq[i][3], 0, 0, prec, 1}, out[n].split = ksplit(k, &out[n], sms);
                n += gemm_qs_n(k, &out[n], 2) <= nwc_gpu_smem();
            }
        /* sm_100a / sm_103a: the tcgen05 tiles (128 x 64 / 128 / 256; 4 or 8 staging warps, 2 to 4 stages of 64 k within the shared
           memory); NWC_TC5=0 leaves them out, =1 has them alone */
        const char *e5 = getenv("NWC_TC5");
        if (prec == GP_BF16 && !k->gsym && !k->gpair && !k->gsplit && nwc_gpu_has(GPU_TC5) && e5 && !strcmp(e5, "1")) n = 0;
        if (prec == GP_BF16 && !k->gsym && !k->gpair && !k->gsplit && nwc_gpu_has(GPU_TC5) && !(e5 && !strcmp(e5, "0")))
            for (int bn = 64; bn <= 256; bn *= 2)
                for (int np = 4; np <= 8; np *= 2)
                    for (int st = 2; st <= 4 && n < max; st++)
                        if (st * (128 + bn) * 128 + 1024 <= 227 * 1024 && tc5_cfg_ok(bn, np, st))
                            out[n] = (gcfg){128, bn, 64, np, st, 0, 0, GP_TC5, 1}, out[n].split = ksplit(k, &out[n], sms), n++;
        /* the block-scaled ring's tiles again at each other depth that fits (gcfg qs; after all the rest: the heuristic and the
           shipped picks keep the rule's). The rule's 3 stages for fc1 13829 x 6912 x 480 ran 16 % slower than 2 and the tuner
           could not see it (vast jobs 724, 725) */
        const int cap = nwc_gpu_smem() < 99 * 1024 ? nwc_gpu_smem() : 99 * 1024, nq = n;
        for (int i = 0; i < nq && prec == GP_BF16 && gemm_q(k); i++)
            for (int qs = 2; qs <= 4 && out[i].bm * out[i].bn >= 128 * 128; qs++) {
                gcfg q = out[i];
                q.qs = qs;
                if (n < max && qs != gemm_qs(k, &out[i]) && !(qs == 2 && gemm_qd(k).on) && gemm_qs_n(k, &q, qs) <= cap) out[n++] = q;
            }
    }
    return n;
}
