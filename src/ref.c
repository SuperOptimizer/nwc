/* The reference interpreter: every node in double, one plain loop nest per op. The oracle every compiled kernel is
   compared with; written to be obviously right, not fast. */
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
#include "../third_party/ultra/mx.h"

uint64_t nwc_hash(uint64_t seed, uint64_t i)
{
    uint64_t z = seed ^ (i + 1) * 0x9e3779b97f4a7c15ull;   /* splitmix64 of the pair */
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ z >> 27) * 0x94d049bb133111ebull;
    return z ^ z >> 31;
}

/* round to nearest even into a float format of mbits fraction bits, least normal exponent emin and largest finite value
   maxv; sat: values beyond maxv become +-maxv (fp8), else they overflow to infinity (bf16, f16) */
static double qround(double v, int mbits, int emin, double maxv, int sat)
{
    if (!fp_isfinite(v) || v == 0) return v;
    const double a = fabs(v);
    int e;
    frexp(a, &e);   /* a = f 2^e, f in [0.5, 1): the leading bit has weight 2^(e - 1) */
    e -= 1;
    if (e < emin) e = emin;
    const double q = ldexp(1.0, e - mbits);
    double r = nearbyint(a / q) * q;
    if (r > maxv) r = sat ? maxv : HUGE_VAL;
    return v < 0 ? -r : r;
}
double nwc_quant(double v, int fmt)
{
    switch (fmt) {
    case NT_FMT_BF16: return qround(v, 7, -126, 0x1.fep127, 0);
    case NT_FMT_F16: return qround(v, 10, -14, 65504.0, 0);
    case NT_FMT_E4M3: return qround(v, 3, -6, 448.0, 1);
    case NT_FMT_E5M2: return qround(v, 2, -14, 57344.0, 1);
    }
    nwc_fail("nwc_quant: format %d", fmt);
}

/* the kernels' storage codecs (mxq.inc), on the same float operations */
#define F static inline
static inline uint32_t nwc_bits(float f) { return f2u(f); }
static inline float nwc_float(uint32_t u) { return u2f(u); }
static inline unsigned nwc_e2m1(float x) { return e2m1_rn(x); }
static inline float nwc_e2m1_dec(unsigned n) { return e2m1_dec(n); }
static inline float nwc_bf16(float v)
{
    const uint32_t u = nwc_bits(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return v;
    return nwc_float(((u + 0x7fffu + (u >> 16 & 1u)) >> 16) << 16);
}
#include "mxq.inc"
#undef F

/* a stored format (NWC_ACT; OP_QUANT a[1] = axis + 1): bf16, or blocks of 32 along the axis (the last one shorter) with
   element i's rounding keyed by its flat index, as the kernels store it (lower.c K_QST) */
static void quant_store(const nt_node *t, const double *xv, double *o)
{
    const int ax = (int)t->a[1] - 1, f = (int)t->a[0];
    const uint64_t seed = nwc_sr_seed((uint64_t)t->a[2]);   /* (salted with the step: graph.c nwc_sr_step) */
    const int64_t n = nwc_numel(t), L = t->shape[ax];
    if (f == NT_FMT_BF16) {
        for (int64_t i = 0; i < n; i++) o[i] = nwc_bf16((float)xv[i]);
        return;
    }
    int64_t in = 1;
    for (int d = ax + 1; d < t->rank; d++) in *= t->shape[d];
    for (int64_t q = 0; q < n / (L * in); q++)
        for (int64_t i = 0; i < in; i++)
            for (int64_t b0 = 0; b0 < L; b0 += 32) {
                const int m = L - b0 < 32 ? (int)(L - b0) : 32;
                const int64_t base = (q * L + b0) * in + i;
                float v[32];
                for (int j = 0; j < m; j++) v[j] = (float)xv[base + j * in];
                const float sc = nwc_mx_scale(nwc_mxq(v, m, f == NT_FMT_MX4, seed, (uint64_t)base, (uint64_t)in));
                for (int j = 0; j < m; j++) o[base + j * in] = v[j] * sc;
            }
}

void nwc_ref_quant_store(const nt_node *t, const double *x, double *o) { quant_store(t, x, o); }

static void strides(const nt_node *t, int64_t *st)
{
    int64_t s = 1;
    for (int i = t->rank - 1; i >= 0; i--) st[i] = s, s *= t->shape[i];
}
static void unravel(int64_t f, const nt_node *t, int64_t *ix)
{
    for (int i = t->rank - 1; i >= 0; i--) ix[i] = t->shape[i] ? f % t->shape[i] : 0, f = t->shape[i] ? f / t->shape[i] : 0;
}

static double un(nwc_op op, double x)
{
    switch (op) {
    case OP_NEG: return -x;
    case OP_EXP: return exp(x);
    case OP_LOG: return log(x);
    case OP_SQRT: return sqrt(x);
    case OP_RECIP: return 1.0 / x;
    case OP_RELU: return x > 0 ? x : 0;
    case OP_SIGMOID: return 1.0 / (1.0 + exp(-x));
    case OP_TANH: return tanh(x);
    case OP_ABS: return fabs(x);
    case OP_SIN: return sin(x);
    case OP_COS: return cos(x);
    case OP_FLOOR: return floor(x);
    case OP_ERF: return erf(x);
    default: nwc_fail("un: %s", nwc_op_name[op]);
    }
}
static double bin(nwc_op op, double a, double b)
{
    switch (op) {
    case OP_ADD: return a + b;
    case OP_SUB: return a - b;
    case OP_MUL: return a * b;
    case OP_DIV: return a / b;
    case OP_MAX: return a >= b ? a : b;
    case OP_MIN: return a <= b ? a : b;
    case OP_LT: return a < b;
    case OP_EQ: return a == b;
    default: nwc_fail("bin: %s", nwc_op_name[op]);
    }
}
static double cast(double v, nt_dtype dt)
{
    if (dt == NT_F32) return v;
    const double t = fp_isfinite(v) ? trunc(v) : 0;   /* a non-finite value casts to 0 */
    if (dt == NT_I32) return t > 2147483647.0 ? 2147483647.0 : t < -2147483648.0 ? -2147483648.0 : t;
    const double m = fmod(t, 256.0);
    return m < 0 ? m + 256 : m;   /* U8: modulo 256, as C converts an integer to unsigned char */
}

/* the three conv loops share one walk over (n, co, output position, ci, tap) */
static void conv_walk(const nt_node *t, const nt_node *x, const nt_node *w, const nt_node *y, const double *xv, const double *wv,
                      const double *yv, double *out, int mode)
{
    const int nd = t->cv[10], G = t->cv[9];
    int64_t xs[3] = {1, 1, 1}, ks[3] = {1, 1, 1}, os[3] = {1, 1, 1};
    int s[3] = {1, 1, 1}, p[3] = {0, 0, 0}, d[3] = {1, 1, 1};
    for (int i = 0; i < nd; i++) {
        const int j = 3 - nd + i;
        xs[j] = x->shape[2 + i], ks[j] = w->shape[2 + i], os[j] = y->shape[2 + i];
        s[j] = t->cv[i], p[j] = t->cv[3 + i], d[j] = t->cv[6 + i];
    }
    const int64_t N = x->shape[0], Ci = x->shape[1], Co = w->shape[0], Cig = w->shape[1], Cog = Co / G;
    const int64_t XV = xs[0] * xs[1] * xs[2], KV = ks[0] * ks[1] * ks[2], OV = os[0] * os[1] * os[2];
    for (int64_t n = 0; n < N; n++)
        for (int64_t co = 0; co < Co; co++) {
            const int64_t g = co / Cog;
            for (int64_t o0 = 0; o0 < os[0]; o0++)
                for (int64_t o1 = 0; o1 < os[1]; o1++)
                    for (int64_t o2 = 0; o2 < os[2]; o2++) {
                        const int64_t oi = (n * Co + co) * OV + (o0 * os[1] + o1) * os[2] + o2;
                        double acc = 0;
                        for (int64_t ci = 0; ci < Cig; ci++) {
                            const int64_t xc = (n * Ci + g * Cig + ci) * XV, wc = (co * Cig + ci) * KV;
                            for (int64_t k0 = 0; k0 < ks[0]; k0++) {
                                const int64_t i0 = o0 * s[0] - p[0] + k0 * d[0];
                                if (i0 < 0 || i0 >= xs[0]) continue;
                                for (int64_t k1 = 0; k1 < ks[1]; k1++) {
                                    const int64_t i1 = o1 * s[1] - p[1] + k1 * d[1];
                                    if (i1 < 0 || i1 >= xs[1]) continue;
                                    for (int64_t k2 = 0; k2 < ks[2]; k2++) {
                                        const int64_t i2 = o2 * s[2] - p[2] + k2 * d[2];
                                        if (i2 < 0 || i2 >= xs[2]) continue;
                                        const int64_t xi = xc + (i0 * xs[1] + i1) * xs[2] + i2, wi = wc + (k0 * ks[1] + k1) * ks[2] + k2;
                                        if (mode == 0) acc += xv[xi] * wv[wi];
                                        else if (mode == 1) out[xi] += yv[oi] * wv[wi];
                                        else out[wi] += yv[oi] * xv[xi];
                                    }
                                }
                            }
                        }
                        if (mode == 0) out[oi] = acc;
                    }
        }
}

/* the weight gradient on the block-scaled mma (graph.c wg_mx; conv_cu.c emit_wgq_*): 3^3, stride 1, pad 1 (z: 0 or 1); g rounded to blocks
   of 32 along x (stochastically under the seed a[7]: below), x as three views v_k[x] = x[x + k - 1] (zero outside) each
   rounded so, nearest; then the sums of their products */
static void wg_mx(const nt_node *t, const nt_node *x, const nt_node *g, const double *xv, const double *gv, double *out)
{
    const int f4 = t->a[6] == NT_FMT_MX4;
    const uint64_t seed = nwc_sr_seed((uint64_t)t->a[7]);
    /* (D: g's planes, DX x's: D + 2 at z pad 0) */
    const int64_t N = x->shape[0], Ci = x->shape[1], Co = g->shape[1], D = g->shape[2], DX = x->shape[2], H = x->shape[3], W = x->shape[4], R = N * D * H;
    const int pz = t->cv[3];
    double *gq = malloc(sizeof *gq * (size_t)(N * Co * D * H * W)), *vq = malloc(sizeof *vq * (size_t)(3 * N * Ci * DX * H * W));
    float v[32];
    for (int64_t r = 0; r < N * Co * D * H; r++)
        for (int64_t b0 = 0; b0 < W; b0 += 32) {
            const int m = W - b0 < 32 ? (int)(W - b0) : 32;
            for (int j = 0; j < m; j++) v[j] = (float)gv[r * W + b0 + j];
            float sc;
            if (seed) {   /* value j's uniform: 16 bits (j % 4) of the hash of (block, j / 4), the block r nb + b0 / 32 */
                uint32_t am = 0;
                for (int j = 0; j < m; j++) {
                    v[j] = nwc_mx_ftz(v[j]);
                    const uint32_t a = nwc_bits(v[j]) & 0x7fffffffu;
                    am = a > am ? a : am;
                }
                const int e = nwc_mx_e(am, f4);
                const float mm = nwc_float((uint32_t)(127 - e) << 23);
                const uint64_t fb = ((uint64_t)r * (uint64_t)((W + 31) / 32) + (uint64_t)(b0 / 32)) * 8;
                for (int j = 0; j < m; j++) {
                    const float u = (float)(uint32_t)(nwc_hash(seed, fb + (uint64_t)(j / 4)) >> 16 * (j % 4) & 0xffffu) * 0x1p-16f;
                    v[j] = f4 ? nwc_q_e2m1(v[j] * mm, u, 1) : nwc_q_e4m3(v[j] * mm, u, 1);
                }
                sc = nwc_mx_scale((unsigned)(e + 127));
            } else sc = nwc_mx_scale(nwc_mxq(v, m, f4, 0, 0, 0));
            for (int j = 0; j < m; j++) gq[r * W + b0 + j] = v[j] * sc;
        }
    for (int k = 0; k < 3; k++)
        for (int64_t r = 0; r < N * Ci * DX * H; r++)
            for (int64_t b0 = 0; b0 < W; b0 += 32) {
                const int m = W - b0 < 32 ? (int)(W - b0) : 32;
                for (int j = 0; j < m; j++) {
                    const int64_t xi = b0 + j + k - 1;
                    v[j] = xi >= 0 && xi < W ? (float)xv[r * W + xi] : 0.f;
                }
                const float sc = nwc_mx_scale(nwc_mxq(v, m, f4, 0, 0, 0));
                for (int j = 0; j < m; j++) vq[(k * N * Ci * DX * H + r) * W + b0 + j] = v[j] * sc;
            }
    memset(out, 0, sizeof *out * (size_t)(Co * Ci * 27));
    for (int64_t co = 0; co < Co; co++)
        for (int64_t ci = 0; ci < Ci; ci++)
            for (int tp = 0; tp < 27; tp++) {
                const int kz = tp / 9, ky = tp / 3 % 3, kx = tp % 3;
                double s = 0;
                for (int64_t q = 0; q < R; q++) {
                    const int64_t n = q / (D * H), z = q / H % D, y = q % H, iz = z + kz - pz, iy = y + ky - 1;
                    if (iz < 0 || iz >= DX || iy < 0 || iy >= H) continue;
                    const double *a = gq + (((n * Co + co) * D + z) * H + y) * W, *b = vq + ((((kx * N + n) * Ci + ci) * DX + iz) * H + iy) * W;
                    for (int64_t i = 0; i < W; i++) s += a[i] * b[i];
                }
                out[(co * Ci + ci) * 27 + tp] = s;
            }
    free(gq), free(vq);
}

static void attn_eval(const nt_node *t, double *o);
static void attn_bwd_eval(const nt_node *t, double *o);
static void eval(nt_node *t)
{
    const int64_t n = nwc_numel(t);
    double *o = t->val = calloc((size_t)(n ? n : 1), sizeof(double));
    if (!o) nwc_fail("out of memory (%lld values)", (long long)n);
    nt_node *x = t->nin ? t->in[0] : nullptr;
    const double *xv = x ? x->val : nullptr, *yv = t->nin > 1 ? t->in[1]->val : nullptr;
    int64_t ix[NT_MAXDIM], st[NT_MAXDIM];
    switch (t->op) {
    case OP_INPUT:
        for (int64_t i = 0; i < n; i++)
            o[i] = t->dt == NT_F32 ? ((const float *)t->raw)[i] : t->dt == NT_I32 ? ((const int32_t *)t->raw)[i] : ((const uint8_t *)t->raw)[i];
        break;
    case OP_PARAM: nwc_fail("eval: a parameter without a value");
    case OP_CONST: for (int64_t i = 0; i < n; i++) o[i] = cast(t->c, t->dt); break;
    case OP_ARANGE: for (int64_t i = 0; i < n; i++) o[i] = (double)i; break;
    case OP_RAND: for (int64_t i = 0; i < n; i++) o[i] = (double)(nwc_hash((uint64_t)t->a[0], (uint64_t)i) >> 11) * 0x1p-53; break;
    case OP_NEG: case OP_EXP: case OP_LOG: case OP_SQRT: case OP_RECIP: case OP_RELU: case OP_SIGMOID: case OP_TANH: case OP_ABS:
    case OP_SIN: case OP_COS: case OP_FLOOR: case OP_ERF:
        for (int64_t i = 0; i < n; i++) o[i] = un(t->op, xv[i]);
        break;
    case OP_CAST: for (int64_t i = 0; i < n; i++) o[i] = cast(xv[i], t->dt); break;
    case OP_QUANT:
        if (t->a[1]) quant_store(t, xv, o);
        else if (t->a[0] == NT_FMT_MX4) {
            for (int64_t b = 0; b < n; b += 32) {
                float v[32];
                for (int j = 0; j < 32; j++) v[j] = (float)xv[b + j];
                mx4_qdq(v, 0, 0, 0);
                for (int j = 0; j < 32; j++) o[b + j] = v[j];
            }
        } else
            for (int64_t i = 0; i < n; i++) o[i] = nwc_quant(xv[i], (int)t->a[0]);
        break;
    case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_MAX: case OP_MIN: case OP_LT: case OP_EQ:
        for (int64_t i = 0; i < n; i++) o[i] = cast(bin(t->op, xv[i], yv[i]), t->dt);
        break;
    case OP_WHERE: {
        const double *bv = t->in[2]->val;
        for (int64_t i = 0; i < n; i++) o[i] = xv[i] != 0 ? yv[i] : bv[i];
        break;
    }
    case OP_SUM: case OP_AMAX: {
        strides(t, st);
        if (t->op == OP_AMAX)
            for (int64_t i = 0; i < n; i++) o[i] = -DBL_MAX;
        for (int64_t i = 0, m = nwc_numel(x); i < m; i++) {
            unravel(i, x, ix);
            int64_t f = 0;
            for (int d = 0; d < t->rank; d++) f += (t->a[0] >> d & 1 ? 0 : ix[d]) * st[d];
            if (t->op == OP_SUM) o[f] += xv[i];
            else if (xv[i] > o[f]) o[f] = xv[i];
        }
        break;
    }
    case OP_RESHAPE: memcpy(o, xv, (size_t)n * sizeof(double)); break;
    case OP_PERMUTE: case OP_EXPAND: case OP_SLICE: case OP_PAD: case OP_FLIP: {
        int64_t xst[NT_MAXDIM];
        strides(x, xst);
        for (int64_t i = 0; i < n; i++) {
            unravel(i, t, ix);
            int64_t f = 0, in = 1;
            for (int d = 0; d < t->rank; d++) {
                int64_t k = ix[d];
                switch (t->op) {
                case OP_PERMUTE: f += k * xst[t->a[d]]; continue;
                case OP_EXPAND: k = x->shape[d] == 1 ? 0 : k; break;
                case OP_SLICE: k += t->a[d]; break;
                case OP_PAD: k -= t->a[d], in &= k >= 0 && k < x->shape[d]; break;
                default: k = t->a[0] >> d & 1 ? x->shape[d] - 1 - k : k; break;
                }
                f += k * xst[d];
            }
            o[i] = in ? xv[f] : 0;
        }
        break;
    }
    case OP_GATHER: {
        const int64_t m = nwc_numel(x);
        for (int64_t i = 0; i < n; i++) {
            const int64_t k = (int64_t)yv[i];
            if (k < 0 || k >= m) nwc_fail("gather: index %lld of %lld", (long long)k, (long long)m);
            o[i] = xv[k];
        }
        break;
    }
    case OP_SCATTER_ADD:
        for (int64_t i = 0, m = nwc_numel(x); i < m; i++) {
            const int64_t k = (int64_t)xv[i];
            if (k < 0) continue;   /* (nothing to add) */
            if (k >= n) nwc_fail("scatter_add: index %lld of %lld", (long long)k, (long long)n);
            o[k] += yv[i];
        }
        break;
    case OP_MATMUL: {
        const int r = t->rank;
        const int64_t M = t->shape[r - 2], N = t->shape[r - 1], K = x->shape[r - 1], B = n / (M * N != 0 ? M * N : 1);
        for (int64_t b = 0; b < B; b++)
            for (int64_t i = 0; i < M; i++)
                for (int64_t j = 0; j < N; j++) {
                    double s = 0;
                    for (int64_t k = 0; k < K; k++) s += xv[(b * M + i) * K + k] * yv[(b * K + k) * N + j];
                    o[(b * M + i) * N + j] = s;
                }
        break;
    }
    case OP_CONV: conv_walk(t, x, t->in[1], t, xv, yv, nullptr, o, 0); break;
    case OP_CONV_BWD_DATA: conv_walk(t, t, t->in[1], x, nullptr, yv, xv, o, 1); break;     /* in: g, w; out: gx */
    case OP_CONV_BWD_WEIGHT:   /* in: x, g; out: gw */
        if (t->a[6]) wg_mx(t, x, t->in[1], xv, yv, o);
        else conv_walk(t, x, t, t->in[1], xv, nullptr, yv, o, 2);
        break;
    case OP_ALLREDUCE: memcpy(o, xv, (size_t)n * sizeof *o); break;   /* (one replica) */
    case OP_ATTN: attn_eval(t, o); break;
    case OP_ATTN_BWD: attn_bwd_eval(t, o); break;
    case OP_COUNT: break;
    }
}

/* attention (OP_ATTN, OP_ATTN_BWD): key j visible from query i */
static int attn_vis(const nt_node *t, int64_t i, int64_t j)
{
    return !(t->a[0] && j > i) && !(t->a[1] && (i - j >= t->a[1] || j - i >= t->a[1]));
}
/* the scores s[j] of query i of batch entry b (scaled, masked; -inf where hidden) */
static void attn_scores(const nt_node *f, int64_t b, int64_t i, double *s)
{
    const int r = f->rank;
    const int64_t Sq = f->shape[r - 2], D = f->in[0]->shape[r - 1], Sk = f->in[1]->shape[r - 2];
    const double *q = f->in[0]->val + (b * Sq + i) * D, *k = f->in[1]->val + b * Sk * D, sc = 1 / sqrt((double)D);
    for (int64_t j = 0; j < Sk; j++) {
        double a = 0;
        for (int64_t d = 0; d < D; d++) a += q[d] * k[j * D + d];
        s[j] = attn_vis(f, i, j) ? a * sc + (f->a[2] ? f->in[3]->val[(b * Sq + i) * Sk + j] : 0) : -INFINITY;
    }
}
static void attn_eval(const nt_node *t, double *o)
{
    const int r = t->rank;
    const int64_t Sq = t->shape[r - 2], Sk = t->in[1]->shape[r - 2], Dv = t->in[2]->shape[r - 1], B = nwc_numel(t) / (Sq * (Dv + 1));
    double *s = malloc(sizeof(double) * (size_t)(Sk ? Sk : 1));
    for (int64_t b = 0; b < B; b++)
        for (int64_t i = 0; i < Sq; i++) {
            attn_scores(t, b, i, s);
            double m = -INFINITY, l = 0;
            for (int64_t j = 0; j < Sk; j++) m = s[j] > m ? s[j] : m;
            double *y = o + (b * Sq + i) * (Dv + 1);
            if (m == -INFINITY) {   /* every key hidden: zeros */
                y[Dv] = -INFINITY;
                continue;
            }
            for (int64_t j = 0; j < Sk; j++) l += s[j] = exp(s[j] - m);
            const double *v = t->in[2]->val + b * Sk * Dv;
            for (int64_t j = 0; j < Sk; j++)
                for (int64_t e = 0; e < Dv; e++) y[e] += s[j] / l * v[j * Dv + e];
            y[Dv] = m + log(l);
        }
    free(s);
}
static void attn_bwd_eval(const nt_node *t, double *o)
{
    const nt_node *f = t->in[3];
    const int r = f->rank;
    const int64_t Sq = f->shape[r - 2], D = f->in[0]->shape[r - 1], Sk = f->in[1]->shape[r - 2], Dv = f->in[2]->shape[r - 1];
    const int64_t B = nwc_numel(f) / (Sq * (Dv + 1)), W = Sq * D + Sk * D + Sk * Dv;
    const double sc = 1 / sqrt((double)D);
    double *s = malloc(sizeof(double) * (size_t)(Sk ? Sk : 1));
    for (int64_t b = 0; b < B; b++) {
        const double *q = f->in[0]->val + b * Sq * D, *k = f->in[1]->val + b * Sk * D, *v = f->in[2]->val + b * Sk * Dv;
        double *dq = o + b * W, *dk = dq + Sq * D, *dv = dk + Sk * D;
        for (int64_t i = 0; i < Sq; i++) {
            const double *y = f->val + (b * Sq + i) * (Dv + 1), *g = t->in[4]->val + (b * Sq + i) * Dv;
            if (y[Dv] == -INFINITY) continue;
            attn_scores(f, b, i, s);
            double Di = 0;
            for (int64_t e = 0; e < Dv; e++) Di += g[e] * y[e];
            for (int64_t j = 0; j < Sk; j++) {
                const double p = exp(s[j] - y[Dv]);
                if (!(p > 0)) continue;
                double dp = 0;
                for (int64_t e = 0; e < Dv; e++) dp += g[e] * v[j * Dv + e], dv[j * Dv + e] += p * g[e];
                const double ds = p * (dp - Di) * sc;
                for (int64_t d = 0; d < D; d++) dq[i * D + d] += ds * k[j * D + d], dk[j * D + d] += ds * q[i * D + d];
            }
        }
    }
    free(s);
}

static int by_id(const void *a, const void *b)
{
    const uint64_t x = (*(nt_node *const *)a)->id, y = (*(nt_node *const *)b)->id;
    return (x > y) - (x < y);
}

void nwc_ref_run(int n, nt_node *const *roots)
{
    nwc_param_fill_all();   /* (the parameters' initialisations, not yet made: graph.c) */
    size_t cap = (size_t)n + 256, top = 0, nl = 0;   /* (every root may go on the stack at once) */
    nt_node **stack = malloc(cap * sizeof *stack), **list = malloc(cap * sizeof *list);
    if (!stack || !list) nwc_fail("out of memory");
    /* every unrealised node the roots need; a node is marked by a non-null val of a 1-byte sentinel until it is computed */
    static double mark;
    for (int i = 0; i < n; i++) stack[top++] = roots[i];
    while (top) {
        nt_node *t = stack[--top];
        if (t->op == OP_PARAM) { nwc_sync_val(t); continue; }
        if (t->val) continue;
        t->val = &mark;
        if (nl == cap || top + 6 >= cap) {
            cap *= 2;
            stack = realloc(stack, cap * sizeof *stack), list = realloc(list, cap * sizeof *list);
            if (!stack || !list) nwc_fail("out of memory");
        }
        list[nl++] = t;
        for (int i = 0; i < t->nin; i++)
            if (!t->in[i]->val || t->in[i]->op == OP_PARAM) stack[top++] = t->in[i];
    }
    qsort(list, nl, sizeof *list, by_id);   /* inputs are always made before their users */
    /* a value is freed after its last reader (computed again should a later read want it), so a run holds what is live, not all it
       made. Kept: the roots, and what attention reads (its gradient reads its operands' operands) */
    size_t ne = 0;
    for (size_t i = 0; i < nl; i++) ne += (size_t)list[i]->nin;
    int64_t *in = malloc((ne + 1) * sizeof *in), *left = calloc(nl + 1, sizeof *left);   /* each operand's place in list (-1: not in it); readers left */
    if (!in || !left) nwc_fail("out of memory");
    for (size_t i = 0; i < nl; i++) list[i]->val = (double *)(left + i);
    ne = 0;
    for (size_t i = 0; i < nl; i++)
        for (int k = 0; k < list[i]->nin; k++) {
            const uintptr_t v = (uintptr_t)list[i]->in[k]->val, l0 = (uintptr_t)left;
            const int64_t j = v >= l0 && v < l0 + nl * sizeof *left ? (int64_t)((v - l0) / sizeof *left) : -1;
            in[ne++] = j;
            if (j >= 0) left[j] += list[i]->op == OP_ATTN || list[i]->op == OP_ATTN_BWD ? (int64_t)1 << 40 : 1;
        }
    for (int i = 0; i < n; i++) {
        const uintptr_t v = (uintptr_t)roots[i]->val, l0 = (uintptr_t)left;
        if (v >= l0 && v < l0 + nl * sizeof *left) left[(v - l0) / sizeof *left] += (int64_t)1 << 40;
    }
    for (size_t i = 0; i < nl; i++) list[i]->val = nullptr;
    ne = 0;
    for (size_t i = 0; i < nl; i++) {
        eval(list[i]);
        for (int k = 0; k < list[i]->nin; k++) {
            const int64_t j = in[ne++];
            if (j >= 0 && --left[j] == 0) free(list[j]->val), list[j]->val = nullptr;
        }
    }
    free(in), free(left);
    free(stack), free(list);
}
