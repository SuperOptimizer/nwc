/* Block-level fusion (lower.c recompute, absorb): a small GN U-Net block trained with AdamW (conv GN SiLU, pool, conv GN SiLU,
   trilinear up, concat, conv) gives the same loss and parameters with and without it (NWC_NO_RECOMP=1 NWC_NO_MULTI=1), in
   fewer kernels: an AdamW update is one kernel a parameter, not three. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"

enum { NP = 9, S = 8 };

static int env_backend(void)
{
    nwc_set_backend(nwc_backend_default());
    return nwc_backend();
}

static nt gn_silu(nt x, nt g, nt b) { return nt_silu(nt_group_norm(x, 2, g, b, 1e-5)); }

/* two AdamW steps; the second step's loss, every parameter after, the program's kernel count */
static int run(float *loss, float *par, int64_t *npar)
{
    static const int64_t shp[NP][5] = {{8, 2, 3, 3, 3}, {8}, {8}, {8, 8, 3, 3, 3}, {8}, {8}, {4, 16, 3, 3, 3}, {4}, {4}};
    static float x[2 * 2 * S * S * S], r[2 * 4 * S * S * S];
    for (int i = 0; i < 2 * 2 * S * S * S; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    for (int i = 0; i < 2 * 4 * S * S * S; i++) r[i] = (float)cos(i * 0.13);
    nt P[NP];
    for (int i = 0; i < NP; i++) {
        char nm[8];
        snprintf(nm, sizeof nm, "p%d", i);
        const int rk = shp[i][1] ? 5 : 1;
        P[i] = nt_param(nm, rk, shp[i]);
        if (rk == 5) nt_init_he(P[i], shp[i][1] * 27, 40 + i);
        else nt_init_uniform(P[i], i % 3 == 1 ? 0.8 : -0.1, i % 3 == 1 ? 1.2 : 0.1, 50 + i);
    }
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, NP, P);
    const int pad[3] = {1, 1, 1}, two[3] = {2, 2, 2};
    int nk = 0;
    for (int s = 0; s < 2; s++) {
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){2, 2, S, S, S}, x), R = nt_input(NT_F32, 5, (int64_t[]){2, 4, S, S, S}, r);
        nt h1 = gn_silu(nt_conv(X, P[0], nullptr, pad, nullptr, 1), P[1], P[2]);
        nt h2 = gn_silu(nt_conv(nt_avg_pool(h1, two, nullptr, nullptr), P[3], nullptr, pad, nullptr, 1), P[4], P[5]);
        nt u = nt_concat(2, (nt[]){nt_upsample_linear(h2, (int64_t[]){S, S, S}, 0), h1}, 1);
        nt y = nt_add(nt_conv(u, P[6], nullptr, pad, nullptr, 1), nt_reshape(P[7], 5, (int64_t[]){1, 4, 1, 1, 1}));
        y = nt_mul(y, nt_reshape(P[8], 5, (int64_t[]){1, 4, 1, 1, 1}));
        nt l = nt_mean_all(nt_square(nt_sub(y, R))), g[NP];
        nt_grad(l, NP, P, g);
        nt_opt_step(&o, g);
        nt_out(l, loss);
        nt_step_end();
        if (!s) nk = nt_mem_last().kernels;
    }
    int64_t off = 0;
    for (int i = 0; i < NP; i++) {
        nt_param_get(P[i], par + off);
        off += nwc_numel(P[i]);
    }
    *npar = off;
    nt_opt_free(&o);
    nt_free_all();
    return nk;
}

static int test_fuse_counts(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    static float p0[20000], p1[20000];
    float l0, l1;
    int64_t n;
    setenv("NWC_NO_RECOMP", "1", 1), setenv("NWC_NO_MULTI", "1", 1);
    nwc_jit_reset();
    const int k0 = run(&l0, p0, &n);
    unsetenv("NWC_NO_RECOMP"), unsetenv("NWC_NO_MULTI");
    nwc_jit_reset();
    const int k1 = run(&l1, p1, &n);
    nwc_jit_reset();
    double e = fabs(l1 - l0) / fabs(l0), mx = 0;
    for (int64_t i = 0; i < n; i++) mx = fmax(mx, fabs(p0[i]));
    for (int64_t i = 0; i < n; i++) e = fmax(e, fabs(p1[i] - p0[i]) / mx);
    printf("  kernels %d -> %d, loss %.6f / %.6f, max rel diff %.1e\n", k0, k1, l0, l1, e);
    return e > 1e-5 || k1 > k0 - 2 * NP;
}
NWC_TEST_F(fuse_counts, NWC_T_QUICK | NWC_T_PLAIN);   /* (fusion's counts, in f32: a stored format adds its own kernels) */

/* a picture sampled at computed places (each used by the gather as its index and by a mask), noised, narrowed to bytes and read by
   four (all in dyadic numbers, exact in f32): the places go into the gather's kernel (NWC_SINK_GATHER), the bytes are stored once (NWC_STORE_U8). All is the
   reference's to the bit, in fewer kernels and no more memory than without */
static int sample(float *o, float *o2, float *f, double *mb, int ref)
{
    enum { E = 70, H = 64 };
    static uint8_t src[E * E * E];
    static float w[8 * H * H * H];
    for (int i = 0; i < 8 * H * H * H; i++) w[i] = (float)((uint32_t)i * 2654435761u >> 24) / 256;
    for (int i = 0; i < E * E * E; i++) src[i] = (uint8_t)((i * 2654435761u >> 24) % 5 ? i * 40503u >> 7 : 0);
    const int64_t n = (int64_t)E * E * E, sh[5] = {1, 8, H, H, H};
    static const float d[3] = {.9375f, -.375f, 1.0625f}, p0[3] = {-1, 60, 3};
    nt_step_begin();
    nt x = nt_input_ref(NT_U8, 1, &n, src), w_ = nt_input(NT_F32, 5, sh, w), u = nt_muls(nt_add(w_, nt_flip(w_, 1u << 3)), .5), idx = nt_const(0), in = nt_const(1);
    for (int a = 0; a < 3; a++) {
        int64_t s[5] = {1, 1, 1, 1, 1};
        s[2 + a] = H;
        nt p = nt_add(nt_adds(nt_muls(nt_cast(nt_reshape(nt_arange(H), 5, s), NT_F32), d[a]), p0[a]), nt_muls(u, a ? .875 : .5));
        in = nt_mul(in, nt_mul(nt_cast(nt_ge(p, nt_const(0)), NT_F32), nt_cast(nt_lt(p, nt_const((double)E)), NT_F32)));
        idx = nt_add(nt_mul(idx, nt_const((double)E)), nt_floor(nt_min(nt_max(p, nt_const(0)), nt_const((double)(E - 1)))));
    }
    nt v = nt_mul(nt_cast(nt_gather(x, nt_expand(nt_cast(idx, NT_I32), 5, sh)), NT_F32), in), z = nt_muls(nt_flip(u, 1u << 4 | 1u << 2), 9);
    nt b = nt_cast(nt_mul(nt_floor(nt_min(nt_max(nt_add(v, z), nt_const(1)), nt_const(255))), nt_cast(nt_gt(v, nt_const(0)), NT_F32)), NT_U8);
    nt c = nt_cast(b, NT_F32), m = nt_mean_all(c);
    if (ref) nt_out(c, o);
    else nt_out_u8(b, (uint8_t *)o);
    nt_out(nt_concat(2, (nt[]){nt_reshape(m, 1, (int64_t[]){1}), nt_reshape(nt_mean_all(nt_mul(c, nt_cast(nt_gt(c, nt_const(90)), NT_F32))), 1, (int64_t[]){1})}, 0), f);
    nt_out(nt_mul(nt_floor(nt_min(nt_add(c, nt_muls(z, .75)), nt_const(255))), nt_cast(nt_gt(c, nt_const(0)), NT_F32)), o2);
    nt_out(nt_sum(c, 1u << 1 | 1u << 2 | 1u << 3, 0), f + 2);
    nt_step_end();
    const nt_mem_info q = nt_mem_last();
    *mb = (double)q.arena / 1e6;
    nt_free_all();
    return q.kernels;
}
static int test_sample_bytes(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    enum { N = 8 * 64 * 64 * 64 };
    float *o = malloc(6 * 4 * (size_t)N);
    float f[3][66];
    double mb[3] = {0};
    int nk[3] = {0}, bad = 0;
    for (int m = 0; m < 3; m++) {
        nwc_set_backend(m ? nwc_backend_default() : BK_REF);
        if (m == 1) setenv("NWC_SINK_GATHER", "0", 1), setenv("NWC_STORE_U8", "0", 1), setenv("NWC_RECOMP_DEEP", "0", 1);
        nwc_jit_reset(), nk[m] = sample(o + 2 * m * N, o + (2 * m + 1) * N, f[m], mb + m, !m);
        for (int i = N; m && i-- > 0;) o[2 * m * N + i] = ((uint8_t *)(o + 2 * m * N))[i];
        unsetenv("NWC_SINK_GATHER"), unsetenv("NWC_STORE_U8"), unsetenv("NWC_RECOMP_DEEP");
    }
    for (int m = 1; m < 3; m++) {
        if (memcmp(o, o + 2 * m * N, 8 * (size_t)N)) printf("  values differ from the reference's (%s)\n", m == 1 ? "as before" : "stored and sunk"), bad = 1;
        for (int i = 0; i < 66; i++) if (!(fabs(f[m][i] - f[0][i]) <= 1e-5 * fabs(f[0][i]))) bad = 1;
    }
    printf("  kernels %d -> %d, arena %.1f -> %.1f MB\n", nk[1], nk[2], mb[1], mb[2]);
    free(o), nwc_jit_reset();
    return bad || nk[2] >= nk[1] || mb[2] > mb[1];
}
NWC_TEST_F(sample_bytes, NWC_T_QUICK | NWC_T_PLAIN);

/* the block under NWC_NANCHECK=1 (each temporary poisoned with NaN before its first kernel, every kernel's outputs checked:
   jit.c nancheck) and lower.c's order check: no flag. A flag there once was a real read before a write (redfuse moving a
   norm's backward sums above the conv adding into the statistics they read), dismissed as the checker's own noise */
static int test_fuse_nancheck(void)
{
    if (env_backend() != BK_GPU) return NWC_SKIP;
    static float p0[20000];
    float l0;
    int64_t n;
    setenv("NWC_NANCHECK", "1", 1), setenv("NWC_GRAPH", "0", 1);
    nwc_jit_reset();
    run(&l0, p0, &n);   /* (a flag exits the process: the test fails) */
    unsetenv("NWC_NANCHECK"), unsetenv("NWC_GRAPH");
    nwc_jit_reset();
    printf("  loss %.6f\n", l0);
    return !isfinite(l0);
}
NWC_TEST(fuse_nancheck);

/* an elementwise tree over more tensors than a kernel's arguments hold (NWC_KSLOTS): a sum of 600 inputs and the squared norm
   of 600 (a gradient norm over every parameter) are cut into kernels that each fit, and equal the reference */
static int test_fuse_kslots(void)
{
    enum { NI = 600, E = 37 };
    static float x[NI][E], o[2][E + 1];
    for (int i = 0; i < NI; i++)
        for (int j = 0; j < E; j++) x[i][j] = (float)sin(i * 0.37 + j * 0.11);
    const int bk = env_backend();
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        nt_step_begin();
        nt s = nt_input(NT_F32, 1, (int64_t[]){E}, x[0]), q = nt_sum_all(nt_square(s));
        for (int i = 1; i < NI; i++) {
            nt xi = nt_input(NT_F32, 1, (int64_t[]){E}, x[i]);
            s = nt_add(s, xi), q = nt_add(q, nt_sum_all(nt_square(xi)));
        }
        nt_out(s, o[pass]), nt_out(q, o[pass] + E);
        nt_step_end();
        nt_free_all();
    }
    nwc_set_backend(bk);
    double err = 0;
    for (int j = 0; j <= E; j++) err = fmax(err, fabs(o[0][j] - o[1][j]) / (1 + fabs(o[0][j])));
    printf("  max relative error %.1e\n", err);
    return !(err < 1e-5);
}
NWC_TEST(fuse_kslots);

/* large windows: a 25^3 and a 9^3 mean (mega's CT prior) and a 5^3 max pool, separable (lib/ops.c pool: one pass an axis, not
   15625 taps in one kernel), and a map of 400 shifted views of one input: thousands of distinct offsets lifted made a kernel of
   ~317 KB of parameters mcc refused; past jit.c klift's cap they stay literals. Each pass's padded output is stored (lower.c: a
   view read at more than 4 shifted places), not inlined into the next pass. Equal to the reference */
static int test_fuse_bigwin(void)
{
    enum { D = 28, NV = 400, L = 1024 };
    static float x[2 * D * D * D], y[L + NV], o[2][3 * 2 * D * D * D + L];
    for (int i = 0; i < 2 * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    for (int i = 0; i < L + NV; i++) y[i] = (float)cos(i * 0.13);
    const int bk = env_backend();
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){1, 2, D, D, D}, x);
        nt a = nt_avg_pool(X, (int[]){25, 25, 25}, (int[]){1, 1, 1}, (int[]){12, 12, 12});
        nt b = nt_avg_pool(X, (int[]){9, 9, 9}, (int[]){1, 1, 1}, (int[]){4, 4, 4});
        nt m = nt_max_pool(X, (int[]){5, 5, 5}, (int[]){1, 1, 1}, (int[]){2, 2, 2});
        nt Y = nt_input(NT_F32, 1, (int64_t[]){L + NV}, y), v = nullptr;
        for (int i = 0; i < NV; i++) {
            nt t = nt_muls(nt_slice(Y, (int64_t[]){i}, (int64_t[]){i + L}), 1.0 + 0.001 * i);
            v = v ? nt_add(v, t) : t;
        }
        nt_out(nt_concat(4, (nt[]){nt_reshape(a, 1, (int64_t[]){-1}), nt_reshape(b, 1, (int64_t[]){-1}),
                                    nt_reshape(m, 1, (int64_t[]){-1}), v}, 0), o[pass]);
        nt_step_end();
        nt_free_all();
    }
    nwc_set_backend(bk);
    double err = 0;
    for (int j = 0; j < 3 * 2 * D * D * D + L; j++) err = fmax(err, fabs(o[0][j] - o[1][j]) / (1 + fabs(o[0][j])));
    printf("  max relative error %.1e\n", err);
    return !(err < 1e-4);
}
NWC_TEST(fuse_bigwin);

/* the sizes of a kernel of 2^20 positions and more are written in its text (jit.c kc_big), a smaller one's are its arguments
   (NWC_KLIFT=1: always, 0: never): a U-Net's concatenation, one half upsampled in x, the other a skip through its norm and
   SiLU: the same values whichever way, and by default the large map lifts nothing */
extern int nwc_klift_n;
static int test_fuse_sizes(void)
{
    if (nwc_backend() != BK_GPU) return printf("  no GPU\n"), NWC_SKIP;
    const char *e = getenv("NWC_KLIFT");
    char *e0 = e ? strdup(e) : nullptr;
    int bad = 0;
    for (int big = 0; big < 2; big++) {
        const int64_t C = 16, Z = 16, Y = 32, X = big ? 256 : 32, n = C * Z * Y * X;
        float *a = malloc(sizeof *a * (size_t)(n / 2)), *b = malloc(sizeof *b * (size_t)n), *o[3];
        for (int64_t i = 0; i < n / 2; i++) a[i] = (float)((i * 37 % 1023) - 511) / 512;
        for (int64_t i = 0; i < n; i++) b[i] = (float)((i * 53 % 2047) - 1023) / 512;
        int lifted[3];
        for (int m = 0; m < 3; m++) {
            m == 2 ? unsetenv("NWC_KLIFT") : setenv("NWC_KLIFT", m ? "0" : "1", 1);
            nwc_jit_reset(), nwc_klift_n = 0, o[m] = malloc(sizeof(float) * (size_t)(2 * n));
            nt_step_begin();
            nt A = nt_input(NT_F32, 5, (int64_t[]){1, C, Z, Y, X / 2}, a), B = nt_input(NT_F32, 5, (int64_t[]){1, C, Z, Y, X}, b);
            nt u = nt_upsample_nearest(A, (int[]){1, 1, 2});
            nt_out(nt_concat(2, (nt[]){u, nt_silu(nt_group_norm(B, 4, nullptr, nullptr, 1e-5))}, 1), o[m]);
            nt_step_end(), nt_free_all();
            lifted[m] = nwc_klift_n;
        }
        double d = 0;
        for (int64_t i = 0; i < 2 * n; i++) d = fmax(d, fmax(fabs((double)o[1][i] - o[0][i]), fabs((double)o[2][i] - o[0][i])));
        printf("  %s: %d sizes as arguments, %d with NWC_KLIFT=0, %d by the rule; largest difference %.1e\n", big ? "large" : "small", lifted[0], lifted[1], lifted[2], d);
        bad |= !(d <= 1e-6) || !lifted[0] || lifted[1] || (big ? lifted[2] >= lifted[0] : lifted[2] != lifted[0]);
        free(a), free(b), free(o[0]), free(o[1]), free(o[2]);
    }
    e0 ? setenv("NWC_KLIFT", e0, 1) : unsetenv("NWC_KLIFT");
    free(e0), nwc_jit_reset();
    return bad;
}
NWC_TEST_F(fuse_sizes, NWC_T_QUICK | NWC_T_PLAIN);

/* a stencil over a transcendental: mega's WSM decoder upsamples a GroupNorm + SiLU x2 with three reads an axis (concats of
   shifted slices), 27 a value in 3D, then concatenates a skip and convolves, activations in e4m3. The SiLU is stored once at
   half resolution (lower.c mat_taps), not evaluated at each tap by the kernels reading it: one more kernel than
   NWC_MAT_TAPS=0, the same values; both near the reference (its e4m3 roundings fall elsewhere) */
static nt tp_sl(nt x, int a, int64_t lo, int64_t hi)
{
    int64_t s[5] = {0}, e[5];
    for (int i = 0; i < 5; i++) e[i] = nt_dim(x, i);
    s[a] = lo, e[a] = hi;
    return nt_slice(x, s, e);
}
static nt tp_up2(nt x)
{
    for (int a = 2; a < 5; a++) {
        const int64_t n = nt_dim(x, a);
        nt pv = nt_concat(2, (nt[]){tp_sl(x, a, 0, 1), tp_sl(x, a, 0, n - 1)}, a), nx = nt_concat(2, (nt[]){tp_sl(x, a, 1, n), tp_sl(x, a, n - 1, n)}, a);
        nt e = nt_add(nt_muls(x, 0.75), nt_muls(pv, 0.25)), o = nt_add(nt_muls(x, 0.75), nt_muls(nx, 0.25));
        int64_t s1[6], s2[5];
        int r = 0;
        for (int i = 0; i < 5; i++) {
            s1[r++] = nt_dim(x, i);
            if (i == a) s1[r++] = 1;
        }
        for (int i = 0; i < 5; i++) s2[i] = nt_dim(x, i) * (i == a ? 2 : 1);
        x = nt_reshape(nt_concat(2, (nt[]){nt_reshape(e, 6, s1), nt_reshape(o, 6, s1)}, a + 1), 5, s2);
    }
    return x;
}
static int taps_run(int bk, float *o)
{
    enum { D = 12 };
    static float x[4 * D * D * D], k[8 * 8 * D * D * D], p1[8 * 4], pg[8], pb[8], p2[8 * 16 * 27];
    for (int i = 0; i < 4 * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    for (int i = 0; i < 8 * 8 * D * D * D; i++) k[i] = (float)cos(i * 0.13);
    for (int i = 0; i < 32; i++) p1[i] = 0.5f * (float)sin(i * 1.7);
    for (int i = 0; i < 8; i++) pg[i] = 1 + 0.1f * (float)cos(i), pb[i] = 0.1f * (float)sin(i * 2.1);
    for (int i = 0; i < 8 * 16 * 27; i++) p2[i] = 0.1f * (float)sin(i * 0.71);
    nwc_set_backend(bk);
    nt w1 = nt_param("tw1", 5, (int64_t[]){8, 4, 1, 1, 1}), g = nt_param("tg", 1, (int64_t[]){8}), b = nt_param("tb", 1, (int64_t[]){8}),
       w2 = nt_param("tw2", 5, (int64_t[]){8, 16, 3, 3, 3});
    nt_param_set(w1, p1), nt_param_set(g, pg), nt_param_set(b, pb), nt_param_set(w2, p2);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, 4, D, D, D}, x), K = nt_input(NT_F32, 5, (int64_t[]){1, 8, 2 * D, 2 * D, 2 * D}, k);
    nt h = nt_silu(nt_group_norm(nt_conv(X, w1, nullptr, nullptr, nullptr, 1), 2, g, b, 1e-5));
    nt u = nt_concat(2, (nt[]){tp_up2(h), K}, 1);
    nt_out(nt_conv(u, w2, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1), o);
    nt_step_end();
    const int nk = nt_mem_last().kernels;
    nt_free_all();
    return nk;
}
static int test_fuse_taps(void)
{
    enum { N = 8 * 24 * 24 * 24 };
    static float o[3][N];
    const int bk = env_backend();
    /* (the activations stored in e4m3: an elementwise function of stored tensors is otherwise recomputed wherever read, lower.c sfed) */
    char *act = getenv("NWC_ACT") ? strdup(getenv("NWC_ACT")) : nullptr;
    setenv("NWC_ACT", "fp8", 1);
    nwc_jit_reset();
    taps_run(BK_REF, o[0]);
    const int k1 = taps_run(bk, o[1]);
    setenv("NWC_MAT_TAPS", "0", 1);
    nwc_jit_reset();
    const int k0 = taps_run(bk, o[2]);
    unsetenv("NWC_MAT_TAPS");
    if (act) setenv("NWC_ACT", act, 1), free(act);
    else unsetenv("NWC_ACT");
    nwc_jit_reset();
    nwc_set_backend(bk);
    double e1 = 0, e0 = 0, d = 0;
    for (int j = 0; j < N; j++)
        e1 = fmax(e1, fabs(o[0][j] - o[1][j]) / (1 + fabs(o[0][j]))), e0 = fmax(e0, fabs(o[0][j] - o[2][j]) / (1 + fabs(o[0][j]))),
        d = fmax(d, fabs(o[1][j] - o[2][j]) / (1 + fabs(o[2][j])));
    printf("  %d kernels (%d with NWC_MAT_TAPS=0), max relative error %.1e (%.1e), between them %.1e\n", k1, k0, e1, e0, d);
    return !(e1 < 0.15 && e0 < 0.15 && d < 1e-3 && k1 == k0 + 1);
}
NWC_TEST(fuse_taps);

/* sibling row reductions of different ops in one kernel (lower.c redfuse on warp reductions): a row's max, then its
   sum of exp(x - max) and its argmax (the lowest index at the max, a max of -index) read the row once together. Against the
   reference, and in fewer kernels than with NWC_NO_REDFUSE=1 */
static int rowstats(int bk, float *o)
{
    enum { R = 5000, C = 1000 };   /* (over 4096 rows: a warp a row, emit.c nwc_cu_warpred) */
    static float x[R * C];
    for (int i = 0; i < R * C; i++) x[i] = (float)sin(i * 0.37) * 3 + (float)cos(i * 0.0011);
    nwc_set_backend(bk);
    nt_step_begin();
    nt d = nt_input(NT_F32, 2, (int64_t[]){R, C}, x), m = nt_amax(d, 2u, 1);
    nt p = nt_recip(nt_sum(nt_exp(nt_sub(d, m)), 2u, 1));
    nt ix = nt_cast(nt_arange(C), NT_F32), big = nt_const((double)C);
    nt a = nt_neg(nt_amax(nt_neg(nt_where(nt_ge(d, m), ix, big)), 2u, 1));
    nt_out(nt_concat(3, (nt[]){a, p, m}, 1), o);
    nt_step_end();
    const int nk = nt_mem_last().kernels;
    nt_free_all();
    return nk;
}
static int test_fuse_rowstats(void)
{
    static float o[3][5000 * 3];
    const int bk = env_backend();
    rowstats(BK_REF, o[0]);
    setenv("NWC_NO_REDFUSE", "1", 1);
    nwc_jit_reset();
    const int k0 = rowstats(bk, o[1]);
    unsetenv("NWC_NO_REDFUSE");
    nwc_jit_reset();
    const int k1 = rowstats(bk, o[2]);
    nwc_jit_reset();
    nwc_set_backend(bk);
    double err = 0;
    int bad = 0;
    for (int i = 0; i < 5000; i++) {
        if ((o[0][3 * i] != o[1][3 * i] || o[0][3 * i] != o[2][3 * i]) && bad++ < 3) printf("  row %d: %g %g %g\n", i, o[0][3 * i], o[1][3 * i], o[2][3 * i]);
        for (int j = 1; j < 3; j++) err = fmax(err, fmax(fabs(o[1][3 * i + j] - o[0][3 * i + j]), fabs(o[2][3 * i + j] - o[0][3 * i + j])) / (1 + fabs(o[0][3 * i + j])));
    }
    printf("  kernels %d -> %d, argmax mismatches %d, max relative error %.1e\n", k0, k1, bad, err);
    return bad || !(err < 1e-5) || (bk == BK_GPU && k1 >= k0);
}
NWC_TEST_F(fuse_rowstats, NWC_T_QUICK | NWC_T_PLAIN);

/* a GEMM read only by row statistics (lower.c gemm_rowstats): its epilogue reduces each tile's rows, the logits never
   stored - a head's argmax and its probability, logsumexp, cross entropy against labels. Against the reference and against
   the unfused path (NWC_ROWSTATS=0) */
static int headstats(int bk, float *o, int f32)
{
    enum { S = 300, D = 64, C = 1000 };
    static float x[S * D], w[D * C];
    static int32_t lab[S];
    for (int i = 0; i < S * D; i++) x[i] = (float)sin(i * 0.37) + 0.2f * (float)cos(i * 0.011);
    for (int i = 0; i < D * C; i++) w[i] = 0.3f * (float)cos(i * 0.71) + 0.05f * (float)sin(i * 0.0007);
    for (int i = 0; i < S; i++) lab[i] = (i * 37) % C;
    nwc_set_backend(bk);
    nt_step_begin();
    nt X = nt_input(NT_F32, 2, (int64_t[]){S, D}, x), W = nt_input(NT_F32, 2, (int64_t[]){D, C}, w);
    nt L = nt_input(NT_I32, 1, (int64_t[]){S}, lab);
    nt d = f32 ? nt_matmul_f32(X, W) : nt_matmul(X, W), m = nt_amax(d, 2u, 1);   /* (f32: the FMA epilogue; else NWC_GEMM's, the mma's) */
    nt p = nt_recip(nt_sum(nt_exp(nt_sub(d, m)), 2u, 1));
    nt ix = nt_cast(nt_arange(C), NT_F32), big = nt_const((double)C);
    nt a = nt_neg(nt_amax(nt_neg(nt_where(nt_ge(d, m), ix, big)), 2u, 1));
    nt lse = nt_logsumexp(d, 1, 1), ce = nt_reshape(nt_cross_entropy(d, L), 2, (int64_t[]){S, 1});
    nt_out(nt_concat(5, (nt[]){a, p, m, lse, ce}, 1), o);
    nt_step_end();
    const int nk = nt_mem_last().kernels;
    nt_free_all();
    return nk;
}
static int test_fuse_headstats(void)
{
    enum { S = 300, F = 5 };
    static float o[3][S * F];
    const int bk = env_backend();
    int fail = 0;
    for (int f32 = 1; f32 >= 0; f32--) {
        headstats(BK_REF, o[0], f32);
        setenv("NWC_ROWSTATS", "0", 1);
        nwc_jit_reset();
        const int k0 = headstats(bk, o[1], f32);
        unsetenv("NWC_ROWSTATS");
        nwc_jit_reset();
        const int k1 = headstats(bk, o[2], f32);
        nwc_jit_reset();
        nwc_set_backend(bk);
        double err = 0, ef = 0;   /* (against the reference; fused against unfused: the same products) */
        int bad = 0;
        for (int i = 0; i < S; i++) {
            if (o[1][F * i] != o[2][F * i] || (f32 && o[0][F * i] != o[1][F * i])) {
                if (bad++ < 3) printf("  row %d: argmax %g %g %g\n", i, o[0][F * i], o[1][F * i], o[2][F * i]);
            }
            for (int j = 1; j < F; j++) {
                err = fmax(err, fmax(fabs(o[1][F * i + j] - o[0][F * i + j]), fabs(o[2][F * i + j] - o[0][F * i + j])) / (1 + fabs(o[0][F * i + j])));
                ef = fmax(ef, fabs(o[2][F * i + j] - o[1][F * i + j]) / (1 + fabs(o[1][F * i + j])));
            }
        }
        printf("  %s: kernels %d -> %d, argmax mismatches %d, max relative error %.1e (fused against unfused %.1e)\n", f32 ? "f32" : "NWC_GEMM's", k0, k1, bad,
               err, ef);
        fail |= bad || !(ef < 1e-5) || !(err < (f32 ? 1e-4 : 3e-2)) || (bk == BK_GPU && k1 >= k0);
    }
    return fail;
}
NWC_TEST_F(fuse_headstats, NWC_T_QUICK | NWC_T_PLAIN);

/* a GN U-Net layer's backward at one sample, 32 channels in 8 groups (winding's decoder): the norm's reductions - per channel
   dy and dy x^ (the gain and bias gradients), per group the sums its input gradient needs: on the GPU one pass for the
   first three (lower.c gsplit, redfuse), the same gradients as without (NWC_NO_GSPLIT=1 NWC_NO_REDFUSE=1) in fewer kernels */
static int gnb_run(int64_t *nk, double *out, int n)
{
    enum { C = 32, D = 40 };   /* (40^3 positions: the sums split over blocks, their partials) */
    static float x[C * D * D * D], r[C * D * D * D];
    for (int i = 0; i < C * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011), r[i] = (float)cos(i * 0.13);
    nt W0 = nt_param("w0", 5, (int64_t[]){C, C, 3, 3, 3}), W1 = nt_param("w1", 5, (int64_t[]){C, C, 3, 3, 3});
    nt G = nt_param("g", 1, (int64_t[]){C}), B = nt_param("b", 1, (int64_t[]){C});
    nt_init_he(W0, C * 27, 1), nt_init_he(W1, C * 27, 2), nt_init_uniform(G, 0.8, 1.2, 3), nt_init_uniform(B, -0.1, 0.1, 4);
    const int pad[3] = {1, 1, 1};
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, x), R = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, r);
    nt h = nt_silu(nt_group_norm(nt_conv(X, W0, nullptr, pad, nullptr, 1), 8, G, B, 1e-5));
    nt l = nt_mean_all(nt_square(nt_sub(nt_conv(h, W1, nullptr, pad, nullptr, 1), R))), g[4];
    nt_grad(l, 4, (nt[]){W0, W1, G, B}, g);
    float *o[4];
    int64_t off = 0;
    for (int i = 0; i < 4; i++) o[i] = malloc(4 * (size_t)nwc_numel(g[i])), nt_out(g[i], o[i]);
    nt_step_end();
    *nk = nt_mem_last().kernels;
    for (int i = 0; i < 4; i++) {
        for (int64_t j = 0; j < nwc_numel(g[i]) && off < n; j++) out[off++] = o[i][j];
        free(o[i]);
    }
    nt_free_all();
    return (int)off;
}
static int test_fuse_gnbwd(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    static double a[80000], b[80000];   /* (the weight gradients, the gain and bias ones) */
    int64_t k0, k1;
    setenv("NWC_NO_GSPLIT", "1", 1), setenv("NWC_NO_REDFUSE", "1", 1);
    nwc_jit_reset();
    const int n = gnb_run(&k0, a, 80000);
    unsetenv("NWC_NO_GSPLIT"), unsetenv("NWC_NO_REDFUSE");
    nwc_jit_reset();
    gnb_run(&k1, b, 80000);
    nwc_jit_reset();
    double e = 0, mx = 0;
    for (int i = 0; i < n; i++) mx = fmax(mx, fabs(a[i]));
    for (int i = 0; i < n; i++) e = fmax(e, fabs(a[i] - b[i]) / mx);
    printf("  kernels %lld -> %lld, max rel diff %.1e\n", (long long)k0, (long long)k1, e);
    return e > 1e-5 || (env_backend() == BK_GPU && k1 >= k0);
}
NWC_TEST_F(fuse_gnbwd, NWC_T_PLAIN);

/* a LayerNormNd over the channels (dinovol's, winding's stem: x - mean read by the variance's sum and the scaling) after a
   conv: x - mean recomputed by its readers, not stored (lower.c recompute; NWC_RECOMP_SHORT=0: stored), the same output */
static int cln_run(int64_t *nk, float *out)
{
    enum { C = 32, D = 40 };   /* (2M elements: a large tensor, recompute's cost rule) */
    static float x[2 * D * D * D];
    for (int i = 0; i < 2 * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    nt W = nt_param("w", 5, (int64_t[]){C, 2, 3, 3, 3}), G = nt_param("g", 1, (int64_t[]){C}), B = nt_param("b", 1, (int64_t[]){C});
    nt_init_he(W, 2 * 27, 1), nt_init_uniform(G, 0.8, 1.2, 3), nt_init_uniform(B, -0.1, 0.1, 4);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, 2, D, D, D}, x);
    nt h = nt_conv(X, W, nullptr, (int[]){1, 1, 1}, nullptr, 1);
    nt c = nt_sub(h, nt_mean(h, 2, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 2, 1), 1e-5)));
    y = nt_relu(nt_add(nt_mul(y, nt_reshape(G, 5, (int64_t[]){1, C, 1, 1, 1})), nt_reshape(B, 5, (int64_t[]){1, C, 1, 1, 1})));
    nt_out(y, out);
    nt_step_end();
    *nk = nt_mem_last().kernels;
    nt_free_all();
    return C * D * D * D;
}
static int test_fuse_cln(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    static float a[32 * 40 * 40 * 40], b[32 * 40 * 40 * 40];
    int64_t k0, k1;
    setenv("NWC_RECOMP_SHORT", "0", 1);
    nwc_jit_reset();
    const int n = cln_run(&k0, a);
    unsetenv("NWC_RECOMP_SHORT");
    nwc_jit_reset();
    cln_run(&k1, b);
    nwc_jit_reset();
    double e = 0, mx = 0;
    for (int i = 0; i < n; i++) mx = fmax(mx, fabs(a[i]));
    for (int i = 0; i < n; i++) e = fmax(e, fabs(a[i] - b[i]) / mx);
    printf("  kernels %lld -> %lld, max rel diff %.1e\n", (long long)k0, (long long)k1, e);
    return e > 1e-5;
}
NWC_TEST_F(fuse_cln, NWC_T_PLAIN);

/* the same norm read by a reflect-padded conv (dinovol's stem: a concat of a 1-voxel slice, x and a 1-voxel slice, an axis at a
   time): the pad's edge slices are not counted against recomputing x - mean (lower.c rc_above; NWC_RECOMP_SLICE=2 counts them:
   stored), fewer kernels, the same output */
static nt rpad1(nt x)
{
    for (int a = 2; a < 5; a++) {
        const int64_t n = nt_dim(x, a);
        int64_t b0[5] = {0}, e0[5], b1[5] = {0}, e1[5];
        for (int k = 0; k < 5; k++) e0[k] = e1[k] = nt_dim(x, k);
        b0[a] = 1, e0[a] = 2, b1[a] = n - 2, e1[a] = n - 1;
        x = nt_concat(3, (nt[]){nt_slice(x, b0, e0), x, nt_slice(x, b1, e1)}, a);
    }
    return x;
}
static int clnr_run(int64_t *nk, float *out)
{
    enum { C = 32, D = 40 };
    static float x[2 * D * D * D];
    for (int i = 0; i < 2 * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    nt W = nt_param("w", 5, (int64_t[]){C, 2, 3, 3, 3}), W2 = nt_param("w2", 5, (int64_t[]){C, C, 3, 3, 3});
    nt G = nt_param("g", 1, (int64_t[]){C}), B = nt_param("b", 1, (int64_t[]){C});
    nt_init_he(W, 2 * 27, 1), nt_init_he(W2, C * 27, 2), nt_init_uniform(G, 0.8, 1.2, 3), nt_init_uniform(B, -0.1, 0.1, 4);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, 2, D, D, D}, x);
    nt h = nt_conv(X, W, nullptr, (int[]){1, 1, 1}, nullptr, 1);
    nt c = nt_sub(h, nt_mean(h, 2, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 2, 1), 1e-5)));
    y = nt_relu(nt_add(nt_mul(y, nt_reshape(G, 5, (int64_t[]){1, C, 1, 1, 1})), nt_reshape(B, 5, (int64_t[]){1, C, 1, 1, 1})));
    nt_out(nt_conv(rpad1(y), W2, nullptr, nullptr, nullptr, 1), out);
    nt_step_end();
    *nk = nt_mem_last().kernels;
    nt_free_all();
    return C * D * D * D;
}
static int test_fuse_cln_reflect(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    static float a[32 * 40 * 40 * 40], b[32 * 40 * 40 * 40];
    int64_t k0, k1;
    setenv("NWC_RECOMP_SLICE", "2", 1);
    nwc_jit_reset();
    const int n = clnr_run(&k0, a);
    unsetenv("NWC_RECOMP_SLICE");
    nwc_jit_reset();
    clnr_run(&k1, b);
    nwc_jit_reset();
    double e = 0, mx = 0;
    for (int i = 0; i < n; i++) mx = fmax(mx, fabs(a[i]));
    for (int i = 0; i < n; i++) e = fmax(e, fabs(a[i] - b[i]) / mx);
    printf("  kernels %lld -> %lld, max rel diff %.1e\n", (long long)k0, (long long)k1, e);
    return e > 1e-5 || k1 >= k0;
}
NWC_TEST_F(fuse_cln_reflect, NWC_T_PLAIN);

/* a group norm over the voxels a mask keeps, written out (the ink net's), before convs, with a residual sum, a skip's concat and SiLUs: x - mean, the scaled
   value and its sigmoid are computed from x where the backward pass reads them, not stored beside it (lower.c rc_above;
   NWC_RECOMP_DEEP=0: stored): the same loss and gradients in less memory */
static nt mnorm(nt x, nt w, nt g, nt b, int64_t G)
{
    const int64_t C = nt_dim(x, 1), D = nt_dim(x, 2), s[3] = {G, C / G, D * D * D}, c5[5] = {1, C, 1, 1, 1};
    nt q = nt_reshape(x, 3, s), v = nt_reshape(w, 3, (int64_t[]){1, 1, D * D * D}), n = nt_muls(nt_max(nt_sum_all(v), nt_const(1)), (double)(C / G));
    nt m = nt_div(nt_sum(nt_mul(q, v), 6u, 1), n), z = nt_sub(nt_div(nt_sum(nt_mul(nt_square(q), v), 6u, 1), n), nt_square(m));
    nt y = nt_mul(nt_sub(q, m), nt_rsqrt(nt_adds(nt_max(z, nt_const(0)), 1e-5)));
    return nt_silu(nt_add(nt_mul(nt_reshape(y, 5, (int64_t[]){1, C, D, D, D}), nt_reshape(g, 5, c5)), nt_reshape(b, 5, c5)));
}
static int64_t mnorm_run(float *loss, float *out, int64_t *n)
{
    enum { D = 48, B = 4, NP = 1 + 3 * B + 6 };   /* (B residual blocks: the way from a norm up to a buffer is long) */
    static float x[2 * D * D * D], w[D * D * D];
    for (int i = 0; i < 2 * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    for (int i = 0; i < D * D * D; i++) w[i] = i % 7 != 3;
    const int one[3] = {1, 1, 1};
    nt P[NP], g[NP];
    for (int i = 0; i < NP; i++) {
        char nm[8];
        const int k = i ? (i - 1) % 3 : 2, last = i > 3 * B, in = !i ? 2 : last && i < 3 * B + 4 ? 16 : 8, o = i == NP - 1 ? 1 : 8, q = i == NP - 1 ? 1 : 3;
        snprintf(nm, sizeof nm, "p%d", i), P[i] = k < 2 ? nt_param(nm, 1, (int64_t[]){in}) : nt_param(nm, 5, (int64_t[]){o, in, q, q, q});
        if (k == 2) nt_init_he(P[i], in * q * q * q, 40 + i);
        else nt_init_uniform(P[i], k ? -0.1 : 0.8, k ? 0.1 : 1.2, 50 + i);
    }
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, 2, D, D, D}, x), W = nt_input(NT_F32, 5, (int64_t[]){1, 1, D, D, D}, w), *p = P + 1;
    nt h0 = nt_conv(X, P[0], nullptr, one, nullptr, 1), h = h0;
    for (int b = 0; b < B; b++, p += 3) h = nt_add(h, nt_conv(mnorm(h, W, p[0], p[1], b % 2 ? 8 : 4), p[2], nullptr, one, nullptr, 1));
    h = nt_conv(mnorm(nt_concat(2, (nt[]){h, h0}, 1), W, p[0], p[1], 4), p[2], nullptr, one, nullptr, 1);
    nt l = nt_mean_all(nt_square(nt_mul(nt_conv(mnorm(h, W, p[3], p[4], 8), p[5], nullptr, nullptr, nullptr, 1), W)));
    nt_grad(l, NP, P, g), nt_out(l, loss);
    *n = 0;
    for (int i = 0; i < NP; i++) nt_out(g[i], out + *n), *n += nwc_numel(P[i]);
    nt_step_end();
    const int64_t live = nt_mem_last().live;
    nt_free_all();
    return live;
}
static int test_fuse_norm_deep(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    static const char *const sw[] = {"NWC_RECOMP_DEEP", "NWC_RECOMP_SHARE", "NWC_QSUM_VIEW", "NWC_NO_GSPLIT"};   /* (0, 0, 0 and 1: as before) */
    static float a[20000], b[20000];
    int bad = 0;
    for (int f = 0; f < 2; f++) {   /* f32; then bf16 stores and products, where fewer stored maps are fewer roundings */
        float la, lb;
        int64_t n;
        if (f) setenv("NWC_ACT", "bf16", 1), setenv("NWC_GEMM", "bf16", 1), setenv("NWC_STORE_BF16", ".1", 1);
        for (int i = 0; i < 4; i++) setenv(sw[i], i == 3 ? "1" : "0", 1);
        nwc_jit_reset();
        const int64_t m0 = mnorm_run(&la, a, &n);
        for (int i = 0; i < 4; i++) unsetenv(sw[i]);
        nwc_jit_reset();
        const int64_t m1 = mnorm_run(&lb, b, &n);
        nwc_jit_reset();
        if (f) unsetenv("NWC_ACT"), unsetenv("NWC_GEMM"), unsetenv("NWC_STORE_BF16");
        double e = 0, mx = 0;
        for (int64_t i = 0; i < n; i++) mx = fmax(mx, fabs(a[i])), e = fmax(e, fabs(a[i] - b[i]));
        printf("  %s live %.1f -> %.1f MB, loss %.7f / %.7f, max rel diff %.1e\n", f ? "bf16" : "f32", (double)m0 / 1e6, (double)m1 / 1e6, la, lb, e / mx);
        /* (the CPU's convs read stored operands: nothing to save there) */
        bad |= !(e <= (f ? 2e-2 : 1e-5) * mx) || !(fabs(la - lb) <= (f ? 1e-3 : 1e-6) * fabs(la)) || (nwc_backend() == BK_GPU && m1 * 4 > m0 * 3) || !(mx > 0);
    }
    return bad;
}
NWC_TEST_F(fuse_norm_deep, NWC_T_PLAIN);

/* a conv of 8 channels whose channel mean its epilogue adds up (lower.c find_vstats), beside a mask's means over 2^3 cells - a sum over
   8 channels too, of nothing the conv computes: a kernel of its own. The loss and gradients with NWC_NO_VSTAT=1 */
static int test_fuse_vstat_other(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    enum { D = 16, H = D / 2, W = 8 * 8 * 27 };
    static float x[8 * D * D * D], g[2][W], l[2], m[2][H * H * H];
    static uint8_t u[D * D * D];
    for (int i = 0; i < 8 * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    for (int i = 0; i < D * D * D; i++) u[i] = (uint8_t)(i % 7 != 3 && i % 5 != 1);
    setenv("NWC_ACT", "bf16", 1), setenv("NWC_GEMM", "bf16", 1);
    for (int f = 0; f < 2; f++) {
        if (f) setenv("NWC_NO_VSTAT", "1", 1);
        nwc_jit_reset();
        nt P = nt_param("p", 5, (int64_t[]){8, 8, 3, 3, 3}), G;
        nt_init_he(P, 8 * 27, 40);
        nt_step_begin();
        nt y = nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, 8, D, D, D}, x), P, nullptr, (int[]){1, 1, 1}, nullptr, 1), p = nt_mean(nt_sigmoid(y), 2u, 1);
        nt k = nt_cast(nt_gt(nt_input(NT_U8, 5, (int64_t[]){1, 1, D, D, D}, u), nt_const(0)), NT_F32);
        nt c = nt_mean(nt_pixel_unshuffle(k, (int[]){2, 2, 2}), 2u, 1), q = nt_mean(nt_pixel_unshuffle(p, (int[]){2, 2, 2}), 2u, 1);
        nt v = nt_mean_all(nt_mul(c, nt_square(q)));
        nt_grad(v, 1, &P, &G), nt_out(v, &l[f]), nt_out(G, g[f]), nt_out(c, m[f]);
        nt_step_end(), nt_free_all();
    }
    unsetenv("NWC_NO_VSTAT"), unsetenv("NWC_ACT"), unsetenv("NWC_GEMM"), nwc_jit_reset();
    double e = 0, mx = 0, w = 0;
    for (int i = 0; i < W; i++) mx = fmax(mx, fabs(g[1][i])), e = fmax(e, fabs(g[0][i] - g[1][i]));
    for (int z = 0, j = 0; z < H; z++)
        for (int yy = 0; yy < H; yy++)
            for (int xx = 0; xx < H; xx++, j++) {
                double s = 0;
                for (int b = 0; b < 8; b++) s += u[((2 * z + (b >> 2)) * D + 2 * yy + (b >> 1 & 1)) * D + 2 * xx + (b & 1)] / 8.;
                w = fmax(w, fabs(s - m[0][j]));
            }
    printf("  loss %.7f / %.7f, gradient max rel diff %.1e, the mask's means off by %.1e\n", l[0], l[1], e / mx, w);
    return !(fabs(l[0] - l[1]) <= 1e-5 * fabs(l[1])) || !(e <= 1e-3 * mx) || !(mx > 0) || !(w < 1e-6);
}
NWC_TEST_F(fuse_vstat_other, NWC_T_PLAIN);

/* a conv b read by its channel mean alone, beside another conv a, stored as e4m3: the epilogue that adds up b's mean can write one stored
   format besides (lower.c find_vnorm), and both data gradients' operands qualified. It was given both and wrote the last, the other's
   reader read what was there before. The loss and x's gradient with NWC_VNORM=0 */
static int test_fuse_vnorm_two(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    enum { D = 16, N = D * D * D };
    static float g[2][N], l[2];
    setenv("NWC_ACT", "fp8", 1), setenv("NWC_GEMM", "bf16", 1);
    for (int f = 0; f < 2; f++) {
        if (f) setenv("NWC_VNORM", "0", 1);
        nwc_jit_reset();
        nt X = nt_param("x", 5, (int64_t[]){1, 1, D, D, D}), A = nt_param("a", 5, (int64_t[]){8, 1, 3, 3, 3}), B = nt_param("b", 5, (int64_t[]){8, 1, 1, 1, 1}), G;
        nt_init_normal(X, 1, 40), nt_init_he(A, 27, 41), nt_init_he(B, 1, 42);
        nt_step_begin();
        nt a = nt_conv(X, A, nullptr, (int[]){1, 1, 1}, nullptr, 1), b = nt_conv(X, B, nullptr, nullptr, nullptr, 1);
        nt v = nt_add(nt_mean_all(nt_square(a)), nt_mean_all(nt_square(nt_mean(b, 2u, 1))));
        nt_grad(v, 1, &X, &G), nt_out(v, &l[f]), nt_out(G, g[f]);
        nt_step_end(), nt_free_all();
    }
    unsetenv("NWC_VNORM"), unsetenv("NWC_ACT"), unsetenv("NWC_GEMM"), nwc_jit_reset();
    double e = 0, mx = 0;
    for (int i = 0; i < N; i++) mx = fmax(mx, fabs(g[1][i])), e = fmax(e, fabs(g[0][i] - g[1][i]));
    printf("  loss %.7f / %.7f, gradient max rel diff %.1e\n", l[0], l[1], e / mx);
    return !(fabs(l[0] - l[1]) <= 1e-5 * fabs(l[1])) || !(e <= 1e-3 * mx) || !(mx > 0);
}
NWC_TEST_F(fuse_vnorm_two, NWC_T_PLAIN);

/* a channel LayerNorm after a direct conv (megadv's stem: LayerNormNd, its bias, ReLU): its per-voxel mean and variance summed
   in the conv's epilogue (lower.c find_vstats), not by two kernels reading the conv's output again; the same loss and gradients
   as without (NWC_NO_VSTAT=1), at 32 / 48 (channels padded to the block) / 64 channels, an odd tile edge, a batch of 2 */
static int vst_run(int64_t Ci, int64_t C, int64_t *nk, float *out)
{
    enum { D = 13 };
    static float x[2 * 48 * D * D * D];
    for (int i = 0; i < 2 * (int)Ci * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    nt W = nt_param("w", 5, (int64_t[]){C, Ci, 3, 3, 3}), Bc = nt_param("bc", 1, (int64_t[]){C}), G = nt_param("g", 1, (int64_t[]){C}), B = nt_param("b", 1, (int64_t[]){C});
    nt_init_he(W, (int)Ci * 27, 1), nt_init_uniform(Bc, -0.5, 0.5, 2), nt_init_uniform(G, 0.8, 1.2, 3), nt_init_uniform(B, -0.1, 0.1, 4);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){2, Ci, D, D, D}, x);
    nt h = nt_add(nt_conv(X, W, nullptr, (int[]){1, 1, 1}, nullptr, 1), nt_reshape(Bc, 5, (int64_t[]){1, C, 1, 1, 1}));
    nt c = nt_sub(h, nt_mean(h, 2, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 2, 1), 1e-5)));
    y = nt_relu(nt_add(nt_mul(y, nt_reshape(G, 5, (int64_t[]){1, C, 1, 1, 1})), nt_reshape(B, 5, (int64_t[]){1, C, 1, 1, 1})));
    nt l = nt_mean_all(nt_square(nt_adds(y, -0.4))), g[3];
    nt_grad(l, 3, (nt[]){W, Bc, G}, g);
    nt_out(l, out), nt_out(g[0], out + 1), nt_out(g[1], out + 1 + C * Ci * 27), nt_out(g[2], out + 1 + C * (Ci * 27 + 1));
    nt_step_end();
    *nk = nt_mem_last().kernels;
    nt_free_all();
    return (int)(1 + C * (Ci * 27 + 2));
}
static int test_fuse_vstat(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    static float a[1 + 64 * 83], b[1 + 64 * 83];
    const char *g0 = getenv("NWC_GEMM");
    char gs[32] = "";
    if (g0) snprintf(gs, sizeof gs, "%s", g0);
    setenv("NWC_GEMM", "bf16", 1);
    int bad = 0;
    for (int64_t C = 32; C <= 64; C += 16) {
        int64_t k0, k1;
        setenv("NWC_NO_VSTAT", "1", 1);
        nwc_jit_reset();
        const int n = vst_run(3, C, &k0, a);
        unsetenv("NWC_NO_VSTAT");
        nwc_jit_reset();
        vst_run(3, C, &k1, b);
        nwc_jit_reset();
        double e = 0, mx = 0;
        for (int i = 0; i < n; i++) mx = fmax(mx, fabs(a[i]));
        for (int i = 0; i < n; i++) e = fmax(e, fabs(a[i] - b[i]) / mx);
        printf("  C %lld: kernels %lld -> %lld, loss %.6f %.6f, max rel diff %.1e\n", (long long)C, (long long)k0, (long long)k1, a[0], b[0], e);
        bad |= e > 1e-4 || (env_backend() == BK_GPU && k1 >= k0);
    }
    if (gs[0]) setenv("NWC_GEMM", gs, 1);
    else unsetenv("NWC_GEMM");
    return bad;
}
NWC_TEST(fuse_vstat);

/* the same norm after a conv of 48 -> 48 channels, which runs Winograd: its statistics are summed by a kernel of their own, for in the
   epilogue they would take the conv to the direct kernel (lower.c vs_wino; NWC_VSTAT_WINO=1: do). Loss and gradients of both against
   f32's, Winograd's no farther off than twice the direct conv's */
static int test_fuse_vstat_wino(void)
{
    enum { C = 48, N = 1 + C * (C * 27 + 2) };
    if (env_backend() == BK_REF) return NWC_SKIP;
    const char *g0 = getenv("NWC_GEMM"), *w0 = getenv("NWC_WINO");
    char gs[32] = "";
    if (g0) snprintf(gs, sizeof gs, "%s", g0);
    if (w0) return NWC_SKIP;
    float *r[3];
    int64_t nk[3];
    int bad = 0;
    double err[3] = {0}, mx = 0;
    for (int m = 0; m < 3; m++) {   /* f32; bf16, the statistics in the epilogue; bf16 */
        r[m] = malloc(N * sizeof(float));
        setenv("NWC_GEMM", m ? "bf16" : "f32", 1);
        if (m == 1) setenv("NWC_VSTAT_WINO", "1", 1);
        nwc_jit_reset();
        vst_run(C, C, &nk[m], r[m]);
        unsetenv("NWC_VSTAT_WINO");
    }
    nwc_jit_reset();
    for (int i = 1; i < N; i++) mx = fmax(mx, fabs(r[0][i]));
    for (int m = 1; m < 3; m++) {
        double e = 0;
        for (int i = 1; i < N; i++) e += pow((r[m][i] - r[0][i]) / mx, 2);
        err[m] = sqrt(e / (N - 1));
    }
    printf("  kernels: f32 %lld, statistics in the epilogue %lld, not %lld; loss %.6f %.6f %.6f, rms error %.1e %.1e\n", (long long)nk[0],
           (long long)nk[1], (long long)nk[2], r[0][0], r[1][0], r[2][0], err[1], err[2]);
    bad |= err[2] > 2 * err[1] || fabs(r[2][0] - r[0][0]) > 1e-3 * fabs(r[0][0]);
    if (env_backend() == BK_GPU) bad |= nk[1] >= nk[2];
    for (int m = 0; m < 3; m++) free(r[m]);
    if (gs[0]) setenv("NWC_GEMM", gs, 1);
    else unsetenv("NWC_GEMM");
    return bad;
}
NWC_TEST_F(fuse_vstat_wino, NWC_T_PLAIN);

/* a U-Net's way down: a map read by a 2^3 conv of stride 2 whose weight gradient takes it channels-last (lower.c cl_down;
   NWC_CL_DOWN=0: row-major): loss and gradients the same as row-major, in f32 and bf16, at 6 (padded to 8), 8 and 32 channels, a
   batch of 2 and sides that differ */
extern _Atomic int nwc_cl_slots;
static int down_run(int64_t C, float *out)
{
    enum { D = 8, H = 10, X = 12 };
    static float x[2 * 3 * D * H * X];
    for (int i = 0; i < 2 * 3 * D * H * X; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    nt W = nt_param("w", 5, (int64_t[]){C, 3, 3, 3, 3}), V = nt_param("v", 5, (int64_t[]){2 * C, C, 2, 2, 2});
    nt_init_he(W, 3 * 27, 1), nt_init_he(V, (int)C * 8, 2);
    nt_step_begin();
    nt h = nt_conv(nt_input(NT_F32, 5, (int64_t[]){2, 3, D, H, X}, x), W, nullptr, (int[]){1, 1, 1}, nullptr, 1);   /* (no activation: its gradient would read h as well, row-major) */
    nt l = nt_mean_all(nt_square(nt_adds(nt_conv(h, V, (int[]){2, 2, 2}, nullptr, nullptr, 1), -0.4))), g[2];
    nt_grad(l, 2, (nt[]){W, V}, g);
    nt_out(l, out), nt_out(g[0], out + 1), nt_out(g[1], out + 1 + C * 81);
    nt_step_end(), nt_free_all();
    return (int)(1 + C * 81 + C * C * 16);
}
static int test_fuse_cl_down(void)
{
    enum { N = 1 + 32 * 81 + 32 * 32 * 16 };
    static const int64_t Cs[3] = {6, 8, 32};
    static float r[N], a[N], b[N];
    if (env_backend() == BK_REF) return NWC_SKIP;
    const char *g0 = getenv("NWC_GEMM");
    char gs[32] = "";
    if (g0) snprintf(gs, sizeof gs, "%s", g0);
    int bad = 0;
    for (int c = 0; c < 6; c++) {
        const int64_t C = Cs[c % 3];
        setenv("NWC_GEMM", "f32", 1), nwc_set_backend(BK_REF), nwc_jit_reset();
        const int n = down_run(C, r);
        setenv("NWC_GEMM", c / 3 ? "bf16" : "f32", 1), env_backend();
        const int k0 = nwc_cl_slots;
        setenv("NWC_DCONV_ANY", "1", 1);   /* (direct convs at this small size too: they read channels-last) */
        setenv("NWC_CL_DOWN", "0", 1), nwc_jit_reset(), down_run(C, a), unsetenv("NWC_CL_DOWN");
        const int k1 = nwc_cl_slots;
        nwc_jit_reset(), down_run(C, b), unsetenv("NWC_DCONV_ANY");
        const int k2 = nwc_cl_slots;
        double ea = 0, eb = 0, s = 0;
        for (int i = 1; i < n; i++) s += r[i] * r[i], ea += pow(a[i] - r[i], 2), eb += pow(b[i] - r[i], 2);
        ea = sqrt(ea / s), eb = sqrt(eb / s);
        const int f = !(eb < (c / 3 ? 1e-2 : 1e-5)) || !(eb <= 1.5 * ea + 1e-6) || !(fabs(b[0] - r[0]) <= (c / 3 ? 1e-3 : 1e-5) * fabs(r[0])) || (env_backend() == BK_GPU && k2 - k1 <= k1 - k0);
        printf("  %lld channels, %s: %d maps channels-last, %d without; relative rms error %.1e, without %.1e%s\n", (long long)C, c / 3 ? "bf16" : "f32", k2 - k1, k1 - k0, eb, ea, f ? " FAIL" : "");
        bad |= f;
    }
    if (gs[0]) setenv("NWC_GEMM", gs, 1);
    else unsetenv("NWC_GEMM");
    return nwc_jit_reset(), bad;
}
NWC_TEST_F(fuse_cl_down, NWC_T_PLAIN);

/* a reflect padding (3 axes, each a concat of two edge slices around the tensor) of a computed value, into a conv, with its
   gradient: the concats read the value once at a reflected index (lower.c cat_expr), the same numbers as every piece computed
   and selected (NWC_CAT_INDEX=0); and a concat of two different tensors beside it */
static int catx_run(float *out)
{
    enum { C = 8, D = 11 };
    static float x[2 * C * D * D * D];
    for (int i = 0; i < 2 * C * D * D * D; i++) x[i] = (float)sin(i * 0.31) + 0.2f * (float)cos(i * 0.017);
    nt W = nt_param("w", 5, (int64_t[]){C, C, 3, 3, 3}), S = nt_param("s", 1, (int64_t[]){C});
    nt_init_he(W, C * 27, 1), nt_init_uniform(S, 0.5, 1.5, 2);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){2, C, D, D, D}, x);
    nt h = nt_relu(nt_mul(X, nt_reshape(S, 5, (int64_t[]){1, C, 1, 1, 1})));
    for (int a = 2; a < 5; a++) {
        int64_t s0[5] = {0}, e0[5], s1[5] = {0}, e1[5];
        for (int d = 0; d < 5; d++) e0[d] = e1[d] = nt_dim(h, d);
        const int64_t n = nt_dim(h, a);
        s0[a] = 1, e0[a] = 2, s1[a] = n - 2, e1[a] = n - 1;
        h = nt_concat(3, (nt[]){nt_slice(h, s0, e0), h, nt_slice(h, s1, e1)}, a);
    }
    nt y = nt_conv(h, W, nullptr, nullptr, nullptr, 1);
    nt z = nt_concat(2, (nt[]){y, nt_exp(nt_muls(y, 0.1))}, 1);
    nt l = nt_mean_all(nt_square(nt_adds(z, -0.3))), g[2];
    nt_grad(l, 2, (nt[]){W, S}, g);
    nt_out(l, out), nt_out(g[0], out + 1), nt_out(g[1], out + 1 + C * C * 27);
    nt_step_end();
    nt_free_all();
    return 1 + C * C * 27 + C;
}
static int test_fuse_catindex(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    static float a[1 + 8 * 8 * 27 + 8], b[1 + 8 * 8 * 27 + 8];
    setenv("NWC_CAT_INDEX", "0", 1);
    nwc_jit_reset();
    const int n = catx_run(a);
    unsetenv("NWC_CAT_INDEX");
    nwc_jit_reset();
    catx_run(b);
    nwc_jit_reset();
    double e = 0, mx = 0;
    for (int i = 0; i < n; i++) mx = fmax(mx, fabs(a[i]));
    for (int i = 0; i < n; i++) e = fmax(e, fabs(a[i] - b[i]) / mx);
    printf("  loss %.6f %.6f, max rel diff %.1e\n", a[0], b[0], e);
    return e > 1e-5;
}
NWC_TEST(fuse_catindex);

/* two branches' data gradients summed (a residual's, a skip's, a group norm's): the later data-gradient conv's epilogue
   adds the other's (lower.c find_epis), the sum not a map of its own; the same gradients as without (NWC_NO_EPI=1) */
static int gacc_run(int64_t *nk, float *out)
{
    enum { C = 32, D = 24 };
    static float x[C * D * D * D];
    for (int i = 0; i < C * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    nt W[3];
    for (int i = 0; i < 3; i++) {
        char nm[4] = {'w', (char)('0' + i), 0};
        W[i] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3}), nt_init_he(W[i], C * 27, 1 + i);
    }
    const int pad[3] = {1, 1, 1};
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, x);
    nt a = nt_relu(nt_conv(X, W[0], nullptr, pad, nullptr, 1));
    nt b = nt_add(nt_conv(a, W[1], nullptr, pad, nullptr, 1), nt_conv(nt_relu(nt_conv(a, W[2], nullptr, pad, nullptr, 1)), W[1], nullptr, pad, nullptr, 1));
    /* (and a group norm's input gradient, computed [N][G][C/G x S], read through a reshape by the sum: lower.c ep_walk) */
    b = nt_add(nt_silu(nt_group_norm(b, 8, nullptr, nullptr, 1e-5)), nt_conv(b, W[2], nullptr, pad, nullptr, 1));
    nt l = nt_mean_all(nt_square(b)), g[3];
    nt_grad(l, 3, W, g);
    nt_out(g[0], out);
    nt_step_end();
    *nk = nt_mem_last().kernels;
    nt_free_all();
    return C * C * 27;
}
static int test_fuse_gacc(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    static float a[32 * 32 * 27], b[32 * 32 * 27];
    int64_t k0, k1;
    setenv("NWC_NO_EPI", "1", 1);
    nwc_jit_reset();
    const int n = gacc_run(&k0, a);
    unsetenv("NWC_NO_EPI");
    nwc_jit_reset();
    gacc_run(&k1, b);
    nwc_jit_reset();
    double e = 0, mx = 0;
    for (int i = 0; i < n; i++) mx = fmax(mx, fabs(a[i]));
    for (int i = 0; i < n; i++) e = fmax(e, fabs(a[i] - b[i]) / mx);
    printf("  kernels %lld -> %lld, max rel diff %.1e\n", (long long)k0, (long long)k1, e);
    return e > 1e-2;
}
NWC_TEST(fuse_gacc);

/* a map reading a node of its expression twice - silu(s) = s * sigmoid(s) of two convs' sum, and in the backward a data
   gradient read by both factors of silu's derivative: the conv's epilogue computes it all the same (lower.c ep_count),
   against NWC_EPI_DAG=0 (those maps their own kernels) */
static int edag_run(int64_t *nk, float *out)
{
    enum { C = 32, D = 24 };
    static float x[C * D * D * D];
    for (int i = 0; i < C * D * D * D; i++) x[i] = (float)sin(i * 0.29) + 0.2f * (float)cos(i * 0.017);
    nt W[3];
    for (int i = 0; i < 3; i++) {
        char nm[4] = {'v', (char)('0' + i), 0};
        W[i] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3}), nt_init_he(W[i], C * 27, 7 + i);
    }
    const int pad[3] = {1, 1, 1};
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, x);
    nt a = nt_silu(nt_conv(X, W[0], nullptr, pad, nullptr, 1));
    nt s = nt_silu(nt_add(nt_conv(a, W[1], nullptr, pad, nullptr, 1), nt_conv(a, W[2], nullptr, pad, nullptr, 1)));
    nt l = nt_mean_all(nt_square(nt_conv(s, W[1], nullptr, pad, nullptr, 1))), g[3];
    nt_grad(l, 3, W, g);
    nt_out(g[0], out);
    nt_step_end();
    *nk = nt_mem_last().kernels;
    nt_free_all();
    return C * C * 27;
}
static int test_fuse_epidag(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    static float a[32 * 32 * 27], b[32 * 32 * 27];
    int64_t k0, k1;
    setenv("NWC_EPI_DAG", "0", 1);
    nwc_jit_reset();
    const int n = edag_run(&k0, a);
    unsetenv("NWC_EPI_DAG");
    nwc_jit_reset();
    edag_run(&k1, b);
    nwc_jit_reset();
    double e = 0, mx = 0;
    for (int i = 0; i < n; i++) mx = fmax(mx, fabs(a[i]));
    for (int i = 0; i < n; i++) e = fmax(e, fabs(a[i] - b[i]) / mx);
    printf("  kernels %lld -> %lld, max rel diff %.1e\n", (long long)k0, (long long)k1, e);
    return e > 1e-2;
}
NWC_TEST(fuse_epidag);
