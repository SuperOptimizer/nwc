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
