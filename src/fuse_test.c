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
    const char *e = getenv("NWC_BACKEND");
    nwc_set_backend(e && !strcmp(e, "gpu") ? BK_GPU : e && !strcmp(e, "ref") ? BK_REF : BK_CPU);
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
NWC_TEST_F(fuse_counts, NWC_T_QUICK);
