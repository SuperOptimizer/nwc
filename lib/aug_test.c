/* Augmentation: invariants on the reference, and the compiled CPU backend against it. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../src/nwc.h"
#include "../src/jit.h"

enum { N = 3, C = 2, S = 8, V = N * C * S * S * S, L = N * S * S * S };

static void fill(float *x, int32_t *y)
{
    for (int i = 0; i < V; i++) x[i] = (float)sin(i * 0.37) + 0.5f * (float)((i * 7) % 11) / 11;
    for (int i = 0; i < L; i++) y[i] = (i * 5 / 3) % 4;
}

/* one aug call on the backend: x out [V], labels out [L] */
static void run(int bk, const nt_aug_cfg *cfg, uint64_t seed, int twice, float *xo, int32_t *yo)
{
    float x[V], lf[L];
    int32_t y[L];
    fill(x, y);
    nwc_set_backend(bk);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){N, C, S, S, S}, x), Y = nt_input(NT_I32, 4, (int64_t[]){N, S, S, S}, y);
    nt a = nt_aug(X, Y, seed, cfg, &Y);
    if (twice) a = nt_aug(a, Y, seed, cfg, &Y);
    nt_out(a, xo);
    nt_out(nt_cast(Y, NT_F32), lf);
    nt_step_end();
    nt_free_all();
    for (int i = 0; i < L; i++) yo[i] = (int32_t)lroundf(lf[i]);
    nwc_set_backend(BK_CPU);
}

static int aug_flip(int bk)
{
    float x[V], o[V];
    int32_t y[L], yo[L];
    fill(x, y);
    nt_aug_cfg cfg = {.flip_p = 0.5};
    run(bk, &cfg, 7, 1, o, yo);   /* the same flips twice */
    int bad = 0;
    for (int i = 0; i < V; i++) bad |= o[i] != x[i];
    for (int i = 0; i < L; i++) bad |= yo[i] != y[i];
    run(bk, &cfg, 7, 0, o, yo);
    int moved = 0;
    for (int i = 0; i < V; i++) moved |= o[i] != x[i];
    for (int i = 0; i < L; i++) moved |= yo[i] != y[i];
    if (!moved) printf("  flips did nothing\n");
    return bad | !moved;
}
static int test_aug_flip_ref(void) { return aug_flip(BK_REF); }
NWC_TEST(aug_flip_ref);
static int test_aug_flip_cpu(void) { return aug_flip(BK_CPU); }
NWC_TEST(aug_flip_cpu);

/* identity config, and permutation: values are a permutation of the input per sample, labels follow x */
static int test_aug_perm_ref(void)
{
    float x[V], o[V];
    int32_t y[L], yo[L];
    fill(x, y);
    nt_aug_cfg none = {0};
    run(BK_REF, &none, 1, 0, o, yo);
    int bad = 0;
    for (int i = 0; i < V; i++) bad |= o[i] != x[i];
    nt_aug_cfg cfg = {.flip_p = 0.5, .permute = 1};
    run(BK_REF, &cfg, 3, 0, o, yo);
    for (int n = 0; n < N; n++) {
        double s0 = 0, s1 = 0;
        for (int i = 0; i < C * S * S * S; i++) s0 += x[n * C * S * S * S + i], s1 += o[n * C * S * S * S + i];
        bad |= fabs(s0 - s1) > 1e-4;
        int h0[4] = {0}, h1[4] = {0};
        for (int i = 0; i < S * S * S; i++) h0[y[n * S * S * S + i]]++, h1[yo[n * S * S * S + i]]++;
        for (int k = 0; k < 4; k++) bad |= h0[k] != h1[k];
    }
    return bad;
}
NWC_TEST(aug_perm_ref);

/* labels as x: x' (nearest-compatible exactly for flips / permutations) equals labels' */
static int test_aug_labels_follow(void)
{
    float x[N * S * S * S], o[N * S * S * S];
    int32_t y[L];
    for (int i = 0; i < L; i++) y[i] = (i * 5 / 3 + i / 7) % 5, x[i] = (float)y[i];
    nt_aug_cfg cfg = {.flip_p = 0.5, .permute = 1};
    nwc_set_backend(BK_REF);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){N, 1, S, S, S}, x), Y = nt_input(NT_I32, 4, (int64_t[]){N, S, S, S}, y), Yo;
    nt a = nt_aug(X, Y, 5, &cfg, &Yo);
    float lf[L];
    nt_out(a, o), nt_out(nt_cast(Yo, NT_F32), lf);
    nt_step_end();
    nt_free_all();
    nwc_set_backend(BK_CPU);
    int bad = 0;
    for (int i = 0; i < L; i++) bad |= o[i] != lf[i];
    return bad;
}
NWC_TEST(aug_labels_follow);

/* everything on, against the reference; trilinear output stays inside the input range when only geometry is on */
static int aug_full(int bk)
{
    nt_aug_cfg cfg = {.flip_p = 0.5, .permute = 1, .rot = 0.3, .scale = 0.2, .elastic_alpha = 1.5, .elastic_k = 5,
                      .gamma = 0.3, .int_scale = 0.2, .int_shift = 0.1, .noise_std = 0.05};
    float x[V], r[V], c[V];
    int32_t y[L], yr[L], yc[L];
    fill(x, y);
    run(BK_REF, &cfg, 99, 0, r, yr);
    run(bk, &cfg, 99, 0, c, yc);
    double worst = 0;
    int bad = 0, lab = 0;
    for (int i = 0; i < V; i++) {
        if (!isfinite(c[i])) bad = 1;
        worst = fmax(worst, fabs(c[i] - r[i]));
    }
    for (int i = 0; i < L; i++) lab += yr[i] != yc[i];
    printf("  max |cpu - ref| %.3g, labels differing %d / %d\n", worst, lab, L);
    nt_aug_cfg g = {.rot = 0.4, .scale = 0.2, .elastic_alpha = 2};
    run(BK_REF, &g, 5, 0, r, yr);
    float lo = 1e9f, hi = -1e9f;
    for (int i = 0; i < V; i++) lo = fminf(lo, x[i]), hi = fmaxf(hi, x[i]);
    for (int i = 0; i < V; i++) bad |= r[i] < lo - 1e-5f || r[i] > hi + 1e-5f;
    return bad | worst > 2e-3 | lab > L / 100;
}
static int test_aug_full_cpu(void)
{
    unsetenv("NWC_ACT");   /* (compared in f32: under NWC_ACT these tolerances do not hold; the runner restores it after) */
    return aug_full(BK_CPU);
}
NWC_TEST(aug_full_cpu);
