/* The ink models (lib/ink*.c) against the LimeGS/ink-sdk PyTorch code, without downloads: each family's network shrunk
   (arch), its tensors set by ink_model_synth, on synthetic tiles and a synthetic surface volume. The expected values
   (64 samples and the mean of the tiles' probabilities and of the SDK pipeline's maps) are scripts/inksdk_fixture.py's,
   run on the SDK's own code in f32; lib/ink_fixture.inc holds them. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
#include "nt_ink.h"
#include "ink_fixture.inc"

/* |a - b| / max(1, |b|) over the 64 samples ((k n) / 64 + (41 k) % 61) and the mean: within tol */
static int check(const char *what, const float *a, int64_t n, const double *e, double tol)
{
    double s = 0, worst = 0;
    for (int64_t i = 0; i < n; i++) s += a[i];
    for (int k = 0; k < 65; k++) {
        const double v = k < 64 ? a[(k * n) / 64 + (41 * k) % 61] : s / (double)n, d = fabs(v - e[k]) / fmax(1.0, fabs(e[k]));
        worst = fmax(worst, d);
    }
    printf("  %-12s max |d| %.2e%s\n", what, worst, worst <= tol ? "" : "  FAIL");
    return worst > tol;
}
static float *synth_tiles(int64_t n)
{
    float *x = malloc(sizeof(float) * (size_t)n);
    for (int64_t i = 0; i < n; i++) x[i] = (float)ink_synth("x", i);
    return x;
}
int64_t ink_test_blank_from;   /* > 0: the synthetic volume's columns from this one are 0 too (no CT) */
static uint8_t *synth_volume(int64_t D, int64_t H, int64_t W)   /* the first 5 columns 0 (no CT) */
{
    uint8_t *v = malloc((size_t)(D * H * W));
    for (int64_t i = 0; i < D * H * W; i++)
        v[i] = i % W < 5 || (ink_test_blank_from > 0 && i % W >= ink_test_blank_from) ? 0 : (uint8_t)floor(ink_synth("vol", i) * 256);
    return v;
}
/* the ink tests match PyTorch's f32 to ~1e-5: under a lossy NWC_ACT (conv operands stored bf16 / fp8 / mx4) they are skipped */
int ink_test_lossy_act(void)
{
    const char *a = getenv("NWC_ACT");
    if (!a || !*a || !strcmp(a, "f32")) return 0;
    printf("  (parity with PyTorch f32: not under NWC_ACT=%s)\n", a);
    return 1;
}
/* the shrunk net of profile `id` on two synthetic tiles, and its pipeline on a D x H x W synthetic volume */
int ink_test_family(const char *id, const int *arch, int batch, const double *tiles, int64_t D, int64_t H, int64_t W, int dir,
                    const double *mf, const double *mr, double tol)
{
    ink_profile p = *ink_profile_find(id);
    p.arch = arch;
    ink_model *m = ink_model_open(&p, nullptr, batch);
    if (!m) return 1;
    ink_model_synth(m);
    const int64_t T = p.tile, tv = (int64_t)p.depth * T * T;
    float *x = synth_tiles(2 * tv), *y = malloc(sizeof(float) * (size_t)(2 * T * T));
    ink_run_tiles(m, x, 2, y);
    int bad = check("tiles", y, 2 * T * T, tiles, tol);
    uint8_t *v = synth_volume(D, H, W);
    float *f = calloc((size_t)(H * W), sizeof(float)), *r = calloc((size_t)(H * W), sizeof(float));
    if (ink_infer(m, v, D, H, W, dir, f, r, nullptr) < 0) bad = 1;
    if (mf) bad |= check("forward map", f, H * W, mf, tol);
    if (mr) bad |= check("reverse map", r, H * W, mr, tol);
    ink_model_free(m);
    free(x), free(y), free(v), free(f), free(r);
    return bad;
}

/* the training recipe: three steps (lr lr) on the two synthetic tiles, labels synth("y") > 0.7; the losses as PyTorch's */
static int train3(const char *id, const int *arch, double lr, const double *e, double tol)
{
    ink_profile p = *ink_profile_find(id);
    p.arch = arch;
    ink_model *m = ink_model_open(&p, nullptr, 2);
    if (!m) return 1;
    ink_model_synth(m);
    const int64_t T = p.tile, tv = (int64_t)p.depth * T * T;
    float *x = synth_tiles(2 * tv), *y = malloc(sizeof(float) * (size_t)(2 * T * T));
    for (int64_t i = 0; i < 2 * T * T; i++) y[i] = ink_synth("y", i) > 0.7 ? 1.0f : 0.0f;
    double worst = 0;
    for (int s = 0; s < 3; s++) {
        const double l = ink_train_step(m, x, y, nullptr, lr);
        if (getenv("INK_TEST_VERBOSE")) printf("  step %d loss %.9g (PyTorch %.9g)\n", s, l, e[s]);
        worst = fmax(worst, fabs(l - e[s]));
    }
    printf("  %-12s max |d| %.2e%s\n", "train loss", worst, worst <= tol ? "" : "  FAIL");
    ink_model_free(m);
    free(x), free(y);
    return worst > tol;
}

static int test_ink_timesformer(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    const int arch[] = {32, 1, 2, 16};
    return ink_test_family("timesformer@gp-scroll1", arch, 4, TSF_TILES, 28, 80, 96, INK_REVERSE, nullptr, TSF_MAP, 2e-5) |
           train3("timesformer@gp-scroll1", arch, 1e-3, TSF_TRAIN, 2e-5);
}
NWC_TEST_F(ink_timesformer, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */
static int test_ink_v8in(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    const int arch[] = {1, 1, 1, 1, 4, 24, 64};
    return ink_test_family("v8in@ink-8um-v8in", arch, 4, V8IN_TILES, 26, 100, 120, INK_BOTH, V8IN_MAP_F, V8IN_MAP_R, 2e-5) |
           train3("v8in@ink-8um-v8in", arch, 1e-3, V8IN_TRAIN, 5e-4);   /* a near tie in layer2's depth max goes the other way than in PyTorch: the steps after the first drift ~2e-4 */
}
NWC_TEST_F(ink_v8in, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */
