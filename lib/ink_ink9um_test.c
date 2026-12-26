#include <string.h>
/* The 9 um lane (lib/ink_ink9um.c) against villa's own code: scripts/inksdk_fixture.py ink9um builds the shrunk network with
   villa's make_model (stem 4, stages 4 8 8 of 1 2 1 BasicBlockD), sets it as ink_model_synth does and runs infer.py on the
   synthetic volume (19 x 100 x 300, columns from 172 blank: the last patch column is skipped), then 3 steps of train.py's
   recipe (its loss, clip_grad_norm_, SGD nesterov). Every ink9um profile is this architecture and normalisation (robust MAD)
   at 128 or 384 tiles. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "jit.h"
#include "nt_ink.h"
#include "ink_fixture.inc"

int ink_test_lossy_act(void);
int ink_test_family(const char *id, const int *arch, int batch, const double *tiles, int64_t D, int64_t H, int64_t W, int dir,
                    const double *mf, const double *mr, double tol);
extern int64_t ink_test_blank_from;
static const int ARCH[] = {4, 3, 4, 8, 8, 1, 2, 1};
static const char *ID = "ink_9um@scrollprize-seed42-step75000";

static int test_ink_ink9um(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    ink_test_blank_from = 172;
    const int r = ink_test_family(ID, ARCH, 2, INK9_TILES, 19, 100, 300, INK_BOTH, INK9_MAP_F, INK9_MAP_R, 2e-5);
    ink_test_blank_from = 0;
    return r;
}
NWC_TEST_F(ink_ink9um, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */

static int test_ink_ink9um_train(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    ink_profile p = *ink_profile_find(ID);
    p.arch = ARCH;
    ink_model *m = ink_model_open(&p, nullptr, 2);
    if (!m) return 1;
    ink_model_synth(m);
    const int64_t T = 128, n = 2 * 17 * T * T, no = 2 * T * T;
    float *x = malloc(sizeof(float) * (size_t)n), *y = malloc(sizeof(float) * (size_t)no), *mk = malloc(sizeof(float) * (size_t)no);
    for (int64_t i = 0; i < n; i++) x[i] = (float)ink_synth("x", i);
    for (int64_t i = 0; i < no; i++) y[i] = ink_synth("y", i) > 0.5, mk[i] = ink_synth("mask", i) > 0.2;
    double worst = 0;
    for (int s = 0; s < 3; s++) {
        const double l = ink_train_step(m, x, y, mk, -1);
        worst = fmax(worst, fabs(l - INK9_TRAIN_LOSS[s]));
        printf("  step %d loss %.7f (torch %.7f)\n", s, l, INK9_TRAIN_LOSS[s]);
    }
    float *o = malloc(sizeof(float) * (size_t)no);
    ink_run_tiles(m, x, 2, o);
    double s = 0;
    for (int64_t i = 0; i < no; i++) s += o[i];
    for (int k = 0; k < 65; k++) worst = fmax(worst, fabs((k < 64 ? o[(k * no) / 64 + (41 * k) % 61] : s / (double)no) - INK9_TRAIN_TILES[k]));
    printf("  loss / tiles after the steps max |d| %.2e%s\n", worst, worst <= 5e-5 ? "" : "  FAIL");
    ink_model_free(m);
    free(x), free(y), free(mk), free(o);
    return worst > 5e-5;
}
NWC_TEST_F(ink_ink9um_train, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */

/* three models open together, the first two one net with different weights: each keeps its own whichever ran before it */
static int test_ink_models_together(void)
{
    static const int SARCH[14] = {4, 8, 8, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    ink_profile p = *ink_profile_find(ID), q = *ink_profile_find("studio@softloss-20261023");
    p.arch = ARCH, q.arch = SARCH;
    const int64_t T = 128, n = 2 * 17 * T * T, no = 2 * T * T;
    float *x = malloc(sizeof(float) * (size_t)n), *y = malloc(sizeof(float) * (size_t)no), *o = malloc(sizeof(float) * (size_t)(6 * no));
    for (int64_t i = 0; i < n; i++) x[i] = (float)ink_synth("x", i);
    for (int64_t i = 0; i < no; i++) y[i] = ink_synth("y", i) > 0.5;
    ink_model *m[3] = {ink_model_open(&p, nullptr, 2)};
    ink_model_synth(m[0]);
    ink_run_tiles(m[0], x, 2, o);
    m[1] = ink_model_open(&p, nullptr, 2);
    ink_model_synth(m[1]);
    ink_train_step(m[1], x, y, nullptr, .1);   /* (now other weights than m[0]'s) */
    ink_run_tiles(m[1], x, 2, o + no);
    m[2] = ink_model_open(&q, nullptr, 2);
    ink_model_synth(m[2]);
    ink_run_tiles(m[2], x, 2, o + 2 * no);
    for (int i = 0; i < 3; i++) ink_run_tiles(m[i], x, 2, o + (3 + i) * no);
    int bad = 0, same = !memcmp(o, o + no, sizeof(float) * (size_t)no);
    for (int i = 0; i < 3; i++) bad |= memcmp(o + i * no, o + (3 + i) * no, sizeof(float) * (size_t)no) != 0;
    printf("  each model's tiles again after the others': %s; the two of one net %s\n", bad ? "FAIL" : "the same", same ? "FAIL: equal" : "differ");
    ink_model_free(m[2]), ink_model_free(m[1]), ink_model_free(m[0]);
    free(x), free(y), free(o);
    return bad || same;
}
NWC_TEST(ink_models_together);
/* ink_distill_step: its first loss against the same formula on the net's own probabilities, and the loss falling after it */
static int test_ink_distill(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    ink_profile p = *ink_profile_find(ID);
    p.arch = ARCH;
    ink_model *m = ink_model_open(&p, nullptr, 2);
    if (!m) return 1;
    ink_model_synth(m);
    const int64_t T = 128, n = 2 * 17 * T * T, no = 2 * T * T;
    float *x = malloc(sizeof(float) * (size_t)n), *y = malloc(sizeof(float) * (size_t)no), *w = malloc(sizeof(float) * (size_t)no), *o = malloc(sizeof(float) * (size_t)no);
    for (int64_t i = 0; i < n; i++) x[i] = (float)ink_synth("x", i);
    for (int64_t i = 0; i < no; i++) y[i] = i / 16 % 2 ? 0.75f : 0.25f, w[i] = ink_synth("w", i) > 0.3 ? (float)ink_synth("v", i) : 0;
    ink_run_tiles(m, x, 2, o);
    double b = 0, sw = 0, py = 0, pp = 0, yy = 0;
    for (int64_t i = 0; i < no; i++) {
        const double q = o[i], t = y[i], v = w[i];
        b -= v * (t * log(q) + (1 - t) * log(1 - q)), sw += v, py += v * q * t, pp += v * q * q, yy += v * t * t;
    }
    const double want = b / sw + 0.5 * (1 - (2 * py + 1) / (pp + yy + 1));
    double first = 0, last = 0;
    for (int s = 0; s < 12; s++) {
        last = ink_distill_step(m, x, y, w, 1e-3, 1e-4);
        if (!s) first = last;
    }
    printf("  loss %.6f (host %.6f), after 11 steps %.6f\n", first, want, last);
    ink_model_free(m);
    free(x), free(y), free(w), free(o);
    return !(fabs(first - want) < 1e-4 && last < first - 1e-3);
}
NWC_TEST_F(ink_distill, NWC_T_PLAIN);
