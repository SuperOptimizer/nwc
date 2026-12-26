/* reader5 (lib/ink_reader5.c) against the author's own code in PyTorch f32: the net with shrunk widths, 64^2 tiles, synthetic
   weights; two tiles, both layer orders of a volume narrower than a tile (maps, focus offsets), the layer order's scores (the
   expected values: scripts/reader5_fixture.py). And a map from strips one window high (ink_set_sums). The full net on the
   published weights: docs/nets.md. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
#include "nt_ink.h"

int ink_test_lossy_act(void);
static const double TILES[33] = {0.68530059, 0.38027355, 0.37938124, 0.52815062, 0.40415534, 0.42903662, 0.38914141,
    0.46069929, 0.33938584, 0.53371143, 0.36361891, 0.49337578, 0.42096001, 0.38268566, 0.47633684, 0.31888711, 0.53077108,
    0.5392018, 0.36433652, 0.34432259, 0.58022422, 0.43129098, 0.39019907, 0.49438244, 0.32693142, 0.59220481, 0.46833506,
    0.50213856, 0.46978781, 0.5185048, 0.28291512, 0.48364902, 0.41151123};
static const double FWD[33] = {0, 0.38830525, 0.47773826, 0.48475215, 0.29745767, 0.45977828, 0.47347856, 0.51920468,
    0.34040102, 0, 0.44061005, 0.46337324, 0.38545382, 0.38169229, 0, 0.39212051, 0.48987737, 0.32963565, 0, 0, 0.51492721,
    0.36476541, 0.25468993, 0, 0.2794821, 0.4742853, 0.41705331, 0.46501404, 0, 0.34386432, 0.42597166, 0.37575966,
    0.32899401};
static const double FWD_DZ[33] = {0, 0.45003724, -0.44934064, -0.80306154, -0.64306569, -0.082366139, -0.067637742,
    -0.55433112, -0.76514834, 0, 0.13663796, -0.82585472, -0.31227225, -0.37759677, 0, 0.10667139, -0.85212588, -0.4984327, 0,
    0, 0.1331245, -0.074232757, 0.027368529, 0, 0.23314987, 0.68498743, 0.014453097, 0.28322715, 0, 0.48978344, 0.69306457,
    0.69010228, -0.0080713839};
static const double REV[33] = {0, 0.35114768, 0.4877086, 0.3752113, 0.34065676, 0.44435078, 0.51721907, 0.51192236,
    0.41703534, 0, 0.46143794, 0.45110291, 0.41450676, 0.35947892, 0, 0.30870387, 0.5312041, 0.32371449, 0, 0, 0.2616806,
    0.51503545, 0.30321428, 0, 0.34984633, 0.39478415, 0.3489019, 0.4478496, 0, 0.46866229, 0.37733281, 0.30500251,
    0.32937007};
static const double REV_DZ[33] = {0, -0.32105345, -0.9105463, -0.075161174, -0.27653009, -0.25148669, 0.075980216, -0.7356813,
    -0.23498428, 0, -0.20970041, -0.35444728, -0.93329728, -0.74246067, 0, 0.0068738805, -0.24192557, -1.1233228, 0, 0,
    -0.07616622, 0.15643591, -0.44264883, 0, 0.38484496, 0.37494701, 0.42404398, -0.034166634, 0, -0.067938656, 0.28153175,
    0.84455442, -0.083161194};
static const double SIDE[2] = {0.59774542, 0.59751481};
static const int SMALL[12] = {8, 16, 24, 32, 32, 48, 8, 8, 16, 16, 16, 16};

static double off(const float *y, int64_t n, const double *want)   /* the largest difference at the fixture's 32 places, of the mean */
{
    double s = 0, w = 0;
    for (int64_t i = 0; i < n; i++) s += y[i];
    for (int k = 0; k < 32; k++) w = fmax(w, fabs(y[(k * n) / 32 + (41 * k) % 61] - want[k]));
    return fmax(w, fabs(s / (double)n - want[32]));
}
static int test_ink_reader5(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    ink_profile p = *ink_profile_find("reader5@v5");
    p.arch = SMALL, p.tile = 64, p.stride = 32;
    ink_model *m = ink_model_open(&p, nullptr, 2);
    if (!m) return 1;
    ink_model_synth(m);
    const int64_t T = 64, n = 2 * 21 * T * T, D = 22, H = 50, W = 150, HS = 100;
    float *x = malloc(sizeof(float) * (size_t)n), *y = malloc(sizeof(float) * (size_t)(2 * T * T)), *f[4];
    for (int64_t i = 0; i < n; i++) x[i] = (float)ink_synth("x", i);
    ink_run_tiles(m, x, 2, y);
    const double dt = off(y, 2 * T * T, TILES);
    uint8_t *v = malloc((size_t)(D * HS * W));
    for (int64_t i = 0; i < D * H * W; i++) v[i] = i % W < 70 ? 0 : (uint8_t)floor(ink_synth("vol", i) * 256);
    for (int k = 0; k < 4; k++) f[k] = malloc(sizeof(float) * (size_t)(HS * W));
    ink_set_offsets(f[2], f[3]);
    const int64_t nt = ink_infer(m, v, D, H, W, INK_BOTH, f[0], f[1], nullptr);
    ink_set_offsets(nullptr, nullptr);
    const double dm = fmax(off(f[0], H * W, FWD), off(f[1], H * W, REV)), dz = fmax(off(f[2], H * W, FWD_DZ), off(f[3], H * W, REV_DZ));
    double sc[2];
    ink_find_direction(m, v, D, H, W, sc);
    const double ds = fmax(fabs(sc[0] - SIDE[0]), fabs(sc[1] - SIDE[1]));
    /* rows 0..63, 32..95, 36..99 alone, their sums added, against the whole */
    float *num = calloc((size_t)(HS * W), sizeof(float)), *den = calloc((size_t)(HS * W), sizeof(float));
    uint8_t *sv = malloc((size_t)(D * T * W));
    for (int64_t i = 0; i < D * HS * W; i++) v[i] = (uint8_t)floor(ink_synth("vol", i) * 256);
    ink_infer(m, v, D, HS, W, INK_FORWARD, f[0], nullptr, nullptr);
    for (int k = 0; k < 3; k++) {
        const int64_t y0 = (int64_t[]){0, 32, 36}[k];
        for (int64_t z = 0; z < D; z++) memcpy(sv + z * T * W, v + (z * HS + y0) * W, (size_t)(T * W));
        ink_set_sums(num + y0 * W, den + y0 * W);
        ink_infer(m, sv, D, T, W, INK_FORWARD, f[1], nullptr, nullptr);
    }
    ink_set_sums(nullptr, nullptr);
    double strip = 0;
    for (int64_t i = 0; i < HS * W; i++) strip = fmax(strip, fabs(f[0][i] - num[i] / fmaxf(den[i], 1e-6f)));   /* (infer.py's floor: the corners) */
    printf("  max |d|: tiles %.2e, maps %.2e (%lld tiles), offsets %.2e, order %.2e, strips %.2e\n", dt, dm, (long long)nt, dz, ds, strip);
    ink_model_free(m);
    for (int k = 0; k < 4; k++) free(f[k]);
    free(x), free(y), free(v), free(sv), free(num), free(den);
    return !(dt < 2e-5 && dm < 2e-5 && dz < 1e-4 && ds < 2e-5 && strip < 1e-5) || nt != 6;
}
NWC_TEST_F(ink_reader5, NWC_T_PLAIN);   /* (parity with PyTorch f32: run in f32 under every mode) */
