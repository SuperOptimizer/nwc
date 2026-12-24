/* dino3d (lib/ink_dino3d.c) against PyTorch: the net shrunk to features 4 8 8 8 8 8 8, synthetic weights, two synthetic 128^3
   tiles (the expected values: scripts/gambiarra_fixture.py dino3d). The full net on the published checkpoint matched the
   original one at r .99999 on real 2.4 um tiles. The surface pipeline: maps in [0, 1], 0 where the centre layer has no CT. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
#include "nt_ink.h"

int ink_test_lossy_act(void);
static const double DINO_TILES[65] = {0.395124048, 0.284642398, 0.379586816, 0.324442089, 0.377017975, 0.35702011, 0.422053665, 0.336620718, 0.302769333, 0.316635847, 0.320847273, 0.301478595, 0.355819136, 0.287126809, 0.278106004, 0.369619787, 0.386252791, 0.361977786, 0.34540835, 0.294489056, 0.278134227, 0.372131854, 0.396147788, 0.295363188, 0.400405079, 0.304305673, 0.251896024, 0.284974873, 0.316444367, 0.374374032, 0.366924226, 0.384150058, 0.369624376, 0.309798628, 0.328631371, 0.406720698, 0.377666622, 0.285293013, 0.32051456, 0.267214775, 0.344708562, 0.288091868, 0.35754022, 0.32922104, 0.304620385, 0.321577519, 0.356214315, 0.362242788, 0.396453619, 0.2812877, 0.362018794, 0.325997919, 0.361667246, 0.363851815, 0.287239075, 0.337024152, 0.252890468, 0.287733108, 0.392260015, 0.365735233, 0.358445227, 0.365294278, 0.303533226, 0.3347269, 0.351158737};
static const int TINY[7] = {4, 8, 8, 8, 8, 8, 8};

static int test_ink_dino3d(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    ink_profile p = *ink_profile_find("dino3d@guided-78k");
    p.arch = TINY, p.tile = 128, p.stride = 64;
    ink_model *m = ink_model_open(&p, nullptr, 2);
    if (!m) return 1;
    ink_model_synth(m);
    const int64_t T = 128, n = 2 * T * T * T, to = 2 * T * T, D = 130, H = 130, W = 150;
    float *x = malloc(sizeof(float) * (size_t)n), *y = malloc(sizeof(float) * (size_t)to), *f = calloc((size_t)(H * W), sizeof(float));
    for (int64_t i = 0; i < n; i++) x[i] = (float)ink_synth("x", i);
    ink_run_tiles(m, x, 2, y);
    double s = 0, worst = 0;
    for (int64_t i = 0; i < to; i++) s += y[i];
    for (int k = 0; k < 65; k++) worst = fmax(worst, fabs((k < 64 ? y[(k * to) / 64 + (41 * k) % 61] : s / (double)to) - DINO_TILES[k]));
    uint8_t *v = malloc((size_t)(D * H * W));
    for (int64_t i = 0; i < D * H * W; i++) v[i] = i % W < 20 ? 0 : (uint8_t)floor(ink_synth("vol", i) * 256);   /* columns < 20: no CT */
    const int64_t nt = ink_infer(m, v, D, H, W, INK_FORWARD, f, nullptr, nullptr);
    int inv = 0;
    for (int64_t i = 0; i < H * W; i++) inv += !(f[i] >= 0 && f[i] <= 1) || ((f[i] != 0) != (v[D / 2 * H * W + i] != 0));
    /* the same map from strips one window high (ink_set_sums): rows 0..127 and 2..129 */
    float *num = calloc((size_t)(H * W), sizeof(float)), *den = calloc((size_t)(H * W), sizeof(float)), *g = malloc(sizeof(float) * (size_t)(T * W));
    uint8_t *sv = malloc((size_t)(D * T * W));
    double strip = 0;
    for (int64_t y0 = 0; y0 <= H - T; y0 += H - T) {
        for (int64_t z = 0; z < D; z++) memcpy(sv + z * T * W, v + (z * H + y0) * W, (size_t)(T * W));
        ink_set_sums(num + y0 * W, den + y0 * W);
        ink_infer(m, sv, D, T, W, INK_FORWARD, g, nullptr, nullptr);
    }
    ink_set_sums(nullptr, nullptr);
    for (int64_t i = 0; i < H * W; i++) strip = fmax(strip, f[i] != 0 ? fabs(f[i] - num[i] / den[i]) : 0);
    printf("  tiles max |d| %.2e; map: %lld tiles, %d pixels off; from strips max |d| %.2e\n", worst, (long long)nt, inv, strip);
    free(num), free(den), free(g), free(sv);
    ink_model_free(m);
    free(x), free(y), free(v), free(f);
    return worst > 2e-5 || inv || nt != 4 || strip > 1e-5;
}
NWC_TEST_F(ink_dino3d, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */
