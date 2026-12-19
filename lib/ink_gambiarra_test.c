/* gambiarra (lib/ink_gambiarra.c) against PyTorch: the net shrunk to features 4 8 8 8 8, synthetic weights, two synthetic 64^3
   tiles (the expected values: scripts/gambiarra_fixture.py, villa's module names in f32 on the CPU). The full net on the
   published checkpoint matched the same reference (ufsm tests/gambiarra_ref.py) to 2e-7 on real 4.8 um tiles. The surface
   pipeline (not upstream's) is checked for its invariants: maps in [0, 1], 0 where the centre layer has no CT. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "jit.h"
#include "nt_ink.h"

int ink_test_lossy_act(void);
int ink_test_family(const char *id, const int *arch, int batch, const double *tiles, int64_t D, int64_t H, int64_t W, int dir,
                    const double *mf, const double *mr, double tol);
static const double GAMB_TILES[65] = {0.370343715, 0.38543281, 0.411125571, 0.448927879, 0.357726097, 0.37244302, 0.330853611, 0.400602043, 0.355842292, 0.335097075, 0.373661637, 0.299789757, 0.327137232, 0.334563464, 0.341863215, 0.353933781, 0.399685621, 0.328184962, 0.349696636, 0.341806054, 0.379878074, 0.384083837, 0.377533793, 0.35178411, 0.423165977, 0.347417682, 0.300822288, 0.384622335, 0.415409893, 0.31340155, 0.314870715, 0.351181269, 0.413008153, 0.343208849, 0.316202521, 0.36220336, 0.359170109, 0.358273387, 0.371295929, 0.340497255, 0.300210506, 0.353370786, 0.386925101, 0.321562707, 0.319132894, 0.370095462, 0.361684203, 0.415144682, 0.371769607, 0.388650805, 0.385917276, 0.355008066, 0.314014316, 0.309314966, 0.407240987, 0.362591714, 0.337438166, 0.366086185, 0.359629095, 0.353013486, 0.371430963, 0.394903481, 0.35987711, 0.332675666, 0.35017852};
static const int TINY[5] = {4, 8, 8, 8, 8};

static int test_ink_gambiarra(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    int bad = ink_test_family("gambiarra@paris4-4.8um", TINY, 2, GAMB_TILES, 66, 100, 120, INK_FORWARD, nullptr, nullptr, 2e-5);
    ink_profile p = *ink_profile_find("gambiarra@paris4-4.8um");
    p.arch = TINY;
    ink_model *m = ink_model_open(&p, nullptr, 2);
    if (!m) return 1;
    ink_model_synth(m);
    const int64_t D = 66, H = 90, W = 110;
    uint8_t *v = malloc((size_t)(D * H * W));
    for (int64_t i = 0; i < D * H * W; i++) v[i] = i % W < 40 ? 0 : (uint8_t)floor(ink_synth("vol", i) * 256);   /* columns < 40: no CT */
    float *f = calloc((size_t)(H * W), sizeof(float));
    const int64_t n = ink_infer(m, v, D, H, W, INK_FORWARD, f, nullptr, nullptr);
    int inv = 0;
    for (int64_t i = 0; i < H * W; i++) inv += !(f[i] >= 0 && f[i] <= 1) || ((f[i] != 0) != (v[D / 2 * H * W + i] != 0));   /* 0 exactly where the centre layer is */
    printf("  map: %lld tiles, %d pixels off\n", (long long)n, inv);
    ink_model_free(m);
    free(v), free(f);
    return bad | (inv != 0) | (n != 6);
}
NWC_TEST_F(ink_gambiarra, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */
