/* The canonical 2 um and Hecate lanes (lib/ink_r152.c) against the SDK's PyTorch code: shrunk nets (Bottleneck stages of
   one block, width 4, decoder 8), synthetic weights, the expected values of scripts/inksdk_fixture.py (see lib/ink_test.c).
   Hecate's maps are uint8 / 255 as the SDK writes them. */
#include <stdio.h>
#include "jit.h"
#include "nt_ink.h"
#include "ink_r152_fixture.inc"

int ink_test_lossy_act(void);
int ink_test_family(const char *id, const int *arch, int batch, const double *tiles, int64_t D, int64_t H, int64_t W, int dir,
                    const double *mf, const double *mr, double tol);
static const int TINY[6] = {1, 1, 1, 1, 4, 8};

static int test_ink_canonical2um(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    return ink_test_family("canonical_2um@r152-3ddec-v2-l5-epoch13", TINY, 2, CANON_TILES, 64, 256, 300, INK_FORWARD, CANON_MAP, nullptr, 2e-5);
}
NWC_TEST_F(ink_canonical2um, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */
static int test_ink_hecate(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    int bad = ink_test_family("hecate@9.6um", TINY, 2, HECATE96_TILES, 18, 100, 120, INK_BOTH, HECATE96_MAP_F, HECATE96_MAP_R, 2e-5);
    bad |= ink_test_family("hecate@2.4um", TINY, 2, HECATE24_TILES, 66, 256, 300, INK_BOTH, HECATE24_MAP_F, HECATE24_MAP_R, 2e-5);
    return bad;
}
NWC_TEST_F(ink_hecate, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */
