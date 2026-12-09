/* Studio (lib/ink_studio.c) against the SDK's vendored PyTorch code: a shrunk DeepResidualUNet with synthetic weights
   (lib/ink_test.c, scripts/inksdk_fixture.py studio); the map exercises the edge windows' reflect padding. */
#include "jit.h"
#include "nt_ink.h"
#include "ink_fixture.inc"

int ink_test_family(const char *id, const int *arch, int batch, const double *tiles, int64_t D, int64_t H, int64_t W, int dir,
                    const double *mf, const double *mr, double tol);
static int test_ink_studio(void)
{
    static const int arch[14] = {4, 8, 8, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    return ink_test_family("studio@softloss-20261023", arch, 4, STUDIO_TILES, 18, 150, 170, INK_BOTH, STUDIO_MAP_F, STUDIO_MAP_R, 2e-5);
}
NWC_TEST(ink_studio);
