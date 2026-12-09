/* The 9 um lane (lib/ink_ink9um.c) against villa's own code: scripts/inksdk_fixture.py ink9um builds the shrunk network with
   villa's make_model (stem 4, stages 4 8 8 of 1 2 1 BasicBlockD), sets it as ink_model_synth does and runs infer.py on the
   synthetic volume (19 x 100 x 300, columns from 172 blank: the last patch column is skipped). Every ink9um profile is this
   architecture and normalisation (robust MAD) at 128 or 384 tiles. */
#include <stdint.h>
#include "jit.h"
#include "nt_ink.h"
#include "ink_fixture.inc"

int ink_test_family(const char *id, const int *arch, int batch, const double *tiles, int64_t D, int64_t H, int64_t W, int dir,
                    const double *mf, const double *mr, double tol);
extern int64_t ink_test_blank_from;

static int test_ink_ink9um(void)
{
    ink_test_blank_from = 172;
    const int r = ink_test_family("ink_9um@scrollprize-seed42-step75000", (const int[]){4, 3, 4, 8, 8, 1, 2, 1}, 2, INK9_TILES, 19, 100,
                                  300, INK_BOTH, INK9_MAP_F, INK9_MAP_R, 2e-5);
    ink_test_blank_from = 0;
    return r;
}
NWC_TEST(ink_ink9um);
