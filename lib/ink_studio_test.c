#include <string.h>
/* Studio (lib/ink_studio.c) against the SDK's vendored PyTorch code: a shrunk DeepResidualUNet with synthetic weights
   (lib/ink_test.c, scripts/inksdk_fixture.py studio); the map exercises the edge windows' reflect padding. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "jit.h"
#include "ink_int.h"
#include "nt_ink.h"
#include "ink_fixture.inc"

int ink_test_lossy_act(void);
int ink_test_family(const char *id, const int *arch, int batch, const double *tiles, int64_t D, int64_t H, int64_t W, int dir,
                    const double *mf, const double *mr, double tol);
static const int ARCH[14] = {4, 8, 8, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, 1};
/* three AdamW steps (lr 1e-3, wd .01, clip 1) of the soft loss on two synthetic tiles, labels floor(3 synth("y")) */
static int train3(void)
{
    ink_profile p = *ink_profile_find("studio@softloss-20261023");
    p.arch = ARCH;
    ink_model *m = ink_model_open(&p, nullptr, 2);
    if (!m) return 1;
    ink_model_synth(m);
    const int64_t T = 128, tv = 16 * T * T;
    float *x = malloc(sizeof(float) * (size_t)(2 * tv)), *lab = malloc(sizeof(float) * (size_t)(2 * T * T));
    for (int64_t i = 0; i < 2 * tv; i++) x[i] = (float)ink_synth("x", i);
    for (int64_t i = 0; i < 2 * T * T; i++) lab[i] = (float)floor(ink_synth("y", i) * 3);
    nt ps[256];
    int n = 0;
    nt_step_begin();   /* the trainable tensors: every parameter of the net */
    ink_studio_loss(m, nt_input(NT_F32, 5, (int64_t[]){2, 1, 16, T, T}, x), nt_input(NT_F32, 3, (int64_t[]){2, T, T}, lab), .25, 0, 0);
    nt_step_end();
    for (int i = 0; i < ink_test_nparams(); i++) ps[n++] = ink_test_param(i);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, n, ps);
    o.lr = 1e-3, o.wd = .01, o.beta1 = .9, o.beta2 = .999, o.eps = 1e-8;
    double worst = 0;
    for (int s = 0; s < 3; s++) {
        float l = 0;
        nt_step_begin();
        nt loss = ink_studio_loss(m, nt_input(NT_F32, 5, (int64_t[]){2, 1, 16, T, T}, x), nt_input(NT_F32, 3, (int64_t[]){2, T, T}, lab), .25, 0, 0);
        nt g[256], ss = nt_const(0);
        nt_grad(loss, n, ps, g);
        for (int i = 0; i < n; i++) ss = nt_add(ss, nt_sum_all(nt_square(g[i])));
        nt sc = nt_min(nt_div(nt_const(1.0), nt_adds(nt_sqrt(ss), 1e-6)), nt_const(1));
        for (int i = 0; i < n; i++) g[i] = nt_mul(g[i], sc);
        nt_opt_step(&o, g);
        nt_out(loss, &l);
        nt_step_end();
        worst = fmax(worst, fabs(l - STUDIO_TRAIN[s]));
    }
    printf("  %-12s max |d| %.2e%s\n", "train loss", worst, worst <= 2e-5 ? "" : "  FAIL");
    nt_opt_free(&o);
    ink_model_free(m);
    free(x), free(lab);
    return worst > 2e-5;
}
static int test_ink_studio(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    return ink_test_family("studio@softloss-20261023", ARCH, 4, STUDIO_TILES, 18, 150, 170, INK_BOTH, STUDIO_MAP_F, STUDIO_MAP_R, 2e-5) | train3();
}
NWC_TEST_F(ink_studio, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */
