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
/* ink_studio_ask: two pieces side by side in one volume, where one stands on odd numbers, read as each alone in a volume of its own
   size, bit for bit, at 128 and at 256 px; a piece with nothing wanted is not read; one smaller than a window neither; a piece that
   is no rectangle is refused */
static int ask(int tile)
{
    enum { D = 17, H = 300, W = 650 };
    static const int at[3][4] = {{3, 5, 256, 320}, {21, 333, 272, 256}, {0, 600, 100, 50}};   /* y, x, h, w */
    ink_profile p = *ink_profile_find("studio@softloss-20261023");
    p.arch = ARCH;
    if (tile != 128) p.tile = tile, p.stride = tile - 64;
    ink_model *m = ink_model_open(&p, nullptr, 2);
    if (!m) return 1;
    ink_model_synth(m);
    uint8_t *v = calloc(D * H * W, 1), *a = calloc(H * W, 1), *ok = calloc(H * W, 1);
    float *f = calloc(H * W, sizeof(float)), *g = calloc(H * W, sizeof(float));
    for (int k = 0; k < 3; k++)
        for (int y = 0; y < at[k][2]; y++)
            for (int x = 0; x < at[k][3]; x++) {
                const int64_t o = (int64_t)(at[k][0] + y) * W + at[k][1] + x;
                a[o] = 2;
                for (int z = 0; z < D; z++) v[z * H * W + o] = (uint8_t)(255 * ink_synth("ask", (k * 17 + z) * 131072 + y * 331 + x));
            }
    ink_studio_ask(a);
    int bad = ink_infer(m, v, D, H, W, INK_FORWARD, f, nullptr, ok) <= 0;
    for (int k = 0; k < 2; k++) {
        const int64_t h = at[k][2], w = at[k][3];
        uint8_t *u = malloc((size_t)(D * h * w)), *b = malloc((size_t)(h * w));
        for (int z = 0; z < D; z++)
            for (int y = 0; y < h; y++) memcpy(u + (z * h + y) * w, v + ((int64_t)z * H + at[k][0] + y) * W + at[k][1], (size_t)w);
        memset(b, 2, (size_t)(h * w));
        ink_studio_ask(b);
        bad |= ink_infer(m, u, D, h, w, INK_FORWARD, g, nullptr, nullptr) <= 0;
        int64_t dif = 0, rd = 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const int64_t o = (int64_t)(at[k][0] + y) * W + at[k][1] + x;
                dif += f[o] != g[y * w + x], rd += ok[o] != 0, bad |= ok[o] != (y >= 16 && y < h - 16 && x >= 16 && x < w - 16);
            }
        printf("  ask, %d px, piece %d: %lld of %lld pixels differ from the piece alone, %lld read\n", tile, k, (long long)dif, (long long)(h * w), (long long)rd);
        bad |= dif != 0;
        free(u), free(b);
    }
    for (int y = 0; y < 100; y++)
        for (int x = 600; x < 650; x++) bad |= ok[y * W + x] != 0;
    /* nothing wanted of the first piece but one pixel in its corner window; none of the second */
    for (int64_t i = 0; i < H * W; i++) a[i] = a[i] ? 1 : 0;
    a[(3 + 20) * W + 5 + 20] = 2, ink_studio_ask(a);
    const int64_t n1 = ink_infer(m, v, D, H, W, INK_FORWARD, f, nullptr, ok);
    bad |= n1 != 1 || !ok[(3 + 20) * W + 5 + 20] || ok[(21 + 20) * W + 333 + 20];
    a[100 * W + 100] = 0, printf("  (a message about a piece that is no rectangle:) "), fflush(stdout);
    bad |= ink_infer(m, v, D, H, W, INK_FORWARD, f, nullptr, ok) >= 0;
    printf("\n");
    ink_studio_ask(nullptr);
    ink_model_free(m);
    free(v), free(a), free(ok), free(f), free(g);
    if (bad) printf("  ask, %d px: FAIL\n", tile);
    return bad;
}
static int test_ink_studio_ask(void) { return ask(128) | ask(256); }
NWC_TEST_F(ink_studio_ask, NWC_T_PLAIN);
static int test_ink_studio(void)
{
    if (ink_test_lossy_act()) return NWC_SKIP;
    return ink_test_family("studio@softloss-20261023", ARCH, 4, STUDIO_TILES, 18, 150, 170, INK_BOTH, STUDIO_MAP_F, STUDIO_MAP_R, 2e-5) | train3();
}
NWC_TEST_F(ink_studio, NWC_T_PLAIN);   /* (parity with PyTorch f32 to ~1e-5: run in f32 under every mode) */
