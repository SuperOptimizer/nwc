/* lib/slicenet.c: the Poisson solve against the surface its steps came from and, for steps of no surface, against the normal
   equations; the net, its losses and every parameter's gradient on the backend under test against the double reference */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
#include "nt_field.h"
#include "nt_slice.h"

static int test_slice_poisson(void)
{
    int bad = 0;
    for (int c = 0; c < 2; c++) {
        const int64_t H = c ? 160 : 96, W = c ? 224 : 96;
        const size_t n = (size_t)(H * W);
        float *u = malloc(n * 4), *gy = calloc(n, 4), *gx = calloc(n, 4), *v = malloc(n * 4);
        double mean = 0, e = 0, r = 0;
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) mean += u[y * W + x] = (float)(0.09 * hypot((double)y - 40, (double)x - 50) + 0.3 * sin(0.2 * (double)y) * cos(0.13 * (double)x));
        mean /= (double)n;
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) gy[y * W + x] = y + 1 < H ? u[(y + 1) * W + x] - u[y * W + x] : 7, gx[y * W + x] = x + 1 < W ? u[y * W + x + 1] - u[y * W + x] : 7;
        for (int pass = 0; pass < 2; pass++) {
            nt_step_begin();
            nt_out(nt_poisson2(nt_input(NT_F32, 2, (int64_t[]){H, W}, gy), nt_input(NT_F32, 2, (int64_t[]){H, W}, gx)), v);
            nt_step_end();
            nt_free_all();
            if (!pass) {
                for (size_t i = 0; i < n; i++) e = fmax(e, fabs(v[i] - (u[i] - mean)));
                for (size_t i = 0; i < n; i++) gy[i] = (float)sin((double)i * 1.7), gx[i] = (float)cos((double)(i * i % 977));   /* (no surface's) */
            } else   /* D' (D v - g) = 0 at every cell */
                for (int64_t y = 0; y < H; y++)
                    for (int64_t x = 0; x < W; x++) {
                        const int64_t i = y * W + x;
                        double d = 0;
                        if (y + 1 < H) d -= (double)v[i + W] - v[i] - gy[i];
                        if (y) d += (double)v[i] - v[i - W] - gy[i - W];
                        if (x + 1 < W) d -= (double)v[i + 1] - v[i] - gx[i];
                        if (x) d += (double)v[i] - v[i - 1] - gx[i - 1];
                        r = fmax(r, fabs(d));
                    }
        }
        printf("  %lld x %lld: surface max error %.1e, normal equations %.1e\n", (long long)H, (long long)W, e, r);
        bad |= !(e < 2e-4) || !(r < 2e-4);
        free(u), free(gy), free(gx), free(v);
    }
    return bad;
}
NWC_TEST_F(slice_poisson, NWC_T_QUICK | NWC_T_PLAIN);

typedef struct { nt p[256]; int n, k; } sps;
static nt tpar(void *ctx, const char *name, int rank, const int64_t *shape, int init, double a)
{
    (void)init, (void)a;
    sps *s = ctx;
    if (s->k < s->n) return s->p[s->k++];
    nt p = nt_param(name, rank, shape);
    nt_init_normal(p, 0.15, (uint64_t)(s->n + 1));
    s->p[s->n++] = p, s->k++;
    return p;
}
static int ref_case(int fold, int C, int zw)
{
    enum { H = 128, W = 160, CM = 32, H4 = H / 4, W4 = W / 4, N = 64, NP = 7 };
    static uint8_t x[CM * H * W], ph[H * W];
    static float t[H4 * W4], w[H4 * W4], jw[N], u[2][H4 * W4], ln[2][2 * H * W], pt[2][NP], *g[2];
    static int32_t I[N], J[N];
    const float geo[3] = {60, 85, 1}, lagw[3] = {1, 0.7f, 0.5f}, dz = 0.05f;
    for (int c = 0; c < C; c++)
        for (int y = 0; y < H; y++)
            for (int z = 0; z < W; z++) x[(c * H + y) * W + z] = y < 9 ? 0 : (uint8_t)(120 + 80 * sin(0.4 * hypot(y - 60, z - 85) + (C > 2 ? 0.15 : 1) * c));
    for (int i = 0; i < H * W; i++) ph[i] = (uint8_t)(i * 37 % 256);
    for (int i = 0; i < H4 * W4; i++) t[i] = (float)(hypot(i / W4 * 4 - 58, i % W4 * 4 - 83) / 16), w[i] = i % 11 ? 1 + (i % 3 == 0) : 0;
    for (int i = 0; i < N; i++) I[i] = i * 19 % (H4 * W4), J[i] = i * 31 % (H4 * W4), jw[i] = i % 4 != 0;
    nt_slice_cfg c = {.fold = fold, .levels = 5 - (fold == 4), .w = {16, 16, 32, fold == 4 ? 48 : 32, 48}, .nb = {1, 1, 1, 1, 1}, .att = 1, .heads = 4, .mlp = 64, .zw = zw};
    nt_slice_wt wt;
    nt_slice_wt_defaults(&wt);
    const int bk = nwc_backend_default();
    int64_t np = 0;
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        static sps s;
        memset(&s, 0, sizeof s);
        nt_step_begin();
        nt_slice_out o;
        nt_slice_forward(&c, nt_input(NT_U8, 4, (int64_t[]){1, C, H, W}, x), nt_input(NT_F32, 1, (int64_t[]){3}, geo), &o, tpar, &s);
        nt_slice_truth T = {nt_input(NT_U8, 2, (int64_t[]){H, W}, ph), nt_input(NT_F32, 2, (int64_t[]){H4, W4}, t), nt_input(NT_F32, 2, (int64_t[]){H4, W4}, w),
                            nt_input(NT_I32, 1, (int64_t[]){N}, I), nt_input(NT_I32, 1, (int64_t[]){N}, J), nt_input(NT_F32, 1, (int64_t[]){N}, jw),
                            nt_input(NT_F32, 1, (int64_t[]){3}, lagw), nt_input(NT_F32, 1, (int64_t[]){1}, &dz)};
        nt_slice_loss q;
        nt L = nt_slice_losses(&o, &T, &wt, &q), gr[256], a[NP] = {L, q.phase, q.pair, q.slope, q.conf, q.slip, q.far};
        nt_grad(L, s.n, s.p, gr);
        if (!pass) {
            for (int i = 0; i < s.n; i++) np += nt_numel(s.p[i]);
            g[0] = malloc(sizeof(float) * (size_t)np), g[1] = malloc(sizeof(float) * (size_t)np);
        }
        nt_out(o.u, u[pass]), nt_out(o.lines, ln[pass]);
        for (int i = 0; i < NP; i++) nt_out(a[i], &pt[pass][i]);
        int64_t off = 0;
        for (int i = 0; i < s.n; i++) nt_out(gr[i], g[pass] + off), off += nt_numel(s.p[i]);
        nt_step_end();
        nt_free_all();
    }
    nwc_set_backend(bk);
    double eu = 0, el = 0, ep = 0, eg = 0, gs = 0;
    for (int i = 0; i < H4 * W4; i++) eu = fmax(eu, fabs(u[0][i] - u[1][i]) / (1 + fabs(u[0][i])));
    for (int i = 0; i < 2 * H * W; i++) el = fmax(el, fabs(ln[0][i] - ln[1][i]) / (1 + fabs(ln[0][i])));
    for (int i = 0; i < NP; i++) ep = fmax(ep, fabs(pt[0][i] - pt[1][i]) / (1 + fabs(pt[0][i])));
    for (int64_t i = 0; i < np; i++) gs = fmax(gs, fabs(g[0][i]));
    for (int64_t i = 0; i < np; i++) eg = fmax(eg, fabs(g[0][i] - g[1][i]) / (gs + 1e-30));
    printf("  fold %d, %d slices, 3D stem %d\n", fold, C, zw);
    printf("  loss %.4f: phase %.4f pair %.4f slope %.4f conf %.4f slip %.4f, count's gradient x %.3g\n", pt[0][0], pt[0][1], pt[0][2], pt[0][3], pt[0][4], pt[0][5], pt[0][6]);
    printf("  turns max rel %.1e, lines %.1e, losses %.1e, gradients (of the largest, %.2g) %.1e over %lld values\n", eu, el, ep, gs, eg, (long long)np);
    free(g[0]), free(g[1]);
    return !(eu < 1e-3 && el < 1e-3 && ep < 1e-3 && eg < 2e-3);
}
static int test_slice_ref(void) { return ref_case(4, 2, 0) | ref_case(2, 2, 0); }
NWC_TEST_F(slice_ref, NWC_T_PLAIN);
/* stacks of neighbouring slices: as channels, and through the 3D stem */
static int test_slice_stack(void) { return ref_case(4, 8, 0) | ref_case(4, 16, 16) | ref_case(4, 32, 16) | ref_case(2, 8, 16); }
NWC_TEST_F(slice_stack, NWC_T_PLAIN);
/* nt_field.h: a known gradient's radii */
static int test_slice_field(void)
{
    enum { D = 5, H = 64, W = 64 };
    static float g[D * H * W];
    static nt_field f;
    for (int i = 0; i < D * H * W; i++) {
        const double r = hypot(i / W % H - 30, i % W - 30);
        g[i] = r < 10.5 && i / (H * W) == 3 ? 2 : 0;   /* (a disc of radius 10, one slice above the output's) */
    }
    nt_field_add(&f, g, D, H, W, 1, (const double[][3]){{2, 30, 30}});
    memset(g, 0, sizeof g), nt_field_add(&f, g, D, H, W, 1, (const double[][3]){{2, 30, 30}});
    const int a = nt_field_radius(&f, 0, 0, 0.5), b = nt_field_radius(&f, 0, 1, 0.999), z = nt_field_radius(&f, 1, 1, 0.9);
    printf("  half within %d (8: 10.5 / sqrt 2 rounded up), all within %d, %d slice away, %d empty\n", a, b, z - 1, f.zero);
    return !(a == 8 && b == 11 && z == 2 && f.zero == 1 && f.n == 1);
}
NWC_TEST_F(slice_field, NWC_T_QUICK | NWC_T_PLAIN);
