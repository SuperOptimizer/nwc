/* Values of the spatial ops against hand-computed results and identities, on the reference interpreter. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../src/jit.h"

static int ck(const char *what, int ok)
{
    if (!ok) printf("  FAIL %s\n", what);
    return !ok;
}

static int test_ops(void)
{
    const int bk = nwc_backend();
    nwc_set_backend(BK_REF);
    int bad = 0;
    nt_step_begin();
    float xs[2 * 3 * 4 * 5];
    for (int i = 0; i < 120; i++) xs[i] = (float)(i % 17) - 5;
    nt x = nt_input(NT_F32, 4, (int64_t[]){2, 3, 4, 5}, xs);
    /* fold(unfold(ones)) counts the windows covering each element: 3x3, pad 1 */
    nt ones = nt_full(NT_F32, 4, (int64_t[]){1, 1, 4, 5}, 1);
    nt cnt = nt_fold(nt_unfold(ones, (int[]){3, 3}, nullptr, (int[]){1, 1}, nullptr), (int64_t[]){4, 5}, (int[]){3, 3}, nullptr, (int[]){1, 1}, nullptr);
    float c[20];
    nt_read(cnt, c);
    bad |= ck("fold count", c[1 * 5 + 2] == 9 && c[0] == 4 && c[2] == 6);
    /* unfold tap order: channel c K + tap; batch 0, channel 1, tap (1,0), output (2,1) is x[0][1][3][1] */
    float u[2 * 12 * 3 * 4];
    nt_read(nt_unfold(x, (int[]){2, 2}, nullptr, nullptr, nullptr), u);
    bad |= ck("unfold tap", u[((0 * 12 + 1 * 4 + 2) * 3 + 2) * 4 + 1] == xs[(0 * 3 + 1) * 20 + 3 * 5 + 1]);
    float m[2 * 3 * 2 * 2], a[2 * 3 * 2 * 2];
    nt_read(nt_max_pool(x, (int[]){2, 2}, nullptr, nullptr), m);
    nt_read(nt_avg_pool(x, (int[]){2, 2}, nullptr, nullptr), a);
    bad |= ck("max pool", m[0] == fmaxf(fmaxf(xs[0], xs[1]), fmaxf(xs[5], xs[6])));
    bad |= ck("avg pool", fabsf(a[0] - (xs[0] + xs[1] + xs[5] + xs[6]) / 4) < 1e-6f);
    /* overlapping, padded windows against a direct loop (max pads with -inf, avg counts the padding) */
    {
        static const int K[2][2] = {{3, 3}, {3, 2}}, S[2][2] = {{2, 2}, {1, 2}}, P[2][2] = {{1, 1}, {1, 0}};
        for (int mx = 0; mx < 2; mx++) {
            const int64_t O0 = (4 + 2 * P[mx][0] - K[mx][0]) / S[mx][0] + 1, O1 = (5 + 2 * P[mx][1] - K[mx][1]) / S[mx][1] + 1;
            float w[2 * 3 * 4 * 4];
            nt_read((mx ? nt_avg_pool : nt_max_pool)(x, K[mx], S[mx], P[mx]), w);
            double e = 0;
            for (int bc = 0; bc < 6; bc++)
                for (int64_t i = 0; i < O0; i++)
                    for (int64_t j = 0; j < O1; j++) {
                        double r = mx ? 0 : -1e30;
                        for (int a0 = 0; a0 < K[mx][0]; a0++)
                            for (int a1 = 0; a1 < K[mx][1]; a1++) {
                                const int64_t y0 = i * S[mx][0] + a0 - P[mx][0], y1 = j * S[mx][1] + a1 - P[mx][1];
                                const int in = y0 >= 0 && y0 < 4 && y1 >= 0 && y1 < 5;
                                const double v = in ? xs[bc * 20 + y0 * 5 + y1] : mx ? 0 : -1e30;
                                r = mx ? r + v : fmax(r, v);
                            }
                        if (mx) r /= K[mx][0] * K[mx][1];
                        e = fmax(e, fabs(w[(bc * O0 + i) * O1 + j] - r));
                    }
            bad |= ck(mx ? "avg pool, stride and pad" : "max pool, stride and pad", e < 1e-5);
        }
    }
    float up[2 * 3 * 8 * 5];
    nt_read(nt_upsample_nearest(x, (int[]){2, 1}), up);
    bad |= ck("nearest", up[3 * 5 + 2] == xs[1 * 5 + 2] && up[4 * 5 + 2] == xs[2 * 5 + 2]);
    float sh[120];
    double d = 0;
    nt_read(nt_pixel_shuffle(nt_pixel_unshuffle(x, (int[]){2, 1}), (int[]){2, 1}), sh);
    for (int i = 0; i < 120; i++) d += fabs(sh[i] - xs[i]);
    bad |= ck("shuffle roundtrip", d == 0);
    /* linear upsample of a ramp */
    float ramp[4] = {0, 1, 2, 3}, lin[8];
    nt r = nt_input(NT_F32, 3, (int64_t[]){1, 1, 4}, ramp);
    nt_read(nt_upsample_linear(r, (int64_t[]){8}, 0), lin);
    bad |= ck("linear ramp", fabsf(lin[3] - 1.25f) < 1e-6f && fabsf(lin[0]) < 1e-6f && fabsf(lin[7] - 3) < 1e-6f);
    nt_read(nt_upsample_linear(r, (int64_t[]){7}, 1), lin);
    bad |= ck("linear align", fabsf(lin[3] - 1.5f) < 1e-6f && fabsf(lin[6] - 3) < 1e-6f);
    /* set cross entropy: one allowed class is cross entropy, all allowed is 0, two is -log of their mass */
    const float lg[8] = {0.3f, -1, 2, 0.5f, 1, 1, 0, -2};
    const int32_t one[2] = {1 << 2, 1 << 0}, all[2] = {15, 15}, two[2] = {(1 << 0) | (1 << 3), 6}, lab[2] = {2, 0};
    nt L = nt_input(NT_F32, 2, (int64_t[]){2, 4}, lg);
    float v1[2], v2[2], v3[2], ce[2];
    nt_read(nt_set_cross_entropy(L, nt_set_mask(nt_input(NT_I32, 1, (int64_t[]){2}, one), 4)), v1);
    nt_read(nt_cross_entropy(L, nt_input(NT_I32, 1, (int64_t[]){2}, lab)), ce);
    nt_read(nt_set_cross_entropy(L, nt_set_mask(nt_input(NT_I32, 1, (int64_t[]){2}, all), 4)), v2);
    nt_read(nt_set_cross_entropy(L, nt_set_mask(nt_input(NT_I32, 1, (int64_t[]){2}, two), 4)), v3);
    bad |= ck("set ce single", fabsf(v1[0] - ce[0]) < 1e-5f && fabsf(v1[1] - ce[1]) < 1e-5f);
    bad |= ck("set ce all", fabsf(v2[0]) < 1e-5f && fabsf(v2[1]) < 1e-5f);
    const double z0 = exp(0.3) + exp(-1) + exp(2) + exp(0.5), z1 = exp(1) + exp(1) + 1 + exp(-2);
    bad |= ck("set ce two", fabs(v3[0] + log((exp(0.3) + exp(0.5)) / z0)) < 1e-5 && fabs(v3[1] + log((exp(1) + 1) / z1)) < 1e-5);
    /* dice: perfect 0, disjoint 1 */
    const float pa[4] = {1, 1, 0, 0}, pb[4] = {0, 0, 1, 1};
    nt A = nt_input(NT_F32, 1, (int64_t[]){4}, pa), B = nt_input(NT_F32, 1, (int64_t[]){4}, pb);
    bad |= ck("dice", fabs(nt_item(nt_dice_loss(A, A, nullptr, 0))) < 1e-6 && fabs(nt_item(nt_dice_loss(A, B, nullptr, 0)) - 1) < 1e-6);
    nt_step_end();
    nt_free_all();
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(ops, NWC_T_QUICK);

/* 2x trilinear (slices and pads, on the backend) against the interpolation matrices (the reference), values and gradient */
static int test_upsample2x(void)
{
    const int bk = nwc_backend();
    int bad = 0;
    {
        enum { NU = 2 * 3 * 3 * 4 * 5, NO = NU * 8 };
        static float xv[NU], rv[NO], o[2][NO + NU];
        for (int i = 0; i < NU; i++) xv[i] = (float)(i * 37 % 23 - 11) / 8;
        for (int i = 0; i < NO; i++) rv[i] = (float)(i * 13 % 7 - 3) / 4;
        for (int m = 0; m < 2; m++) {
            if (m) nwc_set_backend(BK_REF);
            else setenv("NWC_UP_FUSE", "1", 1);
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, (int64_t[]){2, 3, 3, 4, 5}, xv), R = nt_input(NT_F32, 5, (int64_t[]){2, 3, 6, 8, 10}, rv), g;
            nt u = nt_upsample_linear(X, (int64_t[]){6, 8, 10}, 0);
            nt_grad(nt_sum_all(nt_mul(u, R)), 1, &X, &g);
            nt_out(u, o[m]), nt_out(g, o[m] + NO);
            nt_step_end();
            unsetenv("NWC_UP_FUSE");
        }
        double e = 0;
        for (int i = 0; i < NO + NU; i++) e = fmax(e, fabs(o[0][i] - o[1][i]));
        bad |= ck("trilinear 2x", e < 1e-5);
    }
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(upsample2x, NWC_T_QUICK);

/* nt_grid_sample against a direct loop over torch's grid_sampler_3d (bilinear; zeros / border; both align_corners), on the
   reference and on the backend */
static double gs_ref(const float *v, int D, int H, int W, const float *g, int align, int border)
{
    const int lim[3] = {D, H, W};
    double c[3];
    for (int a = 0; a < 3; a++) {
        const double x = g[2 - a], n = lim[a];
        c[a] = align ? (x + 1) / 2 * (n - 1) : ((x + 1) * n - 1) / 2;
        if (border) c[a] = fmin(fmax(c[a], 0), n - 1);
    }
    const int i0[3] = {(int)floor(c[0]), (int)floor(c[1]), (int)floor(c[2])};
    double s = 0;
    for (int q = 0; q < 8; q++) {
        int ix[3], ok = 1;
        double w = 1;
        for (int a = 0; a < 3; a++) {
            const int b = (q >> (2 - a)) & 1;
            ix[a] = i0[a] + b, w *= b ? c[a] - i0[a] : 1 - (c[a] - i0[a]);
            ok &= ix[a] >= 0 && ix[a] < lim[a];
        }
        if (ok) s += w * v[(ix[0] * H + ix[1]) * W + ix[2]];
    }
    return s;
}
static int test_grid_sample(void)
{
    const int bk = nwc_backend();
    int bad = 0;
    enum { C = 3, D = 4, H = 5, W = 6, P = 40 };
    static float v[C * D * H * W], g[P * 3], o[C * P];
    for (int i = 0; i < C * D * H * W; i++) v[i] = (float)(i * 37 % 29 - 14) / 7;
    for (int i = 0; i < P * 3; i++) g[i] = (float)((i * 53 % 97) / 96.0 * 2.6 - 1.3);   /* past both edges */
    for (int b = 0; b < 2; b++)
        for (int mode = 0; mode < 3; mode++) {
            const int align = mode == 0, border = mode == 2;
            nwc_set_backend(b ? bk : BK_REF);
            nt_step_begin();
            nt V = nt_input(NT_F32, 5, (int64_t[]){1, C, D, H, W}, v), G = nt_input(NT_F32, 3, (int64_t[]){1, P, 3}, g);
            nt_out(nt_grid_sample(V, G, align, border ? NT_PAD_BORDER : NT_PAD_ZEROS), o);
            nt_step_end();
            double e = 0;
            for (int c = 0; c < C; c++)
                for (int p = 0; p < P; p++) e = fmax(e, fabs(o[c * P + p] - gs_ref(v + c * D * H * W, D, H, W, g + 3 * p, align, border)));
            char nm[64];
            snprintf(nm, sizeof nm, "grid_sample %s mode %d (err %.1e)", b ? "backend" : "ref", mode, e);
            bad |= ck(nm, e < 1e-5);
        }
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(grid_sample, NWC_T_QUICK);

/* nt_atan2 and its gradient against libm's, on the reference and on the backend: every octant, the axes, the origin, sizes 1e-12 .. 1e12 */
static int test_atan2(void)
{
    const int bk = nwc_backend();
    int bad = 0;
    enum { N = 1000 };
    static float y[N], x[N], a[N], gy[N], gx[N];
    for (int i = 0; i < N; i++) {
        const double t = 6.283185307179586 * i / 360, r = i < 360 ? 1 : pow(10, i % 25 - 12);
        y[i] = (float)(r * sin(t)), x[i] = (float)(r * cos(t));
    }
    const float ax[][2] = {{0, 0}, {0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
    for (int i = 0; i < 9; i++) y[i] = ax[i][0], x[i] = ax[i][1];
    for (int b = 0; b < 2; b++) {
        nwc_set_backend(b ? bk : BK_REF);
        nt_step_begin();
        nt w[2] = {nt_input(NT_F32, 1, (int64_t[]){N}, y), nt_input(NT_F32, 1, (int64_t[]){N}, x)}, g[2], v = nt_atan2(w[0], w[1]);
        nt_grad(nt_sum_all(v), 2, w, g);
        nt_out(v, a), nt_out(g[0], gy), nt_out(g[1], gx);
        nt_step_end();
        double e = 0, eg = 0;
        for (int i = 0; i < N; i++) {
            const double Y = y[i], X = x[i], r2 = X * X + Y * Y, r = sqrt(r2);
            e = fmax(e, fabs(a[i] - atan2(Y, X)));
            eg = fmax(eg, r2 == 0 ? fabs(gy[i]) + fabs(gx[i]) : fmax(fabs(gy[i] * r - X / r), fabs(gx[i] * r + Y / r)));
        }
        char nm[96];
        snprintf(nm, sizeof nm, "atan2 %s (err %.1e, gradient %.1e)", b ? "backend" : "ref", e, eg);
        bad |= ck(nm, e < 6e-7 && eg < 1e-6);
    }
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(atan2, NWC_T_QUICK | NWC_T_PLAIN);

/* nt_scatter_add leaves out negative indices, on the reference and on the backend */
static int test_scatter_skip(void)
{
    const int bk = nwc_backend();
    int bad = 0;
    enum { N = 3000, M = 50 };
    static int32_t ix[N];
    static float v[N], o[M];
    double w[M] = {0};
    for (int i = 0; i < N; i++) {
        ix[i] = i % 3 ? i * 7 % M : -1 - i % 5, v[i] = (float)(i % 11) - 4.5f;
        if (ix[i] >= 0) w[ix[i]] += v[i];
    }
    for (int b = 0; b < 2; b++) {
        nwc_set_backend(b ? bk : BK_REF);
        nt_step_begin();
        nt_out(nt_scatter_add(nt_input(NT_I32, 1, (int64_t[]){N}, ix), nt_input(NT_F32, 1, (int64_t[]){N}, v), M), o);
        nt_step_end();
        double e = 0;
        for (int i = 0; i < M; i++) e = fmax(e, fabs(o[i] - w[i]));
        bad |= ck(b ? "scatter skip backend" : "scatter skip ref", e == 0);
    }
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(scatter_skip, NWC_T_QUICK);

/* replicate padding (nt_pad_mode NT_PAD_BORDER) on the backend against a clamped-index loop, and its gradient against the
   reference interpreter's */
static int test_pad_border(void)
{
    const int bk = nwc_backend();
    int bad = 0;
    enum { D = 3, H = 4, W = 5, PD = D + 3, PH = H + 2, PW = W + 4, NX = 2 * D * H * W, NO = 2 * PD * PH * PW };
    static float xv[NX], rv[NO], o[2][NO + NX];
    for (int i = 0; i < NX; i++) xv[i] = (float)(i * 37 % 23 - 11) / 8;
    for (int i = 0; i < NO; i++) rv[i] = (float)(i * 13 % 7 - 3) / 4;
    const int64_t lo[5] = {0, 0, 2, 0, 1}, hi[5] = {0, 0, 1, 2, 3};
    for (int m = 0; m < 2; m++) {
        if (m) nwc_set_backend(BK_REF);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){2, 1, D, H, W}, xv), R = nt_input(NT_F32, 5, (int64_t[]){2, 1, PD, PH, PW}, rv), g;
        nt p = nt_pad_mode(X, lo, hi, NT_PAD_BORDER);
        nt_grad(nt_sum_all(nt_mul(p, R)), 1, &X, &g);
        nt_out(p, o[m]), nt_out(g, o[m] + NO);
        nt_step_end();
    }
    nwc_set_backend(bk);
    double e = 0, eg = 0;
    for (int n = 0; n < 2; n++)
        for (int z = 0; z < PD; z++)
            for (int y = 0; y < PH; y++)
                for (int x = 0; x < PW; x++) {
                    const int sz = z - 2 < 0 ? 0 : z - 2 >= D ? D - 1 : z - 2, sy = y >= H ? H - 1 : y, sx = x - 1 < 0 ? 0 : x - 1 >= W ? W - 1 : x - 1;
                    e = fmax(e, fabs(o[0][((n * PD + z) * PH + y) * PW + x] - xv[((n * D + sz) * H + sy) * W + sx]));
                }
    for (int i = 0; i < NX; i++) eg = fmax(eg, fabs(o[0][NO + i] - o[1][NO + i]));
    bad |= ck("replicate pad values", e == 0);
    bad |= ck("replicate pad gradient", eg < 1e-5);
    return bad;
}
NWC_TEST_F(pad_border, NWC_T_QUICK);
