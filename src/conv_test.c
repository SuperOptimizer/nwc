/* The GPU's direct conv (conv_cu.c): forward, data gradient and weight gradient against the reference at odd sizes and
   channel counts, in bf16 and f32; the input read through a slice and an elementwise prologue (expressions the staging
   evaluates, not a plain buffer). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "../third_party/ultra/fp.h"

static int have_gpu(void)
{
    int n = 0;
    return !cudaGetDeviceCount(&n) && n > 0;
}

/* one case: X [N][Ci][D][H][W] (a slice of a bigger input), W [Co][Ci][K]^3 with pad P; out: y, dW, dX */
static int dcase(const char *prec, double tol, int N, int Ci, int Co, int D, int H, int Wd, int K, int P)
{
    const int64_t xs[5] = {N, Ci, D + 1, H, Wd + 2}, ws[5] = {Co, Ci, K, K, K};
    const int64_t nx = N * Ci * (D + 1) * H * (Wd + 2), nw = Co * Ci * K * K * K;
    const int64_t oD = D + 2 * P - K + 1, oH = H + 2 * P - K + 1, oW = Wd + 2 * P - K + 1, ny = N * Co * oD * oH * oW;
    float *x = malloc(sizeof *x * nx), *w = malloc(sizeof *w * nw), *r = malloc(sizeof *r * ny);
    float *o[2];
    /* values bf16 holds exactly, so every product is exact and the sums nearly so in either format */
    for (int64_t i = 0; i < nx; i++) x[i] = (float)(i * 37 % 17 - 8) / 8;
    for (int64_t i = 0; i < nw; i++) w[i] = (float)(i * 13 % 11 - 5) / 16;
    for (int64_t i = 0; i < ny; i++) r[i] = (float)(i * 7 % 9 - 4) / 4;
    const int64_t len[4] = {ny, nw, nx, ny};
    for (int pass = 0; pass < 2; pass++) {
        o[pass] = malloc(sizeof(float) * (2 * ny + nw + nx));
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        setenv("NWC_GEMM", prec, 1);
        nt Wt = nt_param("w", 5, ws);
        nt_param_set(Wt, w);
        nt_step_begin();
        nt Xb = nt_input(NT_F32, 5, xs, x), R = nt_input(NT_F32, 5, (int64_t[]){N, Co, oD, oH, oW}, r);
        nt X = nt_slice(Xb, (int64_t[]){0, 0, 1, 0, 1}, (int64_t[]){N, Ci, D + 1, H, Wd + 1});
        if (N == 1) X = nt_adds(nt_muls(nt_relu(X), 2), -0.25);   /* an elementwise prologue (kept: the weight gradient reads it too) */
        /* a forward conv alone, its prologue fused into the staging */
        nt y2 = nt_conv(nt_square(nt_slice(Xb, (int64_t[]){0, 0, 0, 0, 2}, (int64_t[]){N, Ci, D, H, Wd + 2})), Wt, nullptr, (int[]){P, P, P}, nullptr, 1);
        nt y = nt_conv(X, Wt, nullptr, (int[]){P, P, P}, nullptr, 1), g[2];
        nt_grad(nt_sum_all(nt_mul(y, R)), 2, (nt[]){Wt, Xb}, g);
        nt_out(y, o[pass]);
        nt_out(g[0], o[pass] + ny);
        nt_out(g[1], o[pass] + ny + nw);
        nt_out(y2, o[pass] + ny + nw + nx);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    int bad = 0;
    int64_t off = 0;
    const char *what[4] = {"fwd", "wgrad", "bdata", "fused"};
    printf("  %s N%d %2d -> %2d %dx%dx%d k%d p%d:", prec, N, Ci, Co, D, H, Wd, K, P);
    for (int t = 0; t < 4; t++) {
        double mx = 0, err = 0;
        for (int64_t i = 0; i < len[t]; i++) {
            mx = fabs(o[0][off + i]) > mx ? fabs(o[0][off + i]) : mx;
            const double e = fabs(o[0][off + i] - o[1][off + i]);
            err = fp_le(e, err) ? err : e;
        }
        const int ok = fp_le(err, tol * mx);
        printf(" %s %.1e%s", what[t], err / mx, ok ? "" : " FAIL");
        bad |= !ok;
        off += len[t];
    }
    printf("\n");
    fflush(stdout);
    free(x), free(w), free(r), free(o[0]), free(o[1]);
    return bad;
}

static int test_conv_direct(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    static const int c[][8] = {{2, 3, 16, 9, 11, 10, 3, 1},  {1, 16, 32, 7, 13, 9, 3, 1}, {1, 32, 64, 6, 9, 17, 3, 1},
                               {1, 64, 16, 5, 8, 8, 3, 1},   {1, 64, 64, 9, 10, 11, 3, 1}, {1, 16, 3, 10, 9, 8, 3, 0},
                               {2, 16, 16, 5, 6, 7, 1, 0},   {1, 32, 32, 4, 5, 6, 3, 2}};
    int bad = 0;
    for (int p = 0; p < 2; p++)
        for (size_t i = 0; i < sizeof c / sizeof *c; i++)
            bad |= dcase(p ? "f32" : "bf16", 1e-5, c[i][0], c[i][1], c[i][2], c[i][3], c[i][4], c[i][5], c[i][6], c[i][7]);
    return bad;
}
NWC_TEST(conv_direct);
