/* 2:4 weight sparsity (nt_sparse24): the mask (the 2 largest |w| of each 4, ties to the lower index) and its straight-through
   gradient on every backend against a host model; a conv on 2:4 weights (forward, data and weight gradients) against the
   reference, on the GPU on the sparse mma (bf16 m16n8k32, the CONVW kernel compressing the weights) and in f32. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
#include "../third_party/ultra/fp.h"

const char *mcuda_backend(void);
static int gpu(void) { return !strcmp(mcuda_backend(), "gpu"); }

/* w [A][16][B] (axis 1) and v [12][8] (axis -1), values with ties; the masked tensors and the gradients of sum(sp * r) */
static int mask_run(int bk, const float *w, const float *v, const float *r, const float *rv, float *o)
{
    nwc_set_backend(bk);
    nt W = nt_param("w", 3, (int64_t[]){5, 16, 3}), V = nt_param("v", 2, (int64_t[]){12, 8});
    nt_param_set(W, w), nt_param_set(V, v);
    nt_step_begin();
    nt sw = nt_sparse24(W, 1), sv = nt_sparse24(V, -1), g[2];
    nt R = nt_input(NT_F32, 3, (int64_t[]){5, 16, 3}, r), RV = nt_input(NT_F32, 2, (int64_t[]){12, 8}, rv);
    nt_grad(nt_add(nt_sum_all(nt_mul(sw, R)), nt_sum_all(nt_mul(nt_square(sv), RV))), 2, (nt[]){W, V}, g);
    nt_out(sw, o), nt_out(sv, o + 240), nt_out(g[0], o + 336), nt_out(g[1], o + 576);
    nt_step_end();
    nt_free_all();
    return 0;
}

/* the host model: kept[i] of a group of 4 values a stride s apart */
static void keep4(const float *x, int64_t s, int *k)
{
    for (int i = 0; i < 4; i++) {
        int beat = 0;
        for (int j = 0; j < 4; j++) beat += fabsf(x[j * s]) > fabsf(x[i * s]) || (fabsf(x[j * s]) == fabsf(x[i * s]) && j < i);
        k[i] = beat < 2;
    }
}

static int test_sparse24(void)
{
    float w[240], v[96], r[240], rv[96], o[3][672];
    for (int i = 0; i < 240; i++) w[i] = (float)(i * 37 % 13 - 6) / 8, r[i] = (float)(i * 7 % 9 - 4) / 4;
    for (int i = 0; i < 96; i++) v[i] = (float)(i * 11 % 7 - 3) / 4, rv[i] = (float)(i * 5 % 11 - 5) / 4;
    int nb = 2;
    mask_run(BK_REF, w, v, r, rv, o[0]);
    mask_run(BK_CPU, w, v, r, rv, o[1]);
    if (gpu()) mask_run(BK_GPU, w, v, r, rv, o[2]), nb = 3;
    nwc_set_backend(BK_CPU);
    /* expected: the masked values, the dense gradient r (straight through), 2 sv rv for v (d sv^2 / d sv, then through) */
    float e[672];
    for (int a = 0; a < 5; a++)
        for (int b = 0; b < 3; b++)
            for (int g4 = 0; g4 < 4; g4++) {
                int k[4];
                const int64_t base = (a * 16 + g4 * 4) * 3 + b;
                keep4(w + base, 3, k);
                for (int i = 0; i < 4; i++) e[base + 3 * i] = k[i] ? w[base + 3 * i] : 0.f;
            }
    for (int a = 0; a < 12; a++)
        for (int g4 = 0; g4 < 2; g4++) {
            int k[4];
            keep4(v + a * 8 + g4 * 4, 1, k);
            for (int i = 0; i < 4; i++) e[240 + a * 8 + g4 * 4 + i] = k[i] ? v[a * 8 + g4 * 4 + i] : 0.f;
        }
    for (int i = 0; i < 240; i++) e[336 + i] = r[i];
    for (int i = 0; i < 96; i++) e[576 + i] = 2 * e[240 + i] * rv[i];
    int bad = 0, nz = 0;
    for (int i = 0; i < 336; i++) nz += e[i] != 0.f;
    for (int b = 0; b < nb; b++)
        for (int i = 0; i < 672; i++)
            if (o[b][i] != e[i]) {
                if (bad++ < 5) printf("  backend %d [%d]: %g, want %g\n", b, i, o[b][i], e[i]);
            }
    printf("  %d of 336 kept (%d backends)%s\n", nz, nb, bad ? " FAIL" : "");
    return bad || nz > 168;
}
NWC_TEST(sparse24);

/* the plan of the forward conv of y: 1 when its direct conv runs on the sparse mma */
static int sparse_planned(nt y)
{
    nt_node *r = y;
    const int kind = 0;
    char *key = nwc_graph_key(1, &r, &kind, nullptr, BK_GPU);
    jprog *p = nwc_lower(1, &r, &kind, nullptr, BK_GPU, key, 0);
    int sp = 0;
    for (int i = 0; i < p->nk; i++)
        if (p->k[i].kind == K_CONV) {
            char d[128];
            nwc_conv_desc(&p->k[i], d, sizeof d);
            sp |= !!strstr(d, "bf16sp");
        }
    nwc_prog_free(p), free(key);
    return sp;
}

/* one conv: X [N][Ci][D][H][W] through a prologue, W [Co][Ci][K]^3 2:4 along Ci, pad P; y, dW, dX against the reference */
static int scase(int bk, const char *prec, double tol, int N, int Ci, int Co, int D, int H, int Wd, int K, int P)
{
    const int64_t xs[5] = {N, Ci, D, H, Wd}, ws[5] = {Co, Ci, K, K, K};
    const int64_t nx = N * Ci * D * H * Wd, nw = Co * Ci * K * K * K;
    const int64_t oD = D + 2 * P - K + 1, oH = H + 2 * P - K + 1, oW = Wd + 2 * P - K + 1, ny = N * Co * oD * oH * oW;
    float *x = malloc(sizeof *x * nx), *w = malloc(sizeof *w * nw), *r = malloc(sizeof *r * ny), *o[2];
    for (int64_t i = 0; i < nx; i++) x[i] = (float)(i * 37 % 17 - 8) / 8;   /* (bf16 exact: the sums nearly exact) */
    for (int64_t i = 0; i < nw; i++) w[i] = (float)(i * 13 % 11 - 5) / 16;
    for (int64_t i = 0; i < ny; i++) r[i] = (float)(i * 7 % 9 - 4) / 4;
    const int64_t len[3] = {ny, nw, nx};
    int planned = -1;
    for (int pass = 0; pass < 2; pass++) {
        o[pass] = malloc(sizeof(float) * (ny + nw + nx));
        nwc_set_backend(pass ? bk : BK_REF);
        setenv("NWC_GEMM", prec, 1);
        nt Wt = nt_param("w", 5, ws);
        nt_param_set(Wt, w);
        if (pass && bk == BK_GPU) {
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, xs, x);
            planned = sparse_planned(nt_conv(X, nt_sparse24(Wt, 1), nullptr, (int[]){P, P, P}, nullptr, 1));
            nwc_step_abort();
        }
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), R = nt_input(NT_F32, 5, (int64_t[]){N, Co, oD, oH, oW}, r), g[2];
        nt y = nt_conv(nt_adds(nt_muls(nt_relu(X), 2), -0.25), nt_sparse24(Wt, 1), nullptr, (int[]){P, P, P}, nullptr, 1);
        nt_grad(nt_sum_all(nt_mul(y, R)), 2, (nt[]){Wt, X}, g);
        nt_out(y, o[pass]), nt_out(g[0], o[pass] + ny), nt_out(g[1], o[pass] + ny + nw);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    const int want = bk == BK_GPU && !strcmp(prec, "bf16") && Ci > 16 && !getenv("NWC_NO_SPMMA");
    int bad = planned >= 0 && planned != want;
    printf("  %s %s N%d %2d -> %2d %dx%dx%d k%d p%d%s:", bk == BK_GPU ? "gpu" : "cpu", prec, N, Ci, Co, D, H, Wd, K, P,
           planned > 0 ? " (sparse mma)" : "");
    const char *what[3] = {"fwd", "wgrad", "bdata"};
    for (int t = 0, off = 0; t < 3; off += (int)len[t], t++) {
        double mx = 0, err = 0;
        for (int64_t i = 0; i < len[t]; i++) {
            mx = fabs(o[0][off + i]) > mx ? fabs(o[0][off + i]) : mx;
            const double e = fabs(o[0][off + i] - o[1][off + i]);
            err = fp_le(e, err) ? err : e;
        }
        const int ok = fp_le(err, tol * mx);
        printf(" %s %.1e%s", what[t], err / mx, ok ? "" : " FAIL");
        bad |= !ok;
    }
    printf("%s\n", planned >= 0 && planned != want ? " (plan FAIL)" : "");
    fflush(stdout);
    free(x), free(w), free(r), free(o[0]), free(o[1]);
    return bad;
}

static int test_conv_sparse24(void)
{
    unsetenv("NWC_ACT");   /* (compared in f32: under NWC_ACT these tolerances do not hold; the runner restores it after) */
    static const int c[][8] = {{1, 32, 64, 6, 9, 17, 3, 1}, {2, 64, 16, 5, 8, 8, 3, 1}, {1, 48, 32, 7, 6, 9, 3, 1},
                               {1, 128, 64, 4, 8, 8, 3, 1}, {1, 32, 32, 6, 6, 6, 1, 0}, {1, 16, 32, 6, 7, 5, 3, 1}};
    int bad = 0;
    for (size_t j = 0; j < sizeof c / sizeof *c; j++)
        if (c[j][1] * c[j][3] <= 64 * 6) bad |= scase(BK_CPU, "f32", 1e-5, c[j][0], c[j][1], c[j][2], c[j][3], c[j][4], c[j][5], c[j][6], c[j][7]);
    if (!gpu()) return printf("  no GPU: CPU only\n"), bad;
    setenv("NWC_DCONV_ANY", "1", 1);   /* (small volumes: the direct conv all the same, lower.c dconv_ok) */
    for (size_t j = 0; j < sizeof c / sizeof *c; j++) {
        bad |= scase(BK_GPU, "bf16", 1e-5, c[j][0], c[j][1], c[j][2], c[j][3], c[j][4], c[j][5], c[j][6], c[j][7]);
        if (j < 2) bad |= scase(BK_GPU, "f32", 1e-5, c[j][0], c[j][1], c[j][2], c[j][3], c[j][4], c[j][5], c[j][6], c[j][7]);
    }
    /* the tuner's variants on the sparse kernel: two stages, 64-channel chunks, tiles and warps */
    static const char *const vb[] = {"2,0,0,2,2", "4,2,64,1,1,8,0,4", "8,1,32,2,1,0,0,2", "2,2,32,2,2,8,32,16"};
    for (size_t i = 0; i < sizeof vb / sizeof *vb; i++) {
        setenv("NWC_DCV", vb[i], 1);
        printf("  [%s]\n", vb[i]);
        bad |= scase(BK_GPU, "bf16", 1e-5, 1, 64, 64, 6, 9, 11, 3, 1);
    }
    unsetenv("NWC_DCV"), unsetenv("NWC_DCONV_ANY");
    return bad;
}
NWC_TEST(conv_sparse24);
