/* 2:4 weight sparsity (nt_sparse24, transposable nt_sparse24t, pair-wise 4:8 nt_sparse48p): the masks and their straight-through
   gradients on every backend against host models; a conv on such weights (forward, data and weight gradients) against the
   reference, on the GPU on the sparse mma (bf16 m16n8k32; the data gradient too when transposable; e4m3 m16n8k64 and e2m1
   m16n8k128 under NWC_ACT=fp8 / mx4, the CONVW kernel compressing the weights) and in f32. */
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
NWC_TEST_F(sparse24, NWC_T_QUICK);

/* nt_sparse24t of w [8][12][3] and nt_sparse48p of v [6][16] (axis 1): the masked values and the straight-through gradients */
static void maskt_run(int bk, const float *w, const float *v, const float *r, const float *rv, float *o)
{
    nwc_set_backend(bk);
    nt W = nt_param("w", 3, (int64_t[]){8, 12, 3}), V = nt_param("v", 2, (int64_t[]){6, 16});
    nt_param_set(W, w), nt_param_set(V, v);
    nt_step_begin();
    nt sw = nt_sparse24t(W), sv = nt_sparse48p(V, 1), g[2];
    nt R = nt_input(NT_F32, 3, (int64_t[]){8, 12, 3}, r), RV = nt_input(NT_F32, 2, (int64_t[]){6, 16}, rv);
    nt_grad(nt_add(nt_sum_all(nt_mul(sw, R)), nt_sum_all(nt_mul(sv, RV))), 2, (nt[]){W, V}, g);
    nt_out(sw, o), nt_out(sv, o + 288), nt_out(g[0], o + 384), nt_out(g[1], o + 672);
    nt_step_end();
    nt_free_all();
}

static int test_sparse24t(void)
{
    float w[288], v[96], r[288], rv[96], o[3][768], e[768];
    for (int i = 0; i < 288; i++) w[i] = (float)(i * 37 % 13 - 6) / 8, r[i] = (float)(i * 7 % 9 - 4) / 4;
    for (int i = 0; i < 96; i++) v[i] = (float)(i * 11 % 7 - 3) / 4, rv[i] = (float)(i * 5 % 11 - 5) / 4;
    for (int i = 0; i < 12; i++) w[i * 24] = 0, w[i * 24 + 3] = 0;   /* (ties, zeros) */
    int nb = 2, bad = 0;
    maskt_run(BK_REF, w, v, r, rv, o[0]);
    maskt_run(BK_CPU, w, v, r, rv, o[1]);
    if (gpu()) maskt_run(BK_GPU, w, v, r, rv, o[2]), nb = 3;
    nwc_set_backend(BK_CPU);
    /* the host model: each 4 x 4 block (co, ci) at a tap, the best of the 90 patterns (rows and columns 2 each), the first */
    for (int b0 = 0; b0 < 2; b0++)
        for (int b1 = 0; b1 < 3; b1++)
            for (int tp = 0; tp < 3; tp++) {
                double best = -1;
                int bm = 0;
                for (int c = 0; c < 65536; c++) {
                    int rows[4], ok = 1;
                    for (int i = 0; i < 4; i++) rows[i] = c >> (4 * i) & 15, ok &= __builtin_popcount((unsigned)rows[i]) == 2;
                    for (int j = 0; j < 4 && ok; j++) ok &= (rows[0] >> j & 1) + (rows[1] >> j & 1) + (rows[2] >> j & 1) + (rows[3] >> j & 1) == 2;
                    if (!ok) continue;
                    double sc = 0;
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++) sc += rows[i] >> j & 1 ? fabs(w[((b0 * 4 + i) * 12 + b1 * 4 + j) * 3 + tp]) : 0;
                    if (sc > best) best = sc, bm = c;   /* (the table's order: row patterns by the pair index; see below) */
                }
                (void)bm;
                /* the kept sum must be the best one; the pattern itself is checked for validity (the tie order is the table's) */
                for (int b = 0; b < nb; b++) {
                    double kept = 0;
                    int okp = 1;
                    for (int i = 0; i < 4; i++) {
                        int nr = 0, nc = 0;
                        for (int j = 0; j < 4; j++) {
                            const int64_t a = ((b0 * 4 + i) * 12 + b1 * 4 + j) * 3 + tp, at = ((b0 * 4 + j) * 12 + b1 * 4 + i) * 3 + tp;
                            nr += o[b][a] != 0.f, nc += o[b][at] != 0.f;
                            kept += fabs(o[b][a]);
                            okp &= o[b][a] == 0.f || o[b][a] == w[a];
                        }
                        okp &= nr <= 2 && nc <= 2;
                    }
                    if (!okp || fabs(kept - best) > 1e-6) {
                        if (bad++ < 5) printf("  backend %d block %d %d tap %d: kept %g of best %g%s\n", b, b0, b1, tp, kept, best, okp ? "" : " (not 2:4 both ways)");
                    }
                }
            }
    /* nt_sparse48p: the 2 pairs of the largest |a| + |b| of each 8 */
    for (int a = 0; a < 6; a++)
        for (int q = 0; q < 2; q++) {
            const float *x = v + a * 16 + q * 8;
            for (int i = 0; i < 4; i++) {
                int beat = 0;
                for (int j = 0; j < 4; j++) {
                    const float sj = fabsf(x[2 * j]) + fabsf(x[2 * j + 1]), si = fabsf(x[2 * i]) + fabsf(x[2 * i + 1]);
                    beat += sj > si || (sj == si && j < i);
                }
                for (int h = 0; h < 2; h++) e[288 + a * 16 + q * 8 + 2 * i + h] = beat < 2 ? x[2 * i + h] : 0.f;
            }
        }
    for (int b = 0; b < nb; b++)
        for (int i = 0; i < 96; i++)
            if (o[b][288 + i] != e[288 + i] && bad++ < 8) printf("  backend %d v[%d]: %g, want %g\n", b, i, o[b][288 + i], e[288 + i]);
    for (int b = 0; b < nb; b++) {   /* the gradients: r and rv, straight through; the masks the same on every backend */
        for (int i = 0; i < 288; i++) bad += o[b][384 + i] != r[i] || o[b][i] != o[0][i];
        for (int i = 0; i < 96; i++) bad += o[b][672 + i] != rv[i];
    }
    printf("  transposable 2:4 and pair-wise 4:8 masks (%d backends)%s\n", nb, bad ? " FAIL" : "");
    return bad != 0;
}
NWC_TEST_F(sparse24t, NWC_T_QUICK);

/* the plans of the convs of roots r: bit 0 a forward conv on the sparse mma (desc kind sk), bit 1 a data gradient on it */
static int sparse_planned(int n, nt *r, const char *sk)
{
    const int kind[2] = {0, 0};
    char *key = nwc_graph_key(n, r, kind, nullptr, BK_GPU);
    jprog *p = nwc_lower(n, r, kind, nullptr, BK_GPU, key, 0);
    int sp = 0;
    for (int i = 0; i < p->nk; i++)
        if (p->k[i].kind == K_CONV) {
            char d[128];
            nwc_conv_desc(&p->k[i], d, sizeof d);
            if (strncmp(d, "dgrad", 5)) sp |= strstr(d, sk) ? 1 : 0;
            else sp |= strstr(d, "sp ") ? 2 : 0;   /* (any sparse kind: g may be stored or not) */
        }
    nwc_prog_free(p), free(key);
    return sp;
}
static int smode;   /* the weights: 0 nt_sparse24, 1 nt_sparse24t, 2 nt_sparse48p (along the input channels) */
static nt spw(nt w) { return smode == 1 ? nt_sparse24t(w) : smode == 2 ? nt_sparse48p(w, 1) : nt_sparse24(w, 1); }

/* one conv: X [N][Ci][D][H][W] through a prologue, W [Co][Ci][K]^3 2:4 along Ci, pad P; y, dW, dX against the reference */
static int scase(int bk, const char *prec, double tol, int N, int Ci, int Co, int D, int H, int Wd, int K, int P)
{
    const int64_t xs[5] = {N, Ci, D, H, Wd}, ws[5] = {Co, Ci, K, K, K};
    const int64_t nx = N * Ci * D * H * Wd, nw = Co * Ci * K * K * K;
    const int64_t oD = D + 2 * P - K + 1, oH = H + 2 * P - K + 1, oW = Wd + 2 * P - K + 1, ny = N * Co * oD * oH * oW;
    float *x = malloc(sizeof *x * nx), *w = malloc(sizeof *w * nw), *r = malloc(sizeof *r * ny), *o[2];
    for (int64_t i = 0; i < nx; i++) x[i] = (float)(i * 37 % 17 - 8) / 8;   /* (bf16 exact: the sums nearly exact) */
    for (int64_t i = 0; i < nw; i++) w[i] = nwc_wgrid(i * 13 % 11 - 5);
    for (int64_t i = 0; i < ny; i++) r[i] = (float)(i * 7 % 9 - 4) / 4;
    const int64_t len[3] = {ny, nw, nx};
    int planned = -1;
    for (int pass = 0; pass < 2; pass++) {
        o[pass] = malloc(sizeof(float) * (ny + nw + nx));
        nwc_set_backend(pass ? bk : BK_REF);
        setenv("NWC_GEMM", prec, 1);
        nt Wt = nt_param("w", 5, ws);
        nt_param_set(Wt, w);
        if (pass && bk == BK_GPU && nwc_act_eps() <= 0x1p-8) {   /* (NWC_ACT=fp8 / mx4: the stored formats' sparse kernels, mxcase) */
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, xs, x);
            nt R = nt_input(NT_F32, 5, (int64_t[]){N, Co, oD, oH, oW}, r), g[1];
            nt y = nt_conv(X, spw(Wt), nullptr, (int[]){P, P, P}, nullptr, 1);
            nt_grad(nt_sum_all(nt_mul(y, R)), 1, (nt[]){X}, g);
            planned = sparse_planned(2, (nt[]){y, g[0]}, "bf16sp");
            nwc_step_abort();
        }
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), R = nt_input(NT_F32, 5, (int64_t[]){N, Co, oD, oH, oW}, r), g[2];
        nt y = nt_conv(nt_adds(nt_muls(nt_relu(X), 2), -0.25), spw(Wt), nullptr, (int[]){P, P, P}, nullptr, 1);
        nt_grad(nt_sum_all(nt_mul(y, R)), 2, (nt[]){Wt, X}, g);
        nt_out(y, o[pass]), nt_out(g[0], o[pass] + ny), nt_out(g[1], o[pass] + ny + nw);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    const int on = bk == BK_GPU && !strcmp(prec, "bf16") && !getenv("NWC_NO_SPMMA") && smode < 2;
    const int want = (on && Ci > 16) | (on && smode == 1 && Co > 16) << 1;
    int bad = planned >= 0 && planned != want;
    printf("  %s %s%s N%d %2d -> %2d %dx%dx%d k%d p%d%s%s:", bk == BK_GPU ? "gpu" : "cpu", prec, smode == 1 ? " 24t" : smode == 2 ? " 48p" : "", N, Ci, Co, D, H, Wd, K, P,
           planned > 0 && planned & 1 ? " (sparse mma)" : "", planned > 0 && planned & 2 ? " (dgrad sparse)" : "");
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
    /* transposable: the data gradient on the sparse mma too (N 2, a 1^3 kernel, 16 in channels: the data gradient's alone);
       pair-wise 4:8 (the bf16 kernels dense). Fewer shapes and variants than the 2:4 passes (the gates' time: 11 s each mode) */
    static const int t24[] = {0, 1, 4, 5}, p48[] = {0, 4};
    for (smode = 1; smode <= 2; smode++)
        for (int i = 0; i < (smode == 1 ? 4 : 2); i++) {
            const int *q = c[smode == 1 ? t24[i] : p48[i]];
            bad |= scase(BK_GPU, "bf16", 1e-5, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
        }
    smode = 1;
    for (size_t i = 0; i < 2; i++) {
        setenv("NWC_DCV", vb[i], 1);
        printf("  [%s]\n", vb[i]);
        bad |= scase(BK_GPU, "bf16", 1e-5, 1, 64, 64, 6, 9, 11, 3, 1);
    }
    smode = 0;
    unsetenv("NWC_DCV"), unsetenv("NWC_DCONV_ANY");
    return bad;
}
NWC_TEST_F(conv_sparse24, NWC_T_QUICK);

/* stored formats (NWC_ACT=fp8 / mx4): conv 2 of conv(relu(conv(X, W1) + .1), W2) on sparse weights (fp8: transposable 2:4, the
   forward and the data gradient on the e4m3 sparse mma; mx4: pair-wise 4:8, the forward on the e2m1 one), against the
   reference, which emulates the stored formats. Weights on a grid each format holds under any block scale; e4m3 sp gives a
   position one scale for its 64 channels (scale_vec::1X at K 64), the block of the smaller one rounded again: not emulated */
static int mxcase(const char *fmt, int N, int Ci, int C1, int C2, int D, double tol, int gn)
{
    const int64_t xs[5] = {N, Ci, D, D + 1, D + 2}, w1s[5] = {C1, Ci, 3, 3, 3}, w2s[5] = {C2, C1, 3, 3, 3}, ys[5] = {N, C2, D, D + 1, D + 2};
    const int64_t V = (int64_t)D * (D + 1) * (D + 2), len[4] = {N * C2 * V, C1 * Ci * 27, C2 * C1 * 27, N * Ci * V};
    const int64_t tot = len[0] + len[1] + len[2] + len[3];
    float *in[4], *o[2];
    const int64_t nin[4] = {len[3], len[1], len[2], len[0]};
    uint64_t h = 7;
    for (int t = 0; t < 4; t++) {
        in[t] = malloc(sizeof(float) * (size_t)nin[t]);
        for (int64_t i = 0; i < nin[t]; i++) {
            h = nwc_hash(h, (uint64_t)i);
            const double u = (double)(h >> 11) * 0x1p-53 - 0.5;
            static const float grid[5] = {0.5f, 1, 1.5f, 2, 3};   /* (e2m1 and e4m3 values under any power of two) */
            in[t][i] = t == 0 ? (float)(2 * u) : t == 3 ? (float)(1e-3 * u) : grid[h % 5] * (u < 0 ? -1.f : 1.f) / (t == 1 ? 16.f : 32.f);
        }
    }
    smode = !strcmp(fmt, "fp8") ? 1 : 2;
    setenv("NWC_ACT", fmt, 1);
    int planned = 0;
    for (int pass = 0; pass < 2; pass++) {
        o[pass] = malloc(sizeof(float) * (size_t)tot);
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        if (pass) setenv("NWC_GEMM", "bf16", 1);
        nt W1 = nt_param("w1", 5, w1s), W2 = nt_param("w2", 5, w2s);
        nt_param_set(W1, in[1]), nt_param_set(W2, in[2]);
        for (int pl = pass; pl >= 0; pl--) {
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, xs, in[0]), R = nt_input(NT_F32, 5, ys, in[3]), g[3];
            nt h1 = nt_conv(X, W1, nullptr, (int[]){1, 1, 1}, nullptr, 1);   /* (gn: the norm and SiLU in conv 2's staging, rounded there) */
            nt hh = gn ? nt_silu(nt_group_norm(h1, 8, nullptr, nullptr, 1e-5)) : nt_relu(nt_adds(h1, 0.1));
            nt y = nt_conv(hh, spw(W2), nullptr, (int[]){1, 1, 1}, nullptr, 1);
            nt_grad(nt_sum_all(nt_mul(y, R)), 3, (nt[]){W1, W2, X}, g);
            if (pl) {
                planned = sparse_planned(2, (nt[]){y, g[2]}, smode == 1 ? "mxf8sp" : "mxf4sp");
                nwc_step_abort();
                continue;
            }
            nt_out(y, o[pass]), nt_out(g[0], o[pass] + len[0]), nt_out(g[1], o[pass] + len[0] + len[1]), nt_out(g[2], o[pass] + len[0] + len[1] + len[2]);
            nt_step_end();
        }
        nt_free_all();
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_ACT");
    nwc_set_backend(BK_CPU);
    /* (the data gradient: its g stored e4m3, the e4m3 sparse kernel wants 64-channel chunks; else the dense one) */
    const int want = !getenv("NWC_NO_SPMMA") && nwc_gpu_has(GPU_MXMMA) ? 1 | (smode == 1 && C2 % 64 == 0) << 1 : 0;
    int bad = planned != want;
    printf("  %s %s%s %d->%d->%d%s%s:", fmt, smode == 1 ? "24t" : "48p", gn ? " gn" : "", Ci, C1, C2, planned & 1 ? " (sparse mma)" : "", planned & 2 ? " (dgrad sparse)" : "");
    static const char *const what[4] = {"y", "dw1", "dw2", "dx"};
    for (int t = 0, off = 0; t < 4; off += (int)len[t], t++) {
        double mx = 0, err = 0;
        for (int64_t i = 0; i < len[t]; i++) {
            mx = fmax(mx, fabs(o[0][off + i]));
            const double e = fabs((double)o[0][off + i] - o[1][off + i]);
            err = e > err || e != e ? e : err;
        }
        const int ok = err <= tol * mx;
        printf(" %s %.1e%s", what[t], err / mx, ok ? "" : " FAIL");
        bad |= !ok;
    }
    printf("%s\n", planned != want ? " (plan FAIL)" : "");
    smode = 0;
    for (int t = 0; t < 4; t++) free(in[t]);
    free(o[0]), free(o[1]);
    return bad;
}

static int test_conv_sparse_mx(void)
{
    if (!gpu() || !nwc_gpu_has(GPU_MXMMA)) return printf("  no sm_120 GPU: skipped\n"), 0;
    setenv("NWC_DCONV_ANY", "1", 1);
    int bad = 0;
    bad |= mxcase("mx4", 1, 32, 64, 32, 6, 1e-5, 0);
    bad |= mxcase("mx4", 2, 16, 128, 64, 5, 1e-5, 0);
    bad |= mxcase("mx4", 1, 32, 64, 64, 6, 1e-2, 1);
    bad |= mxcase("fp8", 1, 32, 64, 64, 6, 3e-2, 0);
    bad |= mxcase("fp8", 1, 16, 128, 32, 5, 3e-2, 0);
    bad |= mxcase("fp8", 1, 32, 64, 64, 6, 3e-2, 1);
    unsetenv("NWC_DCONV_ANY");
    return bad;
}
NWC_TEST_F(conv_sparse_mx, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_ACT itself) */
