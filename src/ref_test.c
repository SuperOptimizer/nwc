#include <stdlib.h>
/* The reference interpreter against hand-computed values and against itself by independent routes. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "nwc.h"
#include "../third_party/ultra/fp.h"

static int near(const char *what, const float *got, const double *want, int n, double tol)
{
    for (int i = 0; i < n; i++)
        if (!fp_le(fabs(got[i] - want[i]), tol * (1 + fabs(want[i])))) {
            printf("  %s[%d]: %.9g, want %.9g\n", what, i, got[i], want[i]);
            return 1;
        }
    return 0;
}

static int test_ref_basic(void)
{
    int bad = 0;
    nt_step_begin();
    const float a[6] = {1, 2, 3, 4, 5, 6}, b[3] = {10, 20, 30};
    nt A = nt_input(NT_F32, 2, (int64_t[]){2, 3}, a), B = nt_input(NT_F32, 1, (int64_t[]){3}, b);
    float o[16];
    nt_read(nt_add(A, B), o);   /* broadcast */
    bad |= near("add", o, (double[]){11, 22, 33, 14, 25, 36}, 6, 0);
    nt_read(nt_sum(A, 1, 0), o);
    bad |= near("sum0", o, (double[]){5, 7, 9}, 3, 0);
    nt_read(nt_amax(A, 2, 1), o);
    bad |= near("amax1", o, (double[]){3, 6}, 2, 0);
    nt_read(nt_transpose(A, 0, 1), o);
    bad |= near("transpose", o, (double[]){1, 4, 2, 5, 3, 6}, 6, 0);
    nt_read(nt_slice(A, (int64_t[]){0, 1}, (int64_t[]){2, 3}), o);
    bad |= near("slice", o, (double[]){2, 3, 5, 6}, 4, 0);
    nt_read(nt_pad(B, (int64_t[]){1}, (int64_t[]){2}), o);
    bad |= near("pad", o, (double[]){0, 10, 20, 30, 0, 0}, 6, 0);
    nt_read(nt_flip(A, 3), o);
    bad |= near("flip", o, (double[]){6, 5, 4, 3, 2, 1}, 6, 0);
    nt_read(nt_concat(2, (nt[]){A, A}, 1), o);
    bad |= near("concat", o, (double[]){1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6}, 12, 0);
    nt_read(nt_matmul(A, nt_transpose(A, 0, 1)), o);
    bad |= near("matmul", o, (double[]){14, 32, 32, 77}, 4, 0);
    nt_read(nt_matmul(A, B), o);   /* matrix x vector */
    bad |= near("matvec", o, (double[]){140, 320}, 2, 0);
    const int32_t ix[4] = {5, 0, 2, 2};
    nt I = nt_input(NT_I32, 1, (int64_t[]){4}, ix);
    nt_read(nt_gather(A, I), o);
    bad |= near("gather", o, (double[]){6, 1, 3, 3}, 4, 0);
    nt_read(nt_scatter_add(I, nt_gather(A, I), 6), o);
    bad |= near("scatter", o, (double[]){1, 0, 6, 0, 0, 6}, 6, 0);
    nt_read(nt_where(nt_gt(A, nt_const(3)), A, nt_neg(A)), o);
    bad |= near("where", o, (double[]){-1, -2, -3, 4, 5, 6}, 6, 0);
    nt_read(nt_cast(nt_muls(A, -0.75), NT_I32), o);
    bad |= near("cast", o, (double[]){0, -1, -2, -3, -3, -4}, 6, 0);
    nt_read(nt_softmax(B, 0), o);
    const double e = exp(-10), f = exp(-20), z = 1 + e + f;
    bad |= near("softmax", o, (double[]){f / z, e / z, 1 / z}, 3, 1e-7);
    nt_step_end();
    return bad;
}
NWC_TEST(ref_basic);

static int test_ref_quant(void)
{
    int bad = 0;
    nt_step_begin();
    const float v[6] = {1.0f + 0x1p-8f, 1.0f + 3 * 0x1p-8f, 500, -1e-9f, 300, 0.3f};
    nt V = nt_input(NT_F32, 1, (int64_t[]){6}, v);
    float o[64];
    nt_read(nt_quant(V, NT_FMT_BF16), o);   /* ties to even: 1 + 2^-8 -> 1, 1 + 3 2^-8 -> 1 + 2^-6 */
    bad |= near("bf16", o, (double[]){1, 1 + 0x1p-6, 500, -1e-9, 300, 0.30078125}, 6, 1e-6);
    nt_read(nt_quant(V, NT_FMT_E4M3), o);   /* saturates at 448; -1e-9 is below the least subnormal 2^-9 */
    bad |= near("e4m3", o, (double[]){1, 1, 448, 0, 288, 0.3125}, 6, 0);
    float m[32];
    for (int i = 0; i < 32; i++) m[i] = (float)((i % 8) - 4) * 0.5f;   /* -2 .. 1.5: exact in e2m1 at scale 1 */
    nt M = nt_input(NT_F32, 1, (int64_t[]){32}, m);
    nt_read(nt_quant(M, NT_FMT_MX4), o);
    double w[32];
    for (int i = 0; i < 32; i++) w[i] = m[i];
    bad |= near("mx4", o, w, 32, 0);
    nt_step_end();
    return bad;
}
NWC_TEST(ref_quant);

/* the conv against the same conv built from pad, slice, matmul and gather: two routes to one answer */
static int conv_check(int nd, const int64_t *xs, int64_t ci, int64_t co, const int64_t *ks, const int *s, const int *p, const int *d,
                      int groups)
{
    nt_step_begin();
    int64_t xsh[5] = {2, ci}, wsh[5] = {co, ci / groups};
    for (int i = 0; i < nd; i++) xsh[2 + i] = xs[i], wsh[2 + i] = ks[i];
    float xb[4096], wb[4096];
    int64_t nx = 1, nw = 1;
    for (int i = 0; i < nd + 2; i++) nx *= xsh[i], nw *= wsh[i];
    for (int64_t i = 0; i < nx; i++) xb[i] = (float)((i * 37 % 19) - 9) / 8;
    for (int64_t i = 0; i < nw; i++) wb[i] = (float)((i * 11 % 13) - 6) / 4;
    nt x = nt_input(NT_F32, nd + 2, xsh, xb), w = nt_input(NT_F32, nd + 2, wsh, wb);
    nt y = nt_conv(x, w, s, p, d, groups);
    /* route 2: per group and tap, a slice of the padded input times that tap's [Ci/g][Co/g] matrix, at stride 1; then the strided
       positions picked out by gather */
    int64_t lo[5] = {0}, hi[5] = {0}, full[3], kt[3] = {1, 1, 1};
    for (int i = 0; i < nd; i++) lo[2 + i] = hi[2 + i] = p[i], full[i] = xs[i] + 2 * p[i] - d[i] * (ks[i] - 1), kt[i] = ks[i];
    nt xp = nt_pad(x, lo, hi), acc = nullptr;
    const int64_t cig = ci / groups, cog = co / groups;
    nt per[8];
    for (int g = 0; g < groups; g++) {
        nt ag = nullptr;
        for (int64_t t0 = 0; t0 < kt[0]; t0++)
            for (int64_t t1 = 0; t1 < kt[1]; t1++)
                for (int64_t t2 = 0; t2 < kt[2]; t2++) {
                    const int64_t tt[3] = {t0, t1, t2};
                    int64_t st[5] = {0, g * cig}, sp[5] = {2, (g + 1) * cig}, ws[5] = {g * cog, 0}, we[5] = {(g + 1) * cog, cig};
                    for (int i = 0; i < nd; i++) st[2 + i] = tt[i] * d[i], sp[2 + i] = st[2 + i] + full[i], ws[2 + i] = tt[i], we[2 + i] = tt[i] + 1;
                    nt xs_ = nt_slice(xp, st, sp);                              /* [2][cig][full...] */
                    nt wt = nt_reshape(nt_slice(w, ws, we), 2, (int64_t[]){cog, cig});
                    int perm[5] = {0, 2, 3, 4, 1};
                    if (nd == 1) perm[1] = 2, perm[2] = 1;
                    if (nd == 2) perm[1] = 2, perm[2] = 3, perm[3] = 1;
                    nt m = nt_matmul(nt_permute(xs_, perm), nt_transpose(wt, 0, 1));   /* [2][full...][cog] */
                    ag = ag ? nt_add(ag, m) : m;
                }
        per[g] = ag;
    }
    acc = groups > 1 ? nt_concat(groups, per, nd + 1) : per[0];
    int back[5] = {0, 4, 1, 2, 3};
    if (nd == 1) back[1] = 2, back[2] = 1;
    if (nd == 2) back[1] = 3, back[2] = 1, back[3] = 2;
    acc = nt_permute(acc, back);   /* [2][co][full...] at stride 1 */
    /* gather the strided positions */
    const int64_t ny = nt_numel(y);
    int32_t idx[4096];
    for (int64_t i = 0; i < ny; i++) {
        int64_t r = i, c[5];
        for (int k = nd + 1; k >= 0; k--) c[k] = r % nt_dim(y, k), r /= nt_dim(y, k);
        int64_t f = c[0] * co + c[1];
        for (int k = 0; k < nd; k++) f = f * full[k] + c[2 + k] * s[k];
        idx[i] = (int32_t)f;
    }
    nt y2 = nt_gather(acc, nt_input(NT_I32, nd + 2, y->shape, idx));
    float o1[4096], o2[4096];
    nt_read(y, o1), nt_read(y2, o2);
    nt_step_end();
    double w2[4096];
    for (int64_t i = 0; i < ny; i++) w2[i] = o2[i];
    return near("conv", o1, w2, (int)ny, 1e-6);
}

static int test_ref_conv(void)
{
    unsetenv("NWC_ACT");   /* (compared in f32: under NWC_ACT these tolerances do not hold; the runner restores it after) */
    int bad = 0;
    bad |= conv_check(1, (int64_t[]){9}, 2, 3, (int64_t[]){3}, (int[]){1}, (int[]){1}, (int[]){1}, 1);
    bad |= conv_check(1, (int64_t[]){11}, 4, 6, (int64_t[]){3}, (int[]){2}, (int[]){2}, (int[]){2}, 2);
    bad |= conv_check(2, (int64_t[]){6, 7}, 3, 2, (int64_t[]){3, 2}, (int[]){1, 2}, (int[]){1, 0}, (int[]){1, 1}, 1);
    bad |= conv_check(3, (int64_t[]){5, 4, 6}, 2, 4, (int64_t[]){3, 3, 3}, (int[]){2, 1, 1}, (int[]){1, 1, 1}, (int[]){1, 1, 2}, 2);
    return bad;
}
NWC_TEST(ref_conv);
