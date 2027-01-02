#include <stdlib.h>
/* nt_grad against central finite differences, in double, for every differentiable op and the library's composites. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "../third_party/ultra/fp.h"

typedef nt (*build_fn)(const nt *p);

/* loss = sum(f(p) * r) with r fixed and irregular, so every output element's gradient matters */
static nt loss_of(build_fn f, const nt *p)
{
    nt y = f(p);
    if (nt_type(y) != NT_F32) y = nt_cast(y, NT_F32);
    nt r = nt_rand(nt_rank(y), y->shape, 99);
    return nt_sum_all(nt_mul(y, nt_adds(r, -0.3)));
}

/* np parameters of the given shapes, filled from seed; init: 0 symmetric around 0, 1 positive (log, sqrt, recip) */
static int check(const char *name, build_fn f, int np, const int64_t (*shapes)[NT_MAXDIM + 1], int positive)
{
    const int bk = nwc_backend();
    nwc_set_backend(BK_REF);   /* finite differences perturb the double values in place */
    nt p[8];
    for (int i = 0; i < np; i++) {
        char nm[32];
        snprintf(nm, sizeof nm, "p%d", i);
        p[i] = nt_param(nm, (int)shapes[i][0], shapes[i] + 1);
        if (positive) nt_init_uniform(p[i], 0.5, 2.0, 7 + (uint64_t)i);
        else nt_init_uniform(p[i], -1.0, 1.0, 7 + (uint64_t)i);
    }
    nt_step_begin();
    nt g[8];
    nt_grad(loss_of(f, p), np, p, g);
    double *ga[8];
    for (int i = 0; i < np; i++) {
        nwc_ref_run(1, &g[i]);
        ga[i] = g[i]->val;
    }
    double worst = 0;
    int bad = 0;
    for (int i = 0; i < np && !bad; i++)
        for (int64_t k = 0, n = nt_numel(p[i]); k < n; k++) {
            const double v = p[i]->val[k], h = 1e-6 * (1 + fabs(v));
            p[i]->val[k] = v + h;
            const double up = nt_item(loss_of(f, p));
            p[i]->val[k] = v - h;
            const double dn = nt_item(loss_of(f, p));
            p[i]->val[k] = v;
            const double fd = (up - dn) / (2 * h), err = fabs(fd - ga[i][k]) / (1 + fabs(fd));
            worst = err > worst ? err : worst;
            if (!fp_le(err, 1e-6)) {
                printf("  %s: d/dp%d[%lld] = %.10g, finite difference %.10g\n", name, i, (long long)k, ga[i][k], fd);
                bad = 1;
                break;
            }
        }
    nt_step_end();
    nt_free_all();
    nwc_set_backend(bk);
    if (!bad) printf("  %-14s ok (worst relative error %.1e)\n", name, worst);
    return bad;
}

#define S1(a) {1, a}
#define S2(a, b) {2, a, b}
#define S3(a, b, c) {3, a, b, c}
#define S4(a, b, c, d) {4, a, b, c, d}
#define S5(a, b, c, d, e) {5, a, b, c, d, e}

static nt f_unary(const nt *p)
{
    nt x = p[0];
    return nt_concat(11, (nt[]){nt_exp(x), nt_neg(x), nt_sigmoid(x), nt_tanh(x), nt_sin(x), nt_cos(x), nt_gelu(x), nt_silu(x),
                                nt_relu(nt_adds(x, 0.05)), nt_erf(x), nt_gelu_erf(x)}, 0);
}
static nt f_positive(const nt *p) { nt x = p[0]; return nt_concat(4, (nt[]){nt_log(x), nt_sqrt(x), nt_recip(x), nt_pows(x, 1.7)}, 0); }
static nt f_binary(const nt *p)
{
    nt a = p[0], b = p[1];   /* b [3] broadcasts over a [2][3] */
    return nt_concat(6, (nt[]){nt_add(a, b), nt_sub(b, a), nt_mul(a, b), nt_div(a, nt_adds(nt_abs(b), 0.5)), nt_max(a, b), nt_min(a, b)}, 0);
}
static nt f_where(const nt *p) { return nt_where(nt_gt(p[0], nt_const(0.1)), nt_square(p[0]), nt_muls(p[0], 3)); }
static nt f_reduce(const nt *p)
{
    nt x = p[0];
    return nt_concat(3, (nt[]){nt_sum(x, 5, 1), nt_amax(x, 5, 1), nt_mean(x, 5, 1)}, 1);
}
static nt f_move(const nt *p)
{
    nt x = p[0];   /* [2][3][4] */
    nt a = nt_permute(x, (int[]){2, 0, 1});
    nt b = nt_reshape(nt_flip(x, 5), 3, (int64_t[]){4, 2, 3});
    nt c = nt_slice(nt_pad(x, (int64_t[]){1, 0, 2}, (int64_t[]){0, 1, 0}), (int64_t[]){1, 1, 0}, (int64_t[]){3, 4, 4});
    nt d = nt_expand(nt_reshape(nt_sum(x, 1, 1), 3, (int64_t[]){4, 3, 1}), 3, (int64_t[]){4, 3, 2});
    return nt_concat(4, (nt[]){a, b, nt_permute(c, (int[]){2, 0, 1}), nt_transpose(d, 1, 2)}, 0);   /* each [4][2][3] */
}
static nt f_gather(const nt *p)
{
    const int32_t ix[7] = {3, 0, 5, 5, 1, 0, 2};
    nt I = nt_input(NT_I32, 1, (int64_t[]){7}, ix);
    nt g = nt_gather(p[0], I);
    return nt_concat(2, (nt[]){g, nt_slice(nt_scatter_add(I, nt_mul(g, g), 7), (int64_t[]){0}, (int64_t[]){7})}, 0);
}
static nt f_slicedyn(const nt *p)   /* [2][3][4]: a [1][2][2] window at runtime offsets, and one of x squared */
{
    nt o = nt_input(NT_I32, 1, (int64_t[]){3}, (int32_t[]){1, 1, 2}), o2 = nt_input(NT_I32, 1, (int64_t[]){3}, (int32_t[]){0, 0, 1});
    nt a = nt_slice_dyn(p[0], o, (int64_t[]){1, 2, 2}), b = nt_slice_dyn(nt_square(p[0]), o2, (int64_t[]){2, 3, 2});
    return nt_concat(2, (nt[]){nt_reshape(a, 1, (int64_t[]){4}), nt_reshape(b, 1, (int64_t[]){12})}, 0);
}
static nt f_matmul(const nt *p) { return nt_matmul(p[0], p[1]); }   /* [2][1][3][4] x [3][4][2]: batch broadcast */
static nt f_conv1(const nt *p) { return nt_conv(p[0], p[1], (int[]){2}, (int[]){1}, (int[]){2}, 2); }
static nt f_conv2(const nt *p) { return nt_conv(p[0], p[1], (int[]){1, 2}, (int[]){1, 1}, nullptr, 1); }
static nt f_conv3(const nt *p) { return nt_relu(nt_conv(p[0], p[1], nullptr, (int[]){1, 1, 1}, nullptr, 1)); }
static nt f_conv3s(const nt *p) { return nt_conv(p[0], p[1], (int[]){1, 2, 2}, (int[]){1, 0, 1}, nullptr, 1); }   /* lower.c s2d_x, conv_phase */
/* a conv over a concat whose first channel needs no gradient (grad.c dg_cat: the data gradient over the other 5 only) */
static nt f_convcat(const nt *p)
{
    nt c = nt_concat(3, (nt[]){nt_rand(5, (int64_t[]){1, 1, 3, 4, 3}, 7), p[0], p[1]}, 1);
    return nt_conv(c, p[2], nullptr, (int[]){1, 1, 1}, nullptr, 1);
}
static nt f_dwconv(const nt *p) { return nt_conv(p[0], p[1], nullptr, (int[]){1, 1, 1}, nullptr, 3); }   /* depthwise (lower.c conv_depthwise) */
static nt f_ce(const nt *p)
{
    const int32_t lab[4] = {2, 0, 1, 2};
    return nt_cross_entropy(p[0], nt_input(NT_I32, 1, (int64_t[]){4}, lab));
}
static nt f_norms(const nt *p)
{
    nt ln = nt_layer_norm(p[0], p[1], p[2], 1e-5);                                   /* [2][3][4] over 4 */
    nt gn = nt_group_norm(nt_reshape(p[0], 3, (int64_t[]){2, 4, 3}), 2, p[1], p[2], 1e-5);   /* 4 channels in 2 groups */
    return nt_concat(2, (nt[]){nt_reshape(ln, 1, (int64_t[]){24}), nt_reshape(gn, 1, (int64_t[]){24})}, 0);
}
static nt f_attn(const nt *p) { return nt_attention(p[0], p[1], p[2], nullptr); }
static nt f_grid(const nt *p)   /* vol [1][2][3][4][5], grid [1][6][3] scaled past the edges */
{
    nt g = nt_muls(p[1], 1.2);
    return nt_concat(3, (nt[]){nt_grid_sample(p[0], g, 1, NT_PAD_ZEROS), nt_grid_sample(p[0], g, 0, NT_PAD_ZEROS),
                               nt_grid_sample(p[0], g, 0, NT_PAD_BORDER)}, 2);
}
static nt f_compass(const nt *p)   /* x [1][2][1 + 6][4], radii [2][2], angles [2][2][2]: a 1 x 2 x 3 grid after one prefix token */
{
    float c[18];
    nt_rope_grid_coords(c, 1, 2, 3);
    return nt_rope_compass(p[0], nt_muls(p[1], 3), p[2], c, 6, 1);
}
static nt f_softmax(const nt *p) { return nt_concat(2, (nt[]){nt_softmax(p[0], 0), nt_log_softmax(p[0], 1)}, 1); }
static nt f_mse(const nt *p) { return nt_reshape(nt_mse(p[0], p[1]), 1, (int64_t[]){1}); }

static nt flat(nt x) { return nt_reshape(x, 1, (int64_t[]){-1}); }
static nt f_unfold(const nt *p)   /* [1][2][4][5] */
{
    nt u = nt_unfold(p[0], (int[]){2, 3}, (int[]){2, 1}, (int[]){1, 1}, (int[]){1, 2});
    nt c = nt_fold(nt_unfold(p[0], (int[]){3, 2}, nullptr, (int[]){1, 0}, nullptr), (int64_t[]){4, 5}, (int[]){3, 2}, nullptr, (int[]){1, 0}, nullptr);
    return nt_concat(2, (nt[]){flat(u), flat(nt_square(c))}, 0);
}
static nt f_pool(const nt *p)   /* [1][2][4][5][3] */
{
    nt m = nt_max_pool(p[0], (int[]){2, 2, 2}, nullptr, nullptr);
    nt m2 = nt_max_pool(p[0], (int[]){3, 2, 2}, (int[]){1, 2, 1}, (int[]){1, 0, 1});
    nt a = nt_avg_pool(p[0], (int[]){2, 3, 2}, (int[]){2, 1, 1}, (int[]){0, 1, 1});
    return nt_concat(3, (nt[]){flat(m), flat(m2), flat(a)}, 0);
}
static nt f_upsample(const nt *p)   /* [1][2][2][3][2] */
{
    nt n = nt_upsample_nearest(p[0], (int[]){2, 1, 3});
    nt l = nt_upsample_linear(p[0], (int64_t[]){3, 5, 4}, 0);
    nt c = nt_upsample_linear(p[0], (int64_t[]){4, 2, 3}, 1);
    nt d = nt_upsample_linear(p[0], (int64_t[]){4, 6, 4}, 0);   /* (2x on every axis: lib/ops.c up2) */
    return nt_concat(4, (nt[]){flat(nt_square(n)), flat(nt_square(l)), flat(nt_square(c)), flat(nt_square(d))}, 0);
}
static nt f_shuffle(const nt *p)   /* [1][8][2][3][2] */
{
    nt s = nt_pixel_shuffle(p[0], (int[]){2, 2, 2});
    return nt_concat(2, (nt[]){flat(s), flat(nt_pixel_unshuffle(nt_square(s), (int[]){2, 1, 2}))}, 0);
}
static nt f_setce(const nt *p)   /* [5][4] */
{
    const int32_t bits[5] = {1, 6, 15, 8, 5};
    nt A = nt_set_mask(nt_input(NT_I32, 1, (int64_t[]){5}, bits), 4);
    return nt_set_cross_entropy(p[0], A);
}
static nt f_dice(const nt *p)   /* [2][3][4]: p[0] logits, p[1] target */
{
    nt w = nt_cast(nt_gt(nt_rand(3, (int64_t[]){2, 3, 4}, 5), nt_const(0.3)), NT_F32);
    return nt_reshape(nt_dice_loss(nt_sigmoid(p[0]), nt_sigmoid(p[1]), w, 1e-3), 1, (int64_t[]){1});
}

static int test_grad(void)
{
    int bad = 0;
    bad |= check("unary", f_unary, 1, (const int64_t[][9]){S2(2, 3)}, 0);
    bad |= check("positive", f_positive, 1, (const int64_t[][9]){S2(2, 3)}, 1);
    bad |= check("binary", f_binary, 2, (const int64_t[][9]){S2(2, 3), S1(3)}, 0);
    bad |= check("where", f_where, 1, (const int64_t[][9]){S2(3, 3)}, 0);
    bad |= check("reduce", f_reduce, 1, (const int64_t[][9]){S3(2, 3, 4)}, 0);
    bad |= check("movement", f_move, 1, (const int64_t[][9]){S3(2, 3, 4)}, 0);
    bad |= check("gather", f_gather, 1, (const int64_t[][9]){S2(2, 3)}, 0);
    bad |= check("slice_dyn", f_slicedyn, 1, (const int64_t[][9]){S3(2, 3, 4)}, 0);
    bad |= check("matmul", f_matmul, 2, (const int64_t[][9]){S4(2, 1, 3, 4), S3(3, 4, 2)}, 0);
    bad |= check("linear", f_matmul, 2, (const int64_t[][9]){S4(2, 3, 2, 4), S2(4, 5)}, 0);   /* shared weights: grad.c folds the batch */
    bad |= check("conv1d", f_conv1, 2, (const int64_t[][9]){S3(2, 4, 9), S3(6, 2, 3)}, 0);
    bad |= check("conv2d", f_conv2, 2, (const int64_t[][9]){S4(1, 2, 5, 6), S4(3, 2, 3, 2)}, 0);
    bad |= check("conv3d", f_conv3, 2, (const int64_t[][9]){S5(1, 2, 4, 3, 4), S5(2, 2, 3, 3, 3)}, 0);
    bad |= check("conv3d_s", f_conv3s, 2, (const int64_t[][9]){S5(1, 2, 5, 6, 7), S5(3, 2, 3, 2, 3)}, 0);
    bad |= check("convcat", f_convcat, 3, (const int64_t[][9]){S5(1, 2, 3, 4, 3), S5(1, 3, 3, 4, 3), S5(4, 6, 3, 3, 3)}, 0);
    bad |= check("dwconv", f_dwconv, 2, (const int64_t[][9]){S5(2, 3, 4, 3, 4), S5(3, 1, 3, 3, 3)}, 0);
    bad |= check("cross_entropy", f_ce, 1, (const int64_t[][9]){S2(4, 3)}, 0);
    bad |= check("norms", f_norms, 3, (const int64_t[][9]){S3(2, 3, 4), S1(4), S1(4)}, 0);
    bad |= check("attention", f_attn, 3, (const int64_t[][9]){S3(2, 3, 4), S3(2, 5, 4), S3(2, 5, 2)}, 0);
    bad |= check("grid_sample", f_grid, 2, (const int64_t[][9]){S5(1, 2, 3, 4, 5), S3(1, 6, 3)}, 0);
    bad |= check("rope_compass", f_compass, 3, (const int64_t[][9]){S4(1, 2, 7, 4), S2(2, 2), S3(2, 2, 2)}, 0);
    bad |= check("softmax", f_softmax, 1, (const int64_t[][9]){S2(3, 4)}, 0);
    bad |= check("mse", f_mse, 2, (const int64_t[][9]){S2(3, 4), S2(3, 4)}, 0);
    bad |= check("unfold", f_unfold, 1, (const int64_t[][9]){S4(1, 2, 4, 5)}, 0);
    bad |= check("pool", f_pool, 1, (const int64_t[][9]){S5(1, 2, 4, 5, 3)}, 0);
    bad |= check("upsample", f_upsample, 1, (const int64_t[][9]){S5(1, 2, 2, 3, 2)}, 0);
    bad |= check("shuffle", f_shuffle, 1, (const int64_t[][9]){S5(1, 8, 2, 3, 2)}, 0);
    bad |= check("set_ce", f_setce, 1, (const int64_t[][9]){S2(5, 4)}, 0);
    bad |= check("dice", f_dice, 2, (const int64_t[][9]){S3(2, 3, 4), S3(2, 3, 4)}, 0);
    return bad;
}
NWC_TEST_F(grad, NWC_T_QUICK | NWC_T_PLAIN);   /* (inherently f32: finite differences of a function NWC_ACT rounds are its steps, 0) */

/* ---- every case above on a compiled backend against the reference: the values and every gradient ---- */
typedef struct { const char *name; build_fn f; int np; int64_t shapes[3][NT_MAXDIM + 1]; int positive; } jcase;
static const jcase cases[] = {
    {"unary", f_unary, 1, {S2(2, 3)}, 0},
    {"positive", f_positive, 1, {S2(2, 3)}, 1},
    {"binary", f_binary, 2, {S2(2, 3), S1(3)}, 0},
    {"where", f_where, 1, {S2(3, 3)}, 0},
    {"reduce", f_reduce, 1, {S3(2, 3, 4)}, 0},
    {"movement", f_move, 1, {S3(2, 3, 4)}, 0},
    {"gather", f_gather, 1, {S2(2, 3)}, 0},
    {"matmul", f_matmul, 2, {S4(2, 1, 3, 4), S3(3, 4, 2)}, 0},
    {"linear", f_matmul, 2, {S4(2, 3, 2, 4), S2(4, 5)}, 0},
    {"conv1d", f_conv1, 2, {S3(2, 4, 9), S3(6, 2, 3)}, 0},
    {"conv2d", f_conv2, 2, {S4(1, 2, 5, 6), S4(3, 2, 3, 2)}, 0},
    {"conv3d", f_conv3, 2, {S5(1, 2, 4, 3, 4), S5(2, 2, 3, 3, 3)}, 0},
    {"conv3d_s", f_conv3s, 2, {S5(1, 2, 5, 6, 7), S5(3, 2, 3, 2, 3)}, 0},
    {"convcat", f_convcat, 3, {S5(1, 2, 3, 4, 3), S5(1, 3, 3, 4, 3), S5(4, 6, 3, 3, 3)}, 0},
    {"dwconv", f_dwconv, 2, {S5(2, 3, 4, 3, 4), S5(3, 1, 3, 3, 3)}, 0},
    {"cross_entropy", f_ce, 1, {S2(4, 3)}, 0},
    {"norms", f_norms, 3, {S3(2, 3, 4), S1(4), S1(4)}, 0},
    {"attention", f_attn, 3, {S3(2, 3, 4), S3(2, 5, 4), S3(2, 5, 2)}, 0},
    {"grid_sample", f_grid, 2, {S5(1, 2, 3, 4, 5), S3(1, 6, 3)}, 0},
    {"rope_compass", f_compass, 3, {S4(1, 2, 7, 4), S2(2, 2), S3(2, 2, 2)}, 0},
    {"softmax", f_softmax, 1, {S2(3, 4)}, 0},
    {"mse", f_mse, 2, {S2(3, 4), S2(3, 4)}, 0},
    {"unfold", f_unfold, 1, {S4(1, 2, 4, 5)}, 0},
    {"pool", f_pool, 1, {S5(1, 2, 4, 5, 3)}, 0},
    {"upsample", f_upsample, 1, {S5(1, 2, 2, 3, 2)}, 0},
    {"shuffle", f_shuffle, 1, {S5(1, 8, 2, 3, 2)}, 0},
    {"set_ce", f_setce, 1, {S2(5, 4)}, 0},
    {"dice", f_dice, 2, {S3(2, 3, 4), S3(2, 3, 4)}, 0},
};

/* the case's outputs, loss and gradients, concatenated, on backend bk */
static int64_t run_case(const jcase *c, int bk, float *out, int64_t cap)
{
    nwc_set_backend(bk);
    nt p[8];
    for (int i = 0; i < c->np; i++) {
        p[i] = nt_param("p", (int)c->shapes[i][0], c->shapes[i] + 1);
        if (c->positive) nt_init_uniform(p[i], 0.5, 2.0, 7 + (uint64_t)i);
        else nt_init_uniform(p[i], -1.0, 1.0, 7 + (uint64_t)i);
    }
    nt_step_begin();
    nt y = c->f(p);
    if (nt_type(y) != NT_F32) y = nt_cast(y, NT_F32);
    nt loss = loss_of(c->f, p), g[8];
    nt_grad(loss, c->np, p, g);
    int64_t n = 0;
    nt all[10] = {y, loss};
    for (int i = 0; i < c->np; i++) all[2 + i] = g[i];
    for (int i = 0; i < c->np + 2; i++) {
        if (n + nt_numel(all[i]) > cap) nwc_fail("run_case: too many values");
        nt_out(all[i], out + n);
        n += nt_numel(all[i]);
    }
    nt_step_end();
    nt_free_all();
    return n;
}

static int jit_vs_ref(int bk)
{
    static float a[1 << 16], b[1 << 16];
    const int was = nwc_backend();
    int bad = 0;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        const int64_t n = run_case(&cases[i], BK_REF, a, 1 << 16), m = run_case(&cases[i], bk, b, 1 << 16);
        double worst = 0;
        int64_t at = 0;
        for (int64_t k = 0; k < n; k++) {
            const double e = fabs((double)a[k] - b[k]) / (1 + fabs((double)a[k]));
            if (!fp_le(e, worst)) worst = e, at = k;
        }
        /* (a conv whose input NWC_ACT stores MX runs, under NWC_GEMM=bf16 on an fp8-mma GPU, on the block-scaled mma with its weights
           rounded to e4m3 / e2m1 per 32 input channels (lower.c dconv_one dmx), which the reference keeps f32: conv3d 4.4e-2,
           conv3d_s 3.1e-2 under NWC_ACT=fp8, 5e-7 with NWC_NO_MXMMA=1) */
        const char *act = getenv("NWC_ACT"), *nm = getenv("NWC_NO_MXMMA");
        const int wq = bk == BK_GPU && !strncmp(cases[i].name, "conv", 4) && nwc_gemm_eps() > 0 && act && !(nm && strcmp(nm, "0")) &&
                       nwc_gpu_has(GPU_F8MMA) && (!strcmp(act, "fp8") || !strcmp(act, "mx4"));
        const double tol = fmax(fmax(2e-5, 4 * nwc_gemm_eps()), wq ? (!strcmp(act, "fp8") ? 0x1p-3 : 0x1p-1) : 0);
        const int ok = n == m && fp_le(worst, tol);   /* (NWC_GEMM=bf16, NWC_PREC auto: bf16 operands) */
        printf("  %-14s %s (%lld values, worst relative error %.1e at %lld: %.7g vs %.7g)\n", cases[i].name, ok ? "ok" : "FAIL",
               (long long)n, worst, (long long)at, b[at], a[at]);
        bad |= !ok;
    }
    nwc_set_backend(was);
    return bad;
}
static int test_jit_cpu(void) { return jit_vs_ref(BK_CPU); }
NWC_TEST_F(jit_cpu, NWC_T_QUICK);
static int test_jit_gpu(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) || n < 1) return printf("  no GPU\n"), NWC_SKIP;
    return jit_vs_ref(BK_GPU);
}
NWC_TEST_F(jit_gpu, NWC_T_QUICK);

/* the gradient of a maximum whose operand every kernel evaluates again (tanh(1.3 x + x), 1.3 x read by the loss too): the kernel of
   the maximum and the one that looks for the element equal to it must hold the same value, not one with the product rounded and one
   with it fused into the sum (lower.c amax_mat; nwc fuzz -c, seed 33089). Row by row against the reference */
static int test_amax_shared(void)
{
    enum { R = 64, C = 16 };
    static float g[2][R * C];
    const int was = nwc_backend();
    for (int b = 0; b < 2; b++) {
        nwc_set_backend(b ? was : BK_REF);
        nt x = nt_param("x", 2, (int64_t[]){R, C}), gx;
        nt_init_uniform(x, -.5, .5, 3);
        nt_step_begin();
        nt m = nt_muls(x, 1.2965829295328253), y = nt_tanh(nt_add(m, x));
        nt_grad(nt_add(nt_sum_all(nt_amax(y, 2u, 0)), nt_mean_all(nt_square(m))), 1, &x, &gx);
        nt_out(gx, g[b]);
        nt_step_end();
        nt_free_all();
    }
    nwc_set_backend(was);
    int off = 0;
    for (int r = 0; r < R; r++) {
        double e = 0;
        for (int c = 0; c < C; c++) e = fmax(e, fabs((double)g[0][r * C + c] - g[1][r * C + c]));
        off += !(e < 1e-4);
    }
    printf("  %d rows of %d off the reference\n", off, R);
    return off != 0;
}
NWC_TEST_F(amax_shared, NWC_T_QUICK | NWC_T_PLAIN);

/* NWC_WG_XSTORE (graph.c nwc_wg_xexpr): a bf16 weight gradient of more than 32 output channels whose x is an expression (a norm's and
   an activation's) reads it stored once in bf16: the gradients against those with x staged from the expression (=0) */
extern int nwc_wg_xexpr_n;
static int test_wg_xexpr(void)
{
    if (nwc_backend() != BK_GPU) return printf("  no GPU\n"), NWC_SKIP;
    enum { C = 48, S = 32 };
    const int64_t xs[5] = {1, C, S, S, S}, ws[5] = {C, C, 3, 3, 3}, nx = (int64_t)C * S * S * S, nw = C * C * 27;
    const char *ev[4] = {"NWC_GEMM", "NWC_PREC", "NWC_WG_XSTORE", "NWC_ACT"};
    char *old[4];
    for (int i = 0; i < 4; i++) { const char *e = getenv(ev[i]); old[i] = e ? strdup(e) : nullptr; }
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "off", 1), unsetenv("NWC_ACT");
    float *x = malloc(sizeof *x * nx), *w = malloc(sizeof *w * nw), *g[2][2];
    for (int64_t i = 0; i < nx; i++) x[i] = (float)((i * 37 % 1023) - 511) / 512;
    for (int64_t i = 0; i < nw; i++) w[i] = (float)((i * 13 % 127) - 63) / 512;
    int bad = 0;
    for (int pass = 0; pass < 2; pass++) {
        if (pass) unsetenv("NWC_WG_XSTORE");
        else setenv("NWC_WG_XSTORE", "0", 1);
        for (int k = 0; k < 2; k++) g[pass][k] = malloc(sizeof(float) * (size_t)nw);
        nt W = nt_param("w", 5, ws), V = nt_param("v", 5, ws);
        nt_param_set(W, w), nt_param_set(V, w);
        nwc_wg_xexpr_n = 0;
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), gr[2];
        nt h = nt_silu(nt_group_norm(nt_conv(X, W, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1), 8, nullptr, nullptr, 1e-5));
        nt o = nt_conv(h, V, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);
        nt_grad(nt_sum_all(nt_square(o)), 2, (nt[]){W, V}, gr);
        for (int k = 0; k < 2; k++) nt_out(gr[k], g[pass][k]);
        nt_step_end();
        nt_free_all();
        if (pass ? nwc_wg_xexpr_n < 1 : nwc_wg_xexpr_n) printf("  pass %d: the rule fired %d times FAIL\n", pass, nwc_wg_xexpr_n), bad = 1;
    }
    for (int k = 0; k < 2; k++) {
        double m = 0, d = 0;
        for (int64_t i = 0; i < nw; i++) m = fmax(m, fabs((double)g[0][k][i])), d = fmax(d, fabs((double)g[1][k][i] - g[0][k][i]));
        printf("  %s: max |g| %.3g, off the staged one %.3g of it\n", k ? "second conv" : "first conv", m, d / (m + 1e-30));
        bad |= !(m > 0) || !(d <= 1e-6 * m);
        free(g[0][k]), free(g[1][k]);
    }
    for (int i = 0; i < 4; i++) old[i] ? setenv(ev[i], old[i], 1) : unsetenv(ev[i]), free(old[i]);
    free(x), free(w);
    return bad;
}
NWC_TEST_F(wg_xexpr, NWC_T_QUICK | NWC_T_PLAIN);

/* nt_detach: d/dx sum(x detach(x) + detach(x)^2) is x (the detached factors are constants), on the reference and the backend */
static int test_detach(void)
{
    const int was = nwc_backend();
    int bad = 0;
    for (int b = 0; b < 2; b++) {
        nwc_set_backend(b ? was : BK_REF);
        nt x = nt_param("x", 1, (int64_t[]){5});
        nt_init_uniform(x, -1, 1, 3);
        float xv[5], gv[5], yv[5];
        nt_param_get(x, xv);
        nt_step_begin();
        nt d = nt_detach(x), g;
        nt y = nt_add(nt_mul(x, d), nt_square(d));
        nt_grad(nt_sum_all(y), 1, &x, &g);
        nt_out(g, gv), nt_out(y, yv);
        nt_step_end();
        for (int i = 0; i < 5; i++) bad |= fabsf(gv[i] - xv[i]) > 1e-6f || fabsf(yv[i] - 2 * xv[i] * xv[i]) > 1e-6f;
        nt_free_all();
    }
    nwc_set_backend(was);
    printf("  %s\n", bad ? "FAIL" : "ok");
    return bad;
}
NWC_TEST_F(detach, NWC_T_QUICK);

/* nt_slice_dyn on the backend: the window and x's gradient against nt_slice's at three offsets, and one program for all of
   them (the offsets are data) */
static int test_slice_dyn(void)
{
    enum { D = 5, H = 6, W = 7 };
    const int64_t sh[4] = {2, D, H, W}, win[4] = {2, 3, 2, 4};
    static const int32_t offs[3][4] = {{0, 1, 3, 2}, {0, 2, 0, 3}, {0, 0, 4, 0}};
    nt x = nt_param("x", 4, sh);
    nt_init_uniform(x, -1, 1, 5);
    int bad = 0;
    for (int k = 0; k < 3; k++) {
        float y[48], g[2 * D * H * W], yr[48], gr[2 * D * H * W];
        for (int pass = 0; pass < 2; pass++) {
            const int p0 = nwc_jit_get_stats().programs;
            nt_step_begin();
            int64_t lo[4], hi[4];
            for (int d = 0; d < 4; d++) lo[d] = offs[k][d], hi[d] = offs[k][d] + win[d];
            nt w = pass ? nt_slice(x, lo, hi) : nt_slice_dyn(x, nt_input(NT_I32, 1, (int64_t[]){4}, offs[k]), win), gx;
            nt_grad(nt_sum_all(nt_mul(nt_square(w), nt_rand(4, win, 3))), 1, &x, &gx);
            nt_out(w, pass ? yr : y), nt_out(gx, pass ? gr : g);
            nt_step_end();
            if (!pass && k && nwc_jit_get_stats().programs != p0) printf("  offsets %d: a new program\n", k), bad = 1;
        }
        double e = 0;
        for (int i = 0; i < 48; i++) e = fmax(e, fabs((double)y[i] - yr[i]));
        for (int i = 0; i < 2 * D * H * W; i++) e = fmax(e, fabs((double)g[i] - gr[i]));
        if (e > 1e-6) printf("  offsets %d %d %d: max difference %.3g\n", offs[k][1], offs[k][2], offs[k][3], e), bad = 1;
    }
    nt_free_all();
    printf("  %s\n", bad ? "FAIL" : "ok");
    return bad;
}
NWC_TEST_F(slice_dyn, NWC_T_QUICK);

/* nt_upsample_linear's 2x (lib/ops.c up2: shifted reads of the nearest upsampling) against the interpolation matmuls
   (NWC_UP_FUSE=0): values and the input's gradient, odd and even extents, an extent of 1 */
static int test_upsample2x(void)
{
    static const int64_t sh[3][5] = {{1, 2, 3, 4, 5}, {2, 1, 1, 6, 2}, {1, 3, 5, 1, 3}};
    int bad = 0;
    for (int c = 0; c < 3; c++) {
        const int64_t n = sh[c][0] * sh[c][1] * sh[c][2] * sh[c][3] * sh[c][4], no = n * 8;
        float *x = malloc(sizeof *x * (size_t)n), *y[2], *g[2];
        for (int64_t i = 0; i < n; i++) x[i] = (float)((i * 37 % 23) - 11) / 8;
        for (int pass = 0; pass < 2; pass++) {
            y[pass] = malloc(sizeof(float) * (size_t)no), g[pass] = malloc(sizeof(float) * (size_t)n);
            setenv("NWC_UP_FUSE", pass ? "0" : "1", 1);   /* (1: up2, 0: the matmuls) */
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, sh[c], x), gx;
            nt u = nt_upsample_linear(X, (int64_t[]){2 * sh[c][2], 2 * sh[c][3], 2 * sh[c][4]}, 0);
            nt_grad(nt_sum_all(nt_mul(nt_square(u), nt_rand(5, (int64_t[]){sh[c][0], sh[c][1], 2 * sh[c][2], 2 * sh[c][3], 2 * sh[c][4]}, 7))), 1, &X, &gx);
            nt_out(u, y[pass]), nt_out(gx, g[pass]);
            nt_step_end();
            nt_free_all();
        }
        double e = 0;
        for (int64_t i = 0; i < no; i++) e = fmax(e, fabs((double)y[0][i] - y[1][i]));
        for (int64_t i = 0; i < n; i++) e = fmax(e, fabs((double)g[0][i] - g[1][i]));
        printf("  %lldx%lldx%lld: max difference %.3g\n", (long long)sh[c][2], (long long)sh[c][3], (long long)sh[c][4], e);
        bad |= !(e < 1e-5);
        free(x), free(y[0]), free(y[1]), free(g[0]), free(g[1]);
    }
    unsetenv("NWC_UP_FUSE");
    return bad;
}
NWC_TEST_F(upsample2x, NWC_T_QUICK | NWC_T_PLAIN);

/* mega2's decoder join, concat(up2(h), skip) into a 3^3 conv: up2's nearest expands fused into their reader (lower.c up2_exp,
   the default) against each axis stage stored (NWC_UP_MAT=1) - the same values and gradients, bit for bit (f32: a stored f32
   stage is the value its reader would compute); its live bytes printed */
static int test_up2_unstored(void)
{
    const int64_t hs[5] = {1, 4, 3, 4, 5}, ss[5] = {1, 2, 6, 8, 10}, ws[5] = {3, 6, 3, 3, 3};
    const int64_t nh = 240, ns = 960, nw = 486, ny = 3 * 480;
    float *h = malloc(sizeof *h * nh), *sk = malloc(sizeof *sk * ns), *w = malloc(sizeof *w * nw), *y[2], *g[2][3];
    for (int64_t i = 0; i < nh; i++) h[i] = (float)((i * 37 % 23) - 11) / 8;
    for (int64_t i = 0; i < ns; i++) sk[i] = (float)((i * 29 % 31) - 15) / 16;
    for (int64_t i = 0; i < nw; i++) w[i] = (float)((i * 13 % 17) - 8) / 32;
    double live[2] = {0};
    int bad = 0;
    for (int pass = 0; pass < 2; pass++) {
        setenv("NWC_UP_MAT", pass ? "1" : "0", 1);
        y[pass] = malloc(sizeof(float) * ny);
        g[pass][0] = malloc(sizeof(float) * nh), g[pass][1] = malloc(sizeof(float) * ns), g[pass][2] = malloc(sizeof(float) * nw);
        nt W = nt_param("w", 5, ws);
        nt_param_set(W, w);
        nt_step_begin();
        nt H = nt_input(NT_F32, 5, hs, h), S = nt_input(NT_F32, 5, ss, sk), gr[3];
        nt c = nt_concat(2, (nt[]){nt_upsample_linear(nt_silu(H), (int64_t[]){6, 8, 10}, 0), S}, 1);
        nt o = nt_conv(c, W, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);
        nt_grad(nt_sum_all(nt_square(o)), 3, (nt[]){H, S, W}, gr);
        nt_out(o, y[pass]), nt_out(gr[0], g[pass][0]), nt_out(gr[1], g[pass][1]), nt_out(gr[2], g[pass][2]);
        nt_step_end();
        live[pass] = (double)nt_mem_last().live;
        nt_free_all();
    }
    unsetenv("NWC_UP_MAT");
    bad |= memcmp(y[0], y[1], sizeof(float) * ny) != 0;
    const int64_t gn[3] = {nh, ns, nw};
    double e = 0;
    for (int k = 0; k < 3; k++)
        for (int64_t i = 0; i < gn[k]; i++) e = fmax(e, fabs((double)g[0][k][i] - g[1][k][i]) / (fabs((double)g[1][k][i]) + 1e-3));
    printf("  values %s, gradients max rel difference %.3g, live %.0f -> %.0f B\n", bad ? "differ" : "equal", e, live[1], live[0]);
    bad |= !(e < 1e-5);   /* (the bytes: the GPU's plan, mega2 dry; the CPU's convs are not the direct ones) */
    for (int p = 0; p < 2; p++) free(y[p]), free(g[p][0]), free(g[p][1]), free(g[p][2]);
    free(h), free(sk), free(w);
    return bad;
}
NWC_TEST_F(up2_unstored, NWC_T_QUICK | NWC_T_PLAIN);

/* NWC_DG_STORE=fp8|mx4 (grad.c dg_store): a concat part's conv data gradient stored e4m3 / e2m1 (NWC_DG_MIN=1: at any size)
   against f32 - the upsampled part's gradient (through up2's backward) within the format's rounding, the skip's and the
   weights' too (the same data gradient feeds nothing else) */
static int test_dg_store(void)
{
    const int64_t hs[5] = {1, 32, 3, 4, 4}, ss[5] = {1, 32, 6, 8, 8}, ws[5] = {8, 64, 3, 3, 3};
    const int64_t nh = 32 * 48, ns = 32 * 384, nw = 8 * 64 * 27;
    float *h = malloc(sizeof *h * nh), *sk = malloc(sizeof *sk * ns), *w = malloc(sizeof *w * nw), *g[3][3];
    for (int64_t i = 0; i < nh; i++) h[i] = (float)((i * 37 % 23) - 11) / 8;
    for (int64_t i = 0; i < ns; i++) sk[i] = (float)((i * 29 % 31) - 15) / 16;
    for (int64_t i = 0; i < nw; i++) w[i] = (float)((i * 13 % 17) - 8) / 32;
    static const char *const fm[3] = {"", "fp8", "mx4"};
    const int64_t gn[3] = {nh, ns, nw};
    setenv("NWC_DG_MIN", "1", 1), setenv("NWC_DG_SPLIT", "1", 1);   /* (the parts' own data gradients: mega2's at P256 and up) */
    for (int pass = 0; pass < 3; pass++) {
        setenv("NWC_DG_STORE", fm[pass], 1);
        for (int k = 0; k < 3; k++) g[pass][k] = malloc(sizeof(float) * (size_t)gn[k]);
        nt W = nt_param("w", 5, ws);
        nt_param_set(W, w);
        nt_step_begin();
        nt H = nt_input(NT_F32, 5, hs, h), S = nt_input(NT_F32, 5, ss, sk), gr[3];
        nt c = nt_concat(2, (nt[]){nt_upsample_linear(H, (int64_t[]){6, 8, 8}, 0), S}, 1);
        nt o = nt_conv(c, W, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);
        nt_grad(nt_sum_all(nt_square(o)), 3, (nt[]){H, S, W}, gr);
        for (int k = 0; k < 3; k++) nt_out(gr[k], g[pass][k]);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_DG_STORE"), unsetenv("NWC_DG_MIN"), unsetenv("NWC_DG_SPLIT");
    int bad = 0;
    for (int pass = 1; pass < 3; pass++) {
        double e[3] = {0};
        for (int k = 0; k < 3; k++) {
            double m = 0, d = 0;
            for (int64_t i = 0; i < gn[k]; i++) m = fmax(m, fabs((double)g[0][k][i])), d = fmax(d, fabs((double)g[pass][k][i] - g[0][k][i]));
            e[k] = d / (m + 1e-30);
        }
        /* (the h gradient sums 8 rounded values a coarse voxel: e4m3's 2^-4 and e2m1's 2^-1 relative to the block's largest) */
        const double tol = pass == 1 ? 0.07 : 0.5;
        printf("  %s: max error / max |g|: h %.3g, skip %.3g, w %.3g\n", fm[pass], e[0], e[1], e[2]);
        bad |= !(e[0] < tol) || !(e[1] < 1e-6) || !(e[2] < 1e-6) || !(e[0] > 0);
    }
    for (int p = 0; p < 3; p++) free(g[p][0]), free(g[p][1]), free(g[p][2]);
    free(h), free(sk), free(w);
    return bad;
}
NWC_TEST_F(dg_store, NWC_T_QUICK | NWC_T_PLAIN);

/* NWC_WG_GSTORE (graph.c nwc_wg_gexpr): a bf16 weight gradient whose g is an expression of two maps (a norm's and an activation's
   backward over the next conv's data gradient) reads it stored once in bf16: the gradients against those with g staged from the
   expression (=1), without storage sites and with them (NWC_PREC=auto, as the cube net trains) */
extern int nwc_wg_gexpr_n;
static int test_wg_gexpr(void)
{
    if (nwc_backend() != BK_GPU) return printf("  no GPU\n"), NWC_SKIP;
    const char *gm = getenv("NWC_GEMM");
    char *gm0 = gm ? strdup(gm) : nullptr;
    setenv("NWC_GEMM", "bf16", 1);
    enum { C = 32, S = 64 };
    const int64_t ws[5] = {C, C, 3, 3, 3}, nx = (int64_t)C * S * S * S, nw = C * C * 27;
    float *x = malloc(sizeof *x * nx), *w = malloc(sizeof *w * nw), *g[2][2];
    for (int64_t i = 0; i < nx; i++) x[i] = (float)((i * 37 % 1023) - 511) / 512;
    for (int64_t i = 0; i < nw; i++) w[i] = (float)((i * 13 % 127) - 63) / 512;
    const char *pr = getenv("NWC_PREC"), *gs = getenv("NWC_WG_GSTORE");
    char *pr0 = pr ? strdup(pr) : nullptr, *gs0 = gs ? strdup(gs) : nullptr;
    int bad = 0;
    for (int run = 0; run < 4; run++) {   /* (the last two: 8 input channels in the first conv) */
        const int prec = run & 1, few = run > 1;
        const int64_t ci = few ? 8 : C, xs[5] = {1, ci, S, S, S}, wf[5] = {C, ci, 3, 3, 3}, n0[2] = {C * ci * 27, nw};
        setenv("NWC_PREC", prec ? "auto" : "off", 1);
        for (int pass = 0; pass < 2; pass++) {
            if (pass) unsetenv("NWC_WG_GSTORE");
            else setenv("NWC_WG_GSTORE", "1", 1);
            for (int k = 0; k < 2; k++) g[pass][k] = malloc(sizeof(float) * (size_t)nw);
            nt W = nt_param("w", 5, wf), V = nt_param("v", 5, ws);
            nt_param_set(W, w), nt_param_set(V, w);
            nwc_wg_gexpr_n = 0;
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, xs, x), gr[2];
            nt h = nt_silu(nt_group_norm(nt_conv(X, W, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1), 8, nullptr, nullptr, 1e-5));
            nt o = nt_conv(h, V, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);
            nt_grad(nt_sum_all(nt_square(o)), 2, (nt[]){W, V}, gr);
            for (int k = 0; k < 2; k++) nt_out(gr[k], g[pass][k]);
            nt_step_end();
            nt_free_all();
            if (pass ? nwc_wg_gexpr_n < 2 : nwc_wg_gexpr_n) printf("  prec %d, %d channels, pass %d: the rule fired %d times FAIL\n", prec, (int)ci, pass, nwc_wg_gexpr_n), bad = 1;   /* (each conv; more where the graph is built again, NWC_GRAPHOPT) */
        }
        for (int k = 0; k < 2; k++) {
            double m = 0, d = 0;
            for (int64_t i = 0; i < n0[k]; i++) m = fmax(m, fabs((double)g[0][k][i])), d = fmax(d, fabs((double)g[1][k][i] - g[0][k][i]));
            printf("  %d channels, %s, %s: max |g| %.3g, off the staged one %.3g of it\n", (int)ci, prec ? "sites" : "no sites", k ? "second conv" : "first conv", m, d / (m + 1e-30));
            bad |= !(m > 0) || !(d <= 1e-6 * m);
            free(g[0][k]), free(g[1][k]);
        }
    }
    pr0 ? setenv("NWC_PREC", pr0, 1) : unsetenv("NWC_PREC"), gs0 ? setenv("NWC_WG_GSTORE", gs0, 1) : unsetenv("NWC_WG_GSTORE");
    gm0 ? setenv("NWC_GEMM", gm0, 1) : unsetenv("NWC_GEMM");
    free(pr0), free(gs0), free(gm0), free(x), free(w);
    return bad;
}
NWC_TEST_F(wg_gexpr, NWC_T_QUICK | NWC_T_PLAIN);

/* NWC_SLAB_GSTORE=fp8|mx4 (grad.c slab_gstore): h upsampled per z-slab (mega2's dec0_slab: a slice of h's planes each, up2,
   a conv), each slab's gradient of h stored in the format before the slabs' are summed - against f32, h's gradient within the
   format's rounding, the weights' unchanged; a slice of a view (up2's shifts) not stored */
static int count_pq(const nt_node *t, const nt_node **seen, int *ns, int d)   /* (stored nodes a pad reads, below t) */
{
    if (d > 40) return 0;
    for (int i = 0; i < *ns; i++)
        if (seen[i] == t) return 0;
    if (*ns < 64) seen[(*ns)++] = t;
    int n = t->op == OP_PAD && t->in[0]->op == OP_QUANT;
    for (int k = 0; k < t->nin; k++) n += count_pq(t->in[k], seen, ns, d + 1);
    return n;
}
static int test_slab_gstore(void)
{
    const int64_t hs[5] = {1, 32, 4, 4, 4}, ws[5] = {8, 32, 3, 3, 3}, nh = 32 * 64, nw = 8 * 32 * 27;
    float *h = malloc(sizeof *h * nh), *w = malloc(sizeof *w * nw), *g[3][2];
    for (int64_t i = 0; i < nh; i++) h[i] = (float)((i * 37 % 23) - 11) / 8;
    for (int64_t i = 0; i < nw; i++) w[i] = (float)((i * 13 % 17) - 8) / 32;
    static const char *const fm[3] = {"0", "fp8", "mx4"};
    const int64_t gn[2] = {nh, nw};
    int nq[3] = {0}, bad = 0;
    setenv("NWC_DG_MIN", "1", 1);
    for (int pass = 0; pass < 3; pass++) {
        setenv("NWC_SLAB_GSTORE", fm[pass], 1);
        for (int k = 0; k < 2; k++) g[pass][k] = malloc(sizeof(float) * (size_t)gn[k]);
        nt W = nt_param("w", 5, ws);
        nt_param_set(W, w);
        nt_step_begin();
        nt H = nt_input(NT_F32, 5, hs, h), A = nt_silu(H), gr[2], loss = nullptr;   /* (a computed tensor sliced: not an input) */
        for (int a = 0; a < 4; a += 2) {   /* (two slabs of 2 coarse planes, 4 fine) */
            nt s = nt_slice(A, (int64_t[]){0, 0, a, 0, 0}, (int64_t[]){1, 32, a + 2, 4, 4});
            nt o = nt_conv(nt_upsample_linear(s, (int64_t[]){4, 8, 8}, 0), W, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);
            nt l = nt_sum_all(nt_square(o));
            loss = loss ? nt_add(loss, l) : l;
        }
        nt_grad(loss, 2, (nt[]){H, W}, gr);
        const nt_node *seen[64];
        int ns = 0;
        nq[pass] = count_pq(gr[0], seen, &ns, 0);
        for (int k = 0; k < 2; k++) nt_out(gr[k], g[pass][k]);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_SLAB_GSTORE"), unsetenv("NWC_DG_MIN");
    for (int pass = 1; pass < 3; pass++) {
        double e[2] = {0};
        for (int k = 0; k < 2; k++) {
            double m = 0, d = 0;
            for (int64_t i = 0; i < gn[k]; i++) m = fmax(m, fabs((double)g[0][k][i])), d = fmax(d, fabs((double)g[pass][k][i] - g[0][k][i]));
            e[k] = d / (m + 1e-30);
        }
        const double tol = pass == 1 ? 0.07 : 0.5;
        printf("  %s: %d slab gradients stored (f32 %d); max error / max |g|: h %.3g, w %.3g\n", fm[pass], nq[pass], nq[0], e[0], e[1]);
        bad |= !(e[0] < tol) || !(e[1] < 1e-6) || !(e[0] > 0) || nq[pass] != 2;
    }
    bad |= nq[0] != 0;
    for (int p = 0; p < 3; p++) free(g[p][0]), free(g[p][1]);
    free(h), free(w);
    return bad;
}
NWC_TEST_F(slab_gstore, NWC_T_QUICK | NWC_T_PLAIN);

/* NWC_STAGE_PART=1 (grad.c stage_part) under NWC_ACT=mx4: mega2's decoder join, concat(up2(h), silu(skip)) of stored tensors
   into a 3^3 conv, stored by part (the 32-channel upsample alone) against the whole concat stored - the same output and data
   gradients bit for bit (a stored part rounded again in the staging is itself), the weights' gradient within mx4's rounding (it
   reads the skip unrounded); and with NWC_STAGE_PART_WG=1 a weight gradient per part (grad.c), the same data gradients */
static int nwgs(const nt_node *t, int d)
{
    if (t->op == OP_CONV_BWD_WEIGHT) return 1;
    int n = 0;
    for (int i = 0; d > 0 && i < t->nin; i++) n += nwgs(t->in[i], d - 1);
    return n;
}
static int test_stage_part(void)
{
    const int64_t hs[5] = {1, 32, 3, 4, 4}, ss[5] = {1, 16, 6, 8, 8}, ws[5] = {8, 48, 3, 3, 3};
    const int64_t nh = 32 * 48, ns = 16 * 384, nw = 8 * 48 * 27, ny = 8 * 384;
    float *h = malloc(sizeof *h * nh), *sk = malloc(sizeof *sk * ns), *w = malloc(sizeof *w * nw), *y[3], *g[3][3];
    for (int64_t i = 0; i < nh; i++) h[i] = (float)((i * 37 % 23) - 11) / 8;
    for (int64_t i = 0; i < ns; i++) sk[i] = (float)((i * 29 % 31) - 15) / 16;
    for (int64_t i = 0; i < nw; i++) w[i] = (float)((i * 13 % 17) - 8) / 32;
    const int64_t gn[3] = {nh, ns, nw};
    const int gpu = nwc_backend() == BK_GPU;   /* (bf16 GEMMs: the staged rounding on the block-scaled mma, lower.c cat_blocks) */
    setenv("NWC_ACT", "mx4", 1);
    if (gpu) setenv("NWC_GEMM", "bf16", 1);
    int bad = 0, parts = 0, wgp = 0;
    for (int pass = 0; pass < 3; pass++) {
        setenv("NWC_STAGE_PART", pass ? "1" : "0", 1);
        setenv("NWC_STAGE_PART_WG", pass == 2 ? "1" : "0", 1);
        y[pass] = malloc(sizeof(float) * ny);
        for (int k = 0; k < 3; k++) g[pass][k] = malloc(sizeof(float) * (size_t)gn[k]);
        nt W = nt_param("w", 5, ws);
        nt_param_set(W, w);
        nt_step_begin();
        nt H = nt_input(NT_F32, 5, hs, h), S = nt_input(NT_F32, 5, ss, sk), gr[3];
        nt c = nt_concat(2, (nt[]){nt_upsample_linear(nwc_act_quant(H, 0), (int64_t[]){6, 8, 8}, 0), nt_silu(nwc_act_quant(S, 0))}, 1);
        nt o = nt_conv(c, W, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);
        nt_grad(nt_sum_all(nt_square(o)), 3, (nt[]){H, S, W}, gr);
        if (pass == 1) parts = o->in[0]->op == OP_QUANT && o->in[0]->a[3] == 2;   /* (staged: stored by part) */
        if (pass == 2) wgp = nwgs(gr[2], 8);
        nt_out(o, y[pass]);
        for (int k = 0; k < 3; k++) nt_out(gr[k], g[pass][k]);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_ACT"), unsetenv("NWC_STAGE_PART"), unsetenv("NWC_STAGE_PART_WG");
    if (gpu) unsetenv("NWC_GEMM");
    double ey = 0, my = 0;
    for (int64_t i = 0; i < ny; i++) my = fmax(my, fabs((double)y[0][i])), ey = fmax(ey, fabs((double)y[1][i] - y[0][i]));
    bad |= !parts || !(ey <= (gpu ? 1e-5 * my : 0));   /* (the GPU's two kernels may sum in another order) */
    double e[3] = {0};
    for (int k = 0; k < 3; k++) {
        double m = 0, d = 0;
        for (int64_t i = 0; i < gn[k]; i++) m = fmax(m, fabs((double)g[0][k][i])), d = fmax(d, fabs((double)g[1][k][i] - g[0][k][i]));
        e[k] = d / (m + 1e-30);
    }
    printf("  stored by part %d, values %s; max difference / max |g|: h %.3g, skip %.3g, w %.3g\n", parts,
           memcmp(y[0], y[1], sizeof(float) * ny) ? "differ" : "equal", e[0], e[1], e[2]);
    bad |= !(e[0] <= (gpu ? 1e-5 : 0)) || !(e[1] <= (gpu ? 1e-5 : 0)) || !(e[2] < 0.1);
    double f[3] = {0};
    for (int k = 0; k < 3; k++) {
        double m = 0, d = 0;
        for (int64_t i = 0; i < gn[k]; i++) m = fmax(m, fabs((double)g[1][k][i])), d = fmax(d, fabs((double)g[2][k][i] - g[1][k][i]));
        f[k] = d / (m + 1e-30);
    }
    printf("  weight gradient by part: %d of them; against stored by part: h %.3g, skip %.3g, w %.3g\n", wgp, f[0], f[1], f[2]);
    bad |= wgp < 2 || !(f[0] <= (gpu ? 1e-5 : 0)) || !(f[1] <= (gpu ? 1e-5 : 0)) || !(f[2] < 0.1);
    for (int p = 0; p < 3; p++) free(y[p]), free(g[p][0]), free(g[p][1]), free(g[p][2]);
    free(h), free(sk), free(w);
    return bad;
}
NWC_TEST_F(stage_part, NWC_T_QUICK | NWC_T_PLAIN);

/* NWC_SR4=1 (prec.c apply): an activation site set e2m1 (NWC_PREC_SET "* 4....") rounds its forward store stochastically -
   a conv chain's output other than round-to-nearest's, as near f32's, the same every run */
static void sr4_run(float *out, const char *sf)
{
    enum { C = 32, D = 6, N = C * D * D * D };
    static float x[N];
    for (int i = 0; i < N; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    nt W = nt_param("w4", 5, (int64_t[]){C, C, 1, 1, 1}), V = nt_param("v4", 5, (int64_t[]){C, C, 1, 1, 1});
    nt_init_he(W, C, 3), nt_init_he(V, C, 4);
    if (sf) setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, x);
    nt h = nt_relu(nwc_act_store_out(nt_conv(X, W, nullptr, nullptr, nullptr, 1)));   /* (the site: the first conv's stored output) */
    nt y = nt_conv(nt_relu(nwc_act_store_out(nt_conv(h, V, nullptr, nullptr, nullptr, 1))), V, nullptr, nullptr, nullptr, 1);
    nt g[2];
    nt_grad(nt_sum_all(nt_square(y)), 2, (nt[]){W, V}, g);
    nt_out(y, out);
    nt_step_end();
    nt_free_all();
    unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1);
}
static int test_sr4_store(void)
{
    enum { N = 32 * 216 };
    static float a[N], b[N], c[N], f[N];
    char sf[] = "/tmp/nwc-sr4-XXXXXX";
    const int fd = mkstemp(sf);
    if (fd < 0 || write(fd, "* 4....\n", 8) != 8) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    nwc_jit_reset(), sr4_run(f, nullptr);
    nwc_jit_reset(), sr4_run(a, sf);
    setenv("NWC_SR4", "1", 1);
    nwc_jit_reset(), sr4_run(b, sf);
    nwc_jit_reset(), sr4_run(c, sf);
    unsetenv("NWC_SR4"), nwc_jit_reset();
    unlink(sf);
    int nd = 0;
    double mx = 0, ea = 0, eb = 0;
    for (int i = 0; i < N; i++) mx = fmax(mx, fabs(f[i])), nd += a[i] != b[i], ea = fmax(ea, fabs(a[i] - f[i])), eb = fmax(eb, fabs(b[i] - f[i]));
    printf("  %d of %d values other than nearest's; max error / max: nearest %.3g, stochastic %.3g; runs %s\n", nd, N, ea / mx, eb / mx,
           memcmp(b, c, sizeof b) ? "differ" : "equal");
    return !(nd > N / 20) || !(eb / mx < 0.5) || !(ea > 0) || memcmp(b, c, sizeof b) != 0;
}
NWC_TEST_F(sr4_store, NWC_T_QUICK | NWC_T_PLAIN);

/* nt_slice of a concat (graph.c slice_cat): inside one part, that part's slice (no OP_SLICE of the concat); across two parts,
   the concat sliced; the values the same either way, and a sum of pads whose terms overlap the slice not folded */
static int test_slice_cat(void)
{
    enum { A = 3, B = 5 };
    float a[2 * A * 4], b[2 * B * 4], y[3][2 * 3 * 4];
    for (int i = 0; i < 2 * A * 4; i++) a[i] = (float)i;
    for (int i = 0; i < 2 * B * 4; i++) b[i] = (float)(100 + i);
    nt_step_begin();
    nt X = nt_input(NT_F32, 3, (int64_t[]){2, A, 4}, a), Y = nt_input(NT_F32, 3, (int64_t[]){2, B, 4}, b);
    nt c = nt_concat(2, (nt[]){X, Y}, 1);
    nt in = nt_slice(c, (int64_t[]){0, A + 1, 0}, (int64_t[]){2, A + 4, 4}), across = nt_slice(c, (int64_t[]){0, A - 1, 0}, (int64_t[]){2, A + 2, 4});
    nt ov = nt_add(nt_pad(X, (int64_t[]){0, 0, 0}, (int64_t[]){0, B, 0}), nt_pad(Y, (int64_t[]){0, A, 0}, (int64_t[]){0, 0, 0}));
    nt ovs = nt_slice(nt_add(ov, nt_pad(X, (int64_t[]){0, B, 0}, (int64_t[]){0, 0, 0})), (int64_t[]){0, A + 1, 0}, (int64_t[]){2, A + 4, 4});
    const int bad0 = in->op == OP_SLICE && in->in[0] == c, bad1 = across->op != OP_SLICE, bad2 = ovs->op != OP_SLICE;
    nt_out(in, y[0]), nt_out(across, y[1]), nt_out(ovs, y[2]);
    nt_step_end();
    nt_free_all();
    int bad = bad0 | bad1 | bad2;
    for (int n = 0; n < 2; n++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 4; k++) {
                const int r = A + 1 + j, q = A - 1 + j;
                bad |= y[0][(n * 3 + j) * 4 + k] != b[(n * B + r - A) * 4 + k];
                bad |= y[1][(n * 3 + j) * 4 + k] != (q < A ? a[(n * A + q) * 4 + k] : b[(n * B + q - A) * 4 + k]);
                bad |= y[2][(n * 3 + j) * 4 + k] != b[(n * B + r - A) * 4 + k] + (r >= B ? a[(n * A + r - B) * 4 + k] : 0.0f);
            }
    printf("  folded %d, across kept %d, overlapping kept %d\n", !bad0, !bad1, !bad2);
    return bad;
}
NWC_TEST_F(slice_cat, NWC_T_QUICK | NWC_T_PLAIN);

/* nt_store_rows: a 9-channel tensor (a head's) stored e4m3 / e2m1 / bf16 a scale per 32 consecutive elements - each value within
   the format's rounding of its block's largest, its gradient straight through (the loss's backward reads the stored value) */
static int test_store_rows(void)
{
    const int64_t sh[5] = {1, 9, 2, 3, 32}, n = 9 * 2 * 3 * 32;
    float *x = malloc(sizeof *x * n), *y = malloc(sizeof *y * n), *g = malloc(sizeof *g * n);
    for (int64_t i = 0; i < n; i++) x[i] = (float)((i * 37 % 41) - 20) / 8 * (float)(1 + i / 32 % 5);
    static const int fm[3] = {NT_FMT_MX8, NT_FMT_MX4, NT_FMT_BF16};
    static const double tol[3] = {0x1p-4, 0x1p-1, 0x1p-8};
    int bad = 0;
    for (int f = 0; f < 3; f++) {
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, sh, x), s = nt_store_rows(X, fm[f], 0), gr;
        nt_grad(nt_sum_all(nt_muls(s, 3)), 1, &X, &gr);
        nt_out(s, y), nt_out(gr, g);
        nt_step_end();
        nt_free_all();
        double e = 0, eg = 0;
        for (int64_t b = 0; b < n; b += 32) {
            double m = 0;
            for (int j = 0; j < 32; j++) m = fmax(m, fabs((double)x[b + j]));
            for (int j = 0; j < 32; j++) e = fmax(e, fabs((double)y[b + j] - x[b + j]) / m), eg = fmax(eg, fabs(g[b + j] - 3.0));
        }
        printf("  fmt %d: max error / block max %.3g (tol %.3g), gradient %.3g\n", fm[f], e, tol[f], eg);
        bad |= !(e <= tol[f]) || (f < 2 && !(e > 0)) || eg != 0;   /* (bf16 holds these values exactly) */
    }
    free(x), free(y), free(g);
    return bad;
}
NWC_TEST_F(store_rows, NWC_T_QUICK | NWC_T_PLAIN);

/* a norm's backward sums over a row-major [batch][channels][z][y][x] (emit.c nwc_cu_chred: a block an output, NWC_CHRED_ND=1 a
   block all of them): two sums in one kernel against double, both ways, and the same bits when run again */
static int test_chred_row(void)
{
    enum { B = 8, C = 16, N = 5 * 32 * 32, T = B * C };
    const int64_t sh[] = {B, C, 5, 32, 32};
    float *x = malloc(sizeof(float) * T * N), *g = malloc(sizeof(float) * T * N), y[2][2][2][T];
    uint32_t r = 7;
    for (int i = 0; i < T * N; i++) {
        r = r * 1664525u + 1013904223u, x[i] = (float)(r >> 8) / 8388608.f - 1;
        r = r * 1664525u + 1013904223u, g[i] = (float)(r >> 8) / 8388608.f - .5f;
    }
    const char *was = getenv("NWC_CHRED_ND");
    char keep[16] = "";
    if (was) snprintf(keep, sizeof keep, "%s", was);
    for (int m = 0; m < 2; m++) {
        setenv("NWC_CHRED_ND", m ? "2" : "1", 1);
        for (int k = 0; k < 2; k++) {
            nt_free_all();
            nt_step_begin();
            nt a = nt_input(NT_F32, 5, sh, x), b = nt_input(NT_F32, 5, sh, g);
            nt_out(nt_sum(b, 7u << 2, 0), y[m][k][0]), nt_out(nt_sum(nt_mul(a, b), 7u << 2, 0), y[m][k][1]);
            nt_step_end();
        }
    }
    if (was) setenv("NWC_CHRED_ND", keep, 1);
    else unsetenv("NWC_CHRED_ND");
    double e[2] = {0};
    for (int t = 0; t < T; t++) {
        double s[2] = {0}, n[2] = {0};
        for (int i = t * N; i < (t + 1) * N; i++) s[0] += g[i], n[0] += fabs(g[i]), s[1] += (double)x[i] * g[i], n[1] += fabs((double)x[i] * g[i]);
        for (int m = 0; m < 2; m++)
            for (int q = 0; q < 2; q++) e[m] = fmax(e[m], fabs(y[m][0][q][t] - s[q]) / n[q]);
    }
    const int same = !memcmp(y[0][0], y[0][1], sizeof y[0][0]) && !memcmp(y[1][0], y[1][1], sizeof y[1][0]);
    /* a concat's group sums (a group norm after a skip): each part read under a clamp (chred_run); groups of 4 channels, the parts of 16 */
    enum { G = 8 };
    float q[B][G];
    const int64_t gs[] = {B, G, 2 * C / G * N};
    nt_free_all();
    nt_step_begin();
    nt_out(nt_sum(nt_reshape(nt_concat(2, (nt[]){nt_input(NT_F32, 5, sh, x), nt_input(NT_F32, 5, sh, g)}, 1), 3, gs), 1u << 2, 0), q[0]);
    nt_step_end();
    double ec = 0;
    for (int b = 0; b < B; b++)
        for (int k = 0; k < G; k++) {
            const float *w = (k < G / 2 ? x : g) + (int64_t)(b * C + k % (G / 2) * (2 * C / G)) * N;
            double s = 0, n = 0;
            for (int i = 0; i < 2 * C / G * N; i++) s += w[i], n += fabs(w[i]);
            ec = fmax(ec, fabs(q[b][k] - s) / n);
        }
    printf("  a concat's group sums: max error %.2g\n", ec);
    e[0] = fmax(e[0], ec);
    printf("  max error over the terms' size: a block all outputs %.2g, a block an output %.2g; again: %s\n", e[0], e[1], same ? "equal" : "differ");
    free(x), free(g);
    return !(e[0] < 1e-6 && e[1] < 1e-6 && same);
}
NWC_TEST_F(chred_row, NWC_T_QUICK | NWC_T_PLAIN);

/* a conv that cuts its input into patches (kernel = stride, no pad): its data gradient as a 1^3 conv onto the patch's places
   (graph.c dgrad_shuffled) against the direct one and the reference's; patches of unequal sides; an input a voxel too long for
   them keeps the direct one, 0 where no patch reads */
static int test_dgrad_patch(void)
{
    enum { MX = 2 * 6 * 8 * 9 * 12, MW = 5 * 6 * 2 * 3 * 4 };
    static const int K[3][3] = {{2, 2, 2}, {1, 2, 2}, {2, 3, 4}};
    static float x[MX], w[MW], r[MX], g[3][MX];
    for (int i = 0; i < MX; i++) x[i] = (float)(i * 37 % 41 - 20) / 16, r[i] = (float)(i * 13 % 29 - 14) / 8;
    for (int i = 0; i < MW; i++) w[i] = (float)(i * 29 % 31 - 15) / 16;
    const char *was = getenv("NWC_DGRAD_PATCH");
    char keep[16] = "";
    if (was) snprintf(keep, sizeof keep, "%s", was);
    const int bk = nwc_backend();
    int bad = 0;
    for (int c = 0; c < 4; c++) {
        const int *k = K[c % 3], odd = c == 3;
        const int64_t xs[5] = {2, 6, 8, 6, 8 + odd}, ws[5] = {5, 6, k[0], k[1], k[2]}, ys[5] = {2, 5, xs[2] / k[0], xs[3] / k[1], xs[4] / k[2]};
        for (int m = 0; m < 3; m++) {
            nwc_set_backend(m ? bk : BK_REF);
            setenv("NWC_DGRAD_PATCH", m == 2 ? "1" : "0", 1);
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, xs, x), W = nt_input(NT_F32, 5, ws, w), R = nt_input(NT_F32, 5, ys, r), d;
            nt_grad(nt_sum_all(nt_mul(nt_conv(X, W, k, nullptr, nullptr, 1), R)), 1, &X, &d);
            nt_out(d, g[m]);
            nt_step_end();
            nt_free_all();
        }
        const int64_t n = 2 * 6 * 8 * 6 * (8 + odd);
        double e[3] = {0}, mx = 0;
        for (int64_t i = 0; i < n; i++) {
            mx = fmax(mx, fabs(g[0][i]));
            for (int m = 1; m < 3; m++) { const double v = fabs((double)g[m][i] - g[0][i]); e[m] = v <= e[m] ? e[m] : v; }
        }
        printf("  %dx%dx%d%s: against the reference, direct %.1e, as a 1^3 conv %.1e\n", k[0], k[1], k[2], odd ? ", a voxel over" : "", e[1] / mx, e[2] / mx);
        bad |= !(e[1] <= 1e-5 * mx && e[2] <= 1e-5 * mx) || mx == 0;
    }
    nwc_set_backend(bk);
    if (was) setenv("NWC_DGRAD_PATCH", keep, 1);
    else unsetenv("NWC_DGRAD_PATCH");
    return bad;
}
NWC_TEST_F(dgrad_patch, NWC_T_QUICK | NWC_T_PLAIN);
