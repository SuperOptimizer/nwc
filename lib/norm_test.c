/* GroupNorm variants against the formulas of ufsm src/nn_l0norm.cu (gn_const_fill_k, gn_ema_k, ws_fwd_k) and nn_lp.h (slab), reference interpreter. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../src/jit.h"

static int ck(const char *what, int ok)
{
    if (!ok) printf("  FAIL %s\n", what);
    return !ok;
}

static int test_norm(void)
{
    const int bk = nwc_backend();
    nwc_set_backend(BK_REF);
    int bad = 0;
    enum { N = 2, C = 4, D = 4, HW = 3, G = 2, T = N * C * D * HW };
    float xs[T];
    for (int i = 0; i < T; i++) xs[i] = (float)((i * 7) % 13) * 0.3f - 1.1f;
    nt_step_begin();
    nt x = nt_input(NT_F32, 4, (int64_t[]){N, C, D, HW}, xs);
    float y[T], ga[T];
    const float eps = 1e-5f;
    /* none: identity; frozen: (x - m) / sqrt(v + eps) per group */
    nt_read(nt_group_norm_frozen(x, G, nullptr, nullptr, nullptr, nullptr, eps), y);
    double d = 0;
    for (int i = 0; i < T; i++) d += fabs(y[i] - xs[i]);
    bad |= ck("none is identity", d < 1e-6);
    const float mu[G] = {0.5f, -0.2f}, va[G] = {2, 0.7f};
    nt_read(nt_group_norm_frozen(x, G, nullptr, nullptr, nt_input(NT_F32, 1, (int64_t[]){G}, mu), nt_input(NT_F32, 1, (int64_t[]){G}, va), eps), y);
    d = 0;
    for (int i = 0; i < T; i++) {
        const int gr = (i / (D * HW)) % C / (C / G);
        d += fabs(y[i] - (xs[i] - mu[gr]) / sqrtf(va[gr] + eps));
    }
    bad |= ck("frozen", d < 1e-5);
    /* one slab = GroupNorm; slab of 2 planes against a direct computation */
    nt_read(nt_group_norm(nt_reshape(x, 3, (int64_t[]){N, C, D * HW}), G, nullptr, nullptr, eps), ga);
    nt_read(nt_group_norm_slab(x, G, D, nullptr, nullptr, eps), y);
    d = 0;
    for (int i = 0; i < T; i++) d += fabs(y[i] - ga[i]);
    bad |= ck("slab == gn when one slab", d < 1e-5);
    nt_read(nt_group_norm_slab(x, G, 2, nullptr, nullptr, eps), y);
    d = 0;
    for (int n = 0; n < N; n++)
        for (int g = 0; g < G; g++)
            for (int s = 0; s < D / 2; s++) {
                double sm = 0, sq = 0;
                int cnt = 0;
                for (int c = g * 2; c < g * 2 + 2; c++)
                    for (int z = 2 * s; z < 2 * s + 2; z++)
                        for (int h = 0; h < HW; h++) {
                            const double v = xs[((n * C + c) * D + z) * HW + h];
                            sm += v, sq += v * v, cnt++;
                        }
                const double m = sm / cnt, r = 1 / sqrt(sq / cnt - m * m + eps);
                for (int c = g * 2; c < g * 2 + 2; c++)
                    for (int z = 2 * s; z < 2 * s + 2; z++)
                        for (int h = 0; h < HW; h++) {
                            const int i = ((n * C + c) * D + z) * HW + h;
                            d += fabs(y[i] - (xs[i] - m) * r);
                        }
            }
    bad |= ck("slab sz 2", d < 1e-4);
    /* weight standardisation: w [3][2][2], gain per channel */
    const float w[12] = {1, 2, 3, 4, -1, 0, 2, 5, 0.5f, 0.5f, 0.5f, 2}, gn[3] = {1, 0.5f, 2};
    float wh[12];
    nt_read(nt_weight_std(nt_input(NT_F32, 3, (int64_t[]){3, 2, 2}, w), nt_input(NT_F32, 1, (int64_t[]){3}, gn), 1e-5), wh);
    d = 0;
    for (int o = 0; o < 3; o++) {
        double m = 0, v = 0;
        for (int i = 0; i < 4; i++) m += w[o * 4 + i] / 4;
        for (int i = 0; i < 4; i++) v += (w[o * 4 + i] - m) * (w[o * 4 + i] - m) / 4;
        for (int i = 0; i < 4; i++) d += fabs(wh[o * 4 + i] - gn[o] * (w[o * 4 + i] - m) / (sqrt(v) * 2 + 1e-5));
    }
    bad |= ck("weight std", d < 1e-5);
    nt_step_end();
    /* ema: two steps; running = (1 - mom) run + mom pooled batch statistics (gn_ema_k) */
    nt rm = nt_state("rm", 1, (int64_t[]){G}), rv = nt_state("rv", 1, (int64_t[]){G});
    const float one[G] = {1, 1};
    nt_param_set(rv, one);
    const double mom = 0.25;
    double em[G] = {0, 0}, ev[G] = {1, 1};
    for (int it = 0; it < 2; it++) {
        nt_step_begin();
        nt xi = nt_input(NT_F32, 4, (int64_t[]){N, C, D, HW}, xs);
        nt_out(nt_group_norm_ema(xi, G, nullptr, nullptr, rm, rv, mom, eps), y);
        nt_step_end();
        for (int g = 0; g < G; g++) {
            double sm = 0, smm = 0, sv = 0;
            for (int n = 0; n < N; n++) {
                double s = 0, q = 0;
                for (int c = g * 2; c < g * 2 + 2; c++)
                    for (int k = 0; k < D * HW; k++) {
                        const double v = xs[(n * C + c) * D * HW + k];
                        s += v, q += v * v;
                    }
                const double m = s / (2 * D * HW), var = q / (2 * D * HW) - m * m;
                sm += m, smm += m * m, sv += var;
            }
            const double m = sm / N, v = sv / N + smm / N - m * m;
            em[g] = (1 - mom) * em[g] + mom * m, ev[g] = (1 - mom) * ev[g] + mom * v;
        }
    }
    float gm[G], gv[G];
    nt_param_get(rm, gm);
    nt_param_get(rv, gv);
    bad |= ck("ema", fabs(gm[0] - em[0]) < 1e-5 && fabs(gm[1] - em[1]) < 1e-5 && fabs(gv[0] - ev[0]) < 1e-5 && fabs(gv[1] - ev[1]) < 1e-5);
    nt_free_all();
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(norm, NWC_T_QUICK);

/* NWC_NORM_BWD: GroupNorm's gradient in closed form (grad.c NWC_MUL_NORM; groups = channels with g and b, NWC_ADD_NORMAFF)
   against autodiff's, on each backend: x, g and b's gradients, relative to their largest; a few shapes up to a 192^3-like
   reduction (an instance norm's 2^21 voxels a channel: the CPU only, f32 sums in either order) */
extern int nwc_norm_bwd_last;
static int norm_bwd_case(int bk, int64_t N, int64_t C, int64_t D, int64_t HW, int groups, double tol)
{
    const int64_t T = N * C * D * HW;
    float *xs = malloc(sizeof(float) * (size_t)T), *ws = malloc(sizeof(float) * (size_t)T), *gv = malloc(sizeof(float) * (size_t)C), *bv = malloc(sizeof(float) * (size_t)C);
    float *o[2] = {malloc(sizeof(float) * (size_t)(T + 2 * C)), malloc(sizeof(float) * (size_t)(T + 2 * C))};
    for (int64_t i = 0; i < T; i++) xs[i] = (float)((i * 7) % 13) * 0.3f - 1.1f + (float)(i % 5) * 2.f, ws[i] = (float)((i * 5) % 11) * 0.1f - 0.4f;
    for (int64_t c = 0; c < C; c++) gv[c] = 0.5f + 0.1f * (float)c, bv[c] = 0.2f * (float)c - 0.3f;
    nwc_set_backend(bk);
    int hit = 0;
    for (int on = 0; on < 2; on++) {
        nwc_norm_bwd_last = 0;
        setenv("NWC_NORM_BWD", on ? "1" : "0", 1);
        const int64_t xsh[4] = {N, C, D, HW}, cs[1] = {C};
        nt G = nt_param("g", 1, cs), B = nt_param("b", 1, cs);
        nt_param_set(G, gv), nt_param_set(B, bv);
        nt_step_begin();
        nt X = nt_input(NT_F32, 4, xsh, xs), W = nt_input(NT_F32, 4, xsh, ws), d[3];
        nt y = nt_group_norm(X, groups, G, B, 1e-5);
        nt_grad(nt_sum_all(nt_mul(nt_square(y), W)), 3, (nt[]){X, G, B}, d);
        nt_out(d[0], o[on]), nt_out(d[1], o[on] + T), nt_out(d[2], o[on] + T + C);
        if (on) hit = nwc_norm_bwd_last;
        nt_step_end();
        nt_free_all();
        unsetenv("NWC_NORM_BWD");
    }
    double e[3] = {0}, mx[3] = {0};   /* (x, g, b: each against its own largest) */
    for (int64_t i = 0; i < T + 2 * C; i++) {
        const int w = i < T ? 0 : i < T + C ? 1 : 2;
        mx[w] = fmax(mx[w], fabs(o[0][i])), e[w] = fmax(e[w], fabs((double)o[1][i] - o[0][i]));
    }
    const double r = fmax(e[0] / mx[0], fmax(e[1] / mx[1], e[2] / mx[2]));
    printf("  %s %lldx%lldx%lldx%lld groups %d: closed form (%d) against autodiff %.1e (x %.1e, g %.1e, b %.1e)\n", bk == BK_REF ? "ref" : bk == BK_CPU ? "cpu" : "gpu",
           (long long)N, (long long)C, (long long)D, (long long)HW, groups, hit, r, e[0] / mx[0], e[1] / mx[1], e[2] / mx[2]);
    free(xs), free(ws), free(gv), free(bv), free(o[0]), free(o[1]);
    return ck("closed-form norm gradient", r <= tol && hit == 1);
}
static int test_norm_bwd(void)
{
    const int bk = nwc_backend();
    int bad = 0;
    for (int b = 0; b < 2; b++)
        for (int grp = 0; grp < 2; grp++) bad |= norm_bwd_case(b ? BK_CPU : BK_REF, 2, 6, 5, 7, grp ? 6 : 2, 1e-5);
    bad |= norm_bwd_case(BK_CPU, 1, 32, 24, 24 * 24, 32, 1e-4);     /* (an instance norm at 24^3, 32 channels) */
    bad |= norm_bwd_case(BK_CPU, 2, 16, 16, 64 * 64, 4, 1e-4);      /* (4 groups of 4 channels, 2^18 values a group) */
    bad |= norm_bwd_case(BK_CPU, 1, 2, 128, 128 * 128, 2, 1e-3);    /* (2^21 voxels a channel: 192^3-like sums) */
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(norm_bwd, NWC_T_QUICK);

/* a per-channel constant (a conv's bias) before an instance norm: the norm reads x alone (nn.c chan_const_off), so the constant's
   gradient is zero, and x, g and b's equal NWC_GN_BIAS=1's (the sum autodiff takes, about 0) */
static int norm_bias_case(int bk)
{
    enum { N = 2, C = 4, D = 6, HW = 35, T = N * C * D * HW };
    float *xs = malloc(sizeof(float) * T), *ws = malloc(sizeof(float) * T), q[C], gv[C], bv[C], *o[2];
    for (int i = 0; i < T; i++) xs[i] = (float)((i * 7) % 13) * 0.3f - 1.1f + (float)(i % 5) * 2.f, ws[i] = (float)((i * 5) % 11) * 0.1f - 0.4f;
    for (int c = 0; c < C; c++) q[c] = 3.f * (float)c - 4.f, gv[c] = 0.5f + 0.1f * (float)c, bv[c] = 0.2f * (float)c - 0.3f;
    nwc_set_backend(bk);
    for (int on = 0; on < 2; on++) {
        o[on] = malloc(sizeof(float) * (2 * T + 3 * C));
        setenv("NWC_GN_BIAS", on ? "0" : "1", 1);
        const int64_t xsh[4] = {N, C, D, HW}, cs[1] = {C};
        nt Q = nt_param("q", 1, cs), G = nt_param("g", 1, cs), B = nt_param("b", 1, cs);
        nt_param_set(Q, q), nt_param_set(G, gv), nt_param_set(B, bv);
        nt_step_begin();
        nt X = nt_input(NT_F32, 4, xsh, xs), W = nt_input(NT_F32, 4, xsh, ws), d[4];
        nt y = nt_group_norm(nt_add(X, nt_reshape(Q, 4, (int64_t[]){1, C, 1, 1})), C, G, B, 1e-5);
        nt_grad(nt_sum_all(nt_mul(nt_square(y), W)), 4, (nt[]){X, G, B, Q}, d);
        nt_out(y, o[on]), nt_out(d[0], o[on] + T), nt_out(d[1], o[on] + 2 * T), nt_out(d[2], o[on] + 2 * T + C), nt_out(d[3], o[on] + 2 * T + 2 * C);
        nt_step_end();
        nt_free_all();
        unsetenv("NWC_GN_BIAS");
    }
    double e = 0, mx = 0, q0 = 0, q1 = 0;   /* (y and x, g, b's gradients against the largest; q's gradient: 0, against the sum's) */
    for (int i = 0; i < 2 * T + 2 * C; i++) mx = fmax(mx, fabs(o[0][i])), e = fmax(e, fabs((double)o[1][i] - o[0][i]));
    for (int c = 0; c < C; c++) q0 = fmax(q0, fabs(o[0][2 * T + 2 * C + c])), q1 = fmax(q1, fabs(o[1][2 * T + 2 * C + c]));
    printf("  %s: y and gradients against the sum's %.1e; the constant's gradient %g (the sum's %.1e)\n", bk == BK_REF ? "ref" : "cpu", e / mx, q1, q0);
    free(xs), free(ws), free(o[0]), free(o[1]);
    return ck("per-channel constant before an instance norm", e / mx <= 1e-5 && q1 == 0 && q0 <= 1e-3 * mx);
}
static int test_norm_bias(void)
{
    const int bk = nwc_backend();
    int bad = norm_bias_case(BK_REF) | norm_bias_case(BK_CPU);
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(norm_bias, NWC_T_QUICK);
