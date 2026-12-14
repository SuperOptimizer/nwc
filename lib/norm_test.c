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
   against autodiff's, on each backend: x, g and b's gradients */
extern int nwc_norm_bwd_last;
static int test_norm_bwd(void)
{
    const int bk = nwc_backend();
    enum { N = 2, C = 6, D = 5, HW = 7, T = N * C * D * HW };
    float xs[T], ws[T], gv[C], bv[C];
    for (int i = 0; i < T; i++) xs[i] = (float)((i * 7) % 13) * 0.3f - 1.1f + (float)(i % 5) * 2.f, ws[i] = (float)((i * 5) % 11) * 0.1f - 0.4f;
    for (int c = 0; c < C; c++) gv[c] = 0.5f + 0.1f * (float)c, bv[c] = 0.2f * (float)c - 0.3f;
    int bad = 0;
    for (int b = 0; b < 2; b++) {
        nwc_set_backend(b ? BK_CPU : BK_REF);
        for (int grp = 0; grp < 2; grp++) {
            float o[2][T + 2 * C];
            int hit = 0;
            for (int on = 0; on < 2; on++) {
                nwc_norm_bwd_last = 0;
                if (on) setenv("NWC_NORM_BWD", "1", 1);
                const int64_t xsh[4] = {N, C, D, HW}, cs[1] = {C};
                nt G = nt_param("g", 1, cs), B = nt_param("b", 1, cs);
                nt_param_set(G, gv), nt_param_set(B, bv);
                nt_step_begin();
                nt X = nt_input(NT_F32, 4, xsh, xs), W = nt_input(NT_F32, 4, xsh, ws), d[3];
                nt y = nt_group_norm(X, grp ? C : 2, G, B, 1e-5);
                nt_grad(nt_sum_all(nt_mul(nt_square(y), W)), 3, (nt[]){X, G, B}, d);
                nt_out(d[0], o[on]), nt_out(d[1], o[on] + T), nt_out(d[2], o[on] + T + C);
                if (on) hit = nwc_norm_bwd_last;
                nt_step_end();
                nt_free_all();
                unsetenv("NWC_NORM_BWD");
            }
            double e = 0, mx = 0;
            for (int i = 0; i < T + 2 * C; i++) mx = fmax(mx, fabs(o[0][i])), e = fmax(e, fabs((double)o[1][i] - o[0][i]));
            printf("  %s groups %s: closed form (%d) against autodiff %.1e\n", b ? "cpu" : "ref", grp ? "= channels" : "2", hit, e / mx);
            bad |= ck("closed-form norm gradient", e <= 1e-5 * mx && hit == 1);
        }
    }
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(norm_bwd, NWC_T_QUICK);
