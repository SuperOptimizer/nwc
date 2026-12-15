/* GroupNorm variants against the formulas of ufsm src/nn_l0norm.cu (gn_const_fill_k, gn_ema_k, ws_fwd_k) and nn_lp.h (slab), reference interpreter. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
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
   against autodiff's, on each backend (the GPU's too: megadv M3's training with it on the GPU was off by +6.8 % rec while the
   CPU agreed to 1e-8, coord job 434), a small volume and one whose sums split over blocks: x, g and b's gradients */
extern int nwc_norm_bwd_last;
static int test_norm_bwd(void)
{
    const int bk = nwc_backend();
    int bad = 0, ng = 0;
    cudaGetDeviceCount(&ng);
    for (int sz = 0; sz < 2; sz++) {
        const int64_t N = sz ? 1 : 2, C = sz ? 16 : 6, D = sz ? 24 : 5, HW = sz ? 24 * 24 : 7, T = N * C * D * HW;
        float *xs = malloc(sizeof *xs * (size_t)T), *ws = malloc(sizeof *ws * (size_t)T), gv[16], bv[16];
        float *o[2] = {malloc(sizeof(float) * (size_t)(T + 2 * C)), malloc(sizeof(float) * (size_t)(T + 2 * C))};
        for (int64_t i = 0; i < T; i++)
            xs[i] = (float)((i * 7) % 13) * 0.3f - 1.1f + (float)(i % 5) * 2.f + (float)((i / (D * HW)) % 3), ws[i] = (float)((i * 5) % 11) * 0.1f - 0.4f;
        for (int c = 0; c < C; c++) gv[c] = 0.5f + 0.1f * (float)c, bv[c] = 0.2f * (float)c - 0.3f;
        for (int b = 0; b < 3; b++) {
            if (b == 2 && (bk != BK_GPU || ng < 1)) continue;
            if (b == 0 && sz) continue;   /* (the reference interpreter: the small one) */
            nwc_set_backend(b == 2 ? BK_GPU : b ? BK_CPU : BK_REF);
            for (int grp = 0; grp < 2; grp++) {
                int hit = 0;
                for (int on = 0; on < 2; on++) {
                    nwc_norm_bwd_last = 0;
                    if (on) setenv("NWC_NORM_BWD", "1", 1);
                    const int64_t xsh[4] = {N, C, D, HW}, cs[1] = {C};
                    nt G = nt_param("g", 1, cs), B = nt_param("b", 1, cs);
                    nt_param_set(G, gv), nt_param_set(B, bv);
                    nt_step_begin();
                    nt X = nt_input(NT_F32, 4, xsh, xs), W = nt_input(NT_F32, 4, xsh, ws), d[3];
                    nt y = nt_group_norm(X, grp ? (int)C : 2, G, B, 1e-5);
                    nt_grad(nt_sum_all(nt_mul(nt_square(y), W)), 3, (nt[]){X, G, B}, d);
                    nt_out(d[0], o[on]), nt_out(d[1], o[on] + T), nt_out(d[2], o[on] + T + C);
                    if (on) hit = nwc_norm_bwd_last;
                    nt_step_end();
                    nt_free_all();
                    unsetenv("NWC_NORM_BWD");
                }
                double e = 0, mx = 0;
                int64_t at = 0;
                for (int64_t i = 0; i < T + 2 * C; i++) {
                    mx = fmax(mx, fabs(o[0][i]));
                    if (fabs((double)o[1][i] - o[0][i]) > e) e = fabs((double)o[1][i] - o[0][i]), at = i;
                }
                printf("  %s %lldx%lldx%lldx%lld groups %s: closed form (%d) against autodiff %.1e (worst at %lld: %g against %g)\n",
                       b == 2 ? "gpu" : b ? "cpu" : "ref", (long long)N, (long long)C, (long long)D, (long long)HW, grp ? "= channels" : "2",
                       hit, e / mx, (long long)at, (double)o[1][at], (double)o[0][at]);
                bad |= ck("closed-form norm gradient", e <= (b == 2 ? 1e-4 : 1e-5) * mx && hit == 1);
            }
        }
        free(xs), free(ws), free(o[0]), free(o[1]);
    }
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(norm_bwd, NWC_T_QUICK);

/* NWC_NORM_BWD as megadv's decoder stage uses it (a concat, then cbl twice: a conv with a bias, InstanceNorm with g and b,
   LeakyReLU), with NWC_ACT bf16 (megadv train's) and NWC_STORE_BF16 (its default): each arm, the closed form's and autodiff's,
   against autodiff in f32 on the CPU; the closed form no further off than autodiff (x, both w, g and b's gradients; the conv
   bias's is zero, the norm cancels it) */
static nt nbc_cbl(nt x, nt w, nt cb, nt g, nt b, int C)   /* (megadv cbl) */
{
    const int64_t c5[5] = {1, C, 1, 1, 1};
    nt y = nt_conv(x, w, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);
    y = nt_add(y, nt_expand(nt_reshape(cb, 5, c5), 5, y->shape));
    y = nt_group_norm(y, C, g, b, 1e-5);
    return nt_max(y, nt_muls(y, 0.01));
}
static int nbc_run(int gpu, int on, int act, int sb, float *o, const float *xs, const float *ws, const float *wv, const float *gv,
                   const float *bv, const float *cb, int N, int CI, int C, int S)
{
    nwc_set_backend(gpu ? BK_GPU : BK_CPU);
    nwc_norm_bwd_last = 0;
    if (on) setenv("NWC_NORM_BWD", "1", 1);
    if (act) setenv("NWC_ACT", "bf16", 1);
    if (sb) setenv("NWC_STORE_BF16", "0.000001", 1);
    const int64_t xsh[5] = {N, CI, S, S, S}, ysh[5] = {N, C, S, S, S}, w1s[5] = {C, 2 * CI, 3, 3, 3}, w2s[5] = {C, C, 3, 3, 3}, cs[1] = {C};
    const int64_t TX = (int64_t)N * CI * S * S * S, TW1 = (int64_t)C * 2 * CI * 27, TW2 = (int64_t)C * C * 27;
    nt W1 = nt_param("w1", 5, w1s), W2 = nt_param("w2", 5, w2s), Cb = nt_param("cb", 1, cs), G = nt_param("g", 1, cs), B = nt_param("b", 1, cs);
    nt G2 = nt_param("g2", 1, cs), B2 = nt_param("b2", 1, cs);
    nt_param_set(W1, wv), nt_param_set(W2, wv + TW1), nt_param_set(Cb, cb), nt_param_set(G, gv), nt_param_set(B, bv), nt_param_set(G2, bv),
        nt_param_set(B2, gv);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, xsh, xs), W = nt_input(NT_F32, 5, ysh, ws), d[5];
    nt h = nt_concat(2, (nt[]){X, nt_muls(nt_square(X), 0.5)}, 1);
    nt y = nbc_cbl(nbc_cbl(h, W1, Cb, G, B, C), W2, Cb, G2, B2, C);
    nt_grad(nt_sum_all(nt_mul(nt_square(y), W)), 5, (nt[]){X, W1, W2, G, B}, d);
    nt_out(d[0], o), nt_out(d[1], o + TX), nt_out(d[2], o + TX + TW1), nt_out(d[3], o + TX + TW1 + TW2), nt_out(d[4], o + TX + TW1 + TW2 + C);
    const int hit = nwc_norm_bwd_last;
    nt_step_end();
    nt_free_all();
    unsetenv("NWC_NORM_BWD"), unsetenv("NWC_ACT"), unsetenv("NWC_STORE_BF16");
    return hit;
}
static int test_norm_bwd_conv(void)
{
    const int bk = nwc_backend();
    int bad = 0, ng = 0;
    cudaGetDeviceCount(&ng);
    const int N = 1, CI = 16, C = 32, S = getenv("NBW_S") ? atoi(getenv("NBW_S")) : 16, TX = N * CI * S * S * S, TY = N * C * S * S * S,
              TW1 = C * 2 * CI * 27, TW2 = C * C * 27, TT = TX + TW1 + TW2 + 2 * C;
    float *xs = malloc(sizeof(float) * (size_t)TX), *ws = malloc(sizeof(float) * (size_t)TY), *wv = malloc(sizeof(float) * (size_t)(TW1 + TW2)), gv[32],
          bv[32], cb[32];
    float *ref = malloc(sizeof(float) * (size_t)TT), *o[2] = {malloc(sizeof(float) * (size_t)TT), malloc(sizeof(float) * (size_t)TT)};
    for (int i = 0; i < TX; i++) xs[i] = (float)((i * 7) % 13) * 0.15f - 0.9f + (float)(i % 5) * 0.4f;
    for (int i = 0; i < TY; i++) ws[i] = (float)((i * 5) % 11) * 0.1f - 0.4f;
    for (int i = 0; i < TW1 + TW2; i++) wv[i] = (float)((i * 3) % 17) * 0.01f - 0.08f;
    for (int c = 0; c < C; c++) gv[c] = 0.5f + 0.05f * (float)c, bv[c] = 0.1f * (float)c - 0.3f, cb[c] = 0.05f * (float)c - 0.2f;
    nbc_run(S > 32, 0, 0, 0, ref, xs, ws, wv, gv, bv, cb, N, CI, C, S);   /* (NBW_S large: the GPU's f32 autodiff the reference) */
    const int part[6] = {0, TX, TX + TW1, TX + TW1 + TW2, TX + TW1 + TW2 + C, TT};
    const char *pn[5] = {"x", "w1", "w2", "g", "b"};
    for (int arm = 0; arm < 6; arm++) {
        const int gpu = arm >= 2, act = arm & 1, sb = arm >= 4;
        if ((gpu && (bk != BK_GPU || ng < 1)) || (!gpu && S > 32)) continue;
        int hit = 0;
        for (int on = 0; on < 2; on++) {
            const int h = nbc_run(gpu, on, act, sb, o[on], xs, ws, wv, gv, bv, cb, N, CI, C, S);
            if (on) hit = h;
        }
        for (int q = 0; q < 5; q++) {
            double e[2] = {0, 0}, mx = 0;
            for (int i = part[q]; i < part[q + 1]; i++) {
                mx = fmax(mx, fabs(ref[i]));
                for (int on = 0; on < 2; on++) e[on] = fmax(e[on], fabs((double)o[on][i] - ref[i]));
            }
            printf("  %s%s%s %s: closed form (%d) %.1e, autodiff %.1e off f32's (max %.3g)\n", gpu ? "gpu" : "cpu", act ? " act-bf16" : "",
                   sb ? " store-bf16" : "", pn[q], hit, e[1] / mx, e[0] / mx, mx);
            bad |= ck("closed-form norm gradient after a conv", e[1] <= fmax(2 * e[0], 1e-4 * mx) && hit >= 2);
        }
    }
    free(xs), free(ws), free(wv), free(ref), free(o[0]), free(o[1]);
    nwc_set_backend(bk);
    return bad;
}
NWC_TEST_F(norm_bwd_conv, NWC_T_QUICK);
