/* Training end to end on the reference: a small MLP learns two interleaved spirals; AdamW and SGD against hand-computed steps. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../src/nwc.h"
#include "../third_party/ultra/fp.h"

enum { NPTS = 256, HID = 32 };

static void spirals(float *x, int32_t *y)
{
    for (int i = 0; i < NPTS; i++) {
        const int c = i & 1;
        const double r = (double)(i / 2) / (NPTS / 2) * 4 + 0.3, a = r * 1.6 + c * 3.14159265358979;
        x[2 * i] = (float)(r * cos(a) / 4), x[2 * i + 1] = (float)(r * sin(a) / 4), y[i] = c;
    }
}

/* returns the final accuracy (and the first and last loss) after `steps` full-batch steps */
double nwc_train_spirals(int kind, int steps, double lr, double *loss0, double *loss1)
{
    float x[2 * NPTS];
    int32_t y[NPTS];
    spirals(x, y);
    nt W1 = nt_param("W1", 2, (int64_t[]){2, HID}), b1 = nt_param("b1", 1, (int64_t[]){HID});
    nt W2 = nt_param("W2", 2, (int64_t[]){HID, HID}), b2 = nt_param("b2", 1, (int64_t[]){HID});
    nt W3 = nt_param("W3", 2, (int64_t[]){HID, 2}), b3 = nt_param("b3", 1, (int64_t[]){2});
    nt_init_he(W1, 2, 1), nt_init_he(W2, HID, 2), nt_init_he(W3, HID, 3);
    nt ps[6] = {W1, b1, W2, b2, W3, b3};
    nt_opt o;
    nt_opt_init(&o, kind, 6, ps);
    o.lr = lr, o.momentum = kind == NT_SGD ? 0.9 : 0;
    float lossv = 0, logits[2 * NPTS];
    for (int s = 0; s < steps; s++) {
        nt_step_begin();
        nt X = nt_input(NT_F32, 2, (int64_t[]){NPTS, 2}, x), Y = nt_input(NT_I32, 1, (int64_t[]){NPTS}, y);
        nt h = nt_relu(nt_linear(X, W1, b1));
        h = nt_relu(nt_linear(h, W2, b2));
        nt z = nt_linear(h, W3, b3);
        nt loss = nt_mean_all(nt_cross_entropy(z, Y));
        nt g[6];
        nt_grad(loss, 6, ps, g);
        nt_opt_step(&o, g);
        nt_out(loss, &lossv), nt_out(z, logits);
        nt_step_end();
        if (s == 0) *loss0 = lossv;
    }
    *loss1 = lossv;
    int right = 0;
    for (int i = 0; i < NPTS; i++) right += (logits[2 * i + 1] > logits[2 * i]) == y[i];
    nt_opt_free(&o);
    return (double)right / NPTS;
}

static int test_train_spirals(void)
{
    double l0, l1;
    const double acc = nwc_train_spirals(NT_ADAMW, 400, 0.01, &l0, &l1);
    printf("  adamw: loss %.4f -> %.4f, accuracy %.3f\n", l0, l1, acc);
    nt_free_all();
    double m0, m1;
    const double acc2 = nwc_train_spirals(NT_SGD, 400, 0.05, &m0, &m1);
    printf("  sgd:   loss %.4f -> %.4f, accuracy %.3f\n", m0, m1, acc2);
    return !(fp_le(0.97, acc) && fp_lt(l1, 0.1 * l0) && fp_lt(m1, 0.8 * m0));
}
NWC_TEST_F(train_spirals, NWC_T_QUICK);

/* two AdamW steps with weight decay against the formula, in double */
static int test_adamw_exact(void)
{
    nt p = nt_param("p", 1, (int64_t[]){3});
    nt_param_set(p, (float[]){1, -2, 0.5f});
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 1, &p);
    o.lr = 0.1, o.wd = 0.01;
    const float gv[2][3] = {{0.3f, -1, 2}, {-0.5f, 0.25f, 1}};
    double ref[3] = {1, -2, 0.5}, m[3] = {0}, v[3] = {0};
    for (int s = 0; s < 2; s++) {
        nt_step_begin();
        nt g = nt_input(NT_F32, 1, (int64_t[]){3}, gv[s]);
        nt_opt_step(&o, &g);
        nt_step_end();
        for (int i = 0; i < 3; i++) {
            m[i] = 0.9 * m[i] + 0.1 * gv[s][i], v[i] = 0.999 * v[i] + 0.001 * gv[s][i] * gv[s][i];
            const double mh = m[i] / (1 - pow(0.9, s + 1)), vh = v[i] / (1 - pow(0.999, s + 1));
            ref[i] -= 0.1 * (mh / (sqrt(vh) + 1e-8) + 0.01 * ref[i]);
        }
    }
    float got[3];
    nt_param_get(p, got);
    nt_opt_free(&o);
    int bad = 0;
    for (int i = 0; i < 3; i++)
        if (!fp_le(fabs(got[i] - ref[i]), 1e-6)) printf("  p[%d] = %.9g, want %.9g\n", i, got[i], ref[i]), bad = 1;
    return bad;
}
NWC_TEST_F(adamw_exact, NWC_T_QUICK);

/* AdamW of a parameter of 2^22 elements: the update is a map past the GPU's unrolled-map threshold, its moments extra outputs
   (once never stored there: the moments stayed whatever the memory held, the winding model's 480^2 x 27 weights went NaN) */
static int test_adamw_big(void)
{
    enum { N = 1 << 22 };
    nt p = nt_param("pbig", 1, (int64_t[]){N});
    float *gv = malloc(sizeof(float) * N), *got = malloc(sizeof(float) * N), *m = malloc(sizeof(float) * N), *v = malloc(sizeof(float) * N);
    for (int i = 0; i < N; i++) gv[i] = (float)sin(0.001 * i), got[i] = (float)cos(0.003 * i);
    nt_param_set(p, got);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 1, &p);
    o.lr = 0.1, o.wd = 0.01;
    nt_step_begin();
    nt g = nt_input(NT_F32, 1, (int64_t[]){N}, gv);
    nt_opt_step(&o, &g);
    nt_step_end();
    nt_param_get(o.m[0], m), nt_param_get(o.v[0], v);
    int64_t bad = 0;
    for (int i = 0; i < N; i++)
        bad += !fp_le(fabs(m[i] - 0.1 * gv[i]), 1e-6) || !fp_le(fabs(v[i] - 0.001 * (double)gv[i] * gv[i]), 1e-7);
    if (bad) printf("  %lld of %d moments wrong\n", (long long)bad, N);
    nt_opt_free(&o);
    free(gv), free(got), free(m), free(v);
    return bad != 0;
}
NWC_TEST_F(adamw_big, NWC_T_QUICK);

/* 8-bit AdamW states (NWC_ADAMW8=1, optim.c): 30 steps of a 16384-element parameter (64 blocks of 256) against f32 AdamW in
   double: off the reference by under 5% of its movement on average (3.4%: rounding to 4.4% each moment), 15% at most (12.4%,
   a 0.01 gradient beside 3s in its block); the moments u8 (1 byte an element), a small parameter's f32 */
static int test_adamw8(void)
{
    enum { N = 16384, S = 30 };
    setenv("NWC_ADAMW8", "1", 1);
    char *mb = getenv("NWC_MASTER_BF16") ? strdup(getenv("NWC_MASTER_BF16")) : nullptr;   /* (against f32 weights: not bf16 masters) */
    unsetenv("NWC_MASTER_BF16");
    nt p = nt_param("p8", 1, (int64_t[]){N}), q = nt_param("q8", 1, (int64_t[]){5});
    float *x = malloc(sizeof(float) * N), *gv = malloc(sizeof(float) * N), *got = malloc(sizeof(float) * N);
    double *ref = malloc(sizeof(double) * N), *m = calloc(N, sizeof(double)), *v = calloc(N, sizeof(double));
    for (int i = 0; i < N; i++) x[i] = (float)cos(0.003 * i), ref[i] = x[i];
    nt_param_set(p, x);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 2, (nt[]){p, q});
    unsetenv("NWC_ADAMW8");
    if (mb) setenv("NWC_MASTER_BF16", mb, 1), free(mb);
    o.lr = 1e-3, o.wd = 0.01;
    for (int s = 0; s < S; s++) {
        /* (gradients of several scales within a block: a block's small values must survive its largest) */
        for (int i = 0; i < N; i++) gv[i] = (float)(sin(0.37 * i + s) * (i % 7 == 0 ? 3 : i % 5 == 0 ? 0.01 : 0.3) * (1 + 0.2 * cos(s)));
        nt_step_begin();
        nt g[2] = {nt_input(NT_F32, 1, (int64_t[]){N}, gv), nt_input(NT_F32, 1, (int64_t[]){5}, gv)};
        nt_opt_step(&o, g);
        nt_step_end();
        for (int i = 0; i < N; i++) {
            m[i] = 0.9 * m[i] + 0.1 * gv[i], v[i] = 0.999 * v[i] + 0.001 * (double)gv[i] * gv[i];
            const double mh = m[i] / (1 - pow(0.9, s + 1)), vh = v[i] / (1 - pow(0.999, s + 1));
            ref[i] -= 1e-3 * (mh / (sqrt(vh) + 1e-8) + 0.01 * ref[i]);
        }
    }
    nt_param_get(p, got);
    double dm = 0, em = 0, sd = 0, se = 0;
    for (int i = 0; i < N; i++)
        dm = fmax(dm, fabs(ref[i] - x[i])), em = fmax(em, fabs(got[i] - ref[i])), sd += fabs(ref[i] - x[i]), se += fabs(got[i] - ref[i]);
    const int b8 = o.bits == 8 && o.ms && o.ms[0] && !o.ms[1] && nwc_param_bytes(o.m[0]) == N && nwc_param_bytes(o.v[0]) == N &&
                   nwc_param_bytes(o.m[1]) == 5 * 4;
    printf("  moved up to %.3g, off the f32 reference by up to %.3g (%.2f%%), on average %.2f%% of the average movement; u8 moments %s\n", dm, em,
           100 * em / dm, 100 * se / sd, b8 ? "yes" : "NO");
    nt_opt_free(&o);
    free(x), free(gv), free(got), free(ref), free(m), free(v);
    return !(b8 && em < 0.15 * dm && se < 0.05 * sd);
}
NWC_TEST_F(adamw8, NWC_T_QUICK);

/* bf16 master weights (NWC_MASTER_BF16=1, optim.c): SGD steps of 0.3 of a bf16 step each, which nearest rounding would drop
   altogether. Stochastically rounded, 64 of them move the weights by 19.2 steps on average (each weight within its binade), every
   value a bf16; off the exact sum by about 3.7 steps rms (0.21 step^2 a step), its mean within 0.3 step; with the same uniforms
   every step a weight would move 0 or 64 times (29 steps rms). The parameter 2 bytes an element, a small one f32 */
static int test_master_bf16(void)
{
    enum { N = 4096, S = 64 };
    setenv("NWC_MASTER_BF16", "1", 1);
    nt p = nt_param("pb", 1, (int64_t[]){N}), q = nt_param("qb", 1, (int64_t[]){5});
    float *x = malloc(sizeof(float) * N), *gv = malloc(sizeof(float) * N), *got = malloc(sizeof(float) * N);
    double *ul = malloc(sizeof(double) * N);
    for (int i = 0; i < N; i++) {
        const double e = ldexp(1, (i / 64) % 16 - 8), sg = i % 2 ? -1 : 1;
        x[i] = (float)(sg * (1 + (i % 64) / 128.0) * e), ul[i] = e / 128, gv[i] = (float)(-0.3 * ul[i] * sg);
    }
    nt_param_set(p, x);
    nt_opt o;
    nt_opt_init(&o, NT_SGD, 2, (nt[]){p, q});
    unsetenv("NWC_MASTER_BF16");
    o.lr = 1;
    for (int s = 0; s < S; s++) {
        nt_step_begin();
        nt g[2] = {nt_input(NT_F32, 1, (int64_t[]){N}, gv), nt_input(NT_F32, 1, (int64_t[]){5}, gv)};
        nt_opt_step(&o, g);
        nt_step_end();
    }
    nt_param_get(p, got);
    double mv = 0, me = 0, se = 0;
    int nbf = 0;
    for (int i = 0; i < N; i++) {
        const double ex = x[i] - (double)S * gv[i], d = (got[i] - ex) / ul[i] * (x[i] < 0 ? -1 : 1);   /* (along the movement) */
        mv += fabs(got[i] - x[i]) / ul[i] / N, me += d / N, se += d * d / N;
        nbf += nwc_bf2f(nwc_f2bf(got[i])) == got[i];
    }
    const int sz = nwc_param_bytes(p) == 2 * N && nwc_param_bytes(q) == 5 * 4 && nt_param_is_bf16(p) && !nt_param_is_bf16(q);
    printf("  moved %.2f bf16 steps on average (exact 19.20), off it by %.3f on average, %.2f rms; %d of %d values bf16; 2 bytes an element %s\n",
           mv, me, sqrt(se), nbf, N, sz ? "yes" : "NO");
    nt_opt_free(&o);
    free(x), free(gv), free(got), free(ul);
    return !(sz && nbf == N && fabs(mv - 19.2) < 0.5 && fabs(me) < 0.3 && sqrt(se) < 6);
}
NWC_TEST_F(master_bf16, NWC_T_QUICK);

/* bf16 master weights under 8-bit AdamW states (NWC_MASTER_BF16=1 NWC_ADAMW8=1) with every large buffer stored bf16
   (NWC_STORE_BF16, as megadv sets it): 32 steps of 0.3 of a bf16 step each (a constant gradient: Adam's update is lr), which
   nearest rounding would drop. The value rounded stochastically must be the f32 one: no buffer of the step stored bf16 (lower.c
   store_skip "update"; megadv M3's 256 x 256 parameters did not move at all, their new values stored bf16 before the rounding) */
static int test_master_bf16_adamw8(void)
{
    enum { N = 65536, S = 32 };
    const double ul = 0x1p-7;
    char *sb = getenv("NWC_STORE_BF16") ? strdup(getenv("NWC_STORE_BF16")) : nullptr;
    setenv("NWC_MASTER_BF16", "1", 1), setenv("NWC_ADAMW8", "1", 1), setenv("NWC_STORE_BF16", "0.000001", 1);
    nt p = nt_param("pb8", 2, (int64_t[]){256, N / 256});
    float *x = malloc(sizeof(float) * N), *gv = malloc(sizeof(float) * N), *got = malloc(sizeof(float) * N);
    for (int i = 0; i < N; i++) x[i] = (float)(1 + (i % 64) / 128.0), gv[i] = i % 2 ? 0.5f : 0.02f;
    nt_param_set(p, x);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 1, (nt[]){p});
    unsetenv("NWC_MASTER_BF16"), unsetenv("NWC_ADAMW8");
    o.lr = 0.3 * ul;
    for (int s = 0; s < S; s++) {
        nt_step_begin();
        nt g[1] = {nt_input(NT_F32, 2, (int64_t[]){256, N / 256}, gv)};
        nt_opt_step(&o, g);
        nt_step_end();
    }
    sb ? setenv("NWC_STORE_BF16", sb, 1) : unsetenv("NWC_STORE_BF16"), free(sb);
    nt_param_get(p, got);
    double mv = 0;
    for (int i = 0; i < N; i++) mv += (x[i] - got[i]) / ul / N;
    const int ok = nt_param_is_bf16(p) && o.bits == 8 && o.ms[0];
    printf("  moved %.2f bf16 steps on average (exact %.2f); bf16 and 8-bit %s\n", mv, 0.3 * S, ok ? "yes" : "NO");
    nt_opt_free(&o);
    free(x), free(gv), free(got);
    return !(ok && fabs(mv - 0.3 * S) < 0.6);
}
NWC_TEST_F(master_bf16_adamw8, NWC_T_QUICK);

/* two Muon steps on a 2x3 matrix (plus an AdamW-fallback bias) against the formula in double: ufsm nn_muon / nn_opt.cu
   (nesterov momentum, Frobenius normalise, 5 Newton-Schulz iterations 3.4445 / -4.7750 / 2.0315, decoupled wd, sqrt(max(1, Co/K))) */
static int test_muon_exact(void)
{
    enum { CO = 2, K = 3, N = CO * K };
    nt W = nt_param("mW", 2, (int64_t[]){CO, K}), b = nt_param("mb", 1, (int64_t[]){2});
    nt_param_set(W, (float[]){1, -2, 0.5f, 0.3f, 0.1f, -0.7f});
    nt_param_set(b, (float[]){0.5f, -0.5f});
    nt ps[2] = {W, b};
    nt_opt o;
    nt_opt_init(&o, NT_MUON, 2, ps);
    o.lr = 0.1, o.adam_lr = 0.01, o.wd = 0.02;
    const float gv[2][N] = {{0.3f, -1, 2, 0.5f, 0.2f, -0.4f}, {-0.5f, 0.25f, 1, 0.1f, -0.3f, 0.8f}};
    const float gb[2][2] = {{0.4f, -0.2f}, {-0.1f, 0.6f}};
    double p[N] = {1, -2, 0.5, 0.3, 0.1, -0.7}, mom[N] = {0}, pb[2] = {0.5, -0.5}, mb[2] = {0}, vb[2] = {0};
    for (int s = 0; s < 2; s++) {
        nt_step_begin();
        nt g[2] = {nt_input(NT_F32, 2, (int64_t[]){CO, K}, gv[s]), nt_input(NT_F32, 1, (int64_t[]){2}, gb[s])};
        nt_opt_step(&o, g);
        nt_step_end();
        double X[N], Y[N], A[CO * CO], B[CO * CO], ss = 0;
        for (int i = 0; i < N; i++) mom[i] = 0.95 * mom[i] + gv[s][i], X[i] = gv[s][i] + 0.95 * mom[i], ss += X[i] * X[i];
        for (int i = 0; i < N; i++) X[i] /= sqrt(ss) + 1e-7;
        for (int it = 0; it < 5; it++) {
            for (int i = 0; i < CO; i++)
                for (int j = 0; j < CO; j++) {
                    A[i * CO + j] = 0;
                    for (int k = 0; k < K; k++) A[i * CO + j] += X[i * K + k] * X[j * K + k];
                }
            for (int i = 0; i < CO; i++)
                for (int j = 0; j < CO; j++) {
                    double aa = 0;
                    for (int k = 0; k < CO; k++) aa += A[i * CO + k] * A[k * CO + j];
                    B[i * CO + j] = -4.7750 * A[i * CO + j] + 2.0315 * aa;
                }
            for (int i = 0; i < CO; i++)
                for (int k = 0; k < K; k++) {
                    double t = 3.4445 * X[i * K + k];
                    for (int j = 0; j < CO; j++) t += B[i * CO + j] * X[j * K + k];
                    Y[i * K + k] = t;
                }
            memcpy(X, Y, sizeof X);
        }
        const double scale = sqrt(fmax(1.0, (double)CO / K));
        for (int i = 0; i < N; i++) p[i] = p[i] * (1 - 0.1 * 0.02) - 0.1 * scale * X[i];
        for (int i = 0; i < 2; i++) {
            mb[i] = 0.9 * mb[i] + 0.1 * gb[s][i], vb[i] = 0.999 * vb[i] + 0.001 * gb[s][i] * gb[s][i];
            const double mh = mb[i] / (1 - pow(0.9, s + 1)), vh = vb[i] / (1 - pow(0.999, s + 1));
            pb[i] -= 0.01 * (mh / (sqrt(vh) + 1e-8) + 0.02 * pb[i]);
        }
    }
    float got[N], gotb[2];
    nt_param_get(W, got), nt_param_get(b, gotb);
    nt_opt_free(&o);
    int bad = 0;
    for (int i = 0; i < N; i++)
        if (!fp_le(fabs(got[i] - p[i]), 1e-5)) printf("  W[%d] = %.9g, want %.9g\n", i, got[i], p[i]), bad = 1;
    for (int i = 0; i < 2; i++)
        if (!fp_le(fabs(gotb[i] - pb[i]), 1e-6)) printf("  b[%d] = %.9g, want %.9g\n", i, gotb[i], pb[i]), bad = 1;
    return bad;
}
NWC_TEST_F(muon_exact, NWC_T_QUICK);

/* three Muon steps on matrices of every shape at once (one row, one column, tall, square, wide, a conv's rank 5, more rows than
   the Gram space takes) against the formula in double: their iterations run together, tall ones as their transposes (optim.c
   newton_schulz) */
static void mu_ref(int co, int k, const double *x0, double *out)   /* (x0 normalised -> five iterations in X space) */
{
    double *A = malloc(sizeof *A * (size_t)(2 * co * co + co * k)), *B = A + co * co, *Y = B + co * co;
    memcpy(out, x0, sizeof *out * (size_t)(co * k));
    for (int it = 0; it < 5; it++) {
        for (int i = 0; i < co; i++)
            for (int j = 0; j < co; j++) {
                double t = 0;
                for (int q = 0; q < k; q++) t += out[i * k + q] * out[j * k + q];
                A[i * co + j] = t;
            }
        for (int i = 0; i < co; i++)
            for (int j = 0; j < co; j++) {
                double t = 0;
                for (int q = 0; q < co; q++) t += A[i * co + q] * A[q * co + j];
                B[i * co + j] = -4.7750 * A[i * co + j] + 2.0315 * t;
            }
        for (int i = 0; i < co; i++)
            for (int q = 0; q < k; q++) {
                double t = 3.4445 * out[i * k + q];
                for (int j = 0; j < co; j++) t += B[i * co + j] * out[j * k + q];
                Y[i * k + q] = t;
            }
        memcpy(out, Y, sizeof *out * (size_t)(co * k));
    }
    free(A);
}
static int test_muon_shapes(void)
{
    enum { NP = 8, T = 3, NM = 200 * 220 };
    static const int64_t sh[NP][5] = {{1, 5}, {5, 1}, {12, 4}, {7, 7}, {4, 12}, {6, 3, 3, 3, 3}, {40, 32}, {200, 220}};
    static const int rk[NP] = {2, 2, 2, 2, 2, 5, 2, 2};
    static float w0[NP][NM], gv[NP][NM], got[NM];
    static double p[NP][NM], mom[NP][NM], X[NM], Y[NM];
    nt W[NP];
    memset(mom, 0, sizeof mom);
    for (int j = 0; j < NP; j++) {
        char nm[8];
        snprintf(nm, sizeof nm, "ms%d", j);
        W[j] = nt_param(nm, rk[j], sh[j]);
        for (int64_t i = 0; i < nt_numel(W[j]); i++) p[j][i] = w0[j][i] = (float)((int)(nwc_hash(3 + (uint64_t)j, (uint64_t)i) % 2001) - 1000) / 1000;
        nt_param_set(W[j], w0[j]);
    }
    nt_opt o;
    nt_opt_init(&o, NT_MUON, NP, W);
    o.lr = 0.05, o.wd = 0.02;
    for (int s = 0; s < T; s++) {
        nt_step_begin();
        nt g[NP];
        for (int j = 0; j < NP; j++) {
            const int64_t n = nt_numel(W[j]), co = sh[j][0], k = n / co;
            for (int64_t i = 0; i < n; i++) gv[j][i] = (float)((int)(nwc_hash(100 + (uint64_t)(s * NP + j), (uint64_t)i) % 2001) - 1000) / 500;
            g[j] = nt_input(NT_F32, rk[j], sh[j], gv[j]);
            double ss = 0;
            for (int64_t i = 0; i < n; i++) mom[j][i] = 0.95 * mom[j][i] + gv[j][i], X[i] = gv[j][i] + 0.95 * mom[j][i], ss += X[i] * X[i];
            for (int64_t i = 0; i < n; i++) X[i] /= sqrt(ss) + 1e-7;
            mu_ref((int)co, (int)k, X, Y);
            for (int64_t i = 0; i < n; i++) p[j][i] = p[j][i] * (1 - 0.05 * 0.02) - 0.05 * sqrt(fmax(1.0, (double)co / (double)k)) * Y[i];
        }
        nt_opt_step(&o, g);
        nt_step_end();
    }
    int bad = 0;
    for (int j = 0; j < NP; j++) {
        const int64_t n = nt_numel(W[j]);
        nt_param_get(W[j], got);
        double e = 0;
        for (int64_t i = 0; i < n; i++) e = fmax(e, fabs(got[i] - p[j][i]));
        /* (200 x 220 stays in X space, in NWC_GEMM's precision) */
        const double lim = j == NP - 1 && getenv("NWC_GEMM") && strcmp(getenv("NWC_GEMM"), "f32") ? 2e-2 : 2e-5;
        printf("  %lld x %lld: max error %.1e\n", (long long)sh[j][0], (long long)(n / sh[j][0]), e);
        bad |= !fp_le(e, lim);
    }
    nt_opt_free(&o);
    return bad;
}
NWC_TEST_F(muon_shapes, NWC_T_QUICK);

/* three NorMuon steps (ultra src/opt.c kind 1) on a 3x8 matrix whose last row never has a gradient (a dead row: not counted in the
   RMS rescale), plus an Adam bias, against the formula in double */
static int normuon_case(int K)   /* K 8: Newton-Schulz in X space; 16: in the Gram space (optim.c newton_schulz) */
{
    enum { CO = 3, KM = 16, NM = CO * KM, T = 3 };
    const int N = CO * K;
    float w0[NM], gv[T][NM], gb[T][2];
    uint64_t r = 7;
    for (int i = 0; i < N; i++) w0[i] = (float)((int)(nwc_hash(r, (uint64_t)i) % 2001) - 1000) / 1000;
    for (int s = 0; s < T; s++) {
        for (int i = 0; i < N; i++) gv[s][i] = i / K == 2 ? 0 : (float)((int)(nwc_hash(r + 1 + (uint64_t)s, (uint64_t)i) % 2001) - 1000) / 500;
        gb[s][0] = 0.3f * (float)(s + 1), gb[s][1] = -0.2f / (float)(s + 1);
    }
    nt W = nt_param(K == 8 ? "nW" : "nW16", 2, (int64_t[]){CO, K}), b = nt_param(K == 8 ? "nb" : "nb16", 1, (int64_t[]){2});
    nt_param_set(W, w0);
    nt_param_set(b, (float[]){0.5f, -0.5f});
    nt ps[2] = {W, b};
    nt_opt o;
    nt_opt_init(&o, NT_NORMUON, 2, ps);
    o.lr = 0.05, o.adam_lr = 0.01;
    double p[NM], mom[NM] = {0}, E[CO] = {0}, gvs = 0, pb[2] = {0.5, -0.5}, mb[2] = {0}, vb[2] = {0};
    for (int i = 0; i < N; i++) p[i] = w0[i];
    for (int s = 0; s < T; s++) {
        nt_step_begin();
        nt g[2] = {nt_input(NT_F32, 2, (int64_t[]){CO, K}, gv[s]), nt_input(NT_F32, 1, (int64_t[]){2}, gb[s])};
        nt_opt_step(&o, g);
        nt_step_end();
        double X[NM], Y[NM], A[CO * CO], B[CO * CO], ss = 0, gg = 0;
        for (int i = 0; i < N; i++) mom[i] = 0.95 * mom[i] + gv[s][i], X[i] = gv[s][i] + 0.95 * mom[i], ss += X[i] * X[i], gg += (double)gv[s][i] * gv[s][i];
        for (int i = 0; i < N; i++) X[i] /= sqrt(ss) + 1e-7;
        for (int it = 0; it < 5; it++) {
            for (int i = 0; i < CO; i++)
                for (int j = 0; j < CO; j++) {
                    A[i * CO + j] = 0;
                    for (int k = 0; k < K; k++) A[i * CO + j] += X[i * K + k] * X[j * K + k];
                }
            for (int i = 0; i < CO; i++)
                for (int j = 0; j < CO; j++) {
                    double aa = 0;
                    for (int k = 0; k < CO; k++) aa += A[i * CO + k] * A[k * CO + j];
                    B[i * CO + j] = -4.7750 * A[i * CO + j] + 2.0315 * aa;
                }
            for (int i = 0; i < CO; i++)
                for (int k = 0; k < K; k++) {
                    double t = 3.4445 * X[i * K + k];
                    for (int j = 0; j < CO; j++) t += B[i * CO + j] * X[j * K + k];
                    Y[i * K + k] = t;
                }
            memcpy(X, Y, sizeof X);
        }
        double h[CO], pw[CO], post = 0, sd[CO];
        int live = 0;
        for (int i = 0; i < CO; i++) {
            pw[i] = 0;
            for (int k = 0; k < K; k++) pw[i] += X[i * K + k] * X[i * K + k] / K;
            E[i] += 0.05 * (pw[i] - E[i]);
            h[i] = 1 / sqrt(fmax(E[i], 1e-20)), post += pw[i] * K * h[i] * h[i], live += pw[i] > 0;
            double mu = 0, v = 0;
            for (int k = 0; k < K; k++) mu += p[i * K + k] / K;
            for (int k = 0; k < K; k++) v += (p[i * K + k] - mu) * (p[i * K + k] - mu) / K;
            sd[i] = sqrt(v);
        }
        const double sc = sqrt(live * K / post);
        gvs = 0.99 * gvs + 0.01 * gg;
        const double q = fmin(1, 0.05 * sqrt(ss / (gvs / (1 - pow(0.99, s + 1)))));
        for (int i = 0; i < N; i++) p[i] -= 0.05 * q * sd[i / K] * sc * h[i / K] * X[i];
        for (int i = 0; i < 2; i++) {
            mb[i] = 0.9 * mb[i] + 0.1 * gb[s][i], vb[i] = 0.99 * vb[i] + 0.01 * gb[s][i] * gb[s][i];
            const double mh = mb[i] / (1 - pow(0.9, s + 1)), vh = vb[i] / (1 - pow(0.99, s + 1));
            pb[i] -= 0.01 * mh / (sqrt(vh) + 1e-8);
        }
    }
    float got[NM], gotb[2];
    nt_param_get(W, got), nt_param_get(b, gotb);
    nt_opt_free(&o);
    int bad = 0;
    for (int i = 0; i < N; i++)
        if (!fp_le(fabs(got[i] - p[i]), 2e-5)) printf("  W[%d] = %.9g, want %.9g\n", i, got[i], p[i]), bad = 1;
    for (int i = 0; i < 2; i++)
        if (!fp_le(fabs(gotb[i] - pb[i]), 1e-6)) printf("  b[%d] = %.9g, want %.9g\n", i, gotb[i], pb[i]), bad = 1;
    for (int i = 2 * K; i < N; i++) bad |= got[i] != w0[i];   /* the dead row does not move */
    return bad;
}
static int test_normuon_exact(void) { return normuon_case(8) | normuon_case(16); }
NWC_TEST_F(normuon_exact, NWC_T_QUICK);
