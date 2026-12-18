/* NWC_GRAPHOPT: the generated rules parse; a small net with every hand rule's pattern gives the same outputs rewritten
   (NWC_GRAPHOPT_TEST: the rewritten nodes preferred whatever they cost) as not, inference and training; the plan comes
   back from the cache. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "egraph.h"
#include "joint.h"

static nt chanv(nt v, int r)   /* [C] -> [1][C][1..] */
{
    int64_t s[NT_MAXDIM];
    for (int i = 0; i < r; i++) s[i] = i == 1 ? nt_dim(v, 0) : 1;
    return nt_reshape(v, r, s);
}
static nt c1(nt x, nt w) { return nt_conv(x, w, nullptr, (int[]){0, 0, 0}, nullptr, 1); }
static nt c3(nt x, nt w) { return nt_conv(x, w, nullptr, (int[]){1, 1, 1}, nullptr, 1); }

static double pmag;   /* (the largest parameter's sum of magnitudes: the checksums' scale) */
enum { N = 1, CI = 4, C = 8, D = 8, NO = 7 };
static const int64_t osz[NO] = {N * C * D * D * D, N * C * 64, N * C * D * D * D, N * C * D * D * D, N * C * D * D * D, N * C * D * D * D, N * C * D * D * D};

/* inference: outputs into o[NO][...]; training (train > 0 steps): losses, the parameters' checksum */
static double run(int train, float **o, float *loss)
{
    static float x[N * CI * D * D * D], t[N * C * D * D * D];
    uint64_t h = 11;
    for (int i = 0; i < N * CI * D * D * D; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-53 * 2 - 1);
    for (int i = 0; i < N * C * D * D * D; i++) h = nwc_hash(h, (uint64_t)i), t[i] = (float)((double)(h >> 11) * 0x1p-53);
    enum { NP = 12 };
    nt P[NP];
    P[0] = nt_param("w1", 5, (int64_t[]){C, CI, 3, 3, 3}), P[1] = nt_param("b1", 1, (int64_t[]){C});
    P[2] = nt_param("wp", 5, (int64_t[]){C, C, 1, 1, 1}), P[3] = nt_param("wq", 5, (int64_t[]){C, C, 1, 1, 1});
    P[4] = nt_param("wr", 5, (int64_t[]){C, C, 1, 1, 1}), P[5] = nt_param("w2", 5, (int64_t[]){C, C, 3, 3, 3});
    P[6] = nt_param("w3", 5, (int64_t[]){C, C, 1, 1, 1}), P[7] = nt_param("w4", 5, (int64_t[]){C, C, 3, 3, 3});
    P[8] = nt_param("gg", 1, (int64_t[]){C}), P[9] = nt_param("gb", 1, (int64_t[]){C});
    P[10] = nt_param("w5", 5, (int64_t[]){C, 2 * C, 1, 1, 1}), P[11] = nt_param("w6", 5, (int64_t[]){C, C, 1, 1, 1});
    for (int i = 0; i < NP; i++) {
        const int64_t n = nt_numel(P[i]);
        float *v = malloc((size_t)n * sizeof *v);
        for (int64_t j = 0; j < n; j++) h = nwc_hash(h, (uint64_t)j), v[j] = (float)(((double)(h >> 11) * 0x1p-53 * 2 - 1) * (nt_rank(P[i]) == 1 ? 1 : 0.3));
        nt_param_set(P[i], v);
        free(v);
    }
    nt_opt opt;
    if (train) nt_opt_init(&opt, NT_ADAMW, NP, P), opt.lr = 1e-2;
    for (int s = 0; s < (train ? train : 1); s++) {
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){N, CI, D, D, D}, x);
        nt a = nt_relu(nt_group_norm(nt_add(c3(X, P[0]), chanv(P[1], 5)), C, nullptr, nullptr, 1e-5));   /* bias, instance norm */
        nt p = c1(a, P[2]), q = c1(a, P[3]);                                                                 /* parallel 1x1 */
        nt r = c1(nt_avg_pool(p, (int[]){2, 2, 2}, (int[]){2, 2, 2}, (int[]){0, 0, 0}), P[4]);              /* pool, 1x1 */
        nt u = c1(c3(a, P[5]), P[6]);                                                                       /* 1x1 of a conv */
        nt gn = nt_group_norm(u, 4, P[8], P[9], 1e-5);
        nt v = c3(gn, P[7]);                                                                                /* affine, padded conv */
        nt w = c1(nt_concat(2, (nt[]){q, u}, 1), P[10]);                                                   /* concat, 1x1 */
        nt z = c1(nt_upsample_linear(r, (int64_t[]){D, D, D}, 0), P[11]);                                  /* upsample, 1x1 */
        nt outs[NO] = {a, r, u, v, w, z, q};
        if (train) {
            nt l = nt_add(nt_mse(v, nt_input(NT_F32, 5, (int64_t[]){N, C, D, D, D}, t)), nt_mse(nt_add(w, z), nt_input(NT_F32, 5, (int64_t[]){N, C, D, D, D}, t)));
            nt g[NP];
            nt_grad(l, NP, P, g);
            nt_opt_step(&opt, g);
            nt_out(l, &loss[s]);
        } else
            for (int i = 0; i < NO; i++) nt_out(outs[i], o[i]);
        nt_step_end();
    }
    double sum = 0;
    for (int i = 0; i < NP; i++) {
        if (i == 1) continue;   /* (b1, cancelled by the instance norm: its gradient zero when rewritten, rounding noise
                                   that AdamW scales to a full step when not; it has no effect either way) */
        const int64_t n = nt_numel(P[i]);
        float *v = malloc((size_t)n * sizeof *v);
        nt_param_get(P[i], v);
        double ps = 0, pm = 0;
        for (int64_t j = 0; j < n; j++) ps += v[j] * (double)(j % 7 + 1), pm += fabs(v[j]) * (double)(j % 7 + 1);
        sum += ps, pmag = fmax(pmag, pm);
        free(v);
    }
    if (train) nt_opt_free(&opt);
    nt_free_all();
    return sum;
}

static int test_gopt_rules(void)
{
    const grule *R;
    const int n = gp_rules(&R);
    int proved = 0, bad = 0;
    for (int i = 0; i < n; i++) proved += R[i].verified == GV_PROVED, bad |= !R[i].lhs || !R[i].rhs;
    printf("  %d generated rules (%d proved)\n", n, proved);
    return bad || n < 20;
}
NWC_TEST_F(gopt_rules, NWC_T_QUICK);

static int test_gopt_infer(void)
{
    unsetenv("NWC_ACT");   /* (compared in f32: under NWC_ACT these tolerances do not hold; each test a process of its own) */
    setenv("NWC_PREC", "f32", 1);   /* (NWC_PREC auto's stored formats would block the rules; NWC_GEMM's operands stay) */
    setenv("NWC_GN_BIAS", "1", 1);   /* (the bias before the instance norm kept by nt_group_norm: the norm-shift rule's to remove) */
    float *a[NO], *b[NO];
    for (int i = 0; i < NO; i++) a[i] = malloc((size_t)osz[i] * sizeof(float)), b[i] = malloc((size_t)osz[i] * sizeof(float));
    unsetenv("NWC_GRAPHOPT");
    run(0, a, nullptr);
    setenv("NWC_GRAPHOPT", "1", 1), setenv("NWC_GRAPHOPT_TEST", "1", 1), setenv("NWC_GRAPHOPT_CACHE", "0", 1);
    int s0, s1, s2;
    nwc_graphopt_last(&s0);
    run(0, b, nullptr);
    char rep[8192];
    snprintf(rep, sizeof rep, "%s", nwc_graphopt_last(&s1));
    unsetenv("NWC_GRAPHOPT_CACHE");
    run(0, b, nullptr);   /* (written to the cache: the second run's from there, the third's from the memo) */
    run(0, b, nullptr);
    nwc_graphopt_last(&s2);
    unsetenv("NWC_GRAPHOPT"), unsetenv("NWC_GRAPHOPT_TEST");
    int bad = s1 != s0 + 1 || s2 > s1 + 1;
    double worst = 0;
    for (int i = 0; i < NO; i++) {
        double m = 0, e = 0;
        for (int64_t j = 0; j < osz[i]; j++) m = fmax(m, fabs(a[i][j])), e = fmax(e, fabs(a[i][j] - b[i][j]));
        worst = fmax(worst, e / fmax(m, 1e-30));
        bad |= !(e <= fmax(1e-4, 4 * nwc_gemm_eps()) * fmax(m, 1e-30));   /* (bf16 operands: rewrites move the roundings) */
    }
    static const char *const want[] = {"norm-shift", "merge parallel convs", "avg-pool", "fold 1x1", "fold affine", "channel concat", "linear upsample"};
    printf("  %s\n  worst relative error %.2e\n", rep, worst);
    for (size_t i = 0; i < sizeof want / sizeof *want; i++)
        if (!strstr(rep, want[i])) printf("  (rule not in the rewritten graph: %s)\n", want[i]), bad |= i < 2;
    unsetenv("NWC_GN_BIAS");
    for (int i = 0; i < NO; i++) free(a[i]), free(b[i]);
    return bad;
}
NWC_TEST_F(gopt_infer, NWC_T_QUICK);

static int test_gopt_train(void)
{
    enum { S = 3 };
    float la[S], lb[S];
    unsetenv("NWC_GRAPHOPT");
    const double ca = run(S, nullptr, la);
    setenv("NWC_GRAPHOPT", "1", 1), setenv("NWC_GRAPHOPT_TEST", "1", 1), setenv("NWC_GRAPHOPT_CACHE", "0", 1);
    const double cb = run(S, nullptr, lb);
    printf("  %s\n", nwc_graphopt_last(nullptr));
    unsetenv("NWC_GRAPHOPT"), unsetenv("NWC_GRAPHOPT_TEST"), unsetenv("NWC_GRAPHOPT_CACHE");
    int bad = 0;
    for (int s = 0; s < S; s++) bad |= !(fabs(la[s] - lb[s]) <= 1e-4 * fabs(la[s]));
    bad |= !(fabs(ca - cb) <= 1e-5 * pmag);   /* (f32 sums reassociated, AdamW's normalisation of small gradients) */
    printf("  losses %.6f %.6f %.6f / rewritten %.6f %.6f %.6f, params %.9g / %.9g%s\n", la[0], la[1], la[2], lb[0], lb[1], lb[2], ca, cb, bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(gopt_train, NWC_T_QUICK | NWC_T_PLAIN);   /* (f32 rewrites' parameters to 1e-5 after AdamW, which amplifies bf16's) */

/* NWC_JOINT=1 on the same net, the rewrite forced into the candidates (NWC_GRAPHOPT_TEST): both graphs calibrated, lowered,
   costed; the choice trains like the plain graph */
static int test_joint_gopt(void)
{
    if (nwc_backend() == BK_REF) return printf("  (a compiled backend's test)\n"), NWC_SKIP;
    enum { S = 3 };
    float la[S], lb[S];
    unsetenv("NWC_GRAPHOPT");
    run(S, nullptr, la);
    setenv("NWC_JOINT", "1", 1), setenv("NWC_GRAPHOPT_TEST", "1", 1), setenv("NWC_JOINT_CACHE", "0", 1), setenv("NWC_PREC_STEPS", "3", 1);
    run(S, nullptr, lb);
    char rep[1200];
    snprintf(rep, sizeof rep, "%s", nwc_joint_last(nullptr));
    unsetenv("NWC_JOINT"), unsetenv("NWC_GRAPHOPT_TEST"), unsetenv("NWC_JOINT_CACHE"), unsetenv("NWC_PREC_STEPS");
    int bad = strncmp(rep, "nwc joint: 2 graphs", 19) != 0;
    /* (as the A/B bounds it: over the steps, not each; a reduced precision's first steps may stray further on this tiny net) */
    double ma = 0, mb = 0;
    for (int s = 0; s < S; s++) ma += la[s] / S, mb += lb[s] / S;
    bad |= !(fabs(ma - mb) <= 0.05 * fabs(ma)) || !(fabs(la[S - 1] - lb[S - 1]) <= 0.05 * fabs(la[S - 1]));
    printf("  %.200s\n  losses %.6f %.6f %.6f / joint %.6f %.6f %.6f%s\n", rep, la[0], la[1], la[2], lb[0], lb[1], lb[2], bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(joint_gopt, NWC_T_PLAIN);   /* (the joint search's sites drop NWC_ACT: its run is against the plain graph's f32. Under
                                           NWC_ACT=mx4 on the block-scaled mma this tiny net's plain run trains to 3.36 in 3 steps, the joint 2.0) */
