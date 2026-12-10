/* NWC_PREC=search: a small GN conv net trains a few steps under the search; its choice, forced, reproduces the run (the
   search's trials leave the parameters as they were), and a second run takes the choice from the cache. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "jit.h"
#include "joint.h"

/* conv3 GN SiLU x 2, 1^3 head, MSE; AdamW; the losses of `steps` steps into loss, the final parameters' checksum */
static double run(int steps, float *loss)
{
    enum { N = 1, CI = 4, C = 32, D = 8 };
    static float x[N * CI * D * D * D], t[N * D * D * D];
    uint64_t h = 7;
    for (int i = 0; i < N * CI * D * D * D; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-53 * 2 - 1);
    for (int i = 0; i < N * D * D * D; i++) h = nwc_hash(h, (uint64_t)i), t[i] = (float)((h >> 11) & 1);
    nt W1 = nt_param("w1", 5, (int64_t[]){C, CI, 3, 3, 3}), W2 = nt_param("w2", 5, (int64_t[]){C, C, 3, 3, 3});
    nt W3 = nt_param("w3", 5, (int64_t[]){1, C, 1, 1, 1});
    nt_init_he(W1, CI * 27, 1), nt_init_he(W2, C * 27, 2), nt_init_he(W3, C, 3);
    nt ps[3] = {W1, W2, W3};
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 3, ps);
    o.lr = 1e-2;
    for (int s = 0; s < steps; s++) {
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){N, CI, D, D, D}, x), T = nt_input(NT_F32, 5, (int64_t[]){N, 1, D, D, D}, t);
        nt y = nt_silu(nt_group_norm(nt_conv(X, W1, nullptr, (int[]){1, 1, 1}, nullptr, 1), 4, nullptr, nullptr, 1e-5));
        y = nt_silu(nt_group_norm(nt_conv(y, W2, nullptr, (int[]){1, 1, 1}, nullptr, 1), 4, nullptr, nullptr, 1e-5));
        y = nt_conv(y, W3, nullptr, (int[]){0, 0, 0}, nullptr, 1);
        nt L = nt_mse(nt_sigmoid(y), T), g[3];
        nt_grad(L, 3, ps, g);
        nt_opt_step(&o, g);
        nt_out(L, &loss[s]);
        nt_step_end();
    }
    double sum = 0;
    for (int p = 0; p < 3; p++) {
        const int64_t n = nt_numel(ps[p]);
        float *v = malloc((size_t)n * sizeof *v);
        nt_param_get(ps[p], v);
        for (int64_t i = 0; i < n; i++) sum += v[i] * (double)(i % 7 + 1);
        free(v);
    }
    nt_opt_free(&o);
    nt_free_all();
    return sum;
}

static int test_prec_search(void)
{
    if (nwc_backend() == BK_REF) return printf("  (a compiled backend's test)\n"), NWC_SKIP;
    enum { S = 3 };
    float la[S], lb[S], lc[S];
    int n0, n1, n2;
    setenv("NWC_PREC", "search", 1), setenv("NWC_PREC_CACHE", "0", 1), setenv("NWC_PREC_STEPS", "3", 1);
    char bud[48];   /* (the choice is cached by these knobs: a budget no other process has, so a suite running beside this one cannot replace the cached choice, which timing decides) */
    snprintf(bud, sizeof bud, "0.2%05d", (int)(getpid() % 10000) * 10 + 1);   /* (%g shows six digits: 10000 distinct keys) */
    setenv("NWC_PREC_BUDGET", bud, 1);
    nwc_prec_last(&n0);
    const double ca = run(S, la);
    char as[4096];
    snprintf(as, sizeof as, "%s", nwc_prec_last(&n1));
    unsetenv("NWC_PREC_CACHE");
    const double cc = run(S, lc);   /* (the choice from the cache: no search) */
    nwc_prec_last(&n2);
    setenv("NWC_PREC", "f32", 1), setenv("NWC_PREC_FORCE", as, 1);
    const double cb = run(S, lb);
    unsetenv("NWC_PREC_FORCE"), unsetenv("NWC_PREC_STEPS"), unsetenv("NWC_PREC_BUDGET");
    /* the GPU's sums (atomics) are not deterministic: a tolerance there, scaled by the coarsest format chosen (an element on a
       rounding boundary rounds either way, one step of 2 u: mx4 everywhere, under a loaded GPU's timings, put the parameters
       2.6e-3 apart) */
    const double u = strchr(as, '4') ? 0x1p-2 : strchr(as, '8') ? 0x1p-4 : strchr(as, 'b') ? 0x1p-8 : 0;
    const double tol = nwc_backend() == BK_GPU ? fmax(1e-4, u / 16) : 0;
    int bad = n1 != n0 + 1 || n2 != n1 || !as[0];
    for (int s = 0; s < S; s++) bad |= fabs(la[s] - lb[s]) > tol * fabs(lb[s]) || fabs(lc[s] - lb[s]) > tol * fabs(lb[s]);
    bad |= fabs(ca - cb) > fmax(tol, 1e-12) * fabs(cb) || fabs(cc - cb) > fmax(tol, 1e-12) * fabs(cb);
    printf("  choice %s (%d searches), losses %.6f %.6f %.6f / forced %.6f %.6f %.6f, params %.9g / %.9g%s\n", as, n1 - n0, la[0], la[1],
           la[2], lb[0], lb[1], lb[2], ca, cb, bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(prec_search, NWC_T_QUICK);

/* NWC_JOINT=1: the same net under the joint search (rewrite x precision x schedule); its choice trains like f32 within the A/B's
   tolerance, a second run takes it from the cache (no search) and reproduces the first. */
static int test_joint_search(void)
{
    if (nwc_backend() == BK_REF) return printf("  (a compiled backend's test)\n"), NWC_SKIP;
    enum { S = 3 };
    float lf[S], la[S], lc[S];
    int n0, n1, n2;
    run(S, lf);   /* (f32) */
    setenv("NWC_JOINT", "1", 1), setenv("NWC_JOINT_CACHE", "0", 1), setenv("NWC_PREC_STEPS", "3", 1);
    nwc_joint_last(&n0);
    const double ca = run(S, la);
    char rep[1200];
    snprintf(rep, sizeof rep, "%s", nwc_joint_last(&n1));
    unsetenv("NWC_JOINT_CACHE");
    const double cc = run(S, lc);
    nwc_joint_last(&n2);
    unsetenv("NWC_JOINT"), unsetenv("NWC_PREC_STEPS");
    const double tol = nwc_backend() == BK_GPU ? 1e-4 : 0;
    int bad = n1 != n0 + 1 || n2 != n1 || strncmp(rep, "nwc joint: ", 11);
    for (int s = 0; s < S; s++) bad |= fabs(la[s] - lc[s]) > tol * fabs(lc[s]) || !(fabs(la[s] - lf[s]) <= 0.05 * fabs(lf[s]));
    bad |= fabs(ca - cc) > fmax(tol, 1e-12) * fabs(cc);
    printf("  %.300s\n  losses f32 %.6f %.6f %.6f / joint %.6f %.6f %.6f / cached %.6f %.6f %.6f (%d searches)%s\n", rep, lf[0], lf[1], lf[2], la[0], la[1],
           la[2], lc[0], lc[1], lc[2], n1 - n0, bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(joint_search, NWC_T_QUICK);

/* NWC_PREC=auto: a graph not in the table takes the rules (training: mx4 activations and weights, fp8 gradients; the heads f32
   with bf16-mma weights); with a table line
   for its signature (NWC_PREC_TABLE) it takes that choice, and trains as the choice forced does */
static int test_prec_auto(void)
{
    if (nwc_backend() == BK_REF) return printf("  (a compiled backend's test)\n"), NWC_SKIP;
    enum { S = 2 };
    float la[S], lb[S], lc[S];
    setenv("NWC_PREC", "auto", 1);
    run(S, la);
    char ru[4096], tab[4096], fn[600];
    snprintf(ru, sizeof ru, "%s", nwc_prec_last(nullptr));
    const uint64_t sig = nwc_prec_last_sig();
    const int ns = (int)strlen(ru);
    int bad = !ns || strspn(ru, "fb84") != (size_t)ns || !strchr(ru, '8') || !strchr(ru, '4');
    for (int i = 0; i < ns; i++) tab[i] = ru[i] == '8' || ru[i] == '4' ? "b84"[i % 3] : ru[i];
    tab[ns] = 0;
    snprintf(fn, sizeof fn, "%s/prectab-%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    FILE *f = fopen(fn, "w");
    if (!f) return printf("  %s: not written\n", fn), 1;
    fprintf(f, "# a test's table\nnet train %016llx %d %s\n", (unsigned long long)sig, ns, tab), fclose(f);
    setenv("NWC_PREC_TABLE", fn, 1);
    const double ca = run(S, lc);
    const int hit = !strcmp(nwc_prec_last(nullptr), tab);
    setenv("NWC_PREC", "f32", 1), setenv("NWC_PREC_FORCE", tab, 1);
    const double cb = run(S, lb);
    unsetenv("NWC_PREC_FORCE"), unsetenv("NWC_PREC_TABLE"), unlink(fn);
    const double tol = nwc_backend() == BK_GPU ? 0x1p-6 : 0;
    bad |= !hit;
    for (int s = 0; s < S; s++) bad |= !(fabs(lc[s] - lb[s]) <= tol * fabs(lb[s]));
    bad |= !(fabs(ca - cb) <= fmax(tol, 1e-12) * fabs(cb));
    printf("  rules %s, table %s (%s), losses %.6f %.6f / forced %.6f %.6f%s\n", ru, tab, hit ? "taken" : "NOT taken", lc[0], lc[1], lb[0], lb[1],
           bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(prec_auto, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_PREC itself; a mode's NWC_ACT would override auto) */
