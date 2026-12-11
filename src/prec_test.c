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
static int sheets;   /* (> 0: the loss adds a term a sheet, each its own slice - the graph differs, the sites do not) */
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
        for (int k = 0; k < sheets; k++)
            L = nt_add(L, nt_muls(nt_mean_all(nt_slice(y, (int64_t[]){0, 0, k, 0, 0}, (int64_t[]){N, 1, k + 1, D, D})), 1e-3));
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

/* the search's trials are planned to the budget as the step is (NWC_VRAM / nt_set_vram): an inference chain of 8 convs at a
   budget of its parameters, 1.5 x its own live peak and room for the calibration's samples. Every program the search builds fits it, and none has a live peak
   above that (the calibration program took its sites' samples at the end, every sampled tensor stashed until then: winding
   infer at 192^3, 35.9 GB against the step's 6.9) */
static double chain_run(float *out)
{
    enum { C = 16, D = 64, L = 6 };
    static float x[C * D * D * D];
    uint64_t h = 11;
    for (int i = 0; i < C * D * D * D; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-53 * 2 - 1);
    nt W[L];
    for (int l = 0; l < L; l++) {
        char nm[16];
        snprintf(nm, sizeof nm, "cw%d", l);   /* (6 layers of 16 MB activations: each site's sample ~1 MB) */
        W[l] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3});
        nt_init_he(W[l], C * 27, 20 + l);
    }
    nt_step_begin();
    nt y = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, x);
    for (int l = 0; l < L; l++) y = nt_silu(nt_group_norm(nt_conv(y, W[l], nullptr, (int[]){1, 1, 1}, nullptr, 1), 4, nullptr, nullptr, 1e-5));
    nt_out(y, out);
    nt_step_end();
    double sum = 0;
    for (int i = 0; i < C * D * D * D; i++) sum += out[i];
    nt_free_all();
    return sum;
}
static int test_prec_search_vram(void)
{
    if (nwc_backend() == BK_REF) return printf("  (a compiled backend's test)\n"), NWC_SKIP;
    static float o[16 * 64 * 64 * 64];
    setenv("NWC_PREC", "f32", 1);
    nwc_plan_max_live = 0;
    chain_run(o);
    const int64_t live = nwc_plan_max_live, par = (int64_t)6 * 16 * 16 * 27 * 4;
    setenv("NWC_PREC", "search", 1), setenv("NWC_PREC_CACHE", "0", 1);
    char bud[48];   /* (a key of this process's own, as prec_search's) */
    snprintf(bud, sizeof bud, "0.2%05d", (int)(getpid() % 10000) * 10 + 2);
    setenv("NWC_PREC_BUDGET", bud, 1);
    nt_set_vram(par + live * 3 / 2 + (int64_t)(32 << 20));   /* (and room for the calibration's samples, its outputs) */
    nwc_plan_max_live = 0, nwc_plan_nover = 0;
    int n0, n1;
    nwc_prec_last(&n0);
    chain_run(o);
    const int64_t smp = (int64_t)strlen(nwc_prec_last(&n1)) * (1 << 20);   /* (the calibration's outputs: a sample a site, 2^18 floats at most) */
    const int64_t ml = nwc_plan_max_live;
    const int nover = nwc_plan_nover;
    nt_set_vram(-1);
    unsetenv("NWC_PREC"), unsetenv("NWC_PREC_CACHE"), unsetenv("NWC_PREC_BUDGET");
    const int bad = n1 != n0 + 1 || nover || ml > live * 3 / 2 + smp;
    printf("  the step's live peak %.2f MB; searched (%d) at a budget of %.2f MB: the largest live peak of its programs %.2f MB (at most %.2f), %d over the budget%s\n",
           live / 1e6, n1 - n0, (par + live * 3 / 2 + (int64_t)(32 << 20)) / 1e6, ml / 1e6, (live * 3 / 2 + smp) / 1e6, nover, bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(prec_search_vram, NWC_T_QUICK);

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

/* NWC_PREC=auto: a training graph not in the table takes the rules (the bf16 baseline: stored f32, bf16 weights); with a table
   line for its signature (NWC_PREC_TABLE) it takes that choice, and trains as the choice forced does. Keyed by the site
   signature, the line serves a batch of 3 sheets and one of 4 (graphs that differ outside the sites) */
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
    int bad = !ns || strspn(ru, "fb") != (size_t)ns || !strchr(ru, 'b');
    for (int i = 0; i < ns; i++) tab[i] = ru[i] == 'b' ? "b84"[i % 3] : "f84"[i % 3];
    tab[ns] = 0;
    snprintf(fn, sizeof fn, "%s/prectab-%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    FILE *f = fopen(fn, "w");
    if (!f) return printf("  %s: not written\n", fn), 1;
    fprintf(f, "# a test's table\nnet train %016llx %d %s\n", (unsigned long long)sig, ns, tab), fclose(f);
    setenv("NWC_PREC_TABLE", fn, 1);
    const double ca = run(S, lc);
    int hit = !strcmp(nwc_prec_last(nullptr), tab);
    /* the site signature: a line keyed by it serves 3 sheets and 4 */
    float ls[S];
    sheets = 3, run(1, ls);
    const uint64_t g3 = nwc_prec_last_sig(), s3 = nwc_prec_last_ssig();
    f = fopen(fn, "w");
    if (!f) return printf("  %s: not written\n", fn), 1;
    fprintf(f, "net train %016llx %d %s\n", (unsigned long long)s3, ns, tab), fclose(f);
    sheets = 4, run(1, ls);
    const int h4 = !strcmp(nwc_prec_last(nullptr), tab);
    const uint64_t g4 = nwc_prec_last_sig(), s4 = nwc_prec_last_ssig();
    sheets = 3, run(1, ls);
    const int h3 = !strcmp(nwc_prec_last(nullptr), tab);
    sheets = 0;
    printf("  3 sheets: graph %016llx, sites %016llx; 4: %016llx, %016llx; the line taken %d %d\n", (unsigned long long)g3, (unsigned long long)s3,
           (unsigned long long)g4, (unsigned long long)s4, h3, h4);
    hit &= h3 && h4 && s3 == s4 && g3 != g4;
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

/* NWC_PREC=auto's step 0 against f32: conv, self-attention over the voxels as tokens, conv head (the winding surface model's
   shape in small). auto's loss and gradients must stay within k = 10 x bf16's deviation from f32 (floor 1e-4 relative): the
   rules' mx4 training moved the winding model's step-0 loss 26% from f32 (bf16 1.8e-3) while nothing checked it */
static double attn_step(float *grad_rms)
{
    enum { N = 1, CI = 4, C = 32, D = 8, T = D * D * D };
    static float x[N * CI * T], t[N * T];
    uint64_t h = 11;
    for (int i = 0; i < N * CI * T; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (float)((double)(h >> 11) * 0x1p-53 * 2 - 1);
    for (int i = 0; i < N * T; i++) h = nwc_hash(h, (uint64_t)i), t[i] = (float)((h >> 11) & 1);
    nt W1 = nt_param("w1", 5, (int64_t[]){C, CI, 3, 3, 3}), Wq = nt_param("wq", 2, (int64_t[]){C, C}), Wk = nt_param("wk", 2, (int64_t[]){C, C});
    nt Wv = nt_param("wv", 2, (int64_t[]){C, C}), W2 = nt_param("w2", 5, (int64_t[]){C, C, 3, 3, 3}), W3 = nt_param("w3", 5, (int64_t[]){1, C, 1, 1, 1});
    nt ps[6] = {W1, Wq, Wk, Wv, W2, W3};
    nt_init_he(W1, CI * 27, 1), nt_init_he(Wq, C, 2), nt_init_he(Wk, C, 3), nt_init_he(Wv, C, 4), nt_init_he(W2, C * 27, 5), nt_init_he(W3, C, 6);
    nt_opt o;   /* (a training step: the optimizer's updates are what make it one to auto) */
    nt_opt_init(&o, NT_ADAMW, 6, ps);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){N, CI, D, D, D}, x), Tg = nt_input(NT_F32, 5, (int64_t[]){N, 1, D, D, D}, t);
    nt y = nt_silu(nt_group_norm(nt_conv(X, W1, nullptr, (int[]){1, 1, 1}, nullptr, 1), 4, nullptr, nullptr, 1e-5));
    nt tk = nt_permute(nt_reshape(y, 3, (int64_t[]){N, C, T}), (int[]){0, 2, 1});   /* [N, T, C] */
    nt a = nt_attention(nt_linear(tk, Wq, nullptr), nt_linear(tk, Wk, nullptr), nt_linear(tk, Wv, nullptr), nullptr);
    y = nt_add(y, nt_reshape(nt_permute(a, (int[]){0, 2, 1}), 5, (int64_t[]){N, C, D, D, D}));
    y = nt_silu(nt_group_norm(nt_conv(y, W2, nullptr, (int[]){1, 1, 1}, nullptr, 1), 4, nullptr, nullptr, 1e-5));
    y = nt_conv(y, W3, nullptr, (int[]){0, 0, 0}, nullptr, 1);
    nt L = nt_mse(nt_sigmoid(y), Tg), g[6];
    nt_grad(L, 6, ps, g);
    float loss;
    nt_out(L, &loss);
    float *gv[6];
    for (int p = 0; p < 6; p++) gv[p] = malloc(sizeof(float) * (size_t)nt_numel(ps[p])), nt_out(g[p], gv[p]);
    nt_opt_step(&o, g);
    nt_step_end();
    nt_opt_free(&o);
    for (int p = 0; p < 6; p++) {
        double s = 0;
        for (int64_t i = 0; i < nt_numel(ps[p]); i++) s += (double)gv[p][i] * gv[p][i];
        grad_rms[p] = (float)sqrt(s / (double)nt_numel(ps[p]));
        free(gv[p]);
    }
    nt_free_all();
    return loss;
}
static int test_prec_auto_step0(void)
{
    if (nwc_backend() != BK_GPU) return printf("  (the GPU's: auto is bf16 / MX there)\n"), NWC_SKIP;
    float gf[6], gb[6], ga[6];
    setenv("NWC_PREC", "f32", 1), setenv("NWC_GEMM", "f32", 1);
    const double lf = attn_step(gf);
    setenv("NWC_GEMM", "bf16", 1);
    const double lb = attn_step(gb);
    unsetenv("NWC_GEMM"), setenv("NWC_PREC", "auto", 1);
    const double la = attn_step(ga);
    char as[4096];
    snprintf(as, sizeof as, "%s", nwc_prec_last(nullptr));
    double db = fabs(lb - lf) / fabs(lf), da = fabs(la - lf) / fabs(lf);
    for (int p = 0; p < 6; p++) db = fmax(db, fabs(gb[p] - gf[p]) / gf[p]), da = fmax(da, fabs(ga[p] - gf[p]) / gf[p]);
    const double bound = 10 * fmax(db, 1e-4);
    const int bad = !(da <= bound);
    printf("  auto %s: loss %.6f, bf16 %.6f, f32 %.6f; deviation (loss, gradient rms) auto %.2e, bf16 %.2e, bound %.2e%s\n", as, la, lb, lf, da, db,
           bound, bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(prec_auto_step0, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_PREC and NWC_GEMM itself) */
