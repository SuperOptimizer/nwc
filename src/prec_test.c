/* NWC_PREC=search: a small GN conv net trains a few steps under the search; its choice, forced, reproduces the run (the
   search's trials leave the parameters as they were), and a second run takes the choice from the cache. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "jit.h"
#include "joint.h"
#include "prec.h"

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

/* NWC_JOINT=1 where its f32 programs do not fit the device (here: as if it had 64 KB free): no search, a line that says so, and the steps
   train as they do without NWC_JOINT, under the formats the run has and under NWC_PREC=auto. The run ended there (mega2 on 16 GB) */
static int joint_nofit(void)
{
    enum { S = 3 };
    float la[S], lb[S];
    int n0, n1;
    const int gemm = getenv("NWC_GEMM") != nullptr, autop = nwc_prec_auto();
    const double ca = run(S, la);
    nwc_joint_last(&n0);
    setenv("NWC_JOINT", "1", 1), setenv("NWC_JOINT_CACHE", "0", 1), setenv("NWC_VRAM", "0", 1);
    if (!gemm) unsetenv("NWC_GEMM");
    nwc_vram_free_test = 65536;
    const double cb = run(S, lb);
    char rep[1200];
    snprintf(rep, sizeof rep, "%s", nwc_joint_last(&n1));
    nwc_vram_free_test = -1;
    unsetenv("NWC_JOINT"), unsetenv("NWC_JOINT_CACHE"), unsetenv("NWC_VRAM");
    if (!gemm) unsetenv("NWC_GEMM");
    nwc_joint_reset();
    const double tol = autop ? 1e-3 : 0.05;   /* (NWC_ACT or NWC_GEMM set: the first step, begun under the search, is f32) */
    int bad = nwc_joint_gaveup() || n1 != n0 || !strstr(rep, "not searched");
    for (int s = 0; s < S; s++) bad |= !(fabs(la[s] - lb[s]) <= tol * fabs(la[s]));
    bad |= !(fabs(ca - cb) <= 0.05 * fabs(ca));
    printf("  %s\n  losses %.6f %.6f %.6f / with NWC_JOINT %.6f %.6f %.6f, params %.9g / %.9g%s\n", rep, la[0], la[1], la[2], lb[0], lb[1], lb[2], ca, cb,
           bad ? " FAIL" : "");
    return bad;
}
static int test_joint_nofit(void)
{
    if (nwc_backend() != BK_GPU) return printf("  (a GPU's test)\n"), NWC_SKIP;
    int bad = joint_nofit();
    const char *e = getenv("NWC_PREC");
    char was[32];
    snprintf(was, sizeof was, "%s", e ? e : "");
    setenv("NWC_PREC", "auto", 1);
    bad |= joint_nofit();
    e ? setenv("NWC_PREC", was, 1) : unsetenv("NWC_PREC");
    return bad;
}
NWC_TEST_F(joint_nofit, NWC_T_QUICK);

/* NWC_PREC=search where its f32 calibration does not fit: no search, and the steps train as under NWC_PREC=auto; with NWC_GEMM=f32 set, which
   auto gives way to, as in f32 */
static int test_prec_nofit(void)
{
    if (nwc_backend() != BK_GPU) return printf("  (a GPU's test)\n"), NWC_SKIP;
    enum { S = 3 };
    static const char *const var[] = {"NWC_ACT", "NWC_GEMM", "NWC_PREC", "NWC_GRAPHOPT"};
    char was[4][64];
    int set[4], bad = 0;
    for (int i = 0; i < 4; i++) {
        const char *e = getenv(var[i]);
        set[i] = e != nullptr, snprintf(was[i], sizeof was[i], "%s", e ? e : ""), unsetenv(var[i]);
    }
    for (int f32 = 0; f32 < 2; f32++) {
        float la[S], lb[S];
        int n0, n1;
        f32 ? setenv("NWC_GEMM", "f32", 1) : unsetenv("NWC_GEMM");
        setenv("NWC_PREC", f32 ? "f32" : "auto", 1);
        const double ca = run(S, la);
        if (!f32) unsetenv("NWC_GEMM");   /* (auto set it) */
        setenv("NWC_PREC", "search", 1), setenv("NWC_PREC_CACHE", "0", 1), setenv("NWC_VRAM", "0", 1);
        nwc_prec_last(&n0);
        nwc_vram_free_test = 65536;
        const double cb = run(S, lb);
        nwc_vram_free_test = -1;
        nwc_prec_last(&n1);
        const char *g = getenv("NWC_GEMM");
        int b = n1 != n0 || nwc_prec_nofit() || !g || strcmp(g, f32 ? "f32" : "bf16");
        unsetenv("NWC_PREC_CACHE"), unsetenv("NWC_VRAM");
        for (int s = 0; s < S; s++) b |= !(fabs(la[s] - lb[s]) <= 1e-3 * fabs(la[s]));
        b |= !(fabs(ca - cb) <= 0.05 * fabs(ca));
        printf("  %s: losses %.6f %.6f %.6f / with NWC_PREC=search %.6f %.6f %.6f, params %.9g / %.9g, %d searches%s\n", f32 ? "NWC_GEMM=f32" : "auto", la[0], la[1],
               la[2], lb[0], lb[1], lb[2], ca, cb, n1 - n0, b ? " FAIL" : "");
        bad |= b;
    }
    for (int i = 0; i < 4; i++) set[i] ? setenv(var[i], was[i], 1) : unsetenv(var[i]);
    return bad;
}
NWC_TEST_F(prec_nofit, NWC_T_QUICK);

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

/* NWC_CONV_FP8's staged conv operands are sites numbered after the rest (graph.c staged_late): a "#i" set line from a dump made
   without it names the same site with it. a7da's job 535 made its sets from a dump without the knob, ran them with it and the
   attention fp8 lines ("#i 44444") landed on conv activations and weights: +1 % loss. Under NWC_ATTN_FP8: the dump with the
   knob keeps the other sites' lines (index, kind, voxels, op, name), the attention's line at 4 changes that site's format
   alone - named "@name", and as "#i" under the dump without the knob's "index N <hex>" line (prec.c site_set) */
static char dump_index[64];   /* (the last dump's "index N <hex>" line) */
static int site_dump(const char *fn, char lines[][160], int cap)
{
    FILE *f = fopen(fn, "r");
    if (!f) return -1;
    char buf[512];
    int n = 0, sec = 0;
    while (fgets(buf, sizeof buf, f) && n < cap) {
        if (buf[0] == '#') {
            if (++sec > 1) break;
            continue;
        }
        buf[strcspn(buf, "\n")] = 0;
        if (!strncmp(buf, "index ", 6)) {
            snprintf(dump_index, sizeof dump_index, "%s", buf);
            continue;
        }
        snprintf(lines[n++], 160, "%s", buf);
    }
    fclose(f);
    return n;
}
static char site_fmt(const char *l, char *rest, size_t n)   /* (the line's format field; the line without it) */
{
    int i = 0, k = 0;
    char fm = 0;
    while (*l == ' ') l++;
    for (int fld = 0; *l && fld < 3; fld++) {
        const char *e = strchr(l, ' ');
        const int len = e ? (int)(e - l) : (int)strlen(l);
        if (fld == 2) fm = *l;
        else k += snprintf(rest + k, n - (size_t)k, "%.*s ", len, l);
        l += len, i++;
        while (*l == ' ') l++;
    }
    snprintf(rest + k, n - (size_t)k, "%s", l);
    return fm;
}
static int test_prec_late_sites(void)
{
    if (nwc_backend() != BK_GPU) return printf("  (the GPU's: the staged conv operands)\n"), NWC_SKIP;
    enum { CAP = 512 };
    static char la[CAP][160], lb[CAP][160], lc[CAP][160], ld[CAP][160];
    char ixa[64];
    char fa[600], fb[600], fc[600], fs[600];
    const char *td = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    snprintf(fa, sizeof fa, "%s/late-a-%d", td, (int)getpid()), snprintf(fb, sizeof fb, "%s/late-b-%d", td, (int)getpid());
    snprintf(fc, sizeof fc, "%s/late-c-%d", td, (int)getpid()), snprintf(fs, sizeof fs, "%s/late-s-%d", td, (int)getpid());
    float g[6];
    /* (not under NWC_GRAPHOPT: its rewrites of the same graph differ run to run, the dumps with them) */
    char go[64] = "";
    if (getenv("NWC_GRAPHOPT")) snprintf(go, sizeof go, "%s", getenv("NWC_GRAPHOPT"));
    unsetenv("NWC_GRAPHOPT");
    setenv("NWC_PREC", "auto", 1), setenv("NWC_GEMM", "bf16", 1), setenv("NWC_ATTN_FP8", "1", 1);
    setenv("NWC_PREC_SITES", fa, 1), attn_step(g);
    setenv("NWC_CONV_FP8", "1", 1), setenv("NWC_PREC_SITES", fb, 1), attn_step(g);
    const int na = site_dump(fa, la, CAP);
    snprintf(ixa, sizeof ixa, "%s", dump_index);
    const int nb = site_dump(fb, lb, CAP);
    int at = -1, bad = na <= 0 || nb <= na, moved = 0;
    for (int i = 0; i < na && !bad; i++) {
        char ra[160], rb[160];
        site_fmt(la[i], ra, sizeof ra), site_fmt(lb[i], rb, sizeof rb);
        if (strcmp(ra, rb)) moved++, printf("  site %d moved: \"%s\" -> \"%s\"\n", i, la[i], lb[i]);
        if (strstr(ra, " attn") && at < 0) at = i;
    }
    bad |= moved || at < 0;
    int nc = -1, other = 0;
    char fat = 0, fad = 0;
    const char *key = at >= 0 ? strstr(la[at], "key=") : nullptr;
    bad |= !key || !ixa[0];
    for (int pass = 0; pass < 2 && !bad; pass++) {   /* the attention's line at 4, with the knob: by name, then by index */
        FILE *f = fopen(fs, "w");
        if (!f) return printf("  %s: not written\n", fs), 1;
        if (pass) fprintf(f, "%s\n#%d 44444\n", ixa, at);
        else fprintf(f, "@%s 44444\n", key + 4);
        fclose(f);
        setenv("NWC_PREC_SET", fs, 1), setenv("NWC_PREC_SITES", fc, 1), attn_step(g);
        char (*l)[160] = pass ? ld : lc;
        nc = site_dump(fc, l, CAP);
        bad |= nc != nb;
        for (int i = 0; i < nb && nc == nb; i++) {
            char rb[160], rc[160];
            const char b = site_fmt(lb[i], rb, sizeof rb), c = site_fmt(l[i], rc, sizeof rc);
            if (i == at) *(pass ? &fad : &fat) = c;
            else if (b != c || strcmp(rb, rc)) other++, printf("  site %d changed: \"%s\" -> \"%s\"\n", i, lb[i], l[i]);
        }
        bad |= other || (pass ? fad : fat) != '4';
    }
    unsetenv("NWC_PREC_SET"), unsetenv("NWC_PREC_SITES"), unsetenv("NWC_CONV_FP8"), unsetenv("NWC_ATTN_FP8"), unsetenv("NWC_GEMM");
    if (go[0]) setenv("NWC_GRAPHOPT", go, 1);
    unlink(fa), unlink(fb), unlink(fc), unlink(fs);
    printf("  sites %d, with NWC_CONV_FP8 %d (%d moved); the attention site %d at 4: by name '%c', by index '%c'; %d others changed%s\n", na, nb, moved,
           at, fat ? fat : '-', fad ? fad : '-', other, bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(prec_late_sites, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_PREC, NWC_GEMM and the knobs itself) */

/* a stored conv output read by two reductions over z (ink9um's depth fusion: sum and amax, map-sized outputs) and one conv
   stays f32 in the search's candidates (fp8 or bf16 decoded one element at a time by the reductions costs more than the conv
   saves); with NWC_PREC_MAPRED=0, or read by convs only, it takes the candidate's format (fp8, bf16) */
static int mapred_cands(int zred, int off, char *fp8, char *bf)
{
    enum { N = 1, CI = 4, C = 32, D = 8 };
    static float x[N * CI * D * D * D];
    nt W1 = nt_param("w1", 5, (int64_t[]){C, CI, 3, 3, 3}), W2 = nt_param("w2", 5, (int64_t[]){C, C, 3, 3, 3});
    nt_init_he(W1, CI * 27, 1), nt_init_he(W2, C * 27, 2);
    if (off) setenv("NWC_PREC_MAPRED", "0", 1);
    setenv("NWC_PREC_FORCE", "f", 1);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){N, CI, D, D, D}, x);
    nt f = nt_silu(nt_group_norm(nt_conv(X, W1, nullptr, (int[]){1, 1, 1}, nullptr, 1), 4, nullptr, nullptr, 1e-5));
    nt y = nt_conv(f, W2, nullptr, (int[]){1, 1, 1}, nullptr, 1);
    if (zred) y = nt_add(nt_add(y, nt_sum(f, 1u << 2, 1)), nt_amax(f, 1u << 2, 1));
    static float o[N * C * D * D * D];
    nt_out(y, o);
    psite *S;
    const int ns = nwc_psites(0, nullptr, &S);
    for (int i = 0; i < ns; i++) S[i].p = '8';   /* (as calibrated: fp8 within the budget everywhere) */
    char *cand[NWC_PREC_NC];
    nwc_prec_cands(S, ns, nullptr, cand);
    int k = ns - 1;   /* (the last stored activation site: conv 1's output, the group norm's input) */
    while (k >= 0 && S[k].kind != S_ACT) k--;
    *fp8 = k >= 0 ? cand[1][k] : '?', *bf = k >= 0 ? cand[0][k] : '?';
    for (int c = 0; c < NWC_PREC_NC; c++) free(cand[c]);
    free(S);
    nt_step_end();
    unsetenv("NWC_PREC_FORCE"), unsetenv("NWC_PREC_MAPRED");
    nt_free_all();
    return ns;
}
static int test_prec_mapred(void)
{
    char a, b, c, a0, b0, c0;
    mapred_cands(1, 0, &a, &a0), mapred_cands(1, 1, &b, &b0), mapred_cands(0, 0, &c, &c0);
    const int bad = a != 'f' || b != '8' || c != '8' || a0 != 'f' || b0 != 'b' || c0 != 'b';
    printf("  the site in the fp8 / bf16 candidates: z-reduced %c %c, rule off %c %c, convs only %c %c%s\n", a, a0, b, b0, c, c0, bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(prec_mapred, NWC_T_QUICK | NWC_T_PLAIN);

/* one tensor read by two convs, a site each (graph.c nt_conv): stored once in their common format (prec.c apply), one kernel
   fewer than NWC_PREC_DEDUP=0, the same values */
static int dedup_run(float *o)
{
    enum { D = 8 };
    static float x[8 * D * D * D], w[4][8 * 8 * 27];
    for (int i = 0; i < 8 * D * D * D; i++) x[i] = (float)sin(i * 0.37);
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 8 * 8 * 27; i++) w[j][i] = 0.1f * (float)cos(i * 0.71 + j);
    nt W[4];
    for (int j = 0; j < 4; j++) {
        char nm[8];
        snprintf(nm, sizeof nm, "dw%d", j);
        W[j] = nt_param(nm, 5, (int64_t[]){8, 8, 3, 3, 3}), nt_param_set(W[j], w[j]);
    }
    const int p1[3] = {1, 1, 1};
    nt_step_begin();
    /* (a stem and a last conv: the head's sites keep their rule's format) */
    nt h = nt_silu(nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, 8, D, D, D}, x), W[0], nullptr, p1, nullptr, 1));
    nt y = nt_silu(nt_add(nt_conv(h, W[1], nullptr, p1, nullptr, 1), nt_conv(h, W[2], nullptr, p1, nullptr, 1)));
    nt_out(nt_conv(y, W[3], nullptr, p1, nullptr, 1), o);
    nt_step_end();
    const int nk = nt_mem_last().kernels;
    nt_free_all();
    return nk;
}
static int test_prec_dedup(void)
{
    if (nwc_backend() == BK_REF) return printf("  (a compiled backend's test)\n"), NWC_SKIP;
    static float o[2][8 * 512];
    char fs[600];
    snprintf(fs, sizeof fs, "%s/precdd-%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    FILE *f = fopen(fs, "w");
    if (!f) return printf("  %s: not written\n", fs), 1;
    fprintf(f, "* 8.8.8\n"), fclose(f);
    setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", fs, 1);
    const int k1 = dedup_run(o[0]);
    setenv("NWC_PREC_DEDUP", "0", 1);
    const int k0 = dedup_run(o[1]);
    unsetenv("NWC_PREC_DEDUP"), unsetenv("NWC_PREC_SET"), unsetenv("NWC_PREC"), unlink(fs);
    double d = 0;
    for (int i = 0; i < 8 * 512; i++) d = fmax(d, fabs(o[0][i] - o[1][i]));
    printf("  %d kernels (%d with NWC_PREC_DEDUP=0), max difference %.1e\n", k1, k0, d);
    return !(k1 == k0 - 1 && d < 1e-6);
}
NWC_TEST_F(prec_dedup, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_PREC itself) */

/* a NWC_PREC_SET line under "train:" leaves an inference graph as no set does, one under "infer:" sets it as the bare line does:
   dedup_run's outputs bit for bit */
static int test_prec_set_mode(void)
{
    if (nwc_backend() == BK_REF) return printf("  (a compiled backend's test)\n"), NWC_SKIP;
    static float o[5][8 * 512];
    const char *lines[4] = {nullptr, "train:* 8.8.8", "* 8.8.8", "infer:* 8.8.8"};
    char fs[600];
    snprintf(fs, sizeof fs, "%s/precmode-%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    setenv("NWC_PREC", "auto", 1);
    for (int a = 0; a < 4; a++) {
        if (lines[a]) {
            FILE *f = fopen(fs, "w");
            if (!f) return printf("  %s: not written\n", fs), 1;
            fprintf(f, "%s\n", lines[a]), fclose(f), setenv("NWC_PREC_SET", fs, 1);
        } else
            unsetenv("NWC_PREC_SET");
        dedup_run(o[a]);
    }
    unsetenv("NWC_PREC_SET");
    nt_prec_file("=train:* f.f.f; * 8.8.8");   /* (the lines themselves, no file) */
    dedup_run(o[4]);
    nt_prec_file(nullptr);
    unsetenv("NWC_PREC"), unlink(fs);
    int same01 = 1, same23 = 1, diff02 = 0, same24 = 1;
    for (int i = 0; i < 8 * 512; i++)
        same01 &= o[0][i] == o[1][i], same23 &= o[2][i] == o[3][i], same24 &= o[2][i] == o[4][i], diff02 |= o[0][i] != o[2][i];
    printf("  train: line on an inference graph %s, infer: line %s, the bare line changes it: %s, given as text: %s\n", same01 ? "ignored" : "APPLIED",
           same23 ? "applied" : "DIFFERS", diff02 ? "yes" : "no", same24 ? "the same" : "DIFFERS");
    return !(same01 && same23 && diff02 && same24);
}
NWC_TEST_F(prec_set_mode, NWC_T_QUICK | NWC_T_PLAIN);

/* a transformer MLP's saved tensors as sites (NWC_TOK_SITES=1, graph.c nt_act_store): fc1's output m [T][2H] (SwiGLU's backward
   reads both halves) and fc2's input stored e4m3 in blocks of 32 along the features ("* 8.8.8"): a store kernel each (12 kernels,
   11 without the sites: a map they replace), the weight gradients within e4m3's rounding of the f32 ones (3%: the backward reads
   the stored copies) */
static int tok_run(int sites, float *gw)
{
    enum { T = 1024, C = 64, H = 96 };
    static float x[T * C], w1[2 * H * C], w2[C * H];
    for (int i = 0; i < T * C; i++) x[i] = (float)sin(i * 0.37);
    for (int i = 0; i < 2 * H * C; i++) w1[i] = 0.1f * (float)cos(i * 0.71);
    for (int i = 0; i < C * H; i++) w2[i] = 0.1f * (float)sin(i * 0.53 + 1);
    if (sites) setenv("NWC_TOK_SITES", "1", 1);
    nt W1 = nt_param("tw1", 2, (int64_t[]){2 * H, C}), W2 = nt_param("tw2", 2, (int64_t[]){C, H});
    nt_param_set(W1, w1), nt_param_set(W2, w2);
    nt_step_begin();
    nt m = nt_act_store(nt_matmul(nt_input(NT_F32, 3, (int64_t[]){1, T, C}, x), nt_transpose(W1, 0, 1)));
    nt h = nt_act_store(nt_mul(nt_silu(nt_slice(m, (int64_t[]){0, 0, 0}, (int64_t[]){1, T, H})), nt_slice(m, (int64_t[]){0, 0, H}, (int64_t[]){1, T, 2 * H})));
    nt y = nt_matmul(h, nt_transpose(W2, 0, 1)), g[2];
    nt_grad(nt_sum_all(nt_square(y)), 2, (nt[]){W1, W2}, g);
    nt_out(g[0], gw), nt_out(g[1], gw + 2 * H * C);
    nt_step_end();
    const int nk = nt_mem_last().kernels;
    nt_free_all();
    unsetenv("NWC_TOK_SITES");
    return nk;
}
static int test_tok_sites(void)
{
    if (nwc_backend() == BK_REF) return printf("  (a compiled backend's test)\n"), NWC_SKIP;
    enum { NG = 2 * 96 * 64 + 64 * 96 };
    static float g[2][NG];
    char fs[600];
    snprintf(fs, sizeof fs, "%s/prectok-%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    FILE *f = fopen(fs, "w");
    if (!f) return printf("  %s: not written\n", fs), 1;
    fprintf(f, "* 8.8.8\n"), fclose(f);
    setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", fs, 1);
    const int k1 = tok_run(1, g[1]), k0 = tok_run(0, g[0]);
    unsetenv("NWC_PREC_SET"), unsetenv("NWC_PREC"), unlink(fs);
    double d = 0, a = 0;
    for (int i = 0; i < NG; i++) d = fmax(d, fabs(g[0][i] - g[1][i])), a = fmax(a, fabs(g[0][i]));
    printf("  %d kernels (%d without the sites), weight gradients off by up to %.3g of their largest %.3g\n", k1, k0, d / a, a);
    return !(k1 >= k0 && d > 0 && d < 0.08 * a);   /* (the sites' stores a kernel of their own, or under NWC_GRAPHOPT=1 their producers': as many) */
}
NWC_TEST_F(tok_sites, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_PREC itself) */
/* the emulated 4-bit GEMM sites (prec.c emu_gemm: m mx4, v nvfp4, rounded in a graph pass before a bf16 GEMM; NWC_EMU_HAD the
   Walsh-Hadamard rotation along K, NWC_EMU_SR stochastic rounding of a gradient operand): a GEMM A [96][128] x B [128][64] with
   outliers against its f32 product. e2m1's relative error a value is up to 2^-2: the product's relative (Frobenius) error lands
   within [0.01, 0.35] (mx4 0.24 here: a 32 with an outlier crushes the rest); nvfp4's finer scales below mx4's; the rotation keeps the product (an error of the same order, not of a
   wrong transform: an operand rotated on one side only is ~1.4); had "16": the 16-point rotation (NWC_EMU_HADN), "w2d": nvfp4's
   16 x 16 weight tiles (NWC_EMU_W2D: B, a forward's weight, scaled a tile, its error of the same order) */
static double emu_err(const char *c, const char *had)
{
    enum { M = 96, K = 128, N = 64 };
    static float o[M * N], r[M * N];
    setenv("NWC_GEMM_SITES", "1", 1), setenv("NWC_PREC_FORCE", c, 1);
    if (had && !strcmp(had, "w2d")) setenv("NWC_EMU_W2D", "1", 1);
    else if (had) setenv("NWC_EMU_HAD", "1", 1), setenv("NWC_EMU_HADN", had, 1);
    nt_step_begin();
    nt A = nt_mul(nt_adds(nt_rand(2, (int64_t[]){M, K}, 11), -0.5), nt_adds(nt_muls(nt_lt(nt_const(0.97), nt_rand(2, (int64_t[]){M, K}, 12)), 30), 1));
    nt B = nt_adds(nt_rand(2, (int64_t[]){K, N}, 13), -0.5);
    nt_out(nt_matmul(A, B), o), nt_out(nt_matmul_f32(A, B), r);
    nt_step_end();
    unsetenv("NWC_GEMM_SITES"), unsetenv("NWC_PREC_FORCE"), unsetenv("NWC_EMU_HAD"), unsetenv("NWC_EMU_HADN"), unsetenv("NWC_EMU_W2D");
    nt_free_all();
    double e = 0, s = 0;
    for (int i = 0; i < M * N; i++) e += (double)(o[i] - r[i]) * (o[i] - r[i]), s += (double)r[i] * r[i];
    return sqrt(e / s);
}
static int test_prec_emu4(void)
{
    const double eb = emu_err("b", nullptr), em = emu_err("m", nullptr), ev = emu_err("v", nullptr), eh = emu_err("m", "32"), evh = emu_err("v", "32");
    const double e16 = emu_err("v", "16"), ew = emu_err("v", "w2d");
    const int bad = !(eb < 0.01) || !(em > 0.01 && em < 0.35) || !(ev > 0.005 && ev < em) || !(eh > 0.005 && eh < 0.35) || !(evh > 0.002 && evh < 0.25) ||
                    !(e16 > 0.002 && e16 < 0.25) || !(ew > 0.002 && ew < 0.25);
    printf("  relative error of the product: bf16 %.4f, mx4 %.4f, nvfp4 %.4f, mx4 rotated %.4f, nvfp4 rotated %.4f (16-point %.4f), nvfp4 2D weight tiles %.4f%s\n",
           eb, em, ev, eh, evh, e16, ew, bad ? " FAIL" : "");
    return bad;
}
NWC_TEST_F(prec_emu4, NWC_T_QUICK | NWC_T_PLAIN);
