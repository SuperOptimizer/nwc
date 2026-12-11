/* The memory planner: a training step under a budget below its live-range peak (recomputation, host offload, both) gives
   the unplanned step's loss and gradients, and its arena fits the budget. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "jit.h"

enum { NL = 5, C = 8, S = 16, NB = 2 };

static nt W[NL], G[NL], Bi[NL];
static int tails;   /* (plan_hfuse: every layer's activation out again at the step's end, alike small maps lower.c hfuse merges) */
static float ys[2][NL][NB * C * S * S * S], (*ycur)[NB * C * S * S * S];

/* a conv - GN - relu stack and a loss; loss into *l, the gradients into g */
static void step(float *l, float **g)
{
    static float x[NB * S * S * S];
    for (int i = 0; i < NB * S * S * S; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    const int pad[3] = {1, 1, 1};
    nt_step_begin();
    nt h = nt_input(NT_F32, 5, (int64_t[]){NB, 1, S, S, S}, x), hs[NL];
    for (int i = 0; i < NL; i++) {
        h = nt_conv(h, W[i], nullptr, pad, nullptr, 1);
        h = nt_relu(nt_group_norm(h, 2, G[i], Bi[i], 1e-5));
        hs[i] = h;
    }
    nt loss = nt_mean_all(nt_square(nt_sub(h, nt_const(0.5))));
    nt ps[3 * NL], gs[3 * NL];
    for (int i = 0; i < NL; i++) ps[3 * i] = W[i], ps[3 * i + 1] = G[i], ps[3 * i + 2] = Bi[i];
    nt_grad(loss, 3 * NL, ps, gs);
    nt_out(loss, l);
    for (int i = 0; i < 3 * NL; i++) nt_out(gs[i], g[i]);
    for (int i = 0; i < tails; i++) nt_out(nt_tanh(hs[i]), ycur[i]);
    nt_step_end();
}

/* the backend NWC_BACKEND names (an earlier test may have left another) */
static int env_backend(void)
{
    nwc_set_backend(nwc_backend_default());
    return nwc_backend();
}

/* the budget the tests set, in percent of the live peak: a remedy's reach. Under NWC_ACT's formats the stored activations
   (what is recomputed or offloaded) shrink 4-8x while the backward's f32 working set at the peak (a data gradient and its
   conv's operands) stays: offloading reaches ~66% (fp8) to ~73% (mx4) of the peak; recomputing, nothing (it still runs, the
   budget unmet: stored() skips that check) */
static int stored(void) { return nwc_act_eps() > 0; }
static int reach(int re) { return stored() ? (re ? 99 : 80) : re ? 75 : 60; }

static double maxrel(const float *a, const float *b, int64_t n)
{
    double m = 0, s = 0;
    for (int64_t i = 0; i < n; i++) s = fmax(s, fabs(a[i]));
    for (int64_t i = 0; i < n; i++) m = fmax(m, fabs(a[i] - b[i]) / (s + 1e-12));
    return m;
}

static int budget_run(void)
{
    /* (the chunked weight gradients' partials, lower.c conv_partials: 0.44 MB live for a kernel and its sum, which no remedy
       shrinks, more than these small budgets leave; the atomic form here, the environment restored after the test) */
    setenv("NWC_WG_ATOMIC", "1", 1);
    if (env_backend() == BK_REF) return NWC_SKIP;
    for (int i = 0; i < NL; i++) {
        char nm[3][16];
        snprintf(nm[0], 16, "w%d", i), snprintf(nm[1], 16, "g%d", i), snprintf(nm[2], 16, "b%d", i);
        W[i] = nt_param(nm[0], 5, (int64_t[]){C, i ? C : 1, 3, 3, 3});
        G[i] = nt_param(nm[1], 1, (int64_t[]){C}), Bi[i] = nt_param(nm[2], 1, (int64_t[]){C});
        nt_init_he(W[i], 27 * (i ? C : 1), 10 + i);
        nt_init_uniform(G[i], 0.8, 1.2, 20 + i), nt_init_uniform(Bi[i], -0.1, 0.1, 30 + i);
    }
    int64_t n[3 * NL];
    float *ref[3 * NL], *got[3 * NL], l0, l1;
    for (int i = 0; i < 3 * NL; i++) {
        n[i] = i % 3 ? C : C * (i ? C : 1) * 27;
        ref[i] = malloc((size_t)n[i] * sizeof(float)), got[i] = malloc((size_t)n[i] * sizeof(float));
    }
    nt_set_vram(0);
    ycur = ys[0];
    step(&l0, ref);
    ycur = ys[1];
    const nt_mem_info m0 = nt_mem_last();
    printf("  unplanned: buffers %.2f MB, live peak %.2f MB, arena %.2f MB\n", m0.naive / 1e6, m0.live / 1e6, m0.arena / 1e6);
    int bad = m0.arena > m0.naive || m0.arena < m0.live;
    /* (overlap: offload on the copy stream, NWC_MEM_OVERLAP; the GPU's) */
    const char *modes[5] = {nullptr, "recompute", "offload", "compress", "overlap"};
    for (int md = 0; md < 5; md++) {
        if (modes[md]) setenv("NWC_PLAN", md == 4 ? "offload" : modes[md], 1);
        else unsetenv("NWC_PLAN");
        if (md == 4) setenv("NWC_MEM_OVERLAP", "1", 1);
        else unsetenv("NWC_MEM_OVERLAP");
        setenv("NWC_MEM_COMPRESS", "0", 1);   /* (lossy: on by default under NWC_ACT; checked alone, md 3) */
        const int64_t arena_budget = m0.live * (md == 3 ? stored() ? 95 : 85 : md == 4 ? reach(0) + 10 : reach(md == 1)) / 100;   /* (recomputation alone bottoms out higher; on the GPU the inputs stay) */
        nt_set_vram(arena_budget + m0.params);
        nwc_jit_reset();
        for (int rep = 0; rep < 3; rep++) step(&l1, got);   /* (the GPU replays a graph from the second run) */
        const nt_mem_info m = nt_mem_last();
        double e = fabs(l1 - l0) / fabs(l0);
        for (int i = 0; i < 3 * NL; i++) e = fmax(e, maxrel(ref[i], got[i], n[i]));
        for (int i = 0; i < tails; i++) e = fmax(e, maxrel(ys[0][i], ys[1][i], NB * C * S * S * S));
        printf("  %-9s budget %.2f MB: arena %.2f MB, %d recomputed, %d offloaded (%.2f MB host), %d compressed; max rel diff %.1e\n",
               modes[md] ? modes[md] : "both", arena_budget / 1e6, m.arena / 1e6, m.recompute, m.offload, m.host / 1e6, m.compress, e);
        bad |= e > (md == 3 ? 3e-2 : 1e-5);   /* (compress: the backward reads bf16 copies of the stashed activations) */
        if (!tails)   /* (plan_hfuse: the outputs at the end hold the arena up; checked are the values) */
            bad |= (m.arena > arena_budget && !(md == 1 && stored())) || (md == 1 && (!m.recompute || m.offload)) || ((md == 2 || md == 4) && (!m.offload || m.recompute)) ||
                   (md == 3 && (!m.compress || m.offload || m.recompute)) || !(m.recompute + m.offload + m.compress);
    }
    unsetenv("NWC_PLAN"), unsetenv("NWC_MEM_OVERLAP"), unsetenv("NWC_MEM_COMPRESS");
    nt_set_vram(-1);
    nwc_jit_reset();
    for (int i = 0; i < 3 * NL; i++) free(ref[i]), free(got[i]);
    return bad;
}
static int test_plan_budget(void) { return tails = 0, budget_run(); }
NWC_TEST_F(plan_budget, NWC_T_QUICK | NWC_T_PLAIN);   /* (the planner's budgets and bits, in f32) */

/* every layer's activation out again at the step's end: alike small maps hfuse merges (lower.c) reading buffers the plan
   recomputes or uploads, versions it renames - in the merged kernel's parameter list too (the full winding net's
   training, 192^3 under its budget: "'b6' undeclared") */
static int test_plan_hfuse(void)
{
    if (nwc_backend_default() != BK_GPU) return NWC_SKIP;
    tails = NL;
    const int r0 = nwc_plan_hf_remaps, bad = budget_run();
    tails = 0;
    printf("  hfused kernels remapped: %d\n", nwc_plan_hf_remaps - r0);
    return bad || nwc_plan_hf_remaps == r0;
}
NWC_TEST_F(plan_hfuse, NWC_T_QUICK | NWC_T_PLAIN);

/* No budget set: on the GPU the plan takes the device's free memory less a reserve (as the device reports it; then, through
   nwc_vram_free_test, as if another job held all but 60% of the step's live peak) and recomputes or offloads to fit it, with
   the unplanned gradients; a budget below the parameters alone still runs, unplanned (the planner reports it cannot fit).
   The CPU has no automatic budget. */
static int test_plan_auto(void)
{
    /* (the chunked weight gradients' partials, lower.c conv_partials: 0.44 MB live for a kernel and its sum, which no remedy
       shrinks, more than these small budgets leave; the atomic form here, the environment restored after the test) */
    setenv("NWC_WG_ATOMIC", "1", 1);
    const int bk = env_backend();
    if (bk == BK_REF) return NWC_SKIP;
    for (int i = 0; i < NL; i++) {
        char nm[3][16];
        snprintf(nm[0], 16, "w%d", i), snprintf(nm[1], 16, "g%d", i), snprintf(nm[2], 16, "b%d", i);
        W[i] = nt_param(nm[0], 5, (int64_t[]){C, i ? C : 1, 3, 3, 3});
        G[i] = nt_param(nm[1], 1, (int64_t[]){C}), Bi[i] = nt_param(nm[2], 1, (int64_t[]){C});
        nt_init_he(W[i], 27 * (i ? C : 1), 40 + i);
        nt_init_uniform(G[i], 0.8, 1.2, 50 + i), nt_init_uniform(Bi[i], -0.1, 0.1, 60 + i);
    }
    int64_t n[3 * NL];
    float *ref[3 * NL], *got[3 * NL], l0, l1;
    for (int i = 0; i < 3 * NL; i++) {
        n[i] = i % 3 ? C : C * (i ? C : 1) * 27;
        ref[i] = malloc((size_t)n[i] * sizeof(float)), got[i] = malloc((size_t)n[i] * sizeof(float));
    }
    char *env0 = getenv("NWC_VRAM") ? strdup(getenv("NWC_VRAM")) : nullptr;
    unsetenv("NWC_VRAM"), unsetenv("NWC_PLAN");
    nt_set_vram(0);
    nwc_jit_reset();
    step(&l0, ref);
    const nt_mem_info m0 = nt_mem_last();
    int bad = 0;
    nt_set_vram(-1);   /* (none set from here: the automatic budget) */
    static const char *const name[3] = {"device", "forced low", "under params"};
    for (int md = 0; md < 3; md++) {
        int64_t want = -1;   /* the budget expected (-1: the device's free memory less the reserve, not known here) */
        if (md == 1 && bk != BK_GPU) continue;
        if (md == 1) {   /* the free memory the plan sees set so the budget is `want` (another job holding the rest) */
            want = m0.live * reach(0) / 100 + m0.params;
            int64_t dev = 0;   /* (the budget adds the parameters already on the device: plan.c vram_auto) */
            for (nt_node *p = nwc_persist_head(); p; p = p->pnext)
                if (p->dbuf) dev += (nwc_numel(p) * 4 + 255) & ~(int64_t)255;
            setenv("NWC_VRAM_RESERVE", "0", 1);
            nwc_vram_free_test = want - dev > 0 ? want - dev : 0;
        } else if (md) nt_set_vram(want = m0.params / 2);   /* (a set budget: the automatic one counts the parameters on the device) */
        if (!md && bk == BK_CPU) want = 0;   /* (the CPU has none) */
        nwc_jit_reset();
        for (int rep = 0; rep < 3; rep++) step(&l1, got);
        const nt_mem_info m = nt_mem_last();
        double e = fabs(l1 - l0) / fabs(l0);
        for (int i = 0; i < 3 * NL; i++) e = fmax(e, maxrel(ref[i], got[i], n[i]));
        printf("  %-12s budget %.2f MB: arena %.2f MB, %d recomputed, %d offloaded; max rel diff %.1e\n", name[md], m.budget / 1e6, m.arena / 1e6,
               m.recompute, m.offload, e);
        bad |= e > 1e-5 || (want >= 0 && llabs(m.budget - want) > 4096);
        if (md == 1) bad |= m.arena > m.budget - m.params || !(m.recompute + m.offload);
        else bad |= m.recompute + m.offload != 0;   /* (the device has room for this small step; under the parameters: nothing to gain) */
        if (!md && bk == BK_GPU) {
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            bad |= m.budget <= 0 || m.budget > (int64_t)tot;
        }
        nwc_vram_free_test = -1;
        unsetenv("NWC_VRAM_RESERVE");
    }
    nt_set_vram(-1);
    unsetenv("NWC_VRAM_RESERVE");
    if (env0) setenv("NWC_VRAM", env0, 1), free(env0);
    nwc_jit_reset();
    for (int i = 0; i < 3 * NL; i++) free(ref[i]), free(got[i]);
    return bad;
}
NWC_TEST_F(plan_auto, NWC_T_QUICK);

/* recomputation of data-gradient convs, the weight gradients' partials on (lower.c conv_partials, their gap after the data
   gradient): the planner recomputes some, and the loss and gradients are the unplanned step's. Such recomputes were once
   turned off (a recomputed copy gave gradients 1e10 off): rewrite freed a remapped kernel's expressions, which a later
   recompute of a slot that kernel writes copied (plan.c remap_pool, fixed since) */
static int test_plan_recompute_dgrad(void)
{
    unsetenv("NWC_WG_ATOMIC");
    if (env_backend() == BK_REF) return NWC_SKIP;
    for (int i = 0; i < NL; i++) {
        char nm[3][16];
        snprintf(nm[0], 16, "w%d", i), snprintf(nm[1], 16, "g%d", i), snprintf(nm[2], 16, "b%d", i);
        W[i] = nt_param(nm[0], 5, (int64_t[]){C, i ? C : 1, 3, 3, 3});
        G[i] = nt_param(nm[1], 1, (int64_t[]){C}), Bi[i] = nt_param(nm[2], 1, (int64_t[]){C});
        nt_init_he(W[i], 27 * (i ? C : 1), 70 + i);
        nt_init_uniform(G[i], 0.8, 1.2, 80 + i), nt_init_uniform(Bi[i], -0.1, 0.1, 90 + i);
    }
    int64_t n[3 * NL];
    float *ref[3 * NL], *got[3 * NL], l0, l1;
    for (int i = 0; i < 3 * NL; i++) {
        n[i] = i % 3 ? C : C * (i ? C : 1) * 27;
        ref[i] = malloc((size_t)n[i] * sizeof(float)), got[i] = malloc((size_t)n[i] * sizeof(float));
    }
    nt_set_vram(0);
    step(&l0, ref);
    const nt_mem_info m0 = nt_mem_last();
    setenv("NWC_PLAN", "recompute", 1);
    int bad = 0, bd = 0, re = 0;
    for (int pct = 90; pct >= 50 && !bd; pct -= 10) {
        nt_set_vram(m0.live * pct / 100 + m0.params);
        nwc_jit_reset();
        step(&l1, got);
        bd = nwc_plan_last_bd, re = nt_mem_last().recompute;
        for (int rep = 0; rep < 2; rep++) step(&l1, got);   /* (the GPU replays a graph from the second run) */
        double e = fabs(l1 - l0) / fabs(l0);
        for (int i = 0; i < 3 * NL; i++) e = fmax(e, maxrel(ref[i], got[i], n[i]));
        printf("  budget %d%% of the live peak: %d recomputed, %d of them data-gradient convs; max rel diff %.1e%s\n", pct, re, bd, e, e > 1e-5 ? " FAIL" : "");
        bad |= e > 1e-5;
    }
    if (!bd && nwc_backend() == BK_GPU) printf("  no data-gradient conv recomputed FAIL\n"), bad = 1;
    else if (!bd) printf("  (no direct data-gradient convs on the CPU: the GEMM form)\n");
    unsetenv("NWC_PLAN");
    nt_set_vram(-1);
    nwc_jit_reset();
    for (int i = 0; i < 3 * NL; i++) free(ref[i]), free(got[i]);
    return bad;
}
NWC_TEST_F(plan_recompute_dgrad, NWC_T_QUICK | NWC_T_PLAIN);   /* (the planner's choices, in f32: under fp8 / mx4 the data-gradient convs are another kind) */

/* recomputes give the original's bits (the same kernels, deterministic here: exact equality). A split-K GEMM's output and a
   conv stack, recomputed under 30% of the live peak: each recompute's inputs live at its own time (plan.c require: they were
   kept only until the time before it, and the conv's packed weights shared the arena with the recompute's output, 1e-1
   off), a GEMM's recompute summing through partials of its own (re_part; the full winding net at 192^3 on 16 GB recomputed
   one without, in another order, and an argmax gradient comparing x == max found no match in some rows: 0 / 0, NaN) */
enum { GM = 256, GK = 8192, GN = 256 };   /* (16 output tiles: split-K) */
static nt GP;
static void gstep(float *l, float **g, const float *xg)
{
    nt_step_begin();
    nt x = nt_input(NT_F32, 2, (int64_t[]){GM, GK}, xg);
    nt y = nt_matmul(x, GP), m = nt_amax(y, 1u << 1, 1);   /* (each row's max) */
    nt s = nt_mean_all(m);
    static float xin[NB * S * S * S];
    for (int i = 0; i < NB * S * S * S; i++) xin[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    const int pad[3] = {1, 1, 1};
    nt h = nt_mul(nt_input(NT_F32, 5, (int64_t[]){NB, 1, S, S, S}, xin), nt_add(nt_const(1), nt_mul(s, nt_const(0.01))));
    for (int i = 0; i < NL; i++) h = nt_relu(nt_add(nt_conv(h, W[i], nullptr, pad, nullptr, 1), nt_reshape(Bi[i], 5, (int64_t[]){1, C, 1, 1, 1})));   /* (no norm: plan_conv_stats) */
    nt loss = nt_add(nt_mean_all(nt_square(nt_sub(h, nt_const(0.5)))), s);
    nt ps[1 + 3 * NL], gs[1 + 3 * NL];
    ps[0] = GP;
    for (int i = 0; i < NL; i++) ps[1 + 3 * i] = W[i], ps[2 + 3 * i] = Bi[i], ps[3 + 3 * i] = Bi[i];   /* (G unused) */
    nt_grad(loss, 1 + 3 * NL, ps, gs);
    nt_out(loss, l);
    for (int i = 0; i < 1 + 3 * NL; i++) nt_out(gs[i], g[i]);
    nt_step_end();
}
static int test_plan_recompute_parts(void)
{
    unsetenv("NWC_WG_ATOMIC");
    if (env_backend() != BK_GPU) return NWC_SKIP;
    for (int i = 0; i < NL; i++) {
        char nm[3][16];
        snprintf(nm[0], 16, "w%d", i), snprintf(nm[1], 16, "g%d", i), snprintf(nm[2], 16, "b%d", i);
        W[i] = nt_param(nm[0], 5, (int64_t[]){C, i ? C : 1, 3, 3, 3});
        G[i] = nt_param(nm[1], 1, (int64_t[]){C}), Bi[i] = nt_param(nm[2], 1, (int64_t[]){C});
        nt_init_he(W[i], 27 * (i ? C : 1), 110 + i);
        nt_init_uniform(G[i], 0.8, 1.2, 120 + i), nt_init_uniform(Bi[i], -0.1, 0.1, 130 + i);
    }
    GP = nt_param("gp", 2, (int64_t[]){GK, GN});
    nt_init_he(GP, GK, 140);
    float *xg = malloc(sizeof(float) * GM * GK);
    for (int i = 0; i < GM * GK; i++) xg[i] = (float)sin(i * 0.013) + 0.2f * (float)cos(i * 0.0007);
    int64_t n[1 + 3 * NL];
    float *ref[1 + 3 * NL], *got[1 + 3 * NL], l0, l1;
    n[0] = (int64_t)GK * GN;
    for (int i = 0; i < 3 * NL; i++) n[1 + i] = i % 3 ? C : C * (i ? C : 1) * 27;
    for (int i = 0; i < 1 + 3 * NL; i++) ref[i] = malloc((size_t)n[i] * sizeof(float)), got[i] = malloc((size_t)n[i] * sizeof(float));
    nt_set_vram(0);
    nwc_jit_reset();
    gstep(&l0, ref, xg);
    const nt_mem_info m0 = nt_mem_last();
    setenv("NWC_PLAN", "recompute", 1);
    int bad = 0, rp = 0;
    for (int pct = 90; pct >= 10 && !rp; pct -= 20) {
        nt_set_vram(m0.live * pct / 100 + m0.params);
        nwc_jit_reset();
        gstep(&l1, got, xg);
        rp = nwc_plan_last_rpg;
        const int re = nt_mem_last().recompute;
        for (int rep = 0; rep < 2; rep++) gstep(&l1, got, xg);
        double e = fabs(l1 - l0) / fabs(l0);
        for (int i = 0; i < 1 + 3 * NL; i++) e = fmax(e, maxrel(ref[i], got[i], n[i]));
        printf("  budget %d%% of the live peak: %d recomputed, %d with partials of their own, %d of them GEMMs; max rel diff %.1e%s\n", pct, re,
               nwc_plan_last_rp, rp, e, e != 0 ? " FAIL" : "");
        bad |= e != 0;   /* (the same kernels, the same partials: the same bits) */
    }
    unsetenv("NWC_PLAN");
    nt_set_vram(-1);
    nwc_jit_reset();
    for (int i = 0; i < 1 + 3 * NL; i++) free(ref[i]), free(got[i]);
    free(xg);
    return bad || !rp;
}
NWC_TEST_F(plan_recompute_parts, NWC_T_QUICK | NWC_T_PLAIN);

/* Assignments in place (lower.c assign_inplace): AdamW (weight decay) and an EMA of the parameters over 4 steps, the values
   written into the parameters by their update kernels equal (bitwise) the step that keeps them as temporaries and copies them
   over (NWC_MEM_INPLACE=0); the EMA reading two weights after their updates (absorbed into their update kernels, at the same
   element). Under a budget too (the planner's
   recomputes must not read a parameter already updated) */
static int inplace_run(int on, int budget, float **pout, int *ninpl, nt_mem_info *mi)
{
    static int run;
    run++;
    if (on) unsetenv("NWC_MEM_INPLACE");
    else setenv("NWC_MEM_INPLACE", "0", 1);
    nt w[NL], g[NL], b[NL], ps[3 * NL], av[NL];
    for (int i = 0; i < NL; i++) {
        char nm[4][32];
        snprintf(nm[0], 32, "r%dw%d", run, i), snprintf(nm[1], 32, "r%dg%d", run, i), snprintf(nm[2], 32, "r%db%d", run, i), snprintf(nm[3], 32, "r%da%d", run, i);
        w[i] = nt_param(nm[0], 5, (int64_t[]){C, i ? C : 1, 3, 3, 3});
        g[i] = nt_param(nm[1], 1, (int64_t[]){C}), b[i] = nt_param(nm[2], 1, (int64_t[]){C});
        av[i] = nt_param(nm[3], 5, (int64_t[]){C, i ? C : 1, 3, 3, 3});
        nt_init_he(w[i], 27 * (i ? C : 1), 10 + i), nt_init_he(av[i], 27 * (i ? C : 1), 10 + i);
        nt_init_uniform(g[i], 0.8, 1.2, 20 + i), nt_init_uniform(b[i], -0.1, 0.1, 30 + i);
        ps[3 * i] = w[i], ps[3 * i + 1] = g[i], ps[3 * i + 2] = b[i];
    }
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 3 * NL, ps);
    o.wd = 0.01, o.lr = 1e-2;
    nwc_jit_reset();
    nt_set_vram(budget);
    static float x[NB * S * S * S];
    for (int i = 0; i < NB * S * S * S; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    const int pad[3] = {1, 1, 1};
    float l;
    for (int st = 0; st < 4; st++) {
        nt_step_begin();
        nt h = nt_input(NT_F32, 5, (int64_t[]){NB, 1, S, S, S}, x);
        for (int i = 0; i < NL; i++) h = nt_relu(nt_group_norm(nt_conv(h, w[i], nullptr, pad, nullptr, 1), 2, g[i], b[i], 1e-5));
        nt loss = nt_mean_all(nt_square(nt_sub(h, nt_const(0.5)))), gs[3 * NL];
        nt_grad(loss, 3 * NL, ps, gs);
        nt_out(loss, &l);
        nt_opt_step(&o, gs);
        nt_ema(2, w, av, 0.9);   /* (w0, w1 read after their updates: kept as temporaries) */
        nt_step_end();
    }
    *ninpl = nwc_mem_inplace_last, *mi = nt_mem_last();
    int k = 0;
    for (int i = 0; i < NL; i++) {
        const int64_t n = (int64_t)C * (i ? C : 1) * 27;
        memcpy(pout[k++], nwc_host_copy(w[i]), (size_t)n * 4), memcpy(pout[k++], nwc_host_copy(g[i]), C * 4);
        memcpy(pout[k++], nwc_host_copy(b[i]), C * 4), memcpy(pout[k++], nwc_host_copy(av[i]), (size_t)n * 4);
    }
    nt_opt_free(&o);
    unsetenv("NWC_MEM_INPLACE");
    nt_set_vram(-1);
    return 0;
}
static int test_plan_inplace(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    float *a[4 * NL], *bb[4 * NL], *cc[4 * NL];
    for (int i = 0; i < 4 * NL; i++) a[i] = calloc(C * C * 27, 4), bb[i] = calloc(C * C * 27, 4), cc[i] = calloc(C * C * 27, 4);
    /* (bitwise on the GPU, whose sums are in a fixed order; the CPU's threads add some in any order) */
    const int gpu = nwc_backend() == BK_GPU;
    int bad = 0;
    int n0, n1, n2;
    nt_mem_info m0, m1, m2;
    inplace_run(0, 0, a, &n0, &m0);
    /* (budget 2: the offloads on the copy streams too, NWC_MEM_OVERLAP: bitwise as well - an upload once started before its
       download's join read stale host memory) */
    for (int budget = 0; budget < 3; budget++) {
        const int bud = budget ? (int)(m0.live * (budget == 2 ? 5 : 7) / 10 + m0.params) : 0;
        if (budget == 2) setenv("NWC_MEM_OVERLAP", "1", 1), setenv("NWC_PLAN", "offload", 1);
        inplace_run(1, bud, bb, &n1, &m1);
        if (budget) inplace_run(0, bud, cc, &n2, &m2);   /* (the plan alone, in place off: the planner's own exactness) */
        unsetenv("NWC_MEM_OVERLAP"), unsetenv("NWC_PLAN");
        int diff = 0, diff2 = 0;
        for (int i = 0; i < 4 * NL; i++) {
            const int64_t n = (int64_t)C * C * 27;
            diff += gpu ? memcmp(a[i], bb[i], (size_t)n * 4) != 0 : maxrel(a[i], bb[i], n) > 1e-5;
            if (budget) diff2 += gpu ? memcmp(a[i], cc[i], (size_t)n * 4) != 0 : maxrel(a[i], cc[i], n) > 1e-5;
        }
        printf("  %s: in place %d (off: %d), arena %.3f -> %.3f MB, live %.3f -> %.3f MB, %d recomputed %d offloaded; tensors differing %d",
               budget == 2 ? "budget, overlapped offloads" : budget ? "budget" : "no budget", n1, n0, m0.arena / 1e6, m1.arena / 1e6, m0.live / 1e6,
               m1.live / 1e6, m1.recompute, m1.offload, diff);
        if (budget) printf(" (in place off: %d recomputed %d offloaded, differing %d)", m2.recompute, m2.offload, diff2);
        printf("\n");
        /* (3 a parameter, AdamW's p m v; w0 and w1 read by the EMA after their updates keep theirs as temporaries) */
        bad |= diff || diff2 || n0 || n1 < 3 * NL;
    }
    for (int i = 0; i < 4 * NL; i++) free(a[i]), free(bb[i]), free(cc[i]);
    return bad;
}
NWC_TEST_F(plan_inplace, NWC_T_QUICK | NWC_T_PLAIN);

/* recomputes under a tight budget give the unplanned step's bits, with block-split reductions (row sums of 64K elements: their
   partials and counters, k->part) among the stashed buffers. A recompute's copy of such a writer, without partials of its own,
   added atomically (in another order each run) or read its unwritten output: the full winding net at 192^3 on 16 GB, 6 windows
   recomputed, lost bitwise determinism from step 1 (plan.c: such writers are no candidates) */
enum { RB = 64, RN = 1 << 16 };
static void rsum_step(nt wp, const float *x, float *l, float *g)
{
    nt_step_begin();
    nt h = nt_mul(nt_input(NT_F32, 2, (int64_t[]){RB, RN}, x), nt_expand(nt_reshape(wp, 2, (int64_t[]){1, RN}), 2, (int64_t[]){RB, RN}));
    for (int i = 0; i < 3; i++) {
        nt s = nt_sum(nt_square(h), 1u << 1, 1);   /* [RB, 1]: a block-split reduction */
        h = nt_relu(nt_sub(h, nt_mul(nt_expand(nt_muls(s, 1e-6), 2, (int64_t[]){RB, RN}), h)));
    }
    nt loss = nt_mean_all(nt_square(h)), gs[1];
    nt_grad(loss, 1, &wp, gs);
    nt_out(loss, l), nt_out(gs[0], g);
    nt_step_end();
}
static int test_plan_partials(void)
{
    if (env_backend() != BK_GPU) return NWC_SKIP;
    float *x = malloc(sizeof(float) * RB * RN), *g[3] = {malloc(4 * RN), malloc(4 * RN), malloc(4 * RN)}, l[3];
    for (int i = 0; i < RB * RN; i++) x[i] = (float)sin(i * 0.0137) + 0.1f;
    int bad = 0;
    nt_mem_info m[3];
    int rs[3] = {0};
    for (int r = 0; r < 3; r++) {   /* unplanned, then twice under 40% of its live peak */
        nt wp = nt_param(r == 0 ? "pw0" : r == 1 ? "pw1" : "pw2", 1, (int64_t[]){RN});
        nt_init_uniform(wp, 0.5, 1.5, 7);
        nwc_jit_reset();
        nt_set_vram(r ? (int64_t)(m[0].live * 4 / 10 + m[0].params) : 0);
        if (r) setenv("NWC_PLAN", "recompute", 1), setenv("NWC_MEM_WINDOW", "only", 1);   /* (the reductions recomputed in windows) */
        for (int st = 0; st < 2; st++) rsum_step(wp, x, &l[r], g[r]);
        m[r] = nt_mem_last();
        rs[r] = nwc_plan_last_rsplit;
        unsetenv("NWC_PLAN"), unsetenv("NWC_MEM_WINDOW");
        nt_set_vram(-1);
    }
    for (int r = 1; r < 3; r++) {
        const int d = memcmp(g[0], g[r], 4 * RN) != 0 || memcmp(&l[0], &l[r], 4) != 0;
        printf("  run %d: live %.1f MB, arena %.1f MB, %d recomputed (%d with partials) %d offloaded; %s\n", r, m[r].live / 1e6, m[r].arena / 1e6, m[r].recompute, rs[r], m[r].offload,
               d ? "differs from unplanned FAIL" : "the unplanned bits");
        bad |= d;
    }
    nwc_jit_reset();
    free(x), free(g[0]), free(g[1]), free(g[2]);
    return bad;
}
NWC_TEST_F(plan_partials, NWC_T_QUICK | NWC_T_PLAIN);
