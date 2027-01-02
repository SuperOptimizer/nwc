/* The memory planner: a training step under a budget below its live-range peak (recomputation, host offload, both) gives
   the unplanned step's loss and gradients, and its arena fits the budget. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <ftw.h>
#include <sys/stat.h>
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
       shrinks, more than these small budgets leave; the atomic form here, the environment restored after the test; GroupNorm's
       gradient by autodiff, as these budgets were set for: the closed form, NWC_NORM_BWD, leaves an arena of 1.11 MB over 1.01;
       one copy of the conv statistics' exact sums: NWC_ST_REP's 16 outgrow them too) */
    setenv("NWC_WG_ATOMIC", "1", 1), setenv("NWC_NORM_BWD", "0", 1), setenv("NWC_ST_REP", "1", 1);
    if (env_backend() == BK_REF) return NWC_SKIP;
    /* (the overlap plan's prefetch distance follows the host link's speed, measured on the GPU: pinned to the 12 GB/s the
       budgets below were set for, as a pod's slower link holds more buffers back on the device) */
    const int pin = !getenv("NWC_PCIE_GBS");
    if (pin) setenv("NWC_PCIE_GBS", "12", 1);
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
        setenv("NWC_MEM_COMPRESS", "0", 1);   /* (lossy: under NWC_ACT where no exact plan fits; checked alone, md 3) */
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
        if (md == 3 && nwc_plan_last_cmpshare) printf("  compress: %d compressed buffers share bytes with a buffer live at their copy\n", nwc_plan_last_cmpshare);
        bad |= md == 3 && nwc_plan_last_cmpshare;
        if (!tails)   /* (plan_hfuse: the outputs at the end hold the arena up; checked are the values) */
            bad |= (m.arena > arena_budget && !(md == 1 && stored())) || (md == 1 && (!m.recompute || m.offload)) || ((md == 2 || md == 4) && (!m.offload || m.recompute)) ||
                   (md == 3 && (!m.compress || m.offload || m.recompute)) || !(m.recompute + m.offload + m.compress);
    }
    unsetenv("NWC_PLAN"), unsetenv("NWC_MEM_OVERLAP"), unsetenv("NWC_MEM_COMPRESS");
    /* NWC_MEM_COMPRESS unset under low-precision activations: bf16 copies only where the exact plan (=0) does not fit the budget */
    if (!tails) {
        const char *act0 = getenv("NWC_ACT");
        int planned = 0;
        if (!act0) setenv("NWC_ACT", "bf16", 1);
        for (int pct = 80; pct >= 30; pct -= 10) {
            nt_mem_info m[2];
            for (int u = 0; u < 2; u++) {
                if (u) unsetenv("NWC_MEM_COMPRESS");
                else setenv("NWC_MEM_COMPRESS", "0", 1);
                nt_set_vram(m0.live * pct / 100 + m0.params);
                nwc_jit_reset();
                step(&l1, got);
                m[u] = nt_mem_last();
            }
            const int fits = m[0].arena <= m0.live * pct / 100, lossy = fits && m[1].compress;
            planned += fits && m[0].recompute + m[0].offload > 0;
            printf("  NWC_ACT, budget %d %%: exact arena %.2f MB (%s), unset %.2f MB, %d compressed%s\n", pct, m[0].arena / 1e6, fits ? "fits" : "does not fit",
                   m[1].arena / 1e6, m[1].compress, lossy ? " FAIL" : "");
            bad |= lossy;
        }
        if (!act0) unsetenv("NWC_ACT");
        bad |= !planned;
    }
    if (pin) unsetenv("NWC_PCIE_GBS");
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
       shrinks, more than these small budgets leave; the atomic form here, the environment restored after the test; GroupNorm's
       gradient by autodiff, as these budgets were set for: the closed form, NWC_NORM_BWD, leaves an arena of 1.11 MB over 1.01;
       one copy of the conv statistics' exact sums: NWC_ST_REP's 16 outgrow them too; under mx4 the one-channel
       input in mx4, NWC_ACT_FEW: in bf16 it is live at the peak, and the plan ends at 0.30 MB, just over what these leave) */
    setenv("NWC_WG_ATOMIC", "1", 1), setenv("NWC_NORM_BWD", "0", 1), setenv("NWC_ST_REP", "1", 1), setenv("NWC_ACT_FEW", "0", 1);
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
    static const char *const name[4] = {"device", "forced low", "under params", "set above"};
    for (int md = 0; md < 4; md++) {
        int64_t want = -1;   /* the budget expected (-1: the device's free memory less the reserve, not known here) */
        if ((md == 1 || md == 3) && bk != BK_GPU) continue;
        /* the free memory the plan sees set so the budget is `want` (another job holding the rest); 3: and a budget set above
           that, cut to it (plan.c nwc_vram_budget: modules loaded after the arena need room) */
        if (md == 1 || md == 3) {
            want = m0.live * reach(0) / 100 + m0.params;
            int64_t dev = 0;   /* (the budget adds the parameters already on the device: plan.c vram_auto) */
            for (nt_node *p = nwc_persist_head(); p; p = p->pnext)
                if (p->dbuf) dev += ((int64_t)nwc_param_bytes(p) + 255) & ~(int64_t)255;
            setenv("NWC_VRAM_RESERVE", "0", 1);
            nwc_vram_free_test = want - dev > 0 ? want - dev : 0;
            nt_set_vram(md == 3 ? (int64_t)1 << 40 : -1);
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
        if (md == 1 || md == 3) bad |= m.arena > m.budget - m.params || !(m.recompute + m.offload);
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
    unsetenv("NWC_WG_ATOMIC"), unsetenv("NWC_ST_REP");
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
/* a kernel copied by the planner whose expressions hold two equal nodes: the packing of a conv's weights whose zeroing of the norm's two
   statistics became a kernel of its own (lower.c pack_split, weights no step changes), the packed weights computed again before the
   backward. Its pool copied node by node merged them and nwc_fail'd (mednext's step with its gradients as outputs) */
static int test_plan_remap_equal(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    enum { B = 2, K = 16, S = 12, NV = 6 };
    static float x[B * K * S * S * S], g[NV][K * K * 27];
    static float g0[NV][K * K * 27];
    float l, l0 = 0;
    for (int i = 0; i < B * K * S * S * S; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    nt p[NV], q[NV];
    for (int i = 0; i < NV; i++) {
        char nm[8];
        snprintf(nm, sizeof nm, "p%d", i);
        p[i] = i % 3 == 0 ? nt_param(nm, 5, (int64_t[]){K, 1, 3, 3, 3}) : i % 3 == 1 ? nt_param(nm, 1, (int64_t[]){K}) : nt_param(nm, 5, (int64_t[]){K, K, 1, 1, 1});
        nt_init_normal(p[i], 0.3, 60 + i);
    }
    int bad = 0, re = 0;
    nt_mem_info m0 = {0};
    setenv("NWC_PLAN", "recompute", 1);
    for (int pct = 0; pct <= 90; pct += pct ? 10 : 40) {   /* (0: no budget) */
        nt_set_vram(pct ? m0.live * (size_t)pct / 100 + m0.params : 0);
        nwc_jit_reset();
        nt_step_begin();
        nt h = nt_input(NT_F32, 5, (int64_t[]){B, K, S, S, S}, x);
        for (int i = 0; i < NV; i += 3) {
            nt y = nt_group_norm(nt_conv(h, p[i], nullptr, (int[]){1, 1, 1}, nullptr, K), K, p[i + 1], nullptr, 1e-5);
            h = nt_add(h, nt_gelu(nt_conv(y, p[i + 2], nullptr, nullptr, nullptr, 1)));
        }
        nt v = nt_mean_all(nt_square(h));
        nt_grad(v, NV, p, q), nt_out(v, &l);
        for (int i = 0; i < NV; i++) nt_out(q[i], g[i]);
        nt_step_end();
        if (!pct) { m0 = nt_mem_last(), l0 = l, memcpy(g0, g, sizeof g); continue; }
        re += nt_mem_last().recompute;
        double e = fabs(l - l0) / fabs(l0);
        for (int i = 0; i < NV; i++) e = fmax(e, maxrel(g0[i], g[i], nt_numel(p[i])));
        printf("  budget %d%% of the live peak: %d recomputed; max rel diff %.1e%s\n", pct, nt_mem_last().recompute, e, e <= 1e-5 ? "" : " FAIL");
        bad |= !(e <= 1e-5);
    }
    unsetenv("NWC_PLAN"), nt_set_vram(-1), nwc_jit_reset(), nt_free_all();
    return bad || !re || !isfinite(l0);
}
NWC_TEST_F(plan_remap_equal, NWC_T_QUICK | NWC_T_PLAIN);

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
    unsetenv("NWC_WG_ATOMIC"), unsetenv("NWC_ST_REP");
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
       download's join read stale host memory; on the CPU the overlap plan with each copy made at its join, NWC_MEM_OVERLAP_LATE:
       a join too early shows there) */
    for (int budget = 0; budget < 3; budget++) {
        const int bud = budget ? (int)(m0.live * (budget == 2 ? 5 : 7) / 10 + m0.params) : 0;
        if (budget == 2) setenv("NWC_MEM_OVERLAP", gpu ? "1" : "cpu", 1), setenv("NWC_MEM_OVERLAP_LATE", "1", 1), setenv("NWC_PLAN", "offload", 1);
        inplace_run(1, bud, bb, &n1, &m1);
        if (budget) inplace_run(0, bud, cc, &n2, &m2);   /* (the plan alone, in place off: the planner's own exactness) */
        unsetenv("NWC_MEM_OVERLAP"), unsetenv("NWC_MEM_OVERLAP_LATE"), unsetenv("NWC_PLAN");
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

/* a step under a plan with offloads: the next step's inputs go up into the arena beside its last kernels (jit.c tail_find), new ones
   each step: the losses and the weights of steps with second copies of them, bit for bit; and with another program run between
   the steps, which uses the same arena */
enum { TL = 8, TB = 2048, TD = 512, TS = 6 };
static int tail_run(const char *mode, int between, int64_t live, float *x[TS], float *loss, float *out, nt_mem_info *mi)
{
    static int run;
    run++;
    nt A[TL];
    for (int i = 0; i < TL; i++) {
        char nm[32];
        snprintf(nm, 32, "tl%da%d", run, i);
        A[i] = nt_param(nm, 2, (int64_t[]){TD, TD}), nt_init_he(A[i], TD, 70 + i);
    }
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, TL, A);
    o.lr = 1e-3;
    nwc_jit_reset();
    setenv("NWC_IN_TAIL", mode, 1), setenv("NWC_PLAN", "offload", 1);
    nt_set_vram(live ? live * 65 / 100 + nwc_persist_bytes() + (int64_t)2 * TL * TD * TD * 4 : 0);
    const int n0 = nwc_in_tail_n;
    float q[TS];
    for (int s = 0; s < TS; s++) {
        nt_step_begin();
        nt h = nt_input(NT_F32, 2, (int64_t[]){TB, TD}, x[s]), y = nt_input(NT_F32, 2, (int64_t[]){TB, TD}, x[(s + 1) % TS]), g[TL];
        for (int i = 0; i < TL; i++) h = nt_tanh(nt_matmul_f32(h, A[i]));
        nt L = nt_mean_all(nt_square(nt_sub(h, y)));
        nt_grad(L, TL, A, g);
        nt_out(L, &loss[s]);
        nt_opt_step(&o, g);
        nt_step_end_async();
        if (!s) *mi = nt_mem_last();
        if (between && s % 2) {
            nt_step_begin();
            nt z = nt_input(NT_F32, 2, (int64_t[]){TB, TD}, x[s]);
            nt_out(nt_mean_all(nt_matmul_f32(z, nt_transpose(z, 0, 1))), &q[s]);
            nt_step_end_async();
        }
    }
    nt_sync();
    for (int i = 0; i < TL; i++) memcpy(out + (size_t)i * TD * TD, nwc_host_copy(A[i]), (size_t)TD * TD * 4);
    nt_opt_free(&o), nt_set_vram(-1);
    unsetenv("NWC_IN_TAIL"), unsetenv("NWC_PLAN");
    return nwc_in_tail_n - n0;
}
static int test_plan_in_tail(void)
{
    if (nwc_backend() != BK_GPU) return printf("  no GPU\n"), NWC_SKIP;
    const size_t np = (size_t)TL * TD * TD;
    float *x[TS], *a = malloc(np * 4), *b = malloc(np * 4), la[TS], lb[TS];
    for (int s = 0; s < TS; s++) {
        x[s] = nt_host_alloc((size_t)TB * TD * 4);
        for (int i = 0; i < TB * TD; i++) x[s][i] = (float)sin(i * .013 * (s + 1)) + .1f * (float)s;
    }
    nt_mem_info m0, m;
    int bad = 0;
    tail_run("0", 0, 0, x, la, a, &m0);
    for (int k = 0; k < 3; k++) {   /* (second copies; the arena's tail; that and another program between) */
        const int n = tail_run(k ? "2" : "0", k == 2, m0.live, x, lb, b, &m);
        const int dl = memcmp(la, lb, sizeof la) != 0, dw = memcmp(a, b, np * 4) != 0, ok = !dl && !dw && m.offload > 0 && (k ? n > 0 : !n);
        printf("  %s: %d offloaded, %d steps' inputs into the arena; losses %s, weights %s%s\n", k == 2 ? "another program between" : k ? "the arena's tail" : "second copies",
               m.offload, n, dl ? "differ" : "the same", dw ? "differ" : "the same", ok ? "" : " FAIL");
        bad |= !ok;
    }
    for (int s = 0; s < TS; s++) nt_host_free(x[s]);
    free(a), free(b);
    nt_free_all();
    return bad;
}
NWC_TEST_F(plan_in_tail, NWC_T_QUICK | NWC_T_PLAIN);
/* a writer is not recomputed when a buffer it reads is written again before the recompute: z = sum_i (x A_i) (B_i A_i);
   AdamW over A_0..15, a 16 MB peak of other work, then AdamW over B_0..15, in place. B_i's gradient (y_i^T dz) A_i^T is a GEMM
   reading A_i, live across A_i's update: a recompute before B_i's update read the new A_i. Under recompute-only budgets the
   parameters are the unplanned ones after 3 steps, and the rule refuses candidates (plan.c nwc_plan_last_written). Winding
   128^3 recomputed a conv after AdamW (hfused) had updated its weights: the loss off from step 1 */
enum { WN = 16, WD = 256, WM = 512 };
static void written_run(int64_t live, int pct, float *out, int *refused, nt_mem_info *mi)
{
    static int run;
    run++;
    nt A[WN], Bp[WN], ps[2 * WN];
    for (int i = 0; i < WN; i++) {
        char na[32], nb[32];
        snprintf(na, 32, "wr%da%d", run, i), snprintf(nb, 32, "wr%db%d", run, i);
        A[i] = nt_param(na, 2, (int64_t[]){WD, WD}), Bp[i] = nt_param(nb, 2, (int64_t[]){WD, WD});
        nt_init_he(A[i], WD, 50 + i), nt_init_he(Bp[i], WD, 60 + i);
        ps[i] = A[i], ps[WN + i] = Bp[i];
    }
    nt_opt oa, ob;   /* (A's update, other work, then B's: B's gradients live across A's update) */
    nt_opt_init(&oa, NT_ADAMW, WN, ps), nt_opt_init(&ob, NT_ADAMW, WN, ps + WN);
    oa.lr = ob.lr = 1e-2;
    nwc_jit_reset();
    /* (the budget: pct of the live peak, plus every parameter so far and this run's optimiser state - the earlier runs' stay) */
    nt_set_vram(pct ? live * pct / 100 + nwc_persist_bytes() + (int64_t)2 * 2 * WN * WD * WD * 4 : 0);
    static float x[WM * WD], wq[WD * 2048];
    for (int i = 0; i < WM * WD; i++) x[i] = (float)sin(i * 0.071) + 0.2f * (float)cos(i * 0.0031);
    for (int i = 0; i < WD * 2048; i++) wq[i] = 0.01f * (float)sin(i * 0.013);
    float l, q;
    for (int st = 0; st < 3; st++) {
        nt_step_begin();
        nt xi = nt_input(NT_F32, 2, (int64_t[]){WM, WD}, x), z = nt_const(0);
        for (int i = 0; i < WN; i++) z = nt_add(z, nt_tanh(nt_matmul_f32(nt_tanh(nt_matmul_f32(xi, A[i])), nt_matmul_f32(Bp[i], A[i]))));
        nt loss = nt_mean_all(nt_square(z)), gs[2 * WN];
        nt_grad(loss, 2 * WN, ps, gs);
        nt_out(loss, &l);
        nt_opt_step(&oa, gs);
        /* (between the updates, a 16 MB peak of its own: a budget below it cuts B's gradients, whose recompute would read the new A) */
        nt y = nt_tanh(nt_matmul_f32(xi, nt_input(NT_F32, 2, (int64_t[]){WD, 2048}, wq)));
        nt_out(nt_mean_all(nt_matmul_f32(nt_transpose(y, 0, 1), y)), &q);
        nt_opt_step(&ob, gs + WN);
        nt_step_end();
    }
    *refused = nwc_plan_last_written, *mi = nt_mem_last();
    for (int i = 0; i < WN; i++)
        memcpy(out + (size_t)i * 2 * WD * WD, nwc_host_copy(A[i]), (size_t)WD * WD * 4), memcpy(out + ((size_t)i * 2 + 1) * WD * WD, nwc_host_copy(Bp[i]), (size_t)WD * WD * 4);
    nt_opt_free(&oa), nt_opt_free(&ob);
    nt_set_vram(-1);
}
static int test_plan_written(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    const int gpu = nwc_backend() == BK_GPU;   /* (bitwise on the GPU, whose sums are in a fixed order; hfused there) */
    const size_t n = (size_t)2 * WN * WD * WD;
    float *a = malloc(n * 4), *bb = malloc(n * 4);
    int bad = 0, r0, r1, seen = 0;
    nt_mem_info m0, m1;
    written_run(0, 0, a, &r0, &m0);
    setenv("NWC_PLAN", "recompute", 1);
    for (int pct = 70; pct >= 10; pct -= 30) {
        written_run(m0.live, pct, bb, &r1, &m1);
        const int diff = gpu ? memcmp(a, bb, n * 4) != 0 : maxrel(a, bb, (int64_t)n) > 1e-5;
        printf("  budget %d%% of the live peak: %d recomputed, %d candidates refused (a buffer read written again); parameters %s\n", pct, m1.recompute, r1,
               diff ? "differ FAIL" : "the unplanned bits");
        bad |= diff, seen += r1;
        const int sp = nt_mem_split(0), sp8 = nt_mem_split(8);   /* (the chooser's split: tiles / micro-batches that fit unplanned) */
        printf("  the chooser's split: %d tiles, %d micro-batches of a batch of 8\n", sp, sp8);
        if (pct == 10 && (sp < 2 || sp8 < 2 || 8 % sp8)) printf("  a split expected FAIL\n"), bad = 1;
    }
    unsetenv("NWC_PLAN");
    nwc_jit_reset();
    free(a), free(bb);
    if (!seen) printf("  the rule refused no candidate FAIL\n");
    return bad || !seen;
}
NWC_TEST_F(plan_written, NWC_T_QUICK | NWC_T_PLAIN);

/* a fresh cache (no device calibration) meeting a full device: the calibration's copy test (2 x 256 MB) ran mid-run, after the
   training arena held the memory, and its allocation failed the run ("calib: CUDA error 2"). Now it runs before the first arena,
   and when its buffers cannot be had (NWC_CALIB_FAIL=1: as on a full device) the spec bandwidth stands in and nothing is cached.
   A training step at a tight budget with an empty NWC_CACHE runs and gives the parameters of the same step on the warm cache */
static int calib_rm(const char *path, const struct stat *st, int flag, struct FTW *ftw)
{
    (void)st, (void)flag, (void)ftw;
    return remove(path);
}
static int calib_cached(const char *dir)
{
    char td[600];
    snprintf(td, sizeof td, "%s/tune", dir);
    DIR *d = opendir(td);
    int n = 0;
    for (struct dirent *e; d && (e = readdir(d));) n += !strncmp(e->d_name, "dev-", 4);
    if (d) closedir(d);
    return n;
}
static void calib_step(int64_t budget, float *out)
{
    static int run;
    char nm[32];
    snprintf(nm, sizeof nm, "calib%d", run++);
    nt W = nt_param(nm, 2, (int64_t[]){256, 256});
    nt_init_he(W, 256, 7);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 1, &W);
    nwc_jit_reset();
    nt_set_vram(budget);
    static float x[1024 * 256];
    for (int i = 0; i < 1024 * 256; i++) x[i] = (float)sin(i * 0.37);
    for (int st = 0; st < 2; st++) {
        nt_step_begin();
        nt h = nt_input(NT_F32, 2, (int64_t[]){1024, 256}, x), g[1];
        for (int i = 0; i < 4; i++) h = nt_tanh(nt_matmul_f32(h, W));
        nt_grad(nt_mean_all(nt_square(h)), 1, &W, g);
        nt_opt_step(&o, g);
        nt_step_end();
    }
    memcpy(out, nwc_host_copy(W), 256 * 256 * 4);
    nt_opt_free(&o);
    nt_set_vram(-1);
}
static int test_plan_calib(void)
{
    if (env_backend() != BK_GPU) return NWC_SKIP;
    static float a[256 * 256], b[256 * 256];
    calib_step(0, a);
    const int64_t live = nt_mem_last().live;
    char dir[] = "/tmp/nwc-calib-XXXXXX", *old = getenv("NWC_CACHE") ? strdup(getenv("NWC_CACHE")) : nullptr;
    if (!mkdtemp(dir)) return 1;
    setenv("NWC_CACHE", dir, 1), setenv("NWC_CALIB_FAIL", "1", 1);
    nwc_dev_calib_reset();
    calib_step(live / 3 + nwc_persist_bytes() + 3 * 256 * 256 * 4, b);   /* (a third of the live peak: planned) */
    const nt_mem_info m = nt_mem_last();
    const int same = !memcmp(a, b, sizeof a), c0 = calib_cached(dir);
    unsetenv("NWC_CALIB_FAIL");
    nwc_dev_calib_reset();
    double bw, rate[3];
    nwc_roofline(&bw, rate);
    const int c1 = calib_cached(dir);
    printf("  an empty cache, the copy test's buffers refused: a step at %.1f MB (%d recomputed, %d offloaded), parameters %s; %d calibrations cached; "
           "then measured: %.0f GB/s, %d cached\n", m.budget / 1e6, m.recompute, m.offload, same ? "the warm cache's" : "differ FAIL", c0, bw / 1e9, c1);
    if (old) setenv("NWC_CACHE", old, 1), free(old);
    else unsetenv("NWC_CACHE");
    nwc_dev_calib_reset();
    nwc_jit_reset();
    nftw(dir, calib_rm, 16, FTW_DEPTH | FTW_PHYS);
    return !same || c0 || c1 != 1 || !(bw > 0) || !(m.recompute + m.offload);
}
NWC_TEST_F(plan_calib, NWC_T_PLAIN);

/* recomputes under a tight budget give the unplanned step's bits, with block-split reductions (row sums of 64K elements: their
   partials and counters, k->part) among the stashed buffers, recomputed through partials of their own (plan.c re_part). A
   recompute's copy of such a writer sharing the original's partials added atomically (in another order each run) or read its
   unwritten output: the full winding net at 192^3 on 16 GB, 6 windows recomputed, lost bitwise determinism from step 1 */
enum { RB = 64, RN = 1 << 16 };
static void rsum_step(nt wp, const float *x, float *l, float *g)
{
    nt_step_begin();
    nt h = nt_mul(nt_input(NT_F32, 2, (int64_t[]){RB, RN}, x), nt_expand(nt_reshape(wp, 2, (int64_t[]){1, RN}), 2, (int64_t[]){RB, RN}));
    nt sk = nt_const(0);
    for (int i = 0; i < 3; i++) {
        nt s = nt_sum(nt_square(h), 1u << 1, 1);   /* [RB, 1]: a block-split reduction */
        h = nt_relu(nt_sub(h, nt_mul(nt_expand(nt_muls(s, 1e-6), 2, (int64_t[]){RB, RN}), h)));
        sk = nt_add(sk, nt_mean_all(s));   /* (read again at the end: a gap, its writer's recompute a candidate) */
    }
    nt loss = nt_add(nt_mean_all(nt_square(h)), nt_muls(sk, 1e-9)), gs[1];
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
        if (r) setenv("NWC_PLAN", "recompute", 1), setenv("NWC_MEM_RE_ALL", "1", 1);   /* (every candidate recomputed: the reductions among them) */
        for (int st = 0; st < 2; st++) rsum_step(wp, x, &l[r], g[r]);
        m[r] = nt_mem_last();
        rs[r] = nwc_plan_last_rsplit;
        unsetenv("NWC_PLAN"), unsetenv("NWC_MEM_RE_ALL");
        nt_set_vram(-1);
    }
    for (int r = 1; r < 3; r++) {
        const int d = memcmp(g[0], g[r], 4 * RN) != 0 || memcmp(&l[0], &l[r], 4) != 0;
        printf("  run %d: live %.1f MB, arena %.1f MB, %d recomputed (%d with partials) %d offloaded; %s\n", r, m[r].live / 1e6, m[r].arena / 1e6, m[r].recompute, rs[r], m[r].offload,
               d ? "differs from unplanned FAIL" : "the unplanned bits");
        bad |= d || !rs[r];   /* (the reductions recomputed, through partials of their own) */
    }
    nwc_jit_reset();
    free(x), free(g[0]), free(g[1]), free(g[2]);
    return bad;
}
NWC_TEST_F(plan_partials, NWC_T_QUICK | NWC_T_PLAIN);

/* compression where the bits are needed: logits whose row maxima's gradient (x == max) reads them after a long gap, beside
   tanh layers that fill the gap. Under NWC_PLAN=compress at a budget, the logits' bf16 copy matched no maximum: 0 / 0 in the
   gradient (megadv train's DINO heads, NaN from step 2). The plan keeps such buffers uncompressed (nwc_plan_last_cmpexact).
   Both copies: bf16, and NWC_MEM_COMPRESS=fp8's e4m3 (a block of 32 a scale: the gradient within e4m3's rounding) */
enum { CXM = 256, CXD = 64, CXN = 2048, CXL = 6 };
static void cmpx_run(int64_t budget, float *gw, float *loss, nt_mem_info *mi)
{
    static nt W, V[CXL];
    static float x[CXM * CXD];
    if (!W) {
        W = nt_param("cx_w", 2, (int64_t[]){CXD, CXN}), nt_init_he(W, CXD, 71);
        for (int i = 0; i < CXL; i++) {
            char nm[16];
            snprintf(nm, 16, "cx_v%d", i);
            V[i] = nt_param(nm, 2, (int64_t[]){CXD, CXD}), nt_init_he(V[i], CXD, 80 + i);
        }
        for (int i = 0; i < CXM * CXD; i++) x[i] = (float)sin(i * 0.037) + 0.3f * (float)cos(i * 0.0017);
    }
    nwc_jit_reset();
    nt_set_vram(budget ? budget + nwc_persist_bytes() : 0);
    nt_step_begin();
    nt xi = nt_input(NT_F32, 2, (int64_t[]){CXM, CXD}, x);
    nt L = nt_matmul_f32(xi, W), m = nt_amax(L, 2, 1);
    nt s = nt_sum(nt_exp(nt_sub(L, nt_expand(m, 2, (int64_t[]){CXM, CXN}))), 2, 1);
    nt h = xi;
    for (int i = 0; i < CXL; i++) h = nt_tanh(nt_matmul_f32(nt_mul(h, nt_expand(m, 2, (int64_t[]){CXM, CXD})), V[i]));
    nt lo = nt_add(nt_add(nt_mean_all(nt_log(s)), nt_mean_all(m)), nt_mean_all(nt_square(h)));
    nt ps[1 + CXL], gs[1 + CXL];
    ps[0] = W;
    for (int i = 0; i < CXL; i++) ps[1 + i] = V[i];
    nt_grad(lo, 1 + CXL, ps, gs);
    nt_out(lo, loss), nt_out(gs[0], gw);
    nt_step_end();
    *mi = nt_mem_last();
    nt_set_vram(-1);
}
static int test_plan_cmp_exact(void)
{
    if (env_backend() == BK_REF) return NWC_SKIP;
    float *g0 = malloc((size_t)CXD * CXN * 4), *g1 = malloc((size_t)CXD * CXN * 4), l0, l1;
    nt_mem_info m0, m1;
    /* (no map over the one it is made from: these logits' step then peaks at the kernel reading them, where no copy helps and none is made) */
    setenv("NWC_MEM_OVER", "0", 1);
    cmpx_run(0, g0, &l0, &m0);
    int bad = 0, hit = 0, ncmp[2] = {0, 0};
    for (int f8 = 0; f8 < 2; f8++)   /* (bf16 copies, then NWC_MEM_COMPRESS=fp8's e4m3 ones) */
    for (int pct = 90; pct >= 60; pct -= 15) {
        setenv("NWC_PLAN", "compress", 1), setenv("NWC_MEM_COMPRESS", f8 ? "fp8" : "bf16", 1);
        cmpx_run(m0.live * pct / 100, g1, &l1, &m1);
        int fin = isfinite(l1);
        for (int64_t i = 0; i < (int64_t)CXD * CXN; i++) fin &= isfinite(g1[i]);
        const double e = fin ? maxrel(g0, g1, (int64_t)CXD * CXN) : INFINITY;
        printf("  %s budget %d%%: %d compressed, %d kept for their bits; loss %.6f (%.6f), the logits' gradient max rel diff %.1e\n", f8 ? "fp8" : "bf16",
               pct, m1.compress, nwc_plan_last_cmpexact, (double)l1, (double)l0, e);
        bad |= !(e < (f8 ? 1.5e-1 : 3e-2)), hit += nwc_plan_last_cmpexact, ncmp[f8] += m1.compress;
    }
    unsetenv("NWC_PLAN"), unsetenv("NWC_MEM_COMPRESS"), unsetenv("NWC_MEM_OVER");
    nwc_jit_reset();
    free(g0), free(g1);
    if (!hit) printf("  no compressed buffer kept for its bits FAIL\n");
    if (!ncmp[0] || !ncmp[1]) printf("  nothing compressed (bf16 %d, fp8 %d) FAIL\n", ncmp[0], ncmp[1]);
    return bad || !hit || !ncmp[0] || !ncmp[1];
}
NWC_TEST_F(plan_cmp_exact, NWC_T_QUICK | NWC_T_PLAIN);

/* an 8-bit input (a scan's cube) goes after its last reader, as an f32 one does: a net that looks at it once needs less memory by its size
   (NWC_PLAN_IN8=0: held to the end, as before), its answers the same bits over steps whose cubes differ */
static int test_plan_in8(void)
{
    if (env_backend() == BK_REF || nwc_backend() != BK_GPU) return printf("  inputs are in the GPU's arena alone\n"), NWC_SKIP;
    enum { S = 128, H = S / 2, C = 8, STEPS = 3, NL = 3 };
    const int64_t n = (int64_t)S * S * S, m = (int64_t)H * H * H;
    uint8_t *x = malloc((size_t)(n * STEPS));
    float *o[2] = {malloc((size_t)(4 * m * STEPS)), malloc((size_t)(4 * m * STEPS))};
    int64_t ar[2] = {0};
    uint64_t h = 5;
    for (int64_t i = 0; i < n * STEPS; i++) h = nwc_hash(h, (uint64_t)i), x[i] = (uint8_t)(h >> 40);
    for (int a = 0; a < 2; a++) {
        setenv("NWC_PLAN_IN8", a ? "1" : "0", 1);
        nwc_jit_reset();
        nt w[NL + 1];
        for (int l = 0; l <= NL; l++) {
            char nm[16];
            snprintf(nm, sizeof nm, "in8.w%d", l);
            w[l] = nt_param(nm, 5, (int64_t[]){l < NL ? C : 1, C, 3, 3, 3}), nt_init_he(w[l], C * 27, 90 + l);
        }
        for (int s = 0; s < STEPS; s++) {
            nt_step_begin();
            nt v = nt_muls(nt_cast(nt_pixel_unshuffle(nt_input(NT_U8, 5, (int64_t[]){1, 1, S, S, S}, x + n * s), (int[]){2, 2, 2}), NT_F32), 1. / 256);
            for (int l = 0; l <= NL; l++) v = nt_conv(l ? nt_tanh(v) : v, w[l], (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);
            nt_out(v, o[a] + m * s);
            nt_step_end();
        }
        ar[a] = nt_mem_last().arena;
        nt_free_all();
    }
    unsetenv("NWC_PLAN_IN8"), nwc_jit_reset();
    const int same = !memcmp(o[0], o[1], (size_t)(4 * m * STEPS)), moved = memcmp(o[1], o[1] + m, (size_t)(4 * m)) != 0;
    const int ok = same && moved && ar[1] <= ar[0] - n * 9 / 10;
    printf("  arena %.2f MB, the input held %.2f MB; %d steps the same bits: %s%s\n", (double)ar[1] / 1e6, (double)ar[0] / 1e6, STEPS, same ? "yes" : "no", ok ? "" : " FAIL");
    free(x), free(o[0]), free(o[1]);
    return !ok;
}
NWC_TEST_F(plan_in8, NWC_T_QUICK);

/* maps stored over an input (plan.c find_over): a residual net's step, its maps in f32 and in bf16, with and without a budget: the bits
   of the step that stores none so, in less memory. And under a budget that recomputing alone does not meet, the arena with a remedy taken
   back where the plan stalls (NWC_MEM_BACK) against without: the same bits, no more memory */
static float over_step(const nt *w, float *const *g, const float *x)
{
    enum { c = 24, s = 48 };
    const int p1[3] = {1, 1, 1};
    float l;
    nt_step_begin();
    nt h = nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, 1, s, s, s}, x), w[0], nullptr, p1, nullptr, 1);
    for (int i = 1; i < 5; i++) {
        nt a = nt_reshape(h, 3, (int64_t[]){1, c, s * s * s}), m = nt_mean(a, 4u, 1), v = nt_mean(nt_square(nt_sub(a, m)), 4u, 1);
        h = nt_add(h, nt_conv(nt_reshape(nt_silu(nt_mul(nt_sub(a, m), nt_rsqrt(nt_adds(v, 1e-5)))), 5, (int64_t[]){1, c, s, s, s}), w[i], nullptr, p1, nullptr, 1));
    }
    nt L = nt_mean_all(nt_square(nt_adds(h, -.5))), q[5];
    nt_grad(L, 5, w, q);
    nt_out(L, &l);
    for (int i = 0; i < 5; i++) nt_out(q[i], g[i]);
    nt_step_end();
    return l;
}
extern int nwc_plan_last_over;
static int test_plan_over(void)
{
    enum { c = 24, s = 48 };
    if (env_backend() != BK_GPU) return printf("  on the GPU only\n"), NWC_SKIP;
    nt w[5];
    float *x = malloc(sizeof *x * s * s * s), *g[2][5];
    int bad = 0;
    for (int i = 0; i < s * s * s; i++) x[i] = (float)sin(i * .37) + .3f * (float)cos(i * .011);
    for (int i = 0; i < 5; i++) {
        char nm[16];
        snprintf(nm, 16, "ov%d", i), w[i] = nt_param(nm, 5, (int64_t[]){c, i ? c : 1, 3, 3, 3}), nt_init_he(w[i], 27 * (i ? c : 1), 50 + i);
        for (int k = 0; k < 2; k++) g[k][i] = malloc(sizeof(float) * 27 * c * c);
    }
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_WG_GSTORE", "0", 1);
    for (int b16 = 0; b16 < 2; b16++) {
        if (b16) setenv("NWC_STORE_BF16", ".1", 1);
        int64_t room = 0;
        for (int budget = 0; budget < 3; budget++) {
            float l[2];
            nt_mem_info m[2];
            int n[2];
            nt_set_vram(room);
            for (int k = 0; k < 2; k++) {
                setenv("NWC_MEM_OVER", k || budget == 2 ? "1" : "0", 1), setenv("NWC_MEM_BACK", k || budget < 2 ? "1" : "0", 1), nwc_jit_reset();
                if (budget == 2) setenv("NWC_PLAN", "recompute", 1);
                for (int rep = 0; rep < 2; rep++) l[k] = over_step(w, g[k], x);
                m[k] = nt_mem_last(), n[k] = nwc_plan_last_over;
            }
            int same = !memcmp(&l[0], &l[1], sizeof *l);
            for (int i = 0; i < 5; i++) same &= !memcmp(g[0][i], g[1][i], sizeof(float) * 27 * (size_t)(c * (i ? c : 1)));
            printf("  %s, %s: %d maps over an input; live peak %.2f -> %.2f MB, arena %.2f -> %.2f MB, %d / %d recomputed, %d / %d offloaded; the same bits: %s\n", b16 ? "bf16" : "f32",
                   budget == 2 ? "a smaller one, remedies taken back" : budget ? "a budget" : "no budget", n[1], m[0].live * 1e-6, m[1].live * 1e-6, m[0].arena * 1e-6, m[1].arena * 1e-6, m[0].recompute, m[1].recompute, m[0].offload,
                   m[1].offload, same ? "yes" : "NO");
            bad |= !same || (budget < 2 && n[0]) || !n[1] || m[1].live > m[0].live || (budget && m[1].arena > m[0].arena * (budget == 2 ? 1 : 1.05));
            room = (int64_t)((budget ? .3 : .6) * (double)m[0].live) + m[0].params;
            unsetenv("NWC_PLAN"), unsetenv("NWC_MEM_BACK");
        }
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_WG_GSTORE"), unsetenv("NWC_STORE_BF16"), unsetenv("NWC_MEM_OVER"), nt_set_vram(-1);
    for (int i = 0; i < 5; i++) free(g[0][i]), free(g[1][i]);
    return free(x), bad;
}
NWC_TEST_F(plan_over, NWC_T_QUICK | NWC_T_PLAIN);
