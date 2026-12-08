/* The memory planner: a training step under a budget below its live-range peak (recomputation, host offload, both) gives
   the unplanned step's loss and gradients, and its arena fits the budget. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"

enum { NL = 5, C = 8, S = 16, NB = 2 };

static nt W[NL], G[NL], Bi[NL];

/* a conv - GN - relu stack and a loss; loss into *l, the gradients into g */
static void step(float *l, float **g)
{
    static float x[NB * S * S * S];
    for (int i = 0; i < NB * S * S * S; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    const int pad[3] = {1, 1, 1};
    nt_step_begin();
    nt h = nt_input(NT_F32, 5, (int64_t[]){NB, 1, S, S, S}, x);
    for (int i = 0; i < NL; i++) {
        h = nt_conv(h, W[i], nullptr, pad, nullptr, 1);
        h = nt_relu(nt_group_norm(h, 2, G[i], Bi[i], 1e-5));
    }
    nt loss = nt_mean_all(nt_square(nt_sub(h, nt_const(0.5))));
    nt ps[3 * NL], gs[3 * NL];
    for (int i = 0; i < NL; i++) ps[3 * i] = W[i], ps[3 * i + 1] = G[i], ps[3 * i + 2] = Bi[i];
    nt_grad(loss, 3 * NL, ps, gs);
    nt_out(loss, l);
    for (int i = 0; i < 3 * NL; i++) nt_out(gs[i], g[i]);
    nt_step_end();
}

/* the backend NWC_BACKEND names (an earlier test may have left another) */
static int env_backend(void)
{
    const char *e = getenv("NWC_BACKEND");
    nwc_set_backend(e && !strcmp(e, "gpu") ? BK_GPU : e && !strcmp(e, "ref") ? BK_REF : BK_CPU);
    return nwc_backend();
}

static double maxrel(const float *a, const float *b, int64_t n)
{
    double m = 0, s = 0;
    for (int64_t i = 0; i < n; i++) s = fmax(s, fabs(a[i]));
    for (int64_t i = 0; i < n; i++) m = fmax(m, fabs(a[i] - b[i]) / (s + 1e-12));
    return m;
}

static int test_plan_budget(void)
{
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
    step(&l0, ref);
    const nt_mem_info m0 = nt_mem_last();
    printf("  unplanned: buffers %.2f MB, live peak %.2f MB, arena %.2f MB\n", m0.naive / 1e6, m0.live / 1e6, m0.arena / 1e6);
    int bad = m0.arena > m0.naive || m0.arena < m0.live;
    const char *modes[3] = {nullptr, "recompute", "offload"};
    for (int md = 0; md < 3; md++) {
        if (modes[md]) setenv("NWC_PLAN", modes[md], 1);
        else unsetenv("NWC_PLAN");
        const int64_t arena_budget = m0.live * (md == 1 ? 75 : 60) / 100;   /* (recomputation alone bottoms out higher; on the GPU the inputs stay) */
        nt_set_vram(arena_budget + m0.params);
        nwc_jit_reset();
        for (int rep = 0; rep < 3; rep++) step(&l1, got);   /* (the GPU replays a graph from the second run) */
        const nt_mem_info m = nt_mem_last();
        double e = fabs(l1 - l0) / fabs(l0);
        for (int i = 0; i < 3 * NL; i++) e = fmax(e, maxrel(ref[i], got[i], n[i]));
        printf("  %-9s budget %.2f MB: arena %.2f MB, %d recomputed, %d offloaded (%.2f MB host); max rel diff %.1e\n", modes[md] ? modes[md] : "both",
               arena_budget / 1e6, m.arena / 1e6, m.recompute, m.offload, m.host / 1e6, e);
        bad |= e > 1e-5 || m.arena > arena_budget || (md == 1 && (!m.recompute || m.offload)) || (md == 2 && (!m.offload || m.recompute)) ||
               !(m.recompute + m.offload);
    }
    unsetenv("NWC_PLAN");
    nt_set_vram(-1);
    nwc_jit_reset();
    for (int i = 0; i < 3 * NL; i++) free(ref[i]), free(got[i]);
    return bad;
}
NWC_TEST(plan_budget);
