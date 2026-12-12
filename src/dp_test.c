/* Data parallel: 2 and 4 replicas at batch B / n each train as one replica at batch B, and their parameters stay bit for bit
   equal. On the GPU the replicas are on GPUs 0 and 1 where there are two (else both on one: their own streams and arenas);
   with adamw the copies between them go through pinned host memory (nwc_dp_staged), with sgd straight (peer access) where
   the devices allow it; GPU variants 6, 7: adamw staged in bf16 (NWC_DP_BF16=1), 2 and 4 replicas, to one replica's within bf16's
   rounding of the gradients, the replicas still equal. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "../third_party/ultra/fp.h"

void nwc_dp_replica_get(nt_node *t, int r, float *dst);
void nwc_dp_staged(int on);

enum { NB = 4, CI = 2, CH = 8, S = 8, NP = 5, STEPS = 4 };

/* STEPS steps of a small conv net (conv, group norm, relu, conv, mean, linear head) on the global batch NB; parameters out */
static void run(int kind, int reps, float *loss, float **pv, int64_t *pn, int *same)
{
    nt_set_devices(reps);
    const int64_t xs[5] = {NB, CI, S, S, S}, ts[2] = {NB, 3};
    static float x[NB * CI * S * S * S], tg[NB * 3];
    for (int i = 0; i < NB * CI * S * S * S; i++) x[i] = (float)sin(i * 0.731) + 0.1f * (float)(i % 7);
    for (int i = 0; i < NB * 3; i++) tg[i] = (float)cos(i * 1.3);
    nt w1 = nt_param("w1", 5, (int64_t[]){CH, CI, 3, 3, 3}), g1 = nt_param("g1", 1, (int64_t[]){CH}), b1 = nt_param("b1", 1, (int64_t[]){CH});
    nt w2 = nt_param("w2", 5, (int64_t[]){CH, CH, 3, 3, 3}), wl = nt_param("wl", 2, (int64_t[]){CH, 3}), bl = nt_param("bl", 1, (int64_t[]){3});
    nt_init_he(w1, CI * 27, 1), nt_init_he(w2, CH * 27, 2), nt_init_he(wl, CH, 3);
    nt_init_uniform(g1, 0.9, 1.1, 4);
    nt ps[NP + 1] = {w1, g1, b1, w2, wl, bl};
    nt_opt o;
    nt_opt_init(&o, kind, NP + 1, ps);
    o.lr = kind == NT_SGD ? 0.05 : 0.01, o.momentum = kind == NT_SGD ? 0.9 : 0;
    const int pad[3] = {1, 1, 1};
    for (int s = 0; s < STEPS; s++) {
        nt_step_begin();
        nt X = nt_input_split(NT_F32, 5, xs, x), T = nt_input_split(NT_F32, 2, ts, tg);
        nt h = nt_relu(nt_group_norm(nt_conv(X, w1, nullptr, pad, nullptr, 1), 2, g1, b1, 1e-5));
        h = nt_relu(nt_conv(h, w2, nullptr, pad, nullptr, 1));
        nt z = nt_linear(nt_mean(h, 4 | 8 | 16, 0), wl, bl);
        nt l = nt_mse(z, T);
        nt g[NP + 1];
        nt_grad(l, NP + 1, ps, g);
        nt_opt_step(&o, g);
        nt_out(l, &loss[s]);
        nt_step_end();
    }
    *same = 1;
    for (int i = 0; i <= NP; i++) {
        pn[i] = nwc_numel(ps[i]);
        pv[i] = malloc((size_t)pn[i] * sizeof(float));
        nt_param_get(ps[i], pv[i]);
        float *q = malloc((size_t)pn[i] * sizeof(float));
        for (int r = 1; r < reps; r++) {
            nwc_dp_replica_get(ps[i], r, q);
            *same &= !memcmp(q, pv[i], (size_t)pn[i] * sizeof(float));
        }
        free(q);
    }
    nt_opt_free(&o);
    nt_free_all();
    nt_set_devices(1);
}

static int dp(int bk)
{
    nwc_set_backend(bk);
    int bad = 0;
    for (int v = 0; v < (bk == BK_GPU ? 8 : 6); v++) {
        const int bf = v >= 6, kind = bf || (v & 1), reps = v < 2 || v == 4 || v == 5 || v == 6 ? 2 : 4, k = kind ? NT_ADAMW : NT_SGD;
        if (bf) setenv("NWC_DP_BF16", "1", 1);
        if (v >= 2 && v < 4) setenv("NWC_DP_BUCKET_MB", "0.0005", 1);   /* (4 replicas: buckets of 131 floats, the larger gradients alone) */
        if (v >= 4) setenv("NWC_VRAM", getenv("DPT_VRAM") ? getenv("DPT_VRAM") : "200K", 1), setenv("NWC_PLAN", "offload", 1);   /* (host offload in the replicas) */
        float l1[STEPS], l2[STEPS], *p1[NP + 1], *p2[NP + 1];
        int64_t n[NP + 1];
        int s1, s2;
        nwc_dp_staged(bk == BK_GPU && kind);   /* GPU, adamw: the copies between replicas through host memory */
        run(k, 1, l1, p1, n, &s1);
        run(k, reps, l2, p2, n, &s2);
        nwc_dp_staged(-1);
        unsetenv("NWC_DP_BUCKET_MB"), unsetenv("NWC_DP_BF16");
        const nt_mem_info mi = nt_mem_last();
        if (v >= 4) unsetenv("NWC_VRAM"), unsetenv("NWC_PLAN"), printf("  (the last plan offloaded %d buffers)\n", mi.offload);
        double e = 0, m = 0;
        for (int i = 0; i <= NP; i++)
            for (int64_t j = 0; j < n[i]; j++) e = fmax(e, fabs((double)p1[i][j] - p2[i][j])), m = fmax(m, fabs((double)p1[i][j]));
        double le = 0;
        for (int s = 0; s < STEPS; s++) le = fmax(le, fabs((double)l1[s] - l2[s]) / fabs((double)l1[s]));
        printf("  %s%s%s: loss %.6f -> %.6f (1 replica, batch %d) vs %.6f -> %.6f (%d x %d); parameters differ by %.2e (max %.3f), loss %.1e; "
               "replicas equal %d\n", kind ? "adamw" : "sgd", bk == BK_GPU && kind ? " (staged)" : "", bf ? " bf16" : "", l1[0], l1[STEPS - 1], NB, l2[0], l2[STEPS - 1], reps, NB / reps, e, m, le, s2);
        bad |= !(fp_le(e, (bf ? 2e-3 : 2e-4) * m) && fp_le(le, bf ? 1e-3 : 1e-4) && s2 && fp_lt(l1[STEPS - 1], l1[0]));
        for (int i = 0; i <= NP; i++) free(p1[i]), free(p2[i]);
    }
    nwc_set_backend(BK_CPU);
    return bad;
}

static int test_dp_cpu(void) { return dp(BK_CPU); }
NWC_TEST_F(dp_cpu, NWC_T_QUICK);
static int test_dp_gpu(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) || n < 1) return printf("  no GPU\n"), NWC_SKIP;
    return dp(BK_GPU);
}
NWC_TEST_F(dp_gpu, NWC_T_QUICK | NWC_T_PLAIN);   /* (replicas against one to 2e-4: an mx4 rounding flip is more) */
