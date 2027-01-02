/* Attention as one node (nwc_attention, OP_ATTN): on the reference against nt_attention's composite (value and the gradients
   of q, k, v and a mask), then compiled (the scalar kernel on the CPU and the GPU under f32, the tensor-core kernels under
   NWC_GEMM=bf16, NWC_ACT=fp8 and the fp8 forward of NWC_ATTN_FP8=1) against the reference. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "jit.h"

typedef struct { const char *name; int B, H, Sq, Sk, D, Dv, mask, causal, win; double sc; } acase;

/* y = attention(q, k, v, mask) and its gradients (q, k, v, mask) of sum(y r), into o; fused 0: the composite with the hidden
   keys as an additive -1e30 */
static int64_t run(const acase *c, int backend, int fused, float *o)
{
    nwc_set_backend(backend);
    const int64_t qs[4] = {c->B, c->H, c->Sq, c->D}, ks[4] = {c->B, c->H, c->Sk, c->D}, vs[4] = {c->B, c->H, c->Sk, c->Dv};
    const int64_t ms[3] = {c->H, c->Sq, c->Sk}, ys[4] = {c->B, c->H, c->Sq, c->Dv};
    nt P[4] = {nt_param("q", 4, qs), nt_param("k", 4, ks), nt_param("v", 4, vs), nt_param("m", 3, ms)};
    for (int i = 0; i < 4; i++) nt_init_uniform(P[i], i == 3 ? -2 : -c->sc, i == 3 ? 2 : c->sc, 11 + (uint64_t)i);
    nt_step_begin();
    nt m = c->mask ? P[3] : nullptr, y;
    if (fused) y = nwc_attention(P[0], P[1], P[2], m, c->causal, c->win);
    else {
        if (c->causal || c->win) {
            float *h = malloc(sizeof(float) * (size_t)c->Sq * c->Sk);
            for (int i = 0; i < c->Sq; i++)
                for (int j = 0; j < c->Sk; j++)
                    h[i * c->Sk + j] = (c->causal && j > i) || (c->win && (i - j >= c->win || j - i >= c->win)) ? -1e30f : 0.f;
            nt hb = nt_input(NT_F32, 2, (int64_t[]){c->Sq, c->Sk}, h);
            free(h);
            m = m ? nt_add(m, hb) : hb;
        }
        setenv("NWC_ATTN", "0", 1);
        y = nt_attention(P[0], P[1], P[2], m);
        unsetenv("NWC_ATTN");
    }
    nt r = nt_rand(4, ys, 5), g[4];
    const int np = c->mask ? 4 : 3;
    nt_grad(nt_sum_all(nt_mul(y, nt_adds(r, -0.4))), np, P, g);
    int64_t n = 0;
    nt_out(y, o), n += nt_numel(y);
    for (int i = 0; i < np; i++) nt_out(g[i], o + n), n += nt_numel(g[i]);
    nt_step_end();
    nt_free_all();
    return n;
}

static int cmp(const char *what, const acase *c, const float *a, const float *b, double tol)
{
    /* per part (y, dq, dk, dv, dmask): the largest error against the part's largest value */
    const int64_t len[5] = {(int64_t)c->B * c->H * c->Sq * c->Dv, (int64_t)c->B * c->H * c->Sq * c->D, (int64_t)c->B * c->H * c->Sk * c->D,
                            (int64_t)c->B * c->H * c->Sk * c->Dv, (int64_t)c->H * c->Sq * c->Sk};
    static const char *const nm[5] = {"y", "dq", "dk", "dv", "dm"};
    int64_t off = 0;
    int bad = 0;
    printf("  %-8s %-10s", c->name, what);
    for (int t = 0; t < (c->mask ? 5 : 4); t++) {
        double mx = 0, err = 0, sum = 0;
        for (int64_t i = 0; i < len[t]; i++) {
            mx = fmax(mx, fabs(a[off + i]));
            const double e = fabs((double)a[off + i] - b[off + i]);
            err = e > err || e != e ? e : err, sum += e;
        }
        const int ok = err <= tol * mx;
        printf(" %s %.1e%s", nm[t], err / mx, ok ? "" : " FAIL");
        if (!t) printf(" (mean %.1e)", sum / (double)len[t] / mx);
        bad |= !ok;
        off += len[t];
    }
    printf("\n");
    return bad;
}

static const acase cases[] = {
    {"plain", 2, 3, 37, 37, 48, 48, 0, 0, 0, 1.5},
    {"mask", 2, 2, 40, 70, 32, 16, 1, 0, 0, 1.5},
    {"causal", 1, 2, 70, 70, 64, 64, 0, 1, 0, 2},
    {"window", 1, 1, 50, 50, 16, 24, 1, 0, 5, 1.5},
    {"long", 1, 2, 300, 260, 64, 32, 0, 0, 0, 1},
    {"dims", 2, 1, 20, 33, 24, 40, 1, 1, 0, 1.5},
    {"wind48", 1, 3, 131, 131, 48, 48, 0, 0, 0, 1.5},   /* (winding's head dims: the encoder's 48, the decoder's 32) */
    {"wind32", 2, 2, 97, 213, 32, 32, 0, 0, 0, 1.5},
    {"causal48", 1, 2, 150, 150, 48, 48, 1, 1, 0, 1.5},
    {"head128", 1, 2, 140, 150, 128, 128, 0, 0, 0, 1.5},   /* (primus' head dim: the backward's tiles within shared memory) */
};
enum { NCASE = sizeof cases / sizeof *cases };

static int64_t size_of(const acase *c)
{
    return (int64_t)c->B * c->H * (2 * c->Sq * c->Dv + c->Sq * c->D + c->Sk * (c->D + c->Dv)) + (int64_t)c->H * c->Sq * c->Sk + 16;
}

static int test_attn_fused(void)
{
    int bad = 0, ngpu = 0;
    const int gpu = !cudaGetDeviceCount(&ngpu) && ngpu > 0;
    char gm[16] = "";
    if (getenv("NWC_GEMM")) snprintf(gm, sizeof gm, "%s", getenv("NWC_GEMM"));
    char f16[8] = "";   /* (its own arm below: the others' forward bf16, whatever the caller set) */
    if (getenv("NWC_ATTN_F16")) snprintf(f16, sizeof f16, "%s", getenv("NWC_ATTN_F16"));
    unsetenv("NWC_ATTN_F16");
    const int was = nwc_backend();
    for (int i = 0; i < NCASE; i++) {
        const acase *c = &cases[i];
        float *ref = malloc(sizeof(float) * (size_t)size_of(c)), *o = malloc(sizeof(float) * (size_t)size_of(c));
        run(c, BK_REF, 1, ref);
        run(c, BK_REF, 0, o);
        bad |= cmp("composite", c, ref, o, 1e-5);
        run(c, BK_CPU, 1, o);
        bad |= cmp("cpu", c, ref, o, 1e-4);
        if (gpu) {
            setenv("NWC_GEMM", "f32", 1);   /* (the f32 variants f32 whatever the suite's mode: NWC_GEMM=bf16, NWC_PREC=auto) */
            run(c, BK_GPU, 1, o);
            bad |= cmp("gpu f32", c, ref, o, 1e-4);
            {   /* the tiled f32 backward: the same bits twice; walked tiles of 64 (forced); against the scalar backward */
                float *o2 = malloc(sizeof(float) * (size_t)size_of(c));
                const int64_t n = run(c, BK_GPU, 1, o2);
                if (memcmp(o, o2, sizeof(float) * (size_t)n)) printf("  %-8s gpu f32 not bit-identical across runs FAIL\n", c->name), bad = 1;
                setenv("NWC_ATTN_SIMT_W", "64", 1);
                run(c, BK_GPU, 1, o2);
                bad |= cmp("gpu f32 w64", c, ref, o2, 1e-4);
                unsetenv("NWC_ATTN_SIMT_W");
                setenv("NWC_ATTN_SIMT", "fwd", 1);
                run(c, BK_GPU, 1, o2);
                bad |= cmp("gpu scalar", c, ref, o2, 1e-4);
                bad |= cmp("tiled-scal", c, o2, o, 1e-4);
                unsetenv("NWC_ATTN_SIMT");
                free(o2);
            }
            setenv("NWC_GEMM", "bf16", 1);
            run(c, BK_GPU, 1, o);
            bad |= cmp("gpu bf16", c, ref, o, 3e-2);
            {   /* (the forward's products in f16: closer than bf16's over the output, the gradients bf16's still) */
                float *o2 = malloc(sizeof(float) * (size_t)size_of(c)), *o3 = malloc(sizeof(float) * (size_t)size_of(c));
                setenv("NWC_ATTN_F16", "1", 1);
                const int64_t n = run(c, BK_GPU, 1, o2);
                bad |= cmp("gpu f16", c, ref, o2, 3e-2);
                run(c, BK_GPU, 1, o3);
                unsetenv("NWC_ATTN_F16");
                if (memcmp(o2, o3, sizeof(float) * (size_t)n)) printf("  %-8s gpu f16 not bit-identical across runs FAIL\n", c->name), bad = 1;
                double eb = 0, eh = 0;
                for (int64_t j = 0; j < (int64_t)c->B * c->H * c->Sq * c->Dv; j++) eb += fabs((double)o[j] - ref[j]), eh += fabs((double)o2[j] - ref[j]);
                if (!(eh < eb)) printf("  %-8s gpu f16's output no closer than bf16's: %.2e against %.2e FAIL\n", c->name, eh, eb), bad = 1;
                free(o2), free(o3);
            }
            {
                float *o2 = malloc(sizeof(float) * (size_t)size_of(c));
                const int64_t n = run(c, BK_GPU, 1, o2);
                if (memcmp(o, o2, sizeof(float) * (size_t)n)) printf("  %-8s gpu bf16 not bit-identical across runs FAIL\n", c->name), bad = 1;
                setenv("NWC_ATTN_FA2", "1", 1);   /* (the backward v3: fixed-point dq; not the default yet) */
                run(c, BK_GPU, 1, o2);
                bad |= cmp("gpu bf16 v3", c, ref, o2, 3e-2);
                if (nwc_gpu_has(GPU_MXMMA)) {   /* (v3 with dV and dP in block-scaled e4m3: dO, v, P 3 mantissa bits) */
                    setenv("NWC_ATTN_FP8_BWD", "1", 1);
                    run(c, BK_GPU, 1, o2);
                    bad |= cmp("gpu fp8 bwd", c, ref, o2, 0.2);
                    setenv("NWC_ATTN_FP8_BWD", "2", 1);   /* (dK and dQ too) */
                    run(c, BK_GPU, 1, o2);
                    bad |= cmp("gpu fp8 bwd2", c, ref, o2, 0.2);
                    unsetenv("NWC_ATTN_FP8_BWD");
                }
                unsetenv("NWC_ATTN_FA2");
                free(o2);
            }
            setenv("NWC_ACT", "fp8", 1);
            setenv("NWC_ATTN_FP8", "0", 1);
            run(c, BK_GPU, 1, o);
            bad |= cmp("gpu fp8 act", c, ref, o, 3e-2);
            setenv("NWC_ATTN_FP8", "1", 1);   /* the fp8 forward (forced: by default small ones stay bf16): e4m3 q, k, v, P (3 mantissa bits) */
            run(c, BK_GPU, 1, o);
            bad |= cmp("gpu fp8 attn", c, ref, o, 0.2);
            setenv("NWC_ATTN_FP8_G", "2", 1), setenv("NWC_ATTN_FP8_NW", "1", 1);   /* (16-query tiles, two a block) */
            run(c, BK_GPU, 1, o);
            bad |= cmp("gpu fp8 g2", c, ref, o, 0.2);
            unsetenv("NWC_ATTN_FP8_G"), unsetenv("NWC_ATTN_FP8_NW");
            setenv("NWC_ATTN_FP8_RES", "0", 1);   /* (a key tile at a time) */
            run(c, BK_GPU, 1, o);
            bad |= cmp("gpu fp8 tile", c, ref, o, 0.2);
            {   /* (the next tile's scores before this one's softmax, or after: the same arithmetic, the same bits) */
                float *o2 = malloc(sizeof(float) * (size_t)size_of(c));
                setenv("NWC_ATTN_PP", "1", 1);
                const int64_t n = run(c, BK_GPU, 1, o2);
                unsetenv("NWC_ATTN_PP");
                if (memcmp(o, o2, sizeof(float) * (size_t)n)) printf("  %-8s gpu fp8 tile pipelined and not differ FAIL\n", c->name), bad = 1;
                free(o2);
            }
            unsetenv("NWC_ACT"), unsetenv("NWC_ATTN_FP8"), unsetenv("NWC_ATTN_FP8_RES");
            if (gm[0]) setenv("NWC_GEMM", gm, 1);
            else unsetenv("NWC_GEMM");
        }
        free(ref), free(o);
    }
    if (f16[0]) setenv("NWC_ATTN_F16", f16, 1);
    nwc_set_backend(was);
    fflush(stdout);
    return bad;
}
NWC_TEST_F(attn_fused, NWC_T_QUICK);

/* a bf16 attention's readers and its backward read o and the log-sum-exp from a bf16 copy written right after it (graph.c
   nwc_attention, NWC_ATTN_SAVE=1): the f32 output (Dv + 1 floats a query) is read by the copy's writer alone. A step whose
   backward reads the output (its square's gradient) holds less at its peak than with NWC_ATTN_SAVE=0 (the f32 output kept
   for it), and the gradients agree within bf16 */
static int64_t save_run(float *o, int64_t *live)
{
    enum { H = 4, S = 1024, D = 48 };
    const int64_t qs[4] = {1, H, S, D};
    nt P[3] = {nt_param("sq", 4, qs), nt_param("sk", 4, qs), nt_param("sv", 4, qs)};
    for (int i = 0; i < 3; i++) nt_init_uniform(P[i], -1.5, 1.5, 31 + (uint64_t)i);
    nt_step_begin();
    nt y = nwc_attention(P[0], P[1], P[2], nullptr, 0, 0), z = nt_mul(y, y), g[3];
    for (int i = 0; i < 6; i++) z = nt_add(nt_sin(z), nt_mul(z, nt_cos(z)));   /* (a forward that goes on: the output's f32 copy free by then) */
    nt_grad(nt_sum_all(z), 3, P, g);
    int64_t n = 0;
    for (int i = 0; i < 3; i++) nt_out(g[i], o + n), n += nt_numel(g[i]);
    nt_step_end();
    *live = nt_mem_last().live;
    nt_free_all();
    return n;
}
static int test_attn_save(void)
{
    int ngpu = 0;
    if (cudaGetDeviceCount(&ngpu) || !ngpu) return printf("  (no GPU)\n"), NWC_SKIP;
    const int was = nwc_backend();
    char gm[16] = "";
    if (getenv("NWC_GEMM")) snprintf(gm, sizeof gm, "%s", getenv("NWC_GEMM"));
    nwc_set_backend(BK_GPU), setenv("NWC_GEMM", "bf16", 1);
    static float o[2][3 * 4 * 1024 * 48];
    int64_t l1, l0;
    char sv[16] = "", go[16] = "";
    if (getenv("NWC_ATTN_SAVE")) snprintf(sv, sizeof sv, "%s", getenv("NWC_ATTN_SAVE"));
    if (getenv("NWC_GRAPHOPT")) snprintf(go, sizeof go, "%s", getenv("NWC_GRAPHOPT"));
    setenv("NWC_GRAPHOPT", "0", 1);   /* (its rewrites store none of those maps either: 4.72 MB at the peak without the copy, 9.08 with it) */
    setenv("NWC_RECOMP_DEEP", "0", 1);   /* (the maps after it stored, the peak past the attention: computed from the output, as they are now, the peak is elsewhere) */
    setenv("NWC_ATTN_SAVE", "1", 1);
    const int64_t n = save_run(o[0], &l1);
    setenv("NWC_ATTN_SAVE", "0", 1);
    save_run(o[1], &l0);
    unsetenv("NWC_RECOMP_DEEP");
    if (*go) setenv("NWC_GRAPHOPT", go, 1); else unsetenv("NWC_GRAPHOPT");
    if (*sv) setenv("NWC_ATTN_SAVE", sv, 1); else unsetenv("NWC_ATTN_SAVE");
    if (*gm) setenv("NWC_GEMM", gm, 1); else unsetenv("NWC_GEMM");
    nwc_set_backend(was);
    double e = 0, m = 0;
    for (int64_t i = 0; i < n; i++) e = fmax(e, fabs(o[0][i] - o[1][i])), m = fmax(m, fabs(o[1][i]));
    printf("  live peak %.2f MB (%.2f MB with NWC_ATTN_SAVE=0); gradients off by up to %.1e of their largest\n", l1 / 1e6, l0 / 1e6, e / m);
    return !(l1 < l0 && e <= 2e-2 * m);
}
NWC_TEST_F(attn_save, NWC_T_QUICK);

/* NWC_STORE_BF16: a bf16 attention's q, k and v, and the map they are cut from, stored bf16 (lower.c store_reader), where NWC_STORE_BF16_ATTN=0
   keeps them f32: less live memory, and a gradient no further from a step that stores everything in f32 than bf16's rounding */
static int64_t store_run(float *o, int64_t *live)
{
    enum { B = 8, S = 256, H = 4, D = 32, C = H * D };
    nt P[3] = {nt_param("stx", 3, (int64_t[]){B, S, C}), nt_param("stw", 2, (int64_t[]){C, 3 * C}), nt_param("sto", 2, (int64_t[]){C, C})};
    for (int i = 0; i < 3; i++) nt_init_uniform(P[i], i ? -.1 : -1, i ? .1 : 1, 41 + (uint64_t)i);
    nt_step_begin();
    nt h = P[0], g[3];
    for (int l = 0; l < 2; l++) {
        nt t = nt_matmul(nt_tanh(h), P[1]), q[3];
        for (int i = 0; i < 3; i++) q[i] = nt_transpose(nt_reshape(nt_slice(t, (int64_t[]){0, 0, i * C}, (int64_t[]){B, S, (i + 1) * C}), 4, (int64_t[]){B, S, H, D}), 1, 2);
        for (int i = 0; i < 2; i++) q[i] = nt_mul(q[i], nt_rsqrt(nt_adds(nt_mean(nt_square(q[i]), 8, 1), 1e-4)));
        h = nt_add(h, nt_matmul(nt_reshape(nt_transpose(nwc_attention(q[0], q[1], q[2], nullptr, 0, 0), 1, 2), 3, (int64_t[]){B, S, C}), P[2]));
    }
    nt_grad(nt_mean_all(nt_square(h)), 3, P, g);
    int64_t n = 0;
    for (int i = 0; i < 3; i++) nt_out(g[i], o + n), n += nt_numel(g[i]);
    nt_step_end();
    *live = nt_mem_last().live;
    nt_free_all();
    return n;
}
static int test_attn_store(void)
{
    int ngpu = 0;
    if (cudaGetDeviceCount(&ngpu) || !ngpu) return printf("  (no GPU)\n"), NWC_SKIP;
    const int was = nwc_backend();
    char gm[16] = "";
    if (getenv("NWC_GEMM")) snprintf(gm, sizeof gm, "%s", getenv("NWC_GEMM"));
    nwc_set_backend(BK_GPU), setenv("NWC_GEMM", "bf16", 1);
    static float o[3][8 * 256 * 128 + 4 * 128 * 128];
    int64_t lv[3], n = 0;
    for (int a = 0; a < 3; a++) {   /* (all f32; stored bf16 but the attention's; those too) */
        if (a) setenv("NWC_STORE_BF16", ".1", 1);
        if (a == 1) setenv("NWC_STORE_BF16_ATTN", "0", 1);
        nwc_jit_reset(), n = store_run(o[a], &lv[a]);
        unsetenv("NWC_STORE_BF16"), unsetenv("NWC_STORE_BF16_ATTN");
    }
    if (*gm) setenv("NWC_GEMM", gm, 1); else unsetenv("NWC_GEMM");
    nwc_set_backend(was);
    double e[3] = {0}, m = 0;
    for (int64_t i = 0; i < n; i++) {
        m += (double)o[0][i] * o[0][i];
        for (int a = 1; a < 3; a++) e[a] += ((double)o[a][i] - o[0][i]) * ((double)o[a][i] - o[0][i]);
    }
    for (int a = 1; a < 3; a++) e[a] = sqrt(e[a] / m);
    printf("  live peak %.2f MB all f32, %.2f MB, %.2f MB with the attention's maps bf16; gradients off f32's by %.1e and %.1e\n", lv[0] / 1e6, lv[1] / 1e6, lv[2] / 1e6, e[1], e[2]);
    return !(lv[2] < lv[1] && e[2] < 2e-2);
}
NWC_TEST_F(attn_store, NWC_T_QUICK | NWC_T_PLAIN);
