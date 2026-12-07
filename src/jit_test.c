/* Compiled programs: replay (one program per distinct step), large reductions, and training on each backend against the
   reference. */
#include <math.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "../third_party/ultra/fp.h"

double nwc_train_spirals(int kind, int steps, double lr, double *loss0, double *loss1);

static int have_gpu(void)
{
    int n = 0;
    return !cudaGetDeviceCount(&n) && n > 0;
}

/* reductions big enough for the GPU's block-per-output path, and a scatter */
static int big(int bk)
{
    enum { N = 3000, M = 7 };
    static float x[N * M];
    for (int i = 0; i < N * M; i++) x[i] = (float)sin(i * 0.37) + 0.01f * (float)(i % 13);
    float s[M], m[M], t, r[M], ref_s[M], ref_m[M], ref_t, ref_r[M];
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        nt_step_begin();
        nt X = nt_input(NT_F32, 2, (int64_t[]){N, M}, x);
        const int32_t idx[5] = {0, 3, 3, 6, 1};
        nt I = nt_input(NT_I32, 1, (int64_t[]){5}, idx);
        nt_out(nt_sum(X, 1, 0), pass ? s : ref_s);
        nt_out(nt_amax(X, 1, 0), pass ? m : ref_m);
        nt_out(nt_mean_all(nt_exp(X)), pass ? &t : &ref_t);
        nt_out(nt_scatter_add(I, nt_slice(nt_sum(X, 1, 0), (int64_t[]){0}, (int64_t[]){5}), M), pass ? r : ref_r);
        nt_step_end();
        nt_free_all();
    }
    int bad = 0;
    for (int i = 0; i < M; i++) {
        bad |= !fp_le(fabs(s[i] - ref_s[i]), 1e-3 * (1 + fabs(ref_s[i])));
        bad |= !fp_le(fabs(m[i] - ref_m[i]), 1e-6);
        bad |= !fp_le(fabs(r[i] - ref_r[i]), 1e-3 * (1 + fabs(ref_r[i])));
    }
    bad |= !fp_le(fabs(t - ref_t), 1e-5 * ref_t);
    printf("  sum[0] %.6g (%.6g) max[0] %.6g (%.6g) mean exp %.7g (%.7g) scatter[3] %.6g (%.6g)\n", s[0], ref_s[0], m[0], ref_m[0], t,
           ref_t, r[3], ref_r[3]);
    nwc_set_backend(BK_CPU);
    return bad;
}
static int test_jit_big_cpu(void) { return big(BK_CPU); }
NWC_TEST(jit_big_cpu);
static int test_jit_big_gpu(void) { return have_gpu() ? big(BK_GPU) : (printf("  no GPU\n"), NWC_SKIP); }
NWC_TEST(jit_big_gpu);

/* training: the same run on the reference and on bk; the loss curves agree and the steps replay one program */
static int train(int bk)
{
    double r0, r1, a0, a1;
    nwc_set_backend(BK_REF);
    const double ra = nwc_train_spirals(NT_ADAMW, 60, 0.01, &r0, &r1);
    nt_free_all();
    nwc_set_backend(bk);
    const nwc_jit_stats s0 = nwc_jit_get_stats();
    const double aa = nwc_train_spirals(NT_ADAMW, 60, 0.01, &a0, &a1);
    const nwc_jit_stats s1 = nwc_jit_get_stats();
    nt_free_all();
    nwc_set_backend(BK_CPU);
    printf("  reference loss %.5f -> %.5f (accuracy %.3f); compiled %.5f -> %.5f (%.3f); %d runs, %d new programs\n", r0, r1, ra, a0, a1, aa,
           s1.runs - s0.runs, s1.programs - s0.programs);
    return !(fp_le(fabs(a1 - r1), 1e-3 + 0.02 * r1) && fp_le(fabs(a0 - r0), 1e-5) && s1.programs - s0.programs <= 2 && s1.runs - s0.runs == 60);
}
static int test_jit_train_cpu(void) { return train(BK_CPU); }
NWC_TEST(jit_train_cpu);
static int test_jit_train_gpu(void) { return have_gpu() ? train(BK_GPU) : (printf("  no GPU\n"), NWC_SKIP); }
NWC_TEST(jit_train_gpu);
