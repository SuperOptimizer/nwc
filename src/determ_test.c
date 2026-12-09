/* Repeatability and accuracy of the reductions a step's numbers hang on (GPU):
   - norm_repeat: instance, group and layer norms at real sizes (a conv's output, whose statistics its epilogue sums: conv_cu.c
     stats_*; and plain inputs), a loss over all of them (a block reduction split over blocks: emit.c), a long-K product (GEMM
     split-K) and the norms' affine gradients: two runs of the same step give the same bits.
   - norm_variance: a group norm of values with mean 1e3 and std 1 (input, and a conv's output plus 1e3) against a double
     computation from the same values, element by element.
   - adamw_big: AdamW on a parameter of 2^22+ elements (the GPU's unrolled map, which stores the moments as further outputs: they
     went unwritten, the next step read whatever the arena held there: NaN losses in vesuvius_ps128 / fiber) against the CPU. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "jit.h"

const char *mcuda_backend(void);
static int gpu_here(void)
{
    int n = 0;
    return !cudaGetDeviceCount(&n) && n > 0 && !strcmp(mcuda_backend(), "gpu");
}
static unsigned lcg(unsigned *s) { return *s = *s * 1664525u + 1013904223u; }
static float unif(unsigned *s) { return (float)(lcg(s) >> 8) / 16777216.f * 2 - 1; }

enum { NOUT = 8 };
typedef struct { float *o[NOUT]; int64_t n[NOUT]; int no; } outs;
static float *take(outs *r, int64_t n)
{
    r->n[r->no] = n;
    return r->o[r->no++] = malloc((size_t)n * sizeof(float));
}
static void outs_free(outs *r)
{
    for (int i = 0; i < r->no; i++) free(r->o[i]);
    r->no = 0;
}

/* one step: conv (Ci -> C, 3^3) -> instance norm and group norm (8 groups); a norm of the input; a layer norm of tokens; a
   long-K product; their mean as a loss; the norms' affine gradients */
static void norm_step(const nt *P, const float *x, const float *tk, const float *ma, const float *mb, int N, int Ci, int C, int S, outs *r)
{
    const int64_t xs[5] = {N, Ci, S, S, S}, sp = (int64_t)S * S * S, ts[3] = {N, 4096, 256};
    const int pad[3] = {1, 1, 1};
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, xs, x), T = nt_input(NT_F32, 3, ts, tk);
    nt y = nt_conv(X, P[0], nullptr, pad, nullptr, 1);
    nt in = nt_group_norm(y, C, P[1], P[2], 1e-5), gn = nt_group_norm(nt_max(y, nt_muls(y, 0.01)), 8, P[3], P[4], 1e-5);
    nt xn = nt_group_norm(X, Ci, nullptr, nullptr, 1e-5);
    nt ln = nt_layer_norm(T, P[5], P[6], 1e-5);
    nt mm = nt_matmul(nt_input(NT_F32, 2, (int64_t[]){64, 65536}, ma), nt_input(NT_F32, 2, (int64_t[]){65536, 48}, mb));
    nt L = nt_add(nt_add(nt_mean_all(nt_square(in)), nt_mean_all(nt_mul(gn, in))), nt_add(nt_mean_all(nt_square(ln)), nt_mean_all(nt_abs(xn))));
    nt g[6];
    nt_grad(L, 6, P + 1, g);
    nt_out(in, take(r, (int64_t)N * C * sp)), nt_out(gn, take(r, (int64_t)N * C * sp)), nt_out(xn, take(r, (int64_t)N * Ci * sp));
    nt_out(ln, take(r, (int64_t)N * 4096 * 256)), nt_out(mm, take(r, 64 * 48)), nt_out(L, take(r, 1));
    nt_out(g[0], take(r, C)), nt_out(g[4], take(r, 256));
    nt_step_end();
}

static int repeat_case(const char *prec, int N, int Ci, int C, int S)
{
    setenv("NWC_GEMM", prec, 1);
    nwc_set_backend(BK_GPU);
    const int64_t nx = (int64_t)N * Ci * S * S * S, nt_ = (int64_t)N * 4096 * 256;
    float *x = malloc((size_t)nx * 4), *tk = malloc((size_t)nt_ * 4), *ma = malloc(64 * 65536 * 4), *mb = malloc(65536 * 48 * 4);
    unsigned s = 7;
    for (int64_t i = 0; i < nx; i++) x[i] = 3 + unif(&s);
    for (int64_t i = 0; i < nt_; i++) tk[i] = 50 + 2 * unif(&s);
    for (int64_t i = 0; i < 64 * 65536; i++) ma[i] = unif(&s);
    for (int64_t i = 0; i < 65536 * 48; i++) mb[i] = unif(&s);
    nt P[7] = {nt_param("w", 5, (int64_t[]){C, Ci, 3, 3, 3})};
    nt_init_he(P[0], Ci * 27, 3);
    for (int i = 1; i < 7; i++) {
        char nm[8];
        snprintf(nm, sizeof nm, "a%d", i);
        P[i] = nt_param(nm, 1, (int64_t[]){i < 5 ? C : 256});
        nt_init_uniform(P[i], i % 2 ? 0.5 : -0.5, i % 2 ? 1.5 : 0.5, 10 + i);
    }
    outs r[2] = {0};
    for (int k = 0; k < 2; k++) norm_step(P, x, tk, ma, mb, N, Ci, C, S, &r[k]);
    nt_free_all();
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    static const char *const nm[NOUT] = {"instance norm", "group norm", "input norm", "layer norm", "split-K product", "loss", "IN gain grad", "LN gain grad"};
    int bad = 0, nonfin = 0;
    for (int i = 0; i < r[0].no; i++) {
        int64_t diff = 0;
        for (int64_t j = 0; j < r[0].n[i]; j++) diff += memcmp(&r[0].o[i][j], &r[1].o[i][j], 4) != 0, nonfin += !isfinite(r[0].o[i][j]);
        if (diff) printf("  %s %s: %lld of %lld values differ between runs FAIL\n", prec, nm[i], (long long)diff, (long long)r[0].n[i]), bad = 1;
    }
    printf("  %s N%d %d -> %d at %d^3: %s, loss %.6f%s\n", prec, N, Ci, C, S, bad ? "runs differ" : "bit-identical runs", r[0].o[5][0], nonfin ? " (non-finite values) FAIL" : "");
    outs_free(&r[0]), outs_free(&r[1]);
    free(x), free(tk), free(ma), free(mb);
    return bad || nonfin;
}

static int test_norm_repeat(void)
{
    if (!gpu_here()) return printf("  no GPU\n"), NWC_SKIP;
    int bad = repeat_case("f32", 2, 16, 32, 96);
    bad |= repeat_case("bf16", 2, 32, 32, 96);
    bad |= repeat_case("bf16", 2, 64, 64, 64);   /* (Winograd at 64 channels in and out) */
    return bad;
}
NWC_TEST(norm_repeat);

/* group norm (G groups, no affine) in double of the values v, against o */
static double gn_err(const float *v, const float *o, int N, int C, int G, int64_t sp)
{
    const int64_t M = (int64_t)(C / G) * sp;
    double e = 0;
    for (int64_t q = 0; q < (int64_t)N * G; q++) {
        const float *a = v + q * M, *b = o + q * M;
        double m = 0, var = 0;
        for (int64_t i = 0; i < M; i++) m += a[i];
        m /= (double)M;
        for (int64_t i = 0; i < M; i++) var += (a[i] - m) * (a[i] - m);
        var /= (double)M;
        for (int64_t i = 0; i < M; i++) e = fmax(e, fabs(b[i] - (a[i] - m) / sqrt(var + 1e-5)));
    }
    return e;
}
static int var_case(int backend, int conv, const char *prec)
{
    const int N = 2, Ci = 8, C = 32, G = 8, S = 48;
    const int64_t sp = (int64_t)S * S * S, nx = (int64_t)N * Ci * sp, ny = (int64_t)N * C * sp;
    float *x = malloc((size_t)nx * 4), *v = malloc((size_t)ny * 4), *o = malloc((size_t)ny * 4);
    unsigned s = 99;
    for (int64_t i = 0; i < nx; i++) x[i] = conv ? unif(&s) : 1000.f + 1.7320508f * unif(&s);   /* (uniform: std 1) */
    nwc_set_backend(backend);
    if (prec) setenv("NWC_GEMM", prec, 1);
    nt W = nt_param("w", 5, (int64_t[]){C, Ci, 3, 3, 3});
    nt_init_he(W, Ci * 27, 5);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){N, Ci, S, S, S}, x);
    const int pad[3] = {1, 1, 1};
    nt y = conv ? nt_adds(nt_conv(X, W, nullptr, pad, nullptr, 1), 1000.0) : X;
    nt_out(y, v), nt_out(nt_group_norm(y, conv ? G : 2, nullptr, nullptr, 1e-5), o);
    nt_step_end();
    nt_free_all();
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    const double e = gn_err(v, o, N, conv ? C : Ci, conv ? G : 2, sp);
    const int bad = !(e < 2e-4);
    printf("  %s %s, mean 1e3 std 1: max error %.2e%s\n", backend == BK_GPU ? "gpu" : backend == BK_CPU ? "cpu" : "ref", conv ? prec : "input", e, bad ? " FAIL" : "");
    free(x), free(v), free(o);
    return bad;
}
static int test_norm_variance(void)
{
    int bad = var_case(BK_CPU, 0, nullptr);
    if (!gpu_here()) return bad;
    bad |= var_case(BK_GPU, 0, nullptr);
    bad |= var_case(BK_GPU, 1, "f32");
    bad |= var_case(BK_GPU, 1, "bf16");
    return bad;
}
NWC_TEST(norm_variance);

/* AdamW, 3 steps on [2048][2049] (past the unrolled map's 2^22) and a small parameter, GPU against CPU */
static void adamw_run(int backend, float *out)
{
    nwc_set_backend(backend);
    const int64_t R = 2048, C = 2049, n = R * C;
    nt P[2] = {nt_param("big", 2, (int64_t[]){R, C}), nt_param("small", 1, (int64_t[]){C})};
    nt_init_uniform(P[0], -1, 1, 1), nt_init_uniform(P[1], -1, 1, 2);
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 2, P);
    o.lr = 1e-2;
    float *t = malloc((size_t)n * 4);
    for (int s = 0; s < 3; s++) {
        for (int64_t i = 0; i < n; i++) t[i] = (float)sin((double)(i + 7 * s) * 0.001);
        nt_step_begin();
        nt d = nt_sub(nt_add(P[0], P[1]), nt_input(NT_F32, 2, (int64_t[]){R, C}, t)), g[2];
        nt_grad(nt_mean_all(nt_square(d)), 2, P, g);
        nt_opt_step(&o, g);
        nt_step_end();
    }
    nt_param_get(P[0], out), nt_param_get(P[1], out + n);
    nt_opt_free(&o);
    nt_free_all();
    free(t);
    nwc_set_backend(BK_CPU);
}
static int test_adamw_big(void)
{
    if (!gpu_here()) return printf("  no GPU\n"), NWC_SKIP;
    const int64_t n = 2048 * 2049 + 2049;
    float *a = malloc((size_t)n * 4), *b = malloc((size_t)n * 4);
    adamw_run(BK_CPU, a), adamw_run(BK_GPU, b);
    double e = 0;
    for (int64_t i = 0; i < n; i++) e = isfinite(b[i]) ? fmax(e, fabs(a[i] - b[i])) : INFINITY;
    printf("  parameters after 3 steps, gpu vs cpu: max diff %.2e\n", e);
    free(a), free(b);
    return !(e < 1e-4);
}
NWC_TEST(adamw_big);
