/* Repeatability and accuracy of the reductions a step's numbers hang on (GPU):
   - norm_repeat: instance, group and layer norms at real sizes (a conv's output, whose statistics its epilogue sums: conv_cu.c
     stats_*; and plain inputs), a loss over all of them (a block reduction split over blocks: emit.c), a long-K product (GEMM
     split-K) and the norms' affine gradients: two runs of the same step give the same bits.
   - norm_variance: a group norm of values with mean 1e3 and std 1 (input, and a conv's output plus 1e3) against a double
     computation from the same values, element by element. (AdamW on a 2^22-element parameter, the NaN-at-step-2 regression: lib/train_test.c adamw_big.) */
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
    nt mm = nt_matmul(nt_input(NT_F32, 3, (int64_t[]){4, 64, 16384}, ma), nt_input(NT_F32, 3, (int64_t[]){4, 16384, 48}, mb));   /* (batched: split-K partials per batch) */
    nt L = nt_add(nt_add(nt_mean_all(nt_square(in)), nt_mean_all(nt_mul(gn, in))), nt_add(nt_mean_all(nt_square(ln)), nt_mean_all(nt_abs(xn))));
    nt g[6];
    nt_grad(L, 6, P + 1, g);
    nt_out(in, take(r, (int64_t)N * C * sp)), nt_out(gn, take(r, (int64_t)N * C * sp)), nt_out(xn, take(r, (int64_t)N * Ci * sp));
    nt_out(ln, take(r, (int64_t)N * 4096 * 256)), nt_out(mm, take(r, 4 * 64 * 48)), nt_out(L, take(r, 1));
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
    static const char *const nm[NOUT] = {"instance norm", "group norm", "input norm", "layer norm", "batched split-K product", "loss", "IN gain grad", "LN gain grad"};
    int bad = 0, nonfin = 0;
    for (int i = 0; i < r[0].no; i++) {
        int64_t diff = 0;
        for (int64_t j = 0; j < r[0].n[i]; j++) diff += memcmp(&r[0].o[i][j], &r[1].o[i][j], 4) != 0, nonfin += !isfinite(r[0].o[i][j]);
        if (diff) printf("  %s %s: %lld of %lld values differ between runs FAIL\n", prec, nm[i], (long long)diff, (long long)r[0].n[i]), bad = 1;
    }
    double pe = 0;   /* the product against the host's */
    for (int q = 0; q < 4; q++)
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < 48; j++) {
                double a = 0;
                for (int64_t t = 0; t < 16384; t++) a += (double)ma[(q * 64 + i) * 16384 + t] * mb[(q * 16384 + t) * 48 + j];
                pe = fmax(pe, fabs(a - r[0].o[4][(q * 64 + i) * 48 + j]));
            }
    const int pbad = !(pe < (strcmp(prec, "f32") ? 2.0 : 5e-2));   /* (|a| ~ sqrt(16384 / 9) ~ 43: bf16 operands round to 2^-8) */
    printf("  %s N%d %d -> %d at %d^3: %s, loss %.6f, product max error %.2e%s%s\n", prec, N, Ci, C, S, bad ? "runs differ" : "bit-identical runs", r[0].o[5][0], pe,
           pbad ? " FAIL" : "", nonfin ? " (non-finite values) FAIL" : "");
    bad |= pbad;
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
NWC_TEST_F(norm_repeat, NWC_T_TUNE);   /* (keeps the GEMM and conv tuners in the suite) */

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
    /* (NWC_ACT: the conv's output stored, the norm against what it reads) */
    nt y = conv ? nwc_act_store_out(nt_adds(nt_conv(X, W, nullptr, pad, nullptr, 1), 1000.0)) : X;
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
NWC_TEST_F(norm_variance, NWC_T_QUICK);


/* scatter_add (and gather's gradient, which is one) on the GPU: many values into few outputs, magnitudes 1e-6 to 1e4; two runs
   give the same bits (exact 128-bit fixed-point sums, emit.c), each output within an ulp of the sum in double. The float
   atomics they replaced changed the low bits from run to run */
static int test_scatter_repeat(void)
{
    if (!gpu_here()) return printf("  no GPU\n"), NWC_SKIP;
    enum { M = 1 << 20, NO = 1000, NS = 4096 };
    int32_t *ix = malloc(M * 4), *gx = malloc(M * 4);
    float *v = malloc(M * 4), *src = malloc(NS * 4), *o[2], *g[2];
    unsigned s = 5;
    for (int i = 0; i < M; i++) {
        ix[i] = (int)(lcg(&s) >> 8) % NO, gx[i] = (int)(lcg(&s) >> 8) % NS;
        v[i] = unif(&s) * (i % 3 == 0 ? 1e4f : i % 3 == 1 ? 1.f : 1e-6f);
    }
    for (int i = 0; i < NS; i++) src[i] = unif(&s);
    nwc_set_backend(BK_GPU);
    nt S = nt_param("src", 1, (int64_t[]){NS});
    nt_param_set(S, src);
    for (int k = 0; k < 2; k++) {
        o[k] = malloc(NO * 4), g[k] = malloc(NS * 4);
        nt_step_begin();
        nt I = nt_input(NT_I32, 1, (int64_t[]){M}, ix), V = nt_input(NT_F32, 1, (int64_t[]){M}, v), G = nt_input(NT_I32, 1, (int64_t[]){M}, gx);
        nt L = nt_sum_all(nt_mul(nt_gather(S, G), V)), dS;
        nt_grad(L, 1, &S, &dS);
        nt_out(nt_scatter_add(I, V, NO), o[k]), nt_out(dS, g[k]);
        nt_step_end();
    }
    nt_free_all();
    nwc_set_backend(BK_CPU);
    double *e = calloc(NO, sizeof *e), *eg = calloc(NS, sizeof *eg);
    for (int i = 0; i < M; i++) e[ix[i]] += v[i], eg[gx[i]] += v[i];
    int diff = 0, far = 0;
    for (int j = 0; j < NO; j++) diff += memcmp(&o[0][j], &o[1][j], 4) != 0, far += !(fabs(o[0][j] - e[j]) <= fabs(e[j]) * 0x1p-23 + 1e-30);
    for (int j = 0; j < NS; j++) diff += memcmp(&g[0][j], &g[1][j], 4) != 0, far += !(fabs(g[0][j] - eg[j]) <= fabs(eg[j]) * 0x1p-23 + 1e-30);
    printf("  %d of %d outputs differ between runs, %d off the exact sum by over an ulp%s\n", diff, NO + NS, far, diff || far ? " FAIL" : "");
    for (int k = 0; k < 2; k++) free(o[k]), free(g[k]);
    free(ix), free(gx), free(v), free(src), free(e), free(eg);
    return diff || far;
}
NWC_TEST_F(scatter_repeat, NWC_T_QUICK);

/* ... into few targets, a block's sources added up in shared memory (emit.c emit_scatter_sh): the same bits as an atomic a
   source (NWC_SCATTER_SHARED=0), values of 2^-29 to 2^40 of either sign, most into one target, some targets out of range */
static int test_scatter_shared(void)
{
    if (!gpu_here()) return printf("  no GPU\n"), NWC_SKIP;
    enum { M = (1 << 20) + 77, NO = 400 };
    int32_t *ix = malloc(M * 4);
    float *v = malloc(M * 4), *o[2];
    unsigned s = 11;
    for (int i = 0; i < M; i++) {
        ix[i] = lcg(&s) >> 8 & 3 ? 7 : (int)(lcg(&s) >> 8) % (NO + 2) - 1;
        v[i] = ldexpf(1.f + (float)(lcg(&s) >> 9) * 0x1p-23f, (int)((lcg(&s) >> 8) % 70) - 29) * (lcg(&s) >> 20 & 1 ? -1.f : 1.f);
    }
    nwc_set_backend(BK_GPU);
    for (int k = 0; k < 2; k++) {
        if (!k) setenv("NWC_SCATTER_SHARED", "0", 1);
        else unsetenv("NWC_SCATTER_SHARED");
        nwc_jit_reset();
        o[k] = malloc(NO * 4);
        nt_step_begin();
        nt I = nt_input(NT_I32, 1, (int64_t[]){M}, ix), V = nt_input(NT_F32, 1, (int64_t[]){M}, v);
        nt_out(nt_scatter_add(I, V, NO), o[k]);
        nt_step_end();
    }
    nt_free_all();
    nwc_set_backend(BK_CPU);
    int diff = 0, zero = 0;
    for (int j = 0; j < NO; j++) diff += memcmp(&o[0][j], &o[1][j], 4) != 0, zero += o[1][j] == 0;
    printf("  %d of %d outputs differ from an atomic a source, %d are 0%s\n", diff, NO, zero, diff || zero ? " FAIL" : "");
    free(ix), free(v), free(o[0]), free(o[1]);
    return diff || zero;
}
NWC_TEST_F(scatter_shared, NWC_T_QUICK);

/* ... in chunks of targets (lower.c scatter_chunks: a chunk's scratch under NWC_MEM_SCATTER_MB; here 3 and 10 chunks): the same
   exact sums */
static int test_scatter_chunks(void)
{
    setenv("NWC_MEM_SCATTER_MB", "0.01", 1);
    const int r = test_scatter_repeat();
    unsetenv("NWC_MEM_SCATTER_MB");
    return r;
}
NWC_TEST_F(scatter_chunks, NWC_T_QUICK);

/* ... few sources into many targets (64K into 1M; 1 MB chunks: 24 of them, the sources' values and targets stored once by a map,
   lower.c scatter_chunks): the same bits as one unchunked scatter (NWC_MEM_SCATTER_MB=0) */
static void scatter_few(float *o, const int32_t *ix, const float *v, int m, int no)
{
    nt_step_begin();
    nt I = nt_input(NT_I32, 1, (int64_t[]){m}, ix), V = nt_input(NT_F32, 1, (int64_t[]){m}, v);
    nt_out(nt_scatter_add(I, nt_mul(V, nt_adds(V, 1.0)), no), o);
    nt_step_end();
}
static int test_scatter_chunks_pre(void)
{
    if (!gpu_here()) return printf("  no GPU\n"), NWC_SKIP;
    enum { M = 1 << 16, NO = 1 << 20 };
    int32_t *ix = malloc(M * 4);
    float *v = malloc(M * 4), *o[2] = {malloc(NO * 4), malloc(NO * 4)};
    unsigned s = 7;
    for (int i = 0; i < M; i++) ix[i] = (int)(lcg(&s) >> 8) % (NO / 64), v[i] = unif(&s) * (i % 2 ? 1e3f : 1e-5f);   /* (collisions) */
    for (int i = 0; i < M; i += 3) ix[i] = (int)(lcg(&s) >> 8) % NO;
    nwc_set_backend(BK_GPU);
    setenv("NWC_MEM_SCATTER_MB", "0", 1);
    scatter_few(o[0], ix, v, M, NO);
    setenv("NWC_MEM_SCATTER_MB", "1", 1);
    nwc_jit_reset();
    scatter_few(o[1], ix, v, M, NO);
    unsetenv("NWC_MEM_SCATTER_MB");
    nt_free_all();
    nwc_set_backend(BK_CPU);
    int diff = 0;
    for (int j = 0; j < NO; j++) diff += memcmp(&o[0][j], &o[1][j], 4) != 0;
    printf("  %d of %d outputs differ chunked%s\n", diff, NO, diff ? " FAIL" : "");
    free(ix), free(v), free(o[0]), free(o[1]);
    return diff != 0;
}
NWC_TEST_F(scatter_chunks_pre, NWC_T_QUICK);
