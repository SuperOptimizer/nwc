/* Compiled programs: replay (one program per distinct step), large reductions, and training on each backend against the
   reference. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "jit.h"
const char *mcuda_backend(void);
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
    /* rows summed along their contiguous axis, more rows than a block reduction takes: a warp a row on the GPU (emit.c
       nwc_cu_warpred) */
    enum { NR = 5000, NC = 300 };
    float *y = malloc(sizeof(float) * NR * NC), *ys[2], *ym[2], *yc[2];
    for (int i = 0; i < NR * NC; i++) y[i] = (float)sin(i * 0.013) + 0.001f * (float)(i % 7);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        ys[pass] = malloc(sizeof(float) * NR), ym[pass] = malloc(sizeof(float) * NR), yc[pass] = malloc(sizeof(float) * NR);
        nt_step_begin();
        nt Y = nt_input(NT_F32, 2, (int64_t[]){NR, NC}, y);
        nt_out(nt_sum(nt_square(Y), 2, 0), ys[pass]);
        nt_out(nt_amax(Y, 2, 0), ym[pass]);
        /* the same numbers as [NC][NR] summed over NC: 5000 outputs of a strided reduction (emit.c nwc_cu_colred) */
        nt_out(nt_sum(nt_input(NT_F32, 2, (int64_t[]){NC, NR}, y), 1, 0), yc[pass]);
        nt_step_end();
        nt_free_all();
    }
    double esu = 0, em = 0, ec = 0;
    for (int i = 0; i < NR; i++)
        esu = fmax(esu, fabs(ys[1][i] - ys[0][i]) / (1 + fabs(ys[0][i]))), em = fmax(em, fabs(ym[1][i] - ym[0][i])), ec = fmax(ec, fabs(yc[1][i] - yc[0][i]) / (1 + fabs(yc[0][i])));
    const double ew = fmax(esu, fmax(em, ec));
    printf("  %d row sums, maxima and column sums of %d: worst error %.2g (sums %.2g, maxima %.2g, column sums %.2g)\n", NR, NC, ew, esu, em, ec);
    bad |= !fp_le(ew, 1e-5);
    free(y), free(ys[0]), free(ys[1]), free(ym[0]), free(ym[1]), free(yc[0]), free(yc[1]);
    /* a permute with arithmetic, odd sizes: a tiled transpose on the GPU (emit.c nwc_cu_tmap) */
    enum { PA = 37, PB = 45, PC = 70 };
    float *z = malloc(sizeof(float) * PA * PB * PC), *zp[2];
    for (int i = 0; i < PA * PB * PC; i++) z[i] = (float)sin(i * 0.07);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        zp[pass] = malloc(sizeof(float) * PA * PB * PC);
        nt_step_begin();
        nt Z = nt_input(NT_F32, 3, (int64_t[]){PA, PB, PC}, z);
        nt_out(nt_adds(nt_muls(nt_permute(Z, (int[]){2, 0, 1}), 3), 0.5), zp[pass]);
        nt_step_end();
        nt_free_all();
    }
    double ez = 0;
    for (int i = 0; i < PA * PB * PC; i++) ez = fmax(ez, fabs(zp[1][i] - zp[0][i]));
    printf("  permute %dx%dx%d: worst error %.2g\n", PA, PB, PC, ez);
    bad |= !fp_le(ez, 1e-6);
    free(z), free(zp[0]), free(zp[1]);
    /* an elementwise map past 4M elements, a ragged count, a broadcast operand: 4 elements a thread on the GPU (emit.c
       nwc_cu_unrolled) */
    enum { UA = 2101, UB = 2003 };
    float *u = malloc(sizeof(float) * UA * UB), *ur[2], ub[UB];
    for (int i = 0; i < UA * UB; i++) u[i] = (float)sin(i * 0.011);
    for (int i = 0; i < UB; i++) ub[i] = (float)cos(i * 0.3);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        ur[pass] = malloc(sizeof(float) * UA * UB);
        nt_step_begin();
        nt U = nt_input(NT_F32, 2, (int64_t[]){UA, UB}, u), Ub = nt_input(NT_F32, 1, (int64_t[]){UB}, ub);
        nt_out(nt_add(nt_mul(U, U), Ub), ur[pass]);
        nt_step_end();
        nt_free_all();
    }
    double eu = 0;
    for (int i = 0; i < UA * UB; i++) eu = fmax(eu, fabs(ur[1][i] - ur[0][i]));
    printf("  map %dx%d: worst error %.2g\n", UA, UB, eu);
    bad |= !fp_le(eu, 1e-6);
    free(u), free(ur[0]), free(ur[1]);
    /* a batched matmul of more than 65535 matrices (the GPU's grid z stops there) */
    enum { NB = 66000, MM = 8, KK = 16 };
    float *a = malloc(sizeof(float) * NB * MM * KK), *c[2];
    for (int i = 0; i < NB * MM * KK; i++) a[i] = (float)sin(i * 0.11);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        c[pass] = malloc(sizeof(float) * NB * MM * MM);
        nt_step_begin();
        nt A = nt_input(NT_F32, 3, (int64_t[]){NB, MM, KK}, a);
        nt_out(nt_matmul(A, nt_transpose(A, 1, 2)), c[pass]);
        nt_step_end();
        nt_free_all();
    }
    double e = 0;
    for (int i = 0; i < NB * MM * MM; i++) e = fmax(e, fabs(c[1][i] - c[0][i]));
    printf("  batch %d matmul: worst error %.2g\n", NB, e);
    bad |= !fp_le(e, 1e-4);
    free(a), free(c[0]), free(c[1]);
    /* symmetric products (GPU: the tiles below the diagonal skipped, their elements mirrored; lower.c mm_sym): X X^T and A A,
       one matrix and a batch of 3, ragged tile edges */
    enum { SM = 300, SK = 170, SB = 3, SN = 130 };
    float *sx = malloc(sizeof(float) * SB * SN * SK), *so[2];
    for (int i = 0; i < SB * SN * SK; i++) sx[i] = (float)sin(i * 0.37 + 0.2);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? bk : BK_REF);
        so[pass] = malloc(sizeof(float) * (2 * SM * SM + SB * SN * SN));
        nt_step_begin();
        nt X = nt_input(NT_F32, 2, (int64_t[]){SM, SK}, sx), Xb = nt_input(NT_F32, 3, (int64_t[]){SB, SN, SK}, sx);
        nt A = nt_matmul(X, nt_transpose(X, 0, 1));
        nt_out(A, so[pass]), nt_out(nt_muls(nt_matmul(A, A), 0.01), so[pass] + SM * SM);
        nt_out(nt_matmul(Xb, nt_transpose(Xb, 1, 2)), so[pass] + 2 * SM * SM);
        nt_step_end();
        nt_free_all();
    }
    double es = 0;
    for (int i = 0; i < 2 * SM * SM + SB * SN * SN; i++) es = fmax(es, fabs(so[1][i] - so[0][i]) / (1 + fabs(so[0][i])));
    printf("  symmetric matmuls: worst error %.2g\n", es);
    bad |= !fp_le(es, 1e-3);
    free(sx), free(so[0]), free(so[1]);
    nwc_set_backend(BK_CPU);
    return bad;
}
static int test_jit_big_cpu(void) { return big(BK_CPU); }
NWC_TEST_F(jit_big_cpu, NWC_T_QUICK);
static int test_jit_big_gpu(void) { return have_gpu() ? big(BK_GPU) : (printf("  no GPU\n"), NWC_SKIP); }
NWC_TEST_F(jit_big_gpu, NWC_T_QUICK | NWC_T_PLAIN);   /* (indexing at f32's exactness) */

/* indices near and past 2^31 (emit.c lift_ok: a map's sizes are its arguments, its divisions the 31-bit magic nwc_udiv, only
   when every index stays below 2^31; past it 64-bit literals). x u8 [3][7][L]; z = pad(reshape(transpose(x, 0, 1), [21, L]),
   lo {1, 3}, hi {2, 1}): the row decoded by a division and a modulo of 3, its dividend -1 in the pad (floor division of a
   negative: the literal path); m = the rows' maxima (a reduction of L). L 89478480: z 2^31 - 32 elements, lifted, dividends up
   to its last; L 102261127: x and z past 2^31 (2.1 and 2.5 GB on the GPU, z 9.8 GB of floats on the host), 64-bit */
/* (the host's side - x's fill, z's check, 4.6e9 elements - on every core: single-threaded it was 25 of the test's 30 s, the
   test runs alone, and it runs in every GPU mode) */
typedef struct { uint8_t *x; const float *z; int64_t L, W; _Atomic int64_t bad, first; } wide_t;
static void wide_fill(void *c, int64_t a, int64_t e)
{
    wide_t *t = c;
    for (int64_t i = a; i < e; i++) t->x[i] = (uint8_t)((uint32_t)((uint64_t)i * 2654435761u) >> 24) % 200;
}
static void wide_check(void *c, int64_t a, int64_t e)   /* rows of z: [a, e) of 24 * 4096 pieces */
{
    wide_t *t = c;
    const int64_t L = t->L, W = t->W, P = (W + 4095) / 4096;
    int64_t bad = 0, first = -1;
    /* (read once: getenv takes the C library's lock, and a dry run's z is all zeros - every element wrong, 2.4 G
       getenv calls from every core contending for that lock: MCUDA_DRY=1 ran this test past a 900 s timeout, 84% of
       the time in the kernel's futex spinlock) */
    static int verbose = -1;
    if (verbose < 0) verbose = getenv("NWC_WIDE_V") != nullptr;
    for (int64_t q = a; q < e; q++) {
        const int64_t r = q / 4096, c0 = q % 4096 * P, c1 = c0 + P < W ? c0 + P : W;
        for (int64_t c = c0; c < c1; c++) {
            const int64_t rr = r - 1, cc = c - 3;
            const float want = rr >= 0 && rr < 21 && cc >= 0 && cc < L ? t->x[((rr % 3) * 7 + rr / 3) * L + cc] : 0;
            if (t->z[r * W + c] != want) {
                if (!bad++) first = r * W + c;
                if (verbose)
                    printf("    z[%lld][%lld] %g, not %g\n", (long long)r, (long long)c, (double)t->z[r * W + c], (double)want);
            }
        }
    }
    if (bad) {
        atomic_fetch_add(&t->bad, bad);
        for (int64_t f = atomic_load(&t->first); f < 0 || first < f;)
            if (atomic_compare_exchange_weak(&t->first, &f, first)) break;
    }
}
static int wide(int64_t L)
{
    const int64_t nx = 21 * L, W = L + 4, nz = 24 * W;
    uint8_t *x = malloc((size_t)nx);
    float *z = malloc(sizeof *z * (size_t)nz), m[21];   /* (outputs are floats: nt_out) */
    if (!x || !z) return free(x), free(z), printf("  no memory\n"), NWC_SKIP;
    wide_t t = {.x = x, .z = z, .L = L, .W = W, .bad = 0, .first = -1};
    nwc_pfor(nx, 1 << 22, wide_fill, &t);
    for (int r = 0; r < 21; r++) x[r * L + L - 1 - 37 * r] = (uint8_t)(210 + r);   /* (each row's maximum, near its end) */
    nwc_set_backend(BK_GPU);
    nt_step_begin();
    nt X = nt_input_ref(NT_U8, 3, (int64_t[]){3, 7, L}, x);
    nt_out(nt_pad(nt_reshape(nt_transpose(X, 0, 1), 2, (int64_t[]){21, L}), (int64_t[]){1, 3}, (int64_t[]){2, 1}), z);
    nt_out(nt_amax(X, 4, 0), m);
    nt_step_end();
    nt_free_all();
    nwc_set_backend(BK_CPU);
    nwc_pfor(24 * 4096, 64, wide_check, &t);
    const int64_t bad = atomic_load(&t.bad), first = atomic_load(&t.first);
    int mbad = 0;
    for (int r = 0; r < 21; r++) mbad += m[r] != (float)(210 + r);
    printf("  L %lld: z %lld elements, %lld wrong (first at %lld); row maxima %d wrong\n", (long long)L, (long long)nz, (long long)bad,
           (long long)first, mbad);
    free(x), free(z);
    return bad || mbad;
}
static int test_lift_wide_gpu(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    const int64_t L = 102261127;
    if (!nwc_test_room(21 * L + 4 * 24 * (L + 4), 21 * L + 24 * (L + 4))) return NWC_SKIP;   /* (x a byte, z floats here and bytes on the card) */
    return wide(89478480) | wide(L);
}
NWC_TEST_F(lift_wide_gpu, NWC_T_SOLO | NWC_T_BIG);
/* what those two ask first: a little there always is, and a petabyte never */
static int test_mem_room(void)
{
    const int a = nwc_test_room(1 << 20, 1 << 20), b = nwc_test_room((int64_t)1 << 50, 0), c = nwc_test_room(0, (int64_t)1 << 50), dry = getenv("MCUDA_DRY") && strcmp(getenv("MCUDA_DRY"), "0");
    return !a || (!dry && (b || (c && !strcmp(mcuda_backend(), "gpu"))));
}
NWC_TEST_F(mem_room, NWC_T_QUICK);

/* a CPU GEMM of few outputs and a long inner axis (split along K): the splits' sums are added in one order, whichever thread is
   first, so every run gives the same bits */
static int test_splitk_order_cpu(void)
{
    enum { M = 24, N = 20, K = 40000, R = 40 };
    const int bk = nwc_backend();
    float *a = malloc(sizeof *a * M * K), *b = malloc(sizeof *b * K * N), c[M * N], c0[M * N];
    uint64_t r = 7;
    for (int64_t i = 0; i < (int64_t)M * K; i++) a[i] = (float)((r = r * 6364136223846793005ull + 1442695040888963407ull) >> 40) * 0x1p-23f - 1;
    for (int64_t i = 0; i < (int64_t)K * N; i++) b[i] = (float)((r = r * 6364136223846793005ull + 1442695040888963407ull) >> 40) * 0x1p-23f - 1;
    nwc_set_backend(BK_CPU);
    int bad = 0;
    for (int t = 0; t < R; t++) {
        nt_step_begin();
        nt_out(nt_matmul(nt_input_ref(NT_F32, 2, (int64_t[]){M, K}, a), nt_input_ref(NT_F32, 2, (int64_t[]){K, N}, b)), c);
        nt_step_end();
        if (!t) memcpy(c0, c, sizeof c);
        bad += memcmp(c0, c, sizeof c) != 0;
    }
    nt_free_all();
    nwc_set_backend(bk);
    double e = 0;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int64_t k = 0; k < K; k++) s += (double)a[(int64_t)m * K + k] * b[k * N + n];
            e = fmax(e, fabs(s - c0[m * N + n]));
        }
    free(a), free(b);
    printf("  split-K: %d of %d runs differ from the first, worst error %.2g\n", bad, R, e);
    return bad || e > 0.05;
}
NWC_TEST_F(splitk_order_cpu, NWC_T_QUICK);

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
    const double ge = bk == BK_GPU ? nwc_gemm_eps() : 0;   /* (bf16 operands: the first loss to their unit, 60 steps' drift x4) */
    nwc_set_backend(BK_CPU);
    printf("  reference loss %.5f -> %.5f (accuracy %.3f); compiled %.5f -> %.5f (%.3f); %d runs, %d new programs\n", r0, r1, ra, a0, a1, aa,
           s1.runs - s0.runs, s1.programs - s0.programs);
    return !(fp_le(fabs(a1 - r1), 1e-3 + (ge > 0 ? 0.25 : 0.02) * r1) && fp_le(fabs(a0 - r0), 1e-5 + ge * r0) && s1.programs - s0.programs <= 2 && s1.runs - s0.runs == 60);
}
static int test_jit_train_cpu(void) { return train(BK_CPU); }
NWC_TEST_F(jit_train_cpu, NWC_T_QUICK);
static int test_jit_train_gpu(void) { return have_gpu() ? train(BK_GPU) : (printf("  no GPU\n"), NWC_SKIP); }
NWC_TEST_F(jit_train_gpu, NWC_T_QUICK);

/* tensor-core GEMMs (tf32, bf16) against the reference, at sizes with ragged tile edges: the error relative to the
   largest output stays within what the format's mantissa allows */
static int tc_case(const char *prec, double tol)
{
    setenv("NWC_GEMM", prec, 1);
    enum { M = 70, K = 136, N = 90 };   /* (K a multiple of 8: the tcgen05 GEMM reads A straight from its slot) */
    static float a[M * K], bm[K * N], x[2 * 6 * 12 * 11 * 10], w[16 * 6 * 27];
    for (int i = 0; i < M * K; i++) a[i] = (float)sin(i * 0.731);
    for (int i = 0; i < K * N; i++) bm[i] = (float)cos(i * 0.377);
    for (int i = 0; i < (int)(sizeof x / sizeof *x); i++) x[i] = (float)sin(i * 0.123);
    for (int i = 0; i < (int)(sizeof w / sizeof *w); i++) w[i] = (float)cos(i * 0.917);
    static float o[2][M * N + 2 * 16 * 12 * 11 * 10 + 16 * 6 * 27 + 2 * 6 * 12 * 11 * 10];
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nt W = nt_param("w", 5, (int64_t[]){16, 6, 3, 3, 3});
        nt_param_set(W, w);
        nt_step_begin();
        nt A = nt_input(NT_F32, 2, (int64_t[]){M, K}, a), Bm = nt_input(NT_F32, 2, (int64_t[]){K, N}, bm);
        nt X = nt_input(NT_F32, 5, (int64_t[]){2, 6, 12, 11, 10}, x);
        nt y = nt_conv(X, W, nullptr, (int[]){1, 1, 1}, nullptr, 1), g[2];
        nt_grad(nt_sum_all(nt_square(y)), 2, (nt[]){W, X}, g);
        float *q = o[pass];
        nt_out(nt_matmul(A, Bm), q), q += M * N;
        nt_out(y, q), q += nt_numel(y);
        nt_out(g[0], q), q += nt_numel(g[0]);
        nt_out(g[1], q);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    /* per output: error over the output's largest magnitude */
    const int64_t len[4] = {M * N, 2 * 16 * 12 * 11 * 10, 16 * 6 * 27, 2 * 6 * 12 * 11 * 10};
    int64_t off = 0;
    int bad = 0;
    const char *what[4] = {"matmul", "conv", "weight grad", "data grad"};
    for (int t = 0; t < 4; t++) {
        double mx = 0, err = 0;
        if (t == 0)   /* the matmul's data cancel heavily: the scale of its rounding is sum |a| |b|, not the result */
            for (int i = 0; i < M; i++)
                for (int j = 0; j < N; j++) {
                    double sab = 0;
                    for (int q = 0; q < K; q++) sab += fabs((double)a[i * K + q] * bm[q * N + j]);
                    mx = sab > mx ? sab : mx;
                }
        for (int64_t i = 0; i < len[t] && t; i++) {
            mx = fabs(o[0][off + i]) > mx ? fabs(o[0][off + i]) : mx;
        }
        for (int64_t i = 0; i < len[t]; i++) {
            const double e = fabs(o[0][off + i] - o[1][off + i]);
            err = fp_le(e, err) ? err : e;
        }
        const int ok = fp_le(err, (tol + 2 * nwc_act_eps()) * mx);   /* (NWC_ACT: the weights rounded by the GPU only, x by both) */
        printf("  %s %-12s max error / scale %.1e %s\n", prec, what[t], err / mx, ok ? "ok" : "FAIL");
        bad |= !ok;
        off += len[t];
    }
    return bad;
}
/* a batched matmul whose B is a broadcast (lower.c folds the batch into m) that is also stored expanded (an output here; a GEMM
   site's operand under NWC_PREC in winding's attention): the fold then read B through the batch, m / 12, which the GEMM's
   staging never declares ('v1' / 'v3' undeclared at compile) */
static int fold_case(const char *tag, double tol)
{
    enum { G = 96, R = 12, N = 96 };
    static float a[G * R * R], bm[R * N], o[2][G * R * N + G * R * N];
    for (int i = 0; i < G * R * R; i++) a[i] = (float)sin(i * 0.731);
    for (int i = 0; i < R * N; i++) bm[i] = (float)cos(i * 0.377);
    setenv("NWC_GEMM", "bf16", 1);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nt_step_begin();
        nt A = nt_input(NT_F32, 3, (int64_t[]){G, R, R}, a), B0 = nt_input(NT_F32, 3, (int64_t[]){1, R, N}, bm);
        nt Bx = nt_expand(nt_mul(B0, nt_const(2.0)), 3, (int64_t[]){G, R, N});
        nt_out(nt_matmul(nt_permute(A, (int[]){0, 2, 1}), Bx), o[pass]);
        nt_out(Bx, o[pass] + G * R * N);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    double err = 0;
    for (int i = 0; i < 2 * G * R * N; i++) err = fmax(err, fabs(o[0][i] - o[1][i]));
    const int ok = fp_le(err, tol * 2 * R);   /* (|a| <= 1, |b| <= 2: sum |a| |b| <= 24) */
    printf("  %s matmul of a stored broadcast max error %.1e %s\n", tag, err, ok ? "ok" : "FAIL");
    return !ok;
}
/* a SwiGLU over a biased GEMM's two halves, silu(y[:, :H]) * y[:, H:] with y = x w + b (winding's MLP): the GEMM's paired
   epilogue (lower.c find_gpairs: B's columns interleaved, z stored from a thread's even / odd accumulators), a row count and
   halves no tile divides; and with y also an output (no pairing). Against the reference */
static int gpair_case_s(int alsoy, double tol, int site8);
static int gpair_case(int alsoy, double tol) { return gpair_case_s(alsoy, tol, 0); }
/* site8: every GEMM site e4m3 (NWC_PREC_SET "* ....8"): the block-scaled GEMM's paired epilogue */
static int gpair_case_s(int alsoy, double tol, int site8)
{
    enum { M = 333, K = 96, H = 72 };
    int nk = 0;
    static float x[M * K], w[K * 2 * H], bias[2 * H], o[2][M * H + M * 2 * H];
    for (int i = 0; i < M * K; i++) x[i] = (float)sin(i * 0.731);
    for (int i = 0; i < K * 2 * H; i++) w[i] = (float)cos(i * 0.377) * 0.2f;
    for (int i = 0; i < 2 * H; i++) bias[i] = (float)(i % 9) * 0.1f - 0.4f;
    setenv("NWC_GEMM", "bf16", 1);
    char sf[] = "/tmp/nwc-gp8-XXXXXX";
    if (site8) {
        const int fd = mkstemp(sf);
        if (fd < 0 || write(fd, "* ....8\n", 8) != 8) return printf("  FAIL: temp file\n"), 1;
        close(fd);
        setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1);
    }
    char *gmx = getenv("NWC_GEMM_MX") ? strdup(getenv("NWC_GEMM_MX")) : nullptr;   /* (the sites' choice, not NWC_GEMM_MX's) */
    if (site8) unsetenv("NWC_GEMM_MX");
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nwc_jit_reset();
        nt_step_begin();
        nt X = nt_input(NT_F32, 2, (int64_t[]){M, K}, x), W = nt_input(NT_F32, 2, (int64_t[]){K, 2 * H}, w);
        nt B = nt_expand(nt_input(NT_F32, 2, (int64_t[]){1, 2 * H}, bias), 2, (int64_t[]){M, 2 * H});
        nt Y = nt_add(nt_matmul(X, W), B);
        nt a = nt_slice(Y, (int64_t[]){0, 0}, (int64_t[]){M, H}), g = nt_slice(Y, (int64_t[]){0, H}, (int64_t[]){M, 2 * H});
        nt_out(nt_mul(nt_silu(a), g), o[pass]);
        if (alsoy) nt_out(Y, o[pass] + M * H);
        nt_step_end();
        if (pass) nk = nt_mem_last().kernels;
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    if (site8) unlink(sf), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1), nwc_jit_reset();
    if (gmx) setenv("NWC_GEMM_MX", gmx, 1), free(gmx);
    nwc_set_backend(BK_CPU);
    double err = 0, mx = 0;
    for (int i = 0; i < M * H + (alsoy ? M * 2 * H : 0); i++) err = fmax(err, fabs(o[0][i] - o[1][i])), mx = fmax(mx, fabs(o[0][i]));
    /* (paired: the GEMM's kernel alone; else the GEMM and the SwiGLU's map) */
    const int ok = fp_le(err, tol * mx) && (alsoy || nk == 1);
    printf("  %s SwiGLU of a biased GEMM%s max error / scale %.1e, %d kernels %s\n", site8 ? "e4m3-site" : "bf16", alsoy ? " (and the GEMM itself)" : "", err / mx, nk, ok ? "ok" : "FAIL");
    return !ok;
}
/* bf16 operands staged by cp.async (emit.c gemm_direct: silu's outputs, stored bf16 for the GEMM) under every schedule
   (NWC_GEMM_CAND), A also a permuted view (its row index split by 8: not direct, the other operand direct). A direct operand
   off the pipelined loop must leave both on registers: its zeroed count printed its pipelined index at variables the loop
   never declares (search_inputs' "v4 undeclared"); a direct operand's array of the register path's shape (winding's 13829 x
   480 x 3456 once wrote 67 KB into a 34 KB one: Xid 13 on the RTX 5060 Ti). Against the reference: 2e-2 of the scale */
static int cpa_cand_case(double tol)
{
    enum { M = 200, K = 64, N = 264 };   /* (M a multiple of 8: the permuted view) */
    static float a[M * K], bm[K * N], ref[M * N], o[M * N];
    for (int i = 0; i < M * K; i++) a[i] = (float)sin(i * 0.731);
    for (int i = 0; i < K * N; i++) bm[i] = (float)cos(i * 0.377);
    setenv("NWC_GEMM", "bf16", 1);
    double worst = 0;
    int bad = 0;
    for (int pv = 0; pv < 2; pv++)
    for (int f = -1; f < 64; f++) {
        char cs[16];
        snprintf(cs, sizeof cs, "%d", f);
        if (f >= 0) setenv("NWC_GEMM_CAND", cs, 1);
        nwc_set_backend(f < 0 ? BK_REF : BK_GPU);
        nt_step_begin();
        nt A = pv ? nt_reshape(nt_permute(nt_silu(nt_input(NT_F32, 3, (int64_t[]){M / 8, K, 8}, a)), (int[]){0, 2, 1}), 2, (int64_t[]){M, K})
                  : nt_silu(nt_input(NT_F32, 2, (int64_t[]){M, K}, a));
        nt Bm = nt_silu(nt_input(NT_F32, 2, (int64_t[]){K, N}, bm));
        nt_out(nt_matmul(A, Bm), f < 0 ? ref : o);
        nt_step_end();
        nt_free_all();
        if (f < 0) continue;
        double err = 0, mx = 0;
        for (int i = 0; i < M * N; i++) err = fmax(err, fabs(ref[i] - o[i])), mx = fmax(mx, fabs(ref[i]));
        worst = fmax(worst, err / mx);
        if (!fp_le(err, tol * mx)) printf("  FAIL candidate %d%s: max error / scale %.1e\n", f, pv ? " (A permuted)" : "", err / mx), bad++;
    }
    unsetenv("NWC_GEMM_CAND"), unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    printf("  bf16 GEMM of stored bf16 operands under every schedule (A plain and permuted): worst max error / scale %.1e %s\n", worst, bad ? "FAIL" : "ok");
    return bad != 0;
}
/* a trilinear upsample's GEMMs along each axis (an interpolation matrix, the activation's view split by div / mod): search_inputs'
   decoder, where a direct operand off the pipelined loop printed "v4 undeclared" (cpa_cand_case) */
static int cpa_upsample_case(double tol)
{
    enum { C = 8, S = 16 };
    static float x[C * S * S * S], ref[C * 8 * S * S * S], o[C * 8 * S * S * S];
    for (int i = 0; i < C * S * S * S; i++) x[i] = (float)sin(i * 0.173);
    setenv("NWC_GEMM", "bf16", 1);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nt_step_begin();
        nt h = nt_input(NT_F32, 5, (int64_t[]){1, C, S, S, S}, x);
        nt_out(nt_silu(nt_upsample_linear(nt_silu(h), (int64_t[]){2 * S, 2 * S, 2 * S}, 0)), pass ? o : ref);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    double err = 0, mx = 0;
    for (int i = 0; i < C * 8 * S * S * S; i++) err = fmax(err, fabs(ref[i] - o[i])), mx = fmax(mx, fabs(ref[i]));
    const int ok = fp_le(err, tol * mx);
    printf("  bf16 trilinear upsample: max error / scale %.1e %s\n", err / mx, ok ? "ok" : "FAIL");
    return !ok;
}
/* a gate's backward through a GEMM's epilogue, dh = pad(dz b silu(a)) + pad(dz sigmoid(a)) with dz = g w and h = [a b] an input
   (winding's fc2 data gradient into fc1's): lower.c find_gsplits, the GEMM's epilogue storing columns j and j + H of dh from its
   accumulator at j, a row count and H no tile divides; and with dz also an output (no split). Against the reference */
static int gsplit_case_s(int alsoy, double tol, int site8);
static int gsplit_case(int alsoy, double tol) { return gsplit_case_s(alsoy, tol, 0); }
/* site8: every GEMM site e4m3: the block-scaled GEMM's split epilogue */
static int gsplit_case_s(int alsoy, double tol, int site8)
{
    enum { M = 333, K = 96, H = 72 };
    int nk = 0;
    static float g[M * K], w[K * H], h[M * 2 * H], o[2][M * 2 * H + M * H];
    for (int i = 0; i < M * K; i++) g[i] = (float)sin(i * 0.731);
    for (int i = 0; i < K * H; i++) w[i] = (float)cos(i * 0.377) * 0.2f;
    for (int i = 0; i < M * 2 * H; i++) h[i] = (float)sin(i * 0.113) * 2;
    setenv("NWC_GEMM", "bf16", 1);
    char sf[] = "/tmp/nwc-gs8-XXXXXX";
    if (site8) {
        const int fd = mkstemp(sf);
        if (fd < 0 || write(fd, "* ....8\n", 8) != 8) return printf("  FAIL: temp file\n"), 1;
        close(fd);
        setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1);
    }
    char *gmx = getenv("NWC_GEMM_MX") ? strdup(getenv("NWC_GEMM_MX")) : nullptr;
    if (site8) unsetenv("NWC_GEMM_MX"), setenv("NWC_GEMM_SPLIT_MX", "1", 1);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nwc_jit_reset();
        nt_step_begin();
        nt G = nt_input(NT_F32, 2, (int64_t[]){M, K}, g), W = nt_input(NT_F32, 2, (int64_t[]){K, H}, w), Hh = nt_input(NT_F32, 2, (int64_t[]){M, 2 * H}, h);
        nt dz = nt_matmul(G, W);
        nt a = nt_slice(Hh, (int64_t[]){0, 0}, (int64_t[]){M, H}), b = nt_slice(Hh, (int64_t[]){0, H}, (int64_t[]){M, 2 * H});
        nt da = nt_mul(nt_mul(dz, b), nt_silu(a)), db = nt_mul(dz, nt_sigmoid(a));
        nt_out(nt_add(nt_pad(da, (int64_t[]){0, 0}, (int64_t[]){0, H}), nt_pad(db, (int64_t[]){0, H}, (int64_t[]){0, 0})), o[pass]);
        if (alsoy) nt_out(dz, o[pass] + M * 2 * H);
        nt_step_end();
        if (pass) nk = nt_mem_last().kernels;
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    if (site8) unlink(sf), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1), nwc_jit_reset();
    if (gmx) setenv("NWC_GEMM_MX", gmx, 1), free(gmx);
    unsetenv("NWC_GEMM_SPLIT_MX");
    nwc_set_backend(BK_CPU);
    double err = 0, mx = 0;
    for (int i = 0; i < M * 2 * H + (alsoy ? M * H : 0); i++) err = fmax(err, fabs(o[0][i] - o[1][i])), mx = fmax(mx, fabs(o[0][i]));
    /* (split: the GEMM's kernel alone; else the GEMM and the gate's map) */
    const int ok = fp_le(err, tol * mx) && (alsoy || nk == 1);
    printf("  %s gate backward in a GEMM's epilogue%s max error / scale %.1e, %d kernels %s\n", site8 ? "e4m3-site" : "bf16", alsoy ? " (and the GEMM itself)" : "", err / mx, nk, ok ? "ok" : "FAIL");
    return !ok;
}
/* the same through autograd, an MLP's sum of squares: x [1, M, C] -> linear 2H -> SwiGLU (nt_swiglu) -> linear C, the gradients of
   both weights and the input. fc2's data gradient takes the gate's backward in its epilogue (one kernel fewer than with
   NWC_NO_GSPLIT=1), the gradients those of the reference */
static int gsplit_grad_case(double tol)
{
    enum { M = 150, C = 48, H = 40 };
    static float x[M * C], w1[C * 2 * H], w2[H * C], o[3][C * 2 * H + H * C + M * C];
    int nk[2] = {0};
    for (int i = 0; i < M * C; i++) x[i] = (float)sin(i * 0.731);
    for (int i = 0; i < C * 2 * H; i++) w1[i] = (float)cos(i * 0.377) * 0.2f;
    for (int i = 0; i < H * C; i++) w2[i] = (float)sin(i * 0.291) * 0.2f;
    setenv("NWC_GEMM", "bf16", 1);
    for (int pass = 0; pass < 3; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        if (pass == 2) setenv("NWC_NO_GSPLIT", "1", 1);
        nt W1 = nt_param("gs_w1", 2, (int64_t[]){C, 2 * H}), W2 = nt_param("gs_w2", 2, (int64_t[]){H, C});
        nt_param_set(W1, w1), nt_param_set(W2, w2);
        nt_step_begin();
        nt X = nt_input(NT_F32, 3, (int64_t[]){1, M, C}, x), g[3];
        nt y = nt_linear(nt_swiglu(nt_linear(X, W1, nullptr)), W2, nullptr);
        nt_grad(nt_sum_all(nt_square(y)), 3, (nt[]){W1, W2, X}, g);
        nt_out(g[0], o[pass]), nt_out(g[1], o[pass] + C * 2 * H), nt_out(g[2], o[pass] + C * 2 * H + H * C);
        nt_step_end();
        if (pass) nk[pass - 1] = nt_mem_last().kernels;
        nt_free_all();
        unsetenv("NWC_NO_GSPLIT");
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    double err = 0, du = 0, mx = 0;
    for (int i = 0; i < C * 2 * H + H * C + M * C; i++)
        err = fmax(err, fabs(o[0][i] - o[1][i])), du = fmax(du, fabs(o[1][i] - o[2][i])), mx = fmax(mx, fabs(o[0][i]));
    /* (against the reference: bf16 operands, 1.4e-1 split or not; against the unsplit run: the same products, only fc2's
       f32 dz kept in registers rather than stored) */
    const int ok = fp_le(err, tol * mx) && fp_le(du, 1e-3 * mx) && nk[0] < nk[1];
    printf("  bf16 MLP gradients, gate backward in fc2's epilogue: max error / scale %.1e (from the unsplit run's %.1e), %d kernels (%d unsplit) %s\n", err / mx, du / mx, nk[0], nk[1], ok ? "ok" : "FAIL");
    return !ok;
}
/* a weight gradient's GEMM, X^T G (k the rows of both stored operands: the block-scaled pre-pass reads them a row a lane, emit.c
   pre_rows), against the reference; error over max sum |a| |b| */
static int mx_wgrad_case(const char *what, double tol)
{
    enum { T = 200, F = 72, H = 40 };
    static float x[T * F], gg[T * H], o[2][F * H];
    for (int i = 0; i < T * F; i++) x[i] = (float)sin(i * 0.731);
    for (int i = 0; i < T * H; i++) gg[i] = (float)cos(i * 0.377);
    setenv("NWC_GEMM", "bf16", 1);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nt_step_begin();
        nt X = nt_silu(nt_input(NT_F32, 2, (int64_t[]){T, F}, x)), G = nt_silu(nt_input(NT_F32, 2, (int64_t[]){T, H}, gg));
        nt_out(nt_matmul(nt_transpose(X, 0, 1), G), o[pass]);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    double err = 0, mx = 0;
    for (int f = 0; f < F; f++)
        for (int h = 0; h < H; h++) {
            double sab = 0;
            for (int t = 0; t < T; t++) {
                const double a = x[t * F + f] / (1 + exp(-x[t * F + f])), c = gg[t * H + h] / (1 + exp(-gg[t * H + h]));
                sab += fabs(a * c);
            }
            mx = fmax(mx, sab), err = fmax(err, fabs(o[0][f * H + h] - o[1][f * H + h]));
        }
    const int ok = fp_le(err, tol * mx);
    printf("  %s X^T G (a weight gradient's GEMM) max error / scale %.1e %s\n", what, err / mx, ok ? "ok" : "FAIL");
    return !ok;
}
/* a training step of silu(X) W at e4m3 sites with A stored by its producer and the weight gradient reading that stored copy
   (NWC_GEMM_QA=1 NWC_GEMM_QA_WG=1, prec.c qa_wg): dW against the reference, over sum |silu x| |u| */
static int qa_wg_case(double tol)
{
    enum { M = 200, K = 96, N = 72 };
    static float x[M * K], w[K * N], uu[M * N], o[2][K * N];
    for (int i = 0; i < M * K; i++) x[i] = (float)sin(i * 0.731);
    for (int i = 0; i < K * N; i++) w[i] = (float)cos(i * 0.377) * 0.1f;
    for (int i = 0; i < M * N; i++) uu[i] = (float)sin(i * 0.211 + 1);
    char sf[] = "/tmp/nwc-qawg-XXXXXX";
    const int fd = mkstemp(sf);
    if (fd < 0 || write(fd, "* ....8\n", 8) != 8) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1);
    setenv("NWC_GEMM_QA", "1", 1), setenv("NWC_GEMM_QA_WG", "1", 1);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nwc_jit_reset();
        nt X = nt_param("x", 2, (int64_t[]){M, K}), W = nt_param("w", 2, (int64_t[]){K, N}), U = nt_param("u", 2, (int64_t[]){M, N});
        nt_param_set(X, x), nt_param_set(W, w), nt_param_set(U, uu);
        nt_step_begin();
        nt g[1];
        nt_grad(nt_sum_all(nt_mul(nt_matmul(nt_silu(X), W), U)), 1, (nt[]){W}, g);
        nt_out(g[0], o[pass]);
        nt_step_end();
        nt_free_all();
    }
    unlink(sf);
    unsetenv("NWC_GEMM_QA"), unsetenv("NWC_GEMM_QA_WG"), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1), unsetenv("NWC_GEMM");
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    double err = 0, mx = 0;
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) {
            double sab = 0;
            for (int m = 0; m < M; m++) sab += fabs(x[m * K + k] / (1 + exp(-x[m * K + k])) * uu[m * N + n]);
            mx = fmax(mx, sab), err = fmax(err, fabs(o[0][k * N + n] - o[1][k * N + n]));
        }
    const int ok = fp_le(err, tol * mx) && err > 0;
    printf("  e4m3 sites, the weight gradient reading the producer-stored A: dW max error / scale %.1e %s\n", err / mx, ok ? "ok" : "FAIL");
    return !ok;
}
/* an MLP with fc1's bias, every GEMM site e4m3: the SwiGLU backward's gradient, read by the data and weight GEMMs and the bias's
   sum, stored bf16 (lower.c gemm_bf16_reader: a sum beside block-scaled GEMMs), one tensor more than NWC_GEMM_BF16_STORE_SUM=0;
   the gradients those of the reference */
static int bf16sum_case(double tol)
{
    enum { M = 160, C = 64, H = 64 };
    static float x[M * C], w1[C * 2 * H], b1[2 * H], w2[H * C], o[3][C * 2 * H + 2 * H];
    int nb[2] = {0};
    for (int i = 0; i < M * C; i++) x[i] = (float)sin(i * 0.731);
    for (int i = 0; i < C * 2 * H; i++) w1[i] = (float)cos(i * 0.377) * 0.2f;
    for (int i = 0; i < 2 * H; i++) b1[i] = (float)(i % 7) * 0.1f - 0.3f;
    for (int i = 0; i < H * C; i++) w2[i] = (float)sin(i * 0.291) * 0.2f;
    char sf[] = "/tmp/nwc-bs8-XXXXXX";
    const int fd = mkstemp(sf);
    if (fd < 0 || write(fd, "* ....8\n", 8) != 8) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    char *gmx = getenv("NWC_GEMM_MX") ? strdup(getenv("NWC_GEMM_MX")) : nullptr, *act = getenv("NWC_ACT") ? strdup(getenv("NWC_ACT")) : nullptr;
    unsetenv("NWC_GEMM_MX"), unsetenv("NWC_ACT");   /* (NWC_ACT set is never NWC_PREC=auto: the sites' formats, not the mode's) */
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1);
    for (int pass = 0; pass < 3; pass++) {
        if (pass == 2) setenv("NWC_GEMM_BF16_STORE_SUM", "0", 1);
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nwc_jit_reset();
        nt X = nt_param("x", 2, (int64_t[]){M, C}), W1 = nt_param("w1", 2, (int64_t[]){C, 2 * H}), B1 = nt_param("b1", 2, (int64_t[]){1, 2 * H}),
           W2 = nt_param("w2", 2, (int64_t[]){H, C});
        nt_param_set(X, x), nt_param_set(W1, w1), nt_param_set(B1, b1), nt_param_set(W2, w2);
        nt_step_begin();
        nt h = nt_add(nt_matmul(X, W1), nt_expand(B1, 2, (int64_t[]){M, 2 * H}));
        nt y = nt_matmul(nt_swiglu(h), W2);
        nt g[2];
        nt_grad(nt_sum_all(nt_mul(y, y)), 2, (nt[]){W1, B1}, g);
        nt_out(g[0], o[pass]), nt_out(g[1], o[pass] + C * 2 * H);
        nt_step_end();
        if (pass) nb[pass - 1] = nwc_gemm_bf16_last;
        nt_free_all();
    }
    unsetenv("NWC_GEMM_BF16_STORE_SUM"), unlink(sf), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1), unsetenv("NWC_GEMM");
    if (gmx) setenv("NWC_GEMM_MX", gmx, 1), free(gmx);
    if (act) setenv("NWC_ACT", act, 1), free(act);
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    double err = 0, e2 = 0, mx = 0;
    for (int i = 0; i < C * 2 * H + 2 * H; i++) mx = fmax(mx, fabs(o[0][i])), err = fmax(err, fabs(o[1][i] - o[0][i])), e2 = fmax(e2, fabs(o[2][i] - o[0][i]));
    const int ok = fp_le(err, tol * mx) && fp_le(err, 1.5 * e2 + 1e-3 * mx) && nb[0] > nb[1];
    printf("  e4m3 sites, a bias's sum beside the GEMMs: dW1 db1 max error / scale %.1e (%.1e without), %d tensors stored bf16 (%d without) %s\n", err / mx, e2 / mx, nb[0], nb[1], ok ? "ok" : "FAIL");
    return !ok;
}
/* nvfp4 (NWC_GEMM_MX=n, emit.c gemm_nv) against an emulation of its rounding (a7da's: per-tensor g = amax / 2688, a 16's
   e4m3 scale amax_blk / (6 g) nearest even, values on e2m1 nearest even) and an f32 product: the layout, the scales and g
   checked to the accumulation's rounding; and against the unrounded reference */
static double nv_rq(double v, double step) { const double r = v / step, f = floor(r), d = r - f; return (d > .5 || (d == .5 && fmod(f, 2) != 0) ? f + 1 : f) * step; }
static double nv_e4m3(double v)   /* (v >= 0) */
{
    if (v <= 0) return 0;
    int e;
    frexp(v, &e);   /* (v in [2^(e-1), 2^e)) */
    double q = nv_rq(v, ldexp(1, (e - 1 < -6 ? -6 : e - 1) - 3));
    return q > 448 ? 448 : q;
}
static double nv_e2m1(double v)
{
    const double a = fabs(v);
    double q = a < 2 ? nv_rq(a, .5) : a < 4 ? nv_rq(a, 1) : nv_rq(a, 2);
    if (q > 6) q = 6;
    return v < 0 ? -q : q;
}
static void nv_round(const float *x, int R, int K, int rs, int ks, double *y)   /* (element (r, k) at r rs + k ks) */
{
    double am = 0;
    for (int r = 0; r < R; r++)
        for (int k = 0; k < K; k++) am = fmax(am, fabs(x[r * rs + k * ks]));
    const float g = am > 0 ? (float)am / 2688.f : 1.f;   /* (in f32 as the pre-pass: the same scale choices) */
    for (int r = 0; r < R; r++)
        for (int k0 = 0; k0 < K; k0 += 16) {
            float ab = 0;
            for (int k = k0; k < k0 + 16 && k < K; k++) ab = fmaxf(ab, fabsf(x[r * rs + k * ks]));
            const float sg = (float)nv_e4m3(ab / (6.f * g)) * g;
            for (int k = k0; k < k0 + 16 && k < K; k++) y[r * K + k] = sg > 0 ? nv_e2m1(x[r * rs + k * ks] / sg) * (double)sg : 0;
        }
}
const char *mcuda_backend(void);
static int nv_case(double tol)
{
    if (strcmp(mcuda_backend(), "gpu") && !getenv("NWC_TEST_NV_CPU"))   /* (mcuda's CPU run time takes .ue4m3 scales from microcuda wf/ue4m3 on) */
        return printf("  nvfp4 matmul: skipped on the CPU run time (NWC_TEST_NV_CPU=1: one with .ue4m3 scales)\n"), 0;
    enum { M = 200, K = 96, N = 72 };
    static float a[M * K], w[K * N], o[2][M * N];
    static double qa[M * K], qw[N * K];
    for (int i = 0; i < M * K; i++) a[i] = (float)sin(i * 0.731) * (1 + (i / K) % 5);
    for (int i = 0; i < K * N; i++) w[i] = (float)cos(i * 0.377) * 0.3f;
    char *gmx = getenv("NWC_GEMM_MX") ? strdup(getenv("NWC_GEMM_MX")) : nullptr;
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_GEMM_MX", "n", 1);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nwc_jit_reset();
        nt_step_begin();
        nt_out(nt_matmul(nt_input(NT_F32, 2, (int64_t[]){M, K}, a), nt_input(NT_F32, 2, (int64_t[]){K, N}, w)), o[pass]);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    if (gmx) setenv("NWC_GEMM_MX", gmx, 1), free(gmx);
    else unsetenv("NWC_GEMM_MX");
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    nv_round(a, M, K, K, 1, qa), nv_round(w, N, K, 1, N, qw);
    double em = 0, er = 0, mx = 0;   /* (the scale: the largest sum of |a| |w|, the f32 products' cancellation aside) */
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double e = 0, sa = 0;
            for (int k = 0; k < K; k++) e += qa[i * K + k] * qw[j * K + k], sa += fabs(a[i * K + k] * w[k * N + j]);
            mx = fmax(mx, sa), em = fmax(em, fabs(o[1][i * N + j] - e)), er = fmax(er, fabs(o[1][i * N + j] - o[0][i * N + j]));
        }
    const int ok = fp_le(em, 1e-4 * mx) && fp_le(er, tol * mx);
    printf("  nvfp4 matmul: against its emulated rounding max error / scale %.1e, against f32 %.1e %s\n", em / mx, er / mx, ok ? "ok" : "FAIL");
    return !ok;
}
/* nvfp4's stochastic rounding of one operand (emit.c gemm_sr; NWC_GEMM_NV_SR forces it): a 16's block of one 1.0 and fifteen
   0.75 puts the 0.75s at 4.5 on e2m1, a tie nearest even takes to 4 (-11 %); rounded stochastically the sums over K keep their
   value. Each operand: A's rows, then B's columns, the other ones (exact) */
static int nv_sr_case(void)
{
    if (strcmp(mcuda_backend(), "gpu") && !getenv("NWC_TEST_NV_CPU"))
        return printf("  nvfp4 stochastic rounding: skipped on the CPU run time (NWC_TEST_NV_CPU=1: one with .ue4m3 scales)\n"), 0;
    enum { M = 200, K = 2048, N = 72 };   /* (the nv_case sizes: a smaller product left the block-scaled GEMM) */
    static float x[M * K], one[M * K], o[M * N];
    for (int i = 0; i < M * K; i++) x[i] = i % 16 ? 0.75f : 1.0f, one[i] = 1.0f;
    const double want = K / 16 * (1.0 + 15 * 0.75);
    int bad = 0;
    char *gmx = getenv("NWC_GEMM_MX") ? strdup(getenv("NWC_GEMM_MX")) : nullptr, *gm = getenv("NWC_GEMM") ? strdup(getenv("NWC_GEMM")) : nullptr;
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_GEMM_MX", "n", 1);
    nwc_set_backend(BK_GPU);
    for (int op = 0; op < 2; op++) {
        double e[2];
        for (int sr = 0; sr < 2; sr++) {
            if (sr) setenv("NWC_GEMM_NV_SR", op ? "b" : "a", 1);
            nwc_jit_reset();
            nt_step_begin();
            nt_node *a = op ? nt_input(NT_F32, 2, (int64_t[]){M, K}, one) : nt_input(NT_F32, 2, (int64_t[]){M, K}, x);
            nt_node *w = op ? nt_transpose(nt_input(NT_F32, 2, (int64_t[]){N, K}, x), 0, 1) : nt_input(NT_F32, 2, (int64_t[]){K, N}, one);
            nt_out(nt_matmul(a, w), o);
            nt_step_end();
            nt_free_all();
            unsetenv("NWC_GEMM_NV_SR");
            e[sr] = 0;
            for (int i = 0; i < M * N; i++) e[sr] = fmax(e[sr], fabs(o[i] - want) / want);
        }
        const int ok = e[1] < 0.02 && e[0] > 0.05;
        bad |= !ok;
        printf("  nvfp4 stochastic rounding of %c: sums' relative error %.2e (nearest %.2e) %s\n", op ? 'B' : 'A', e[1], e[0], ok ? "ok" : "FAIL");
    }
    if (gm) setenv("NWC_GEMM", gm, 1), free(gm);
    else unsetenv("NWC_GEMM");
    if (gmx) setenv("NWC_GEMM_MX", gmx, 1), free(gmx);
    else unsetenv("NWC_GEMM_MX");
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    return bad;
}
/* a GEMM site at e4m3 (NWC_PREC_SET): its A stored e4m3 by the producer's writer (prec.c qa_wrap; lowering orders the late nodes
   before the GEMM), against the reference and against A rounded by the GEMM's pre-pass (NWC_GEMM_QA=0) */
static int qa_case(double tol)
{
    enum { M = 200, K = 96, N = 72 };
    static float a[M * K], w[K * N], o[3][M * N];
    for (int i = 0; i < M * K; i++) a[i] = (float)sin(i * 0.731);
    for (int i = 0; i < K * N; i++) w[i] = (float)cos(i * 0.377);
    char sf[] = "/tmp/nwc-qa-XXXXXX";
    const int fd = mkstemp(sf);
    if (fd < 0 || write(fd, "* ....8\n", 8) != 8) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1);
    double ec = 0;   /* (the worst over the schedules: the tiles' candidates 0, 4, .. 24 (load orders 0) and the ring's 28..30) */
    for (int pass = 0; pass < 3 + 10; pass++) {
        char cs[16];
        snprintf(cs, sizeof cs, "%d", pass - 3 < 7 ? (pass - 3) * 4 : pass - 10 + 28);
        if (pass >= 3) setenv("NWC_GEMM_CAND", cs, 1);
        setenv("NWC_GEMM_QA", pass == 2 ? "0" : "1", 1);
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nwc_jit_reset();
        nt_step_begin();
        nt A = nt_silu(nt_input(NT_F32, 2, (int64_t[]){M, K}, a)), W = nt_input(NT_F32, 2, (int64_t[]){K, N}, w);
        nt_out(nt_matmul(A, W), o[pass < 3 ? pass : 1]);
        nt_step_end();
        nt_free_all();
        unsetenv("NWC_GEMM_CAND");
        if (pass >= 3)
            for (int i = 0; i < M * N; i++) ec = fmax(ec, fabs(o[1][i] - o[0][i]));
    }
    unlink(sf);
    unsetenv("NWC_GEMM_QA"), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1), unsetenv("NWC_GEMM");
    nwc_jit_reset();
    nwc_set_backend(BK_CPU);
    double e1 = 0, e2 = 0, mx = 0;
    for (int i = 0; i < M * N; i++) e1 = fmax(e1, fabs(o[1][i] - o[0][i])), e2 = fmax(e2, fabs(o[2][i] - o[0][i]));
    e1 = fmax(e1, ec);
    for (int i = 0; i < M; i++)   /* (the scale of the rounding: sum |a| |w|, the data cancel) */
        for (int j = 0; j < N; j++) {
            double sab = 0;
            for (int q = 0; q < K; q++) sab += fabs(a[i * K + q] / (1 + exp(-a[i * K + q])) * w[q * N + j]);
            mx = fmax(mx, sab);
        }
    const int ok = fp_le(e1, tol * mx) && fp_le(e1, 2 * e2 + 1e-6 * mx);
    printf("  e4m3 GEMM site, A stored by its producer: max error / scale %.1e (A rounded by the pre-pass %.1e) %s\n", e1 / mx, e2 / mx, ok ? "ok" : "FAIL");
    return !ok;
}
static int test_jit_tensorcore(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    int r = tc_case("tf32", 2e-3) | tc_case("bf16", 1.5e-2) | fold_case("bf16", 1.5e-2);
    r |= gpair_case(0, 2e-2) | gpair_case(1, 2e-2);   /* (bf16 operands, a SwiGLU of K = 96 sums: 1.5e-2 paired or not) */
    r |= cpa_cand_case(2e-2);
    r |= cpa_upsample_case(2e-2);
    r |= gsplit_case(0, 5e-2) | gsplit_case(1, 5e-2);   /* (|dz| |b| up to 4x the scale's typical term: 3.4e-2 split or not) */
    r |= gsplit_grad_case(2e-1);
    if (nwc_gpu_has(GPU_MXMMA)) {   /* the e4m3 block-scaled GEMM (NWC_GEMM_MX=8): 3 mantissa bits, 2^-4 an operand */
        setenv("NWC_GEMM_MX", "8", 1);
        r |= tc_case("bf16", 1.3e-1) | fold_case("mx8", 1.3e-1);
        r |= cpa_cand_case(1.3e-1) | mx_wgrad_case("mx8", 6e-2) | qa_case(6e-2) | qa_wg_case(6e-2) | gpair_case_s(0, 1.3e-1, 1) | gsplit_case_s(0, 6e-1, 1) | bf16sum_case(1.0) | nv_case(1.5e-1) | nv_sr_case();   /* (e4m3 through both layers against max |grad|: 6.8e-1 either way; the check is against the f32-stored run) */   /* (the gate backward of e4m3 dz against max |out|: 4.6e-1 split or not, NWC_GEMM_PAIR_MX=0) */   /* (every schedule, the ring's tiles too) */
        setenv("NWC_GEMM_RA", "1", 1);   /* (stored bf16 A rounded in the ring itself, emit.c gemm_ra) */
        r |= cpa_cand_case(1.3e-1);
        unsetenv("NWC_GEMM_RA");
        setenv("NWC_GEMM_MX", "4", 1);   /* e2m1: 1 mantissa bit */
        r |= tc_case("bf16", 5e-1);
        setenv("NWC_GEMM_MX", "x", 1);   /* the mixed choices: A e4m3, B e2m1; A e5m2 (2 mantissa bits), B e4m3 */
        r |= tc_case("bf16", 5e-1);
        setenv("NWC_GEMM_MX", "e", 1);
        r |= tc_case("bf16", 2.5e-1) | cpa_cand_case(2.5e-1);
        setenv("NWC_GEMM_MX", "4", 1);   /* (packed e2m1: the pre-pass rounds A too) */
        r |= cpa_cand_case(5e-1) | mx_wgrad_case("mx4", 2e-1);
        unsetenv("NWC_GEMM_MX");
    }
    if (nwc_gpu_has(GPU_TC5)) {   /* sm_100a / sm_103a: the bf16 GEMMs on tcgen05 alone */
        setenv("NWC_TC5", "1", 1);
        r |= tc_case("bf16", 1.5e-2);
        setenv("NWC_TC5D", "0", 1);   /* every operand element by element */
        r |= tc_case("bf16", 1.5e-2);
        unsetenv("NWC_TC5D");
        unsetenv("NWC_TC5");
    }
    return r;
}
NWC_TEST_F(jit_tensorcore, NWC_T_QUICK);
/* a GEMM of more row tiles than gridDim.y holds (65535; vwt / villawind's token x batch matmuls): the grid folded into x.
   Integer data, so f32 and bf16 are exact; sampled rows and the last ones against the host. */
const char *mcuda_backend(void);
static int test_jit_gemm_rows(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU (the emulator would take minutes)\n"), NWC_SKIP;
    enum { M = 9000000, K = 24, N = 20 };
    float *a = malloc((size_t)M * K * sizeof *a), *o = malloc((size_t)M * N * sizeof *o), w[K * N];
    for (int64_t i = 0; i < (int64_t)M * K; i++) a[i] = (float)((i * 7 + i / K * 3) % 5 - 2);
    for (int i = 0; i < K * N; i++) w[i] = (float)(i % 7 - 3);
    int bad = 0;
    for (int pass = 0; pass < 2 && !bad; pass++) {
        if (pass) setenv("NWC_GEMM", "bf16", 1);
        nwc_set_backend(BK_GPU);
        nt_step_begin();
        nt_out(nt_matmul(nt_input(NT_F32, 2, (int64_t[]){M, K}, a), nt_input(NT_F32, 2, (int64_t[]){K, N}, w)), o);
        nt_step_end();
        nt_free_all();
        int64_t nbad = 0;
        for (int64_t i = 0; i < M; i += (i < M - 300 ? 997 : 1))
            for (int j = 0; j < N; j++) {
                double s = 0;
                for (int q = 0; q < K; q++) s += (double)a[i * K + q] * w[q * N + j];
                nbad += o[i * N + j] != (float)s;
            }
        printf("  %s: %lld wrong\n", pass ? "bf16" : "f32", (long long)nbad);
        bad |= nbad != 0;
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    free(a), free(o);
    return bad;
}
NWC_TEST(jit_gemm_rows);

/* a CPU kernel is keyed by the host's instruction set: a cache seeded on another ISA (NWC_CPU_ISA stands in for the
   machine) has no entry for this one, so the kernel is built again here, not loaded and crashed on (SIGILL on a pod's older
   CPU, 2026-12-11); and the same ISA finds it */
static int test_cc_cpu_isa(void)
{
    char src[160];
    /* (named by the pid and the time: a pod's pids repeat across containers, and the kernel cache a gate's pods pull carries
       other pods' probes - ISA b's from an earlier run under the same pid found here, gate 06847862's ref job) */
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    snprintf(src, sizeof src, "int nwc_isa_probe_%d_%lld_%ld(void) { return 7; }\n", (int)getpid(), (long long)ts.tv_sec, (long)ts.tv_nsec);
    const char *old = getenv("NWC_CPU_ISA");
    char *keep = old ? strdup(old) : nullptr;
    int bad = 0;
    setenv("NWC_CPU_ISA", "test-isa-a", 1);
    char *a = nwc_cc(src, 0);
    if (!a || !nwc_cc_cached(src, 0)) bad++, printf("  not cached after a build under ISA a\n");
    setenv("NWC_CPU_ISA", "test-isa-b", 1);
    if (nwc_cc_cached(src, 0)) bad++, printf("  ISA b found ISA a's kernel: it would load another machine's code\n");
    char *b = nwc_cc(src, 0);
    if (!b || (a && !strcmp(a, b))) bad++, printf("  ISA b's kernel has ISA a's path: %s\n", b ? b : "(none)");
    setenv("NWC_CPU_ISA", "test-isa-a", 1);
    if (!nwc_cc_cached(src, 0)) bad++, printf("  ISA a no longer finds its own kernel\n");
    if (keep) setenv("NWC_CPU_ISA", keep, 1); else unsetenv("NWC_CPU_ISA");
    free(keep), free(a), free(b);
    if (!bad) printf("  a kernel built under one ISA is not another's; the same ISA finds it\n");
    return bad;
}
NWC_TEST_F(cc_cpu_isa, NWC_T_QUICK);

/* a file in the kernel cache that a crash left as zeros, or cut short, is not taken for the kernel: it is made again (every program that asked for that kernel ended in dlopen's
   error until somebody removed the file) */
static int test_cc_damaged(void)
{
    char src[160];
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    snprintf(src, sizeof src, "int nwc_damage_probe_%d_%lld_%ld(void) { return 7; }\n", (int)getpid(), (long long)ts.tv_sec, (long)ts.tv_nsec);
    int bad = 0;
    char *a = nwc_cc(src, 0);
    if (!a) return printf("  not built\n"), 1;
    for (int k = 0; k < 2; k++) {
        const char z[4096] = {0};
        FILE *f = fopen(a, "wb");
        if (!f || (k == 0 && fwrite(z, 1, sizeof z, f) != sizeof z)) bad++;
        if (f) fclose(f);
        if (nwc_cc_cached(src, 0)) bad++, printf("  %s: taken for the kernel\n", k ? "an empty file" : "a file of zeros");
        char *b = nwc_cc(src, 0), m[4] = {0};
        f = b ? fopen(b, "rb") : nullptr;
        if (!f || fread(m, 1, 4, f) != 4 || memcmp(m, "\x7f" "ELF", 4) || strcmp(a, b) || !nwc_cc_cached(src, 0)) bad++, printf("  %s: not made again\n", k ? "an empty file" : "a file of zeros");
        if (f) fclose(f);
        free(b);
    }
    unlink(a), free(a);
    if (!bad) printf("  a file of zeros and an empty one in the cache: the kernel made again\n");
    return bad;
}
NWC_TEST_F(cc_damaged, NWC_T_QUICK);

/* GEMM schedules the device cannot launch are never picked: the tuner timed them as the fastest (the launch fails, nothing
   runs) and the step then left the output unwritten. A grid past gridDim.y / .z's 65535 is folded into x (emit.c gemm_fold:
   a 2M-row product's 16- and 32-row tiles launch so), so nwc_gemm_ok must agree with the grid as launched: every candidate
   of the 2M-row product launchable, some of them folded; and a product whose folded grid passes 2^31 blocks rejected */
static int test_gemm_grid_limits(void)
{
    static const int64_t shape[2][2] = {{2097152, 256}, {1ll << 34, 4096}};
    gcfg c[64];
    int fails = 0;
    for (int s = 0; s < 2; s++) {
        kern k = {0};
        k.kind = K_GEMM, k.gm = shape[s][0], k.gn = shape[s][1], k.gk = 128, k.gb = 1;
        int folded = 0, bad = 0, n = 0;
        for (int pr = 0; pr < 3; pr++) {
            const int nc = nwc_gemm_candidates(&k, (gprec)pr, 36, c, 64);
            for (int i = 0; i < nc; i++, n++) {
                unsigned g[3], b[3];
                nwc_gemm_grid(&k, &c[i], g, b);
                const int64_t blocks = ((k.gn + c[i].bn - 1) / c[i].bn) * ((k.gm + c[i].bm - 1) / c[i].bm) * k.gb * c[i].split;
                const int fits = blocks < (1ll << 31);
                folded += (k.gm + c[i].bm - 1) / c[i].bm > 65535;
                if (fits != nwc_gemm_ok(&k, &c[i]) || (fits && (g[1] > 65535 || g[2] > 65535)))
                    printf("  FAIL candidate %d (%dx%d): grid %u %u %u, ok %d\n", i, c[i].bm, c[i].bn, g[0], g[1], g[2], nwc_gemm_ok(&k, &c[i])), fails++;
                bad += !fits;
            }
        }
        printf("  %lld x %lld x 128: %d candidates, %d folded, %d unlaunchable rejected\n", (long long)k.gm, (long long)k.gn, n, folded, bad);
        if (s == 0 && (bad || !folded)) printf("  FAIL the 2M-row product: every candidate launchable, some folded\n"), fails++;
        if (s == 1 && !bad) printf("  FAIL no unlaunchable candidate: the case no longer tests the check\n"), fails++;
    }
    return fails;
}
NWC_TEST_F(gemm_grid_limits, NWC_T_QUICK);

/* The schedule search runs each candidate program several times on one binding: an input whose arena bytes the planner
   gives to a later temporary must be restored before each run (jit.c bind_dev). Unrestored, papyrus's search (infer at
   64^3 and up) read its trilinear upsamples' interpolation matrices after a conv's small group-norm sums had taken their
   bytes: NaN under NWC_NANCHECK (which poisons each temporary before its first kernel and stops at the first non-finite
   output), garbage and error 700 without (a PRO 4500). This decoder (conv GN SiLU, upsample, twice) runs the search under
   NWC_NANCHECK; at this size the planner does not reuse the inputs' bytes, so it guards the path rather than reproducing
   the reuse (papyrus infer 1 64 under NWC_SEARCH=1 NWC_NANCHECK=1 NWC_GRAPH=0 does). The result against the reference. */
const char *mcuda_backend(void);
static int test_search_inputs(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU\n"), NWC_SKIP;
    enum { C = 8, S = 16, NI = C * S * S * S, NO = 64 * NI };
    static float x[NI], w[3][C * C * 27], o[2][NO];
    for (int i = 0; i < NI; i++) x[i] = (float)sin(i * 0.37);
    for (int l = 0; l < 3; l++)
        for (int i = 0; i < C * C * 27; i++) w[l][i] = (float)cos(i * 0.71 + l) * 0.1f;
    setenv("NWC_SEARCH", "1", 1), setenv("NWC_SEARCH_MS", "5000", 1), setenv("NWC_GEMM", "bf16", 1), setenv("NWC_NANCHECK", "1", 1), setenv("NWC_GRAPH", "0", 1);
    for (int pass = 0; pass < 2; pass++) {
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nt W[3];
        for (int l = 0; l < 3; l++) {
            char nm[8];
            snprintf(nm, sizeof nm, "w%d", l);
            W[l] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3}), nt_param_set(W[l], w[l]);
        }
        nt_step_begin();
        nt h = nt_input(NT_F32, 5, (int64_t[]){1, C, S, S, S}, x);
        for (int l = 0; l < 3; l++) {
            h = nt_silu(nt_group_norm(nt_conv(h, W[l], nullptr, (int[]){1, 1, 1}, nullptr, 1), 4, nullptr, nullptr, 1e-5));
            if (l < 2) h = nt_upsample_linear(h, (int64_t[]){S << (l + 1), S << (l + 1), S << (l + 1)}, 0);
        }
        nt_out(h, o[pass]);
        nt_step_end();
        nt_free_all();
        nwc_jit_reset();
    }
    unsetenv("NWC_SEARCH"), unsetenv("NWC_SEARCH_MS"), unsetenv("NWC_GEMM"), unsetenv("NWC_NANCHECK"), unsetenv("NWC_GRAPH");
    nwc_set_backend(BK_CPU);
    double mx = 0, err = 0;
    for (int i = 0; i < NO; i++) mx = fmax(mx, fabs(o[0][i])), err = isfinite(o[1][i]) ? fmax(err, fabs(o[0][i] - o[1][i])) : INFINITY;
    printf("  conv GN SiLU up x2, search on: max error %.2e of %.2e %s\n", err, mx, err <= 5e-2 * mx ? "ok" : "FAIL");
    return !(err <= 5e-2 * mx);
}
NWC_TEST_F(search_inputs, NWC_T_QUICK | NWC_T_PLAIN | NWC_T_TUNE);

/* the tcgen05 conv (sm_100a / sm_103a) against the mma.sync one, under stored activations (NWC_ACT act): a conv, then a conv of
   its ReLU (the second reads a channels-last stored slot: 16-byte copies), with their gradients; ragged channels (C1 of a
   128-channel block) and voxel tiles. bf16: kind::f16; fp8: e4m3 on kind::mxf8f6f4; mx4: e2m1 on kind::mxf4 (32-channel blocks:
   C1 a multiple of 32) */
static int tc5conv_case(const char *act, int C1, double tol)
{
    enum { C0 = 16, NX = 2 * C0 * 9 * 10 * 11, CM = 96 };
    static float x[NX], w0[CM * C0 * 27], w1[C0 * CM * 27], o[2][NX + CM * C0 * 27 + C0 * CM * 27 + NX];
    for (int i = 0; i < NX; i++) x[i] = (float)sin(i * 0.123);
    for (int i = 0; i < C1 * C0 * 27; i++) w0[i] = (float)cos(i * 0.917) * 0.2f, w1[i] = (float)sin(i * 0.571) * 0.1f;
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_ACT", act, 1), setenv("NWC_DCONV_ANY", "1", 1);   /* (direct convs at this size) */
    int64_t len[4];
    for (int pass = 0; pass < 2; pass++) {
        setenv("NWC_TC5", pass ? "1" : "0", 1);
        nwc_set_backend(BK_GPU);
        nt W0 = nt_param("w0", 5, (int64_t[]){C1, C0, 3, 3, 3}), W1 = nt_param("w1", 5, (int64_t[]){C0, C1, 3, 3, 3});
        nt_param_set(W0, w0), nt_param_set(W1, w1);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){2, C0, 9, 10, 11}, x);
        nt h = nt_conv(X, W0, nullptr, (int[]){1, 1, 1}, nullptr, 1);
        nt y = nt_conv(nt_relu(h), W1, nullptr, (int[]){1, 1, 1}, nullptr, 1), g[3];
        nt_grad(nt_sum_all(nt_square(y)), 3, (nt[]){W0, W1, X}, g);
        float *q = o[pass];
        nt r[4] = {y, g[0], g[1], g[2]};
        for (int i = 0; i < 4; i++) nt_out(r[i], q), len[i] = nt_numel(r[i]), q += len[i];
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_TC5"), unsetenv("NWC_ACT"), unsetenv("NWC_GEMM"), unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU);
    const char *what[4] = {"conv", "weight grad 0", "weight grad 1", "data grad"};
    int64_t off = 0;
    int bad = 0;
    for (int t = 0; t < 4; t++) {
        double mx = 0, err = 0;
        for (int64_t i = 0; i < len[t]; i++) {
            const double v = fabs(o[0][off + i]), e = fabs(o[0][off + i] - o[1][off + i]);
            mx = v > mx ? v : mx;
            err = fp_le(e, err) ? err : e;
        }
        const int ok = mx > 0 && fp_le(err, tol * mx);
        printf("  %-4s %-14s max error / scale %.1e %s\n", act, what[t], err / mx, ok ? "ok" : "FAIL");
        bad |= !ok;
        off += len[t];
    }
    return bad;
}
static int test_jit_tc5conv(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_TC5)) return printf("  no sm_100a / sm_103a GPU\n"), NWC_SKIP;
    return tc5conv_case("bf16", 72, 2e-2) | tc5conv_case("fp8", 96, 2e-2);
}
NWC_TEST_F(jit_tc5conv, NWC_T_PLAIN | NWC_T_HW);   /* (it sets NWC_ACT itself) */

/* The tcgen05 conv against an exact reference: operands the stored format holds exactly (NWC_ACT_AT=in: each conv operand
   stored by a kernel of its own, the outputs f32), so the quantisation is the identity and a scalar f64 conv of the host
   values is the answer. mx: every 32-value block (along the channels of a voxel; along either channel axis of a weight tap,
   for the data gradient's transposed blocks) holds the format's largest value times its power of two, so its scale is exact.
   The loss sum(y U) makes the data gradient conv(U, W^T) and the weight gradient U x X, of exact operands too. Each output
   is checked against its f64 value within 1e-5 of the sum of its terms' magnitudes (f32 accumulation). */
enum { XE_N = 1, XE_D = 6, XE_H = 7, XE_W = 9, XE_V = XE_D * XE_H * XE_W };
static double xe_grid(const char *act, uint64_t h)   /* a value of the format's grid, below its largest */
{
    static const double e2[] = {0, 0.5, 1, 1.5, 2, 3, 4};
    const double sg = h >> 63 ? -1 : 1;
    if (!strcmp(act, "mx4")) return sg * e2[h % 7];
    if (!strcmp(act, "fp8")) {   /* e4m3: 1.m (3 bits) x 2^e, e -6..7 (below 448) */
        const int e = (int)(h % 14) - 6, m = (int)(h >> 8 & 7);
        return sg * ldexp(1 + m / 8.0, e);
    }
    return sg * ldexp(1 + (double)(h >> 16 & 127) / 128, (int)(h % 9) - 4);   /* bf16 */
}
static double xe_max(const char *act) { return !strcmp(act, "mx4") ? 6 : !strcmp(act, "fp8") ? 448 : 3; }
static uint64_t xe_h(uint64_t a, uint64_t b) { return nwc_hash(a * 0x9e3779b97f4a7c15ull + b, 0x5151) * 0xbf58476d1ce4e5b9ull; }
static int tc5exact_case(const char *act, int Ci, int Co)
{
    const int64_t nx = (int64_t)XE_N * Ci * XE_V, nw = (int64_t)Co * Ci * 27, ny = (int64_t)XE_N * Co * XE_V;
    float *x = malloc(sizeof(float) * (size_t)nx), *w = malloc(sizeof(float) * (size_t)nw), *u = malloc(sizeof(float) * (size_t)ny);
    float *y = malloc(sizeof(float) * (size_t)ny), *gx = malloc(sizeof(float) * (size_t)nx), *gw = malloc(sizeof(float) * (size_t)nw);
    const double mx = xe_max(act);
    /* x, u: voxel p's channel c in block c / 32 of scale 2^(k), channel c % 32 == 0 the largest */
    for (int c = 0; c < Ci; c++)
        for (int p = 0; p < XE_V; p++) {
            const uint64_t h = xe_h(1, (uint64_t)c * XE_V + p), hb = xe_h(2, (uint64_t)(c / 32) * XE_V + p);
            x[(int64_t)c * XE_V + p] = (float)ldexp(c % 32 ? xe_grid(act, h) : (h >> 63 ? -mx : mx), (int)(hb % 5) - 3);
        }
    for (int c = 0; c < Co; c++)
        for (int p = 0; p < XE_V; p++) {
            const uint64_t h = xe_h(3, (uint64_t)c * XE_V + p), hb = xe_h(4, (uint64_t)(c / 32) * XE_V + p);
            u[(int64_t)c * XE_V + p] = (float)ldexp(c % 32 ? xe_grid(act, h) : (h >> 63 ? -mx : mx), (int)(hb % 5) - 3);
        }
    /* w: the 32 x 32 tile (co / 32, ci / 32, tap) of one scale, its diagonal the largest */
    for (int o = 0; o < Co; o++)
        for (int c = 0; c < Ci; c++)
            for (int t = 0; t < 27; t++) {
                const uint64_t h = xe_h(5, ((uint64_t)o * Ci + c) * 27 + t), hb = xe_h(6, ((uint64_t)(o / 32) * Ci + c / 32) * 27 + t);
                w[((int64_t)o * Ci + c) * 27 + t] = (float)ldexp(o % 32 == c % 32 ? (h >> 63 ? -mx : mx) : xe_grid(act, h), (int)(hb % 5) - 6);
            }
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_ACT", act, 1), setenv("NWC_ACT_AT", "in", 1), setenv("NWC_DCONV_ANY", "1", 1);
    setenv("NWC_TC5", "1", 1);
    nwc_set_backend(BK_GPU);
    nt W = nt_param("w", 5, (int64_t[]){Co, Ci, 3, 3, 3});
    nt_param_set(W, w);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){XE_N, Ci, XE_D, XE_H, XE_W}, x), U = nt_input(NT_F32, 5, (int64_t[]){XE_N, Co, XE_D, XE_H, XE_W}, u);
    nt Y = nt_conv(X, W, nullptr, (int[]){1, 1, 1}, nullptr, 1), g[2];
    nt_grad(nt_sum_all(nt_mul(Y, U)), 2, (nt[]){X, W}, g);
    nt_out(Y, y), nt_out(g[0], gx), nt_out(g[1], gw);
    nt_step_end();
    nt_free_all();
    unsetenv("NWC_TC5"), unsetenv("NWC_ACT"), unsetenv("NWC_ACT_AT"), unsetenv("NWC_GEMM"), unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU);
    /* the f64 sums: y[o][q] = sum w[o][c][t] x[c][q + t - 1]; gx[c][i] = sum w[o][c][t] u[o][i - t + 1]; gw[o][c][t] = sum u[o][q] x[c][q + t - 1] */
    double we[3] = {0}, wr[3] = {0};
    int bad = 0;
    for (int o = 0; o < Co; o++)
        for (int z = 0; z < XE_D; z++)
            for (int yy = 0; yy < XE_H; yy++)
                for (int xx = 0; xx < XE_W; xx++) {
                    double sy = 0, ay = 0;
                    for (int t = 0; t < 27; t++) {
                        const int iz = z + t / 9 - 1, iy = yy + t / 3 % 3 - 1, ix = xx + t % 3 - 1;
                        if (iz < 0 || iz >= XE_D || iy < 0 || iy >= XE_H || ix < 0 || ix >= XE_W) continue;
                        for (int c = 0; c < Ci; c++) {
                            const double v = (double)w[((int64_t)o * Ci + c) * 27 + t] * x[(int64_t)c * XE_V + (iz * XE_H + iy) * XE_W + ix];
                            sy += v, ay += fabs(v);
                        }
                    }
                    const double e = fabs(y[(int64_t)o * XE_V + (z * XE_H + yy) * XE_W + xx] - sy) / (ay + 1e-30);
                    we[0] = e > we[0] ? e : we[0];
                }
    for (int c = 0; c < Ci; c++)
        for (int z = 0; z < XE_D; z++)
            for (int yy = 0; yy < XE_H; yy++)
                for (int xx = 0; xx < XE_W; xx++) {
                    double s = 0, a = 0;
                    for (int t = 0; t < 27; t++) {
                        const int oz = z - t / 9 + 1, oy = yy - t / 3 % 3 + 1, ox = xx - t % 3 + 1;
                        if (oz < 0 || oz >= XE_D || oy < 0 || oy >= XE_H || ox < 0 || ox >= XE_W) continue;
                        for (int o = 0; o < Co; o++) {
                            const double v = (double)w[((int64_t)o * Ci + c) * 27 + t] * u[(int64_t)o * XE_V + (oz * XE_H + oy) * XE_W + ox];
                            s += v, a += fabs(v);
                        }
                    }
                    const double e = fabs(gx[(int64_t)c * XE_V + (z * XE_H + yy) * XE_W + xx] - s) / (a + 1e-30);
                    we[1] = e > we[1] ? e : we[1];
                }
    for (int o = 0; o < Co; o++)
        for (int c = 0; c < Ci; c++)
            for (int t = 0; t < 27; t++) {
                double s = 0, a = 0;
                for (int z = 0; z < XE_D; z++)
                    for (int yy = 0; yy < XE_H; yy++)
                        for (int xx = 0; xx < XE_W; xx++) {
                            const int iz = z + t / 9 - 1, iy = yy + t / 3 % 3 - 1, ix = xx + t % 3 - 1;
                            if (iz < 0 || iz >= XE_D || iy < 0 || iy >= XE_H || ix < 0 || ix >= XE_W) continue;
                            const double v = (double)u[(int64_t)o * XE_V + (z * XE_H + yy) * XE_W + xx] * x[(int64_t)c * XE_V + (iz * XE_H + iy) * XE_W + ix];
                            s += v, a += fabs(v);
                        }
                const double e = fabs(gw[((int64_t)o * Ci + c) * 27 + t] - s) / (a + 1e-30);
                we[2] = e > we[2] ? e : we[2];
            }
    const char *what[3] = {"conv", "data grad", "weight grad"};
    for (int i = 0; i < 3; i++) {
        (void)wr;
        const int ok = we[i] <= 1e-5;
        printf("  %-4s %3d -> %-3d %-11s max error / sum |terms| %.1e %s\n", act, Ci, Co, what[i], we[i], ok ? "ok" : "FAIL");
        bad |= !ok;
    }
    free(x), free(w), free(u), free(y), free(gx), free(gw);
    return bad;
}
static int test_jit_tc5exact(void)
{
    if (!have_gpu() || !nwc_gpu_has(GPU_TC5)) return printf("  no sm_100a / sm_103a GPU\n"), NWC_SKIP;
    return tc5exact_case("bf16", 64, 96) | tc5exact_case("fp8", 64, 96) | tc5exact_case("mx4", 64, 96);
}
NWC_TEST_F(jit_tc5exact, NWC_T_PLAIN | NWC_T_HW);   /* (it sets NWC_ACT itself) */

/* kernels named by their text: the emitters' numbered names renumbered as they first appear (jit.c nwc_kc_ids), PTX's .b32,
   members, numbers and leading-zero names left alone */
static int test_kc_ids(void)
{
    static const char *const io[][2] = {
        {"void k(float *b12, float *b3) { const int t9 = v4 + 1; b3_s[t9] = b12[t9]; }",
         "void k(float *b0, float *b1) { const int t0 = v0 + 1; b1_s[t0] = b0[t0]; }"},
        {"asm(\"cvt.rn.b32 %0;\" : \"=r\"(t7)); x.v4 = 0xb1 + t07 + b2x + t7 + 1e5f + 0x1.8p-3f;",
         "asm(\"cvt.rn.b32 %0;\" : \"=r\"(t0)); x.v4 = 0xb1 + t07 + b2x + t0 + 1e5f + 0x1.8p-3f;"},
    };
    int bad = 0;
    for (size_t i = 0; i < sizeof io / sizeof *io; i++) {
        char *r = nwc_kc_ids(io[i][0]);
        if (strcmp(r, io[i][1])) printf("  kc_ids: %s\n  gave    %s\n  not     %s\n", io[i][0], r, io[i][1]), bad = 1;
        free(r);
    }
    return bad;
}
NWC_TEST_F(kc_ids, NWC_T_QUICK);

/* a map's sizes as its arguments: the division by a divisor's magic (jit.c nwc_udiv_magic, emit.c nwc_udiv) is exact below 2^31 */
static int test_udiv_magic(void)
{
    uint64_t r = 88172645463325252ull;
    int bad = 0;
    for (int i = 0; i < 400000 && bad < 5; i++) {
        r ^= r << 13, r ^= r >> 7, r ^= r << 17;
        const uint32_t d = i < 4096 ? (uint32_t)(i + 1) : i % 3 == 0 ? (uint32_t)(1u << (r % 31)) + (uint32_t)(r >> 40) % 3 - 1 : (uint32_t)(r % 0x7fffffffu) + 1;
        if (!d || d >= 0x80000000u) continue;
        const uint64_t mg = nwc_udiv_magic(d);
        for (int t = 0; t < 8; t++) {
            const uint32_t x = t == 0 ? 0x7fffffffu : t == 1 ? d - 1 : t == 2 ? d : t == 3 ? (0x7fffffffu / d) * d - 1 : (uint32_t)((r >> (8 * t)) & 0x7fffffffu);
            if (x >= 0x80000000u) continue;
            const uint32_t q = (uint32_t)((((uint64_t)x * (uint32_t)mg) >> 32) + x) >> (uint32_t)(mg >> 32);
            if (q != x / d) printf("  %u / %u: %u, not %u\n", x, d, q, x / d), bad++;
        }
    }
    return bad != 0;
}
NWC_TEST_F(udiv_magic, NWC_T_QUICK);

/* a random field's floats: the integer rounding the GPU uses (jit.h NWC_UNIT_BODY) is that of the double formula for every count
   of leading zeros, at the ties and beside them; and nt_rand on this backend gives the formula's bits */
static float nwc_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
#define NWC_CLZ(x) ((x) ? __builtin_clz(x) : 32)
static float unit_int(uint64_t h) NWC_UNIT_BODY
static int test_rand_unit(void)
{
    uint64_t r = 88172645463325252ull;
    int bad = 0;
    for (int i = 0; i < 3000000 && bad < 5; i++) {
        r ^= r << 13, r ^= r >> 7, r ^= r << 17;
        const int z = i % 65, k = (int)(r >> 58) % 8;
        uint64_t h = z > 63 ? 0 : (r << 6 | 1ull << 63) >> z;
        /* (after 24 bits: a half exactly, one under it, one over it, ones all the way) */
        if (k < 4 && z < 40) {
            const uint64_t u = 1ull << (63 - z), low = u >> 23, half = low >> 1;
            h = (h & ~(low - 1)) | (k == 0 ? half : k == 1 ? half - 1 : k == 2 ? half + (1ull << 11) : low - 1);
            if (i & 1) h |= u - low;   /* (the mantissa all ones: up to the next power) */
        }
        const float a = (float)((double)(h >> 11) * 0x1p-53), b = unit_int(h);
        if (memcmp(&a, &b, 4)) printf("  %016llx: %a, not %a\n", (unsigned long long)h, (double)b, (double)a), bad++;
    }
    enum { N = 1 << 20 };
    float *o = malloc(4 * (size_t)N);
    nt_step_begin(), nt_out(nt_rand(2, (int64_t[]){1024, N / 1024}, 77), o), nt_step_end();
    for (int i = 0; i < N && bad < 5; i++) {
        const float a = (float)((double)(nwc_hash(77, (uint64_t)i) >> 11) * 0x1p-53);
        if (memcmp(&a, o + i, 4)) printf("  nt_rand[%d]: %a, not %a\n", i, (double)o[i], (double)a), bad++;
    }
    free(o), nt_free_all();
    return bad != 0;
}
NWC_TEST_F(rand_unit, NWC_T_QUICK);

/* nt_step_end_async with big outputs (jit.c big_launch: past 64 MB each is copied on the device and downloaded on the copy
   stream while the next step runs): y = 2 x + s (s the step) and a small sum, 4 steps launched back to back, each into its
   own buffers (one page-locked, one malloc'd), all delivered as a synchronous step computes them */
static int test_jit_async_big(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    nwc_set_backend(BK_GPU);
    enum { N = 20 << 20, S = 4 };   /* (80 MB a tensor) */
    float *x = malloc(sizeof(float) * N), *ys[S], *zs[S], sm[S];
    for (int i = 0; i < N; i++) x[i] = (float)(i % 1000) * 0.25f;
    for (int s = 0; s < S; s++) ys[s] = nt_host_alloc(sizeof(float) * N), zs[s] = malloc(sizeof(float) * N);
    for (int s = 0; s < S; s++) {
        nt_step_begin();
        nt xi = nt_input(NT_F32, 1, (int64_t[]){N}, x);
        nt y = nt_add(nt_muls(xi, 2), nt_muls(nt_exp(nt_muls(xi, 0)), (double)s)), z = nt_neg(y);
        nt_out(y, ys[s]), nt_out(z, zs[s]), nt_out(nt_sum_all(nt_muls(xi, 1e-6)), &sm[s]);
        nt_step_end_async();
    }
    nt_sync();
    int bad = 0;
    for (int s = 0; s < S; s++) {
        int64_t e = 0;
        for (int i = 0; i < N; i++) e += ys[s][i] != 2 * x[i] + (float)s || zs[s][i] != -(2 * x[i] + (float)s);
        if (e) printf("  step %d: %lld wrong values\n", s, (long long)e), bad = 1;
    }
    printf("  %d async steps of 2 x %d MB outputs: %s (sum %g)\n", S, (int)(sizeof(float) * N >> 20), bad ? "wrong" : "all delivered", sm[S - 1]);
    for (int s = 0; s < S; s++) nt_host_free(ys[s]), free(zs[s]);
    free(x);
    nt_free_all();
    nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST_F(jit_async_big, NWC_T_QUICK | NWC_T_PLAIN);

/* a step's big inputs sent up while the step before runs (jit.c inputs_prefetch), and the device too full for their second copies:
   all of them refused, or the second on; the same results as without the overlap. New inputs each step, one page-locked, one not,
   and a number (small: uploaded once the step before is done) */
static int test_jit_async_full(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    nwc_set_backend(BK_GPU);
    enum { N = 3 << 20, S = 5 };   /* (12 MB an input: over IN_BIG) */
    static const char *const mode[] = {"1", "-1", "-2", "0"};
    int bad = 0;
    float *a[S], *b[S], *y[S];
    for (int s = 0; s < S; s++) {
        a[s] = nt_host_alloc(sizeof(float) * N), b[s] = malloc(sizeof(float) * N), y[s] = malloc(sizeof(float) * N);
        for (int i = 0; i < N; i++) a[s][i] = (float)((i + 7 * s) % 1000), b[s][i] = (float)((i * 3 + s) % 512);
    }
    for (int m = 0; m < 4; m++) {
        setenv("NWC_IN_OVERLAP", mode[m], 1);
        for (int s = 0; s < S; s++) {
            nt_step_begin();   /* (a program of its own each mode: a copy once made stays) */
            const float k = (float)(3 * s + 1);
            nt u = nt_add(nt_muls(nt_input(NT_F32, 1, (int64_t[]){N}, a[s]), m + 2), nt_muls(nt_input(NT_F32, 1, (int64_t[]){N}, b[s]), 1024));
            nt_out(nt_add(u, nt_input(NT_F32, 0, nullptr, &k)), y[s]);
            nt_step_end_async();
        }
        nt_sync();
        for (int s = 0; s < S; s++) {
            int64_t e = 0;
            for (int i = 0; i < N; i++) e += y[s][i] != (float)(m + 2) * a[s][i] + 1024 * b[s][i] + (float)(3 * s + 1);
            if (e) printf("  NWC_IN_OVERLAP=%s, step %d: %lld wrong values\n", mode[m], s, (long long)e), bad = 1;
        }
    }
    unsetenv("NWC_IN_OVERLAP");
    for (int s = 0; s < S; s++) nt_host_free(a[s]), free(b[s]), free(y[s]);
    nt_free_all();
    nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST_F(jit_async_full, NWC_T_QUICK | NWC_T_PLAIN);

/* a loader's threads allocate and free page-locked blocks at once (nt_host_alloc's list has a lock): 16 threads, each block marked
   by its thread and still whole when it goes back */
static _Atomic int hostbad;
static void *hostw(void *a)
{
    enum { K = 40 };
    const int me = (int)(intptr_t)a;
    unsigned char *b[K];
    for (int r = 0; r < 60; r++) {
        for (int k = 0; k < K; k++) memset(b[k] = nt_host_alloc((size_t)(64 + 8 * k)), me + k, (size_t)(64 + 8 * k));
        for (int k = 0; k < K; k++) {
            for (int i = 0; i < 64 + 8 * k; i++) if (b[k][i] != (unsigned char)(me + k)) hostbad++;
            nt_host_free(b[k]);
        }
    }
    return nullptr;
}
static int test_jit_host_threads(void)
{
    pthread_t th[16];
    nwc_set_backend(BK_CPU);
    hostbad = 0;
    for (int i = 0; i < 16; i++) pthread_create(&th[i], nullptr, hostw, (void *)(intptr_t)(3 * i + 1));
    for (int i = 0; i < 16; i++) pthread_join(th[i], nullptr);
    printf("  16 threads, 38400 blocks: %d bytes wrong\n", (int)hostbad);
    return hostbad != 0;
}
NWC_TEST_F(jit_host_threads, NWC_T_QUICK | NWC_T_PLAIN);

/* the program-churn guard (jit.c churn): one net run at 11 input shapes under NWC_CHURN=4 builds 11 programs, warns once and keeps
   the 4 most recently run (7 freed); a recent shape runs again without a build, a freed one is built again, results stay right; one
   shape with a per-step constant is caught the same way */
static int churn_run(int64_t n, float *out)
{
    float *x = malloc(sizeof(float) * 3 * (size_t)n);
    for (int64_t i = 0; i < 3 * n; i++) x[i] = (float)(i % 7) - 2.5f;
    nt_step_begin();
    nt xi = nt_input(NT_F32, 2, (int64_t[]){n, 3}, x);
    nt_out(nt_sum_all(nt_muls(nt_exp(nt_muls(xi, 0.0123457)), 1.75)), out);
    nt_step_end();
    double r = 0;
    for (int64_t i = 0; i < 3 * n; i++) r += 1.75 * exp(0.0123457 * x[i]);
    free(x);
    if (fabs(*out - r) > 1e-4 * fabs(r)) printf("  n %lld: %g, expected %g\n", (long long)n, *out, r);
    return fabs(*out - r) > 1e-4 * fabs(r);
}
static int test_jit_churn(void)
{
    const char *old = getenv("NWC_CHURN");
    char *keep = old ? strdup(old) : nullptr;
    setenv("NWC_CHURN", "4", 1);
    nwc_set_backend(BK_CPU);
    int bad = 0;
    float o;
    const nwc_jit_stats s0 = nwc_jit_get_stats();
    for (int k = 0; k < 11; k++) bad |= churn_run(40 + k, &o);
    const nwc_jit_stats s1 = nwc_jit_get_stats();
    bad |= churn_run(50, &o), bad |= churn_run(47, &o);   /* (held: no build) */
    const nwc_jit_stats s2 = nwc_jit_get_stats();
    bad |= churn_run(40, &o);   /* (freed: built again, one more freed) */
    const nwc_jit_stats s3 = nwc_jit_get_stats();
    printf("  11 shapes: %d programs built, %d freed; 2 recent shapes: %d built; a freed one: %d built, %d freed\n", s1.programs - s0.programs,
           s1.evicted - s0.evicted, s2.programs - s1.programs, s3.programs - s2.programs, s3.evicted - s2.evicted);
    bad |= s1.programs - s0.programs != 11 || s1.evicted - s0.evicted != 7 || s2.programs != s1.programs || s3.programs - s2.programs != 1 ||
           s3.evicted - s2.evicted != 1;
    /* a per-step constant at one shape (a value baked into the graph): 6 programs, 2 freed */
    float x[64], y;
    for (int i = 0; i < 64; i++) x[i] = (float)i / 64;
    for (int k = 0; k < 6; k++) {
        nt_step_begin();
        nt_out(nt_sum_all(nt_muls(nt_input(NT_F32, 1, (int64_t[]){64}, x), 0.37 + k)), &y);
        nt_step_end();
        if (fabs(y - (0.37 + k) * 31.5) > 1e-3 * (0.37 + k) * 31.5) printf("  constant %g: %g\n", 0.37 + k, y), bad = 1;
    }
    const nwc_jit_stats s4 = nwc_jit_get_stats();
    printf("  one shape, 6 constants: %d programs built, %d freed\n", s4.programs - s3.programs, s4.evicted - s3.evicted);
    bad |= s4.programs - s3.programs != 6 || s4.evicted - s3.evicted != 2;
    nt_free_all();
    if (keep) setenv("NWC_CHURN", keep, 1), free(keep);
    else unsetenv("NWC_CHURN");
    return bad;
}
NWC_TEST_F(jit_churn, NWC_T_QUICK | NWC_T_PLAIN);

/* the schedule search's winner is shared by a graph's siblings (jit.c nwc_sched_share_path): a conv at another dilation finds it,
   another input size or another structure does not (12-18: mega aug2's RandConv dilations searched again each, ~25 s a variant) */
static char *share_of(int64_t n, int dil, int relu)
{
    static float z[24 * 24 * 24];
    nt_step_begin();
    nt x = nt_input(NT_F32, 5, (int64_t[]){1, 1, n, n, n}, z), w = nt_input(NT_F32, 5, (int64_t[]){1, 1, 3, 3, 3}, z);
    nt y = nt_conv(x, w, nullptr, (int[]){dil, dil, dil}, (int[]){dil, dil, dil}, 1);
    if (relu) y = nt_relu(y);
    const int kind[1] = {0};
    char *a = nwc_graph_key(1, &y, kind, nullptr, BK_GPU), *p = nwc_sched_share_path(1, &y, kind, nullptr, BK_GPU);
    free(a);
    nt_step_end();
    return p;
}
static int test_sched_share(void)
{
    char *a = share_of(16, 1, 0), *b = share_of(16, 3, 0), *c = share_of(24, 1, 0), *d = share_of(16, 1, 1);
    const int bad = !a || !b || !c || !d || strcmp(a, b) || !strcmp(a, c) || !strcmp(a, d);
    setenv("NWC_SEARCH_SHARE", "0", 1);
    char *e = share_of(16, 1, 0);
    unsetenv("NWC_SEARCH_SHARE");
    printf("  dilation 1 / 3: %s; another size: %s; another op: %s; NWC_SEARCH_SHARE=0: %s\n", a && b && !strcmp(a, b) ? "shared" : "apart",
           a && c && !strcmp(a, c) ? "shared" : "apart", a && d && !strcmp(a, d) ? "shared" : "apart", e ? "a path" : "none");
    free(a), free(b), free(c), free(d), free(e);
    return bad || e;
}
NWC_TEST_F(sched_share, NWC_T_QUICK);

/* kernels of parameters alone kept between runs (jit.c konst_find: a conv's packed weights): an inference step run again computes
   them once; a parameter set anew, assigned by a step, or another one under the same program, again - each run's output that of
   NWC_KONST=0 */
extern int nwc_konst_runs;
static void konst_step(nt *w, int upd, float *o)
{
    enum { C = 32, D = 8 };
    static float x[C * D * D * D];
    for (int i = 0; i < C * D * D * D; i++) x[i] = (float)sin(i * 0.37);
    nt_step_begin();
    if (upd) nt_assign(w[0], nt_muls(w[0], 1.5));
    else nt_out(nt_conv(nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, x), w[0], nullptr, (int[]){1, 1, 1}, nullptr, 1), w[1], nullptr, (int[]){1, 1, 1}, nullptr, 1), o);
    nt_step_end();
}
static int test_jit_konst(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    enum { C = 32, D = 8, NO = C * D * D * D, NW = C * C * 27, RUNS = 7 };
    static float o[2][RUNS][NO], v[NW];
    static const int want[RUNS] = {1, 0, 0, 1, 1, 1, 1};   /* (their computations in each run) */
    int bad = 0, seen = 0;
    nwc_set_backend(BK_GPU);
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_DCONV_ANY", "1", 1), setenv("NWC_SEARCH", "0", 1);
    for (int pass = 0; pass < 2; pass++) {
        if (pass) setenv("NWC_KONST", "0", 1);
        nwc_jit_reset();
        nt w[4];
        for (int i = 0; i < 4; i++) {
            const char nm[3] = {'w', (char)('0' + i), 0};
            w[i] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3}), nt_init_he(w[i], C * 27, 3 + (uint64_t)i);
        }
        for (int r = 0; r < RUNS; r++) {
            if (r == 3) {   /* new values */
                for (int i = 0; i < NW; i++) v[i] = (float)cos(i * 0.77) * 0.03f;
                nt_param_set(w[1], v);
            }
            if (r == 4) konst_step(w, 1, nullptr);      /* a step assigns one */
            const int n0 = nwc_konst_runs;
            konst_step(r == 5 ? w + 2 : w, 0, o[pass][r]);   /* (5: another net's parameters; 6: back) */
            if (!pass) bad |= nwc_konst_runs - n0 != want[r], seen += nwc_konst_runs - n0;
        }
        nt_free_all();
    }
    unsetenv("NWC_KONST"), unsetenv("NWC_GEMM"), unsetenv("NWC_DCONV_ANY"), unsetenv("NWC_SEARCH");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    const int eq = !memcmp(o[0], o[1], sizeof o[0]), ch = memcmp(o[0][2], o[0][3], sizeof o[0][0]) && memcmp(o[0][3], o[0][4], sizeof o[0][0]) && memcmp(o[0][4], o[0][5], sizeof o[0][0]);
    printf("  the weights packed %d times in %d runs%s; outputs %s NWC_KONST=0's, %s\n", seen, RUNS, bad ? " (not when they changed)" : "", eq ? "equal to" : "NOT", ch ? "each change seen" : "a change NOT seen");
    return bad || !eq || !ch;
}
NWC_TEST_F(jit_konst, NWC_T_PLAIN);   /* (it sets NWC_GEMM itself) */

/* a map that gathers takes its places brick by brick (emit.c nwc_cu_brick): the same bytes as in the output's order (NWC_BRICK=0) and
   as the gather done here, for a turned volume - each axis of the output another of the source - in the three shapes of the loop: one
   element a thread, four (4M elements and more), the channels in a loop */
static int64_t brick_one(int bk, int64_t C, int64_t Z, int64_t Y, int64_t X, float *o)
{
    enum { SZ = 128, SY = 96, SX = 160 };
    static uint8_t src[SZ * SY * SX];
    static int32_t tx[2][256], ty[2][256], tz[2][256];
    for (int i = 0; i < SZ * SY * SX; i++) src[i] = (uint8_t)((uint32_t)i * 2654435761u >> 24);
    for (int b = 0; b < 2; b++)
        for (int i = 0; i < 256; i++) tz[b][i] = (i * 5 / 7 + b) % SZ, ty[b][i] = (i * 3 / 4 + 5 * b) % SY, tx[b][i] = (SX - 1 - i % SX + b) % SX;
    const int64_t N = C > 1 ? 1 : 2, n = N * C * Z * Y * X;
    if (bk < 0) {
        for (int64_t i = 0; i < n; i++) {
            const int64_t x = i % X, y = i / X % Y, z = i / (X * Y) % Z, c = i / (X * Y * Z) % C, b = i / (X * Y * Z * C);
            o[i] = (float)src[((int64_t)tz[b][x] * SY + ty[b][z]) * SX + tx[b][y]] * (float)(c + 1) + 0.5f;
        }
        return n;
    }
    nwc_set_backend(bk);
    nt_step_begin();
    const int64_t sh[5] = {N, C, Z, Y, X};
    int32_t t[3][512];
    for (int b = 0; b < 2; b++)
        for (int i = 0; i < 256; i++) {   /* ([N][extent] each) */
            if (i < X) t[0][b * X + i] = tz[b][i];
            if (i < Z) t[1][b * Z + i] = ty[b][i];
            if (i < Y) t[2][b * Y + i] = tx[b][i];
        }
    nt a = nt_input(NT_I32, 5, (int64_t[]){N, 1, 1, 1, X}, t[0]), b = nt_input(NT_I32, 5, (int64_t[]){N, 1, Z, 1, 1}, t[1]), c = nt_input(NT_I32, 5, (int64_t[]){N, 1, 1, Y, 1}, t[2]);
    const int32_t dims[2] = {SY, SX};
    nt sy = nt_expand(nt_input(NT_I32, 5, (int64_t[]){1, 1, 1, 1, 1}, dims), 5, sh), sx = nt_expand(nt_input(NT_I32, 5, (int64_t[]){1, 1, 1, 1, 1}, dims + 1), 5, sh);
    nt idx = nt_add(nt_mul(nt_add(nt_mul(nt_expand(a, 5, sh), sy), nt_expand(b, 5, sh)), sx), nt_expand(c, 5, sh));
    nt v = nt_cast(nt_gather(nt_input_ref(NT_U8, 1, (int64_t[]){SZ * SY * SX}, src), idx), NT_F32);
    float w[8];
    for (int i = 0; i < 8; i++) w[i] = (float)(i + 1);
    nt_out(nt_adds(nt_mul(v, nt_expand(nt_input(NT_F32, 5, (int64_t[]){1, C, 1, 1, 1}, w), 5, sh)), 0.5), o);
    nt_step_end();
    nt_free_all();
    return n;
}
static int test_map_brick(void)
{
    static const int64_t S[3][4] = {{1, 72, 64, 128}, {1, 160, 96, 256}, {8, 64, 96, 128}};
    const int was = nwc_backend();
    int bad = 0;
    for (int s = 0; s < 3; s++) {
        const int64_t n = (S[s][0] > 1 ? 1 : 2) * S[s][0] * S[s][1] * S[s][2] * S[s][3];
        float *o[3];
        int took[2];
        for (int i = 0; i < 3; i++) o[i] = malloc((size_t)n * 4);
        brick_one(-1, S[s][0], S[s][1], S[s][2], S[s][3], o[2]);
        for (int i = 0; i < 2; i++) {
            if (i) setenv("NWC_BRICK", "0", 1);
            nwc_jit_reset();
            const int n0 = nwc_brick_n;
            brick_one(was, S[s][0], S[s][1], S[s][2], S[s][3], o[i]);
            took[i] = nwc_brick_n - n0;
        }
        unsetenv("NWC_BRICK");
        const int e0 = memcmp(o[0], o[2], (size_t)n * 4) != 0, e1 = memcmp(o[1], o[2], (size_t)n * 4) != 0;
        const int ok = !e0 && !e1 && !took[1] && (was != BK_GPU || took[0]);
        printf("  %lld x [%lld %lld %lld]: %d kernels by bricks, %s; in the output's order %s%s\n", (long long)S[s][0], (long long)S[s][1], (long long)S[s][2], (long long)S[s][3], took[0],
               e0 ? "WRONG" : "right", e1 ? "WRONG" : "right", ok ? "" : " FAIL");
        bad |= !ok;
        for (int i = 0; i < 3; i++) free(o[i]);
    }
    nwc_jit_reset(), nwc_set_backend(was);
    return bad;
}
NWC_TEST_F(map_brick, NWC_T_QUICK);
