/* The GPU's direct conv (conv_cu.c): forward, data gradient and weight gradient against the reference at odd sizes and
   channel counts, in bf16 and f32; the input read through a slice and an elementwise prologue (expressions the staging
   evaluates, not a plain buffer). */
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "jit.h"
#include "../third_party/ultra/fp.h"

static int have_gpu(void)
{
    int n = 0;
    setenv("NWC_DCONV_ANY", "1", 1);   /* these volumes are small: the direct conv all the same (lower.c dconv_ok) */
    return !cudaGetDeviceCount(&n) && n > 0;
}

/* a weight in -4/16 .. 4/16 (on the e2m1 grid of any block), hashed: no period in the taps or channels */
static float wgrid(int64_t i, int j) { return (float)((int)((((uint32_t)i + 977u * (uint32_t)j) * 2654435761u) >> 13) % 9 - 4) / 16; }

/* one case: X [N][Ci][D][H][W] (a slice of a bigger input), W [Co][Ci][K]^3 with pad P; out: y, dW, dX */
static int dcase(const char *prec, double tol, int N, int Ci, int Co, int D, int H, int Wd, int K, int P, int S)
{
    const int64_t xs[5] = {N, Ci, D + 1, H, Wd + 2}, ws[5] = {Co, Ci, K, K, K};
    const int64_t nx = N * Ci * (D + 1) * H * (Wd + 2), nw = Co * Ci * K * K * K;
    const int64_t oD = (D + 2 * P - K) / S + 1, oH = (H + 2 * P - K) / S + 1, oW = (Wd + 2 * P - K) / S + 1, ny = N * Co * oD * oH * oW;
    float *x = malloc(sizeof *x * nx), *w = malloc(sizeof *w * nw), *r = malloc(sizeof *r * ny);
    float *o[2];
    /* values bf16 holds exactly, so every product is exact and the sums nearly so in either format; the weights on the e2m1
       grid of any 32-channel block (NWC_ACT=mx4 rounds them so for the kind::mxf4 mma; the reference keeps them) */
    for (int64_t i = 0; i < nx; i++) x[i] = (float)(i * 37 % 17 - 8) / 8;
    for (int64_t i = 0; i < nw; i++) w[i] = nwc_wgrid(i * 13 % 11 - 5);
    for (int64_t i = 0; i < ny; i++) r[i] = (float)(i * 7 % 9 - 4) / 4;
    const int64_t len[4] = {ny, nw, nx, ny};
    for (int pass = 0; pass < 2; pass++) {
        o[pass] = malloc(sizeof(float) * (2 * ny + nw + nx));
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        setenv("NWC_GEMM", prec, 1);
        nt Wt = nt_param("w", 5, ws);
        nt_param_set(Wt, w);
        nt_step_begin();
        nt Xb = nt_input(NT_F32, 5, xs, x), R = nt_input(NT_F32, 5, (int64_t[]){N, Co, oD, oH, oW}, r);
        nt X = nt_slice(Xb, (int64_t[]){0, 0, 1, 0, 1}, (int64_t[]){N, Ci, D + 1, H, Wd + 1});
        if (N == 1) X = nt_adds(nt_muls(nt_relu(X), 2), -0.25);   /* an elementwise prologue (kept: the weight gradient reads it too) */
        /* a forward conv alone, its prologue fused into the staging */
        nt y2 = nt_conv(nt_square(nt_slice(Xb, (int64_t[]){0, 0, 0, 0, 2}, (int64_t[]){N, Ci, D, H, Wd + 2})), Wt, (int[]){S, S, S}, (int[]){P, P, P}, nullptr, 1);
        nt y = nt_conv(X, Wt, (int[]){S, S, S}, (int[]){P, P, P}, nullptr, 1), g[2];
        nt_grad(nt_sum_all(nt_mul(y, R)), 2, (nt[]){Wt, Xb}, g);
        nt_out(y, o[pass]);
        nt_out(g[0], o[pass] + ny);
        nt_out(g[1], o[pass] + ny + nw);
        nt_out(y2, o[pass] + ny + nw + nx);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    int bad = 0;
    int64_t off = 0;
    const char *what[4] = {"fwd", "wgrad", "bdata", "fused"};
    printf("  %s N%d %2d -> %2d %dx%dx%d k%d p%d s%d:", prec, N, Ci, Co, D, H, Wd, K, P, S);
    for (int t = 0; t < 4; t++) {
        double mx = 0, err = 0;
        for (int64_t i = 0; i < len[t]; i++) {
            mx = fabs(o[0][off + i]) > mx ? fabs(o[0][off + i]) : mx;
            const double e = fabs(o[0][off + i] - o[1][off + i]);
            err = fp_le(e, err) ? err : e;
        }
        const int ok = fp_le(err, tol * mx);
        printf(" %s %.1e%s", what[t], err / mx, ok ? "" : " FAIL");
        bad |= !ok;
        off += len[t];
    }
    printf("\n");
    fflush(stdout);
    free(x), free(w), free(r), free(o[0]), free(o[1]);
    return bad;
}

/* NWC_TEST_FULL=1: the conv tests' whole matrices. A landing gate runs them trimmed, and the gate's warm run after each mcc
   bump (intgate.sh -U: warmmain) whole - compiling them was the gate's largest cost: conv_variants 221 and conv_direct 191
   of the GPU suites' 1653 compile-seconds (cold, 4 modes, job 102 on 2026-12-11). In the whole set only:
   - conv_direct in f32 on shapes 2 3 4 13 (3^3 stride 1 at channel counts other than shape 1's), 8 (batch 2 with stride 2:
     each in shapes 0 and 9) and 11 (3 input channels with stride 2: shapes 0 and 9). Trimmed, f32 keeps batch 2, 3 input and
     3 output channels, 1^3, padding 2, 2^3 and 3^3 stride 2, 1^3 stride 2 (the data gradient's tapless phases) and 65
     channels; bf16 every shape.
   - conv_variants (each forced variant, each dtype) on shapes 0 and 2 (3^3 stride 1, 32 -> 64 and 64 -> 48 channels: shape
     4's paths with whole channel chunks; conv_direct runs both at the default variant). Trimmed, each variant runs 1^3 with
     batch 2, stride 2 and the 16-channel tail. */
static int test_full(void)
{
    const char *e = getenv("NWC_TEST_FULL");
    return e && *e && strcmp(e, "0");
}

static int conv_direct_body(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    /* stride 2: the data gradient as 8 phases (lower.c conv_phase; a 1^3 kernel's odd phases have no taps: the GEMM) */
    static const int c[][9] = {{2, 3, 16, 9, 11, 10, 3, 1, 1},  {1, 16, 32, 7, 13, 9, 3, 1, 1}, {1, 32, 64, 6, 9, 17, 3, 1, 1},
                               {1, 64, 16, 5, 8, 8, 3, 1, 1},   {1, 64, 64, 9, 10, 11, 3, 1, 1}, {1, 16, 3, 10, 9, 8, 3, 0, 1},
                               {2, 16, 16, 5, 6, 7, 1, 0, 1},   {1, 32, 32, 4, 5, 6, 3, 2, 1},   {2, 16, 32, 9, 11, 10, 3, 1, 2},
                               {1, 64, 32, 10, 9, 12, 3, 1, 2}, {1, 16, 16, 7, 6, 9, 2, 0, 2},   {1, 3, 16, 8, 8, 8, 3, 0, 2},
                               {1, 16, 32, 6, 7, 8, 1, 0, 2},   {1, 48, 32, 6, 9, 10, 3, 1, 1}, {1, 65, 48, 5, 8, 9, 3, 1, 1},
                               {2, 1, 32, 9, 11, 10, 3, 1, 1},  {1, 32, 1, 7, 9, 10, 3, 1, 1},  {1, 1, 16, 8, 8, 9, 3, 1, 2},
                               {1, 24, 24, 6, 9, 10, 3, 1, 1},  {2, 72, 24, 5, 8, 9, 3, 1, 1},  {1, 40, 16, 7, 6, 9, 3, 1, 1},
                               {1, 8, 16, 7, 6, 9, 3, 1, 1},   {1, 16, 8, 7, 6, 9, 3, 1, 1},   {1, 168, 96, 3, 8, 8, 3, 1, 1},
                               {1, 120, 64, 5, 8, 9, 1, 0, 1}, {1, 64, 120, 5, 8, 9, 1, 0, 1},
                               {2, 8, 32, 6, 8, 12, 2, 0, 2},   {2, 48, 24, 5, 8, 9, 3, 2, 1},   {2, 32, 5, 7, 6, 9, 2, 1, 1},
                               {1, 8, 48, 16, 14, 12, 4, 1, 2}, {2, 16, 32, 9, 11, 10, 4, 1, 2},  {1, 40, 24, 11, 12, 13, 5, 2, 2}, {1, 8, 16, 12, 12, 14, 6, 2, 2}};
    /* (1 input channel, the taps the mma's K (conv_cu.c plan tk) - a stem, a head whose data gradient has one, a strided stem
       that does not; then 24, 72 and 40 input channels, the K steps across the taps (plan kq): n2i's 24 x 24 and 72 x 24, its
       data gradient 24 x 72; 8 channels, a data gradient of 8, 168 (7 chunks of 24), and a 1^3 conv of 120 (and its data gradient):
       5 chunks of 2 K steps, a bigger pack than the default's - winding's transposed 2^3 conv wrote past its buffer); and whole
       2^3 patches, their data gradient a 1^3 conv (graph.c dgrad_shuffled); 24 and 5 output channels, the weight gradient's g and x
       in each other's places (lower.c wg_swaps, as at 16 -> 8, 16 -> 3 and 32 -> 1), the forward's rows voxels (conv_cu.c plan sw); 4, 5 and 6 taps
       at stride 2, the data gradient's phases of 2 and 3 (lower.c str_taps) */
    int bad = 0;
    setenv("NWC_WINO", "0", 1);   /* (the direct conv: Winograd has its own tests) */
    static const unsigned char f32[] = {1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0};   /* (f32's shapes in the trimmed set) */
    for (int p = 0; p < 2; p++)
        for (size_t i = 0; i < sizeof c / sizeof *c; i++)
            if (!p || f32[i] || test_full())
            bad |= dcase(p ? "f32" : "bf16", 1e-5, c[i][0], c[i][1], c[i][2], c[i][3], c[i][4], c[i][5], c[i][6], c[i][7], c[i][8]);
    unsetenv("NWC_WINO");
    return bad;
}
static int test_conv_direct(void)   /* (NWC_DCONV_ANY, set by have_gpu, ends with the test) */
{
    const int r = conv_direct_body();
    unsetenv("NWC_DCONV_ANY");
    return r;
}
NWC_TEST(conv_direct);
/* a net's first conv on bytes: a volume folded to 8 channels, normed by two scalars, and beside it where there is anything - 16
   channels of which each byte is two, staged a position at a time (conv_cu.c fst_pos); odd channel counts, no pads; weight gradients
   of more blocks than run at once */
static int test_conv_bytes(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    static const int c[][6] = {{1, 8, 20, 18, 22, 1}, {2, 16, 10, 24, 14, 1}, {1, 8, 48, 64, 64, 1}, {1, 5, 16, 14, 18, 0}};   /* N, Co, the volume, whether both halves */
    int bad = 0;
    setenv("NWC_WINO", "0", 1), setenv("NWC_GEMM", "bf16", 1);
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) {
        const int64_t N = c[i][0], Co = c[i][1], D = c[i][2], H = c[i][3], W = c[i][4], Ci = c[i][5] ? 16 : 11, nx = N * D * H * W, ny = N * Co * D * H * W / 8, nw = Co * Ci * 27;
        uint8_t *u = malloc((size_t)nx);
        float *w = malloc(4 * (size_t)nw), *r = malloc(4 * (size_t)ny), *o[2];
        for (int64_t j = 0; j < nx; j++) u[j] = (uint8_t)(j * 2654435761u >> 9 & 15);   /* (small whole numbers: every sum exact) */
        for (int64_t j = 0; j < nw; j++) w[j] = wgrid(j, 3);
        for (int64_t j = 0; j < ny; j++) r[j] = wgrid(j, 5);
        for (int pass = 0; pass < 2; pass++) {
            o[pass] = malloc(4 * (size_t)(ny + nw));
            nwc_set_backend(pass ? BK_GPU : BK_REF);
            nt Wt = nt_param("w", 5, (int64_t[]){Co, Ci, 3, 3, 3}), g;
            nt_param_set(Wt, w);
            nt_step_begin();
            nt m = nt_input(NT_F32, 1, (int64_t[]){2}, (float[]){3, .5f}), v = nt_cast(nt_pixel_unshuffle(nt_input(NT_U8, 5, (int64_t[]){N, 1, D, H, W}, u), (int[]){2, 2, 2}), NT_F32);
            nt fg = nt_cast(nt_gt(v, nt_const(0)), NT_F32), one[5];
            for (int d = 0; d < 2; d++) one[d] = nt_reshape(nt_slice(m, (int64_t[]){d}, (int64_t[]){d + 1}), 5, (int64_t[]){1, 1, 1, 1, 1});
            nt x = nt_concat(2, (nt[]){nt_mul(nt_mul(nt_sub(v, one[0]), one[1]), fg), fg}, 1);
            if (Ci < 16) x = nt_slice(x, (int64_t[]){0, 3, 0, 0, 0}, (int64_t[]){N, 3 + Ci, D / 2, H / 2, W / 2});
            nt y = nt_conv(x, Wt, (int[]){1, 1, 1}, (int[]){1, 1, 1}, nullptr, 1);
            nt_grad(nt_sum_all(nt_mul(y, nt_input(NT_F32, 5, (int64_t[]){N, Co, D / 2, H / 2, W / 2}, r))), 1, (nt[]){Wt}, &g);
            nt_out(y, o[pass]), nt_out(g, o[pass] + ny);
            nt_step_end(), nt_free_all();
        }
        double e[2] = {0}, s[2] = {0};
        for (int64_t j = 0; j < ny + nw; j++) {
            const int t = j >= ny;
            const double d = fabs((double)o[0][j] - o[1][j]);
            s[t] = fmax(s[t], fabs((double)o[0][j])), e[t] = fp_le(d, e[t]) ? e[t] : d;
        }
        const int ok = fp_le(e[0], 1e-5 * s[0]) && fp_le(e[1], 1e-5 * s[1]) && s[0] > 0 && s[1] > 0;
        printf("  bytes N%d %d -> %d %dx%dx%d: fwd %.1e wgrad %.1e%s\n", (int)N, (int)Ci, (int)Co, (int)D / 2, (int)H / 2, (int)W / 2, e[0] / s[0], e[1] / s[1], ok ? "" : " FAIL");
        bad |= !ok;
        free(u), free(w), free(r), free(o[0]), free(o[1]);
    }
    unsetenv("NWC_WINO"), unsetenv("NWC_GEMM"), unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST_F(conv_bytes, NWC_T_PLAIN);   /* (it sets NWC_GEMM itself; NWC_ACT's formats do not hold these values) */
/* the tuner's variants (conv_cu.c plan: tiles, warps, channel chunks, two-stage rings, launch bounds, staging batches, voxel
   chunks), forced with NWC_DCV on every conv of a case (a variant that does not fit a kernel leaves it at its default), in bf16,
   f32 and with e4m3 inputs on the block-scaled mma; each against the reference as conv_direct */
const char *mcuda_backend(void);
static int conv_variants_body(int a)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU (the emulator would take minutes)\n"), NWC_SKIP;
    static const char *const vb[] = {"2,0,0,2,2",       "8,1,16,2,1,0,0,2", "4,4,64,1,1,4,0,4", "1,1,1,2,1,1,0,1",
                                     "2,2,32,2,2,8,32,16", "4,1,4,2,1,8,16,1",  "0,0,0,0,3,0,0,8"};
    static const char *const vf[] = {"1,0,4,2,1,4,0,1", "4,0,16,1,1,8,0,8", "2,0,8,2,2,2,0,2"};
    static const int c[][9] = {{1, 32, 64, 6, 9, 17, 3, 1, 1}, {2, 16, 16, 5, 6, 7, 1, 0, 1}, {1, 64, 48, 9, 10, 11, 3, 1, 1},
                               {1, 32, 64, 9, 10, 11, 3, 1, 2}, {1, 80, 48, 6, 9, 10, 3, 1, 1}};   /* (80: a last chunk of 16 channels) */
    int bad = 0;
    setenv("NWC_WINO", "0", 1);
    {   /* (a: bf16, f32, fp8; three tests, run side by side by nwc test -j) */
        if (a == 2) setenv("NWC_ACT", "fp8", 1);
        const char *const *v = a == 1 ? vf : vb;
        const int nv = a == 1 ? (int)(sizeof vf / sizeof *vf) : (int)(sizeof vb / sizeof *vb);
        for (int i = 0; i < nv; i++) {
            setenv("NWC_DCV", v[i], 1);
            printf("  [%s]%s\n", v[i], a == 2 ? " fp8" : "");
            for (size_t j = 0; j < sizeof c / sizeof *c; j++)
                if (j == 1 || j == 3 || j == 4 || test_full())   /* (1^3 batch 2, stride 2, the 16-channel tail; test_full) */
                    bad |= dcase(a == 1 ? "f32" : "bf16", a == 2 ? 2e-2 : 1e-5, c[j][0], c[j][1], c[j][2], c[j][3], c[j][4], c[j][5], c[j][6], c[j][7], c[j][8]);
        }
    }
    unsetenv("NWC_DCV"), unsetenv("NWC_ACT"), unsetenv("NWC_WINO");
    return bad;
}
static int conv_variants_a(int a)   /* (NWC_DCONV_ANY, set by have_gpu, ends with the test) */
{
    const int r = conv_variants_body(a);
    unsetenv("NWC_DCONV_ANY");
    return r;
}
static int test_conv_variants(void) { return conv_variants_a(0); }
NWC_TEST(conv_variants);
static int test_conv_variants_f32(void) { return conv_variants_a(1); }
NWC_TEST(conv_variants_f32);
static int test_conv_variants_fp8(void) { return conv_variants_a(2); }
NWC_TEST_F(conv_variants_fp8, NWC_T_PLAIN);   /* (it sets NWC_GEMM / NWC_ACT itself) */
/* the candidates the conv tuner could pick (from the whole product of its parameters' values, one per plan signature:
   16 of each conv's ~1000 spread over it, the gates' cost: 64 took 13 s of each mode's run; NWC_CONV_CANDS=64 or =all, every one,
   ~2.5 min a conv, by hand) for the forward, data gradient and
   weight gradient convs of a few cases, in bf16, f32 and with e4m3 inputs, compiled (jit.c nwc_conv_cands_cc; mcc's error
   fails the test, naming the source); the default ones run against the reference as conv_direct */
static int conv_cands_body(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    static const int c[][9] = {{1, 32, 64, 6, 9, 17, 3, 1, 1}, {2, 16, 16, 5, 6, 7, 1, 0, 1}, {1, 32, 64, 9, 10, 11, 3, 1, 2}};
    int bad = 0;
    if (!getenv("NWC_CONV_CANDS")) setenv("NWC_CONV_CANDS", "16", 1);
    for (int a = 0; a < 3; a++) {
        if (a == 2) setenv("NWC_ACT", "fp8", 1);
        for (size_t j = 0; j < sizeof c / sizeof *c; j++) {
            const int n0 = nwc_conv_cands_done;
            bad |= dcase(a == 1 ? "f32" : "bf16", a == 2 ? 2e-2 : 1e-5, c[j][0], c[j][1], c[j][2], c[j][3], c[j][4], c[j][5], c[j][6], c[j][7], c[j][8]);
            printf("    %d candidates compiled\n", nwc_conv_cands_done - n0);
            bad |= nwc_conv_cands_done == n0;
        }
    }
    unsetenv("NWC_CONV_CANDS"), unsetenv("NWC_ACT");
    return bad;
}
static int test_conv_cands(void)   /* (NWC_DCONV_ANY, set by have_gpu, ends with the test) */
{
    const int r = conv_cands_body();
    unsetenv("NWC_DCONV_ANY");
    return r;
}
NWC_TEST_F(conv_cands, NWC_T_PLAIN);   /* (it sets NWC_GEMM / NWC_ACT itself) */
/* a conv3, instance norm and LeakyReLU, then a conv3 (megadv's cbl twice), trained with bf16 stores: the first conv's weight
   gradient reads the LeakyReLU's backward, its gradient and its input both channels-last bf16, staged with a vector load of
   8 channels each (conv_cu.c wg_vec_loads, several loads), not scalar loads; the same gradients as NWC_WG_VEC=0 */
static void wgv_run(float *out, int64_t nw)
{
    enum { C = 16, D = 12 };
    static float x[C * D * D * D], r[C * D * D * D];
    for (int i = 0; i < C * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011), r[i] = (float)cos(i * 0.13);
    nt W[2];
    for (int i = 0; i < 2; i++) {
        char nm[4] = {'w', (char)('0' + i), 0};
        W[i] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3}), nt_init_he(W[i], C * 27, 7 + i);
    }
    const int pad[3] = {1, 1, 1};
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, x), R = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, r);
    nt y = X;
    for (int i = 0; i < 2; i++) {
        y = nt_group_norm(nt_conv(y, W[i], nullptr, pad, nullptr, 1), C, nullptr, nullptr, 1e-5);
        y = nt_max(y, nt_muls(y, 0.01));
    }
    nt g[2];
    nt_grad(nt_sum_all(nt_mul(y, R)), 2, W, g);
    nt_out(g[0], out), nt_out(g[1], out + nw);
    nt_step_end();
    nt_free_all();
}
static int test_conv_wgvec(void)
{
    if (!have_gpu()) return unsetenv("NWC_DCONV_ANY"), printf("  no GPU\n"), NWC_SKIP;
    enum { NW = 16 * 16 * 27 };
    static float a[2 * NW], b[2 * NW];
    nwc_set_backend(BK_GPU);
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_ACT", "bf16", 1), setenv("NWC_STORE_BF16", "0.000001", 1);
    setenv("NWC_WG_VEC", "0", 1);
    nwc_jit_reset();
    wgv_run(a, NW);
    unsetenv("NWC_WG_VEC");
    nwc_jit_reset();
    const int m0 = nwc_wgvec_multi;
    wgv_run(b, NW);
    const int nm = nwc_wgvec_multi - m0;
    nwc_jit_reset();
    unsetenv("NWC_GEMM"), unsetenv("NWC_ACT"), unsetenv("NWC_STORE_BF16"), unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU);
    double e = 0, mx = 0;
    for (int i = 0; i < 2 * NW; i++) mx = fmax(mx, fabs(a[i]));
    for (int i = 0; i < 2 * NW; i++) e = fmax(e, fabs(a[i] - b[i]) / mx);
    printf("  parts with several vector loads %d, max rel diff %.1e\n", nm, e);
    return !(e < 1e-3) || nm < 1;
}
NWC_TEST_F(conv_wgvec, NWC_T_PLAIN);   /* (it sets NWC_GEMM / NWC_ACT itself) */
/* the weight gradients of a small U-Net's way down (conv3, a strided conv of 4 taps, conv3, each with its norm, the first's times a mask over the voxels), whose maps lie row-major in
   bf16: their operands staged a row at a time (conv_cu.c wg_row_loads) and their products split evenly over the warps (emit_wg_bal),
   the same gradients as a word at a time over a warp a tap row */
extern _Atomic int nwc_wgrow_n, nwc_wgbal_n;
static void wgr_run(float *out)
{
    enum { D = 16 };
    static float x[2 * 24 * D * D * D];
    for (size_t i = 0; i < sizeof x / sizeof *x; i++) x[i] = (float)sin((double)i * 0.37) + 0.3f * (float)cos((double)i * 0.011);
    static const int c[3][4] = {{24, 24, 3, 1}, {24, 32, 4, 2}, {32, 32, 3, 1}};
    const int pad[3] = {1, 1, 1};
    nt W[3];
    for (int i = 0; i < 3; i++) {
        char nm[4] = {'r', (char)('0' + i), 0};
        W[i] = nt_param(nm, 5, (int64_t[]){c[i][1], c[i][0], c[i][2], c[i][2], c[i][2]}), nt_init_he(W[i], c[i][0] * c[i][2] * c[i][2] * c[i][2], 7 + i);
    }
    nt_step_begin();
    static float mk[2 * D * D * D];
    for (size_t i = 0; i < sizeof mk / sizeof *mk; i++) mk[i] = i % 7 ? 1 : 0.25f;
    nt y = nt_input(NT_F32, 5, (int64_t[]){2, 24, D, D, D}, x), m = nt_input(NT_F32, 5, (int64_t[]){2, 1, D, D, D}, mk);
    for (int i = 0; i < 3; i++) {
        y = nt_group_norm(nt_conv(y, W[i], (const int[]){c[i][3], c[i][3], c[i][3]}, pad, nullptr, 1), 8, nullptr, nullptr, 1e-5);
        if (!i) y = nt_mul(y, m);
        y = nt_max(y, nt_muls(y, 0.01));
    }
    nt g[3];
    nt_grad(nt_sum_all(nt_mul(y, nt_sin(nt_muls(nt_reshape(nt_arange(nt_numel(y)), 5, y->shape), 0.13)))), 3, W, g);
    for (int i = 0; i < 3; i++) nt_out(g[i], out), out += nt_numel(W[i]);
    nt_step_end();
    nt_free_all();
}
static int test_conv_wg_rows(void)
{
    if (!have_gpu()) return unsetenv("NWC_DCONV_ANY"), printf("  no GPU\n"), NWC_SKIP;
    enum { N0 = 24 * 24 * 27, N1 = N0 + 32 * 24 * 64, N2 = N1 + 32 * 32 * 27 };
    static float a[N2], b[N2];
    nwc_set_backend(BK_GPU);
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_STORE_BF16", "0.000001", 1);
    setenv("NWC_WG_ROW", "0", 1), setenv("NWC_WG_BAL", "0", 1);
    nwc_jit_reset();
    int r0 = nwc_wgrow_n, b0 = nwc_wgbal_n;
    wgr_run(a);
    const int old = nwc_wgrow_n == r0 && nwc_wgbal_n == b0;   /* (the reference in the old forms) */
    unsetenv("NWC_WG_ROW"), unsetenv("NWC_WG_BAL");
    nwc_jit_reset();
    r0 = nwc_wgrow_n, b0 = nwc_wgbal_n;
    wgr_run(b);
    const int nr = nwc_wgrow_n - r0, nb = nwc_wgbal_n - b0;
    nwc_jit_reset();
    unsetenv("NWC_GEMM"), unsetenv("NWC_STORE_BF16"), unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU);
    const int at[4] = {0, N0, N1, N2};
    int bad = nr < 1 || nb < 1 || !old;
    printf("  row elements %d, balanced kernels %d, max rel diff", nr, nb);
    for (int j = 0; j < 3; j++) {
        double e = 0, mx = 0;
        for (int i = at[j]; i < at[j + 1]; i++) mx = fmax(mx, fabs(a[i])), e = fmax(e, fabs(a[i] - b[i]));
        printf(" %.1e", e / mx), bad |= !(e < 1e-3 * mx) || !(mx > 0);
    }
    printf("\n");
    return bad;
}
NWC_TEST_F(conv_wg_rows, NWC_T_PLAIN);   /* (it sets NWC_GEMM itself) */
/* a 1^3 conv's gradients to few channels against the reference, its weight gradient by each of the three routes (lower.c
   wg_tiny, wg1_direct): the default (one output a reduction, more the GEMM), NWC_TINY_GEMM=0 the reduction, NWC_WG1_DIRECT=1 */
static int test_conv_wg1(void)
{
    if (!have_gpu()) return unsetenv("NWC_DCONV_ANY"), printf("  no GPU\n"), NWC_SKIP;
    static const int c[][2] = {{16, 1}, {8, 2}, {32, 5}, {16, 12}, {32, 8}};
    const char *env[3] = {"NWC_NONE", "NWC_TINY_GEMM", "NWC_WG1_DIRECT"}, *val[3] = {"0", "0", "1"};
    int bad = 0;
    for (int r = 0; r < 3; r++) {
        setenv(env[r], val[r], 1);
        nwc_jit_reset();
        for (size_t i = 0; i < sizeof c / sizeof *c; i++)
            bad |= dcase("bf16", 2e-3, 1, c[i][0], c[i][1], 9, 14, 17, 1, 0, 1);
        unsetenv(env[r]);
    }
    nwc_jit_reset();
    unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST(conv_wg1);
/* the weight gradient of maps 2, 3, 5 and 6 planes deep, in tiles of 1 or 2 planes (conv_cu.c plan) and of 4 (NWC_WG_TZ), against the reference */
static int test_conv_wg_shallow(void)
{
    if (!have_gpu()) return unsetenv("NWC_DCONV_ANY"), printf("  no GPU\n"), NWC_SKIP;
    static const int c[][6] = {{2, 16, 16, 3, 12, 14}, {2, 32, 32, 6, 16, 16}, {1, 24, 24, 3, 16, 18}, {2, 64, 32, 5, 9, 16}, {3, 32, 64, 2, 16, 12},
                               {2, 128, 64, 6, 16, 16}, {1, 48, 96, 3, 8, 8}};
    int bad = 0;
    for (int r = 0; r < 2; r++) {
        if (r) setenv("NWC_WG_TZ", "4", 1);
        nwc_jit_reset();
        for (size_t i = 0; i < sizeof c / sizeof *c; i++)
            bad |= dcase("bf16", 2e-3, c[i][0], c[i][1], c[i][2], c[i][3], c[i][4], c[i][5], 3, 1, 1);
    }
    unsetenv("NWC_WG_TZ");
    nwc_jit_reset();
    unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST(conv_wg_shallow);
/* conv, group norm, ReLU and residual blocks trained with every activation e4m3 (mega's fp8 line, NWC_PREC_SET "* 8.8.8") and
   with bf16 output stores on top (NWC_STORE_BF16, as mega ft runs): the gradients near each other. (The epilogue storing both
   a bf16 output and a further e4m3 copy of its map - conv_cu.c fwd_store_q twice, which redeclared cw and took the bf16 store's
   expression again - came from wsmb's 192^3 up-res data gradients; this graph exercises the two stores' paths, not that one) */
static void q2_run(float *out, int64_t nw)
{
    enum { C = 16, D = 12 };
    static float x[C * D * D * D], r[C * D * D * D];
    for (int i = 0; i < C * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011), r[i] = (float)cos(i * 0.13);
    nt W[2], G[2], B[2];
    for (int i = 0; i < 2; i++) {
        char nm[4] = {'v', (char)('0' + i), 0};
        W[i] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3}), nt_init_he(W[i], C * 27, 3 + i);
        nm[0] = 'g', G[i] = nt_param(nm, 1, (int64_t[]){C}), nt_init_uniform(G[i], 0.8, 1.2, 5 + i);
        nm[0] = 'b', B[i] = nt_param(nm, 1, (int64_t[]){C}), nt_init_uniform(B[i], -0.1, 0.1, 7 + i);
    }
    const int pad[3] = {1, 1, 1};
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, x), R = nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, r);
    nt y = X;
    for (int i = 0; i < 2; i++)   /* (conv, group norm (affine), ReLU, a residual: the data gradient's epilogue map has a stored fp8 copy) */
        y = nt_add(nt_relu(nt_group_norm(nt_conv(y, W[i], nullptr, pad, nullptr, 1), 4, G[i], B[i], 1e-5)), y);
    nt g[2];
    nt_grad(nt_sum_all(nt_mul(y, R)), 2, W, g);
    nt_out(g[0], out), nt_out(g[1], out + nw);
    nt_step_end();
    nt_free_all();
}
static int test_conv_q2bf16(void)
{
    if (!have_gpu()) return unsetenv("NWC_DCONV_ANY"), printf("  no GPU\n"), NWC_SKIP;
    enum { NW = 16 * 16 * 27 };
    static float a[2 * NW], b[2 * NW];
    nwc_set_backend(BK_GPU);
    char sf[] = "/tmp/nwc-q2-XXXXXX";   /* (every activation e4m3: mega's fp8 training line) */
    const int fd = mkstemp(sf);
    if (fd < 0 || write(fd, "* 8.8.8\n", 8) != 8) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1);
    nwc_jit_reset();
    q2_run(a, NW);
    setenv("NWC_STORE_BF16", "0.000001", 1);
    nwc_jit_reset();
    q2_run(b, NW);
    nwc_jit_reset();
    unlink(sf);
    unsetenv("NWC_GEMM"), unsetenv("NWC_PREC_SET"), setenv("NWC_PREC", "f32", 1), unsetenv("NWC_STORE_BF16"), unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU);
    double e = 0, mx = 0;
    for (int i = 0; i < 2 * NW; i++) mx = fmax(mx, fabs(a[i]));
    for (int i = 0; i < 2 * NW; i++) e = fmax(e, fabs(a[i] - b[i]) / mx);
    printf("  max rel diff with NWC_STORE_BF16 %.1e\n", e);
    return !(e < 5e-2);
}
NWC_TEST_F(conv_q2bf16, NWC_T_PLAIN);   /* (it sets NWC_GEMM / NWC_ACT itself) */
/* the forward epilogue with what is known of its tiles and blocks (NWC_EPI_WHOLE: no bounds tests that always hold, a norm's
   scale and shift loaded once a channel, the flush one instruction) against the plain code, the same bytes. Two convs with a channel
   LayerNorm (its sums in the epilogue: vn) or a group norm, scale, shift and ReLU between them, or the scale, shift and ReLU alone,
   the first one's output e4m3 or e2m1; C out not a multiple of 32 too (its padding channels 0), extents that are and are not
   multiples of the tile, large enough for the norm to be the epilogue's with its stored format */
static void epi_run(float *out, int C, int D, int ln)
{
    static float x[64 * 32 * 32 * 32];
    for (int i = 0; i < C * D * D * D; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    nt W[2];
    for (int i = 0; i < 2; i++) {
        const char nm[4] = {'e', (char)('0' + i), 0};
        W[i] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3}), nt_init_he(W[i], C * 27, 3 + i);
    }
    nt G = nt_param("eg", 1, (int64_t[]){C}), B = nt_param("eb", 1, (int64_t[]){C});
    nt_init_uniform(G, 0.8, 1.2, 5), nt_init_uniform(B, -0.1, 0.1, 6);
    const int pad[3] = {1, 1, 1};
    nt_step_begin();
    nt y = nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, C, D, D, D}, x), W[0], nullptr, pad, nullptr, 1);
    if (ln) {
        nt c = nt_sub(y, nt_mean(y, 2, 1));
        if (ln == 1) y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 2, 1), 1e-5)));
        y = nt_add(nt_mul(y, nt_reshape(G, 5, (int64_t[]){1, C, 1, 1, 1})), nt_reshape(B, 5, (int64_t[]){1, C, 1, 1, 1}));
    } else y = nt_group_norm(y, C / 8, G, B, 1e-5);
    nt_out(nt_conv(nt_relu(y), W[1], nullptr, pad, nullptr, 1), out);
    nt_step_end();
    nt_free_all();
}
static int test_conv_epi_whole(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    enum { NM = 64 * 32 * 32 * 32 };
    static float a[NM], b[NM];
    int bad = 0;
    nwc_set_backend(BK_GPU);
    setenv("NWC_GEMM", "bf16", 1);
    for (int m = 0; m < 24; m++) {
        const int c = m / 6, ln = m / 2 % 3, C = c == 3 ? 48 : c == 2 ? 64 : 32, D = c == 0 ? 29 : c == 1 ? 32 : c == 2 ? 16 : 11, n = C * D * D * D;
        setenv("NWC_ACT", m & 1 ? "mx4" : "fp8", 1);
        setenv("NWC_EPI_WHOLE", "0", 1), nwc_jit_reset(), epi_run(a, C, D, ln);
        unsetenv("NWC_EPI_WHOLE"), nwc_jit_reset(), epi_run(b, C, D, ln);
        int d = 0, nz = 0;
        for (int i = 0; i < n; i++) d += memcmp(a + i, b + i, 4) != 0, nz += a[i] != 0;
        const int f = d || nz < n / 2;
        printf("  %s %s, %d channels, %d^3: %d of %d values differ%s\n", m & 1 ? "mx4" : "fp8", ln == 2 ? "scale and shift" : ln ? "channel norm" : "group norm", C, D, d, n, f ? " FAIL" : "");
        bad |= f;
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_ACT"), unsetenv("NWC_DCONV_ANY");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST_F(conv_epi_whole, NWC_T_PLAIN);   /* (it sets NWC_GEMM / NWC_ACT itself) */
/* Winograd F(2,3) (conv_cu.c emit_fwd_wino): the forward conv and data gradient of 3^3 convs against the reference as
   conv_direct, at bf16's tolerance (U and V rounded to bf16), under each of its variants (NWC_DCV, [8] = 2) */
static int test_conv_wino(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU (the emulator would take minutes)\n"), NWC_SKIP;
    static const char *const v[] = {"0,0,0,0,0,0,0,0,2", "4,0,16,0,0,0,0,0,2", "2,0,32,0,0,0,0,0,2", "4,1,16,0,1,4,16,0,2",
                                    "2,2,32,0,1,8,32,4,2", "2,4,16,0,0,4,64,0,2"};
    static const int c[][8] = {{2, 3, 16, 9, 11, 10, 3, 1}, {1, 16, 32, 7, 13, 9, 3, 1}, {1, 32, 64, 6, 9, 17, 3, 1},
                               {1, 64, 16, 5, 8, 8, 3, 1},  {1, 64, 48, 9, 10, 11, 3, 1}, {1, 32, 32, 4, 5, 6, 3, 2}, {1, 16, 3, 10, 9, 8, 3, 0}};
    int bad = 0;
    setenv("NWC_SEARCH", "0", 1);   /* (the search could take SC_DIRECT) */
    for (size_t i = 0; i < sizeof v / sizeof *v; i++) {
        setenv("NWC_DCV", v[i], 1);
        printf("  [%s]\n", v[i]);
        for (size_t j = 0; j < sizeof c / sizeof *c; j++) bad |= dcase("bf16", 1e-2, c[j][0], c[j][1], c[j][2], c[j][3], c[j][4], c[j][5], c[j][6], c[j][7], 1);
    }
    unsetenv("NWC_DCV"), unsetenv("NWC_SEARCH"), unsetenv("NWC_DCONV_ANY");   /* (set by have_gpu) */
    return bad;
}
NWC_TEST(conv_wino);

/* flat convs of many channels, 3^2 and 1^2 (conv_cu.c plan, NWC_CONV_FLAT): each with a group norm and an activation after it,
   and one in front, against the plan before it (the same sums, the same bits) and the reference */
extern int nwc_conv_flat_n;
static int test_conv_flat(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU\n"), NWC_SKIP;
    static const int cs[][6] = {{1, 128, 64, 24, 24, 3}, {1, 160, 96, 20, 33, 3}, {2, 256, 320, 9, 16, 3}, {1, 384, 160, 24, 24, 3}, {2, 640, 256, 17, 24, 1}, {1, 1152, 384, 12, 12, 1}};
    int bad = 0;
    setenv("NWC_GEMM", "bf16", 1);
    for (size_t j = 0; j < sizeof cs / sizeof *cs; j++) {
        const int64_t N = cs[j][0], Ci = cs[j][1], Co = cs[j][2], H = cs[j][3], Wd = cs[j][4], xs[5] = {N, Ci, 1, H, Wd}, ws[5] = {Co, Ci, 1, cs[j][5], cs[j][5]};
        const int P = cs[j][5] / 2;
        const int64_t nx = N * Ci * H * Wd, ny = N * Co * H * Wd;
        float *x = malloc(sizeof *x * (size_t)nx), *o[3];
        for (int64_t i = 0; i < nx; i++) x[i] = (float)(i * 37 % 17 - 8) / 8;
        int used[3];
        for (int p = 0; p < 3; p++) {
            o[p] = malloc(sizeof(float) * (size_t)ny);
            nwc_set_backend(p ? BK_GPU : BK_REF), nwc_jit_reset();
            if (p == 1) setenv("NWC_CONV_FLAT", "0", 1);
            else unsetenv("NWC_CONV_FLAT");
            nwc_conv_flat_n = 0;
            nt W = nt_param("w", 5, ws);
            nt_init_he(W, ws[3] * ws[4] * Ci, 5);
            nt_step_begin();
            nt y = nt_conv(nt_relu(nt_input(NT_F32, 5, xs, x)), W, (int[]){1, 1, 1}, (int[]){0, P, P}, nullptr, 1);
            nt_out(nt_relu(nt_group_norm(y, (int)Co, nullptr, nullptr, 1e-5)), o[p]);
            nt_step_end();
            nt_free_all();
            used[p] = nwc_conv_flat_n;
        }
        double mx = 0, e0 = 0, e1 = 0;
        for (int64_t i = 0; i < ny; i++) mx = fmax(mx, fabs(o[0][i])), e0 = fmax(e0, fabs((double)o[2][i] - o[0][i])), e1 = fmax(e1, fabs((double)o[2][i] - o[1][i]));
        const int ok = e0 <= 1e-2 * mx && e1 <= 1e-6 * mx && !used[1] && used[2];
        printf("  N%d %d -> %d at %d x %d, k%d: off the reference %.1e, off the plan before %.1e%s%s\n", (int)N, (int)Ci, (int)Co, (int)H, (int)Wd, cs[j][5], e0 / mx, e1 / mx, used[2] ? "" : " NOT PLANNED SO", ok ? "" : " FAIL");
        bad |= !ok;
        free(x), free(o[0]), free(o[1]), free(o[2]);
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_CONV_FLAT"), unsetenv("NWC_DCONV_ANY");
    nwc_set_backend(BK_CPU), nwc_jit_reset();
    return bad;
}
NWC_TEST_F(conv_flat, NWC_T_QUICK | NWC_T_PLAIN);
/* Winograd convs with what its epilogue writes besides f32 sums (conv_cu.c wino_out): bf16 outputs (NWC_STORE_BF16) and the map
   after the conv (find_epis), row-major and channels-last, odd and even widths: an inference graph of residual blocks against
   the reference */
extern _Atomic int nwc_wino_outs;
static void wout_run(float *o, int W, int res, int C, int steps)
{
    enum { D = 6, H = 10 };
    static float x[2 * 64 * D * H * 16];
    const int64_t n = 2ll * C * D * H * W;
    for (int64_t i = 0; i < n; i++) x[i] = (float)sin((double)i * 0.37) + 0.3f * (float)cos((double)i * 0.011);
    nt w[3], g[2], b[2];
    for (int i = 0; i < 3; i++) {
        const char nm[3] = {'v', (char)('0' + i), 0}, ng[3] = {'g', (char)('0' + i), 0}, nb[3] = {'b', (char)('0' + i), 0};
        w[i] = nt_param(nm, 5, (int64_t[]){C, C, 3, 3, 3}), nt_init_he(w[i], C * 27, 3 + (uint64_t)i);
        if (i < 2) g[i] = nt_param(ng, 1, (int64_t[]){C}), nt_init_uniform(g[i], 0.8, 1.2, 5 + (uint64_t)i), b[i] = nt_param(nb, 1, (int64_t[]){C}), nt_init_uniform(b[i], -0.1, 0.1, 7 + (uint64_t)i);
    }
    const int pad[3] = {1, 1, 1};
    for (int s = 0; s < steps; s++) {   /* (the second with the weights packed by the first) */
        nt_step_begin();
        nt y = nt_conv(nt_input(NT_F32, 5, (int64_t[]){2, C, D, H, W}, x), w[0], nullptr, pad, nullptr, 1);
        for (int i = 0; i < 2; i++) {
            nt z = nt_conv(nt_silu(nt_group_norm(y, 4, g[i], b[i], 1e-5)), w[i + 1], nullptr, pad, nullptr, 1);
            y = res ? nt_add(z, y) : nt_silu(nt_muls(z, 0.9));
        }
        nt_out(y, o);
        nt_step_end();
    }
    nt_free_all();
}
static int test_conv_wino_out(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return unsetenv("NWC_DCONV_ANY"), printf("  no GPU (the emulator would take minutes)\n"), NWC_SKIP;
    static float r[2 * 64 * 6 * 10 * 16], a[2 * 64 * 6 * 10 * 16];
    static const char *const m[4][2] = {{nullptr, nullptr}, {"0.000001", nullptr}, {nullptr, "1"}, {"0.000001", "1"}};
    int bad = 0;
    setenv("NWC_SEARCH", "0", 1);
    for (int c = 0; c < 4; c++) {
        const int W = c & 1 ? 15 : 16;
        const int64_t n = 2ll * 64 * 6 * 10 * W;
        nwc_set_backend(BK_REF);
        wout_run(r, W, c >> 1, 64, 1);
        nwc_set_backend(BK_GPU);
        setenv("NWC_GEMM", "bf16", 1);
        for (int j = 0; j < 4; j++) {
            if (m[j][0]) setenv("NWC_STORE_BF16", m[j][0], 1);
            if (m[j][1]) setenv("NWC_EPI_ALL", m[j][1], 1);
            nwc_jit_reset();
            const int o0 = nwc_wino_outs;
            wout_run(a, W, c >> 1, 64, 1);
            double e = 0, mx = 0;
            for (int64_t i = 0; i < n; i++) e = fmax(e, fabs(a[i] - r[i])), mx = fmax(mx, fabs(r[i]));
            const int f = !(e / mx < 2e-2) || (j && nwc_wino_outs == o0);
            printf("  width %d%s, store %s, epilogue maps %s: %d such kernels, max rel diff %.1e%s\n", W, c >> 1 ? ", residual" : "", m[j][0] ? "bf16" : "f32", m[j][1] ? "all" : "default",
                   nwc_wino_outs - o0, e / mx, f ? " FAIL" : "");
            bad |= f;
            unsetenv("NWC_STORE_BF16"), unsetenv("NWC_EPI_ALL");
        }
        unsetenv("NWC_GEMM");
    }
    unsetenv("NWC_SEARCH"), unsetenv("NWC_DCONV_ANY");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST_F(conv_wino_out, NWC_T_PLAIN);   /* (it sets NWC_GEMM / NWC_STORE_BF16 itself) */
/* The residual blocks above as an inference program keeps them small (Studio's): a group norm's statistics of a map its conv's
   epilogue computes added up there (lower.c stat_epi), the maps an MX writer reads channels-last (lower.c cl_qst; 48 channels: a
   block half full), the weights packed once and the sums zeroed apart (lower.c pack_split). bf16, with e4m3 and e2m1 inputs, odd and
   even widths, maps stored f32 and bf16, two steps: against the reference, against the statistics as kernels of their own, and
   bit for bit against each of the other two off */
static int test_conv_infer_maps(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return unsetenv("NWC_DCONV_ANY"), printf("  no GPU (the emulator would take minutes)\n"), NWC_SKIP;
    static float r[2 * 64 * 6 * 10 * 16], a[4][2 * 64 * 6 * 10 * 16];
    static const char *const off[4] = {"NWC_NONE", "NWC_STAT_EPI", "NWC_CL_QST", "NWC_PACK_SPLIT"};
    char sf[] = "/tmp/nwc-eps-XXXXXX";
    const int fd = mkstemp(sf);
    if (fd < 0) return printf("  FAIL: temp file\n"), 1;
    close(fd);
    int bad = 0;
    setenv("NWC_SEARCH", "0", 1), setenv("NWC_EPI_ALL", "1", 1), setenv("NWC_GNFUSE_MX", "1", 1), setenv("NWC_SQ", "0", 1);
    for (int c = 0; c < 36; c++) {
        static const int Cs[3] = {32, 48, 64};
        const int W = c & 1 ? 15 : 16, C = Cs[c / 2 % 3], s16 = c / 6 & 1, q = c / 12;
        const char *const ln = q == 2 ? "* 4.4.4\n" : "* 8.8.8\n";
        if (q && !nwc_gpu_has(GPU_MXMMA)) continue;
        FILE *const F = fopen(sf, "w");
        if (!F || fputs(ln, F) < 0 || fclose(F)) return printf("  FAIL: temp file\n"), 1;
        const int64_t n = 2ll * C * 6 * 10 * W;
        nwc_set_backend(BK_REF);
        wout_run(r, W, 1, C, 1);
        nwc_set_backend(BK_GPU);
        setenv("NWC_GEMM", "bf16", 1);
        if (s16) setenv("NWC_STORE_BF16", "0.000001", 1);
        if (q) setenv("NWC_PREC", "auto", 1), setenv("NWC_PREC_SET", sf, 1);
        int nk[4];
        double d[4] = {0}, e = 0, mx = 0;
        for (int j = 0; j < 4; j++) {
            setenv(off[j], "0", 1);
            if (j == 1) setenv("NWC_PACK_SPLIT", "0", 1);   /* (as the last: the kernels of the statistics alone more) */
            nwc_jit_reset();
            wout_run(a[j], W, 1, C, 2);
            nk[j] = nt_mem_last().kernels;
            unsetenv(off[j]), unsetenv("NWC_PACK_SPLIT");
            for (int64_t i = 0; i < n; i++) d[j] = fmax(d[j], fabs(a[j][i] - a[0][i]));
        }
        for (int64_t i = 0; i < n; i++) e = fmax(e, fabs(a[0][i] - r[i])), mx = fmax(mx, fabs(r[i]));
        const double tol = q == 2 ? 2.5e-1 : q ? 1.2e-1 : 2e-2;
        const int f = !(e / mx < tol) || !(d[1] / mx < tol / 4) || d[2] != 0 || d[3] != 0 || nk[1] <= nk[3];
        printf("  %d channels, width %d, %s, store %s: %d kernels (%d %d %d with one off), max rel diff to the reference %.1e, to statistics apart %.1e, row-major %.1e, packed every step %.1e%s\n",
               C, W, q == 2 ? "e2m1" : q ? "e4m3" : "bf16", s16 ? "bf16" : "f32", nk[0], nk[1], nk[2], nk[3], e / mx, d[1] / mx, d[2] / mx, d[3] / mx, f ? " FAIL" : "");
        bad |= f;
        unsetenv("NWC_STORE_BF16"), unsetenv("NWC_PREC_SET"), unsetenv("NWC_GEMM"), setenv("NWC_PREC", "f32", 1);
    }
    unlink(sf);
    unsetenv("NWC_SEARCH"), unsetenv("NWC_DCONV_ANY"), unsetenv("NWC_EPI_ALL"), unsetenv("NWC_GNFUSE_MX"), unsetenv("NWC_SQ");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST_F(conv_infer_maps, NWC_T_PLAIN);   /* (it sets the formats itself) */
/* a residual sum only a group norm reads (lower.c gn_src: the norm before a U-Net's last conv): stored by its conv's epilogue with the
   statistics, not evaluated by the mean, the variance and the map each: fewer kernels, the same values to rounding */
static int test_conv_gn_src(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU\n"), NWC_SKIP;
    enum { C = 48, D = 8, W = 32, N = 2, V = D * W * W };
    static float x[N * C * V], o[2][N * V];
    for (int i = 0; i < N * C * V; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    int nk[2];
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_EPI_ALL", "1", 1);
    for (int j = 0; j < 2; j++) {
        if (j) unsetenv("NWC_GN_SRC");
        else setenv("NWC_GN_SRC", "0", 1);
        nwc_jit_reset(), nwc_set_backend(BK_GPU);
        nt w1 = nt_param("w1", 5, (int64_t[]){C, C, 3, 3, 3}), w2 = nt_param("w2", 5, (int64_t[]){1, C, 1, 1, 1});
        nt g = nt_param("g", 1, (int64_t[]){C}), b = nt_param("b", 1, (int64_t[]){C});
        nt_init_he(w1, C * 27, 3), nt_init_he(w2, C, 5), nt_init_uniform(g, 0.8, 1.2, 7), nt_init_uniform(b, -0.1, 0.1, 9);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){N, C, D, W, W}, x);
        nt y = nt_add(X, nt_conv(nt_silu(X), w1, nullptr, (int[]){1, 1, 1}, nullptr, 1));
        nt_out(nt_conv(nt_silu(nt_group_norm(y, 16, g, b, 1e-5)), w2, nullptr, nullptr, nullptr, 1), o[j]);
        nt_step_end();
        nk[j] = nt_mem_last().kernels;
        nt_free_all();
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_EPI_ALL"), unsetenv("NWC_GN_SRC");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    double e = 0, mx = 0;
    for (int i = 0; i < N * V; i++) e = fmax(e, fabs(o[0][i] - o[1][i])), mx = fmax(mx, fabs(o[0][i]));
    const int f = nk[1] >= nk[0] || !(e / mx < 2e-2) || !(mx > 0.1);
    printf("  %d kernels, %d with the sum evaluated by each reader; max rel diff %.1e%s\n", nk[1], nk[0], e / mx, f ? " FAIL" : "");
    return f;
}
NWC_TEST_F(conv_gn_src, NWC_T_PLAIN);
/* 8 output channels or fewer: 16 voxels a product instead of 8 empty rows (conv_cu.c plan sw), with any epilogue - the group norm's
   statistics, a bf16 output - and quilted inputs (8, 24 channels): the same values as the plain form. So at 17 to 24 (plan sw 3: three
   products for four), strided too */
extern _Atomic int nwc_sw_turns;
static int test_conv_swap(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    enum { N = 2, D = 6, H = 9, NM = N * 24 * D * H * 16 };
    static float x[NM], o[2][NM];
    for (int i = 0; i < NM; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    int bad = 0;
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_EPI_ALL", "1", 1);
    for (int c = 0; c < 36; c++) {
        static const int cs[9][4] = {{8, 8, 3, 1}, {16, 8, 1, 1}, {24, 5, 3, 1}, {8, 1, 3, 1}, {24, 24, 3, 1}, {16, 20, 3, 1}, {8, 24, 3, 1}, {20, 17, 1, 1}, {24, 24, 3, 2}};
        const int Ci = cs[c / 4][0], Co = cs[c / 4][1], K = cs[c / 4][2], st = cs[c / 4][3], W = c & 1 ? 15 : 16, s16 = c >> 1 & 1, t0 = nwc_sw_turns;
        int n = 0;
        if (s16) setenv("NWC_STORE_BF16", "0.000001", 1);
        for (int j = 0; j < 2; j++) {
            if (j) unsetenv("NWC_CONV_SW"), unsetenv("NWC_CONV_SW24");
            else setenv("NWC_CONV_SW", "0", 1), setenv("NWC_CONV_SW24", "0", 1);
            nwc_jit_reset(), nwc_set_backend(BK_GPU);
            nt w1 = nt_param("w1", 5, (int64_t[]){Co, Ci, K, K, K}), w2 = nt_param("w2", 5, (int64_t[]){16, Co, 1, 1, 1});
            nt g = nt_param("g", 1, (int64_t[]){Co}), b = nt_param("b", 1, (int64_t[]){Co});
            nt_init_he(w1, Ci * K * K * K, 3), nt_init_he(w2, Co, 5), nt_init_uniform(g, 0.8, 1.2, 7), nt_init_uniform(b, -0.1, 0.1, 9);
            nt_step_begin();
            nt y = nt_conv(nt_input(NT_F32, 5, (int64_t[]){N, Ci, D, H, W}, x), w1, (int[]){st, st, st}, (int[]){K / 2, K / 2, K / 2}, nullptr, 1);
            n = (int)(nt_numel(y) / Co * 16);
            nt_out(nt_conv(nt_silu(nt_group_norm(y, Co, g, b, 1e-5)), w2, nullptr, nullptr, nullptr, 1), o[j]);
            nt_step_end();
            nt_free_all();
        }
        double e = 0, mx = 0;
        for (int i = 0; i < n; i++) e = fmax(e, fabs(o[0][i] - o[1][i])), mx = fmax(mx, fabs(o[0][i]));
        const int turned = nwc_sw_turns - t0, f = !(e / mx < 1e-5) || !(mx > 0.1) || !turned;
        printf("  %d -> %d, %d^3 taps, stride %d, width %d, store %s: %d turned, max rel diff to the plain form %.1e%s\n", Ci, Co, K, st, W, s16 ? "bf16" : "f32", turned, e / mx, f ? " FAIL" : "");
        bad |= f;
        unsetenv("NWC_STORE_BF16");
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_EPI_ALL"), unsetenv("NWC_CONV_SW"), unsetenv("NWC_CONV_SW24");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST_F(conv_swap, NWC_T_PLAIN);   /* (it sets NWC_GEMM itself) */
/* a U-Net's way up as a net that only reads computes it: maps read through a concat and an up-convolution's shuffle by a conv's staging
   alone are stored channels-last (lower.c cl_move), a residual sum read more than once is stored by its conv's epilogue (res_src), also
   where the sum's other operand is a conv's output too (find_epis' second walk): against the reference and against both off */
extern _Atomic int nwc_cl_moves;
static nt up_block(nt h, int C, int k)
{
    char a[8][8];
    for (int i = 0; i < 8; i++) snprintf(a[i], sizeof a[i], "%c%d", "gbwcgbwc"[i], k * 8 + i);
    nt y = h;
    for (int i = 0; i < 2; i++) {
        nt g = nt_param(a[4 * i], 1, (int64_t[]){C}), b = nt_param(a[4 * i + 1], 1, (int64_t[]){C}), w = nt_param(a[4 * i + 2], 5, (int64_t[]){C, C, 3, 3, 3}), c = nt_param(a[4 * i + 3], 1, (int64_t[]){C});
        nt_init_uniform(g, 0.8, 1.2, 7 + k), nt_init_uniform(b, -0.1, 0.1, 9 + k), nt_init_he(w, C * 27, 11 + k + i), nt_init_uniform(c, -0.1, 0.1, 13 + k + i);
        y = nt_add(nt_conv(nt_silu(nt_group_norm(y, 4, g, b, 1e-5)), w, nullptr, (int[]){1, 1, 1}, nullptr, 1), nt_reshape(c, 5, (int64_t[]){1, C, 1, 1, 1}));
    }
    return nt_add(h, y);
}
static int test_conv_up_way(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    enum { D = 4, H = 6, W = 8, N = 8 * 8 * D * H * W };
    static float x[2][N], o[3][N];
    for (int i = 0; i < N; i++) x[0][i] = (float)sin(i * 0.37), x[1][i] = (float)cos(i * 0.23);
    int bad = 0;
    setenv("NWC_EPI_ALL", "1", 1), setenv("NWC_INF_MAT", "0", 1);
    for (int s16 = 0; s16 < 2; s16++) {
        int nk[3], mv[3];
        if (s16) setenv("NWC_STORE_BF16", "0.000001", 1);
        for (int j = 0; j < 3; j++) {
            if (j == 1) setenv("NWC_CL_MOVE", "0", 1), setenv("NWC_RES_SRC", "0", 1);
            else unsetenv("NWC_CL_MOVE"), unsetenv("NWC_RES_SRC");
            setenv("NWC_GEMM", "bf16", 1);
            const int t0 = nwc_cl_moves;
            nwc_jit_reset(), nwc_set_backend(j ? BK_GPU : BK_REF);
            nt wu = nt_param("wu", 5, (int64_t[]){64, 16, 1, 1, 1}), we = nt_param("we", 5, (int64_t[]){8, 8, 3, 3, 3}), wc = nt_param("wc", 5, (int64_t[]){8, 16, 1, 1, 1}), wo = nt_param("wo", 5, (int64_t[]){8, 8, 1, 1, 1});
            nt_init_he(wu, 16, 1), nt_init_he(we, 8 * 27, 2), nt_init_he(wc, 16, 3), nt_init_he(wo, 8, 4);
            nt_step_begin();
            nt e = nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, 8, 2 * D, 2 * H, 2 * W}, x[0]), we, nullptr, (int[]){1, 1, 1}, nullptr, 1);
            nt u = nt_pixel_shuffle(nt_conv(nt_input(NT_F32, 5, (int64_t[]){1, 16, D, H, W}, x[1]), wu, nullptr, nullptr, nullptr, 1), (int[]){2, 2, 2});
            nt cb = nt_param("cb", 1, (int64_t[]){8});
            nt_init_uniform(cb, -0.1, 0.1, 5);
            nt h = nt_add(nt_conv(nt_silu(nt_concat(2, (nt[]){u, e}, 1)), wc, nullptr, nullptr, nullptr, 1), nt_reshape(cb, 5, (int64_t[]){1, 8, 1, 1, 1}));
            nt_out(nt_conv(up_block(up_block(h, 8, 0), 8, 1), wo, nullptr, nullptr, nullptr, 1), o[j]);
            nt_step_end();
            nk[j] = nt_mem_last().kernels, mv[j] = nwc_cl_moves - t0;
            nt_free_all();
        }
        double e = 0, d = 0, mx = 0;
        for (int i = 0; i < N; i++) e = fmax(e, fabs(o[2][i] - o[0][i])), d = fmax(d, fabs(o[1][i] - o[0][i])), mx = fmax(mx, fabs(o[0][i]));
        const int f = !(e / mx < 3e-2) || !(d / mx < 3e-2) || !(mx > 0.1) || !mv[2] || mv[1] || nk[2] >= nk[1];
        printf("  store %s: %d kernels (%d without), %d maps through movements, max rel diff to the reference %.1e (%.1e without)%s\n", s16 ? "bf16" : "f32", nk[2], nk[1], mv[2], e / mx, d / mx, f ? " FAIL" : "");
        bad |= f;
        unsetenv("NWC_STORE_BF16");
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_EPI_ALL"), unsetenv("NWC_INF_MAT");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    return bad;
}
NWC_TEST_F(conv_up_way, NWC_T_PLAIN);   /* (it sets NWC_GEMM itself) */
/* 1^3 convs' matrix products on operands stored bf16 channels-last (emit.c gemm_cldir), and those of convs of kernel and stride 2
   (gemm_dview: rows in twos, fours and eights): 16 bytes a cp.async or 8 a load against value by value, under several schedules, channels in eights and not: the same bits */
extern int nwc_gemm_ncldir[2];
static int test_conv_cldir(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU\n"), NWC_SKIP;
    enum { D = 8, W = 16, V = D * W * W, MC = 48 };
    static const int cs[7][5] = {{8, 16, 1, 1, 1}, {48, 24, 1, 1, 1}, {12, 20, 1, 1, 1}, {16, 32, 2, 2, 2}, {48, 24, 2, 2, 2}, {16, 24, 1, 2, 2}, {32, 24, 1, 1, 2}};   /* (channels in, out, kernel and stride) */
    static float x[MC * V], o[2][MC * V + MC * MC * 2 + MC * V];
    for (int i = 0; i < MC * V; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    int f = 0;
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_ACT", "bf16", 1), setenv("NWC_STORE_BF16", "0.000001", 1), setenv("NWC_DCONV_ANY", "1", 1);
    for (int a = 0; a < 7; a++) {
        const int C = cs[a][0], E = cs[a][1], K = cs[a][2] * cs[a][3] * cs[a][4], st[3] = {cs[a][2], cs[a][3], cs[a][4]};
        int n = 0, nv = 0;
        double e = 0, mx = 0;
        for (int c = -1; c < 24; c += 6) {
            char s[16];
            snprintf(s, sizeof s, "%d", c);
            if (c >= 0) setenv("NWC_GEMM_CAND", s, 1);
            for (int j = 0; j < 2; j++) {
                setenv("NWC_GEMM_CLDIR", j ? "2" : "0", 1), nwc_jit_reset(), nwc_set_backend(BK_GPU);
                nwc_gemm_ncldir[0] = nwc_gemm_ncldir[1] = 0;
                nt w0 = nt_param("w0", 5, (int64_t[]){C, C, 3, 3, 3}), w1 = nt_param("w1", 5, (int64_t[]){E, C, st[0], st[1], st[2]}), w2 = nt_param("w2", 5, (int64_t[]){C, E, 3, 3, 3}), g[3];
                nt_init_he(w0, C * 27, 3), nt_init_he(w1, C * K, 5), nt_init_he(w2, E * 27, 7);
                nt_step_begin();
                nt X = nt_input(NT_F32, 5, (int64_t[]){1, C, D, W, W}, x);
                nt h = nt_silu(nt_conv(X, w0, nullptr, (int[]){1, 1, 1}, nullptr, 1));
                nt k = nt_silu(nt_conv(h, w1, st, nullptr, nullptr, 1));
                nt y = nt_conv(k, w2, nullptr, (int[]){1, 1, 1}, nullptr, 1);
                nt_grad(nt_sum_all(nt_mul(y, y)), 3, (nt[]){w0, w1, w2}, g);
                nt_out(y, o[j]), nt_out(g[1], o[j] + C * V), nt_out(g[0], o[j] + C * V + E * C * K);
                nt_step_end(), nt_free_all();
                if (j) n += nwc_gemm_ncldir[0], nv += nwc_gemm_ncldir[1];
                else if (nwc_gemm_ncldir[0] + nwc_gemm_ncldir[1]) n = -1 << 20;
            }
            for (int i = 0; i < C * V + E * C * K + C * C * 27; i++) e = fmax(e, fabs(o[0][i] - o[1][i])), mx = fmax(mx, fabs(o[0][i]));
        }
        unsetenv("NWC_GEMM_CAND");
        const int bad = !(e == 0) || !(mx > 0.1) || (C % 8 == 0 && n + nv <= 0) || (K > 1 && nv <= 0);
        printf("  %d -> %d channels, stride %d %d %d: %d operands taken as they lie, %d of patches, max diff %.1e of %.1e%s\n", C, E, st[0], st[1], st[2], n, nv, e, mx, bad ? " FAIL" : ""), f |= bad;
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_ACT"), unsetenv("NWC_STORE_BF16"), unsetenv("NWC_DCONV_ANY"), unsetenv("NWC_GEMM_CLDIR");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    return f;
}
NWC_TEST_F(conv_cldir, NWC_T_PLAIN);
/* blocks of 96 output channels (conv_cu.c plan, NWC_BM96, NWC_WINO96) against blocks of 64 and 48: a conv at strides (1, 2, 2), one at
   stride 1 and a 1^3 one on a concat, their gradients behind them, in bf16, in fp8 and in bf16 with Winograd: the same bits */
static int test_conv_bm96(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU\n"), NWC_SKIP;
    enum { C = 48, D = 8, W = 32, V = D * W * W, M = 96 * D * W * W / 4 };
    static float x[2 * C * V], o[2][2 * M + C * C * 2 * 9];
    for (int i = 0; i < 2 * C * V; i++) x[i] = (float)sin(i * 0.37) + 0.3f * (float)cos(i * 0.011);
    int f = 0;
    setenv("NWC_GEMM", "bf16", 1);
    for (int a = 0; a < 3; a++) {
        setenv("NWC_WINO", a == 2 ? "1" : "0", 1), setenv("NWC_ACT", a == 1 ? "fp8" : "bf16", 1), setenv("NWC_STORE_BF16", "0.000001", 1);
        for (int j = 0; j < 2; j++) {
            setenv("NWC_BM96", j ? "1" : "0", 1), setenv("NWC_WINO96", j ? "1" : "0", 1), nwc_jit_reset(), nwc_set_backend(BK_GPU);
            nt w1 = nt_param("w1", 5, (int64_t[]){96, C, 1, 3, 3}), w2 = nt_param("w2", 5, (int64_t[]){96, 96, 3, 3, 3}), w3 = nt_param("w3", 5, (int64_t[]){96, 192, 1, 1, 1}), g;
            nt_init_he(w1, C * 9, 3), nt_init_he(w2, 96 * 27, 5), nt_init_he(w3, 192, 7);
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, (int64_t[]){2, C, D, W, W}, x);
            nt h = nt_silu(nt_group_norm(nt_conv(X, w1, (int[]){1, 2, 2}, (int[]){0, 1, 1}, nullptr, 1), 16, nullptr, nullptr, 1e-5));
            nt k = nt_silu(nt_group_norm(nt_conv(h, w2, nullptr, (int[]){1, 1, 1}, nullptr, 1), 16, nullptr, nullptr, 1e-5));
            nt y = nt_conv(nt_concat(2, (nt[]){h, k}, 1), w3, nullptr, nullptr, nullptr, 1);
            nt_grad(nt_sum_all(nt_mul(y, y)), 1, (nt[]){w1}, &g);
            nt_out(y, o[j]), nt_out(g, o[j] + 2 * M);
            nt_step_end(), nt_free_all();
        }
        double e = 0, mx = 0;
        for (int i = 0; i < 2 * M + 96 * C * 9; i++) e = fmax(e, fabs(o[0][i] - o[1][i])), mx = fmax(mx, fabs(o[0][i]));
        const int bad = !(e == 0) || !(mx > 0.1);
        printf("  %s: max diff %.1e of %.1e%s\n", a == 1 ? "fp8" : a ? "bf16, Winograd" : "bf16", e, mx, bad ? " FAIL" : ""), f |= bad;
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_WINO"), unsetenv("NWC_ACT"), unsetenv("NWC_STORE_BF16"), unsetenv("NWC_BM96"), unsetenv("NWC_WINO96"), unsetenv("NWC_DCONV_ANY");
    nwc_jit_reset(), nwc_set_backend(BK_CPU);
    return f;
}
NWC_TEST_F(conv_bm96, NWC_T_PLAIN);
/* Winograd's accuracy against the direct conv's, both bf16, on random data (x uniform in [-1, 1], weights He-scaled): the
   relative RMS and max error of the forward conv and the data gradient against the f64 reference, per channel count.
   Winograd rounds V = B^T d B (sums of 8 inputs) and U = G g G^T to bf16 where the direct conv rounds d and g: a few
   times the direct conv's error, still bf16-level (it fails above 4x the direct conv's or 1e-2) */
static uint64_t acc_rng = 88172645463325252ull;
static float acc_uni(void)
{
    acc_rng ^= acc_rng << 13, acc_rng ^= acc_rng >> 7, acc_rng ^= acc_rng << 17;
    return (float)((double)(acc_rng >> 11) / 9007199254740992.0 * 2 - 1);
}
static int acase(int Ci, int Co, int S)
{
    const int64_t xs[5] = {1, Ci, S, S, S}, ws[5] = {Co, Ci, 3, 3, 3}, nx = (int64_t)Ci * S * S * S, nw = (int64_t)Co * Ci * 27, ny = (int64_t)Co * S * S * S;
    float *x = malloc(sizeof *x * nx), *w = malloc(sizeof *w * nw), *r = malloc(sizeof *r * ny), *o[3];
    acc_rng = 88172645463325252ull;
    for (int64_t i = 0; i < nx; i++) x[i] = acc_uni();
    for (int64_t i = 0; i < nw; i++) w[i] = acc_uni() * (float)sqrt(3.0 / (Ci * 27));
    for (int64_t i = 0; i < ny; i++) r[i] = acc_uni();
    for (int pass = 0; pass < 3; pass++) {
        o[pass] = malloc(sizeof(float) * (ny + nx));
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        setenv("NWC_GEMM", "bf16", 1);
        setenv("NWC_DCV", pass == 2 ? "0,0,0,0,0,0,0,0,2" : "0,0,0,0,0,0,0,0,1", 1);
        nt Wt = nt_param("w", 5, ws);
        nt_param_set(Wt, w);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), R = nt_input(NT_F32, 5, (int64_t[]){1, Co, S, S, S}, r), g;
        nt y = nt_conv(X, Wt, nullptr, (int[]){1, 1, 1}, nullptr, 1);
        nt_grad(nt_sum_all(nt_mul(y, R)), 1, (nt[]){X}, &g);
        nt_out(y, o[pass]);
        nt_out(g, o[pass] + ny);
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM"), unsetenv("NWC_DCV");
    nwc_set_backend(BK_CPU);
    int bad = 0;
    printf("  %2d -> %2d %d^3:", Ci, Co, S);
    for (int t = 0; t < 2; t++) {
        const int64_t off = t ? ny : 0, n = t ? nx : ny;
        double e[3][2] = {{0}};   /* [direct, wino][rms, max]; e[2] the reference's norms */
        for (int64_t i = 0; i < n; i++) {
            const double v = o[0][off + i];
            e[2][0] += v * v, e[2][1] = fabs(v) > e[2][1] ? fabs(v) : e[2][1];
            for (int m = 0; m < 2; m++) {
                const double d = fabs(o[1 + m][off + i] - v);
                e[m][0] += d * d, e[m][1] = d > e[m][1] ? d : e[m][1];
            }
        }
        for (int m = 0; m < 2; m++) e[m][0] = sqrt(e[m][0] / e[2][0]), e[m][1] /= e[2][1];
        const int ok = e[1][0] <= 4 * e[0][0] + 1e-6 && e[1][0] < fmax(1e-2, nwc_act_eps());   /* (NWC_ACT: its format's error) */
        printf(" %s rms direct %.1e wino %.1e, max %.1e %.1e%s", t ? "bdata" : "fwd", e[0][0], e[1][0], e[0][1], e[1][1], ok ? "" : " FAIL");
        bad |= !ok;
    }
    printf("\n");
    fflush(stdout);
    free(x), free(w), free(r), free(o[0]), free(o[1]), free(o[2]);
    return bad;
}
static int test_wino_accuracy(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU (the emulator would take minutes)\n"), NWC_SKIP;
    static const int c[][2] = {{16, 16}, {32, 32}, {64, 64}, {128, 64}, {256, 32}};
    int bad = 0;
    setenv("NWC_SEARCH", "0", 1);
    for (int h = 0; h < 2; h++) {   /* (then its products and sums in f16: conv_cu.c wino_hf) */
        if (h) setenv("NWC_WINO_F16", "1", 1), printf("  f16:\n");
        nwc_jit_reset();
        for (size_t i = 0; i < sizeof c / sizeof *c; i++) bad |= acase(c[i][0], c[i][1], 12);
    }
    unsetenv("NWC_WINO_F16"), nwc_jit_reset();
    unsetenv("NWC_SEARCH"), unsetenv("NWC_DCONV_ANY");   /* (set by have_gpu) */
    return bad;
}
NWC_TEST_F(wino_accuracy, NWC_T_QUICK);
/* convs chained the way a net chains them: conv -> group norm -> relu -> conv -> conv, its loss and every gradient against
   the reference. On the GPU the group norm's sums come from the first conv's epilogue, the second conv's output (read only
   by convs, or the elementwise kernel's after it) and the gradients the convs pass back are stored channels-last. */
static int fcase(const char *prec, double tol, int N, int Ci, int C1, int G, int C2, int C3, int D, int H, int Wd)
{
    const int64_t xs[5] = {N, Ci, D, H, Wd}, w1s[5] = {C1, Ci, 3, 3, 3}, w2s[5] = {C2, C1, 3, 3, 3}, w3s[5] = {C3, C2, 1, 1, 1};
    const int64_t nx = N * Ci * D * H * Wd, ny = N * C3 * D * H * Wd, n1 = C1 * Ci * 27, n2 = C2 * C1 * 27, n3 = C3 * C2;
    const int64_t len[7] = {ny, n1, n2, n3, C1, C1, nx}, tot = ny + n1 + n2 + n3 + 2 * C1 + nx;
    float *x = malloc(sizeof *x * nx), *r = malloc(sizeof *r * ny), *w[3], *gb = malloc(sizeof *gb * 2 * C1), *o[2];
    const int64_t nw[3] = {n1, n2, n3};
    for (int64_t i = 0; i < nx; i++) x[i] = (float)(i * 37 % 17 - 8) / 8;
    for (int64_t i = 0; i < ny; i++) r[i] = (float)(i * 7 % 9 - 4) / 4;
    for (int j = 0; j < 3; j++) {
        w[j] = malloc(sizeof(float) * nw[j]);
        for (int64_t i = 0; i < nw[j]; i++) w[j][i] = nwc_wgrid((i * (13 + 2 * j)) % 11 - 5);
    }
    for (int i = 0; i < 2 * C1; i++) gb[i] = (float)(i % 5) / 4 + (i < C1 ? 0.5f : -0.25f);
    for (int pass = 0; pass < 2; pass++) {
        o[pass] = malloc(sizeof(float) * tot);
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        setenv("NWC_GEMM", prec, 1);
        nt W1 = nt_param("w1", 5, w1s), W2 = nt_param("w2", 5, w2s), W3 = nt_param("w3", 5, w3s);
        nt g1 = nt_param("g1", 1, (int64_t[]){C1}), b1 = nt_param("b1", 1, (int64_t[]){C1});
        nt_param_set(W1, w[0]), nt_param_set(W2, w[1]), nt_param_set(W3, w[2]), nt_param_set(g1, gb), nt_param_set(b1, gb + C1);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), R = nt_input(NT_F32, 5, (int64_t[]){N, C3, D, H, Wd}, r);
        const int p1[3] = {1, 1, 1};
        nt a = nt_relu(nt_group_norm(nt_conv(X, W1, nullptr, p1, nullptr, 1), G, g1, b1, 1e-5));
        nt h = nt_conv(a, W2, nullptr, p1, nullptr, 1);
        if (N == 1) h = nt_adds(nt_muls(h, 0.5), 0.25);   /* an elementwise kernel writes the third conv's input */
        nt y = nt_conv(h, W3, nullptr, nullptr, nullptr, 1), g[6];
        nt_grad(nt_sum_all(nt_mul(y, R)), 6, (nt[]){W1, W2, W3, g1, b1, X}, g);
        nt_out(y, o[pass]);
        int64_t off = ny;
        for (int i = 0; i < 6; i++) nt_out(g[i], o[pass] + off), off += len[1 + i];
        nt_step_end();
        nt_free_all();
    }
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    int bad = 0;
    int64_t off = 0;
    const char *what[7] = {"y", "dW1", "dW2", "dW3", "dg", "db", "dX"};
    printf("  %s N%d %d -> %d (gn %d) -> %d -> %d %dx%dx%d:", prec, N, Ci, C1, G, C2, C3, D, H, Wd);
    for (int t = 0; t < 7; t++) {
        double mx = 0, err = 0;
        for (int64_t i = 0; i < len[t]; i++) {
            mx = fabs(o[0][off + i]) > mx ? fabs(o[0][off + i]) : mx;
            const double e = fabs(o[0][off + i] - o[1][off + i]);
            err = fp_le(e, err) ? err : e;
        }
        const int ok = fp_le(err, tol * mx);
        printf(" %s %.1e%s", what[t], err / mx, ok ? "" : " FAIL");
        bad |= !ok;
        off += len[t];
    }
    printf("\n");
    fflush(stdout);
    for (int j = 0; j < 3; j++) free(w[j]);
    free(x), free(r), free(gb), free(o[0]), free(o[1]);
    return bad;
}

static int conv_fuse_body(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    static const int c[][10] = {{2, 3, 16, 4, 13, 5, 7, 9, 10}, {1, 8, 64, 8, 64, 32, 6, 8, 11}, {1, 5, 24, 3, 38, 3, 5, 7, 9}};
    int bad = 0;
    for (int p = 0; p < 2; p++)
        for (size_t i = 0; i < sizeof c / sizeof *c; i++)
            bad |= fcase(p ? "f32" : "bf16", p ? 1e-4 : 3e-2, c[i][0], c[i][1], c[i][2], c[i][3], c[i][4], c[i][5], c[i][6], c[i][7], c[i][8]);
    return bad;
}
static int test_conv_fuse(void)   /* (NWC_DCONV_ANY, set by have_gpu, ends with the test) */
{
    const int r = conv_fuse_body();
    unsetenv("NWC_DCONV_ANY");
    return r;
}
NWC_TEST_F(conv_fuse, NWC_T_QUICK | NWC_T_PLAIN);   /* (it sets NWC_GEMM itself, f32 the unset one) */

/* group norm of data with mean 1e3 and std ~1 (a 1e-3 relative spread): E[x^2] - E[x]^2 loses the variance in f32 (x^2 ~ 1e6
   has steps of 0.06), the mean of (x - mean)^2 does not. Either the input directly (every backend), or a conv's output
   plus 1e3 (on the GPU the conv's epilogue adds the sums up: lower.c add_m2), the groups spanning several channel blocks.
   The output's per-group mean must be 0 and its variance eps-close to 1. */
static unsigned lcg(unsigned *s) { return *s = *s * 1664525u + 1013904223u; }
static int gn_check(const char *what, const float *o, int N, int C, int G, int64_t sp)
{
    const int64_t M = (int64_t)(C / G) * sp;
    double worst_m = 0, worst_v = 0;
    for (int n = 0; n < N; n++)
        for (int g = 0; g < G; g++) {
            const float *q = o + ((int64_t)n * C + (int64_t)g * (C / G)) * sp;
            double m = 0, v = 0;
            for (int64_t i = 0; i < M; i++) m += q[i];
            m /= (double)M;
            for (int64_t i = 0; i < M; i++) v += (q[i] - m) * (q[i] - m);
            v /= (double)M;
            worst_m = fabs(m) > worst_m ? fabs(m) : worst_m;
            worst_v = fabs(v - 1) > worst_v ? fabs(v - 1) : worst_v;
        }
    const int ok = worst_m < 2e-2 && worst_v < 2e-2;
    printf("  %s: group mean %.1e, |var - 1| %.1e%s\n", what, worst_m, worst_v, ok ? "" : " FAIL");
    fflush(stdout);
    return !ok;
}

static int gn_direct(int backend, const char *name)
{
    const int N = 2, C = 8, G = 2, D = 6, H = 9, W = 11;
    const int64_t sp = (int64_t)D * H * W, n = (int64_t)N * C * sp, xs[5] = {N, C, D, H, W};
    float *x = malloc(sizeof *x * n), *o = malloc(sizeof *o * n);
    unsigned s = 12345;
    for (int64_t i = 0; i < n; i++) x[i] = 1000.f + ((float)(lcg(&s) >> 8) / 16777216.f * 2 - 1) * 1.7320508f;   /* uniform, std 1 */
    nwc_set_backend(backend);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, xs, x);
    nt_out(nt_group_norm(X, G, nullptr, nullptr, 1e-5), o);
    nt_step_end();
    nt_free_all();
    nwc_set_backend(BK_CPU);
    const int bad = gn_check(name, o, N, C, G, sp);
    free(x), free(o);
    return bad;
}

static int gn_conv(const char *prec, int N, int Ci, int C, int G, int D, int H, int W)
{
    const int64_t sp = (int64_t)D * H * W, nx = (int64_t)N * Ci * sp, nw = (int64_t)C * Ci * 27, ny = (int64_t)N * C * sp;
    const int64_t xs[5] = {N, Ci, D, H, W}, ws[5] = {C, Ci, 3, 3, 3};
    float *x = malloc(sizeof *x * nx), *w = malloc(sizeof *w * nw), *o = malloc(sizeof *o * ny);
    for (int64_t i = 0; i < nx; i++) x[i] = (float)(i * 37 % 17 - 8) / 8;
    for (int64_t i = 0; i < nw; i++) w[i] = nwc_wgrid(i * 13 % 11 - 5);
    nwc_set_backend(BK_GPU);
    setenv("NWC_GEMM", prec, 1);
    nt Wt = nt_param("w", 5, ws);
    nt_param_set(Wt, w);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, xs, x);
    const int p1[3] = {1, 1, 1};
    nt y = nt_adds(nt_conv(X, Wt, nullptr, p1, nullptr, 1), 1000.0);
    nt_out(nt_group_norm(y, G, nullptr, nullptr, 1e-5), o);
    nt_step_end();
    nt_free_all();
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    char what[96];
    snprintf(what, sizeof what, "conv + 1e3 -> gn %s N%d %d -> %d (gn %d) %dx%dx%d", prec, N, Ci, C, G, D, H, W);
    const int bad = gn_check(what, o, N, C, G, sp);
    free(x), free(w), free(o);
    return bad;
}

static int gn_offset_body(void)
{
    int bad = gn_direct(BK_CPU, "gn of 1e3 + noise, cpu");
    if (!have_gpu()) return printf("  no GPU\n"), bad;
    bad |= gn_direct(BK_GPU, "gn of 1e3 + noise, gpu");
    for (int p = 0; p < 2; p++) {
        bad |= gn_conv(p ? "f32" : "bf16", 2, 3, 16, 4, 5, 7, 9);
        bad |= gn_conv(p ? "f32" : "bf16", 1, 4, 96, 2, 6, 10, 12);
        bad |= gn_conv(p ? "f32" : "bf16", 2, 5, 12, 12, 4, 6, 5);
    }
    return bad;
}
static int test_gn_offset(void)   /* (NWC_DCONV_ANY, set by have_gpu, ends with the test) */
{
    const int r = gn_offset_body();
    unsetenv("NWC_DCONV_ANY");
    return r;
}
NWC_TEST_F(gn_offset, NWC_T_QUICK);

/* the schedules the search picks among (jit.h SC_*: GEMM instead of the direct conv, f32 FMA for tiny channel counts,
   materialised operands, row-major buffers, group-norm sums apart), each forced with NWC_SCHED on the conv chain of
   conv_fuse; then the search itself (NWC_SEARCH=1, any size) */
static int sched_variants_body(int m0, int m1)   /* (masks m0 .. m1 - 1; nm: the search) */
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU (the emulator would take minutes)\n"), NWC_SKIP;
    static const int c[][10] = {{2, 3, 16, 4, 13, 5, 7, 9, 10}, {1, 5, 24, 3, 38, 3, 5, 7, 9}};
    static const int masks[] = {SC_GEMM_FWD, SC_GEMM_WG, SC_FMA, SC_MAT, SC_ROWMAJOR, SC_NOGN, SC_FMA | SC_MAT | SC_NOGN,
                                SC_GEMM_WG | SC_ROWMAJOR | SC_MAT, (1 << SC_NBITS) - 1};
    const int nm = (int)(sizeof masks / sizeof *masks);
    int bad = 0;
    char buf[16];
    for (int m = m0; m < m1 && m <= nm; m++) {
        if (m < nm) snprintf(buf, sizeof buf, "%d", masks[m]), setenv("NWC_SCHED", buf, 1), printf("  [sched %s]\n", buf);
        else unsetenv("NWC_SCHED"), setenv("NWC_SEARCH", "1", 1), setenv("NWC_SEARCH_MS", "3000", 1), printf("  [search]\n");
        for (int p = 0; p < 2; p++)
            for (size_t i = 0; i < sizeof c / sizeof *c; i++)
                bad |= fcase(p ? "f32" : "bf16", p ? 1e-4 : 3e-2, c[i][0], c[i][1], c[i][2], c[i][3], c[i][4], c[i][5], c[i][6], c[i][7], c[i][8]);
        nwc_jit_reset();
    }
    unsetenv("NWC_SEARCH"), unsetenv("NWC_SEARCH_MS");
    return bad;
}
static int sched_variants_part(int m0, int m1)   /* (NWC_DCONV_ANY, set by have_gpu, ends with the test) */
{
    const int r = sched_variants_body(m0, m1);
    unsetenv("NWC_DCONV_ANY");
    return r;
}
static int test_sched_variants(void) { return sched_variants_part(0, 5); }   /* (in two tests, side by side under nwc test -j) */
NWC_TEST_F(sched_variants, NWC_T_PLAIN);   /* (it sets NWC_GEMM itself) */
static int test_sched_variants2(void) { return sched_variants_part(5, 100); }
NWC_TEST_F(sched_variants2, NWC_T_QUICK | NWC_T_PLAIN);

/* the depthwise conv's tiled stencil (emit.c emit_dw; lower.c dw_partials): forward, data and weight gradient against the
   reference, and the weight gradient bit for bit the same in three runs (per-tile partials summed in order, no atomics) */
static int test_conv_dw_body(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU (the emulator would take minutes)\n"), NWC_SKIP;
    enum { N = 2, C = 24, D = 19, H = 17, W = 37 };
    const int64_t xs[5] = {N, C, D, H, W}, ws[5] = {C, 1, 3, 3, 3}, nx = N * C * D * H * W, nw = C * 27;
    float *x = malloc(sizeof *x * nx), *r = malloc(sizeof *r * nx), w[C * 27], *o[4];
    for (int64_t i = 0; i < nx; i++) x[i] = (float)sin(i * 0.37), r[i] = (float)cos(i * 0.011);
    for (int64_t i = 0; i < nw; i++) w[i] = wgrid(i, 3);
    for (int pass = 0; pass < 4; pass++) {
        o[pass] = malloc(sizeof(float) * (2 * nx + nw));
        nwc_set_backend(pass ? BK_GPU : BK_REF);
        nt Wt = nt_param("wdw", 5, ws);
        nt_param_set(Wt, w);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), R = nt_input(NT_F32, 5, xs, r), g[2];
        nt y = nt_conv(X, Wt, nullptr, (int[]){1, 1, 1}, nullptr, C);
        nt_grad(nt_sum_all(nt_mul(y, R)), 2, (nt[]){Wt, X}, g);
        nt_out(y, o[pass]), nt_out(g[0], o[pass] + nx), nt_out(g[1], o[pass] + nx + nw);
        nt_step_end();
        nt_free_all();
    }
    nwc_set_backend(BK_CPU);
    int bad = 0;
    const int64_t len[3] = {nx, nw, nx};
    const char *what[3] = {"fwd", "wgrad", "dgrad"};
    int64_t off = 0;
    for (int t = 0; t < 3; t++) {
        double mx = 0, err = 0;
        for (int64_t i = 0; i < len[t]; i++) mx = fmax(mx, fabs(o[0][off + i])), err = fmax(err, fabs(o[0][off + i] - o[1][off + i]));
        printf("  %s %.1e", what[t], err / mx);
        bad |= !(err <= 1e-5 * mx);
        off += len[t];
    }
    int nd = 0;
    for (int pass = 2; pass < 4; pass++) nd += memcmp(o[1] + nx, o[pass] + nx, sizeof(float) * nw) != 0;
    printf(", weight gradient %s run to run\n", nd ? "DIFFERS" : "the same");
    for (int pass = 0; pass < 4; pass++) free(o[pass]);
    free(x), free(r);
    return bad || nd;
}
static int test_conv_dw(void)   /* (NWC_DCONV_ANY, set by have_gpu, ends with the test) */
{
    const int r = test_conv_dw_body();
    unsetenv("NWC_DCONV_ANY");
    return r;
}
NWC_TEST(conv_dw);

/* the direct conv's weight gradient split over chunks of voxels (lower.c conv_partials: a row of partials a chunk, summed in
   order) is the same bit for bit in three runs: f32, bf16, and on the block-scaled mma (NWC_ACT=mx4, wgq); and equals the
   reference as conv_direct */
static int test_conv_wg_determinism(void)
{
    if (!have_gpu() || strcmp(mcuda_backend(), "gpu")) return printf("  no GPU (the emulator would take minutes)\n"), NWC_SKIP;
    enum { N = 2, Ci = 32, Co = 64, D = 24, H = 20, W = 40 };
    const int64_t xs[5] = {N, Ci, D, H, W}, ws[5] = {Co, Ci, 3, 3, 3}, ys[5] = {N, Co, D, H, W};
    const int64_t nx = N * Ci * D * H * W, nw = Co * Ci * 27, ny = N * Co * D * H * W;
    float *x = malloc(sizeof *x * nx), *r = malloc(sizeof *r * ny), *w = malloc(sizeof *w * nw), *o[4];
    for (int64_t i = 0; i < nx; i++) x[i] = (float)(i * 37 % 17 - 8) / 8;
    for (int64_t i = 0; i < ny; i++) r[i] = (float)sin(i * 0.013);
    for (int64_t i = 0; i < nw; i++) w[i] = wgrid(i, 5);
    static const char *const mode[3][2] = {{"f32", nullptr}, {"bf16", nullptr}, {"bf16", "mx4"}};
    int bad = 0;
    for (int m = 0; m < 3; m++) {
        if (mode[m][1] && !nwc_gpu_has(GPU_MXMMA)) {   /* (NWC_WG_MX=1 would put the mxf4 mma, sm_120a's, on this GPU) */
            printf("  %s %s: no block-scaled mma on this GPU\n", mode[m][0], mode[m][1]);
            continue;
        }
        for (int pass = 0; pass < 4; pass++) {
            o[pass] = malloc(sizeof(float) * nw);
            if (mode[m][1]) setenv("NWC_ACT", mode[m][1], 1), setenv("NWC_WG_MX", "1", 1);   /* (the reference emulates wgq) */
            else unsetenv("NWC_ACT");
            nwc_set_backend(pass ? BK_GPU : BK_REF);
            setenv("NWC_GEMM", mode[m][0], 1);
            nt Wt = nt_param("wwg", 5, ws);
            nt_param_set(Wt, w);
            nt_step_begin();
            nt X = nt_input(NT_F32, 5, xs, x), R = nt_input(NT_F32, 5, ys, r), g;
            nt_grad(nt_sum_all(nt_mul(nt_conv(X, Wt, nullptr, (int[]){1, 1, 1}, nullptr, 1), R)), 1, &Wt, &g);
            nt_out(g, o[pass]);
            nt_step_end();
            nt_free_all();
            unsetenv("NWC_GEMM"), unsetenv("NWC_ACT"), unsetenv("NWC_WG_MX");
        }
        nwc_set_backend(BK_CPU);
        double mx = 0, err = 0;
        for (int64_t i = 0; i < nw; i++) mx = fmax(mx, fabs(o[0][i])), err = fmax(err, fabs(o[0][i] - o[1][i]));
        int nd = 0;
        for (int pass = 2; pass < 4; pass++) nd += memcmp(o[1], o[pass], sizeof(float) * nw) != 0;
        const double tol = m == 0 ? 1e-5 : 3e-2;   /* (bf16: g rounded) */
        printf("  %s%s%s: error %.1e, %s run to run\n", mode[m][0], mode[m][1] ? " " : "", mode[m][1] ? mode[m][1] : "", err / mx, nd ? "DIFFERS" : "the same");
        bad |= nd || !(err <= tol * mx);
        for (int pass = 0; pass < 4; pass++) free(o[pass]);
    }
    free(x), free(r), free(w);
    return bad;
}
static int test_conv_wg_det(void)
{
    const int r = test_conv_wg_determinism();
    unsetenv("NWC_DCONV_ANY");
    return r;
}
NWC_TEST_F(conv_wg_det, NWC_T_PLAIN);   /* (its modes set NWC_ACT themselves; graphopt's budgets are work, not time: gopt.c) */

/* a conv whose output passes 2^31 elements (16 -> 64 channels at 324^3: 2.18e9), its indices 64-bit where they must be: x and w
   small integers (exact in bf16, e4m3 and e2m1 under any power-of-two block scale, their sums in f32), so every mode's result
   is the reference's exactly. Checked: the last plane and plane D - 3 whole, 200000 positions at random */
typedef struct { float *x; const float *y, *w; const int64_t *rnd; int64_t nr; _Atomic int64_t bad, first; } cwide_t;
enum { CW_Ci = 16, CW_Co = 64, CW_D = 324 };
static void cwide_fill(void *c, int64_t a, int64_t e)
{
    cwide_t *t = c;
    for (int64_t i = a; i < e; i++) t->x[i] = (float)((uint32_t)((uint64_t)i * 2654435761u) >> 30);
}
static void cwide_check(void *c, int64_t a, int64_t e)   /* checks [a, e) of the positions: two planes, then the random ones */
{
    cwide_t *t = c;
    const int64_t D = CW_D, V = D * D * D, pl = D * D;
    int64_t bad = 0, first = -1;
    for (int64_t s = a; s < e; s++) {
        int64_t o, z, yy, xx;
        if (s < 2 * CW_Co * pl) o = s / pl % CW_Co, z = s < CW_Co * pl ? D - 1 : D - 3, yy = s % pl / D, xx = s % D;
        else {
            const int64_t f = t->rnd[s - 2 * CW_Co * pl];
            o = f / V, z = f / pl % D, yy = f / D % D, xx = f % D;
        }
        float ref = 0;
        for (int ci = 0; ci < CW_Ci; ci++)
            for (int k = 0; k < 27; k++) {
                const int64_t iz = z + k / 9 - 1, iy = yy + k / 3 % 3 - 1, ix = xx + k % 3 - 1;
                if (iz >= 0 && iz < D && iy >= 0 && iy < D && ix >= 0 && ix < D) ref += t->w[(o * CW_Ci + ci) * 27 + k] * t->x[((ci * D + iz) * D + iy) * D + ix];
            }
        const int64_t at = ((o * D + z) * D + yy) * D + xx;
        if (t->y[at] != ref && !bad++) first = at;
    }
    if (bad) {
        atomic_fetch_add(&t->bad, bad);
        for (int64_t f = atomic_load(&t->first); f < 0 || first < f;)
            if (atomic_compare_exchange_weak(&t->first, &f, first)) break;
    }
}
/* (the host's side - x's fill and the reference at 13.6e6 positions - on every core: single-threaded it was most of the test's
   18 s, the test runs alone, and it runs in every GPU mode) */
static int test_conv_wide_gpu(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    enum { Ci = CW_Ci, Co = CW_Co, D = CW_D };
    const int64_t V = (int64_t)D * D * D, ny = Co * V, pl = (int64_t)D * D, NR = 200000;
    if (!nwc_test_room(4 * (Ci * V + ny), 4 * (Ci * V + ny))) return NWC_SKIP;   /* (x and y here, and both again on the card) */
    float *x = malloc(sizeof *x * (size_t)(Ci * V)), *y = malloc(sizeof *y * (size_t)ny), w[Co * Ci * 27];
    int64_t *rnd = malloc(sizeof *rnd * (size_t)NR);
    if (!x || !y || !rnd) return free(x), free(y), free(rnd), printf("  no memory\n"), NWC_SKIP;
    cwide_t t = {.x = x, .y = y, .w = w, .rnd = rnd, .nr = NR, .bad = 0, .first = -1};
    nwc_pfor(Ci * V, 1 << 22, cwide_fill, &t);
    for (int i = 0; i < Co * Ci * 27; i++) w[i] = (float)((uint32_t)((uint64_t)(i + 7) * 2246822519u) >> 30);
    uint64_t r = 88172645463325252ull;
    for (int64_t i = 0; i < NR; i++) r ^= r << 13, r ^= r >> 7, r ^= r << 17, rnd[i] = (int64_t)(r % (uint64_t)ny);
    nwc_set_backend(BK_GPU);
    nt_step_begin();
    nt X = nt_input_ref(NT_F32, 5, (int64_t[]){1, Ci, D, D, D}, x), W = nt_input(NT_F32, 5, (int64_t[]){Co, Ci, 3, 3, 3}, w);
    nt_out(nt_conv(X, W, nullptr, (int[]){1, 1, 1}, nullptr, 1), y);
    nt_step_end();
    nt_free_all();
    nwc_set_backend(BK_CPU);
    const int64_t n = 2 * Co * pl + NR;   /* positions: plane D - 1, plane D - 3, then random */
    nwc_pfor(n, 4096, cwide_check, &t);
    const int64_t bad = atomic_load(&t.bad), first = atomic_load(&t.first);
    printf("  %lld outputs: %lld of %lld checked wrong (first at %lld)\n", (long long)ny, (long long)bad, (long long)n, (long long)first);
    free(x), free(y), free(rnd);
    return bad != 0;
}
NWC_TEST_F(conv_wide_gpu, NWC_T_SOLO | NWC_T_BIG);

/* a dilated "same" conv as space to batch (graph.c nt_conv, NWC_DIL_S2B): its output and gradients against the dilated
   conv's own lowering (NWC_DIL_S2B=0), on the CPU (the reference) and where there is one the GPU */
static int dil_case(int backend, const int *dil)
{
    const int N = 2, Ci = 6, Co = 5, D = 8, H = 6, W = 4;
    const int64_t xs[5] = {N, Ci, D, H, W}, ws[5] = {Co, Ci, 3, 3, 3}, nx = (int64_t)N * Ci * D * H * W, nw = (int64_t)Co * Ci * 27,
                  ny = (int64_t)N * Co * D * H * W;
    float *x = malloc(sizeof *x * nx), *w = malloc(sizeof *w * nw), *r = malloc(sizeof *r * ny), *o[2];
    for (int64_t i = 0; i < nx; i++) x[i] = (float)(i * 37 % 17 - 8) / 8;
    for (int64_t i = 0; i < nw; i++) w[i] = nwc_wgrid(i * 13 % 11 - 5);
    for (int64_t i = 0; i < ny; i++) r[i] = (float)(i * 7 % 9 - 4) / 4;
    const int pad[3] = {dil[0], dil[1], dil[2]};
    for (int pass = 0; pass < 2; pass++) {
        o[pass] = malloc(sizeof(float) * (ny + nw + nx));
        nwc_set_backend(pass ? backend : BK_REF);
        if (!pass) setenv("NWC_DIL_S2B", "0", 1);
        nt Wt = nt_param("w", 5, ws);
        nt_param_set(Wt, w);
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, xs, x), R = nt_input(NT_F32, 5, (int64_t[]){N, Co, D, H, W}, r), g[2];
        nt y = nt_conv(nt_relu(X), Wt, nullptr, pad, dil, 1);
        nt_grad(nt_sum_all(nt_mul(y, R)), 2, (nt[]){Wt, X}, g);
        nt_out(y, o[pass]), nt_out(g[0], o[pass] + ny), nt_out(g[1], o[pass] + ny + nw);
        nt_step_end();
        nt_free_all();
        unsetenv("NWC_DIL_S2B");
    }
    nwc_set_backend(BK_CPU);
    double mx = 0, err = 0;
    for (int64_t i = 0; i < ny + nw + nx; i++) {
        mx = fabs(o[0][i]) > mx ? fabs(o[0][i]) : mx;
        err = fabs(o[0][i] - o[1][i]) > err ? fabs(o[0][i] - o[1][i]) : err;
    }
    const int bad = !(err <= 1e-5 * mx);
    printf("  %s dilation %d %d %d: %.1e%s\n", backend == BK_GPU ? "gpu" : "cpu", dil[0], dil[1], dil[2], err / mx, bad ? " FAIL" : "");
    free(x), free(w), free(r), free(o[0]), free(o[1]);
    return bad;
}
static int test_dil_s2b(void)
{
    int bad = dil_case(BK_CPU, (int[]){2, 2, 1}) | dil_case(BK_CPU, (int[]){2, 2, 2});
    if (have_gpu()) bad |= dil_case(BK_GPU, (int[]){2, 2, 2});
    unsetenv("NWC_DCONV_ANY");
    return bad;
}
NWC_TEST_F(dil_s2b, NWC_T_QUICK | NWC_T_PLAIN);
