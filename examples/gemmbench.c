/* gemmbench: one GEMM y = x w of [M, K] x [K, N] as a training step (forward, and the two gradients of sum(y u)), timed
   alone - the precision formats' throughput at a net's real shapes (NWC_ACT=bf16 / fp8 / mx4 under NWC_GEMM=bf16; run with
   NWC_PROFILE=min for each kernel's time and its floor).
   build/examples/gemmbench M K N   (min wall ms of 10 steps after 2 warm-ups; TFLOP/s counts 3 x 2MKN: the forward and
   both gradients). GEMMBENCH_FWD=1: the forward only (2MKN). GEMMBENCH_SILU=1: x through a SiLU first, so the GEMMs read a
   tensor a map writes (stored bf16 when only GEMMs read it, as a net's normed or gated activations are). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "nt.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* GEMMBENCH_MLP=1 (M K N: tokens, width, hidden): a ViT block's MLP in inference, x + g (fc2(silu(h1) h2)), h = fc1(ln(x)) of
   2N columns, biases on both (mega's WSM encoder: 13829 480 3456) */
static int mlp(int64_t M, int64_t K, int64_t N)
{
    nt X = nt_param("x", 2, (int64_t[]){M, K}), W1 = nt_param("w1", 2, (int64_t[]){2 * N, K}), B1 = nt_param("b1", 1, (int64_t[]){2 * N});
    nt W2 = nt_param("w2", 2, (int64_t[]){K, N}), B2 = nt_param("b2", 1, (int64_t[]){K}), G = nt_param("g", 1, (int64_t[]){K});
    nt LG = nt_param("lg", 1, (int64_t[]){K}), LB = nt_param("lb", 1, (int64_t[]){K}), Y = nt_param("y", 2, (int64_t[]){M, K});
    nt_init_uniform(X, -1, 1, 1), nt_init_uniform(W1, -0.05, 0.05, 2), nt_init_uniform(W2, -0.02, 0.02, 3), nt_init_uniform(B1, -0.1, 0.1, 4);
    nt_init_uniform(B2, -0.1, 0.1, 5), nt_init_uniform(G, -0.1, 0.1, 6), nt_init_uniform(LG, 0.5, 1.5, 7), nt_init_uniform(LB, -0.1, 0.1, 8);
    double best = 1e9;
    for (int it = 0; it < 12; it++) {
        const double t0 = now();
        nt_step_begin();
        nt h = nt_add(nt_matmul(nt_layer_norm(X, LG, LB, 1e-5), nt_transpose(W1, 0, 1)), B1);
        nt a = nt_mul(nt_silu(nt_slice(h, (int64_t[]){0, 0}, (int64_t[]){M, N})), nt_slice(h, (int64_t[]){0, N}, (int64_t[]){M, 2 * N}));
        nt m = nt_add(nt_matmul(a, nt_transpose(W2, 0, 1)), B2);
        nt_assign(Y, nt_add(X, nt_mul(G, m)));
        nt_step_end();
        const double t = (now() - t0) * 1e3;
        if (it >= 2 && t < best) best = t;
    }
    printf("gemmbench mlp %lld x %lld x %lld: step min %.3f ms, %.1f TFLOP/s\n", (long long)M, (long long)K, (long long)N, best,
           6.0 * (double)M * (double)K * (double)N / (best * 1e-3) / 1e12);
    nt_free_all();
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: gemmbench M K N\n"), 2;
    const int64_t M = atoll(argv[1]), K = atoll(argv[2]), N = atoll(argv[3]);
    if (getenv("GEMMBENCH_MLP") && atoi(getenv("GEMMBENCH_MLP"))) return mlp(M, K, N);
    const int fwd = getenv("GEMMBENCH_FWD") && atoi(getenv("GEMMBENCH_FWD")), act = getenv("GEMMBENCH_SILU") && atoi(getenv("GEMMBENCH_SILU"));
    nt X = nt_param("x", 2, (int64_t[]){M, K}), W = nt_param("w", 2, (int64_t[]){K, N}), U = nt_param("u", 2, (int64_t[]){M, N});
    nt GX = nt_param("gx", 2, (int64_t[]){M, K}), GW = nt_param("gw", 2, (int64_t[]){K, N}), Y = nt_param("y", 2, (int64_t[]){M, N});
    nt_init_uniform(X, -1, 1, 1), nt_init_uniform(W, -0.05, 0.05, 2), nt_init_uniform(U, -1, 1, 3);
    double best = 1e9;
    for (int it = 0; it < 12; it++) {
        const double t0 = now();
        nt_step_begin();
        nt y = nt_matmul(act ? nt_silu(X) : X, W);
        if (fwd) nt_assign(Y, y);
        else {
            nt g[2];
            nt_grad(nt_sum_all(nt_mul(y, U)), 2, (nt[]){X, W}, g);
            nt_assign(GX, g[0]), nt_assign(GW, g[1]);
        }
        nt_step_end();
        const double t = (now() - t0) * 1e3;
        if (it >= 2 && t < best) best = t;
    }
    const double fl = (fwd ? 2.0 : 6.0) * (double)M * (double)K * (double)N;
    printf("gemmbench %lld x %lld x %lld %s: step min %.3f ms, %.1f TFLOP/s\n", (long long)M, (long long)K, (long long)N, fwd ? "fwd" : "train", best,
           fl / (best * 1e-3) / 1e12);
    return 0;
}
