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

int main(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: gemmbench M K N\n"), 2;
    const int64_t M = atoll(argv[1]), K = atoll(argv[2]), N = atoll(argv[3]);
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
