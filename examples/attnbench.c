/* attnbench: the winding surface model's attention (its encoder's: 10 heads of 13829 queries and keys, head dim 48) as one
   training step, forward and backward, timed alone.
   build/examples/attnbench [S [D [BH]]]   (default 13829 48 10; min wall ms of 10 steps after 2 warmups)
   Under NWC_GEMM=bf16 the tensor-core kernels (attn_cu.c); run with NWC_PROFILE=min for each kernel's time and its floor.
   q, k, v are parameters, the loss sum(y u), the three gradients assigned to parameters. ATTNBENCH_FWD=1: the forward
   only. */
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
    const int64_t S = argc > 1 ? atoll(argv[1]) : 13829, D = argc > 2 ? atoll(argv[2]) : 48, BH = argc > 3 ? atoll(argv[3]) : 10;
    const int fwd = getenv("ATTNBENCH_FWD") && atoi(getenv("ATTNBENCH_FWD"));
    const int64_t s[4] = {1, BH, S, D};
    nt Q = nt_param("q", 4, s), K = nt_param("k", 4, s), V = nt_param("v", 4, s), U = nt_param("u", 4, s);
    nt GQ = nt_param("gq", 4, s), GK = nt_param("gk", 4, s), GV = nt_param("gv", 4, s), Y = nt_param("y", 4, s);
    nt_init_uniform(Q, -1, 1, 1), nt_init_uniform(K, -1, 1, 2), nt_init_uniform(V, -1, 1, 3), nt_init_uniform(U, -1, 1, 4);
    double best = 1e9;
    for (int it = 0; it < 12; it++) {
        const double t0 = now();
        nt_step_begin();
        nt y = nt_attention(Q, K, V, nullptr);   /* (nwc_attention, OP_ATTN: NWC_GEMM=bf16 on the GPU) */
        if (fwd) nt_assign(Y, y);
        else {
            nt g[3];
            nt_grad(nt_sum_all(nt_mul(y, U)), 3, (nt[]){Q, K, V}, g);
            nt_assign(GQ, g[0]), nt_assign(GK, g[1]), nt_assign(GV, g[2]);
        }
        nt_step_end();
        const double t = (now() - t0) * 1e3;
        if (it >= 2 && t < best) best = t;
    }
    printf("attnbench %lld x %lld d%lld b%lld %s: step min %.3f ms\n", (long long)S, (long long)S, (long long)D, (long long)BH, fwd ? "fwd" : "train", best);
    return 0;
}
