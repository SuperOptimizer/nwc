/* convbench: the 3x3x3 conv kernels of nwc (forward, data grad, weight grad) timed one at a time, after ufsm's bench_f4conv.
   build/examples/convbench [P...]   (default 128 256; batch 1, pad 1, f32 params; min wall ms of 10 steps after 2 warmups;
   CONVBENCH_C=16,32 the channel counts, CONVBENCH_M=fwd,dgrad the kernels)
   Each mode is one step whose only device work is the kernel: operands are parameters, the result is assigned to a parameter. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
    int Ps[8] = {128, 256}, nP = 2;
    if (argc > 1) {
        nP = 0;
        for (int i = 1; i < argc && nP < 8; i++) Ps[nP++] = atoi(argv[i]);
    }
    int cs[8] = {16, 32, 64}, nc = 3, mm = 7;
    const int pad[3] = {1, 1, 1};
    /* CONVBENCH_C=16,64,128: the channel counts; CONVBENCH_M=fwd|dgrad|wgrad (or several, comma separated): the kernels */
    if (getenv("CONVBENCH_C")) {
        nc = 0;
        for (const char *q = getenv("CONVBENCH_C"); *q && nc < 8; q++)
            if (q == getenv("CONVBENCH_C") || q[-1] == ',') cs[nc++] = atoi(q);
    }
    if (getenv("CONVBENCH_M")) {
        const char *q = getenv("CONVBENCH_M");
        mm = (strstr(q, "fwd") ? 1 : 0) | (strstr(q, "dgrad") ? 2 : 0) | (strstr(q, "wgrad") ? 4 : 0);
    }
    const char *mode[3] = {"fwd", "dgrad", "wgrad"};
    printf("%-6s %-8s %-6s %10s %9s %10s\n", "P", "C", "kernel", "min ms", "TFLOP/s", "DRAM ms");
    for (int ip = 0; ip < nP; ip++)
        for (int ic = 0; ic < nc; ic++)
            for (int m = 0; m < 3; m++) {
                if (!(mm >> m & 1)) continue;
                const int P = Ps[ip], C = cs[ic];
                const int64_t xs[5] = {1, C, P, P, P}, ws[5] = {C, C, 3, 3, 3};
                const double S = (double)P * P * P;
                nt X = nt_param("x", 5, xs), W = nt_param("w", 5, ws), U = nt_param("u", 5, xs), R = nt_param("r", 5, m == 2 ? ws : xs);
                nt_init_uniform(X, -1, 1, 1), nt_init_uniform(W, -0.1, 0.1, 2), nt_init_uniform(U, -1, 1, 3);
                double best = 1e9;
                for (int it = 0; it < 12; it++) {
                    const double t0 = now();
                    nt_step_begin();
                    nt y = nt_conv(X, W, nullptr, pad, nullptr, 1), r;
                    if (m == 0) r = y;
                    else {
                        nt wrt = m == 1 ? X : W, g;
                        nt_grad(nt_sum_all(nt_mul(y, U)), 1, &wrt, &g);
                        r = g;
                    }
                    nt_assign(R, r);
                    nt_step_end();
                    const double t = (now() - t0) * 1e3;
                    if (it >= 2 && t < best) best = t;
                }
                const double flop = 2.0 * S * C * C * 27;
                /* DRAM floor: fwd reads x, writes y; dgrad reads u, writes gx; wgrad reads x and u (weights negligible) */
                const double dram = 2.0 * S * C * 4 / 900e9 * 1e3;
                printf("%-6d %2d->%-4d %-6s %10.3f %9.2f %10.3f\n", P, C, C, mode[m], best, flop / (best * 1e-3) / 1e12, dram);
                fflush(stdout);
                nt_free_all();
            }
    return 0;
}
