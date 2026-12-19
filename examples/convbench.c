/* convbench: the 3x3x3 conv kernels of nwc (forward, data grad, weight grad) timed one at a time, after ufsm's bench_f4conv.
   build/examples/convbench [-s|-t|-p] [-f] [-c C,..] [P...]   (default 128 256; batch 1, pad 1, f32 params; min wall ms of 10 steps
   after 2 warmups; -s 2:4 sparse weights (nt_sparse24), -t transposable 2:4 (nt_sparse24t), -p pair-wise 4:8 (nt_sparse48p), -f the forward only, -c the channel counts, default 16,32,64; CONVBENCH_C=16,32 the channel
   counts, CONVBENCH_M=fwd,dgrad the kernels)
   Each mode is one step whose only device work is the kernel: operands are parameters, the result is assigned to a parameter.
   build/examples/convbench -g P C [s|t|p]: ufsm's bench_f4conv case instead (W sparse as above), a training step of conv(silu(gn(conv(X, W0))), W) with
   GN(8) + SiLU after each conv and the loss sum(silu(gn(y)) U), X 8 channels: under NWC_ACT each conv output is stored by its
   epilogue (with its group statistics), the norm applied in the next conv's staging, the data gradient stored by its
   epilogue. Run under NWC_PROFILE=1: the C x C kernels (dconv CxC: forward, then data gradient; dconv-wgrad CxC) are
   bench_f4conv's fwd, bdata and wgrad.
   build/examples/convbench -d P C: a U-Net decoder's 2C x C conv (decoder below). */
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

static nt spw(nt w, int sp) { return sp == 1 ? nt_sparse24(w, 1) : sp == 2 ? nt_sparse24t(w) : sp == 3 ? nt_sparse48p(w, 1) : w; }
static int chain(int P, int C, int sp)
{
    const int pad[3] = {1, 1, 1};
    const int64_t xs[5] = {1, 8, P, P, P}, us[5] = {1, C, P, P, P}, w0s[5] = {C, 8, 3, 3, 3}, ws[5] = {C, C, 3, 3, 3};
    nt X = nt_param("x", 5, xs), W0 = nt_param("w0", 5, w0s), W = nt_param("w", 5, ws), U = nt_param("u", 5, us);
    nt R0 = nt_param("r0", 5, w0s), R = nt_param("r", 5, ws);
    nt_init_uniform(X, -1, 1, 1), nt_init_uniform(W0, -0.2, 0.2, 2), nt_init_uniform(W, -0.1, 0.1, 3), nt_init_uniform(U, -1, 1, 4);
    double best = 1e9;
    for (int it = 0; it < 12; it++) {
        const double t0 = now();
        nt_step_begin();
        nt h = nt_silu(nt_group_norm(nt_conv(X, W0, nullptr, pad, nullptr, 1), 8, nullptr, nullptr, 1e-5));
        nt z = nt_silu(nt_group_norm(nt_conv(h, spw(W, sp), nullptr, pad, nullptr, 1), 8, nullptr, nullptr, 1e-5)), g[2];
        nt_grad(nt_sum_all(nt_mul(z, U)), 2, (nt[]){W0, W}, g);
        nt_assign(R0, g[0]), nt_assign(R, g[1]);
        nt_step_end();
        const double t = (now() - t0) * 1e3;
        if (it >= 2 && t < best) best = t;
    }
    printf("chain P %d C %d: step min %.3f ms\n", P, C, best);
    nt_free_all();
    return 0;
}

/* -q P C [Co]: an inference chain, silu(gn(conv(silu(gn(conv(X, W0))), W))), C channels (the second conv's output Co), GN(8): under
   NWC_ACT the second conv's staging rounds the first's normed output (mega's decoder block convs; NWC_SQ=0: a QST kernel stores it
   once). CONVBENCH_ZP0=1: both convs unpadded in z, the input P + 4 planes (mega2's MEGA2_SLAB slab convs, z halo in the data: their
   own tuner geometry, nwc_conv_geom, not the cube's) */
static int qchain(int P, int C, int Co)
{
    const int z0 = getenv("CONVBENCH_ZP0") && atoi(getenv("CONVBENCH_ZP0")), pad[3] = {!z0, 1, 1};
    const int64_t xs[5] = {1, C, P + 4 * z0, P, P}, ws[5] = {C, C, 3, 3, 3}, w1s[5] = {Co, C, 3, 3, 3}, rs[5] = {1, Co, P, P, P};
    nt X = nt_param("x", 5, xs), W0 = nt_param("w0", 5, ws), W = nt_param("w", 5, w1s), R = nt_param("r", 5, rs);
    nt_init_uniform(X, -1, 1, 1), nt_init_uniform(W0, -0.1, 0.1, 2), nt_init_uniform(W, -0.1, 0.1, 3);
    double best = 1e9;
    for (int it = 0; it < 12; it++) {
        const double t0 = now();
        nt_step_begin();
        nt h = nt_silu(nt_group_norm(nt_conv(X, W0, nullptr, pad, nullptr, 1), 8, nullptr, nullptr, 1e-5));
        nt_assign(R, nt_silu(nt_group_norm(nt_conv(h, W, nullptr, pad, nullptr, 1), 8, nullptr, nullptr, 1e-5)));
        nt_step_end();
        const double t = (now() - t0) * 1e3;
        if (it >= 2 && t < best) best = t;
    }
    printf("qchain P %d C %d Co %d: step min %.3f ms\n", P, C, Co, best);
    nt_free_all();
    return 0;
}

/* -d P C: a U-Net decoder step, conv(silu(gn(cat(trilinear 2x up of a C-channel P/2 volume, a C-channel skip)))) to C, the
   loss sum(silu(gn(y)) U), gradients of the weights, the low volume and the skip: the 2C x C kernels (concat in the staging) */
static int decoder(int P, int C)
{
    const int pad[3] = {1, 1, 1};
    const int64_t ls[5] = {1, C, P / 2, P / 2, P / 2}, ss[5] = {1, C, P, P, P}, ws[5] = {C, 2 * C, 3, 3, 3};
    nt L = nt_param("lo", 5, ls), S = nt_param("skip", 5, ss), W = nt_param("w", 5, ws), U = nt_param("u", 5, ss);
    nt RW = nt_param("rw", 5, ws), RL = nt_param("rl", 5, ls), RS = nt_param("rs", 5, ss);
    nt_init_uniform(L, -1, 1, 1), nt_init_uniform(S, -1, 1, 2), nt_init_uniform(W, -0.1, 0.1, 3), nt_init_uniform(U, -1, 1, 4);
    double best = 1e9;
    for (int it = 0; it < 12; it++) {
        const double t0 = now();
        nt_step_begin();
        nt h = nt_concat(2, (nt[]){nt_upsample_linear(L, (int64_t[]){P, P, P}, 0), S}, 1);
        nt z = nt_silu(nt_group_norm(nt_conv(h, W, nullptr, pad, nullptr, 1), 8, nullptr, nullptr, 1e-5)), g[3];
        nt_grad(nt_sum_all(nt_mul(z, U)), 3, (nt[]){W, L, S}, g);
        nt_assign(RW, g[0]), nt_assign(RL, g[1]), nt_assign(RS, g[2]);
        nt_step_end();
        const double t = (now() - t0) * 1e3;
        if (it >= 2 && t < best) best = t;
    }
    printf("decoder P %d C %d: step min %.3f ms\n", P, C, best);
    nt_free_all();
    return 0;
}

/* -e P Ci Co: an encoder's stride-2 (CONVBENCH_S) 3^3 downsampling conv, Ci -> Co from P^3, its weight gradient alone (the input through
   a ReLU: stored bf16 under NWC_ACT, as a net's). Under NWC_PROFILE=1 the dconv-wgrad kernel is the one */
static int down(int P, int Ci, int Co)
{
    const int S = getenv("CONVBENCH_S") ? atoi(getenv("CONVBENCH_S")) : 2;   /* (CONVBENCH_S=1: a stem's stride-1 conv) */
    const int pad[3] = {1, 1, 1}, st[3] = {S, S, S}, O = (P - 1) / S + 1, N = getenv("CONVBENCH_N") ? atoi(getenv("CONVBENCH_N")) : 1;   /* (the batch) */
    const int64_t xs[5] = {N, Ci, P, P, P}, us[5] = {N, Co, O, O, O}, ws[5] = {Co, Ci, 3, 3, 3};
    nt X = nt_param("x", 5, xs), W = nt_param("w", 5, ws), U = nt_param("u", 5, us), R = nt_param("r", 5, ws);
    const int fwd = getenv("CONVBENCH_DOWN") && !strcmp(getenv("CONVBENCH_DOWN"), "fwd");
    nt Y = fwd ? nt_param("y", 5, (int64_t[]){N, Co, O, O, O}) : nullptr;
    nt_init_uniform(X, -1, 1, 1), nt_init_uniform(W, -0.1, 0.1, 2), nt_init_uniform(U, -1, 1, 3);
    double best = 1e9;
    for (int it = 0; it < 12; it++) {
        const double t0 = now();
        nt_step_begin();
        nt g, y = nt_conv(nt_relu(X), W, st, pad, nullptr, 1);
        if (fwd) nt_assign(Y, nt_relu(y));   /* (CONVBENCH_DOWN=fwd: the forward alone, its output through a ReLU) */
        else nt_grad(nt_sum_all(nt_mul(y, U)), 1, &W, &g), nt_assign(R, g);
        nt_step_end();
        const double t = (now() - t0) * 1e3;
        if (it >= 2 && t < best) best = t;
    }
    printf("down P %d %d -> %d: step min %.3f ms\n", P, Ci, Co, best);
    nt_free_all();
    return 0;
}

/* -l P C: the elementwise maps of a LayerNorm over the channels of a [2, C, P^3] volume (megadv's decoder norm): the input
   through a ReLU, its mean and variance per voxel, (x - mean) rstd g + b, the loss sum(y u); its gradients of x, g and b. Under
   NWC_PROFILE=1 the maps (under NWC_STORE_BF16 the large ones stored bf16, as the net's) */
static int lnorm(int P, int C)
{
    const int64_t xs[5] = {2, C, P, P, P}, cs[5] = {1, C, 1, 1, 1};
    nt X = nt_param("x", 5, xs), U = nt_param("u", 5, xs), G = nt_param("g", 5, cs), Bb = nt_param("b", 5, cs);
    nt RX = nt_param("rx", 5, xs), RG = nt_param("rg", 5, cs), RB = nt_param("rb", 5, cs);
    nt_init_uniform(X, -1, 1, 1), nt_init_uniform(U, -1, 1, 2), nt_init_uniform(G, 0.5, 1.5, 3), nt_init_uniform(Bb, -0.1, 0.1, 4);
    double best = 1e9;
    for (int it = 0; it < 12; it++) {
        const double t0 = now();
        nt_step_begin();
        nt h = nt_relu(X), m = nt_mean(h, 2u, 1), d = nt_sub(h, m), v = nt_mean(nt_mul(d, d), 2u, 1);
        nt y = nt_add(nt_mul(nt_mul(d, nt_rsqrt(nt_adds(v, 1e-6))), G), Bb), g[3];
        nt_grad(nt_sum_all(nt_mul(nt_relu(y), U)), 3, (nt[]){X, G, Bb}, g);
        nt_assign(RX, g[0]), nt_assign(RG, g[1]), nt_assign(RB, g[2]);
        nt_step_end();
        const double t = (now() - t0) * 1e3;
        if (it >= 2 && t < best) best = t;
    }
    printf("lnorm P %d C %d: step min %.3f ms\n", P, C, best);
    nt_free_all();
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 4 && !strcmp(argv[1], "-l")) return lnorm(atoi(argv[2]), atoi(argv[3]));
    if (argc >= 5 && !strcmp(argv[1], "-e")) return down(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
    if (argc >= 4 && !strcmp(argv[1], "-q")) return qchain(atoi(argv[2]), atoi(argv[3]), argc > 4 ? atoi(argv[4]) : atoi(argv[3]));
    if (argc >= 4 && !strcmp(argv[1], "-d")) return decoder(atoi(argv[2]), atoi(argv[3]));
    if (argc >= 4 && !strcmp(argv[1], "-g")) return chain(atoi(argv[2]), atoi(argv[3]), argc > 4 ? (argv[4][0] == 's' ? 1 : argv[4][0] == 't' ? 2 : argv[4][0] == 'p' ? 3 : 0) : 0);
    /* -s: the weights 2:4 sparse along the input channels (nt_sparse24; the forward on the sparse mma under NWC_GEMM=bf16);
       -c C,C,..: the channel counts (default 16,32,64); -f: the forward only */
    int Ps[8] = {128, 256}, nP = 0, cs[8] = {16, 32, 64}, nc = 3, sp = 0, mm = 7;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "-s")) sp = 1;
        else if (!strcmp(argv[i], "-t")) sp = 2;
        else if (!strcmp(argv[i], "-p")) sp = 3;
        else if (!strcmp(argv[i], "-f")) mm = 1;
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) {
            nc = 0;
            for (char *q = argv[++i]; *q && nc < 8; q += *q == ',') cs[nc++] = (int)strtol(q, &q, 10);
        } else if (nP < 8) Ps[nP++] = atoi(argv[i]);
    if (!nP) nP = 2;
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
                    nt y = nt_conv(X, spw(W, sp), nullptr, pad, nullptr, 1), r;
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
