/* tinyconv: a three-layer 3D conv net learns to segment noisy sheets in a 16^3 volume (a miniature of the scroll problem).
   build/examples/tinyconv [steps] [-c C] [-s K | -t K | -p K]   (NWC_DEVICES=n: n data parallel replicas of N each, the loss their mean)
   -c: C channels (default 8); -s K: the second and third convs' weights 2:4 sparse along their input channels (nt_sparse24)
   from step K on (0: from the start); -t K: the second conv's transposable (nt_sparse24t: its data gradient sparse too);
   -p K: pair-wise 4:8 (nt_sparse48p); the mean loss of the last 20 steps is printed at the end */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nt.h"

enum { N = 2, S = 16 };
static int C = 8;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* a volume with two tilted sheets of value ~1 in noise, and its mask */
static void sample(uint64_t seed, int nb, float *x, int32_t *y)
{
    srand((unsigned)seed);
    for (int n = 0; n < nb; n++) {
        const double a = (rand() % 100) / 300.0, b = (rand() % 100) / 300.0, z0 = 3 + rand() % 4, z1 = 9 + rand() % 4;
        for (int z = 0; z < S; z++)
            for (int yy = 0; yy < S; yy++)
                for (int xx = 0; xx < S; xx++) {
                    const int i = ((n * S + z) * S + yy) * S + xx;
                    const double s0 = z0 + a * yy + b * xx, s1 = z1 - b * yy + a * xx;
                    const int on = fabs(z - s0) < 1 || fabs(z - s1) < 1;
                    y[i] = on;
                    x[i] = (float)(on * 1.0 + ((rand() % 1000) / 1000.0 - 0.5) * 1.2);
                }
    }
}

int main(int argc, char **argv)
{
    int steps = 60, spk = -1, spm = 0;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "-c") && i + 1 < argc) C = atoi(argv[++i]);
        else if ((!strcmp(argv[i], "-s") || !strcmp(argv[i], "-t") || !strcmp(argv[i], "-p")) && i + 1 < argc) spm = argv[i][1], spk = atoi(argv[++i]);
        else steps = atoi(argv[i]);
    double tail = 0;
    int ntail = 0;
    const int pad[3] = {1, 1, 1};
    nt w1 = nt_param("w1", 5, (int64_t[]){C, 1, 3, 3, 3}), b1 = nt_param("b1", 1, (int64_t[]){C});
    nt w2 = nt_param("w2", 5, (int64_t[]){C, C, 3, 3, 3}), b2 = nt_param("b2", 1, (int64_t[]){C});
    nt w3 = nt_param("w3", 5, (int64_t[]){2, C, 1, 1, 1}), b3 = nt_param("b3", 1, (int64_t[]){2});
    nt_init_he(w1, 27, 1), nt_init_he(w2, 27 * C, 2), nt_init_he(w3, C, 3);
    nt ps[6] = {w1, b1, w2, b2, w3, b3};
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 6, ps);
    o.lr = 0.01;
    const int nd = nt_devices(), nb = N * nd;   /* the global batch */
    static float logit[N * 2 * S * S * S];
    float *x = malloc(sizeof(float) * nb * S * S * S);
    int32_t *y = malloc(sizeof(int32_t) * nb * S * S * S);
    const int64_t xs[5] = {nb, 1, S, S, S}, ys[4] = {nb, S, S, S}, bs[5] = {1, C, 1, 1, 1}, b3s[5] = {1, 2, 1, 1, 1};
    double best = 1e9;   /* the fastest step (step_begin to step_end) after 3 warmups */
    for (int s = 0; s < steps; s++) {
        sample((uint64_t)s, nb, x, y);
        const double t0 = now();
        nt_step_begin();
        nt X = nt_input_split(NT_F32, 5, xs, x), Y = nt_input_split(NT_I32, 4, ys, y);
        nt h = nt_relu(nt_add(nt_conv(X, w1, nullptr, pad, nullptr, 1), nt_reshape(b1, 5, bs)));
        const int sp = spk >= 0 && s >= spk;
        nt sw2 = !sp ? w2 : spm == 't' ? nt_sparse24t(w2) : spm == 'p' ? nt_sparse48p(w2, 1) : nt_sparse24(w2, 1);
        nt sw3 = !sp ? w3 : spm == 'p' ? nt_sparse48p(w3, 1) : nt_sparse24(w3, 1);
        h = nt_relu(nt_add(nt_conv(h, sw2, nullptr, pad, nullptr, 1), nt_reshape(b2, 5, bs)));
        nt z = nt_add(nt_conv(h, sw3, nullptr, nullptr, nullptr, 1), nt_reshape(b3, 5, b3s));   /* [N][2][S][S][S] */
        nt loss = nt_mean_all(nt_cross_entropy(nt_permute(z, (int[]){0, 2, 3, 4, 1}), Y));
        nt g[6];
        nt_grad(loss, 6, ps, g);
        nt_opt_step(&o, g);
        float l;
        nt_out(loss, &l);
        if (nd == 1) nt_out(z, logit);   /* (with replicas an output is their mean: the dice is left out) */
        nt_step_end();
        if (s >= 3 && now() - t0 < best) best = now() - t0;
        if (s >= steps - 20) tail += l, ntail++;
        int tp = 0, fp = 0, fn = 0;
        for (int n = 0; n < N; n++)
            for (int v = 0; v < S * S * S; v++) {
                const int p = logit[(n * 2 + 1) * S * S * S + v] > logit[n * 2 * S * S * S + v], t = y[n * S * S * S + v];
                tp += p && t, fp += p && !t, fn += !p && t;
            }
        if (s % 10 == 0 || s == steps - 1) {
            if (nd == 1) printf("step %3d  loss %.4f  dice %.3f\n", s, l, 2.0 * tp / (2.0 * tp + fp + fn + 1e-9));
            else printf("step %3d  loss %.4f\n", s, l);
        }
    }
    if (spk >= 0 || C != 8) printf("mean loss of the last %d steps %.4f\n", ntail, tail / (ntail ? ntail : 1));
    if (steps > 3) printf("min step %.3f ms (%d replica%s, %.0f samples/s)\n", best * 1e3, nd, nd > 1 ? "s" : "", nb / best);
    free(x), free(y);
    nt_opt_free(&o);
    nt_free_all();
    return 0;
}
