/* freeze: write the papyrus F-full U-Net (docs/nets.md #3, as in volinfer) as a standalone mcc-only program (nt_freeze_write), build
   it with make and check it against the JIT run:
     build/examples/freeze infer <dir> [size=128] [budget MB=0: device]   tiled inference over a zarr volume (<dir>/in), JIT then frozen
     build/examples/freeze train <dir> [patch=32] [steps=5]               training steps from a checkpoint, JIT then frozen
   The frozen program is <dir>/frozen/prog (`prog volume`, `prog train`: see nt_data.h). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "nt.h"
#include "nt_data.h"

enum { L = 4 };
static const int width[L] = {16, 32, 64, 96};
static nt W[64], Gg[64], Bb[64];
static int nw, frozen;

static nt param(const char *pfx, int i, int co, int ci, int k)
{
    char nm[32];
    snprintf(nm, sizeof nm, "%s%d", pfx, i);
    nt w = nt_param(nm, 5, (int64_t[]){co, ci, k, k, k});
    nt_init_he(w, (int64_t)ci * k * k * k, (uint64_t)i + 1);
    return w;
}
static void make(void)
{
    int ci = 1, i = 0;
    for (int l = 0; l < L; l++) {   /* encoder: (down or stem) conv, conv */
        W[i] = param("e", i, width[l], ci, 3), i++;
        W[i] = param("e", i, width[l], width[l], 3), i++;
        ci = width[l];
    }
    for (int l = L - 2; l >= 0; l--)   /* decoder: conv of up + skip, conv */
        W[i] = param("d", i, width[l], width[l + 1] + width[l], 3), i++, W[i] = param("d", i, width[l], width[l], 3), i++;
    W[i] = param("h", i, 1, width[0], 1), i++;
    nw = i;
    for (int j = 0; j < nw - 1; j++) {
        char nm[32];
        const int64_t c = nt_dim(W[j], 0);
        snprintf(nm, sizeof nm, "g%d", j), Gg[j] = nt_param(nm, 1, &c), nt_init_uniform(Gg[j], 1, 1, 0);
        snprintf(nm, sizeof nm, "b%d", j), Bb[j] = nt_param(nm, 1, &c);
    }
}
static nt cgr(nt x, int j, int stride)
{
    const int p[3] = {1, 1, 1}, s[3] = {stride, stride, stride};
    nt y = nt_conv(x, W[j], s, p, nullptr, 1);
    const int g = (int)nt_dim(y, 1) / 8;
    y = frozen ? nt_group_norm_frozen(y, g, Gg[j], Bb[j], nullptr, nullptr, 1e-5) : nt_group_norm(y, g, Gg[j], Bb[j], 1e-5);
    return nt_relu(y);
}
static nt unet(void *ctx, nt x)
{
    (void)ctx;
    nt skip[L], h = x;
    int j = 0;
    for (int l = 0; l < L; l++) {
        h = cgr(h, j++, l ? 2 : 1);
        h = cgr(h, j++, 1);
        skip[l] = h;
    }
    for (int l = L - 2; l >= 0; l--) {
        h = nt_upsample_linear(h, (int64_t[]){nt_dim(skip[l], 2), nt_dim(skip[l], 3), nt_dim(skip[l], 4)}, 0);
        h = cgr(nt_concat(2, (nt[]){h, skip[l]}, 1), j++, 1);
        h = cgr(h, j++, 1);
    }
    return nt_conv(h, W[j], nullptr, nullptr, nullptr, 1);
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}


static void volume(float *v, int64_t n, int64_t s)
{
    for (int64_t i = 0; i < n; i++) {
        const int64_t z = i / (s * s), y = i / s % s, x = i % s;
        v[i] = (float)(sin(0.21 * z + 0.05 * y) + 0.3 * cos(0.13 * x + 0.07 * z));
    }
}

static int run(const char *fmt, const char *a, const char *b, const char *c)
{
    char cmd[3000];
    snprintf(cmd, sizeof cmd, fmt, a, b, c);
    return system(cmd);
}

int main(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: freeze infer|train <dir> [size|patch] [budget MB|steps]\n"), 2;
    const int train = !strcmp(argv[1], "train");
    const char *dir = argv[2];
    char fdir[1100], zin[1100], zout[1100], ck[1100];
    snprintf(fdir, sizeof fdir, "%s/frozen", dir), snprintf(zin, sizeof zin, "%s/in", dir), snprintf(zout, sizeof zout, "%s/out", dir);
    snprintf(ck, sizeof ck, "%s/init.nwc", dir);
    mkdir(dir, 0755);
    make();
    if (!train) {
        frozen = 1;
        const int64_t s = argc > 3 ? atoll(argv[3]) : 128, n = s * s * s;
        float *v = malloc((size_t)n * sizeof *v), *out = malloc((size_t)n * sizeof *out), *fz = malloc((size_t)n * sizeof *fz);
        volume(v, n, s);
        nt_arr *a = nullptr;
        if (nt_zarr_write(zin, (int64_t[]){s, s, s}, (int64_t[]){64, 64, 64}, v) || !(a = nt_arr_open(zin))) return fprintf(stderr, "zarr %s\n", zin), 1;
        nt_vol_opts o = {.cin = 1, .arr = &a, .dst = out, .vram = argc > 4 ? atoll(argv[4]) << 20 : 0, .verbose = 1};
        nt_freeze_begin();
        if (nt_infer_volume(unet, nullptr, &o)) return 1;   /* the JIT run, which also compiles the tile program */
        if (nt_freeze_write(fdir, &(nt_freeze_opts){.volume = &o})) return 1;
        printf("JIT: tile %lldx%lldx%lld, %lld tiles, %.3g voxels/s (first tile %.1f s)\n", (long long)o.tile_used[0], (long long)o.tile_used[1],
               (long long)o.tile_used[2], (long long)o.ntiles, o.voxels_per_s, o.first_s);
        if (run("make -s -C %s", fdir, "", "")) return 1;
        const double t0 = now();
        if (run("%s/prog volume --out %s %s", fdir, zout, zin)) return 1;
        printf("frozen: %.1f s in all\n", now() - t0);
        snprintf(ck, sizeof ck, "%s/0", zout);
        nt_arr *b = nt_arr_open(ck);
        if (!b || nt_arr_read(b, (int64_t[]){0, 0, 0, s, s, s}, NT_D_F32, fz)) return fprintf(stderr, "reading %s\n", ck), 1;
        double m = 0, e = 0;
        for (int64_t i = 0; i < n; i++) m = fmax(m, fabs(out[i])), e = fmax(e, fabs(out[i] - fz[i]));
        printf("max |JIT - frozen| / max |JIT| = %.2e\n", e / (m + 1e-30));
        nt_arr_close(a), nt_arr_close(b);
        return !(e <= 1e-5 * m);
    }
    const int64_t P = argc > 3 ? atoll(argv[3]) : 32, n = P * P * P;
    const int steps = argc > 4 ? atoi(argv[4]) : 5;
    float *v = malloc((size_t)n * sizeof *v), *t = malloc((size_t)n * sizeof *t);
    volume(v, n, P);
    for (int64_t i = 0; i < n; i++) t[i] = v[i] > 0.5f;
    nt ps[192];
    int np = 0;
    for (int j = 0; j < nw; j++) ps[np++] = W[j];
    for (int j = 0; j < nw - 1; j++) ps[np++] = Gg[j], ps[np++] = Bb[j];
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, np, ps);
    if (nt_save_opt(ck, &o)) return 1;
    float loss[64];
    if (steps > 64) return 1;
    nt_freeze_begin();
    for (int s = 0; s < steps; s++) {
        nt_step_begin();
        nt x = nt_input(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, v), y = nt_input(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, t);
        nt_name(x, "x"), nt_name(y, "y");
        nt l = nt_soft_bce_dice(unet(nullptr, x), y, nullptr, 1, 1);
        nt_name(l, "loss");
        nt g[192];
        nt_grad(l, np, ps, g);
        nt_opt_step(&o, g);
        nt_out(l, &loss[s]);
        nt_step_end();
    }
    if (nt_freeze_write(fdir, &(nt_freeze_opts){.opt = &o})) return 1;
    if (run("make -s -C %s", fdir, "", "")) return 1;
    snprintf(zout, sizeof zout, "%s/train.log", dir);
    char cmd[3300];
    snprintf(cmd, sizeof cmd, "%s/prog train --ckpt %s --steps %d > %s", fdir, ck, steps, zout);
    if (system(cmd)) return 1;
    FILE *f = fopen(zout, "r");
    double e = 0;
    for (int s = 0; f && s < steps; s++) {
        int st;
        char nm[64];
        float fl;
        if (fscanf(f, "step %d %63s %f\n", &st, nm, &fl) != 3) return 1;
        printf("step %d loss JIT %.6f frozen %.6f\n", s, loss[s], fl);
        e = fmax(e, fabs(fl - loss[s]) / fabs(loss[s]));
    }
    printf("max relative loss difference %.2e\n", e);
    return !(e <= 1e-3);
}
