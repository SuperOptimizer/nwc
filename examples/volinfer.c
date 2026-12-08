/* volinfer: whole-volume inference and memory-budgeted training of the papyrus F-full U-Net (docs/nets.md #3: widths 16 32 64
   96, two 3^3 convs a level, stride-2 down, trilinear up + concat, 1^3 head; GN, frozen for inference).
     build/examples/volinfer infer [size=256] [budget MB=0: device] [zarr dir: written there first, then read]
     build/examples/volinfer train [patch=128] [budget MB=0: none] [steps=5] */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static void volume(float *v, int64_t n, int64_t s)
{
    for (int64_t i = 0; i < n; i++) {
        const int64_t z = i / (s * s), y = i / s % s, x = i % s;
        v[i] = (float)(sin(0.21 * z + 0.05 * y) + 0.3 * cos(0.13 * x + 0.07 * z));
    }
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv)
{
    const int train = argc > 1 && !strcmp(argv[1], "train");
    make();
    if (!train) {
        frozen = 1;
        const int64_t s = argc > 2 ? atoll(argv[2]) : 256, n = s * s * s;
        float *v = malloc((size_t)n * sizeof *v), *out = malloc((size_t)n * sizeof *out);
        volume(v, n, s);
        nt_vol_opts o = {.cin = 1, .src = v, .shape = {s, s, s}, .dst = out, .vram = argc > 3 ? atoll(argv[3]) << 20 : 0, .verbose = 1};
        nt_arr *a = nullptr;
        if (argc > 4) {   /* through a zarr on disk */
            if (nt_zarr_write(argv[4], o.shape, (int64_t[]){64, 64, 64}, v) || !(a = nt_arr_open(argv[4]))) return fprintf(stderr, "zarr %s\n", argv[4]), 1;
            o.arr = &a, o.src = nullptr;
        }
        if (nt_infer_volume(unet, nullptr, &o)) return 1;
        double m = 0;
        for (int64_t i = 0; i < n; i++) m += out[i];
        printf("volinfer: %lld^3: halo %lld/%lld, period %lld, %s; tile %lldx%lldx%lld, %lld tiles, device %.0f MB (budget %.0f MB); %.3g voxels/s "
               "(first tile %.1f s, analysis %.1f s); mean %.4f\n",
               (long long)s, (long long)o.halo_lo[0], (long long)o.halo_hi[0], (long long)o.align[0], o.exact ? "exact" : "approximate",
               (long long)o.tile_used[0], (long long)o.tile_used[1], (long long)o.tile_used[2], (long long)o.ntiles, o.peak_bytes / 1048576.0,
               o.vram / 1048576.0, o.voxels_per_s, o.first_s, o.analyse_s, m / n);
        if (a) nt_arr_close(a);
        return 0;
    }
    const int64_t P = argc > 2 ? atoll(argv[2]) : 128, n = P * P * P;
    nt_set_vram(argc > 3 ? atoll(argv[3]) << 20 : 0);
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
    double t0 = 0;
    for (int s = 0; s < steps; s++) {
        if (s == 2) t0 = now();
        nt_step_begin();
        nt x = nt_input(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, v), y = nt_input(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, t);
        nt loss = nt_soft_bce_dice(unet(nullptr, x), y, nullptr, 1, 1);
        nt g[192];
        nt_grad(loss, np, ps, g);
        nt_opt_step(&o, g);
        float l;
        nt_out(loss, &l);
        nt_step_end();
        printf("step %d loss %.5f\n", s, l);
    }
    const nt_mem_info m = nt_mem_last();
    printf("volinfer train P%lld: buffers %.0f MB, live peak %.0f MB, arena %.0f MB + parameters %.1f MB (budget %.0f MB): %d recomputed, %d offloaded "
           "(%.0f MB host); %.1f ms a step\n",
           (long long)P, m.naive / 1048576.0, m.live / 1048576.0, m.arena / 1048576.0, m.params / 1048576.0, m.budget / 1048576.0, m.recompute,
           m.offload, m.host / 1048576.0, steps > 2 ? (now() - t0) / (steps - 2) * 1e3 : 0);
    return 0;
}
