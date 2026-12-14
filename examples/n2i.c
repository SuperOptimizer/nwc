/* n2i: a Noise2Inverse denoiser for split-projection CT reconstructions (recon's vol --split 2 --part 0|1 --f32): a small 3-D
   U-Net learns to map one part's reconstruction to the other's (independent noise and view aliasing, the same structure). Applied to
   each part separately, the denoised parts keep independent noise (their split-half measures stay valid); the volume is their mean.
     n2i train MODEL STEPS nz,ny,nx PREFIX...    PREFIX_0.f32 / PREFIX_1.f32: raw f32 [nz][ny][nx] pairs (1/cm); MODEL: nwc checkpoint
     n2i infer MODEL nz,ny,nx IN.f32 OUT.f32     tiled whole-volume inference (nt_infer_volume), throughput printed
   The net: 3 levels of two 3^3 convs (widths W, 2W, 4W; leaky ReLU 0.1), max-pool down, trilinear up + concat, a 1^3 head added to
   the input (a residual); no normalisation, so tiled inference is exact. Values are scaled by 1/0.05 cm inside. N2I_W sets W (24). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nt.h"
#include "nt_data.h"

static const float SCALE = 0.05f;
static int Wd = 24;
static nt P[32];
static int np;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static nt mk(int co, int ci, int k)
{
    char nm[16];
    snprintf(nm, sizeof nm, "w%d", np);
    nt w = nt_param(nm, 5, (int64_t[]){co, ci, k, k, k});
    nt_init_he(w, (int64_t)ci * k * k * k, (uint64_t)np + 1);
    P[np++] = w;
    snprintf(nm, sizeof nm, "b%d", np);
    nt b = nt_param(nm, 1, (int64_t[]){co});
    P[np++] = b;
    return w;
}
static void make(void)
{
    const int w = Wd;
    mk(w, 1, 3), mk(w, w, 3);                 /* e1 */
    mk(2 * w, w, 3), mk(2 * w, 2 * w, 3);     /* e2 */
    mk(4 * w, 2 * w, 3), mk(4 * w, 4 * w, 3); /* e3 */
    mk(2 * w, 6 * w, 3), mk(2 * w, 2 * w, 3); /* d2: up(e3) + e2 */
    mk(w, 3 * w, 3), mk(w, w, 3);             /* d1: up(d2) + e1 */
    mk(1, w, 1);                              /* head */
}
static nt cl(nt x, int i)
{
    const int p[3] = {1, 1, 1};
    nt y = nt_conv(x, P[2 * i], nullptr, p, nullptr, 1);
    y = nt_add(y, nt_reshape(P[2 * i + 1], 5, (int64_t[]){1, nt_dim(y, 1), 1, 1, 1}));
    return nt_max(y, nt_muls(y, 0.1f));
}
static nt up(nt h, nt like) { return nt_upsample_linear(h, (int64_t[]){nt_dim(like, 2), nt_dim(like, 3), nt_dim(like, 4)}, 0); }
static nt net(void *ctx, nt x)   /* x [N][1][d][h][w] in 1/cm; d, h, w multiples of 4 */
{
    (void)ctx;
    const int k2[3] = {2, 2, 2};
    nt s = nt_muls(x, 1.0f / SCALE);
    nt a = cl(cl(s, 0), 1);
    nt b = cl(cl(nt_max_pool(a, k2, nullptr, nullptr), 2), 3);
    nt c = cl(cl(nt_max_pool(b, k2, nullptr, nullptr), 4), 5);
    b = cl(cl(nt_concat(2, (nt[]){up(c, b), b}, 1), 6), 7);
    a = cl(cl(nt_concat(2, (nt[]){up(b, a), a}, 1), 8), 9);
    nt o = nt_conv(a, P[20], nullptr, nullptr, nullptr, 1);
    o = nt_add(o, nt_reshape(P[21], 5, (int64_t[]){1, 1, 1, 1, 1}));
    return nt_muls(nt_add(s, o), SCALE);
}

static float *rd(const char *p, size_t n)
{
    FILE *f = fopen(p, "rb");
    float *v = f ? malloc(n * sizeof *v) : nullptr;
    if (!f || fread(v, sizeof *v, n, f) != n) return fprintf(stderr, "n2i: cannot read %s\n", p), exit(1), nullptr;
    fclose(f);
    return v;
}
static uint64_t rng(uint64_t *s)
{
    *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17;
    return *s;
}

static int train(const char *model, int steps, const int64_t *sh, int nb, char **pre)
{
    enum { B = 4, Pt = 64 };
    const size_t n = (size_t)sh[0] * sh[1] * sh[2], pv = (size_t)Pt * Pt * Pt;
    float **A = malloc(sizeof(float *) * nb), **Bv = malloc(sizeof(float *) * nb);
    char p[1024];
    for (int i = 0; i < nb; i++) {
        snprintf(p, sizeof p, "%s_0.f32", pre[i]), A[i] = rd(p, n);
        snprintf(p, sizeof p, "%s_1.f32", pre[i]), Bv[i] = rd(p, n);
    }
    printf("n2i: training on %d pairs of %lldx%lldx%lld, %d steps of %d x %d^3, width %d\n", nb, (long long)sh[0], (long long)sh[1], (long long)sh[2],
           steps, B, Pt, Wd);
    make();
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, np, P);
    o.lr = 2e-4, o.wd = 0;
    float *x = malloc(sizeof(float) * B * pv), *y = malloc(sizeof(float) * B * pv);
    uint64_t s = 0x9e3779b97f4a7c15ull;
    double run = 0, t0 = now();
    for (int it = 0; it < steps; it++) {
        for (int b = 0; b < B; b++) {   /* a random crop of a random pair, either direction, rotated by k quarter turns in-plane */
            const int i = (int)(rng(&s) % nb), sw = rng(&s) & 1, k = (int)(rng(&s) & 3);
            const int64_t z0 = rng(&s) % (sh[0] - Pt + 1), y0 = rng(&s) % (sh[1] - Pt + 1), x0 = rng(&s) % (sh[2] - Pt + 1);
            const float *u = sw ? Bv[i] : A[i], *v = sw ? A[i] : Bv[i];
            for (int zz = 0; zz < Pt; zz++)
                for (int yy = 0; yy < Pt; yy++)
                    for (int xx = 0; xx < Pt; xx++) {
                        int ry = yy, rx = xx;
                        for (int r = 0; r < k; r++) { const int t = ry; ry = rx, rx = Pt - 1 - t; }
                        const size_t src = ((size_t)(z0 + zz) * sh[1] + (y0 + ry)) * sh[2] + (x0 + rx), dst = (size_t)b * pv + ((size_t)zz * Pt + yy) * Pt + xx;
                        x[dst] = u[src], y[dst] = v[src];
                    }
        }
        nt_step_begin();
        nt X = nt_input(NT_F32, 5, (int64_t[]){B, 1, Pt, Pt, Pt}, x), Y = nt_input(NT_F32, 5, (int64_t[]){B, 1, Pt, Pt, Pt}, y);
        nt loss = nt_mse(nt_muls(net(nullptr, X), 1.0f / SCALE), nt_muls(Y, 1.0f / SCALE));
        nt g[32];
        nt_grad(loss, np, P, g);
        nt_opt_step(&o, g);
        float l;
        nt_out(loss, &l);
        nt_step_end();
        run = it ? 0.98 * run + 0.02 * l : l;
        if (it % 500 == 0 || it == steps - 1) printf("step %d loss %.5f (%.0f s)\n", it, run, now() - t0), fflush(stdout);
    }
    if (nt_save(model)) return fprintf(stderr, "n2i: cannot save %s\n", model), 1;
    printf("n2i: saved %s after %.0f s (%.1f ms a step)\n", model, now() - t0, (now() - t0) / steps * 1e3);
    return 0;
}

static int infer(const char *model, const int64_t *sh, const char *in, const char *out)
{
    make();
    if (nt_load(model)) return fprintf(stderr, "n2i: cannot load %s\n", model), 1;
    const size_t n = (size_t)sh[0] * sh[1] * sh[2];
    float *v = rd(in, n), *o = malloc(n * sizeof *o);
    nt_vol_opts op = {.cin = 1, .src = v, .shape = {sh[0], sh[1], sh[2]}, .dst = o, .verbose = 1};
    const double t0 = now();
    if (nt_infer_volume(net, nullptr, &op)) return 1;
    FILE *f = fopen(out, "wb");
    if (!f || fwrite(o, sizeof *o, n, f) != n || fclose(f)) return fprintf(stderr, "n2i: cannot write %s\n", out), 1;
    printf("n2i: %s: tile %lldx%lldx%lld (halo %lld), %lld tiles, %s; %.3g voxels/s after the first tile (%.1f s), %.1f s in all\n", in,
           (long long)op.tile_used[0], (long long)op.tile_used[1], (long long)op.tile_used[2], (long long)op.halo_lo[0], (long long)op.ntiles,
           op.exact ? "exact" : "approximate", op.voxels_per_s, op.first_s, now() - t0);
    return 0;
}

int main(int argc, char **argv)
{
    if (getenv("N2I_W")) Wd = atoi(getenv("N2I_W"));
    int64_t sh[3] = {0};
    if (argc > 4 && !strcmp(argv[1], "train") && sscanf(argv[4], "%lld,%lld,%lld", (long long *)&sh[0], (long long *)&sh[1], (long long *)&sh[2]) == 3)
        return train(argv[2], atoi(argv[3]), sh, argc - 5, argv + 5);
    if (argc == 6 && !strcmp(argv[1], "infer") && sscanf(argv[3], "%lld,%lld,%lld", (long long *)&sh[0], (long long *)&sh[1], (long long *)&sh[2]) == 3)
        return infer(argv[2], sh, argv[4], argv[5]);
    fprintf(stderr, "usage: n2i train MODEL STEPS nz,ny,nx PREFIX... | n2i infer MODEL nz,ny,nx IN.f32 OUT.f32\n");
    return 2;
}
