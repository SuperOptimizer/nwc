/* n2i: a Noise2Inverse denoiser for split-projection CT reconstructions (recon's vol --split 2 --part 0|1 --f32): a small 3-D
   U-Net learns to map one part's reconstruction to the other's (independent noise and view aliasing, the same structure). Applied to
   each part separately, the denoised parts keep independent noise (their split-half measures stay valid); the volume is their mean.
     n2i train MODEL STEPS nz,ny,nx PREFIX...    PREFIX_0.f32 / PREFIX_1.f32: raw f32 [nz][ny][nx] pairs (1/cm); MODEL: nwc checkpoint
     n2i infer MODEL nz,ny,nx IN.f32 OUT.f32     tiled whole-volume inference (nt_infer_volume), throughput printed
     n2i volume MODEL IN.zarr OUT.zarr           recon's u8 volume (vol's output: attributes recon.lo_per_cm / hi_per_cm) denoised
                                                   in one pass into a u8 zarr of the same shape, window and attributes (blosc-zstd)
   Options (any mode, after the mode's arguments): --width W (16; the checkpoint's), --blend B: add back B of the high band (the
   residual x - f(x) less its sigma-1 Gaussian) of what the net removed (volume: 0.25, else 0), --below L: tiles whose input is all
   <= L u8 levels (air, the area outside the scanned disc) are not run and keep the input (volume: 110)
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
static int Wd = 16;
static float Blend = -1, Lo, Kc = 1;   /* blend-back fraction; the input's map to 1/cm: lo + Kc x (u8: Kc = (hi - lo) / 255; f32: 0, 1) */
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
    nt s = nt_muls(nt_adds(nt_muls(x, Kc), Lo), 1.0f / SCALE);
    nt a = cl(cl(s, 0), 1);
    nt b = cl(cl(nt_max_pool(a, k2, nullptr, nullptr), 2), 3);
    nt c = cl(cl(nt_max_pool(b, k2, nullptr, nullptr), 4), 5);
    b = cl(cl(nt_concat(2, (nt[]){up(c, b), b}, 1), 6), 7);
    a = cl(cl(nt_concat(2, (nt[]){up(b, a), a}, 1), 8), 9);
    nt o = nt_conv(a, P[20], nullptr, nullptr, nullptr, 1);
    o = nt_add(o, nt_reshape(P[21], 5, (int64_t[]){1, 1, 1, 1, 1}));
    nt f = nt_add(s, o);
    if (Blend > 0) {   /* f + Blend (r - G r), r = s - f the removed part, G a separable Gaussian (sigma 1 voxel, 7 taps) */
        static float g[7];
        if (!g[3]) {
            double t = 0;
            for (int i = 0; i < 7; i++) t += g[i] = (float)exp(-0.5 * (i - 3) * (i - 3));
            for (int i = 0; i < 7; i++) g[i] /= (float)t;
        }
        const int pz[3] = {3, 0, 0}, py[3] = {0, 3, 0}, px[3] = {0, 0, 3};
        nt r = nt_sub(s, f), G = r;
        G = nt_conv(G, nt_input(NT_F32, 5, (int64_t[]){1, 1, 7, 1, 1}, g), nullptr, pz, nullptr, 1);
        G = nt_conv(G, nt_input(NT_F32, 5, (int64_t[]){1, 1, 1, 7, 1}, g), nullptr, py, nullptr, 1);
        G = nt_conv(G, nt_input(NT_F32, 5, (int64_t[]){1, 1, 1, 1, 7}, g), nullptr, px, nullptr, 1);
        f = nt_add(f, nt_muls(nt_sub(r, G), Blend));
    }
    return nt_muls(f, SCALE);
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

/* ---- volume mode: recon's u8 zarr in, u8 zarr out ---- */
#include <blosc.h>
#include <sys/stat.h>
static float Below = 110;
static char *slurp(const char *p)
{
    FILE *f = fopen(p, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    rewind(f);
    char *s = malloc((size_t)n + 1);
    s[fread(s, 1, (size_t)n, f)] = 0;
    fclose(f);
    return s;
}
static int attr_num(const char *s, const char *key, double *v)
{
    const char *p = s ? strstr(s, key) : nullptr;
    return p && (p = strchr(p + strlen(key), ':')) && sscanf(p + 1, "%lf", v) == 1 ? 0 : -1;
}
static int put(const char *dir, const char *name, const void *d, size_t n)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    char *slash = strrchr(p, '/');
    for (char *q = p + strlen(dir) + 1; q <= slash; q++)
        if (*q == '/') *q = 0, mkdir(p, 0775), *q = '/';
    FILE *f = fopen(p, "wb");
    return !f || fwrite(d, 1, n, f) != n || fclose(f) ? -1 : 0;
}
static int volume(const char *model, const char *in, const char *out)
{
    enum { CZ = 128, HALO = 32 };   /* output chunks; input halo of a block (the net's field is 26-29 voxels) */
    const int64_t ZB = getenv("N2I_ZB") ? atoll(getenv("N2I_ZB")) / CZ * CZ : 256;   /* block depth (a multiple of 128) */
    char p[1200];
    snprintf(p, sizeof p, "%s/.zattrs", in);
    char *at = slurp(p);
    double lo, hi;
    if (attr_num(at, "\"lo_per_cm\"", &lo) || attr_num(at, "\"hi_per_cm\"", &hi)) return fprintf(stderr, "n2i: %s: no recon window in .zattrs\n", in), 1;
    nt_arr *a = nt_arr_open(in);
    if (!a) return fprintf(stderr, "n2i: %s: %s\n", in, nt_data_error()), 1;
    int64_t sh[3];
    nt_arr_shape(a, sh);
    nt_arr_cache(a, 0);
    make();
    if (nt_load(model)) return fprintf(stderr, "n2i: cannot load %s\n", model), 1;
    Lo = (float)lo, Kc = (float)((hi - lo) / 255);
    mkdir(out, 0775);
    char z[512];
    snprintf(z, sizeof z, "{\"chunks\": [%d, %d, %d], \"compressor\": {\"blocksize\": 0, \"clevel\": 1, \"cname\": \"zstd\", \"id\": \"blosc\", \"shuffle\": 1}, "
                          "\"dimension_separator\": \"/\", \"dtype\": \"|u1\", \"fill_value\": 0, \"filters\": null, \"order\": \"C\", \"shape\": [%lld, %lld, %lld], \"zarr_format\": 2}\n",
             CZ, CZ, CZ, (long long)sh[0], (long long)sh[1], (long long)sh[2]);
    if (put(out, ".zarray", z, strlen(z)) || put(out, ".zattrs", at, strlen(at))) return fprintf(stderr, "n2i: cannot write %s\n", out), 1;
    blosc_init();
    const int64_t YB = getenv("N2I_YB") ? atoll(getenv("N2I_YB")) : 512;   /* rows a block (blocks: ZB slices x YB rows x all columns, + the halo) */
    const double t0 = now();
    double run_s = 0, vox = 0;
    int64_t skipped = 0, ran = 0;
    for (int64_t z0 = 0; z0 < sh[0]; z0 += ZB)
        for (int64_t y0 = 0; y0 < sh[1]; y0 += YB) {
            const int64_t zc = sh[0] - z0 < ZB ? sh[0] - z0 : ZB, yc = sh[1] - y0 < YB ? sh[1] - y0 : YB;
            const int64_t za = z0 - HALO > 0 ? z0 - HALO : 0, zb = z0 + zc + HALO < sh[0] ? z0 + zc + HALO : sh[0];
            const int64_t ya = y0 - HALO > 0 ? y0 - HALO : 0, yb = y0 + yc + HALO < sh[1] ? y0 + yc + HALO : sh[1];
            const int64_t bz = zb - za, by = yb - ya, n = bz * by * sh[2];
            float *v = malloc((size_t)n * 4), *o = malloc((size_t)n * 4);
            if (nt_arr_read(a, (int64_t[]){za, ya, 0, bz, by, sh[2]}, NT_D_F32, v)) return fprintf(stderr, "n2i: read: %s\n", nt_data_error()), 1;
            nt_vol_opts op = {.cin = 1, .src = v, .shape = {bz, by, sh[2]}, .dst = o, .skip_below = 1, .below = Below};
            const double t1 = now();
            if (nt_infer_volume(net, nullptr, &op)) return 1;
            run_s += now() - t1, vox += (double)n, skipped += op.tiles_skipped, ran += op.tiles_run;
            /* the core back to u8; skipped tiles (output exactly 0) keep the input */
            uint8_t *u = malloc((size_t)zc * yc * sh[2]);
            for (int64_t k = 0; k < zc; k++)
                for (int64_t j = 0; j < yc; j++) {
                    const size_t s0 = ((size_t)(z0 - za + k) * by + (size_t)(y0 - ya + j)) * sh[2];
                    uint8_t *d = u + ((size_t)k * yc + j) * sh[2];
                    for (int64_t i = 0; i < sh[2]; i++) {
                        const float y = o[s0 + i];
                        if (y == 0.0f) d[i] = (uint8_t)(v[s0 + i] + 0.5f);
                        else {
                            const float q = (y - Lo) / Kc + 0.5f;
                            d[i] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
                        }
                    }
                }
            /* chunks of the block: 128^3 (the edge ones smaller in content, written whole) */
            const size_t cn = (size_t)CZ * CZ * CZ;
            uint8_t *c = malloc(cn), *e = malloc(cn + BLOSC_MAX_OVERHEAD);
            for (int64_t cz = 0; cz < zc; cz += CZ)
            for (int64_t cy = 0; cy < yc; cy += CZ)
                for (int64_t cx = 0; cx < sh[2]; cx += CZ) {
                    memset(c, 0, cn);
                    for (int64_t k = 0; k < CZ && cz + k < zc; k++)
                        for (int64_t j = 0; j < CZ && cy + j < yc; j++) {
                            const int64_t w = sh[2] - cx < CZ ? sh[2] - cx : CZ;
                            memcpy(c + ((size_t)k * CZ + j) * CZ, u + ((size_t)(cz + k) * yc + cy + j) * sh[2] + cx, (size_t)w);
                        }
                    const int en = blosc_compress_ctx(1, 1, 1, cn, c, e, cn + BLOSC_MAX_OVERHEAD, "zstd", 0, 1);
                    char nm[96];
                    snprintf(nm, sizeof nm, "%lld/%lld/%lld", (long long)((z0 + cz) / CZ), (long long)((y0 + cy) / CZ), (long long)(cx / CZ));
                    if (en <= 0 || put(out, nm, e, (size_t)en)) return fprintf(stderr, "n2i: cannot write chunk %s\n", nm), 1;
                }
            free(c), free(e), free(u), free(v), free(o);
            printf("n2i: slices %lld..%lld rows %lld..%lld: tiles %lldx%lldx%lld, %lld run, %lld skipped; %.0f s so far\n", (long long)z0, (long long)(z0 + zc - 1),
                   (long long)y0, (long long)(y0 + yc - 1), (long long)op.tile_used[0], (long long)op.tile_used[1], (long long)op.tile_used[2], (long long)op.tiles_run, (long long)op.tiles_skipped, now() - t0);
            fflush(stdout);
        }
    printf("n2i: %s -> %s: %lldx%lldx%lld, %lld tiles run, %lld skipped; net %.0f s (%.3g input voxels/s), all %.0f s\n", in, out, (long long)sh[0],
           (long long)sh[1], (long long)sh[2], (long long)ran, (long long)skipped, run_s, vox / run_s, now() - t0);
    nt_arr_close(a), free(at);
    return 0;
}

int main(int argc, char **argv)
{
    setenv("NWC_UP_FUSE", "1", 0);   /* (the decoder's 2x upsamples as shifted reads, not matmuls: lib/ops.c up2) */
    if (getenv("N2I_W")) Wd = atoi(getenv("N2I_W"));
    for (int i = 1; i + 1 < argc; i++)   /* options, taken out of argv */
        if (!strcmp(argv[i], "--width") || !strcmp(argv[i], "--blend") || !strcmp(argv[i], "--below")) {
            const double v = atof(argv[i + 1]);
            if (argv[i][2] == 'w') Wd = (int)v;
            else if (argv[i][3] == 'l') Blend = (float)v;
            else Below = (float)v;
            for (int j = i; j + 2 <= argc; j++) argv[j] = argv[j + 2];
            argc -= 2, i--;
        }
    if (argc == 5 && !strcmp(argv[1], "volume")) {
        if (Blend < 0) Blend = 0.25f;
        return volume(argv[2], argv[3], argv[4]);
    }
    if (Blend < 0) Blend = 0;
    int64_t sh[3] = {0};
    if (argc > 4 && !strcmp(argv[1], "train") && sscanf(argv[4], "%lld,%lld,%lld", (long long *)&sh[0], (long long *)&sh[1], (long long *)&sh[2]) == 3)
        return train(argv[2], atoi(argv[3]), sh, argc - 5, argv + 5);
    if (argc == 6 && !strcmp(argv[1], "infer") && sscanf(argv[3], "%lld,%lld,%lld", (long long *)&sh[0], (long long *)&sh[1], (long long *)&sh[2]) == 3)
        return infer(argv[2], sh, argv[4], argv[5]);
    fprintf(stderr, "usage: n2i train MODEL STEPS nz,ny,nx PREFIX... | n2i infer MODEL nz,ny,nx IN.f32 OUT.f32 | n2i volume MODEL IN.zarr OUT.zarr "
                    "[--width W] [--blend B] [--below L]\n");
    return 2;
}
