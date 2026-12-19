/* n2i: a Noise2Inverse denoiser for split-projection CT reconstructions (recon's vol --split 2 --part 0|1 --f32): a small 3-D
   U-Net learns to map one part's reconstruction to the other's (independent noise and view aliasing, the same structure). Applied to
   each part separately, the denoised parts keep independent noise (their split-half measures stay valid); the volume is their mean.
     n2i train MODEL STEPS nz,ny,nx PREFIX...    PREFIX_0.f32 / PREFIX_1.f32: raw f32 [nz][ny][nx] pairs (1/cm); MODEL: nwc checkpoint
     n2i train-n2s MODEL STEPS nz,ny,nx BOX.f32...  a blind-spot model from single volumes (no projections; see train_n2s);
                                                   or one VOL.zarr: N2S_BOXES (24) boxes of nz,ny,nx sampled from it
     n2i infer MODEL nz,ny,nx IN.f32 OUT.f32     tiled whole-volume inference (nt_infer_volume), throughput printed
     n2i volume MODEL IN.zarr OUT.zarr           recon's u8 volume (vol's output: attributes recon.lo_per_cm / hi_per_cm) denoised
                                                   in one pass into a u8 zarr of the same shape, window and attributes (volcomp q 1)
   Options (any mode, after the mode's arguments): --width W (16; the checkpoint's), --arch A (1: trilinear upsampling; 2: learned, faster, less S/N), --blend B: add back B of the high band (the
   residual x - f(x) less its sigma-1 Gaussian) of what the net removed (default 0), --below L: tiles whose input is all
   <= L u8 levels (air, the area outside the scanned disc) are not run and keep the input (volume: 110); volume --mask M.npy --mz Z
   [--mdil D]: a 1/4-resolution keep mask (u8 .npy (nz, ny, nx), vc_tomography's convention; plane 0 at input slice Z): input voxels
   farther than D mask cells (default 7: 28 voxels, beyond the net's 26-voxel reach) from a kept cell are set to 0 before inference (voxels
   beyond the mask's grid take its nearest cell), so tiles wholly outside are skipped and written as 0; the output inside the mask is unchanged.
   volume --zr Z0,NZ (Z0 a multiple of 128): only slices [Z0, Z0 + NZ) denoised and written, the input's other slices read as their halo
   (a slab with margins: its core alone, the same bytes as a whole-slab run's). --maskout 1: the output outside the undilated mask (and
   beyond its grid) written as 0, as recon zmask does (the masked volume in one pass: with N2I_CODEC volcomp, no blosc copy to re-encode).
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
/* N2I_U8 (default 1): the volume's blocks held and its tiles uploaded as bytes, widened on the device (f32: 4x the bus and host
   memory; jobs 849-851: under nvrm every copy is on the one channel, in line with the kernels - 117 MB each way a 448-row tile) */
static int U8 = 1, U8O = 0;   /* (N2I_U8OUT=1 with N2I_U8: the output's bytes made on the device, the writer's rule there) */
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
static int Arch = 1;   /* 2: learned upsampling (a 1^3 conv to 8 C, pixel shuffle; as the prototype's transposed conv), the decoder at
                          the skip's width; 1 (default): trilinear upsampling, the decoder on the concatenation (arch 2 is ~1.5x faster but loses 7-35 % of the S/N gain) */
static void make(void)
{
    const int w = Wd;
    mk(w, 1, 3), mk(w, w, 3);                 /* e1 */
    mk(2 * w, w, 3), mk(2 * w, 2 * w, 3);     /* e2 */
    mk(4 * w, 2 * w, 3), mk(4 * w, 4 * w, 3); /* e3 */
    if (Arch == 1) {
        mk(2 * w, 6 * w, 3), mk(2 * w, 2 * w, 3); /* d2: up(e3) + e2 */
        mk(w, 3 * w, 3), mk(w, w, 3);             /* d1: up(d2) + e1 */
    } else {
        mk(16 * w, 4 * w, 1);                     /* u2: e3 -> 2w at e2's size */
        mk(2 * w, 4 * w, 3), mk(2 * w, 2 * w, 3); /* d2 */
        mk(8 * w, 2 * w, 1);                      /* u1: d2 -> w at e1's size */
        mk(w, 2 * w, 3), mk(w, w, 3);             /* d1 */
    }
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
static nt lin(nt x, int i)   /* 1^3 conv + bias */
{
    nt y = nt_conv(x, P[2 * i], nullptr, nullptr, nullptr, 1);
    return nt_add(y, nt_reshape(P[2 * i + 1], 5, (int64_t[]){1, nt_dim(y, 1), 1, 1, 1}));
}
static nt ups(nt x, int i) { return nt_pixel_shuffle(lin(x, i), (const int[]){2, 2, 2}); }
static nt net(void *ctx, nt x)   /* x [N][1][d][h][w] in 1/cm; d, h, w multiples of 4 */
{
    (void)ctx;
    const int k2[3] = {2, 2, 2};
    nt s = nt_muls(nt_adds(nt_muls(x, Kc), Lo), 1.0f / SCALE);
    nt a = cl(cl(s, 0), 1);
    nt b = cl(cl(nt_max_pool(a, k2, nullptr, nullptr), 2), 3);
    nt c = cl(cl(nt_max_pool(b, k2, nullptr, nullptr), 4), 5);
    int h;
    if (Arch == 1) {
        b = cl(cl(nt_concat(2, (nt[]){up(c, b), b}, 1), 6), 7);
        a = cl(cl(nt_concat(2, (nt[]){up(b, a), a}, 1), 8), 9);
        h = 10;
    } else {
        b = cl(cl(nt_concat(2, (nt[]){ups(c, 6), b}, 1), 7), 8);
        a = cl(cl(nt_concat(2, (nt[]){ups(b, 9), a}, 1), 10), 11);
        h = 12;
    }
    nt o = lin(a, h);   /* what the net adds: the output is s + o */
    if (Blend > 0) {   /* the removed part is r = -o: add back Blend (r - G r), G a Gaussian (sigma 1 voxel, 5^3, one conv) */
        static float g[125];
        if (g[62] == 0) {
            double t = 0;
            for (int i = 0; i < 125; i++) {
                const int a = i / 25 - 2, b = i / 5 % 5 - 2, c = i % 5 - 2;
                t += g[i] = (float)exp(-0.5 * (a * a + b * b + c * c));
            }
            for (int i = 0; i < 125; i++) g[i] /= (float)t;
        }
        const int p2[3] = {2, 2, 2};
        nt G = nt_conv(o, nt_input(NT_F32, 5, (int64_t[]){1, 1, 5, 5, 5}, g), nullptr, p2, nullptr, 1);
        o = nt_add(nt_muls(o, 1.0f - Blend), nt_muls(G, Blend));   /* o - Blend (o - G o) */
    }
    return nt_muls(nt_add(s, o), SCALE);
}

/* N2I_TILE=z,y,x: the tile instead of the one nt_infer_volume picks (its memory estimate can fall short of the plan's peak: a 128 x 512 x
   1464 tile planned 18.8 GB against a 15.8 GB budget) */
static void tile_env(nt_vol_opts *o)
{
    long long a, b, c;
    if (getenv("N2I_TILE") && sscanf(getenv("N2I_TILE"), "%lld,%lld,%lld", &a, &b, &c) == 3) o->tile[0] = a, o->tile[1] = b, o->tile[2] = c;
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

/* ---- train-n2s: a blind-spot (Noise2Self / structured Noise2Void) denoiser for volumes without projections ----
   One volume (f32 boxes, the same scale as volume mode's input map) is its own target: in each 64^3 crop one centre per 8^3 cell is
   hidden behind a box of HZ x (2 HY + 1) x (2 HX + 1) voxels (N2S_BOX "hz,hy,hx", default 1,2,2: reconstructed CT noise is correlated over
   +-1 slice and +-2 voxels in-plane at 9 um), each box voxel replaced by a voxel drawn from outside the box within +-8 (independent noise,
   local statistics); the loss is the squared error at the centres only. The net is the same residual U-Net; inference is volume mode. */
static char *slurp(const char *p);
static int attr_num(const char *s, const char *key, double *v);
static int train_n2s(const char *model, int steps, const int64_t *sh, int nb, char **files)
{
    enum { B = 4, Pt = 64, CELL = 8, R = 8 };
    int hz = 1, hy = 2, hx = 2;
    if (getenv("N2S_BOX")) sscanf(getenv("N2S_BOX"), "%d,%d,%d", &hz, &hy, &hx);
    const size_t n = (size_t)sh[0] * sh[1] * sh[2], pv = (size_t)Pt * Pt * Pt;
    float **A = malloc(sizeof(float *) * nb);
    const size_t fl = strlen(files[0]);
    if (nb == 1 && fl > 5 && !strcmp(files[0] + fl - 5, ".zarr")) {   /* a whole volume: N2S_BOXES (24) boxes of nz,ny,nx with content */
        nt_arr *za = nt_arr_open(files[0]);
        if (!za) return fprintf(stderr, "n2s: %s: %s\n", files[0], nt_data_error()), 1;
        double lo = -0.25, hi = 0.5;   /* the u8 levels mapped as volume mode will (its .zattrs window, else N2I_LOHI, else -0.25,0.5) */
        char ap[1200];
        snprintf(ap, sizeof ap, "%s/.zattrs", files[0]);
        char *at = slurp(ap);
        if ((attr_num(at, "\"lo_per_cm\"", &lo) || attr_num(at, "\"hi_per_cm\"", &hi)) && getenv("N2I_LOHI")) sscanf(getenv("N2I_LOHI"), "%lf,%lf", &lo, &hi);
        int64_t vs[3];
        nt_arr_shape(za, vs);
        nb = getenv("N2S_BOXES") ? atoi(getenv("N2S_BOXES")) : 24;
        A = realloc(A, sizeof(float *) * nb);
        uint8_t *u = malloc(n);
        uint64_t q = 0x2545f4914f6cdd1dull;
        for (int i = 0, tries = 0; i < nb; tries++) {
            const int64_t c[6] = {(int64_t)(rng(&q) % (uint64_t)(vs[0] - sh[0] + 1)), (int64_t)(rng(&q) % (uint64_t)(vs[1] - sh[1] + 1)),
                                  (int64_t)(rng(&q) % (uint64_t)(vs[2] - sh[2] + 1)), sh[0], sh[1], sh[2]};
            if (nt_arr_read(za, c, NT_D_U8, u)) return fprintf(stderr, "n2s: %s: %s\n", files[0], nt_data_error()), 1;
            double m = 0, m2 = 0;
            for (size_t j = 0; j < n; j++) m += u[j], m2 += (double)u[j] * u[j];
            m /= n, m2 = m2 / n - m * m;
            if (tries < 50 * nb && (sqrt(m2 > 0 ? m2 : 0) < 8 || m < 1)) continue;   /* boxes with structure (sd >= 8 levels), not blank */
            A[i] = malloc(sizeof(float) * n);
            for (size_t j = 0; j < n; j++) A[i][j] = (float)(lo + (hi - lo) / 255 * u[j]);
            printf("n2s: box %d at %lld,%lld,%lld (mean %.0f sd %.1f)\n", i, (long long)c[0], (long long)c[1], (long long)c[2], m, sqrt(m2));
            i++;
        }
        free(u), nt_arr_close(za);
    } else
        for (int i = 0; i < nb; i++) A[i] = rd(files[i], n);
    printf("n2s: training on %d volumes of %lldx%lldx%lld, %d steps of %d x %d^3, blind box +-%d,%d,%d, width %d\n", nb, (long long)sh[0], (long long)sh[1],
           (long long)sh[2], steps, B, Pt, hz, hy, hx, Wd);
    make();
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, np, P);
    o.lr = 2e-4, o.wd = 0;
    float *y = malloc(sizeof(float) * B * pv), *x = malloc(sizeof(float) * B * pv), *m = malloc(sizeof(float) * B * pv);
    uint64_t s = 0x9e3779b97f4a7c15ull;
    const int nc = (Pt / CELL) * (Pt / CELL) * (Pt / CELL);
    const float wscale = (float)pv / nc;   /* the loss over the centres: mse of all voxels x (all / centres) */
    double run = 0, t0 = now();
    for (int it = 0; it < steps; it++) {
        for (int b = 0; b < B; b++) {
            const int i = (int)(rng(&s) % nb), k = (int)(rng(&s) & 3);
            const int64_t z0 = rng(&s) % (sh[0] - Pt + 1), y0 = rng(&s) % (sh[1] - Pt + 1), x0 = rng(&s) % (sh[2] - Pt + 1);
            float *yb = y + (size_t)b * pv, *xb = x + (size_t)b * pv, *mb = m + (size_t)b * pv;
            for (int zz = 0; zz < Pt; zz++)
                for (int yy = 0; yy < Pt; yy++)
                    for (int xx = 0; xx < Pt; xx++) {
                        int ry = yy, rx = xx;
                        for (int r = 0; r < k; r++) { const int t = ry; ry = rx, rx = Pt - 1 - t; }
                        yb[((size_t)zz * Pt + yy) * Pt + xx] = A[i][((size_t)(z0 + zz) * sh[1] + (y0 + ry)) * sh[2] + (x0 + rx)];
                    }
            memcpy(xb, yb, sizeof(float) * pv);
            memset(mb, 0, sizeof(float) * pv);
            for (int cz = 0; cz < Pt; cz += CELL)
                for (int cy = 0; cy < Pt; cy += CELL)
                    for (int cx = 0; cx < Pt; cx += CELL) {
                        const int pz = cz + (int)(rng(&s) % CELL), py = cy + (int)(rng(&s) % CELL), px = cx + (int)(rng(&s) % CELL);
                        mb[((size_t)pz * Pt + py) * Pt + px] = 1;
                        for (int dz = -hz; dz <= hz; dz++)
                            for (int dy = -hy; dy <= hy; dy++)
                                for (int dx = -hx; dx <= hx; dx++) {
                                    const int qz = pz + dz, qy = py + dy, qx = px + dx;
                                    if (qz < 0 || qz >= Pt || qy < 0 || qy >= Pt || qx < 0 || qx >= Pt) continue;
                                    int sz, sy, sx;
                                    do {   /* a donor outside the box, within +-R, inside the crop */
                                        sz = pz + (int)(rng(&s) % (2 * R + 1)) - R, sy = py + (int)(rng(&s) % (2 * R + 1)) - R, sx = px + (int)(rng(&s) % (2 * R + 1)) - R;
                                    } while (sz < 0 || sz >= Pt || sy < 0 || sy >= Pt || sx < 0 || sx >= Pt ||
                                             (abs(sz - pz) <= hz && abs(sy - py) <= hy && abs(sx - px) <= hx));
                                    xb[((size_t)qz * Pt + qy) * Pt + qx] = yb[((size_t)sz * Pt + sy) * Pt + sx];
                                }
                    }
        }
        nt_step_begin();
        const int64_t d5[5] = {B, 1, Pt, Pt, Pt};
        nt X = nt_input(NT_F32, 5, d5, x), Y = nt_input(NT_F32, 5, d5, y), M = nt_input(NT_F32, 5, d5, m);
        nt loss = nt_muls(nt_mse(nt_mul(nt_muls(net(nullptr, X), 1.0f / SCALE), M), nt_mul(nt_muls(Y, 1.0f / SCALE), M)), wscale);
        nt g[32];
        nt_grad(loss, np, P, g);
        nt_opt_step(&o, g);
        float l;
        nt_out(loss, &l);
        nt_step_end();
        run = it ? 0.98 * run + 0.02 * l : l;
        if (it % 500 == 0 || it == steps - 1) printf("step %d loss %.5f (%.0f s)\n", it, run, now() - t0), fflush(stdout);
    }
    if (nt_save(model)) return fprintf(stderr, "n2s: cannot save %s\n", model), 1;
    printf("n2s: saved %s after %.0f s (%.1f ms a step)\n", model, now() - t0, (now() - t0) / steps * 1e3);
    return 0;
}

static int infer(const char *model, const int64_t *sh, const char *in, const char *out)
{
    make();
    if (nt_load(model)) return fprintf(stderr, "n2i: cannot load %s\n", model), 1;
    const size_t n = (size_t)sh[0] * sh[1] * sh[2];
    float *v = rd(in, n), *o = malloc(n * sizeof *o);
    nt_vol_opts op = {.cin = 1, .src = v, .shape = {sh[0], sh[1], sh[2]}, .dst = o, .verbose = 1};
    tile_env(&op);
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
#include <pthread.h>
#include "volcomp.h"
/* the output's codec (user, 2026-12-14: final volumes are volcomp q 1): N2I_CODEC volcomp (default) or blosc, N2I_Q (1; 0 lossless) */
static int Vc = 1;
static float Vq = 1;
#include <sys/stat.h>
static float Below = 110;
static uint8_t *Mk, *Mu;   /* --mask: the dilated 1/4 keep mask, Mz planes from input slice Mz0; Mu: as read (--maskout) */
static int Mout;   /* --maskout 1: output voxels outside the undilated mask written as 0 (recon zmask's rule: beyond its grid too) */
static int64_t Ms[3], Mz0;
static int Mdil = 7;
static int64_t Zr0 = 0, Zrn = -1;   /* --zr Z0,NZ: only slices [Z0, Z0 + NZ) denoised and written (the rest of the input read as their halo) */
static int mask_load(const char *path)   /* a u8 C-order 3-D .npy, dilated by Mdil cells (a cube, separable maxima) */
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char h[512];
    if (fread(h, 1, 10, f) != 10 || memcmp(h, "\x93NUMPY", 6)) return fclose(f), -1;
    const int hl = h[8] | h[9] << 8;
    if (hl >= (int)sizeof h || fread(h, 1, (size_t)hl, f) != (size_t)hl) return fclose(f), -1;
    h[hl] = 0;
    const char *sp = strstr(h, "'shape': (");
    if (!strstr(h, "'|u1'") || strstr(h, "'fortran_order': True") || !sp ||
        sscanf(sp + 10, "%lld, %lld, %lld", (long long *)&Ms[0], (long long *)&Ms[1], (long long *)&Ms[2]) != 3) return fclose(f), -1;
    const size_t n = (size_t)Ms[0] * Ms[1] * Ms[2];
    uint8_t *a = malloc(n), *t = malloc(n);
    if (!a || !t || fread(a, 1, n, f) != n) return fclose(f), free(a), free(t), -1;
    fclose(f);
    uint8_t *keep = Mout ? malloc(n) : nullptr;   /* (the mask as read, for --maskout) */
    if (keep) memcpy(keep, a, n);
    const int64_t st[3] = {Ms[1] * Ms[2], Ms[2], 1};
    for (int ax = 0; ax < 3; ax++) {   /* max over [i - D, i + D] along each axis */
        for (size_t i = 0; i < n; i++) {
            const int64_t c = (int64_t)(i / st[ax]) % Ms[ax];
            uint8_t m = 0;
            for (int64_t d = -Mdil; d <= Mdil && !m; d++)
                if (c + d >= 0 && c + d < Ms[ax]) m = a[(int64_t)i + d * st[ax]] != 0;
            t[i] = m;
        }
        uint8_t *x = a;
        a = t, t = x;
    }
    free(t), Mu = keep;
    Mk = a;
    return 0;
}
static void mask_apply(float *v, uint8_t *v8, int64_t za, int64_t ya, int64_t bz, int64_t by, int64_t nx)   /* zero the input outside the mask (v, or v8) */
{
    /* voxels beyond the mask's grid (before plane 0, after its last, the last 1-3 rows / columns a 1/4 grid leaves) take its nearest
       cell: a volume edge the mask reaches keeps its input there, so the net's output near it is the unmasked run's */
    for (int64_t k = 0; k < bz; k++) {
        int64_t mz = za + k - Mz0;
        mz = mz < 0 ? 0 : mz / 4 >= Ms[0] ? Ms[0] - 1 : mz / 4;
        for (int64_t r = 0; r < by; r++) {
            const size_t o = ((size_t)k * by + r) * nx;
            const int64_t my = (ya + r) / 4 < Ms[1] ? (ya + r) / 4 : Ms[1] - 1;
            const uint8_t *m = Mk + ((size_t)mz * Ms[1] + my) * Ms[2];
            for (int64_t x = 0; x < nx; x++)
                if (!m[x / 4 < Ms[2] ? x / 4 : Ms[2] - 1]) {
                    if (v8) v8[o + x] = 0;
                    else v[o + x] = 0;
                }
        }
    }
}
/* a block whose whole read range mask_apply zeroes (no kept cell of the dilated mask, by its nearest-cell rule): every tile of it is
   below --below and skipped, its output is its (zero) input and all its chunks are zero, so none is written. Skipping it unread is the same
   bytes and saves its read (~2-4 s a block of 384 rows on 5445-8563 columns) */
static int block_empty(int64_t za, int64_t ya, int64_t bz, int64_t by, int64_t nx)
{
    if (!Mk) return 0;
    const int64_t xl = (nx - 1) / 4 < Ms[2] ? (nx - 1) / 4 : Ms[2] - 1;   /* the last mask column the block's columns map to */
    int64_t pz = -1;
    for (int64_t k = 0; k < bz; k++) {
        int64_t mz = za + k - Mz0;
        mz = mz < 0 ? 0 : mz / 4 >= Ms[0] ? Ms[0] - 1 : mz / 4;
        if (mz == pz) continue;
        pz = mz;
        int64_t py = -1;
        for (int64_t r = 0; r < by; r++) {
            const int64_t my = (ya + r) / 4 < Ms[1] ? (ya + r) / 4 : Ms[1] - 1;
            if (my == py) continue;
            py = my;
            const uint8_t *m = Mk + ((size_t)mz * Ms[1] + my) * Ms[2];
            for (int64_t x = 0; x <= xl; x++)
                if (m[x]) return 0;
        }
    }
    return 1;
}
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
/* a block of the volume: slices [z0, z0 + zc) x rows [y0, y0 + yc) x all columns written; read with the halo: [za, za + bz) x [ya, ya + by) */
typedef struct {
    int64_t z0, y0, zc, yc, za, ya, bz, by;
    float *v, *o;
    uint8_t *v8;   /* (the input as bytes, N2I_U8: v unused) */
    uint8_t *o8;   /* (the output as bytes, made on the device: N2I_U8OUT; o unused) */
    int err, empty;   /* empty: wholly outside the dilated --mask (input all 0 after mask_apply): not read, run or written */
    int64_t run, skipped;
} blk;
typedef struct { nt_arr *a; const char *out; int64_t sh[3]; blk *b; double s; } job;
static enum { CZ = 128, HALO = 32 } VC;
static void *rd_blk(void *p)   /* reader thread: the block's input, f32 u8 levels */
{
    job *j = p;
    blk *b = j->b;
    if (b->empty) return nullptr;
    const double t = now();
    const size_t n = (size_t)b->bz * b->by * j->sh[2];
    void *in = U8 ? (void *)(b->v8 = malloc(n)) : (void *)(b->v = malloc(n * 4));
    void *out = U8O ? (void *)(b->o8 = malloc(n)) : (void *)(b->o = malloc(n * 4));
    b->err = !in || !out || nt_arr_read(j->a, (int64_t[]){b->za, b->ya, 0, b->bz, b->by, j->sh[2]}, U8 ? NT_D_U8 : NT_D_F32, in);
    if (!b->err && Mk) mask_apply(b->v, b->v8, b->za, b->ya, b->bz, b->by, j->sh[2]);
    j->s += now() - t;
    return nullptr;
}
typedef struct { job *j; const uint8_t *u; int64_t nx; _Atomic int64_t next; } wjob;
static void *wr_chunks(void *p)   /* chunks of a block, taken in turn by the writer's threads */
{
    wjob *W = p;
    job *j = W->j;
    blk *b = j->b;
    const int64_t nx = W->nx, gy = (b->yc + CZ - 1) / CZ, gx = (nx + CZ - 1) / CZ, n = (b->zc + CZ - 1) / CZ * gy * gx;
    const size_t cn = (size_t)CZ * CZ * CZ;
    uint8_t *c = malloc(cn), *e = malloc(Vc ? VOLCOMP_ENCODE_BOUND : cn + BLOSC_MAX_OVERHEAD);
    for (int64_t i; !b->err && (i = W->next++) < n;) {
        const int64_t cz = i / (gy * gx) * CZ, cy = i / gx % gy * CZ, cx = i % gx * CZ, w = nx - cx < CZ ? nx - cx : CZ;
        memset(c, 0, cn);
        int any = 0;
        for (int64_t k = 0; k < CZ && cz + k < b->zc; k++)
            for (int64_t r = 0; r < CZ && cy + r < b->yc; r++) {
                const uint8_t *src = W->u + ((size_t)(cz + k) * b->yc + cy + r) * nx + cx;
                memcpy(c + ((size_t)k * CZ + r) * CZ, src, (size_t)w);
                for (int64_t x = 0; x < w && !any; x++) any = src[x] != 0;
            }
        if (!any) continue;
        size_t vn = 0;
        const long long en = Vc ? (volcomp_encode(c, Vq, e, VOLCOMP_ENCODE_BOUND, &vn) == VOLCOMP_OK ? (long long)vn : -1)
                                : blosc_compress_ctx(1, 1, 1, cn, c, e, cn + BLOSC_MAX_OVERHEAD, "zstd", 0, 1);
        char nm[96];
        snprintf(nm, sizeof nm, "%lld/%lld/%lld", (long long)((b->z0 + cz) / CZ), (long long)((b->y0 + cy) / CZ), (long long)(cx / CZ));
        if (en <= 0 || put(j->out, nm, e, (size_t)en)) b->err = 1, fprintf(stderr, "n2i: cannot write chunk %s\n", nm);
    }
    free(c), free(e);
    return nullptr;
}
static void *wr_blk(void *p)   /* writer thread: the block's core to u8 (skipped tiles keep the input), its 128^3 chunks, volcomp (or blosc-zstd) */
{
    job *j = p;
    blk *b = j->b;
    const double t = now();
    const int64_t nx = j->sh[2];
    uint8_t *u = malloc((size_t)b->zc * b->yc * nx);
    for (int64_t k = 0; k < b->zc; k++)
        for (int64_t r = 0; r < b->yc; r++) {
            const size_t s0 = ((size_t)(b->z0 - b->za + k) * b->by + (size_t)(b->y0 - b->ya + r)) * nx;
            uint8_t *d = u + ((size_t)k * b->yc + r) * nx;
            if (b->o8) {   /* (the device's bytes: the same rule) */
                memcpy(d, b->o8 + s0, (size_t)nx);
                continue;
            }
            for (int64_t i = 0; i < nx; i++) {
                const float y = b->o[s0 + i];
                if (y == 0.0f) d[i] = b->v8 ? b->v8[s0 + i] : (uint8_t)(b->v[s0 + i] + 0.5f);
                else {
                    const float q = (y - Lo) / Kc + 0.5f;
                    d[i] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
                }
            }
        }
    if (Mu)   /* --maskout: voxels outside the undilated mask, or beyond its grid, to 0 (each mask cell its 4x4x4 voxels; recon zmask's rule) */
        for (int64_t k = 0; k < b->zc; k++) {
            const int64_t zi = b->z0 + k - Mz0, mz = zi >= 0 ? zi / 4 : -1;
            for (int64_t r = 0; r < b->yc; r++) {
                uint8_t *d = u + ((size_t)k * b->yc + r) * nx;
                const int64_t my = (b->y0 + r) / 4;
                const uint8_t *m = mz >= 0 && mz < Ms[0] && my < Ms[1] ? Mu + ((size_t)mz * Ms[1] + my) * Ms[2] : nullptr;
                for (int64_t i = 0; i < nx; i++)
                    if (!m || i / 4 >= Ms[2] || !m[i / 4]) d[i] = 0;
            }
        }
    /* the block's chunks, encoded and written by N2I_WT threads (default 8; one thread did 322-491 s of a masked 1756p slab);
       an all-zero chunk is not written (it reads as the fill value, 0): outside a --mask most of them are */
    wjob W = {.j = j, .u = u, .nx = nx};
    const int nt = getenv("N2I_WT") ? atoi(getenv("N2I_WT")) : 8;
    pthread_t th[64];
    int started = 0;
    for (int i = 1; i < nt && i < 64; i++) started += !pthread_create(&th[started], nullptr, wr_chunks, &W);
    wr_chunks(&W);
    for (int i = 0; i < started; i++) pthread_join(th[i], nullptr);
    free(u), free(b->v), free(b->v8), free(b->o), free(b->o8), b->v = b->o = nullptr, b->v8 = b->o8 = nullptr;
    j->s += now() - t;
    return nullptr;
}
static int volume(const char *model, const char *in, const char *out)
{
    U8 = !(getenv("N2I_U8") && !strcmp(getenv("N2I_U8"), "0"));
    U8O = U8 && getenv("N2I_U8OUT") && strcmp(getenv("N2I_U8OUT"), "0");   /* (off by default: +-1 on 3,223 voxels of recon's slab 2, the first ~6 of each 32 slices) */
    const int64_t ZB = getenv("N2I_ZB") ? atoll(getenv("N2I_ZB")) / CZ * CZ : 256;   /* block depth (a multiple of 128) */
    const int64_t YB = getenv("N2I_YB") ? atoll(getenv("N2I_YB")) : 384;              /* block rows (3 blocks in flight, 2 f32 buffers each: ~30 GB of RAM at 8847 columns) */
    char p[1200];
    snprintf(p, sizeof p, "%s/.zattrs", in);
    char *at = slurp(p);
    if (!at) at = strdup("{}");
    double lo, hi;
    if ((attr_num(at, "\"lo_per_cm\"", &lo) || attr_num(at, "\"hi_per_cm\"", &hi)) &&   /* N2I_LOHI lo,hi: a volume without recon's window (train-n2s boxes on the same map) */
        !(getenv("N2I_LOHI") && sscanf(getenv("N2I_LOHI"), "%lf,%lf", &lo, &hi) == 2))
        return fprintf(stderr, "n2i: %s: no recon window in .zattrs (N2I_LOHI lo,hi)\n", in), 1;
    nt_arr *a = nt_arr_open(in);
    if (!a) return fprintf(stderr, "n2i: %s: %s\n", in, nt_data_error()), 1;
    int64_t sh[3];
    nt_arr_shape(a, sh);
    nt_arr_cache(a, 0);
    static int loaded;   /* (volumes: one model for every job) */
    if (!loaded) {
        make();
        if (nt_load(model)) return fprintf(stderr, "n2i: cannot load %s\n", model), 1;
        loaded = 1;
    }
    Lo = (float)lo, Kc = (float)((hi - lo) / 255);
    mkdir(out, 0775);
    const char *cdc = getenv("N2I_CODEC") ? getenv("N2I_CODEC") : "volcomp";
    Vc = strcmp(cdc, "blosc") != 0, Vq = getenv("N2I_Q") ? (float)atof(getenv("N2I_Q")) : 1.0f;
    if ((Vc && strcmp(cdc, "volcomp")) || (Vc && !(Vq == VOLCOMP_Q_LOSSLESS || (Vq >= VOLCOMP_Q_MIN && Vq <= VOLCOMP_Q_MAX))))
        return fprintf(stderr, "n2i: N2I_CODEC volcomp (N2I_Q 0 or 1..255) or blosc\n"), 1;
    char cp[128], z[640];
    if (Vc) snprintf(cp, sizeof cp, "{\"id\": \"volcomp\", \"q\": %g}", (double)Vq);
    else snprintf(cp, sizeof cp, "{\"blocksize\": 0, \"clevel\": 1, \"cname\": \"zstd\", \"id\": \"blosc\", \"shuffle\": 1}");
    snprintf(z, sizeof z, "{\"chunks\": [%d, %d, %d], \"compressor\": %s, "
                          "\"dimension_separator\": \"/\", \"dtype\": \"|u1\", \"fill_value\": 0, \"filters\": null, \"order\": \"C\", \"shape\": [%lld, %lld, %lld], \"zarr_format\": 2}\n",
             CZ, CZ, CZ, cp, (long long)sh[0], (long long)sh[1], (long long)sh[2]);
    if (put(out, ".zarray", z, strlen(z)) || put(out, ".zattrs", at, strlen(at))) return fprintf(stderr, "n2i: cannot write %s\n", out), 1;
    blosc_init();
    /* the blocks, then a pipeline: block i + 1 read on one thread and block i - 1 written on another while the device runs block i */
    int nb = 0;
    const int64_t ze = Zrn < 0 || Zr0 + Zrn > sh[0] ? sh[0] : Zr0 + Zrn;   /* slices [Zr0, ze) */
    if (Zr0 < 0 || Zr0 % CZ || Zr0 >= ze) return fprintf(stderr, "n2i: --zr: Z0 a multiple of %d inside the volume\n", CZ), 1;
    blk *B = calloc((size_t)((ze - Zr0 + ZB - 1) / ZB) * ((sh[1] + YB - 1) / YB), sizeof *B);
    for (int64_t z0 = Zr0; z0 < ze; z0 += ZB)
        for (int64_t y0 = 0; y0 < sh[1]; y0 += YB) {
            blk *b = &B[nb++];
            b->z0 = z0, b->y0 = y0, b->zc = ze - z0 < ZB ? ze - z0 : ZB, b->yc = sh[1] - y0 < YB ? sh[1] - y0 : YB;
            b->za = z0 - HALO > 0 ? z0 - HALO : 0, b->ya = y0 - HALO > 0 ? y0 - HALO : 0;
            b->bz = (z0 + b->zc + HALO < sh[0] ? z0 + b->zc + HALO : sh[0]) - b->za, b->by = (y0 + b->yc + HALO < sh[1] ? y0 + b->yc + HALO : sh[1]) - b->ya;
            b->empty = !getenv("N2I_NOEMPTY") && Below > 0 && block_empty(b->za, b->ya, b->bz, b->by, sh[2]);
        }
    const double t0 = now();
    double run_s = 0, vox = 0;
    int64_t skipped = 0, ran = 0;
    int nempty = 0;
    job rj = {.a = a, .sh = {sh[0], sh[1], sh[2]}}, wj = {.out = out, .sh = {sh[0], sh[1], sh[2]}};
    pthread_t rt, wt;
    int rbusy = 0, wbusy = 0, bad = 0;
    rj.b = &B[0], rd_blk(&rj);
    for (int i = 0; i < nb && !bad; i++) {
        blk *b = &B[i];
        if (rbusy) pthread_join(rt, nullptr), rbusy = 0;
        if (b->err) { fprintf(stderr, "n2i: read: %s\n", nt_data_error()), bad = 1; break; }
        if (i + 1 < nb) rj.b = &B[i + 1], rbusy = !pthread_create(&rt, nullptr, rd_blk, &rj);
        if (i + 1 < nb && !rbusy) rd_blk(&rj);
        if (b->empty) {
            nempty++;
            printf("n2i: slices %lld..%lld rows %lld..%lld: outside the mask, not read; %.0f s so far\n", (long long)b->z0, (long long)(b->z0 + b->zc - 1),
                   (long long)b->y0, (long long)(b->y0 + b->yc - 1), now() - t0);
            continue;
        }
        /* tiles of 128 x 512 x 512 by default: smaller ones skip more air but pay more halo (128 full slices of PHerc0306B: 384^2 134 s,
           512^2 91 s, 640^2 101 s, nt's own pick, the largest that fits, 143 s) */
        nt_vol_opts op = {.cin = 1, .src = b->v, .src_u8 = b->v8, .shape = {b->bz, b->by, sh[2]}, .dst = b->o, .dst_u8 = b->o8, .u8_lo = Lo, .u8_k = Kc, .skip_below = 1, .below = Below, .tile = {128, 512, 512}};
        tile_env(&op);
        const double t1 = now();
        if (nt_infer_volume(net, nullptr, &op)) { bad = 1; break; }
        run_s += now() - t1, vox += (double)b->bz * b->by * sh[2], skipped += op.tiles_skipped, ran += op.tiles_run;
        b->run = op.tiles_run, b->skipped = op.tiles_skipped;
        if (wbusy) pthread_join(wt, nullptr), wbusy = 0, bad |= wj.b->err;
        wj.b = b, wbusy = !pthread_create(&wt, nullptr, wr_blk, &wj);
        if (!wbusy) wr_blk(&wj), bad |= b->err;
        printf("n2i: slices %lld..%lld rows %lld..%lld: tiles %lldx%lldx%lld, %lld run, %lld skipped; %.0f s so far\n", (long long)b->z0,
               (long long)(b->z0 + b->zc - 1), (long long)b->y0, (long long)(b->y0 + b->yc - 1), (long long)op.tile_used[0], (long long)op.tile_used[1],
               (long long)op.tile_used[2], (long long)op.tiles_run, (long long)op.tiles_skipped, now() - t0);
        fflush(stdout);
    }
    if (rbusy) pthread_join(rt, nullptr);
    if (wbusy) pthread_join(wt, nullptr), bad |= wj.b->err;
    printf("n2i: %s -> %s: %lldx%lldx%lld in %d blocks (%d outside the mask), %lld tiles run, %lld skipped; device %.0f s (%.3g input voxels/s), reading %.0f s and "
           "writing %.0f s on their threads; all %.0f s\n", in, out, (long long)sh[0], (long long)sh[1], (long long)sh[2], nb, nempty, (long long)ran,
           (long long)skipped, run_s, vox / run_s, rj.s, wj.s, now() - t0);
    nt_arr_close(a), free(at), free(B);
    return bad;
}

/* n2i volumes MODEL: one process for a scan's slabs (the model loaded and the net built once: ~20 s a slab less). Each stdin line is a
   job "IN.zarr OUT.zarr [--mask M.npy --mz Z [--mdil D]] [--zr Z0,NZ] [--maskout 1]" (volume's options; --width/--below on the command
   line); after each "n2i: job IN rc N" on stdout. EOF ends it. */
static int volumes(const char *model)
{
    if (Blend < 0) Blend = 0;
    char line[4096];
    int bad = 0;
    while (fgets(line, sizeof line, stdin)) {
        char *w[32];
        int n = 0;
        for (char *t = strtok(line, " \t\n"); t && n < 32; t = strtok(nullptr, " \t\n")) w[n++] = t;
        if (n == 0) continue;
        free(Mk), free(Mu), Mk = Mu = nullptr, Mout = 0, Mdil = 7, Mz0 = 0, Zr0 = 0, Zrn = -1;
        const char *mpath = nullptr;
        int rc = n < 2 || n % 2;
        for (int i = 2; !rc && i + 1 < n; i += 2) {
            if (!strcmp(w[i], "--maskout")) Mout = atoi(w[i + 1]);
            else if (!strcmp(w[i], "--zr")) rc = sscanf(w[i + 1], "%lld,%lld", (long long *)&Zr0, (long long *)&Zrn) != 2;
            else if (!strcmp(w[i], "--mask")) mpath = w[i + 1];
            else if (!strcmp(w[i], "--mz")) Mz0 = atoll(w[i + 1]);
            else if (!strcmp(w[i], "--mdil")) Mdil = atoi(w[i + 1]);
            else rc = 1;
        }
        if (rc) fprintf(stderr, "n2i: volumes: bad job line\n");
        else if (mpath && mask_load(mpath)) fprintf(stderr, "n2i: cannot read the mask %s (a u8 3-D .npy)\n", mpath), rc = 1;
        else {
            if (mpath) printf("n2i: mask %s: %lld x %lld x %lld at 1/4 from input slice %lld, dilated %d cells\n", mpath, (long long)Ms[0], (long long)Ms[1], (long long)Ms[2], (long long)Mz0, Mdil);
            rc = volume(model, w[0], w[1]);
        }
        printf("n2i: job %s rc %d\n", n ? w[0] : "?", rc);
        fflush(stdout);
        bad |= rc;
    }
    return bad;
}
int main(int argc, char **argv)
{
    setenv("NWC_UP_FUSE", "1", 0);   /* (the decoder's 2x upsamples as shifted reads, not matmuls: lib/ops.c up2) */
    if (getenv("N2I_W")) Wd = atoi(getenv("N2I_W"));
    for (int i = 1; i + 1 < argc; i++)   /* options, taken out of argv */
        if (!strcmp(argv[i], "--width") || !strcmp(argv[i], "--blend") || !strcmp(argv[i], "--below") || !strcmp(argv[i], "--arch")) {
            const double v = atof(argv[i + 1]);
            if (argv[i][2] == 'w') Wd = (int)v;
            else if (argv[i][2] == 'a') Arch = (int)v;
            else if (argv[i][3] == 'l') Blend = (float)v;
            else Below = (float)v;
            for (int j = i; j + 2 <= argc; j++) argv[j] = argv[j + 2];
            argc -= 2, i--;
        }
    if (argc == 3 && !strcmp(argv[1], "volumes")) return volumes(argv[2]);
    const char *mpath = nullptr;
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--mask") || !strcmp(argv[i], "--mz") || !strcmp(argv[i], "--mdil") || !strcmp(argv[i], "--zr") || !strcmp(argv[i], "--maskout")) {
            if (!strcmp(argv[i], "--maskout")) Mout = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "--zr")) { if (sscanf(argv[i + 1], "%lld,%lld", (long long *)&Zr0, (long long *)&Zrn) != 2) return fprintf(stderr, "n2i: --zr Z0,NZ\n"), 2; }
            else if (argv[i][3] == 'a') mpath = argv[i + 1];
            else if (argv[i][3] == 'z') Mz0 = atoll(argv[i + 1]);
            else Mdil = atoi(argv[i + 1]);
            for (int j = i; j + 2 <= argc; j++) argv[j] = argv[j + 2];
            argc -= 2, i--;
        }
    if (mpath && mask_load(mpath)) return fprintf(stderr, "n2i: cannot read the mask %s (a u8 3-D .npy)\n", mpath), 1;
    if (mpath) printf("n2i: mask %s: %lld x %lld x %lld at 1/4 from input slice %lld, dilated %d cells\n", mpath, (long long)Ms[0], (long long)Ms[1], (long long)Ms[2], (long long)Mz0, Mdil);
    if (argc == 5 && !strcmp(argv[1], "volume")) {
        if (Blend < 0) Blend = 0;
        return volume(argv[2], argv[3], argv[4]);
    }
    if (Blend < 0) Blend = 0;
    int64_t sh[3] = {0};
    if (argc > 4 && !strcmp(argv[1], "train") && sscanf(argv[4], "%lld,%lld,%lld", (long long *)&sh[0], (long long *)&sh[1], (long long *)&sh[2]) == 3)
        return train(argv[2], atoi(argv[3]), sh, argc - 5, argv + 5);
    if (argc > 4 && !strcmp(argv[1], "train-n2s") && sscanf(argv[4], "%lld,%lld,%lld", (long long *)&sh[0], (long long *)&sh[1], (long long *)&sh[2]) == 3)
        return train_n2s(argv[2], atoi(argv[3]), sh, argc - 5, argv + 5);
    if (argc == 6 && !strcmp(argv[1], "infer") && sscanf(argv[3], "%lld,%lld,%lld", (long long *)&sh[0], (long long *)&sh[1], (long long *)&sh[2]) == 3)
        return infer(argv[2], sh, argv[4], argv[5]);
    fprintf(stderr, "usage: n2i train MODEL STEPS nz,ny,nx PREFIX... | n2i train-n2s MODEL STEPS nz,ny,nx BOX.f32... | n2i infer MODEL nz,ny,nx IN.f32 OUT.f32 | n2i volume MODEL IN.zarr OUT.zarr "
                    "[--width W] [--blend B] [--below L] [--mask M.npy --mz Z [--mdil D]] [--zr Z0,NZ] [--maskout 1]\n");
    return 2;
}
