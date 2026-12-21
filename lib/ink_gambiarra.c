/* gambiarra: scrollprize/ink_paris4_3d_4.8um_gambiarra (HF, MIT), the Paris 4 3D ink net, on a surface volume.
   Net (villa branch ink-paris4-3d-gambiarra, NetworkFromConfig "unet"; ufsm tests/gambiarra_ref.py): encoder stages of BasicBlockD
   (features 32 64 128 256 320, blocks 1 2 2 2 2, the first block of stages 1-4 strided 2; conv3 + InstanceNorm3d(affine, 1e-5) +
   LeakyReLU(0.01), conv3 + IN, skip [AvgPool3d(2)] + [1^3 conv (no bias) + IN] where the stride or width changes, add, LeakyReLU),
   decoder ConvTranspose3d(2, 2) -> cat(up, skip) -> conv3 + IN + LeakyReLU, head task_heads.ink 1^3 -> one logit a voxel;
   24,500,769 parameters, 64^3 input at 4.8 um (upstream: 128^3 of a 2.4 um scan avg-pooled 2).
   Pipeline here (not upstream's, which runs on CT boxes): the surface volume rendered at 4.8 um a pixel and a layer
   (surfrender --res), its central 64 layers; 64^2 tiles at stride 32; each tile's input clipped to the 1st / 99th percentile
   of its parent (the 64 layers over the 128^2 window centred on the tile, np.percentile linear, zeros included) and scaled to
   [0, 1] (volume.normalize_reference); the map is the mean over the 9 central layers (the surface +- 4 layers, ~ +- 19 um:
   the plateau of its depth profile) of the voxel probabilities; gaussian blend (sigma 8, as upstream); tiles with no CT on the centre layer skipped. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

enum { NS = 5, BAND = 4 };
static const int FEAT[NS] = {32, 64, 128, 256, 320}, NBLK[NS] = {1, 2, 2, 2, 2};

static nt lrelu(nt x) { return nt_max(x, nt_muls(x, 0.01)); }
static nt cnl(nt x, const char *pre, int64_t co, int k, int s, int bias, int act)   /* ConvDropoutNormReLU: pre.conv, pre.norm */
{
    char a[160], b[160];
    snprintf(a, sizeof a, "%s.conv", pre), snprintf(b, sizeof b, "%s.norm", pre);
    nt y = ink_gn(ink_conv(x, a, co, (int[]){k, k, k}, (int[]){s, s, s}, (int[]){k / 2, k / 2, k / 2}, bias), b, (int)co, 1e-5);
    return act ? lrelu(y) : y;
}
static nt block(nt x, const char *pre, int64_t co, int s)
{
    char nm[160];
    snprintf(nm, sizeof nm, "%s.conv1", pre);
    nt o = cnl(x, nm, co, 3, s, 1, 1);
    snprintf(nm, sizeof nm, "%s.conv2", pre);
    o = cnl(o, nm, co, 3, 1, 1, 0);
    nt r = x;
    if (s != 1) r = nt_avg_pool(r, (int[]){s, s, s}, (int[]){s, s, s}, nullptr);
    if (nt_dim(x, 1) != co) {
        snprintf(nm, sizeof nm, "%s.skip.%d", pre, s != 1);
        r = cnl(r, nm, co, 1, 1, 0, 0);
    }
    return lrelu(nt_add(o, r));
}
static nt transp(nt x, const char *pre, int64_t co)   /* ConvTranspose3d(kernel = stride = 2): a 1^3 conv to co 8, pixel shuffle */
{
    const int64_t ci = nt_dim(x, 1);
    nt w = ink_P(5, (int64_t[]){ci, co, 2, 2, 2}, sqrt(1.0 / (double)(co * 8)), 0, "%s.weight", pre);
    nt w2 = ink_rs(nt_permute(w, (int[]){1, 2, 3, 4, 0}), 5, co * 8, ci, (int64_t)1, (int64_t)1, (int64_t)1);
    nt y = nt_pixel_shuffle(nt_conv(x, w2, nullptr, nullptr, nullptr, 1), (int[]){2, 2, 2});
    return nt_add(y, ink_chanv(ink_P1(co, 0, "%s.bias", pre), 5));
}
static const int *arch(const ink_model *m) { return m->p->arch ? m->p->arch : FEAT; }   /* tests: shrunk widths */

/* the voxel logits [B][1][d][t][t] */
static nt logits(ink_model *m, nt x)
{
    const int *f = arch(m);
    char nm[160];
    nt sk[NS], y = x;
    for (int s = 0; s < NS; s++) {
        for (int b = 0; b < NBLK[s]; b++) {
            snprintf(nm, sizeof nm, "shared_encoder.stages.%d.blocks.%d", s, b);
            y = block(y, nm, f[s], b || !s ? 1 : 2);
        }
        sk[s] = y;
    }
    for (int i = 0; i < NS - 1; i++) {
        const int lo = NS - 2 - i;
        snprintf(nm, sizeof nm, "shared_decoder.transpconvs.%d", i);
        y = ink_cat2(transp(y, nm, f[lo]), sk[lo], 1);
        snprintf(nm, sizeof nm, "shared_decoder.stages.%d.convs.0", i);
        y = cnl(y, nm, f[lo], 3, 1, 1, 1);
    }
    return ink_conv(y, "task_heads.ink", 1, (int[]){1, 1, 1}, nullptr, nullptr, 1);
}
/* INK_GAMB_OFF=k, INK_GAMB_BAND=b (default 0, 4): the map is the mean over layers centre + k - b .. centre + k + b (a depth
   profile: one run per k with b = 0) */
static int envi(const char *n, int dflt)
{
    const char *v = getenv(n);
    return v && *v ? atoi(v) : dflt;
}
static nt forward(ink_model *m, nt x)
{
    const int64_t B = nt_dim(x, 0), d = nt_dim(x, 2), T = nt_dim(x, 3);
    const int off = envi("INK_GAMB_OFF", 0), band = envi("INK_GAMB_BAND", BAND);
    int64_t lo = d / 2 + off - band, hi = d / 2 + off + band + 1;
    lo = lo < 0 ? 0 : lo, hi = hi > d ? d : hi;
    nt p = nt_sigmoid(ink_rs(logits(m, x), 4, B, d, T, T));
    p = ink_sl(p, 1, lo, hi);
    return nt_muls(nt_sum(p, 1u << 1, 0), 1.0 / (double)(hi - lo));   /* [B][T][T] */
}

/* np.percentile (linear) of n values given by their histogram */
static double pct(const int64_t *h, int64_t n, double q)
{
    const double r = q / 100.0 * (double)(n - 1);
    const int64_t lo = (int64_t)floor(r);
    int64_t c = 0;
    int a = -1, b = -1;
    for (int v = 0; v < 256; v++) {
        c += h[v];
        if (a < 0 && c > lo) a = v;
        if (b < 0 && c > lo + 1) b = v;
        if (b >= 0) break;
    }
    if (b < 0) b = a;
    return a + (r - (double)lo) * (b - a);
}

static int64_t infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    const int d = m->p->depth, T = m->p->tile, st = m->p->stride;
    if (D < d) { fprintf(stderr, "ink: gambiarra needs %d layers (surfrender --res)\n", d); return -1; }
    if (!(dir & INK_FORWARD) || !fwd) { fprintf(stderr, "ink: gambiarra provides forward only\n"); return -1; }
    const int64_t z0 = D / 2 - d / 2, zc = D / 2, h = H > T ? H : T, w = W > T ? W : T;
    int64_t *ys = malloc(sizeof(int64_t) * (size_t)(h / st + 3)), *xs = malloc(sizeof(int64_t) * (size_t)(w / st + 3));
    const int ny = ink_grid(h, T, st, ys), nx = ink_grid(w, T, st, xs);
    float *win = malloc(sizeof(float) * (size_t)(T * T)), *h1 = malloc(sizeof(float) * (size_t)T);
    for (int i = 0; i < T; i++) h1[i] = (float)exp(-0.5 * pow((i - (T - 1) / 2.0) / 8.0, 2));   /* upstream: gaussian, sigma 8 */
    for (int i = 0; i < T * T; i++) win[i] = fmaxf(h1[i / T] * h1[i % T], 1e-6f);
    const int64_t tv = (int64_t)d * T * T, chunk = 4 * (int64_t)m->batch;
    float *xin = malloc(sizeof(float) * (size_t)(chunk * tv)), *prob = malloc(sizeof(float) * (size_t)(chunk * T * T));
    int64_t *ay = malloc(sizeof(int64_t) * (size_t)chunk), *ax = malloc(sizeof(int64_t) * (size_t)chunk);
    float *num = calloc((size_t)(H * W), sizeof(float)), *den = calloc((size_t)(H * W), sizeof(float));
    const int64_t ntile = (int64_t)ny * nx;
    int64_t k = 0, run = 0;
    for (int64_t t = 0; t <= ntile; t++) {
        if (t < ntile) {
            const int64_t y0 = ys[t / nx], x0 = xs[t % nx];
            int any = 0;
            for (int64_t y = y0; y < y0 + T && y < H && !any; y++)
                for (int64_t x = x0; x < x0 + T && x < W && !any; x++) any = vol[(zc * H + y) * W + x] > 0;
            if (any) {
                /* the parent: the d layers over the 2T window centred on the tile (clamped to the volume) */
                int64_t hist[256] = {0}, n = 0;
                const int64_t py0 = y0 - T / 2 < 0 ? 0 : y0 - T / 2, px0 = x0 - T / 2 < 0 ? 0 : x0 - T / 2;
                const int64_t py1 = y0 + T + T / 2 > H ? H : y0 + T + T / 2, px1 = x0 + T + T / 2 > W ? W : x0 + T + T / 2;
                for (int64_t z = z0; z < z0 + d; z++)
                    for (int64_t y = py0; y < py1; y++)
                        for (int64_t x = px0; x < px1; x++) hist[vol[(z * H + y) * W + x]]++, n++;
                const double lo = pct(hist, n, 1), hi = pct(hist, n, 99), sc = hi - lo < 1e-6 ? 0 : 1 / (hi - lo);
                float *xi = xin + k * tv;
                for (int64_t z = 0; z < d; z++)
                    for (int64_t y = 0; y < T; y++)
                        for (int64_t x = 0; x < T; x++) {
                            const double u = y0 + y < H && x0 + x < W ? vol[((z0 + z) * H + y0 + y) * W + x0 + x] : 0;
                            xi[(z * T + y) * T + x] = (float)((fmin(fmax(u, lo), hi) - lo) * sc);
                        }
                ay[k] = y0, ax[k] = x0, k++;
            }
        }
        if (k == chunk || (t == ntile && k)) {
            ink_run_tiles(m, xin, k, prob);
            for (int64_t i = 0; i < k; i++)
                for (int64_t y = 0; y < T && ay[i] + y < H; y++)
                    for (int64_t x = 0; x < T && ax[i] + x < W; x++) {
                        const int64_t o = (ay[i] + y) * W + ax[i] + x;
                        num[o] += prob[(i * T + y) * T + x] * win[y * T + x], den[o] += win[y * T + x];
                    }
            run += k, k = 0;
        }
    }
    for (int64_t i = 0; i < H * W; i++) {
        const int ok = vol[zc * H * W + i] > 0;
        fwd[i] = ok && den[i] > 0 ? num[i] / den[i] : 0.0f;
        if (valid) valid[i] = (uint8_t)ok;
    }
    if (rev && (dir & INK_REVERSE)) memset(rev, 0, sizeof(float) * (size_t)(H * W));
    free(ys), free(xs), free(win), free(h1), free(xin), free(prob), free(ay), free(ax), free(num), free(den);
    return run;
}

const ink_ops ink_gambiarra_ops = {nullptr, forward, nullptr, infer};
