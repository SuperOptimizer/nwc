/* dino3d: scrollprize ink_3d_dino_guided (ckpt_78k_fullsup, MIT; the EMA weights), the team's 2.4 um 3D ink net, on a surface volume. The gambiarra network (ink_gambiarra.c) with a stem
   (shared_encoder.stem.convs.0, conv3 + IN + LeakyReLU, 32) and seven stages 32 64 128 256 320 320 320 of 1 3 4 6 6 6 6 blocks. Input: the volume at 2.4 um, its central `depth` layers,
   256^2 tiles at stride 128, each tile's box clipped to its own 1st / 99th percentile and scaled to [0, 1] (percentile_minmax); the map is the mean of the voxel probabilities over the
   2 INK_GAMB_BAND + 1 layers about INK_GAMB_OFF (default 8 to each side, ~ +- 19 um); gaussian blend, sigma tile / 8. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

enum { NS = 7, BAND = 8 };
static const int FEAT[NS] = {32, 64, 128, 256, 320, 320, 320}, NBLK[NS] = {1, 3, 4, 6, 6, 6, 6};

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
    nt sk[NS], y = cnl(x, "shared_encoder.stem.convs.0", f[0], 3, 1, 1, 1);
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

typedef struct {
    const uint8_t *vol;
    int64_t H, W, z0;
    int d, T;
    const int64_t *ay, *ax;
    const float *win;
    float *num, *den;
} job;
static void prep_tile(void *v, int64_t i, float *xi)
{
    const job *j = v;
    const int64_t H = j->H, W = j->W, y0 = j->ay[i], x0 = j->ax[i];
    const int T = j->T, d = j->d, m = 0;   /* the percentiles' box: the tile's own box */
    int64_t hist[256] = {0}, n = 0;
    const int64_t py0 = y0 - m < 0 ? 0 : y0 - m, px0 = x0 - m < 0 ? 0 : x0 - m;
    const int64_t py1 = y0 + T + m > H ? H : y0 + T + m, px1 = x0 + T + m > W ? W : x0 + T + m;
    for (int64_t z = j->z0; z < j->z0 + d; z++)
        for (int64_t y = py0; y < py1; y++)
            for (int64_t x = px0; x < px1; x++) hist[j->vol[(z * H + y) * W + x]]++, n++;
    const double lo = pct(hist, n, 1), hi = pct(hist, n, 99), sc = hi - lo < 1e-6 ? 0 : 1 / (hi - lo);
    float lut[256];
    for (int u = 0; u < 256; u++) lut[u] = (float)((fmin(fmax(u, lo), hi) - lo) * sc);
    for (int64_t z = 0; z < d; z++)
        for (int64_t y = 0; y < T; y++)
            for (int64_t x = 0; x < T; x++)
                xi[(z * T + y) * T + x] = lut[y0 + y < H && x0 + x < W ? j->vol[((j->z0 + z) * H + y0 + y) * W + x0 + x] : 0];
}
static void blend_tile(void *v, int64_t i, const float *prob)
{
    const job *j = v;
    const int T = j->T;
    for (int64_t y = 0; y < T && j->ay[i] + y < j->H; y++)
        for (int64_t x = 0; x < T && j->ax[i] + x < j->W; x++) {
            const int64_t o = (j->ay[i] + y) * j->W + j->ax[i] + x;
            j->num[o] += prob[y * T + x] * j->win[y * T + x], j->den[o] += j->win[y * T + x];
        }
}

static int64_t infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    const int d = m->p->depth, T = m->p->tile, st = m->p->stride;
    if (D < d) { fprintf(stderr, "ink: dino3d needs %d layers (surfrender --res)\n", d); return -1; }
    if (!(dir & INK_FORWARD) || !fwd) { fprintf(stderr, "ink: dino3d provides forward only\n"); return -1; }
    const int64_t z0 = D / 2 - d / 2, zc = D / 2, h = H > T ? H : T, w = W > T ? W : T;
    int64_t *ys = malloc(sizeof(int64_t) * (size_t)(h / st + 3)), *xs = malloc(sizeof(int64_t) * (size_t)(w / st + 3));
    const int ny = ink_grid(h, T, st, ys), nx = ink_grid(w, T, st, xs);
    float *win = malloc(sizeof(float) * (size_t)(T * T)), *h1 = malloc(sizeof(float) * (size_t)T);
    for (int i = 0; i < T; i++) h1[i] = (float)exp(-0.5 * pow((i - (T - 1) / 2.0) / (T / 8.0), 2));   
    for (int i = 0; i < T * T; i++) win[i] = fmaxf(h1[i / T] * h1[i % T], 1e-6f);
    const int64_t ntile = (int64_t)ny * nx;
    int64_t *ay = malloc(sizeof(int64_t) * (size_t)ntile), *ax = malloc(sizeof(int64_t) * (size_t)ntile), run = 0;
    float *num = calloc((size_t)(H * W), sizeof(float)), *den = calloc((size_t)(H * W), sizeof(float));
    for (int64_t t = 0; t < ntile; t++) {
        const int64_t y0 = ys[t / nx], x0 = xs[t % nx];
        int any = 0;
        for (int64_t y = y0; y < y0 + T && y < H && !any; y++)
            for (int64_t x = x0; x < x0 + T && x < W && !any; x++) any = vol[(zc * H + y) * W + x] > 0;
        if (any) ay[run] = y0, ax[run] = x0, run++;
    }
    ink_run_piped(m, run, prep_tile, blend_tile, &(job){vol, H, W, z0, d, T, ay, ax, win, num, den});
    ink_add_sums(num, den, H * W);
    for (int64_t i = 0; i < H * W; i++) {
        const int ok = vol[zc * H * W + i] > 0;
        fwd[i] = ok && den[i] > 0 ? num[i] / den[i] : 0.0f;
        if (valid) valid[i] = (uint8_t)ok;
    }
    if (rev && (dir & INK_REVERSE)) memset(rev, 0, sizeof(float) * (size_t)(H * W));
    free(ys), free(xs), free(win), free(h1), free(ay), free(ax), free(num), free(den);
    return run;
}

const ink_ops ink_dino3d_ops = {nullptr, forward, nullptr, infer};
