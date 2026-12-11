/* The SDK's canonical 2 um and Hecate lanes: the ResNet3D-152 + 3D U-Net decoder of ScrollPrize/villa's ink detection
   (the SDK's _vendor/canonical/model_resnet3d_3d_decoder.py + models/resnetall.py, _vendor/hecate.py).

   RegressionModel: BatchNorm3d(1) on the input ("normalization", eval statistics), the Kinetics ResNet3D (Bottleneck blocks
   3 8 36 3 of 64 128 256 512 x 4; conv1 7^3 stride (1, 2, 2) + max-pool (1, 3, 3) / (1, 2, 2), stride 2 in every axis from
   layer2), Decoder3DUNet: each level reduced (1^3 conv + GN(32) + ReLU) to 64 128 256 512, trilinear (align_corners false) up
   to the next level, concat, a residual block (two 3^3 conv + GN, 1^3 shortcut); the 64-channel feature volume at 1/4 of the
   tile in y, x.
   canonical (adapters/canonical2um.py): softmax over depth of a 1^3 attention conv, the depth-weighted sum, a 1^2 logit
   conv; sigmoid, bilinear to the tile. Pipeline: the central 62 planes (D / 2 - 31), / 255, 256 px tiles on the SDK's grid
   (stride 128, flush last tile), kept where at least 60 % of the tile has CT (any plane > 0), hanning(258)[1:-1]^2 / max
   weights, total / weight; 0 where no CT.
   Hecate (_vendor/hecate.py, Hecate.forward + predict): the same net under "canonical." with the outer planes dropped
   (2.4 um: margin 1 of 64; 9.6 um: conv1 3^3 stride 1, no max-pool, 16 planes); per-depth logits (the 2D logit conv on each
   plane) and scores (the attention conv plus depth_coordinate_scale (z - half) / half), softmax over depth where the column
   has CT (max-pooled to the feature grid), else 0.5; sigmoid of the weighted logits, bilinear to the tile, clamped to
   [eps, 1 - eps]. Pipeline: d planes from depth / 2 - d / 2 (the mirrored window, read deepest first, for reverse), tiles at
   the given stride from 0 to H - p (the last flush), each zero-padded, skipped if empty (its weight still counted), / the
   divisor (200 at 2.4 um, 255 at 9.6), probability x CT support x hann(p)^2 (clamped at .001), uint8 rint(255 sum / weight). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

/* arch: {layers 1..4, width, decoder width}; default {3, 8, 36, 3, 64, 64} */
static const int ARCH[6] = {3, 8, 36, 3, 64, 64};
typedef struct { int margin, xy, small_stem; double divisor; } hcfg;   /* hecate */

static nt cbr(nt x, const char *pre, const char *conv, const char *bn, int64_t co, int k, int s, int relu)
{
    char a[128], b[128];
    snprintf(a, sizeof a, "%s%s", pre, conv), snprintf(b, sizeof b, "%s%s", pre, bn);
    const int p = k / 2;
    nt y = ink_bn(ink_conv(x, a, co, (int[]){k, k, k}, (int[]){s, s, s}, (int[]){p, p, p}, 0), b, 1e-5);
    return relu ? nt_relu(y) : y;
}
static nt bottleneck(nt x, const char *pre, int64_t planes, int stride, int down)
{
    nt o = cbr(x, pre, ".conv1", ".bn1", planes, 1, 1, 1);
    o = cbr(o, pre, ".conv2", ".bn2", planes, 3, stride, 1);
    o = cbr(o, pre, ".conv3", ".bn3", planes * 4, 1, 1, 0);
    nt r = down ? cbr(x, pre, ".downsample.0", ".downsample.1", planes * 4, 1, stride, 0) : x;
    return nt_relu(nt_add(o, r));
}
static nt gnr(nt x, const char *pre, int relu)   /* GroupNorm(min(32, C)) (+ ReLU) */
{
    const int64_t c = nt_dim(x, 1);
    nt y = ink_gn(x, pre, (int)(c < 32 ? c : 32), 1e-5);
    return relu ? nt_relu(y) : y;
}
/* RegressionModel's normalisation, backbone and decoder up to the 64-channel feature volume; pre "" or "canonical." */
static nt features(nt x, const char *pre, const int *a, int small_stem)
{
    char nm[128];
    snprintf(nm, sizeof nm, "%snormalization", pre);
    x = ink_bn(x, nm, 1e-5);
    const int64_t width = a[4];
    snprintf(nm, sizeof nm, "%sbackbone.conv1", pre);
    nt y = small_stem ? ink_conv(x, nm, width, (int[]){3, 3, 3}, nullptr, (int[]){1, 1, 1}, 0)
                      : ink_conv(x, nm, width, (int[]){7, 7, 7}, (int[]){1, 2, 2}, (int[]){3, 3, 3}, 0);
    snprintf(nm, sizeof nm, "%sbackbone.bn1", pre);
    y = nt_relu(ink_bn(y, nm, 1e-5));
    if (!small_stem) y = nt_max_pool(y, (int[]){1, 3, 3}, (int[]){1, 2, 2}, (int[]){0, 1, 1});
    nt f[4];
    int64_t in = width;
    for (int l = 0; l < 4; l++) {
        const int64_t planes = width << l;
        for (int b = 0; b < a[l]; b++) {
            snprintf(nm, sizeof nm, "%sbackbone.layer%d.%d", pre, l + 1, b);
            const int s = b == 0 && l > 0 ? 2 : 1;
            y = bottleneck(y, nm, planes, s, b == 0 && (s != 1 || in != planes * 4));
            in = planes * 4;
        }
        f[l] = y;
    }
    for (int l = 0; l < 4; l++) {
        snprintf(nm, sizeof nm, "%sdecoder.channel_reduce.%d.0", pre, l);
        nt c = ink_conv(f[l], nm, (int64_t)a[5] << l, (int[]){1, 1, 1}, nullptr, nullptr, 0);
        snprintf(nm, sizeof nm, "%sdecoder.channel_reduce.%d.1", pre, l);
        f[l] = gnr(c, nm, 1);
    }
    nt h = f[3];
    for (int j = 0; j < 3; j++) {
        const int l = 2 - j;
        const int64_t co = (int64_t)a[5] << l;
        h = ink_cat2(nt_upsample_linear(h, (int64_t[]){nt_dim(f[l], 2), nt_dim(f[l], 3), nt_dim(f[l], 4)}, 0), f[l], 1);
        char b[128];
        snprintf(b, sizeof b, "%sdecoder.decoder_blocks.%d", pre, j);
        snprintf(nm, sizeof nm, "%s.shortcut", b);
        nt id = ink_conv(h, nm, co, (int[]){1, 1, 1}, nullptr, nullptr, 0);
        snprintf(nm, sizeof nm, "%s.conv1", b);
        nt r = ink_conv(h, nm, co, (int[]){3, 3, 3}, nullptr, (int[]){1, 1, 1}, 0);
        snprintf(nm, sizeof nm, "%s.gn1", b);
        r = gnr(r, nm, 1);
        snprintf(nm, sizeof nm, "%s.conv2", b);
        r = ink_conv(r, nm, co, (int[]){3, 3, 3}, nullptr, (int[]){1, 1, 1}, 0);
        snprintf(nm, sizeof nm, "%s.gn2", b);
        h = nt_relu(nt_add(gnr(r, nm, 0), id));
    }
    return h;
}
/* the 2D 1^2 logit conv (weight [1][C][1][1]) applied to every plane of [B][C][D][h][w] */
static nt logit3(nt f, const char *pre)
{
    char nm[128];
    snprintf(nm, sizeof nm, "%sdecoder.logit.weight", pre);
    const int64_t c = nt_dim(f, 1);
    nt w = ink_P(4, (int64_t[]){1, c, 1, 1}, sqrt(1.0 / (double)c), 0, "%s", nm);
    snprintf(nm, sizeof nm, "%sdecoder.logit.bias", pre);
    nt y = nt_conv(f, nt_reshape(w, 5, (int64_t[]){1, c, 1, 1, 1}), nullptr, nullptr, nullptr, 1);
    return nt_add(y, ink_chanv(ink_P1(1, 0, "%s", nm), 5));
}
static nt attn_scores(nt f, const char *pre)
{
    char nm[128];
    snprintf(nm, sizeof nm, "%sdecoder.depth_collapse.attn_conv", pre);
    return ink_conv(f, nm, 1, (int[]){1, 1, 1}, nullptr, nullptr, 1);
}

static int canonical_open(ink_model *m, const char *ckpt)
{
    (void)ckpt;
    m->ptkey = "state_dict";   /* a Lightning checkpoint */
    return 0;
}
static nt canonical_forward(ink_model *m, nt x)
{
    const int *a = m->p->arch ? m->p->arch : ARCH;
    const int64_t B = nt_dim(x, 0), T = nt_dim(x, -1);
    nt f = features(x, "", a, 0);
    nt w = nt_softmax(attn_scores(f, ""), 2);                                   /* DepthAttentionCollapse */
    nt c = nt_sum(nt_mul(f, w), 1u << 2, 0);                                    /* [B][C][h][w] */
    nt lg = ink_conv(c, "decoder.logit", 1, (int[]){1, 1}, nullptr, nullptr, 1);
    nt p = nt_sigmoid(lg);
    if (nt_dim(p, -1) != T) p = nt_upsample_linear(p, (int64_t[]){T, T}, 0);
    return ink_rs(p, 3, B, T, T);
}

static int hecate_open(ink_model *m, const char *ckpt)
{
    (void)ckpt;
    hcfg *c = m->cfg = malloc(sizeof(hcfg));
    const int k24 = m->p->a == 24;
    *c = (hcfg){k24 ? 1 : 0, k24 ? 4 : 1, !k24, k24 ? 200.0 : 255.0};
    m->ptkey = "ema_model";
    return 0;
}
static nt hecate_forward(ink_model *m, nt x)
{
    const hcfg *c = m->cfg;
    const int *a = m->p->arch ? m->p->arch : ARCH;
    const int64_t B = nt_dim(x, 0), d = nt_dim(x, 2), T = nt_dim(x, -1);
    nt xi = c->margin ? ink_sl(x, 2, c->margin, d - c->margin) : x;
    nt f = features(xi, "canonical.", a, c->small_stem);
    const int64_t Dp = nt_dim(f, 2), half = Dp / 2;
    nt lg = logit3(f, "canonical.");                                            /* [B][1][D'][h][w] */
    float *z = malloc(sizeof(float) * (size_t)Dp);
    for (int64_t i = 0; i < Dp; i++) z[i] = (float)(i - half) / (float)half;
    nt zc = nt_input(NT_F32, 5, (int64_t[]){1, 1, Dp, 1, 1}, z);
    free(z);
    nt dcs = ink_P(0, (int64_t[]){1}, 0, 0, "depth_coordinate_scale");
    nt w = nt_softmax(nt_add(attn_scores(f, "canonical."), nt_mul(dcs, zc)), 2);
    nt v = nt_sigmoid(nt_sum(nt_mul(w, lg), 1u << 2, 0));                       /* [B][1][h][w] */
    /* CT support: any plane of the tile > 0, max-pooled to the feature grid; no support: 0.5 */
    nt sup = nt_cast(nt_gt(nt_reshape(nt_amax(x, (1u << 1) | (1u << 2), 0), 4, (int64_t[]){B, 1, T, T}), nt_const(0)), NT_F32);
    nt sl = c->xy > 1 ? nt_max_pool(sup, (int[]){c->xy, c->xy}, nullptr, nullptr) : sup;
    v = nt_add(nt_mul(sl, v), nt_muls(nt_adds(nt_neg(sl), 1), 0.5));
    if (nt_dim(v, -1) != T) v = nt_upsample_linear(v, (int64_t[]){T, T}, 0);
    const double eps = 1.1920928955078125e-07;
    return ink_rs(nt_clamp(v, eps, 1 - eps), 3, B, T, T);
}

/* ---- pipelines ---- */
static int64_t canonical_infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    const int F = m->p->depth, T = m->p->tile, st = m->p->stride;
    if (D < F) { fprintf(stderr, "ink: canonical needs %d layers\n", F); return -1; }
    if (!(dir & INK_FORWARD) || !fwd) { fprintf(stderr, "ink: canonical provides forward only\n"); return -1; }
    const int64_t lo = D / 2 - F / 2, h = H > T ? H : T, w = W > T ? W : T;
    uint8_t *ok = calloc((size_t)(h * w), 1);
    for (int64_t z = lo; z < lo + F; z++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) ok[y * w + x] |= vol[(z * H + y) * W + x] > 0;
    int64_t *ys = malloc(sizeof(int64_t) * (size_t)(h + 2)), *xs = malloc(sizeof(int64_t) * (size_t)(w + 2));
    const int ny = ink_grid(h, T, st, ys), nx = ink_grid(w, T, st, xs);
    int64_t *ty = malloc(sizeof(int64_t) * (size_t)(ny * nx)), *tx = malloc(sizeof(int64_t) * (size_t)(ny * nx)), n = 0;
    for (int i = 0; i < ny; i++)
        for (int j = 0; j < nx; j++) {
            int64_t c = 0;
            for (int64_t y = ys[i]; y < ys[i] + T; y++)
                for (int64_t x = xs[j]; x < xs[j] + T; x++) c += ok[y * w + x];
            if ((float)c / (float)(T * T) >= 0.6f) ty[n] = ys[i], tx[n] = xs[j], n++;   /* min_valid_ratio */
        }
    float *win = malloc(sizeof(float) * (size_t)(T * T)), *h1 = malloc(sizeof(float) * (size_t)T);
    for (int i = 0; i < T; i++) h1[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * (i + 1) / (T + 1)));   /* np.hanning(T + 2)[1:-1] */
    float mx = 0;
    for (int i = 0; i < T * T; i++) mx = fmaxf(mx, win[i] = h1[i / T] * h1[i % T]);
    for (int i = 0; i < T * T; i++) win[i] /= mx;
    const int64_t tv = (int64_t)F * T * T, chunk = 4 * (int64_t)m->batch;
    float *xin = malloc(sizeof(float) * (size_t)(chunk * tv)), *prob = malloc(sizeof(float) * (size_t)(chunk * T * T));
    float *tot = calloc((size_t)(h * w), sizeof(float)), *nrm = calloc((size_t)(h * w), sizeof(float));
    for (int64_t i0 = 0; i0 < n; i0 += chunk) {
        const int64_t k = n - i0 < chunk ? n - i0 : chunk;
        for (int64_t i = 0; i < k; i++)
            for (int z = 0; z < F; z++)
                for (int y = 0; y < T; y++)
                    for (int x = 0; x < T; x++) {
                        const int64_t yy = ty[i0 + i] + y, xx = tx[i0 + i] + x;
                        xin[((i * F + z) * T + y) * T + x] = yy < H && xx < W ? (float)vol[((lo + z) * H + yy) * W + xx] / 255.0f : 0.0f;
                    }
        ink_run_tiles(m, xin, k, prob);
        for (int64_t i = 0; i < k; i++)
            for (int y = 0; y < T; y++)
                for (int x = 0; x < T; x++) {
                    const int64_t o = (ty[i0 + i] + y) * w + tx[i0 + i] + x;
                    tot[o] += prob[(i * T + y) * T + x] * win[y * T + x], nrm[o] += win[y * T + x];
                }
    }
    for (int64_t y = 0; y < H; y++)
        for (int64_t x = 0; x < W; x++) {
            const int64_t o = y * w + x;
            fwd[y * W + x] = ok[o] && nrm[o] > 0 ? tot[o] / fmaxf(nrm[o], 1e-20f) : 0.0f;
            if (valid) valid[y * W + x] = ok[o];
        }
    if (rev && (dir & INK_REVERSE)) memset(rev, 0, sizeof(float) * (size_t)(H * W));
    free(ok), free(ys), free(xs), free(ty), free(tx), free(win), free(h1), free(xin), free(prob), free(tot), free(nrm);
    return n;
}

static int64_t hecate_infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    const hcfg *c = m->cfg;
    const int d = m->p->depth, p = m->p->tile, st = m->p->stride;
    if (D < d) { fprintf(stderr, "ink: hecate needs %d layers\n", d); return -1; }
    const int64_t z0 = D / 2 - d / 2;
    /* axis_starts: range(0, max(0, len - p), stride) + [max(0, len - p)] */
    int64_t *ys = malloc(sizeof(int64_t) * (size_t)(H / st + 2)), *xs = malloc(sizeof(int64_t) * (size_t)(W / st + 2));
    int ny = 0, nx = 0;
    for (int64_t s = 0; s < (H > p ? H - p : 0); s += st) ys[ny++] = s;
    ys[ny++] = H > p ? H - p : 0;
    for (int64_t s = 0; s < (W > p ? W - p : 0); s += st) xs[nx++] = s;
    xs[nx++] = W > p ? W - p : 0;
    float *win = malloc(sizeof(float) * (size_t)(p * p)), *h1 = malloc(sizeof(float) * (size_t)p);
    for (int i = 0; i < p; i++) h1[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * i / (p - 1)));   /* hann_window(p, periodic=False) */
    float mx = 0;
    for (int i = 0; i < p * p; i++) mx = fmaxf(mx, win[i] = h1[i / p] * h1[i % p]);
    for (int i = 0; i < p * p; i++) win[i] = fmaxf(win[i] / fmaxf(mx, 1.1920929e-07f), 0.001f);
    const int64_t tv = (int64_t)d * p * p, chunk = 8 * (int64_t)m->batch, ntile = (int64_t)ny * nx;
    float *xin = malloc(sizeof(float) * (size_t)(chunk * tv)), *prob = malloc(sizeof(float) * (size_t)(chunk * p * p));
    uint8_t *sup = malloc((size_t)(chunk * p * p));
    int64_t *ay = malloc(sizeof(int64_t) * (size_t)chunk), *ax = malloc(sizeof(int64_t) * (size_t)chunk);
    float *num = malloc(sizeof(float) * (size_t)(H * W)), *den = malloc(sizeof(float) * (size_t)(H * W));
    int64_t run = 0;
    for (int r = 1; r <= 2; r++) {
        float *out = r == 1 ? fwd : rev;
        if (!(dir & r) || !out) continue;
        const int64_t zs = r == 2 ? D - z0 - d : z0;   /* the reverse window, read deepest first */
        memset(num, 0, sizeof(float) * (size_t)(H * W)), memset(den, 0, sizeof(float) * (size_t)(H * W));
        int64_t k = 0;
        for (int64_t t = 0; t <= ntile; t++) {
            if (t < ntile) {
                const int64_t y0 = ys[t / nx], x0 = xs[t % nx], ph = H - y0 < p ? H - y0 : p, pw = W - x0 < p ? W - x0 : p;
                for (int64_t y = 0; y < ph; y++)
                    for (int64_t x = 0; x < pw; x++) den[(y0 + y) * W + x0 + x] += win[y * p + x];
                float *xi = xin + k * tv;
                uint8_t *si = sup + k * p * p;
                int any = 0;
                memset(si, 0, (size_t)(p * p));
                for (int z = 0; z < d; z++) {
                    const int64_t zz = r == 2 ? zs + d - 1 - z : zs + z;
                    for (int64_t y = 0; y < p; y++)
                        for (int64_t x = 0; x < p; x++) {
                            const int u = y < ph && x < pw ? vol[(zz * H + y0 + y) * W + x0 + x] : 0;
                            xi[(z * p + y) * p + x] = (float)u / (float)c->divisor;
                            if (u) si[y * p + x] = 1, any = 1;
                        }
                }
                if (!any) continue;
                ay[k] = y0, ax[k] = x0, k++;
            }
            if (k == chunk || (t == ntile && k)) {
                ink_run_tiles(m, xin, k, prob);
                for (int64_t i = 0; i < k; i++) {
                    const int64_t ph = H - ay[i] < p ? H - ay[i] : p, pw = W - ax[i] < p ? W - ax[i] : p;
                    for (int64_t y = 0; y < ph; y++)
                        for (int64_t x = 0; x < pw; x++)
                            num[(ay[i] + y) * W + ax[i] + x] += prob[(i * p + y) * p + x] * (float)sup[(i * p + y) * p + x] * win[y * p + x];
                }
                run += k, k = 0;
            }
        }
        const int fl = ink_float_maps();
        for (int64_t i = 0; i < H * W; i++) {   /* uint8 rint(255 clip(sum / weight)), then / 255 */
            const float v = fminf(fmaxf(num[i] / den[i], 0), 1);
            out[i] = fl ? v : (float)nearbyintf(v * 255.0f) / 255.0f;
        }
    }
    if (valid)
        for (int64_t i = 0; i < H * W; i++) {
            uint8_t a = 0;
            for (int64_t z = 0; z < D && !a; z++) a = vol[z * H * W + i] > 0;
            valid[i] = a;
        }
    free(ys), free(xs), free(win), free(h1), free(xin), free(prob), free(sup), free(ay), free(ax), free(num), free(den);
    return run;
}

const ink_ops ink_canonical_ops = {canonical_open, canonical_forward, nullptr, canonical_infer};
const ink_ops ink_hecate_ops = {hecate_open, hecate_forward, nullptr, hecate_infer};
