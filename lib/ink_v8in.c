/* The SDK's v8-in lane (adapters/v8in.py), which runs the model repository's own code (YoussefMoNader/ink-8um-v8in at
   d89166b: predict.py, ink8um/modeling.py InkDetector, ink8um/inference.py predict_stack); A-hn and jeff's fine-tunes share
   the network. InstanceNorm3d(1, affine) on the 24 x 64 x 64 tile, trilinear (align_corners false) to 96 x 256 x 256,
   ResNet3D-50 (Kinetics-style: conv1 7^3 stride (1, 2, 2), max-pool (1, 3, 3) / (1, 2, 2), Bottleneck blocks 3 4 6 3 of
   64 128 256 512 x 4, stride 2 in every axis from layer2, BatchNorm), each level max-pooled over depth, a 2D U-Net decoder
   (bilinear x2, concat, 3^2 conv + BN + ReLU) and a 1^2 logit conv: 64 x 64 logits.

   Pipeline (predict_stack): the central 24 layers ((D - 24) / 2), uint8 clipped at 200, the depth order reversed for the
   reverse map; coverage = max over depth > 0 closed by a 7 x 7 ellipse (OpenCV); 64 px tiles at stride 21 lying entirely in
   the coverage (no edge-flush tile); input uint8 x float32(1 / 255); sigmoid; stitched as sum(p gkern / max) / tile count
   (gkern: the normal-CDF Gaussian of 64 px over +-1 sigma), clipped to [0, 1]. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

static nt cbr(nt x, const char *pre, const char *conv, const char *bn, int64_t co, int k, int s, int relu)
{
    char a[96], b[96];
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
/* the ResNet3D encoder (Bottleneck, layers[4], widths 64 128 256 512) shared with the other ResNet3D lanes: the four levels */
static void resnet3d(nt x, const char *pre, const int *layers, int64_t width, nt *f)
{
    char nm[96];
    snprintf(nm, sizeof nm, "%s.conv1", pre);
    nt y = ink_conv(x, nm, width, (int[]){7, 7, 7}, (int[]){1, 2, 2}, (int[]){3, 3, 3}, 0);
    snprintf(nm, sizeof nm, "%s.bn1", pre);
    y = nt_relu(ink_bn(y, nm, 1e-5));
    y = nt_max_pool(y, (int[]){1, 3, 3}, (int[]){1, 2, 2}, (int[]){0, 1, 1});
    int64_t in = width;
    for (int l = 0; l < 4; l++) {
        const int64_t planes = width << l;
        for (int b = 0; b < layers[l]; b++) {
            snprintf(nm, sizeof nm, "%s.layer%d.%d", pre, l + 1, b);
            const int s = b == 0 && l > 0 ? 2 : 1;
            y = bottleneck(y, nm, planes, s, b == 0 && (s != 1 || in != planes * 4));
            in = planes * 4;
        }
        f[l] = y;
    }
}
/* arch: {layers 1..4, width, upsample depth, upsample side}; default {3, 4, 6, 3, 64, 96, 256} */
static const int ARCH[7] = {3, 4, 6, 3, 64, 96, 256};
static nt forward(ink_model *m, nt x)
{
    const int64_t B = nt_dim(x, 0), T = nt_dim(x, -1);
    const int *a = m->p->arch ? m->p->arch : ARCH;
    nt y = nt_group_norm(x, 1, ink_P1(1, -1, "normalization.weight"), ink_P1(1, 0, "normalization.bias"), 1e-5);   /* InstanceNorm3d(1) */
    if (a[5] != nt_dim(x, 2) || a[6] != T) y = nt_upsample_linear(y, (int64_t[]){a[5], a[6], a[6]}, 0);
    nt f[4];
    resnet3d(y, "backbone", a, a[4], f);
    for (int l = 0; l < 4; l++) f[l] = nt_amax(f[l], 1u << 2, 0);   /* max over depth */
    for (int i = 3; i > 0; i--) {
        nt up = nt_upsample_linear(f[i], (int64_t[]){2 * nt_dim(f[i], 2), 2 * nt_dim(f[i], 3)}, 0);
        nt c = ink_cat2(f[i - 1], up, 1);
        char a[64], b[64];
        snprintf(a, sizeof a, "decoder.convs.%d.0", i - 1), snprintf(b, sizeof b, "decoder.convs.%d.1", i - 1);
        f[i - 1] = nt_relu(ink_bn(ink_conv(c, a, nt_dim(f[i - 1], 1), (int[]){3, 3}, nullptr, (int[]){1, 1}, 0), b, 1e-5));
    }
    (void)B;
    return ink_conv(f[0], "decoder.logit", 1, (int[]){1, 1}, nullptr, nullptr, 1);   /* [B][1][h][w] */
}
static nt probs(ink_model *m, nt x)
{
    const int64_t B = nt_dim(x, 0), T = nt_dim(x, -1);
    nt pr = nt_sigmoid(forward(m, x));
    if (nt_dim(pr, 2) != T) pr = nt_upsample_linear(pr, (int64_t[]){T, T}, 0);   /* predict_stack: bilinear to the tile */
    return ink_rs(pr, 3, B, T, T);
}

/* cv2.getStructuringElement(MORPH_ELLIPSE, (7, 7)) */
static const char ELL[7][8] = {"0001000", "0111110", "1111111", "1111111", "1111111", "0111110", "0001000"};
static void morph(const uint8_t *a, uint8_t *b, int64_t H, int64_t W, int dilate)   /* out-of-image pixels never count */
{
    for (int64_t y = 0; y < H; y++)
        for (int64_t x = 0; x < W; x++) {
            int v = dilate ? 0 : 1;
            for (int i = 0; i < 7; i++)
                for (int j = 0; j < 7; j++) {
                    const int64_t yy = y + i - 3, xx = x + j - 3;
                    if (ELL[i][j] != '1' || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                    if (dilate) v |= a[yy * W + xx];
                    else v &= a[yy * W + xx];
                }
            b[y * W + x] = (uint8_t)v;
        }
}
static int64_t infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    const int T = 64, ND = 24, st = m->p->stride;
    if (D < ND) { fprintf(stderr, "ink: v8in needs %d layers\n", ND); return -1; }
    const int64_t z0 = (D - ND) / 2;
    uint8_t *cov = calloc((size_t)(H * W), 1), *dil = malloc((size_t)(H * W)), *mask = malloc((size_t)(H * W));
    for (int64_t z = z0; z < z0 + ND; z++)
        for (int64_t i = 0; i < H * W; i++) cov[i] |= vol[z * H * W + i] > 0;
    morph(cov, dil, H, W, 1), morph(dil, mask, H, W, 0);
    /* tiles entirely inside the mask, y outer, x inner */
    int64_t *I = calloc((size_t)((H + 1) * (W + 1)), sizeof(int64_t));
    for (int64_t y = 0; y < H; y++)
        for (int64_t x = 0; x < W; x++) I[(y + 1) * (W + 1) + x + 1] = mask[y * W + x] + I[y * (W + 1) + x + 1] + I[(y + 1) * (W + 1) + x] - I[y * (W + 1) + x];
    int64_t cap = (H / st + 1) * (W / st + 1), n = 0, *ty = malloc(sizeof(int64_t) * (size_t)cap), *tx = malloc(sizeof(int64_t) * (size_t)cap);
    for (int64_t y = 0; y + T <= H; y += st)
        for (int64_t x = 0; x + T <= W; x += st)
            if (I[(y + T) * (W + 1) + x + T] - I[y * (W + 1) + x + T] - I[(y + T) * (W + 1) + x] + I[y * (W + 1) + x] == T * T) ty[n] = y, tx[n] = x, n++;
    /* gkern(64, 1) / max */
    double k1[64], cdf[65];
    for (int i = 0; i <= T; i++) cdf[i] = 0.5 * (1 + erf((-1.0 + 2.0 * i / T) / sqrt(2.0)));
    for (int i = 0; i < T; i++) k1[i] = cdf[i + 1] - cdf[i];
    float bl[64 * 64];
    double mx = 0;
    for (int i = 0; i < T * T; i++) mx = fmax(mx, k1[i / T] * k1[i % T]);
    for (int i = 0; i < T * T; i++) bl[i] = (float)(k1[i / T] * k1[i % T] / mx);
    const int64_t tv = (int64_t)ND * T * T, chunk = 8 * (int64_t)m->batch;
    float *xin = malloc(sizeof(float) * (size_t)(chunk * tv)), *prob = malloc(sizeof(float) * (size_t)(chunk * T * T));
    float *num = malloc(sizeof(float) * (size_t)(H * W)), *cnt = malloc(sizeof(float) * (size_t)(H * W));
    const float inv = (float)(1.0 / 255.0);
    for (int d = 1; d <= 2; d++) {
        float *out = d == 1 ? fwd : rev;
        if (!(dir & d) || !out) continue;
        memset(num, 0, sizeof(float) * (size_t)(H * W)), memset(cnt, 0, sizeof(float) * (size_t)(H * W));
        for (int64_t i0 = 0; i0 < n; i0 += chunk) {
            const int64_t k = n - i0 < chunk ? n - i0 : chunk;
            for (int64_t i = 0; i < k; i++)
                for (int z = 0; z < ND; z++) {
                    const int64_t zz = d == 2 ? z0 + ND - 1 - z : z0 + z;
                    for (int y = 0; y < T; y++)
                        for (int x = 0; x < T; x++) {
                            const int u = vol[(zz * H + ty[i0 + i] + y) * W + tx[i0 + i] + x];
                            xin[((i * ND + z) * T + y) * T + x] = (float)(u < 200 ? u : 200) * inv;
                        }
                }
            ink_run_tiles(m, xin, k, prob);
            for (int64_t i = 0; i < k; i++)
                for (int y = 0; y < T; y++)
                    for (int x = 0; x < T; x++) {
                        const int64_t o = (ty[i0 + i] + y) * W + tx[i0 + i] + x;
                        num[o] += prob[(i * T + y) * T + x] * bl[y * T + x], cnt[o] += 1;
                    }
        }
        for (int64_t i = 0; i < H * W; i++) {
            const float v = cnt[i] != 0 ? num[i] / cnt[i] : 0;
            out[i] = isfinite(v) ? fminf(fmaxf(v, 0), 1) : 0;
        }
    }
    if (valid) memset(valid, 1, (size_t)(H * W));   /* the SDK: the prepared validity, else everywhere */
    free(cov), free(dil), free(mask), free(I), free(ty), free(tx), free(xin), free(prob), free(num), free(cnt);
    return n * (((dir & 1) && fwd) + ((dir & 2) && rev));
}

static double train(ink_model *m, const float *x, const float *y, const float *mask, double lr)
{
    return ink_train_dice_bce(m, forward, 2e-5, 1e-6, x, y, mask, lr);   /* training/configs/v8in.json: lr 2e-5, weight_decay 1e-6 */
}
static int prepare(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, float *out)
{
    (void)m;
    return ink_prepare_clip(vol, D, H, W, dir, y0, x0, (D - 24) / 2, 24, 64, (float)(1.0 / 255.0), out);
}
const ink_ops ink_v8in_ops = {.forward = probs, .infer = infer, .train = train, .prepare = prepare};
