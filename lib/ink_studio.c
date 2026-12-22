/* The SDK's Studio lane (adapters/studio.py, Priyank Aranke's priyankaranke/vesuvius-studio-multiscroll-cpt at 235e3be, its
   hf/ model.py and inference.py vendored by the SDK as _vendor/studio): DeepResidualUNet(deeper=False), a 3D U-Net on
   16 x 128 x 128 windows. Stem 3^3 conv to 48; encoder stages of 48 96 192 384 640 channels with 2 3 4 5 6 residual blocks
   (GroupNorm(gcd(32, c)) + SiLU + 3^3 conv, twice, no biases); between stages GN + SiLU + a 3^3 conv of stride (1, 2, 2)
   first, 2 after; decoder: trilinear (align_corners false) to the skip's size, a 1^3 conv to its width, concat, GN + SiLU +
   1^3 conv (fuse), 3 3 2 2 residual blocks; head GN + SiLU + 1^3 conv (bias) -> 16 x 128 x 128 logits, summed over depth
   with softmax(depth_logits) weights.

   Pipeline: planes n / 2 - 7 .. n / 2 + 8 (a 16-plane stack used whole), forward in stored order, reverse deepest first;
   windows of 128 px at (y - 16, x - 16) for y, x on range(0, h, stride) plus h - 96 (stride 64 in both profiles), the parts
   outside the image reflect-padded (numpy's reflect, of the cropped part); uint8 clamped to 200, / 255; the central 96 px
   of the sigmoid, weighted by a pixel-centred Hann window (0.5 - 0.5 cos(2 pi (i + .5) / 96), outer product); the
   weighted mean where the weight is positive, 0 where all 16 planes are 0. A window whose central 96 px hold only such
   pixels is not run. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

/* arch: widths[5], encoder blocks[5], decoder blocks[4]; default the released network */
static const int ARCH[14] = {48, 96, 192, 384, 640, 2, 3, 4, 5, 6, 3, 3, 2, 2};
enum { PL = 16, T = 128, K = 96, OFF = 16 };

static double DROPS[5] = {.02, .05, .10, .15, .20};   /* Dropout3d of the residual branches, per stage (training) */
static int TRAIN;          /* building a training step: Dropout3d on */
static uint64_t DSEED;     /* its masks: a seed per block and step */

static int gcd(int a, int b) { return b ? gcd(b, a % b) : a; }
static nt gns(nt x, const char *pre)   /* norm(c) + SiLU */
{
    const int c = (int)nt_dim(x, 1);
    return nt_silu(ink_gn(x, pre, gcd(32, c), 1e-5));
}
static nt conv3(nt x, const char *pre, int64_t co, const int *s)
{
    return ink_conv(x, pre, co, (int[]){3, 3, 3}, s ? s : (int[]){1, 1, 1}, (int[]){1, 1, 1}, 0);
}
static nt resblock(nt x, const char *pre, double drop)
{
    char a[96];
    snprintf(a, sizeof a, "%s.branch.0", pre);
    nt h = gns(x, a);
    snprintf(a, sizeof a, "%s.branch.2", pre);
    h = conv3(h, a, nt_dim(x, 1), nullptr);
    snprintf(a, sizeof a, "%s.branch.3", pre);
    h = gns(h, a);
    if (TRAIN && drop > 0) {   /* Dropout3d: whole channels of a sample, kept ones scaled by 1 / (1 - p) */
        nt keep = nt_cast(nt_ge(nt_rand(5, (int64_t[]){nt_dim(h, 0), nt_dim(h, 1), 1, 1, 1}, ++DSEED), nt_const(drop)), NT_F32);
        h = nt_mul(h, nt_muls(keep, 1 / (1 - drop)));
    }
    snprintf(a, sizeof a, "%s.branch.6", pre);
    h = conv3(h, a, nt_dim(x, 1), nullptr);
    return nt_add(x, h);
}
static nt logits(ink_model *m, nt x)   /* [B][1][H][W] */
{
    const int *a = m->p->arch ? m->p->arch : ARCH;
    const int *w = a, *cnt = a + 5, *dc = a + 10;
    const int64_t D = nt_dim(x, 2);
    char nm[96];
    nt y = conv3(x, "stem", w[0], nullptr), skip[4];
    for (int i = 0; i < 5; i++) {
        for (int b = 0; b < cnt[i]; b++) snprintf(nm, sizeof nm, "enc.%d.%d", i, b), y = resblock(y, nm, DROPS[i]);
        if (i < 4) {
            skip[i] = y;
            snprintf(nm, sizeof nm, "down.%d.0", i);
            y = gns(y, nm);
            snprintf(nm, sizeof nm, "down.%d.2", i);
            y = conv3(y, nm, w[i + 1], (int[]){i == 0 ? 1 : 2, 2, 2});
        }
    }
    for (int j = 0; j < 4; j++) {
        nt s = skip[3 - j];
        y = nt_upsample_linear(y, (int64_t[]){nt_dim(s, 2), nt_dim(s, 3), nt_dim(s, 4)}, 0);
        snprintf(nm, sizeof nm, "up.%d", j);
        y = ink_conv(y, nm, w[3 - j], (int[]){1, 1, 1}, nullptr, nullptr, 0);
        y = ink_cat2(y, s, 1);
        snprintf(nm, sizeof nm, "fuse.%d.0", j);
        y = gns(y, nm);
        snprintf(nm, sizeof nm, "fuse.%d.2", j);
        y = ink_conv(y, nm, w[3 - j], (int[]){1, 1, 1}, nullptr, nullptr, 0);
        for (int b = 0; b < dc[j]; b++) snprintf(nm, sizeof nm, "dec.%d.%d", j, b), y = resblock(y, nm, DROPS[3 - j]);
    }
    y = ink_conv(gns(y, "head.0"), "head.2", 1, (int[]){1, 1, 1}, nullptr, nullptr, 1);   /* [B][1][D][H][W] */
    nt dw = nt_softmax(ink_P1(D, 0, "depth_logits"), 0);
    return nt_sum(nt_mul(y, nt_reshape(dw, 5, (int64_t[]){1, 1, D, 1, 1})), 1u << 2, 0);   /* [B][1][H][W] */
}
static nt forward(ink_model *m, nt x)
{
    nt y = logits(m, x);
    return ink_rs(nt_sigmoid(y), 3, nt_dim(y, 0), nt_dim(y, 2), nt_dim(y, 3));
}

/* the soft-loss stage's training loss (studio-softloss-20261023/train_softloss.py soft_terms, one microbatch): on the central
   96 px, labels 0 unknown / 1 papyrus / 2 ink; per example the masked BCE against targets smoothed by `smooth` (0.25), the
   Dice over the batch's masked pixels (0 without ink), 0.5 each over the examples with labels. dropout: Dropout3d as in
   training (seeded by `seed`), else none. */
nt ink_studio_loss(ink_model *m, nt x, nt labels, double smooth, int dropout, uint64_t seed)
{
    TRAIN = dropout, DSEED = seed * 1000003u;
    nt lg = logits(m, x);
    TRAIN = 0;
    const int64_t B = nt_dim(lg, 0);
    nt z = ink_sl(ink_sl(lg, 2, OFF, OFF + K), 3, OFF, OFF + K);
    nt st = ink_sl(ink_sl(nt_reshape(labels, 4, (int64_t[]){B, 1, T, T}), 2, OFF, OFF + K), 3, OFF, OFF + K);
    nt y = nt_cast(nt_eq(st, nt_const(2)), NT_F32), mk = nt_cast(nt_gt(st, nt_const(0)), NT_F32);
    const unsigned ax = 1u << 1 | 1u << 2 | 1u << 3;
    nt cnt = nt_sum(mk, ax, 0), act = nt_cast(nt_gt(cnt, nt_const(0)), NT_F32);
    nt tg = nt_adds(nt_muls(y, 1 - 2 * smooth), smooth);
    nt bcel = nt_add(nt_sub(nt_relu(z), nt_mul(z, tg)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(z))), 1)));
    nt bce = nt_div(nt_sum(nt_mul(mk, bcel), ax, 0), nt_max(cnt, nt_const(1)));
    nt mp = nt_mul(mk, nt_sigmoid(z)), pos = nt_sum_all(nt_mul(mk, y));
    nt dice = nt_sub(nt_const(1), nt_div(nt_muls(nt_sum_all(nt_mul(mp, y)), 2), nt_max(nt_add(nt_sum_all(mp), pos), nt_const(1e-7))));
    dice = nt_mul(dice, nt_cast(nt_gt(pos, nt_const(0)), NT_F32));
    nt na = nt_sum_all(act);
    nt sum = nt_add(nt_muls(nt_sum_all(nt_mul(bce, act)), 0.5), nt_muls(nt_mul(dice, na), 0.5));
    return nt_div(sum, nt_max(na, nt_const(1)));
}

static int64_t reflect(int64_t l, int64_t L)   /* numpy's reflect padding of an axis of length L at index l */
{
    if (L == 1) return 0;
    const int64_t p = 2 * (L - 1);
    l %= p;
    if (l < 0) l += p;
    return l < L ? l : p - l;
}
static int64_t infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    if (D < PL) { fprintf(stderr, "ink: studio needs %d layers\n", PL); return -1; }
    const int st = m->p->stride;
    const int64_t z0 = D / 2 - 7 < D - PL ? D / 2 - 7 : D - PL;
    uint8_t *ok = calloc((size_t)(H * W), 1);
    for (int64_t z = z0; z < z0 + PL; z++)
        for (int64_t i = 0; i < H * W; i++) ok[i] |= vol[z * H * W + i] != 0;
    /* window starts: range(0, n, stride) and n - 96 (hann), sorted, unique */
    int64_t *ys = malloc(sizeof(int64_t) * (size_t)(H / st + 3)), *xs = malloc(sizeof(int64_t) * (size_t)(W / st + 3));
    int ny = 0, nx = 0;
    const int hann = st != K;
    for (int pass = 0; pass < 2; pass++) {
        const int64_t n = pass ? W : H, last = n - K > 0 ? n - K : 0;
        int64_t *s = pass ? xs : ys;
        int c = 0;
        for (int64_t v = 0; v < n; v += st) s[c++] = v;
        if (hann) {   /* insert n - 96 in order unless present */
            int j = 0;
            while (j < c && s[j] < last) j++;
            if (j == c || s[j] != last) memmove(s + j + 1, s + j, sizeof(int64_t) * (size_t)(c - j)), s[j] = last, c++;
        }
        if (pass) nx = c;
        else ny = c;
    }
    /* the windows whose central 96 px reach a pixel of the output (ok): the others' values are used nowhere */
    int64_t *todo = malloc(sizeof(int64_t) * (size_t)((int64_t)ny * nx)), nt_ = 0;
    for (int64_t i = 0; i < (int64_t)ny * nx; i++) {
        const int64_t y0 = ys[i / nx], x0 = xs[i % nx];
        int any = 0;
        for (int64_t y = y0; y < y0 + K && y < H && !any; y++) any = memchr(ok + y * W + x0, 1, (size_t)(x0 + K < W ? K : W - x0)) != nullptr;
        if (any) todo[nt_++] = i;
    }
    const int64_t chunk = 4 * (int64_t)m->batch, tv = (int64_t)PL * T * T;
    float k96[K * K];
    for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++) {
            const double a = 0.5 - 0.5 * cos(2 * M_PI * (i + 0.5) / K), b = 0.5 - 0.5 * cos(2 * M_PI * (j + 0.5) / K);
            k96[i * K + j] = (float)a * (float)b;
        }
    float *xin = malloc(sizeof(float) * (size_t)(chunk * tv)), *prob = malloc(sizeof(float) * (size_t)(chunk * T * T));
    float *res = malloc(sizeof(float) * (size_t)(H * W)), *wt = malloc(sizeof(float) * (size_t)(H * W));
    int64_t *ry = malloc(sizeof(int64_t) * T), *rx = malloc(sizeof(int64_t) * T);
    for (int d = 1; d <= 2; d++) {
        float *out = d == 1 ? fwd : rev;
        if (!(dir & d) || !out) continue;
        memset(res, 0, sizeof(float) * (size_t)(H * W)), memset(wt, 0, sizeof(float) * (size_t)(H * W));
        for (int64_t i0 = 0; i0 < nt_; i0 += chunk) {
            const int64_t n = nt_ - i0 < chunk ? nt_ - i0 : chunk;
            for (int64_t i = 0; i < n; i++) {
                const int64_t y0 = ys[todo[i0 + i] / nx] - OFF, x0 = xs[todo[i0 + i] % nx] - OFF;
                for (int pass = 0; pass < 2; pass++) {   /* the window's rows / columns in the image, reflected in the crop */
                    const int64_t o = pass ? x0 : y0, len = pass ? W : H, a = o > 0 ? o : 0, b = o + T < len ? o + T : len;
                    int64_t *r = pass ? rx : ry;
                    for (int t = 0; t < T; t++) r[t] = a + reflect(o + t - a, b - a);
                }
                for (int z = 0; z < PL; z++) {
                    const int64_t zz = d == 2 ? z0 + PL - 1 - z : z0 + z;
                    for (int y = 0; y < T; y++)
                        for (int x = 0; x < T; x++) {
                            const int u = vol[(zz * H + ry[y]) * W + rx[x]];
                            xin[((i * PL + z) * T + y) * T + x] = (float)(u < 200 ? u : 200) / 255.0f;
                        }
                }
            }
            ink_run_tiles(m, xin, n, prob);
            for (int64_t i = 0; i < n; i++) {
                const int64_t y0 = ys[todo[i0 + i] / nx], x0 = xs[todo[i0 + i] % nx];
                for (int y = 0; y < K && y0 + y < H; y++)
                    for (int x = 0; x < K && x0 + x < W; x++) {
                        const int64_t o = (y0 + y) * W + x0 + x;
                        if (hann) res[o] += prob[(i * T + y + OFF) * T + x + OFF] * k96[y * K + x], wt[o] += k96[y * K + x];
                        else res[o] = prob[(i * T + y + OFF) * T + x + OFF];
                    }
            }
        }
        for (int64_t i = 0; i < H * W; i++)
            out[i] = !ok[i] ? 0.0f : hann ? (wt[i] > 0 ? res[i] / fmaxf(wt[i], 1e-12f) : 0.0f) : res[i];
    }
    if (valid) memcpy(valid, ok, (size_t)(H * W));
    free(todo), free(ok), free(ys), free(xs), free(xin), free(prob), free(res), free(wt), free(ry), free(rx);
    return nt_ * (((dir & 1) && fwd) + ((dir & 2) && rev));
}

/* training (studio-softloss-20261023/train_softloss.py): the soft loss (smoothing .25, Dropout3d on, a seed per step) on labels
   mask 0 -> 0 unknown, else y > .5 -> 2 ink, else 1 papyrus; AdamW (peak lr 6e-5, weight decay .01), gradient norm clipped to 1.
   The batch is one microbatch (upstream: 4 of 16 an update, Dice per microbatch); no EMA. */
static nt train_loss(ink_model *m, nt x, nt y, nt mask, void *arg)
{
    (void)arg;
    const int64_t B = nt_dim(y, 0), T = nt_dim(y, 3);
    nt st = nt_adds(nt_cast(nt_gt(y, nt_const(0.5)), NT_F32), 1);   /* 1 papyrus, 2 ink */
    if (mask) st = nt_mul(st, nt_cast(nt_gt(mask, nt_const(0)), NT_F32));
    return ink_studio_loss(m, x, nt_reshape(st, 3, (int64_t[]){B, T, T}), .25, 1, (uint64_t)ink_train_steps(m));
}
static double train(ink_model *m, const float *x, const float *y, const float *mask, double lr)
{
    return ink_train_adamw(m, 6e-5, .01, train_loss, nullptr, x, y, mask, lr);
}
static int prepare(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, float *out)
{
    (void)m;
    return ink_prepare_clip(vol, D, H, W, dir, y0, x0, D / 2 - 7 < D - 16 ? D / 2 - 7 : D - 16, 16, 128, 1.0f / 255.0f, out);   /* infer's planes */
}
const ink_ops ink_studio_ops = {.forward = forward, .infer = infer, .train = train, .prepare = prepare};
