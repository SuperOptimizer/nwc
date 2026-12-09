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
   weighted mean where the weight is positive, 0 where all 16 planes are 0. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

/* arch: widths[5], encoder blocks[5], decoder blocks[4]; default the released network */
static const int ARCH[14] = {48, 96, 192, 384, 640, 2, 3, 4, 5, 6, 3, 3, 2, 2};
enum { PL = 16, T = 128, K = 96, OFF = 16 };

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
static nt resblock(nt x, const char *pre)
{
    char a[96];
    snprintf(a, sizeof a, "%s.branch.0", pre);
    nt h = gns(x, a);
    snprintf(a, sizeof a, "%s.branch.2", pre);
    h = conv3(h, a, nt_dim(x, 1), nullptr);
    snprintf(a, sizeof a, "%s.branch.3", pre);
    h = gns(h, a);
    snprintf(a, sizeof a, "%s.branch.6", pre);
    h = conv3(h, a, nt_dim(x, 1), nullptr);
    return nt_add(x, h);
}
static nt forward(ink_model *m, nt x)
{
    const int *a = m->p->arch ? m->p->arch : ARCH;
    const int *w = a, *cnt = a + 5, *dc = a + 10;
    const int64_t B = nt_dim(x, 0), D = nt_dim(x, 2), H = nt_dim(x, 3), W = nt_dim(x, 4);
    char nm[96];
    nt y = conv3(x, "stem", w[0], nullptr), skip[4];
    for (int i = 0; i < 5; i++) {
        for (int b = 0; b < cnt[i]; b++) snprintf(nm, sizeof nm, "enc.%d.%d", i, b), y = resblock(y, nm);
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
        for (int b = 0; b < dc[j]; b++) snprintf(nm, sizeof nm, "dec.%d.%d", j, b), y = resblock(y, nm);
    }
    y = ink_conv(gns(y, "head.0"), "head.2", 1, (int[]){1, 1, 1}, nullptr, nullptr, 1);   /* [B][1][D][H][W] */
    nt dw = nt_softmax(ink_P1(D, 0, "depth_logits"), 0);
    y = nt_sum(nt_mul(y, nt_reshape(dw, 5, (int64_t[]){1, 1, D, 1, 1})), 1u << 2, 0);   /* [B][1][H][W] */
    return ink_rs(nt_sigmoid(y), 3, B, H, W);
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
    const int64_t nt_ = (int64_t)ny * nx, chunk = 4 * (int64_t)m->batch, tv = (int64_t)PL * T * T;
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
                const int64_t y0 = ys[(i0 + i) / nx] - OFF, x0 = xs[(i0 + i) % nx] - OFF;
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
                const int64_t y0 = ys[(i0 + i) / nx], x0 = xs[(i0 + i) % nx];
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
    free(ok), free(ys), free(xs), free(xin), free(prob), free(res), free(wt), free(ry), free(rx);
    return nt_ * (((dir & 1) && fwd) + ((dir & 2) && rev));
}

const ink_ops ink_studio_ops = {nullptr, forward, nullptr, infer};
