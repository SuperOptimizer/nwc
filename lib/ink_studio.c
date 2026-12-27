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
   pixels is not run.

   Larger windows (profile tile over 128, inksdk --tile): the same 16 px left out at each side; the crops overlap by crop - stride
   px, 32 unless --stride says otherwise, and are joined there under half a cosine. A pixel is computed 1.8 times at 256 and 1.4
   times at 384, not 4 times. Not the author's setting: the group norms' means are then a larger window's. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

/* arch: widths[5], encoder blocks[5], decoder blocks[4]; default the released network */
static const int ARCH[14] = {48, 96, 192, 384, 640, 2, 3, 4, 5, 6, 3, 3, 2, 2};
enum { PL = 16, T = 128, K = 96, OFF = 16 };   /* (T, K: the author's window and its crop; the pipeline's are the profile's) */

static double DROPS[5] = {.02, .05, .10, .15, .20};   /* Dropout3d of the residual branches, per stage (training) */
static int TRAIN;          /* building a training step: Dropout3d on */
static uint64_t DSEED;     /* its masks: a seed per block and step */

static int gcd(int a, int b) { return b ? gcd(b, a % b) : a; }
static nt gns(nt x, const char *pre)   /* norm(c) + SiLU */
{
    const int c = (int)nt_dim(x, 1);
    return nt_silu(ink_gn(x, pre, gcd(32, c), 1e-5));
}
static int INFER;          /* building an inference step (forward) */
static nt sl1(nt v, int64_t lo, int64_t hi) { return nt_slice(v, (int64_t[]){lo}, (int64_t[]){hi}); }
/* a group norm's mean and variance [N][G][1], and the norm from them with channels lo .. of the gain and bias g, b (nt_group_norm's terms) */
typedef struct { nt m, q; } gstat;
static gstat gn_stat(nt x, int64_t G)
{
    nt v = ink_rs(x, 3, nt_dim(x, 0), G, (int64_t)-1), m = nt_mean(v, 4, 1);
    return (gstat){m, nt_mean(nt_square(nt_sub(v, m)), 4, 1)};
}
static nt gn_of(nt x, gstat s, nt g, nt b)
{
    nt y = nt_mul(nt_sub(ink_rs(x, 3, nt_dim(x, 0), nt_dim(s.m, 1), (int64_t)-1), s.m), nt_rsqrt(nt_adds(s.q, 1e-5)));
    y = ink_rs(y, 5, nt_dim(x, 0), nt_dim(x, 1), nt_dim(x, 2), nt_dim(x, 3), nt_dim(x, 4));
    return nt_silu(nt_add(nt_mul(y, ink_chanv(g, 5)), ink_chanv(b, 5)));
}
/* norm(c) + SiLU of the concat of a and the skip s, w channels each, a part at a time: a group lies within one part, so its mean and
   variance are the part's. a's are summed by the conv that writes it; s's are the norm's before the down conv (ss, F groups), of
   groups as large or half as large, two of which give a group's. The concat's own took two passes over all of it. Inference;
   INK_STUDIO_CATGN=0: the concat's own */
static int catgn(int64_t w, int64_t *H, int64_t *F)
{
    const char *e = getenv("INK_STUDIO_CATGN");
    const int64_t per = 2 * w / gcd(32, (int)(2 * w));
    *H = w / per, *F = gcd(32, (int)w);
    return INFER && w % per == 0 && *F % *H == 0 && !(e && !strcmp(e, "0"));
}
static nt gns_cat(nt a, nt s, gstat ss, const char *pre)
{
    const int64_t w = nt_dim(s, 1), N = nt_dim(s, 0);
    int64_t H, F;
    if (nt_dim(a, 1) != w || !catgn(w, &H, &F)) return gns(ink_cat2(a, s, 1), pre);
    nt g = ink_P1(2 * w, -1, "%s.weight", pre), b = ink_P1(2 * w, 0, "%s.bias", pre);
    if (F != H) {
        nt m = ink_rs(ss.m, 3, N, H, F / H), q = ink_rs(ss.q, 3, N, H, F / H);
        ss.m = nt_mean(m, 4, 1), ss.q = nt_mean(nt_add(q, nt_square(nt_sub(m, ss.m))), 4, 1);
    }
    return ink_cat2(gn_of(a, gn_stat(a, H), sl1(g, 0, w), sl1(b, 0, w)), gn_of(s, ss, sl1(g, w, 2 * w), sl1(b, w, 2 * w)), 1);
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
    gstat ss[5] = {0};
    for (int i = 0; i < 5; i++) {
        for (int b = 0; b < cnt[i]; b++) snprintf(nm, sizeof nm, "enc.%d.%d", i, b), y = resblock(y, nm, DROPS[i]);
        if (i < 4) {
            skip[i] = y;
            snprintf(nm, sizeof nm, "down.%d.0", i);
            int64_t H, F;
            if (catgn(w[i], &H, &F)) {
                const gstat s = ss[i] = gn_stat(y, F);
                y = gn_of(y, s, ink_P1(w[i], -1, "%s.weight", nm), ink_P1(w[i], 0, "%s.bias", nm));
            } else y = gns(y, nm);
            snprintf(nm, sizeof nm, "down.%d.2", i);
            y = conv3(y, nm, w[i + 1], (int[]){i == 0 ? 1 : 2, 2, 2});
        }
    }
    for (int j = 0; j < 4; j++) {
        nt s = skip[3 - j];
        y = nt_upsample_linear(y, (int64_t[]){nt_dim(s, 2), nt_dim(s, 3), nt_dim(s, 4)}, 0);
        snprintf(nm, sizeof nm, "up.%d", j);
        y = ink_conv(y, nm, w[3 - j], (int[]){1, 1, 1}, nullptr, nullptr, 0);
        snprintf(nm, sizeof nm, "fuse.%d.0", j);
        y = gns_cat(y, s, ss[3 - j], nm);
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
    INFER = 1;
    nt y = logits(m, x);
    INFER = 0;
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
typedef struct {
    const uint8_t *vol;
    int64_t H, W, z0;
    int d, hann, T, K;
    const int64_t (*at)[2];   /* a window's crop (its central K x K) begins at row, column */
    const float *kw;
    float *res, *wt;
} job;
static void prep_tile(void *v, int64_t i, float *xi)
{
    const job *j = v;
    const int64_t H = j->H, W = j->W, y0 = j->at[i][0] - OFF, x0 = j->at[i][1] - OFF;
    const int T = j->T;
    int64_t *const ry = malloc(sizeof *ry * (size_t)(2 * T)), *const rx = ry + T;
    for (int pass = 0; pass < 2; pass++) {   /* the window's rows / columns in the image, reflected in the crop */
        const int64_t o = pass ? x0 : y0, len = pass ? W : H, a = o > 0 ? o : 0, b = o + T < len ? o + T : len;
        int64_t *r = pass ? rx : ry;
        for (int t = 0; t < T; t++) r[t] = a + reflect(o + t - a, b - a);
    }
    for (int z = 0; z < PL; z++) {
        const int64_t zz = j->d == 2 ? j->z0 + PL - 1 - z : j->z0 + z;
        for (int y = 0; y < T; y++)
            for (int x = 0; x < T; x++) {
                const int u = j->vol[(zz * H + ry[y]) * W + rx[x]];
                xi[(z * T + y) * T + x] = (float)(u < 200 ? u : 200) / 255.0f;
            }
    }
    free(ry);
}
static void blend_tile(void *v, int64_t i, const float *prob)
{
    const job *j = v;
    const int64_t y0 = j->at[i][0], x0 = j->at[i][1];
    const int T = j->T, K = j->K;
    for (int y = 0; y < K && y0 + y < j->H; y++)
        for (int x = 0; x < K && x0 + x < j->W; x++) {
            const int64_t o = (y0 + y) * j->W + x0 + x;
            const float q = prob[(y + OFF) * T + x + OFF];
            if (j->hann) j->res[o] += q * j->kw[y * K + x], j->wt[o] += j->kw[y * K + x];
            else j->res[o] = q;
        }
}
/* ink_studio_ask: pieces laid side by side in one volume (nothing need lie between them but one row or column of 0), and which of
   their pixels are wanted: u8 [H][W], 0 between pieces, 1 a piece's pixel, 2 one that is wanted. A piece is a rectangle; each has
   its own windows, all whole inside it, and those whose central crop holds no wanted pixel are not run. */
static const uint8_t *ask_map;
void ink_studio_ask(const uint8_t *ask) { ask_map = ask; }
/* where the crops of a side of n pixels begin: at 128 the author's step and one flush with the end; larger windows as few as lie at
   most st apart, spread evenly (their overlaps so are as wide as they can be). The count; none where the side is shorter than a window */
static int ask_places(int64_t n, int T, int st, int64_t *at)
{
    int c = 0;
    if (n < T) return 0;
    if (T == 128) {
        for (int64_t v = 0; v < n - T; v += st) at[c++] = v;
        at[c++] = n - T;
        return c;
    }
    const int64_t k = (n - T + st - 1) / st;
    for (int64_t i = 0; i <= k; i++) at[c++] = k ? ((n - T) * i + k / 2) / k : 0;
    return c;
}
static int64_t ask_windows(const uint8_t *ask, int64_t H, int64_t W, int T, int st, int64_t (**out)[2])
{
    int64_t (*at)[2] = nullptr, n = 0, cap = 0, small = 0, *ys = malloc(sizeof *ys * (size_t)(H / st + W / st + 6)), *xs = ys + H / st + 3;
    const int K = T - 2 * OFF;
    for (int64_t y = 0; y < H; y++)
        for (int64_t x = 0; x < W; x++) {
            if (!ask[y * W + x]) continue;
            const uint8_t *z = memchr(ask + y * W + x, 0, (size_t)(W - x));
            const int64_t w = z ? z - (ask + y * W + x) : W - x;
            if (y && ask[(y - 1) * W + x]) { x += w; continue; }   /* (a row of a piece begun above) */
            int64_t h = 1;
            while (y + h < H && ask[(y + h) * W + x]) h++;
            for (int64_t r = y - 1; r <= y + h; r++) {   /* (a rectangle, and alone) */
                if (r < 0 || r >= H) continue;
                const uint8_t *q = ask + r * W;
                const int in = r >= y && r < y + h, edge = (x && q[x - 1]) || (x + w < W && q[x + w]);
                if (in ? edge || memchr(q + x, 0, (size_t)w) != nullptr : memchr(q + x, 1, (size_t)w) || memchr(q + x, 2, (size_t)w)) {
                    fprintf(stderr, "ink: studio: the piece at row %lld, column %lld (%lld x %lld) is no rectangle with 0 around it (row %lld)\n", (long long)y, (long long)x, (long long)h, (long long)w, (long long)r);
                    free(ys), free(at);
                    return -1;
                }
            }
            const int cy = ask_places(h, T, st, ys), cx = ask_places(w, T, st, xs);
            small += !cy || !cx;
            for (int i = 0; i < cy; i++)
                for (int j = 0; j < cx; j++) {
                    const int64_t y0 = y + ys[i] + OFF, x0 = x + xs[j] + OFF;
                    int any = 0;
                    for (int r = 0; r < K && !any; r++) any = memchr(ask + (y0 + r) * W + x0, 2, (size_t)K) != nullptr;
                    if (!any) continue;
                    if (n == cap) at = realloc(at, sizeof *at * (size_t)(cap = cap ? 2 * cap : 1024));
                    at[n][0] = y0, at[n++][1] = x0;
                }
            x += w;
        }
    if (small) fprintf(stderr, "ink: studio: %lld piece(s) smaller than a window (%d) not read\n", (long long)small, T);
    free(ys);
    *out = at;
    return n;
}
static int64_t infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    if (D < PL) { fprintf(stderr, "ink: studio needs %d layers\n", PL); return -1; }
    const int st = m->p->stride, T = m->p->tile, K = T - 2 * OFF;
    const int64_t z0 = D / 2 - 7 < D - PL ? D / 2 - 7 : D - PL;
    uint8_t *ok = calloc((size_t)(H * W), 1);
    for (int64_t z = z0; z < z0 + PL; z++)
        for (int64_t i = 0; i < H * W; i++) ok[i] |= vol[z * H * W + i] != 0;
    const int hann = st != K;
    int64_t (*at)[2] = nullptr, nt_ = 0;
    if (ask_map && (nt_ = ask_windows(ask_map, H, W, T, st, &at)) < 0) { free(ok); return -1; }
    /* window starts: range(0, n, stride) and n - crop (hann), sorted, unique */
    int64_t *ys = malloc(sizeof(int64_t) * (size_t)(H / st + 3)), *xs = malloc(sizeof(int64_t) * (size_t)(W / st + 3));
    int ny = 0, nx = 0;
    for (int pass = 0; pass < 2 && !ask_map; pass++) {
        const int64_t n = pass ? W : H, last = n - K > 0 ? n - K : 0;
        int64_t *s = pass ? xs : ys;
        int c = 0;
        for (int64_t v = 0; v < n && (T == 128 || v <= last); v += st) s[c++] = v;   /* (the author's go on past the last whole crop) */
        if (hann) {   /* insert n - 96 in order unless present */
            int j = 0;
            while (j < c && s[j] < last) j++;
            if (j == c || s[j] != last) memmove(s + j + 1, s + j, sizeof(int64_t) * (size_t)(c - j)), s[j] = last, c++;
        }
        if (pass) nx = c;
        else ny = c;
    }
    /* the windows whose central 96 px reach a pixel of the output (ok): the others' values are used nowhere */
    if (!ask_map) at = malloc(sizeof *at * (size_t)((int64_t)ny * nx));
    for (int64_t i = 0; i < (int64_t)ny * nx; i++) {
        const int64_t y0 = ys[i / nx], x0 = xs[i % nx];
        int any = 0;
        for (int64_t y = y0; y < y0 + K && y < H && !any; y++) any = memchr(ok + y * W + x0, 1, (size_t)(x0 + K < W ? K : W - x0)) != nullptr;
        if (any) at[nt_][0] = y0, at[nt_++][1] = x0;
    }
    float *kw = malloc(sizeof(float) * (size_t)(K * K)), *k1 = malloc(sizeof(float) * (size_t)K);
    const double V = T == 128 ? K / 2. : K - st;   /* (the ramp at each end: at 128 the author's, half the crop whatever the stride) */
    for (int i = 0; i < K; i++) {
        const double e = fmin(i, K - 1 - i) + .5;
        k1[i] = (float)(e < V ? 0.5 - 0.5 * cos(M_PI * e / V) : 1);
    }
    for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++) kw[i * K + j] = k1[i] * k1[j];
    float *res = malloc(sizeof(float) * (size_t)(H * W)), *wt = malloc(sizeof(float) * (size_t)(H * W));
    for (int d = 1; d <= 2; d++) {
        float *out = d == 1 ? fwd : rev;
        if (!(dir & d) || !out) continue;
        memset(res, 0, sizeof(float) * (size_t)(H * W)), memset(wt, 0, sizeof(float) * (size_t)(H * W));
        ink_run_piped(m, nt_, prep_tile, blend_tile, &(job){vol, H, W, z0, d, hann, T, K, at, kw, res, wt});
        for (int64_t i = 0; i < H * W; i++)
            out[i] = !ok[i] && !ask_map ? 0.0f : hann ? (wt[i] > 0 ? res[i] / fmaxf(wt[i], 1e-12f) : 0.0f) : res[i];
    }
    if (valid) memcpy(valid, ok, (size_t)(H * W));
    if (valid && ask_map) {   /* (what the windows' crops covered) */
        memset(valid, 0, (size_t)(H * W));
        for (int64_t i = 0; i < nt_; i++)
            for (int y = 0; y < K; y++) memset(valid + (at[i][0] + y) * W + at[i][1], 1, (size_t)K);
    }
    free(at), free(ok), free(ys), free(xs), free(res), free(wt), free(kw), free(k1);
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
