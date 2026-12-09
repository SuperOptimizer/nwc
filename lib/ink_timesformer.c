/* The SDK's TimeSformer lane (adapters/timesformer.py): lucidrains TimeSformer-pytorch 0.4.1 (dim 512, image 64, patch 16,
   26 frames, 16 classes, dim_head 64; depth / heads 8 / 6 for GP and scroll5, 16 / 8 for large) wrapped as InkTimeSformer
   (the frames are the depth planes; the 16 logits a 4 x 4 map). Divided attention with a class token: each block attends
   over time (the 26 planes of a patch position, plus the class token's key), then over space (the 16 patches of a plane, plus
   the class token's key), the class token over all 417 tokens; rotary embeddings on the queries and keys (frames: 1D,
   10000^(-2i/64), the halves concatenated; patches: axial, logspace(1, 5, 16) pi over linspace(-1, 1, 4)) applied with
   rotate_every_two; GEGLU feed-forward (2 x 2048). Output: LN + Linear of the class token.

   Pipeline: the central 26 planes (lo = D / 2 - 13), reversed for the reverse map; uint8 clipped at 200, / 200; 64 px tiles
   on the SDK's grid (stride 16, the last tile flush with the edge), kept if any pixel has CT; sigmoid of the 4 x 4 logits,
   bilinear to 64 x 64 (align_corners false), np.hanning(64) outer product weights; total / weight where observed (weight > 0
   and CT under the pixel), else 0. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

enum { NF = 26, NP = 16, PS = 16 };
typedef struct { int dim, depth, heads, hd; } cfg_t;   /* arch: {dim, depth, heads, dim_head}; default 512, profile, profile, 64 */
#define C(m) ((cfg_t *)(m)->cfg)

static nt rot2(nt t)   /* rotate_every_two: (x0, x1) pairs -> (-x1, x0) */
{
    const int r = nt_rank(t);
    int64_t s[NT_MAXDIM];
    for (int i = 0; i < r - 1; i++) s[i] = nt_dim(t, i);
    s[r - 1] = nt_dim(t, -1) / 2, s[r] = 2;
    nt u = nt_reshape(t, r + 1, s);
    nt o = ink_cat2(nt_neg(ink_sl(u, -1, 1, 2)), ink_sl(u, -1, 0, 1), -1);
    s[r - 1] = nt_dim(t, -1);
    return nt_reshape(o, r, s);
}
/* one divided-attention part: x [B][1 + F N][DIM]; time: sequences over the F frames of each patch, else over the N patches */
static nt attn(ink_model *m, nt x, int L, int part, int time, nt sn, nt cs)
{
    const int H = C(m)->heads, HD = C(m)->hd, DIM = C(m)->dim;
    const int64_t B = nt_dim(x, 0), I = (int64_t)H * HD;
    char pre[64];
    snprintf(pre, sizeof pre, "backbone.layers.%d.%d", L, part);
    char nm[96];
    snprintf(nm, sizeof nm, "%s.norm", pre);
    nt xn = ink_ln(x, nm, 1e-5);
    snprintf(nm, sizeof nm, "%s.fn.to_qkv", pre);
    nt qkv = ink_linear(xn, nm, 3 * I, 0);                                   /* [B][417][3I] */
    nt q = nt_transpose(ink_rs(ink_sl(qkv, -1, 0, I), 4, B, (int64_t)(1 + NF * NP), (int64_t)H, (int64_t)HD), 1, 2);   /* [B][H][417][HD] */
    nt k = nt_transpose(ink_rs(ink_sl(qkv, -1, I, 2 * I), 4, B, (int64_t)(1 + NF * NP), (int64_t)H, (int64_t)HD), 1, 2);
    nt v = nt_transpose(ink_rs(ink_sl(qkv, -1, 2 * I, 3 * I), 4, B, (int64_t)(1 + NF * NP), (int64_t)H, (int64_t)HD), 1, 2);
    nt cq = ink_sl(q, 2, 0, 1), ck = ink_sl(k, 2, 0, 1), cv = ink_sl(v, 2, 0, 1);
    nt cls = nt_attention(cq, k, v, nullptr);                                /* [B][H][1][HD] */
    /* the patch tokens as [B][H][F][N][HD]; time: [B][H][N][F][HD] */
    nt qs = ink_rs(ink_sl(q, 2, 1, 1 + NF * NP), 5, B, (int64_t)H, (int64_t)NF, (int64_t)NP, (int64_t)HD);
    nt ks = ink_rs(ink_sl(k, 2, 1, 1 + NF * NP), 5, B, (int64_t)H, (int64_t)NF, (int64_t)NP, (int64_t)HD);
    nt vs = ink_rs(ink_sl(v, 2, 1, 1 + NF * NP), 5, B, (int64_t)H, (int64_t)NF, (int64_t)NP, (int64_t)HD);
    if (time) {
        const int pm[5] = {0, 1, 3, 2, 4};
        qs = nt_permute(qs, pm), ks = nt_permute(ks, pm), vs = nt_permute(vs, pm);
    }
    const int64_t G = nt_dim(qs, 2), S = nt_dim(qs, 3);   /* groups, their length */
    qs = nt_add(nt_mul(qs, cs), nt_mul(rot2(qs), sn));   /* sin / cos [S][HD] broadcast */
    ks = nt_add(nt_mul(ks, cs), nt_mul(rot2(ks), sn));
    const int64_t ex[5] = {B, H, G, 1, HD};
    ks = ink_cat2(nt_expand(nt_reshape(ck, 5, (int64_t[]){B, H, 1, 1, HD}), 5, ex), ks, 3);
    vs = ink_cat2(nt_expand(nt_reshape(cv, 5, (int64_t[]){B, H, 1, 1, HD}), 5, ex), vs, 3);
    nt o = nt_attention(qs, ks, vs, nullptr);                                /* [B][H][G][S][HD] */
    if (time) o = nt_permute(o, (int[]){0, 1, 3, 2, 4});
    o = ink_cat2(cls, ink_rs(o, 4, B, (int64_t)H, G * S, (int64_t)HD), 2);   /* [B][H][417][HD] */
    o = ink_rs(nt_transpose(o, 1, 2), 3, B, (int64_t)(1 + NF * NP), I);
    snprintf(nm, sizeof nm, "%s.fn.to_out.0", pre);
    return nt_add(x, ink_linear(o, nm, DIM, 1));
}
static nt forward(ink_model *m, nt x)
{
    const int64_t B = nt_dim(x, 0);
    const int HD = C(m)->hd, DIM = C(m)->dim;
    const float *tab = m->tab;   /* frame sin, cos [26][64]; patch sin, cos [16][64] */
    nt fs = nt_input(NT_F32, 2, (int64_t[]){NF, HD}, tab), fc = nt_input(NT_F32, 2, (int64_t[]){NF, HD}, tab + NF * HD);
    nt ps = nt_input(NT_F32, 2, (int64_t[]){NP, HD}, tab + 2 * NF * HD), pc = nt_input(NT_F32, 2, (int64_t[]){NP, HD}, tab + 2 * NF * HD + NP * HD);
    /* 'b f c (h p1) (w p2) -> b (f h w) (p1 p2 c)' of the [B][26][1][64][64] video */
    nt t = ink_rs(x, 6, B, (int64_t)NF, (int64_t)4, (int64_t)PS, (int64_t)4, (int64_t)PS);
    t = ink_rs(nt_permute(t, (int[]){0, 1, 2, 4, 3, 5}), 3, B, (int64_t)(NF * NP), (int64_t)(PS * PS));
    t = ink_linear(t, "backbone.to_patch_embedding", DIM, 1);
    nt cls = ink_P(2, (int64_t[]){1, DIM}, 1.0, 0, "backbone.cls_token");
    t = ink_cat2(nt_expand(nt_reshape(cls, 3, (int64_t[]){1, 1, DIM}), 3, (int64_t[]){B, 1, DIM}), t, 1);
    ink_P(1, (int64_t[]){HD / 2}, 0, 1, "backbone.frame_rot_emb.inv_freqs");
    ink_P(1, (int64_t[]){HD / 4}, 0, 1, "backbone.image_rot_emb.scales");
    for (int L = 0; L < C(m)->depth; L++) {
        t = attn(m, t, L, 0, 1, fs, fc);
        t = attn(m, t, L, 1, 0, ps, pc);
        char nm[96];
        snprintf(nm, sizeof nm, "backbone.layers.%d.2.norm", L);
        nt h = ink_ln(t, nm, 1e-5);
        snprintf(nm, sizeof nm, "backbone.layers.%d.2.fn.net.0", L);
        h = ink_linear(h, nm, 8 * DIM, 1);
        h = nt_mul(ink_sl(h, -1, 0, 4 * DIM), nt_gelu_erf(ink_sl(h, -1, 4 * DIM, 8 * DIM)));   /* GEGLU */
        snprintf(nm, sizeof nm, "backbone.layers.%d.2.fn.net.3", L);
        t = nt_add(t, ink_linear(h, nm, DIM, 1));
    }
    nt c = ink_ln(ink_rs(ink_sl(t, 1, 0, 1), 2, B, (int64_t)DIM), "backbone.to_out.0", 1e-5);
    return ink_rs(ink_linear(c, "backbone.to_out.1", 16, 1), 4, B, (int64_t)1, (int64_t)4, (int64_t)4);   /* [B][1][4][4] */
}
static nt probs(ink_model *m, nt x)   /* sigmoid, bilinear (align_corners false) to 64 x 64 */
{
    const int64_t B = nt_dim(x, 0);
    nt y = nt_upsample_linear(nt_sigmoid(forward(m, x)), (int64_t[]){64, 64}, 0);
    return ink_rs(y, 3, B, (int64_t)64, (int64_t)64);
}

/* the rotary tables from the buffers, in f32 as torch computes them (timesformer_pytorch/rotary.py) */
static void tables(ink_model *m)
{
    const int HD = C(m)->hd;
    float invf[HD / 2], sc[HD / 4];
    nt a = ink_find("backbone.frame_rot_emb.inv_freqs"), b = ink_find("backbone.image_rot_emb.scales");
    nt_param_get(a, invf), nt_param_get(b, sc);
    float *t = m->tab = realloc(m->tab, sizeof(float) * (size_t)(2 * NF * HD + 2 * NP * HD));
    for (int n = 0; n < NF; n++)
        for (int j = 0; j < HD; j++) {
            const float f = (float)n * invf[j % (HD / 2)];   /* cat((freqs, freqs)) */
            t[n * HD + j] = sinf(f), t[NF * HD + n * HD + j] = cosf(f);
        }
    float lin[4];
    const float step = 2.0f / 3.0f;   /* torch.linspace(-1, 1, 4): start + i step for the first half, end - (n - 1 - i) step after */
    for (int i = 0; i < 4; i++) lin[i] = i < 2 ? -1.0f + (float)i * step : 1.0f - (float)(3 - i) * step;
    float *s = t + 2 * NF * HD, *c = s + NP * HD;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int d = 0; d < HD / 2; d++) {   /* cat(x (rows), y (columns)) over 32, each repeated twice */
                const float v = d < HD / 4 ? lin[i] * sc[d] * (float)M_PI : lin[j] * sc[d - HD / 4] * (float)M_PI;
                for (int r = 0; r < 2; r++) s[(i * 4 + j) * HD + 2 * d + r] = sinf(v), c[(i * 4 + j) * HD + 2 * d + r] = cosf(v);
            }
}
static void loaded(ink_model *m)
{
    const int HD = C(m)->hd;
    float invf[HD / 2], sc[HD / 4];
    nt a = ink_find("backbone.frame_rot_emb.inv_freqs"), b = ink_find("backbone.image_rot_emb.scales");
    nt_param_get(a, invf), nt_param_get(b, sc);
    if (invf[0] == 0) {   /* not loaded: the buffers' values */
        for (int i = 0; i < HD / 2; i++) invf[i] = (float)(1.0 / pow(10000.0, (double)(2 * i) / HD));
        for (int i = 0; i < HD / 4; i++) sc[i] = (float)pow(2.0, log(5.0) / log(2.0) * i / (HD / 4 - 1));
        nt_param_set(a, invf), nt_param_set(b, sc);
    }
    tables(m);
}
static int open(ink_model *m, const char *ckpt)
{
    (void)ckpt;
    const int *a = m->p->arch;
    cfg_t *c = m->cfg = malloc(sizeof(cfg_t));
    *c = a ? (cfg_t){a[0], a[1], a[2], a[3]} : (cfg_t){512, m->p->a, m->p->b, 64};
    m->tab = calloc((size_t)(2 * NF * c->hd + 2 * NP * c->hd), sizeof(float));
    return 0;
}

static double hanning(int n, int i) { return 0.5 - 0.5 * cos(2 * M_PI * i / (n - 1)); }   /* np.hanning */
static int64_t infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    if (D < NF || H < 1 || W < 1) { fprintf(stderr, "ink: timesformer needs %d planes\n", NF); return -1; }
    const int T = 64, st = m->p->stride;
    const int64_t lo = D / 2 - 13, h = H > T ? H : T, w = W > T ? W : T;
    uint8_t *ok = calloc((size_t)(h * w), 1);   /* CT under the pixel (any of the 26 planes > 0) */
    for (int64_t z = lo; z < lo + NF; z++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) ok[y * w + x] |= vol[(z * H + y) * W + x] > 0;
    int64_t *ys = malloc(sizeof(int64_t) * (size_t)(h + 2)), *xs = malloc(sizeof(int64_t) * (size_t)(w + 2));
    const int ny = ink_grid(h, T, st, ys), nx = ink_grid(w, T, st, xs);
    int64_t *ty = malloc(sizeof(int64_t) * (size_t)(ny * nx)), *tx = malloc(sizeof(int64_t) * (size_t)(ny * nx)), nt_ = 0;
    for (int a = 0; a < ny; a++)
        for (int b = 0; b < nx; b++) {
            int any = 0;   /* min_valid_ratio is 0 in every profile: kept if any pixel has CT */
            for (int64_t y = ys[a]; y < ys[a] + T && !any; y++)
                for (int64_t x = xs[b]; x < xs[b] + T; x++)
                    if (ok[y * w + x]) { any = 1; break; }
            if (any) ty[nt_] = ys[a], tx[nt_] = xs[b], nt_++;
        }
    double win[64 * 64];
    for (int i = 0; i < T; i++)
        for (int j = 0; j < T; j++) win[i * T + j] = hanning(T, i) * hanning(T, j);
    const int64_t tv = (int64_t)NF * T * T, chunk = 16 * (int64_t)m->batch;
    float *xin = malloc(sizeof(float) * (size_t)(chunk * tv)), *prob = malloc(sizeof(float) * (size_t)(chunk * T * T));
    double *tot = malloc(sizeof(double) * (size_t)(h * w)), *nrm = malloc(sizeof(double) * (size_t)(h * w));
    for (int d = 1; d <= 2; d++) {
        float *out = d == 1 ? fwd : rev;
        if (!(dir & d) || !out) continue;
        memset(tot, 0, sizeof(double) * (size_t)(h * w)), memset(nrm, 0, sizeof(double) * (size_t)(h * w));
        for (int64_t i0 = 0; i0 < nt_; i0 += chunk) {
            const int64_t n = nt_ - i0 < chunk ? nt_ - i0 : chunk;
            for (int64_t i = 0; i < n; i++)
                for (int z = 0; z < NF; z++) {
                    const int64_t zz = d == 2 ? lo + NF - 1 - z : lo + z;
                    for (int y = 0; y < T; y++)
                        for (int x = 0; x < T; x++) {
                            const int64_t yy = ty[i0 + i] + y, xx = tx[i0 + i] + x;
                            const int u = yy < H && xx < W ? vol[(zz * H + yy) * W + xx] : 0;
                            xin[((i * NF + z) * T + y) * T + x] = (float)(u < 200 ? u : 200) / 200.0f;
                        }
                }
            ink_run_tiles(m, xin, n, prob);
            for (int64_t i = 0; i < n; i++)
                for (int y = 0; y < T; y++)
                    for (int x = 0; x < T; x++) {
                        const int64_t o = (ty[i0 + i] + y) * w + tx[i0 + i] + x;
                        tot[o] += (double)prob[(i * T + y) * T + x] * win[y * T + x], nrm[o] += win[y * T + x];
                    }
        }
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) {
                const int64_t o = y * w + x;
                out[y * W + x] = nrm[o] > 0 && ok[o] ? (float)(tot[o] / nrm[o]) : 0.0f;
            }
    }
    if (valid)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) valid[y * W + x] = nrm[y * w + x] > 0 && ok[y * w + x];
    free(ok), free(ys), free(xs), free(ty), free(tx), free(xin), free(prob), free(tot), free(nrm);
    return nt_ * ((dir & 1) && fwd ? 1 : 0) + nt_ * ((dir & 2) && rev ? 1 : 0);
}

static double train(ink_model *m, const float *x, const float *y, const float *mask, double lr)
{
    return ink_train_dice_bce(m, forward, 3e-5, 0.01, x, y, mask, lr);   /* train_timesformer_og.py: AdamW(lr 3e-5), default decay */
}
static int prepare(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, float *out)
{
    (void)m;
    return ink_prepare_clip(vol, D, H, W, dir, y0, x0, D / 2 - 13, NF, 64, 1.0f / 200.0f, out);
}
const ink_ops ink_timesformer_ops = {.open = open, .forward = probs, .loaded = loaded, .infer = infer, .train = train, .prepare = prepare};
