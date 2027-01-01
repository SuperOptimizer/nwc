/* reader5: Reader V5 by Domenico Russo (https://github.com/DomRusso2/reader-v5 at 6b9b3d2; code MIT, weights CC BY-NC 4.0, not
   in this repository), an ink net for surface volumes at 8 to 9.6 um, after its src/reader_v5/{network,infer}.py, its parameters
   under the checkpoint's names.

   Input: the 21 layers about the surface (layer D / 2; a thinner volume's outer layers repeated), 384^2 tiles at stride 192. Two
   autofocus nets each predict an offset map (a depth softmax on a grid of one value per 16 px, refined, bicubic up) and resample
   the layers about it. The volumetric reader (3D encoder over 16 layers, attention pools over the depth at four scales, 2D
   decoder) reads the plain layers 2..17 and the focused ones, here as one batch; the planar reader (the ink_9um lane's net:
   ink_stem2d) 17 focused ones. Mixed as logits: .8 (.55 plain + .45 focused) + .2 planar.
   A tile's values: clipped to the 1st / 99th percentile, less the median, over 1.4826 MAD, these from every 23rd of its values,
   zeros (no scan) left out and kept 0. Maps: the tiles' probabilities under a gaussian window with cosine edges; tiles without
   any scan skipped. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

enum { ND = 21, HALF = ND / 2, DV = 16, DP = 17, HEADS = 4, REACH = 6 };
/* the volumetric reader's widths, the planar one's (tests: shrunk) */
static const int WIDTHS[12] = {16, 48, 96, 256, 384, 512, 32, 64, 128, 256, 320, 320};
typedef struct { double vol, plain; } mix;   /* the checkpoint's w_volumetric, w_plain */

static nt gn(nt x, const char *pre, int groups)   /* _norm: at most `groups` groups, a divisor of the channels */
{
    const int c = (int)nt_dim(x, 1);
    int g = groups < c ? groups : c;
    while (c % g) g--;
    return ink_gn(x, pre, g, 1e-5);
}
#define NM(buf, ...) (snprintf(buf, sizeof buf, __VA_ARGS__), buf)
static nt conv3(nt x, const char *nm, int64_t co, int s)   /* 3^nd, padded, no bias */
{
    return ink_conv(x, nm, co, (int[]){3, 3, 3}, (int[]){s, s, s}, (int[]){1, 1, 1}, 0);
}
static nt res(nt x, const char *pre)   /* _Res3D, _Res2D */
{
    char a[160];
    const int64_t c = nt_dim(x, 1);
    nt y = conv3(nt_silu(gn(x, NM(a, "%s.net.0", pre), 16)), NM(a, "%s.net.2", pre), c, 1);
    return nt_add(x, conv3(nt_silu(gn(y, NM(a, "%s.net.3", pre), 16)), NM(a, "%s.net.6", pre), c, 1));
}
static nt wide(nt x, const char *pre)   /* _Wide2D */
{
    char a[160];
    const int64_t c = nt_dim(x, 1);
    nt w = ink_P(4, (int64_t[]){c, 1, 7, 7}, 1.0 / 7, 0, "%s.dw.weight", pre);
    nt y = nt_add(nt_conv(x, w, nullptr, (int[]){3, 3}, nullptr, (int)c), ink_chanv(ink_P1(c, 0, "%s.dw.bias", pre), 4));
    y = ink_conv(gn(y, NM(a, "%s.norm", pre), 16), NM(a, "%s.pw1", pre), 3 * c, (int[]){1, 1}, nullptr, nullptr, 1);
    y = ink_conv(nt_gelu_erf(y), NM(a, "%s.pw2", pre), c, (int[]){1, 1}, nullptr, nullptr, 1);
    return nt_add(x, nt_mul(ink_P(4, (int64_t[]){1, c, 1, 1}, -1e-2, 0, "%s.gamma", pre), y));
}
static nt up(nt x, nt skip, const char *pre, int64_t co, int blocks, int wd)   /* _Up2D */
{
    char a[160];
    if (nt_dim(x, 2) != nt_dim(skip, 2)) x = nt_upsample_linear(x, (int64_t[]){nt_dim(skip, 2), nt_dim(skip, 3)}, 0);
    x = ink_conv(ink_cat2(x, skip, 1), NM(a, "%s.fuse.0", pre), co, (int[]){1, 1}, nullptr, nullptr, 0);
    x = nt_silu(gn(x, NM(a, "%s.fuse.1", pre), 16));
    for (int b = 0; b < blocks; b++) x = wd ? wide(x, NM(a, "%s.blocks.%d", pre, b)) : res(x, NM(a, "%s.blocks.%d", pre, b));
    return x;
}
/* lo + i (hi - lo) / (n - 1) along axis 2 of a [1][1][n][1][1] */
static nt depth_line(int64_t n, double lo, double hi)
{
    return ink_rs(nt_adds(nt_muls(nt_cast(nt_arange(n), NT_F32), (hi - lo) / (double)(n - 1)), lo), 5, (int64_t)1, (int64_t)1, n, (int64_t)1, (int64_t)1);
}
/* a conv (kd x 1 x 1, padded along the depth) of x with two channels more, z and z^2 (z the depth's line): those two depend on the
   depth alone, so their share is a table [co][depth] added to the conv of x */
static nt conv_z(nt x, const char *nm, int64_t co, int kd, nt z)
{
    const int64_t c = nt_dim(x, 1);
    nt w = ink_P(5, (int64_t[]){co, c + 2, kd, 1, 1}, sqrt(2.0 / (double)((c + 2) * kd)), 0, "%s.weight", nm);
    const int pad[3] = {kd / 2, 0, 0};
    nt t = nt_conv(ink_cat2(z, nt_square(z), 1), ink_sl(w, 1, c, c + 2), nullptr, pad, nullptr, 1);
    return nt_add(nt_conv(x, ink_sl(w, 1, 0, c), nullptr, pad, nullptr, 1), t);
}
/* DepthPool: x [N][c][D][h][w] -> [N][c][h][w]: four attention heads over the depth (each its share of the channels), the maximum,
   and the heads' depth statistics (mean, variance, the mean's roughness and slope) */
static nt zpool(nt x, const char *pre)
{
    char a[160];
    const int64_t N = nt_dim(x, 0), c = nt_dim(x, 1), D = nt_dim(x, 2), h = nt_dim(x, 3), w = nt_dim(x, 4), mid = c / 2 > 16 ? c / 2 : 16, t = 4 * HEADS;
    nt z = depth_line(D, -1, 1);
    nt s = nt_silu(gn(conv_z(x, NM(a, "%s.attn_conv.0", pre), mid, 3, z), NM(a, "%s.attn_conv.1", pre), 16));
    nt p = nt_softmax(ink_conv(s, NM(a, "%s.attn_conv.3", pre), HEADS, (int[]){1, 1, 1}, nullptr, nullptr, 1), 2);
    nt picked = nt_sum(nt_mul(ink_rs(x, 6, N, (int64_t)HEADS, c / HEADS, D, h, w), ink_rs(p, 6, N, (int64_t)HEADS, (int64_t)1, D, h, w)), 1u << 3, 0);
    nt out = ink_conv(ink_cat2(ink_rs(picked, 4, N, c, h, w), nt_amax(x, 1u << 2, 0), 1), NM(a, "%s.proj.0", pre), c, (int[]){1, 1}, nullptr, nullptr, 0);
    out = nt_silu(gn(out, NM(a, "%s.proj.1", pre), 16));
    nt m = nt_sum(nt_mul(p, z), 1u << 2, 1);
    nt v = nt_sum(nt_mul(p, nt_square(nt_sub(z, m))), 1u << 2, 0);
    m = ink_rs(m, 4, N, (int64_t)HEADS, h, w);
    nt r = nt_abs(nt_sub(m, nt_avg_pool(m, (int[]){5, 5}, (int[]){1, 1}, (int[]){2, 2})));
    nt dx = nt_pad(nt_sub(ink_sl(m, 3, 1, w), ink_sl(m, 3, 0, w - 1)), (int64_t[]){0, 0, 0, 0}, (int64_t[]){0, 0, 0, 1});
    nt dy = nt_pad(nt_sub(ink_sl(m, 2, 1, h), ink_sl(m, 2, 0, h - 1)), (int64_t[]){0, 0, 0, 0}, (int64_t[]){0, 0, 1, 0});
    nt g = nt_sqrt(nt_adds(nt_add(nt_square(dx), nt_square(dy)), 1e-6));
    nt st = nt_silu(gn(conv3(nt_concat(4, (nt[]){m, v, r, g}, 1), NM(a, "%s.stats.0", pre), t, 1), NM(a, "%s.stats.1", pre), 4));
    return nt_add(out, ink_conv(st, NM(a, "%s.stats.3", pre), c, (int[]){1, 1}, nullptr, nullptr, 1));
}
static nt enc(nt x, const char *pre, int n)
{
    char a[160];
    for (int i = 0; i < n; i++) x = res(x, NM(a, "%s.%d", pre, i));
    return x;
}
static nt down(nt x, const char *pre, int64_t co)   /* norm, SiLU, a strided conv; the last one's kernel 2 along the depth, unpadded */
{
    char a[160], b[160];
    x = nt_silu(gn(x, NM(a, "%s.0", pre), 16));
    NM(b, "%s.2", pre);
    return nt_dim(x, 2) > 2 ? conv3(x, b, co, 2) : ink_conv(x, b, co, (int[]){2, 3, 3}, (int[]){2, 2, 2}, (int[]){0, 1, 1}, 0);
}
/* the volumetric reader's logits [N][1][h][w] of x [N][1][16][h][w] */
static nt volumetric(nt x, const int *c)
{
    nt f1 = nt_silu(gn(conv3(x, "volumetric.stem3d.0", c[0], 1), "volumetric.stem3d.1", 16));
    nt f2 = enc(conv3(f1, "volumetric.down2", c[1], 2), "volumetric.enc2", 3);
    nt f3 = enc(down(f2, "volumetric.down3", c[2]), "volumetric.enc3", 4);
    nt f4 = enc(down(f3, "volumetric.down4", c[3]), "volumetric.enc4", 4);
    nt s5 = down(f4, "volumetric.down5", c[4]);
    s5 = ink_rs(s5, 4, nt_dim(s5, 0), (int64_t)c[4], nt_dim(s5, 3), nt_dim(s5, 4));
    s5 = wide(wide(s5, "volumetric.enc5_2d.0"), "volumetric.enc5_2d.1");
    nt y = nt_silu(gn(conv3(s5, "volumetric.down6.0", c[5], 2), "volumetric.down6.1", 16));
    y = up(y, s5, "volumetric.dec5", c[4], 2, 1);
    y = up(y, zpool(f4, "volumetric.zpool4"), "volumetric.dec4", c[3], 2, 0);
    y = up(y, zpool(f3, "volumetric.zpool3"), "volumetric.dec3", c[2], 2, 0);
    y = up(y, zpool(f2, "volumetric.zpool2"), "volumetric.dec2", c[1], 2, 0);
    y = up(y, zpool(f1, "volumetric.zpool1"), "volumetric.dec1", c[0] > 24 ? c[0] : 24, 1, 0);
    return ink_conv(nt_silu(gn(y, "volumetric.head.0", 16)), "volumetric.head.2", 1, (int[]){1, 1}, nullptr, nullptr, 1);
}

/* ---- autofocus ---- */
static nt bicubic(nt x, int64_t T)   /* F.interpolate(bicubic, align_corners False) of [B][1][n][n] to T^2 (a = -.75, the edge repeated) */
{
    const int64_t n = nt_dim(x, 2);
    float *w = calloc((size_t)(n * T), sizeof *w);   /* [T][n] */
    for (int64_t o = 0; o < T; o++) {
        const double s = ((double)o + 0.5) * (double)n / (double)T - 0.5, f = floor(s), t = s - f, A = -0.75;
        for (int k = -1; k <= 2; k++) {
            const double d = fabs(t - k), c = d <= 1 ? ((A + 2) * d - (A + 3)) * d * d + 1 : ((A * d - 5 * A) * d + 8 * A) * d - 4 * A;
            const int64_t i = (int64_t)f + k;
            w[o * n + (i < 0 ? 0 : i >= n ? n - 1 : i)] += (float)c;
        }
    }
    nt W = nt_input(NT_F32, 2, (int64_t[]){T, n}, w);
    free(w);
    const int64_t B = nt_dim(x, 0);
    nt y = nt_matmul_f32(nt_matmul_f32(W, ink_rs(x, 3, B, n, n)), nt_transpose(W, 0, 1));
    return ink_rs(y, 4, B, (int64_t)1, T, T);
}
/* a conv of [co][c][5][3][3], in-plane dilation r (1 or 2), padded to its input's size, as 3^3 and 2x3x3 ones: the direct conv's
   shapes (nwc's lower.c dconv_ok), where the 5-tap one is an implicit GEMM at 7x its floor (RTX 5060 Ti: .82 ms each, six a tile).
   The taps along the depth split (-2..0, then 1, 2); a dilated conv is r^2 plain ones, one a phase of the pixels */
static nt conv5(nt x, nt w, int r)
{
    const int64_t B = nt_dim(x, 0), c = nt_dim(x, 1), D = nt_dim(x, 2), h = nt_dim(x, 3) / r, l = nt_dim(x, 4) / r, co = nt_dim(w, 0);
    if (r > 1) x = ink_rs(nt_permute(ink_rs(x, 7, B, c, D, h, (int64_t)r, l, (int64_t)r), (int[]){0, 4, 6, 1, 2, 3, 5}), 5, B * r * r, c, D, h, l);
    nt y = nt_add(ink_sl(nt_conv(x, ink_sl(w, 2, 0, 3), nullptr, (int[]){2, 1, 1}, nullptr, 1), 2, 0, D),
                  nt_pad(ink_sl(nt_conv(x, ink_sl(w, 2, 3, 5), nullptr, (int[]){1, 1, 1}, nullptr, 1), 2, 2, D + 1), (int64_t[]){0, 0, 0, 0, 0},
                         (int64_t[]){0, 0, 1, 0, 0}));
    if (r > 1) y = ink_rs(nt_permute(ink_rs(y, 7, B, (int64_t)r, (int64_t)r, co, D, h, l), (int[]){0, 3, 4, 5, 1, 6, 2}), 5, B, co, D, h * r, l * r);
    return y;
}
/* AutoFocus.offset_and_side: the offsets [B][1][T][T] in layers, and (side non-null) the logit [B] that the recto faces up */
static nt autofocus(nt x, const char *pre, nt *side)
{
    static const int CH[4] = {16, 32, 48, 64}, GR[4] = {4, 8, 8, 8};
    char a[160];
    nt f = x;
    for (int i = 0; i < 4; i++) {
        f = ink_conv(f, NM(a, "%s.stem.%d", pre, 3 * i), CH[i], i ? (int[]){3, 3, 3} : (int[]){3, 5, 5}, (int[]){1, 2, 2}, i ? (int[]){1, 1, 1} : (int[]){1, 2, 2}, 0);
        f = nt_silu(ink_gn(f, NM(a, "%s.stem.%d", pre, 3 * i + 1), GR[i], 1e-5));
    }
    const int64_t B = nt_dim(f, 0), c = 64;
    f = conv_z(f, NM(a, "%s.pos_proj", pre), c, 1, depth_line(ND, -1, 1));
    for (int b = 1; b <= 2; b++) {
        char n0[160], n1[160], n3[160], n4[160];
        NM(n0, "%s.block%d.0", pre, b), NM(n1, "%s.block%d.1", pre, b), NM(n3, "%s.block%d.3", pre, b), NM(n4, "%s.block%d.4", pre, b);
        nt k = ink_P(5, (int64_t[]){c, c, 5, 3, 3}, sqrt(2.0 / (64 * 45)), 0, "%s.weight", n0);
        nt y = conv5(f, k, b);
        y = nt_silu(ink_gn(y, n1, 8, 1e-5));
        y = b == 1 ? conv5(y, ink_P(5, (int64_t[]){c, c, 5, 3, 3}, sqrt(2.0 / (64 * 45)), 0, "%s.weight", n3), 1) : conv3(y, n3, c, 1);
        f = nt_silu(nt_add(f, ink_gn(y, n4, 8, 1e-5)));
    }
    if (side) {   /* pol_head: AdaptiveAvgPool3d((5, 1, 1)) */
        nt g = nt_silu(ink_gn(conv3(f, NM(a, "%s.pol_head.0", pre), 32, 2), NM(a, "%s.pol_head.1", pre), 4, 1e-5));
        const int64_t d = nt_dim(g, 2);
        nt q[5];
        for (int i = 0; i < 5; i++) q[i] = nt_mean(ink_sl(g, 2, i * d / 5, ((i + 1) * d + 4) / 5), 1u << 2 | 1u << 3 | 1u << 4, 1);
        *side = ink_rs(ink_linear(ink_rs(nt_concat(5, q, 2), 2, B, (int64_t)160), NM(a, "%s.pol_head.5", pre), 1, 1), 1, B);
    }
    enum { R = 2 * REACH + 1 };
    nt near = ink_sl(f, 2, HALF - REACH, HALF + REACH + 1), zr = depth_line(R, -REACH, REACH);
    nt sc = ink_conv(near, NM(a, "%s.depth_logits", pre), 1, (int[]){3, 3, 3}, nullptr, (int[]){1, 1, 1}, 1);
    nt sg = nt_clamp(nt_exp(ink_P(0, nullptr, -1.5, 0, "%s.log_prior_sigma", pre)), 1.5, 14.0);
    nt p = nt_softmax(nt_sub(sc, nt_muls(nt_square(nt_div(zr, sg)), 0.5)), 2);
    nt soft = nt_sum(nt_mul(p, zr), 1u << 2, 0);   /* [B][1][h][w] */
    nt y = conv3(ink_cat2(nt_sum(nt_mul(near, p), 1u << 2, 0), soft, 1), NM(a, "%s.dz_refine.0", pre), 32, 1);
    y = nt_silu(ink_gn(y, NM(a, "%s.dz_refine.1", pre), 4, 1e-5));
    y = ink_conv(y, NM(a, "%s.dz_refine.3", pre), 1, (int[]){3, 3}, nullptr, (int[]){1, 1}, 1);
    nt low = nt_add(soft, nt_muls(nt_tanh(y), 2.5));
    low = nt_muls(nt_tanh(nt_muls(low, 1 / 5.5)), 5.5);
    return nt_clamp(bicubic(low, nt_dim(x, 3)), -5.5, 5.5);
}
/* grid_sample along the depth alone (the author's in-plane grid is the pixels themselves): layer i of n at the depth
   i - (n - 1) / 2 + dz about the middle, the outer layers past the ends */
static nt focus(nt x, nt dz, int64_t n)
{
    const int64_t B = nt_dim(x, 0), T = nt_dim(x, 3);
    nt z = nt_clamp(nt_add(depth_line(n, HALF - 0.5 * (double)(n - 1), HALF + 0.5 * (double)(n - 1)), ink_rs(dz, 5, B, (int64_t)1, (int64_t)1, T, T)), 0, ND - 1);
    nt z0 = nt_min(nt_floor(z), nt_const(ND - 2)), t = nt_sub(z, z0);
    nt at = nt_add(ink_rs(nt_arange(T * T), 5, (int64_t)1, (int64_t)1, (int64_t)1, T, T),
                   nt_mul(ink_rs(nt_arange(B), 5, B, (int64_t)1, (int64_t)1, (int64_t)1, (int64_t)1), nt_full(NT_I32, 0, nullptr, (double)(ND * T * T))));
    nt i0 = nt_add(at, nt_mul(nt_cast(z0, NT_I32), nt_full(NT_I32, 0, nullptr, (double)(T * T)))), i1 = nt_add(i0, nt_full(NT_I32, 0, nullptr, (double)(T * T)));
    return nt_add(nt_mul(nt_gather(x, i0), nt_sub(nt_const(1), t)), nt_mul(nt_gather(x, i1), t));
}

static nt forward(ink_model *m, nt x)
{
    const mix *k = m->cfg;
    const int *c = m->p->arch ? m->p->arch : WIDTHS;
    const int64_t B = nt_dim(x, 0), T = nt_dim(x, 3);
    nt s0, s1;
    const int first = !ink_find("focus_planar.pol_head.5.weight");   /* the first build registers the sides' parameters, for the checkpoint */
    nt dv = autofocus(x, "focus_volumetric", first ? &s0 : nullptr), dp = autofocus(x, "focus_planar", first ? &s1 : nullptr);
    nt v = volumetric(ink_cat2(ink_sl(x, 2, 2, 2 + DV), focus(x, dv, DV), 0), c);
    v = nt_add(nt_muls(ink_sl(v, 0, 0, B), k->plain), nt_muls(ink_sl(v, 0, B, 2 * B), 1 - k->plain));
    nt q = ink_stem2d(focus(x, dp, DP), "planar.", 16, 6, c + 6, (int[]){1, 3, 4, 6, 6, 6}, (int[]){1, 2, 2, 2, 2, 2}, (int[]){1, 1, 1, 1, 1});
    nt p = nt_sigmoid(nt_add(nt_muls(v, k->vol), nt_muls(q, 1 - k->vol)));
    return m->outs > 1 ? ink_cat2(p, nt_muls(nt_add(dv, dp), 0.5), 1) : ink_rs(p, 3, B, T, T);
}

static int open5(ink_model *m, const char *ckpt)
{
    mix *k = malloc(sizeof *k);
    *k = (mix){0.8, 0.55}, m->cfg = k;
    if (!ckpt) return 0;
    m->ptkey = "state_dict";
    char *f = nt_pt_json(ckpt, "format"), *a = nt_pt_json(ckpt, "w_volumetric"), *b = nt_pt_json(ckpt, "w_plain");
    const int ok = f && strstr(f, "reader-v5") && a && b;
    if (ok) k->vol = strtod(a, nullptr), k->plain = strtod(b, nullptr);
    else fprintf(stderr, "ink: %s is not a Reader V5 checkpoint\n", ckpt);
    free(f), free(a), free(b);
    return ok ? 0 : -1;
}

/* ---- the pipeline (infer.py) ---- */
typedef struct {
    const uint8_t *vol;
    int64_t D, H, W;
    int T, rev;
    int64_t zi[ND];   /* the volume's layer read as layer i */
    const int64_t *ay, *ax;
    const float *win;
    float *num, *den, *dz;
} job;
static int64_t mirror(int64_t i, int64_t n)   /* np.pad(reflect) past the end of n */
{
    if (n == 1) return 0;
    i %= 2 * (n - 1);
    return i < n ? i : 2 * (n - 1) - i;
}
static void layers(job *j)
{
    for (int i = 0; i < ND; i++) {
        int64_t z = j->D / 2 - HALF + i;
        z = z < 0 ? 0 : z >= j->D ? j->D - 1 : z;
        j->zi[i] = j->rev ? j->D - 1 - z : z;
    }
}
static void tile(const job *j, int64_t y0, int64_t x0, float *out)   /* normalise */
{
    const int64_t T = j->T, n = ND * T * T;
    uint8_t *u = malloc((size_t)n);
    for (int z = 0; z < ND; z++)
        for (int64_t y = 0; y < T; y++) {
            const uint8_t *r = j->vol + (j->zi[z] * j->H + mirror(y0 + y, j->H)) * j->W;
            uint8_t *o = u + (z * T + y) * T;
            if (x0 + T <= j->W) memcpy(o, r + x0, (size_t)T);
            else for (int64_t x = 0; x < T; x++) o[x] = r[mirror(x0 + x, j->W)];
        }
    int64_t h[256] = {0}, k = 0;
    for (int64_t i = 0; i < n; i += 23) h[u[i]]++, k++;
    const int masked = k - h[0] >= 64;
    if (masked) k -= h[0], h[0] = 0;
    float lo, hi, med, mad;
    ink_robust_stats(h, k, &lo, &hi, &med, &mad);
    float sc = 1.4826f * mad;
    if (!(sc > 1e-6f)) {   /* the clipped values' standard deviation, at least 1 */
        double a = 0, b = 0;
        for (int v = 0; v < 256; v++) a += (double)h[v] * fmin(fmax(v, lo), hi);
        a /= (double)k;
        for (int v = 0; v < 256; v++) b += (double)h[v] * pow(fmin(fmax(v, lo), hi) - a, 2);
        sc = (float)fmax(sqrt(b / (double)k), 1);
    }
    float lut[256];
    for (int v = 0; v < 256; v++) lut[v] = (fminf(fmaxf((float)v, lo), hi) - med) / sc;
    if (masked) lut[0] = 0;
    for (int64_t i = 0; i < n; i++) out[i] = lut[u[i]];
    free(u);
}
static void prep_tile(void *v, int64_t i, float *x) { tile(v, ((const job *)v)->ay[i], ((const job *)v)->ax[i], x); }
static void blend_tile(void *v, int64_t i, const float *y)
{
    const job *j = v;
    const int64_t T = j->T;
    for (int64_t a = 0; a < T && j->ay[i] + a < j->H; a++)
        for (int64_t b = 0; b < T && j->ax[i] + b < j->W; b++) {
            const int64_t o = (j->ay[i] + a) * j->W + j->ax[i] + b;
            const float w = j->win[a * T + b];
            j->num[o] += y[a * T + b] * w, j->den[o] += w;
            if (j->dz) j->dz[o] += y[(T + a) * T + b] * w;
        }
}
static float *window(int T)
{
    float *g = malloc(sizeof *g * (size_t)T), *w = malloc(sizeof *w * (size_t)T * (size_t)T);
    for (int i = 0; i < T; i++) {
        const double u = 2.0 * i / (T - 1) - 1, e = i < T - 1 - i ? i : T - 1 - i;
        g[i] = (float)exp(-0.5 * pow(u / 0.38, 2));
        if (e < 24) g[i] *= (float)fmax(0.5 * (1 - cos(M_PI * e / 23)), 1e-3);
        g[i] = fmaxf(g[i], 1e-4f);
    }
    for (int i = 0; i < T * T; i++) w[i] = g[i / T] * g[i % T];
    free(g);
    return w;
}
static float *off_fwd, *off_rev;
void ink_set_offsets(float *fwd, float *rev) { off_fwd = fwd, off_rev = rev; }

static int64_t infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    const int T = m->p->tile, st = m->p->stride;
    if (D < 1 || H < 1 || W < 1) return -1;
    const int64_t h = H > T ? H : T, w = W > T ? W : T;
    int64_t *ys = malloc(sizeof *ys * (size_t)(h / st + 3)), *xs = malloc(sizeof *xs * (size_t)(w / st + 3));
    const int ny = ink_grid(h, T, st, ys), nx = ink_grid(w, T, st, xs);
    int64_t *ay = malloc(sizeof *ay * (size_t)(ny * nx)), *ax = malloc(sizeof *ax * (size_t)(ny * nx)), ran = 0;
    float *win = window(T), *num = malloc(sizeof *num * (size_t)(H * W)), *den = malloc(sizeof *den * (size_t)(H * W));
    uint8_t *ok = malloc((size_t)(H * W));
    if (valid) memset(valid, 0, (size_t)(H * W));
    for (int d = 1; d <= 2; d++) {
        float *out = d == 1 ? fwd : rev, *dz = d == 1 ? off_fwd : off_rev;
        if (!(dir & d) || !out) continue;
        job j = {.vol = vol, .D = D, .H = H, .W = W, .T = T, .rev = d == 2, .ay = ay, .ax = ax, .win = win, .num = num, .den = den, .dz = dz};
        layers(&j);
        memset(ok, 0, (size_t)(H * W));   /* scan in one of the layers read */
        for (int z = 0; z < ND; z++)
            for (int64_t i = 0; i < H * W; i++) ok[i] |= vol[j.zi[z] * H * W + i] != 0;
        int64_t n = 0;
        for (int t = 0; t < ny * nx; t++) {
            const int64_t y0 = ys[t / nx], x0 = xs[t % nx];
            int any = 0;
            for (int64_t y = y0; y < y0 + T && y < H && !any; y++) any = memchr(ok + y * W + x0, 1, (size_t)(W - x0 < T ? W - x0 : T)) != nullptr;
            if (any) ay[n] = y0, ax[n] = x0, n++;
        }
        memset(num, 0, sizeof *num * (size_t)(H * W)), memset(den, 0, sizeof *den * (size_t)(H * W));
        if (dz) memset(dz, 0, sizeof *dz * (size_t)(H * W));
        m->outs = dz ? 2 : 1;
        ink_run_piped(m, n, prep_tile, blend_tile, &j);
        m->outs = 1;
        if (d == 1) ink_add_sums(num, den, H * W);
        for (int64_t i = 0; i < H * W; i++) {
            const float q = fmaxf(den[i], 1e-6f);
            out[i] = num[i] / q;
            if (dz) dz[i] /= q;
            if (valid) valid[i] |= ok[i];
        }
        ran += n;
    }
    free(ys), free(xs), free(ay), free(ax), free(win), free(num), free(den), free(ok);
    return ran;
}
static int prepare(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, float *out)
{
    job j = {.vol = vol, .D = D, .H = H, .W = W, .T = m->p->tile, .rev = dir == INK_REVERSE};
    layers(&j);
    int any = 0;
    for (int z = 0; z < ND && !any; z++)
        for (int64_t y = y0; y < y0 + j.T && y < H && !any; y++)
            for (int64_t x = x0; x < x0 + j.T && x < W && !any; x++) any = vol[(j.zi[z] * H + y) * W + x];
    tile(&j, y0, x0, out);
    return any;
}

int ink_find_direction(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, double score[2])   /* find_direction */
{
    score[0] = score[1] = 0.5;
    if (m->p->fam != INK_READER5) return -1;
    const int64_t T = m->p->tile, h = H > T ? H : T, w = W > T ? W : T, tv = ND * T * T;
    job j = {.vol = vol, .D = D, .H = H, .W = W, .T = (int)T};
    layers(&j);
    float *x = malloc(sizeof *x * (size_t)(2 * tv));
    int n = 0;
    double s[2] = {0};
    for (int q = 0; q < 9; q++) {
        const int64_t y0 = (int64_t)((double)(h - T) * (q / 3) / 2), x0 = (int64_t)((double)(w - T) * (q % 3) / 2);
        int64_t in = 0;
        for (int64_t i = 0; i < T * T; i++) in += vol[(j.zi[HALF] * H + mirror(y0 + i / T, H)) * W + mirror(x0 + i % T, W)] > 0;
        if (4 * in < T * T) continue;
        tile(&j, y0, x0, x);
        job r = j;   /* (the statistics come from every 23rd value in the order read: another sample the other way round) */
        for (int z = 0; z < ND; z++) r.zi[z] = j.zi[ND - 1 - z];
        tile(&r, y0, x0, x + tv);
        float l[2];
        nt_step_begin();
        nt a, b, xi = nt_input(NT_F32, 5, (int64_t[]){2, 1, ND, T, T}, x);
        ink_use(m);
        ink_gn_once = 1, autofocus(xi, "focus_volumetric", &a), autofocus(xi, "focus_planar", &b), ink_gn_once = 0;
        nt_out(nt_sigmoid(nt_muls(nt_add(a, b), 0.5)), l);
        nt_step_end();
        s[0] += l[0], s[1] += l[1], n++;
    }
    nt_prec_file(nullptr), nt_store16(0);
    if (n) score[0] = s[0] / n, score[1] = s[1] / n;
    free(x);
    return n;
}

const ink_ops ink_reader5_ops = {open5, forward, nullptr, infer, nullptr, prepare};
