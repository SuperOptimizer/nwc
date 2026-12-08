/* 6. vwt (ufsm src/vwt_net.c, trainable ray-attention winding model) and, with VILLA defined, 7. villawind (src/villawind_net.c,
   the published inference net). Slab [B][2][128][128][L = 384] (CT, valid), rays along the last axis.
   Encoder 3 stages: conv3 stride (2, 2, 1) -> 32 / 64 / 96 + channel LN + GELU, conv3 + LN + GELU; trunk 1^3 96 -> 192 + LN +
   GELU; 2 residual conv3 blocks; 6 x (ray attention over L per column + transverse attention over the 16^2 plane per ray
   position, pre-LN, MLP): vwt 4 heads of 48 + RoPE, MLP 256; villawind 6 heads of 32 + relative bias clamped at 128, MLP 768.
   Decoder: 2x up (x, y) + skip (192 + 64 -> 96) conv3 LN GELU x 2, 2x up + skip 1^3 -> 32 LN GELU, 1^3 -> 4, pixel shuffle 2
   (x, y), softplus increments, cumsum along the ray (a triangular matmul). MSE on the phase. Real: 128 x 128 x 384, B2. */
#ifndef NET_NAME
#define NET_NAME "vwt"
#endif
#include "net.h"
#ifdef VILLA
enum { HEADS = 6, HD = 32, MLP = 768 };
#else
enum { HEADS = 4, HD = 48, MLP = 256 };
#endif
enum { C = 192 };
static int64_t L = 384;   /* the ray; the run's patch P: a P x P x 3P slab (real 128 x 128 x 384) */
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    L = 3 * P;
    return (net_cfg){5, {1, 2, P, P, L}, 1, "128x128x384 B2", 5e-4};
}
static nt lng(nt x) { return nt_gelu(cln(x)); }
static nt aconv(nt x, int64_t co, int sxy) { return convg(x, co, (int[]){3, 3, 3}, (int[]){sxy, sxy, 1}, (int[]){1, 1, 1}, 1, 1); }
/* attention block over sequences t [R][S][C] (pre-LN, MHA, MLP); pos [S][3] or null; bias [h][S][S] or null */
static nt ablock(nt t, const float *pos, nt bias)
{
    const vit_opt o = {.heads = HEADS, .mlp = MLP, .pos = pos, .abias = bias, .inner = HEADS * HD};
    return vit_block(t, &o);
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int cs[3] = {32, 64, 96};
    nt sk[3], h = x;
    for (int s = 0; s < 3; s++) h = sk[s] = lng(aconv(lng(aconv(h, cs[s], 2)), cs[s], 1));
    h = lng(conv(h, C, 1, 1, 1));
    for (int b = 0; b < 2; b++) h = nt_add(h, cln(aconv(lng(aconv(h, C, 1)), C, 1)));
    const int64_t B = nt_dim(h, 0), X = nt_dim(h, 2), Y = nt_dim(h, 3);
    static const float *rpos, *tpos;
    nt rb = nullptr;
#ifdef VILLA
    static int32_t *ridx;
    if (!ridx) {
        ridx = malloc(sizeof *ridx * HEADS * L * L);
        for (int hh = 0; hh < HEADS; hh++)
            for (int i = 0; i < L; i++)
                for (int j = 0; j < L; j++) {
                    int d = i - j;
                    d = d < -128 ? -128 : d > 128 ? 128 : d;
                    ridx[(hh * L + i) * L + j] = hh * 257 + d + 128;
                }
    }
#else
    if (!rpos) {
        float *p = calloc(3 * L, sizeof *p), *q = calloc(3 * (size_t)(X * Y), sizeof *q);
        for (int i = 0; i < L; i++) p[3 * i + 2] = (float)i;
        for (int64_t i = 0; i < X * Y; i++) q[3 * i + 1] = (float)(i / Y), q[3 * i + 2] = (float)(i % Y);
        rpos = p, tpos = q;
    }
#endif
    /* tokens [B][X][Y][L][C] */
    nt t = nt_permute(h, (int[]){0, 2, 3, 4, 1});
    for (int b = 0; b < 6; b++) {
#ifdef VILLA
        rb = nt_gather(nt_reshape(par(2, (int64_t[]){HEADS, 257}, I_ZERO, 0), 1, (int64_t[]){HEADS * 257}),
                       nt_input(NT_I32, 3, (int64_t[]){HEADS, L, L}, ridx));
#endif
        t = nt_reshape(ablock(nt_reshape(t, 3, (int64_t[]){B * X * Y, L, C}), rpos, rb), 5, (int64_t[]){B, X, Y, L, C});
        nt tt = nt_reshape(nt_permute(t, (int[]){0, 3, 1, 2, 4}), 3, (int64_t[]){B * L, X * Y, C});
        tt = ablock(tt, tpos, nullptr);
        t = nt_permute(nt_reshape(tt, 5, (int64_t[]){B, L, X, Y, C}), (int[]){0, 2, 3, 1, 4});
    }
    h = nt_permute(t, (int[]){0, 4, 1, 2, 3});
    h = nt_upsample_linear(h, (int64_t[]){2 * X, 2 * Y, L}, 0);
    h = nt_concat(2, (nt[]){h, sk[1]}, 1);
    h = lng(aconv(lng(aconv(h, 96, 1)), 96, 1));
    h = nt_upsample_linear(h, (int64_t[]){4 * X, 4 * Y, L}, 0);
    h = lng(conv(nt_concat(2, (nt[]){h, sk[0]}, 1), 32, 1, 1, 1));
    h = conv(h, 4, 1, 1, 1);   /* [B][4][64][64][L] -> shuffle (x, y) -> [B][1][128][128][L] */
    const int64_t X2 = nt_dim(h, 2), Y2 = nt_dim(h, 3);
    h = nt_reshape(nt_permute(nt_reshape(h, 6, (int64_t[]){B, 2, 2, X2, Y2, L}), (int[]){0, 3, 1, 4, 2, 5}), 5,
                   (int64_t[]){B, 1, 2 * X2, 2 * Y2, L});
    static float *tri;
    if (!tri) {
        tri = calloc((size_t)L * L, sizeof *tri);
        for (int i = 0; i < L; i++)
            for (int j = i; j < L; j++) tri[i * L + j] = 1;
    }
    return nt_matmul(softplus(h), nt_input(NT_F32, 2, (int64_t[]){L, L}, tri));
}
