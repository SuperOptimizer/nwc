/* The SS3D painter's network (huggingface.co/vincentl065/ss3d-painter, github.com/vincentl065/synthetic-scrolls-3d, MIT code,
   CC BY-NC 4.0 weights): painter/common.py UNet (an EDM 2D U-Net, Karras et al. 2022) inflated to 3D by painter/inflate.py's
   height couplings, ported from its source. Shared by examples/ss3d_paint.c (named parameters: the released safetensors load as
   they are) and examples/nets/ss3d_painter.c (the gate's net).

   UNet: emb = f(sin / cos of 62.5 log(sigma) 10000^(-i/128)) + sty[style] + axe[axis] (512); cin conv3 (1 + C cond -> 64);
   5 levels 64 128 192 256 256, 2 Blocks a level down (a stride-2 conv3 between levels), mid Block (attention) + Block, 3 Blocks
   a level up on the concatenated skips (nearest 2x + conv3 between levels); out GN SiLU conv3 -> 1. Block: GN(32) SiLU conv3,
   FiLM (1 + a, b from Linear(emb)), GN SiLU conv3, 1^2 skip when the width changes; at levels 3 and 4 (and the mid's first)
   GN + 1^2 qkv + per-slice self-attention (heads of 64) + 1^2 proj, residual. After every Block a Coupling over the Z slices of
   a volume: GN(32) SiLU conv(3, 1) GN SiLU conv(3, 1) along Z, residual (zero-initialised: the 2D net slice by slice at first).
   Tensors are slices [B Z][C][H][W]; H and W multiples of 16. */
#pragma once
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "nt.h"

/* a parameter of the given torch name and shape; init > 0: normal of that std, 0 zeros, < 0 the constant -init */
typedef nt (*ss3d_par_fn)(int rank, const int64_t *shape, double init, const char *name);

enum { SS3D_LEVELS = 5, SS3D_NB = 2, SS3D_DE = 512, SS3D_FOUR = 256, SS3D_HEADW = 64 };
static const int SS3D_CH[SS3D_LEVELS] = {64, 128, 192, 256, 256};
static const double SS3D_SD = 0.5;   /* EDM sigma_data */

typedef struct {
    ss3d_par_fn P;
    int Z;        /* slices a volume (the couplings mix them) */
    int zi;       /* the next coupling's index */
    nt emb;       /* [BZ][512] */
} ss3d_ctx;

static nt ss3d_p(ss3d_ctx *c, int rank, const int64_t *sh, double init, const char *fmt, const char *a, int i, const char *b)
{
    char nm[128];
    snprintf(nm, sizeof nm, fmt, a, i, b);
    return c->P(rank, sh, init, nm);
}
static nt ss3d_chan(nt v) { return nt_reshape(v, 4, (int64_t[]){1, nt_dim(v, 0), 1, 1}); }
/* Conv2d pre.weight [co][ci][kh][kw], pre.bias; padding (kh - 1) / 2, (kw - 1) / 2; zero: zero-initialised */
static nt ss3d_conv(ss3d_ctx *c, nt x, const char *pre, int64_t co, int kh, int kw, int stride, int zero)
{
    const int64_t ci = nt_dim(x, 1);
    char nm[128];
    snprintf(nm, sizeof nm, "%s.weight", pre);
    nt w = c->P(4, (int64_t[]){co, ci, kh, kw}, zero ? 0 : 1 / sqrt((double)(ci * kh * kw)), nm);
    snprintf(nm, sizeof nm, "%s.bias", pre);
    nt b = c->P(1, (int64_t[]){co}, 0, nm);
    const int s[2] = {stride, stride}, p[2] = {(kh - 1) / 2, (kw - 1) / 2};
    return nt_add(nt_conv(x, w, s, p, nullptr, 1), ss3d_chan(b));
}
static nt ss3d_gn(ss3d_ctx *c, nt x, const char *pre)   /* GroupNorm(32, C), eps 1e-5, over the axes after 1 */
{
    char nm[128];
    const int64_t C = nt_dim(x, 1);
    snprintf(nm, sizeof nm, "%s.weight", pre);
    nt g = c->P(1, (int64_t[]){C}, -1, nm);
    snprintf(nm, sizeof nm, "%s.bias", pre);
    return nt_group_norm(x, 32, g, c->P(1, (int64_t[]){C}, 0, nm), 1e-5);
}
static nt ss3d_linear(ss3d_ctx *c, nt x, const char *pre, int64_t out)   /* Linear: weight [out][in], x W^T + b */
{
    char nm[128];
    const int64_t in = nt_dim(x, -1);
    snprintf(nm, sizeof nm, "%s.weight", pre);
    nt w = c->P(2, (int64_t[]){out, in}, 1 / sqrt((double)in), nm);
    snprintf(nm, sizeof nm, "%s.bias", pre);
    return nt_add(nt_matmul(x, nt_transpose(w, 0, 1)), c->P(1, (int64_t[]){out}, 0, nm));
}
/* inflate.py Coupling zm.<i>: h [B Z][C][H][W] -> h + c2(SiLU(n2(c1(SiLU(n(v)))))), v = h as [B][C][Z][H W] */
static nt ss3d_coupling(ss3d_ctx *c, nt h)
{
    const int64_t BZ = nt_dim(h, 0), C = nt_dim(h, 1), H = nt_dim(h, 2), W = nt_dim(h, 3), Z = c->Z, B = BZ / Z;
    char pre[64], q[80];
    snprintf(pre, sizeof pre, "zm.%d", c->zi++);
    nt v = nt_permute(nt_reshape(h, 4, (int64_t[]){B, Z, C, H * W}), (int[]){0, 2, 1, 3});
    snprintf(q, sizeof q, "%s.n", pre);
    v = nt_silu(ss3d_gn(c, v, q));
    snprintf(q, sizeof q, "%s.c1", pre);
    v = ss3d_conv(c, v, q, C, 3, 1, 1, 0);
    snprintf(q, sizeof q, "%s.n2", pre);
    v = nt_silu(ss3d_gn(c, v, q));
    snprintf(q, sizeof q, "%s.c2", pre);
    v = ss3d_conv(c, v, q, C, 3, 1, 1, 1);
    return nt_add(h, nt_reshape(nt_permute(v, (int[]){0, 2, 1, 3}), 4, (int64_t[]){BZ, C, H, W}));
}
/* common.py Block <pre> (ci -> co, FiLM from the embedding, optional self-attention), then its coupling */
static nt ss3d_block(ss3d_ctx *c, nt x, const char *pre, int64_t co, int attn)
{
    const int64_t ci = nt_dim(x, 1);
    char q[96];
    snprintf(q, sizeof q, "%s.n1", pre);
    nt h = nt_silu(ss3d_gn(c, x, q));
    snprintf(q, sizeof q, "%s.c1", pre);
    h = ss3d_conv(c, h, q, co, 3, 3, 1, 0);
    snprintf(q, sizeof q, "%s.e", pre);
    nt ab = ss3d_linear(c, c->emb, q, 2 * co);   /* [BZ][2co] */
    const int64_t BZ = nt_dim(ab, 0);
    nt a = nt_reshape(nt_slice(ab, (int64_t[]){0, 0}, (int64_t[]){BZ, co}), 4, (int64_t[]){BZ, co, 1, 1});
    nt b = nt_reshape(nt_slice(ab, (int64_t[]){0, co}, (int64_t[]){BZ, 2 * co}), 4, (int64_t[]){BZ, co, 1, 1});
    snprintf(q, sizeof q, "%s.n2", pre);
    h = nt_add(nt_mul(ss3d_gn(c, h, q), nt_adds(a, 1)), b);
    snprintf(q, sizeof q, "%s.c2", pre);
    h = ss3d_conv(c, nt_silu(h), q, co, 3, 3, 1, 1);
    if (ci != co) snprintf(q, sizeof q, "%s.sk", pre), x = ss3d_conv(c, x, q, co, 1, 1, 1, 0);
    x = nt_add(x, h);
    if (attn) {
        const int64_t H = nt_dim(x, 2), W = nt_dim(x, 3), nh = co / SS3D_HEADW > 1 ? co / SS3D_HEADW : 1, dh = co / nh;
        snprintf(q, sizeof q, "%s.na", pre);
        nt t = ss3d_gn(c, x, q);
        snprintf(q, sizeof q, "%s.qkv", pre);
        t = nt_transpose(nt_reshape(ss3d_conv(c, t, q, 3 * co, 1, 1, 1, 0), 5, (int64_t[]){BZ, 3, nh, dh, H * W}), 3, 4);
        nt qq = nt_reshape(nt_slice(t, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){BZ, 1, nh, H * W, dh}), 4, (int64_t[]){BZ, nh, H * W, dh});
        nt kk = nt_reshape(nt_slice(t, (int64_t[]){0, 1, 0, 0, 0}, (int64_t[]){BZ, 2, nh, H * W, dh}), 4, (int64_t[]){BZ, nh, H * W, dh});
        nt vv = nt_reshape(nt_slice(t, (int64_t[]){0, 2, 0, 0, 0}, (int64_t[]){BZ, 3, nh, H * W, dh}), 4, (int64_t[]){BZ, nh, H * W, dh});
        nt o = nt_reshape(nt_transpose(nt_attention(qq, kk, vv, nullptr), 2, 3), 4, (int64_t[]){BZ, co, H, W});
        snprintf(q, sizeof q, "%s.pr", pre);
        x = nt_add(x, ss3d_conv(c, o, q, co, 1, 1, 1, 1));
    }
    return ss3d_coupling(c, x);
}
/* the network F: xin [B Z][1 + C][H][W] (x c_in, then the conditioning), four [B Z][256] (sin | cos of the noise level's
   features), sty [B Z][nsty] and axe [B Z][3] one-hot (rows of the embeddings; a zero row: none) -> [B Z][1][H][W] */
static nt ss3d_net(ss3d_par_fn P, int Z, nt xin, nt four, nt sty, nt axe)
{
    ss3d_ctx c = {.P = P, .Z = Z};
    char q[64];
    nt e = ss3d_linear(&c, nt_silu(ss3d_linear(&c, four, "net.f.0", SS3D_DE)), "net.f.2", SS3D_DE);
    nt sw = P(2, (int64_t[]){nt_dim(sty, 1), SS3D_DE}, 1, "net.sty.weight");
    nt aw = P(2, (int64_t[]){3, SS3D_DE}, 1, "net.axe.weight");
    c.emb = nt_add(e, nt_add(nt_matmul(sty, sw), nt_matmul(axe, aw)));
    nt h = ss3d_conv(&c, xin, "net.cin", SS3D_CH[0], 3, 3, 1, 0);
    nt hs[3 * SS3D_LEVELS + 2];
    int nhs = 0, m = 0, r = 256;   /* (r: common.py's nominal resolution; attention where it is 32 or 16) */
    hs[nhs++] = h;
    for (int i = 0; i < SS3D_LEVELS; i++) {
        for (int b = 0; b < SS3D_NB; b++) snprintf(q, sizeof q, "net.down.%d", m++), hs[nhs++] = h = ss3d_block(&c, h, q, SS3D_CH[i], r == 32 || r == 16);
        if (i < SS3D_LEVELS - 1) snprintf(q, sizeof q, "net.down.%d", m++), hs[nhs++] = h = ss3d_conv(&c, h, q, nt_dim(h, 1), 3, 3, 2, 0), r /= 2;
    }
    h = ss3d_block(&c, h, "net.mid.0", nt_dim(h, 1), 1);
    h = ss3d_block(&c, h, "net.mid.1", nt_dim(h, 1), 0);
    m = 0;
    for (int i = SS3D_LEVELS - 1; i >= 0; i--) {
        for (int b = 0; b < SS3D_NB + 1; b++)
            snprintf(q, sizeof q, "net.up.%d", m++), h = ss3d_block(&c, nt_concat(2, (nt[]){h, hs[--nhs]}, 1), q, SS3D_CH[i], r == 32 || r == 16);
        if (i > 0) {
            h = nt_upsample_nearest(h, (int[]){2, 2}), m++;
            snprintf(q, sizeof q, "net.up.%d", m++), h = ss3d_conv(&c, h, q, nt_dim(h, 1), 3, 3, 1, 0), r *= 2;
        }
    }
    return ss3d_conv(&c, nt_silu(ss3d_gn(&c, h, "net.out.0")), "net.out.2", 1, 3, 3, 1, 1);
}
/* the noise level's features (common.py UNet.emb before f): a = log(sigma) / 4 x 1000 x 10000^(-i/128) / 4, [sin a | cos a] */
static void ss3d_four(double sigma, float *f)
{
    const double cn = log(sigma) / 4;
    for (int i = 0; i < 128; i++) {
        const double a = cn * 1000 * exp(-log(10000.0) * i / 128) / 4;
        f[i] = (float)sin(a), f[128 + i] = (float)cos(a);
    }
}
/* inflate.py denoise3, EDM preconditioning: x [B Z][1][H][W], cond [B Z][C][H][W]; per slice row: s [B Z][4] = (c_in, c_skip,
   c_out, unused) from its volume's sigma, four [B Z][256]; -> D(x; sigma) [B Z][1][H][W] */
static nt ss3d_denoise(ss3d_par_fn P, int Z, nt x, nt cond, nt s, nt four, nt sty, nt axe)
{
    const int64_t BZ = nt_dim(x, 0);
    nt ci = nt_reshape(nt_slice(s, (int64_t[]){0, 0}, (int64_t[]){BZ, 1}), 4, (int64_t[]){BZ, 1, 1, 1});
    nt cs = nt_reshape(nt_slice(s, (int64_t[]){0, 1}, (int64_t[]){BZ, 2}), 4, (int64_t[]){BZ, 1, 1, 1});
    nt co = nt_reshape(nt_slice(s, (int64_t[]){0, 2}, (int64_t[]){BZ, 3}), 4, (int64_t[]){BZ, 1, 1, 1});
    nt F = ss3d_net(P, Z, nt_concat(2, (nt[]){nt_mul(x, ci), cond}, 1), four, sty, axe);
    return nt_add(nt_mul(cs, x), nt_mul(co, F));
}
static void ss3d_precond(double sigma, float *s4)   /* c_in, c_skip, c_out (EDM, sigma_data 0.5) */
{
    const double sd = SS3D_SD, v = sigma * sigma + sd * sd;
    s4[0] = (float)(1 / sqrt(v)), s4[1] = (float)(sd * sd / v), s4[2] = (float)(sigma * sd / sqrt(v)), s4[3] = 0;
}
