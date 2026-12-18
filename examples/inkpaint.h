/* inkpaint: the network of the 2.4 um ink inpainting model (examples/inkpaint.c; examples/nets/inkpaint.c is its gate net).
   A rectified-flow velocity model that repaints a thin shell M on the recto surface of real CT and leaves every other voxel
   real: x_t = (1 - t) x0 + t eps inside M, the target v = eps - x0, the loss over M only.

   Input [N][IP_CIN][S^3]: x_t M (0 outside the shell), M, the context x0 (1 - M), cos / sin of the sheet phase, the signed
   distance to the recto surface / 8, the unit normal (3), ink known (0 / 1), ink probability (0 where unknown), the real
   CT's papyrus occupancy (its sheet / gap geometry, inside the shell too: what erase keeps; ~no ink signal). The
   embedding (256): MLP(sin / cos of 1000 t, 128 frequencies) + the scroll's style row (a learned table; row 0 "unknown").
   A 3D U-Net: conv3 to 32, levels 32 64 128 256 (S, S/2, S/4, S/8), 2 residual blocks a level down and up (GN(8) SiLU conv3,
   FiLM (1 + a, b) from the embedding, GN SiLU conv3, 1^3 skip when the width changes), a stride-2 conv3 down, nearest 2x +
   conv3 up, the skips concatenated; GN SiLU conv3 to 1, zero-initialised. Convolutions only (nwc's 8 / 4-bit kernels).
   Parameters are named as a PyTorch state dict would be (net.*), so a checkpoint saves and loads by name. */
#pragma once
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "nt.h"

typedef nt (*ip_par_fn)(int rank, const int64_t *shape, double init, const char *name);   /* init > 0 normal std, 0 zeros, < 0 const */

enum { IP_CIN = 12, IP_NCOND = 10, IP_LEVELS = 4, IP_NB = 2, IP_DE = 256, IP_FOUR = 256 };
static const int IP_CH[IP_LEVELS] = {32, 64, 128, 256};

typedef struct {
    ip_par_fn P;
    nt emb;   /* [N][256] */
} ip_ctx;

static nt ip_chan(nt v) { return nt_reshape(v, 5, (int64_t[]){1, nt_dim(v, 0), 1, 1, 1}); }
static nt ip_conv(ip_ctx *c, nt x, const char *pre, int64_t co, int k, int stride, int zero)   /* Conv3d k^3, padding (k - 1) / 2 */
{
    char nm[128];
    const int64_t ci = nt_dim(x, 1);
    snprintf(nm, sizeof nm, "%s.weight", pre);
    nt w = c->P(5, (int64_t[]){co, ci, k, k, k}, zero ? 0 : 1 / sqrt((double)(ci * k * k * k)), nm);
    snprintf(nm, sizeof nm, "%s.bias", pre);
    nt b = c->P(1, (int64_t[]){co}, 0, nm);
    const int s[3] = {stride, stride, stride}, p[3] = {(k - 1) / 2, (k - 1) / 2, (k - 1) / 2};
    return nt_add(nt_conv(x, w, s, p, nullptr, 1), ip_chan(b));
}
static nt ip_gn(ip_ctx *c, nt x, const char *pre)   /* GroupNorm(8, C), eps 1e-5 */
{
    char nm[128];
    const int64_t C = nt_dim(x, 1);
    snprintf(nm, sizeof nm, "%s.weight", pre);
    nt g = c->P(1, (int64_t[]){C}, -1, nm);
    snprintf(nm, sizeof nm, "%s.bias", pre);
    return nt_group_norm(x, 8, g, c->P(1, (int64_t[]){C}, 0, nm), 1e-5);
}
static nt ip_linear(ip_ctx *c, nt x, const char *pre, int64_t out, int zero)   /* weight [out][in] */
{
    char nm[128];
    const int64_t in = nt_dim(x, -1);
    snprintf(nm, sizeof nm, "%s.weight", pre);
    nt w = c->P(2, (int64_t[]){out, in}, zero ? 0 : 1 / sqrt((double)in), nm);
    snprintf(nm, sizeof nm, "%s.bias", pre);
    return nt_add(nt_matmul(x, nt_transpose(w, 0, 1)), c->P(1, (int64_t[]){out}, 0, nm));
}
static nt ip_block(ip_ctx *c, nt x, const char *pre, int64_t co)
{
    char q[96];
    const int64_t ci = nt_dim(x, 1), N = nt_dim(x, 0);
    snprintf(q, sizeof q, "%s.n1", pre);
    nt h = nt_silu(ip_gn(c, x, q));
    snprintf(q, sizeof q, "%s.c1", pre);
    h = ip_conv(c, h, q, co, 3, 1, 0);
    snprintf(q, sizeof q, "%s.film", pre);
    nt ab = ip_linear(c, c->emb, q, 2 * co, 1);   /* (zero-initialised: plain blocks at first) */
    nt a = nt_reshape(nt_slice(ab, (int64_t[]){0, 0}, (int64_t[]){N, co}), 5, (int64_t[]){N, co, 1, 1, 1});
    nt b = nt_reshape(nt_slice(ab, (int64_t[]){0, co}, (int64_t[]){N, 2 * co}), 5, (int64_t[]){N, co, 1, 1, 1});
    snprintf(q, sizeof q, "%s.n2", pre);
    h = nt_silu(nt_add(nt_mul(ip_gn(c, h, q), nt_adds(a, 1)), b));
    snprintf(q, sizeof q, "%s.c2", pre);
    h = ip_conv(c, h, q, co, 3, 1, 0);
    if (ci != co) snprintf(q, sizeof q, "%s.sk", pre), x = ip_conv(c, x, q, co, 1, 1, 0);
    return nt_add(x, h);
}
/* in [N][IP_CIN][S^3] (S a multiple of 8), four [N][256] (ip_four of t), sty [N][nsty] one-hot -> velocity [N][1][S^3] */
static nt ip_net(ip_par_fn P, nt in, nt four, nt sty)
{
    ip_ctx c = {.P = P};
    char q[64];
    nt e = ip_linear(&c, nt_silu(ip_linear(&c, four, "net.t.0", IP_DE, 0)), "net.t.2", IP_DE, 0);
    nt sw = P(2, (int64_t[]){nt_dim(sty, 1), IP_DE}, 0.1, "net.sty.weight");
    c.emb = nt_silu(nt_add(e, nt_matmul(sty, sw)));
    nt h = ip_conv(&c, in, "net.cin", IP_CH[0], 3, 1, 0);
    nt hs[IP_LEVELS * IP_NB];
    int nhs = 0;
    for (int i = 0; i < IP_LEVELS; i++) {
        if (i) snprintf(q, sizeof q, "net.down%d", i), h = ip_conv(&c, h, q, IP_CH[i - 1], 3, 2, 0);
        for (int b = 0; b < IP_NB; b++) snprintf(q, sizeof q, "net.enc%d.%d", i, b), hs[nhs++] = h = ip_block(&c, h, q, IP_CH[i]);
    }
    for (int i = IP_LEVELS - 1; i >= 0; i--) {
        if (i < IP_LEVELS - 1) {
            h = nt_upsample_nearest(h, (int[]){2, 2, 2});
            snprintf(q, sizeof q, "net.up%d", i), h = ip_conv(&c, h, q, IP_CH[i], 3, 1, 0);
        }
        for (int b = 0; b < IP_NB; b++) snprintf(q, sizeof q, "net.dec%d.%d", i, b), h = ip_block(&c, nt_concat(2, (nt[]){h, hs[--nhs]}, 1), q, IP_CH[i]);
    }
    return ip_conv(&c, nt_silu(ip_gn(&c, h, "net.out.n")), "net.out.c", 1, 3, 1, 1);
}
static void ip_four(double t, float *f)   /* [sin | cos] of 1000 t 10000^(-i/128) */
{
    for (int i = 0; i < 128; i++) {
        const double a = 1000 * t * exp(-log(10000.0) * i / 128);
        f[i] = (float)sin(a), f[128 + i] = (float)cos(a);
    }
}
/* the network's input from x_t (only its shell part is read), x0 and the IP_NCOND conditioning planes cond [N][10][S^3]
   (M, cos, sin, sdist / 8, n x y z, known, p, occupancy): [x_t M, M, x0 (1 - M), cond[1..9]] */
static nt ip_input(nt xt, nt x0, nt cond)
{
    const int64_t N = nt_dim(cond, 0), S = nt_dim(cond, 2);
    nt M = nt_slice(cond, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){N, 1, S, S, S});
    nt rest = nt_slice(cond, (int64_t[]){0, 1, 0, 0, 0}, (int64_t[]){N, IP_NCOND, S, S, S});   /* (end, exclusive) */
    return nt_concat(4, (nt[]){nt_mul(xt, M), M, nt_mul(x0, nt_sub(nt_const(1), M)), rest}, 1);
}
/* rectified-flow loss: x0 [N][1][S^3], eps likewise, t [N] (as tv [N][1][1][1][1] and its features four), cond as above:
   sum over M of (v - (eps - x0))^2 / sum M */
static nt ip_loss(ip_par_fn P, nt x0, nt eps, nt tv, nt four, nt sty, nt cond)
{
    const int64_t N = nt_dim(cond, 0), S = nt_dim(cond, 2);
    nt M = nt_slice(cond, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){N, 1, S, S, S});
    nt xt = nt_add(nt_mul(nt_sub(nt_const(1), tv), x0), nt_mul(tv, eps));
    nt v = ip_net(P, ip_input(xt, x0, cond), four, sty);
    nt d = nt_sub(v, nt_sub(eps, x0));
    return nt_div(nt_sum_all(nt_mul(M, nt_square(d))), nt_max(nt_sum_all(M), nt_const(1)));
}
