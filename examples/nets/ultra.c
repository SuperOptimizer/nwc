/* 13. ultra U-Net (~/trex-deps/ultra NETSPEC.md): 6 levels, 54.0M weights, 44 convs, all 3^3 stride 1 with bias and scaled
   weight standardisation (learned gain), no norm layers, ReLU on read. Down = space-to-depth fold (x8 channels), up = a conv
   expanding to 8 w_l then depth-to-space unfold, concat with the skip, two convs. Bottleneck: 8 residual blocks
   x + s_k conv(conv(x)) at 192 channels. Input: a fixed u8 -> 32 channel expansion. Head conv3 32 -> 32 (3 classes used,
   CE). Real: 512^3 windows (multiples of 32). */
#define NET_NAME "ultra"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 1, P, P, P}, 2, "512^3 B1", 1e-3};
}
static nt wsconv(nt x, int64_t co)   /* relu on read, WS conv3 + bias */
{
    const int64_t ci = nt_dim(x, 1);
    nt w = par(5, (int64_t[]){co, ci, 3, 3, 3}, I_HE, (double)(ci * 27));
    w = net_sp(nt_weight_std(w, par1(co, I_ONE), 1e-4));
    return bias(nt_conv(nt_relu(x), w, nullptr, (int[]){1, 1, 1}, nullptr, 1));
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {32, 64, 96, 128, 160, 192}, r2[3] = {2, 2, 2};
    nt e[6];
    NP.frozen = 1;
    nt h = conv(x, 32, 1, 1, 1);   /* the fixed input expansion */
    NP.frozen = 0;
    for (int l = 0; l < 6; l++) {
        if (l) h = nt_pixel_unshuffle(h, r2);
        h = wsconv(h, w[l]);
        h = wsconv(h, w[l]);
        e[l] = h;
    }
    for (int k = 0; k < 8; k++) {
        nt r = wsconv(wsconv(h, 192), 192);
        h = nt_add(h, nt_mul(r, nt_reshape(par1(1, I_ONE), 5, (int64_t[]){1, 1, 1, 1, 1})));
    }
    for (int l = 4; l >= 0; l--) {
        h = nt_pixel_shuffle(wsconv(h, 8 * w[l]), r2);
        h = nt_concat(2, (nt[]){h, e[l]}, 1);
        h = wsconv(h, w[l]);
        h = wsconv(h, w[l]);
    }
    h = wsconv(h, 32);
    return nt_slice(h, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){nt_dim(h, 0), 3, nt_dim(h, 2), nt_dim(h, 3), nt_dim(h, 4)});
}
