/* 12b. Hecate96 (ufsm src/inkext_net.c, nn_xnet.cu; inference in ufsm): 3D ResNet-152 encoder (bottleneck 3 8 36 3, BN folded,
   stem conv7 stride (1, 2, 2) + max pool), a 3D U-Net decoder of ResConvBlock3D (conv3 GN(32) ReLU x 2 + residual) with
   trilinear up + concat, and the 'zscale' depth-attention collapse (softmax over Z of 1^3 logits, the weighted sum of the
   ink logits). Real: D16 T64 (Hecate24: D64 T256); B8 here. */
#define NET_NAME "hecate96"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(64);
    return (net_cfg){5, {8, 1, 16, P, P}, 0, "16x64x64 (inference)", 1e-4};
}
static nt resconv(nt x, int64_t c)
{
    nt h = nt_relu(gnorm(conv(x, c, 3, 1, 1), 32));
    h = gnorm(conv(h, c, 3, 1, 1), 32);
    return nt_relu(nt_add(h, conv(x, c, 1, 1, 0)));
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int nb[4] = {3, 8, 36, 3}, s[3] = {1, 2, 2}, dw[3] = {256, 128, 64};
    nt f[4];
    resnet3d(x, s, nb, 1, f);
    nt h = f[3];
    for (int i = 2; i >= 0; i--) {
        h = nt_upsample_linear(h, (int64_t[]){nt_dim(f[i], 2), nt_dim(f[i], 3), nt_dim(f[i], 4)}, 0);
        h = resconv(nt_concat(2, (nt[]){h, f[i]}, 1), dw[i]);
    }
    nt lg = conv(h, 2, 1, 1, 1);   /* [N][2][Z][h][w]: ink logit, depth-attention logit */
    const int64_t N = nt_dim(lg, 0), Z = nt_dim(lg, 2), H = nt_dim(lg, 3), W = nt_dim(lg, 4);
    nt ink = nt_slice(lg, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){N, 1, Z, H, W});
    nt att = nt_softmax(nt_slice(lg, (int64_t[]){0, 1, 0, 0, 0}, (int64_t[]){N, 2, Z, H, W}), 2);
    nt y = nt_sum(nt_mul(ink, att), 4, 0);   /* [N][1][h][w] */
    return nt_upsample_linear(y, (int64_t[]){nt_dim(x, 3), nt_dim(x, 4)}, 0);
}
