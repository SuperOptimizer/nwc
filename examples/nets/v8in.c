/* 12a. v8in (ufsm src/inkext_net.c, inference in ufsm): 3D ResNet-50 (bottleneck 3 4 6 3, planes 64 .. 512 x 4, BN folded),
   stem conv k7 stride (1, 2, 2) + 2D max pool k3 s2, depth-max of every stage, 2D decoder (bilinear up, concat, conv3 ReLU),
   1^3 logit. Real: D24 T64 tiles upsampled to 96 x 256 x 256, B1. */
#define NET_NAME "v8in"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(256);
    return (net_cfg){5, {1, 1, 96, P, P}, 0, "96x256x256 (inference)", 1e-4};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int nb[4] = {3, 4, 6, 3}, s[3] = {1, 2, 2};
    nt f[4];
    resnet3d(x, s, nb, 1, f);
    return depthmax_decoder(f, nt_dim(x, 3), nt_dim(x, 4));
}
