/* 26. Ink ResNet3D + 2D decoder (ink-detection optimized_inference model_resnet3d*.py, inference in production): 3D ResNet-34
   (basic blocks 3 4 6 3, planes 64 .. 512, BN folded) on 1 channel, stem conv7 s2 + max pool, max over Z of every stage,
   2D decoder (bilinear up, concat, conv3 ReLU), 1^3 logit at 64 x 64. Real: 64 x 64 tiles, Z 26-65; Z 32, B32 here. */
#define NET_NAME "resnet3d_ink"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(64);
    return (net_cfg){5, {32, 1, 32, P, P}, 0, "Zx64x64 tiles, Z 26-65 (inference)", 1e-4};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int nb[4] = {3, 4, 6, 3}, s[3] = {2, 2, 2};
    nt f[4];
    resnet3d(x, s, nb, 0, f);
    return depthmax_decoder(f, nt_dim(x, 3), nt_dim(x, 4));
}
