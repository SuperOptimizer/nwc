/* 15. Vesuvius NetworkFromConfig 3D U-Net (surface / medial, ps128): nnU-Net ResEnc, 6 stages 32..320, blocks 1 3 4 6 6 6,
   IN + LeakyReLU, convT up, 1 conv a decoder stage, head 32 -> 2 (CE). 128^3 B2. */
#define NET_NAME "vesuvius_ps128"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {2, 1, P, P, P}, 2, "128^3 B2", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {32, 64, 128, 256, 320, 320}, b[6] = {1, 3, 4, 6, 6, 6};
    return resenc_unet(x, 6, w, b, 1, 1, 2, nullptr);
}
