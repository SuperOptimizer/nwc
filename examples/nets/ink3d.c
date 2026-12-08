/* 17. Ink UNet 3D (vesuvius ink_detection, dino_guided v1-v3 / teacher / fullsup): the default ResEnc U-Net, 7 stages
   32 .. 320, blocks 1 3 4 6 6 6 6, head 32 -> 1 (BCE). Real: 256^3 B2. */
#define NET_NAME "ink3d"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 1, P, P, P}, 0, "256^3 B2", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[7] = {32, 64, 128, 256, 320, 320, 320}, b[7] = {1, 3, 4, 6, 6, 6, 6};
    return resenc_unet(x, 7, w, b, 1, 1, 1, nullptr);
}
