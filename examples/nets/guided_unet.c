/* 20. Guided ink UNet, the trained part (vesuvius guidance.py, ps128_guided_*): light 3D ResEnc U-Net, 5 stages 32 64 128
   256 320, 1 block a stage, head 32 -> 2. The frozen DinoVol guide is dinovol_vit's encoder (not repeated here). Real: 128^3 B1. */
#define NET_NAME "guided_unet"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 1, P, P, P}, 2, "128^3 B1", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[5] = {32, 64, 128, 256, 320}, b[5] = {1, 1, 1, 1, 1};
    return resenc_unet(x, 5, w, b, 1, 1, 2, nullptr);
}
