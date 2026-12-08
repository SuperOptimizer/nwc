/* 25. Lasagna 3D UNet (lasagna/train_unet_3d.py): ResEnc U-Net, 6 stages 32 64 128 256 320 320, blocks 1 3 4 6 6 6,
   head 32 -> 8 (cos, grad_mag, 3 x 2 double-angle), sigmoid + MSE. Real: 128^3 B2. */
#define NET_NAME "lasagna"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {2, 1, P, P, P}, 1, "128^3 B2", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {32, 64, 128, 256, 320, 320}, b[6] = {1, 3, 4, 6, 6, 6};
    return resenc_unet(x, 6, w, b, 1, 1, 8, nullptr);
}
