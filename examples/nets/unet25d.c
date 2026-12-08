/* 19. Ink UNet 2.5D (vesuvius model.py unet_2p5d): a 2D ResEnc U-Net with the Z slices as input channels (Cin = 21 -> 32),
   widths 32 64 128 256 320 320, blocks 1 3 4 6 6 6, head 32 -> 1. Real: config crop; 21 x 256^2 B8 here. */
#define NET_NAME "unet25d"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(256);
    return (net_cfg){4, {8, 21, P, P}, 0, "21x256x256 B8 (config crop)", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {32, 64, 128, 256, 320, 320}, b[6] = {1, 3, 4, 6, 6, 6};
    return resenc_unet(x, 6, w, b, 1, 1, 1, nullptr);
}
