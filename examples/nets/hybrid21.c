/* 18. Ink hybrid 3D-stem + 2D UNet (vesuvius hybrid_3d2d.py, aligned21): 3D stem on 17 x 128^2 (conv3 1 -> 16 IN LReLU x 2,
   1^3 attention logits, softmax over Z, sum + max -> 32 channels), then a 2D ResEnc U-Net at 128^2, widths 32 64 128 256 320
   320, blocks 1 3 4 6 6 6, convT2d decoder, head 32 -> 1 (BCE). Real: 17 x 128 x 128 B64. ink9um (12d, D17 T128) is this shape. */
#define NET_NAME "hybrid21"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {64, 1, 17, P, P}, 0, "17x128x128 B64", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {32, 64, 128, 256, 320, 320}, b[6] = {1, 3, 4, 6, 6, 6};
    return resenc_unet(depth_stem(x, 16), 6, w, b, 1, 1, 1, nullptr);
}
