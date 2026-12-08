/* 12c. Reader V3 (ufsm src/inkext_net.c, inference in ufsm): the Koine hybrid depth-fusion stem (16 channels, softmax over
   depth + max -> 32) and a 2D residual U-Net (BasicBlockD, IN), widths 32 64 128 256 320 320, blocks 1 3 4 6 6 6; 1 ink logit.
   Real: D17 T384 tiles (stride 192); B4 here. */
#define NET_NAME "reader_v3"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(384);
    return (net_cfg){5, {4, 1, 17, P, P}, 0, "17x384x384 (inference)", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {32, 64, 128, 256, 320, 320}, b[6] = {1, 3, 4, 6, 6, 6};
    return resenc_unet(depth_stem(x, 16), 6, w, b, 1, 1, 1, nullptr);
}
