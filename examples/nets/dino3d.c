/* 11b. dino3d (ufsm src/ink3dext_net.c, 2.4um ink teacher, inference in ufsm): ResEnc-D, stem conv3 1 -> 32 IN LReLU,
   7 stages 32 64 128 256 320 320 320, blocks 1 3 4 6 6 6 6, convT decoder, ink head. Real: 256^3 crops. */
#define NET_NAME "dino3d"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 1, P, P, P}, 0, "256^3 B1 (inference)", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[7] = {32, 64, 128, 256, 320, 320, 320}, b[7] = {1, 3, 4, 6, 6, 6, 6};
    return resenc_unet(x, 7, w, b, 1, 1, 1, nullptr);
}
