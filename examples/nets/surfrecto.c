/* 10. surfrecto (ufsm src/surfrecto_net.c, inference in ufsm): ResEnc-D U-Net, stem conv3 1 -> 32 IN LReLU, 7 stages
   32 64 128 256 320 320 320, blocks 1 3 4 6 6 6 6, scSE gates (reduction 8 8 8 16 24 24 24), convT decoder, head 32 -> 2.
   Real: 256^3 windows. */
#define NET_NAME "surfrecto"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 1, P, P, P}, 2, "256^3 B1 (inference)", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[7] = {32, 64, 128, 256, 320, 320, 320}, b[7] = {1, 3, 4, 6, 6, 6, 6}, se[7] = {8, 8, 8, 16, 24, 24, 24};
    return resenc_unet(x, 7, w, b, 1, 1, 2, se);
}
