/* 11a. gambiarra (ufsm src/ink3dext_net.c, 4.8um ink teacher, inference in ufsm): ResEnc-D, no stem, 5 stages 32 64 128
   256 320, blocks 1 2 2 2 2 (strided first block of stages 1-4), convT decoder, 1^3 ink head. Real: 64^3 input (128^3 crop
   avg-pooled 2); B8 here. */
#define NET_NAME "gambiarra"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(64);
    return (net_cfg){5, {8, 1, P, P, P}, 0, "64^3 (inference)", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[5] = {32, 64, 128, 256, 320}, b[5] = {1, 2, 2, 2, 2};
    return resenc_unet(x, 5, w, b, 0, 1, 1, nullptr);
}
