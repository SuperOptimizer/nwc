/* 2. ift3-24000 (ufsm ink net, v2 arm B shape): 7-level GN U-Net, widths 16 16 32 64 128 192 256, 4 inputs, 1 ink logit.
   Real: P576 B1 (train), 1024 windows (predict). */
#define NET_NAME "ift3"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 4, P, P, P}, 0, "576^3 B1", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[7] = {16, 16, 32, 64, 128, 192, 256};
    return gn_unet(x, 7, w, nullptr, 1, nullptr);
}
