/* 4. restore (ufsm src/restore.c, CT super-resolution): 6-level GN U-Net, widths 16 32 64 96 128 192, 1 input, 1 output
   (MSE). Real: P512 (P384 for A/B). */
#define NET_NAME "restore"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 1, P, P, P}, 1, "512^3 B1", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {16, 32, 64, 96, 128, 192};
    return gn_unet(x, 6, w, nullptr, 1, nullptr);
}
