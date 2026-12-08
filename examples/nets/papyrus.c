/* 3. papyrus / void net F-full (ufsm src/papyrus.h): 4-level GN U-Net, widths 16 32 64 96, 4 inputs, 1 logit. Real: P256 B1. */
#define NET_NAME "papyrus"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(256);
    return (net_cfg){5, {1, 4, P, P, P}, 0, "256^3 B1", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[4] = {16, 32, 64, 96};
    return gn_unet(x, 4, w, nullptr, 1, nullptr);
}
