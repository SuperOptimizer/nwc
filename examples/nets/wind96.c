/* 1. wind96 (ufsm src/unet.c, --task unwrap2): 6-level GN U-Net, widths 32 64 96 128 160 192, decoder 160 128 96 32 32,
   4 inputs (CT + radial), 11 outputs (phase phasors, n n^T, density, wind4) trained with soft BCE. Real: P512 B1. */
#define NET_NAME "wind96"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 4, P, P, P}, 0, "512^3 B1", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {32, 64, 96, 128, 160, 192}, dw[6] = {32, 32, 96, 128, 160, 192};
    return gn_unet(x, 6, w, dw, 11, nullptr);
}
