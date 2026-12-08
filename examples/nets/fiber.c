/* 16. Fiber UNet (vesuvius scripts/fiber_5class): nnU-Net ResEnc, 7 stages 32 64 128 256 320 320 320, blocks 1 3 4 6 6 6 6,
   IN + LeakyReLU, convT + concat + 1 conv a decoder stage, head 32 -> 4 (CE). Real: 256^3 B2 (ps128_fibers: 128^3, 2 classes). */
#define NET_NAME "fiber"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {2, 1, P, P, P}, 2, "256^3 B2", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[7] = {32, 64, 128, 256, 320, 320, 320}, b[7] = {1, 3, 4, 6, 6, 6, 6};
    return resenc_unet(x, 7, w, b, 1, 1, 4, nullptr);
}
