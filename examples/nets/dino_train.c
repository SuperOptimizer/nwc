/* 5. dino-train (ufsm src/dino.c): the 6-level GN U-Net (32 .. 192) with a 2-block hybrid bottleneck transformer (width 192,
   4 heads of 48, axial RoPE, QK-norm, SwiGLU 512), 48 dense outputs (32-d embedding + 12 heads + ...), MSE stand-in for
   the embedding losses. Real: P512 - P768 B1 (4096 - 13824 bottleneck tokens). */
#define NET_NAME "dino_train"
#include "net.h"
static float *pos;
static nt bott(nt h)
{
    const int64_t D = nt_dim(h, 2), H = nt_dim(h, 3), W = nt_dim(h, 4);
    if (!pos) pos = malloc(sizeof(float) * 3 * (size_t)(D * H * W)), nt_grid_pos(pos, 0, (int)D, (int)H, (int)W);
    nt t = tokens(h);
    for (int b = 0; b < 2; b++) {
        nt_attn_block_p p = {4, pos, 10000, par1(192, I_ONE), par1(192, I_ZERO), par(2, (int64_t[]){192, 576}, I_NORM, 0.07),
                             par1(576, I_ZERO), par1(192, I_ONE), par1(192, I_ONE), par(2, (int64_t[]){192, 192}, I_NORM, 0.07),
                             par1(192, I_ZERO), par1(192, I_ONE), par1(192, I_ZERO), par(2, (int64_t[]){192, 1024}, I_NORM, 0.07),
                             par1(1024, I_ZERO), par(2, (int64_t[]){512, 192}, I_NORM, 0.04), par1(192, I_ZERO)};
        t = nt_attn_block(t, &p);
    }
    return untokens(t, h);
}
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 4, P, P, P}, 1, "512^3-768^3 B1", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {32, 64, 96, 128, 160, 192};
    return gn_unet(x, 6, w, nullptr, 48, bott);
}
