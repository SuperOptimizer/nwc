/* mega2 (the 2.4 um prize model, mega docs/plan.md): ufsm's hybrid GN U-Net shape at one input resolution. 6 levels, widths
   16 32 64 96 128 384, two conv3 + GN(8) + SiLU a level, stride-2 conv3 down, trilinear 2x up + concat + two convs; at level 5
   (P/32 a side: 32^3 = 32768 tokens at P1024) global attention: 4 blocks of width 384, 8 heads of 48, QK-norm, axial 3D RoPE
   in voxel units, SwiGLU 1024, the attention and MLP outputs zero-initialised (each block starts as the identity); full
   resolution 1^3 heads: ink, recto, normal (3), phase (2), one spare = 8 channels, MSE stand-in for the heads' losses.
   Real: P512 B1 (5060 Ti / 5090), P1024 B1 (RTX 6000 Pro); inference in tiles. MEGA2_BLOCKS=n: bottleneck blocks (default 4). */
#define NET_NAME "mega2"
#include "net.h"
static float *pos;
static int64_t pos_n;
static nt bott(nt h)
{
    const int64_t D = nt_dim(h, 2), H = nt_dim(h, 3), W = nt_dim(h, 4), C = nt_dim(h, 1), F = 1024;
    if (!pos || pos_n != D * H * W) free(pos), pos_n = D * H * W, pos = malloc(sizeof(float) * 3 * (size_t)pos_n), nt_grid_pos(pos, 0, (int)D, (int)H, (int)W);
    const char *e = getenv("MEGA2_BLOCKS");
    const int nb = e ? atoi(e) : 4, zi = !(getenv("MEGA2_ZINIT") && !strcmp(getenv("MEGA2_ZINIT"), "0"));
    nt t = tokens(h);
    for (int b = 0; b < nb; b++) {
        nt_attn_block_p p = {8, pos, 10000, par1(C, I_ONE), par1(C, I_ZERO), par(2, (int64_t[]){C, 3 * C}, I_NORM, 0.05),
                             par1(3 * C, I_ZERO), par1(C, I_ONE), par1(C, I_ONE), par(2, (int64_t[]){C, C}, zi ? I_ZERO : I_NORM, 0.02),
                             par1(C, I_ZERO), par1(C, I_ONE), par1(C, I_ZERO), par(2, (int64_t[]){C, 2 * F}, I_NORM, 0.05),
                             par1(2 * F, I_ZERO), par(2, (int64_t[]){F, C}, zi ? I_ZERO : I_NORM, 0.02), par1(C, I_ZERO)};
        t = nt_attn_block(t, &p);
    }
    return untokens(t, h);
}
static net_cfg net_main(void)
{
    const int64_t P = patch(256);
    return (net_cfg){5, {1, 1, P, P, P}, 1, "512^3 B1 (1024^3 on 96 GB)", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[6] = {16, 32, 64, 96, 128, 384};
    return gn_unet(x, 6, w, nullptr, 8, bott);
}
