/* 21. MedNeXt v1-B (vesuvius mednext/NAME.py): stem 1^3 1 -> 32; 4 encoder levels + bottleneck + 4 decoder levels of 2 ConvNeXt
   blocks each (depthwise 3^3 conv, GroupNorm per channel, 1^3 expand x r, GELU, 1^3 project, residual), expansion ratios
   2 3 4 4 4 4 4 3 2; strided depthwise down blocks (1^3 stride-2 residual), up blocks (2x up + depthwise conv; 1^3 residual),
   additive skips, head 1^3 -> 2 (CE). Real: 128 / 192 / 256^3 B2. */
#define NET_NAME "mednext"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {2, 1, P, P, P}, 2, "128^3-256^3 B2", 1e-3};
}
static nt dwnorm(nt x, int s, int64_t r, int64_t co)   /* depthwise conv3 (stride s), per-channel GN, expand, GELU, project */
{
    const int64_t C = nt_dim(x, 1);
    nt h = inorm(convg(x, C, (int[]){3, 3, 3}, (int[]){s, s, s}, nullptr, (int)C, 1));
    return conv(nt_gelu(conv(h, r * C, 1, 1, 1)), co, 1, 1, 1);
}
static nt block(nt x, int64_t r) { return nt_add(x, dwnorm(x, 1, r, nt_dim(x, 1))); }
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int er[9] = {2, 3, 4, 4, 4, 4, 4, 3, 2};
    nt skip[4];
    nt h = conv(x, 32, 1, 1, 1);
    for (int l = 0; l < 4; l++) {
        h = block(block(h, er[l]), er[l]);
        skip[l] = h;
        const int64_t C = nt_dim(h, 1);
        h = nt_add(dwnorm(h, 2, er[l + 1], 2 * C), conv(h, 2 * C, 1, 2, 1));
    }
    h = block(block(h, er[4]), er[4]);
    for (int l = 3; l >= 0; l--) {
        const int64_t C = nt_dim(h, 1);
        nt u = nt_upsample_nearest(h, (int[]){2, 2, 2});
        h = nt_add(nt_add(dwnorm(u, 1, er[8 - l], C / 2), conv(u, C / 2, 1, 1, 1)), skip[l]);
        h = block(block(h, er[8 - l]), er[8 - l]);
    }
    return conv(h, 2, 1, 1, 1);
}
