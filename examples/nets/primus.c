/* 22. Primus (vesuvius primus_wrapper.py, EVA ViT 3D; Primus-M): patch embed conv k = s = 16 1 -> 864, 16 EVA blocks (12 heads
   of 72, axial RoPE, SwiGLU 2304), patch decode back to full resolution by 4 x (convT k2 s2, channel LN, GELU) 432 216 108 64,
   head 1^3 -> 2 (CE). Real: 128^3 (8^3 tokens); B2 here. */
#define NET_NAME "primus"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {2, 1, P, P, P}, 2, "128^3 B2", 3e-4};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const float *pos;
    nt h = conv(x, 864, 16, 16, 1);
    if (!pos) pos = grid_pos(0, nt_dim(h, 2), nt_dim(h, 3), nt_dim(h, 4));
    nt t = tokens(h);
    const vit_opt o = {.heads = 12, .mlp = 2304, .swiglu = 1, .pos = pos};
    for (int b = 0; b < 16; b++) t = vit_block(t, &o);
    h = untokens(ln(t), h);
    static const int dw[4] = {432, 216, 108, 64};
    for (int i = 0; i < 4; i++) h = nt_gelu(cln(convT2(h, dw[i], 1)));
    return conv(h, 2, 1, 1, 1);
}
