/* 27. Ink TimeSformer (ink-detection optimized_inference model_timesformer.py, inference in production): 64 x 64 tiles of 26
   frames, patch 16 (16 tokens a frame, 416 a tile) embedded to 512, 8 blocks of divided attention (temporal over the 26
   frames of a patch position, then spatial over the 16 patches of a frame; 6 heads of 64) + GELU MLP 2048; mean pool, head
   -> 16 logits -> 4 x 4 -> 16x nearest upsample to 64 x 64. B32 tiles here. */
#define NET_NAME "timesformer"
#include "net.h"
enum { F = 26, NP16 = 16, C = 512 };
static net_cfg net_main(void)
{
    return (net_cfg){5, {32, 1, F, 64, 64}, 0, "26x64x64 tiles (inference)", 3e-4};
}
static nt attn_part(nt t, int64_t rows, int64_t len)   /* pre-LN MHA over sequences of len tokens, t [rows][len][C] */
{
    nt q = lin(ln(t), 3 * 384, 1);
    nt a = merge_heads(nt_attention(heads_of(slice_last(q, 0, 384), 6), heads_of(slice_last(q, 384, 768), 6),
                                    heads_of(slice_last(q, 768, 1152), 6), nullptr));
    (void)rows, (void)len;
    return nt_add(t, lin(a, C, 1));
}
static nt net_forward(nt x, int train)
{
    (void)train;
    const int64_t B = nt_dim(x, 0);
    /* patches: [B][1][F][64][64] -> [B F][1][64][64] -> conv k = s = 16 -> [B][F][16][C] */
    nt fr = nt_reshape(x, 4, (int64_t[]){B * F, 1, 64, 64});
    nt t = nt_reshape(tokens(conv(fr, C, 16, 16, 1)), 4, (int64_t[]){B, F, NP16, C});
    t = nt_add(t, par(4, (int64_t[]){1, F, NP16, C}, I_NORM, 0.02));   /* space-time position embedding */
    for (int b = 0; b < 8; b++) {
        /* temporal: sequences over F at each (sample, patch) */
        nt tt = nt_reshape(nt_permute(t, (int[]){0, 2, 1, 3}), 3, (int64_t[]){B * NP16, F, C});
        tt = attn_part(tt, B * NP16, F);
        t = nt_permute(nt_reshape(tt, 4, (int64_t[]){B, NP16, F, C}), (int[]){0, 2, 1, 3});
        /* spatial: sequences over the 16 patches of each frame */
        nt ts = attn_part(nt_reshape(t, 3, (int64_t[]){B * F, NP16, C}), B * F, NP16);
        ts = nt_add(ts, lin(nt_gelu(lin(ln(ts), 2048, 1)), C, 1));
        t = nt_reshape(ts, 4, (int64_t[]){B, F, NP16, C});
    }
    nt m = ln(nt_mean(nt_reshape(t, 3, (int64_t[]){B, F * NP16, C}), 2, 0));   /* [B][C] */
    nt y = nt_reshape(lin(m, 16, 1), 4, (int64_t[]){B, 1, 4, 4});
    return nt_upsample_nearest(y, (int[]){16, 16});
}
