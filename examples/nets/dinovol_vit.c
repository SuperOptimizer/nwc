/* 23. DinoVol ViT-EVA (dinovol_2, the self-supervised foundation model): patch embed conv k = s = 16 1 -> 864, CLS + 4
   registers, 24 pre-LN EVA blocks (16 heads of 54, axial 3D RoPE, qkv bias, SwiGLU 864 -> 2304 -> 864), final LN. Training
   step: the student on 2 global 96^3 crops a sample (216 tokens) and 8 local 48^3 crops (27 tokens, the octants of the first
   global crop here), the EMA teacher (0.994) on the global crops; DINO head on CLS and iBOT head on the patch tokens
   (2048 -> 2048 -> 256, L2, 65536 / 8192 prototypes), cross-entropy against the sharpened teacher. Input: the global crops,
   B 8 samples x 2. Inference: the student's tokens. */
#define NET_NAME "dinovol_vit"
#include "net.h"
static nt vit(nt x, const float *pos)   /* [n][1][P^3] -> LN'd tokens [n][5 + S][864] */
{
    nt t = prepend(tokens(conv(x, 864, 16, 16, 1)), 5);
    const vit_opt o = {.heads = 16, .mlp = 2304, .swiglu = 1, .pos = pos};
    for (int b = 0; b < 24; b++) t = vit_block(t, &o);
    return ln(t);
}
static nt heads(nt t, nt *patch)
{
    nt cls = nt_reshape(nt_slice(t, (int64_t[]){0, 0, 0}, (int64_t[]){nt_dim(t, 0), 1, 864}), 2, (int64_t[]){nt_dim(t, 0), 864});
    nt c = dino_head(cls, 65536);
    if (patch) *patch = dino_head(drop_first(t, 5), 8192);
    return c;
}
static nt ident(nt y, nt x) { (void)x; return y; }
static net_cfg net_main(void)
{
    /* (NWC_SMOKE=1, the gate's smoke: 64^3 global / 32^3 local crops, 64 + 8 tokens, the same 24 blocks and heads - the 96^3 step
       needs a 24 GB card, the gate's GPUs are 16 GB) */
    const int64_t P = patch(getenv("NWC_SMOKE") && strcmp(getenv("NWC_SMOKE"), "0") ? 64 : 96);
    return (net_cfg){5, {16, 1, P, P, P}, 3, "96^3 global + 48^3 local crops", 5e-4, ident};
}
static nt net_forward(nt x, int train)
{
    static const float *pg, *pl;
    const int64_t P = nt_dim(x, 2), Q = P / 2;
    if (!pg) pg = grid_pos(5, P / 16, P / 16, P / 16), pl = grid_pos(5, Q / 16, Q / 16, Q / 16);
    if (!train) return vit(x, pg);
    const int s0 = NP.k;
    nt ps, sg = vit(x, pg), sgl = heads(sg, &ps);
    /* local crops: the 8 octants of the first 8 global crops */
    nt lo = nt_reshape(nt_slice(x, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){8, 1, P, P, P}), 8, (int64_t[]){8, 2, Q, 2, Q, 2, Q, 1});
    lo = nt_reshape(nt_permute(lo, (int[]){0, 1, 3, 5, 7, 2, 4, 6}), 5, (int64_t[]){64, 1, Q, Q, Q});
    const int s1 = NP.k;
    NP.k = s0;   /* the same student weights */
    nt sl = heads(vit(lo, pl), nullptr);
    NP.k = s1, NP.frozen = 1;
    nt tp, tgl = heads(vit(x, pg), &tp);
    NP.frozen = 0;
    nt_ema(s1 - s0, NP.p + s0, NP.p + s1, 0.994);   /* the teacher follows the student */
    /* DINO: every student crop against the teacher's global crop of its sample (both globals: the other one's) */
    nt tg2 = nt_reshape(nt_flip(nt_reshape(tgl, 3, (int64_t[]){8, 2, 65536}), 2), 2, (int64_t[]){16, 65536});
    nt l = dino_ce(sgl, tg2);
    nt tl = nt_reshape(nt_expand(nt_reshape(nt_slice(tgl, (int64_t[]){0, 0}, (int64_t[]){8, 65536}), 3, (int64_t[]){8, 1, 65536}),
                                 3, (int64_t[]){8, 8, 65536}), 2, (int64_t[]){64, 65536});
    l = nt_add(l, dino_ce(sl, tl));
    l = nt_add(l, dino_ce(ps, tp));   /* iBOT: per patch token */
    return l;
}
