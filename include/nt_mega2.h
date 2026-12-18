/* mega2 (mega docs/plan.md, the 2.4 um prize model) as a library: ufsm's hybrid GN U-Net at one input resolution.
   Level l of `levels` (default 6): two conv3 (bias) + GroupNorm(8) + SiLU at width w[l]; between levels a stride-2 conv3 + GN +
   SiLU; at the last level `blocks` pre-LN attention blocks (nt_attn_block: QK-norm, axial 3D RoPE in voxel units, SwiGLU of
   mlp, heads of width w[last] / heads; the attention and MLP output projections zero-initialised: each block starts as the
   identity); decoder levels last-1 .. 0: trilinear 2x up + the skip + two conv3 + GN + SiLU at w[l]; a 1^3 head to `out`
   channels at full resolution. The caller owns the parameters: each is asked for by name through par (made, loaded or
   looked up there), in a fixed order. The memory modes (stored formats, recompute, offload) stay the lowering's (env).

   Names: enc.L.c1.w enc.L.c1.b enc.L.n1.g enc.L.n1.b enc.L.c2.* enc.L.n2.*  down.L.c0.{w,b} down.L.n0.{g,b} (L the level it makes)
          bott.B.{ln1g ln1b wqkv bqkv qg kg wo bo ln2g ln2b w1 b1 w2 b2}  dec.L.{c1,n1,c2,n2}.*  head.w head.b */
#pragma once
#include "nt.h"

enum { NT_M2_ZERO, NT_M2_ONE, NT_M2_HE, NT_M2_NORMAL };   /* init: a = fan-in (HE) or std (NORMAL) */
typedef nt (*nt_mega2_par)(void *ctx, const char *name, int rank, const int64_t *shape, int init, double a);
typedef struct {
    int levels, w[8], blocks, heads, out;
    int64_t mlp;
    double rope_base;
} nt_mega2_cfg;
typedef struct {
    nt heads;    /* [N][out][P^3] */
    nt tok;      /* [N][T][w[last]]: the last block's tokens (distillation) */
    nt f0;       /* [N][w[0]][P^3]: level 0's decoder features before the head */
    nt lv[8];    /* the decoder's output at each level (lv[last]: the bottleneck's) */
} nt_mega2_out;
void nt_mega2_defaults(nt_mega2_cfg *c);   /* 6 levels 16 32 64 96 128 384, 4 blocks of 8 heads, mlp 1024, 8 outputs */
nt nt_mega2_forward(const nt_mega2_cfg *c, nt x, nt_mega2_out *o, nt_mega2_par par, void *ctx);   /* x [N][Cin][P^3], P % 2^(levels-1) == 0 */
