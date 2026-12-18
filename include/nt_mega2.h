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
/* low-precision knobs (all off by default: the parameters and the graph as before), each also from the environment
   (nt_mega2_defaults): MEGA2_WIDTHS=16,32,..: the levels' widths (their count the levels; the last's width / MEGA2_HEADS a multiple of 6: RoPE); MEGA2_WS=1: weight standardisation of
   every conv3 (each output channel's weights to mean 0, variance 1 over its fan-in; not the head); MEGA2_CSCALE=1: a learned
   per-channel scale after each conv3's SiLU, the tensor the next conv reads (pre.L.s<k> [C], init 1: channel magnitudes even
   within an MX block); MEGA2_CLIP=a: SiLU clipped above at a; MEGA2_PACT=1: that bound learned (pre.L.a<k> [1], init 1, times a, 6 if
   unset); MEGA2_PRENORM=1: a GroupNorm (affine) on the upsampled path and on the skip before each decoder concat
   (dec.L.nu.{g,b} dec.L.ns.{g,b}); MEGA2_Q4=1: each conv3 block's output (levels <= MEGA2_Q4_LV, default all) through
   an emulated MX e2m1 store of its channels (blocks of 32, 16 at 16 channels; nearest; straight-through gradient), =2 rotated
   by a random-sign block Hadamard before and back after (the numerics of a Hadamard fp4 store, run on an 8-bit base: q3).
   The head conv stays linear */
typedef struct {
    int levels, w[8], blocks, heads, out;
    int64_t mlp;
    double rope_base;
    int ws, cscale, pact, prenorm, q4, q4lv;
    double clip;
    int slab;   /* MEGA2_SLAB: level 0's decoder and head per z-slab of this many planes (lib/mega2.c dec0_slab; 0: whole) */
    int addjoin;   /* MEGA2_ADDJOIN=1: level 0's decoder join additive - level 1's output 1x1-projected to w[0] channels (at its own
                      resolution), upsampled, plus the skip - not a concat of the two (lib/mega2.c proj0) */
    int slabenc;   /* MEGA2_SLAB_ENC (1 by default): level 0's encoder convs per z-slab too (enc0_slab) */
} nt_mega2_cfg;
typedef struct {
    nt heads;    /* [N][out][P^3] */
    nt tok;      /* [N][T][w[last]]: the last block's tokens (distillation) */
    nt f0;       /* [N][w[0]][P^3]: level 0's decoder features before the head */
    nt lv[8];    /* the decoder's output at each level (lv[last]: the bottleneck's) */
    nt down1;    /* level 1's input: its down conv's output */
} nt_mega2_out;
void nt_mega2_defaults(nt_mega2_cfg *c);   /* 6 levels 16 32 64 96 128 384, 4 blocks of 8 heads, mlp 1024, 8 outputs; then MEGA2_* */
nt nt_mega2_forward(const nt_mega2_cfg *c, nt x, nt_mega2_out *o, nt_mega2_par par, void *ctx);   /* x [N][Cin][P^3], P % 2^(levels-1) == 0 */
