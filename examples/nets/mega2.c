/* mega2 (the 2.4 um prize model, mega docs/plan.md; the net: include/nt_mega2.h, lib/mega2.c): ufsm's hybrid GN U-Net at one
   input resolution, 6 levels 16 32 64 96 128 384, at P/32 (32^3 = 32768 tokens at P1024) 4 attention blocks of 8 heads of 48
   (QK-norm, axial 3D RoPE, SwiGLU 1024, zero-initialised outputs), 8 full-resolution head channels (MSE stand-in for the ink,
   recto, normal, phase heads' losses). Real: P512 B1 (5060 Ti / 5090), P1024 B1 (RTX 6000 Pro); inference in tiles.
   MEGA2_BLOCKS=n: bottleneck blocks (default 4); MEGA2_ZINIT=0: the zero-initialised projections drawn normal instead. */
#define NET_NAME "mega2"
#include "net.h"
#include "nt_mega2.h"
static nt m2par(void *ctx, const char *name, int rank, const int64_t *shape, int init, double a)
{
    (void)ctx, (void)name;
    static int zi = -1;
    if (zi < 0) zi = !(getenv("MEGA2_ZINIT") && !strcmp(getenv("MEGA2_ZINIT"), "0"));
    if (init == NT_M2_ZERO && rank == 2 && !zi) return par(rank, shape, I_NORM, 0.02);
    return par(rank, shape, init == NT_M2_ZERO ? I_ZERO : init == NT_M2_ONE ? I_ONE : init == NT_M2_HE ? I_HE : I_NORM, a);
}
static net_cfg net_main(void)
{
    const int64_t P = patch(256);
    return (net_cfg){5, {1, 1, P, P, P}, 1, "512^3 B1 (1024^3 on 96 GB)", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    nt_mega2_cfg c;
    nt_mega2_defaults(&c);
    if (getenv("MEGA2_BLOCKS")) c.blocks = atoi(getenv("MEGA2_BLOCKS"));
    return nt_mega2_forward(&c, x, nullptr, m2par, nullptr);
}
