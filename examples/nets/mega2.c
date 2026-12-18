/* mega2 (the 2.4 um prize model, mega docs/plan.md; the net: include/nt_mega2.h, lib/mega2.c): ufsm's hybrid GN U-Net at one
   input resolution, 6 levels 16 32 64 96 128 384, at P/32 (32^3 = 32768 tokens at P1024) 4 attention blocks of 8 heads of 48
   (QK-norm, axial 3D RoPE, SwiGLU 1024, zero-initialised outputs), 8 full-resolution head channels (MSE stand-in for the ink,
   recto, normal, phase heads' losses). Real: P512 B1 (5060 Ti / 5090), P1024 B1 (RTX 6000 Pro); inference in tiles.
   MEGA2_BLOCKS=n: bottleneck blocks (default 4); MEGA2_ZINIT=0: the zero-initialised projections drawn normal instead.
   MEGA2_LOSS=x: the stand-in's target made in the graph from the input (channel 0 > 0, every head channel), not an 8-channel
   f32 input (32 B/voxel at the forward's end, where mega's real targets are u8 or sparse): the step's memory without it. */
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
static nt m2loss1(nt y, nt x)
{
    const int64_t s[5] = {nt_dim(y, 0), nt_dim(y, 1), nt_dim(y, 2), nt_dim(y, 3), nt_dim(y, 4)};
    return nt_mse(nt_sigmoid(y), nt_expand(nt_cast(nt_gt(x, nt_const(0)), NT_F32), 5, s));
}
/* (under MEGA2_SLAB per slab of z planes - the slabs of the heads' concat, nt_slice of it their own: no full-resolution loss
   tensor or gradient whole - their means weighted by their planes) */
static nt m2loss(nt y, nt x)
{
    const int64_t D = nt_dim(y, 2), S = getenv("MEGA2_SLAB") ? atoi(getenv("MEGA2_SLAB")) : 0;
    if (S <= 0 || D <= S) return m2loss1(y, x);
    nt L = nullptr;
    for (int64_t a = 0; a < D; a += S) {
        const int64_t b = a + S < D ? a + S : D;
        nt ys = nt_slice(y, (int64_t[]){0, 0, a, 0, 0}, (int64_t[]){nt_dim(y, 0), nt_dim(y, 1), b, nt_dim(y, 3), nt_dim(y, 4)});
        nt xs = nt_slice(x, (int64_t[]){0, 0, a, 0, 0}, (int64_t[]){nt_dim(x, 0), nt_dim(x, 1), b, nt_dim(x, 3), nt_dim(x, 4)});
        nt l = nt_muls(m2loss1(ys, xs), (double)(b - a) / (double)D);
        L = L ? nt_add(L, l) : l;
    }
    return L;
}
static net_cfg net_main(void)
{
    const int64_t P = patch(256);
    const int lx = getenv("MEGA2_LOSS") && !strcmp(getenv("MEGA2_LOSS"), "x");
    return (net_cfg){5, {1, 1, P, P, P}, lx ? 3 : 1, "512^3 B1 (1024^3 on 96 GB)", 1e-3, lx ? m2loss : nullptr};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    nt_mega2_cfg c;
    /* mega2 as mega trains it (mega src/unet2.c, user 12-18): full resolution at width 32, CSCALE; set variables win (the
       library's own defaults stay 16 wide without CSCALE: lib/mega2_test.c's reference and parameter count) */
    setenv("MEGA2_WIDTHS", "32,32,64,96,128,384", 0), setenv("MEGA2_CSCALE", "1", 0);
    nt_mega2_defaults(&c);
    if (getenv("MEGA2_BLOCKS")) c.blocks = atoi(getenv("MEGA2_BLOCKS"));
    return nt_mega2_forward(&c, x, nullptr, m2par, nullptr);
}
