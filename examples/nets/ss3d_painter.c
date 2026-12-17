/* 28. ss3d_painter (huggingface.co/vincentl065/ss3d-painter; examples/ss3d_painter.h, examples/ss3d_paint.c runs the real
   weights): the SS3D painter's denoiser D(x; sigma), an EDM 2D U-Net (64 128 192 256 256, 2 FiLM GN Blocks a level, self-attention
   at the two coarsest levels and the middle) inflated by 27 Z couplings (conv (3, 1) along the slices). 42.9M parameters.
   One volume of 16 slices of 96^2 here (x and its 4 conditioning channels); sigma 1, style 1. MSE stand-in loss.
   Real: 4 volumes x 32 slices of 96^2 a network evaluation (sampling: 47 evaluations a block, 24 Heun steps); train 4 x 32 x 96^2. */
#define NET_NAME "ss3d_painter"
#include "net.h"
#include "../ss3d_painter.h"
static nt npar(int rank, const int64_t *sh, double init, const char *name)
{
    (void)name;
    return init > 0 ? par(rank, sh, I_NORM, init) : init < 0 ? par(rank, sh, I_ONE, 0) : par(rank, sh, I_ZERO, 0);
}
static net_cfg net_main(void)
{
    const int64_t P = patch(96);
    return (net_cfg){4, {16, 5, P, P}, 1, "4 x 32 slices of 96^2 (train and sampling)", 2e-4};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    const int64_t BZ = nt_dim(x, 0), H = nt_dim(x, 2), W = nt_dim(x, 3);
    static float *four, *sty, *axe, *s4;
    if (!four) {
        four = malloc(sizeof(float) * 256 * (size_t)BZ), sty = calloc((size_t)BZ * 11, sizeof(float)), axe = calloc((size_t)BZ * 3, sizeof(float));
        s4 = malloc(sizeof(float) * 4 * (size_t)BZ);
        for (int64_t i = 0; i < BZ; i++) ss3d_four(1.0, four + 256 * i), ss3d_precond(1.0, s4 + 4 * i), sty[11 * i + 1] = 1, axe[3 * i] = 1;
    }
    nt xs = nt_slice(x, (int64_t[]){0, 0, 0, 0}, (int64_t[]){BZ, 1, H, W});
    nt cond = nt_slice(x, (int64_t[]){0, 1, 0, 0}, (int64_t[]){BZ, 5, H, W});
    return ss3d_denoise(npar, (int)BZ, xs, cond, nt_input(NT_F32, 2, (int64_t[]){BZ, 4}, s4), nt_input(NT_F32, 2, (int64_t[]){BZ, 256}, four),
                        nt_input(NT_F32, 2, (int64_t[]){BZ, 11}, sty), nt_input(NT_F32, 2, (int64_t[]){BZ, 3}, axe));
}
