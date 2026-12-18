/* 29. inkpaint (examples/inkpaint.h, examples/inkpaint.c): the 2.4 um ink inpainting velocity model, a 3D FiLM GN U-Net 32 64 128
   256 (2 residual blocks a level each way, convolutions only) on 12 input channels (x_t in the shell, the shell, the context,
   phase cos / sin, surface distance, normal, ink known / probability, papyrus occupancy). t 0.5, style 1. MSE stand-in loss.
   Real: 4 x 64^3 crops at 2.4 um (train), 1 x 64^3 to 128^3 a velocity (sampling, 8-16 steps). */
#define NET_NAME "inkpaint"
#include "net.h"
#include "../inkpaint.h"
static nt npar(int rank, const int64_t *sh, double init, const char *name)
{
    (void)name;
    return init > 0 ? par(rank, sh, I_NORM, init) : init < 0 ? par(rank, sh, I_ONE, 0) : par(rank, sh, I_ZERO, 0);
}
static net_cfg net_main(void)
{
    const int64_t P = patch(64);
    return (net_cfg){5, {4, IP_CIN, P, P, P}, 1, "4 x 64^3 at 2.4 um (train)", 2e-4};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    const int64_t N = nt_dim(x, 0);
    static float *four, *sty;
    if (!four) {
        four = malloc(sizeof(float) * 256 * (size_t)N), sty = calloc((size_t)N * 32, sizeof(float));
        for (int64_t i = 0; i < N; i++) ip_four(0.5, four + 256 * i), sty[32 * i + 1] = 1;
    }
    return ip_net(npar, x, nt_input(NT_F32, 2, (int64_t[]){N, 256}, four), nt_input(NT_F32, 2, (int64_t[]){N, 32}, sty));
}
