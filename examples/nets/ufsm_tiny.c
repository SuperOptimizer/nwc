/* ufsm's DESIGN.md model (usrm2's tiny U-Net): 4 levels, widths 16 32 64 80, two conv3 + GN(8) + SiLU a level, stride-2 down,
   trilinear up + concat, 1^3 head; 4 inputs, 1 recto logit, BCE. ufsm's reference point: 96^3 B2 (DESIGN.md performance
   notes: PyTorch + cuDNN bf16 96.6 ms, ufsm bf16 ~62 ms, fp8 31-36 ms a step, RTX 5060 Ti). */
#define NET_NAME "ufsm_tiny"
#include "net.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(96);
    return (net_cfg){5, {2, 4, P, P, P}, 0, "96^3 B2", 1e-3};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[4] = {16, 32, 64, 80};
    return gn_unet(x, 4, w, nullptr, 1, nullptr);
}
