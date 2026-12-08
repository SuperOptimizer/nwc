/* 24. Kaggle surfaces (dinovol/evals/kaggle_surfaces): the frozen DinoVol encoder with the 'deeper' embedding (CNN stages
   32 64 128 256 at strides 1 2 2 2 as full- to 1/8-resolution skips, k = s = 2 conv to the 864-wide ViT-24, 16 heads of 54,
   12^3 tokens at 192^3) and a trainable nnU-Net decoder: per stage convT k2 s2 -> concat skip -> 2 x (conv3 IN LeakyReLU),
   widths 256 128 64 32, head 32 -> 2 (CE). Only the decoder trains. Real: 192^3 B2; B1 here. */
#define NET_NAME "kaggle_surf"
#include "net.h"
#include "dinovol_enc.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(192);
    return (net_cfg){5, {1, 1, P, P, P}, 2, "192^3 B2", 1e-4};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[4] = {32, 64, 128, 256}, d[4] = {1, 2, 2, 1};
    nt sk[4];
    NP.frozen = 1;
    nt h = dv_encoder(x, w, d, 1, 864, 24, 16, 2304, sk);
    NP.frozen = 0;
    for (int s = 3; s >= 0; s--) h = cbl(cbl(nt_concat(2, (nt[]){convT2(h, w[s], 1), sk[s]}, 1), w[s]), w[s]);
    return conv(h, 2, 1, 1, 1);
}
