/* 8. dinovol (ufsm src/dinovol_net.c, inference in ufsm): CNN stem (conv3 1 -> 32 + channel LN + ReLU, BasicBlockD stages
   32 64 128 256 at strides 1 2 2 2, depths 1 2 2 1), 1^3 to 480, 8^3 patches + CLS + 4 registers, 10 EVA blocks (10 heads of
   48, axial RoPE, layer scale, SwiGLU 3456), final LN; FPN head: 1^3 -> 64, 2 x (2x trilinear up, grouped conv3 (8 groups) +
   GELU + 1^3), the point MLP 64 -> 384 -> 384 + shortcut, LN, readouts 64 + 32 (unit norm) at 1/2 resolution. MSE stand-in
   loss. Real: 192^3 tiles (13824 tokens). */
#define NET_NAME "dinovol"
#include "net.h"
#include "dinovol_enc.h"
static net_cfg net_main(void)
{
    const int64_t P = patch(128);
    return (net_cfg){5, {1, 1, P, P, P}, 1, "192^3 tiles (inference)", 1e-4};
}
static nt net_forward(nt x, int train)
{
    (void)train;
    static const int w[4] = {32, 64, 128, 256}, d[4] = {1, 2, 2, 1};
    nt sk[4];
    nt h = conv(dv_encoder(x, w, d, 0, 480, 10, 10, 3456, sk), 64, 1, 1, 1);
    for (int i = 0; i < 2; i++) {
        h = nt_upsample_linear(h, (int64_t[]){2 * nt_dim(h, 2), 2 * nt_dim(h, 3), 2 * nt_dim(h, 4)}, 0);
        h = conv(nt_gelu(convg(h, 64, (int[]){3, 3, 3}, nullptr, nullptr, 8, 1)), 64, 1, 1, 1);
    }
    nt m = nt_add(conv(nt_gelu(conv(h, 384, 1, 1, 1)), 384, 1, 1, 1), conv(h, 384, 1, 1, 0));
    m = conv(cln(m), 96, 1, 1, 1);
    const int64_t N = nt_dim(m, 0), D = nt_dim(m, 2);
    nt a = nt_slice(m, (int64_t[]){0, 0, 0, 0, 0}, (int64_t[]){N, 64, D, D, D});
    nt b = nt_slice(m, (int64_t[]){0, 64, 0, 0, 0}, (int64_t[]){N, 96, D, D, D});
    a = nt_mul(a, nt_rsqrt(nt_adds(nt_sum(nt_square(a), 2, 1), 1e-12)));
    b = nt_mul(b, nt_rsqrt(nt_adds(nt_sum(nt_square(b), 2, 1), 1e-12)));
    return nt_concat(2, (nt[]){a, b}, 1);
}
