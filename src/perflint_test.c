/* NWC_PERFLINT: a known slower path produces its remark */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "jit.h"

static int have_gpu(void)
{
    int n = 0;
    return !cudaGetDeviceCount(&n) && n > 0;
}

/* a 65 -> 32 conv (winding's decoder: a 64-channel concat and one more) pads its input channels to 96 for the staging's
   32-channel chunks: a third of its multiply-adds on zeros. Its remark names the op and the fix */
static int test_perflint_conv_pad(void)
{
    if (!have_gpu()) return printf("  no GPU\n"), NWC_SKIP;
    nwc_perflint_set(1);
    nwc_lint_clear();
    setenv("NWC_GEMM", "bf16", 1);
    enum { C = 65, O = 32, S = 16 };
    static float x[C * S * S * S], w[O * C * 27], y[O * S * S * S];
    for (int i = 0; i < C * S * S * S; i++) x[i] = (float)sin(i * 0.37);
    for (int i = 0; i < O * C * 27; i++) w[i] = (float)cos(i * 0.11) / 16;
    nwc_set_backend(BK_GPU);
    nt W = nt_param("dec.conv.weight", 5, (int64_t[]){O, C, 3, 3, 3});
    nt_param_set(W, w);
    nt_step_begin();
    nt X = nt_input(NT_F32, 5, (int64_t[]){1, C, S, S, S}, x);
    nt_out(nt_relu(nt_conv(X, W, nullptr, (int[]){1, 1, 1}, nullptr, 1)), y);
    nt_step_end();
    const int n = nwc_lint_count("conv-pad");
    printf("  %d conv-pad remark(s), %d in all\n", n, nwc_lint_count(nullptr));
    nt_free_all();
    unsetenv("NWC_GEMM");
    nwc_set_backend(BK_CPU);
    nwc_perflint_set(0);
    return n >= 1 ? 0 : 1;
}
NWC_TEST(perflint_conv_pad);
