/* NWC_PERFLINT: a known slower path produces its remark */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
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

/* mcuda's launch profile joined to the remarks: a 20 ms kernel at occupancy 0.167 (250 registers x 128 threads, winding's
   attention backward on a PRO 4000) gets an occupancy-low remark; a fast one, or one at full occupancy, none */
static int test_perflint_prof_join(void)
{
    const char *td = getenv("TMPDIR") && *getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    char pf[512], rf[512], line[2048];
    snprintf(pf, sizeof pf, "%s/nwc-pj-%d.prof", td, (int)getpid()), snprintf(rf, sizeof rf, "%s/nwc-pj-%d.remarks", td, (int)getpid());
    FILE *f = fopen(pf, "w");
    if (!f) return 1;
    fputs("# device NVIDIA RTX PRO 4000 Blackwell, 70 multiprocessors\n"
          "#mcuda-prof v1\tkernel\tlaunches\ttotal_ms\tmin_us\tgrid\tblock\tregs\tsmem_static\tsmem_dyn\tocc_theory\tocc_achieved\tbytes\tsass\n"
          "mcuda-prof\tq96ea8156283cba69\t96\t3.8133\t23.26\t6483x1x1\t256x1x1\t36\t0\t0\t1.000\t-\t-\town\n"
          "mcuda-prof\tqa210a0e6697bb795\t30\t701.5478\t20664.74\t4340x1x1\t128x1x1\t250\t0\t29184\t0.167\t-\t-\town\n"
          "mcuda-prof\tq0000000000000001_p\t4\t0.4\t90\t10x1x1\t128x1x1\t250\t0\t0\t0.167\t-\t-\town\n", f);
    fclose(f);
    remove(rf);
    nwc_prof_join(pf, rf);
    int n = 0, ok = 0;
    if ((f = fopen(rf, "r"))) {
        while (fgets(line, sizeof line, f))
            if (strstr(line, "occupancy-low")) n++, ok |= strstr(line, "\tqa210a0e6697bb795\t") && strstr(line, "250 registers x 128 threads") != nullptr;
        fclose(f);
    }
    remove(pf), remove(rf);
    printf("  %d occupancy-low remark(s)\n", n);
    return n == 1 && ok ? 0 : 1;
}
NWC_TEST_F(perflint_prof_join, NWC_T_QUICK | NWC_T_PLAIN);
