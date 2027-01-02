/* Random graphs against the reference, a fixed small set of them (gfuzz.c; `nwc fuzz -c` and scripts/gfuzz.sh run any number by hand).
   The conv-net-shaped ones on the 16-bit direct convs, NWC_GEMM=bf16, which the nets run on and whose epilogues have fusions of
   their own: no mode of testmodes.sh's defaults sets it. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nwc.h"
#include "jit.h"

static int fz_set(uint64_t seed, int n, int k, int cnet)
{
    char *g = getenv("NWC_GEMM") ? strdup(getenv("NWC_GEMM")) : nullptr;
    if (cnet) setenv("NWC_GEMM", "bf16", 1);
    nwc_jit_reset();
    const int bad = nwc_fuzz_here(seed, n, k, cnet ? 1 : 2, cnet);
    if (g) setenv("NWC_GEMM", g, 1), free(g);
    else unsetenv("NWC_GEMM");
    nwc_jit_reset();
    printf("  %d programs from seed %llu, %d differ from the reference\n", n, (unsigned long long)seed, bad);
    return bad != 0;
}
static int test_gfuzz_quick(void) { return fz_set(501, 12, 8, 0) | (nwc_backend() == BK_GPU ? fz_set(701, 6, 14, 1) : 0); }
NWC_TEST_F(gfuzz_quick, NWC_T_QUICK);
static int test_gfuzz_conv(void) { return nwc_backend() == BK_GPU ? fz_set(801, 40, 14, 1) : NWC_SKIP; }
NWC_TEST(gfuzz_conv);

/* 60 programs, 30 of them conv nets with their maps stored in bf16, under two plans each that have to give the same bytes (gfuzz.c) */
int nwc_fuzz_over(uint64_t seed, int n, int k, int grad, int cnet, int *how);
int nwc_fuzz_recompute(uint64_t seed, int n, int k, int grad, int cnet, int *how);
static int fz_pairs(int (*f)(uint64_t, int, int, int, int, int *), const char *what)
{
    if (nwc_backend() != BK_GPU) return NWC_SKIP;
    int how = 0, bad = f(1501, 30, 10, 2, 0, &how);
    const int plain = how;
    char *g = getenv("NWC_GEMM") ? strdup(getenv("NWC_GEMM")) : nullptr;
    setenv("NWC_GEMM", "bf16", 1), setenv("NWC_STORE_BF16", "0.000001", 1), nwc_jit_reset();
    bad += f(1701, 30, 14, 1, 1, &how);
    if (g) setenv("NWC_GEMM", g, 1), free(g);
    else unsetenv("NWC_GEMM");
    unsetenv("NWC_STORE_BF16"), nwc_jit_reset();
    printf("  60 programs, %d and %d %s, %d comparisons differ\n", plain, how - plain, what, bad);
    return bad || !plain || how == plain;
}
/* maps stored over the inputs they are made from (plan.c find_over), of any size: the same bytes as without */
static int test_gfuzz_over(void) { return fz_pairs(nwc_fuzz_over, "maps stored over an input"); }
NWC_TEST(gfuzz_over);
/* buffers computed again: the same bytes as with all memory */
static int test_gfuzz_recompute(void) { return fz_pairs(nwc_fuzz_recompute, "buffers computed again"); }
NWC_TEST(gfuzz_recompute);
