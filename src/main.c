/* nwc: the command line. `nwc test [name...]` runs the registered tests. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nwc.h"
#include "../third_party/ultra/fp.h"

extern const nwc_test __start_nwc_tests[], __stop_nwc_tests[];

static int cmp_test(const void *a, const void *b) { return strcmp(((const nwc_test *)a)->name, ((const nwc_test *)b)->name); }

static int run_tests(int argc, char **argv)
{
    const size_t n = (size_t)(__stop_nwc_tests - __start_nwc_tests);
    nwc_test t[n ? n : 1];
    memcpy(t, __start_nwc_tests, n * sizeof *t);
    qsort(t, n, sizeof *t, cmp_test);
    int fail = 0, ran = 0, skip = 0;
    for (size_t i = 0; i < n; i++) {
        int want = argc == 0;
        for (int k = 0; k < argc; k++) want |= !strcmp(argv[k], t[i].name);
        if (!want) continue;
        printf("%s\n", t[i].name);
        fflush(stdout);
        const int r = t[i].fn();
        nt_free_all();
        ran++;
        if (r == NWC_SKIP) skip++, printf("  SKIP\n");
        else if (r) fail++, printf("  FAIL\n");
    }
    printf("%d tests: %d passed, %d failed, %d skipped\n", ran, ran - fail - skip, fail, skip);
    return fail ? 1 : ran && skip == ran ? 3 : 0;
}

int main(int argc, char **argv)
{
    fp_flush_denormals();
    if (argc >= 2 && !strcmp(argv[1], "test")) return run_tests(argc - 2, argv + 2);
    if (argc >= 2 && !strcmp(argv[1], "rulegen")) return nwc_rulegen(argc - 2, argv + 2);
    fprintf(stderr, "usage: nwc test [name...] | nwc rulegen [k] [out]\n");
    return 2;
}
