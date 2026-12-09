/* nwc: the command line. `nwc test [name...]` runs the registered tests. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "nwc.h"
#include "jit.h"
#include "../third_party/ultra/fp.h"
#include "net.h"

int nwc_net_child(int argc, char **argv);   /* net_test.c: a worker of the multi-node tests */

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
        const double t0 = nwc_wall();
        const int r = t[i].fn();
        nt_free_all();
        printf("  (%.2f s)\n", nwc_wall() - t0);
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
    if (argc >= 3 && !strcmp(argv[1], "coord")) return nwc_coord_main(argv[2], argc > 3 ? argv[3] : nullptr);
    if (argc >= 2 && !strcmp(argv[1], "jobs")) return nwc_jobs_main(argc - 2, argv + 2);
    if (argc >= 2 && !strcmp(argv[1], "work")) return nwc_work_main(argc - 2, argv + 2);
    if (argc >= 2 && !strcmp(argv[1], "net-child")) return nwc_net_child(argc - 2, argv + 2);
    if (argc >= 2 && !strcmp(argv[1], "launch")) {   /* scripts/launch.sh next to build/ */
        char exe[1024], sc[1100];
        const ssize_t l = readlink("/proc/self/exe", exe, sizeof exe - 1);
        if (l <= 0) return 1;
        exe[l] = 0;
        *strrchr(exe, '/') = 0;
        snprintf(sc, sizeof sc, "%s/../scripts/launch.sh", exe);
        char **av = calloc((size_t)argc + 2, sizeof *av);
        av[0] = "bash", av[1] = sc;
        for (int i = 2; i < argc; i++) av[i] = argv[i];
        execv("/bin/bash", av);
        perror("nwc launch: bash");
        return 1;
    }
    if (argc >= 2 && !strcmp(argv[1], "rulegen")) return nwc_rulegen(argc - 2, argv + 2);
    fprintf(stderr, "usage: nwc test [name...]\n"
                    "       nwc rulegen [k] [out]                     generate + verify graphopt rules\n"
                    "       nwc coord HOST:PORT [STATE_DIR]          the multi-node coordinator\n"
                    "       nwc jobs HOST:PORT add CMD... | list      the coordinator's job queue\n"
                    "       nwc work HOST:PORT                        run queued jobs\n"
                    "       nwc launch [options] WORKER... -- COMMAND  start a multi-node run (scripts/launch.sh)\n");
    return 2;
}
