/* nwc: the command line. `nwc test [name...]` runs the registered tests. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dirent.h>
#include <dlfcn.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/file.h>
#include <fcntl.h>
#include "nwc.h"
#include "jit.h"
#include "../third_party/ultra/fp.h"
#include "net.h"
#include <cuda_runtime.h>

int nwc_net_child(int argc, char **argv);
const char *mcuda_backend(void);   /* net_test.c: a worker of the multi-node tests */

/* room for a big test: host bytes of its own and card bytes of arena? 1, or 0 with a line that says what is short. A card's
   memory is promised by Windows a second time as the host's (measured: 9 GB on the card take 9 GB from a limit on the
   process), and mcuda's CPU run time has it there altogether: there the two count together. Windows is asked by promising
   it all once, which a limit on the process (a job's) refuses too: malloc says yes to everything and the first touch of a
   page that cannot be had ends the process. Elsewhere by MemAvailable. A dry run: always (its kernels are to be compiled) */
int nwc_test_room(int64_t host, int64_t card)
{
    if (getenv("MCUDA_DRY") && strcmp(getenv("MCUDA_DRY"), "0")) return 1;
    const int64_t over = 500 << 20;   /* (the context, the program, staging) */
    const int emu = strcmp(mcuda_backend(), "gpu") != 0;
    size_t fr = 0, tot = 0;
    if (!emu && cudaMemGetInfo(&fr, &tot) == cudaSuccess && (int64_t)fr < card + over)
        return printf("  not run: needs %.1f GB free on the card, %.1f of %.1f are\n", (double)(card + over) * 1e-9, (double)fr * 1e-9, (double)tot * 1e-9), 0;
    void *k = dlopen("kernel32.dll", RTLD_NOW);
    const int64_t need = host + over + (k || emu ? card : 0);
    int ok = 1;
    if (k) {
        typedef long (*fn)(...);
        const fn get = (fn)dlsym(k, "VirtualAlloc"), put = (fn)dlsym(k, "VirtualFree");
        const long p = get && put ? get(0L, (long)need, 0x3000L /* reserve, commit */, 4L /* read, write */) : 1;
        ok = p != 0;
        if (p > 1) put(p, 0L, 0x8000L);
        dlclose(k);
    } else {
        FILE *f = fopen("/proc/meminfo", "r");
        char ln[256];
        long long kb;
        while (f && fgets(ln, sizeof ln, f))
            if (sscanf(ln, "MemAvailable: %lld kB", &kb) == 1) ok = kb * 1024 >= need;
        if (f) fclose(f);
    }
    if (!ok) printf("  not run: needs %.1f GB of memory%s, more than this process can have\n", (double)need * 1e-9, k || emu ? " (the card's counted in)" : "");
    return ok;
}

extern const nwc_test __start_nwc_tests[], __stop_nwc_tests[];

static int cmp_test(const void *a, const void *b) { return strcmp(((const nwc_test *)a)->name, ((const nwc_test *)b)->name); }

/* `nwc test [-j N] [--quick] [--area conv,mx] [--list] [name...]` (areas: the test files, src/conv_test.c is conv): each test a process of its own (forked; its own process group, TMPDIR and deadline),
   up to N at once (default: the cores on the CPU, 4 on the GPU; NWC_TEST_J), its output kept and printed whole, in name
   order. NWC_T_SOLO tests run with nothing beside them. Tests not flagged NWC_T_TUNE run with NWC_TUNE=0 and NWC_SEARCH=0
   unless those are set. NWC_TEST_TIMEOUT (s, default 1200) is each test's deadline. -j 1 shows the output as it comes;
   NWC_TEST_FORK=0 runs the tests in this process, one after another (a debugger). At the end: the slowest tests and where
   the time went (nwc_jt: mcc, the precompile workers' ptxas, tuning, the schedule search, first runs). Each test's wall time
   is kept in <cache>/test-times, and the longest start first the next time. */
typedef struct { int done, rc, sig; double wall; nwc_jt_t jt; } tres;
typedef struct { const nwc_test *t; double hist, t0; pid_t pid; int out, solo, fin, tries; char tmp[600]; } trun;
enum { TRANSIENT = 75 };   /* a child's exit: the GPU probe failed, not for want of a device (the test is run again) */

static void rmtree(const char *d)
{
    DIR *D = opendir(d);
    if (D) {
        struct dirent *e;
        char p[1200];
        while ((e = readdir(D)))
            if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) {
                snprintf(p, sizeof p, "%s/%s", d, e->d_name);
                struct stat st;
                if (!lstat(p, &st) && S_ISDIR(st.st_mode)) rmtree(p);
                else unlink(p);
            }
        closedir(D);
    }
    rmdir(d);
}
static volatile sig_atomic_t stop;
static void on_int(int s) { (void)s, stop = 1; }

static void print_out(trun *r, const tres *x, int stream)
{
    if (!stream) {
        printf("%s\n", r->t->name);
        fflush(stdout);
        if (r->out >= 0) {
            char b[65536];
            ssize_t k;
            lseek(r->out, 0, SEEK_SET);
            while ((k = read(r->out, b, sizeof b)) > 0) fwrite(b, 1, (size_t)k, stdout);
        }
    }
    if (r->out >= 0) close(r->out), r->out = -1;
    printf("  (%.2f s)\n", x->wall);
    if (!x->done) {
        if (x->sig == -1) printf("  TIMEOUT\n");
        else if (x->sig) printf("  CRASH (signal %d)\n", x->sig);
        printf("  FAIL\n");
    } else if (x->rc == NWC_SKIP) printf("  SKIP\n");
    else if (x->rc) printf("  FAIL\n");
    fflush(stdout);
}

static void start(trun *r, tres *x, int jobs, int gpu, int stream, const char *td)
{
    snprintf(r->tmp, sizeof r->tmp, "%s/nwc-test-%s-XXXXXX", td, r->t->name);
    if (!mkdtemp(r->tmp)) r->tmp[0] = 0;
    if (stream) printf("%s\n", r->t->name);
    else {
        char op[700];
        snprintf(op, sizeof op, "%s/nwc-test-out-XXXXXX", td);
        if ((r->out = mkstemp(op)) >= 0) unlink(op);
    }
    fflush(stdout), fflush(stderr);
    r->t0 = nwc_wall();
    const pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        prctl(PR_SET_PDEATHSIG, SIGKILL);   /* (the runner gone: so is the test) */
        signal(SIGINT, SIG_DFL), signal(SIGTERM, SIG_DFL);
        if (r->tmp[0]) setenv("TMPDIR", r->tmp, 1);
        setenv("NWC_PREC", "f32", 0);   /* (the tests' tolerances are f32's unless a mode says otherwise: not NWC_PREC auto) */
        if (r->t->flags & NWC_T_PLAIN && !getenv("NWC_TEST_NOPLAIN"))   /* (NWC_TEST_NOPLAIN: in the mode anyway) */
            unsetenv("NWC_ACT"), unsetenv("NWC_ACT_SR"), unsetenv("NWC_ACT_AT"), unsetenv("NWC_GEMM"), setenv("NWC_PREC", "f32", 1);
        if (!(r->t->flags & NWC_T_TUNE))   /* (no precompile workers either, whatever NWC_JIT_PROCS says (NWC_TEST_JIT_PROCS does): the kernels a test launches compile faster at their first launch than all of a module's by the workers, 45 vs 84 s cold on mx + attn_fused at -j 4) */
            setenv("NWC_TUNE", "0", 0), setenv("NWC_SEARCH", "0", 0), setenv("NWC_JIT_PROCS", getenv("NWC_TEST_JIT_PROCS") ? getenv("NWC_TEST_JIT_PROCS") : "0", 1);
        if (r->out >= 0) dup2(r->out, 1), dup2(r->out, 2), close(r->out);
        setvbuf(stdout, nullptr, _IONBF, 0);
        if (gpu) {   /* the GPU probe: no device is the test's to report (a skip); any other failure is transient (4 suites at
                        once on a busy GPU: its context not created, out of memory; mcuda keeps the error for the process) */
            int nd = 0;
            const cudaError_t e = cudaGetDeviceCount(&nd);
            if (e && e != cudaErrorNoDevice && e != cudaErrorInsufficientDriver) {
                fprintf(stderr, "nwc test: %s: the GPU probe failed: CUDA error %d (%s)\n", r->t->name, (int)e, cudaGetErrorString(e));
                _exit(TRANSIENT);
            }
            /* (without MCUDA_BACKEND=gpu, mcuda falls back to its CPU run time, silently, when the driver's context fails: the
               tests that need the GPU then skipped with "no GPU", the rest ran on the emulator; a pod's go suite, norm_repeat) */
            if (!e && nd > 0 && strcmp(mcuda_backend(), "gpu") && !(getenv("MCUDA_BACKEND") && !strcmp(getenv("MCUDA_BACKEND"), "cpu"))) {
                fprintf(stderr, "nwc test: %s: the GPU probe: mcuda chose its CPU run time (the driver failed)\n", r->t->name);
                _exit(TRANSIENT);
            }
        }
        /* (one big test at a time on a GPU, whichever run it is in: held until this process exits; not in a dry run, MCUDA_DRY:
           nothing on the GPU - the gate queue's precheck runs 4 suites' big tests at once) */
        if ((r->t->flags & NWC_T_BIG) && !(getenv("MCUDA_DRY") && strcmp(getenv("MCUDA_DRY"), "0"))) {
            const char *v = getenv("CUDA_VISIBLE_DEVICES");
            char lp[160];
            snprintf(lp, sizeof lp, "/tmp/nwc-bigtest-%.100s.lock", v && *v ? v : "all");
            for (char *c = lp + 16; *c; c++)
                if (*c == '/' || *c == ',') *c = '_';
            const int fd = open(lp, O_RDWR | O_CREAT, 0666);
            if (fd >= 0) flock(fd, LOCK_EX);
        }
        const double t0 = nwc_wall();
        const int rc = r->t->fn();
        nt_free_all();
        x->wall = nwc_wall() - t0, x->jt = nwc_jt, x->rc = rc, x->done = 1;
        exit(rc == 0 ? 0 : rc == NWC_SKIP ? NWC_SKIP : 1);
    }
    if (pid < 0) perror("nwc test: fork");
    else setpgid(pid, pid);
    r->pid = pid > 0 ? pid : 0, r->fin = pid < 0;
}

/* a test's area: its file's name less _test.c ("src/conv_test.c": conv) */
static const char *area_of(const char *file, char *a, size_t n)
{
    const char *b = strrchr(file, '/');
    snprintf(a, n, "%s", b ? b + 1 : file);
    char *e = strstr(a, "_test.c");
    if (e) *e = 0;
    return a;
}
static int name_in(const char *list, const char *name)   /* list: "a,b" */
{
    const size_t l = strlen(name);
    for (const char *p = list; *p;) {
        const char *c = strchr(p, ',');
        const size_t m = c ? (size_t)(c - p) : strlen(p);
        if (m == l && !strncmp(p, name, l)) return 1;
        p += m + !!c;
    }
    return 0;
}
static int area_in(const char *areas, const char *file)   /* areas: "conv,mx" */
{
    char a[64];
    area_of(file, a, sizeof a);
    const size_t l = strlen(a);
    for (const char *p = areas; *p;) {
        const char *c = strchr(p, ',');
        const size_t m = c ? (size_t)(c - p) : strlen(p);
        if (m == l && !strncmp(p, a, l)) return 1;
        p += m + !!c;
    }
    return 0;
}

static int run_tests(int argc, char **argv)
{
    const size_t n = (size_t)(__stop_nwc_tests - __start_nwc_tests);
    /* (own SASS under PX_FAST weighs its two scheduler orders, a second selection and allocation per kernel: tests want
       the code right, not fastest - each kernel made once, as before microc's pick under PX_FAST; mcuda keys it apart) */
    setenv("PX_FAST_NOPICK", "1", 0);
    nwc_test t[n ? n : 1];
    memcpy(t, __start_nwc_tests, n * sizeof *t);
    qsort(t, n, sizeof *t, cmp_test);
    const char *bk = getenv("MCUDA_BACKEND"), *nb = getenv("NWC_BACKEND");
    const char *rg = getenv("NWC_TEST_REQUIRE_GPU");   /* (set: a GPU machine, whatever the backend variables say) */
    /* (a GPU by its device nodes (Windows: the driver's DLL), not by mcuda: the forked tests open the driver, this process must not) */
    const int gpu = (bk && !strcmp(bk, "gpu")) || (nb && !strcmp(nb, "gpu")) || (rg && strcmp(rg, "0")) ||
                    (!(bk && !strcmp(bk, "cpu")) && !(nb && *nb) && (!access("/dev/nvidiactl", F_OK) || !access("/dev/dxg", F_OK) || !access("C:/Windows/System32/nvcuda.dll", F_OK)));
    int jobs = getenv("NWC_TEST_J") ? atoi(getenv("NWC_TEST_J")) : 0, quick = 0, nn = 0;
    char *names[argc + 1];
    const char *areas = nullptr;
    int list = 0;
    for (int k = 0; k < argc; k++) {
        if (!strcmp(argv[k], "--quick")) quick = 1;
        else if (!strcmp(argv[k], "--list")) list = 1;
        else if (!strcmp(argv[k], "--area") && k + 1 < argc) areas = argv[++k];
        else if (!strncmp(argv[k], "--area=", 7)) areas = argv[k] + 7;
        else if (!strncmp(argv[k], "-j", 2)) jobs = atoi(argv[k][2] ? argv[k] + 2 : k + 1 < argc ? argv[++k] : "0");
        else names[nn++] = argv[k];
    }
    if (jobs <= 0) jobs = gpu ? 4 : nwc_cpus();
    const int forked = !getenv("NWC_TEST_FORK") || strcmp(getenv("NWC_TEST_FORK"), "0");
    const double tmo = getenv("NWC_TEST_TIMEOUT") ? atof(getenv("NWC_TEST_TIMEOUT")) : 1200;
    trun *R = calloc(n ? n : 1, sizeof *R);
    int nr = 0, nplain = 0;
    for (size_t i = 0; i < n; i++) {
        int want = nn == 0 && (!quick || t[i].flags & NWC_T_QUICK) && (!areas || area_in(areas, t[i].file));
        for (int k = 0; k < nn; k++) want |= !strcmp(names[k], t[i].name);
        /* NWC_TEST_NOPLAINS=1: the NWC_T_PLAIN tests left out unless named (a gate's fp8 / mx4 suites: those tests run with
           NWC_ACT* and NWC_GEMM unset, the same as in its def suite; a third of a mode's time) */
        if (want && nn == 0 && t[i].flags & NWC_T_PLAIN && getenv("NWC_TEST_NOPLAINS") && strcmp(getenv("NWC_TEST_NOPLAINS"), "0")) want = 0, nplain++;
        /* NWC_TEST_SKIP=a,b: those left out unless named (the gate queue's dry precheck: lift_wide_gpu's 10 GB of host work for
           two kernels, alone - 977 of a dry def suite's 1121 s) */
        if (want && nn == 0 && getenv("NWC_TEST_SKIP") && name_in(getenv("NWC_TEST_SKIP"), t[i].name)) want = 0;
        if (want) R[nr].t = &t[i], R[nr].out = -1, R[nr].solo = !!(t[i].flags & NWC_T_SOLO), nr++;
    }
    if (nplain) printf("(%d plain tests left out: NWC_TEST_NOPLAINS)\n", nplain);
    for (int k = 0; k < nn; k++) {
        int found = 0;
        for (size_t i = 0; i < n && !found; i++) found = !strcmp(names[k], t[i].name);
        if (!found) return fprintf(stderr, "nwc test: no test named %s\n", names[k]), 2;
    }
    if (list) {
        for (int i = 0; i < nr; i++) {
            char a[64];
            printf("%-24s %-8s%s%s%s%s%s%s\n", R[i].t->name, area_of(R[i].t->file, a, sizeof a), R[i].t->flags & NWC_T_QUICK ? " quick" : "",
                   R[i].t->flags & NWC_T_SOLO ? " solo" : "", R[i].t->flags & NWC_T_TUNE ? " tune" : "", R[i].t->flags & NWC_T_PLAIN ? " plain" : "", R[i].t->flags & NWC_T_HW ? " hw" : "", R[i].t->flags & NWC_T_BIG ? " big" : "");
        }
        return 0;
    }
    if (jobs > nr) jobs = nr > 0 ? nr : 1;
    tres *X = mmap(nullptr, sizeof *X * (size_t)(nr ? nr : 1), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (X == MAP_FAILED) return perror("nwc test: mmap"), 1;
    /* the previous run's times, the longest started first: <cache>/test-times, else (a new cache) ~/.cache/nwc/test-times */
    char hp[2][1100];
    snprintf(hp[0], sizeof hp[0], "%s/test-times", nwc_cache_dir());
    snprintf(hp[1], sizeof hp[1], "%s/.cache/nwc/test-times", getenv("HOME") ? getenv("HOME") : "/tmp");
    double *H = calloc(n ? n : 1, sizeof *H);   /* (by t[]) */
    for (int q = 0; q < 2; q++) {
        FILE *hf = fopen(hp[q], "r");
        if (!hf) continue;
        char nm[256];
        double w;
        while (fscanf(hf, "%255s %lf", nm, &w) == 2)
            for (size_t i = 0; i < n; i++)
                if (!strcmp(t[i].name, nm)) H[i] = w;
        fclose(hf);
        break;
    }
    for (int i = 0; i < nr; i++) R[i].hist = H[R[i].t - t];
    int *ord = malloc(sizeof *ord * (size_t)(nr ? nr : 1));   /* the start order: solo tests, then the rest longest first */
    for (int i = 0; i < nr; i++) ord[i] = i;
    for (int i = 1; i < nr; i++)
        for (int k = i; k > 0; k--) {
            const trun *a = &R[ord[k - 1]], *b = &R[ord[k]];
            if (a->solo > b->solo || (a->solo == b->solo && a->hist >= b->hist)) break;
            const int s = ord[k];
            ord[k] = ord[k - 1], ord[k - 1] = s;
        }
    const char *td = getenv("TMPDIR") && *getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    const int stream = jobs == 1;
    int next = 0, running = 0, printed = 0, solo_on = 0;
    struct sigaction sa = {0}, oi, ot;
    sa.sa_handler = on_int;
    sigaction(SIGINT, &sa, &oi), sigaction(SIGTERM, &sa, &ot);
    const double T0 = nwc_wall();
    while (printed < nr && !stop) {
        while (next < nr && running < jobs && !solo_on && !(R[ord[next]].solo && running)) {
            const int i = ord[next++];
            trun *r = &R[i];
            if (!forked) {   /* in this process */
                printf("%s\n", r->t->name);
                fflush(stdout);
                memset(&nwc_jt, 0, sizeof nwc_jt);
                const double t0 = nwc_wall();
                X[i].rc = r->t->fn();
                nt_free_all();
                X[i].wall = nwc_wall() - t0, X[i].jt = nwc_jt, X[i].done = 1, r->fin = 1;
                continue;
            }
            start(r, &X[i], jobs, gpu, stream, td);
            if (r->pid) running++, solo_on = r->solo;
        }
        if (running) {
            int st = 0;
            const pid_t p = waitpid(-1, &st, WNOHANG);
            if (p <= 0) {
                const double now = nwc_wall();
                for (int i = 0; i < nr; i++)
                    if (R[i].pid > 0 && X[i].sig != -1 && now - R[i].t0 > tmo) kill(-R[i].pid, SIGKILL), X[i].sig = -1;
                usleep(10000);
            } else
                for (int i = 0; i < nr; i++)
                    if (R[i].pid == p) {
                        kill(-p, SIGKILL);   /* (whatever it left behind: net children, precompile workers) */
                        if (!X[i].done && WIFEXITED(st) && WEXITSTATUS(st) == TRANSIENT && R[i].tries < 5) {   /* run it again */
                            const unsigned w = 2u << R[i].tries++;
                            if (R[i].out >= 0) {   /* (its output, the probe's error, to the runner's stderr) */
                                char b[4096];
                                ssize_t k;
                                lseek(R[i].out, 0, SEEK_SET);
                                while ((k = read(R[i].out, b, sizeof b)) > 0) fwrite(b, 1, (size_t)k, stderr);
                                close(R[i].out), R[i].out = -1;
                            }
                            fprintf(stderr, "nwc test: %s: the GPU probe failed (above); again in %u s\n", R[i].t->name, w);
                            if (R[i].tmp[0]) rmtree(R[i].tmp);
                            sleep(w);
                            start(&R[i], &X[i], jobs, gpu, stream, td);
                            if (!R[i].pid) R[i].fin = 1, running--;
                            continue;
                        }
                        if (!X[i].done) {
                            X[i].wall = nwc_wall() - R[i].t0;
                            if (X[i].sig != -1) X[i].sig = WIFSIGNALED(st) ? WTERMSIG(st) : 0;
                        }
                        if (R[i].tmp[0]) rmtree(R[i].tmp);
                        R[i].pid = 0, R[i].fin = 1, running--;
                        if (R[i].solo) solo_on = 0;
                    }
        }
        while (printed < nr && R[printed].fin) print_out(&R[printed], &X[printed], stream || !forked), printed++;
    }
    if (stop)
        for (int i = 0; i < nr; i++)
            if (R[i].pid > 0) kill(-R[i].pid, SIGKILL), waitpid(R[i].pid, nullptr, 0), rmtree(R[i].tmp);
    sigaction(SIGINT, &oi, nullptr), sigaction(SIGTERM, &ot, nullptr);
    const double T = nwc_wall() - T0;
    int fail = 0, skip = 0;
    const int ran = printed;
    nwc_jt_t S = {0};
    double sw = 0;
    /* NWC_TEST_REQUIRE_GPU=1 (testmodes.sh, podtest.sh): a skip on the GPU is a failure (the GPU suites skip nothing) */
    const int req = rg && strcmp(rg, "0");
    /* NWC_TEST_KNOWN=a,b: known failures on this machine (a back end's open bugs, e.g. AMD's): reported, not counted as
       failed; one that passes is said, so the list shrinks */
    const char *known = getenv("NWC_TEST_KNOWN");
    int nknown = 0;
    for (int i = 0; i < ran; i++) {
        if (req && X[i].done && X[i].rc == NWC_SKIP && !(R[i].t->flags & NWC_T_HW)) printf("%s: skipped under NWC_TEST_REQUIRE_GPU=1: FAIL\n", R[i].t->name), X[i].rc = 1;
        const int bad = !X[i].done || (X[i].rc && X[i].rc != NWC_SKIP);
        if (known && name_in(known, R[i].t->name)) {
            if (bad) {
                printf("%s: a known failure (NWC_TEST_KNOWN)\n", R[i].t->name), X[i].done = 1, X[i].rc = NWC_SKIP, nknown++;
            } else if (!X[i].rc)
                printf("%s: in NWC_TEST_KNOWN but passed: take it off the list\n", R[i].t->name);
        }
        if (!X[i].done || (X[i].rc && X[i].rc != NWC_SKIP)) fail++;
        else if (X[i].rc == NWC_SKIP) skip++;
        const nwc_jt_t *j = &X[i].jt;
        S.mcc += j->mcc, S.pre += j->pre, S.tgemm += j->tgemm, S.tconv += j->tconv, S.srch += j->srch, S.first += j->first;
        S.nmcc += j->nmcc, S.nccache += j->nccache, S.nprek += j->nprek;
        sw += X[i].wall;
    }
    if (ran > 1) {   /* the slowest, and where the time went (tuning and the search include their own compiles) */
        int *s = malloc(sizeof *s * (size_t)ran);
        for (int i = 0; i < ran; i++) s[i] = i;
        for (int i = 1; i < ran; i++)
            for (int k = i; k > 0 && X[s[k - 1]].wall < X[s[k]].wall; k--) {
                const int q = s[k];
                s[k] = s[k - 1], s[k - 1] = q;
            }
        printf("slowest (s)          wall    mcc  ptxas   tune search  first\n");
        for (int q = 0; q < ran && q < 10; q++) {
            const tres *x = &X[s[q]];
            printf("  %-18.18s %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f\n", R[s[q]].t->name, x->wall, x->jt.mcc, x->jt.pre, x->jt.tgemm + x->jt.tconv,
                   x->jt.srch, x->jt.first);
        }
        printf("  %-18s %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f\n", "sum", sw, S.mcc, S.pre, S.tgemm + S.tconv, S.srch, S.first);
        printf("  %.1f s elapsed at -j %d; mcc %ld runs, %ld cached; %ld kernels to ptxas\n", T, forked ? jobs : 1, S.nmcc, S.nccache, S.nprek);
        free(s);
    }
    const int dry = getenv("MCUDA_DRY") && strcmp(getenv("MCUDA_DRY"), "0");
    if (forked && ran && !stop && !dry) {   /* the times, for the next run's order (others' kept; not a dry run's: its times are not a GPU's) */
        for (int k = 0; k < ran; k++) H[R[k].t - t] = X[k].wall;
        for (int q = 0; q < 2; q++) {
            char tp[1200];
            FILE *f = nwc_cache_wopen(hp[q], tp, sizeof tp);
            if (!f) continue;
            for (size_t i = 0; i < n; i++)
                if (H[i] > 0) fprintf(f, "%s %.2f\n", t[i].name, H[i]);
            nwc_cache_wclose(f, tp, hp[q]);
        }
    }
    if (fail) {
        printf("failed:");
        for (int i = 0; i < ran; i++)
            if (!X[i].done || (X[i].rc && X[i].rc != NWC_SKIP)) printf(" %s", R[i].t->name);
        printf("\n");
    }
    if (nknown) printf("(%d known failures among the skipped)\n", nknown);
    printf("%d tests: %d passed, %d failed, %d skipped\n", ran, ran - fail - skip, fail, skip);
    return stop ? 130 : fail ? 1 : ran && skip == ran ? 3 : 0;
}

/* NWC_SEGV_TRACE=1: on SIGSEGV / SIGBUS, the faulting address, the instruction's, and the return addresses on the stack
   (words that point into the program's text: addr2line -e build/nwc them), then the default action */
extern char __executable_start[], etext[];
static void segv_trace(int sig, siginfo_t *si, void *uc)
{
    char b[160];
    const unsigned long *g = (const unsigned long *)((const char *)uc + 40);   /* (x86-64 Linux ucontext: the registers after flags, link and the
                                                                                   signal stack; RSP is 15th, RIP 16th) */
    const unsigned long ip = g[16], sp = g[15];
    int n = snprintf(b, sizeof b, "nwc: signal %d at address %p, instruction 0x%lx (pid %d); stack:", sig, si->si_addr, ip, (int)getpid());
    (void)!write(2, b, (size_t)n);
    const unsigned long *w = (const unsigned long *)sp;
    for (int i = 0, k = 0; i < 2048 && k < 40; i++)
        if (w[i] >= (unsigned long)__executable_start && w[i] < (unsigned long)etext) {
            n = snprintf(b, sizeof b, " 0x%lx", w[i]);
            (void)!write(2, b, (size_t)n), k++;
        }
    (void)!write(2, "\n", 1);
    signal(sig, SIG_DFL);
    raise(sig);
}

int main(int argc, char **argv)
{
    fp_flush_denormals();
    if (getenv("NWC_SEGV_TRACE") && strcmp(getenv("NWC_SEGV_TRACE"), "0")) {
        struct sigaction sa = {.sa_sigaction = segv_trace, .sa_flags = SA_SIGINFO};
        sigaction(SIGSEGV, &sa, nullptr), sigaction(SIGBUS, &sa, nullptr);
    }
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
    if (argc >= 2 && !strcmp(argv[1], "explain")) return nwc_explain_main(argc - 2, argv + 2);
    if (argc >= 2 && !strcmp(argv[1], "rulegen")) return nwc_rulegen(argc - 2, argv + 2);
    if (argc >= 2 && !strcmp(argv[1], "fuzz")) return nwc_fuzz_main(argc - 2, argv + 2);
    fprintf(stderr, "usage: nwc test [-j N] [--quick] [--area a,b] [--list] [name...]\n"
                    "       nwc rulegen [k] [out]                     generate + verify graphopt rules\n"
                    "       nwc fuzz [-n N] [-s SEED] [-k OPS] [-g]   random graphs: the reference against the backend\n"
                    "       nwc coord HOST:PORT [STATE_DIR]          the multi-node coordinator\n"
                    "       nwc jobs HOST:PORT add CMD... | list      the coordinator's job queue\n"
                    "       nwc work HOST:PORT                        run queued jobs\n"
                    "       nwc launch [options] WORKER... -- COMMAND  start a multi-node run (scripts/launch.sh)\n");
    return 2;
}
