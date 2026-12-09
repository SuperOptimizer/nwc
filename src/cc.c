/* Compiling generated source with mcc, through a content-addressed cache: ~/.cache/nwc/<hash>.so or .ptx (NWC_CACHE
   overrides the directory, NWC_MCC the compiler). The same source is compiled once, ever. */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "jit.h"

static uint64_t fnv(const char *s)
{
    uint64_t h = 1469598103934665603ull;
    for (; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    return h;
}

const char *mcuda_backend(void);
int nwc_gpu_arch(void)
{
    static int arch;
    if (!arch) {
        const char *e = getenv("NWC_CUDA_ARCH");
        if (e && strchr(e, '=')) e = strchr(e, '=') + 1;
        if (e && *e) arch = atoi(e + (!strncmp(e, "sm_", 3) ? 3 : 0)) * (!strncmp(e, "sm_", 3) ? 10 : 1);
        else if (strcmp(mcuda_backend(), "gpu")) arch = 1200;   /* (the emulator runs every instruction) */
        else {
            int mj = 0, mn = 0;
            cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, 0);
            cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, 0);
            arch = mj * 100 + mn * 10;
        }
        if (arch < 800) nwc_fail("GPU of compute capability %d.%d: nwc needs 8.0 (Ampere) or later", arch / 100, arch / 10 % 10);
    }
    return arch;
}
const char *nwc_cuda_arch_flag(void)
{
    static char f[40];
    if (getenv("NWC_CUDA_ARCH")) return getenv("NWC_CUDA_ARCH");
    if (!*f) snprintf(f, sizeof f, "--cuda-arch=%d%s", nwc_gpu_arch(), nwc_gpu_arch() >= 900 ? "a" : "");
    return f;
}
int nwc_gpu_has(int x)
{
    const int a = nwc_gpu_arch();
    return x == GPU_MXMMA ? a >= 1200 && a < 1300 : x == GPU_F4CVT ? a >= 1000 : a >= 890;
}

static const char *mcc_path(void)
{
    static char p[1024];
    if (p[0]) return p;
    const char *e = getenv("NWC_MCC");
    if (e) snprintf(p, sizeof p, "%s", e);
    else snprintf(p, sizeof p, "%s/.local/mcc/mcc", getenv("HOME") ? getenv("HOME") : "");
    return p;
}

const char *nwc_mcc_path(void) { return mcc_path(); }

static const char *cache_dir(void)
{
    static char d[1024];
    if (d[0]) return d;
    const char *e = getenv("NWC_CACHE");
    if (e) snprintf(d, sizeof d, "%s", e);
    else {
        char c[1024];
        snprintf(c, sizeof c, "%s/.cache", getenv("HOME") ? getenv("HOME") : "/tmp");
        mkdir(c, 0755);
        snprintf(d, sizeof d, "%s/nwc", c);
    }
    if (mkdir(d, 0755) && errno != EEXIST) nwc_fail("cannot make the cache directory %s", d);
    return d;
}

/* A child started without copying this process: fork() copies the page tables, and a process holding a CUDA context
   (gigabytes of mappings) took tens of milliseconds a fork, with the parent waiting, for each of hundreds of compiles. The
   child shares the memory (CLONE_VM) and the parent waits until it has exec'd (CLONE_VFORK), as vfork / posix_spawn do. */
/* (microc libc: its __clone sets the thread pointer of a thread; this child keeps the caller's until it execs) */
long __clone_raw(int (*fn)(void *), void *stack, long flags, void *arg, int *ptid, void *fs, int *ctid);
typedef struct { const char *path; char *const *argv, *const *envp; int quiet, in, out; } spawnarg;
static int spawn_child(void *a)
{
    const spawnarg *s = a;
    if (s->quiet) {
        const int fd = open("/dev/null", O_WRONLY);
        if (fd >= 0) dup2(fd, 1), dup2(fd, 2);
    }
    if (s->in >= 0) dup2(s->in, 0);
    if (s->out >= 0) dup2(s->out, 1);
    execve(s->path, s->argv, s->envp);
    _exit(127);
}
pid_t nwc_spawn_io(const char *path, char *const *argv, char *const *envp, int quiet, int in, int out)
{
    extern char **environ;
    spawnarg s = {path, argv, envp ? envp : environ, quiet, in, out};
    enum { STK = 64 << 10 };
    static _Alignas(16) char stack[STK];   /* (the parent is stopped until the child has exec'd: one stack does) */
    fflush(nullptr);
    const long pid = __clone_raw(spawn_child, stack + STK, 0x100 | 0x4000 | 17 /* CLONE_VM | CLONE_VFORK | SIGCHLD */, &s, nullptr, nullptr, nullptr);
    if (pid < 0) nwc_fail("clone: %s", strerror((int)-pid));
    return (pid_t)pid;
}
pid_t nwc_spawn(const char *path, char *const *argv, char *const *envp, int quiet) { return nwc_spawn_io(path, argv, envp, quiet, -1, -1); }
static pid_t start(char *const *argv) { return nwc_spawn(argv[0], argv, nullptr, 0); }
static int reap(pid_t pid)
{
    int st;
    while (waitpid(pid, &st, 0) < 0)
        if (errno != EINTR) nwc_fail("waitpid: %s", strerror(errno));
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128;
}

static int exists(const char *p)
{
    struct stat s;
    return !stat(p, &s);
}

/* one compile: its paths, and the mcc started on it (pid 0: already in the cache) */
typedef struct { char out[1200], srcp[1200], tmp[1300]; pid_t pid; int cuda; } ccjob;
static void cc_begin(const char *src, int cuda, ccjob *j, const ccjob *prev, int nprev)
{
    const char *mcc = mcc_path(), *dir = cache_dir();
    /* the key covers the source, the compiler's identity (path, size, time) and the target */
    struct stat ms;
    if (stat(mcc, &ms)) nwc_fail("no compiler at %s (set NWC_MCC)", mcc);
    char id[256];
    snprintf(id, sizeof id, "|%s|%lld|%lld|%d%s", mcc, (long long)ms.st_size, (long long)ms.st_mtime, cuda, cuda ? nwc_cuda_arch_flag() : "");
    const uint64_t h = fnv(src) ^ fnv(id) * 0x9e3779b97f4a7c15ull;
    j->pid = 0, j->cuda = cuda;
    snprintf(j->out, sizeof j->out, "%s/%016llx.%s", dir, (unsigned long long)h, cuda ? "ptx" : "so");
    if (exists(j->out)) {
        nwc_jt.nccache++;
        return;
    }
    for (int i = 0; i < nprev; i++)   /* the same source twice in a batch: compiled once (and its file written once) */
        if (!strcmp(prev[i].out, j->out)) return;
    snprintf(j->srcp, sizeof j->srcp, "%s/%016llx.%s", dir, (unsigned long long)h, cuda ? "cu" : "c");
    FILE *f = fopen(j->srcp, "w");
    if (!f || fputs(src, f) < 0 || fclose(f)) nwc_fail("cannot write %s", j->srcp);
    snprintf(j->tmp, sizeof j->tmp, "%s.%d.%p.tmp", j->out, (int)getpid(), (void *)j);
    if (cuda) {
        char mdir[1024], inc[1100], pre[1200], ptxo[1400], obj[1400];
        snprintf(mdir, sizeof mdir, "%s", mcc);
        char *sl = strrchr(mdir, '/');
        if (sl) *sl = 0;
        snprintf(inc, sizeof inc, "%s/cuda/include", mdir);
        snprintf(pre, sizeof pre, "%s/cuda/include/mcuda_device.h", mdir);
        snprintf(ptxo, sizeof ptxo, "--ptx-out=%s", j->tmp);
        snprintf(obj, sizeof obj, "%s.o", j->tmp);
        const char *arch = nwc_cuda_arch_flag();
        char *argv[] = {(char *)mcc, "-O3", "-isystem", inc, "-include", pre, (char *)arch, "--cuda-fast-math", ptxo, "-c", j->srcp, "-o", obj, nullptr};
        j->pid = start(argv);
    } else {
        char *argv[] = {(char *)mcc, "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", j->tmp, j->srcp, nullptr};
        j->pid = start(argv);
    }
}
static void cc_end(ccjob *j)
{
    if (!j->pid) return;
    const int rc = reap(j->pid);
    nwc_jt.nmcc++;
    if (j->cuda) {
        char obj[1400];
        snprintf(obj, sizeof obj, "%s.o", j->tmp);
        unlink(obj);
    }
    if (rc || !exists(j->tmp)) nwc_fail("mcc failed (%d) on %s", rc, j->srcp);
    if (rename(j->tmp, j->out)) nwc_fail("rename %s: %s", j->tmp, strerror(errno));
    if (!getenv("NWC_KEEP_SOURCE")) unlink(j->srcp);
}

int nwc_cc_cached(const char *src, int cuda)
{
    ccjob j;
    const char *mcc = mcc_path(), *dir = cache_dir();
    struct stat ms;
    if (stat(mcc, &ms)) return 0;
    char id[256];
    snprintf(id, sizeof id, "|%s|%lld|%lld|%d", mcc, (long long)ms.st_size, (long long)ms.st_mtime, cuda);
    const uint64_t h = fnv(src) ^ fnv(id) * 0x9e3779b97f4a7c15ull;
    snprintf(j.out, sizeof j.out, "%s/%016llx.%s", dir, (unsigned long long)h, cuda ? "ptx" : "so");
    return exists(j.out);
}

char *nwc_cc(const char *src, int cuda)
{
    ccjob j;
    const double jt0 = nwc_wall();
    cc_begin(src, cuda, &j, nullptr, 0);
    cc_end(&j);
    if (j.pid) nwc_jt.mcc += nwc_wall() - jt0;
    return strdup(j.out);
}

/* one compile without waiting: begun (or found in the cache) here, nwc_cc_poll says when it is done (then its path, malloc'd;
   the job freed) */
struct nwc_ccjob { ccjob j; int alias; };
static nwc_ccjob **flying;   /* the jobs begun and not yet polled done: a second job of the same source waits for the first */
static int nflying, capflying;
nwc_ccjob *nwc_cc_begin(const char *src, int cuda)
{
    nwc_ccjob *a = calloc(1, sizeof *a);
    ccjob *prev = malloc(sizeof *prev * (size_t)(nflying ? nflying : 1));
    for (int i = 0; i < nflying; i++) prev[i] = flying[i]->j;
    cc_begin(src, cuda, &a->j, prev, nflying);
    free(prev);
    if (!a->j.pid && !exists(a->j.out)) a->alias = 1;   /* (another job's source) */
    if (a->j.pid) {
        if (nflying == capflying) flying = realloc(flying, sizeof *flying * (size_t)(capflying = capflying ? 2 * capflying : 64));
        flying[nflying++] = a;
    }
    return a;
}
char *nwc_cc_poll(nwc_ccjob *a, int wait)
{
    if (a->alias) {
        while (!exists(a->j.out)) {
            if (!wait) return nullptr;
            usleep(1000);
        }
    } else if (a->j.pid) {
        int st;
        const pid_t r = waitpid(a->j.pid, &st, wait ? 0 : WNOHANG);
        if (r == 0) return nullptr;
        nwc_jt.nmcc++;
        char obj[1400];
        snprintf(obj, sizeof obj, "%s.o", a->j.tmp);
        if (a->j.cuda) unlink(obj);
        const int rc = r < 0 ? 128 : WIFEXITED(st) ? WEXITSTATUS(st) : 128;
        if (rc || !exists(a->j.tmp)) nwc_fail("mcc failed (%d) on %s", rc, a->j.srcp);
        if (rename(a->j.tmp, a->j.out)) nwc_fail("rename %s: %s", a->j.tmp, strerror(errno));
        if (!getenv("NWC_KEEP_SOURCE")) unlink(a->j.srcp);
        for (int i = 0; i < nflying; i++)
            if (flying[i] == a) flying[i] = flying[--nflying];
    }
    char *out = strdup(a->j.out);
    free(a);
    return out;
}

/* several sources compiled side by side (mcc uses one core), at most NWC_JIT_PROCS (default: the cores) at a time */
char **nwc_cc_many(char *const *srcs, int n, int cuda)
{
    static int par = 0;
    if (!par) {
        const char *e = getenv("NWC_CC_PROCS");
        par = e && atoi(e) > 0 ? atoi(e) : nwc_cpus();
    }
    const double jt0 = nwc_wall();
    ccjob *J = calloc((size_t)(n ? n : 1), sizeof *J);
    char **out = malloc(sizeof *out * (size_t)(n ? n : 1));
    int any = 0;
    for (int i = 0, done = 0; i < n; i++) {
        int run = 0;
        for (int k = done; k < i; k++) run += J[k].pid != 0;
        while (run >= par) cc_end(&J[done]), run -= J[done].pid != 0, J[done].pid = 0, done++;
        cc_begin(srcs[i], cuda, &J[i], J, i);
        any |= J[i].pid != 0;
    }
    for (int i = 0; i < n; i++) cc_end(&J[i]), out[i] = strdup(J[i].out);
    if (any) nwc_jt.mcc += nwc_wall() - jt0;
    free(J);
    return out;
}
