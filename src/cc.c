/* Compiling generated source with mcc, through a content-addressed cache: ~/.cache/nwc/<hash>.so or .ptx (NWC_CACHE
   overrides the directory, NWC_MCC the compiler). The same source is compiled once, ever. */
#include <errno.h>
#include <spawn.h>
#include <stdarg.h>
#include <sys/file.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <zstd.h>
#include "jit.h"

static uint64_t fnv(const char *s)
{
    uint64_t h = 1469598103934665603ull;
    for (; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    return h;
}

const char *mcuda_backend(void);
static int arch, arch_set;
static char arch_flag[40];
void nwc_set_gpu_arch(int a) { arch = arch_set = a, arch_flag[0] = 0; }
int nwc_gpu_arch(void)
{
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
int nwc_gpu_smem(void)
{
    static int s;
    if (!s) {
        int v = 0;
        s = 99 * 1024;
        if (!strcmp(mcuda_backend(), "gpu") && !cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) && v > 0 && v < s) s = v;
    }
    return s;
}
const char *nwc_cuda_arch_flag(void)
{
    char *f = arch_flag;
    if (!arch_set && getenv("NWC_CUDA_ARCH") && strchr(getenv("NWC_CUDA_ARCH"), '=')) return getenv("NWC_CUDA_ARCH");   /* (a whole flag; a bare 860 or sm_86 is made one below) */
    if (!*f) snprintf(f, sizeof arch_flag, "--cuda-arch=%d%s", nwc_gpu_arch(), nwc_gpu_arch() >= 900 ? "a" : "");
    return f;
}
int nwc_gpu_has(int x)
{
    const int a = nwc_gpu_arch();
    return x == GPU_MXMMA ? a >= 1200 && a < 1300 : x == GPU_F4CVT ? a >= 1000 : x == GPU_TC5 ? a >= 1000 && a < 1100 : a >= 890;
}

static const char *mcc_path(void)
{
    static char p[1024];
    if (p[0]) return p;
    const char *e = getenv("NWC_MCC");
    if (e) snprintf(p, sizeof p, "%s", e);
    else snprintf(p, sizeof p, "%s/.local/mcc/mcc", getenv("HOME") ? getenv("HOME") : "");
#ifdef __mcc_windows__   /* (a path as Windows writes it, with or without .exe; the include paths are cut from this one) */
    for (char *c = p; *c; c++)
        if (*c == '\\') *c = '/';
    const size_t l = strlen(p);
    if ((l < 4 || strcasecmp(p + l - 4, ".exe")) && l + 5 <= sizeof p) memcpy(p + l, ".exe", 5);
#endif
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
const char *nwc_cache_dir(void) { return cache_dir(); }

/* A child started without copying this process: fork() copies the page tables, and a process holding a CUDA context
   (gigabytes of mappings) took tens of milliseconds a fork, with the parent waiting, for each of hundreds of compiles. The
   library's posix_spawn does not: its child shares the memory (CLONE_VM) and the parent waits until it has exec'd
   (CLONE_VFORK); on Windows, where a fork is emulated, it is a CreateProcess. */
pid_t nwc_spawn_io(const char *path, char *const *argv, char *const *envp, int quiet, int in, int out)
{
    extern char **environ;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (quiet) posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0), posix_spawn_file_actions_adddup2(&fa, 1, 2);
    if (in >= 0) posix_spawn_file_actions_adddup2(&fa, in, 0);
    if (out >= 0) posix_spawn_file_actions_adddup2(&fa, out, 1);
    fflush(nullptr);
    pid_t pid = 0;
    const int e = posix_spawn(&pid, path, &fa, nullptr, argv, envp ? envp : environ);
    posix_spawn_file_actions_destroy(&fa);
    if (e) nwc_fail("cannot start %s: %s", path, strerror(e));
    return pid;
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
/* is a kernel's compiled file there? One that a crash of the machine left as zeros (its name on the disk, its bytes not yet) is not:
   it is made again, over it, where it would have ended every program that asks for the kernel. (A .ptx.zst that did not get
   smaller holds the text itself: a zstd frame is not asked for) */
static int made(const char *p)
{
    const size_t n = strlen(p);
    char b[4];
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    const int ok = fread(b, 1, 4, f) == 4 && (n > 3 && !strcmp(p + n - 3, ".so") ? !memcmp(b, "\x7f" "ELF", 4) : b[0] || b[1] || b[2] || b[3]);
    fclose(f);
    return ok;
}

/* one compile: its paths, and the mcc started on it (pid 0: already in the cache) */
typedef struct { char out[1200], srcp[1300], tmp[1300]; pid_t pid; int cuda, lockfd, waiting; char *src; double t0; size_t len; } ccjob;
/* Concurrent processes (workers of one run, test suites) share the cache. Writers never show a partial file: an output
   is made under a name of its own (pid, address) and rename(2)d into place, the source mcc reads has a name of its own
   too, and one process compiles a given key at a time: it holds flock(2) on <out>.lock (released by the kernel if it
   dies); the others wait for the output, and one takes over if the holder went away without producing it. */
static void cc_launch(ccjob *j, const char *src)
{
    const char *mcc = mcc_path();
    const int cuda = j->cuda;
    snprintf(j->tmp, sizeof j->tmp, "%s.%d.%p.tmp", j->out, (int)getpid(), (void *)j);
    snprintf(j->srcp, sizeof j->srcp, "%s.%d.%p.%s", j->out, (int)getpid(), (void *)j, cuda ? "cu" : "c");
    j->t0 = nwc_wall(), j->len = strlen(src);
    FILE *f = fopen(j->srcp, "w");
    if (!f || fputs(src, f) < 0 || fclose(f)) nwc_fail("cannot write %s", j->srcp);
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
/* the compile lock of j->out: 1 held (in j->lockfd), 0 another process holds it */
static int cc_lock(ccjob *j)
{
    char lp[1300];
    snprintf(lp, sizeof lp, "%s.lock", j->out);
    const int fd = open(lp, O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0) return j->lockfd = -1, 1;   /* (no lock possible: compile anyway, the rename keeps it correct) */
    if (flock(fd, LOCK_EX | LOCK_NB)) return close(fd), 0;
    return j->lockfd = fd, 1;
}
static void cc_unlock(ccjob *j)
{
    if (j->lockfd < 0) return;
    char lp[1300];
    snprintf(lp, sizeof lp, "%s.lock", j->out);
    unlink(lp);
    close(j->lockfd);
    j->lockfd = -1;
}
/* the compiler's identity: a hash of its binary's bytes (and of the device header next to it), not its path or time, so
   that checkouts, machines and pods with the same mcc share a cache (NWC_CACHE=/data/nwc-cache-shared); 0: no compiler */
static uint64_t mcc_id(void)
{
    static uint64_t id;
    if (id) return id;
    char hp[1100];
    snprintf(hp, sizeof hp, "%s", mcc_path());
    char *sl = strrchr(hp, '/');
    const char *files[2] = {mcc_path(), hp};
    if (sl) snprintf(sl, sizeof hp - (size_t)(sl - hp), "/cuda/include/mcuda_device.h");
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < (sl ? 2 : 1); i++) {
        FILE *f = fopen(files[i], "rb");
        if (!f) {
            if (i == 0) return 0;
            continue;
        }
        static unsigned char b[1 << 16];
        size_t n;
        while ((n = fread(b, 1, sizeof b, f)) > 0)
            for (size_t k = 0; k < n; k++) h = (h ^ b[k]) * 1099511628211ull;
        fclose(f);
    }
    return id = h ? h : 1;
}
uint64_t nwc_mcc_id(void)
{
    return mcc_id();
}
/* the host's instruction set, as mcc's -march=native sees it: CPU kernels are built for it, so a cache shared by machines
   (NWC_CACHE on pods, the warm cache) must not hand one machine's .so to a processor without its extensions - a pod's older
   CPU crashed on SIGILL in kernels a newer one had built, 2026-12-11. x86-64: the extensions mcc's x86_native() tests, by
   their /proc/cpuinfo names, so machines with the same ISA still share; elsewhere the whole Features line. NWC_CPU_ISA
   overrides (tests). In the key only, not the kernel text: GPU kernels stay shared across hosts */
static const char *host_isa(void)
{
    const char *e = getenv("NWC_CPU_ISA");
    if (e && *e) return e;
    static char isa[512];
    if (*isa) return isa;
    static const char *const x86[] = {"pni", "ssse3", "sse4_1", "sse4_2", "popcnt", "avx", "avx2", "fma", "f16c", "bmi1",
                                      "bmi2", "avx512f", "avx512bw", "avx512vl", "avx512dq"};
    static char line[8192];
    FILE *f = fopen("/proc/cpuinfo", "r");
    snprintf(isa, sizeof isa, "?");
    if (!f) return isa;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "flags", 5)) {
            size_t k = 0;
            k += (size_t)snprintf(isa, sizeof isa, "x86");
            for (size_t i = 0; i < sizeof x86 / sizeof *x86; i++) {
                const size_t n = strlen(x86[i]);
                for (const char *p = line; (p = strstr(p, x86[i])) != nullptr; p += n)
                    if (p[-1] == ' ' && (p[n] == ' ' || p[n] == '\n' || p[n] == 0)) {
                        if (k < sizeof isa) k += (size_t)snprintf(isa + k, sizeof isa - k, ",%s", x86[i]);
                        break;
                    }
            }
            break;
        }
        if (!strncmp(line, "Features", 8)) {
            snprintf(isa, sizeof isa, "feat%016llx", (unsigned long long)fnv(line));
            break;
        }
    }
    fclose(f);
    return isa;
}

/* the output's path in the cache: the key covers the source, the compiler's identity and the target (a GPU's arch; for a
   CPU kernel the host's instruction set); 0 when there is no compiler */
static int cc_out(const char *src, int cuda, char *out, size_t n)
{
    const char *dir = cache_dir();
    const uint64_t mid = mcc_id();
    if (!mid) return 0;
    char id[256];
    snprintf(id, sizeof id, "|%016llx|%d%s", (unsigned long long)mid, cuda, cuda ? nwc_cuda_arch_flag() : host_isa());
    const uint64_t h = fnv(src) ^ fnv(id) * 0x9e3779b97f4a7c15ull;
    /* PTX compressed: <hash>.ptx.zst (zfile), another name than the plain <hash>.ptx so a checkout without nwc_read_ptx sharing
       the cache never reads one; a plain one already there (an older cache) is used as it is */
    const char *e = getenv("NWC_CACHE_RAW");
    const int raw = e && atoi(e);
    snprintf(out, n, "%s/%016llx.%s", dir, (unsigned long long)h, cuda ? "ptx" : "so");
    if (cuda && !raw && !exists(out)) {
        const size_t l = strlen(out);
        if (l + 4 < n) memcpy(out + l, ".zst", 5);
    }
    return 1;
}
static void cc_begin(const char *src, int cuda, ccjob *j, const ccjob *prev, int nprev)
{
    if (!cc_out(src, cuda, j->out, sizeof j->out)) nwc_fail("no compiler at %s (set NWC_MCC)", mcc_path());
    j->pid = 0, j->cuda = cuda, j->lockfd = -1, j->waiting = 0, j->src = nullptr;
    if (made(j->out)) {
        nwc_jt.nccache++;
        return;
    }
    for (int i = 0; i < nprev; i++)   /* the same source twice in a batch: compiled once (and its file written once) */
        if (!strcmp(prev[i].out, j->out)) return;
    if (!cc_lock(j)) {   /* another process is on it: cc_wait */
        j->waiting = 1, j->src = strdup(src);
        return;
    }
    if (made(j->out)) {   /* (finished while we took the lock) */
        cc_unlock(j);
        nwc_jt.nccache++;
        return;
    }
    cc_launch(j, src);
}
/* a job waiting on another process: 1 when the output exists, or this process took the compile over (pid set); else 0
   (after sleeping a little when wait) */
static int cc_wait(ccjob *j, int wait)
{
    for (;;) {
        if (made(j->out)) break;
        if (cc_lock(j)) {
            if (!made(j->out)) {
                cc_launch(j, j->src);
                break;
            }
            cc_unlock(j);
            break;
        }
        if (!wait) return 0;
        usleep(2000);
    }
    free(j->src), j->src = nullptr, j->waiting = 0;
    return 1;
}
/* a published PTX is one zstd frame (vast instances pay for the bytes they move; PTX text compresses ~8x), unless
   NWC_CACHE_RAW=1; nwc_read_ptx reads either form (an old cache's plain files too) */
static void zfile(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    const int ok = b && fread(b, 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    if (!ok) { free(b); return; }
    const size_t cap = ZSTD_compressBound((size_t)n);
    char *z = malloc(cap);
    const size_t zl = ZSTD_compress(z, cap, b, (size_t)n, 3);
    if (!ZSTD_isError(zl) && zl < (size_t)n && (f = fopen(path, "wb"))) {
        const int w = fwrite(z, 1, zl, f) == zl;
        if (fclose(f) || !w) nwc_fail("cannot write %s", path);
    }
    free(b), free(z);
}
char *nwc_read_ptx(const char *path, long *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f), free(b); return nullptr; }
    fclose(f);
    b[n] = 0;
    if (n >= 4 && (uint8_t)b[0] == 0x28 && (uint8_t)b[1] == 0xb5 && (uint8_t)b[2] == 0x2f && (uint8_t)b[3] == 0xfd) {
        const unsigned long long rl = ZSTD_getFrameContentSize(b, (size_t)n);
        if (rl == ZSTD_CONTENTSIZE_ERROR || rl == ZSTD_CONTENTSIZE_UNKNOWN) { free(b); return nullptr; }
        char *r = malloc((size_t)rl + 1);
        const size_t got = ZSTD_decompress(r, (size_t)rl, b, (size_t)n);
        free(b);
        if (ZSTD_isError(got) || got != rl) { free(r); return nullptr; }
        r[rl] = 0;
        if (len) *len = (long)rl;
        return r;
    }
    if (len) *len = n;
    return b;
}

/* the compile finished with status rc: publish its output */
static void cc_publish(ccjob *j, int rc)
{
    nwc_jt.nmcc++;
    if (j->cuda) {
        char obj[1400];
        snprintf(obj, sizeof obj, "%s.o", j->tmp);
        unlink(obj);
    }
    if (rc || !exists(j->tmp)) nwc_fail("mcc failed (%d) on %s", rc, j->srcp);
    if (j->cuda && strstr(j->out, ".ptx.zst")) zfile(j->tmp);   /* (before the rename: readers never see it half written) */
    if (rename(j->tmp, j->out)) nwc_fail("rename %s: %s", j->tmp, strerror(errno));
    nwc_jit_log("mcc %s %zu %.3f %s", j->cuda ? "cu" : "c", j->len, nwc_wall() - j->t0, strrchr(j->out, '/') + 1);
    if (!getenv("NWC_KEEP_SOURCE")) unlink(j->srcp);
    cc_unlock(j);
}
static void cc_end(ccjob *j)
{
    if (j->waiting) cc_wait(j, 1);
    if (!j->pid) return;
    cc_publish(j, reap(j->pid));
}

int nwc_cc_cached(const char *src, int cuda)   /* (the same key as cc_begin's: the arch in it) */
{
    char out[1200];
    return cc_out(src, cuda, out, sizeof out) && made(out);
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
    if (!a->j.pid && !a->j.waiting && !made(a->j.out)) a->alias = 1;   /* (another job's source) */
    if (a->j.pid) {
        if (nflying == capflying) flying = realloc(flying, sizeof *flying * (size_t)(capflying = capflying ? 2 * capflying : 64));
        flying[nflying++] = a;
    }
    return a;
}
char *nwc_cc_poll(nwc_ccjob *a, int wait)
{
    if (a->j.waiting && !cc_wait(&a->j, wait)) return nullptr;
    if (a->alias) {
        while (!made(a->j.out)) {
            if (!wait) return nullptr;
            usleep(1000);
        }
    } else if (a->j.pid) {
        int st;
        const pid_t r = waitpid(a->j.pid, &st, wait ? 0 : WNOHANG);
        if (r == 0) return nullptr;
        cc_publish(&a->j, r < 0 ? 128 : WIFEXITED(st) ? WEXITSTATUS(st) : 128);
        for (int i = 0; i < nflying; i++)
            if (flying[i] == a) flying[i] = flying[--nflying];
    }
    char *out = strdup(a->j.out);
    free(a);
    return out;
}

/* NWC_JIT_LOG=file: a line appended for each compile (mcc here, the driver's in the workers), for measuring */
void nwc_jit_log(const char *fmt, ...)
{
    static int fd = -2;
    if (fd == -2) fd = getenv("NWC_JIT_LOG") ? open(getenv("NWC_JIT_LOG"), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644) : -1;
    if (fd < 0) return;
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(b, sizeof b - 1, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n > (int)sizeof b - 2) n = (int)sizeof b - 2;
    b[n++] = '\n';
    if (write(fd, b, (size_t)n) < 0) {}
}

/* the cache's small files (tuning results, plans): written whole under a name of their own, then renamed into place, so
   a reader never sees half a file */
FILE *nwc_cache_wopen(const char *path, char *tmp, size_t n)
{
    static int seq;
    snprintf(tmp, n, "%s.%d.%d.tmp", path, (int)getpid(), seq++);
    return fopen(tmp, "w");
}
void nwc_cache_wclose(FILE *f, const char *tmp, const char *path)
{
    const int bad = ferror(f) | fclose(f);
    if (bad || rename(tmp, path)) unlink(tmp);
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
