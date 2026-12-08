/* Compiling generated source with mcc, through a content-addressed cache: ~/.cache/nwc/<hash>.so or .ptx (NWC_CACHE
   overrides the directory, NWC_MCC the compiler). The same source is compiled once, ever. */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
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

static int run(char *const *argv)
{
    const pid_t pid = fork();
    if (pid < 0) nwc_fail("fork: %s", strerror(errno));
    if (!pid) {
        execv(argv[0], argv);
        _exit(127);
    }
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

char *nwc_cc(const char *src, int cuda)
{
    const char *mcc = mcc_path(), *dir = cache_dir();
    /* the key covers the source, the compiler's identity (path, size, time) and the target */
    struct stat ms;
    if (stat(mcc, &ms)) nwc_fail("no compiler at %s (set NWC_MCC)", mcc);
    char id[256];
    snprintf(id, sizeof id, "|%s|%lld|%lld|%d%s", mcc, (long long)ms.st_size, (long long)ms.st_mtime, cuda, cuda ? nwc_cuda_arch_flag() : "");
    const uint64_t h = fnv(src) ^ fnv(id) * 0x9e3779b97f4a7c15ull;
    char out[1200], srcp[1200], tmp[1300];
    snprintf(out, sizeof out, "%s/%016llx.%s", dir, (unsigned long long)h, cuda ? "ptx" : "so");
    if (exists(out)) return strdup(out);
    snprintf(srcp, sizeof srcp, "%s/%016llx.%s", dir, (unsigned long long)h, cuda ? "cu" : "c");
    FILE *f = fopen(srcp, "w");
    if (!f || fputs(src, f) < 0 || fclose(f)) nwc_fail("cannot write %s", srcp);
    snprintf(tmp, sizeof tmp, "%s.%d.tmp", out, (int)getpid());
    int rc;
    if (cuda) {
        char mdir[1024], inc[1100], pre[1200], ptxo[1400], obj[1400];
        snprintf(mdir, sizeof mdir, "%s", mcc);
        char *sl = strrchr(mdir, '/');
        if (sl) *sl = 0;
        snprintf(inc, sizeof inc, "%s/cuda/include", mdir);
        snprintf(pre, sizeof pre, "%s/cuda/include/mcuda_device.h", mdir);
        snprintf(ptxo, sizeof ptxo, "--ptx-out=%s", tmp);
        snprintf(obj, sizeof obj, "%s.o", tmp);
        const char *arch = nwc_cuda_arch_flag();
        char *argv[] = {(char *)mcc, "-O3", "-isystem", inc, "-include", pre, (char *)arch, "--cuda-fast-math", ptxo, "-c", srcp, "-o", obj, nullptr};
        rc = run(argv);
        unlink(obj);
    } else {
        char *argv[] = {(char *)mcc, "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", tmp, srcp, nullptr};
        rc = run(argv);
    }
    if (rc || !exists(tmp)) nwc_fail("mcc failed (%d) on %s", rc, srcp);
    if (rename(tmp, out)) nwc_fail("rename %s: %s", tmp, strerror(errno));
    if (!getenv("NWC_KEEP_SOURCE")) unlink(srcp);
    return strdup(out);
}
