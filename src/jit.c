/* The runtime of compiled programs: a cache from graph key to program, buffer binding, running the kernels on the CPU
   pool or the GPU, and the copies of parameters each backend keeps. NWC_BACKEND=ref|cpu|gpu picks the backend
   (default cpu). */
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <mcuda.h>
#include "jit.h"
#include "joint.h"

int nwc_kslots(const jprog *p, const kern *k, int *s);
int nwc_c_split(const kern *k);
int64_t nwc_c_gemm_tasks(const kern *k);
int nwc_c_gemm_ks(const kern *k);
#include <time.h>
#include <sys/stat.h>
#include <sys/mman.h>

/* ---- compiling a module's kernels side by side (GPU) ----
   NVIDIA's driver compiles one PTX program at a time in a process, and mcuda compiles a kernel when it is first launched, so
   a step of a few thousand kernels spent minutes on its first run with one core busy. Before a new module's first launch,
   NWC_JIT_PROCS worker processes (pool_open below) compile the kernels the caches lack into mcuda's
   and the driver's caches (__mcuda_precompile), and the launches then find them there. The children are this program
   started again: the constructor below does their part and exits before main. */
#include <fcntl.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include "nwc_asked.h"
extern char **environ;
const char *mcuda_backend(void);
nwc_jt_t nwc_jt;
double nwc_wall(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static void jt_dump(void)
{
    const nwc_jt_t *j = &nwc_jt;
    fprintf(stderr, "nwc jit times: mcc %.1f s (%ld runs, %ld cached) | precompile (SASS) %.1f s (%ld modules, %ld kernels) | gemm tune %.1f s (%ld kernels, mcc %.1f s, SASS %.1f s, launches %.1f s / %ld) | "
            "conv tune %.1f s (%ld kernels, %ld rounds, launches %.1f s / %ld, loads %.1f s, warm-ups %ld) | shipped picks %ld | search %.1f s | builds %ld, %.1f s | first runs %.1f s | "
            "new programs %ld, %.1f s (lowering and planning: %.1f s of it)\n",
            j->mcc, j->nmcc, j->nccache, j->pre, j->npre, j->nprek, j->tgemm, j->ngemm, j->tgcc, j->tgpre, j->tgl, j->ngl, j->tconv, j->nconv, j->nrounds, j->tcl, j->ncl, j->tload, j->nwarm, j->nship, j->srch, j->nbuild, j->build, j->first,
            j->nnewp, j->newp, j->newp - j->build - j->srch);
}
/* A worker (NWC_PRECOMPILE_WORKER): its context made at once (while the parent still runs mcc), then work from stdin, a
   record a kernel ("item items path", PRE_REC bytes: written whole, read whole), and a byte down stdout for each done. */
enum { PRE_REC = 1024 };
__attribute__((constructor)) static void precompile_child(void)
{
    /* the driver keeps the kernels mcuda loads whole in its own cache, 256 MB unless told: thousands of kernels a net */
    setenv("CUDA_CACHE_MAXSIZE", "4294967296", 0);
    /* The GPU kernels' machine code: NWC_SASS=own (the default) mcc's own SASS assembler (mcuda's MCUDA_SASS=own), each
       kernel made once (microc PX_FAST=1: none of its tries for faster code, which took 25-250 times as long, nwc's large
       modules a minute or more; PX_TRIES=1 beside it: the large kernels in four other ways too, for training that runs for
       hours: README.md, NWC_SASS); =full own with those tries; a kernel it refuses, or a GPU it has no assembler for,
       given to the driver's ptxas and logged (mcuda: stderr, and a line in MCUDA_SASS_FALLBACKS, default
       <NWC_CACHE>/sass-fallbacks.log); =ptxas (or =driver) NVIDIA's ptxas in the driver, the reference; =auto the
       fastest of ptxas, own and own superoptimised on the device at a kernel's first launch (microc
       docs/sass-superopt.md; the choice kept in mcuda's cache); =super own superoptimised always. */
    const char *sass = getenv("NWC_SASS");
    if (!sass || !sass[0]) sass = "own";
    if (!strcmp(sass, "ptxas")) sass = "driver";
    if (!strcmp(sass, "own")) setenv("PX_FAST", "1", 0);
    if (!strcmp(sass, "full")) sass = "own";
    setenv("MCUDA_SASS", sass, 1);
    /* mcuda's cache (the kernels' machine code, own SASS or ptxas's, keyed by the PTX, the device, the driver and the
       run time's build) beside nwc's when NWC_CACHE names one: a shared NWC_CACHE (pods, checkouts) then shares both */
    if (getenv("NWC_CACHE") && !getenv("MCUDA_CACHE")) {
        char mp[1200];
        snprintf(mp, sizeof mp, "%s/mcudahw", getenv("NWC_CACHE"));
        setenv("MCUDA_CACHE", mp, 0);
    }
    if (!getenv("MCUDA_SASS_FALLBACKS")) {
        char fp[1200];
        snprintf(fp, sizeof fp, "%s%s/sass-fallbacks.log", getenv("NWC_CACHE") ? getenv("NWC_CACHE") : getenv("HOME") ? getenv("HOME") : "/tmp", getenv("NWC_CACHE") ? "" : "/.cache/nwc");   /* (not made here: a constructor does not fail; mcuda writes it only when the directory is there) */
        setenv("MCUDA_SASS_FALLBACKS", fp, 0);
    }
    /* mcuda's thread pools (MCUDA_THREADS: its default the machine's online cores, a pod's 256 under a 31-core quota): this
       process's sized to the cores it may use (nwc_cpus); a precompile worker's set by its parent (pool_open) */
    if (!getenv("MCUDA_THREADS")) {
        char nt[16];
        snprintf(nt, sizeof nt, "%d", nwc_cpus());
        setenv("MCUDA_THREADS", nt, 0);
    }
    /* a tuner's candidate that no compiler takes (own SASS out of registers, on a machine without the driver's ptxas: 3D ink's
       GEMMs on a rented RTX 3090 and 4070 Ti Super) is left out, not the end of the program as mcuda has it: its launch returns
       the error, which the tuners read and a net's own launches stop at (nwc_fail). Only where something is tuned */
    const char *tu = getenv("NWC_TUNE");
    if (!tu || (strcmp(tu, "0") && strcmp(tu, "cached"))) setenv("MCUDA_LOAD_SOFT", "1", 0);
    if (!getenv("NWC_PRECOMPILE_WORKER")) {
        if (getenv("NWC_JIT_TIMES")) atexit(jt_dump);   /* (warm runs too: their first runs, the kernels loaded) */
        return;
    }
    const int verbose = getenv("NWC_JIT_VERBOSE") != nullptr;
    const double c0 = nwc_wall();
    if (!getenv("NWC_PRECOMPILE_OWN")) cudaFree(nullptr);   /* (own SASS needs no context: mcuda makes one if it falls back) */
    const double c1 = nwc_wall();
    struct { char *path; struct __mcuda_module *m; } mc[8] = {0};   /* the modules lately used */
    int nm = 0, nitems = 0;
    char rec[PRE_REC + 1];
    for (;;) {
        size_t got = 0;
        while (got < PRE_REC) {
            const ssize_t r = read(0, rec + got, PRE_REC - got);
            if (r <= 0) break;
            got += (size_t)r;
        }
        if (got < PRE_REC) break;
        rec[PRE_REC] = 0;
        int seq, item, items, at;
        if (sscanf(rec, "%d %d %d %n", &seq, &item, &items, &at) != 3) break;
        const char *path = rec + at;
        struct __mcuda_module *m = nullptr;
        for (int i = 0; i < 8 && !m; i++)
            if (mc[i].path && !strcmp(mc[i].path, path)) m = mc[i].m;
        if (!m) {
            char *ptx = nwc_read_ptx(path, nullptr);
            if (ptx) {
                m = calloc(1, sizeof *m);
                m->ptx = ptx, m->name = "nwc";
                const int s = nm++ % 8;   /* (mcuda keeps the records: an old one is not freed) */
                free(mc[s].path);
                mc[s].path = strdup(path), mc[s].m = m;
            }
        }
        const double p0 = nwc_wall();
        if (m) __mcuda_precompile(m, item, items);
        nwc_jit_log("pre %d %d %.3f %s", item, items, nwc_wall() - p0, strrchr(path, '/') ? strrchr(path, '/') + 1 : path);   /* (the item-th of the module's kernels, largest first) */
        nitems++;
        if (write(1, &seq, sizeof seq) != (ssize_t)sizeof seq) break;
    }
    if (verbose) fprintf(stderr, "nwc precompile worker: context %.2f s, %d kernels, %.2f s\n", c1 - c0, nitems, nwc_wall() - c1);
    _exit(0);
}
/* the cores this process may use: online, within its affinity mask and its cgroup's CPU quota (a container's nproc can be
   the host's), at most 64 */
int nwc_cpus(void)
{
    static int n;
    if (n) return n;
    long c = sysconf(_SC_NPROCESSORS_ONLN);
    cpu_set_t cs;
    if (!sched_getaffinity(0, sizeof cs, &cs) && CPU_COUNT(&cs) > 0 && CPU_COUNT(&cs) < c) c = CPU_COUNT(&cs);
    FILE *f = fopen("/sys/fs/cgroup/cpu.max", "r");
    long q, per;
    if (f) {
        if (fscanf(f, "%ld %ld", &q, &per) == 2 && per > 0 && q / per >= 1 && q / per < c) c = q / per;
        fclose(f);
    }
    return n = c < 1 ? 1 : c > 64 ? 64 : (int)c;
}
/* The workers: NWC_JIT_PROCS of them (default the cores less one), fewer where the GPU's free memory would not hold their
   contexts (~300 MB each). Opened before a module that is not in mcc's cache is compiled, so that they make their contexts
   (~0.1 s of the driver's each, one after another) meanwhile; they take the kernels one at a time as they come free; closed
   when the program is built. Each kernel sent is a sequence number, done[seq] set when a worker says so (or the workers are
   gone: then the first launch compiles it). */
static struct {
    int n, wfd, rfd, hold;   /* hold: kept open across builds (a schedule search) */
    int own;                 /* the workers make own SASS without contexts: kept open (they take no GPU memory) */
    pid_t pid[64];
    char *out;               /* records not yet written (the pipe was full) */
    size_t outn, outcap, outoff;
    unsigned char *done;
    int nseq, capseq, seq0;   /* seq0: nseq when opened */
} pool;
static void pool_close(const char *why)
{
    if (!pool.n) return;
    int nd = 0;
    for (int s = pool.seq0; s < pool.nseq; s++) nd += pool.done[s];
    nwc_jit_log("pool close %s: %d of the %d kernels sent made", why, nd, pool.nseq - pool.seq0);
    if (getenv("NWC_JIT_VERBOSE")) fprintf(stderr, "nwc precompile: the %d workers closed (%s)\n", pool.n, why);
    close(pool.wfd);
    if (pool.nseq == pool.seq0)   /* given nothing to do (the kernels were in the caches): not waited for to make their contexts */
        for (int i = 0; i < pool.n; i++) kill(pool.pid[i], SIGKILL);
    char b[256];
    while (read(pool.rfd, b, sizeof b) > 0) {}
    for (int i = 0; i < pool.n; i++) waitpid(pool.pid[i], nullptr, 0);
    close(pool.rfd);
    pool.n = 0, pool.outn = pool.outoff = 0;
    memset(pool.done, 1, (size_t)pool.nseq);   /* (what was not compiled is left to the first launch) */
}
static int pool_submit(int item, int items, const char *path)
{
    if (pool.nseq == pool.capseq) pool.done = realloc(pool.done, (size_t)(pool.capseq = pool.capseq ? 2 * pool.capseq : 1024));
    const int seq = pool.nseq++;
    pool.done[seq] = !pool.n;
    if (!pool.n) return seq;
    if (pool.outn + PRE_REC > pool.outcap) pool.out = realloc(pool.out, pool.outcap = 2 * pool.outcap + 64 * PRE_REC);
    char *r = pool.out + pool.outn;
    memset(r, 0, PRE_REC);
    snprintf(r, PRE_REC, "%d %d %d %s", seq, item, items, path);
    pool.outn += PRE_REC;
    return seq;
}
/* the records written that fit, the completions read; waiting up to ms for either. A worker gone closes the pool. */
static void pool_pump(int ms)
{
    if (!pool.n) return;
    void (*sp)(int) = signal(SIGPIPE, SIG_IGN);   /* (a worker gone: an error, not a signal) */
    int dead = 0;
    while (pool.outoff < pool.outn) {
        const ssize_t w = write(pool.wfd, pool.out + pool.outoff, PRE_REC);
        if (w != PRE_REC) {
            dead = w < 0 && errno != EAGAIN;
            break;
        }
        pool.outoff += PRE_REC;
    }
    if (pool.outoff == pool.outn) pool.outoff = pool.outn = 0;
    struct pollfd pf[2] = {{pool.rfd, POLLIN, 0}, {pool.wfd, POLLOUT, 0}};
    if (!dead && poll(pf, pool.outn ? 2 : 1, ms) > 0 && pf[0].revents) {
        int b[256];
        const ssize_t r = read(pool.rfd, b, sizeof b);
        if (r <= 0) dead = 1;
        for (ssize_t i = 0; i < r / (ssize_t)sizeof *b; i++)
            if (b[i] >= 0 && b[i] < pool.nseq) pool.done[b[i]] = 1;
    } else if (!dead && ms > 0)
        for (int i = 0; i < pool.n && !dead; i++) {
            int st = 0;
            const pid_t w = waitpid(pool.pid[i], &st, WNOHANG);
            if (w) dead = 2, nwc_jit_log("pool worker %d: waitpid %d errno %d status %#x", (int)pool.pid[i], (int)w, w < 0 ? errno : 0, st);
        }
    signal(SIGPIPE, sp);
    if (dead) pool_close(dead == 2 ? "a worker exited" : "the pipe failed");
}
static int pool_done(int s0, int s1)   /* whether seq s0 .. s1 - 1 are all done */
{
    for (int s = s0; s < s1; s++)
        if (!pool.done[s]) return 0;
    return 1;
}
static void pool_open(void)
{
    nwc_perflint();   /* (NWC_PERFLINT sets MCC_PERF_REMARKS for the workers to inherit) */
    if (pool.n || strcmp(mcuda_backend(), "gpu")) return;
    const char *e = getenv("NWC_JIT_PROCS");
    /* own SASS (sm_120, sm_100 / sm_103, sm_86, sm_89): the workers make no context (no GPU memory, none of the driver's lock), see
       precompile_child */
    const char *ms = getenv("MCUDA_SASS");
    const int ga = nwc_gpu_arch(), own = ms && !strcmp(ms, "own") && ((ga >= 1200 && ga < 1300) || (ga >= 1000 && ga < 1100) || ga == 860 || ga == 890);
    /* (at most 32 by default with own SASS, 12 with the driver's: the driver's workers ran slower past 12 - each slower as
       they were added. Cold, untuned, RTX PRO 4500 pod with 31 cores, precompile: vwt infer (95 kernels) 4 workers 2.0 s,
       8 1.7 s, 30 4.3 s; papyrus train (243) 8 3.0 s, 16 3.1 s, 30 4.4 s; winding train (944) 8 6.0 s, 16 4.8 s, 30 5.4 s.
       Own SASS (microc 5956969) on a 128-CPU EPYC 7B13 + 5060 Ti, a cold start's wall, two runs each: winding train 12
       workers 16.5 s, 16 15.3, 24 14.3, 32 13.9, 48 13.7, 64 13.8; megadv SSL 47.2, 46.4, 45.4, 45.2, 45.2, 45.3) */
    int n = e ? atoi(e) : nwc_cpus() > 2 ? nwc_cpus() - 1 : 1;
    if (!e && n > (own ? 32 : 12)) n = own ? 32 : 12;
    size_t fr = 0, tot = 0;
    if (!own && !cudaMemGetInfo(&fr, &tot) && (double)fr < 1e9 + 3e8 * n) n = fr > 1e9 ? (int)(((double)fr - 1e9) / 3e8) : 0;
    if (n > 64) n = 64;
    if (n < 2) return;
    int in[2], out[2];
    if (pipe2(in, O_CLOEXEC)) return;
    if (pipe2(out, O_CLOEXEC)) {
        close(in[0]), close(in[1]);
        return;
    }
    int cnt = 0;
    for (char **v = environ; *v; v++) cnt++;
    char **env = malloc(sizeof *env * (size_t)(cnt + 4));
    int j = 0;
    for (char **v = environ; *v; v++)
        if (strncmp(*v, "NWC_PRECOMPILE", 14) && strncmp(*v, "MCUDA_THREADS=", 14)) env[j++] = *v;
    env[j++] = (char *)"NWC_PRECOMPILE_WORKER=1";
    /* (each worker's mcuda threads: the workers are the parallelism, one a core; NWC_JIT_WTHREADS=n: n each) */
    static char wt[48];
    snprintf(wt, sizeof wt, "MCUDA_THREADS=%d", getenv("NWC_JIT_WTHREADS") ? atoi(getenv("NWC_JIT_WTHREADS")) : 1);
    env[j++] = wt;
    if (own) env[j++] = (char *)"NWC_PRECOMPILE_OWN=1";
    env[j] = nullptr;
    char *argv[] = {(char *)"nwc-precompile", nullptr};
    for (int i = 0; i < n; i++) {
        const pid_t pid = nwc_spawn_io("/proc/self/exe", argv, env, !getenv("NWC_JIT_VERBOSE"), in[0], out[1]);   /* (mcuda reports every kernel) */
        if (pid > 0) pool.pid[pool.n++] = pid;
    }
    free(env);
    close(in[0]), close(out[1]);
    pool.wfd = in[1], pool.rfd = out[0], pool.seq0 = pool.nseq;
    fcntl(pool.wfd, F_SETFL, O_NONBLOCK);   /* (pool_pump writes what fits) */
#ifdef F_SETPIPE_SZ
    fcntl(pool.wfd, F_SETPIPE_SZ, 1 << 20);   /* (a step's records at once - ~1000 kernels - while nothing pumps: ov_) */
#endif
    if (!pool.n) close(pool.wfd), close(pool.rfd);
    pool.own = own;
}
/* the kernels of these modules that the caches do not hold, compiled into them by the workers */
/* a PTX module's kernels: its .entry definitions (a declaration, ending in ';', is not one: counted, every kernel was sent
   to the workers twice, the second time for nothing) */
static int ptx_nkern(const char *ptx)
{
    int nk = 0;
    for (const char *q = ptx; (q = strstr(q, ".entry ")); q++) {
        const char *e = strchr(q, '\n');
        const char *c = e ? e : q + strlen(q);
        while (c > q && (c[-1] == ' ' || c[-1] == '\r')) c--;
        nk += c > q && c[-1] != ';';
    }
    return nk;
}
static void cu_precompile_many(char *const *paths, struct __mcuda_module *const *mods, int nmod, int nkern)
{
    const double jt0 = nwc_wall();
    nwc_jt.npre++;
    int *pend = malloc(sizeof *pend * (size_t)(nmod ? nmod : 1)), np = 0;
    for (int i = 0; i < nmod; i++) {
        pend[i] = __mcuda_precompile_pending(mods[i]);
        np += pend[i] < 0 ? nkern : pend[i];
    }
    if (np > 2) pool_open();   /* (one or two: left to the first launch) */
    if (np > 2 && pool.n) {
        nwc_jt.nprek += np;
        const int s0 = pool.nseq;
        for (int i = 0; i < nmod; i++) {
            if (!pend[i]) continue;
            int nk = 0;
            nk = ptx_nkern(mods[i]->ptx);
            for (int it = 0; it < nk; it++) pool_submit(it, nk, paths[i]);
        }
        while (!pool_done(s0, pool.nseq)) pool_pump(1000);
    }
    free(pend);
    nwc_jt.pre += nwc_wall() - jt0;
}
static void cu_precompile(const char *path, struct __mcuda_module *m, int nkern)
{
    cu_precompile_many((char *const[]){(char *)path}, (struct __mcuda_module *const[]){m}, 1, nkern);
}

/* A cold build's precompile not waited for (NWC_JIT_OVERLAP, own SASS): its kernels sent to the workers, each module's range
   of sequence numbers in q (2 a module), and the first run launches each part's kernels once that part is made (ov_wait) -
   the GPU runs the first parts while the workers make the rest (winding train cold: the SASS 10.3 s, the step 2.1 s;
   megadv SSL: 9.8 s and 7.9 s, RTX 5060 Ti). 0: nothing was sent (all made, or no workers): nothing to wait for. */
static int ov_on(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("NWC_JIT_OVERLAP") || strcmp(getenv("NWC_JIT_OVERLAP"), "0");
    return on && pool.n && pool.own;
}
static int cu_precompile_start(char *const *paths, struct __mcuda_module *const *mods, int nmod, int *q)
{
    int np = 0;
    for (int i = 0; i < nmod; i++) {
        q[2 * i] = q[2 * i + 1] = pool.nseq;
        const int pend = __mcuda_precompile_pending(mods[i]);
        if (!pend) continue;
        const int nk = ptx_nkern(mods[i]->ptx);
        for (int it = 0; it < nk; it++) pool_submit(it, nk, paths[i]);
        q[2 * i + 1] = pool.nseq, np += pend < 0 ? nk : pend;
    }
    if (!np) return 0;
    nwc_jt.npre++, nwc_jt.nprek += np;
    pool_pump(0);
    return 1;
}

/* generated CPU kernels take their math from this program through a table (emit.c) */
#include <math.h>
struct nwc_libm { float (*expf)(float), (*logf)(float), (*sqrtf)(float), (*tanhf)(float), (*sinf)(float), (*cosf)(float),
    (*floorf)(float), (*truncf)(float), (*rintf)(float), (*erff)(float); };
static const struct nwc_libm libm = {expf, logf, sqrtf, tanhf, sinf, cosf, floorf, truncf, rintf, erff};

static int backend = -1;
static jprog **tab;
static size_t tabcap, tabn;
/* The memory given back to the driver, the last ranges of it: a captured graph holds the allocations it was captured with, not
   their addresses. One freed and another made at the same address (the shared arena grown) looks like the same binding; Linux's
   driver replays such a graph on whatever is mapped there now, Windows' refuses it ("invalid argument") */
static struct { const char *p; size_t n; } gfree[64];
static uint64_t ngfree;
void nwc_gfreed(const void *p, size_t n)
{
    const uint64_t k = __atomic_fetch_add(&ngfree, 1, __ATOMIC_RELAXED) % 64;
    gfree[k].p = p, gfree[k].n = n;
}
static int gfreed_since(uint64_t seen, void *const *b, int n)   /* one of b[0 .. n) in a range freed since seen */
{
    if (ngfree - seen > 64) return 1;
    for (uint64_t k = seen; k < ngfree; k++)
        for (int i = 0; i < n; i++)
            if ((const char *)b[i] >= gfree[k % 64].p && (const char *)b[i] < gfree[k % 64].p + gfree[k % 64].n) return 1;
    return 0;
}
static struct { void *ptr; size_t bytes; int users; } sharena;   /* (the arena the GPU programs share: arena_alloc) */
/* every program on the shared arena, the cached steps' and the trials' (prec.c, joint.c: built outside the cache), each pointed at
   a grown arena: a trial program kept across another's build (joint.c's candidate, then its A/B's f32 reference, larger) had
   uploaded its inputs into the freed arena (joint_gopt's intermittent SIGSEGV in the input upload, the driver taking the freed
   device address for host memory) */
static jprog **shp;
static int nshp, capshp;
static size_t esize(nt_dtype dt);
static int64_t dev_reads, dev_nreads;   /* step results kept on the device (nt_read's: a root of kind 2) */
/* what this process holds on the device besides the persistent tensors, for a step that does not fit (plan.c): the arenas
   and output copies of the programs held (each keeps its arena until nwc_jit_reset or its eviction), results kept on the
   device, the precompile workers */
void nwc_dev_held(char *buf, size_t n)
{
    int64_t ar = 0, os = 0;
    int np = 0, npa = 0;
    for (size_t i = 0; i < tabcap; i++) {
        const jprog *p = tab ? tab[i] : nullptr;
        if (!p || p->backend != BK_GPU) continue;
        np++;
        if (p->arena && !p->ashared) ar += (int64_t)p->arena_bytes, npa++;
        for (int r = 0; p->oside && r < p->nroot; r++)
            if (p->oside[r]) os += (int64_t)p->slot[p->root[r].slot].numel * esize(p->slot[p->root[r].slot].dt);
        for (int q = 0; p->iside && q < p->nslot; q++)
            if (p->iside[q]) os += (int64_t)p->slot[q].numel * esize(p->slot[q].dt);
    }
    snprintf(buf, n, "%d programs held, %d with arenas of their own of %.2f GB in all, a shared arena of %.2f GB (%d programs), %.2f GB of their output and input copies, %lld results kept on the device "
                     "(%.2f GB), %d precompile workers%s",
             np, npa, ar / 1e9, sharena.bytes / 1e9, sharena.users, os / 1e9, (long long)dev_nreads, dev_reads / 1e9, pool.n, pool.n && !pool.own ? " (each with a context)" : "");
}
static nwc_jit_stats stats;

/* NWC_BACKEND, else the GPU when mcuda runs on one (a device there and MCUDA_BACKEND not cpu), else the CPU */
const char *mcuda_backend(void);
int nwc_backend_default(void)
{
    const char *e = getenv("NWC_BACKEND"), *m = getenv("MCUDA_BACKEND");
    if (e && *e) {
        const int b = !strcmp(e, "cpu") ? BK_CPU : !strcmp(e, "gpu") ? BK_GPU : !strcmp(e, "ref") ? BK_REF : -1;
        if (b < 0) nwc_fail("NWC_BACKEND=%s: ref, cpu or gpu", e);
        return b;
    }
    if (m && !strcmp(m, "cpu")) return BK_CPU;
    return !strcmp(mcuda_backend(), "gpu") ? BK_GPU : BK_CPU;
}
int nwc_backend(void)
{
    if (backend < 0) backend = nwc_backend_default();
    return backend;
}
void nwc_set_backend(int b) { backend = b; }
nwc_jit_stats nwc_jit_get_stats(void) { return stats; }

thread_local size_t nwc_asked;   /* (the bytes last asked of the driver in this thread: jit.h's NWC_ASKED) */
/* a refused allocation: what it was for, how much, and what there is */
[[noreturn]] void nwc_refused(const char *what)
{
    const double n = (double)nwc_asked * 1e-9;
    size_t fr = 0, tot = 0;
    char held[400];
    (void)cudaGetLastError();
    cudaMemGetInfo(&fr, &tot);
    nwc_dev_held(held, sizeof held);
    nwc_fail("%s: %.3f GB refused (the card: %.2f GB free of %.2f; the host: %.1f GB available); %s", what, n, (double)fr * 1e-9, (double)tot * 1e-9, (double)nwc_host_avail() * 1e-9, held);
}
static void ck(cudaError_t e, const char *what)
{
    if (e == cudaErrorMemoryAllocation) nwc_refused(what);
    if (e) nwc_fail("%s: CUDA error %d (%s)", what, (int)e, cudaGetErrorString(e));
}
/* ---- the step word (stochastic rounding keyed by the step: graph.c nwc_sr_step, mxq.inc nwc_srs): a device's 8 bytes, its
   address a kernel's parameter (NWC_PV_SR), the step uploaded before each run (nwc_sr_upload; a captured graph keeps the
   address). sr_none: a null address, the seeds as they are (the tuners) ---- */
static unsigned long long sr_none, sr_addr[64];
static int sr_used;
static unsigned long long sr_word(void)
{
    int dev = 0;
    cudaGetDevice(&dev);
    return dev >= 0 && dev < 64 ? sr_addr[dev] : 0;
}
void nwc_sr_upload(void *stream)
{
    if (!sr_used) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return;
    static uint64_t val[64];
    if (!sr_addr[dev]) {
        void *m = nullptr;
        ck(cudaMalloc(&m, 8), "step word");
        sr_addr[dev] = (unsigned long long)(uintptr_t)m;
    }
    val[dev] = nwc_sr_step();
    ck(cudaMemcpyAsync((void *)(uintptr_t)sr_addr[dev], &val[dev], 8, cudaMemcpyHostToDevice, (cudaStream_t)stream), "step word upload");
}

/* ---- parameters: a double value for the reference, a float copy per backend ---- */
static size_t pbytes(const nt_node *p) { return (size_t)nwc_numel(p) * (p->dt == NT_U8 ? 1 : p->pbf ? 2 : sizeof(float)); }
size_t nwc_param_bytes(const nt_node *p) { return pbytes(p); }
int nwc_param_sdt(const nt_node *p) { return p->op == OP_PARAM && p->pbf ? ST_BF16 : (int)p->dt; }

static void retire(void);
static uint64_t nwc_pver = 1;   /* (parameters' device copies changed so many times: an upload, a step's assignments; jprog kver) */
static float *host_copy(nt_node *p)
{
    const int64_t n = nwc_numel(p);
    retire();
    if (!p->hbuf && !(p->hbuf = malloc(pbytes(p) ? pbytes(p) : 4))) nwc_fail("out of memory: the host copy of a parameter (%zu bytes)", (size_t)pbytes(p));
    if (!(p->fresh & NWC_F_H)) {
        if (p->fresh & NWC_F_D) ck(cudaMemcpy(p->hbuf, p->dbuf, pbytes(p), cudaMemcpyDeviceToHost), "parameter download");
        else {
            nwc_param_fill(p);
            if (p->dt == NT_U8)
                for (int64_t i = 0; i < n; i++) ((uint8_t *)p->hbuf)[i] = (uint8_t)p->val[i];
            else if (p->pbf)
                for (int64_t i = 0; i < n; i++) ((uint16_t *)p->hbuf)[i] = nwc_f2bf((float)p->val[i]);
            else
                for (int64_t i = 0; i < n; i++) p->hbuf[i] = (float)p->val[i];
        }
        p->fresh |= NWC_F_H;
    }
    return p->hbuf;
}
static void *dev_copy(nt_node *p)
{
    if (!p->dbuf && pool.n && cudaMalloc(&p->dbuf, pbytes(p) ? pbytes(p) : 4) != cudaSuccess) {
        /* (the precompile workers' contexts hold GPU memory - the build's check counts only the arena: a cold primus step on a
           16 GB card, its parameters short. Closed, then once more) */
        p->dbuf = nullptr;
        cudaGetLastError();
        pool_close("a parameter's device memory");
    }
    if (!p->dbuf) ck(cudaMalloc(&p->dbuf, pbytes(p) ? pbytes(p) : 4), "parameter alloc");
    if (!(p->fresh & NWC_F_D)) {
        retire();
        ck(cudaMemcpy(p->dbuf, host_copy(p), pbytes(p), cudaMemcpyHostToDevice), "parameter upload");
        p->fresh |= NWC_F_D, nwc_pver++;
    }
    return p->dbuf;
}
void *nwc_dev_copy(nt_node *p) { return dev_copy(p); }
float *nwc_host_copy(nt_node *p) { return host_copy(p); }
void nwc_sync_val(nt_node *p)
{
    if (p->op != OP_PARAM || p->fresh & NWC_F_VAL || !p->fresh) return;
    const float *h = host_copy(p);
    for (int64_t i = 0, n = nwc_numel(p); i < n; i++)
        p->val[i] = p->dt == NT_U8 ? ((const uint8_t *)h)[i] : p->pbf ? nwc_bf2f(((const uint16_t *)h)[i]) : h[i];
    p->fresh |= NWC_F_VAL;
}
void nwc_param_dirty_val(nt_node *p) { p->fresh = NWC_F_VAL; }
void nwc_param_take(nt_node *p, float *h)
{
    if (p->op != OP_PARAM) nwc_fail("nwc_param_take: not a parameter");
    retire();
    if (p->pbf) {   /* (floats, made bf16 in place: element i's 2 bytes land below the floats not yet read) */
        uint16_t *b = (uint16_t *)h;
        for (int64_t i = 0, n = nwc_numel(p); i < n; i++) b[i] = nwc_f2bf(h[i]);
    }
    free(p->hbuf);
    p->hbuf = h, p->fresh = NWC_F_H, p->pinit = 0;
}

void nwc_jit_free_node(nt_node *t)
{
    if (t->op == OP_PARAM) {
        free(t->hbuf);
        if (t->dbuf) nwc_gfreed(t->dbuf, pbytes(t)), cudaFree(t->dbuf);
        t->hbuf = nullptr, t->dbuf = nullptr;
        nwc_dp_free_node(t);
    }
    if (t->xbuf) {
        if (t->xdev) nwc_gfreed(t->xbuf, t->xdbytes), cudaFree(t->xbuf), dev_reads -= (int64_t)t->xdbytes, dev_nreads--, t->xdbytes = 0;
        else free(t->xbuf);
        t->xbuf = nullptr;
    }
    if (!t->rawref) nwc_raw_free(t->raw);
    t->raw = nullptr;
}

/* nt_host_alloc's blocks (page-locked on the GPU): a destination inside one takes the device's copy directly. A loader's threads
   allocate and free while the step runs: hmu guards the list (not the driver's calls, which are slow and safe) */
typedef struct { char *p; size_t n; int pinned; } hblk;
static hblk *hbs;
static int nhb, caphb;
static pthread_mutex_t hmu = PTHREAD_MUTEX_INITIALIZER;
void *nt_host_alloc(size_t n)
{
    hblk h = {nullptr, n ? n : 1, 0};
    if (nwc_backend() == BK_GPU && !cudaMallocHost((void **)&h.p, h.n)) h.pinned = 1;
    else h.p = malloc(h.n);
    if (!h.p) nwc_fail("nt_host_alloc: out of memory (%zu bytes)", n);
    pthread_mutex_lock(&hmu);
    if (nhb == caphb) hbs = realloc(hbs, (size_t)(caphb = caphb ? 2 * caphb : 8) * sizeof *hbs);
    hbs[nhb++] = h;
    pthread_mutex_unlock(&hmu);
    return h.p;
}
void nt_host_free(void *p)
{
    hblk h = {nullptr, 0, 0};
    pthread_mutex_lock(&hmu);
    for (int i = 0; i < nhb; i++)
        if (hbs[i].p == p) {
            h = hbs[i], hbs[i] = hbs[--nhb];
            break;
        }
    pthread_mutex_unlock(&hmu);   /* (off the list before it is freed: the address may be handed out again at once) */
    if (h.pinned) nwc_gfreed(p, h.n), cudaFreeHost(p);
    else free(p);
}
/* raw output destinations (nt_out_u8): a step's value delivered as its own bytes, not as floats */
static struct { const char *p; size_t n; } rawd[16];
static int nrawd;
void nwc_rawdst_add(const void *p, size_t n)
{
    for (int i = 0; i < nrawd; i++)
        if (rawd[i].p == p) { rawd[i].n = n; return; }
    if (nrawd == 16) nwc_fail("nt_out_u8: more than 16 byte destinations (nt_out_u8_done)");
    rawd[nrawd].p = p, rawd[nrawd++].n = n;
}
void nwc_rawdst_del(const void *p)
{
    for (int i = 0; i < nrawd; i++)
        if (rawd[i].p == p) rawd[i] = rawd[--nrawd];
}
static int rawdst(const void *p)
{
    for (int i = 0; i < nrawd; i++)
        if ((const char *)p >= rawd[i].p && (const char *)p < rawd[i].p + rawd[i].n) return 1;
    return 0;
}
static int host_pinned(const void *p, size_t n)
{
    int in = 0;
    pthread_mutex_lock(&hmu);
    for (int i = 0; i < nhb && !in; i++) in = hbs[i].pinned && (const char *)p >= hbs[i].p && (const char *)p + n <= hbs[i].p + hbs[i].n;
    pthread_mutex_unlock(&hmu);
    return in;
}

size_t nwc_hstage[2];   /* (page-locked input stages and output buffers of the programs, bytes) */
/* NWC_HOST_REPORT=1: the process's host memory by owner after each of the first steps (and every 20th; =2 every step):
   resident (anon / file), the offloads' pinned rooms (plan.c), nt_host_alloc blocks, the step inputs' buffers (live, idle),
   the programs' input stages and output buffers, the rest (the caller's own: data, loaders; libraries; the allocator's slack) */
static double status_kb(const char *field)
{
    FILE *f = fopen("/proc/self/status", "r");
    char ln[256];
    double b = 0;
    const size_t n = strlen(field);
    while (f && fgets(ln, sizeof ln, f))
        if (!strncmp(ln, field, n) && ln[n] == ':') b = atof(ln + n + 1) * 1024;
    if (f) fclose(f);
    return b;
}
static size_t rawidle, rawlive, rawpeak;
void nwc_host_report(void)
{
    static int on = -1, step;
    if (on < 0) on = getenv("NWC_HOST_REPORT") ? atoi(getenv("NWC_HOST_REPORT")) : 0;
    step++;
    if (on <= 0 || (on == 1 && step > 4 && step % 20)) return;
    double ha = 0, hp = 0;
    pthread_mutex_lock(&hmu);
    for (int i = 0; i < nhb; i++) {
        if (hbs[i].pinned) hp += (double)hbs[i].n;
        else ha += (double)hbs[i].n;
    }
    pthread_mutex_unlock(&hmu);
    const double rss = status_kb("VmRSS"), hwm = status_kb("VmHWM"), an = status_kb("RssAnon"), fi = status_kb("RssFile"), sh = status_kb("RssShmem"),
                 pin = (double)nwc_plan_pin_bytes(), raw = (double)(rawlive + rawidle), st = (double)(nwc_hstage[0] + nwc_hstage[1]),
                 known = pin + ha + hp + raw + st;
    fprintf(stderr, "nwc host: step end %d: resident %.2f GB (peak %.2f; anon %.2f, file %.2f, shmem %.2f): offload rooms %.2f, nt_host_alloc %.2f "
            "(%.2f pinned), step inputs %.2f (live %.2f, idle %.2f, most live %.2f), input stages %.2f, output buffers %.2f; the rest %.2f GB\n",
            step, rss / 1e9, hwm / 1e9, an / 1e9, fi / 1e9, sh / 1e9, pin / 1e9, (ha + hp) / 1e9, hp / 1e9, raw / 1e9, rawlive / 1e9, rawidle / 1e9,
            rawpeak / 1e9, nwc_hstage[0] / 1e9, nwc_hstage[1] / 1e9, (rss - known) / 1e9);
}
/* the live and the idle input buffers; idle ones are kept up to 1 GiB in all, or the most ever live at once (a step's inputs:
   dino_train's 3.2 GB target at 256^3 was pinned afresh every step, 2 s) */
typedef struct { void *p; size_t n; int pinned, idle, held; } rawbuf;
static rawbuf *raws;
static int nraw, capraw, rawhold;   /* rawhold: a step is in flight (nt_step_end_async); the buffers freed meanwhile are held */
void *nwc_raw_alloc(size_t n)
{
    if (!n) n = 1;
    for (int i = 0; i < nraw; i++)
        if (raws[i].idle && raws[i].n == n) {
            raws[i].idle = 0, rawidle -= n, rawlive += n;
            if (rawlive > rawpeak) rawpeak = rawlive;
            return raws[i].p;
        }
    rawbuf r = {nullptr, n, 0, 0, 0};
    if (nwc_backend() == BK_GPU && !cudaMallocHost(&r.p, n)) r.pinned = 1;
    else r.p = malloc(n);
    if (!r.p) nwc_fail("out of memory (%zu bytes)", n);
    if (nraw == capraw) raws = realloc(raws, (size_t)(capraw = capraw ? 2 * capraw : 16) * sizeof *raws);
    raws[nraw++] = r;
    rawlive += n;
    if (rawlive > rawpeak) rawpeak = rawlive;
    return r.p;
}
void nwc_raw_free(void *p)
{
    if (!p) return;
    for (int i = 0; i < nraw; i++)
        if (raws[i].p == p) {
            if (rawhold) {   /* (its upload may still be in flight) */
                raws[i].held = 1;
                return;
            }
            raws[i].idle = 1, rawidle += raws[i].n, rawlive -= raws[i].n;
            /* over budget: drop the other idle buffers, oldest first */
            const size_t budget = rawpeak > (1ull << 30) ? rawpeak : (1ull << 30);
            for (int j = 0; j < nraw && rawidle > budget; j++)
                if (raws[j].idle && j != i) {
                    if (raws[j].pinned) nwc_gfreed(raws[j].p, raws[j].n), cudaFreeHost(raws[j].p);
                    else free(raws[j].p);
                    rawidle -= raws[j].n, raws[j--] = raws[--nraw];
                    if (i == nraw) i = j + 1;
                }
            return;
        }
    free(p);
}

/* ---- GEMM schedules (GPU): NWC_GEMM=f32|tf32|bf16 picks the instruction (default f32); each kernel's tile is chosen by
   timing the candidates on the device, once per kernel source and device, kept in <cache>/tune (NWC_TUNE=0: the first) ---- */
static gprec gemm_prec(void)
{
    const char *e = getenv("NWC_GEMM");
    if (!e || !strcmp(e, "f32")) return GP_F32;
    if (!strcmp(e, "tf32")) return GP_TF32;
    if (!strcmp(e, "bf16")) return GP_BF16;
    nwc_fail("NWC_GEMM=%s: f32, tf32 or bf16", e);
}
static double wall(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static uint64_t fnv1(const char *s, uint64_t h)
{
    for (; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    return h;
}

/* the order an operand's elements are best loaded in: 1 (k fastest) where its buffer is contiguous along k, 0 where along
   the row (variable rv), else dflt */
static int op_ord(const kern *k, int root, int rv, int64_t rext, int dflt)
{
    const int l = nwc_first_load(&k->p, root, 0);
    if (l < 0 || rext < 2 || k->gk < 2) return dflt;
    int64_t v[2 * NT_MAXDIM + 4] = {0};
    v[rv] = 0, v[3] = 0;
    const int ix = k->p.x[l].b;
    const int64_t i0 = nwc_ieval(&k->p, ix, v);
    v[3] = 1;
    const int64_t dk = nwc_ieval(&k->p, ix, v) - i0;
    v[3] = 0, v[rv] = 1;
    const int64_t dr = nwc_ieval(&k->p, ix, v) - i0;
    return dk == 1 ? 1 : dr == 1 ? 0 : dflt;
}

/* without timing: each operand read in the order its buffer lies in memory (op_ord; A along k, B along n when unclear), and
   the largest tile that still gives every SM two blocks, else the smallest */
/* the largest tile area the heuristic takes (timed on an RTX 5060 Ti: 64x128 bf16 tiles 1.3-1.5x faster than 128x128 on
   1024-1280 x 1024-5184 products, 64x64 f32 ones 1.5x faster than 128x128) */
/* the largest tile the heuristic takes: the block-scaled ring's (warps of 64 x 64, emit.c gemm_candidates' tq: only a GEMM of
   rounded-once e4m3 / e2m1 operands has them) up to 128 x 256 - the ink ViT's e4m3 GEMMs on the RTX 5060 Ti (vast job 651),
   13829 rows: fc1 x 6912 x 480 2.17 ms at 128 x 64 (its pick before) -> 1.24 at 128 x 256 (bf16 2.51), fc2 x 480 x 3456 1.91 ->
   1.18 (bf16 1.31), qkv x 1440 x 480 0.64 -> 0.52 (bf16 0.58), proj x 480 x 480 0.26 -> 0.19; the tuner's pick at all four */
static int gring(const gcfg *c) { return c->prec == GP_BF16 && c->bm / c->tm == 64 && c->bn / c->tn == 64; }   /* (its operands' order moot: codes copied as they lie) */
static int gcap(const gcfg *c)
{
    if (gring(c)) return 128 * 256;
    return c->prec == GP_F32 ? 64 * 64 : c->prec == GP_TC5 ? 128 * 256 : 64 * 128;
}
static int heuristic(const kern *k, const gcfg *c, int nc, int sms)
{
    int best = nwc_gemm_short(k, c, nc, sms);
    if (best >= 0) return best;
    double area = 0;
    const char *eo = getenv("NWC_GEMM_ORD");
    int ao = eo && !strcmp(eo, "0") ? 1 : op_ord(k, k->ga, 1, k->gm, 1), bo = eo && !strcmp(eo, "0") ? 0 : op_ord(k, k->gbx, 2, k->gn, 0);
    /* a long-K product of small sides (a 1^3 conv's weight gradient over the voxels: 32 x 65 x 7M, 256 x 56 x 885K) loads both
       operands k fastest, whatever their layout, and takes the tile that pads least among equal areas: winding's eight at 192^3
       44 -> 17 ms a step on the RTX PRO 4500 (32 x 65: 23.1 -> 7.9 ms; the row-fastest load leaves its warps waiting on
       memory one k-step at a time). NWC_GEMM_LONGK=0: off */
    const char *el = getenv("NWC_GEMM_LONGK");
    const int lk = !(el && !strcmp(el, "0")) && k->gk >= 64 * (k->gm > k->gn ? k->gm : k->gn);
    if (lk) ao = bo = 1;
    if (eo && strlen(eo) == 2) ao = eo[0] == '1', bo = eo[1] == '1';   /* (debugging: NWC_GEMM_ORD=ab forces both) */
    /* the tile's area within the matrix, among tiles at most half empty (a 13-row product: 16-row tiles, not 128), counting the
       blocks of split-K (ksplit): a long-K product with few output tiles takes big tiles split along K, not small ones */
    for (int i = 0; i < nc; i++) {
        if (c[i].qs || ((c[i].aord != ao || c[i].bord != bo) && !gring(&c[i])) || c[i].bm * c[i].bn > gcap(&c[i]) || !nwc_gemm_ok(k, &c[i])) continue;   /* (qs: the tuner's alone) */
        const double blocks = (double)((k->gm + c[i].bm - 1) / c[i].bm) * (double)((k->gn + c[i].bn - 1) / c[i].bn) * (double)k->gb * c[i].split;
        const double a = (double)(c[i].bm < k->gm ? c[i].bm : k->gm) * (double)(c[i].bn < k->gn ? c[i].bn : k->gn);
        if (blocks >= 2.0 * sms && 2 * a >= (double)c[i].bm * c[i].bn &&
            (a > area || (lk && a == area && c[i].bm * c[i].bn < c[best].bm * c[best].bn)))
            best = i, area = a;
    }
    if (best >= 0) return best;
    /* every tile with blocks enough more than half empty (a side under 16 or 32): the fullest tile, then the largest - the
       largest alone took 128 x 64 for a 9 x 32 product (the 9-channel head's 1^3 weight gradient over 16.7M voxels, S2 on a
       5090: 3.3 ms, 5x its floor) and for 1 x 134M x 27. NWC_GEMM_FULL=0: the largest */
    const char *ef = getenv("NWC_GEMM_FULL");
    const int full = !(ef && !strcmp(ef, "0"));
    double fill = 0;
    for (int i = 0; i < nc; i++) {
        if (c[i].qs || ((c[i].aord != ao || c[i].bord != bo) && !gring(&c[i])) || c[i].bm * c[i].bn > gcap(&c[i]) || !nwc_gemm_ok(k, &c[i])) continue;
        const double blocks = (double)((k->gm + c[i].bm - 1) / c[i].bm) * (double)((k->gn + c[i].bn - 1) / c[i].bn) * (double)k->gb * c[i].split;
        const double a = (double)c[i].bm * c[i].bn;
        const double fl = full ? (double)(c[i].bm < k->gm ? c[i].bm : k->gm) * (double)(c[i].bn < k->gn ? c[i].bn : k->gn) / a : 0;
        if (blocks >= 2.0 * sms && (fl > fill || (fl == fill && a > area))) best = i, area = a, fill = fl;
    }
    if (best >= 0) return best;
    for (int i = 0; i < nc; i++)
        if (!c[i].qs && c[i].aord == ao && c[i].bord == bo && nwc_gemm_ok(k, &c[i]) && (best < 0 || (double)c[i].bm * c[i].bn < area)) best = i, area = (double)c[i].bm * c[i].bn;
    return best < 0 ? 0 : best;
}

/* ---- what the tuners share: a kernel's roofline floor, the search's knobs, neighbours' picks, the model's log ----
   The tuners rank their candidates by a cost model before compiling any, compile and time them best-ranked first in
   batches, and stop early: NWC_TUNE_CAP candidates a kernel at most (default 8), NWC_TUNE_PATIENCE in a row that do not
   beat the best by 2 % (default 3), or the best within NWC_TUNE_ROOF of the kernel's roofline floor (default 1.05);
   NWC_TUNE_BATCH a kernel compiled at once (default 4). The first candidate is the pick of the nearest kernel of the same
   family the cache has tuned (tune/gemm-nbr, tune/conv-nbr), when there is one: often the answer. NWC_TUNE_LOG=file: a line
   for each candidate timed (kernel, its rank by the model, its time) to correct the model by. */
static char *tune_path(const char *key);
static double prog_floor(const jprog *p);
static struct __mcuda_module *ptx_module(const char *ptxp);
static double mac_rate(int bf, const char *name);
/* the rate of a kernel's class (nwc_conv_bf: 0 f32, 1 bf16, 2 e4m3 / mxf8, 3 e2m1 / kind::mxf4): mxf4 twice mxf8's (sm_120 GeForce,
   vast job 730: 325 vs 163 TFLOPS; tcgen05 the same ratio) - it took bf16's rate, its floors 4x too high (mxf4 convs read x0.4-0.7,
   job 1254) */
static double mac_of(const double rate[3], int bf) { return bf >= 3 ? 2 * rate[2] : rate[bf == 2 ? 2 : bf ? 1 : 0]; }
/* (slack: the memory 1.2 x and the clock 1.5 x the driver's, for a floor no run goes under; else the driver's own) */
static double kern_roof(const kern *k, int slack)
{
    static double bw, mac, rate[3];
    static int init;
    if (!init) {
        init = 1;
        struct cudaDeviceProp dp;
        int bus = 0;
        if (!cudaGetDeviceProperties(&dp, 0) && !cudaDeviceGetAttribute(&bus, (enum cudaDeviceAttr)37, 0) && bus && dp.clockRate) {
            bw = (double)dp.memoryClockRate * 1e3 * 2 * bus / 8, mac = dp.clockRate * 1e3 * dp.multiProcessorCount;
            for (int i = 0; i < 3; i++) rate[i] = i == 2 ? 1024 : i ? 256 : 128;
            if (nwc_gpu_arch() >= 1200 && nwc_gpu_arch() < 1300)   /* (sm_120: the measured rates, mac_rate's) */
                for (int i = 0; i < 3; i++) rate[i] = mac_rate(i, dp.name);
        }
    }
    if (!bw) return 0;
    const int gbf = gemm_prec() == GP_BF16;
    const int bf = k->kind == K_CONV ? k->rbf : k->kind == K_GEMM ? (k->gmx && nwc_gpu_has(GPU_MXMMA) ? 2 : gbf && !k->dfma) : 0;
    const double fm = k->rbytes / (slack ? 1.2 * bw : bw), fc = k->rmacs / ((slack ? 1.5 * mac : mac) * mac_of(rate, bf));
    return fm > fc ? fm : fc;
}
static double kern_floor(const kern *k) { return kern_roof(k, 1); }
double nwc_kern_floor(const kern *k) { return kern_floor(k); }
double nwc_kern_rated(const kern *k) { return kern_roof(k, 0); }
static int tknob(const char *name, int dflt)
{
    const char *e = getenv(name);
    return e && *e ? atoi(e) : dflt;
}
static double troof(void)
{
    const char *e = getenv("NWC_TUNE_ROOF");
    return e && *e ? atof(e) : 1.05;
}
static void tune_log(const char *what, int i, int rank, double score, double t)
{
    static FILE *f;
    static int tried;
    if (!tried++ && getenv("NWC_TUNE_LOG")) f = fopen(getenv("NWC_TUNE_LOG"), "a");
    if (f) fprintf(f, "%s %d rank %d model %.4g ms %.4f\n", what, i, rank, score, t * 1e3), fflush(f);
}
/* neighbours: "family f0 f1 f2 v0 .. v8" lines (a GEMM: precision, log m n k, the pick's tile; a conv: its family, log
   channels in, out, voxels, the pick's parameters), appended as kernels are tuned */
typedef struct { int fam; double f[3]; int v[9]; } tnbr;
static char *nbr_path(const char *name)   /* (one file a GPU architecture: a neighbour's pick is the same GPU's) */
{
    char nm[64];
    snprintf(nm, sizeof nm, "%s-%d", name, nwc_gpu_arch());
    return tune_path(nm);
}
static tnbr *nbr_load(const char *name, int *n)
{
    char *path = nbr_path(name);
    FILE *f = fopen(path, "r");
    free(path);
    tnbr *a = nullptr;
    *n = 0;
    if (!f) return nullptr;
    tnbr x;
    while (fscanf(f, "%d %lf %lf %lf %d %d %d %d %d %d %d %d %d", &x.fam, &x.f[0], &x.f[1], &x.f[2], &x.v[0], &x.v[1], &x.v[2], &x.v[3], &x.v[4],
                  &x.v[5], &x.v[6], &x.v[7], &x.v[8]) == 13)
        a = realloc(a, sizeof *a * (size_t)(*n + 1)), a[(*n)++] = x;
    fclose(f);
    return a;
}
static void nbr_add(const char *name, int fam, const double f[3], const int v[9])
{
    char *path = nbr_path(name);
    FILE *o = fopen(path, "a");
    free(path);
    if (!o) return;
    fprintf(o, "%d %.4f %.4f %.4f %d %d %d %d %d %d %d %d %d\n", fam, f[0], f[1], f[2], v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
    fclose(o);
}
/* the nearest (in log shape) of a family, -1 if none */
static int nbr_near(const tnbr *a, int n, int fam, const double f[3])
{
    int b = -1;
    double bd = 1e30;
    for (int i = 0; i < n; i++) {
        if (a[i].fam != fam) continue;
        const double d = fabs(a[i].f[0] - f[0]) + fabs(a[i].f[1] - f[1]) + fabs(a[i].f[2] - f[2]);
        if (d < bd) bd = d, b = i;
    }
    return b;
}

/* ---- shipped picks: what full searches picked on a device (scripts/tunepicks.sh: every kernel of the priority nets searched
   alone, NWC_TUNE_CAP 64), kept in src/tune_picks.inc by the device (its name and SMs) and the kernel's geometry (a conv's
   nwc_conv_geom; a GEMM's shape, precision and operand orders), not its text, so they hold across compilers and emitter
   changes. A kernel the tune cache lacks takes its shipped pick untimed (the cache keeps it) when that is a plan of the
   kernel; the rest are searched. A cold run on such a device so costs about what an untuned one does and runs at the full
   search's speed. NWC_TUNE_SHIPPED=0: none taken (the script's own runs); NWC_TUNE_PICKS=file: each searched kernel's pick
   appended there as the table's lines. Under NWC_TUNE=cached (the gates, warm runs) taken too, the cache not written: the tune
   cache is keyed by the compiler (a winner can be wrong under another: an own-SASS miscompile faulted one), so after each mcc
   bump it is empty until scripts/tunewarm.sh refills it, and without them a cached run took every kernel's default (72 of
   winding infer's 87 convs). Not under fresh. ---- */
static int tune_cache_only(void), tune_fresh(void);
static const char tune_picks_txt[] =
#include "tune_picks.inc"
    ;
typedef struct { char kind; uint64_t geom; int v[NWC_DV]; } tpick;
static uint64_t dev_key(void)
{
    static uint64_t h;
    struct cudaDeviceProp dp;
    if (!h && !cudaGetDeviceProperties(&dp, 0)) h = fnv1(dp.name, 1469598103934665603ull + (uint64_t)dp.multiProcessorCount);
    return h;
}
uint64_t nwc_dev_key(void) { return dev_key(); }
static const int *picks_find(char kind, uint64_t geom)
{
    static tpick *a;
    static int n = -1;
    const char *e = getenv("NWC_TUNE_SHIPPED");
    if ((e && !strcmp(e, "0")) || tune_fresh()) return nullptr;
    if (n < 0) {
        n = 0;
        const uint64_t dev = dev_key();
        for (const char *q = tune_picks_txt; dev && q && *q; q = strchr(q, '\n'), q = q ? q + 1 : q) {
            tpick x;
            unsigned long long d, g;
            if (sscanf(q, " %c %llx %llx %d %d %d %d %d %d %d %d %d", &x.kind, &d, &g, &x.v[0], &x.v[1], &x.v[2], &x.v[3], &x.v[4], &x.v[5], &x.v[6], &x.v[7],
                       &x.v[8]) == 12 && d == dev)
                x.geom = g, a = realloc(a, sizeof *a * (size_t)(n + 1)), a[n++] = x;
        }
    }
    for (int i = 0; i < n; i++)
        if (a[i].kind == kind && a[i].geom == geom) return a[i].v;
    return nullptr;
}
static void picks_note(char kind, uint64_t geom, const int v[NWC_DV])
{
    const char *path = getenv("NWC_TUNE_PICKS");
    FILE *f = path ? fopen(path, "a") : nullptr;
    if (!f) return;
    fprintf(f, "%c %016llx %016llx", kind, (unsigned long long)dev_key(), (unsigned long long)geom);
    for (int i = 0; i < NWC_DV; i++) fprintf(f, " %d", v[i]);
    fprintf(f, "\n");
    fclose(f);
}
static void pick_cache(const char *path, const int *v, int n)   /* (a pick into the tune cache: n values) */
{
    char tp[1400];
    FILE *f = nwc_cache_wopen(path, tp, sizeof tp);
    if (!f) return;
    for (int q = 0; q < n; q++) fprintf(f, "%d%s", v[q], q + 1 < n ? " " : "\n");
    nwc_cache_wclose(f, tp, path);
}

static int tune_cached;   /* the schedule search's candidates: tuned schedules from the cache only, no new tuning */
/* NWC_TUNE=cached: tuned schedules from the cache only, the heuristic's where none is (a run that pays no tuning, as the
   integration gate's smoke: scripts/intgate.sh); NWC_TUNE=fresh: every kernel tuned and every step searched again, the
   cache's picks and schedules ignored (and replaced): the gate's tuned smoke, which runs the tuner whatever is cached;
   NWC_TUNE=gemm / conv: those kernels alone tuned (the others the heuristic's, as NWC_TUNE=0) */
static int tune_cache_only(void)
{
    const char *e = getenv("NWC_TUNE");
    return tune_cached || (e && !strcmp(e, "cached"));
}
static int tune_fresh(void)
{
    const char *e = getenv("NWC_TUNE");
    return !tune_cached && e && !strcmp(e, "fresh");
}
/* what a cached pick holds for beyond its kernel's source and the device: the compiler (a variant that launched under one
   mcc may not under another: registers, shared memory, a miscompile the tuner timed instead of the right kernel) and
   TUNE_EPOCH, raised when what a pick means changes (the candidates' order, the conv parameters). A GEMM's key covers its
   candidate list too (its pick is an index into it). A cache shared across versions (scripts/intgate.sh's warm cache)
   so never applies a pick made for other kernels or another compiler. */
#define TUNE_EPOCH 2
static uint64_t tune_salt(void)
{
    return nwc_mcc_id() * 0x9e3779b97f4a7c15ull + TUNE_EPOCH;
}
static uint64_t gcand_hash(const gcfg *c, int nc)
{
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < nc; i++) {
        const int f[9] = {c[i].bm, c[i].bn, c[i].bk, c[i].tm, c[i].tn, c[i].aord, c[i].bord, (int)c[i].prec, c[i].split};
        for (int j = 0; j < 9; j++) h = (h ^ (uint64_t)(uint32_t)f[j]) * 1099511628211ull;
        if (c[i].qs) h = (h ^ (uint64_t)(0x100 + c[i].qs)) * 1099511628211ull;   /* (a ring depth's: the lists without them hash as before) */
    }
    return h;
}
/* the tuners' scratch: a kernel's own slots, zeroed (index operands read as 0), allocated when it is timed and freed after
   (a whole program's slots at once, unshared, were tens of GB for a ViT's step) */
/* (-1: the device has no room for them (its free memory taken by the step's own arena or other processes): the kernel
   keeps its default schedule, untimed and not cached; the step runs, or fails at its own allocation) */
enum { SCR_GUARD = 256, SCR_FILL = 0xa5 };
/* (the scratch held, and its cap under a memory budget (NWC_VRAM, else the device's): what the budget leaves after what the
   device holds besides the scratch (at least the parameters and optimiser state) and this program's arena, not yet allocated.
   Taken from the device's free memory alone, the tuner of megadv M3's crop programs at 15000M on a 16 GB 5060 Ti held 16.3 GB
   and the step's own allocations failed) */
static size_t scr_held;
static const jprog *scr_p;   /* (the program being tuned: its slots' sizes, for scr_held) */
static int scr_room(const jprog *p, size_t bytes)
{
    const int64_t b = nwc_vram_budget();
    if (b <= 0) return 1;
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return cudaGetLastError(), 1;
    int64_t other = (int64_t)(tot - fr) - (int64_t)scr_held;
    if (other < nwc_persist_bytes()) other = nwc_persist_bytes();
    return (int64_t)(scr_held + bytes) <= b - other - (p->arena ? 0 : (int64_t)p->arena_bytes);
}
static void scr_free1(void **scr, int s)
{
    if (!scr[s]) return;
    cudaFree(scr[s]), scr[s] = nullptr;
    scr_held -= nwc_slot_bytes(&scr_p->slot[s]) + SCR_GUARD;
}
static int scr_take(const jprog *p, void **scr, const int *sl, int ns)
{
    for (int s = 0; s < ns; s++)
        if (!scr[sl[s]]) {
            const size_t bytes = nwc_slot_bytes(&p->slot[sl[s]]) + SCR_GUARD;
            if (!scr_room(p, bytes) || cudaMalloc(&scr[sl[s]], bytes)) {
                static int told;
                cudaGetLastError(), scr[sl[s]] = nullptr;
                if (!told++) fprintf(stderr, "nwc tune: no device memory for the tuner's scratch (%.1f MB) within the budget: kernels keep their default schedules\n", bytes / 1e6);
                return -1;
            }
            scr_held += bytes;
            ck(cudaMemset(scr[sl[s]], 0, bytes - SCR_GUARD), "tune memset");
            ck(cudaMemset((char *)scr[sl[s]] + bytes - SCR_GUARD, SCR_FILL, SCR_GUARD), "tune memset");
        }
    return 0;
}
/* the first of a kernel's slots whose guard (the SCR_GUARD bytes past its end) a candidate wrote, -1 none: a schedule that
   writes out of bounds, never to be picked (a cached winner that did so would corrupt the step's neighbouring buffers) */
static int scr_guard_hit(const jprog *p, void **scr, const int *sl, int ns)
{
    unsigned char g[SCR_GUARD];
    for (int s = 0; s < ns; s++) {
        if (!scr[sl[s]]) continue;
        ck(cudaMemcpy(g, (char *)scr[sl[s]] + nwc_slot_bytes(&p->slot[sl[s]]), SCR_GUARD, cudaMemcpyDeviceToHost), "tune guard");
        for (int j = 0; j < SCR_GUARD; j++)
            if (g[j] != SCR_FILL) return s;
    }
    return -1;
}
static void scr_guard_reset(const jprog *p, void **scr, const int *sl, int ns)
{
    for (int s = 0; s < ns; s++)
        if (scr[sl[s]]) ck(cudaMemset((char *)scr[sl[s]] + nwc_slot_bytes(&p->slot[sl[s]]), SCR_FILL, SCR_GUARD), "tune guard");
}
static void scr_drop(void **scr, const int *sl, int ns)
{
    for (int s = 0; s < ns; s++)
        scr_free1(scr, sl[s]);
}

/* the GEMMs: each kernel's candidates in one module, timed on scratch buffers. All of a program's untuned GEMMs at once:
   their modules compiled side by side (nwc_cc_many) and by the workers, then timed in turn; kernels of the same source
   (identical layers) searched once */
static void tune(jprog *p, void **scratch)
{
    const gprec prec = gemm_prec();
    const int tuning = !getenv("NWC_TUNE") || (strcmp(getenv("NWC_TUNE"), "0") && strcmp(getenv("NWC_TUNE"), "conv"));
    struct cudaDeviceProp dp;
    cudaGetDeviceProperties(&dp, 0);
    typedef struct {
        int i, nc, lead, pick, ord[64], nord, next, miss, on, rc[64], rn;   /* ord: the candidates by the model; rc: this round's */
        const char *rname[64];   /* this round's candidates' kernel names (nwc_kcanon) */
        int fol, h0;   /* fol: the job of the same shape it follows (its pick tried against the heuristic's, after), else -1 */
        uint64_t geom;   /* (shipped picks) */
        double best, bound, score[64];
        gcfg cand[64];
        char path[1300];
    } gjob;
    int nnb = 0;
    tnbr *nb = nullptr;
    int nbl = 0;
    gjob *G = nullptr;
    int ng = 0;
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        if (k->kind != K_GEMM) continue;
        gcfg cand[64];
        const gprec kp = k->dfma ? GP_F32 : prec;   /* (nt_matmul_f32) */
        const int nc = nwc_gemm_candidates(k, kp, dp.multiProcessorCount, cand, 64);
        const int h0 = heuristic(k, cand, nc, dp.multiProcessorCount);
        p->cfg[i] = cand[h0];
        if (getenv("NWC_GEMM_CAND")) {   /* (debugging: candidate i for every GEMM, where it can launch) */
            const int f = atoi(getenv("NWC_GEMM_CAND"));
            if (f >= 0 && f < nc && nwc_gemm_ok(k, &cand[f])) p->cfg[i] = cand[f];
            continue;
        }
        /* below ~16M multiply-adds a kernel takes microseconds: not worth a search */
        if (!tuning || nc == 1 || (double)k->gb * (double)k->gm * (double)k->gn * (double)k->gk < 16e6) continue;
        /* the key: this kernel's source at the first schedule, the device, the instruction, the candidates and tune_salt */
        char *src0 = nwc_kc_ids_free(nwc_emit_cu_gemm(p, i, &cand[0], "g"));
        char key[64], path[1300];
        snprintf(key, sizeof key, "%016llx",
                 (unsigned long long)fnv1(dp.name, (fnv1(src0, 1469598103934665603ull) + (uint64_t)kp) ^ gcand_hash(cand, nc) ^ tune_salt()));
        free(src0);
        const char *cd = getenv("NWC_CACHE");
        char dir[1100];
        if (cd) snprintf(dir, sizeof dir, "%s/tune", cd);
        else snprintf(dir, sizeof dir, "%s/.cache/nwc/tune", getenv("HOME") ? getenv("HOME") : "/tmp");
        mkdir(dir, 0755);
        snprintf(path, sizeof path, "%s/%s", dir, key);
        FILE *f = tune_fresh() ? nullptr : fopen(path, "r");
        int pick = -1;
        if (f) {
            if (fscanf(f, "%d", &pick) != 1 || pick < 0 || pick >= nc || !nwc_gemm_ok(k, &cand[pick])) pick = -1;
            fclose(f);
        }
        if (pick >= 0 && getenv("NWC_TUNE_ONLY")) {   /* (debugging, lo-hi: only those kernels' picks used) */
            int lo = 0, hi = 0;
            if (sscanf(getenv("NWC_TUNE_ONLY"), "%d-%d", &lo, &hi) == 2 && (i < lo || i > hi)) continue;
        }
        if (pick >= 0) {
            p->cfg[i] = cand[pick];
            if (getenv("NWC_TUNE_VERBOSE"))
                fprintf(stderr, "nwc tune: kernel %d (%lld x %lld x %lld, batch %lld): cached candidate %d of %d, %dx%dx%d split %d ord %d %d\n", i,
                        (long long)k->gm, (long long)k->gn, (long long)k->gk, (long long)k->gb, pick, nc, cand[pick].bm, cand[pick].bn, cand[pick].bk,
                        cand[pick].split, cand[pick].aord, cand[pick].bord);
            continue;
        }
        const int ao = op_ord(k, k->ga, 1, k->gm, 1), bo = op_ord(k, k->gbx, 2, k->gn, 0);
        uint64_t geom = 1469598103934665603ull;
        {
            const int64_t f[] = {kp, k->gm, k->gn, k->gk, k->gb, ao, bo, k->dfma};
            for (size_t j = 0; j < sizeof f / sizeof *f; j++) geom = (geom ^ (uint64_t)f[j]) * 1099511628211ull;
            /* (a block-scaled GEMM's operand formats too: its candidates and speeds are not the bf16 GEMM's of the shape, whose
               shipped pick (128 x 64) it took - the ink ViT's e4m3 fc1 2.86 ms against 1.61 at its own 128 x 256, vast job 656.
               A bf16 GEMM's key as before) */
            if (k->gmx) geom = ((geom ^ (uint64_t)(0x100 + k->gmx)) * 1099511628211ull ^ (uint64_t)(k->gfa * 16 + k->gfb)) * 1099511628211ull;
        }
        const int *sv = picks_find('g', geom);
        int sc = -1;
        for (int c = 0; sv && c < nc && sc < 0; c++)
            if (cand[c].bm == sv[0] && cand[c].bn == sv[1] && cand[c].bk == sv[2] && cand[c].tm == sv[3] && cand[c].tn == sv[4] && cand[c].aord == sv[5] &&
                cand[c].bord == sv[6] && cand[c].split == sv[7] && (int)cand[c].prec + 16 * cand[c].qs == sv[8] && nwc_gemm_ok(k, &cand[c]))
                sc = c;
        if (sc >= 0) {   /* (a shipped pick: taken untimed) */
            p->cfg[i] = cand[sc], nwc_jt.nship++;
            if (!tune_cache_only()) pick_cache(path, &sc, 1);
            continue;
        }
        if (tune_cache_only()) {
            p->k[i].untuned = 1;
            continue;
        }
        G = realloc(G, sizeof *G * (size_t)(ng + 1));
        gjob *g = &G[ng];
        g->i = i, g->nc = nc, g->lead = -1, g->pick = -1, g->geom = geom;
        memcpy(g->cand, cand, sizeof cand), strcpy(g->path, path);
        /* the order to try them: the nearest tuned neighbour's pick, the heuristic's, then by the model */
        if (!nbl++) nb = nbr_load("gemm-nbr", &nnb);
        const double gf[3] = {log2((double)k->gm), log2((double)k->gn), log2((double)k->gk * (double)k->gb)};
        const int nn = nbr_near(nb, nnb, (int)kp, gf);
        int seed = -1;
        for (int c = 0; nn >= 0 && c < nc && seed < 0; c++) {
            const int *v = nb[nn].v;
            if (cand[c].bm == v[0] && cand[c].bn == v[1] && cand[c].bk == v[2] && cand[c].tm == v[3] && cand[c].tn == v[4] && cand[c].aord == v[5] &&
                cand[c].bord == v[6] && cand[c].qs == v[8] && nwc_gemm_ok(k, &cand[c]))
                seed = c;
        }
        g->nord = 0;
        if (seed >= 0) g->ord[g->nord++] = seed;
        if (h0 != seed && nwc_gemm_ok(k, &cand[h0])) g->ord[g->nord++] = h0;
        for (int c = 0; c < nc; c++) {
            const gcfg *q = &cand[c];
            const double mt = (double)((k->gm + q->bm - 1) / q->bm), ntl = (double)((k->gn + q->bn - 1) / q->bn);
            const double blocks = mt * ntl * (double)k->gb * q->split, slots = 2.0 * dp.multiProcessorCount;
            const double eff = blocks / (ceil(blocks / slots) * slots), waste = mt * q->bm * ntl * q->bn / ((double)k->gm * (double)k->gn);
            const double elt = q->prec == GP_F32 ? 4 : 2, R = q->prec == GP_F32 ? 10 : 50;
            const double comp = waste / eff, mem = (1.0 / q->bm + 1.0 / q->bn) * elt * R / 2;
            g->score[c] = (comp > mem ? comp : mem) * (q->aord == ao ? 1 : 1.25) * (q->bord == bo ? 1 : 1.25) * (q->split > 1 ? 1.05 : 1);
            if (!nwc_gemm_ok(k, q)) g->score[c] = 1e30;
        }
        for (;;) {   /* the rest, best score first */
            int b = -1;
            for (int c = 0; c < nc; c++) {
                int used = g->score[c] >= 1e30;
                for (int j = 0; j < g->nord && !used; j++) used = g->ord[j] == c;
                if (!used && (b < 0 || g->score[c] < g->score[b])) b = c;
            }
            if (b < 0) break;
            g->ord[g->nord++] = b;
        }
        g->next = g->miss = 0, g->on = g->nord > 0, g->best = 1e30, g->bound = kern_floor(k);
        for (int q = 0; q < ng && g->lead < 0; q++)
            if (G[q].lead < 0 && !strcmp(G[q].path, path)) g->lead = q;
        /* a GEMM of the shape of one already searching (other epilogue, other operands): that one's pick against its own
           heuristic's, once that one is done, not a search of its own */
        g->fol = -1, g->h0 = h0;
        for (int q = 0; q < ng && g->lead < 0 && g->fol < 0 && !getenv("NWC_TUNE_NOFOLLOW"); q++) {
            const kern *o = &p->k[G[q].i];
            if (G[q].lead < 0 && G[q].fol < 0 && o->gm == k->gm && o->gn == k->gn && o->gk == k->gk && o->gb == k->gb && G[q].cand[0].prec == cand[0].prec &&
                G[q].nc == nc && gcand_hash(G[q].cand, nc) == gcand_hash(cand, nc))
                g->fol = q, g->on = 0;
        }
        ng++;
    }
    free(nb);
    if (!ng) return;
    const double jg0 = nwc_wall();
    const int cap = tknob("NWC_TUNE_CAP", 8), pat = tknob("NWC_TUNE_PATIENCE", 3), bat = tknob("NWC_TUNE_BATCH", 4);
    const double roof = troof();
    char **srcs = malloc(sizeof *srcs * (size_t)ng);
    int *who = malloc(sizeof *who * (size_t)ng);
    struct __mcuda_module **mods = malloc(sizeof *mods * (size_t)ng);
    for (;;) {   /* rounds: each searching kernel's next batch, all compiled together, then timed */
        int nl = 0, nkern = 0, cached = 1;
        for (int q = 0; q < ng; q++) {
            gjob *g = &G[q];
            if (g->lead >= 0 || !g->on) continue;
            g->rn = 0;
            while (g->rn < bat && g->next < g->nord && g->next < cap) g->rc[g->rn++] = g->ord[g->next++];
            if (!g->rn) { g->on = 0; continue; }
            char *src = nwc_emit_cu(&(jprog){.nk = 0});   /* the prelude alone */
            size_t sl = strlen(src);
            for (int r = 0; r < g->rn; r++) {
                char nm[16];
                snprintf(nm, sizeof nm, "c%d", g->rc[r]);
                char *body0 = nwc_emit_cu_gemm(p, g->i, &g->cand[g->rc[r]], nm);
                char *body = nwc_kcanon(body0, nm, &g->rname[r], nullptr, nullptr);   /* (the program's kernel, if it wins: found again) */
                free(body0);
                /* (candidates of the same text - a cp.async operand ignores its load order, aord / bord - one kernel of that name
                   in the module, timed under each: a second copy was mcc's "redefinition of q...", norm_repeat's search) */
                int dup = 0;
                for (int r2 = 0; r2 < r && !dup; r2++) dup = g->rname[r2] == g->rname[r];
                if (dup) {
                    free(body);
                    continue;
                }
                const size_t bl = strlen(body);
                src = realloc(src, sl + bl + 1);
                memcpy(src + sl, body, bl + 1), sl += bl;
                free(body);
            }
            srcs[nl] = src, who[nl++] = q, nkern += g->rn;
        }
        if (!nl) {   /* the leaders done: the followers, each its leader's pick against its heuristic's */
            int nf = 0;
            for (int q = 0; q < ng; q++) {
                gjob *g = &G[q];
                if (g->fol < 0 || g->lead >= 0 || g->nord < 0) continue;
                const int lp = G[g->fol].pick;
                g->nord = 0;
                if (nwc_gemm_ok(&p->k[g->i], &g->cand[g->h0])) g->ord[g->nord++] = g->h0;
                if (lp >= 0 && lp != g->h0 && nwc_gemm_ok(&p->k[g->i], &g->cand[lp])) g->ord[g->nord++] = lp;
                g->next = g->miss = 0, g->on = g->nord > 1, g->fol = -2;   /* (-2: followed; one candidate: that one, untimed) */
                if (g->nord == 1) g->pick = g->ord[0];
                nf += g->on;
            }
            if (nf) continue;
            break;
        }
        for (int q = 0; q < nl; q++) cached &= nwc_cc_cached(srcs[q], 1);
        if (!cached) pool_open();
        const double tc0 = nwc_wall();
        char **paths = nwc_cc_many(srcs, nl, 1);
        const double tc1 = nwc_wall();
        for (int q = 0; q < nl; q++) mods[q] = ptx_module(paths[q]), free(srcs[q]);
        cu_precompile_many(paths, mods, nl, nkern);
        nwc_jt.tgcc += tc1 - tc0, nwc_jt.tgpre += nwc_wall() - tc1;
        for (int q = 0; q < nl; q++) free(paths[q]);
        free(paths);
        const double jl0 = nwc_wall();
        for (int l = 0; l < nl; l++) {
            gjob *g = &G[who[l]];
            const kern *k = &p->k[g->i];
            struct __mcuda_module *m = mods[l];
            nwc_jt.ngemm++;
            int sl2[256];
            const int ns = nwc_kslots(p, k, sl2);
            void *args[256];
            if (scr_take(p, scratch, sl2, ns)) {
                scr_drop(scratch, sl2, ns);
                g->on = 0;
                continue;
            }
            for (int s2 = 0; s2 < ns; s2++) args[s2] = &scratch[sl2[s2]];
            args[ns] = (void *)&sr_none;   /* (a candidate's step word, if it has one: none, the seeds as they are) */
            /* successive halving: each loaded and run once, then the faster of 3 more for those within 10 % of the best */
            double t[64];
            const char *names[64];
            unsigned grid[64][3], block[64][3];
            double rb = g->best;
            for (int pass = 0; pass < 2; pass++)
                for (int r = 0; r < g->rn; r++) {
                    const int c = g->rc[r];
                    if (!pass) {
                        t[r] = 1e30;
                        names[r] = g->rname[r];
                        nwc_gemm_grid(k, &g->cand[c], grid[r], block[r]);
                    } else if (t[r] > 1.1 * rb)
                        continue;
                    for (int it = 0; it < (pass ? 3 : 2); it++) {
                        nwc_jt.ngl++;
                        const double t0 = wall();
                        if (__mcuda_launch(m, names[r], grid[r], block[r], nwc_gemm_shm(k, &g->cand[c]), nullptr, args)) { cudaGetLastError(), t[r] = 1e30; break; }
                        ck(cudaDeviceSynchronize(), "tune");
                        const double dt = wall() - t0;
                        if ((pass || it) && dt < t[r]) t[r] = dt;   /* (the first run loads the kernel) */
                    }
                    if (t[r] < rb) rb = t[r];
                }
            scr_drop(scratch, sl2, ns);
            for (int r = 0; r < g->rn; r++) {   /* in the model's order: a win resets the patience */
                const int c = g->rc[r];
                int rank = 0;
                while (rank < g->nord && g->ord[rank] != c) rank++;
                tune_log("gemm", g->i, rank, g->score[c], t[r]);
                if (getenv("NWC_TUNE_VERBOSE") && atoi(getenv("NWC_TUNE_VERBOSE")) > 1)
                    fprintf(stderr, "nwc tune: kernel %d candidate %d (rank %d): %dx%dx%d split %d, %.3f ms\n", g->i, c, rank, g->cand[c].bm, g->cand[c].bn,
                            g->cand[c].bk, g->cand[c].split, t[r] * 1e3);
                if (t[r] < 0.98 * g->best || (g->pick < 0 && t[r] < 1e29)) g->best = t[r], g->pick = c, g->miss = 0;
                else {
                    if (t[r] < g->best) g->best = t[r], g->pick = c;
                    g->miss++;
                }
            }
            if (g->miss >= pat || g->next >= g->nord || g->next >= cap || (g->bound > 0 && g->best <= roof * g->bound)) g->on = 0;
        }
        nwc_jt.tgl += nwc_wall() - jl0;
    }
    nb = nbr_load("gemm-nbr", &nnb);
    for (int q = 0; q < ng; q++) {
        gjob *g = &G[q];
        if (g->lead >= 0) continue;
        const kern *k = &p->k[g->i];
        if (g->pick < 0) g->pick = heuristic(k, g->cand, g->nc, dp.multiProcessorCount);
        else if (g->best < 1e29) {
            nwc_kt_note(p, g->i, g->best, 1);
            const gcfg *c = &g->cand[g->pick];
            const double gf[3] = {log2((double)k->gm), log2((double)k->gn), log2((double)k->gk * (double)k->gb)};
            const int v[9] = {c->bm, c->bn, c->bk, c->tm, c->tn, c->aord, c->bord, c->split, c->qs};
            nbr_add("gemm-nbr", (int)c->prec, gf, v);
            const int sv[NWC_DV] = {c->bm, c->bn, c->bk, c->tm, c->tn, c->aord, c->bord, c->split, (int)c->prec + 16 * c->qs};   /* (qs: 0 before) */
            if (g->fol == -1) picks_note('g', g->geom, sv);   /* (searched: not a follower's two) */
        }
        if (nwc_perflint() && g->best < 1e29) {   /* (the tuner's decision: what it picked, what it timed, why it stopped) */
            int bad = 0;
            for (int c = 0; c < g->nc; c++) bad += !nwc_gemm_ok(k, &g->cand[c]);
            const gcfg *c = &g->cand[g->pick];
            const char *why = g->bound > 0 && g->best <= roof * g->bound ? "within the roof of the floor" : g->miss >= pat ? "patience (NWC_TUNE_PATIENCE in a row without a 2 % win)"
                              : g->next >= g->nord ? "every ranked candidate timed" : "the cap (NWC_TUNE_CAP)";
            nwc_remark("tune", 3, p, g->i, nullptr, "tune-gemm", 0, g->bound > 0 && g->best > 1.5 * g->bound ? "over 1.5x its floor tuned: a schedule beyond the tuner's candidates (emit.c nwc_gemm_candidates), or the kernel's own remarks" : "",
                       "tuned: %dx%dx%d split %d ord %d/%d, candidate %d of %d (%d timed, %d illegal here, the heuristic's %d), %.3f ms, %.2fx the floor; stopped: %s",
                       c->bm, c->bn, c->bk, c->split, c->aord, c->bord, g->pick, g->nc, g->next, bad, g->h0, g->best * 1e3, g->bound > 0 ? g->best / g->bound : 0, why);
        }
        if (getenv("NWC_TUNE_VERBOSE"))
            fprintf(stderr, "nwc tune: kernel %d (%lld x %lld x %lld, batch %lld): candidate %d of %d (%d timed), %.3f ms\n", g->i, (long long)k->gm,
                    (long long)k->gn, (long long)k->gk, (long long)k->gb, g->pick, g->nc, g->next, g->best * 1e3);
        char tp[1400];
        FILE *f = nwc_cache_wopen(g->path, tp, sizeof tp);
        if (f) fprintf(f, "%d\n", g->pick), nwc_cache_wclose(f, tp, g->path);
    }
    free(nb);
    for (int q = 0; q < ng; q++) {
        const int pk = G[q].lead < 0 ? G[q].pick : G[G[q].lead].pick;
        p->cfg[G[q].i] = G[q].cand[pk];
    }
    free(mods), free(who), free(srcs), free(G);
    nwc_jt.tgemm += nwc_wall() - jg0;
}

/* ---- the direct convs' variants (conv_cu.c: tile, warps, channel chunk, stages of the shared ring, launch bounds, staging
   batch, voxel chunks): a coordinate search from the default, each round every one-parameter change of the best so far
   compiled into one module and timed on the device; at most 3 rounds, a change kept when 2 % faster. Once per kernel source
   and device, kept in <cache>/tune like the GEMMs' ---- */
#define CONV_TUNE_MACS 5e8   /* smaller convs keep the default: the search would cost more than it saves */
static struct __mcuda_module *tune_module(char *src)
{
    char *ptxp = nwc_cc(src, 1), *ptx = nwc_read_ptx(ptxp, nullptr);   /* (kept: mcuda holds on to it) */
    if (!ptx) nwc_fail("cannot read %s", ptxp);
    int nk = 0;
    nk = ptx_nkern(ptx);
    struct __mcuda_module *m = calloc(1, sizeof *m);
    m->ptx = ptx, m->name = "nwc-tune";
    cu_precompile(ptxp, m, nk);
    free(ptxp);
    return m;
}
struct __mcuda_module *nwc_cu_module(char *src) { return tune_module(src); }
static char *tune_path(const char *key)
{
    const char *cd = getenv("NWC_CACHE");
    char dir[1100];
    if (cd) snprintf(dir, sizeof dir, "%s/tune", cd);
    else snprintf(dir, sizeof dir, "%s/.cache/nwc/tune", getenv("HOME") ? getenv("HOME") : "/tmp");
    mkdir(dir, 0755);
    char *path = malloc(1300);
    snprintf(path, 1300, "%s/%s", dir, key);
    return path;
}

/* the PTX of a compiled module, as mcuda's record (kept: mcuda holds on to it) */
static struct __mcuda_module *ptx_module(const char *ptxp)
{
    char *ptx = nwc_read_ptx(ptxp, nullptr);
    if (!ptx) nwc_fail("cannot read %s", ptxp);
    struct __mcuda_module *m = calloc(1, sizeof *m);
    m->ptx = ptx, m->name = "nwc-tune";
    return m;
}

/* All of a program's convs are searched together: each round, every kernel still searching gets its candidates (the best so
   far, then each one-parameter change of it) in a module of its own, the modules compiled side by side (nwc_cc_many) and
   their kernels by the driver in one precompile, then each kernel's candidates timed on the device in turn. Convs of the
   same source (identical layers) are searched once. Each candidate is a module of its own, its kernel named as in the
   program (k<i>): the best so far, again a candidate in the next round, and the winner, in the program after, are the same
   text, found in the caches (mcc's, mcuda's and the driver's) instead of compiled again. */
typedef struct {
    int i, lead, round, on, nc, best[NWC_DV], cand[64][NWC_DV], nsq, sq[64];   /* sq: its candidates sent to the workers */
    int ncomp, seed[NWC_DV], hasseed;   /* candidates compiled so far; the nearest tuned neighbour's pick */
    int fol, fcap, fam;                 /* fol: the conv of its shape it follows (that one's pick against its default), else -1 */
    double share, t0;                   /* its roofline floor's share of the program's; its default's time */
    double ft[3];
    double score[64], bound;            /* the model's score of each candidate; the roofline floor */
    uint64_t geom;                      /* (shipped picks) */
    int cpi[64], cval[64];              /* the parameter a candidate changes and its value (-1: the best so far, a seed) */
    const char *cn[64], *wkn;           /* each candidate's kernel name (nwc_kcanon), the warm-keeping one's */
    int nmcc;                 /* its candidates' mcc not yet done (they are in tctx's queue or running) */
    nwc_ccjob *job[64];
    /* when ready to time (tune_prep): its candidates' launches, their times so far, its buffers */
    unsigned grid[64][3], block[64][3];
    size_t shm[64];
    double tm[64];
    int ns, sl[256], oom;   /* (oom: no room for its buffers, not timed) */
    void *args[512];
    uint64_t *pv[64], *wpv;   /* each candidate's sizes, the arguments after its buffers (conv_cu.c lifts them: jit.c klift), the warm one's */
    int npv[64], wnpv;
    /* the fastest candidate as timed, to keep the GPU warm with (its own copy: the next round's modules replace m[]) */
    struct __mcuda_module *wm;
    unsigned wgrid[3], wblock[3];
    size_t wshm;
    double bt, t0c;
    char *path, seen[64][128], kn[16];
    struct __mcuda_module *m[64];
} ctune;
/* the pipelined search's state: the sources waiting for mcc (at most the cores' worth run at once), whose they are */
typedef struct { jprog *p; ctune *T; const char *pre; size_t pl; char **srcs; int *own, *idx, nsrc, next, run; } tctx;
/* a kernel's next round: its candidates (the best so far, then each one-parameter change of it), their sources queued for
   mcc; 0 when it is done searching */
/* the measured prior: for each kind of conv (weight gradient or not, bf16 or not), parameter and value, the mean log of a
   candidate's time over the best so far when that change was tried (tune/conv-prior-<arch>, kept with the cache). The model
   ties often (its waves and occupancy do not see stages, staging batches, warp layouts); the prior is what separates them:
   changes that won elsewhere first, those that always lost last */
enum { PV = 65 };
static double pri_s[4][NWC_DV][PV], pri_n[4][NWC_DV][PV];
static int pri_loaded, pri_dirty;
/* sm_120's, from a full search of ink3d (every one-parameter change each round; RTX 5060 Ti): where a cache has none yet */
static const char pri_sm120[] = "0 2 4 -33.4605 250\n0 2 8 -35.8704 227\n0 2 16 -23.0570 93\n0 4 1 11.7573 225\n0 4 2 -21.4376 60\n1 0 1 38.7985 122\n1 0 2 29.3564 47\n1 0 4 11.0770 75\n1 1 16 1.2334 20\n1 1 32 106.3025 102\n1 2 32 17.0138 75\n1 3 2 20.3887 75\n1 4 1 6.5031 72\n1 4 2 37.5796 50\n1 5 1 13.4870 116\n1 5 2 6.0853 44\n1 5 4 -6.4854 97\n1 5 8 -4.5587 109\n1 7 1 7.5802 42\n1 7 2 3.8111 27\n1 7 4 0.3410 5\n1 7 8 2.7131 31\n";
static void pri_load(void)
{
    if (pri_loaded++) return;
    char *path = nbr_path("conv-prior");
    FILE *f = fopen(path, "r");
    free(path);
    if (!f && nwc_gpu_arch() >= 1200 && nwc_gpu_arch() < 1300) f = fmemopen((void *)pri_sm120, sizeof pri_sm120 - 1, "r");
    int c, pi, v;
    double sm, n;
    while (f && fscanf(f, "%d %d %d %lf %lf", &c, &pi, &v, &sm, &n) == 5)
        if (c >= 0 && c < 4 && pi >= 0 && pi < NWC_DV && v >= 0 && v < PV) pri_s[c][pi][v] += sm, pri_n[c][pi][v] += n;
    if (f) fclose(f);
}
static void pri_save(void)
{
    if (!pri_dirty) return;
    char *path = nbr_path("conv-prior"), tp[1400];
    FILE *f = nwc_cache_wopen(path, tp, sizeof tp);
    if (f) {
        for (int c = 0; c < 4; c++)
            for (int pi = 0; pi < NWC_DV; pi++)
                for (int v = 0; v < PV; v++)
                    if (pri_n[c][pi][v] > 0) fprintf(f, "%d %d %d %.4f %.0f\n", c, pi, v, pri_s[c][pi][v], pri_n[c][pi][v]);
        nwc_cache_wclose(f, tp, path);
    }
    free(path);
}
static double pri_mult(int cls, int pi, int v)   /* exp(mean log ratio); untried: 0.97 (a little ahead of the known losers) */
{
    if (pi < 0 || v < 0 || v >= PV) return 1;
    const double n = pri_n[cls][pi][v];
    return n > 0 ? exp(pri_s[cls][pi][v] / n) : 0.97;
}
static void pri_add(int cls, int pi, int v, double t, double t0)
{
    if (pi < 0 || v < 0 || v >= PV || !(t > 0) || !(t0 > 0) || t0 >= 1e29) return;
    if (t > 10 * t0) t = 10 * t0;
    pri_s[cls][pi][v] += log(t / t0), pri_n[cls][pi][v] += 1, pri_dirty = 1;
}
static void conv_dev(int *sms, int *thr, size_t *smem)
{
    static int s, th;
    static size_t sm;
    if (!s) {
        struct cudaDeviceProp dp;
        if (cudaGetDeviceProperties(&dp, 0)) s = 1, th = 1536, sm = 100 * 1024;
        else s = dp.multiProcessorCount, th = dp.maxThreadsPerMultiProcessor, sm = dp.sharedMemPerMultiprocessor;
    }
    *sms = s, *thr = th, *smem = sm;
}
static int next_round(tctx *X, ctune *t)
{
    jprog *p = X->p;
    kern *k = &p->k[t->i];
    int vals[NWC_DV][8];
    nwc_conv_params(k, vals);
    char sig[128];
    /* a kernel's search widens with its share of the step: a conv of 5 % of it (vesuvius_ps128's largest: 10 %, its best
       change the model's fifth) gets 4 times the batch and the candidates of one of under 2 % */
    const int wide = t->share >= 0.05 ? 4 : t->share >= 0.02 ? 2 : 1;
    const int cap = t->fcap ? t->fcap : wide * tknob("NWC_TUNE_CAP", 8), bat = wide * tknob("NWC_TUNE_BATCH", 4);
    int sms, thr;
    size_t smem;
    conv_dev(&sms, &thr, &smem);
    t->nc = 0;
    memcpy(t->cand[0], t->best, sizeof t->best);
    if (t->round >= 8 || (t->round && t->ncomp >= cap) || !nwc_conv_variant(k, t->best, t->seen[0], sizeof t->seen[0])) return t->on = 0;
    t->score[0] = nwc_conv_model(k, t->best, sms, thr, smem, nullptr, nullptr);
    t->cpi[0] = t->cpi[1] = -1;
    t->nc = 1;
    if (!t->round) t->ncomp = 1;   /* (the default: compiled now; the best so far after, from the caches) */
    if (!t->round && t->hasseed && nwc_conv_variant(k, t->seed, sig, sizeof sig) && strcmp(sig, t->seen[0])) {
        memcpy(t->cand[1], t->seed, sizeof t->seed), strcpy(t->seen[1], sig);
        t->score[1] = nwc_conv_model(k, t->seed, sms, thr, smem, nullptr, nullptr);
        t->nc = 2, t->ncomp++;
    }
    /* every one-parameter change of the best, ranked by the model; the best-ranked of them compiled */
    int cd[64][NWC_DV], ncd = 0, cp[64], cv[64];
    double cs[64];
    pri_load();
    const int cls = t->fam & 3;
    char csig[64][128];
    for (int pi = 0; pi < NWC_DV; pi++)
        for (int vi = 0; vi < 8 && vals[pi][vi] && ncd < 64; vi++) {
            int d[NWC_DV];
            memcpy(d, t->best, sizeof d);
            d[pi] = vals[pi][vi];
            if (!nwc_conv_variant(k, d, sig, sizeof sig)) continue;
            int dup = 0;
            for (int c = 0; c < t->nc && !dup; c++) dup = !strcmp(t->seen[c], sig);
            for (int c = 0; c < ncd && !dup; c++) dup = !strcmp(csig[c], sig);
            if (dup) continue;
            cp[ncd] = pi, cv[ncd] = vals[pi][vi];
            memcpy(cd[ncd], d, sizeof d), strcpy(csig[ncd], sig), cs[ncd++] = nwc_conv_model(k, d, sms, thr, smem, nullptr, nullptr) * pri_mult(cls, pi, vals[pi][vi]);
        }
    int want = bat - t->nc + (t->round ? 1 : 0);   /* (the best so far is no compile after round 0) */
    if (want > cap - t->ncomp) want = cap - t->ncomp;
    for (int w = 0; w < want; w++) {
        int b = -1;
        for (int c = 0; c < ncd; c++)
            if (cs[c] < 1e29 && (b < 0 || cs[c] < cs[b])) b = c;
        if (b < 0) break;
        t->cpi[t->nc] = cp[b], t->cval[t->nc] = cv[b];
        memcpy(t->cand[t->nc], cd[b], sizeof cd[b]), strcpy(t->seen[t->nc], csig[b]), t->score[t->nc++] = cs[b], cs[b] = 1e30;
        t->ncomp++;
    }
    if (t->nc == 1 && (t->round || t->fcap)) return t->on = 0;
    int dv0[NWC_DV];
    memcpy(dv0, k->dv, sizeof dv0);
    const int n = X->nsrc + t->nc;
    X->srcs = realloc(X->srcs, sizeof *X->srcs * (size_t)n), X->own = realloc(X->own, sizeof *X->own * (size_t)n);
    X->idx = realloc(X->idx, sizeof *X->idx * (size_t)n);
    for (int c = 0; c < t->nc; c++) {
        memcpy(k->dv, t->cand[c], sizeof k->dv);
        char *body0 = nwc_emit_cu_conv(p, t->i, nullptr), old[24];
        snprintf(old, sizeof old, "k%d", t->i);
        free(t->pv[c]), t->pv[c] = nullptr, t->npv[c] = 0;
        char *body = nwc_kcanon(body0, old, &t->cn[c], &t->pv[c], &t->npv[c]);   /* (named as the program will name it: the winner's code is found again) */
        free(body0);
        const size_t bl = strlen(body);
        char *src = malloc(X->pl + bl + 1);
        memcpy(src, X->pre, X->pl), memcpy(src + X->pl, body, bl + 1);
        free(body);
        X->srcs[X->nsrc] = src, X->own[X->nsrc] = (int)(t - X->T), X->idx[X->nsrc++] = c;
        t->job[c] = nullptr;
    }
    t->nmcc = t->nc, t->nsq = 0;
    memcpy(k->dv, dv0, sizeof dv0);
    return 1;
}
/* mcc begun on the queued sources while fewer than the cores run; those done collected; a kernel whose candidates are all
   compiled gets its modules, and those of its kernels the caches lack go to the workers */
static void cc_pump(tctx *X, int nt)
{
    static int par;
    if (!par) par = nwc_cpus();
    while (X->next < X->nsrc && X->run < par) {
        ctune *t = &X->T[X->own[X->next]];
        t->job[X->idx[X->next]] = nwc_cc_begin(X->srcs[X->next], 1);
        free(X->srcs[X->next]), X->srcs[X->next] = nullptr;
        X->next++, X->run++;
    }
    if (X->next == X->nsrc) X->next = X->nsrc = 0;
    for (int j = 0; j < nt; j++) {
        ctune *t = &X->T[j];
        if (!t->on || !t->nmcc) continue;
        for (int c = 0; c < t->nc; c++) {
            if (!t->job[c]) continue;
            char *path = nwc_cc_poll(t->job[c], 0);
            if (!path) continue;
            t->job[c] = nullptr, X->run--;
            t->m[c] = ptx_module(path);
            if (__mcuda_precompile_pending(t->m[c]) != 0) t->sq[t->nsq++] = pool_submit(0, 1, path);
            free(path);
            t->nmcc--;
        }
    }
}
/* a kernel whose candidates are compiled (and not except), -1 if none */
static int tune_ready(const ctune *T, int nt, int except)
{
    for (int q = 0; q < nt; q++)
        if (q != except && T[q].on && !T[q].nmcc) {
            int ok = 1;
            for (int c = 0; c < T[q].nsq && ok; c++) ok = pool.done[T[q].sq[c]];
            if (ok) return q;
        }
    return -1;
}
/* a text as the tuner's caches key it: its sizes' markers as parameters (their values not in it), names renumbered; s freed */
static char *klift(const char *s, uint64_t **pv, int *npv);
static char *kc_key_text(char *s)
{
    uint64_t *v;
    int n;
    char *l = klift(s, &v, &n);
    free(v), free(s);
    return nwc_kc_ids_free(l);
}
/* candidate c's arguments: its buffers, then its sizes (-1: the warm-keeping one's) */
static void **cargs(ctune *t, int c)
{
    const int n = c < 0 ? t->wnpv : t->npv[c];
    uint64_t *v = c < 0 ? t->wpv : t->pv[c];
    if (t->ns + n > 512) nwc_fail("tune: conv kernel %d: %d arguments", t->i, t->ns + n);
    for (int j = 0; j < n; j++) t->args[t->ns + j] = v[j] == NWC_PV_SR ? (void *)&sr_none : &v[j];
    return t->args;
}
/* A candidate whose frame (local memory a thread) the driver would keep for every thread the GPU holds past NWC_TUNE_LMEM
   (0.05) of its memory is left out: tuned alone on an idle 16 GB card, a schedule of mega2's Q3 wgrad (Ci 96 Co 32) with a
   46 KB frame won, and in the net's run, its buffers allocated, the driver refused it (13.9 GB): out of device memory (vast
   job 1276, tune picks c6d9403). The default (candidate 0) is kept whatever its frame. (weak: an mcc without
   __mcuda_local_bytes keeps them all) */
extern int __mcuda_local_bytes(struct __mcuda_module *m, const char *kernel) __attribute__((weak));
static int conv_desc(const kern *k, char *sg, size_t n);
static int lmem_over_bytes(double lb)   /* (lb bytes a thread: over NWC_TUNE_LMEM of the device's memory for every thread it holds) */
{
    static double cap = -1, thr;
    if (cap < 0) {
        struct cudaDeviceProp dp;
        const char *e = getenv("NWC_TUNE_LMEM");
        cap = 0;
        if (!cudaGetDeviceProperties(&dp, 0))
            cap = (e ? atof(e) : 0.05) * (double)dp.totalGlobalMem, thr = (double)dp.multiProcessorCount * dp.maxThreadsPerMultiProcessor;
    }
    return cap > 0 && lb > 0 && lb * thr > cap;
}
static int tune_lmem_over(struct __mcuda_module *m, const char *kn)
{
    if (!__mcuda_local_bytes) return 0;
    return lmem_over_bytes(__mcuda_local_bytes(m, kn));
}
/* The same at the use: picks are keyed by a conv's geometry without its extents (shipped picks across nets, the tune cache),
   so one tuned where its code had no frame can have one here. A tuned conv whose compiled text (PTX: mcc's local array,
   __local_depot) is over the budget takes its default schedule instead, said on stderr, and the program is built again
   (c6d9403's pick for geom 8613321c7375d073, tuned under ufsm_tiny's infer: in mega2 train 3 256 a 45 KB frame, refused,
   the run aborted). Returns how many convs were set back */
static int lmem_use_check(jprog *p, char **paths, int np, const int *kpart, const int *home)
{
    int n = 0;
    char **txt = calloc((size_t)(np ? np : 1), sizeof *txt);
    for (int i = 0; i < p->nk; i++) {
        kern *k = &p->k[i];
        int tuned = 0;
        for (int j = 0; j < NWC_DV; j++) tuned |= k->dv[j] != 0;
        if (k->kind != K_CONV || !tuned || home[i] != i) continue;
        const int q = kpart[i];
        if (!txt[q] && !(txt[q] = nwc_read_ptx(paths[q], nullptr))) continue;   /* (the cache's PTX is compressed) */
        long most = 0;
        char pat[64];
        snprintf(pat, sizeof pat, ".entry %s", p->kn[i]);
        for (const char *e = strstr(txt[q], pat); e; e = strstr(e + 1, pat)) {   /* (each of its entries: _f and the rest too) */
            const char *end = strstr(e + 1, ".entry "), *d = strstr(e, "__local_depot[");
            if (d && (!end || d < end)) most = atol(d + 14) > most ? atol(d + 14) : most;
        }
        if (!lmem_over_bytes((double)most)) continue;
        char sg[400] = "";
        if (!conv_desc(k, sg, sizeof sg)) sg[0] = 0;
        fprintf(stderr, "nwc: kernel %d (%s): its tuned schedule keeps %ld bytes of local memory a thread, over NWC_TUNE_LMEM: the default taken (%s)\n", i,
                p->kn[i], most, sg);
        memset(k->dv, 0, sizeof k->dv), n++;
    }
    for (int q = 0; q < np; q++) free(txt[q]);
    free(txt);
    return n;
}
/* its buffers allocated and each candidate loaded, by a launch of one block (that costs nothing to run) */
static void tune_prep(jprog *p, void **scratch, ctune *t)
{
    kern *k = &p->k[t->i];
    t->ns = nwc_kslots(p, k, t->sl);
    if (scr_take(p, scratch, t->sl, t->ns)) {
        t->oom = 1;
        for (int c = 0; c < t->nc; c++) t->tm[c] = -1;
        return;
    }
    for (int s = 0; s < t->ns; s++) t->args[s] = &scratch[t->sl[s]];
    snprintf(t->kn, sizeof t->kn, "k%d", t->i);
    for (int c = 0; c < t->nc; c++) {
        kern tk = *k;
        memcpy(tk.dv, t->cand[c], sizeof tk.dv);
        int zero;
        nwc_conv_grid(&tk, t->grid[c], t->block[c], &t->shm[c], &zero);
        t->tm[c] = __mcuda_launch(t->m[c], t->cn[c], (unsigned[]){1, 1, 1}, t->block[c], t->shm[c], nullptr, cargs(t, c)) ? -1 : 1e30;
        cudaGetLastError();
        if (c > 0 && t->tm[c] > 0 && tune_lmem_over(t->m[c], t->cn[c])) {
            t->tm[c] = -1;
            if (getenv("NWC_TUNE_VERBOSE")) fprintf(stderr, "nwc tune: conv kernel %d candidate %d [%s]: its frame is over NWC_TUNE_LMEM, left out\n", t->i, c, t->seen[c]);
        }
        const char *tv = getenv("NWC_TUNE_VERBOSE");
        if (tv && !strcmp(tv, "2") && cudaDeviceSynchronize())
            fprintf(stderr, "nwc tune: conv kernel %d candidate %d [%s] (load) failed: %s\n", t->i, c, t->seen[c], cudaGetErrorString(cudaGetLastError())), exit(1);
    }
    const cudaError_t e = cudaDeviceSynchronize();
    if (e) nwc_fail("nwc tune: conv kernel %d: loading its candidates (a launch of one block each) failed: %s (NWC_TUNE_VERBOSE=2 names the candidate)", t->i,
                    cudaGetErrorString(e));
}
/* its buffers freed, but those a and b use */
static void tune_release(void **scratch, const ctune *t, const ctune *a, const ctune *b)
{
    for (int s = 0; s < t->ns; s++) {
        int keep = 0;
        for (int q = 0; a && q < a->ns && !keep; q++) keep = a->sl[q] == t->sl[s];
        for (int q = 0; b && q < b->ns && !keep; q++) keep = b->sl[q] == t->sl[s];
        if (!keep) scr_free1(scratch, t->sl[s]);
    }
}
int nwc_conv_cands_done;
/* NWC_CONV_CANDS=n (conv_test conv_cands): the candidates the tuner could pick for each direct conv, from the whole product
   of its parameters' values (one per plan signature, ~1000 a conv), n of them spread evenly over it (all: every one; a conv
   of the test's took ~2.5 min on 24 cores), compiled, not run: a schedule the emitter gets wrong fails mcc here rather than
   in some net's tuning. Returns the number compiled */
int nwc_conv_cands_cc(jprog *p)
{
    char *pre = nwc_emit_cu(&(jprog){.nk = 0});
    const size_t pl = strlen(pre);
    int total = 0;
    for (int i = 0; i < p->nk; i++) {
        kern *k = &p->k[i];
        int vals[NWC_DV][8], nv[NWC_DV], dv0[NWC_DV];
        if (k->kind != K_CONV || !nwc_conv_params(k, vals)) continue;
        memcpy(dv0, k->dv, sizeof dv0);
        int64_t np = 1;
        for (int d = 0; d < NWC_DV; d++) {
            nv[d] = 0;
            while (nv[d] < 8 && vals[d][nv[d]]) nv[d]++;
            np *= nv[d] + 1;   /* (and 0: the default) */
        }
        char (*seen)[128] = nullptr, **srcs = nullptr;
        int ns = 0, nsrc = 0;
        int (*cd)[NWC_DV] = nullptr;   /* the distinct candidates */
        char *b = nullptr;   /* the source being filled: the prelude, then up to 16 candidates */
        size_t bl = 0;
        for (int64_t c = 0; c < np; c++) {
            int d[NWC_DV];
            int64_t r = c;
            for (int j = 0; j < NWC_DV; j++) d[j] = (int)(r % (nv[j] + 1)) ? vals[j][r % (nv[j] + 1) - 1] : 0, r /= nv[j] + 1;
            char sig[128];
            if (!nwc_conv_variant(k, d, sig, sizeof sig)) continue;
            int dup = 0;
            for (int q = 0; q < ns && !dup; q++) dup = !strcmp(seen[q], sig);
            if (dup) continue;
            seen = realloc(seen, sizeof *seen * (size_t)(ns + 1)), strcpy(seen[ns], sig);
            cd = realloc(cd, sizeof *cd * (size_t)(ns + 1)), memcpy(cd[ns++], d, sizeof *cd);
        }
        const char *e = getenv("NWC_CONV_CANDS");
        const int want = !strcmp(e, "all") ? ns : atoi(e) > 0 ? atoi(e) : 1, nsel = want < ns ? want : ns;
        for (int q = 0; q < nsel; q++) {
            memcpy(k->dv, cd[(int64_t)q * ns / nsel], sizeof k->dv);
            char nm[32];
            snprintf(nm, sizeof nm, "c%d", q);
            char *body = nwc_kc_lits(nwc_emit_cu_conv(p, i, nm));
            const size_t l = strlen(body);
            if (!b) b = malloc(pl + 1), memcpy(b, pre, pl + 1), bl = pl;
            b = realloc(b, bl + l + 1), memcpy(b + bl, body, l + 1), bl += l;
            free(body);
            if (q % 16 == 15) srcs = realloc(srcs, sizeof *srcs * (size_t)(nsrc + 1)), srcs[nsrc++] = b, b = nullptr;
        }
        if (b) srcs = realloc(srcs, sizeof *srcs * (size_t)(nsrc + 1)), srcs[nsrc++] = b;
        memcpy(k->dv, dv0, sizeof dv0);
        char **out = nwc_cc_many(srcs, nsrc, 1);   /* (mcc's error fails the run, naming the source) */
        for (int j = 0; j < nsrc; j++) free(srcs[j]), free(out[j]);
        free(srcs), free(out), free(seen), free(cd);
        if (getenv("NWC_TUNE_VERBOSE")) fprintf(stderr, "nwc conv cands: kernel %d: %d of %d candidates compiled\n", i, nsel, ns);
        total += nsel;
    }
    free(pre);
    return total;
}
static void tune_convs(jprog *p, void **scratch, const struct cudaDeviceProp *dp)
{
    const char *te = getenv("NWC_TUNE"), *verbose = getenv("NWC_TUNE_VERBOSE");
    if ((te && (!strcmp(te, "0") || !strcmp(te, "gemm"))) || strcmp(mcuda_backend(), "gpu")) return;
    ctune *T = nullptr;
    int nt = 0;
    double pfl = -1;   /* the program's roofline floor */
    /* a block-masked conv (nt_sparse_begin) is tuned as the dense one (the scratch mask would make every tile inactive), and
       direct only, as the masked conv's plan (conv_cu.c plan): its msk and wino so while the search runs */
    int *msk = malloc(sizeof *msk * 2 * (size_t)p->nk);
    for (int i = 0; i < p->nk; i++) {
        msk[2 * i] = p->k[i].msk, msk[2 * i + 1] = p->k[i].wino;
        if (p->k[i].kind == K_CONV && p->k[i].msk) p->k[i].msk = 0, p->k[i].wino = 1;
    }
    for (int i = 0; i < p->nk; i++) {
        kern *k = &p->k[i];
        int vals[NWC_DV][8];
        if (k->kind != K_CONV || !nwc_conv_params(k, vals) || k->rmacs < CONV_TUNE_MACS) continue;
        char *src0 = kc_key_text(nwc_emit_cu_conv(p, i, "g"));   /* (its sizes lifted: one pick for every resolution) */
        char key[64];
        snprintf(key, sizeof key, "c%016llx", (unsigned long long)fnv1(dp->name, (fnv1(src0, 1469598103934665603ull) + 2) ^ tune_salt()));
        free(src0);
        char *path = tune_path(key), sig[128];
        FILE *f = tune_fresh() ? nullptr : fopen(path, "r");
        if (f) {   /* (files from before the ninth parameter hold eight: the rest 0) */
            int d[NWC_DV] = {0}, ok = 1;
            for (int j = 0; j < NWC_DV; j++) ok &= fscanf(f, "%d", &d[j]) == 1 || j >= 8;
            fclose(f);
            if (ok && nwc_conv_variant(k, d, sig, sizeof sig)) {
                memcpy(k->dv, d, sizeof d);
                free(path);
                continue;
            }
        }
        const uint64_t geom = nwc_conv_geom(k, 0);
        const int *sv = picks_find('c', geom);
        if (!sv) sv = picks_find('c', nwc_conv_geom(k, 1));   /* (tables from before: keyed with the extents) */
        if (sv && nwc_conv_variant(k, sv, sig, sizeof sig)) {   /* (a shipped pick: taken untimed) */
            memcpy(k->dv, sv, sizeof k->dv), nwc_jt.nship++;
            if (!tune_cache_only()) pick_cache(path, sv, NWC_DV);
            free(path);
            continue;
        }
        if (tune_cache_only()) {
            p->k[i].untuned = 1;
            free(path);
            continue;
        }
        T = realloc(T, sizeof *T * (size_t)(nt + 1));
        ctune *t = &T[nt];
        memset(t, 0, sizeof *t);
        t->i = i, t->path = path, t->lead = -1, t->on = 1, t->bt = 1e30, t->bound = kern_floor(k), t->t0 = 1e30, t->geom = geom;
        if (pfl < 0) pfl = prog_floor(p);
        t->share = pfl > 0 ? t->bound / pfl : 0;
        {   /* the nearest tuned neighbour of its family: its pick first */
            static tnbr *nb;
            static int nnb, ld;
            if (!ld++) nb = nbr_load("conv-nbr", &nnb);
            int sms, thr, fam;
            size_t smem;
            double ft[3];
            conv_dev(&sms, &thr, &smem);
            nwc_conv_model(k, k->dv, sms, thr, smem, &fam, ft);
            const int nn = nbr_near(nb, nnb, fam, ft);
            if (nn >= 0) memcpy(t->seed, nb[nn].v, sizeof t->seed), t->hasseed = 1;
            t->fol = -1, t->fam = fam, memcpy(t->ft, ft, sizeof ft);
            /* a conv of the shape and family of one already searching (another epilogue or input expression): that one's
               pick against its own default, once that one is done, not a search of its own */
            for (int j = 0; j < nt && t->lead < 0 && t->fol < 0 && !getenv("NWC_TUNE_NOFOLLOW"); j++)
                if (T[j].lead < 0 && T[j].fol < 0 && T[j].fam == fam && !memcmp(T[j].ft, ft, sizeof ft) && p->k[T[j].i].kind == k->kind)
                    t->fol = j, t->on = 0;
        }
        for (int j = 0; j < nt; j++)
            if (T[j].lead < 0 && !strcmp(T[j].path, path)) t->lead = j, t->on = 0;
        nt++;
    }
    if (!nt) {
        for (int i = 0; i < p->nk; i++) p->k[i].msk = msk[2 * i], p->k[i].wino = msk[2 * i + 1];
        free(msk);
        return;
    }
    pool_open();   /* (their contexts made while mcc runs) */
    const double jc0 = nwc_wall();
    char *pre = nwc_emit_cu(&(jprog){.nk = 0});   /* the prelude alone */
    const size_t pl = strlen(pre);
    tctx X = {p, T, pre, pl, nullptr, nullptr, nullptr, 0, 0, 0};
    int nleft = 0;
    for (int j = 0; j < nt; j++)
        if (T[j].on) nleft += next_round(&X, &T[j]), nwc_jt.nrounds++;
    /* Each kernel is timed when its candidates are compiled, its next round begun at once: the device times one while the
       workers compile the others'. Timed by the device's events, the runs of a pass queued back to back with an event between
       each two (the workers keep the cores busy: a wall clock around a launch would see this process wait for one; and the
       next kernel is loaded while the device runs them). Each candidate is loaded by a launch of one block, then 3 passes
       over them in turn: one run each, then the faster of two for those within 10 % of the best (events time a run to well
       under 1 %: the rest cannot win); the GPU kept busy 0.3 s first when it was idle (it clocks down), and kept busy by the
       last kernel timed while the workers compile. */
    cudaEvent_t ev[130];
    for (int e = 0; e < 130; e++) cudaEventCreate(&ev[e]);
    double idle = 0;
    int cur = -1, last = -1;
    for (int phase = 0; phase < 2; phase++) {
    if (phase) {   /* the followers: their leader's pick as their seed, it and their default timed */
        for (int j = 0; j < nt; j++) {
            ctune *t = &T[j];
            if (t->fol < 0 || t->lead >= 0) continue;
            /* the leader's pick taken as it is (no compile, no timing) when it beat the leader's default by 5 %: the same
               shape and family, so the same waves and tiles; else the follower keeps its default */
            const ctune *L = &T[t->fol];
            char sg[128];
            if (L->bt < 0.95 * L->t0 && nwc_conv_variant(&p->k[t->i], L->best, sg, sizeof sg)) memcpy(t->best, L->best, sizeof t->best);
            t->on = 0;
        }
    }
    while (nleft) {
        cc_pump(&X, nt);
        pool_pump(0);
        if (cur < 0 && (cur = tune_ready(T, nt, -1)) >= 0) {
            tune_prep(p, scratch, &T[cur]);
            if (T[cur].oom) {   /* (no room to time it: its default) */
                T[cur].on = 0, nleft--, cur = -1;
                continue;
            }
            if (last >= 0) tune_release(scratch, &T[last], &T[cur], nullptr), last = -1;
        }
        if (cur < 0) {
            if (last >= 0 && !T[last].oom && wall() > idle + 0.05) {   /* (about every 50 ms: the GPU is kept warm, the workers barely shared) */
                ctune *w = &T[last];
                __mcuda_launch(w->wm, w->wkn, w->wgrid, w->wblock, w->wshm, nullptr, cargs(w, -1));
                cudaDeviceSynchronize();
                idle = wall();
            }
            if (pool.n) pool_pump(X.run ? 2 : last >= 0 ? 20 : 1000);
            else usleep(1000);
            continue;
        }
        ctune *t = &T[cur];
        const int nc = t->nc;
        const double jl0 = nwc_wall();
        if (!t->oom && wall() > idle + 0.2) {
            nwc_jt.nwarm++;
            for (const double w1 = wall() + 0.3; wall() < w1;) {
                __mcuda_launch(t->m[0], t->cn[0], t->grid[0], t->block[0], t->shm[0], nullptr, cargs(t, 0));
                cudaDeviceSynchronize();
            }
        }
        double tb = 1e30;
        int nx = -1;
        for (int pass = 0; pass < 3; pass++) {
            int who[130], n = 0;
            cudaEventRecord(ev[0], nullptr);
            for (int c = 0; c < nc; c++)
                /* (one run each, then again those within 1.3 x the best, then within 1.1 x: a slow candidate - two to
                   four times the default's time, vesuvius_ps128's half of the timing - runs once) */
                for (int r = 0; r < 1 && t->tm[c] > 0 && (!pass || t->tm[c] < (pass == 1 ? 1.3 : 1.1) * tb); r++) {
                    __mcuda_launch(t->m[c], t->cn[c], t->grid[c], t->block[c], t->shm[c], nullptr, cargs(t, c));
                    if (verbose && !strcmp(verbose, "2") && cudaDeviceSynchronize())
                        fprintf(stderr, "nwc tune: conv kernel %d round %d [%s] failed: %s\n", t->i, t->round, t->seen[c], cudaGetErrorString(cudaGetLastError())), exit(1);
                    cudaEventRecord(ev[n + 1], nullptr);
                    who[n++] = c;
                }
            nwc_jt.ncl += n;
            if (!pass && (nx = tune_ready(T, nt, cur)) >= 0) {   /* the next kernel loaded while the device runs these */
                const double jq0 = nwc_wall();
                tune_prep(p, scratch, &T[nx]);
                nwc_jt.tload += nwc_wall() - jq0;
            }
            {
                const cudaError_t e = cudaEventSynchronize(ev[n]);
                if (e) nwc_fail("nwc tune: conv kernel %d round %d: a candidate failed: %s (NWC_TUNE_VERBOSE=2 names it)", t->i, t->round, cudaGetErrorString(e));
            }
            for (int q = 0; q < n; q++) {
                float ms = 0;
                cudaEventElapsedTime(&ms, ev[q], ev[q + 1]);
                if (ms * 1e-3 < t->tm[who[q]]) t->tm[who[q]] = ms * 1e-3;
            }
            for (int c = 0; c < nc; c++)
                if (t->tm[c] > 0 && t->tm[c] < tb) tb = t->tm[c];
        }
        if (scr_guard_hit(p, scratch, t->sl, t->ns) >= 0)   /* (someone wrote past a buffer: each run alone to find who) */
            for (int c = 0; c < nc; c++) {
                if (!(t->tm[c] > 0)) continue;
                scr_guard_reset(p, scratch, t->sl, t->ns);
                __mcuda_launch(t->m[c], t->cn[c], t->grid[c], t->block[c], t->shm[c], nullptr, cargs(t, c));
                const cudaError_t e = cudaDeviceSynchronize();
                if (e) nwc_fail("nwc tune: conv kernel %d candidate %d [%s] failed: %s", t->i, c, t->seen[c], cudaGetErrorString(e));
                const int h = scr_guard_hit(p, scratch, t->sl, t->ns);
                if (h < 0) continue;
                fprintf(stderr, "nwc tune: conv kernel %d candidate %d [%s] writes past its buffer %d (slot %d): dropped\n", t->i, c, t->seen[c], h, t->sl[h]);
                t->tm[c] = 1e30;
                if (!c) fprintf(stderr, "nwc tune: conv kernel %d: its DEFAULT schedule writes out of bounds (the step runs it untuned)\n", t->i);
            }
        scr_guard_reset(p, scratch, t->sl, t->ns);
        idle = wall();
        int pick = -1;
        double rbest = 1e30, t0c = 1e30;
        for (int c = 0; c < nc; c++) {
            if (t->tm[c] < 0) t->tm[c] = 1e30;
            if (verbose) fprintf(stderr, "nwc tune: conv kernel %d round %d [%s]: %.3f ms\n", t->i, t->round, t->seen[c], t->tm[c] * 1e3);
            if (!c) t0c = t->tm[c];
            if (t->tm[c] < rbest) rbest = t->tm[c], pick = c;
        }
        {
            const int f = pick < 0 ? 0 : pick;
            t->wm = t->m[f], t->wkn = t->cn[f], t->wshm = t->shm[f];
            free(t->wpv), t->wnpv = t->npv[f], t->wpv = malloc(sizeof *t->wpv * (size_t)(t->wnpv + 1));
            if (t->wnpv) memcpy(t->wpv, t->pv[f], sizeof *t->wpv * (size_t)t->wnpv);
            memcpy(t->wgrid, t->grid[f], sizeof t->wgrid), memcpy(t->wblock, t->block[f], sizeof t->wblock);
        }
        if (t->round == 0) t->bt = t0c, t->t0 = t0c;
        nwc_jt.tcl += nwc_wall() - jl0;
        t->round++;
        /* this kernel's buffers kept (it keeps the GPU warm), the one kept before let go */
        if (last >= 0) tune_release(scratch, &T[last], t, nx >= 0 ? &T[nx] : nullptr);
        last = cur, cur = nx;
        for (int c = 0; c < nc; c++) {
            tune_log("conv", t->i, c, t->score[c], t->tm[c]);
            if (c) pri_add(t->fam & 3, t->cpi[c], t->cval[c], t->tm[c], t0c);
        }
        if (pick <= 0 || rbest > 0.98 * t0c || (t->bound > 0 && rbest <= troof() * t->bound)) {
            if (pick > 0 && rbest <= 0.98 * t0c) memcpy(t->best, t->cand[pick], sizeof t->best), t->bt = rbest;
            t->on = 0, nleft--;
        }
        else {
            memcpy(t->best, t->cand[pick], sizeof t->best), t->bt = rbest;
            if (next_round(&X, t)) nwc_jt.nrounds++;
            else nleft--;
        }
    }
    }
    for (int e = 0; e < 130; e++) cudaEventDestroy(ev[e]);
    if (last >= 0) tune_release(scratch, &T[last], cur >= 0 ? &T[cur] : nullptr, nullptr);
    if (cur >= 0) tune_release(scratch, &T[cur], nullptr, nullptr);
    free(pre), free(X.srcs), free(X.own), free(X.idx);
    for (int j = 0; j < nt; j++) {
        ctune *t = &T[j];
        const int *best = t->lead < 0 ? t->best : T[t->lead].best;
        if (t->lead < 0) {
            nwc_jt.nconv++;
            if (verbose)
                fprintf(stderr, "nwc tune: conv kernel %d: %d %d %d %d %d %d %d %d %d, %.3f ms\n", t->i, best[0], best[1], best[2], best[3], best[4],
                        best[5], best[6], best[7], best[8], t->bt * 1e3);
            if (t->bt < 1e29) {
                nwc_kt_note(p, t->i, t->bt, 1);
                if (nwc_perflint())
                    nwc_remark("tune", 3, p, t->i, nullptr, "tune-conv", 0, t->bound > 0 && t->bt > 1.5 * t->bound ? "over 1.5x its floor tuned: a variant beyond the conv tuner's (conv_cu.c nwc_conv_variant), or the kernel's own remarks" : "",
                               "tuned: [%d %d %d %d %d %d %d %d %d] after %d rounds, the default %.3f ms -> %.3f ms (%.0f %%), %.2fx the floor", best[0], best[1], best[2],
                               best[3], best[4], best[5], best[6], best[7], best[8], t->round, t->t0 * 1e3, t->bt * 1e3, t->t0 > 0 ? 100 * (1 - t->bt / t->t0) : 0,
                               t->bound > 0 ? t->bt / t->bound : 0);
                int sms, thr, fam;
                size_t smem;
                double ft[3];
                conv_dev(&sms, &thr, &smem);
                nwc_conv_model(&p->k[t->i], p->k[t->i].dv, sms, thr, smem, &fam, ft);
                nbr_add("conv-nbr", fam, ft, best);
                if (t->fol < 0) picks_note('c', t->geom, best);   /* (searched: not a follower) */
            }
            char tp[1400];
            FILE *f = t->oom ? nullptr : nwc_cache_wopen(t->path, tp, sizeof tp);
            if (f) {
                for (int q = 0; q < NWC_DV; q++) fprintf(f, "%d ", best[q]);
                fprintf(f, "\n");
                nwc_cache_wclose(f, tp, t->path);
            }
        }
        memcpy(p->k[t->i].dv, best, sizeof t->best);
        free(t->path), free(t->wpv);
        for (int c = 0; c < 64; c++) free(t->pv[c]);
    }
    free(T);
    pri_save();
    nwc_jt.tconv += nwc_wall() - jc0;
    for (int i = 0; i < p->nk; i++) p->k[i].msk = msk[2 * i], p->k[i].wino = msk[2 * i + 1];
    free(msk);
}

/* the step's arena on the device; when it does not fit, say so with the numbers and stop (exit 2: no core dump, nothing
   to debug; the planner already said why on stderr) */
#include <setjmp.h>
extern jmp_buf *nwc_fail_jmp;
/* One arena the GPU programs share (NWC_MEM_SHARE=0: each its own). Programs run one after another on one stream - a step,
   then its optimiser's update with accumulation above 1, an evaluation, the inference program - and each kept its own
   arena until nwc_jit_reset, side by side on the device. Every read of a program's temporaries is on that stream (its
   outputs' downloads, the big ones' device copies, an overlapped plan's copies joined at its end), so the next program may
   take the bytes. Grown when a program needs more: the others pointed at the new one (their graphs rebuilt, the bound
   buffers differ). A data parallel step's replica 0 too (dp.c follows the pointer; its other replicas share a pool of dp.c's). */
static int share_on(void)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_MEM_SHARE") && !strcmp(getenv("NWC_MEM_SHARE"), "0"));
    return on;
}
int64_t nwc_shared_arena_bytes(void) { return share_on() ? (int64_t)sharena.bytes : 0; }
int nwc_arena_share(void) { return share_on(); }
static void arena_alloc_own(jprog *p);
/* ---- what the card holds beside a step's arena ----
   NWC_MEM_REPORT or NWC_PLAN_VERBOSE: after a program's fourth run, the card's use by what nwc asked for, and the rest by when it came: what was
   there before the first arena (the context; other processes), and what the driver took at the first run (the kernels' code, their threads'
   local memory) and at the capture of the step's graph. A plan's budget has to leave that room (NWC_VRAM_RESERVE) */
static double acc_base = -1, acc_run[5];   /* (used before the first arena; beside nwc's own after run 1..4) */
static double card_rest(double *used, double *tot)   /* the card's use less what nwc asked for */
{
    size_t fr = 0, t = 0;
    if (cudaMemGetInfo(&fr, &t) || !t) return -1;
    double own = (double)sharena.bytes + (double)dev_reads;
    for (nt_node *q = nwc_persist_head(); q; q = q->pnext)
        if (q->dbuf) own += (double)nwc_param_bytes(q);
    for (size_t i = 0; i < tabcap; i++) {
        const jprog *p = tab ? tab[i] : nullptr;
        if (!p || p->backend != BK_GPU) continue;
        if (p->arena && !p->ashared) own += (double)p->arena_bytes;
        if (p->kbuf) own += (double)p->kbytes;
        for (int r = 0; p->oside && r < p->nroot; r++)
            if (p->oside[r]) own += (double)p->slot[p->root[r].slot].numel * esize(p->slot[p->root[r].slot].dt);
        for (int s = 0; p->iside && s < p->nslot; s++)
            if (p->iside[s]) own += (double)p->slot[s].numel * esize(p->slot[s].dt);
    }
    *used = (double)(t - fr), *tot = (double)t;
    return *used - own;
}
static int acc_on(void)
{
    static int on = -1;
    if (on < 0) on = nwc_mem_report() || (getenv("NWC_PLAN_VERBOSE") && strcmp(getenv("NWC_PLAN_VERBOSE"), "0"));
    return on;
}
static void dev_account(const jprog *p)   /* (after each of a program's first four runs) */
{
    if (!acc_on() || p->gruns < 1 || p->gruns > 4) return;
    double used = 0, tot = 0, in = 0, out = 0, par = 0;
    acc_run[p->gruns] = card_rest(&used, &tot);
    if (p->gruns < 4) return;
    for (int s = 0; p->iside && s < p->nslot; s++) in += p->iside[s] ? (double)p->slot[s].numel * esize(p->slot[s].dt) : 0;
    for (int r = 0; p->oside && r < p->nroot; r++) out += p->oside[r] ? (double)p->slot[p->root[r].slot].numel * esize(p->slot[p->root[r].slot].dt) : 0;
    for (nt_node *q = nwc_persist_head(); q; q = q->pnext) par += q->dbuf ? (double)nwc_param_bytes(q) : 0;
    char held[400];
    nwc_dev_held(held, sizeof held);
    fprintf(stderr, "nwc mem: the card: %.2f GB in use of %.2f: this step's arena %.2f, parameters and optimiser state %.2f, second copies of its inputs %.2f and outputs %.2f, its constants %.2f; "
                    "not asked for by nwc %.2f: %.2f before the first arena, then %.2f after the first run (kernels' code, threads' local memory), %.2f after the second, %.2f after the fourth\n",
            used * 1e-9, tot * 1e-9, (double)p->arena_bytes * 1e-9, par * 1e-9, in * 1e-9, out * 1e-9, p->kbuf ? (double)p->kbytes * 1e-9 : 0, acc_run[4] * 1e-9, acc_base * 1e-9, acc_run[1] * 1e-9,
            acc_run[2] * 1e-9, acc_run[4] * 1e-9);
    fprintf(stderr, "nwc mem: in all: %s\n", held);
}
static double calib_mhz, calib_gbs;   /* (dev_measure's: 0 until measured or read) */
static void dev_measure(double *mhz, double *gbs);
static void arena_alloc(jprog *p)
{
    if (acc_base < 0 && acc_on()) {
        double u, t;
        acc_base = card_rest(&u, &t);
    }
    if (!calib_mhz) {   /* (the device's calibration, if not cached yet, before the first arena takes the memory it copies in) */
        double a, b;
        dev_measure(&a, &b);
    }
    if (!share_on()) {
        arena_alloc_own(p);
        return;
    }
    if (p->arena_bytes > sharena.bytes) {
        retire();
        ck(cudaDeviceSynchronize(), "arena grow");
        if (sharena.ptr) nwc_gfreed(sharena.ptr, sharena.bytes), cudaFree(sharena.ptr), sharena.ptr = nullptr;
        const size_t was = sharena.bytes;
        sharena.bytes = 0;
        arena_alloc_own(p);   /* (out of memory: says so and stops) */
        sharena.ptr = p->arena, sharena.bytes = p->arena_bytes;
        for (int i = 0; i < nshp; i++) shp[i]->arena = sharena.ptr;
        if (getenv("NWC_MEM_SHARE_LOG")) fprintf(stderr, "nwc: the shared arena %.1f -> %.1f MB (%d programs)\n", was / 1e6, sharena.bytes / 1e6, sharena.users + 1);
    }
    p->arena = sharena.ptr, p->ashared = 1, sharena.users++;
    if (nshp == capshp) shp = realloc(shp, (size_t)(capshp = capshp ? 2 * capshp : 64) * sizeof *shp);
    shp[nshp++] = p;
}
static void arena_alloc_own(jprog *p)
{
    const cudaError_t e = cudaMalloc(&p->arena, p->arena_bytes);
    if (e == cudaSuccess) return;
    if (e != cudaErrorMemoryAllocation || nwc_fail_jmp) ck(e, "arena alloc");
    size_t fr = 0, tot = 0;
    (void)cudaGetLastError();
    cudaMemGetInfo(&fr, &tot);
    fprintf(stderr, "nwc: the step does not fit in %.1f GB: its arena needs %.2f GB beside %.2f GB of parameters and optimiser state, "
                    "%.2f GB of the device free; try a smaller patch or batch (the nets: argument 3, NWC_NET_BATCH), NWC_ACT=fp8 or mx4, "
                    "NWC_VRAM to plan for less, or a larger GPU\n",
            tot / 1e9, p->arena_bytes / 1e9, nwc_persist_bytes() / 1e9, fr / 1e9);
    char held[400];
    nwc_dev_held(held, sizeof held);
    fprintf(stderr, "nwc: held on the device besides: %s\n", held);
    exit(2);
}
/* ---- kernels named by their text ----
   A kernel's name was its index in its program (k<i>), so the same kernel at another index - the inference program's
   kernels are the training one's forward ones, a test's are a net's, a mode's elementwise kernels another mode's - was
   another PTX text, and mcuda's cache (keyed by the text) compiled it again: the integration gate's cache held 55k kernel
   texts, 21k of them distinct once their names were taken out. Now a kernel is named q<hash of its text without its name>
   (and its finisher <name>_f), so a kernel compiles once per machine whatever program, test, net or mode it is in. */
static int kc_idch(int c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
static const char *kc_intern(const char *s)   /* one string per name for the life of the process (mcuda caches a launch by the name's address) */
{
    static char **tab;
    static size_t cap, n;
    uint64_t h = fnv1(s, 1469598103934665603ull);
    if (n * 2 >= cap) {
        const size_t nc = cap ? 2 * cap : 1024;
        char **t = calloc(nc, sizeof *t);
        for (size_t i = 0; i < cap; i++)
            if (tab[i]) {
                size_t j = fnv1(tab[i], 1469598103934665603ull) & (nc - 1);
                while (t[j]) j = (j + 1) & (nc - 1);
                t[j] = tab[i];
            }
        free(tab), tab = t, cap = nc;
    }
    size_t j = h & (cap - 1);
    while (tab[j] && strcmp(tab[j], s)) j = (j + 1) & (cap - 1);
    if (!tab[j]) tab[j] = strdup(s), n++;
    return tab[j];
}
/* the occurrences of the identifier name (alone, or as the start of name_...) in body replaced by rep */
static char *kc_rename(const char *body, const char *name, const char *rep)
{
    const size_t nl = strlen(name), rl = strlen(rep), bl = strlen(body);
    size_t cap = bl + 1, o = 0;
    char *out = malloc(cap);
    for (size_t i = 0; i < bl;) {
        if (body[i] == name[0] && !strncmp(body + i, name, nl) && (i == 0 || !kc_idch(body[i - 1])) &&
            (!kc_idch(body[i + nl]) || body[i + nl] == '_')) {
            if (o + rl + 1 > cap) out = realloc(out, cap = 2 * cap + rl);
            memcpy(out + o, rep, rl), o += rl, i += nl;
            continue;
        }
        /* (up to the next place name's first byte is, at once) */
        const char *nx = memchr(body + i + 1, name[0], bl - i - 1);
        const size_t j = nx ? (size_t)(nx - body) : bl;
        if (o + (j - i) + 1 > cap) out = realloc(out, cap = 2 * cap + (j - i));
        memcpy(out + o, body + i, j - i), o += j - i, i = j;
    }
    out[o] = 0;
    return out;
}
/* the emitters' numbered names (b<slot> a buffer, t<node> an expression's value, v<i> a variable, and names made from them,
   b<slot>_...) renumbered in the order they first appear, each letter on its own: the same kernel over other buffers or built
   from another pool (a U-Net's repeated blocks, the inference program's kernels in the training one) is then the same text.
   A bijection on such names, so the kernel means what it did; a name after '.' (PTX's .b32, a member) is not one */
char *nwc_kc_ids(const char *s)
{
    enum { NP = 3 };
    static const char pre[NP] = {'b', 't', 'v'};
    int *map[NP] = {0}, cap[NP] = {0}, nm[NP] = {0};
    const size_t n = strlen(s);
    size_t cp = n + 64, o = 0;
    char *out = malloc(cp);
    for (size_t i = 0; i < n;) {
        const char c = s[i];
        int pi = -1;
        if (i == 0 || (!kc_idch(s[i - 1]) && s[i - 1] != '.'))
            for (int q = 0; q < NP; q++)
                if (c == pre[q] && s[i + 1] >= '0' && s[i + 1] <= '9') pi = q;
        if (pi >= 0) {
            size_t j = i + 1;
            long v = 0;
            while (s[j] >= '0' && s[j] <= '9' && v < 100000000) v = v * 10 + (s[j] - '0'), j++;
            if (!(s[j] >= '0' && s[j] <= '9') && (!kc_idch(s[j]) || s[j] == '_') && !(s[i + 1] == '0' && j > i + 2)) {
                if (v >= cap[pi]) {
                    const int nc = (int)v + 64;
                    map[pi] = realloc(map[pi], sizeof **map * (size_t)nc);
                    for (int z = cap[pi]; z < nc; z++) map[pi][z] = -1;
                    cap[pi] = nc;
                }
                if (map[pi][v] < 0) map[pi][v] = nm[pi]++;
                if (o + 24 > cp) out = realloc(out, cp = 2 * cp + 24);
                {   /* c and the number, as "%c%d" (sprintf was a tenth of a warm build's host time) */
                    char d[12];
                    int nd = 0;
                    unsigned x = (unsigned)map[pi][v];
                    do d[nd++] = (char)('0' + x % 10), x /= 10; while (x);
                    out[o++] = c;
                    while (nd) out[o++] = d[--nd];
                }
                i = j;
                continue;
            }
        }
        if (kc_idch(c)) {   /* (the rest of an identifier or number as it is) */
            size_t j = i;
            while (j < n && kc_idch(s[j])) j++;
            if (o + (j - i) + 1 > cp) out = realloc(out, cp = 2 * cp + (j - i));
            memcpy(out + o, s + i, j - i), o += j - i, i = j;
            continue;
        }
        if (o + 2 > cp) out = realloc(out, cp = 2 * cp);
        out[o++] = s[i++];
    }
    out[o] = 0;
    for (int q = 0; q < NP; q++) free(map[q]);
    return out;
}
char *nwc_kc_ids_free(char *s)
{
    char *r = nwc_kc_ids(s);
    free(s);
    return r;
}
/* ---- a map's sizes as its arguments: emit.c prints them as markers \001<type><hex>\002 (emit.c num); here each distinct
   type and value becomes a parameter nwcP<i>, in the order they first appear, declared after the buffers of every kernel of
   the text (a finisher k<i>_f is launched with the same arguments). Their values, the bytes a launch passes (the first 4 or
   8 of a little-endian word), in *pv ---- */
uint64_t nwc_udiv_magic(uint64_t d)   /* d in [1, 2^31): m | l << 32, x / d = (mulhi(x, m) + x) >> l for x < 2^31 */
{
    int l = 0;
    while ((1ull << l) < d) l++;
    const uint64_t m = ((1ull << 32) * ((1ull << l) - d)) / d + 1;
    return m | (uint64_t)l << 32;
}
static size_t kc_lit(char *out, char ty, uint64_t v)   /* the literal a marker stands for, written at out (48 bytes) */
{
    switch (ty) {
    case 'i': return (size_t)sprintf(out, "%d", (int)(uint32_t)v);
    case 'u': return (size_t)sprintf(out, "%uu", (unsigned)v);
    case 'l': return (size_t)sprintf(out, "%lldll", (long long)v);
    case 'L': return (size_t)sprintf(out, "%lluull", (unsigned long long)v);
    case 'f': return (size_t)sprintf(out, "nwc_float(0x%08xu)", (unsigned)v);
    case 'D': return (size_t)sprintf(out, "%lluull", (unsigned long long)nwc_udiv_magic(v));
    case 'P': return (size_t)sprintf(out, "0ull");   /* (a frozen program: no step word, the seeds as they are) */
    default: nwc_fail("kc_lits: marker type %c", ty);
    }
}
/* whether a text's sizes stay literals: where the work is large, 2^20 or more positions, voxels or a stride as long as that among
   its numbers. A constant folds where an argument cannot (a concatenation's halves each read their own input alone, a stride of a
   power of two is a shift) and takes no register: WSM's last concatenation 688 -> 520 instructions, 60 -> 40 loads. Read from the
   text, so that the program and the tuners name a kernel alike. NWC_KLIFT=1: always arguments; 0: never; n: from n positions on */
int nwc_klift_n;   /* (the sizes lifted: tests) */
static int kc_big(const char *s)
{
    const char *e = getenv("NWC_KLIFT");
    const uint64_t lim = e && !strcmp(e, "1") ? UINT64_MAX : e ? strtoull(e, nullptr, 10) : 1u << 20;
    for (const char *q = strchr(s, '\001'); q; q = strchr(q + 1, '\001')) {
        const uint64_t v = strtoull(q + 2, nullptr, 16);
        if ((q[1] == 'i' && (int32_t)(uint32_t)v >= 0 && v >= lim) || (q[1] == 'l' && (int64_t)v >= 0 && v >= lim) || (e && !lim)) return 1;
    }
    return 0;
}
static char *klift(const char *s, uint64_t **pv, int *npv)
{
    *pv = nullptr, *npv = 0;
    if (!strchr(s, '\001')) return strdup(s);
    struct { char ty; uint64_t v; } *P = nullptr;
    int n = 0;
    /* at most KL_MAX values lifted, and the buffers and values together under KL_ARGS arguments (mcuda's PTX reader takes
       256, CUDA 4 KB of them); the rest stay literals. A fused map of thousands of distinct offsets (a 25^3 window's taps, before
       lib/ops.c pool went separable) lifted ~317 KB of them, and mcc refused the kernel */
    enum { KL_MAX = 160, KL_ARGS = 240 };
    int nbuf = 0;
    for (const char *g = strstr(s, "__global__"); g; g = strstr(g + 10, "__global__")) {
        const char *a = strchr(g, '(');
        if (a && a - g < 64 && !strncmp(a - 17, "__launch_bounds__", 17)) a = strchr(strchr(a, ')'), '(');
        if (!a) break;
        int depth = 0, nb = 1;
        for (const char *c = a; *c; c++)
            if (*c == '(') depth++;
            else if (*c == ')' && !--depth) break;
            else if (*c == ',' && depth == 1) nb++;
        if (nb > nbuf) nbuf = nb;
    }
    const int cap_n = kc_big(s) ? 0 : nbuf + KL_MAX > KL_ARGS ? (KL_ARGS > nbuf ? KL_ARGS - nbuf : 0) : KL_MAX;
    size_t cap = strlen(s) + 64, o = 0;
    char *out = malloc(cap);
    for (const char *q = s; *q;) {
        if (*q != '\001') {
            if (o + 2 > cap) out = realloc(out, cap *= 2);
            out[o++] = *q++;
            continue;
        }
        const char ty = q[1];
        char *e;
        const uint64_t v = strtoull(q + 2, &e, 16);
        if (*e != '\002') nwc_fail("klift: a bad marker");
        q = e + 1;
        int i = 0;
        while (i < n && !(P[i].ty == ty && P[i].v == v)) i++;
        if (i == n && n >= cap_n && ty != 'P') {   /* (past the cap: the literal) */
            if (o + 48 > cap) out = realloc(out, cap = 2 * cap + 48);
            o += kc_lit(out + o, ty, v);
            continue;
        }
        if (i == n) {
            P = realloc(P, sizeof *P * (size_t)(n + 1));
            P[n].ty = ty, P[n].v = v, n++;
        }
        if (o + 24 > cap) out = realloc(out, cap = 2 * cap + 24);
        o += (size_t)sprintf(out + o, "nwcP%d", i);
    }
    out[o] = 0;
    /* the declarations, after the buffers of each __global__ */
    size_t dl = 0;
    char *decl = malloc((size_t)n * 40 + 1);
    decl[0] = 0;
    for (int i = 0; i < n; i++) {
        const char *t = P[i].ty == 'i' ? "int" : P[i].ty == 'u' ? "unsigned" : P[i].ty == 'l' ? "long long" : P[i].ty == 'f' ? "float" : "unsigned long long";
        if (!strchr("iulLfDP", P[i].ty)) nwc_fail("klift: marker type %c", P[i].ty);
        dl += (size_t)sprintf(decl + dl, ", %s nwcP%d", t, i);
    }
    size_t c2 = o + 64, o2 = 0;
    char *res = malloc(c2);
    const char *q = out, *g;
    while ((g = strstr(q, "__global__"))) {
        const char *a = strchr(g, '(');
        if (a && !strncmp(a - 17, "__launch_bounds__", 17)) a = strchr(strchr(a, ')'), '(');   /* (past __launch_bounds__(..)) */
        if (!a) nwc_fail("klift: no parameters");
        int depth = 0;
        const char *c = a;
        for (; *c; c++)
            if (*c == '(') depth++;
            else if (*c == ')' && !--depth) break;
        if (!*c) nwc_fail("klift: unbalanced parameters");
        const size_t pre = (size_t)(c - q);
        if (o2 + pre + dl + 2 > c2) res = realloc(res, c2 = 2 * c2 + pre + dl);
        memcpy(res + o2, q, pre), o2 += pre;
        memcpy(res + o2, c[-1] == '(' ? decl + 2 : decl, c[-1] == '(' ? dl - 2 : dl), o2 += c[-1] == '(' ? dl - 2 : dl;
        q = c;
    }
    const size_t rest = strlen(q);
    if (o2 + rest + 1 > c2) res = realloc(res, c2 = o2 + rest + 1);
    memcpy(res + o2, q, rest + 1);
    free(out), free(decl);
    uint64_t *v = malloc(sizeof *v * (size_t)n);
    for (int i = 0; i < n; i++)
        switch (P[i].ty) {
        case 'i': case 'u': case 'f': v[i] = (uint32_t)P[i].v; break;
        case 'D': v[i] = nwc_udiv_magic(P[i].v); break;
        case 'P': v[i] = NWC_PV_SR, sr_used = 1; break;   /* (the step word's address, put in at each launch) */
        default: v[i] = P[i].v; break;
        }
    free(P);
    *pv = v, *npv = n, __atomic_fetch_add(&nwc_klift_n, n, __ATOMIC_RELAXED);
    return res;
}
/* the markers written as the literals they stand for (a frozen program's source: freeze.c) */
char *nwc_kc_lits(char *s)
{
    size_t cap = strlen(s) + 64, o = 0;
    char *out = malloc(cap);
    for (const char *q = s; *q;) {
        if (o + 48 > cap) out = realloc(out, cap = 2 * cap + 48);
        if (*q != '\001') {
            out[o++] = *q++;
            continue;
        }
        char *e;
        const uint64_t v = strtoull(q + 2, &e, 16);
        o += kc_lit(out + o, q[1], v);
        q = e + 1;
    }
    out[o] = 0;
    free(s);
    return out;
}
static char *kc_canon0(const char *body0, const char *name, char nm[32], uint64_t **pv, int *npv)   /* (nm: the name, not interned) */
{
    uint64_t *v0;
    int n0;
    char *lifted = klift(body0, &v0, &n0);
    if (pv) *pv = v0, *npv = n0;
    else {   /* (the step word alone: the GEMM tuner passes a null address, nwc_sr_none) */
        for (int i = 0; i < n0; i++)
            if (v0[i] != NWC_PV_SR) nwc_fail("kcanon: kernel %s takes its sizes as arguments here", name);
        free(v0);
    }
    char *body = nwc_kc_ids(lifted);
    free(lifted);
    char *z = kc_rename(body, name, "\001");
    snprintf(nm, 32, "q%016llx", (unsigned long long)fnv1(z, 1469598103934665603ull));
    free(z);
    char *r = kc_rename(body, name, nm);
    free(body);
    return r;
}
char *nwc_kcanon(const char *body, const char *name, const char **canon, uint64_t **pv, int *npv)
{
    char nm[32];
    char *r = kc_canon0(body, name, nm, pv, npv);
    *canon = kc_intern(nm);
    return r;
}
static const char *kc_fin(const char *name)   /* <name>_f, interned */
{
    char b[48];
    snprintf(b, sizeof b, "%s_f", name);
    return kc_intern(b);
}
static const char *kc_amx(const char *name)   /* <name>_a, interned (before <name>_p) */
{
    char b[48];
    snprintf(b, sizeof b, "%s_a", name);
    return kc_intern(b);
}
static const char *kc_pre(const char *name)   /* <name>_p, interned (a kernel before it) */
{
    char b[48];
    snprintf(b, sizeof b, "%s_p", name);
    return kc_intern(b);
}

/* each kernel's text emitted and renamed (nwc_kcanon), side by side: the emitters keep no state but idempotent lazy
   lookups (0.6 s of a warm ink3d run on one core) */
struct emit_par { const jprog *p; const char *pr; size_t pre0; char **body; char (*nm)[32]; };
static void emit_par_range(void *c, int64_t lo, int64_t hi)
{
    struct emit_par *a = c;
    for (int64_t i = lo; i < hi; i++) {
        char *one = nwc_emit_cu_range(a->p, (int)i, (int)i + 1), old[24];
        if (strncmp(one, a->pr, a->pre0)) nwc_fail("build: kernel %d's source does not begin with the prelude", (int)i);
        snprintf(old, sizeof old, "k%d", (int)i);
        kern *k = (kern *)&a->p->k[i];   /* (its own kernel's sizes: no other thread writes them) */
        free(k->pv);
        k->pv = nullptr, k->npv = 0;
        a->body[i] = kc_canon0(one + a->pre0, old, a->nm[i], &k->pv, &k->npv);
        free(one);
    }
}

/* ---- building ---- */
static void build(jprog *p)
{
    if (!p->nk) {   /* only copies: nothing to compile */
        if (p->arena_bytes) {
            if (p->backend == BK_GPU) arena_alloc(p);
            else if (!(p->arena = malloc(p->arena_bytes))) nwc_fail("out of memory (arena %zu bytes)", p->arena_bytes);
        }
        return;
    }
    stats.compiles++;
    const double jb0 = nwc_wall();
    nwc_jt.nbuild++;
    if (p->backend == BK_CPU) {
        char *src = nwc_emit_c(p);
        char *so = nwc_cc(src, 0);
        free(src);
        p->so = dlopen(so, RTLD_NOW);
        if (!p->so) nwc_fail("dlopen %s: %s", so, dlerror());
        free(so);
        void (*const *tbl)(void *const *, int64_t, int64_t) = dlsym(p->so, "nwc_kernels");
        if (!tbl) nwc_fail("no kernel table in the generated library");
        struct nwc_libm *lm = dlsym(p->so, "nwc_libm");
        if (!lm) nwc_fail("no math table in the generated library");
        *lm = libm;
        p->cfn = malloc((size_t)(p->nk ? p->nk : 1) * sizeof *p->cfn);
        for (int i = 0; i < p->nk; i++) p->cfn[i] = tbl[i];
        if (p->arena_bytes && !(p->arena = malloc(p->arena_bytes))) nwc_fail("out of memory (arena %zu bytes)", p->arena_bytes);
    } else {
        if (getenv("NWC_CONV_CANDS") && strcmp(getenv("NWC_CONV_CANDS"), "0")) nwc_conv_cands_done += nwc_conv_cands_cc(p);
        p->cfg = calloc((size_t)p->nk, sizeof *p->cfg);
        int anyg = 0;
        for (int i = 0; i < p->nk; i++) anyg |= p->k[i].kind == K_GEMM || (p->k[i].kind == K_CONV && p->k[i].rmacs >= CONV_TUNE_MACS);
        if (anyg) {   /* scratch buffers for timing: every slot, zeroed */
            void **scr = calloc((size_t)p->nslot, sizeof *scr);   /* (scr_take) */
            scr_p = p, scr_held = 0;
            tune(p, scr);
            struct cudaDeviceProp dp;
            cudaGetDeviceProperties(&dp, 0);
            tune_convs(p, scr, &dp);
            for (int s = 0; s < p->nslot; s++) scr_free1(scr, s);
            free(scr);
        }
        int lmem_rebuilt = 0;   /* (lmem_use_check: built again once, with the convs it set back to their defaults) */
    lmem_rebuild:
        /* a conv's packing kernel lays the weights out for the plan the conv took (direct or Winograd) */
        for (int i = 0; i < p->nk; i++)
            if (p->k[i].kind == K_CONV && !p->k[i].dc[0])
                for (int j = 0; j < p->nk; j++)
                    if (p->k[j].kind == K_CONVW && p->k[j].out == p->k[i].aux) p->k[j].wino = nwc_conv_pack(&p->k[i]);
        if (nwc_perflint())   /* (the schedules as tuned) */
            for (int i = 0; i < p->nk; i++) {
                if (p->k[i].kind == K_CONV) nwc_conv_lint(p, i);
                if (p->k[i].kind == K_GEMM) nwc_gemm_lint(p, i);
                if (p->k[i].untuned)
                    nwc_lint(p, i, "untuned", 0.05, nullptr, "a run with NWC_TUNE=1 (once a GPU and mcc: the choice is cached)",
                             "at its default schedule: the tuner has no choice cached (NWC_TUNE=0 / cached)");
            }
        /* in parts, each a module of its own: mcc (one core) runs on them side by side. A part ends at 64 kernels or 128 KB of
           kernel source (a fixed size, so that the parts and their place in mcc's cache do not depend on the machine) */
        const double je0 = nwc_wall();
        char *pr = nwc_emit_cu_range(p, 0, 0);   /* (the prelude, to measure the kernels' sources by) */
        const size_t pre0 = strlen(pr);
        /* each kernel's text, renamed to its content's name (nwc_kcanon); one copy of each name in the program */
        char **body = malloc(sizeof *body * (size_t)p->nk);
        p->kn = malloc(sizeof *p->kn * (size_t)p->nk);
        int *home = malloc(sizeof *home * (size_t)p->nk);   /* the kernel whose copy it uses (itself, or the first of its name) */
        char (*knm)[32] = malloc(sizeof *knm * (size_t)p->nk);
        nwc_pfor(p->nk, 8, emit_par_range, &(struct emit_par){p, pr, pre0, body, knm});
        for (int i = 0; i < p->nk; i++) p->kn[i] = kc_intern(knm[i]);
        if (getenv("NWC_EMIT_CHECK"))
            for (int i = 0; i < p->nk; i++) {
                char *b0 = body[i], nm0[32];
                struct emit_par a1 = {p, pr, pre0, body, knm};
                memcpy(nm0, p->kn[i], 32);
                knm = malloc(sizeof *knm * (size_t)p->nk);
                a1.nm = knm;
                emit_par_range(&a1, i, i + 1);
                if (strcmp(b0, body[i]) || strcmp(nm0, knm[i])) {
                    size_t d = 0;
                    while (b0[d] == body[i][d]) d++;
                    fprintf(stderr, "EMITCHECK kernel %d kind %d hm %d: %s vs %s at %zu: [%.80s] vs [%.80s]\n", i, p->k[i].kind, p->k[i].hm, nm0, knm[i], d, b0 + (d > 20 ? d - 20 : 0), body[i] + (d > 20 ? d - 20 : 0));
                }
                free(knm);
                body[i] = b0;
            }
        if (!getenv("NWC_EMIT_CHECK")) free(knm);
        for (int i = 0; i < p->nk; i++) {
            home[i] = i;
            for (int j = i - 1; j >= 0 && home[i] == i; j--)
                if (p->kn[j] == p->kn[i]) home[i] = home[j];
        }
        if (getenv("NWC_KLIST")) {   /* (measuring: a line a distinct kernel, its name, kind, what it is and its text's size) */
            FILE *kl = fopen(getenv("NWC_KLIST"), "a");
            for (int i = 0; kl && i < p->nk; i++) {
                if (home[i] != i) continue;
                const kern *k = &p->k[i];
                char d[160] = "";
                if (k->kind == K_CONV || k->kind == K_CONVW) nwc_conv_desc(k, d, sizeof d);
                else snprintf(d, sizeof d, "rank %d red %d %s%s%s", k->rank, k->nred, nwc_cu_blockred(k) ? "block" : nwc_cu_warpred(k) ? "warp" : nwc_cu_colred(k) ? "col" : "",
                              k->dw ? " dw" : "", k->hm > 1 ? " hfused" : "");
                fprintf(kl, "%s %d %zu %d %s shape", p->kn[i], k->kind, strlen(body[i]), k->npv, d);
                for (int a = 0; a < k->rank; a++) fprintf(kl, " %lld", (long long)k->shape[a]);
                for (int a = 0; a < k->nred; a++) fprintf(kl, "%s%lld", a ? " " : " red ", (long long)k->red[a]);
                fprintf(kl, " out s%d\n", k->out);
            }
            if (kl) fclose(kl);
        }
        if (getenv("NWC_KSRC"))   /* (reading: each distinct kernel's text as <dir>/<its name>.cu) */
            for (int i = 0; i < p->nk; i++) {
                if (home[i] != i) continue;
                char fn[1200];
                snprintf(fn, sizeof fn, "%s/%s.cu", getenv("NWC_KSRC"), p->kn[i]);
                FILE *f = fopen(fn, "w");
                if (f) fputs(body[i], f), fclose(f);
            }
        int np = 0, *k0 = malloc(sizeof *k0 * (size_t)(p->nk + 1)), *kpart = malloc(sizeof *kpart * (size_t)p->nk);
        char **srcs = malloc(sizeof *srcs * (size_t)(p->nk ? p->nk : 1));
        int cached = 1;
        for (int i = 0; i < p->nk;) {
            int e = i;
            const int i0 = i;
            size_t len = 0, sl = pre0;
            char *src = malloc(pre0 + 1);
            memcpy(src, pr, pre0 + 1);
            int own = 0;   /* (kernels whose text an earlier one has are in that one's part: not counted, not repeated) */
            while (e < p->nk && own < 64 && len < 128 * 1024) {
                if (home[e] == e) {
                    const size_t bl = strlen(body[e]);
                    src = realloc(src, sl + bl + 1), memcpy(src + sl, body[e], bl + 1), sl += bl, len += bl, own++;
                }
                kpart[e++] = np;
            }
            i = e;
            if (!own) {
                free(src);
                continue;
            }
            k0[np] = i0, srcs[np] = src, cached &= nwc_cc_cached(srcs[np], 1), np++;
        }
        free(pr);
        for (int i = 0; i < p->nk; i++) free(body[i]);
        free(body);
        k0[np] = p->nk;
        const double je1 = nwc_wall();
        if (!cached) pool_open();
        char **paths = nwc_cc_many(srcs, np, 1);
        if (!lmem_rebuilt && !getenv("NWC_NO_LMEM_CHECK") && lmem_use_check(p, paths, np, kpart, home)) {
            for (int s = 0; s < np; s++) free(paths[s]), free(srcs[s]);
            free(paths), free(srcs), free(k0), free(kpart), free(home), free(p->kn);
            p->kn = nullptr, lmem_rebuilt = 1;
            goto lmem_rebuild;
        }
        const double je2 = nwc_wall();
        struct __mcuda_module **mods = malloc(sizeof *mods * (size_t)np);
        for (int s = 0; s < np; s++) mods[s] = ptx_module(paths[s]), mods[s]->name = "nwc", free(srcs[s]);
        /* every part in mcc's cache: the program was built before with this compiler, its kernels' machine code in mcuda's
           cache with it - the precompile's check (each kernel's text hashed, as its first launch does again) skipped: 0.5 s
           of a warm ink3d run. (A cache that lost the machine code compiles it at the first launches.) */
        {
            /* a stamp per set of modules, compiler and device: written after a precompile, so a cache whose PTX is from
               an earlier compiler (its own SASS keyed apart) still precompiles once */
            struct cudaDeviceProp dp;
            uint64_t h = fnv1(cudaGetDeviceProperties(&dp, 0) ? "?" : dp.name, nwc_mcc_id() ^ 0x707265ull);
            for (int q = 0; q < np; q++) h = fnv1(paths[q], h * 31 + 1);
            char st[1200];
            snprintf(st, sizeof st, "%s/pre", nwc_cache_dir());
            mkdir(st, 0755);
            snprintf(st, sizeof st, "%s/pre/%016llx", nwc_cache_dir(), (unsigned long long)h);
            if (!nwc_freeze_dry && (!cached || getenv("NWC_PRECOMPILE_ALWAYS") || access(st, F_OK))) {
                int *q = !cached && ov_on() ? malloc(sizeof *q * 2 * (size_t)(np ? np : 1)) : nullptr;
                if (q && cu_precompile_start(paths, mods, np, q))   /* (the stamp once the first run has them all: ov_end) */
                    p->ovq = q, p->novq = np, p->ovst = strdup(st);
                else {
                    free(q);
                    if (!p->novq) cu_precompile_many(paths, mods, np, p->nk);
                    FILE *sf = fopen(st, "w");
                    if (sf) fclose(sf);
                }
            }
        }
        nwc_jit_log("build %d %.3f %.3f %.3f %.3f", p->nk, je1 - je0, je2 - je1, nwc_wall() - je2, je0 - jb0);
        if (getenv("NWC_JIT_TIMES"))
            fprintf(stderr, "nwc build: %d kernels, emit %.1f s, mcc %.1f s, precompile %.1f s (tuning before: %.1f s)\n", p->nk, je1 - je0, je2 - je1,
                    nwc_wall() - je2, je0 - jb0);
        for (int s = 0; s < np; s++) free(paths[s]);
        free(paths), free(srcs);
        if (!pool.hold && !pool.own) pool_close("built");
        p->kmod = malloc(sizeof *p->kmod * (size_t)p->nk);
        for (int i = 0; i < p->nk; i++) p->kmod[i] = mods[kpart[home[i]]];
        if (p->novq) {
            p->ovk = malloc(sizeof *p->ovk * (size_t)p->nk), p->ovld = calloc((size_t)p->novq, 1);
            for (int i = 0; i < p->nk; i++) p->ovk[i] = kpart[home[i]];
        }
        free(mods), free(k0), free(kpart), free(home);
        if (p->arena_bytes && pool.n) {   /* (the workers' contexts take GPU memory - own SASS workers too, cold mednext ran out without this: closed when the arena needs it) */
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) || (double)fr < (double)p->arena_bytes + 5e8) {
                /* (own SASS workers: what was sent to them made first - closed with it unsent, the rest of a cold build's
                   kernels were made one at a time at the first run: mega2 P512's distill set on a vast 5060 Ti, 464 of 528
                   kernels, 63-97 s of SASS for ~8 s) */
                if (pool.own)
                    while (pool.n && !pool_done(pool.seq0, pool.nseq)) pool_pump(1000);
                pool_close("the arena's device memory");
            }
        }
        if (p->arena_bytes) arena_alloc(p);
    }
    nwc_jt.build += nwc_wall() - jb0;
}

/* ---- running ---- */
typedef struct { void (*fn)(void *const *, int64_t, int64_t); void *const *B; int64_t inner; } cjob;

static void cpu_slice(void *ctx, int64_t lo, int64_t hi)
{
    const cjob *j = ctx;
    j->fn(j->B, lo, hi);
}

static size_t esize(nt_dtype dt) { return dt == NT_U8 ? 1 : (int)dt == ST_BF16 ? 2 : 4; }

static double wall(void);
int nwc_cu_split(const jprog *, const kern *);
/* NWC_PROFILE=1: every kernel synchronised and timed; the totals per kernel print at exit */
static int prof;
/* each entry snapshots what the report needs: the program may be freed (nt_free_all) before the atexit dump */
typedef struct { const jprog *p; int k; double t, mn; long n; char what[96]; double bytes, macs; int bf; const char *kn; int id, pno; char *lop; } profent;
static int profid, profprogs;   /* (NWC_PERFLINT: an entry's remarks name it by id); the programs that ran so far: pno, in their order */
static profent *profs;
static int nprof, capprof;
static void prof_desc(const jprog *p, int ki, profent *e)
{
    const kern *k = &p->k[ki];
    char *what = e->what;
    const size_t sz = sizeof e->what;
    if (k->kind == K_CONV || k->kind == K_CONVW) nwc_conv_desc(k, what, sz);
    else if (k->kind == K_GEMM) snprintf(what, sz, "gemm%s %lldx%lldx%lld b%lld", k->grole == 1 ? "-dgrad" : k->grole == 2 ? "-wgrad" : "", (long long)k->gm, (long long)k->gn, (long long)k->gk, (long long)k->gb);
    else if (k->kind == K_ATTN)
        snprintf(what, sz, "attn%s %s %lldx%lld d%lld/%lld b%lld", k->dc[7] ? "-bwd" : "", nwc_attn_tc(k) ? nwc_attn_f8(k) ? "fp8" : "bf16" : "f32",
                 (long long)k->dc[1], (long long)k->dc[2], (long long)k->dc[3], (long long)k->dc[4], (long long)k->dc[0]);
    else {
        int64_t w = 1, r = 1;
        for (int d = 0; d < k->rank; d++) w *= k->shape[d];
        for (int d = 0; d < k->nred; d++) r *= k->red[d];
        snprintf(what, sz, "%s out %lld red %lld", k->kind == K_MAP ? "map" : k->kind == K_SCATTER ? "scatter" : k->kind == K_MX4 ? "mx4" :
                 (int)p->slot[k->out].dt == ST_BF16 ? "store-bf16" : (int)p->slot[k->out].dt == ST_MX8 ? "store-fp8" : "store-mx4", (long long)w, (long long)r);
    }
    e->bytes = k->rbytes, e->macs = k->rmacs, e->kn = p->kn ? p->kn[ki] : nullptr;   /* (interned: lives on) */
    e->bf = k->kind == K_CONV ? k->rbf : k->kind == K_ATTN ? nwc_attn_tc(k) : k->kind == K_GEMM && p->cfg ? (k->gmx && nwc_gpu_has(GPU_MXMMA) ? 2 : p->cfg[ki].prec == GP_BF16 || p->cfg[ki].prec == GP_TC5) : 0;
}
static void prof_note(const jprog *p, int k, double t)
{
    int pno = -1;
    for (int i = 0; i < nprof; i++) if (profs[i].p == p) { pno = profs[i].pno; break; }
    if (pno < 0) pno = profprogs++;
    for (int i = 0; i < nprof; i++)
        if (profs[i].p == p && profs[i].k == k) {
            if (profs[i].n < 0) profs[i].t = profs[i].mn = t, profs[i].n = 1;   /* the first run loads the kernel: not counted */
            else profs[i].t += t, profs[i].n++, profs[i].mn = t < profs[i].mn ? t : profs[i].mn;
            return;
        }
    if (nprof == capprof) profs = realloc(profs, (size_t)(capprof = capprof ? 2 * capprof : 64) * sizeof *profs);
    profs[nprof] = (profent){.p = p, .k = k, .n = -1, .id = profid++, .pno = pno};
    prof_desc(p, k, &profs[nprof]);
    profs[nprof].lop = p->k[k].lop ? strdup(p->k[k].lop) : nullptr;   /* (its net op: NWC_PROFILE_OPS) */
    nwc_lint_link(p, k, profs[nprof].id, profs[nprof].kn);
    nprof++;
}
void nt_profile_reset(void) { nprof = 0; }   /* NWC_PROFILE: what ran so far not reported (a net's pretraining) */
static void prof_forget(const jprog *p)   /* the program is freed: its entries stay (snapshotted) but no longer match */
{
    for (int i = 0; i < nprof; i++)
        if (profs[i].p == p) profs[i].p = nullptr;
}
/* the sustained SM clock and copy bandwidth of the device, measured once per device (<cache>/tune/dev-<hash>): the driver's clock
   (WSL: the base clock) is far from what the SMs run at. A kernel keeps every SM busy with FMAs for 100 ms and reads clock64 and
   globaltimer in block 0; the copy is float4 loads / stores over 2 x 256 MB, best of 5. NWC_PEAK_CLOCK_MHZ / NWC_PEAK_GBS override */
static const char calib_src[] =
    "extern \"C\" __global__ void clk(float *o, unsigned long long *r)\n{\n"
    "    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.5f, d = 0.25f;\n"
    "    unsigned long long t0, t1, c0, c1;\n"
    "    asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t0));\n"
    "    asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(c0));\n"
    "    for (;;) {\n"
    "        for (int i = 0; i < 4096; i++) { a = a * b + c; c = c * b + d; d = d * b + a; }\n"
    "        asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t1));\n"
    "        if (t1 - t0 > 100000000ull) break;\n"
    "    }\n"
    "    asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(c1));\n"
    "    o[blockIdx.x * blockDim.x + threadIdx.x] = a + c + d;\n"
    "    if (blockIdx.x == 0 && threadIdx.x == 0) r[0] = c1 - c0, r[1] = t1 - t0;\n}\n"
    "extern \"C\" __global__ void cp(const float4 *x, float4 *y, long n)\n{\n"
    "    const long st = (long)gridDim.x * blockDim.x;\n"
    "    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 4 * st) {\n"
    "        float4 v0 = x[i], v1 = x[i + st], v2 = x[i + 2 * st], v3 = x[i + 3 * st];\n"
    "        y[i] = v0, y[i + st] = v1, y[i + 2 * st] = v2, y[i + 3 * st] = v3;\n    }\n}\n";
void nwc_dev_calib_reset(void) { calib_mhz = calib_gbs = 0; }   /* (tests: measured again, from the cache or the device) */
/* (the copy's buffers: 2 x 256 MB, halved while the device has no room down to 2 x 16 MB, then none - the bandwidth from the
   spec then, and nothing cached: a later run with room measures it. A fresh cache meeting a full device ran out of memory here
   mid-run, its 512 MB after the training arena: arena_alloc measures before the first arena now) */
/* the host link's bandwidth for the planner's offloads (plan.c bw_pcie), bytes a second: 256 MB each way between pinned host
   memory and the device - host memory pinned as the offloads' room is (mapped, touched and registered: plan.c nwc_pin_alloc),
   a round untimed (it maps the pages), then the best of three rounds a direction, the slower direction; once a process, at most
   NWC_PCIE_CAP GB/s (12); NWC_PCIE_GBS=x: x GB/s. It was a constant 12 GB/s: megadv M3 on a rented 5060 Ti (PCIe x8 on that
   host) offloaded 2.3 GB a step it thought cost 0.2 s - 1 s a step slower than the plan without them (5305 against 4318 ms, coord
   job 507). Then 64 MB from cudaMallocHost, the second round timed, read 3.4 - 7.3 GB/s on PRO 6000 hosts whose links run 25 - 55
   (vast pcie_bw; the P1024 step's 50 GB of offloads took ~2.5 s, job 1349), the plans pricing each offload 4-8x too dear */
static double pcie_meas;   /* (the link as measured, uncapped; 0: not) */
double nwc_pcie_bw(void)
{
    static double bw;
    const char *e = getenv("NWC_PCIE_GBS");   /* (read each call: plan_test pins it) */
    if (e && atof(e) > 0) return atof(e) * 1e9;
    if (bw > 0) return bw;
    const char *ce = getenv("NWC_PCIE_CAP");
    const double cap = ce && atof(ce) > 0 ? atof(ce) * 1e9 : 12e9;   /* (at most 12 GB/s: a faster link's shorter holds packed
                                                                         plan_budget's overlap plan above its budget) */
    bw = cap;
    if (nwc_backend() != BK_GPU) return bw;
    size_t n = (size_t)256 << 20;
    void *h = nullptr, *d = nullptr;
    int reg = 0;
    while (n >= ((size_t)16 << 20) && cudaMalloc(&d, n)) cudaGetLastError(), n /= 2;
    if (!d) return bw;
    char *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m != MAP_FAILED) {
        memset(m, 0, n);
        if (!cudaHostRegister(m, n, cudaHostRegisterDefault)) h = m, reg = 1;
        else cudaGetLastError(), munmap(m, n);
    }
    if (!h && cudaMallocHost(&h, n)) {
        cudaFree(d);
        return bw;
    }
    if (!reg) memset(h, 0, n);
    cudaEvent_t ev[2];
    for (int i = 0; i < 2; i++) cudaEventCreate(&ev[i]);
    float best[2] = {0, 0};
    for (int r = 0; r < 4; r++)   /* (round 0 untimed) */
        for (int dir = 0; dir < 2; dir++) {
            float t = 0;
            cudaEventRecord(ev[0], 0);
            if (dir) cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, 0);
            else cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, 0);
            cudaEventRecord(ev[1], 0);
            cudaEventSynchronize(ev[1]);
            cudaEventElapsedTime(&t, ev[0], ev[1]);
            if (r && t > 0 && (!best[dir] || t < best[dir])) best[dir] = t;
        }
    const double ms = best[0] > best[1] ? best[0] : best[1];
    double meas = 0;
    if (ms > 0) meas = (double)n / (ms * 1e-3);
    pcie_meas = meas;
    if (meas > 0 && meas < bw) bw = meas;
    for (int i = 0; i < 2; i++) cudaEventDestroy(ev[i]);
    cudaFree(d);
    if (reg) cudaHostUnregister(h), munmap(h, n);
    else cudaFreeHost(h);
    if (!getenv("NWC_QUIET"))   /* (once a process, the first plan with offloads: the figure the planner prices them at) */
        fprintf(stderr, "nwc plan: host link %.1f GB/s (offloads; measured %.1f GB/s, down %.1f, up %.1f, %zu MB)\n", bw / 1e9, meas / 1e9,
                best[0] > 0 ? (double)n / (best[0] * 1e-3) / 1e9 : 0, best[1] > 0 ? (double)n / (best[1] * 1e-3) / 1e9 : 0, n >> 20);
    return bw;
}

static void dev_measure(double *mhz, double *gbs)
{
    double cm = calib_mhz, cb = calib_gbs;
    if (!cm) {
        struct cudaDeviceProp dp;
        cudaGetDeviceProperties(&dp, 0);
        char key[40];
        snprintf(key, sizeof key, "dev-%016llx", (unsigned long long)fnv1(dp.name, fnv1(calib_src, fnv1("2", 1469598103934665603ull))));   /* ("2": the clock waited for) */
        char *path = tune_path(key);
        FILE *f = fopen(path, "r");
        if (f) {
            if (fscanf(f, "%lf %lf", &cm, &cb) != 2) cm = cb = 0;
            fclose(f);
        }
        if (!(cm > 0 && cb > 0)) {
            char *src = nwc_emit_cu(&(jprog){.nk = 0});
            const size_t sl = strlen(src);
            src = realloc(src, sl + sizeof calib_src);
            memcpy(src + sl, calib_src, sizeof calib_src);
            struct __mcuda_module *m = tune_module(src);
            free(src);
            long n = 16L << 20;   /* float4s: 256 MB */
            float *o = nullptr, *x = nullptr, *y = nullptr;
            unsigned long long *r = nullptr;
            const int blocks = dp.multiProcessorCount * 4;
            const char *cf = getenv("NWC_CALIB_FAIL");   /* (tests: the copy's buffers fail to allocate, as on a full device) */
            if (cudaMalloc((void **)&o, (size_t)blocks * 256 * 4) || cudaMalloc((void **)&r, 16)) o = nullptr;
            for (; o && n >= 1L << 20; n /= 2) {
                if (!(cf && strcmp(cf, "0")) && !cudaMalloc((void **)&x, (size_t)n * 16)) {
                    if (!cudaMalloc((void **)&y, (size_t)n * 16)) break;
                    cudaFree(x);
                }
                x = y = nullptr;
            }
            (void)cudaGetLastError();   /* (a failed allocation's error not left for the next check) */
            if (x) cudaMemset(x, 0, (size_t)n * 16);
            if (r) cudaMemset(r, 0, 16);
            if (!x) fprintf(stderr, "nwc: calib: no device memory for the copy test: the spec bandwidth, nothing cached\n");
            /* (mcuda's CPU emulator runs the threads in turn, each its 100 ms: one of them there. All of them took over 20 minutes,
               and whichever test met a cold cache first ran out of its time) */
            const int emu = !strcmp(mcuda_backend(), "cpu");
            unsigned g[3] = {emu ? 1 : (unsigned)blocks, 1, 1}, bl[3] = {emu ? 1 : 256, 1, 1};
            void *a1[2] = {&o, &r};
            double best = 0;
            /* the first loads the kernel; the best of the others, two at least, and on for 3 s while the clock still climbs or is
               under half the driver's: a card at rest takes its time (an RTX 3090 read 372 MHz after 0.3 s, and runs at 1900) */
            double last = 0;
            const double tc = wall();
            for (int rep = 0; o && (rep < 3 || (!emu && wall() - tc < 3 && (last < .5e-3 * dp.clockRate || best > 1.02 * last))); rep++) {
                if (__mcuda_launch(m, "clk", g, bl, 0, nullptr, a1)) break;
                ck(cudaDeviceSynchronize(), "calib");
                unsigned long long h[2];
                cudaMemcpy(h, r, 16, cudaMemcpyDeviceToHost);
                if (!h[1]) break;   /* (a dry run: nothing ran) */
                const double v = (double)h[0] / (double)h[1] * 1e3;   /* cycles / ns = GHz */
                last = best;
                if (rep && v > best) best = v;
            }
            cm = best;
            long nn = n;
            g[0] = 1024, bl[0] = 256;   /* 4 x 1024 x 256 divides n */
            void *a2[3] = {&x, &y, &nn};
            double bt = 1e30;
            for (int rep = 0; x && rep < 6; rep++) {
                const double t0 = wall();
                if (__mcuda_launch(m, "cp", g, bl, 0, nullptr, a2)) break;
                ck(cudaDeviceSynchronize(), "calib");
                const double dt = wall() - t0;
                if (rep && dt < bt) bt = dt;
            }
            cb = bt < 1e29 ? 2.0 * (double)n * 16 / bt / 1e9 : 0;
            if (o) cudaFree(o);
            if (r) cudaFree(r);
            if (x) cudaFree(x), cudaFree(y);
            char tp[1400];
            if (cm > 0 && cb > 0 && (f = nwc_cache_wopen(path, tp, sizeof tp))) fprintf(f, "%.1f %.1f\n", cm, cb), nwc_cache_wclose(f, tp, path);
        }
        free(path);
        if (!(cm > 0)) cm = dp.clockRate / 1e3;
        if (!(cb > 0)) cb = (double)dp.memoryClockRate * 1e3 * 2 * 256 / 8 / 1e9;
        calib_mhz = cm, calib_gbs = cb;
    }
    *mhz = cm, *gbs = cb;
}

/* dense multiply-adds an SM a clock, f32 accumulate, of a kernel's kind (bf: 0 f32 FMA / tf32, 1 bf16 mma, 2 e4m3 mma): sm_120
   (RTX 50xx) bf16 256, fp8 1024 (as before; tf32 128); Ada and GA10x bf16 256 on GeForce, 512 on the professional cards (RTX A /
   Ada, L4, L40), fp8 twice bf16 on Ada; A100 bf16 1024, f32 FMA 64 */
static double mac_rate(int bf, const char *name)
{
    const int a = nwc_gpu_arch(), pro = !strstr(name, "GeForce") && !strstr(name, "TITAN");
    /* (sm_120 GeForce, measured: mma.sync with every SM busy, RTX 5060 Ti at the profile's 2810 MHz, vast job 730 - block-scaled
       mxf8 163 TFLOPS, 806 a clock an SM; bf16 43, 214; plain e4m3 with f32 sums 86, half mxf8's, and mxf4 325, both counted as
       fp8 here. The 1024 / 256 these were put floors 1.27x low: every fp8 kernel's xN high by that) */
    if (a >= 1200 && !pro) return bf == 2 ? 806 : bf ? 214 : 128;
    if (a >= 1200) return bf == 2 ? 1024 : bf ? 256 : 128;
    if (a >= 1000) return bf == 2 ? 8192 : bf ? 4096 : 128;   /* sm_100 / sm_103 (B200, B300): tcgen05's dense rates */
    if (a == 800) return bf ? 1024 : 64;
    const double r = pro ? 512 : 256;
    return bf == 2 ? (a >= 890 ? 2 * r : r) : bf ? r : 128;
}

static void ht_lint(void);
static void prof_dump(void)
{
    static int done;   /* (microc's exit can run an atexit handler twice) */
    if (!nprof || done) return;
    done = 1;
    const char *pe = getenv("NWC_PROFILE");
    const int show = pe && strcmp(pe, "0");   /* (NWC_PERFLINT alone: the report only, the kernels' fastest runs) */
    if (!show || !strcmp(pe, "min"))   /* NWC_PROFILE=min: each kernel's fastest run (a shared GPU), as if every run took it */
        for (int i = 0; i < nprof; i++) profs[i].t = profs[i].mn * (double)profs[i].n;
    double tot = 0;
    for (int i = 0; i < nprof; i++) tot += profs[i].n > 0 ? profs[i].t : 0;
    for (int a = 0; a < nprof; a++)   /* largest first */
        for (int b = a + 1; b < nprof; b++)
            if (profs[b].t > profs[a].t) { const profent x = profs[a]; profs[a] = profs[b], profs[b] = x; }
    if (show) fprintf(stderr, "nwc profile: %.1f ms in kernels\n", tot * 1e3);
    /* the device's limits: DRAM bandwidth = memory clock x 2 (DDR) x bus width; multiply-adds per second = SMs x clock x the
       per-SM rate of the instruction (dense, sm_120: bf16 / f16 mma with f32 accumulate 256 a clock, tf32 128, f32 FMA 128; fp8
       512, fp4 1024 - unused so far) */
    double bw = 0, sms = 0, clk = 0, rate[3] = {128, 256, 1024};
    if (nwc_backend() == BK_GPU) {
        struct cudaDeviceProp dp;
        int bus = 0;
        cudaDeviceGetAttribute(&bus, (enum cudaDeviceAttr)37, 0);   /* the memory bus width in bits (cuda.h's GLOBAL_MEMORY_BUS_WIDTH) */
        if (!cudaGetDeviceProperties(&dp, 0)) {
            double mhz, gbs;
            dev_measure(&mhz, &gbs);
            const char *ec = getenv("NWC_PEAK_CLOCK_MHZ"), *eb = getenv("NWC_PEAK_GBS");
            if (ec && atof(ec) > 0) mhz = atof(ec);
            /* the floor is the theoretical limit: never below the spec bandwidth (a copy measured on a busy GPU reads low) */
            const double spec = (double)dp.memoryClockRate * 1e3 * 2 * bus / 8 / 1e9;
            if (gbs < spec) gbs = spec;
            if (eb && atof(eb) > 0) gbs = atof(eb);
            bw = gbs * 1e9, sms = dp.multiProcessorCount, clk = mhz * 1e6;
            for (int i = 0; i < 3; i++) rate[i] = mac_rate(i, dp.name);
            if (show) fprintf(stderr, "  device %s (sm_%d): %.0f GB/s (spec %.0f), %.0f SMs at %.0f MHz (driver %.0f): fp8 %.1f, bf16 %.1f, tf32 / f32 %.1f TMAC/s\n",
                    dp.name, nwc_gpu_arch() / 10, gbs, (double)dp.memoryClockRate * 1e3 * 2 * bus / 8 / 1e9, sms, mhz, dp.clockRate / 1e3,
                    sms * clk * rate[2] / 1e12, sms * clk * rate[1] / 1e12, sms * clk * rate[0] / 1e12);
        }
    }
    for (int j = 0; show && profprogs > 1 && j < profprogs; j++) {   /* a kernel's number is its place in its own program */
        double t = 0;
        long n = 0;
        int nk = 0;
        for (int i = 0; i < nprof; i++) if (profs[i].pno == j && profs[i].n > 0) t += profs[i].t, nk++, n = profs[i].n > n ? profs[i].n : n;
        if (nk) fprintf(stderr, "  program p%d: %d kernels, %ld runs, %.3f ms a run\n", j, nk, n, t * 1e3 / (double)n);
    }
    const int top = getenv("NWC_PROFILE_TOP") ? atoi(getenv("NWC_PROFILE_TOP")) : 25;   /* (the kernels listed) */
    for (int i = 0; i < nprof; i++) {
        const char *what = profs[i].what;
        const double ms = profs[i].n > 0 ? profs[i].t * 1e3 / profs[i].n : 0.0;
        char fl[80] = "";
        if (bw > 0) {   /* the floor: the larger of the memory time and the tensor time */
            const int bf = profs[i].bf;
            const double fm = profs[i].bytes / bw * 1e3, fc = profs[i].macs / (sms * clk * mac_of(rate, bf)) * 1e3, f = fm > fc ? fm : fc;
            snprintf(fl, sizeof fl, " floor %.3f ms (%s) x%.1f", f, fm > fc ? "mem" : "mac", f > 0 ? ms / f : 0.0);
        }
        char pn[16] = "";
        if (profprogs > 1) snprintf(pn, sizeof pn, "p%d ", profs[i].pno);
        if (show && i < top)
            fprintf(stderr, "  %6.1f%% %9.3f ms/run  %sk%-3d %s  %.1f MB %.2f GMAC%s%s%s\n", 100 * profs[i].t / tot, ms, pn, profs[i].k, what,
                    profs[i].bytes / 1e6, profs[i].macs / 1e9, fl, profs[i].kn ? "  " : "", profs[i].kn ? profs[i].kn : "");
        if (profs[i].n > 0) {
            double f = 0;
            if (bw > 0) {
                const int bf = profs[i].bf;
                const double fm = profs[i].bytes / bw, fc = profs[i].macs / (sms * clk * mac_of(rate, bf));
                f = fm > fc ? fm : fc;
            }
            nwc_lint_kernel(profs[i].id, what, profs[i].kn, profs[i].t, f, profs[i].n);
        }
    }
    /* NWC_PROFILE_OPS=MS: the kernels under MS ms a run, grouped by kind and net op (the first word of each part of it), the
       groups' counts and times: what fusing the small kernels could save */
    const char *po = getenv("NWC_PROFILE_OPS");
    if (show && po && atof(po) > 0) {
        const double lim = atof(po);
        enum { NG = 4096 };
        static char gk[NG][128];
        static double gt[NG];
        static int gn[NG];
        int ng = 0, nsm = 0;
        double tsm = 0;
        for (int i = 0; i < nprof; i++) {
            if (profs[i].n <= 0) continue;
            const double ms = profs[i].t * 1e3 / profs[i].n;
            if (ms >= lim) continue;
            char key[128], op[96] = "?";
            if (profs[i].lop) {   /* (the op's words without numbers: "blocks.3.attn.qkv" -> "blocks.attn.qkv") */
                int o = 0;
                for (const char *c = profs[i].lop; *c && o < 90; c++)
                    if (!(*c >= '0' && *c <= '9') && !(*c == '.' && o && op[o - 1] == '.')) op[o++] = *c;
                op[o] = 0;
            }
            char kd[16];
            snprintf(kd, sizeof kd, "%.12s", profs[i].what);
            for (char *c = kd; *c; c++)
                if (*c == ' ') *c = 0;
            snprintf(key, sizeof key, "%s %s", kd, op);
            int g = 0;
            while (g < ng && strcmp(gk[g], key)) g++;
            if (g == ng && ng < NG) snprintf(gk[ng++], 128, "%s", key);
            if (g < NG) gt[g] += ms / 1e3, gn[g]++;   /* (a run's: a step's) */
            nsm++, tsm += ms / 1e3;
        }
        for (int a = 0; a < ng; a++)
            for (int b = a + 1; b < ng; b++)
                if (gt[b] > gt[a]) {
                    char t[128];
                    memcpy(t, gk[a], 128), memcpy(gk[a], gk[b], 128), memcpy(gk[b], t, 128);
                    const double x = gt[a]; gt[a] = gt[b], gt[b] = x;
                    const int y = gn[a]; gn[a] = gn[b], gn[b] = y;
                }
        fprintf(stderr, "nwc profile ops: %d kernels under %.3f ms a run, %.1f ms a run in all; by kind and net op:\n", nsm, lim, tsm * 1e3);
        for (int g = 0; g < ng && g < 60; g++) fprintf(stderr, "  %8.2f ms %5d  %s\n", gt[g] * 1e3, gn[g], gk[g]);
    }
    for (int i = 0; i < nprof; i++) free(profs[i].lop), profs[i].lop = nullptr;
    ht_lint();
    nwc_lint_report();
    nprof = 0;   /* printed once: the cleanup's dump and the atexit one must not both print it */
}

/* NWC_PROFILE=graph: the step launched kernel by kernel without synchronising (the device runs ahead of the host as in its
   graph; an event in a captured graph cannot be timed), an event after each kernel; a
   kernel's time is from the event before it to its own, so the gaps between kernels count too */
static int profg;
static cudaEvent_t *pgev;
static int npgev;
static void prof_init(void)
{
    static int pinit;
    if (!pinit) {
        pinit = 1;
        if ((prof = (getenv("NWC_PROFILE") && strcmp(getenv("NWC_PROFILE"), "0")) || nwc_perflint())) atexit(prof_dump);
        profg = prof && getenv("NWC_PROFILE") && !strcmp(getenv("NWC_PROFILE"), "graph");
    }
}

/* NWC_NANCHECK=2 on the CPU: each kernel's outputs hashed as the step runs, to compare runs (stderr, as the GPU's) */
static void cpu_hash(const jprog *p, int run, int i, void **B, int sl, const char *what)
{
    const jslot *q = &p->slot[sl];
    const size_t nb = nwc_slot_bytes(q) ? nwc_slot_bytes(q) : (size_t)q->numel * esize(q->dt);
    uint64_t h = 1469598103934665603ull;
    if (!B[sl]) return;
    for (size_t j = 0; j < nb; j++) h = (h ^ ((const uint8_t *)B[sl])[j]) * 1099511628211ull;
    fprintf(stderr, "nancheck: run %d kernel %d %s kind %d %s slot %d hash %016llx\n", run, i, p->kn ? p->kn[i] : "-", p->k[i].kind, what, sl, (unsigned long long)h);
}
static void run_cpu(jprog *p, void **B)
{
    static int runs;
    const char *nc = getenv("NWC_NANCHECK");
    const int hs = nc && !strcmp(nc, "2");
    runs++;
    prof_init();
    for (int i = 0; i < p->nk; i++) {
        if (p->nxf) nwc_plan_xfer(p, i, B, nullptr);   /* (before the output is cleared: it may reuse a buffer going out) */
        const double t0 = prof ? wall() : 0;
        nwc_cpu_kernel(p, i, B);
        if (prof) prof_note(p, i, wall() - t0);
        if (hs) {
            cpu_hash(p, runs, i, B, p->k[i].out, "out");
            for (int j = 0; j < p->k[i].nxo; j++) cpu_hash(p, runs, i, B, p->k[i].xo[j], "xo");
            for (int j = 0; j < p->k[i].nst; j++) cpu_hash(p, runs, i, B, p->k[i].sts[j], "stats");
        }
    }
}
void nwc_cpu_kernel(jprog *p, int i, void **B)
{
    {
        const kern *k = &p->k[i];
        if (k->kind == K_SCATTER) memset(B[k->out], 0, (size_t)p->slot[k->out].numel * esize(p->slot[k->out].dt));
        int64_t n;
        if (k->kind == K_MX4) n = p->slot[k->out].numel / 32;
        else if (k->kind == K_QST) {
            n = 1;
            for (int d = 0; d < k->rank; d++) n *= k->shape[d];
        } else if (k->kind == K_GEMM) {
            n = nwc_c_gemm_tasks(k);
            if (nwc_c_gemm_ks(k) > 1) memset(B[k->out], 0, (size_t)p->slot[k->out].numel * esize(p->slot[k->out].dt));
        }
        else {
            const int P = nwc_c_split(k);
            n = 1;
            for (int d = 0; d < P; d++) n *= k->shape[d];
        }
        cjob j = {p->cfn[i], B, 0};
        if (k->kind == K_SCATTER) cpu_slice(&j, 0, n);   /* one thread: the additions must not race */
        else nwc_pfor(n, 1, cpu_slice, &j);
    }
}

/* "k<i>", one string per i for the life of the process: mcuda caches a launch by the address of its kernel name (the
   string literal a compiled <<< >>> passes), so a reused buffer would find the previous kernel */
static const char *kname(int i)
{
    static char **names;
    static int n;
    if (i >= n) {
        const int m = i + 64;
        names = realloc(names, (size_t)m * sizeof *names);
        if (!names) nwc_fail("out of memory");
        for (int k = n; k < m; k++) {
            char b[24];
            snprintf(b, sizeof b, "k%d", k);
            names[k] = strdup(b);
        }
        n = m;
    }
    return names[i];
}
static const char *kfname(int i)   /* "k<i>_f" likewise (conv_cu.c stats_fin) */
{
    static char **names;
    static int n;
    if (i >= n) {
        const int m = i + 64;
        names = realloc(names, (size_t)m * sizeof *names);
        if (!names) nwc_fail("out of memory");
        for (int k = n; k < m; k++) {
            char b[24];
            snprintf(b, sizeof b, "k%d_f", k);
            names[k] = strdup(b);
        }
        n = m;
    }
    return names[i];
}

/* ---- the GPU step: one stream; each kernel's launch worked out once per program (plan); the whole step (memsets, kernels,
   output copies to pinned memory, assignments) replayed as a CUDA graph once the buffers it uses are the same as the last
   run's (NWC_GRAPH=0: launched kernel by kernel) ---- */

static cudaStream_t gstream;
static void htp(int);

/* a direct conv's schedule (nwc_conv_variant's signature) and geometry, 0 for another kernel */
static int conv_desc(const kern *k, char *sg, size_t n)
{
    if (k->kind != K_CONV || !nwc_conv_variant(k, k->dv, sg, n)) return 0;
    const int64_t *d = k->dc;
    const size_t l = strlen(sg);
    snprintf(sg + l, n - l, " [wg %lld N %lld Ci %lld Co %lld in %lldx%lldx%lld out %lldx%lldx%lld k %lldx%lldx%lld pad %lld %lld %lld, msk %d qo %d q2 %d oex %d dmx %d]",
             (long long)d[0], (long long)d[1], (long long)d[2], (long long)d[3], (long long)d[4], (long long)d[5], (long long)d[6], (long long)d[7], (long long)d[8],
             (long long)d[9], (long long)d[10], (long long)d[11], (long long)d[12], (long long)d[13], (long long)d[14], (long long)d[15], k->msk, k->qo, k->q2, k->oex,
             k->dmx);
    const size_t l2 = strlen(sg);   /* (and its shipped picks' key: a pick that fails is found in src/tune_picks.inc by it) */
    snprintf(sg + l2, n - l2, " geom %016llx", (unsigned long long)nwc_conv_geom(k, 0));
    return 1;
}
static void plan_gpu(jprog *p)
{
    if (getenv("NWC_CONV_PICKS"))   /* (debugging: each direct conv's schedule, tuned or default, as its kernels run) */
        for (int i = 0; i < p->nk; i++) {
            char sg[400];
            if (conv_desc(&p->k[i], sg, sizeof sg)) fprintf(stderr, "nwc conv k%d%s: %s\n", i, p->k[i].untuned ? " (untuned)" : "", sg);
        }
    p->plan = calloc((size_t)p->nk + 1, sizeof *p->plan);
    if (!p->plan) nwc_fail("out of memory");
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        glaunch *l = &p->plan[i];
        int sl[256];
        l->ns = nwc_kslots(p, k, sl);
        l->sl = malloc((size_t)(l->ns + 1) * sizeof *l->sl);
        memcpy(l->sl, sl, (size_t)l->ns * sizeof *sl);
        l->zero = -1, l->zbytes = (size_t)p->slot[k->out].numel * esize(p->slot[k->out].dt);
        l->grid[0] = l->grid[1] = l->grid[2] = 1, l->block[0] = 256, l->block[1] = l->block[2] = 1;
        int64_t work;
        if (k->kind == K_SCATTER) {   /* (exact sums: its scratch cleared, then k<i>_f writes the output: emit.c) */
            if (nwc_scatter_fin(k)) {
                l->zero = k->part - 1, l->zbytes = (size_t)p->slot[k->part - 1].numel * sizeof(float);
                const int64_t g = ((k->sn ? k->sn : p->slot[k->out].numel) + 255) / 256;
                l->fname = p->kn ? kc_fin(p->kn[i]) : kfname(i), l->fgrid[0] = (unsigned)g, l->fgrid[1] = l->fgrid[2] = 1, l->fblock[0] = 256, l->fblock[1] = l->fblock[2] = 1;
            } else l->zero = k->out;
        }
        if (k->kind == K_CONV || k->kind == K_CONVW) {
            int zero;
            nwc_conv_grid(k, l->grid, l->block, &l->shm, &zero);
            if (k->wpart) {   /* (its partials: rows past its chunks zeroed for the sum after it) */
                if (k->wzn > 1 ? !k->wzs : nwc_conv_chunks(k) < k->wpartn)   /* (z-chunked: by the first chunk, the later adding: lower.c conv_partials) */
                    l->zero = k->wpart - 1, l->zbytes = (size_t)p->slot[k->wpart - 1].numel * sizeof(float);
            } else if (zero) l->zero = k->out;
            work = 0;
        } else if (k->kind == K_GEMM) {
            nwc_gemm_grid(k, &p->cfg[i], l->grid, l->block);
            l->shm = nwc_gemm_shm(k, &p->cfg[i]);
            if (nwc_gemm_fin(k, &p->cfg[i])) {   /* (its splits' sum: emit.c emit_cu_gemm_fin) */
                l->fname = p->kn ? kc_fin(p->kn[i]) : kfname(i);
                l->fgrid[0] = (unsigned)(((k->rs ? 1 : k->gn) * k->gb * k->gm + 255) / 256), l->fgrid[1] = l->fgrid[2] = 1;   /* (row statistics: a row a thread) */
                l->fblock[0] = 256, l->fblock[1] = l->fblock[2] = 1;
            } else if (p->cfg[i].split > 1) l->zero = k->out;
            if (nwc_gemm_pre(k)) {   /* (its operands rounded once: emit.c emit_cu_gemm_pre) */
                char b[24];
                snprintf(b, sizeof b, "k%d_p", i);
                l->pname = p->kn ? kc_pre(p->kn[i]) : strdup(b);
                nwc_gemm_pre_grid(k, l->pgrid, l->pblock);
                if (nwc_gemm_nv(k)) {
                    snprintf(b, sizeof b, "k%d_a", i);
                    l->aname = p->kn ? kc_amx(p->kn[i]) : strdup(b), l->agrid[0] = 1024, l->agrid[1] = 2, l->agrid[2] = 1;
                }
            }
            work = 0;
        } else if (k->kind == K_ATTN && (nwc_attn_tc(k) || nwc_attn_simt(k))) {
            nwc_attn_grid(k, l->grid, l->block, &l->shm);
            if (k->part) {   /* (the backward v3: its sums, flags and maxima cleared, k<i>_p, k<i>, k<i>_f: attn_cu.c emit_bwd3) */
                nwc_attn_part_bytes(k, &l->zbytes);
                if (l->zbytes) l->zero = k->part - 1;
                l->pname = p->kn ? kc_pre(p->kn[i]) : kc_pre(kname(i)), l->pblock[0] = 256, l->pblock[1] = l->pblock[2] = 1;
                nwc_attn_prep_grid(k, l->pgrid);
                if (k->dc[7]) l->fname = p->kn ? kc_fin(p->kn[i]) : kfname(i), l->fgrid[0] = (unsigned)((k->dc[0] * k->dc[1] * k->dc[3] + 255) / 256);
                l->fgrid[1] = l->fgrid[2] = 1, l->fblock[0] = 256, l->fblock[1] = l->fblock[2] = 1;
            } else if (nwc_attn_zero(k) == 2) l->zero = k->out;   /* (dq added by float atomics) */
            work = 0;
        } else if (k->kind == K_MX4) work = p->slot[k->out].numel / 32;
        else if (k->kind == K_QST) {
            work = 256 * nwc_qst_tiles(k);
            if (k->nst) l->zero = k->sts[0], l->zbytes = (size_t)p->slot[k->sts[0]].numel * sizeof(float);   /* (its channel sums) */
        }
        else {
            work = 1;
            for (int d = 0; d < k->rank; d++) work *= k->shape[d];
        }
        if (k->kind == K_GEMM || k->kind == K_CONV || k->kind == K_CONVW || (k->kind == K_ATTN && (nwc_attn_tc(k) || nwc_attn_simt(k)))) {
        } else if (k->dw) {   /* a depthwise conv's tiles (emit.c emit_dw); its weight gradient adds into a zeroed output */
            const int64_t g = nwc_cu_dw_tiles(k);
            if (k->dw == 2 && !k->wpart) l->zero = k->out;
            l->grid[0] = (unsigned)(g < 1 ? 1 : g > 65535 ? 65535 : g);
        } else if (nwc_cu_blockred(k)) {
            const int S = nwc_cu_split(p, k);
            if (k->part) l->zero = k->part - 1, l->zbytes = (size_t)work * sizeof(float);   /* (its counters: lower.c, emit.c) */
            else if (S > 1) l->zero = k->out;
            work = nwc_cu_chred(p, k) ? S : work * S;   /* (emit.c nwc_cu_chred: a block all the outputs) */
            l->grid[0] = (unsigned)(work < 65535 ? work : 65535);
        } else {
            int tvo, tvi;
            if (nwc_cu_warpred(k)) work *= 32;
            else if (nwc_cu_colred(k)) {
                const int S = k->part ? nwc_cu_split(p, k) : 1;   /* (S blocks a column of 32 outputs; their counters zeroed) */
                if (S > 1) l->zero = k->part - 1, l->zbytes = (size_t)((work + 31) / 32) * sizeof(float);
                work = (work + 31) / 32 * 256 * S;
            }
            else if (nwc_cu_cloop(k)) work = nwc_cu_cloop(k);
            else if (nwc_cu_unrolled(k)) work = (work + 3) / 4;
            else if (nwc_cu_tmap(k, &tvo, &tvi)) work = 256 * nwc_cu_tmap_tiles(k, tvo, tvi);
            const int64_t g = (work + 255) / 256;
            l->grid[0] = (unsigned)(g < 1 ? 1 : g > 65535 ? 65535 : g);
            if (nwc_scatter_sh(p, k)) l->grid[0] = (unsigned)nwc_scatter_sh(p, k);
        }
        if (k->hm > 1) l->grid[1] = (unsigned)k->hm;   /* (lower.c hfuse: member m at blockIdx.y m) */
        l->name = p->kn ? p->kn[i] : kname(i);
        if (nwc_conv_fin(k))   /* (its statistics: conv_cu.c stats_fin) */
            l->fname = p->kn ? kc_fin(p->kn[i]) : kfname(i), l->fgrid[0] = l->fgrid[1] = l->fgrid[2] = 1, l->fblock[0] = 256, l->fblock[1] = l->fblock[2] = 1;
    }
}

/* kernel i of the program on a stream (its output cleared first when it adds into it) */
void nwc_gpu_launch(jprog *p, int i, void **B, void *stream)
{
    if (!p->plan) plan_gpu(p);
    const glaunch *l = &p->plan[i];
    /* NWC_PROFILE_PARTS=1: a kernel with a preparation or a finish, each part's device time on stderr per launch ("PARTS name
       clear pre main fin" ms, then the main grid): where a GEMM's split-K and pre-pass time goes */
    static int pp = -1;
    static cudaEvent_t pe[5];
    if (pp < 0) pp = getenv("NWC_PROFILE_PARTS") && !strcmp(getenv("NWC_PROFILE_PARTS"), "1");
    const int pt = pp && (l->pname || l->fname);
    if (pt && !pe[0])
        for (int j = 0; j < 5; j++) ck(cudaEventCreate(&pe[j]), "event");
    if (pt) ck(cudaEventRecord(pe[0], stream), "event");
    if (l->zero >= 0) ck(cudaMemsetAsync(B[l->zero], 0, l->zbytes, stream), "memset");
    if (pt) ck(cudaEventRecord(pe[1], stream), "event");
    void *args[512];
    for (int s = 0; s < l->ns; s++) args[s] = &B[l->sl[s]];
    if (p->nxf && p->xs.xhost && getenv("NWC_HOSTREAD_CHECK")) {   /* (debugging: a kernel bound to the offload room reads the host over PCIe) */
        const char *h0 = p->xs.xhost, *h1 = h0 + p->xs.xhn;
        for (int s = 0; s < l->ns; s++) {
            const char *b = B[l->sl[s]];
            if (b >= h0 && b < h1) fprintf(stderr, "HOSTREAD kernel %d %s slot s%d (%zu bytes) at room offset %zu\n", i, l->name, l->sl[s], nwc_slot_bytes(&p->slot[l->sl[s]]), (size_t)(b - h0));
        }
    }
    const kern *k = &p->k[i];   /* (then its sizes: emit.c lift_on) */
    if (l->ns + k->npv > 512) nwc_fail("launch %s: %d arguments", l->name, l->ns + k->npv);
    unsigned long long srw = 0;
    for (int j = 0; j < k->npv; j++) {
        if (k->pv[j] == NWC_PV_SR && !srw) srw = sr_word();
        args[l->ns + j] = k->pv[j] == NWC_PV_SR ? (void *)&srw : (void *)&k->pv[j];
    }
    if (l->aname) {   /* (nvfp4's operand maxima: emit.c emit_cu_gemm_amax) */
        const int ea = __mcuda_launch(p->kmod[i], l->aname, l->agrid, l->pblock, 0, stream, args);
        if (ea) nwc_fail("launch %s: CUDA error %d (%s)", l->aname, ea, cudaGetErrorString((cudaError_t)ea));
    }
    if (l->pname) {   /* (its preparation: emit.c emit_cu_gemm_pre, attn_cu.c attn_prep) */
        const int e0 = __mcuda_launch(p->kmod[i], l->pname, l->pgrid, l->pblock, 0, stream, args);
        if (e0) nwc_fail("launch %s: CUDA error %d (%s)", l->pname, e0, cudaGetErrorString((cudaError_t)e0));
    }
    if (pt) ck(cudaEventRecord(pe[2], stream), "event");
    const int e = __mcuda_launch(p->kmod[i], l->name, l->grid, l->block, l->shm, stream, args);
    if (pt) ck(cudaEventRecord(pe[3], stream), "event");
    {   /* NWC_KDUMP=name: that kernel's launch on stderr (grid, block, shared bytes, each argument's buffer bytes, the values of its sizes), once -
           what a stand-alone run of its cubin needs (microc's SASS work) */
        static const char *kd;
        static int kdone;
        if (!kd) kd = getenv("NWC_KDUMP") ? getenv("NWC_KDUMP") : "";
        if (*kd && !kdone && !strcmp(kd, l->name)) {
            kdone = 1;
            fprintf(stderr, "KDUMP %s grid %u %u %u block %u %u %u shm %zu args %d", l->name, l->grid[0], l->grid[1], l->grid[2], l->block[0], l->block[1], l->block[2], l->shm, l->ns);
            for (int s = 0; s < l->ns; s++) fprintf(stderr, " %zu", nwc_slot_bytes(&p->slot[l->sl[s]]));
            fprintf(stderr, " pv %d", k->npv);   /* (its sizes' values, the arguments after the buffers, each 8 bytes) */
            for (int j = 0; j < k->npv; j++) fprintf(stderr, " %llu", (unsigned long long)k->pv[j]);
            fprintf(stderr, "%s%s%s%s\n", l->fname ? " fin " : "", l->fname ? l->fname : "", l->pname ? " pre " : "", l->pname ? l->pname : "");
        }
    }
    if (!e && l->fname) {   /* (its finish: conv_cu.c stats_fin, emit.c emit_cu_gemm_fin) */
        const int e2 = __mcuda_launch(p->kmod[i], l->fname, l->fgrid, l->fblock, 0, stream, args);
        if (e2) nwc_fail("launch %s: CUDA error %d (%s)", l->fname, e2, cudaGetErrorString((cudaError_t)e2));
    }
    if (pt && !e) {
        float ms[4] = {0};
        ck(cudaEventRecord(pe[4], stream), "event");
        ck(cudaEventSynchronize(pe[4]), "profile");
        for (int j = 0; j < 4; j++) ck(cudaEventElapsedTime(&ms[j], pe[j], pe[j + 1]), "event");
        fprintf(stderr, "PARTS %s clear %.3f pre %.3f main %.3f fin %.3f grid %u %u %u\n", l->name, ms[0], ms[1], ms[2], ms[3], l->grid[0], l->grid[1], l->grid[2]);
    }
    if (e) {
        char sg[400] = "";
        if (!conv_desc(&p->k[i], sg, sizeof sg)) sg[0] = 0;   /* (a conv's schedule and geometry: which one faulted) */
        nwc_fail("launch %s (kernel %d, kind %d%s%s): CUDA error %d (%s), grid %u %u %u, block %u %u %u, %zu bytes shared", l->name, i, p->k[i].kind, sg[0] ? ", schedule " : "", sg,
                 e, cudaGetErrorString((cudaError_t)e), l->grid[0], l->grid[1], l->grid[2], l->block[0], l->block[1], l->block[2], l->shm);
    }
}

void nwc_gpu_plan(jprog *p)
{
    if (!p->plan) plan_gpu(p);
}

/* NWC_NANCHECK=1 (debugging; with NWC_GRAPH=0): the arena filled with NaN before the step (a kernel reading what it did not
   write, or a sum into an uncleared buffer, shows up), then after each kernel its f32 outputs checked: the first non-finite one
   is reported and the run stops */
static int nancheck(void)
{
    static int on = -1;
    if (on < 0) on = getenv("NWC_NANCHECK") && strcmp(getenv("NWC_NANCHECK"), "0");
    return on;
}
/* a stored format's non-finite values (NWC_NANCHECK): bf16 with an all-ones exponent, e4m3's NaN codes (S1111111), a block's
   e8m0 scale 0xff (NaN) - codes first, then the scales (mxq.inc nwc_ld8 / nwc_ld4). -1: not a format read here */
static int64_t nan_stored(const jslot *q, const void *d, int64_t *first)
{
    const int dt = (int)q->dt;
    if (dt != ST_BF16 && dt != ST_MX8 && dt != ST_MX4) return -1;
    const size_t nb = nwc_slot_bytes(q);
    uint8_t *h = malloc(nb);
    ck(cudaMemcpy(h, d, nb, cudaMemcpyDeviceToHost), "nancheck");
    int64_t bad = 0;
    *first = -1;
    if (dt == ST_BF16) {
        for (int64_t j = 0; j < q->numel; j++)
            if ((((const uint16_t *)h)[j] & 0x7f80) == 0x7f80) bad++, *first = *first < 0 ? j : *first;
    } else {
        const int64_t so = dt == ST_MX8 ? q->numel : q->numel / 2, ns = q->numel / nwc_slot_bw(q);
        if (dt == ST_MX8)
            for (int64_t j = 0; j < q->numel; j++)
                if ((h[j] & 0x7f) == 0x7f) bad++, *first = *first < 0 ? j : *first;
        for (int64_t j = 0; j < ns; j++)
            if (h[so + j] == 0xff) bad++, *first = *first < 0 ? so + j : *first;
    }
    free(h);
    return bad;
}
static void nancheck_slot(jprog *p, int i, void **B, int s, const char *what)
{
    const jslot *q = &p->slot[s];
    if (p->k[i].kind == K_CONVW && p->k[i].out == s && q->numel) {   /* (a wgq prep's workspace: its codes and scales) */
        int64_t n[5];
        const size_t nb = (size_t)q->numel * 4;
        uint8_t *h = malloc(nb);
        ck(cudaStreamSynchronize(gstream), "nancheck");
        ck(cudaMemcpy(h, B[s], nb, cudaMemcpyDeviceToHost), "nancheck");
        const int r = nwc_conv_wgq_check(&p->k[i], h, n);
        free(h);
        if (getenv("NWC_NANCHECK_WGQ") || (!r && (n[0] || n[1] || n[2] || n[3])))
            fprintf(stderr, "nancheck: kernel %d %s (wgq prep, chunk %d of %d, dmx %d wxd %d): NaN g codes %lld scales %lld, x codes %lld scales %lld; largest scale byte %lld\n", i,
                    (p->kn ? p->kn[i] : kname(i)), p->k[i].wzs, p->k[i].wzn, p->k[i].dmx, p->k[i].wxd, (long long)n[0], (long long)n[1], (long long)n[2], (long long)n[3], (long long)n[4]);
        if (!r && (n[0] || n[1] || n[2] || n[3])) {
            const glaunch *l = &p->plan[i];
            for (int a = 0; a < l->ns; a++) {
                const jslot *rr = &p->slot[l->sl[a]];
                fprintf(stderr, "  arg b%d: kind %d dt %d cl %lld numel %lld\n", l->sl[a], rr->kind, rr->dt, (long long)rr->cl, (long long)rr->numel);
            }
            const char *kd = getenv("NWC_KSRC");
            for (int t = i; p->kn && kd && t <= i + 1 && t < p->nk; t++) {   /* (the prep's text and its conv's, to the log) */
                char fn[1200], ln[4096];
                snprintf(fn, sizeof fn, "%s/%s.cu", kd, p->kn[t]);
                FILE *f = fopen(fn, "r");
                fprintf(stderr, "nancheck: text of kernel %d %s%s\n", t, p->kn[t], f ? ":" : " (not found)");
                while (f && fgets(ln, sizeof ln, f)) fprintf(stderr, "| %s", ln);
                if (f) fclose(f);
            }
            exit(3);
        }
        return;
    }
    if (q->numel && !(getenv("NWC_NANCHECK_ST") && !strcmp(getenv("NWC_NANCHECK_ST"), "0"))) {   /* (stored formats too) */
        int64_t f;
        ck(cudaStreamSynchronize(gstream), "nancheck");
        const int64_t nb = nan_stored(q, B[s], &f);
        if (nb > 0) {
            const kern *k = &p->k[i];
            fprintf(stderr, "nancheck: kernel %d %s (kind %d) %s slot %d (stored dt %d cl %lld): %lld non-finite codes or scales, first byte %lld; %s\n", i,
                    (p->kn ? p->kn[i] : kname(i)), k->kind, what, s, (int)q->dt, (long long)q->cl, (long long)nb, (long long)f, k->lop ? k->lop : "?");
            const glaunch *l = &p->plan[i];
            for (int a = 0; a < l->ns; a++) {
                const jslot *r = &p->slot[l->sl[a]];
                int64_t f2;
                const int64_t n2 = nan_stored(r, B[l->sl[a]], &f2);
                fprintf(stderr, "  arg b%d: kind %d dt %d cl %lld numel %lld%s%lld\n", l->sl[a], r->kind, r->dt, (long long)r->cl, (long long)r->numel,
                        n2 >= 0 ? ", non-finite stored " : "", (long long)(n2 >= 0 ? n2 : 0));
            }
            exit(3);
        }
    }
    if (q->dt != NT_F32 || q->cl || !q->numel) return;
    float *h = malloc((size_t)q->numel * 4);
    const cudaError_t e = cudaStreamSynchronize(gstream);
    if (e) nwc_fail("nancheck: kernel %d %s (kind %d): CUDA error %d (%s)", i, (p->kn ? p->kn[i] : kname(i)), p->k[i].kind, (int)e, cudaGetErrorString(e));
    ck(cudaMemcpy(h, B[s], (size_t)q->numel * 4, cudaMemcpyDeviceToHost), "nancheck");
    int64_t bad = 0, first = -1;
    for (int64_t j = 0; j < q->numel; j++)
        if (!isfinite(h[j])) bad++, first = first < 0 ? j : first;
    if (!strcmp(getenv("NWC_NANCHECK"), "2")) {   /* (2: each output's hash too, to compare runs) */
        uint64_t hs = 1469598103934665603ull;
        for (int64_t j = 0; j < q->numel; j++) hs = (hs ^ (uint64_t)((const uint32_t *)h)[j]) * 1099511628211ull;
        fprintf(stderr, "nancheck: run %d kernel %d %s kind %d %s slot %d hash %016llx\n", p->gruns, i, (p->kn ? p->kn[i] : kname(i)), p->k[i].kind, what, s, (unsigned long long)hs);
    }
    free(h);
    if (bad) {
        const kern *k = &p->k[i];
        fprintf(stderr, "nancheck: kernel %d %s (kind %d dw %d dph %lld nst %d nxo %d) %s slot %d: %lld of %lld non-finite, first at %lld\n", i,
                (p->kn ? p->kn[i] : kname(i)), k->kind, k->dw, (long long)k->dph[0], k->nst, k->nxo, what, s, (long long)bad, (long long)q->numel, (long long)first);
        for (int j = 0; j < p->nk; j++)
            if (p->k[j].out == s || (j > i - 12 && j < i + 12))
                fprintf(stderr, "  k%d: kind %d out %d dph %lld %lld %lld R %lld %lld %lld\n", j, p->k[j].kind, p->k[j].out, (long long)p->k[j].dph[0],
                        (long long)p->k[j].dph[1], (long long)p->k[j].dph[2], (long long)p->k[j].dph[3], (long long)p->k[j].dph[4], (long long)p->k[j].dph[5]);
        const glaunch *l = &p->plan[i];
        for (int a = 0; a < l->ns; a++) {
            const jslot *r = &p->slot[l->sl[a]];
            int64_t nb = 0;
            if (r->dt == NT_F32 && !r->cl && r->numel) {
                float *g = malloc((size_t)r->numel * 4);
                ck(cudaMemcpy(g, B[l->sl[a]], (size_t)r->numel * 4, cudaMemcpyDeviceToHost), "nancheck");
                for (int64_t j = 0; j < r->numel; j++) nb += !isfinite(g[j]);
                free(g);
            }
            int64_t f2;
            const int64_t n2 = r->numel && r->dt != NT_F32 ? nan_stored(r, B[l->sl[a]], &f2) : -1;
            fprintf(stderr, "  arg b%d: kind %d dt %d cl %lld numel %lld, %lld non-finite%s\n", l->sl[a], r->kind, r->dt, (long long)r->cl, (long long)r->numel,
                    (long long)(n2 > 0 ? n2 : nb), n2 >= 0 ? " (stored: codes / scales)" : r->dt != NT_F32 ? " (not read: its format)" : "");
        }
        const char *kd = getenv("NWC_KSRC");
        for (int t = i - 1; p->kn && kd && t <= i; t++) {   /* (its text and its prep's: a wgq conv's) */
            if (t < 0 || (t < i && p->k[t].kind != K_CONVW)) continue;
            char fn[1200], ln[4096];
            snprintf(fn, sizeof fn, "%s/%s.cu", kd, p->kn[t]);
            FILE *f = fopen(fn, "r");
            fprintf(stderr, "nancheck: text of kernel %d %s%s\n", t, p->kn[t], f ? ":" : " (not found)");
            while (f && fgets(ln, sizeof ln, f)) fprintf(stderr, "| %s", ln);
            if (f) fclose(f);
        }
        exit(3);
    }
}

static void ov_wait(jprog *p, int i);
static void ov_end(jprog *p);
static cudaEvent_t iev_tail;   /* (the running step past its kernel tailk: tail_find) */
static void enqueue_kernels(jprog *p, void **B)
{
    prof_init();
    if (!p->plan) plan_gpu(p);
    const char *pz = getenv("NWC_POISON");   /* (1: the temporaries poisoned as NWC_NANCHECK does, not checked: a read of what no kernel wrote shows as NaN) */
    char *seen = nancheck() || (pz && !strcmp(pz, "1")) ? calloc((size_t)p->nslot, 1) : nullptr;
    if (profg) {
        for (; npgev < p->nk + 1; npgev++) {
            pgev = realloc(pgev, sizeof *pgev * (size_t)(npgev + 1));
            ck(cudaEventCreate(&pgev[npgev]), "event");
        }
        ck(cudaEventRecord(pgev[0], gstream), "event");
    }
    for (int i = 0; i < p->nk; i++) {
        if (p->tail > 0 && i == p->tailk) {
            if (!iev_tail) ck(cudaEventCreateWithFlags(&iev_tail, cudaEventDisableTiming), "event");
            ck(cudaEventRecord(iev_tail, gstream), "event");
        }
        if (p->novq) ov_wait(p, i);
        if (p->kon && p->kon[i] && B[p->k[i].out] == (char *)p->kbuf + p->koff[p->k[i].out]) {   /* (konst_run; not bind_dev's timed runs) */
            if (profg) ck(cudaEventRecord(pgev[i + 1], gstream), "event");
            continue;
        }
        if (nancheck() && i) {   /* (a strided conv's data gradient: its phases write one output, checked after the last) */
            const kern *k = &p->k[i - 1];
            const int wo = k->wpart && k->kind == K_CONV ? k->wpart - 1 : k->out;   /* (a conv with partials writes them, not its out: lower.c conv_partials) */
            int later = 0;
            for (int j = i; j < p->nk && !later; j++) later = (p->k[j].wpart && p->k[j].kind == K_CONV ? p->k[j].wpart - 1 : p->k[j].out) == wo;
            if (!later || !strcmp(getenv("NWC_NANCHECK"), "3")) nancheck_slot(p, i - 1, B, wo, "out");   /* (3: each writer's, a later one adding) */
            for (int j = 0; j < k->nxo; j++) nancheck_slot(p, i - 1, B, k->xo[j], "xo");
            for (int j = 0; j < k->nst; j++) nancheck_slot(p, i - 1, B, k->sts[j], "stats");
        }
        if (getenv("NWC_NANWATCH")) {   /* (debugging: the watched slot's non-finite count after each kernel, when it changes) */
            static int64_t last = -1;
            const char *ws = getenv("NWC_NANWATCH");
            const int w = atoi(ws + (*ws == 'h'));   /* (h<b>: the slot's hash, each change) */
            if (w < p->nslot && p->slot[w].numel) {
                const int64_t n = p->slot[w].numel;
                float *h = malloc((size_t)n * 4);
                ck(cudaDeviceSynchronize(), "nanwatch");
                ck(cudaMemcpy(h, B[w], (size_t)n * 4, cudaMemcpyDeviceToHost), "nanwatch");
                int64_t bad = 0;
                if (*ws == 'h') {
                    uint64_t hs = 1469598103934665603ull;
                    for (int64_t j = 0; j < n; j++) hs = (hs ^ (uint64_t)((const uint32_t *)h)[j]) * 1099511628211ull;
                    bad = (int64_t)(hs >> 1);
                } else
                    for (int64_t j = 0; j < n; j++) bad += !isfinite(h[j]);
                free(h);
                if (bad != last) fprintf(stderr, "nanwatch: before kernel %d (out b%d, kind %d): b%d %lld %s\n", i, p->k[i].out, p->k[i].kind, w, (long long)bad, *ws == 'h' ? "(hash)" : "non-finite"), last = bad;
            }
        }
        if (p->nxf) nwc_plan_xfer(p, i, B, gstream);
        if (seen && p->nxf)   /* (the transfers first: a download's join before a buffer sharing its memory is poisoned; an upload ahead of its first reader, NWC_MEM_OVERLAP: not poisoned over at that reader) */
            for (int j = p->xfi[i]; j < p->xfi[i + 1]; j++)
                if (p->xf[j].dir) seen[p->xf[j].slot] = 1;
        if (seen) {   /* each temporary poisoned before the first kernel touching it */
            int sl[256];
            const int m = nwc_kslots(p, &p->k[i], sl);
            for (int j = 0; j < m + p->k[i].nst; j++) {
                const int s = j < m ? sl[j] : p->k[i].sts[j - m];
                if (seen[s] || p->slot[s].kind != SB_TEMP) continue;
                seen[s] = 1;
                int over = 0;   /* (an output stored over an input that this kernel is the last to read: plan.c find_over) */
                for (int u = 0; u < m && s == p->k[i].out && !over; u++) over = sl[u] != s && p->slot[sl[u]].numel && B[sl[u]] == B[s];
                if (over) continue;
                if (getenv("NWC_NANWATCH")) {
                    const char *ws = getenv("NWC_NANWATCH");
                    const int w = atoi(ws + (*ws == 'h'));
                    const char *a = B[s], *b = B[w];
                    if (w < p->nslot && a < b + nwc_slot_bytes(&p->slot[w]) && b < a + nwc_slot_bytes(&p->slot[s]))
                        fprintf(stderr, "nanwatch: kernel %d poisons b%d, sharing b%d's memory\n", i, s, w);
                }
                if (nwc_slot_bytes(&p->slot[s])) ck(cudaMemsetAsync(B[s], 0xff, nwc_slot_bytes(&p->slot[s]), gstream), "nancheck");
            }
        }
        static cudaEvent_t ev[2];   /* NWC_PROFILE: device time between events either side of the launch */
        if (prof && !profg && !ev[0]) ck(cudaEventCreate(&ev[0]), "event"), ck(cudaEventCreate(&ev[1]), "event");
        if (prof && !profg) ck(cudaEventRecord(ev[0], gstream), "event");
        nwc_gpu_launch(p, i, B, gstream);
        if (profg) ck(cudaEventRecord(pgev[i + 1], gstream), "event");
        else if (prof) {
            float ms = 0;
            ck(cudaEventRecord(ev[1], gstream), "event");
            const cudaError_t pe_ = cudaEventSynchronize(ev[1]);
            if (pe_) {   /* (the kernel that failed, by name and what it is: a P1024 fault named only "profile" before) */
                profent d = {0};
                prof_desc(p, i, &d);
                nwc_fail("profile: kernel %d %s (%s): CUDA error %d (%s)", i, p->kn ? p->kn[i] : kname(i), d.what, (int)pe_, cudaGetErrorString(pe_));
            }
            ck(cudaEventElapsedTime(&ms, ev[0], ev[1]), "event");
            prof_note(p, i, ms * 1e-3);
        }
    }
    free(seen);
    if (p->novq) ov_end(p);
    if (p->nxf) nwc_plan_xfer(p, p->nk, B, gstream);   /* (the copy stream's transfers joined: NWC_MEM_OVERLAP) */
    if (nancheck() && p->nk) {
        const kern *k = &p->k[p->nk - 1];
        nancheck_slot(p, p->nk - 1, B, k->out, "out");
    }
}

/* the step after the kernels, in stream order: outputs to their pinned buffers, reads kept on the device, then the
   assignments (dstp[i], or null when the value is already in the parameter) */
/* an output past 32 MB in the arena downloads after the step in 32 MB pieces, outside its graph, each converted to the caller's
   floats while the next is on the bus (ssl_heads' 1.07 GB of features: the copy and the conversion overlap); NWC_OUT_WHOLE=1:
   one copy in the step */
enum { OUT_BIG = 32 << 20, OUT_PIECE = 32 << 20, OUT_WIN = 8 };
static int out_big(const jprog *p, const jroot *r)
{
    static int whole = -1;
    if (whole < 0) whole = getenv("NWC_OUT_WHOLE") && strcmp(getenv("NWC_OUT_WHOLE"), "0");
    const jslot *q = &p->slot[r->slot];
    return !whole && r->kind == 0 && q->kind == SB_TEMP && (size_t)q->numel * esize(q->dt) > OUT_BIG;
}
static void enqueue_tail(jprog *p, void **B, nt_node *const *roots, nt_node *const *targets, void *const *dstp)
{
    for (int i = 0; i < p->nroot; i++) {
        const jroot *r = &p->root[i];
        const size_t bytes = (size_t)p->slot[r->slot].numel * esize(p->slot[r->slot].dt);
        if (r->kind == 0 && !out_big(p, r)) ck(cudaMemcpyAsync(p->ostage[i], B[r->slot], bytes, cudaMemcpyDeviceToHost, gstream), "output download");
        else if (r->kind == 2 && !roots[i]->xbuf) {
            ck(cudaMalloc(&roots[i]->xbuf, bytes ? bytes : 1), "read alloc");
            roots[i]->xdbytes = bytes, dev_reads += (int64_t)bytes, dev_nreads++;
            ck(cudaMemcpyAsync(roots[i]->xbuf, B[r->slot], bytes, cudaMemcpyDeviceToDevice, gstream), "read copy");
            roots[i]->xdev = 1;
        }
    }
    for (int i = 0; i < p->nroot; i++)
        if (p->root[i].kind == 1 && dstp[i])
            ck(cudaMemcpyAsync(dstp[i], B[p->root[i].slot], pbytes(targets[i]), cudaMemcpyDeviceToDevice, gstream), "assign");
}

static int graphs_on(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("NWC_GRAPH") || strcmp(getenv("NWC_GRAPH"), "0");
    return on;
}
/* NWC_GRAPH_XFER=1: plans with host transfers captured too - refused under nvrm (mcuda's own driver, no libcuda in the process):
   its replays computed zeros (mega ft2 loss 0, vast job 1494; /data/isel/m3/nvrm-graph-zeros.md has the repro). Libcuda only */
static int libcuda_mapped(void)
{
    FILE *f = fopen("/proc/self/maps", "r");
    char ln[512];
    int got = 0;
    while (f && !got && fgets(ln, sizeof ln, f)) got = strstr(ln, "libcuda.so") || strcasestr(ln, "nvcuda");
    if (f) fclose(f);
    return got;
}
static int graph_xfer(void)
{
    static int on = -1;
    if (on < 0) {
        on = getenv("NWC_GRAPH_XFER") && strcmp(getenv("NWC_GRAPH_XFER"), "0");
        if (on && strcmp(getenv("NWC_GRAPH_XFER"), "force") && !libcuda_mapped()) {   /* (force: nvrm too, for its repro) */
            fprintf(stderr, "nwc: NWC_GRAPH_XFER=1 refused: not under libcuda (nvrm's replays of captured transfer plans computed zeros, vast job 1494); uncaptured\n");
            on = 0;
        }
    }
    return on;
}

/* run a step on the GPU and wait for it */
/* NWC_HOSTTIME: the device time of the replayed graphs (events either side of the launch), summed when each is waited for */
static struct { cudaEvent_t e[5]; int pend, prev, r, oc; double sum, gap, gmax, ga, gb, oc_s, rk_s; long n, ng, noc; } gdt;   /* (e[2]: the replay before's end; e[3]: the host past its wait for it) */
static int ht_on(void);
static void gdt_take(void)
{
    if (!gdt.pend) return;
    float ms = 0;
    ck(cudaEventSynchronize(gdt.e[1]), "event");
    ck(cudaEventElapsedTime(&ms, gdt.e[0], gdt.e[1]), "event");
    gdt.sum += ms * 1e-3, gdt.n++, gdt.pend = 0;
    if (gdt.prev && !cudaEventElapsedTime(&ms, gdt.e[2], gdt.e[0])) {
        gdt.gap += ms * 1e-3, gdt.ng++, gdt.gmax = ms * 1e-3 > gdt.gmax ? ms * 1e-3 : gdt.gmax;
        float a = 0, b = 0;
        if (gdt.r && !cudaEventElapsedTime(&a, gdt.e[2], gdt.e[3]) && !cudaEventElapsedTime(&b, gdt.e[3], gdt.e[0])) gdt.ga += a * 1e-3, gdt.gb += b * 1e-3;
    }
    gdt.r = 0;
    if (gdt.oc && !cudaEventElapsedTime(&ms, gdt.e[1], gdt.e[4])) gdt.oc_s += ms * 1e-3, gdt.noc++;
    gdt.oc = 0;
    const cudaEvent_t e = gdt.e[2];
    gdt.e[2] = gdt.e[1], gdt.e[1] = e, gdt.prev = 1;   /* (this replay's end: the next one's gap from it) */
}
/* a program's kernels loaded before its first launch (mcuda's __mcuda_load): the driver loads a module in about 35 us on an idle
   GPU but 1.8 ms while kernels run, and a first run's launches loaded each kernel behind the ones before it (winding infer warm:
   423 kernels, 0.77 s; RTX 5060 Ti). NWC_PRELOAD=0: at the launches, as before. (weak: an mcc without it loads at the launches) */
extern int __mcuda_load(struct __mcuda_module *m, const char *const *kernels, int n) __attribute__((weak));
/* before kernel i's first launch, a build overlapped with its precompile (cu_precompile_start): its part made by the workers,
   then loaded (as preload does) */
static void ov_wait(jprog *p, int i)
{
    const int s = p->ovk[i];
    if (pool.outn) pool_pump(0);   /* (records the pipe had no room for yet) */
    if (p->ovld[s]) return;
    const double t0 = nwc_wall();
    while (!pool_done(p->ovq[2 * s], p->ovq[2 * s + 1])) pool_pump(1000);
    if (__mcuda_load && (!getenv("NWC_PRELOAD") || strcmp(getenv("NWC_PRELOAD"), "0"))) {
        const char **nm = malloc(sizeof *nm * 4 * (size_t)p->nk);
        int n = 0;
        for (int j = 0; j < p->nk; j++) {
            if (p->ovk[j] != s) continue;
            const glaunch *l = &p->plan[j];
            if (l->aname) nm[n++] = l->aname;
            if (l->pname) nm[n++] = l->pname;
            nm[n++] = l->name;
            if (l->fname) nm[n++] = l->fname;
        }
        __mcuda_load(p->kmod[i], nm, n);
        free(nm);
    }
    p->ovld[s] = 1;
    nwc_jt.pre += nwc_wall() - t0;
}
/* the first run enqueued: every part made (one a kernel did not use waited for too), the stamp written, nothing pending */
static void ov_end(jprog *p)
{
    const double t0 = nwc_wall();
    for (int s = 0; s < p->novq; s++)
        while (!pool_done(p->ovq[2 * s], p->ovq[2 * s + 1])) pool_pump(1000);
    FILE *sf = p->ovst ? fopen(p->ovst, "w") : nullptr;
    if (sf) fclose(sf);
    free(p->ovk), free(p->ovq), free(p->ovld), free(p->ovst);
    p->ovk = p->ovq = nullptr, p->ovld = nullptr, p->ovst = nullptr, p->novq = 0;
    nwc_jt.pre += nwc_wall() - t0;
}
static void preload(jprog *p)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_PRELOAD") && !strcmp(getenv("NWC_PRELOAD"), "0");
    if (off || !__mcuda_load || !p->kmod || !p->nk) return;
    if (!p->plan) plan_gpu(p);
    const char **nm = malloc(sizeof *nm * 4 * (size_t)p->nk);
    for (int i = 0, j; i < p->nk; i = j) {
        int n = 0;
        for (j = i; j < p->nk && p->kmod[j] == p->kmod[i]; j++) {
            const glaunch *l = &p->plan[j];
            if (l->aname) nm[n++] = l->aname;
            if (l->pname) nm[n++] = l->pname;
            nm[n++] = l->name;
            if (l->fname) nm[n++] = l->fname;
        }
        __mcuda_load(p->kmod[i], nm, n);
    }
    free(nm);
}
/* ---- kernels of parameters alone ----
   A program that assigns nothing (inference) computes some buffers from its parameters only: the direct convs' packed weights, a
   table of a parameter and constants. The same every run, they are kept in memory of their own (kbuf) and computed when a
   parameter's device copy has changed since (nwc_pver) or another one is bound. reader5 at 384^2 on the RTX 5060 Ti: 129 of
   its 1190 kernels, 103 MB. The buffers' places in the arena stay: the timed runs (bind_dev) compute them there each time. Not when
   the memory is budgeted (NWC_VRAM) or they take over a 16th of the device's. NWC_KONST=0: off */
int nwc_konst_runs;   /* (times they were computed: jit_test.c) */
static void konst_find(jprog *p)
{
    p->konst = 1;
    const char *e = getenv("NWC_KONST");
    if ((e && !strcmp(e, "0")) || p->backend != BK_GPU || p->nrep >= 1 || p->nxf || nwc_freeze_on || nancheck() || getenv("NWC_VRAM") || getenv("NWC_NANWATCH") || getenv("NWC_POISON")) return;   /* (NWC_POISON: NaN into every temporary before its first writer, a step) */
    int *nw = calloc((size_t)p->nslot + 1, sizeof *nw), sl[256], any = 0;
    for (int r = 0; r < p->nroot; r++) {
        if (p->root[r].kind == 1) {
            free(nw);
            return;
        }
        nw[p->root[r].slot] = 2;   /* (an output: not kept) */
    }
    char *kon = calloc((size_t)p->nk + 1, 1);
    int64_t *off = malloc(sizeof *off * ((size_t)p->nslot + 1));
    for (int s = 0; s < p->nslot; s++) off[s] = -1;
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        nw[k->out]++;
        for (int j = 0; j < k->nxo; j++) nw[k->xo[j]] = 2;
        for (int j = 0; j < k->nst; j++) nw[k->sts[j]] = 2;
        if (k->shs1) nw[k->shs1 - 1] = 2;
        if (k->part) nw[k->part - 1] = 2;
        if (k->wpart) nw[k->wpart - 1] = 2;
        if (k->q2) nw[k->q2 - 1] = 2;
        for (int j = 0; k->hm > 1 && j < nwc_kslots(p, k, sl); j++) nw[sl[j]] = 2;
    }
    size_t at = 0;
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        if (k->hm > 1 || k->nxo || k->nst || k->part || k->wpart || k->q2 || k->shs1 || k->ar || k->qseed || k->sqseed || p->slot[k->out].kind != SB_TEMP || nw[k->out] != 1) {
            if (getenv("NWC_KONST_LOG") && !strcmp(getenv("NWC_KONST_LOG"), "2"))
                fprintf(stderr, "nwc konst: k%d kind %d never, hm %d nxo %d nst %d part %d %d q2 %d shs1 %d ar %d seeds %d %d out s%d kind %d nw %d\n", i, k->kind, k->hm, k->nxo, k->nst, k->part, k->wpart, k->q2, k->shs1, k->ar, k->qseed != 0, k->sqseed != 0, k->out, p->slot[k->out].kind, nw[k->out]);
            continue;
        }
        const int n = nwc_kslots(p, k, sl);
        int ok = n > 1;
        for (int j = 0; j < n && ok; j++)
            ok = sl[j] == k->out || off[sl[j]] >= 0 || (p->slot[sl[j]].kind == SB_PARAM && !p->slot[sl[j]].wr);
        for (int x = 0; x < k->p.n && ok; x++) ok = k->p.x[x].k != X_RAND && !(k->p.x[x].k == X_LOAD && k->p.x[x].a == k->out && k->kind == K_MAP);
        if (!ok && getenv("NWC_KONST_LOG") && !strcmp(getenv("NWC_KONST_LOG"), "2")) {
            fprintf(stderr, "nwc konst: k%d kind %d not, reads", i, k->kind);
            for (int j = 0; j < n; j++) fprintf(stderr, " s%d(%d%s%s)", sl[j], p->slot[sl[j]].kind, p->slot[sl[j]].wr ? "w" : "", off[sl[j]] >= 0 ? "k" : "");
            fprintf(stderr, "\n");
        }
        if (!ok) continue;
        kon[i] = 1, any = 1, off[k->out] = (int64_t)at, at += (nwc_slot_bytes(&p->slot[k->out]) + 255) & ~(size_t)255;
    }
    free(nw);
    size_t fr = 0, tot = 0;
    if (any && !cudaMemGetInfo(&fr, &tot) && at <= tot / 16 && at + (tot >> 5) <= fr && !cudaMalloc(&p->kbuf, at)) {
        p->kon = kon, p->koff = off, p->kbytes = at, p->kpar = calloc((size_t)p->nslot + 1, sizeof *p->kpar);
        if (getenv("NWC_KONST_LOG")) {
            int n = 0;
            for (int i = 0; i < p->nk; i++) n += kon[i];
            fprintf(stderr, "nwc konst: %d of %d kernels, %.1f MB\n", n, p->nk, at / 1e6);
        }
        return;
    }
    if (any) cudaGetLastError(), p->kbuf = nullptr;
    free(kon), free(off);
}
static void konst_run(jprog *p, void **B)   /* (before the step's kernels, never in its captured graph) */
{
    if (!p->kon) return;
    int same = p->kver == nwc_pver;
    for (int s = 0; s < p->nslot; s++)
        if (p->slot[s].kind == SB_PARAM && p->kpar[s] != B[s]) p->kpar[s] = B[s], same = 0;
    if (same) return;
    if (!p->plan) plan_gpu(p);
    for (int i = 0; i < p->nk; i++)
        if (p->kon[i]) {
            if (p->novq) ov_wait(p, i);
            nwc_gpu_launch(p, i, B, gstream);
        }
    p->kver = nwc_pver, nwc_konst_runs++;
}
static void run_gpu(jprog *p, void **B, nt_node *const *roots, nt_node *const *targets, void *const *dstp, int async)
{
    prof_init();
    const double jf0 = nwc_wall();
    const int jfirst = !p->gruns;
    nwc_sr_set(p->srn++), nwc_sr_upload(gstream);   /* (before a capture: the graph keeps the word's address, not its value) */
    if (jfirst && !p->novq) preload(p);   /* (an overlapped build's: each part as it is made, ov_wait) */
    konst_run(p, B);
    int reads = 0;
    for (int i = 0; i < p->nroot; i++) reads |= p->root[i].kind == 2;
    /* (a plan with host transfers, NWC_GRAPH_XFER=1: captured too - nvrm makes a captured copy a copy-engine node of the graph since microc e86f546
       (before, a copy kernel - device to host at 2.3-2.9 GB/s against the engine's 7.1: mega2 NWC_PLAN=offload NWC_VRAM=2000M 8.99 s
       a step vs 5.47 uncaptured; libcuda 5.47 either way). Uncaptured, its ~2300 launches a step went one by one: mega ft2 P512 on
       a 5090 (S2), overlapped offloads 1859-1922 ms a step against 1576 for a recompute plan captured (vast job 1483) - though that
       loss was the copies' joins (NWC_JOIN_TIME), not the launches (job 1492: graphs off cost a recompute plan nothing there).
       NWC_GRAPH_XFER=1: captured - opt-in: under nvrm (mcc 4046d51) the replays computed zeros, loss 0 (job 1494)) */
    const int usable = graphs_on() && !prof && !reads && !p->nograph && (!p->nxf || (graph_xfer() && !nwc_plan_jointime())) && p->gruns >= 1;
    int same = 0;
    if (usable && p->gexec) {
        same = !memcmp(p->gB, B, (size_t)p->nslot * sizeof *B) && !memcmp(p->gdst, dstp, (size_t)p->nroot * sizeof *dstp) &&
               nwc_plan_xhost(p) == p->gxh;
        if (!same && ++p->gcaptures > 3) p->nograph = 1;   /* its buffers keep changing: not worth capturing again */
        if (same && ngfree != p->gfree) same = !gfreed_since(p->gfree, B, p->nslot) && !gfreed_since(p->gfree, dstp, p->nroot) && !gfreed_since(p->gfree, &p->gxh, 1);
        if (same) p->gfree = ngfree;
    }
    if (!(usable && p->gexec && same)) gdt.prev = 0;   /* (not a replay: no gap to the next one) */
    if (usable && p->gexec && same) {
        const int t = ht_on();
        if (t && !gdt.e[0]) ck(cudaEventCreate(&gdt.e[0]), "event"), ck(cudaEventCreate(&gdt.e[1]), "event"), ck(cudaEventCreate(&gdt.e[2]), "event"), ck(cudaEventCreate(&gdt.e[3]), "event"), ck(cudaEventCreate(&gdt.e[4]), "event");
        if (t) ck(cudaEventRecord(gdt.e[0], gstream), "event");
        ck(cudaGraphLaunch((cudaGraphExec_t)p->gexec, gstream), "graph launch");
        if (t) ck(cudaEventRecord(gdt.e[1], gstream), "event"), gdt.pend = 1;
    } else if (usable && !p->nograph) {
        cudaGraph_t g;
        if (p->gexec) cudaGraphExecDestroy((cudaGraphExec_t)p->gexec), p->gexec = nullptr;
        if (cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal)) {   /* the CPU run time has none */
            cudaGetLastError();
            p->nograph = 1;
            enqueue_kernels(p, B), enqueue_tail(p, B, roots, targets, dstp);
            goto done;
        }
        enqueue_kernels(p, B);
        enqueue_tail(p, B, roots, targets, dstp);
        ck(cudaStreamEndCapture(gstream, &g), "capture end");
        ck(cudaGraphInstantiateWithFlags((cudaGraphExec_t *)&p->gexec, g, 0), "graph instantiate");
        cudaGraphDestroy(g);
        if (!p->gB) p->gB = malloc((size_t)p->nslot * sizeof *B), p->gdst = malloc((size_t)p->nroot * sizeof *dstp);
        memcpy(p->gB, B, (size_t)p->nslot * sizeof *B), memcpy(p->gdst, dstp, (size_t)p->nroot * sizeof *dstp);
        p->gxh = p->nxf ? p->xs.xhost : nullptr, p->gfree = ngfree;
        ck(cudaGraphLaunch((cudaGraphExec_t)p->gexec, gstream), "graph launch");
    } else {
        enqueue_kernels(p, B);
        enqueue_tail(p, B, roots, targets, dstp);
    }
done:
    p->gruns++;
    dev_account(p);
    htp(4);
    if (async) {   /* (an async first run: its enqueue - the kernels loaded at their first launches - counted) */
        if (jfirst) nwc_jt.first += nwc_wall() - jf0;
        return;
    }
    ck(cudaStreamSynchronize(gstream), "kernels");
    gdt_take();
    if (profg && p->gruns > 2)   /* (the first runs compile and tune) */
        for (int i = 0; i < p->nk; i++) {
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, pgev[i], pgev[i + 1]), "event");
            prof_note(p, i, ms * 1e-3);
        }
    if (jfirst) nwc_jt.first += nwc_wall() - jf0;
    htp(5);
}

static uint64_t fnv(const char *s)
{
    uint64_t h = 1469598103934665603ull;
    for (; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    return h;
}

static jprog *lookup(const char *key, uint64_t h)
{
    if (!tabcap) return nullptr;
    for (size_t i = h & (tabcap - 1);; i = (i + 1) & (tabcap - 1)) {
        if (!tab[i]) return nullptr;
        if (tab[i]->hash == h && !strcmp(tab[i]->key, key)) return tab[i];
    }
}
static void insert(jprog *p)
{
    if (2 * (tabn + 1) > tabcap) {
        jprog **old = tab;
        const size_t oc = tabcap;
        tabcap = tabcap ? 2 * tabcap : 64;
        tab = calloc(tabcap, sizeof *tab);
        tabn = 0;
        for (size_t i = 0; i < oc; i++)
            if (old[i]) insert(old[i]);
        free(old);
    }
    size_t i = p->hash & (tabcap - 1);
    while (tab[i]) i = (i + 1) & (tabcap - 1);
    tab[i] = p, tabn++;
}

static void prog_drop(jprog *p)
{
    prof_forget(p);
    nwc_dp_free_prog(p);
            if (p->backend == BK_GPU) {
                if (p->ashared) {
                    for (int i = 0; i < nshp; i++)
                        if (shp[i] == p) shp[i--] = shp[--nshp];
                    if (!--sharena.users) nwc_gfreed(sharena.ptr, sharena.bytes), cudaFree(sharena.ptr), sharena.ptr = nullptr, sharena.bytes = 0;
                } else if (p->arena) cudaFree(p->arena);
                if (p->gexec) cudaGraphExecDestroy((cudaGraphExec_t)p->gexec);
                if (p->kbuf) nwc_gfreed(p->kbuf, p->kbytes), cudaFree(p->kbuf);
                free(p->kon), free(p->koff), free(p->kpar);
                for (int r = 0; p->ostage && r < p->nroot; r++)
                    if (p->ostage[r]) {
                        const size_t ob = (size_t)p->slot[p->root[r].slot].numel * esize(p->slot[p->root[r].slot].dt);
                        cudaFreeHost(p->ostage[r]), nwc_hstage[1] -= ob ? ob : 4;
                    }
                for (int r = 0; p->oside && r < p->nroot; r++)
                    if (p->oside[r]) cudaFree(p->oside[r]);
                free(p->oside);
                for (int q = 0; p->iside && q < p->nslot; q++)
                    if (p->iside[q]) cudaFree(p->iside[q]);
                free(p->iside);
                for (int q = 0; p->istage && q < p->nslot; q++)
                    if (p->istage[q]) cudaFreeHost(p->istage[q]), nwc_hstage[0] -= (size_t)p->slot[q].numel * esize(p->slot[q].dt);
                free(p->istage);
                for (int k = 0; p->plan && k < p->nk; k++) free(p->plan[k].sl);
                free(p->plan), free(p->ostage), free(p->gB), free(p->gdst);
                /* mcuda keeps every module it was shown, and its PTX, for the life of the process (there is no unregister):
                   both are kept, and live on in the module record */
                p->ptx = nullptr;
            } else free(p->arena);
            /* the dlopen'd library stays loaded: a kernel table may be shared by an identical later program */
            nwc_plan_free(p);
            free(p->ishape), p->ishape = nullptr;
            nwc_prog_free(p);
}

void nwc_jit_reset(void)
{
    retire();
    nwc_sr_reset();
    nwc_freeze_reset();
    if (nprof) prof_dump();   /* (the profile names the programs' kernels: before they go) */
    for (size_t i = 0; i < tabcap; i++)
        if (tab[i]) prog_drop(tab[i]);
    free(tab), tab = nullptr, tabcap = tabn = 0;
}

/* the leaves of the graph in canonical order: what each run binds to the program's leaf slots */
typedef struct { nt_node **v; int n, cap; } nlist;
static int by_id(const void *a, const void *b)
{
    const uint64_t x = (*(nt_node *const *)a)->id, y = (*(nt_node *const *)b)->id;
    return (x > y) - (x < y);
}
static void leaves(int nr, nt_node *const *roots, nlist *L);
nt_node **nwc_leaves(int nr, nt_node *const *roots, int *n)
{
    nlist L = {0};
    leaves(nr, roots, &L);
    *n = L.n;
    return L.v;
}
static void leaves(int nr, nt_node *const *roots, nlist *L)
{
    nlist all = {0}, st = {0};
    for (int i = 0; i < nr; i++) {
        if (st.n == st.cap) st.v = realloc(st.v, (size_t)(st.cap = st.cap * 2 + 64) * sizeof *st.v);
        if (!roots[i]->lix) roots[i]->lix = -1, st.v[st.n++] = roots[i];
    }
    while (st.n) {
        nt_node *t = st.v[--st.n];
        if (all.n == all.cap) all.v = realloc(all.v, (size_t)(all.cap = all.cap * 2 + 64) * sizeof *all.v);
        all.v[all.n++] = t;
        if (t->op == OP_INPUT || t->op == OP_PARAM || t->xbuf) continue;
        for (int i = 0; i < t->nin; i++)
            if (!t->in[i]->lix) {
                if (st.n + 1 >= st.cap) st.v = realloc(st.v, (size_t)(st.cap = st.cap * 2 + 64) * sizeof *st.v);
                t->in[i]->lix = -1, st.v[st.n++] = t->in[i];
            }
    }
    qsort(all.v, (size_t)all.n, sizeof *all.v, by_id);
    L->n = 0;
    for (int i = 0; i < all.n; i++) {
        nt_node *t = all.v[i];
        t->lix = 0;
        if (t->op == OP_INPUT || t->op == OP_PARAM || t->xbuf) {
            if (L->n == L->cap) L->v = realloc(L->v, (size_t)(L->cap = L->cap * 2 + 64) * sizeof *L->v);
            L->v[L->n++] = t;
        }
    }
    free(all.v), free(st.v);
}

/* ---- schedule search (GPU): beyond each kernel's tile, how the step lowers - which kernel computes a conv (the direct conv,
   the implicit GEMM, f32 FMA for tiny channel counts), whether a conv's operand is recomputed in its staging or materialised,
   channels-last or row-major buffers, group-norm sums in the conv epilogue or not (SC_* in jit.h). A new step of at least
   1 GFLOP (NWC_SEARCH=1: any, 0: none) is lowered under candidate schedules, each built and timed on the device with the
   step's own inputs and parameters (its kernels only write its own buffers), in a coordinate search from the default under a
   budget (NWC_SEARCH_MS, default 30000, compiles and tuning included); the winner is kept per graph key and device in
   <cache>/sched. NWC_SCHED=<bits> forces a schedule; NWC_SEARCH_VERBOSE=1 reports. ---- */
static char *cache_path(const char *sub, const char *name)
{
    const char *cd = getenv("NWC_CACHE");
    char dir[1100];
    if (cd) mkdir(cd, 0755), snprintf(dir, sizeof dir, "%s/%s", cd, sub);
    else snprintf(dir, sizeof dir, "%s/.cache/nwc/%s", getenv("HOME") ? getenv("HOME") : "/tmp", sub);
    mkdir(dir, 0755);
    char *path = malloc(1300);
    snprintf(path, 1300, "%s/%s", dir, name);
    return path;
}
static char *sched_path(const char *key)
{
    struct cudaDeviceProp dp;
    cudaGetDeviceProperties(&dp, 0);
    char nm[40];
    snprintf(nm, sizeof nm, "%016llx", (unsigned long long)fnv1(dp.name, fnv1(key, 1469598103934665603ull)));
    return cache_path("sched", nm);
}
/* prec.c's cache: <cache>/prec/<hash of the graph key and the device> */
char *nwc_prec_path(const char *key)
{
    struct cudaDeviceProp dp = {0};
    if (nwc_backend() == BK_GPU) cudaGetDeviceProperties(&dp, 0);
    else snprintf(dp.name, sizeof dp.name, "cpu");
    char nm[40];
    snprintf(nm, sizeof nm, "%016llx", (unsigned long long)fnv1(dp.name, fnv1(key, 1469598103934665603ull)));
    return cache_path("prec", nm);
}
/* joint.c's caches: <cache>/<sub>/<hash of the key and the device> */
char *nwc_cache_dev_path(const char *sub, const char *key)
{
    struct cudaDeviceProp dp = {0};
    if (nwc_backend() == BK_GPU) cudaGetDeviceProperties(&dp, 0);
    else snprintf(dp.name, sizeof dp.name, "cpu");
    char nm[40];
    snprintf(nm, sizeof nm, "%016llx", (unsigned long long)fnv1(dp.name, fnv1(key, 1469598103934665603ull)));
    return cache_path(sub, nm);
}
/* gopt.c's cache: <cache>/graphopt/<hash of the graph key and the device> */
char *nwc_gopt_path(const char *key)
{
    struct cudaDeviceProp dp = {0};
    if (nwc_backend() == BK_GPU) cudaGetDeviceProperties(&dp, 0);
    else snprintf(dp.name, sizeof dp.name, "cpu");
    char nm[40];
    snprintf(nm, sizeof nm, "%016llx", (unsigned long long)fnv1(dp.name, fnv1(key, 1469598103934665603ull)));
    return cache_path("graphopt", nm);
}
/* the roofline gopt.c's cost model uses: DRAM bytes a second, multiply-adds a second (f32 FMA, bf16 mma, e4m3 mma), as NWC_PROFILE
   reports them (the device's measured clock and bandwidth, cached); on the CPU a nominal 50 GB/s and 1 / 1 / 1 TMAC/s */
void nwc_roofline(double *bw, double rate[3])
{
    if (nwc_backend() != BK_GPU) {
        *bw = 50e9, rate[0] = rate[1] = rate[2] = 1e12;
        return;
    }
    struct cudaDeviceProp dp;
    cudaGetDeviceProperties(&dp, 0);
    double mhz, gbs;
    dev_measure(&mhz, &gbs);
    int bus = 0;
    cudaDeviceGetAttribute(&bus, (enum cudaDeviceAttr)37, 0);
    const double spec = (double)dp.memoryClockRate * 1e3 * 2 * bus / 8 / 1e9;
    if (gbs < spec) gbs = spec;
    *bw = gbs * 1e9;
    for (int i = 0; i < 3; i++) rate[i] = (double)dp.multiProcessorCount * mhz * 1e6 * mac_rate(i, dp.name);
}
/* what a schedule's lowering is: kernels, their kinds and sizes, the buffers and their layouts (equal: the same program) */
uint64_t nwc_prog_sig(const jprog *p)
{
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        kern t = *k;   /* a conv's default plan Winograd or not (SC_DIRECT changes the program only where it is) */
        memset(t.dv, 0, sizeof t.dv);
        const int64_t v[10] = {k->kind, k->out, k->dfma, k->dmx + 16 * k->dsp + 256 * k->w8, k->nst, k->p.n, k->root, k->rank, k->nxo,
                               k->kind == K_CONV ? nwc_conv_pack(&t) : 0};
        for (int j = 0; j < 10; j++) h = (h ^ (uint64_t)v[j]) * 1099511628211ull;
    }
    for (int s = 0; s < p->nslot; s++) {
        const jslot *q = &p->slot[s];
        const int64_t v[4] = {q->kind, q->dt, q->numel, q->cl};
        for (int j = 0; j < 4; j++) h = (h ^ (uint64_t)v[j]) * 1099511628211ull;
    }
    return h;
}
/* the wall time of the program's kernels on the device (the minimum of a few runs), with the step's leaves bound */
/* a lower bound of the program's time on the device: each kernel at its roofline (DRAM bytes at 1.2 x the spec bandwidth, multiply-adds
   at 1.5 x the driver's clock: generous, so that it is below what any run takes) */
static double prog_floor(const jprog *p)
{
    double t = 0;
    for (int i = 0; i < p->nk; i++) t += kern_floor(&p->k[i]);
    return t;
}
/* A program bound for repeated timed runs (the schedule search, joint.c's calibration): its inputs live in the arena,
   whose planner reuses an input's bytes after its last reader, so each run starts by restoring them from a device copy
   (I[s]). Run once, a step uploads them each time; run again without this, a run read the temporaries of the one before
   as its inputs (NaN, garbage indices: error 700 in papyrus's search). (bound > 0: a run slower than 1.3 x bound ends it,
   the candidate cannot win) */
static void **bind_dev(jprog *p, int nr, nt_node *const *roots, void ***in)
{
    nlist L = {0};
    leaves(nr, roots, &L);
    void **B = calloc((size_t)p->nslot + 1, sizeof *B), **I = calloc((size_t)p->nslot + 1, sizeof *I);
    if (!gstream) ck(cudaStreamCreate(&gstream), "stream");
    int li = 0;
    for (int s = 0; s < p->nslot; s++) {
        jslot *q = &p->slot[s];
        if (q->kind == SB_TEMP) { B[s] = (char *)p->arena + q->off; continue; }
        nt_node *t = L.v[li++];
        if (q->kind == SB_PARAM && q->wr) {   /* (written in place, lower.c assign_inplace: timed runs write a copy, restored each run) */
            const size_t bytes = pbytes(t);
            ck(cudaMalloc(&B[s], bytes ? bytes : 4), "parameter scratch"), ck(cudaMalloc(&I[s], bytes ? bytes : 4), "parameter copy");
            ck(cudaMemcpyAsync(I[s], dev_copy(t), bytes, cudaMemcpyDeviceToDevice, gstream), "parameter copy");
        } else if (q->kind == SB_PARAM) B[s] = dev_copy(t);
        else if (q->kind == SB_EXT) B[s] = t->xbuf;
        else {
            const size_t bytes = (size_t)q->numel * esize(q->dt);
            B[s] = (char *)p->arena + q->off;
            ck(cudaMalloc(&I[s], bytes ? bytes : 4), "input copy");
            ck(cudaMemcpyAsync(I[s], t->raw, bytes, cudaMemcpyHostToDevice, gstream), "input upload");
        }
    }
    free(L.v);
    *in = I;
    return B;
}
static void inputs_restore(const jprog *p, void **B, void **I)
{
    for (int s = 0; s < p->nslot; s++)
        if (I[s]) ck(cudaMemcpyAsync(B[s], I[s], (size_t)p->slot[s].numel * esize(p->slot[s].dt), cudaMemcpyDeviceToDevice, gstream), "input restore");
}
static void inputs_free(const jprog *p, void **I, void **B)
{
    ck(cudaStreamSynchronize(gstream), "input copies");
    for (int s = 0; s < p->nslot; s++) {
        if (I[s]) cudaFree(I[s]);
        if (p->slot[s].kind == SB_PARAM && p->slot[s].wr) cudaFree(B[s]);
    }
    free(I);
}
/* joint.c's calibration (GPU): each kernel's device time, the minimum over reps runs with events either side of each launch */
void nwc_jit_time_kernels(jprog *p, int nr, nt_node *const *roots, double *kt, int reps)
{
    if (p->backend != BK_GPU) return;
    void **I, **B = bind_dev(p, nr, roots, &I);
    prof_init();
    const int pv = prof;
    prof = 0;
    if (!p->plan) plan_gpu(p);
    inputs_restore(p, B, I);
    enqueue_kernels(p, B);
    ck(cudaStreamSynchronize(gstream), "kernel times warm-up");
    static cudaEvent_t ev[2];
    if (!ev[0]) ck(cudaEventCreate(&ev[0]), "event"), ck(cudaEventCreate(&ev[1]), "event");
    for (int i = 0; i < p->nk; i++) kt[i] = 1e30;
    for (int r = 0; r < reps; r++) {
        inputs_restore(p, B, I);
        for (int i = 0; i < p->nk; i++) {
            if (p->nxf) nwc_plan_xfer(p, i, B, gstream);
            ck(cudaEventRecord(ev[0], gstream), "event");
            nwc_gpu_launch(p, i, B, gstream);
            ck(cudaEventRecord(ev[1], gstream), "event");
            ck(cudaEventSynchronize(ev[1]), "kernel times");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, ev[0], ev[1]), "event");
            if (ms * 1e-3 < kt[i]) kt[i] = ms * 1e-3;
        }
        if (p->nxf) nwc_plan_xfer(p, p->nk, B, gstream);
    }
    prof = pv;
    inputs_free(p, I, B);
    free(B);
}
static double time_prog(jprog *p, int nr, nt_node *const *roots, double cap, double bound)
{
    void **I, **B = bind_dev(p, nr, roots, &I);
    prof_init();
    const int pv = prof;
    prof = 0;
    inputs_restore(p, B, I);
    enqueue_kernels(p, B);
    ck(cudaStreamSynchronize(gstream), "search warm-up");
    double best = 1e30;
    const double t0 = wall();
    for (int r = 0; r < 20 && (r < 3 || wall() - t0 < cap); r++) {
        inputs_restore(p, B, I);   /* (before the clock: a step uploads them before its kernels too) */
        ck(cudaStreamSynchronize(gstream), "input restore");
        const double a = wall();
        enqueue_kernels(p, B);
        ck(cudaStreamSynchronize(gstream), "search run");
        const double d = wall() - a;
        if (d < best) best = d;
        if (bound > 0 && best > 1.3 * bound) break;
    }
    prof = pv;
    inputs_free(p, I, B);
    free(B);
    return best;
}
static jprog *lower_build(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int bk, const char *key, uint64_t h, int sc)
{
    jprog *p = nwc_lower(nr, roots, kinds, targets, bk, key, sc);
    p->hash = h;
    build(p);
    return p;
}
/* the schedule search's winner is shared by a graph's siblings: the same graph at the same sizes but for constants and conv
   attributes (nwc_graph_shkey), e.g. mega aug2's RandConv at another dilation, which searched again for each (~25 s a variant, 2/3 of
   a 100-step distill run's wall: coord job 1081). NWC_SEARCH_SHARE=0: each graph its own search. */
char *nwc_sched_share_path(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int bk)
{
    const char *e = getenv("NWC_SEARCH_SHARE");
    if (e && !strcmp(e, "0")) return nullptr;
    char *sk = nwc_graph_shkey(nr, roots, kinds, targets, bk);
    const size_t n = strlen(sk) + 8;
    char *k = malloc(n);
    if (!k) nwc_fail("out of memory");
    snprintf(k, n, "share\n%s", sk);
    free(sk);
    char *p = sched_path(k);
    free(k);
    return p;
}
static int sched_read(const char *path)
{
    FILE *f = fopen(path, "r");
    int sc = -1;
    if (f) {
        if (fscanf(f, "%d", &sc) != 1) sc = -1;
        fclose(f);
    }
    return sc;
}
int nwc_sched_force = -1;
static jprog *new_prog(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int bk, const char *key, uint64_t h)
{
    const char *fe = getenv("NWC_SCHED"), *se = getenv("NWC_SEARCH");
    if (nwc_sched_force >= 0 && !fe) return lower_build(nr, roots, kinds, targets, bk, key, h, nwc_sched_force);   /* (the joint search's) */
    if (bk != BK_GPU || fe) return lower_build(nr, roots, kinds, targets, bk, key, h, fe ? atoi(fe) : 0);
    if (se && !strcmp(se, "0")) {
        nwc_lint(nullptr, -1, "search-off", -1, nullptr, "NWC_SEARCH unset (searched once a step graph, cached)",
                 "a step at schedule 0: the schedule search is off (NWC_SEARCH=0)");
        return lower_build(nr, roots, kinds, targets, bk, key, h, 0);
    }
    char *path = sched_path(key), *spath = nwc_sched_share_path(nr, roots, kinds, targets, bk);
    int sc = tune_fresh() ? -1 : sched_read(path);
    if (sc < 0 && spath && !tune_fresh()) sc = sched_read(spath);   /* (a sibling's: the same structure and shapes, other attributes) */
    if (sc >= 0) return free(path), free(spath), lower_build(nr, roots, kinds, targets, bk, key, h, sc);
    FILE *f;
    if (se && !strcmp(se, "cached")) {   /* (no search) */
        nwc_lint(nullptr, -1, "search-off", -1, nullptr, "a run with NWC_SEARCH unset (searched once a step graph, cached)",
                 "a step at schedule 0: no schedule cached and NWC_SEARCH=cached");
        return free(path), free(spath), lower_build(nr, roots, kinds, targets, bk, key, h, 0);
    }
    jprog *best = nwc_lower(nr, roots, kinds, targets, bk, key, 0);
    best->hash = h;
    double flops = 0;
    for (int i = 0; i < best->nk; i++) flops += 2 * best->k[i].rmacs;
    if (!se && flops < 1e9) return free(path), free(spath), build(best), best;
    pool_open();   /* a new step: the workers make their contexts while it is emitted and mcc runs */
    const double budget = (getenv("NWC_SEARCH_MS") ? atof(getenv("NWC_SEARCH_MS")) : 30000) / 1e3, t0 = wall();
    const int verbose = getenv("NWC_SEARCH_VERBOSE") && strcmp(getenv("NWC_SEARCH_VERBOSE"), "0");
    {   /* no schedule one bit away lowers to another program that fits: nothing to search (and nothing to build untuned) */
        const uint64_t s0 = nwc_prog_sig(best);
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        int alt = 0;
        for (int b = 0; b < SC_NBITS && !alt; b++) {
            jprog *c = nwc_lower(nr, roots, kinds, targets, bk, key, 1 << b);
            alt = nwc_prog_sig(c) != s0 && (double)c->arena_bytes * 2.2 + 256e6 <= (double)fr - (double)best->arena_bytes;   /* (as below: best built) */
            nwc_prog_free(c);
        }
        if (!alt) {
            if (verbose) fprintf(stderr, "nwc search: %.2f GFLOP, %d kernels: no other schedule\n", flops / 1e9, best->nk);
            build(best);
            if (!pool.own) pool_close("searched");
            char tp[1400];
            if ((f = nwc_cache_wopen(path, tp, sizeof tp))) fprintf(f, "%d\n", 0), nwc_cache_wclose(f, tp, path);
            if (spath && (f = nwc_cache_wopen(spath, tp, sizeof tp))) fprintf(f, "%d\n", 0), nwc_cache_wclose(f, tp, spath);
            free(path), free(spath);
            return best;
        }
    }
    /* candidates are compared with the kernel schedules the tuner has cached and defaults elsewhere (tuning each would take
       minutes); the winner is tuned after */
    tune_cached = 1;
    pool.hold = 1;   /* (the workers serve every candidate's build and the winner's, then go) */
    build(best);
    double bt = time_prog(best, nr, roots, 0.2, 0), cmax = wall() - t0;
    if (verbose) fprintf(stderr, "nwc search: %.2f GFLOP, %d kernels: schedule 0 %.3f ms (floor %.3f ms)\n", flops / 1e9, best->nk, bt * 1e3, prog_floor(best) * 1e3);
    uint64_t sigs[64];
    char tried[1 << SC_NBITS] = {0};
    int nsig = 0, ncand = 1;
    sigs[nsig++] = nwc_prog_sig(best), tried[0] = 1;
    /* each round: every schedule one bit from the best lowered (no compile), ranked by its roofline floor, and built and timed
       in that order: at most NWC_SEARCH_CAP builds in all (default 4), a round ended by NWC_TUNE_PATIENCE that do not win */
    const int scap = tknob("NWC_SEARCH_CAP", 4), spat = tknob("NWC_TUNE_PATIENCE", 3);
    int nbuilt = 0;
    for (int round = 0, better = 1; better && round < 3 && nbuilt < scap; round++) {
        better = 0;
        jprog *cl[SC_NBITS];
        double cf[SC_NBITS];
        int ncl = 0;
        for (int b = 0; b < SC_NBITS; b++) {
            const int m = best->sched ^ (1 << b);
            if (tried[m]) continue;
            tried[m] = 1;
            jprog *c = nwc_lower(nr, roots, kinds, targets, bk, key, m);
            const uint64_t sg = nwc_prog_sig(c);
            int dup = 0;
            for (int i = 0; i < nsig; i++) dup |= sigs[i] == sg;
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            fr += (size_t)pool.n * 300000000u;   /* (what the workers' contexts hold is given back when needed) */
            if (dup || nsig == 64 || (double)c->arena_bytes * 2.2 + 256e6 > (double)fr) {   /* (the same program, or no room for it) */
                nwc_prog_free(c);
                continue;
            }
            sigs[nsig++] = sg;
            const double fl = prog_floor(c);
            if (fl > 0.97 * bt) {   /* it cannot win even at the roofline: not built */
                if (verbose) fprintf(stderr, "nwc search: schedule %d: its floor %.3f ms is above the best\n", m, fl * 1e3);
                nwc_prog_free(c);
                continue;
            }
            cl[ncl] = c, cf[ncl++] = fl;
        }
        for (int i = 1; i < ncl; i++)   /* (lowest floor first) */
            for (int j = i; j > 0 && cf[j] < cf[j - 1]; j--) {
                jprog *x = cl[j];
                const double y = cf[j];
                cl[j] = cl[j - 1], cf[j] = cf[j - 1], cl[j - 1] = x, cf[j - 1] = y;
            }
        int miss = 0;
        for (int i = 0; i < ncl; i++) {
            jprog *c = cl[i];
            if (nbuilt >= scap || miss >= spat || wall() - t0 + cmax >= budget || cf[i] > 0.97 * bt) {
                nwc_prog_free(c);
                continue;
            }
            ncand++, nbuilt++;
            const double tc = wall();
            c->hash = h;
            build(c);
            const double t = time_prog(c, nr, roots, 0.2, bt);
            if (wall() - tc > cmax) cmax = wall() - tc;
            if (verbose) fprintf(stderr, "nwc search: schedule %d %.3f ms (%d kernels, floor %.3f ms)%s\n", c->sched, t * 1e3, c->nk, cf[i] * 1e3, t < 0.97 * bt ? ", best so far" : "");
            tune_log("sched", c->sched, i, cf[i] * 1e3, t);
            if (t < 0.97 * bt) prog_drop(best), best = c, bt = t, better = 1, miss = 0;
            else prog_drop(c), miss++;
        }
    }
    const double t1 = wall();
    nwc_jt.srch += t1 - t0;
    tune_cached = 0;
    const int win = best->sched;
    prog_drop(best);
    best = lower_build(nr, roots, kinds, targets, bk, key, h, win);
    pool.hold = 0;
    if (!pool.own) pool_close("searched");
    if (verbose) fprintf(stderr, "nwc search: schedule %d of %d candidates, %.3f ms, %.1f s (tuned: %.1f s)\n", win, ncand, bt * 1e3, t1 - t0, wall() - t0);
    nwc_remark("search", 3, nullptr, -1, nullptr, "search", 0, "", "schedule search: schedule %d of %d built and timed, %.3f ms a step, %.1f s searching", win, ncand,
               bt * 1e3, t1 - t0);
    char tp[1400];
    if ((f = nwc_cache_wopen(path, tp, sizeof tp))) fprintf(f, "%d\n", win), nwc_cache_wclose(f, tp, path);
    if (spath && (f = nwc_cache_wopen(spath, tp, sizeof tp))) fprintf(f, "%d\n", win), nwc_cache_wclose(f, tp, spath);
    free(path), free(spath);
    return best;
}

typedef struct { const void *src; nt_dtype dt; float *dst; } tfa;
static void to_float_part(void *c, int64_t a, int64_t e)
{
    const tfa *t = c;
    if (t->dt == NT_F32) {
        memcpy(t->dst + a, (const float *)t->src + a, (size_t)(e - a) * sizeof(float));
        return;
    }
    for (int64_t i = a; i < e; i++) t->dst[i] = t->dt == NT_I32 ? (float)((const int32_t *)t->src)[i] : (float)((const uint8_t *)t->src)[i];
}
/* (on the pool: one thread copied ssl_heads' 1.07 GB of features in 248 ms) */
static void to_float(const void *src, nt_dtype dt, int64_t n, float *dst)
{
    if (rawdst(dst)) {   /* (nt_out_u8: the bytes) */
        memcpy(dst, src, (size_t)n * esize(dt));
        return;
    }
    tfa t = {src, dt, dst};
    if (n < (1 << 20)) to_float_part(&t, 0, n);
    else nwc_pfor(n, 1 << 18, to_float_part, &t);
}
/* a big output (out_big) after the step: pieces down to its pinned buffer, OUT_WIN in flight, each to dst as it lands */
static void download_big(void *src, void *stage, nt_dtype dt, int64_t n, float *dst)
{
    static cudaEvent_t ev[OUT_WIN];
    if (!ev[0])
        for (int i = 0; i < OUT_WIN; i++) ck(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming), "event");
    const size_t es = esize(dt);
    const int64_t per = OUT_PIECE / (int64_t)es, np = (n + per - 1) / per;
    for (int64_t c = 0; c < np + OUT_WIN; c++) {
        if (c >= OUT_WIN) {   /* piece c - OUT_WIN has landed: convert it */
            const int64_t d = c - OUT_WIN, a = d * per, e = a + per < n ? a + per : n;
            ck(cudaEventSynchronize(ev[d % OUT_WIN]), "output download");
            to_float((const char *)stage + a * es, dt, e - a, rawdst(dst) ? (float *)(void *)((char *)dst + a * (int64_t)es) : dst + a);
        }
        if (c < np) {
            const int64_t a = c * per, e = a + per < n ? a + per : n;
            ck(cudaMemcpyAsync((char *)stage + a * es, (const char *)src + a * es, (size_t)(e - a) * es, cudaMemcpyDeviceToHost, gstream),
               "output download");
            ck(cudaEventRecord(ev[c % OUT_WIN], gstream), "event");
        }
    }
}

/* NWC_HOSTTIME=1: where a run's host time goes (summed over runs, printed at exit) */
static struct { int on; double t[10]; long runs; int warm; } ht;
static const char *const htn[10] = {"user code (sample, metrics)", "graph build (nt_*, grad)", "graph key + lookup", "bind + input upload", "enqueue kernels", "wait for device", "output download", "assign + read",
                                     "input prefetch", "wait for step before"};
static void ht_dump(void)
{
    double tot = 0;
    const double n = (double)(ht.runs ? ht.runs : 1);
    for (int i = 0; i < 10; i++) tot += ht.t[i];
    fprintf(stderr, "nwc host time, %ld runs, %.3f ms per step:\n", ht.runs, 1e3 * tot / n);
    for (int i = 0; i < 10; i++) fprintf(stderr, "  %-22s %7.1f us/run %5.1f%%\n", htn[i], 1e6 * ht.t[i] / n, 100 * ht.t[i] / (tot > 0 ? tot : 1));
    if (gdt.n) fprintf(stderr, "  (device time of %ld graph replays: %.1f us each)\n", gdt.n, 1e6 * gdt.sum / (double)gdt.n);
    if (gdt.ng) fprintf(stderr, "  (from one replay's end to the next's start: %.1f us on average, %.1f us at most, over %ld; %.1f us of it to the host's wait returning, %.1f us from there)\n",
                        1e6 * gdt.gap / (double)gdt.ng, 1e6 * gdt.gmax, gdt.ng, 1e6 * gdt.ga / (double)gdt.ng, 1e6 * gdt.gb / (double)gdt.ng);
    if (gdt.noc) fprintf(stderr, "  (the big outputs' device copies after a replay: %.1f us; retire's host work past its wait: %.1f us a run)\n", 1e6 * gdt.oc_s / (double)gdt.noc, 1e6 * gdt.rk_s / (double)(ht.runs ? ht.runs : 1));
}
static int ht_on(void) { return ht.on; }
static double htl;
/* NWC_HOSTTIME, or NWC_PERFLINT (its step remarks: ht_lint, no dump of its own) */
static void ht_start(void)
{
    if (ht.on) return;
    const int dump = getenv("NWC_HOSTTIME") && strcmp(getenv("NWC_HOSTTIME"), "0");
    if (!dump && !nwc_perflint()) return;
    ht.on = 1, htl = wall();
    if (dump && !strcmp(getenv("NWC_HOSTTIME"), "all")) ht.warm = 2;   /* (=all: the first runs too, which build, load and tune) */
    if (dump) atexit(ht_dump);
}
/* the step's host time as remarks: each phase the host spends on its own (not enqueueing or waiting for the device: a profiled
   run launches kernel by kernel, so those two are not the step's), its ms a step */
static void ht_lint(void)
{
    if (!ht.on || !ht.runs) return;
    static const char *const fix[8] = {
        "the loop's own work (sampling, metrics, logging) overlapped with the device: a prefetching loader, metrics read every n steps",
        "the trace built again each step: step replay (docs/internals.md: Step replay) or a frozen program (nt_freeze)",
        "a long graph key hashed each step: step replay",
        "inputs uploaded each step: pinned and prefetched inputs (nt_input_async), a smaller input dtype (u8 / bf16)",
        nullptr, nullptr,
        "fewer or smaller outputs read back each step (losses and metrics every n steps; outputs kept on the device)",
        "outputs assigned and read on the host each step: fewer reads"};
    double tot = 0;
    for (int i = 0; i < 10; i++) tot += ht.t[i];
    const double n = (double)ht.runs;
    for (int i = 0; i < 8; i++) {
        const double ms = 1e3 * ht.t[i] / n;
        if (!fix[i] || ms < 0.05 || ht.t[i] < 0.02 * tot) continue;
        nwc_remark_ms("run", 1, "step-host", ms, fix[i], "%s: %.3f ms a step on the host (%.0f %% of the host's step), the device idle unless it overlaps", htn[i], ms,
                      100 * ht.t[i] / tot);
    }
    if (getenv("NWC_GRAPH") && !strcmp(getenv("NWC_GRAPH"), "0"))
        nwc_remark_ms("run", 1, "step-nograph", 1e3 * ht.t[4] / n, "NWC_GRAPH unset (a step replayed as one CUDA graph)",
                      "NWC_GRAPH=0: each kernel launched on its own, %.3f ms a step enqueueing", 1e3 * ht.t[4] / n);
}
static void htp(int ph)
{
    if (!ht.on) return;
    const double t = wall();
    if (ht.warm) ht.t[ph] += t - htl;
    htl = t;
}

void nwc_ht_step_begin(void)
{
    ht_start();
    htp(0);
}

/* ---- the program-churn guard: a process building program after program for one net whose inputs' shapes keep changing (a
   sampler's box of a new size each step: mega ft2 before 1731114) or whose graph bakes in a per-step value (a constant or a random
   seed: mega aug2's per-crop intensities) compiles each and keeps them all, each with its arena, until it runs out of memory. Past
   NWC_CHURN programs of one structure (nwc_graph_skey: the key without sizes, constants or attributes; default 8, 0: off) it warns
   once, with the shapes, and frees that structure's least recently run programs down to the limit. */
static uint64_t runclock;
static void tab_remove(jprog *p)
{
    size_t i = p->hash & (tabcap - 1);
    while (tab[i] != p) i = (i + 1) & (tabcap - 1);
    tab[i] = nullptr, tabn--;
    for (size_t j = (i + 1) & (tabcap - 1); tab[j]; j = (j + 1) & (tabcap - 1)) {   /* (the rest of the cluster, placed again) */
        jprog *q = tab[j];
        tab[j] = nullptr, tabn--;
        insert(q);
    }
}
static char *shapes_of(int nr, nt_node *const *roots)
{
    nlist L = {0};
    leaves(nr, roots, &L);
    size_t cap = 64, n = 0;
    char *b = malloc(cap);
    if (!b) nwc_fail("out of memory");
    b[0] = 0;
    for (int i = 0; i < L.n; i++) {
        const nt_node *t = L.v[i];
        if (t->op != OP_INPUT) continue;
        if (n + 24 * (size_t)(t->rank + 1) + 4 > cap) {
            cap = 2 * cap + 24 * (size_t)(t->rank + 1);
            if (!(b = realloc(b, cap))) nwc_fail("out of memory");
        }
        n += (size_t)sprintf(b + n, "%s[", n ? " " : "");
        for (int d = 0; d < t->rank; d++) n += (size_t)sprintf(b + n, "%s%lld", d ? "," : "", (long long)t->shape[d]);
        n += (size_t)sprintf(b + n, "]");
    }
    free(L.v);
    return b;
}
static int churn_max(void)
{
    const char *e = getenv("NWC_CHURN");
    const int m = e ? atoi(e) : 8;
    return m < 0 ? 0 : m;
}
static void churn(jprog *p, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int bk)
{
    const int lim = churn_max();
    if (!lim || nwc_freeze_on) return;   /* (a capture being frozen keeps every program it noted) */
    char *sk = nwc_graph_skey(nr, roots, kinds, targets, bk);
    p->shash = fnv(sk);
    free(sk);
    p->ishape = shapes_of(nr, roots);
    int n = 0;
    for (size_t i = 0; i < tabcap; i++) n += tab[i] && tab[i]->shash == p->shash;
    if (n <= lim) return;
    static uint64_t warned[64];
    static int nwarned;
    int seen = 0;
    for (int i = 0; i < nwarned; i++) seen |= warned[i] == p->shash;
    if (!seen) {
        if (nwarned < 64) warned[nwarned++] = p->shash;
        int same = 1;   /* (every one at the newest's input shapes: a constant, a seed or an offset changes, not a size) */
        for (size_t i = 0; i < tabcap; i++)
            if (tab[i] && tab[i]->shash == p->shash && tab[i]->ishape && strcmp(tab[i]->ishape, p->ishape)) same = 0;
        fprintf(stderr, "nwc: warning: %d programs built for one net (NWC_CHURN=%d), each compiled and holding its own memory: %s. Inputs of the "
                        "newest: %s; of the others:",
                n, lim, same ? "the input shapes are the same, so a constant, a random seed or an offset changes from step to step (a value baked "
                               "into the graph: pass it as an input, e.g. a rank-0 nt_input)"
                             : "they differ in sizes (fix the shapes: a fixed box, padded or bucketed sizes)",
                p->ishape);
        int k = 0;
        for (size_t i = 0; i < tabcap; i++)
            if (tab[i] && tab[i] != p && tab[i]->shash == p->shash && k++ < 6) fprintf(stderr, " %s", tab[i]->ishape ? tab[i]->ishape : "?");
        fprintf(stderr, "%s. The least recently run are freed past %d.\n", k > 6 ? " ..." : "", lim);
    }
    retire();   /* (none may be in flight when it goes) */
    while (n > lim) {   /* (p itself is the newest: never the oldest) */
        jprog *o = nullptr;
        for (size_t i = 0; i < tabcap; i++)
            if (tab[i] && tab[i] != p && tab[i]->shash == p->shash && (!o || tab[i]->lastrun < o->lastrun)) o = tab[i];
        tab_remove(o);
        prog_drop(o);
        stats.evicted++, n--;
    }
}

static void exec(jprog *p, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, float *const *dst);
void nwc_jit_run(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, float *const *dst)
{
    const int bk = nwc_backend();
    ht_start();
    htp(1);
    if (ht.on && stats.runs >= 3 && !ht.warm) ht.warm = 1;   /* (the first runs build and tune: not steady state) */
    ht.runs += ht.warm;
    char *key = nwc_graph_key(nr, roots, kinds, targets, bk);
    const uint64_t h = fnv(key);
    jprog *p = lookup(key, h);
    if (!p) {
        retire();   /* (lowering may tune on the device) */
        const double jn0 = nwc_wall();
        p = new_prog(nr, roots, kinds, targets, bk, key, h);
        nwc_jt.newp += nwc_wall() - jn0, nwc_jt.nnewp++;
        insert(p);
        stats.programs++;
        churn(p, nr, roots, kinds, targets, bk);
    }
    p->lastrun = ++runclock;
    free(key);
    htp(2);
    exec(p, nr, roots, kinds, targets, dst);
}

/* prec.c's trials: a program outside the cache (schedule 0, kernel tiles from the tuner's cache, defaults elsewhere), run
   like a step (its assignments too), timed (kernels only), dropped */
jprog *nwc_jit_trial(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets)
{
    return nwc_jit_trial_sched(nr, roots, kinds, targets, 0);
}
/* would the program of these roots fit the device: lowered and planned, nothing built; else, what it needs and what is free, GB */
int nwc_jit_trial_fits(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int sched, double gb[2])
{
    const int64_t room = nwc_vram_room();
    if (room <= 0) return 1;
    char *key = nwc_graph_key(nr, roots, kinds, targets, nwc_backend());
    jprog *p = nwc_lower(nr, roots, kinds, targets, nwc_backend(), key, sched);
    const double need = (double)p->arena_bytes + (double)nwc_persist_bytes();
    free(key), nwc_prog_free(p);
    gb[0] = need / 1e9, gb[1] = (double)room / 1e9;
    return need <= (double)room;
}
int nwc_trial_tune;   /* (the joint search's finalists: built as a step's program is, their kernels tuned) */
jprog *nwc_jit_trial_sched(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int sched)
{
    const int bk = nwc_backend(), tc = tune_cached;
    char *key = nwc_graph_key(nr, roots, kinds, targets, bk);
    tune_cached = !nwc_trial_tune;
    jprog *p = lower_build(nr, roots, kinds, targets, bk, key, fnv(key), sched);
    tune_cached = tc;
    free(key);
    return p;
}
void nwc_jit_exec(jprog *p, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, float *const *dst)
{
    exec(p, nr, roots, kinds, targets, dst);
}
double nwc_jit_time(jprog *p, int nr, nt_node *const *roots)
{
    if (p->backend == BK_GPU) return time_prog(p, nr, roots, 0.2, 0);
    nlist L = {0};
    leaves(nr, roots, &L);
    void **B = calloc((size_t)p->nslot + 1, sizeof *B);
    for (int s = 0, li = 0; s < p->nslot; s++) {
        jslot *q = &p->slot[s];
        if (q->kind == SB_TEMP) { B[s] = (char *)p->arena + q->off; continue; }
        nt_node *t = L.v[li++];
        B[s] = q->kind == SB_PARAM ? (void *)host_copy(t) : q->kind == SB_EXT ? t->xbuf : t->raw;
        if (q->kind == SB_PARAM && q->wr) {   /* (written in place: the timed runs write a copy) */
            void *c = malloc(pbytes(t) ? pbytes(t) : 4);
            if (!c) nwc_fail("out of memory: a timed run's copy of a parameter (%zu bytes)", (size_t)pbytes(t));
            B[s] = memcpy(c, B[s], pbytes(t));
        }
    }
    free(L.v);
    prof_init();
    const int pv = prof;
    prof = 0;
    double best = 1e30;
    for (int r = 0; r < 3; r++) {
        const double a = wall();
        run_cpu(p, B);
        if (wall() - a < best) best = wall() - a;
    }
    prof = pv;
    for (int s = 0; s < p->nslot; s++)
        if (p->slot[s].kind == SB_PARAM && p->slot[s].wr) free(B[s]);
    free(B);
    return best;
}
void nwc_jit_drop(jprog *p) { prog_drop(p); }
float *nwc_param_host(nt_node *p) { return host_copy(p); }
void nwc_param_host_written(nt_node *p) { p->fresh = NWC_F_H; }

/* nt_step_end_async: the step in flight (its kernels launched, not waited for): its outputs, converted from their pinned
   buffers when it is retired (the next step's bind, a parameter copy, nt_sync) */
int nwc_async_req;
static struct { jprog *p; int n; int *ri; float **dst; } pend;
/* an async step's big outputs (out_big; NWC_OUT_OVERLAP, default on): after its kernels each is copied on the device to a buffer
   of its own (oside), and downloaded from there on a copy stream while the next step's kernels run - the next step's bind waits
   for this step's kernels only; the downloads are waited for once the next step is launched (big_retire). Into the caller's
   buffer when it is page-locked (nt_host_alloc), else into the pinned stage and converted then. Winding infer: 1 GB of encoder
   fields a step, 40 ms on the bus */
static struct { jprog *p; int n, cap; int *ri; float **dst; char *conv; cudaEvent_t ev; } bigp;
static cudaStream_t cstream;
static int out_overlap(void)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_OUT_OVERLAP") && !strcmp(getenv("NWC_OUT_OVERLAP"), "0"));
    return on;
}
static void big_retire(void)
{
    if (!bigp.p) return;
    jprog *p = bigp.p;
    bigp.p = nullptr;
    ck(cudaEventSynchronize(bigp.ev), "output download");
    for (int j = 0; j < bigp.n; j++)
        if (bigp.conv[j]) {
            const jslot *q = &p->slot[p->root[bigp.ri[j]].slot];
            to_float(p->ostage[bigp.ri[j]], q->dt, q->numel, bigp.dst[j]);
        }
}
/* the step's kernels done: its small outputs delivered (its big ones are on the bus: big_retire) */
static void retire_k(void)
{
    if (!pend.p) return;
    jprog *p = pend.p;
    pend.p = nullptr;
    ck(cudaStreamSynchronize(gstream), "kernels");
    const double rk0 = ht_on() ? nwc_wall() : 0;
    gdt_take();
    for (int j = 0; j < pend.n; j++) {
        const jslot *q = &p->slot[p->root[pend.ri[j]].slot];
        to_float(p->ostage[pend.ri[j]], q->dt, q->numel, pend.dst[j]);
    }
    rawhold = 0;
    for (int i = 0; i < nraw; i++)
        if (raws[i].held) raws[i].held = 0, nwc_raw_free(raws[i].p), i = -1;   /* (nwc_raw_free may reorder raws) */
    if (rk0 > 0) gdt.rk_s += nwc_wall() - rk0;
}
static void retire(void) { retire_k(), big_retire(); }
void nt_sync(void) { retire(); }
/* after an async step's launch: its big outputs to their device copies (gstream), then down on the copy stream */
static void big_launch(jprog *p, void **B, float *const *dst)
{
    big_retire();   /* (the step before's: its downloads read the device copies and fill the stage) */
    if (!cstream) ck(cudaStreamCreateWithFlags(&cstream, cudaStreamNonBlocking), "stream"), ck(cudaEventCreateWithFlags(&bigp.ev, cudaEventDisableTiming), "event");
    if (!p->oside) p->oside = calloc((size_t)p->nroot, sizeof *p->oside);
    bigp.n = 0;
    for (int i = 0; i < p->nroot; i++) {
        const jroot *r = &p->root[i];
        if (r->kind || !out_big(p, r)) continue;
        const jslot *q = &p->slot[r->slot];
        const size_t bytes = (size_t)q->numel * esize(q->dt);
        if (!p->oside[i]) ck(cudaMalloc(&p->oside[i], bytes), "output copy alloc");
        ck(cudaMemcpyAsync(p->oside[i], B[r->slot], bytes, cudaMemcpyDeviceToDevice, gstream), "output copy");
        if (bigp.n == bigp.cap) {
            bigp.cap = 2 * bigp.cap + 8;
            bigp.ri = realloc(bigp.ri, sizeof *bigp.ri * (size_t)bigp.cap), bigp.dst = realloc(bigp.dst, sizeof *bigp.dst * (size_t)bigp.cap);
            bigp.conv = realloc(bigp.conv, (size_t)bigp.cap);
        }
        bigp.ri[bigp.n] = i, bigp.dst[bigp.n] = dst[i], bigp.conv[bigp.n++] = !((q->dt == NT_F32 || rawdst(dst[i])) && host_pinned(dst[i], bytes));
    }
    if (bigp.n && gdt.pend && gdt.e[4]) ck(cudaEventRecord(gdt.e[4], gstream), "event"), gdt.oc = 1;   /* (NWC_HOSTTIME) */
    if (!bigp.n) return;
    cudaEvent_t e;
    ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
    ck(cudaEventRecord(e, gstream), "event");
    ck(cudaStreamWaitEvent(cstream, e, 0), "event");
    cudaEventDestroy(e);   /* (destroyed once its work completes) */
    for (int j = 0; j < bigp.n; j++) {
        const int i = bigp.ri[j];
        const jslot *q = &p->slot[p->root[i].slot];
        const size_t bytes = (size_t)q->numel * esize(q->dt);
        ck(cudaMemcpyAsync(bigp.conv[j] ? p->ostage[i] : (void *)bigp.dst[j], p->oside[i], bytes, cudaMemcpyDeviceToHost, cstream), "output download");
    }
    ck(cudaEventRecord(bigp.ev, cstream), "event");
    bigp.p = p;
}

/* a step's big inputs while a step is in flight (NWC_IN_OVERLAP, default on): each uploaded on an input stream to a device buffer
   of its own (iside) as the step before still runs, then copied into the arena on the device once that step is done (bind). Before,
   a step's bind waited for the step before (the arena is shared), then uploaded its inputs with the GPU idle: N2I's 128x448x512 f32
   tiles, 117 MB a tile, ~50 ms of 370 (vast jobs 844/845, 5060 Ti) */
enum { IN_BIG = 1 << 20 };
static cudaStream_t istream;
static cudaEvent_t iev_done, iev_free;   /* (the uploads done; the step before's arena copies done with the device buffers) */
static int ipend;                        /* (exec's inputs are in their device buffers, iside) */
static int in_overlap(void)   /* 0: off; -k: the k-th copy and those after it refused, as by a full device (tests) */
{
    const char *e = getenv("NWC_IN_OVERLAP");
    return e && *e ? atoi(e) : 1;
}
/* ... without a second copy: under a plan that moves maps to host memory (the card is full, and such a step is launched kernel by
   kernel, not as a graph) the next step's inputs go up into a part of the arena that no kernel from number tailk on touches,
   while those run: the end of a backward pass holds little of what its peak does. tail_at: the earliest such kernel, by each
   slot's last toucher (kernels, transfers; a root and an input's own place: to the end and into the next step's start), and the
   room's offset. Only where those kernels' floors (they take 1.5 - 3 times those) are at least the copies'
   time at the link's measured speed. Another program run between two of p's steps uses the same arena: the inputs then go up with
   the device idle, and after three such misses p has second copies as before. NWC_IN_TAIL=0: never, 2: whatever the time (tests) */
int nwc_in_tail_n;   /* (tests: the steps whose inputs went up so) */
typedef struct { size_t a, b; } span;
static int by_a(const void *x, const void *y) { const span *p = x, *q = y; return (p->a > q->a) - (p->a < q->a); }
static size_t tail_gap(const jprog *p, const int *last, int k, span *S)   /* the largest gap's start among what lives from k on; its size in S[0].b */
{
    int n = 0;
    for (int s = 0; s < p->nslot; s++) {
        const size_t z = (p->slot[s].kind == SB_TEMP || p->slot[s].kind == SB_INPUT) ? nwc_slot_bytes(&p->slot[s]) : 0;
        if (z && last[s] >= k) S[n++] = (span){p->slot[s].off, p->slot[s].off + z};
    }
    qsort(S, (size_t)n, sizeof *S, by_a);
    size_t at = 0, best = 0, bz = 0;
    for (int i = 0; i <= n; i++) {
        const size_t lo = (at + 255) & ~(size_t)255, hi = i < n ? S[i].a : p->arena_bytes;
        if (hi > lo && hi - lo > bz) bz = hi - lo, best = lo;
        if (i < n && S[i].b > at) at = S[i].b;
    }
    S[0].b = bz;
    return best;
}
static size_t in_bytes(const jprog *p, int s)   /* a big input's room, 0: not one */
{
    const size_t b = p->slot[s].kind == SB_INPUT ? (size_t)p->slot[s].numel * esize(p->slot[s].dt) : 0;
    return b >= IN_BIG ? (b + 255) & ~(size_t)255 : 0;
}
static void tail_find(jprog *p)
{
    const char *e = getenv("NWC_IN_TAIL");
    p->tail = -1;
    if (!p->nxf || graph_xfer() || p->nrep >= 1 || p->nk < 2 || in_overlap() != 1 || (e && !strcmp(e, "0"))) return;
    for (int j = 0; j < p->nxf; j++)
        if (p->xf[j].join >= 0) return;   /* (copies beside the kernels: not in their order) */
    size_t need = 0;
    for (int s = 0; s < p->nslot; s++) need += in_bytes(p, s);
    if (!need || need > p->arena_bytes) return;
    int *last = malloc(((size_t)p->nslot + 1) * sizeof *last), sl[256];
    span *S = malloc(((size_t)p->nslot + 2) * sizeof *S);
    for (int s = 0; s < p->nslot; s++) last[s] = p->slot[s].kind == SB_INPUT ? p->nk : -1;
    for (int i = 0; i < p->nk; i++) {
        const int m = nwc_kslots(p, &p->k[i], sl);
        for (int j = 0; j < m + p->k[i].nst; j++) {
            const int s = j < m ? sl[j] : p->k[i].sts[j - m];
            if (last[s] < i) last[s] = i;
        }
    }
    for (int j = 0; j < p->nxf; j++)
        if (last[p->xf[j].slot] < p->xf[j].at) last[p->xf[j].slot] = p->xf[j].at;
    for (int i = 0; i < p->nroot; i++) last[p->root[i].slot] = p->nk;
    int lo = 1, hi = p->nk;   /* (fewer live the later: the earliest kernel with room) */
    while (lo < hi) {
        const int k = lo + (hi - lo) / 2;
        tail_gap(p, last, k, S);
        if (S[0].b >= need) hi = k;
        else lo = k + 1;
    }
    double t = 0;
    for (int i = lo; i < p->nk; i++) t += nwc_kern_rated(&p->k[i]);
    const double bw = nwc_pcie_bw(), up = (double)need / (pcie_meas > 0 ? pcie_meas : bw);
    const size_t at = tail_gap(p, last, lo, S);
    if (lo < p->nk && S[0].b >= need && (t >= up || (e && !strcmp(e, "2")))) p->tail = 1, p->tailk = lo, p->tailo = at;
    if (getenv("NWC_PLAN_VERBOSE") && strcmp(getenv("NWC_PLAN_VERBOSE"), "0"))
        fprintf(stderr, "nwc plan: the next step's inputs (%.2f GB, %.0f ms up) %s: room from kernel %d of %d on, %.0f ms of kernels at least\n", (double)need / 1e9,
                up * 1e3, p->tail > 0 ? "into the arena beside the step's last kernels" : "into second copies", lo, p->nk, t * 1e3);
    free(last), free(S);
}
static void inputs_prefetch(jprog *p, const nlist *L)   /* (L: the graph's leaves, in the slots' order) */
{
    ipend = 0;
    const int ov = in_overlap();
    if (!pend.p || p->nrep >= 1 || !ov) return;
    int big = 0, nc = 0;
    for (int s = 0; s < p->nslot; s++) big |= p->slot[s].kind == SB_INPUT && (size_t)p->slot[s].numel * esize(p->slot[s].dt) >= IN_BIG;
    if (!big) return;
    size_t to = p->tailo;
    if (p->tail > 0 && pend.p != p) {
        if (++p->tailmiss < 3) return;
        p->tail = -1;
    }
    if (!istream) {
        ck(cudaStreamCreateWithFlags(&istream, cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&iev_done, cudaEventDisableTiming), "event"), ck(cudaEventCreateWithFlags(&iev_free, cudaEventDisableTiming), "event");
        ck(cudaEventRecord(iev_free, gstream), "event"), ck(cudaEventRecord(iev_done, istream), "event");
    }
    if (!p->iside) p->iside = calloc((size_t)p->nslot, sizeof *p->iside);
    if (!p->istage) p->istage = calloc((size_t)p->nslot, sizeof *p->istage);
    ck(cudaStreamWaitEvent(istream, iev_free, 0), "event");
    ck(cudaEventSynchronize(iev_done), "input upload");   /* (the stages free: the uploads before done) */
    if (p->tail > 0) ck(cudaStreamWaitEvent(istream, iev_tail, 0), "event"), nwc_in_tail_n++;
    int li = 0;
    for (int s = 0; s < p->nslot; s++) {
        const jslot *q = &p->slot[s];
        if (q->kind == SB_TEMP) continue;
        const nt_node *t = L->v[li++];
        const size_t bytes = (size_t)q->numel * esize(q->dt);
        if (q->kind != SB_INPUT || bytes < IN_BIG) continue;
        nc++;
        if (p->tail > 0) p->iside[s] = (char *)p->arena + to, to += in_bytes(p, s);   /* (only an address: unset again once copied, exec) */
        else if (!p->iside[s]) {   /* (no room for a second copy: this input goes up after the step in flight, as without the overlap, and none is asked for again) */
            if (p->ifull) continue;
            if ((ov < 0 && nc >= -ov) || cudaMalloc(&p->iside[s], bytes)) {
                p->iside[s] = nullptr, p->ifull = 1;
                fprintf(stderr, "nwc: no room for a second copy of a %.0f MB input: uploaded with the device idle\n", (double)bytes / 1e6);
                continue;
            }
        }
        const void *src = t->raw;
        if (!host_pinned(t->raw, bytes)) {   /* (through a page-locked stage: the driver's copy from pageable memory waits for the device) */
            if (!p->istage[s]) {
                if (cudaMallocHost(&p->istage[s], bytes)) nwc_refused("the host copy of an input");
                nwc_hstage[0] += bytes;
            }
            memcpy(p->istage[s], t->raw, bytes), src = p->istage[s];
        }
        ck(cudaMemcpyAsync(p->iside[s], src, bytes, cudaMemcpyHostToDevice, istream), "input upload");
    }
    ck(cudaEventRecord(iev_done, istream), "event");
    ipend = 1;
}

static void exec(jprog *p, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, float *const *dst)
{
    const int bk = p->backend;
    for (int i = 0; i < nr && bk == BK_GPU; i++)
        if (p->root[i].kind == 1) {
            nwc_pver++;   /* (its assignments change parameters: kernels of parameters alone, konst_find) */
            break;
        }
    nlist L = {0};
    leaves(nr, roots, &L);   /* (a walk over the graph: here, not after the wait with the device idle) */
    if (bk == BK_GPU && !p->tail) tail_find(p);
    if (bk == BK_GPU) inputs_prefetch(p, &L), htp(8);   /* (before the step in flight is waited for) */
    if (bk == BK_GPU) retire_k(), htp(9);   /* (a step in flight's big outputs: after this one is launched, big_launch) */
    if (bk == BK_GPU && gdt.prev && gdt.e[3]) ck(cudaEventRecord(gdt.e[3], gstream), "event"), gdt.r = 1;   /* (NWC_HOSTTIME's gap split) */
    (void)kinds;
    stats.runs++;
    if (p->nrep >= 1) {   /* data parallel replicas (dp.c), or all-reduces over the nodes */
        big_retire();
        free(L.v);
        nwc_dp_run(p, nr, roots, kinds, targets, dst);
        htp(7);
        return;
    }
    /* bind */
    if (nwc_freeze_on) nwc_freeze_note(p, L.v, L.n, nr, roots, kinds, targets);
    if (nwc_freeze_on && nwc_freeze_dry) {
        for (int i = 0; i < nr; i++)
            if (p->root[i].kind == 0 && dst[i] && !rawdst(dst[i])) memset(dst[i], 0, (size_t)p->slot[p->root[i].slot].numel * sizeof(float));
        free(L.v);
        return;
    }
    void **B = calloc((size_t)p->nslot, sizeof *B);
    if (bk == BK_GPU && !gstream) ck(cudaStreamCreate(&gstream), "stream");
    int li = 0;
    if (bk == BK_GPU && !p->konst) konst_find(p);
    for (int s = 0; s < p->nslot; s++) {
        jslot *q = &p->slot[s];
        if (q->kind == SB_TEMP) { B[s] = p->kon && p->koff[s] >= 0 ? (char *)p->kbuf + p->koff[s] : (char *)p->arena + q->off; continue; }
        if (li >= L.n) nwc_fail("jit: the graph has fewer leaves than its program");
        nt_node *t = L.v[li++];
        if (q->kind == SB_PARAM) B[s] = bk == BK_GPU ? dev_copy(t) : (void *)host_copy(t);
        else if (q->kind == SB_EXT) {
            if (t->xdev != (bk == BK_GPU)) nwc_fail("jit: a tensor realised on another backend");
            B[s] = t->xbuf;
        } else if (bk == BK_GPU) {
            B[s] = (char *)p->arena + q->off;
            if (ipend && p->iside && p->iside[s]) {
                if (ipend == 1) ck(cudaStreamWaitEvent(gstream, iev_done, 0), "event"), ipend = 2;
                ck(cudaMemcpyAsync(B[s], p->iside[s], (size_t)q->numel * esize(q->dt), cudaMemcpyDeviceToDevice, gstream), "input copy");
            } else ck(cudaMemcpyAsync(B[s], t->raw, (size_t)q->numel * esize(q->dt), cudaMemcpyHostToDevice, gstream), "input upload");
        } else B[s] = t->raw;
    }
    free(L.v);
    for (int s = 0; p->tail > 0 && p->iside && s < p->nslot; s++) p->iside[s] = nullptr;
    if (ipend) ck(cudaEventRecord(iev_free, gstream), "event"), ipend = 0;
    if (bk == BK_GPU) {
        void **dstp = calloc((size_t)nr, sizeof *dstp);
        if (!p->ostage) p->ostage = calloc((size_t)nr, sizeof *p->ostage);
        for (int i = 0; i < nr; i++) {
            const jroot *r = &p->root[i];
            const jslot *q = &p->slot[r->slot];
            if (r->kind == 0 && !p->ostage[i]) {
                const size_t bytes = (size_t)q->numel * esize(q->dt);
                if (cudaMallocHost(&p->ostage[i], bytes ? bytes : 4)) nwc_refused("the host copy of an output");
                nwc_hstage[1] += bytes ? bytes : 4;
            } else if (r->kind == 1) {
                void *d = dev_copy(targets[i]);
                dstp[i] = d != B[r->slot] ? d : nullptr;
            }
        }
        int async = nwc_async_req && graphs_on() && !prof;
        for (int i = 0; i < nr; i++) async &= p->root[i].kind == 1 || (p->root[i].kind == 0 && (!out_big(p, &p->root[i]) || out_overlap()));
        if (!async) big_retire();
        htp(3);
        run_gpu(p, B, roots, targets, dstp, async);
        free(dstp);
        if (async) {   /* the outputs at retire(); the assignments' values are on the device in stream order */
            big_launch(p, B, dst);
            pend.p = p, pend.n = 0;
            pend.ri = realloc(pend.ri, sizeof *pend.ri * (size_t)(nr + 1)), pend.dst = realloc(pend.dst, sizeof *pend.dst * (size_t)(nr + 1));
            for (int i = 0; i < nr; i++)
                if (p->root[i].kind == 0) {
                    if (!out_big(p, &p->root[i])) pend.ri[pend.n] = i, pend.dst[pend.n++] = dst[i];   /* (big ones: bigp) */
                } else targets[i]->fresh = NWC_F_D;
            rawhold = 1;
            free(B);
            htp(7);
            return;
        }
    } else {
        htp(3);
        run_cpu(p, B);
    }
    /* outputs and reads first (they may read parameters the assignments change), then the assignments */
    for (int i = 0; i < nr; i++) {
        const jroot *r = &p->root[i];
        const jslot *q = &p->slot[r->slot];
        const size_t bytes = (size_t)q->numel * esize(q->dt);
        if (r->kind == 0 && bk == BK_GPU && out_big(p, r) && (q->dt == NT_F32 || rawdst(dst[i])) && host_pinned(dst[i], bytes)) {   /* (nt_host_alloc) */
            ck(cudaMemcpyAsync(dst[i], B[r->slot], bytes, cudaMemcpyDeviceToHost, gstream), "output download");
            ck(cudaStreamSynchronize(gstream), "output download");
        } else if (r->kind == 0 && bk == BK_GPU && out_big(p, r)) download_big(B[r->slot], p->ostage[i], q->dt, q->numel, dst[i]);
        else if (r->kind == 0) to_float(bk == BK_GPU ? p->ostage[i] : B[r->slot], q->dt, q->numel, dst[i]);
        else if (r->kind == 2 && bk != BK_GPU) {
            nt_node *t = roots[i];
            if (t->xbuf) continue;
            t->xbuf = malloc(bytes ? bytes : 1);
            memcpy(t->xbuf, B[r->slot], bytes);
            t->xdev = 0;
        }
    }
    htp(6);
    for (int i = 0; i < nr; i++) {
        const jroot *r = &p->root[i];
        if (r->kind != 1) continue;
        nt_node *t = targets[i];
        if (bk != BK_GPU) {
            void *dstp = host_copy(t);
            if (dstp != B[r->slot]) memcpy(dstp, B[r->slot], pbytes(t));
        }
        t->fresh = bk == BK_GPU ? NWC_F_D : NWC_F_H;
    }
    free(B);
    htp(7);
}
