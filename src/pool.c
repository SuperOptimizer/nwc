/* The CPU thread pool: nwc_pfor splits [0, n) into chunks that the workers and the caller take in turn. */
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef NWC_FROZEN
#include "rt.h"
#else
#include "jit.h"
#endif

static int nthr;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t go = PTHREAD_COND_INITIALIZER, done = PTHREAD_COND_INITIALIZER;
static int busy, tokens;   /* (a job's workers: woken, and yet to finish; tokens: woken, yet to start) */
static struct {
    void (*fn)(void *, int64_t, int64_t);
    void *ctx;
    int64_t n, chunk;
    _Atomic int64_t next;
} job;

int nwc_threads(void)
{
    if (nthr) return nthr;
    const char *e = getenv("NWC_THREADS");
    int n = e ? atoi(e) : 0;
    if (n <= 0) {
        cpu_set_t s;
        n = sched_getaffinity(0, sizeof s, &s) ? (int)sysconf(_SC_NPROCESSORS_ONLN) : CPU_COUNT(&s);
        /* a container's CPU quota (cgroup v2 cpu.max "quota period"): more threads than it allows get throttled for the
           rest of each period (a RunPod pod: 384 CPUs, a quota of 40; a 256-thread copy stalled ~80 ms a period) */
        FILE *f = fopen("/sys/fs/cgroup/cpu.max", "r");
        long long q = 0, per = 0;
        if (f) {
            if (fscanf(f, "%lld %lld", &q, &per) == 2 && q > 0 && per > 0 && (q + per - 1) / per < n) n = (int)((q + per - 1) / per);
            fclose(f);
        }
    }
    return nthr = n < 1 ? 1 : n > 256 ? 256 : n;
}

static void work(void)
{
    for (;;) {
        const int64_t lo = atomic_fetch_add(&job.next, job.chunk);
        if (lo >= job.n) return;
        job.fn(job.ctx, lo, lo + job.chunk < job.n ? lo + job.chunk : job.n);
    }
}

static void *worker(void *arg)
{
    (void)arg;
    pthread_mutex_lock(&mu);
    for (;;) {
        while (!tokens) pthread_cond_wait(&go, &mu);
        tokens--;
        pthread_mutex_unlock(&mu);
        work();
        pthread_mutex_lock(&mu);
        if (--busy == 0) pthread_cond_signal(&done);
    }
    return nullptr;
}

void nwc_pfor(int64_t n, int64_t grain, void (*fn)(void *, int64_t, int64_t), void *ctx)
{
    static int started;
    const int T = nwc_threads();
    if (n <= 0) return;
    if (T == 1 || n <= grain) { fn(ctx, 0, n); return; }
    if (!started) {
        for (int i = 1; i < T; i++) {
            pthread_t t;
            if (pthread_create(&t, nullptr, worker, nullptr)) nwc_fail("cannot start a pool thread");
            pthread_detach(t);
        }
        started = 1;
    }
    int64_t chunk = n / (4 * (int64_t)T);
    if (chunk < grain) chunk = grain;
    if (chunk < 1) chunk = 1;
    /* as many workers as there are chunks beside the caller's, not every thread: a small net's step on the CPU is
       hundreds of jobs of a few chunks each, and waking all 31 workers for each (futex calls, the lock) was most of
       train_spirals' 16 s */
    const int64_t nc = (n + chunk - 1) / chunk;
    const int k = nc - 1 < T - 1 ? (int)(nc - 1) : T - 1;
    pthread_mutex_lock(&mu);
    job.fn = fn, job.ctx = ctx, job.n = n, job.chunk = chunk;
    atomic_store(&job.next, 0);
    busy = tokens = k;
    if (k == T - 1) pthread_cond_broadcast(&go);
    else
        for (int i = 0; i < k; i++) pthread_cond_signal(&go);
    pthread_mutex_unlock(&mu);
    work();
    pthread_mutex_lock(&mu);
    while (busy) pthread_cond_wait(&done, &mu);
    pthread_mutex_unlock(&mu);
}

/* memcpy on the pool for large copies (an input of a step: dino_train's 3.2 GB target took 0.4 s on one thread) */
typedef struct { char *d; const char *s; } cpy;
static void copy_part(void *c, int64_t a, int64_t e)
{
    const cpy *x = c;
    memcpy(x->d + a, x->s + a, (size_t)(e - a));
}
void nwc_copy(void *dst, const void *src, size_t n)
{
    if (n < (64u << 20)) {
        memcpy(dst, src, n);
        return;
    }
    cpy c = {dst, src};
    nwc_pfor((int64_t)n, 8 << 20, copy_part, &c);
}
