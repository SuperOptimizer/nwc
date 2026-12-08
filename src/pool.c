/* The CPU thread pool: nwc_pfor splits [0, n) into chunks that the workers and the caller take in turn. */
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>
#ifdef NWC_FROZEN
#include "rt.h"
#else
#include "jit.h"
#endif

static int nthr;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t go = PTHREAD_COND_INITIALIZER, done = PTHREAD_COND_INITIALIZER;
static uint64_t gen;
static int busy;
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
    uint64_t seen = 0;
    pthread_mutex_lock(&mu);
    for (;;) {
        while (gen == seen) pthread_cond_wait(&go, &mu);
        seen = gen;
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
    pthread_mutex_lock(&mu);
    job.fn = fn, job.ctx = ctx, job.n = n, job.chunk = chunk;
    atomic_store(&job.next, 0);
    busy = T - 1;
    gen++;
    pthread_cond_broadcast(&go);
    pthread_mutex_unlock(&mu);
    work();
    pthread_mutex_lock(&mu);
    while (busy) pthread_cond_wait(&done, &mu);
    pthread_mutex_unlock(&mu);
}
