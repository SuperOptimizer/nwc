/* Data parallel training over replicas (NWC_DEVICES=n, nt_set_devices): the step is built at the batch of one replica
   (nt_input_split gives each replica its rows of the global batch); nt_grad wraps each parameter's gradient in an all-reduce
   (OP_ALLREDUCE, the mean over the replicas), which lowers to a copy kernel placed right after the gradient's last kernel.
   The program runs once per replica, each on its own stream, arena, inputs, copies of the parameters and offload state.
   On the GPU (one node) the gradients are all-reduced by buckets, each replica's kernels launched by a thread of its own (mt_*
   below); NWC_DP_ALGO=ring (and the multi-node path) reduces each gradient at its copy kernel by a ring (reduce-scatter, then
   all-gather, of n chunks: copies and an add kernel on a communication stream per replica, from this thread). Copies go peer to
   peer where the devices allow it, else staged through pinned host memory, while the replicas' streams go on with the
   backward pass; a replica's stream waits for a reduction only before the first kernel reading it (the optimiser). Every
   replica then takes the same optimiser step on the same reduced bytes, so their parameters stay equal. Replica r runs on
   device r mod the device count (NWC_DP_SAMEDEV=1: all on device 0, as with one GPU), peer access enabled between devices
   where cudaDeviceCanAccessPeer says so (NWC_DP_P2P=0: staged anyway). No CUDA graph replay: each replica's kernels are
   launched one by one. Outputs are the mean over the replicas (the loss of the global batch); nt_param_get reads replica 0.
   The CPU backend runs the replicas one after the other, kernel by kernel, and averages in place. On the GPU the programs share
   their arenas as one-replica programs do (jit.c's shared arena, NWC_MEM_SHARE): replica 0 jit.c's, replica r > 0 a pool of
   dp.c's on its device, grown to the largest program's; a program run after one grew re-points its bucket tables. */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <mcuda.h>
#include "jit.h"
#include "nwc_asked.h"

enum { MAXREP = 8 };

static void ck(cudaError_t e, const char *what)
{
    if (e == cudaErrorMemoryAllocation) nwc_refused(what);
    if (e) nwc_fail("data parallel: %s: CUDA error %d (%s)", what, (int)e, cudaGetErrorString(e));
}
static size_t esize(nt_dtype dt) { return dt == NT_U8 ? 1 : (int)dt == ST_BF16 ? 2 : 4; }

static int nrep_set = -1;
void nt_set_devices(int n)
{
    if (n < 1 || n > MAXREP) nwc_fail("nt_set_devices(%d): 1 to %d replicas", n, MAXREP);
    if (nwc_cur.open) nwc_fail("nt_set_devices inside a step");
    nrep_set = n;
}
int nt_devices(void)
{
    if (nrep_set < 0) {
        const char *e = getenv("NWC_DEVICES");
        nrep_set = e ? atoi(e) : 1;
        if (nrep_set < 1 || nrep_set > MAXREP) nwc_fail("NWC_DEVICES=%s: 1 to %d", e, MAXREP);
    }
    return nwc_backend() == BK_REF ? 1 : nrep_set;
}

nt nwc_allreduce(nt g)
{
    const int n = nt_devices();
    if (n <= 1 && !nwc_net_sync) return g;   /* (multi-node sync: all-reduced over the nodes even with one replica) */
    nt_node *t = nwc_node(OP_ALLREDUCE, g->dt, g->rank, g->shape, 1, &g);
    t->a[0] = n;
    return t;
}

nt nt_allreduce(nt x) { return nwc_allreduce(x); }   /* (one replica: x, unless multi-node) */

nt nt_input_split(nt_dtype dt, int rank, const int64_t *shape, const void *data)
{
    const int n = nt_devices();
    if (rank < 1 || shape[0] % n) nwc_fail("nt_input_split: a batch of %lld over %d replicas", rank ? (long long)shape[0] : 0LL, n);
    int64_t s[NT_MAXDIM];
    memcpy(s, shape, (size_t)rank * sizeof *s);
    s[0] /= n;
    nt_node *t = nwc_node(OP_INPUT, dt, rank, s, 0, nullptr);
    const size_t bytes = (size_t)nwc_numel(t) * esize(dt) * (size_t)n;
    t->raw = nwc_raw_alloc(bytes);
    memcpy(t->raw, data, bytes);
    if (n > 1) t->a[0] = n;   /* raw holds every replica's rows, replica r's at r / n of it */
    return t;
}

/* ---- the replicas' copies of a parameter ---- */
typedef struct { int bk, dev[MAXREP]; void *b[MAXREP]; } repbuf;
void nwc_dp_free_node(nt_node *t)
{
    repbuf *q = t->rep;
    if (!q) return;
    for (int r = 1; r < MAXREP; r++)
        if (q->b[r]) {
            if (q->bk == BK_GPU) cudaSetDevice(q->dev[r]), cudaFree(q->b[r]), cudaSetDevice(0);
            else free(q->b[r]);
        }
    free(q), t->rep = nullptr;
}

/* ---- a program's replicas ---- */
typedef struct dpst_ {
    int N, multi;              /* replicas; more than one device */
    int dev[MAXREP];
    void *arena[MAXREP];       /* [0]: the program's own */
    void **ost[MAXREP];        /* GPU: per root, a pinned copy of an output */
    float *recv[MAXREP];       /* GPU: a chunk of a peer's gradient */
    int nar, *ar;              /* the all-reduce kernels */
    int *wst, *wls;            /* per kernel (and nk: the tail), the all-reduces (by number) whose results it is the first to read */
    cudaEvent_t *done;         /* [nar][N]: replica r's copy of all-reduce a is complete */
    char direct[MAXREP][MAXREP];   /* GPU: replicas r and o copy straight between their buffers (one device, or peer access) */
    int t0;                    /* NWC_DP_PROFILE: the all-reduce's start */
    int staged;                /* every copy between replicas staged through the host (NWC_DP_P2P=0, nwc_dp_staged) */
    float *stage[MAXREP];      /* GPU, without peer access: r's sends, staged through pinned host memory */
    /* multi-node (nwc_net_sync): each all-reduce's result, after the replicas', goes to the network (mnode.c) */
    int net;
    int64_t *aoff;             /* all-reduce a's floats in hbuf */
    float *hbuf;               /* GPU: pinned, the gradients downloaded for the network and its results */
    cudaEvent_t *hev;          /* GPU: all-reduce a's download done */
    /* the bucketed all-reduce on host threads (GPU, one node; dp_mt): */
    int mt;
    int hst;                   /* the buckets staged through host memory (no peer access between some two replicas) */
    struct dpmt { struct dpst_ *d; int r; } arg[MAXREP];
    int nb;                    /* buckets */
    struct dpbk *bk;
    int *bst, *bls;            /* per kernel (and nk), the buckets whose results it is the first to read */
    int *blast;                /* per kernel, the bucket it completes (-1: none) */
    int64_t chunk;             /* floats: the largest chunk of a bucket (its n / N rounded up) */
    float *pk[MAXREP];         /* device: the packed bucket */
    float *rv[MAXREP];         /* device: N - 1 chunks received for the reduce-scatter */
    float *hb[MAXREP];         /* pinned host: replica r's bucket, staged (no peer access) */
    int bf;                    /* staged buckets sent as bf16 (NWC_DP_BF16=1): half the bytes through host memory */
    unsigned short *hv[MAXREP];   /* device, bf: replica r's bucket in bf16 */
    cudaEvent_t *bev;          /* [nb][5][N]: ready (its gradients done on the compute stream), up, reduced, gathered, done */
    pthread_t th[MAXREP];
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int gen, quit, fin, ndone, ready[MAXREP];
    jxstate xs[MAXREP];        /* host offload (the plan's transfers): replicas 1.. (replica 0's is the program's own) */
    void ***B;                 /* the step's buffers, per replica (for the threads) */
    const jprog *p;
    int tp;
} dpst;
struct dpbk {
    int a0, a1;                /* its all-reduces */
    int64_t n;                 /* floats */
    int packed;                /* more than one: packed into pk (else reduced in place) */
    long long *tab[MAXREP];    /* device, packed: per member {address, offset, floats} */
};

/* NWC_DP_PROFILE=1: on replica 0, the device time of a step, the time its communication stream spends in all-reduces (the
   waits for the other replicas included) and the time its compute stream stalls waiting for them (the part not overlapped
   with the backward pass), averaged over the steps after the third, printed at exit */
static int dprof = -1;
static struct { int runs, steps, nrep, ndev, direct; double dev, ar, stall, mb; } dps;
static cudaEvent_t tev[4096];
static int ntev;
static struct { int a, b, what; } tpair[2048];   /* what: 0 the step, 1 an all-reduce, 2 a stall */
static int ntp;

static cudaStream_t rs[MAXREP], cs[MAXREP];   /* per replica: compute and communication streams */
static struct { cudaEvent_t *e; int n, cap; } evp[MAXREP];   /* per device: events for this step */
static struct __mcuda_module *armod;
static int curdev;

static void dp_report(void)
{
    if (dps.steps < 1) return;
    const double n = dps.steps;
    fprintf(stderr, "nwc dp: %d replicas on %d device%s (%s), %d steps: device %.3f ms a step, all-reduce %.2f MB in %.3f ms "
            "(communication stream), compute stalled %.3f ms for it (%.0f%% overlapped)\n", dps.nrep, dps.ndev, dps.ndev > 1 ? "s" : "",
            dps.ndev < 2 ? "one device" : dps.direct ? "peer access" : "staged through host memory", dps.steps, dps.dev / n, dps.mb / n,
            dps.ar / n, dps.stall / n, dps.ar > 0 ? 100.0 * (1 - dps.stall / dps.ar) : 0.0);
}
static int tmark_(cudaStream_t s);
static pthread_mutex_t tmu = PTHREAD_MUTEX_INITIALIZER;   /* (tmark, tspan: the comm thread and replica 0's) */
static int tmark(cudaStream_t s)   /* a timing event (device 0's streams) */
{
    pthread_mutex_lock(&tmu);
    const int r = tmark_(s);
    pthread_mutex_unlock(&tmu);
    return r;
}
static int tmark_(cudaStream_t s)
{
    if (ntev == (int)(sizeof tev / sizeof *tev)) return -1;
    if (!tev[ntev]) ck(cudaEventCreate(&tev[ntev]), "event");
    ck(cudaEventRecord(tev[ntev], s), "record");
    return ntev++;
}
static void tspan(int a, int b, int what)
{
    pthread_mutex_lock(&tmu);
    if (a >= 0 && b >= 0 && ntp < (int)(sizeof tpair / sizeof *tpair)) tpair[ntp].a = a, tpair[ntp].b = b, tpair[ntp++].what = what;
    pthread_mutex_unlock(&tmu);
}

static void setdev(const dpst *d, int dev)
{
    if (d->multi && dev != curdev) ck(cudaSetDevice(dev), "set device"), curdev = dev;
}
static cudaEvent_t ev_get(const dpst *d, int dev)
{
    if (evp[dev].n == evp[dev].cap) {
        evp[dev].e = realloc(evp[dev].e, (size_t)(evp[dev].cap = evp[dev].cap * 2 + 64) * sizeof *evp[dev].e);
        for (int i = evp[dev].n; i < evp[dev].cap; i++) {
            setdev(d, dev);
            ck(cudaEventCreateWithFlags(&evp[dev].e[i], cudaEventDisableTiming), "event");
        }
    }
    return evp[dev].e[evp[dev].n++];
}

/* NWC_DP_P2P=0: every copy between replicas through pinned host memory, even where the devices could copy directly or are
   one device (tests the staged path on one GPU) */
static int staged_set = -1;
void nwc_dp_staged(int on) { staged_set = on; }   /* (tests; -1: NWC_DP_P2P) */
static int staged_mode(void)
{
    if (staged_set >= 0) return staged_set;
    const char *e = getenv("NWC_DP_P2P");
    return e && !strcmp(e, "0");
}

static jxstate *xs_of(dpst *d, jprog *p, int r) { return r ? &d->xs[r] : &p->xs; }
static int mt_on(void);
static void mt_init(dpst *d, const jprog *p);
static void mt_tabs(dpst *d, const jprog *p, int alloc);
/* replicas 1.. of the GPU programs: one arena each, shared (programs run one after another, each step synchronised at its end) */
static struct { void *ptr[MAXREP]; size_t bytes; int dev[MAXREP], users; } rpool;
static int rshare(const jprog *p) { return p->backend == BK_GPU && nwc_arena_share(); }
static void rpool_get(dpst *d, const jprog *p)
{
    if (p->arena_bytes > rpool.bytes) {
        for (int r = 1; r < MAXREP; r++)
            if (rpool.ptr[r]) setdev(d, rpool.dev[r]), ck(cudaDeviceSynchronize(), "arena grow"), cudaFree(rpool.ptr[r]), rpool.ptr[r] = nullptr;
        rpool.bytes = p->arena_bytes;
    }
    for (int r = 1; r < d->N; r++) {
        if (!rpool.ptr[r] && rpool.bytes) setdev(d, d->dev[r]), rpool.dev[r] = d->dev[r], ck(cudaMalloc(&rpool.ptr[r], rpool.bytes), "replica arena");
        if (rpool.dev[r] != d->dev[r]) nwc_fail("data parallel: replica %d on device %d and %d", r, rpool.dev[r], d->dev[r]);
        d->arena[r] = rpool.ptr[r];
    }
    setdev(d, 0);
}
/* the arenas moved (a later program grew a shared one): the step's buffers are made afresh each run, only the bucket tables keep them */
static void arena_follow(dpst *d, jprog *p)
{
    int moved = d->arena[0] != p->arena;
    d->arena[0] = p->arena;
    for (int r = 1; r < d->N && rshare(p); r++) moved |= d->arena[r] != rpool.ptr[r], d->arena[r] = rpool.ptr[r];
    if (moved && d->mt) mt_tabs(d, p, 0);
}
static void mt_free(dpst *d);
static dpst *dp_init(jprog *p)
{
    dpst *d = calloc(1, sizeof *d);
    d->staged = staged_mode();
    const int N = d->N = p->nrep, gpu = p->backend == BK_GPU;
    if (N > MAXREP) nwc_fail("%d replicas: at most %d", N, MAXREP);
    int nd = 1;
    if (gpu && (cudaGetDeviceCount(&nd) || nd < 1)) nd = 1;
    if (getenv("NWC_DP_SAMEDEV") && strcmp(getenv("NWC_DP_SAMEDEV"), "0")) nd = 1;
    for (int r = 0; r < N; r++) d->dev[r] = r % nd;
    d->multi = nd > 1 && N > 1;
    for (int i = 0; i < p->nk; i++) d->nar += p->k[i].ar != 0;
    d->ar = malloc((size_t)(d->nar + 1) * sizeof *d->ar);
    d->wst = calloc((size_t)p->nk + 3, sizeof *d->wst), d->wls = malloc((size_t)(d->nar + 1) * sizeof *d->wls);
    int *first = malloc((size_t)(d->nar + 1) * sizeof *first), a = 0;
    size_t chunk = 0;
    for (int i = 0; i < p->nk; i++) {
        if (!p->k[i].ar) continue;
        const int s = p->k[i].out;
        d->ar[a] = i, first[a] = p->nk;
        for (int j = i + 1; j < p->nk && first[a] == p->nk; j++) {
            int sl[256];
            const int m = nwc_kslots(p, &p->k[j], sl);
            for (int k = 0; k < m; k++)
                if (sl[k] == s) first[a] = j;
        }
        const size_t c = (size_t)(p->slot[s].numel + N - 1) / (size_t)N;
        if (c > chunk) chunk = c;
        a++;
    }
    for (a = 0; a < d->nar; a++) d->wst[first[a] + 1]++;
    for (int i = 0; i <= p->nk; i++) d->wst[i + 1] += d->wst[i];
    int *fill = calloc((size_t)p->nk + 2, sizeof *fill);
    for (a = 0; a < d->nar; a++) d->wls[d->wst[first[a]] + fill[first[a]]++] = a;
    free(fill), free(first);
    d->arena[0] = p->arena;
    for (int r = 0; r < N; r++) {
        if (gpu) {
            setdev(d, d->dev[r]);
            if (!rs[r]) ck(cudaStreamCreateWithFlags(&rs[r], cudaStreamNonBlocking), "stream"), ck(cudaStreamCreateWithFlags(&cs[r], cudaStreamNonBlocking), "stream");
            if (r && p->arena_bytes && !rshare(p)) ck(cudaMalloc(&d->arena[r], p->arena_bytes), "replica arena");
            if (chunk) ck(cudaMalloc((void **)&d->recv[r], chunk * sizeof(float)), "receive buffer");
            d->ost[r] = calloc((size_t)p->nroot + 1, sizeof **d->ost);
            for (int i = 0; i < p->nroot; i++)
                if (p->root[i].kind == 0) {
                    const jslot *q = &p->slot[p->root[i].slot];
                    ck(cudaMallocHost(&d->ost[r][i], (size_t)q->numel * esize(q->dt) + 4), "output buffer");
                }
            for (int o = 0; o < N; o++) {   /* peer access between the replicas' devices, where there is any */
                int can = d->dev[o] == d->dev[r] && !d->staged;
                if (!can && !d->staged && d->dev[o] != d->dev[r] && !cudaDeviceCanAccessPeer(&can, d->dev[r], d->dev[o]) && can) {
                    const cudaError_t e = cudaDeviceEnablePeerAccess(d->dev[o], 0);
                    if (e && e != cudaErrorPeerAccessAlreadyEnabled) can = 0;
                }
                cudaGetLastError();
                d->direct[r][o] = (char)can;
            }
        } else if (r && p->arena_bytes && !(d->arena[r] = malloc(p->arena_bytes))) nwc_fail("out of memory (replica arena)");
    }
    if (rshare(p)) rpool_get(d, p), rpool.users++;
    int all = 1;
    for (int r = 0; r < N && gpu; r++)   /* (both directions) */
        for (int o = 0; o < N; o++) {
            d->direct[r][o] = d->direct[r][o] && d->direct[o][r], all &= d->direct[r][o];
            if (!d->direct[r][o] && !d->stage[r] && chunk) {
                setdev(d, d->dev[r]);
                ck(cudaHostAlloc((void **)&d->stage[r], chunk * sizeof(float), cudaHostAllocPortable), "staging buffer");
            }
        }
    setdev(d, 0);
    if (dprof < 0) dprof = getenv("NWC_DP_PROFILE") && strcmp(getenv("NWC_DP_PROFILE"), "0");
    if (gpu && dprof) {
        if (!dps.nrep) atexit(dp_report);
        dps.nrep = N, dps.ndev = nd < N ? nd : N, dps.direct = all;
    }
    if (gpu) d->done = calloc((size_t)(d->nar + 1) * (size_t)N, sizeof *d->done);
    d->net = nwc_net_sync && d->nar;
    if (d->net) {
        d->aoff = calloc((size_t)d->nar + 1, sizeof *d->aoff);
        for (a = 0; a < d->nar; a++) d->aoff[a + 1] = d->aoff[a] + p->slot[p->k[d->ar[a]].out].numel;
        if (gpu) {
            ck(cudaMallocHost((void **)&d->hbuf, (size_t)d->aoff[d->nar] * sizeof(float) + 4), "network buffer");
            d->hev = calloc((size_t)d->nar + 1, sizeof *d->hev);
            for (a = 0; a < d->nar; a++) ck(cudaEventCreateWithFlags(&d->hev[a], cudaEventDisableTiming), "event");
        }
    }
    if (gpu && d->nar && !armod) {
        static const char src[] =
            "extern \"C\" __global__ void __launch_bounds__(256) nwc_ar_add(float *d, const float *s, long long n, float sc) {\n"
            "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)\n"
            "        d[i] = (d[i] + s[i]) * sc;\n"
            "}\n"
            /* (the reduce-scatter's sum of chunk r: the N replicas' values in replica order, r's own in d, the others' N - 1 in s at a
               stride; times sc) */
            "extern \"C\" __global__ void __launch_bounds__(256) nwc_ar_sum(float *d, const float *s, long long n, long long st, int N, int r, float sc) {\n"
            "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {\n"
            "        float a = 0.0f;\n"
            "        for (int k = 0; k < N; k++) a += k == r ? d[i] : s[(k < r ? k : k - 1) * st + i];\n"
            "        d[i] = a * sc;\n"
            "    }\n"
            "}\n"
            /* (a bucket's gradients into its packed buffer (u 0) or back (u 1): member blockIdx.y, {address, offset, floats}) */
            /* (bf16: f32 to bf16, rounded to nearest even; back; chunk r's sum of its own f32 and the others' bf16, kept as f32 and as bf16) */
            "__device__ unsigned short nwc_ar_bf(float x) { unsigned u = __float_as_uint(x); return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }\n"
            "extern \"C\" __global__ void __launch_bounds__(256) nwc_ar_tobf(unsigned short *d, const float *s, long long n) {\n"
            "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) d[i] = nwc_ar_bf(s[i]);\n"
            "}\n"
            "extern \"C\" __global__ void __launch_bounds__(256) nwc_ar_frombf(float *d, const unsigned short *s, long long n) {\n"
            "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) d[i] = __uint_as_float((unsigned)s[i] << 16);\n"
            "}\n"
            "extern \"C\" __global__ void __launch_bounds__(256) nwc_ar_sumbf(float *d, const unsigned short *s, long long n, long long st, int N, int r, float sc, unsigned short *o) {\n"
            "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {\n"
            "        float a = 0.0f;\n"
            "        for (int k = 0; k < N; k++) a += k == r ? d[i] : __uint_as_float((unsigned)s[(k < r ? k : k - 1) * st + i] << 16);\n"
            "        d[i] = a * sc, o[i] = nwc_ar_bf(a * sc);\n"
            "    }\n"
            "}\n"
            "extern \"C\" __global__ void __launch_bounds__(256) nwc_ar_pack(float *b, const long long *t, int u) {\n"
            "    float *g = (float *)t[3 * blockIdx.y], *q = b + t[3 * blockIdx.y + 1];\n"
            "    const long long n = t[3 * blockIdx.y + 2];\n"
            "    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)\n"
            "        if (u) g[i] = q[i]; else q[i] = g[i];\n"
            "}\n";
        char *s = strdup(src);
        armod = nwc_cu_module(s);
        free(s);
    }
    if (gpu && N > 1 && d->nar && !d->net && mt_on()) mt_init(d, p);
    return d;
}

void nwc_dp_free_prog(jprog *p)
{
    dpst *d = p->dp;
    if (!d) return;
    if (d->mt) mt_free(d);
    for (int r = 1; r < d->N; r++)
        if (d->xs[r].xhost || d->xs[r].xev) setdev(d, d->dev[r]), nwc_plan_xstate_free(p, &d->xs[r]);
    for (int r = 0; r < d->N; r++) {
        if (p->backend == BK_GPU) {
            setdev(d, d->dev[r]);
            if (r && d->arena[r] && !rshare(p)) cudaFree(d->arena[r]);
            if (d->recv[r]) cudaFree(d->recv[r]);
            if (d->stage[r]) cudaFreeHost(d->stage[r]);
            for (int i = 0; d->ost[r] && i < p->nroot; i++)
                if (d->ost[r][i]) cudaFreeHost(d->ost[r][i]);
            free(d->ost[r]);
        } else if (r) free(d->arena[r]);
    }
    setdev(d, 0);
    if (rshare(p) && !--rpool.users) {
        for (int r = 1; r < MAXREP; r++)
            if (rpool.ptr[r]) setdev(d, rpool.dev[r]), cudaFree(rpool.ptr[r]), rpool.ptr[r] = nullptr;
        rpool.bytes = 0;
        setdev(d, 0);
    }
    if (d->hbuf) cudaFreeHost(d->hbuf);
    for (int a = 0; d->hev && a < d->nar; a++) cudaEventDestroy(d->hev[a]);
    free(d->aoff), free(d->hev);
    free(d->ar), free(d->wst), free(d->wls), free(d->done), free(d);
    p->dp = nullptr;
}

/* the replica's copy of a parameter (replica 0: the backend's own); copied from replica 0's when stale */
static void *rep_of(const dpst *d, nt_node *t, int r, int bk, int fill)
{
    void *b0 = bk == BK_GPU ? nwc_dev_copy(t) : (void *)nwc_host_copy(t);
    if (!r) return b0;
    repbuf *q = t->rep;
    if (q && q->bk != bk) nwc_dp_free_node(t), q = nullptr;
    if (!q) q = t->rep = calloc(1, sizeof *q), q->bk = bk, t->fresh &= ~NWC_F_R;
    const size_t bytes = nwc_param_bytes(t);
    if (q->b[r] && q->dev[r] != d->dev[r]) {
        cudaSetDevice(q->dev[r]), cudaFree(q->b[r]), cudaSetDevice(curdev), q->b[r] = nullptr;
    }
    if (!q->b[r]) {
        if (bk == BK_GPU) setdev(d, d->dev[r]), ck(cudaMalloc(&q->b[r], bytes + 4), "replica parameter"), setdev(d, 0);
        else if (!(q->b[r] = malloc(bytes + 4))) nwc_fail("out of memory: a replica's copy of a parameter (%zu bytes)", bytes + 4);
        q->dev[r] = d->dev[r];
        t->fresh &= ~NWC_F_R;
    }
    if (fill && !(t->fresh & NWC_F_R)) {   /* every replica from replica 0 */
        for (int o = 1; o < d->N; o++) {
            if (!q->b[o]) rep_of(d, t, o, bk, 0);
            if (bk == BK_GPU) ck(cudaMemcpyPeer(q->b[o], d->dev[o], b0, 0, bytes), "parameter to a replica");
            else memcpy(q->b[o], b0, bytes);
        }
        t->fresh |= NWC_F_R;
    }
    return q->b[r];
}
void nwc_dp_replica_get(nt_node *t, int r, float *dst)   /* (tests) */
{
    const repbuf *q = t->rep;
    const size_t bytes = nwc_param_bytes(t);
    if (!r || !q || !q->b[r]) {
        memcpy(dst, nwc_host_copy(t), bytes);
        return;
    }
    if (q->bk == BK_GPU) cudaSetDevice(q->dev[r]), ck(cudaMemcpy(dst, q->b[r], bytes, cudaMemcpyDeviceToHost), "replica download"), cudaSetDevice(0);
    else memcpy(dst, q->b[r], bytes);
}

/* ---- the all-reduce of one buffer over the replicas (GPU): a ring of N chunks ----
   Stage st of the reduce-scatter: replica r sends chunk r - st to r + 1, which adds it to its own (the last stage scales by
   1 / N: the mean); after N - 1 stages replica r holds chunk r + 1 reduced, and the all-gather passes the reduced chunks on
   around the ring in N - 1 more. Each stage starts when every replica's communication stream has finished the last. A send
   is a peer copy on the receiver's stream where the devices allow it (or are one), else the sender's stream copies the
   chunk to pinned host memory and the receiver's copies it in after that (each stage's sends are enqueued before its
   receives, so the replicas' copies out run together). */
static void ar_gpu(dpst *d, const jprog *p, int a, void **const *B)
{
    const int N = d->N, s = p->k[d->ar[a]].out;
    const int64_t n = p->slot[s].numel;
    for (int r = 0; r < N; r++) {   /* the communication stream after the replica's copy kernel */
        setdev(d, d->dev[r]);
        cudaEvent_t e = ev_get(d, d->dev[r]);
        ck(cudaEventRecord(e, rs[r]), "record"), ck(cudaStreamWaitEvent(cs[r], e, 0), "wait");
    }
    if (dprof) setdev(d, d->dev[0]), d->t0 = tmark(cs[0]);
    for (int ph = 0; ph < 2; ph++)   /* reduce-scatter, then all-gather */
        for (int st = 0; st < N - 1; st++) {
            cudaEvent_t eb[MAXREP], es[MAXREP];   /* each stage after every replica's last */
            for (int r = 0; r < N; r++) setdev(d, d->dev[r]), eb[r] = ev_get(d, d->dev[r]), ck(cudaEventRecord(eb[r], cs[r]), "record");
            for (int r = 0; r < N; r++) {
                setdev(d, d->dev[r]);
                for (int o = 0; o < N; o++)
                    if (o != r) ck(cudaStreamWaitEvent(cs[r], eb[o], 0), "wait");
            }
            int64_t lo[MAXREP], hi[MAXREP];
            for (int r = 0; r < N; r++) {   /* r sends chunk c to the next replica: first the staged copies out */
                const int to = (r + 1) % N, c = ph ? (r + 1 - st + 2 * N) % N : (r - st + 2 * N) % N;
                lo[r] = n * c / N, hi[r] = n * (c + 1) / N;
                if (hi[r] <= lo[r] || d->direct[r][to]) continue;
                setdev(d, d->dev[r]);
                ck(cudaMemcpyAsync(d->stage[r], (float *)B[r][s] + lo[r], (size_t)(hi[r] - lo[r]) * sizeof(float), cudaMemcpyDeviceToHost, cs[r]), "staged send");
                es[r] = ev_get(d, d->dev[r]);
                ck(cudaEventRecord(es[r], cs[r]), "record");
            }
            for (int r = 0; r < N; r++) {
                const int to = (r + 1) % N;
                if (hi[r] <= lo[r]) continue;
                const size_t bytes = (size_t)(hi[r] - lo[r]) * sizeof(float);
                float *src = (float *)B[r][s] + lo[r], *dst = (float *)B[to][s] + lo[r], *into = ph ? dst : d->recv[to];
                setdev(d, d->dev[to]);
                if (d->direct[r][to]) ck(cudaMemcpyPeerAsync(into, d->dev[to], src, d->dev[r], bytes, cs[to]), "peer copy");
                else ck(cudaStreamWaitEvent(cs[to], es[r], 0), "wait"), ck(cudaMemcpyAsync(into, d->stage[r], bytes, cudaMemcpyHostToDevice, cs[to]), "staged receive");
                if (ph) continue;
                long long m = hi[r] - lo[r];
                float sc = st == N - 2 ? 1.0f / (float)N : 1.0f;
                void *args[4] = {&dst, &d->recv[to], &m, &sc};
                const long long g = (m + 255) / 256;
                const unsigned grid[3] = {(unsigned)(g < 1 ? 1 : g > 4096 ? 4096 : g), 1, 1}, block[3] = {256, 1, 1};
                const int e = __mcuda_launch(armod, "nwc_ar_add", grid, block, 0, cs[to], args);
                if (e) nwc_fail("data parallel: all-reduce add: CUDA error %d", e);
            }
        }
    cudaEvent_t ef[MAXREP];   /* done when every replica is (its buffer is read by the others to the end) */
    for (int r = 0; r < N; r++) setdev(d, d->dev[r]), ef[r] = ev_get(d, d->dev[r]), ck(cudaEventRecord(ef[r], cs[r]), "record");
    for (int r = 0; r < N; r++) {
        setdev(d, d->dev[r]);
        for (int o = 0; o < N; o++)
            if (o != r) ck(cudaStreamWaitEvent(cs[r], ef[o], 0), "wait");
        cudaEvent_t e = d->done[a * N + r] = ev_get(d, d->dev[r]);
        ck(cudaEventRecord(e, cs[r]), "record");
    }
    if (dprof) setdev(d, d->dev[0]), tspan(d->t0, tmark(cs[0]), 1), dps.mb += (double)n * 4e-6 * (dps.runs >= 3);
}


/* ---- the bucketed all-reduce, on a host thread per replica (GPU, one node: NWC_DP_ALGO unset or "bucket") ----
   The all-reduced gradients, in the order their copy kernels run, are grouped into buckets of up to NWC_DP_BUCKET_MB (32) MB:
   a bucket closes before a gradient whose copy kernel comes at or after the first reader of one already in it, and a gradient
   that is not a float arena buffer, or as large as a bucket, is a bucket of its own (reduced in place; the others are packed
   into a buffer of the replica's). Replica r's host thread launches its kernels and, after the last copy kernel of a bucket,
   records the bucket "ready" on its compute stream; the caller's thread (the communication thread) takes the buckets in order,
   once every replica has it ready, and enqueues its all-reduce on the replicas' communication streams:
     pack (or nothing) -> staged: the bucket down to the replica's pinned host buffer -> "up";
     reduce-scatter: replica r pulls chunk r of every other replica's bucket (from its host buffer, or its device buffer by peer
       access) and sums the N in replica order, times 1 / N; staged: its reduced chunk back to its host buffer -> "reduced";
     all-gather: r pulls every other chunk o from replica o -> "gathered"; once every replica has gathered (nobody reads its
       buffers any more), unpack -> "done".
   Each phase waits only for the other replicas' events of the phase before (3 (N - 1) waits a replica and bucket, against the
   ring's 2 (N - 1) stages of N^2), and the communication thread never holds up a kernel launch. A replica's thread waits for
   "done" before the first kernel that reads a bucket's gradients. The replicas get the same bytes: each chunk is summed once,
   by its owner. GeForce cards have no peer access at all (RTX 5090: cudaDeviceCanAccessPeer 0, error 217 on enabling it), so
   the host-staged path is the usual one. */
enum { EV_READY, EV_UP, EV_RS, EV_AG, EV_DONE, NEV };
static int mt_on(void)
{
    const char *e = getenv("NWC_DP_ALGO");
    return !e || !strcmp(e, "bucket");
}
static cudaEvent_t *bev(dpst *d, int b, int k, int r) { return &d->bev[((size_t)b * NEV + (size_t)k) * (size_t)d->N + (size_t)r]; }
static void *mt_worker(void *arg);
/* NWC_DP_BF16=1: a staged all-reduce sends bf16 (rounded to nearest even) and sums in f32; every replica ends with the same
   bf16-rounded mean, its own chunk's included, so their parameters stay equal */
static int bf_on(void) { return getenv("NWC_DP_BF16") && strcmp(getenv("NWC_DP_BF16"), "0"); }
static void mt_init(dpst *d, const jprog *p)
{
    const int N = d->N;
    const char *e = getenv("NWC_DP_BUCKET_MB");
    const int64_t cap = (int64_t)((e && atof(e) > 0 ? atof(e) : 32.0) * 1048576.0 / 4.0);
    /* each all-reduce's first reader (p->nk: none) */
    int *first = malloc((size_t)(d->nar + 1) * sizeof *first);
    for (int a = 0; a < d->nar; a++) {
        const int s = p->k[d->ar[a]].out;
        first[a] = p->nk;
        for (int j = d->ar[a] + 1; j < p->nk && first[a] == p->nk; j++) {
            int sl[256];
            const int m = nwc_kslots(p, &p->k[j], sl);
            for (int k = 0; k < m; k++)
                if (sl[k] == s) first[a] = j;
        }
    }
    d->bk = calloc((size_t)d->nar + 1, sizeof *d->bk);
    int nb = 0, bfirst = 0;
    for (int a = 0; a < d->nar; a++) {
        const jslot *q = &p->slot[p->k[d->ar[a]].out];
        const int alone = q->kind != SB_TEMP || q->dt != NT_F32 || q->numel >= cap;
        struct dpbk *c = nb ? &d->bk[nb - 1] : nullptr;
        if (!c || alone || c->n + q->numel > cap || bfirst <= d->ar[a]) {   /* (bfirst -1 after a gradient alone) */
            c = &d->bk[nb++];
            c->a0 = a, c->a1 = a, c->n = 0, bfirst = p->nk + 1;
        }
        c->a1 = a + 1, c->n += q->numel;
        if (first[a] < bfirst) bfirst = first[a];
        if (alone) bfirst = -1;   /* (nothing joins it) */
    }
    d->nb = nb;
    d->bst = calloc((size_t)p->nk + 3, sizeof *d->bst), d->bls = malloc((size_t)(nb + 1) * sizeof *d->bls);
    d->blast = malloc(((size_t)p->nk + 1) * sizeof *d->blast);
    for (int i = 0; i <= p->nk; i++) d->blast[i] = -1;
    int *bf = malloc((size_t)(nb + 1) * sizeof *bf);
    int64_t maxn = 0, maxp = 0;
    for (int b = 0; b < nb; b++) {
        struct dpbk *c = &d->bk[b];
        c->packed = c->a1 - c->a0 > 1;
        bf[b] = p->nk;
        for (int a = c->a0; a < c->a1; a++)
            if (first[a] < bf[b]) bf[b] = first[a];
        d->blast[d->ar[c->a1 - 1]] = b;
        if (c->n > maxn) maxn = c->n;
        if (c->packed && c->n > maxp) maxp = c->n;
        d->bst[bf[b] + 1]++;
    }
    for (int i = 0; i <= p->nk; i++) d->bst[i + 1] += d->bst[i];
    int *fill = calloc((size_t)p->nk + 2, sizeof *fill);
    for (int b = 0; b < nb; b++) d->bls[d->bst[bf[b]] + fill[bf[b]]++] = b;   /* (in bucket order: the done events come in that order) */
    free(fill), free(bf), free(first);
    d->chunk = (maxn + N - 1) / N;
    int all = 1;
    for (int r = 0; r < N; r++)
        for (int o = 0; o < N; o++) all &= d->direct[r][o];
    if (d->staged) all = 0;
    d->bev = calloc((size_t)nb * NEV * (size_t)N, sizeof *d->bev);
    for (int r = 0; r < N; r++) {
        setdev(d, d->dev[r]);
        if (maxp) ck(cudaMalloc((void **)&d->pk[r], (size_t)maxp * sizeof(float)), "bucket buffer");
        if (d->chunk) ck(cudaMalloc((void **)&d->rv[r], (size_t)(N - 1) * (size_t)d->chunk * sizeof(float)), "receive buffer");
        if (!all) ck(cudaHostAlloc((void **)&d->hb[r], (size_t)maxn * sizeof(float) + 4, cudaHostAllocPortable), "staging buffer");
        if (!all && bf_on()) ck(cudaMalloc((void **)&d->hv[r], (size_t)maxn * 2 + 4), "bf16 bucket");
        for (int b = 0; b < nb; b++)
            for (int k = 0; k < NEV; k++) ck(cudaEventCreateWithFlags(bev(d, b, k, r), cudaEventDisableTiming), "event");
    }
    mt_tabs(d, p, 1);
    d->hst = !all;
    d->bf = !all && bf_on();
    if (dprof) dps.direct = all;
    pthread_mutex_init(&d->mu, nullptr), pthread_cond_init(&d->cv, nullptr);
    d->mt = 1;
    for (int r = 0; r < N; r++) {
        d->arg[r].d = d, d->arg[r].r = r;
        if (pthread_create(&d->th[r], nullptr, mt_worker, &d->arg[r])) nwc_fail("data parallel: a replica's thread");
    }
    if (getenv("NWC_DP_VERBOSE")) {
        fprintf(stderr, "nwc dp: %d all-reduces in %d buckets (largest %.1f MB), %s\n", d->nar, nb, (double)maxn * 4e-6, all ? "peer to peer" : "staged through host memory");
    }
}
/* each packed bucket's table on each replica: its gradients' addresses in the replica's arena (alloc: made, else rewritten) */
static void mt_tabs(dpst *d, const jprog *p, int alloc)
{
    for (int r = 0; r < d->N; r++) {
        setdev(d, d->dev[r]);
        for (int b = 0; b < d->nb; b++) {
            struct dpbk *c = &d->bk[b];
            if (!c->packed) continue;
            const int m = c->a1 - c->a0;
            long long *t = malloc((size_t)m * 3 * sizeof *t), off = 0;
            for (int a = c->a0; a < c->a1; a++) {
                const jslot *q = &p->slot[p->k[d->ar[a]].out];
                const int j = a - c->a0;
                t[3 * j] = (long long)(size_t)((char *)d->arena[r] + q->off), t[3 * j + 1] = off, t[3 * j + 2] = q->numel;
                off += q->numel;
            }
            if (alloc) ck(cudaMalloc((void **)&c->tab[r], (size_t)m * 3 * sizeof *t), "bucket table");
            ck(cudaMemcpy(c->tab[r], t, (size_t)m * 3 * sizeof *t, cudaMemcpyHostToDevice), "bucket table");
            free(t);
        }
    }
    setdev(d, 0);
}
static void mt_free(dpst *d)
{
    pthread_mutex_lock(&d->mu);
    d->quit = 1;
    pthread_cond_broadcast(&d->cv);
    pthread_mutex_unlock(&d->mu);
    for (int r = 0; r < d->N; r++) pthread_join(d->th[r], nullptr);
    for (int r = 0; r < d->N; r++) {
        setdev(d, d->dev[r]);
        if (d->pk[r]) cudaFree(d->pk[r]);
        if (d->rv[r]) cudaFree(d->rv[r]);
        if (d->hb[r]) cudaFreeHost(d->hb[r]);
        if (d->hv[r]) cudaFree(d->hv[r]), d->hv[r] = nullptr;
        for (int b = 0; b < d->nb; b++) {
            for (int k = 0; k < NEV; k++) cudaEventDestroy(*bev(d, b, k, r));
            if (d->bk[b].tab[r]) cudaFree(d->bk[b].tab[r]);
        }
    }
    setdev(d, 0);
    free(d->bk), free(d->bst), free(d->bls), free(d->blast), free(d->bev);
    pthread_mutex_destroy(&d->mu), pthread_cond_destroy(&d->cv);
    d->mt = 0;
}
static void launch_k(const char *name, int64_t n, unsigned gy, cudaStream_t s, void **args)
{
    const long long g = (n + 255) / 256;
    const unsigned grid[3] = {(unsigned)(g < 1 ? 1 : g > 2048 ? 2048 : g), gy, 1}, block[3] = {256, 1, 1};
    const int e = __mcuda_launch(armod, name, grid, block, 0, s, args);
    if (e) nwc_fail("data parallel: %s: CUDA error %d", name, e);
}
/* replica r's thread: per step (d->gen), its kernels on its compute stream */
static void *mt_worker(void *arg)
{
    dpst *d = ((struct dpmt *)arg)->d;
    const int r = ((struct dpmt *)arg)->r;
    ck(cudaSetDevice(d->dev[r]), "set device");
    int gen = 0;
    for (;;) {
        pthread_mutex_lock(&d->mu);
        while (!d->quit && d->gen == gen) pthread_cond_wait(&d->cv, &d->mu);
        const int quit = d->quit;
        gen = d->gen;
        pthread_mutex_unlock(&d->mu);
        if (quit) return nullptr;
        const jprog *p = d->p;
        void **B = d->B[r];
        for (int i = 0; i <= p->nk; i++) {
            if (d->bst[i] < d->bst[i + 1]) {
                const int need = d->bls[d->bst[i + 1] - 1] + 1;   /* (the last of them: the buckets are done in order) */
                pthread_mutex_lock(&d->mu);
                while (d->ndone < need) pthread_cond_wait(&d->cv, &d->mu);
                pthread_mutex_unlock(&d->mu);
                const int tw = d->tp && !r ? tmark(rs[0]) : -1;
                for (int w = d->bst[i]; w < d->bst[i + 1]; w++) ck(cudaStreamWaitEvent(rs[r], *bev(d, d->bls[w], EV_DONE, r), 0), "wait");
                if (tw >= 0) tspan(tw, tmark(rs[0]), 2);
            }
            if (p->nxf) nwc_plan_xfer_on((jprog *)p, i, B, rs[r], xs_of(d, (jprog *)p, r));   /* (its offloads: the replica's own host memory) */
            if (i == p->nk) break;
            nwc_gpu_launch((jprog *)p, i, B, rs[r]);
            const int b = d->blast[i];
            if (b >= 0) {
                ck(cudaEventRecord(*bev(d, b, EV_READY, r), rs[r]), "record");
                pthread_mutex_lock(&d->mu);
                d->ready[r] = b + 1;
                pthread_cond_broadcast(&d->cv);
                pthread_mutex_unlock(&d->mu);
            }
        }
        pthread_mutex_lock(&d->mu);
        d->fin++;
        pthread_cond_broadcast(&d->cv);
        pthread_mutex_unlock(&d->mu);
    }
}
/* mt_bucket staged in bf16 (d->bf): the same steps, the host copies half the bytes; f32 converted on the device */
static void mt_bucket_bf(dpst *d, int b, int64_t n, float **buf, const int64_t *lo)
{
    const int N = d->N;
    struct dpbk *c = &d->bk[b];
    unsigned short *hb[MAXREP];
    for (int r = 0; r < N; r++) hb[r] = (unsigned short *)d->hb[r];
    int t0 = -1;
    for (int r = 0; r < N; r++) {
        setdev(d, d->dev[r]);
        ck(cudaStreamWaitEvent(cs[r], *bev(d, b, EV_READY, r), 0), "wait");
        if (!r && d->tp) t0 = tmark(cs[0]);
        if (c->packed) {
            int u = 0;
            void *args[3] = {&buf[r], &c->tab[r], &u};
            launch_k("nwc_ar_pack", n / (c->a1 - c->a0) + 1, (unsigned)(c->a1 - c->a0), cs[r], args);
        }
        long long nn = n;
        void *ta[3] = {&d->hv[r], &buf[r], &nn};
        launch_k("nwc_ar_tobf", n, 1, cs[r], ta);
        if (lo[r]) ck(cudaMemcpyAsync(hb[r], d->hv[r], (size_t)lo[r] * 2, cudaMemcpyDeviceToHost, cs[r]), "staged send");
        if (lo[r + 1] < n) ck(cudaMemcpyAsync(hb[r] + lo[r + 1], d->hv[r] + lo[r + 1], (size_t)(n - lo[r + 1]) * 2, cudaMemcpyDeviceToHost, cs[r]), "staged send");
        ck(cudaEventRecord(*bev(d, b, EV_UP, r), cs[r]), "record");
    }
    for (int r = 0; r < N; r++) {   /* reduce-scatter: r sums chunk r (the others' bf16 into rv, at a stride of chunk) */
        setdev(d, d->dev[r]);
        const int64_t m = lo[r + 1] - lo[r];
        unsigned short *rv = (unsigned short *)d->rv[r];
        for (int o = 0, k = 0; o < N; o++) {
            if (o == r) continue;
            ck(cudaStreamWaitEvent(cs[r], *bev(d, b, EV_UP, o), 0), "wait");
            unsigned short *into = rv + (size_t)k++ * (size_t)d->chunk;
            if (m) ck(cudaMemcpyAsync(into, hb[o] + lo[r], (size_t)m * 2, cudaMemcpyHostToDevice, cs[r]), "staged receive");
        }
        if (m) {
            float *dst = buf[r] + lo[r], sc = 1.0f / (float)N;
            unsigned short *ob = d->hv[r] + lo[r];
            long long mm = m, sst = d->chunk;
            int nn = N, rr = r;
            void *args[8] = {&dst, &rv, &mm, &sst, &nn, &rr, &sc, &ob};
            launch_k("nwc_ar_sumbf", m, 1, cs[r], args);
            ck(cudaMemcpyAsync(hb[r] + lo[r], ob, (size_t)m * 2, cudaMemcpyDeviceToHost, cs[r]), "staged send");
        }
        ck(cudaEventRecord(*bev(d, b, EV_RS, r), cs[r]), "record");
    }
    for (int r = 0; r < N; r++) {   /* all-gather into r's bf16 copy, then all of it (its own chunk's bf16 too) back to f32 */
        setdev(d, d->dev[r]);
        for (int o = 0; o < N; o++) {
            if (o == r) continue;
            ck(cudaStreamWaitEvent(cs[r], *bev(d, b, EV_RS, o), 0), "wait");
            const int64_t m = lo[o + 1] - lo[o];
            if (m) ck(cudaMemcpyAsync(d->hv[r] + lo[o], hb[o] + lo[o], (size_t)m * 2, cudaMemcpyHostToDevice, cs[r]), "staged receive");
        }
        long long nn = n;
        void *fa[3] = {&buf[r], &d->hv[r], &nn};
        launch_k("nwc_ar_frombf", n, 1, cs[r], fa);
        ck(cudaEventRecord(*bev(d, b, EV_AG, r), cs[r]), "record");
    }
    for (int r = 0; r < N; r++) {   /* done once nobody reads r's host buffer */
        setdev(d, d->dev[r]);
        for (int o = 0; o < N; o++)
            if (o != r) ck(cudaStreamWaitEvent(cs[r], *bev(d, b, EV_AG, o), 0), "wait");
        if (c->packed) {
            int u = 1;
            void *args[3] = {&buf[r], &c->tab[r], &u};
            launch_k("nwc_ar_pack", n / (c->a1 - c->a0) + 1, (unsigned)(c->a1 - c->a0), cs[r], args);
        }
        ck(cudaEventRecord(*bev(d, b, EV_DONE, r), cs[r]), "record");
    }
    if (d->tp) setdev(d, d->dev[0]), tspan(t0, tmark(cs[0]), 1), dps.mb += (double)n * 2e-6 * (dps.runs >= 3);
}
/* bucket b's all-reduce, enqueued on the communication streams (the caller's thread) */
static void mt_bucket(dpst *d, const jprog *p, int b)
{
    const int N = d->N, st = d->hst;
    struct dpbk *c = &d->bk[b];
    const int64_t n = c->n;
    float *buf[MAXREP];
    int64_t lo[MAXREP + 1];
    for (int k = 0; k <= N; k++) lo[k] = n * k / N;
    for (int r = 0; r < N; r++) buf[r] = c->packed ? d->pk[r] : (float *)d->B[r][p->k[d->ar[c->a0]].out];
    if (st && d->bf) {
        mt_bucket_bf(d, b, n, buf, lo);
        return;
    }
    int t0 = -1;
    for (int r = 0; r < N; r++) {
        setdev(d, d->dev[r]);
        ck(cudaStreamWaitEvent(cs[r], *bev(d, b, EV_READY, r), 0), "wait");
        if (!r && d->tp) t0 = tmark(cs[0]);
        if (c->packed) {
            int u = 0;
            void *args[3] = {&buf[r], &c->tab[r], &u};
            launch_k("nwc_ar_pack", n / (c->a1 - c->a0) + 1, (unsigned)(c->a1 - c->a0), cs[r], args);
        }
        if (st && lo[r])   /* (all but its own chunk, which the others do not read) */
            ck(cudaMemcpyAsync(d->hb[r], buf[r], (size_t)lo[r] * sizeof(float), cudaMemcpyDeviceToHost, cs[r]), "staged send");
        if (st && lo[r + 1] < n)
            ck(cudaMemcpyAsync(d->hb[r] + lo[r + 1], buf[r] + lo[r + 1], (size_t)(n - lo[r + 1]) * sizeof(float), cudaMemcpyDeviceToHost, cs[r]), "staged send");
        ck(cudaEventRecord(*bev(d, b, EV_UP, r), cs[r]), "record");
    }
    for (int r = 0; r < N; r++) {   /* reduce-scatter: r sums chunk r */
        setdev(d, d->dev[r]);
        const int64_t m = lo[r + 1] - lo[r];
        for (int o = 0, k = 0; o < N; o++) {
            if (o == r) continue;
            ck(cudaStreamWaitEvent(cs[r], *bev(d, b, EV_UP, o), 0), "wait");
            float *into = d->rv[r] + (size_t)k++ * (size_t)d->chunk;
            if (!m) continue;
            if (st) ck(cudaMemcpyAsync(into, d->hb[o] + lo[r], (size_t)m * sizeof(float), cudaMemcpyHostToDevice, cs[r]), "staged receive");
            else ck(cudaMemcpyPeerAsync(into, d->dev[r], buf[o] + lo[r], d->dev[o], (size_t)m * sizeof(float), cs[r]), "peer copy");
        }
        if (m) {
            float *dst = buf[r] + lo[r], sc = 1.0f / (float)N;
            long long mm = m, sst = d->chunk;
            int nn = N, rr = r;
            void *args[7] = {&dst, &d->rv[r], &mm, &sst, &nn, &rr, &sc};
            launch_k("nwc_ar_sum", m, 1, cs[r], args);
            if (st) ck(cudaMemcpyAsync(d->hb[r] + lo[r], dst, (size_t)m * sizeof(float), cudaMemcpyDeviceToHost, cs[r]), "staged send");
        }
        ck(cudaEventRecord(*bev(d, b, EV_RS, r), cs[r]), "record");
    }
    for (int r = 0; r < N; r++) {   /* all-gather: r pulls chunk o from o */
        setdev(d, d->dev[r]);
        for (int o = 0; o < N; o++) {
            if (o == r) continue;
            ck(cudaStreamWaitEvent(cs[r], *bev(d, b, EV_RS, o), 0), "wait");
            const int64_t m = lo[o + 1] - lo[o];
            if (!m) continue;
            if (st) ck(cudaMemcpyAsync(buf[r] + lo[o], d->hb[o] + lo[o], (size_t)m * sizeof(float), cudaMemcpyHostToDevice, cs[r]), "staged receive");
            else ck(cudaMemcpyPeerAsync(buf[r] + lo[o], d->dev[r], buf[o] + lo[o], d->dev[o], (size_t)m * sizeof(float), cs[r]), "peer copy");
        }
        ck(cudaEventRecord(*bev(d, b, EV_AG, r), cs[r]), "record");
    }
    for (int r = 0; r < N; r++) {   /* done once nobody reads r's buffers */
        setdev(d, d->dev[r]);
        for (int o = 0; o < N; o++)
            if (o != r) ck(cudaStreamWaitEvent(cs[r], *bev(d, b, EV_AG, o), 0), "wait");
        if (c->packed) {
            int u = 1;
            void *args[3] = {&buf[r], &c->tab[r], &u};
            launch_k("nwc_ar_pack", n / (c->a1 - c->a0) + 1, (unsigned)(c->a1 - c->a0), cs[r], args);
        }
        ck(cudaEventRecord(*bev(d, b, EV_DONE, r), cs[r]), "record");
    }
    if (d->tp) setdev(d, d->dev[0]), tspan(t0, tmark(cs[0]), 1), dps.mb += (double)n * 4e-6 * (dps.runs >= 3);
}
/* the step's kernels on the replicas' threads, the buckets' all-reduces from this one */
static void mt_run(dpst *d, const jprog *p, void ***B, int tp)
{
    pthread_mutex_lock(&d->mu);
    d->p = p, d->B = B, d->tp = tp, d->fin = 0, d->ndone = 0;
    for (int r = 0; r < d->N; r++) d->ready[r] = 0;
    d->gen++;
    pthread_cond_broadcast(&d->cv);
    pthread_mutex_unlock(&d->mu);
    for (int b = 0; b < d->nb; b++) {
        pthread_mutex_lock(&d->mu);
        for (;;) {
            int ok = 1;
            for (int r = 0; r < d->N; r++) ok &= d->ready[r] > b;
            if (ok) break;
            pthread_cond_wait(&d->cv, &d->mu);
        }
        pthread_mutex_unlock(&d->mu);
        mt_bucket(d, p, b);
        pthread_mutex_lock(&d->mu);
        d->ndone = b + 1;
        pthread_cond_broadcast(&d->cv);
        pthread_mutex_unlock(&d->mu);
    }
    pthread_mutex_lock(&d->mu);
    while (d->fin < d->N) pthread_cond_wait(&d->cv, &d->mu);
    pthread_mutex_unlock(&d->mu);
}

static void to_float_add(const void *src, nt_dtype dt, int64_t n, float *dst, float w)
{
    for (int64_t i = 0; i < n; i++)
        dst[i] += w * (dt == NT_F32 ? ((const float *)src)[i] : dt == NT_I32 ? (float)((const int32_t *)src)[i] : (float)((const uint8_t *)src)[i]);
}

void nwc_dp_run(jprog *p, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, float *const *dst)
{
    (void)kinds;
    const int bk = p->backend, gpu = bk == BK_GPU;
    for (int i = 0; i < nr; i++)
        if (p->root[i].kind == 2) nwc_fail("nt_read in a data parallel step");
    if (p->dp && ((dpst *)p->dp)->staged != staged_mode()) nwc_dp_free_prog(p);
    dpst *d = p->dp ? p->dp : (p->dp = dp_init(p));
    if (gpu) arena_follow(d, p);
    const int N = d->N;
    if (p->nxf && gpu && !d->mt) nwc_fail("a data parallel step planned with host offload: only with NWC_DP_ALGO=bucket, on one node");
    curdev = 0;
    if (gpu) for (int i = 0; i < MAXREP; i++) evp[i].n = 0;
    const int tp = gpu && dprof;
    int tstep = -1;
    if (tp) ntev = ntp = 0, setdev(d, d->dev[0]), tstep = tmark(rs[0]);
    int nl;
    nt_node **L = nwc_leaves(nr, roots, &nl);
    void **B[MAXREP];
    for (int r = 0; r < N; r++) {
        B[r] = calloc((size_t)p->nslot + 1, sizeof **B);
        setdev(d, d->dev[r]);
        int li = 0;
        for (int s = 0; s < p->nslot; s++) {
            const jslot *q = &p->slot[s];
            if (q->kind == SB_TEMP) { B[r][s] = (char *)d->arena[r] + q->off; continue; }
            if (li >= nl) nwc_fail("jit: the graph has fewer leaves than its program");
            nt_node *t = L[li++];
            if (q->kind == SB_PARAM) {
                setdev(d, 0);
                B[r][s] = rep_of(d, t, r, bk, 1);
                setdev(d, d->dev[r]);
            } else if (q->kind == SB_EXT) {
                if (t->xdev != gpu || (d->dev[r] && t->xdev)) nwc_fail("jit: a tensor realised on another device");
                B[r][s] = t->xbuf;
            } else {
                const size_t bytes = (size_t)q->numel * esize(q->dt);
                const char *src = (const char *)t->raw + (t->a[0] > 1 ? (size_t)(r % t->a[0]) * bytes : 0);
                if (t->a[0] > 1 && t->a[0] != N) nwc_fail("an input split %lld ways in a step of %d replicas", (long long)t->a[0], N);
                if (gpu) {
                    B[r][s] = (char *)d->arena[r] + q->off;
                    ck(cudaMemcpyAsync(B[r][s], src, bytes, cudaMemcpyHostToDevice, rs[r]), "input upload");
                } else B[r][s] = (void *)src;
            }
        }
    }
    free(L);
    nwc_sr_set(p->srn++);
    for (int r = 0; r < N && gpu; r++) setdev(d, d->dev[r]), nwc_sr_upload(rs[r]);   /* (each device's step word) */
    /* multi-node: an all-reduce's result goes to the network as it is ready (the CPU: at once; the GPU: downloaded on the
       communication stream, handed over in order when the host first has to wait for one), and comes back before the
       first kernel that reads it */
    int nposted = 0, nlaunched = 0;
    char *waited = d->net ? calloc((size_t)d->nar + 1, 1) : nullptr;
    if (d->net) {
        int64_t *ne = malloc((size_t)d->nar * sizeof *ne);
        for (int a = 0; a < d->nar; a++) ne[a] = d->aoff[a + 1] - d->aoff[a];
        nwc_net_ar_begin(d->nar, ne);
        free(ne);
    }
    if (d->mt) {
        nwc_gpu_plan(p);
        mt_run(d, p, B, tp);
    }
    /* the kernels, replica by replica each; the all-reduces after their copy kernels */
    for (int i = 0; i <= p->nk && !d->mt; i++) {
        if (d->net && (d->wst[i] < d->wst[i + 1] || i == p->nk)) {
            for (; gpu && nposted < nlaunched; nposted++) {
                setdev(d, d->dev[0]);
                ck(cudaEventSynchronize(d->hev[nposted]), "gradient download");
                nwc_net_ar_post(nposted, d->hbuf + d->aoff[nposted]);
            }
            for (int w = i == p->nk ? 0 : d->wst[i]; w < (i == p->nk ? d->nar : d->wst[i + 1]); w++) {
                const int a = i == p->nk ? w : d->wls[w], s = p->k[d->ar[a]].out;
                if (waited[a]) continue;
                waited[a] = 1;
                const size_t bytes = (size_t)p->slot[s].numel * sizeof(float);
                float *h = gpu ? d->hbuf + d->aoff[a] : B[0][s];
                nwc_net_ar_wait(a, h);
                for (int r = gpu ? 0 : 1; r < N; r++) {
                    if (gpu) setdev(d, d->dev[r]), ck(cudaMemcpyAsync(B[r][s], h, bytes, cudaMemcpyHostToDevice, rs[r]), "gradient upload");
                    else memcpy(B[r][s], h, bytes);
                }
            }
        }
        for (int r = 0; r < N && gpu; r++) {
            setdev(d, d->dev[r]);
            const int tw = tp && !r && d->wst[i] < d->wst[i + 1] ? tmark(rs[0]) : -1;
            for (int w = d->wst[i]; w < d->wst[i + 1]; w++) ck(cudaStreamWaitEvent(rs[r], d->done[d->wls[w] * N + r], 0), "wait");
            if (tw >= 0) tspan(tw, tmark(rs[0]), 2);
            if (i < p->nk) nwc_gpu_launch(p, i, B[r], rs[r]);
        }
        if (i == p->nk) break;
        if (!gpu)
            for (int r = 0; r < N; r++) {
                if (p->nxf) nwc_plan_xfer_on(p, i, B[r], nullptr, xs_of(d, p, r));
                nwc_cpu_kernel(p, i, B[r]);
            }
        if (!p->k[i].ar) continue;
        if (gpu) {
            int a = 0;
            while (d->ar[a] != i) a++;
            ar_gpu(d, p, a, B);
            if (d->net) {
                const int s = p->k[i].out;
                setdev(d, d->dev[0]);
                ck(cudaMemcpyAsync(d->hbuf + d->aoff[a], B[0][s], (size_t)p->slot[s].numel * sizeof(float), cudaMemcpyDeviceToHost, cs[0]), "gradient download");
                ck(cudaEventRecord(d->hev[a], cs[0]), "record");
                nlaunched = a + 1;
            }
        } else {   /* the mean in replica order */
            const int s = p->k[i].out;
            float *const b0 = B[0][s];
            const float sc = 1.0f / (float)N;
            for (int64_t j = 0, n = p->slot[s].numel; j < n; j++) {
                float v = b0[j];
                for (int r = 1; r < N; r++) v += ((float *)B[r][s])[j];
                v *= sc;
                for (int r = 0; r < N; r++) ((float *)B[r][s])[j] = v;
            }
            if (d->net) {
                int a = 0;
                while (d->ar[a] != i) a++;
                nwc_net_ar_post(a, b0);
            }
        }
    }
    free(waited);
    /* outputs, then the assignments, on each replica */
    for (int r = 0; r < N; r++) {
        setdev(d, d->dev[r]);
        for (int i = 0; i < nr && gpu; i++) {
            const jroot *o = &p->root[i];
            if (o->kind == 0)
                ck(cudaMemcpyAsync(d->ost[r][i], B[r][o->slot], (size_t)p->slot[o->slot].numel * esize(p->slot[o->slot].dt), cudaMemcpyDeviceToHost, rs[r]),
                   "output download");
        }
    }
    if (tp) setdev(d, d->dev[0]), tspan(tstep, tmark(rs[0]), 0);
    if (gpu)
        for (int r = 0; r < N; r++) setdev(d, d->dev[r]), ck(cudaStreamSynchronize(rs[r]), "replica"), ck(cudaStreamSynchronize(cs[r]), "replica");
    if (tp && d->nar && dps.runs++ >= 3) {   /* (programs without all-reduces, e.g. a forward-only step, are not counted) */
        setdev(d, d->dev[0]);
        for (int i = 0; i < ntp; i++) {
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, tev[tpair[i].a], tev[tpair[i].b]), "elapsed");
            (tpair[i].what == 0 ? &dps.dev : tpair[i].what == 1 ? &dps.ar : &dps.stall)[0] += ms;
        }
        dps.steps++;
    }
    for (int i = 0; i < nr; i++) {
        const jroot *o = &p->root[i];
        if (o->kind != 0) continue;
        const jslot *q = &p->slot[o->slot];
        memset(dst[i], 0, (size_t)q->numel * sizeof(float));
        for (int r = 0; r < N; r++) to_float_add(gpu ? d->ost[r][i] : B[r][o->slot], q->dt, q->numel, dst[i], 1.0f / (float)N);
    }
    for (int i = 0; i < nr; i++) {
        const jroot *o = &p->root[i];
        if (o->kind != 1) continue;
        nt_node *t = targets[i];
        const size_t bytes = nwc_param_bytes(t);
        for (int r = 0; r < N; r++) {
            void *to = rep_of(d, t, r, bk, 0);
            if (to == B[r][o->slot]) continue;
            if (gpu) setdev(d, d->dev[r]), ck(cudaMemcpyAsync(to, B[r][o->slot], bytes, cudaMemcpyDeviceToDevice, rs[r]), "assign"), setdev(d, 0);
            else memcpy(to, B[r][o->slot], bytes);
        }
    }
    if (gpu)
        for (int r = 0; r < N; r++) setdev(d, d->dev[r]), ck(cudaStreamSynchronize(rs[r]), "assign");
    setdev(d, 0);
    for (int i = 0; i < nr; i++)
        if (p->root[i].kind == 1) targets[i]->fresh = (gpu ? NWC_F_D : NWC_F_H) | NWC_F_R;
    for (int r = 0; r < N; r++) free(B[r]);
}
