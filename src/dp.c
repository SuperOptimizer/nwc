/* Data parallel training over replicas (NWC_DEVICES=n, nt_set_devices): the step is built at the batch of one replica
   (nt_input_split gives each replica its rows of the global batch); nt_grad wraps each parameter's gradient in an all-reduce
   (OP_ALLREDUCE, the mean over the replicas), which lowers to a copy kernel placed right after the gradient's last kernel.
   The program runs once per replica, each on its own stream, arena, inputs and copies of the parameters; at a copy kernel the
   replicas' buffers are reduced in place by a ring (reduce-scatter, then all-gather, of n chunks: copies and an add kernel
   on a communication stream per replica; the copies peer to peer where the devices allow it, else staged through pinned host
   memory), while the replicas' streams go on with the backward pass; a replica's
   stream waits for a reduction only before the first kernel reading it (the optimiser). Every replica then takes the same
   optimiser step on the same reduced bytes, so their parameters stay equal. Replica r runs on device r mod the device count
   (NWC_DP_SAMEDEV=1: all on device 0, as with one GPU), peer access enabled between devices where cudaDeviceCanAccessPeer
   says so (NWC_DP_P2P=0: staged anyway). No CUDA graph replay: each replica's kernels are launched one by one. Outputs are the mean over the
   replicas (the loss of the global batch); nt_param_get reads replica 0. The CPU backend runs the replicas one after the
   other, kernel by kernel, and averages in place. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <mcuda.h>
#include "jit.h"

enum { MAXREP = 8 };

static void ck(cudaError_t e, const char *what)
{
    if (e) nwc_fail("data parallel: %s: CUDA error %d (%s)", what, (int)e, cudaGetErrorString(e));
}
static size_t esize(nt_dtype dt) { return dt == NT_U8 ? 1 : 4; }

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
typedef struct {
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
} dpst;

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
static int tmark(cudaStream_t s)   /* a timing event (device 0's streams) */
{
    if (ntev == (int)(sizeof tev / sizeof *tev)) return -1;
    if (!tev[ntev]) ck(cudaEventCreate(&tev[ntev]), "event");
    ck(cudaEventRecord(tev[ntev], s), "record");
    return ntev++;
}
static void tspan(int a, int b, int what)
{
    if (a >= 0 && b >= 0 && ntp < (int)(sizeof tpair / sizeof *tpair)) tpair[ntp].a = a, tpair[ntp].b = b, tpair[ntp++].what = what;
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
            if (r && p->arena_bytes) ck(cudaMalloc(&d->arena[r], p->arena_bytes), "replica arena");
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
            "}\n";
        char *s = strdup(src);
        armod = nwc_cu_module(s);
        free(s);
    }
    return d;
}

void nwc_dp_free_prog(jprog *p)
{
    dpst *d = p->dp;
    if (!d) return;
    for (int r = 0; r < d->N; r++) {
        if (p->backend == BK_GPU) {
            setdev(d, d->dev[r]);
            if (r && d->arena[r]) cudaFree(d->arena[r]);
            if (d->recv[r]) cudaFree(d->recv[r]);
            if (d->stage[r]) cudaFreeHost(d->stage[r]);
            for (int i = 0; d->ost[r] && i < p->nroot; i++)
                if (d->ost[r][i]) cudaFreeHost(d->ost[r][i]);
            free(d->ost[r]);
        } else if (r) free(d->arena[r]);
    }
    setdev(d, 0);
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
    const size_t bytes = (size_t)nwc_numel(t) * sizeof(float);
    if (q->b[r] && q->dev[r] != d->dev[r]) {
        cudaSetDevice(q->dev[r]), cudaFree(q->b[r]), cudaSetDevice(curdev), q->b[r] = nullptr;
    }
    if (!q->b[r]) {
        if (bk == BK_GPU) setdev(d, d->dev[r]), ck(cudaMalloc(&q->b[r], bytes + 4), "replica parameter"), setdev(d, 0);
        else if (!(q->b[r] = malloc(bytes + 4))) nwc_fail("out of memory");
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
    const size_t bytes = (size_t)nwc_numel(t) * sizeof(float);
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
    if (p->nxf) nwc_fail("a data parallel step planned with host offload (NWC_VRAM): not supported");
    if (p->dp && ((dpst *)p->dp)->staged != staged_mode()) nwc_dp_free_prog(p);
    dpst *d = p->dp ? p->dp : (p->dp = dp_init(p));
    const int N = d->N;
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
    /* the kernels, replica by replica each; the all-reduces after their copy kernels */
    for (int i = 0; i <= p->nk; i++) {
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
            for (int r = 0; r < N; r++) nwc_cpu_kernel(p, i, B[r]);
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
        const size_t bytes = (size_t)nwc_numel(t) * sizeof(float);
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
