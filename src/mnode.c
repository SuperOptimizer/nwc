/* Multi-node training, the worker side (include/nt_net.h, docs/multinode.md).

   One I/O thread owns the connection to the coordinator (net.c framing): it connects and reconnects with backoff, says
   HELLO (uuid, the round it holds state for), heartbeats, and files what arrives: result chunks of the open collectives
   (decoded as they come), round closings, state requests, state blobs. The training thread queues frames and waits on a
   condition variable. Every exchange is idempotent: after a reconnect the contributions of the open collectives are sent
   again and the coordinator answers with what it has.

   Sync data parallel (NT_NET_SYNC): nt_grad's gradients get an all-reduce node even with one local device (nwc_net_sync);
   dp.c hands each one here as soon as its kernel (and the local replicas' reduction) is done, while the backward pass goes
   on; the gradients are laid out in that order in one vector per step, cut in chunks, each chunk encoded (f32, bf16 or fp8
   with error feedback) and sent as soon as it is whole; the first kernel that reads a gradient (the optimiser) waits for
   its chunks of the mean. Every node applies the same mean, so the parameters stay equal.

   DiLoCo (NT_NET_DILOCO): H inner steps with the node's own optimiser, then the pseudo-gradient (global - local weights) is
   averaged, weighted by the samples each node trained on, and an outer Nesterov SGD steps the global weights (kept on the
   host, the same on every node). Streaming: the weights in F fragments synced at staggered steps; an overlap of tau inner
   steps hides a fragment's exchange behind them (the local progress made meanwhile is kept on top of the new global
   weights). Adaptive rounds: the first node done with H steps closes the round; slower ones stop after their current step.
   A node left out of a chunk (a straggler) rebases its local progress onto the new global weights instead.

   State: params, optimiser state and the host state (step, round, the outer optimiser's vectors) in nwc's checkpoint
   format: written every NWC_CKPT_EVERY rounds to NWC_CKPT_DIR in a background thread, resumed from at start, and sent to
   the coordinator for a joining node when it asks. Data order: sample i of a step is item perm_e(k mod N) of the dataset
   with k = (round slots + slot) lease + offset, a pure function of the step, so a resumed run reads what the run would have. */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "nwc.h"
#include "net.h"
#include "nt_net.h"

int nwc_net_sync;

static double envd(const char *k, double d)
{
    const char *e = getenv(k);
    return e && *e ? atof(e) : d;
}

/* ---- the worker's view of a collective ---- */
typedef struct { int64_t off; uint8_t *p; uint32_t len; } wfr;
typedef struct {
    int used, nch, codec, done;
    uint64_t key, dmask;
    int64_t total, ch;
    float *res;
    uint64_t *mask;
    char *have;
    int nhave, nslots;
    double loss;
    wfr *fr;            /* what we sent (resent after a reconnect) */
    int nfr, cfr;
    double w, lin;
    int adapt;
} wcoll;

static struct {
    pthread_t th;
    int started, stop;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int wake[2];
    nconn c;
    int up, welcomed, wait_state, state_req, resync, established, jobw, nactive;
    char hp[256], name[64], info[160];
    uint64_t uuid;
    int slot;
    int64_t gstep, round, job;
    uint8_t *sb;
    int64_t sb_total, sb_got, sb_step;
    int sb_done;
    wcoll col[32];
    uint64_t close_key;
    int close_seen;
    double hb, timeout, connect_t0;
    int job_reply;
    int64_t job_id;
    char *job_cmd;
    double bytes_out;
    struct { uint64_t key; int64_t total, ch; int nch; float *res; uint64_t *mask; } last;   /* the last collective finished */
} W = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER, .slot = -1, .job = -1};

static void wlog(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void wlog(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[net %s slot %d %.3f] ", W.name, W.slot, nn_now());
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}
static void poke(void)
{
    if (W.started) {
        const char b = 1;
        if (write(W.wake[1], &b, 1) < 0) {}
    }
}
/* send a frame (with the lock held); dropped when not connected (collectives are resent on reconnect) */
static void wsend_l(int type, uint64_t key, uint64_t off, uint64_t total, uint64_t a, uint64_t b, int flags, const void *p, size_t len, int bulk)
{
    if (!W.up) return;
    nconn_send(&W.c, type, key, off, total, a, b, flags, p, len, bulk);
    W.bytes_out += (double)len + 64;
}
static void wsend(int type, uint64_t key, uint64_t off, uint64_t total, uint64_t a, uint64_t b, int flags, const void *p, size_t len, int bulk)
{
    pthread_mutex_lock(&W.mu);
    wsend_l(type, key, off, total, a, b, flags, p, len, bulk);
    pthread_mutex_unlock(&W.mu);
    poke();
}
static uint64_t dbits(double d)
{
    uint64_t u;
    memcpy(&u, &d, 8);
    return u;
}
static double bitsd(uint64_t u)
{
    double d;
    memcpy(&d, &u, 8);
    return d;
}

static wcoll *wfind(uint64_t key)
{
    for (int i = 0; i < 32; i++)
        if (W.col[i].used && W.col[i].key == key) return &W.col[i];
    return nullptr;
}
static void contrib_send_l(const wcoll *k, const wfr *f)
{
    const int64_t pk = k->total | (k->ch / 256) << 40;
    wsend_l(NM_CONTRIB, k->key, (uint64_t)f->off, (uint64_t)pk, dbits(k->w), f->off ? dbits(NAN) : dbits(k->lin), k->codec << 8 | (k->adapt ? NF_ADAPT : 0),
            f->p, f->len, 1);
}

static void hello_l(void)
{
    char pl[256];
    const size_t nl = strlen(W.name), il = strlen(W.info);
    memcpy(pl, W.name, nl + 1), memcpy(pl + nl + 1, W.info, il + 1);
    const uint64_t b = (uint64_t)(W.slot + 1) << 8 | (uint64_t)W.jobw << 16 | (uint64_t)(W.job + 1) << 32;
    nconn_send(&W.c, NM_HELLO, W.uuid, 0, 0, (uint64_t)(W.established ? W.round : -1), b, 0, pl, nl + il + 2, 0);
}

static void on_frame(void *ctx, nconn *c, const nhdr *h, const uint8_t *p)
{
    (void)ctx, (void)c;
    switch (h->type) {
    case NM_WELCOME:
        W.slot = (int)h->a, W.gstep = (int64_t)h->b, W.wait_state = (int)h->off, W.welcomed = 1;
        if (h->total && W.last.res && !W.wait_state) {   /* a fresh coordinator: what we last got, for a node that did not */
            const int64_t pk = W.last.total | (W.last.ch / 256) << 40;
            for (int cc = 0; cc < W.last.nch; cc++) {
                const int64_t lo = (int64_t)cc * W.last.ch, n = (lo + W.last.ch < W.last.total ? lo + W.last.ch : W.last.total) - lo;
                nconn_send(&W.c, NM_RESULT, W.last.key, (uint64_t)lo, (uint64_t)pk, W.last.mask[cc], 0, NC_F32 << 8, W.last.res + lo, (size_t)n * 4, 1);
            }
        }
        break;
    case NM_RESULT: {
        wcoll *k = wfind(h->key);
        if (!k) break;
        const int cc = (int)((int64_t)h->off / k->ch);
        if (cc >= k->nch || k->have[cc]) break;
        const int64_t lo = (int64_t)cc * k->ch, n = (lo + k->ch < k->total ? lo + k->ch : k->total) - lo;
        const int codec = h->flags >> 8 & 15;
        if (h->len != nn_codec_bytes(codec, n)) break;
        nn_decode(codec, p, n, k->res + lo);
        k->mask[cc] = h->a, k->have[cc] = 1, k->nhave++;
        break;
    }
    case NM_DONE: {
        wcoll *k = wfind(h->key);
        if (k) k->done = 1, k->dmask = h->a, k->loss = bitsd(h->b), k->nslots = (int)h->off;
        break;
    }
    case NM_HB: W.nactive = (int)h->b; break;
    case NM_CLOSE: W.close_key = h->key, W.close_seen = 1; break;
    case NM_STATE_REQ: W.state_req = 1; break;
    case NM_RESYNC: W.resync = 1; break;
    case NM_STATE:
        if (!h->total) { free(W.sb), W.sb = nullptr, W.sb_total = 0, W.sb_step = (int64_t)h->key, W.sb_done = 1; break; }
        if (h->off == 0) free(W.sb), W.sb = malloc(h->total), W.sb_total = (int64_t)h->total, W.sb_got = 0, W.sb_step = (int64_t)h->key, W.sb_done = 0;
        if (!W.sb || (int64_t)(h->off + h->len) > W.sb_total) break;
        memcpy(W.sb + h->off, p, h->len), W.sb_got += h->len;
        if (W.sb_got == W.sb_total) W.sb_done = 1;
        break;
    case NM_JOB:
        W.job_reply = 1, W.job_id = (int64_t)h->key, free(W.job_cmd), W.job_cmd = h->len ? strndup((const char *)p, h->len) : nullptr;
        break;
    default: break;
    }
}

static void *io_main(void *arg)
{
    (void)arg;
    double backoff = 0.05, next_try = 0, last_hb = 0, last_warn = 0;
    pthread_mutex_lock(&W.mu);
    while (!W.stop) {
        if (!W.up) {
            const double now = nn_now();
            if (now < next_try) {
                pthread_mutex_unlock(&W.mu);
                usleep(20000);
                pthread_mutex_lock(&W.mu);
                continue;
            }
            pthread_mutex_unlock(&W.mu);
            const int fd = nn_connect(W.hp, 3.0);
            pthread_mutex_lock(&W.mu);
            if (fd < 0) {
                next_try = nn_now() + backoff, backoff = backoff * 2 < 2 ? backoff * 2 : 2;
                if (nn_now() > last_warn + 10) last_warn = nn_now(), wlog("cannot reach the coordinator at %s; retrying", W.hp);
                continue;
            }
            backoff = 0.05;
            nconn_init(&W.c, fd);
            snprintf(W.c.peer, sizeof W.c.peer, "coordinator");
            W.up = 1, W.welcomed = 0;
            hello_l();
            for (int i = 0; i < 32; i++)   /* what may have been lost with the last connection: anything not wholly here (a
                                              DONE goes out ahead of result chunks still queued, so it can arrive without them) */
                if (W.col[i].used && !(W.col[i].done && W.col[i].nhave == W.col[i].nch))
                    for (int f = 0; f < W.col[i].nfr; f++) contrib_send_l(&W.col[i], &W.col[i].fr[f]);
            pthread_cond_broadcast(&W.cv);
        }
        struct pollfd pf[2] = {{W.c.fd, (short)(POLLIN | (nconn_want_write(&W.c) ? POLLOUT : 0)), 0}, {W.wake[0], POLLIN, 0}};
        pthread_mutex_unlock(&W.mu);
        poll(pf, 2, 50);
        if (pf[1].revents & POLLIN) {
            char b[64];
            while (read(W.wake[0], b, sizeof b) > 0) {}
        }
        pthread_mutex_lock(&W.mu);
        if (pf[0].revents & (POLLIN | POLLHUP | POLLERR)) nconn_read(&W.c, on_frame, nullptr);
        const double now = nn_now();
        if (now > last_hb + W.hb) last_hb = now, nconn_send(&W.c, NM_HB, 0, 0, 0, (uint64_t)W.round, 0, 0, nullptr, 0, 0);
        if (now > W.c.last_rx + W.timeout) wlog("the coordinator is silent: reconnecting"), W.c.err = 1;
        nconn_flush(&W.c);
        if (W.c.err) {
            wlog("connection to the coordinator lost");
            nconn_close(&W.c);
            W.up = 0, W.welcomed = 0, next_try = nn_now() + backoff;
        }
        pthread_cond_broadcast(&W.cv);
    }
    if (W.up) {   /* (LEAVE and the like: a moment to go out) */
        const double t0 = nn_now();
        while (nconn_want_write(&W.c) && nn_now() < t0 + 2 && nconn_flush(&W.c) == 0) {
            pthread_mutex_unlock(&W.mu);
            usleep(5000);
            pthread_mutex_lock(&W.mu);
        }
        nconn_close(&W.c), W.up = 0;
    }
    pthread_mutex_unlock(&W.mu);
    return nullptr;
}

static void io_start(const char *hp, int jobw)
{
    signal(SIGPIPE, SIG_IGN);
    nn_chaos_init(1);
    snprintf(W.hp, sizeof W.hp, "%s", hp);
    W.jobw = jobw;
    if (getenv("NWC_NET_SLOT")) W.slot = atoi(getenv("NWC_NET_SLOT"));   /* (a slot wanted: tests, fixed data order) */
    W.hb = envd("NWC_NET_HB", 1), W.timeout = envd("NWC_NET_TIMEOUT", 10);
    uint64_t u = (uint64_t)getpid() << 32 ^ (uint64_t)(nn_now() * 1e9);
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        if (read(fd, &u, 8) != 8) {}
        close(fd);
    }
    W.uuid = u;
    const char *nm = getenv("NWC_NET_NAME");
    char host[64] = "node";
    gethostname(host, sizeof host - 1);
    if (nm && *nm) snprintf(W.name, sizeof W.name, "%s", nm);
    else snprintf(W.name, sizeof W.name, "%.40s-%d", host, (int)getpid());
    if (pipe(W.wake)) nwc_fail("multi-node: pipe");
    fcntl(W.wake[0], F_SETFL, O_NONBLOCK), fcntl(W.wake[1], F_SETFL, O_NONBLOCK);
    W.started = 1;
    pthread_create(&W.th, nullptr, io_main, nullptr);
}
static void io_stop(void)
{
    if (!W.started) return;
    pthread_mutex_lock(&W.mu);
    W.stop = 1;
    pthread_mutex_unlock(&W.mu);
    poke();
    pthread_join(W.th, nullptr);
    W.started = 0;
}
/* wait (lock held) until cond or the timeout; 0 on timeout */
static int wwait(double until)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    double d = until - nn_now();
    if (d <= 0) return 0;
    if (d > 0.2) d = 0.2;
    ts.tv_nsec += (long)(d * 1e9);
    ts.tv_sec += ts.tv_nsec / 1000000000, ts.tv_nsec %= 1000000000;
    pthread_cond_timedwait(&W.cv, &W.mu, &ts);
    return 1;
}

/* ---- collectives ---- */
static int64_t chunk_elems(void)
{
    const int64_t c = (int64_t)envd("NWC_NET_CHUNK", 1 << 18);
    return c < 256 ? 256 : c / 256 * 256;
}
static wcoll *wopen(uint64_t key, int64_t total, int codec, double w, double lin, int adapt)
{
    pthread_mutex_lock(&W.mu);
    wcoll *k = nullptr;
    for (int i = 0; i < 32 && !k; i++)
        if (!W.col[i].used) k = &W.col[i];
    if (!k) nwc_fail("multi-node: too many collectives in flight");
    *k = (wcoll){.used = 1, .key = key, .total = total, .ch = chunk_elems(), .codec = codec, .w = w, .lin = lin, .adapt = adapt};
    k->nch = (int)((total + k->ch - 1) / k->ch);
    k->res = malloc((size_t)total * sizeof(float) + 4), k->mask = calloc((size_t)k->nch + 1, 8), k->have = calloc((size_t)k->nch + 1, 1);
    pthread_mutex_unlock(&W.mu);
    return k;
}
static void wclose(wcoll *k)
{
    pthread_mutex_lock(&W.mu);
    for (int f = 0; f < k->nfr; f++) free(k->fr[f].p);
    if (k->nhave == k->nch && k->nch) {   /* kept as the last one finished */
        free(W.last.res), free(W.last.mask);
        W.last.key = k->key, W.last.total = k->total, W.last.ch = k->ch, W.last.nch = k->nch, W.last.res = k->res, W.last.mask = k->mask;
        k->res = nullptr, k->mask = nullptr;
    }
    free(k->fr), free(k->res), free(k->mask), free(k->have);
    memset(k, 0, sizeof *k);
    pthread_mutex_unlock(&W.mu);
}
static void wpost(wcoll *k, int c, const float *x, float *ef)   /* chunk c of the vector x (k->total long) */
{
    const int64_t lo = (int64_t)c * k->ch, n = (lo + k->ch < k->total ? lo + k->ch : k->total) - lo;
    wfr f = {lo, malloc(nn_codec_bytes(k->codec, n) + 1), (uint32_t)nn_codec_bytes(k->codec, n)};
    nn_encode(k->codec, x + lo, ef ? ef + lo : nullptr, n, f.p);
    pthread_mutex_lock(&W.mu);
    if (k->nfr == k->cfr) k->fr = realloc(k->fr, (size_t)(k->cfr = k->cfr * 2 + 8) * sizeof *k->fr);
    k->fr[k->nfr++] = f;
    contrib_send_l(k, &f);
    pthread_mutex_unlock(&W.mu);
    poke();
}
static double wait_s;   /* time blocked on the network */
/* wait for chunks [c0, c1) of k (and, done: its DONE); 0, or -1 when told to fetch state instead */
static int wwait_chunks(wcoll *k, int c0, int c1, int done)
{
    const double t0 = nn_now();
    int r = 0;
    pthread_mutex_lock(&W.mu);
    for (;;) {
        int ok = 1;
        for (int c = c0; c < c1 && ok; c++) ok = k->have[c];
        if (ok && (!done || k->done)) break;
        if (W.resync || (W.welcomed && W.wait_state)) { r = -1; break; }
        wwait(nn_now() + 0.2);
    }
    pthread_mutex_unlock(&W.mu);
    wait_s += nn_now() - t0;
    return r;
}

/* ---- data order: a permutation of the dataset per epoch (4-round Feistel, cycle walking) ---- */
static uint64_t mix(uint64_t x)
{
    x ^= x >> 33, x *= 0xff51afd7ed558ccdull, x ^= x >> 33, x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
static int64_t perm(int64_t j, int64_t N, uint64_t key)
{
    int b = 2;
    while ((1ll << b) < N) b += 2;
    const int hb = b / 2;
    const uint64_t m = (1ull << hb) - 1;
    uint64_t x = (uint64_t)j;
    do {
        uint64_t L = x >> hb, R = x & m;
        for (int r = 0; r < 4; r++) {
            const uint64_t t = L ^ (mix(R ^ key ^ (uint64_t)r * 0x9e3779b97f4a7c15ull) & m);
            L = R, R = t;
        }
        x = L << hb | R;
    } while ((int64_t)x >= N);
    return (int64_t)x;
}

/* ---- the run ---- */
struct nt_net {
    nt_net_cfg c;
    int np, alone, codec, nfr;
    nt *p;
    int64_t *poff, P;
    nt_opt *opt;
    int64_t step, round, rf[16], fo[17];   /* step: sync, the step; DiLoCo, inner steps done. rf: per fragment, syncs done */
    int inner, lcnt;
    int64_t rounds;
    float *g, *m, *x;
    float *ef;                    /* DiLoCo: (P); sync: the step's vector's (S.T) */
    struct { int on; int64_t due; wcoll *k; float *base; int64_t samples; } fl[16];
    double lsum, gloss, tstart, tlast;
    int64_t samples, fsamples[16];
    pthread_t ck;
    int ckbusy;
    char *ckblob;
    size_t cklen;
    uint64_t dmask;               /* contributors of the last finished collective */
};

/* sync DP: the step's vector (dp.c's all-reduces in kernel order) */
static struct {
    nt_net *n;
    int nar, ready;
    int64_t *off, T, sent;
    float *vec;
    char *posted;
    wcoll *k;
    int resync;
} S;

void nwc_net_ar_begin(int nar, const int64_t *numel)
{
    nt_net *n = S.n;
    if (!n) nwc_fail("multi-node: a gradient all-reduce outside nt_net_start / nt_net_stop");
    if (S.k) wclose(S.k), S.k = nullptr;
    int64_t T = 0;
    for (int a = 0; a < nar; a++) T += numel[a];
    if (nar != S.nar || T != S.T) {
        free(S.off), free(S.vec), free(S.posted), free(n->ef);
        S.off = malloc((size_t)(nar + 1) * sizeof *S.off), S.vec = malloc((size_t)T * sizeof(float) + 4), S.posted = malloc((size_t)nar + 1);
        n->ef = n->c.ef && n->codec != NC_F32 ? calloc((size_t)T + 1, sizeof(float)) : nullptr;
        S.nar = nar, S.T = T;
    }
    S.off[0] = 0;
    for (int a = 0; a < nar; a++) S.off[a + 1] = S.off[a] + numel[a];
    memset(S.posted, 0, (size_t)nar), S.ready = 0, S.sent = 0, S.resync = 0;
    if (!n->alone) S.k = wopen((uint64_t)n->step << 4, T, n->codec, (double)n->c.batch, n->lcnt ? n->lsum / n->lcnt : NAN, 0);
}
void nwc_net_ar_post(int a, const float *g)
{
    if (S.n->alone) return;
    memcpy(S.vec + S.off[a], g, (size_t)(S.off[a + 1] - S.off[a]) * sizeof(float));
    S.posted[a] = 1;
    while (S.ready < S.nar && S.posted[S.ready]) S.ready++;
    const int64_t upto = S.off[S.ready];
    while (S.sent < S.k->nch && ((S.sent + 1) * S.k->ch <= upto || upto == S.T)) wpost(S.k, (int)S.sent, S.vec, S.n->ef), S.sent++;
}
void nwc_net_ar_wait(int a, float *g)
{
    if (S.n->alone || S.resync) return;
    const int64_t lo = S.off[a], hi = S.off[a + 1];
    const int c0 = (int)(lo / S.k->ch), c1 = hi > lo ? (int)((hi - 1) / S.k->ch) + 1 : c0;
    if (wwait_chunks(S.k, c0, c1, 0)) {   /* (behind: this step's update stays local; the state fetched after it replaces it) */
        S.resync = 1;
        return;
    }
    memcpy(g, S.k->res + lo, (size_t)(hi - lo) * sizeof(float));
}

void nt_net_defaults(nt_net_cfg *c)
{
    *c = (nt_net_cfg){0};
    c->coord = getenv("NWC_NET") && *getenv("NWC_NET") ? getenv("NWC_NET") : nullptr;
    const char *m = getenv("NWC_NET_MODE");
    c->mode = m && !strcmp(m, "diloco") ? NT_NET_DILOCO : NT_NET_SYNC;
    c->H = (int)envd("NWC_DILOCO_H", 50), c->outer_lr = envd("NWC_DILOCO_LR", 0.7), c->outer_mom = envd("NWC_DILOCO_MOM", 0.9);
    c->frags = (int)envd("NWC_DILOCO_FRAGS", 1), c->overlap = (int)envd("NWC_DILOCO_OVERLAP", 0), c->adapt = (int)envd("NWC_DILOCO_ADAPT", 1);
    c->codec = getenv("NWC_NET_CODEC") && *getenv("NWC_NET_CODEC") ? getenv("NWC_NET_CODEC") : "bf16";
    c->ef = (int)envd("NWC_NET_EF", 1);
    c->ckpt_dir = getenv("NWC_CKPT_DIR") && *getenv("NWC_CKPT_DIR") ? getenv("NWC_CKPT_DIR") : nullptr;
    c->ckpt_every = (int)envd("NWC_CKPT_EVERY", 100);
    c->seed = (uint64_t)envd("NWC_NET_SEED", 1);
    c->slots = (int)envd("NWC_NET_SLOTS", 16);
    c->verbose = (int)envd("NWC_NET_VERBOSE", 0);
}

static void read_params(nt_net *n, int i0, int i1, float *x)
{
    for (int i = i0; i < i1; i++) nt_param_get(n->p[i], x + n->poff[i]);
}
static void write_params(nt_net *n, int i0, int i1, const float *x)
{
    for (int i = i0; i < i1; i++) nt_param_set(n->p[i], x + n->poff[i]);
}
static int frag_p0(const nt_net *n, int f)   /* the first parameter of fragment f */
{
    int i = 0;
    while (i < n->np && n->poff[i] < n->fo[f]) i++;
    return i;
}

static void set_meta(nt_net *n)
{
    char v[64];
    snprintf(v, sizeof v, "%lld", (long long)n->step), nwc_ckpt_meta_set("net.step", v);
    snprintf(v, sizeof v, "%lld", (long long)n->round), nwc_ckpt_meta_set("net.round", v);
    snprintf(v, sizeof v, "%d", n->c.mode), nwc_ckpt_meta_set("net.mode", v);
    snprintf(v, sizeof v, "%lld", (long long)n->samples), nwc_ckpt_meta_set("net.samples", v);
    for (int f = 0; f < n->nfr; f++) {
        char k[32];
        snprintf(k, sizeof k, "net.rf%d", f), snprintf(v, sizeof v, "%lld", (long long)n->rf[f]), nwc_ckpt_meta_set(k, v);
    }
}
static int get_meta(nt_net *n)   /* after a load; 0 when it is not one of ours */
{
    const char *s = nwc_ckpt_meta_get("net.step"), *r = nwc_ckpt_meta_get("net.round"), *md = nwc_ckpt_meta_get("net.mode");
    if (!s || !r) return 0;
    if (md && atoi(md) != n->c.mode) nwc_fail("multi-node: the state is of another mode (%s)", md);
    n->step = atoll(s), n->round = atoll(r), n->inner = 0;
    const char *sm = nwc_ckpt_meta_get("net.samples");
    if (sm) n->samples = atoll(sm);
    for (int f = 0; f < n->nfr; f++) {
        char k[32];
        snprintf(k, sizeof k, "net.rf%d", f);
        const char *v = nwc_ckpt_meta_get(k);
        n->rf[f] = v ? atoll(v) : n->round;
    }
    return 1;
}
static int64_t wround(const nt_net *n) { return n->c.mode == NT_NET_SYNC ? n->step : n->round; }

/* ---- checkpoints ---- */
static void *ck_write(void *arg)
{
    nt_net *n = arg;
    char p[1024], q[1040], o[1040];
    snprintf(p, sizeof p, "%s/latest.ckpt", n->c.ckpt_dir), snprintf(q, sizeof q, "%s.tmp", p), snprintf(o, sizeof o, "%s/prev.ckpt", n->c.ckpt_dir);
    size_t zl;
    void *z = nwc_ckpt_pack(n->ckblob, n->cklen, &zl);   /* (compressed here, off the step) */
    FILE *f = fopen(q, "wb");
    int ok = f && fwrite(z, 1, zl, f) == zl;
    free(z);
    if (f) ok &= !fflush(f) && !fsync(fileno(f)), fclose(f);
    if (ok) rename(p, o), rename(q, p);
    else fprintf(stderr, "nwc net: checkpoint %s: write failed\n", q);
    const char *cp = getenv("NWC_CKPT_COPY");   /* e.g. "scp %s host:dir/": a copy elsewhere */
    if (ok && cp && *cp) {
        char cmd[2048];
        snprintf(cmd, sizeof cmd, cp, p);
        if (system(cmd)) fprintf(stderr, "nwc net: '%s' failed\n", cmd);
    }
    free(n->ckblob), n->ckblob = nullptr;
    return nullptr;
}
static void ck_join(nt_net *n)
{
    if (n->ckbusy) pthread_join(n->ck, nullptr), n->ckbusy = 0;
}
static void checkpoint(nt_net *n, int push)
{
    if (!n->c.ckpt_dir && !push) return;
    ck_join(n);
    set_meta(n);
    size_t len;
    void *b = nwc_ckpt_blob(n->opt, &len);   /* (the snapshot: synchronous; the write: in the background) */
    if (push && !n->alone) {
        const int64_t CHB = 1 << 20;
        for (int64_t o = 0; o < (int64_t)len; o += CHB)
            wsend(NM_CKPT, (uint64_t)wround(n), (uint64_t)o, len, 0, 0, 0, (uint8_t *)b + o, (size_t)((int64_t)len - o < CHB ? (int64_t)len - o : CHB), 1);
    }
    if (!n->c.ckpt_dir) { free(b); return; }
    n->ckblob = b, n->cklen = len, n->ckbusy = 1;
    pthread_create(&n->ck, nullptr, ck_write, n);
}

/* ---- state transfer ---- */
static int in_flight(const nt_net *n)
{
    for (int f = 0; f < n->nfr; f++)
        if (n->fl[f].on) return 1;
    return 0;
}
static void donate(nt_net *n)
{
    set_meta(n);
    size_t len;
    void *b = nwc_ckpt_blob(n->opt, &len);
    const double t0 = nn_now();
    const int64_t CHB = 1 << 20;
    pthread_mutex_lock(&W.mu);
    W.state_req = 0;
    for (int64_t o = 0; o < (int64_t)len; o += CHB)
        wsend_l(NM_STATE, (uint64_t)wround(n), (uint64_t)o, len, 0, 0, 0, (uint8_t *)b + o, (size_t)((int64_t)len - o < CHB ? (int64_t)len - o : CHB), 1);
    pthread_mutex_unlock(&W.mu);
    poke();
    free(b);
    wlog("sent my state (round %lld, %.1f MB) for a joining node in %.3f s", (long long)wround(n), (double)len / 1e6, nn_now() - t0);
}
static void fetch_state(nt_net *n)
{
    const double t0 = nn_now();
    for (int f = 0; f < 32; f++)
        if (W.col[f].used) wclose(&W.col[f]);
    for (int f = 0; f < n->nfr; f++) free(n->fl[f].base), n->fl[f].base = nullptr, n->fl[f].on = 0;
    S.k = nullptr;
    pthread_mutex_lock(&W.mu);
    if (W.resync) {
        W.resync = 0, W.established = 0;
        W.sb_done = 0;
    }
    if (W.welcomed && W.wait_state) W.established = 0;
    wlog("waiting for the group's state");
    while (!W.sb_done) {
        if (W.welcomed && !W.wait_state && W.established) break;   /* (reconnected and accepted as we are) */
        wwait(nn_now() + 0.2);
    }
    const int got = W.sb_done;
    uint8_t *b = W.sb;
    const int64_t len = W.sb_total, st = W.sb_step;
    W.sb = nullptr, W.sb_done = 0, W.sb_total = 0;
    pthread_mutex_unlock(&W.mu);
    if (got && b && len) {
        if (nwc_ckpt_load_blob(b, (size_t)len, n->opt, "state from the group") || !get_meta(n)) nwc_fail("multi-node: bad state from the group");
        if (n->ef) memset(n->ef, 0, (size_t)(n->c.mode == NT_NET_DILOCO ? n->P : S.T) * sizeof(float));
        wlog("loaded the group's state: round %lld, step %lld (%.1f MB) in %.3f s", (long long)wround(n), (long long)n->step, (double)len / 1e6, nn_now() - t0);
    } else if (got) wlog("no group state: starting at round %lld", (long long)(st > 0 ? st : wround(n)));
    free(b);
    pthread_mutex_lock(&W.mu);
    W.round = wround(n), W.established = 1, W.wait_state = 0;
    wsend_l(NM_READY, 0, 0, 0, (uint64_t)W.round, 0, 0, nullptr, 0, 0);
    pthread_mutex_unlock(&W.mu);
    poke();
}

/* ---- start, steps, stop ---- */
nt_net *nt_net_start(const nt_net_cfg *cfg, int np, const nt *params, nt_opt *opt)
{
    nt_net *n = calloc(1, sizeof *n);
    n->c = *cfg, n->np = np, n->opt = opt, n->alone = !cfg->coord;
    if (n->c.batch < 1) n->c.batch = 1;
    if (n->c.H < 1) n->c.H = 1;
    if (n->c.slots < 1) n->c.slots = 16;
    n->nfr = n->c.mode == NT_NET_DILOCO ? (n->c.frags < 1 ? 1 : n->c.frags > 16 ? 16 : n->c.frags) : 0;
    if (n->nfr > 1) n->c.adapt = 0;
    n->codec = nn_codec_of(n->c.codec);
    n->p = malloc((size_t)np * sizeof *n->p), n->poff = malloc((size_t)(np + 1) * sizeof *n->poff);
    memcpy(n->p, params, (size_t)np * sizeof *n->p);
    n->poff[0] = 0;
    for (int i = 0; i < np; i++) n->poff[i + 1] = n->poff[i] + nt_numel(params[i]);
    n->P = n->poff[np];
    n->rounds = (n->c.steps + n->c.H - 1) / n->c.H;
    n->gloss = NAN;
    if (n->c.mode == NT_NET_DILOCO) {
        n->g = malloc((size_t)n->P * sizeof(float) + 4), n->m = calloc((size_t)n->P + 1, sizeof(float)), n->x = malloc((size_t)n->P * sizeof(float) + 4);
        n->ef = n->c.ef && n->codec != NC_F32 ? calloc((size_t)n->P + 1, sizeof(float)) : nullptr;
        read_params(n, 0, np, n->g);
        for (int f = 0; f <= n->nfr; f++) {   /* fragments: parameter boundaries, about equal sizes */
            int i = 0;
            while (i < np && n->poff[i] < n->P * f / n->nfr) i++;
            n->fo[f] = f == n->nfr ? n->P : n->poff[i];
        }
        nwc_ckpt_extras(2, (nwc_ckpt_extra[]){{"net.global", n->P, n->g}, {"net.mom", n->P, n->m}});
    } else nwc_net_sync = !n->alone, S.n = n;
    /* resume from our own checkpoint */
    int have = 0;
    if (n->c.ckpt_dir) {
        mkdir(n->c.ckpt_dir, 0755);
        char p[1024];
        snprintf(p, sizeof p, "%s/latest.ckpt", n->c.ckpt_dir);
        for (int t = 0; t < 2 && !have; t++) {
            if (t) snprintf(p, sizeof p, "%s/prev.ckpt", n->c.ckpt_dir);
            if (access(p, R_OK)) continue;
            if (!nt_load_opt(p, opt) && get_meta(n)) have = 1, fprintf(stderr, "nwc net: resumed from %s: round %lld, step %lld\n", p, (long long)wround(n), (long long)n->step);
        }
    }
    if (n->c.mode == NT_NET_DILOCO && !have) read_params(n, 0, np, n->g);
    n->tstart = n->tlast = nn_now();
    if (n->alone) return n;
    /* (what the hello says - its kind, its own checkpoint's round - set before the I/O thread can send it: set after, a
       loaded machine's hello went out empty at round -1, the coordinator had the resumed node fetch the group's state from
       a peer itself waiting for the group to fill, and both waited out net_resume's deadline) */
    snprintf(W.info, sizeof W.info, "%s devices %d batch %lld", n->c.mode == NT_NET_SYNC ? "sync" : "diloco", nt_devices(), (long long)n->c.batch);
    W.established = have, W.round = wround(n);
    io_start(cfg->coord, 0);
    poke();
    pthread_mutex_lock(&W.mu);
    while (!W.welcomed) wwait(nn_now() + 0.2);
    const int wait = W.wait_state;
    wlog("joined %s: slot %d, group round %lld%s", W.hp, W.slot, (long long)W.gstep, wait ? ", fetching state" : "");
    pthread_mutex_unlock(&W.mu);
    if (wait) fetch_state(n);
    else {
        const int need = (int)envd("NWC_NET_MIN", 1);   /* starting together: wait for that many active nodes */
        pthread_mutex_lock(&W.mu);
        W.established = 1;
        if (W.nactive < need) wlog("waiting for %d nodes", need);
        while (W.nactive < need) wwait(nn_now() + 0.2);
        pthread_mutex_unlock(&W.mu);
    }
    return n;
}

int nt_net_more(nt_net *n)
{
    if (n->c.mode == NT_NET_SYNC) return n->step < n->c.steps;
    if (n->nfr == 1) return n->round < n->rounds;
    return n->step < n->c.steps;
}
int64_t nt_net_step(const nt_net *n) { return n->c.mode == NT_NET_SYNC || n->nfr > 1 ? n->step : n->round * n->c.H + n->inner; }
int nt_net_slot(const nt_net *n) { return n->alone ? 0 : W.slot; }
int64_t nt_net_samples(const nt_net *n) { return n->samples; }
double nt_net_loss(const nt_net *n) { return n->gloss; }
int64_t nt_net_sample(const nt_net *n, int64_t i)
{
    const int64_t slot = (n->alone ? 0 : W.slot) % n->c.slots, B = n->c.batch;
    int64_t k;
    if (n->c.mode == NT_NET_SYNC) k = (n->step * n->c.slots + slot) * B + i;
    else {
        const int64_t r = n->nfr == 1 ? n->round : n->step / n->c.H, j = n->nfr == 1 ? n->inner : n->step % n->c.H;
        k = ((r * n->c.slots + slot) * n->c.H + j) * B + i;
    }
    const int64_t N = n->c.dataset;
    if (N <= 0) return k;
    return perm(k % N, N, n->c.seed * 0x9e3779b97f4a7c15ull ^ mix((uint64_t)(k / N) + n->c.seed));
}

/* DiLoCo: start fragment f's sync: the pseudo-gradient global - local of its weights */
static void frag_start(nt_net *n, int f, int64_t samples)
{
    const int i0 = frag_p0(n, f), i1 = frag_p0(n, f + 1);
    const int64_t lo = n->fo[f], len = n->fo[f + 1] - lo;
    read_params(n, i0, i1, n->x);
    float *d = malloc((size_t)len * sizeof(float) + 4);
    for (int64_t i = 0; i < len; i++) d[i] = n->g[lo + i] - n->x[lo + i];
    n->fl[f].on = 1, n->fl[f].due = n->step + n->c.overlap, n->fl[f].samples = samples;
    if (n->c.overlap) n->fl[f].base = realloc(n->fl[f].base, (size_t)len * sizeof(float) + 4), memcpy(n->fl[f].base, n->x + lo, (size_t)len * sizeof(float));
    if (n->alone) {
        n->fl[f].k = calloc(1, sizeof(wcoll)), n->fl[f].k->res = d, n->fl[f].k->total = len, n->fl[f].k->ch = len ? len : 1, n->fl[f].k->nch = 1;
        n->fl[f].k->mask = calloc(1, 8), n->fl[f].k->mask[0] = 1;
        return;
    }
    wcoll *k = n->fl[f].k = wopen((uint64_t)n->rf[f] << 4 | (uint64_t)f, len, n->codec, (double)samples, n->lcnt ? n->lsum / n->lcnt : NAN, n->c.adapt);
    for (int c = 0; c < k->nch; c++) wpost(k, c, d, n->ef ? n->ef + lo : nullptr);
    free(d);
}
/* finish it: the outer step on the mean, the local weights onto the new global ones */
static void frag_finish(nt_net *n, int f)
{
    wcoll *k = n->fl[f].k;
    const int i0 = frag_p0(n, f), i1 = frag_p0(n, f + 1);
    const int64_t lo = n->fo[f], len = n->fo[f + 1] - lo;
    if (!n->alone && wwait_chunks(k, 0, k->nch, 1)) {   /* behind: the group's state instead */
        n->fl[f].on = 0;
        fetch_state(n);
        return;
    }
    const uint64_t me = 1ull << (n->alone ? 0 : W.slot);
    if (n->c.overlap) read_params(n, i0, i1, n->x);   /* (progress made while it was in flight) */
    const float lr = (float)n->c.outer_lr, mu = (float)n->c.outer_mom;
    float *g = n->g + lo, *m = n->m + lo, *x = n->x + lo, *b = n->fl[f].base;
    for (int c = 0; c < k->nch; c++) {
        const int in = (k->mask[c] & me) != 0;
        for (int64_t i = (int64_t)c * k->ch, e = i + k->ch < len ? i + k->ch : len; i < e; i++) {
            const float d = k->res[i], g0 = g[i];
            m[i] = mu * m[i] + d;
            g[i] = g0 - lr * (d + mu * m[i]);
            x[i] = g[i] + (x[i] - (in ? (b ? b[i] : x[i]) : g0));
        }
    }
    write_params(n, i0, i1, n->x);
    if (k->done) n->gloss = k->loss;
    if (n->alone) free(k->res), free(k->mask), free(k);
    else n->dmask = k->dmask, wclose(k);
    n->fl[f].on = 0, n->fl[f].k = nullptr, n->rf[f]++;
}

void nt_net_end_step(nt_net *n, double loss)
{
    n->samples += n->c.batch;
    if (n->alone) n->gloss = loss;
    if (n->c.mode == NT_NET_SYNC) n->lsum = loss, n->lcnt = !isnan(loss);   /* (sync: a step's loss rides on the next one's contribution) */
    else if (!isnan(loss)) n->lsum += loss, n->lcnt++;
    if (nn_chaos.on && nn_chaos.kill > 0 && nn_rand() < nn_chaos.kill) {
        wlog("chaos: killing myself at step %lld", (long long)n->step);
        fflush(stderr);
        raise(SIGKILL);
    }
    int boundary = 0;
    if (n->c.mode == NT_NET_SYNC) {
        if (S.k) {
            if (!S.resync && wwait_chunks(S.k, 0, S.k->nch, 1)) S.resync = 1;
            if (S.k->done) n->gloss = S.k->loss, n->dmask = S.k->dmask;
            wclose(S.k), S.k = nullptr;
        }
        n->step++, n->round = n->step, boundary = 1;
        if (S.resync || (!n->alone && W.resync)) S.resync = 0, fetch_state(n);
    } else {
        n->step++, n->inner++;
        for (int f = 0; f < n->nfr; f++)   /* overlapped syncs now due */
            if (n->fl[f].on && n->step >= n->fl[f].due) frag_finish(n, f);
        if (n->nfr == 1) {
            int close = n->inner >= n->c.H;
            if (!close && n->c.adapt && !n->alone) {
                pthread_mutex_lock(&W.mu);
                close = W.close_seen && W.close_key == ((uint64_t)n->rf[0] << 4);
                pthread_mutex_unlock(&W.mu);
            }
            if (close) {
                if (n->fl[0].on) frag_finish(n, 0);   /* (an overlap longer than a round) */
                frag_start(n, 0, (int64_t)n->inner * n->c.batch);
                if (!n->c.overlap) frag_finish(n, 0);
                n->round++, n->inner = 0, n->lsum = 0, n->lcnt = 0;
                boundary = 1;
            }
        } else {
            for (int f = 0; f < n->nfr; f++)
                if (n->step % n->c.H == (int64_t)(f + 1) * n->c.H / n->nfr % n->c.H) {
                    if (n->fl[f].on) frag_finish(n, f);
                    frag_start(n, f, (int64_t)n->c.H * n->c.batch);
                    if (!n->c.overlap) frag_finish(n, f);
                    if (f == n->nfr - 1) n->round++, n->lsum = 0, n->lcnt = 0, boundary = 1;
                }
        }
        if (!n->alone && W.resync) fetch_state(n);
    }
    if (!n->alone) {
        pthread_mutex_lock(&W.mu);
        W.round = wround(n);
        const int req = W.state_req;
        pthread_mutex_unlock(&W.mu);
        if (req && boundary && !in_flight(n)) donate(n);
    }
    if (boundary && !in_flight(n) && wround(n) % (n->c.ckpt_every > 0 ? n->c.ckpt_every : 1) == 0 && n->c.ckpt_every > 0) {
        /* NWC_CKPT_PUSH=1: a copy to the coordinator too, from the lowest slot of the last collective */
        const int push = getenv("NWC_CKPT_PUSH") && atoi(getenv("NWC_CKPT_PUSH")) && !n->alone && W.slot >= 0 && (n->dmask & -n->dmask) == 1ull << W.slot;
        checkpoint(n, push);
    }
    if (boundary && (n->c.verbose || getenv("NWC_NET_VERBOSE"))) {
        const double now = nn_now();
        wlog("step %lld round %lld loss %.5f group %.5f  %.1f ms a round, %.1f s waited, %.1f MB sent", (long long)n->step, (long long)wround(n), loss,
             n->gloss, (now - n->tlast) * 1e3, wait_s, W.bytes_out / 1e6);
        n->tlast = now;
    }
}

void nt_net_stop(nt_net *n)
{
    for (int f = 0; f < n->nfr; f++)
        if (n->fl[f].on) frag_finish(n, f);
    if (n->c.ckpt_dir) checkpoint(n, 0);
    ck_join(n);
    if (!n->alone) {
        wlog("done: step %lld round %lld, %lld samples, %.1f s, %.1f s waiting on the network, %.1f MB sent", (long long)n->step, (long long)wround(n),
             (long long)n->samples, nn_now() - n->tstart, wait_s, W.bytes_out / 1e6);
        wsend(NM_LEAVE, 0, 0, 0, 0, 0, 0, nullptr, 0, 0);
        io_stop();
    }
    nwc_net_sync = 0, S.n = nullptr;
    if (S.k) wclose(S.k), S.k = nullptr;
    free(S.off), free(S.vec), free(S.posted), S.off = nullptr, S.vec = nullptr, S.posted = nullptr, S.nar = 0, S.T = 0;
    nwc_ckpt_extras(0, nullptr);
    for (int f = 0; f < n->nfr; f++) free(n->fl[f].base);
    free(n->p), free(n->poff), free(n->g), free(n->m), free(n->x), free(n->ef), free(n);
}

/* ---- jobs: `nwc jobs HOST:PORT add CMD... | list | stop`, `nwc work HOST:PORT` ---- */
static void text_fn(void *ctx, nconn *c, const nhdr *h, const uint8_t *p)
{
    (void)c;
    if (h->type == NM_TEXT) *(char **)ctx = strndup((const char *)p, h->len);
}
int nwc_jobs_main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: nwc jobs HOST:PORT add CMD... | list | stop\n"); return 2; }
    signal(SIGPIPE, SIG_IGN);
    const int fd = nn_connect(argv[0], 5);
    if (fd < 0) { fprintf(stderr, "nwc jobs: cannot reach %s\n", argv[0]); return 1; }
    nconn c;
    nconn_init(&c, fd);
    if (!strcmp(argv[1], "add")) {
        char cmd[65536] = "";
        size_t l = 0;
        for (int i = 2; i < argc; i++) l += (size_t)snprintf(cmd + l, sizeof cmd - l, "%s%s", i > 2 ? " " : "", argv[i]);
        nconn_send(&c, NM_JOB_ADD, 0, 0, 0, 0, 0, 0, cmd, l, 0);
    } else if (!strcmp(argv[1], "list")) nconn_send(&c, NM_JOB_LIST, 0, 0, 0, 0, 0, 0, nullptr, 0, 0);
    else if (!strcmp(argv[1], "stop")) nconn_send(&c, NM_LEAVE, 0x53544f50, 0, 0, 0, 0, 0, nullptr, 0, 0);
    else { fprintf(stderr, "nwc jobs: unknown command %s\n", argv[1]); return 2; }
    char *t = nullptr;
    const double t0 = nn_now();
    while (!t && nn_now() < t0 + 10 && !c.err) {
        nconn_flush(&c);
        if (!strcmp(argv[1], "stop") && !nconn_want_write(&c)) break;
        struct pollfd pf = {c.fd, POLLIN, 0};
        poll(&pf, 1, 100);
        if (pf.revents) nconn_read(&c, text_fn, &t);
    }
    if (t) fputs(t, stdout), fputc(t[0] && t[strlen(t) - 1] != '\n' ? '\n' : 0, stdout), free(t);
    nconn_close(&c);
    return 0;
}
int nwc_work_main(int argc, char **argv)
{
    if (argc < 1) { fprintf(stderr, "usage: nwc work HOST:PORT\n"); return 2; }
    io_start(argv[0], 1);
    const char *wd = getenv("NWC_WORK_DIR") ? getenv("NWC_WORK_DIR") : ".";
    for (;;) {
        pthread_mutex_lock(&W.mu);
        W.job_reply = 0;
        while (!W.welcomed) wwait(nn_now() + 0.2);
        wsend_l(NM_JOB_GET, 0, 0, 0, 0, 0, 0, nullptr, 0, 0);
        pthread_mutex_unlock(&W.mu);
        poke();
        pthread_mutex_lock(&W.mu);
        const double t0 = nn_now();
        while (!W.job_reply && nn_now() < t0 + 10) wwait(t0 + 10);
        const int got = W.job_reply && W.job_cmd;
        char *cmd = got ? strdup(W.job_cmd) : nullptr;
        const int64_t id = W.job_id;
        if (got) W.job = id;
        pthread_mutex_unlock(&W.mu);
        if (!got) { usleep(1000000); continue; }
        char log[1024], ids[32];
        snprintf(log, sizeof log, "%s/job-%lld.log", wd, (long long)id), snprintf(ids, sizeof ids, "%lld", (long long)id);
        wlog("job %lld: %s", (long long)id, cmd);
        const pid_t pid = fork();
        if (pid == 0) {
            prctl(PR_SET_PDEATHSIG, SIGKILL);   /* (the job dies with its worker: it is queued again elsewhere) */
            setpgid(0, 0);
            const int fd = open(log, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd >= 0) dup2(fd, 1), dup2(fd, 2), close(fd);
            setenv("NWC_JOB_ID", ids, 1);
            unsetenv("NWC_NET");
            execl("/bin/sh", "sh", "-c", cmd, (char *)nullptr);
            _exit(127);
        }
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        const int code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        char tail[4096] = "";
        FILE *f = fopen(log, "rb");
        size_t tl = 0;
        if (f) {
            fseek(f, 0, SEEK_END);
            const long sz = ftell(f);
            fseek(f, sz > (long)sizeof tail - 1 ? sz - (long)sizeof tail + 1 : 0, SEEK_SET);
            tl = fread(tail, 1, sizeof tail - 1, f);
            fclose(f);
        }
        wlog("job %lld: exit %d", (long long)id, code);
        pthread_mutex_lock(&W.mu);
        W.job = -1;
        wsend_l(NM_JOB_DONE, (uint64_t)id, 0, 0, (uint64_t)code, 0, 0, tail, tl, 0);
        pthread_mutex_unlock(&W.mu);
        poke();
        free(cmd);
    }
}
