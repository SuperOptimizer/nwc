/* The coordinator (`nwc coord host:port [dir]`): rendezvous, membership, the hub of the collectives, state relay for joining
   nodes, a checkpoint store and a job queue. One thread, one poll loop over nonblocking connections (net.c).

   Membership: a worker says HELLO with a random uuid and the round it holds state for (or none). It gets a slot (0-63, the
   bit of its contributions in a mask). Members heartbeat; one silent for NWC_NET_TIMEOUT seconds, or disconnected for
   NWC_NET_GRACE, is gone. A worker without current state (new, returning, or behind) waits while the coordinator asks a
   donor (the active member with the lowest slot) for its state at the donor's next sync boundary and relays it; the
   joiner loads it, says READY and is in the rosters of the collectives from that round on. With no group at all a worker
   starts from the stored checkpoint (pushed by the workers, NWC_CKPT_PUSH), its own, or from scratch.

   Collectives: a key (round << 4 | fragment) names one; its vector is cut in chunks of a size the workers give. Each
   member's chunk is decoded and added, weighted, into the chunk's accumulator as it arrives; a chunk is final when every
   live member of the roster (the active members when it opened) has sent it, or at the straggler deadline
   (NWC_NET_STRAGGLE seconds after the first contribution) with whoever has, and its weighted mean is sent to every member
   at once, with the mask of who is in it. So a member dying mid-collective holds it up only until it is declared gone,
   and a straggler gets the result without its own part (sync DP: applies it anyway; DiLoCo: rebases its local progress
   onto it). Results stay cached a while for members that reconnect and resend. Nothing here needs to survive a restart of
   the coordinator: the workers reconnect and resend; a worker whose round the group has moved past fetches state.

   Jobs: `nwc jobs HOST:PORT add CMD | list` and `nwc work HOST:PORT` workers; a job whose worker is lost is queued again.
   The queue is journalled in dir/jobs.log and replayed on restart. */
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include "net.h"

enum { MAXM = 64, MAXC = 256, MAXCOLL = 40 };
enum { ST_FREE, ST_GONE, ST_JOINING, ST_ACTIVE, ST_JOBW };
static const char *const stname[] = {"free", "gone", "joining", "active", "jobs"};

typedef struct {
    int st, conn;            /* conn: index in C.c, -1 disconnected */
    uint64_t uuid;
    int64_t step;            /* round it reported */
    double last, gone_at, joined;
    char name[64], info[160];
    int64_t job;             /* job workers: the running job, -1 */
    int late;                /* missed a straggler deadline: not waited for until it contributes to an open collective */
} member;

typedef struct {
    int used, nch, codec, rcodec, adapt, complete;
    uint64_t key, roster, contributed;
    int64_t total, ch;
    double t0, lsum, lw, tdone;
    float *acc;
    double *w;
    uint64_t *got, *sent, done_sent;
    uint8_t **res;
    uint32_t *rlen;
    uint64_t *rmask;
    uint8_t *rc;             /* per chunk: the codec of res (a seed from a worker is f32) */
} coll;

typedef struct { int64_t id; char *cmd, *out; int st, tries, status; int slot; double t0; } job;   /* st 0 pending, 1 running, 2 done */

static struct {
    nconn *c[MAXC];
    int cm[MAXC];            /* the member of a connection, -1 */
    int nc;
    member m[MAXM];
    coll k[MAXCOLL];
    int64_t gstep;           /* the highest round any active member reported (-1: no group) */
    int64_t last_done[16];   /* per fragment: the latest completed round (-1) */
    double hb, timeout, grace, straggle, state_to;
    double settle_until;     /* after a start: contributions held back until the workers have reconnected */
    struct pend { struct pend *next; int s; nhdr h; uint8_t *p; } *pend, *pendt;
    /* state relay */
    int donor;               /* slot asked, -1 */
    double donor_t;
    uint8_t *blob;
    int64_t blob_total, blob_got, blob_step;
    int blob_src;            /* 0 donor, 1 pushed checkpoint */
    uint8_t *stored;         /* the latest checkpoint kept (pushed or relayed) */
    int64_t stored_len, stored_step;
    const char *dir;
    job *jobs;
    int njobs;
    int64_t next_job;
    double last_hb;
} C;

static void logf_(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void logf_(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[coord %.3f] ", nn_now());
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}
static double envd(const char *k, double d)
{
    const char *e = getenv(k);
    return e && *e ? atof(e) : d;
}

static nconn *mconn(int s) { return s >= 0 && C.m[s].conn >= 0 ? C.c[C.m[s].conn] : nullptr; }
static uint64_t live_mask(void)   /* active members not yet gone (connected, or within the grace) */
{
    uint64_t m = 0;
    for (int s = 0; s < MAXM; s++)
        if (C.m[s].st == ST_ACTIVE) m |= 1ull << s;
    return m;
}

/* ---- the stored checkpoint ---- */
static void store_blob(const uint8_t *b, int64_t n, int64_t step)
{
    if (C.stored && C.stored_step > step) return;
    free(C.stored);
    C.stored = malloc((size_t)n + 1), memcpy(C.stored, b, (size_t)n), C.stored_len = n, C.stored_step = step;
    if (!C.dir) return;
    char p[1024], q[1040];
    snprintf(p, sizeof p, "%s/latest.ckpt", C.dir), snprintf(q, sizeof q, "%s.tmp", p);
    FILE *f = fopen(q, "wb");
    if (!f) return;
    const int ok = fwrite(b, 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    if (ok) rename(q, p);
    snprintf(p, sizeof p, "%s/latest.step", C.dir);
    if ((f = fopen(p, "w"))) fprintf(f, "%lld\n", (long long)step), fclose(f);
}
static void send_blob(nconn *c, const uint8_t *b, int64_t n, int64_t step)
{
    const int64_t CHB = 1 << 20;
    if (!n) { nconn_send(c, NM_STATE, (uint64_t)step, 0, 0, 0, 0, 0, nullptr, 0, 0); return; }
    for (int64_t o = 0; o < n; o += CHB) nconn_send(c, NM_STATE, (uint64_t)step, (uint64_t)o, (uint64_t)n, 0, 0, 0, b + o, (size_t)(n - o < CHB ? n - o : CHB), 1);
}

/* ---- collectives ---- */
static coll *coll_find(uint64_t key)
{
    for (int i = 0; i < MAXCOLL; i++)
        if (C.k[i].used && C.k[i].key == key) return &C.k[i];
    return nullptr;
}
static void coll_free(coll *k)
{
    for (int c = 0; c < k->nch && k->res; c++) free(k->res[c]);
    free(k->acc), free(k->w), free(k->got), free(k->sent), free(k->res), free(k->rlen), free(k->rmask), free(k->rc);
    memset(k, 0, sizeof *k);
}
static coll *coll_new(uint64_t key, int64_t total, int64_t ch, int codec)
{
    coll *k = nullptr;
    for (int i = 0; i < MAXCOLL && !k; i++)
        if (!C.k[i].used) k = &C.k[i];
    if (!k) {   /* evict the oldest complete one */
        for (int i = 0; i < MAXCOLL; i++)
            if (C.k[i].complete && (!k || C.k[i].tdone < k->tdone)) k = &C.k[i];
        if (!k) return nullptr;
        coll_free(k);
    }
    k->used = 1, k->key = key, k->total = total, k->ch = ch, k->nch = (int)((total + ch - 1) / ch), k->codec = codec;
    k->rcodec = codec == NC_F32 || codec < 0 ? NC_F32 : NC_BF16;   /* (-1: a seed; the contributions' codec when they come) */
    k->acc = calloc((size_t)total + 1, sizeof *k->acc), k->w = calloc((size_t)k->nch + 1, sizeof *k->w);
    k->got = calloc((size_t)k->nch + 1, 8), k->sent = calloc((size_t)k->nch + 1, 8);
    k->res = calloc((size_t)k->nch + 1, sizeof *k->res), k->rlen = calloc((size_t)k->nch + 1, 4), k->rmask = calloc((size_t)k->nch + 1, 8);
    k->rc = malloc((size_t)k->nch + 1), memset(k->rc, k->rcodec, (size_t)k->nch + 1);
    k->roster = live_mask(), k->t0 = nn_now();
    for (int s = 0; s < MAXM; s++)
        if (C.m[s].late) k->roster &= ~(1ull << s);
    if (!k->acc) { fprintf(stderr, "nwc coord: out of memory (a collective of %lld elements)\n", (long long)total); exit(1); }
    return k;
}
static uint64_t pack_total(const coll *k) { return (uint64_t)k->total | (uint64_t)(k->ch / 256) << 40; }
static void send_chunk(const coll *k, int c, int s)
{
    nconn *x = mconn(s);
    if (!x) return;
    double w = k->w[c];
    uint64_t wb;
    memcpy(&wb, &w, 8);
    nconn_send(x, NM_RESULT, k->key, (uint64_t)((int64_t)c * k->ch), pack_total(k), k->rmask[c], wb, k->rc[c] << 8, k->res[c], k->rlen[c], 1);
    k->sent[c] |= 1ull << s;
}
static void send_done(coll *k, int s)
{
    nconn *x = mconn(s);
    if (!x) return;
    double l = k->lw > 0 ? k->lsum / k->lw : NAN;
    uint64_t lb;
    memcpy(&lb, &l, 8);
    int nslots = 0;
    for (int i = 0; i < MAXM; i++)
        if (C.m[i].st == ST_ACTIVE || C.m[i].st == ST_JOINING) nslots = i + 1;
    nconn_send(x, NM_DONE, k->key, (uint64_t)nslots, pack_total(k), k->contributed, lb, 0, nullptr, 0, 0);
    k->done_sent |= 1ull << s;
}
static void finalize(coll *k, int c)
{
    const int64_t lo = (int64_t)c * k->ch, n = (lo + k->ch < k->total ? lo + k->ch : k->total) - lo;
    float *a = k->acc + lo;
    const float inv = k->w[c] > 0 ? (float)(1 / k->w[c]) : 0;
    for (int64_t i = 0; i < n; i++) a[i] *= inv;
    k->res[c] = malloc(nn_codec_bytes(k->rcodec, n) + 1), k->rlen[c] = (uint32_t)nn_codec_bytes(k->rcodec, n);
    nn_encode(k->rcodec, a, nullptr, n, k->res[c]);
    k->rmask[c] = k->got[c];
    for (int s = 0; s < MAXM; s++)
        if (C.m[s].st == ST_ACTIVE || (k->got[c] >> s & 1)) send_chunk(k, c, s);
}
static void coll_check(coll *k)
{
    if (k->complete) return;
    const uint64_t need = k->roster & live_mask();
    const int late = C.straggle > 0 && k->contributed && nn_now() > k->t0 + C.straggle;
    int left = 0;
    for (int c = 0; c < k->nch; c++) {
        if (k->res[c]) continue;
        if (k->got[c] && ((k->got[c] & need) == need || late)) finalize(k, c);
        else left++;
    }
    if (left) return;
    k->complete = 1, k->tdone = nn_now();
    const int r = (int)(k->key >> 4), f = (int)(k->key & 15);
    if (r > C.last_done[f]) C.last_done[f] = r;
    for (int s = 0; s < MAXM && late; s++)
        if ((k->roster & ~k->contributed & live_mask()) >> s & 1) C.m[s].late = 1;
    if (late && (k->roster & ~k->contributed & live_mask()))
        logf_("collective %llu: straggler deadline, done without %llx", (unsigned long long)k->key, (unsigned long long)(k->roster & ~k->contributed & live_mask()));
    for (int s = 0; s < MAXM; s++)
        if (C.m[s].st == ST_ACTIVE || (k->contributed >> s & 1)) send_done(k, s);
}
/* after a restart of the coordinator, a worker sends the result of the last collective it finished: a node still waiting
   for it gets those bytes, as the others did (see settle) */
static void on_seed(int s, const nhdr *h, const uint8_t *p)
{
    const int64_t total = (int64_t)(h->total & ((1ull << 40) - 1)), ch = (int64_t)(h->total >> 40) * 256;
    coll *k = coll_find(h->key);
    if (!k && (ch <= 0 || total <= 0 || !(k = coll_new(h->key, total, ch, -1)))) return;
    const int c = (int)((int64_t)h->off / k->ch);
    if (k->total != total || k->ch != ch || (int64_t)h->off % k->ch || c >= k->nch || k->res[c]) return;
    const int64_t lo = (int64_t)c * k->ch, n = (lo + k->ch < k->total ? lo + k->ch : k->total) - lo;
    if (h->len != nn_codec_bytes(NC_F32, n)) return;
    k->res[c] = malloc(h->len + 1), memcpy(k->res[c], p, h->len), k->rlen[c] = h->len, k->rc[c] = NC_F32, k->rmask[c] = h->a, k->w[c] = 1;
    k->contributed |= h->a, k->got[c] |= h->a;
    (void)s;
    for (int o = 0; o < MAXM; o++)
        if (C.m[o].st == ST_ACTIVE && (k->got[c] >> o & 1) && !(k->rmask[c] >> o & 1)) send_chunk(k, c, o);
    coll_check(k);
}

static void on_contrib(int s, const nhdr *h, const uint8_t *p)
{
    member *m = &C.m[s];
    const uint64_t key = h->key;
    const int64_t r = (int64_t)(key >> 4), f = (int64_t)(key & 15), total = (int64_t)(h->total & ((1ull << 40) - 1)), ch = (int64_t)(h->total >> 40) * 256;
    const int codec = h->flags >> 8 & 15;
    if (m->st != ST_ACTIVE) return;
    if (r > m->step) m->step = r;
    if (r > C.gstep) C.gstep = r;
    coll *k = coll_find(key);
    if (!k) {
        if (r <= C.last_done[f]) {   /* the group is past this round and has forgotten it */
            logf_("slot %d (%s) contributed to round %lld, done and gone: resync", s, m->name, (long long)r);
            nconn_send(mconn(s), NM_RESYNC, key, 0, 0, 0, 0, 0, nullptr, 0, 0);
            m->st = ST_JOINING, m->step = -1;
            return;
        }
        if (ch <= 0 || total <= 0 || !(k = coll_new(key, total, ch, codec))) return;
    }
    if (k->codec < 0) k->codec = codec;
    if (total != k->total || ch != k->ch || codec != k->codec) {
        logf_("slot %d: collective %llu shape mismatch (%lld/%lld vs %lld/%lld): ignored", s, (unsigned long long)key, (long long)total, (long long)ch,
              (long long)k->total, (long long)k->ch);
        return;
    }
    const int c = (int)((int64_t)h->off / k->ch);
    if ((int64_t)h->off % k->ch || c >= k->nch) return;
    const int64_t lo = (int64_t)c * k->ch, n = (lo + k->ch < k->total ? lo + k->ch : k->total) - lo;
    if (h->len != nn_codec_bytes(codec, n)) return;
    if (!k->contributed) k->t0 = nn_now();
    if (k->res[c]) {   /* already final (a straggler, or a resend): send it again, the first may have come before it looked */
        send_chunk(k, c, s);
        if (k->complete && c == k->nch - 1) send_done(k, s);
        return;
    }
    if (k->got[c] >> s & 1) return;   /* (a resend) */
    if (m->late) m->late = 0, logf_("slot %d (%s) caught up at round %lld", s, m->name, (long long)r);
    double w, l;
    memcpy(&w, &h->a, 8), memcpy(&l, &h->b, 8);
    if (!(w > 0)) w = 1;
    nn_decode_add(codec, p, n, (float)w, k->acc + lo);
    k->w[c] += w, k->got[c] |= 1ull << s, k->roster |= 1ull << s;
    if (!(k->contributed >> s & 1)) {
        k->contributed |= 1ull << s;
        if (!isnan(l)) k->lsum += w * l, k->lw += w;
        if ((h->flags & NF_ADAPT) && k->contributed == 1ull << s)   /* the first: tell the others to close the round */
            for (int o = 0; o < MAXM; o++)
                if (o != s && C.m[o].st == ST_ACTIVE && mconn(o)) nconn_send(mconn(o), NM_CLOSE, key, 0, 0, 0, 0, 0, nullptr, 0, 0);
    }
    coll_check(k);
}

/* ---- membership ---- */
static void pick_donor(void)
{
    int want = 0, best = -1;
    for (int s = 0; s < MAXM; s++) want |= C.m[s].st == ST_JOINING && C.m[s].step != -2 && mconn(s);
    if (!want || (C.donor >= 0 && C.m[C.donor].st == ST_ACTIVE && mconn(C.donor) && nn_now() < C.donor_t + C.state_to)) return;
    if (C.donor >= 0 && C.blob_src == 0) C.blob_got = 0, C.blob_total = 0;   /* (a donor lost mid-transfer) */
    C.donor = -1;
    for (int s = 0; s < MAXM && best < 0; s++)
        if (C.m[s].st == ST_ACTIVE && mconn(s)) best = s;
    if (best < 0) {   /* no group: the stored checkpoint, or start fresh */
        for (int s = 0; s < MAXM; s++) {
            if (C.m[s].st != ST_JOINING || C.m[s].step == -2 || !mconn(s)) continue;
            if (C.stored) logf_("slot %d (%s): no group; sending the stored checkpoint (round %lld)", s, C.m[s].name, (long long)C.stored_step),
                          send_blob(mconn(s), C.stored, C.stored_len, C.stored_step);
            else logf_("slot %d (%s): no group and no checkpoint: start", s, C.m[s].name), send_blob(mconn(s), nullptr, 0, -1);
            C.m[s].st = ST_JOINING, C.m[s].step = -2;   /* (-2: sent, waiting for READY) */
        }
        return;
    }
    C.donor = best, C.donor_t = nn_now();
    logf_("asking slot %d (%s) for its state", best, C.m[best].name);
    nconn_send(mconn(best), NM_STATE_REQ, 0, 0, 0, 0, 0, 0, nullptr, 0, 0);
}
static void member_gone(int s, const char *why)
{
    member *m = &C.m[s];
    if (m->st == ST_FREE || m->st == ST_GONE) return;
    logf_("slot %d (%s) gone: %s", s, m->name, why);
    if (m->st == ST_JOBW && m->job >= 0)
        for (int j = 0; j < C.njobs; j++)
            if (C.jobs[j].id == m->job && C.jobs[j].st == 1) C.jobs[j].st = 0, C.jobs[j].tries++, logf_("job %lld queued again", (long long)C.jobs[j].id);
    m->st = ST_GONE, m->job = -1;
    if (m->conn >= 0) C.c[m->conn]->err = 1;
    if (C.donor == s) C.donor = -1;
    for (int i = 0; i < MAXCOLL; i++)
        if (C.k[i].used) coll_check(&C.k[i]);
}

static void reply_text(nconn *c, const char *t) { nconn_send(c, NM_TEXT, 0, 0, 0, 0, 0, 0, t, strlen(t) + 1, 0); }

static void jlog(const char *fmt, long long id, const char *s)
{
    if (!C.dir) return;
    char p[1024];
    snprintf(p, sizeof p, "%s/jobs.log", C.dir);
    FILE *f = fopen(p, "a");
    if (!f) return;
    fprintf(f, fmt, id, s), fputc('\n', f);
    fclose(f);
}
static job *job_add(int64_t id, const char *cmd)
{
    C.jobs = realloc(C.jobs, (size_t)(C.njobs + 1) * sizeof *C.jobs);
    job *j = &C.jobs[C.njobs++];
    *j = (job){id, strdup(cmd), nullptr, 0, 0, 0, -1, 0};
    if (id >= C.next_job) C.next_job = id + 1;
    return j;
}
static void jobs_load(void)
{
    if (!C.dir) return;
    char p[1024], line[65536];
    snprintf(p, sizeof p, "%s/jobs.log", C.dir);
    FILE *f = fopen(p, "r");
    if (!f) return;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        long long id;
        int n = 0;
        if (line[0] == 'A' && sscanf(line, "A %lld %n", &id, &n) == 1) job_add(id, line + n);
        else if (line[0] == 'D' && sscanf(line, "D %lld %n", &id, &n) == 1)
            for (int j = 0; j < C.njobs; j++)
                if (C.jobs[j].id == id) C.jobs[j].st = 2, C.jobs[j].status = atoi(line + n);
    }
    fclose(f);
    logf_("%d jobs from the journal", C.njobs);
}

/* a run (re)starts from a node's state with no group: forget the rounds of before */
static void new_epoch(int64_t step)
{
    for (int i = 0; i < MAXCOLL; i++)
        if (C.k[i].used) coll_free(&C.k[i]);
    for (int f = 0; f < 16; f++) C.last_done[f] = step - 1;
    C.gstep = step;
    logf_("group starts at round %lld", (long long)step);
}

static void on_frame(void *ctx, nconn *c, const nhdr *h, const uint8_t *p)
{
    const int ci = (int)(intptr_t)ctx;
    int s = C.cm[ci];
    if (s >= 0) C.m[s].last = nn_now();
    switch (h->type) {
    case NM_HELLO: {
        const int64_t step = (int64_t)h->a;
        const int jobw = h->b >> 16 & 1, want = (int)(h->b >> 8 & 0xff) - 1;
        s = -1;
        for (int i = 0; i < MAXM && s < 0; i++)
            if (C.m[i].st != ST_FREE && C.m[i].uuid == h->key) s = i;
        const int known = s >= 0 && C.m[s].st != ST_GONE;
        if (s < 0 && want >= 0 && want < MAXM && (C.m[want].st == ST_FREE || C.m[want].st == ST_GONE)) s = want;
        for (int i = 0; i < MAXM && s < 0; i++)
            if (C.m[i].st == ST_FREE) s = i;
        for (int i = 0; i < MAXM && s < 0; i++)
            if (C.m[i].st == ST_GONE) s = i;
        if (s < 0) { reply_text(c, "full"), c->err = 1; return; }
        member *m = &C.m[s];
        if (known && m->conn >= 0 && m->conn != ci) C.c[m->conn]->err = 1, C.cm[m->conn] = -1;   /* (its old connection) */
        if (!known) *m = (member){0}, m->job = -1, m->joined = nn_now();
        m->uuid = h->key, m->conn = ci, m->last = nn_now(), C.cm[ci] = s;
        const char *nm = (const char *)p;
        snprintf(m->name, sizeof m->name, "%s", h->len ? nm : "?");
        if (h->len > strlen(nm) + 1) snprintf(m->info, sizeof m->info, "%s", nm + strlen(nm) + 1);
        for (int i = 0; i < MAXCOLL; i++)   /* what was sent on the old connection may be lost */
            if (C.k[i].used) {
                C.k[i].done_sent &= ~(1ull << s);
                for (int cc = 0; cc < C.k[i].nch; cc++) C.k[i].sent[cc] &= ~(1ull << s);
            }
        int wait = 0;
        if (jobw) {
            m->st = ST_JOBW;
            const int64_t run = (int64_t)(h->b >> 32) - 1;
            if (known && m->job >= 0 && m->job != run)   /* (its report was lost) */
                for (int j = 0; j < C.njobs; j++)
                    if (C.jobs[j].id == m->job && C.jobs[j].st == 1) C.jobs[j].st = 0, C.jobs[j].tries++, m->job = -1;
            if (run >= 0)
                for (int j = 0; j < C.njobs; j++)
                    if (C.jobs[j].id == run && C.jobs[j].st != 2) C.jobs[j].st = 1, C.jobs[j].slot = s, m->job = run;
        } else if (known && (m->st == ST_ACTIVE || m->st == ST_JOINING)) {
            wait = m->st == ST_JOINING;
            if (wait) m->step = -1;   /* (any state sent on the old connection is lost: send again) */
            else if (step > C.gstep) C.gstep = step;
        } else {
            const int group = (live_mask() & ~(1ull << s)) != 0;
            int fresh = C.gstep <= 0;   /* a group that has not finished a collective yet: nodes from scratch start with it */
            for (int f = 0; f < 16; f++) fresh &= C.last_done[f] < 0;
            if (step < 0 && group && fresh) m->st = ST_ACTIVE, m->step = 0;
            else if (step >= 0 && group && step >= C.gstep - 1) {
                m->st = ST_ACTIVE, m->step = step;
                if (step > C.gstep) C.gstep = step;
            } else if (!group && !(C.stored && C.stored_step > step)) {   /* the first node of a run: from its state, or from scratch */
                m->st = ST_ACTIVE, m->step = step < 0 ? 0 : step;
                new_epoch(m->step);
            } else m->st = ST_JOINING, m->step = -1, wait = 1;
        }
        logf_("slot %d: %s (%s) %s, round %lld%s", s, m->name, m->info, known ? "reconnected" : "joined", (long long)step,
              wait ? ", waiting for state" : m->st == ST_ACTIVE ? ", active" : "");
        nconn_send(c, NM_WELCOME, h->key, (uint64_t)wait, nn_now() < C.settle_until, (uint64_t)s, (uint64_t)C.gstep, 0, nullptr, 0, 0);
        const uint64_t na = (uint64_t)__builtin_popcountll(live_mask());   /* (the group's size to everyone: NWC_NET_MIN) */
        for (int i = 0; i < C.nc; i++)
            if (C.cm[i] >= 0) nconn_send(C.c[i], NM_HB, 0, 0, 0, (uint64_t)C.gstep, na, 0, nullptr, 0, 0);
        if (wait) pick_donor();
        break;
    }
    case NM_HB:
        if (s >= 0 && C.m[s].st == ST_ACTIVE && (int64_t)h->a > C.m[s].step) C.m[s].step = (int64_t)h->a;
        break;
    case NM_CONTRIB:
        if (s < 0) break;
        if (nn_now() < C.settle_until) {   /* (held back: replayed after the settling) */
            struct pend *q = calloc(1, sizeof *q);
            q->s = s, q->h = *h, q->p = malloc(h->len + 1), memcpy(q->p, p, h->len);
            if (C.pendt) C.pendt->next = q;
            else C.pend = q;
            C.pendt = q;
        } else on_contrib(s, h, p);
        break;
    case NM_RESULT:
        if (s >= 0) on_seed(s, h, p);
        break;
    case NM_STATE:
    case NM_CKPT:
        if (s < 0) break;
        if (h->type == NM_STATE && s != C.donor) break;
        if (h->off == 0) free(C.blob), C.blob = malloc(h->total + 1), C.blob_total = (int64_t)h->total, C.blob_got = 0, C.blob_step = (int64_t)h->key,
                         C.blob_src = h->type == NM_CKPT;
        if (!C.blob || (int64_t)h->total != C.blob_total || (int64_t)(h->off + h->len) > C.blob_total || (int64_t)h->key != C.blob_step) break;
        memcpy(C.blob + h->off, p, h->len), C.blob_got += h->len;
        if (C.blob_got == C.blob_total) {
            logf_("%s from slot %d: %lld bytes, round %lld", h->type == NM_STATE ? "state" : "checkpoint", s, (long long)C.blob_total, (long long)C.blob_step);
            if (h->type == NM_CKPT) store_blob(C.blob, C.blob_total, C.blob_step);
            if (h->type == NM_STATE) {
                for (int j = 0; j < MAXM; j++)
                    if (C.m[j].st == ST_JOINING && mconn(j)) send_blob(mconn(j), C.blob, C.blob_total, C.blob_step), C.m[j].step = -2;
                C.donor = -1;
            }
            free(C.blob), C.blob = nullptr, C.blob_got = C.blob_total = 0;
        }
        break;
    case NM_READY:
        if (s < 0 || C.m[s].st != ST_JOINING) break;
        if (!live_mask()) new_epoch((int64_t)h->a);
        C.m[s].st = ST_ACTIVE, C.m[s].step = (int64_t)h->a;
        if ((int64_t)h->a > C.gstep) C.gstep = (int64_t)h->a;
        for (int i = 0; i < MAXCOLL; i++)
            if (C.k[i].used && !C.k[i].complete && (int64_t)(C.k[i].key >> 4) >= (int64_t)h->a) C.k[i].roster |= 1ull << s;
        logf_("slot %d (%s) ready at round %lld, %.2f s after joining", s, C.m[s].name, (long long)h->a, nn_now() - C.m[s].joined);
        C.m[s].joined = nn_now();
        break;
    case NM_LEAVE:
        if (s >= 0) member_gone(s, "left"), C.m[s].st = ST_FREE, C.m[s].conn = -1, C.cm[ci] = -1;
        if (h->key == 0x53544f50) exit(0);   /* "STOP" (tests) */
        break;
    case NM_JOB_ADD: {
        char cmd[65536];
        snprintf(cmd, sizeof cmd, "%.*s", (int)h->len, (const char *)p);
        for (char *q = cmd; *q; q++)
            if (*q == '\n') *q = ' ';
        job *j = job_add(C.next_job, cmd);
        jlog("A %lld %s", (long long)j->id, cmd);
        char t[32];
        snprintf(t, sizeof t, "%lld", (long long)j->id);
        reply_text(c, t);
        break;
    }
    case NM_JOB_GET: {
        if (s < 0) break;
        job *j = nullptr;
        for (int i = 0; i < C.njobs && !j; i++)
            if (C.jobs[i].st == 0) j = &C.jobs[i];
        if (!j) { nconn_send(c, NM_JOB, 0, 0, 0, 0, 0, 0, nullptr, 0, 0); break; }
        j->st = 1, j->slot = s, j->t0 = nn_now(), C.m[s].job = j->id;
        logf_("job %lld to slot %d (%s): %s", (long long)j->id, s, C.m[s].name, j->cmd);
        nconn_send(c, NM_JOB, (uint64_t)j->id, 0, 0, 0, 0, 0, j->cmd, strlen(j->cmd), 0);
        break;
    }
    case NM_JOB_DONE:
        for (int i = 0; i < C.njobs; i++)
            if (C.jobs[i].id == (int64_t)h->key && C.jobs[i].st != 2) {
                job *j = &C.jobs[i];
                j->st = 2, j->status = (int)h->a, free(j->out), j->out = strndup((const char *)p, h->len);
                char st[16];
                snprintf(st, sizeof st, "%d", j->status);
                jlog("D %lld %s", (long long)j->id, st);
                logf_("job %lld done, status %d", (long long)j->id, j->status);
            }
        if (s >= 0) C.m[s].job = -1;
        break;
    case NM_JOB_LIST: {
        size_t cap = 4096, n = 0;
        char *t = malloc(cap);
        t[0] = 0;
#define ADD(...) do { int w_ = snprintf(nullptr, 0, __VA_ARGS__); while (n + (size_t)w_ + 1 > cap) t = realloc(t, cap *= 2); n += (size_t)sprintf(t + n, __VA_ARGS__); } while (0)
        for (int i = 0; i < MAXM; i++)
            if (C.m[i].st != ST_FREE) ADD("member %d %s %s round %lld %s\n", i, stname[C.m[i].st], C.m[i].name, (long long)C.m[i].step, C.m[i].info);
        for (int i = 0; i < C.njobs; i++) {
            const job *j = &C.jobs[i];
            const char *o = j->out ? j->out : "";
            const char *last = o + strlen(o);
            while (last > o && last[-1] == '\n') last--;
            const char *b = last;
            while (b > o && b[-1] != '\n') b--;
            ADD("job %lld %s%s tries %d status %d: %s | %.*s\n", (long long)j->id, j->st == 0 ? "pending" : j->st == 1 ? "running on " : "done",
                j->st == 1 ? C.m[j->slot].name : "", j->tries, j->status, j->cmd, (int)(last - b), b);
        }
#undef ADD
        reply_text(c, t);
        free(t);
        break;
    }
    default: break;
    }
}

static void conn_drop(int i)
{
    const int s = C.cm[i];
    if (s >= 0 && C.m[s].conn == i) {
        C.m[s].conn = -1, C.m[s].gone_at = nn_now();
        if (C.donor == s) C.donor = -1;   /* (its state was cut off: ask again) */
        if (C.m[s].st != ST_GONE && C.m[s].st != ST_FREE) logf_("slot %d (%s) disconnected", s, C.m[s].name);
    }
    nconn_close(C.c[i]), free(C.c[i]);
    C.c[i] = C.c[C.nc - 1], C.cm[i] = C.cm[C.nc - 1], C.nc--;
    if (i < C.nc && C.cm[i] >= 0) C.m[C.cm[i]].conn = i;
}

int nwc_coord_main(const char *hp, const char *dir)
{
    signal(SIGPIPE, SIG_IGN);
    nn_chaos_init(0);
    nn_chaos.kill = nn_chaos.delay = 0;
    int lfd = getenv("NWC_COORD_FD") ? atoi(getenv("NWC_COORD_FD")) : -1;   /* (tests: a socket bound and listening already) */
    if (lfd >= 0) nn_sockopts(lfd);
    else lfd = nn_listen(hp);
    for (int i = 0; i < 40 && lfd < 0 && errno == EADDRINUSE; i++) usleep(250000), lfd = nn_listen(hp);   /* (a previous one exiting) */
    if (lfd < 0) { fprintf(stderr, "nwc coord: cannot listen on %s: %s\n", hp, strerror(errno)); return 1; }
    C.gstep = -1, C.donor = -1, C.dir = dir;
    for (int f = 0; f < 16; f++) C.last_done[f] = -1;
    C.hb = envd("NWC_NET_HB", 1), C.timeout = envd("NWC_NET_TIMEOUT", 10), C.grace = envd("NWC_NET_GRACE", 3);
    C.straggle = envd("NWC_NET_STRAGGLE", 60), C.state_to = envd("NWC_NET_STATE_TIMEOUT", 300);
    C.settle_until = nn_now() + envd("NWC_NET_SETTLE", 3);
    for (int s = 0; s < MAXM; s++) C.m[s].conn = -1, C.m[s].job = -1;
    if (dir) {
        mkdir(dir, 0755);
        jobs_load();
        char p[1024];
        snprintf(p, sizeof p, "%s/latest.ckpt", dir);
        FILE *f = fopen(p, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            const long n = ftell(f);
            fseek(f, 0, SEEK_SET);
            C.stored = malloc((size_t)n + 1);
            if (fread(C.stored, 1, (size_t)n, f) == (size_t)n) C.stored_len = n;
            else free(C.stored), C.stored = nullptr;
            fclose(f);
            snprintf(p, sizeof p, "%s/latest.step", dir);
            if (C.stored && (f = fopen(p, "r"))) {
                long long st = 0;
                if (fscanf(f, "%lld", &st) == 1) C.stored_step = st;
                fclose(f);
            }
            if (C.stored) logf_("stored checkpoint: round %lld, %lld bytes", (long long)C.stored_step, (long long)C.stored_len);
        }
    }
    logf_("listening on %s", hp);
    struct pollfd pf[MAXC + 1];
    const double hs_to = envd("NWC_NET_HANDSHAKE", 5);
    for (;;) {
        pf[0] = (struct pollfd){lfd, POLLIN, 0};
        for (int i = 0; i < C.nc; i++) pf[i + 1] = (struct pollfd){C.c[i]->fd, (short)(POLLIN | (nconn_want_write(C.c[i]) ? POLLOUT : 0)), 0};
        poll(pf, (nfds_t)C.nc + 1, 50);
        const int n0 = C.nc;
        if (pf[0].revents & POLLIN)
            for (int fd; C.nc < MAXC && (fd = accept(lfd, nullptr, nullptr)) >= 0;) {
                nn_sockopts(fd);
                nconn *c = calloc(1, sizeof *c);
                nconn_init(c, fd);
                snprintf(c->peer, sizeof c->peer, "conn%d", fd);
                C.c[C.nc] = c, C.cm[C.nc++] = -1;
            }
        for (int i = 0; i < n0; i++)
            if (pf[i + 1].revents & (POLLIN | POLLHUP | POLLERR)) nconn_read(C.c[i], on_frame, (void *)(intptr_t)i);
        const double now = nn_now();
        if (now > C.last_hb + C.hb) {
            C.last_hb = now;
            const uint64_t na = (uint64_t)__builtin_popcountll(live_mask());
            for (int i = 0; i < C.nc; i++)
                if (C.cm[i] >= 0) nconn_send(C.c[i], NM_HB, 0, 0, 0, (uint64_t)C.gstep, na, 0, nullptr, 0, 0);
        }
        for (int i = C.nc - 1; i >= 0; i--) {   /* strays: no valid frame (not nwc, or another job's token) soon, or a client gone quiet */
            nconn *c = C.c[i];
            if (C.cm[i] < 0 && now > c->last_rx + (c->ok ? 60 : hs_to)) {
                fprintf(stderr, "nwc coord: dropping %s: %s\n", c->peer, c->ok ? "idle" : "no valid frame (not this job's peer)");
                c->err = 1;
            }
        }
        for (int s = 0; s < MAXM; s++) {
            member *m = &C.m[s];
            if (m->st == ST_FREE || m->st == ST_GONE) continue;
            if (m->conn < 0 && now > m->gone_at + C.grace) member_gone(s, "disconnected");
            else if (m->conn >= 0 && now > m->last + C.timeout) member_gone(s, "heartbeat timeout");
        }
        if (C.pend && now >= C.settle_until) {
            for (struct pend *q = C.pend, *nx; q; q = nx) {
                nx = q->next;
                if (C.m[q->s].st == ST_ACTIVE) on_contrib(q->s, &q->h, q->p);
                free(q->p), free(q);
            }
            C.pend = C.pendt = nullptr;
        }
        for (int i = 0; i < MAXCOLL; i++)
            if (C.k[i].used && !C.k[i].complete) coll_check(&C.k[i]);
        pick_donor();
        for (int i = 0; i < C.nc; i++) nconn_flush(C.c[i]);
        for (int i = C.nc - 1; i >= 0; i--)
            if (C.c[i]->err) conn_drop(i);
    }
}
