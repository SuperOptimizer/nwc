/* Multi-node transport: TCP with nwc's own framing (net.h). Nonblocking connections, chunked frames with a 64-bit
   checksum, control frames ahead of bulk ones, optional zstd / lz4 payload compression, the collective codecs (f32, bf16,
   block-scaled fp8 e4m3, with error feedback) and fault injection (NWC_NET_CHAOS). Nothing here knows about training:
   the coordinator (coord.c) and the workers (mnode.c) build on it. Another transport (RDMA) would replace nconn_*. */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <lz4.h>
#include <zstd.h>
#include "net.h"

uint64_t nn_hash(const void *p, size_t n, uint64_t h)
{
    const uint8_t *b = p;
    const uint64_t K = 0x9e3779b97f4a7c15ull;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {   /* four lanes: the multiplies overlap */
        uint64_t w[4];
        memcpy(w, b + i, 32);
        h = (h ^ w[0]) * K, h ^= h >> 29;
        h = (h ^ w[1]) * K, h ^= h >> 31;
        h = (h ^ w[2]) * K, h ^= h >> 29;
        h = (h ^ w[3]) * K, h ^= h >> 31;
    }
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, b + i, 8);
        h = (h ^ w) * K, h ^= h >> 29;
    }
    for (; i < n; i++) h = (h ^ b[i]) * K;
    return h ^ (h >> 32);
}

/* The job token (NWC_NET_TOKEN, any string; unset: none) is folded into the seed of every frame's checksum: a peer of
   another job or run, or anything that is not nwc, fails its very first frame and is dropped at once. */
static uint64_t token_seed(void)
{
    const char *t = getenv("NWC_NET_TOKEN");
    return 0x6e7763 ^ (t && *t ? nn_hash(t, strlen(t), 0x746f6b656e) : 0);
}

double nn_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* ---- fault injection ---- */
nchaos nn_chaos;
static int chaos_worker;
double nn_rand(void)
{
    uint64_t x = nn_chaos.s += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull, x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return (double)((x ^ (x >> 31)) >> 11) / 9007199254740992.0;
}
void nn_chaos_init(int worker)
{
    chaos_worker = worker;
    const char *e = getenv("NWC_NET_CHAOS");
    nn_chaos = (nchaos){0};
    nn_chaos.s = (uint64_t)getpid() * 0x2545f4914f6cdd1dull ^ (uint64_t)(nn_now() * 1e6);
    if (!e || !*e) return;
    char *s = strdup(e), *save = nullptr;
    for (char *t = strtok_r(s, ",", &save); t; t = strtok_r(nullptr, ",", &save)) {
        char *v = strchr(t, '=');
        if (!v) continue;
        *v++ = 0;
        const double x = atof(v);
        if (!strcmp(t, "drop")) nn_chaos.drop = x;
        else if (!strcmp(t, "delay")) nn_chaos.delay = x;
        else if (!strcmp(t, "kill")) nn_chaos.kill = x;
        else if (!strcmp(t, "corrupt")) nn_chaos.corrupt = x;
        else if (!strcmp(t, "seed")) nn_chaos.s = (uint64_t)atoll(v) * 0x9e3779b97f4a7c15ull + (uint64_t)getpid();
    }
    free(s);
    nn_chaos.on = 1;
}

/* ---- connections ---- */
void nconn_init(nconn *c, int fd)
{
    memset(c, 0, sizeof *c);
    c->fd = fd, c->last_rx = nn_now();
}
static void fq_free(nframe *f)
{
    while (f) {
        nframe *n = f->next;
        free(f->p), free(f), f = n;
    }
}
void nconn_close(nconn *c)
{
    if (c->fd >= 0) close(c->fd);
    c->fd = -1;
    fq_free(c->hi), fq_free(c->lo);
    if (c->cur) free(c->cur->p), free(c->cur);
    free(c->inbuf);
    c->hi = c->hit = c->lo = c->lot = c->cur = nullptr, c->inbuf = nullptr, c->qbytes = 0, c->inh = c->inp = 0;
}

static int zlevel = -2, lz4on = -1;
void nconn_send(nconn *c, int type, uint64_t key, uint64_t off, uint64_t total, uint64_t a, uint64_t b, int flags, const void *p, size_t len, int bulk)
{
    if (zlevel == -2) {
        const char *e = getenv("NWC_NET_ZSTD");
        zlevel = e && *e ? atoi(e) : -1;
        e = getenv("NWC_NET_LZ4");
        lz4on = e && *e && strcmp(e, "0");
    }
    nframe *f = calloc(1, sizeof *f);
    f->h = (nhdr){NF_MAGIC, (uint16_t)type, (uint16_t)flags, (uint32_t)len, (uint32_t)len, key, off, total, a, b, 0};
    if (len) {
        uint8_t *z = nullptr;
        size_t zl = 0;
        if (len >= 4096 && zlevel >= 0) {
            z = malloc(ZSTD_compressBound(len));
            zl = ZSTD_compress(z, ZSTD_compressBound(len), p, len, zlevel);
            if (ZSTD_isError(zl) || zl >= len) free(z), z = nullptr;
            else f->h.flags |= NF_ZSTD;
        } else if (len >= 4096 && lz4on) {
            z = malloc((size_t)LZ4_compressBound((int)len));
            zl = (size_t)LZ4_compress_default(p, (char *)z, (int)len, LZ4_compressBound((int)len));
            if (!zl || zl >= len) free(z), z = nullptr;
            else f->h.flags |= NF_LZ4;
        }
        if (z) f->p = z, f->h.len = (uint32_t)zl;
        else f->p = malloc(len), memcpy(f->p, p, len);
    }
    f->h.sum = nn_hash(f->p, f->h.len, nn_hash(&f->h, sizeof f->h, token_seed()));
    nframe **h = bulk ? &c->lo : &c->hi, **t = bulk ? &c->lot : &c->hit;
    if (*t) (*t)->next = f;
    else *h = f;
    *t = f;
    c->qbytes += sizeof f->h + f->h.len;
}
int nconn_want_write(const nconn *c) { return c->cur || c->hi || c->lo; }

int nconn_flush(nconn *c)
{
    if (c->fd < 0 || c->err) return -1;
    for (;;) {
        if (!c->cur) {
            nframe **h = c->hi ? &c->hi : &c->lo, **t = c->hi ? &c->hit : &c->lot;
            if (!*h) return 0;
            c->cur = *h, *h = (*h)->next, c->cur->next = nullptr;
            if (!*h) *t = nullptr;
            if (nn_chaos.on) {
                if (nn_chaos.drop > 0 && nn_rand() < nn_chaos.drop) {
                    fprintf(stderr, "nwc net chaos: dropping the connection to %s\n", c->peer);
                    c->err = 1;
                    return -1;
                }
                if (nn_chaos.corrupt > 0 && c->cur->h.len && nn_rand() < nn_chaos.corrupt) c->cur->p[(size_t)(nn_rand() * c->cur->h.len)] ^= 0x5a;
                if (chaos_worker && nn_chaos.delay > 0) usleep((useconds_t)(nn_rand() * nn_chaos.delay * 1000));
            }
        }
        nframe *f = c->cur;
        const size_t all = sizeof f->h + f->h.len;
        while (f->done < all) {
            ssize_t w;
            if (f->done < sizeof f->h) w = send(c->fd, (const char *)&f->h + f->done, sizeof f->h - f->done, MSG_NOSIGNAL | (f->h.len ? MSG_MORE : 0));
            else w = send(c->fd, f->p + (f->done - sizeof f->h), f->h.len - (f->done - sizeof f->h), MSG_NOSIGNAL);
            if (w < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
                if (errno == EINTR) continue;
                c->err = 1;
                return -1;
            }
            f->done += (size_t)w;
        }
        c->qbytes -= all;
        free(f->p), free(f), c->cur = nullptr;
    }
}

int nconn_read(nconn *c, void (*fn)(void *, nconn *, const nhdr *, const uint8_t *), void *ctx)
{
    if (c->fd < 0 || c->err) return -1;
    for (;;) {
        ssize_t r;
        if (c->inh < sizeof c->in) {
            r = recv(c->fd, (char *)&c->in + c->inh, sizeof c->in - c->inh, 0);
            if (r > 0) {
                c->inh += (size_t)r;
                if (c->inh == sizeof c->in) {
                    if (c->in.magic != NF_MAGIC || c->in.len > NF_MAXLEN || c->in.rawlen > NF_MAXLEN || c->in.type >= NM_NTYPES || !c->in.type) {
                        fprintf(stderr, "nwc net: bad frame header from %s\n", c->peer);
                        c->err = 1;
                        return -1;
                    }
                    c->inbuf = realloc(c->inbuf, c->in.len + 1), c->inp = 0;
                }
            }
        } else r = c->in.len > c->inp ? recv(c->fd, c->inbuf + c->inp, c->in.len - c->inp, 0) : 0, c->inp += r > 0 ? (size_t)r : 0;
        if (r == 0 && !(c->inh == sizeof c->in && c->inp == c->in.len)) { c->err = 1; return -1; }   /* EOF */
        if (r < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
            if (errno == EINTR) continue;
            c->err = 1;
            return -1;
        }
        if (c->inh < sizeof c->in || c->inp < c->in.len) continue;
        /* a whole frame */
        nhdr h = c->in;
        const uint64_t sum = h.sum;
        h.sum = 0;
        if (nn_hash(c->inbuf, h.len, nn_hash(&h, sizeof h, token_seed())) != sum) {
            fprintf(stderr, "nwc net: checksum mismatch in a frame from %s (type %d, %u bytes; corrupt, or a peer with another NWC_NET_TOKEN): dropping the connection\n", c->peer, h.type, h.len);
            c->err = 1;
            return -1;
        }
        c->inh = c->inp = 0, c->last_rx = nn_now(), c->ok = 1;
        uint8_t *pl = c->inbuf, *dec = nullptr;
        if (h.flags & (NF_ZSTD | NF_LZ4)) {
            dec = malloc(h.rawlen + 1);
            const size_t got = h.flags & NF_ZSTD ? ZSTD_decompress(dec, h.rawlen, pl, h.len)
                                                 : (size_t)LZ4_decompress_safe((const char *)pl, (char *)dec, (int)h.len, (int)h.rawlen);
            if (got != h.rawlen) {
                free(dec);
                fprintf(stderr, "nwc net: bad compressed frame from %s\n", c->peer);
                c->err = 1;
                return -1;
            }
            pl = dec;
        }
        h.len = h.rawlen;
        fn(ctx, c, &h, pl);
        free(dec);
        if (c->err || c->fd < 0) return -1;
    }
}

/* ---- sockets ---- */
static int split_hp(const char *hp, char *host, size_t hn, char *port, size_t pn)
{
    const char *c = strrchr(hp, ':');
    if (!c) { snprintf(host, hn, "%s", ""), snprintf(port, pn, "%s", hp); return 0; }
    snprintf(host, hn, "%.*s", (int)(c - hp), hp), snprintf(port, pn, "%s", c + 1);
    return 0;
}
void nn_sockopts(int fd)
{
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
    fcntl(fd, F_SETFD, FD_CLOEXEC);
}
int nn_listen(const char *hp)
{
    char host[256], port[32];
    split_hp(hp, host, sizeof host, port, sizeof port);
    struct addrinfo hints = {.ai_family = AF_INET, .ai_socktype = SOCK_STREAM, .ai_flags = AI_PASSIVE}, *res = nullptr;
    if (getaddrinfo(*host ? host : nullptr, port, &hints, &res) || !res) return -1;
    const int fd = socket(res->ai_family, SOCK_STREAM, 0), one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (fd < 0 || bind(fd, res->ai_addr, res->ai_addrlen) || listen(fd, 64)) {
        if (fd >= 0) close(fd);
        freeaddrinfo(res);
        return -1;
    }
    freeaddrinfo(res);
    nn_sockopts(fd);
    return fd;
}
int nn_connect(const char *hp, double timeout_s)
{
    char host[256], port[32];
    split_hp(hp, host, sizeof host, port, sizeof port);
    struct addrinfo hints = {.ai_family = AF_INET, .ai_socktype = SOCK_STREAM}, *res = nullptr;
    if (getaddrinfo(*host ? host : "127.0.0.1", port, &hints, &res) || !res) return -1;
    const int fd = socket(res->ai_family, SOCK_STREAM, 0);
    if (fd < 0) { freeaddrinfo(res); return -1; }
    nn_sockopts(fd);
    int r = connect(fd, res->ai_addr, res->ai_addrlen);
    freeaddrinfo(res);
    if (r && errno == EINPROGRESS) {
        struct pollfd p = {fd, POLLOUT, 0};
        int e = 0;
        socklen_t el = sizeof e;
        r = poll(&p, 1, (int)(timeout_s * 1000)) == 1 && !getsockopt(fd, SOL_SOCKET, SO_ERROR, &e, &el) && !e ? 0 : -1;
    }
    if (r) { close(fd); return -1; }
    return fd;
}

/* ---- collective codecs ---- */
enum { FP8B = 256 };   /* fp8: elements per block sharing one f32 scale */
static float e4m3_tab[256];
static void e4m3_init(void)
{
    if (e4m3_tab[0x38] == 1.0f) return;
    for (int i = 0; i < 256; i++) {
        const int e = (i >> 3) & 15, m = i & 7;
        float v = e ? ldexpf(1.0f + (float)m / 8, e - 7) : ldexpf((float)m, -9);
        if ((i & 0x7f) == 0x7f) v = 448;   /* (NaN: never produced) */
        e4m3_tab[i] = i & 0x80 ? -v : v;
    }
}
static uint8_t e4m3_enc(float v)   /* round to nearest, saturating at 448 */
{
    uint32_t u;
    memcpy(&u, &v, 4);
    const uint8_t s = (uint8_t)(u >> 24 & 0x80);
    float a = fabsf(v);
    if (!(a < 448)) return s | 0x7e;
    if (a < 0.015625f) {   /* subnormal: m 2^-9 */
        const int q = (int)lrintf(a * 512);
        return s | (uint8_t)q;   /* (q = 8: the smallest normal, 0x08) */
    }
    memcpy(&u, &a, 4);
    u += 0x7ffff + ((u >> 20) & 1);
    const int e = (int)(u >> 23) - 127 + 7, m = (int)(u >> 20) & 7;
    if (e > 15 || (e == 15 && m == 7)) return s | 0x7e;
    return s | (uint8_t)(e << 3 | m);
}
size_t nn_codec_bytes(int codec, int64_t n)
{
    return codec == NC_BF16 ? (size_t)n * 2 : codec == NC_FP8 ? (size_t)n + 4 * (size_t)((n + FP8B - 1) / FP8B) : (size_t)n * 4;
}
static inline uint16_t bf16_enc(float v)
{
    uint32_t u;
    memcpy(&u, &v, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
static inline float bf16_dec(uint16_t h)
{
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
void nn_encode(int codec, const float *x, float *ef, int64_t n, uint8_t *out)
{
    if (codec == NC_F32) {
        if (!ef) { memcpy(out, x, (size_t)n * 4); return; }
        for (int64_t i = 0; i < n; i++) {
            const float v = x[i] + ef[i];
            memcpy(out + 4 * i, &v, 4), ef[i] = 0;
        }
        return;
    }
    if (codec == NC_BF16) {
        uint16_t *o = (uint16_t *)out;
        for (int64_t i = 0; i < n; i++) {
            const float v = x[i] + (ef ? ef[i] : 0);
            o[i] = bf16_enc(v);
            if (ef) ef[i] = v - bf16_dec(o[i]);
        }
        return;
    }
    e4m3_init();
    const int64_t nb = (n + FP8B - 1) / FP8B;
    float *sc = (float *)out;
    uint8_t *q = out + 4 * nb;
    for (int64_t b = 0; b < nb; b++) {
        const int64_t lo = b * FP8B, hi = lo + FP8B < n ? lo + FP8B : n;
        float v[FP8B], am = 0;
        for (int64_t i = lo; i < hi; i++) v[i - lo] = x[i] + (ef ? ef[i] : 0), am = fmaxf(am, fabsf(v[i - lo]));
        const float s = am > 0 ? am / 448 : 1, inv = 1 / s;
        memcpy(&sc[b], &s, 4);
        for (int64_t i = lo; i < hi; i++) {
            q[i] = e4m3_enc(v[i - lo] * inv);
            if (ef) ef[i] = v[i - lo] - e4m3_tab[q[i]] * s;
        }
    }
}
void nn_decode_add(int codec, const uint8_t *in, int64_t n, float w, float *acc)
{
    if (codec == NC_F32) {
        for (int64_t i = 0; i < n; i++) {
            float v;
            memcpy(&v, in + 4 * i, 4), acc[i] += w * v;
        }
    } else if (codec == NC_BF16) {
        const uint16_t *h = (const uint16_t *)in;
        for (int64_t i = 0; i < n; i++) acc[i] += w * bf16_dec(h[i]);
    } else {
        e4m3_init();
        const int64_t nb = (n + FP8B - 1) / FP8B;
        const uint8_t *q = in + 4 * nb;
        for (int64_t b = 0; b < nb; b++) {
            float s;
            memcpy(&s, in + 4 * b, 4);
            s *= w;
            for (int64_t i = b * FP8B, hi = i + FP8B < n ? i + FP8B : n; i < hi; i++) acc[i] += s * e4m3_tab[q[i]];
        }
    }
}
void nn_decode(int codec, const uint8_t *in, int64_t n, float *out)
{
    memset(out, 0, (size_t)n * 4);
    nn_decode_add(codec, in, n, 1, out);
}
int nn_codec_of(const char *s)
{
    if (!s || !*s || !strcmp(s, "f32")) return NC_F32;
    if (!strcmp(s, "bf16")) return NC_BF16;
    if (!strcmp(s, "fp8")) return NC_FP8;
    fprintf(stderr, "nwc net: unknown codec '%s' (f32, bf16, fp8)\n", s);
    exit(2);
}
const char *nn_codec_name(int c) { return c == NC_BF16 ? "bf16" : c == NC_FP8 ? "fp8" : "f32"; }
