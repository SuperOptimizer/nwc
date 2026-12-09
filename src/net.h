/* Multi-node: the TCP transport (net.c), the coordinator (coord.c) and the worker side (mnode.c). docs/multinode.md. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* ---- frames: a 64-byte header, then len payload bytes. sum is a 64-bit hash of the header (sum = 0) and the payload; a
   frame that fails it, or any malformed header, drops the connection (both sides reconnect and redo what was in flight:
   every exchange is idempotent). Payloads are at most NF_MAXLEN; big messages are sent as chunks (off / total). ---- */
enum { NF_MAGIC = 0x4e57434e, NF_MAXLEN = 64 << 20 };
typedef struct {
    uint32_t magic;
    uint16_t type, flags;
    uint32_t len, rawlen;        /* wire payload bytes; before compression (= len without NF_ZSTD / NF_LZ4) */
    uint64_t key, off, total, a, b;
    uint64_t sum;
} nhdr;
static_assert(sizeof(nhdr) == 64, "frame header");

enum {   /* frame types */
    NM_HELLO = 1,   /* worker -> coord: key uuid, a: step (or -1, no state), b: slot wanted | status bits; payload: "name\0info" */
    NM_WELCOME,     /* coord -> worker: key uuid, a: slot, b: group step (-1: no group yet); off: 1 when the worker must wait for state */
    NM_HB,          /* either way: a = sender's step */
    NM_CONTRIB,     /* worker -> coord: key collective, off element offset, total elements, a: weight (double bits), b: loss (double bits); flags codec */
    NM_RESULT,      /* coord -> worker: key, off, total; a: contributor mask (by slot); b: weight sum (double bits); flags codec */
    NM_DONE,        /* coord -> worker: key complete; a: contributor mask; b: mean loss reported (double bits); off: slots in use */
    NM_CLOSE,       /* coord -> worker: close the round of key now (adaptive DiLoCo) */
    NM_STATE_REQ,   /* coord -> donor: send your state at the next boundary */
    NM_STATE,       /* donor -> coord -> joiner, or a pushed checkpoint: blob chunk; key step, off, total bytes */
    NM_READY,       /* joiner -> coord: state loaded; a: step */
    NM_RESYNC,      /* coord -> worker: you are behind what the group can give you: fetch state */
    NM_LEAVE,       /* worker -> coord: leaving for good */
    NM_CKPT,        /* worker -> coord: a checkpoint blob chunk to keep (key step) */
    NM_JOB_ADD,     /* client -> coord: payload command; reply NM_TEXT with the id */
    NM_JOB_GET,     /* job worker -> coord: give me work */
    NM_JOB,         /* coord -> job worker: key id, payload command (len 0: none now) */
    NM_JOB_DONE,    /* job worker -> coord: key id, a exit status; payload: output tail */
    NM_JOB_LIST,    /* client -> coord: reply NM_TEXT */
    NM_TEXT,        /* coord -> client: text */
    NM_NTYPES
};
enum { NF_ZSTD = 1, NF_LZ4 = 2, NF_ADAPT = 4, NF_CODEC = 0xf00 };   /* flags; codec = (flags >> 8) & 15 */
enum { NC_F32, NC_BF16, NC_FP8 };   /* collective payload codecs */

uint64_t nn_hash(const void *p, size_t n, uint64_t h);
double nn_now(void);

/* ---- a nonblocking connection: frames queued (control frames ahead of bulk ones, at frame boundaries), written as the
   socket takes them; incoming frames reassembled and checked ---- */
typedef struct nframe { struct nframe *next; nhdr h; uint8_t *p; size_t done; } nframe;
typedef struct {
    int fd;
    nframe *hi, *hit, *lo, *lot;   /* control and bulk queues (head, tail) */
    nframe *cur;                    /* being written */
    size_t qbytes;
    nhdr in;
    size_t inh, inp;                /* header bytes / payload bytes read */
    uint8_t *inbuf;
    double last_rx;
    int err, ok;                    /* ok: a valid frame has arrived (the peer holds our token) */
    char peer[64];
} nconn;
void nconn_init(nconn *, int fd);
void nconn_close(nconn *);
/* queue a frame; the payload is copied (and maybe compressed: NWC_NET_ZSTD) unless own (then it is taken); bulk: lo queue */
void nconn_send(nconn *, int type, uint64_t key, uint64_t off, uint64_t total, uint64_t a, uint64_t b, int flags, const void *p, size_t len, int bulk);
int nconn_flush(nconn *);   /* -1: error */
/* read what is there; for each whole frame call fn (payload decompressed, valid until the next call); -1 on EOF or error */
int nconn_read(nconn *, void (*fn)(void *ctx, nconn *, const nhdr *, const uint8_t *), void *ctx);
int nconn_want_write(const nconn *);

/* sockets */
int nn_listen(const char *hostport);                          /* "host:port" or ":port" or "port" */
int nn_connect(const char *hostport, double timeout_s);       /* blocking connect with timeout, then nonblocking; -1 */
void nn_sockopts(int fd);                                     /* nonblocking, no delay, keepalive, close on exec */

/* NWC_NET_CHAOS="drop=p,delay=ms,kill=p,corrupt=p,seed=n": random connection drops, send delays, self-kills (workers) and
   corrupted frames */
typedef struct { double drop, delay, kill, corrupt; int on; uint64_t s; } nchaos;
extern nchaos nn_chaos;
void nn_chaos_init(int worker);
double nn_rand(void);

/* collective codecs: n elements; bytes needed; encode with error feedback (ef may be null: none; updated in place) */
size_t nn_codec_bytes(int codec, int64_t n);
void nn_encode(int codec, const float *x, float *ef, int64_t n, uint8_t *out);
void nn_decode_add(int codec, const uint8_t *in, int64_t n, float w, float *acc);   /* acc += w * decode */
void nn_decode(int codec, const uint8_t *in, int64_t n, float *out);
int nn_codec_of(const char *s);
const char *nn_codec_name(int c);

/* the coordinator: serve forever (returns on error or NM_LEAVE of a "stop" client in tests); dir: state (job journal,
   pushed checkpoints), may be null */
int nwc_coord_main(const char *hostport, const char *dir);
/* job queue clients */
int nwc_jobs_main(int argc, char **argv);
int nwc_work_main(int argc, char **argv);
