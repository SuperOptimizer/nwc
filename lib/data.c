/* nt_data: zarr v2/v3 reader and background crop sampler (see include/nt_data.h). */
#include <blosc.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#include <unistd.h>
#include <zstd.h>
#include <sys/stat.h>
#include "nt_data.h"
#include "volcomp.h"
#ifndef NWC_FROZEN
int vc_decompress(const uint8_t *src, size_t size, void *out, size_t count);   /* third_party/vc_delta3d (lib/vcd3d) */
#endif

static _Thread_local char errbuf[256];
const char *nt_data_error(void) { return errbuf; }
static int fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(errbuf, sizeof errbuf, fmt, ap);
    va_end(ap);
    return -1;
}

/* ---- a small JSON reader ---- */
typedef struct jv { char t; double num; char *s; int n; struct jv *kid; char **key; } jv;   /* t: n(ull) b(ool) d(ouble) s o a */

static void jskip(const char **p) { while (isspace((unsigned char)**p)) (*p)++; }
static void jfree(jv *v)
{
    for (int i = 0; i < v->n; i++) jfree(&v->kid[i]), free(v->key ? v->key[i] : 0);
    free(v->kid), free(v->key), free(v->s);
}
static int jparse(const char **p, jv *v, int depth)
{
    memset(v, 0, sizeof *v);
    jskip(p);
    const char c = **p;
    if (depth > 32) return -1;
    if (c == '"') {
        const char *q = ++*p;
        char *s = malloc(strlen(q) + 1);
        size_t n = 0;
        for (; *q && *q != '"'; q++) {
            if (*q == '\\' && q[1]) q++, s[n++] = *q == 'n' ? '\n' : *q == 't' ? '\t' : *q;
            else s[n++] = *q;
        }
        s[n] = 0, v->t = 's', v->s = s, *p = *q ? q + 1 : q;
        return *q ? 0 : -1;
    }
    if (c == '{' || c == '[') {
        v->t = c == '{' ? 'o' : 'a';
        int cap = 0;
        for (++*p, jskip(p); **p != (c == '{' ? '}' : ']'); jskip(p)) {
            if (v->n == cap) {
                cap = cap ? 2 * cap : 8;
                v->kid = realloc(v->kid, cap * sizeof *v->kid);
                if (c == '{') v->key = realloc(v->key, cap * sizeof *v->key);
            }
            if (c == '{') {
                jv k;
                if (**p != '"' || jparse(p, &k, depth + 1)) return -1;
                v->key[v->n] = k.s, jskip(p);
                if (*(*p)++ != ':') return free(k.s), -1;
            }
            const int i = v->n++;
            if (jparse(p, &v->kid[i], depth + 1)) return -1;
            jskip(p);
            if (**p == ',') (*p)++;
            else if (**p != (c == '{' ? '}' : ']')) return -1;
        }
        (*p)++;
        return 0;
    }
    if (!strncmp(*p, "null", 4)) return *p += 4, v->t = 'n', 0;
    if (!strncmp(*p, "true", 4)) return *p += 4, v->t = 'b', v->num = 1, 0;
    if (!strncmp(*p, "false", 5)) return *p += 5, v->t = 'b', 0;
    if (!strncmp(*p, "NaN", 3)) return *p += 3, v->t = 'd', v->num = NAN, 0;
    if (!strncmp(*p, "Infinity", 8)) return *p += 8, v->t = 'd', v->num = INFINITY, 0;
    if (!strncmp(*p, "-Infinity", 9)) return *p += 9, v->t = 'd', v->num = -INFINITY, 0;
    char *e;
    v->num = strtod(*p, &e);
    if (e == *p) return -1;
    v->t = 'd', *p = e;
    return 0;
}
static const jv *jget(const jv *o, const char *k)
{
    if (o && o->t == 'o')
        for (int i = 0; i < o->n; i++)
            if (o->key[i] && !strcmp(o->key[i], k)) return &o->kid[i];
    return 0;
}
static const char *jstr(const jv *v) { return v && v->t == 's' ? v->s : 0; }
/* ---- arrays ----
   A chunk is the decode unit (sharded: the inner chunk). Decoded chunks are kept in an LRU cache (bytes capped, default 1 GB,
   NT_ZARR_CACHE_MB or nt_arr_cache), so overlapping crops (tiles and their halos) decode a chunk once; a crop's chunks are
   fetched and decoded by NT_READ_THREADS threads (default the CPUs, at most 32). A shard's index is read once and kept. */
typedef enum { C_RAW, C_ZSTD, C_BLOSC, C_ZLIB, C_VOLCOMP, C_VCD3 } codec;
typedef enum { S_U8, S_I8, S_U16, S_I16, S_U32, S_I32, S_F32, S_F64 } stype;
static const int ssize[] = {1, 1, 2, 2, 4, 4, 4, 8};

typedef struct centry {   /* a decoded chunk */
    int64_t key;
    struct centry *hnext, *prev, *next;   /* hash chain; LRU list (most recent first) */
    uint8_t *data;                        /* null: absent (reads as the fill value) */
    int state, refs;                      /* state 0 loading, 1 ready, 2 failed */
} centry;
typedef struct sentry {   /* a shard's index: (offset, bytes) per inner chunk; null: no shard */
    int64_t key;
    struct sentry *hnext;
    uint64_t *ix;
    int state;
} sentry;
enum { NBUCKET = 4096, ABSENT_BYTES = 4096 };

struct nt_arr {
    char *dir;
    int v3, sep, prefix;   /* v3 keys are "c" + sep + ...; v2 keys "i.j.k" */
    int64_t shape[3], chunk[3], grid[3];   /* chunk: the decode unit; grid: chunks along each axis */
    int sharded, ix_end, ix_crc, crc;      /* sharding_indexed: shard[] holds shard[]/chunk[] chunks, an index at the end or start
                                              (crc32c-checked); crc: a chunk's bytes end in a crc32c */
    int64_t shard[3];
    int nch, chsel;   /* rank 4 [nch, z, y, x] with every channel in one chunk: nch, and the channel read (nt_arr_open_channel) */
    int nsep;         /* rank 4 with a chunk a channel (v2): the channels; nch is 0 then, and the chunks read are channel chsel's */
    stype st;
    codec codec;
    double fill;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    centry *ch[NBUCKET], *head, *tail;
    sentry *sh[NBUCKET];
    int64_t cap, bytes;
    _Atomic int vq16, vseen;   /* (volcomp: the largest stream q seen x 16, and whether a chunk was decoded yet; nt_arr_read's deblock) */
};

static int read_file(const char *path, void **buf, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    *buf = malloc(sz > 0 ? (size_t)sz + 1 : 1);
    *n = fread(*buf, 1, sz > 0 ? (size_t)sz : 0, f);
    fclose(f);
    ((char *)*buf)[*n] = 0;
    return 0;
}

static int parse_dtype(const char *s, stype *st, int v3)
{
    static const char *v2n[] = {"u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"};
    static const char *v3n[] = {"uint8", "int8", "uint16", "int16", "uint32", "int32", "float32", "float64"};
    if (!s) return fail("missing dtype");
    if (!v3) {
        if (s[0] == '>') return fail("big endian zarr data is not supported");
        if (s[0] == '<' || s[0] == '|') s++;
    }
    for (int i = 0; i < 8; i++)
        if (!strcmp(s, v3 ? v3n[i] : v2n[i])) return *st = (stype)i, 0;
    return fail("unsupported zarr dtype '%s'", s);
}

static int parse_codec_name(const char *n, codec *c)
{
    if (!strcmp(n, "zstd")) return *c = C_ZSTD, 0;
    if (!strcmp(n, "blosc")) return *c = C_BLOSC, 0;
    if (!strcmp(n, "zlib") || !strcmp(n, "gzip")) return *c = C_ZLIB, 0;
    if (!strcmp(n, "volcomp")) return *c = C_VOLCOMP, 0;
    if (!strcmp(n, "vc-delta3d")) return *c = C_VCD3, 0;
    return fail("unsupported zarr codec '%s'", n);
}

/* crc32c (Castagnoli), as the zarr v3 crc32c codec stores it (little endian) */
static uint32_t crc_t[8][256];
static pthread_once_t crc_once = PTHREAD_ONCE_INIT;
static void crc_init(void)
{
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c & 1 ? c >> 1 ^ 0x82f63b78u : c >> 1;
        crc_t[0][i] = c;
    }
    for (int t = 1; t < 8; t++)
        for (int i = 0; i < 256; i++) crc_t[t][i] = crc_t[t - 1][i] >> 8 ^ crc_t[0][crc_t[t - 1][i] & 255];
}
static uint32_t crc32c(const uint8_t *b, size_t n)
{
    pthread_once(&crc_once, crc_init);
    uint32_t c = ~0u;
    for (; n >= 8; n -= 8, b += 8) {   /* slicing by 8 */
        uint64_t w;
        memcpy(&w, b, 8);
        w ^= c;
        c = crc_t[7][w & 255] ^ crc_t[6][w >> 8 & 255] ^ crc_t[5][w >> 16 & 255] ^ crc_t[4][w >> 24 & 255] ^ crc_t[3][w >> 32 & 255] ^
            crc_t[2][w >> 40 & 255] ^ crc_t[1][w >> 48 & 255] ^ crc_t[0][w >> 56];
    }
    while (n--) c = crc_t[0][(c ^ *b++) & 255] ^ c >> 8;
    return ~c;
}

void nt_arr_shape(const nt_arr *a, int64_t s[3]) { memcpy(s, a->shape, sizeof a->shape); }
void nt_arr_chunks(const nt_arr *a, int64_t c[3]) { memcpy(c, a->chunk, sizeof a->chunk); }
void nt_arr_cache(nt_arr *a, int64_t bytes)
{
    pthread_mutex_lock(&a->mu);
    a->cap = bytes < 0 ? 0 : bytes;
    pthread_mutex_unlock(&a->mu);
}
void nt_arr_close(nt_arr *a)
{
    if (!a) return;
    for (int b = 0; b < NBUCKET; b++) {
        for (centry *e = a->ch[b], *n; e; e = n) n = e->hnext, free(e->data), free(e);
        for (sentry *e = a->sh[b], *n; e; e = n) n = e->hnext, free(e->ix), free(e);
    }
    pthread_mutex_destroy(&a->mu), pthread_cond_destroy(&a->cv);
    free(a->dir), free(a);
}

static int get3(const jv *v, int64_t out[3], const char *what)
{
    if (!v || v->t != 'a' || v->n != 3) return fail("zarr %s: only rank 3 arrays are supported", what);
    for (int i = 0; i < 3; i++) out[i] = (int64_t)v->kid[i].num;
    return 0;
}
/* rank 3, or rank 4 with a leading channel axis (*lead: its length; 0 for rank 3) */
static int get34(const jv *v, int64_t out[3], int64_t *lead, const char *what)
{
    if (!v || v->t != 'a' || (v->n != 3 && v->n != 4)) return fail("zarr %s: only rank 3 arrays (or rank 4 with a leading channel axis) are supported", what);
    const int o = v->n - 3;
    *lead = o ? (int64_t)v->kid[0].num : 0;
    for (int i = 0; i < 3; i++) out[i] = (int64_t)v->kid[o + i].num;
    return 0;
}

/* a v3 codec chain (the array's, or a shard's inner chain): bytes, at most one compressor, crc32c last */
static int parse_chain(nt_arr *a, const jv *cs, int inner)
{
    for (int i = 0; cs && i < cs->n; i++) {
        const jv *c = &cs->kid[i], *cf = jget(c, "configuration");
        const char *name = jstr(jget(c, "name"));
        if (!name) continue;
        if (!strcmp(name, "bytes")) {
            const char *e = jstr(jget(cf, "endian"));
            if (e && strcmp(e, "little") && ssize[a->st] > 1) return fail("big endian zarr data is not supported");
        } else if (!strcmp(name, "crc32c")) {
            if (i != cs->n - 1) return fail("zarr v3: crc32c must be the last codec");
            a->crc = 1;
        } else if (!strcmp(name, "sharding_indexed")) {
            if (inner || i || a->sharded) return fail("zarr v3: nested or misplaced sharding is not supported");
            const jv *ic = jget(cf, "index_codecs");
            const char *loc = jstr(jget(cf, "index_location"));
            memcpy(a->shard, a->chunk, sizeof a->shard);
            if (get3(jget(cf, "chunk_shape"), a->chunk, "sharding chunk_shape")) return -1;
            for (int d = 0; d < 3; d++)
                if (a->chunk[d] <= 0 || a->shard[d] % a->chunk[d]) return fail("zarr v3: shard shape not a multiple of its chunks");
            a->sharded = 1, a->ix_end = !loc || strcmp(loc, "start");
            for (int k = 0; ic && k < ic->n; k++) {
                const char *n = jstr(jget(&ic->kid[k], "name"));
                if (n && !strcmp(n, "crc32c")) a->ix_crc = 1;
                else if (!n || strcmp(n, "bytes")) return fail("zarr v3: unsupported shard index codec '%s'", n ? n : "?");
            }
            if (parse_chain(a, jget(cf, "codecs"), 1)) return -1;
            if (i != cs->n - 1) return fail("zarr v3: codecs after sharding_indexed are not supported");
        } else if (!strcmp(name, "transpose")) return fail("zarr v3 codec 'transpose' is not supported");
        else if (parse_codec_name(name, &a->codec)) return -1;
    }
    return 0;
}

static int parse_meta(nt_arr *a, const jv *root)
{
    a->sep = '.', a->codec = C_RAW;
    if (!a->v3) {
        const jv *comp = jget(root, "compressor"), *ord = jget(root, "order"), *ds = jget(root, "dimension_separator"), *fv = jget(root, "fill_value"), *fl = jget(root, "filters");
        int64_t ls = 0, lc = 0;
        if (get34(jget(root, "shape"), a->shape, &ls, "shape") || get34(jget(root, "chunks"), a->chunk, &lc, "chunks")) return -1;
        if ((ls > 0) != (lc > 0) || (ls > 0 && lc != ls && lc != 1) || ls > 4096) return fail("zarr rank 4: the leading (channel) axis must be one chunk, or a chunk a channel");
        if (ls > 1 && lc == 1) a->nsep = (int)ls;
        else a->nch = (int)ls;
        if (parse_dtype(jstr(jget(root, "dtype")), &a->st, 0)) return -1;
        if (jstr(ord) && jstr(ord)[0] != 'C') return fail("zarr order F is not supported");
        if (fl && fl->t == 'a' && fl->n) return fail("zarr filters are not supported");
        if (comp && comp->t == 'o' && (!jstr(jget(comp, "id")) || parse_codec_name(jstr(jget(comp, "id")), &a->codec))) return -1;
        if (jstr(ds)) a->sep = jstr(ds)[0];
        if (fv && fv->t == 'd') a->fill = fv->num;
    } else {
        const jv *cg = jget(jget(root, "chunk_grid"), "configuration"), *cke = jget(root, "chunk_key_encoding"), *fv = jget(root, "fill_value");
        if (!jstr(jget(root, "node_type")) || strcmp(jstr(jget(root, "node_type")), "array")) return fail("zarr.json is not an array");
        if (get3(jget(root, "shape"), a->shape, "shape") || get3(jget(cg, "chunk_shape"), a->chunk, "chunk_shape")) return -1;
        if (parse_dtype(jstr(jget(root, "data_type")), &a->st, 1)) return -1;
        a->sep = '/', a->prefix = 1;
        if (jstr(jget(cke, "name")) && !strcmp(jstr(jget(cke, "name")), "v2")) a->sep = '.', a->prefix = 0;
        if (jstr(jget(jget(cke, "configuration"), "separator"))) a->sep = jstr(jget(jget(cke, "configuration"), "separator"))[0];
        if (fv && fv->t == 'd') a->fill = fv->num;
        if (parse_chain(a, jget(root, "codecs"), 0)) return -1;
    }
    if (!a->sharded) memcpy(a->shard, a->chunk, sizeof a->shard);
    for (int i = 0; i < 3; i++) {
        if (a->shape[i] < 0 || a->chunk[i] <= 0) return fail("bad zarr shape/chunks");
        a->grid[i] = (a->shape[i] + a->chunk[i] - 1) / a->chunk[i];
    }
    if (a->codec == C_VCD3 && a->st != S_U8 && a->st != S_I8 && a->st != S_U16 && a->st != S_I16) return fail("vc-delta3d chunks are u8, i8, u16 or i16");
    if (a->codec == C_VOLCOMP && (a->chunk[0] != 128 || a->chunk[1] != 128 || a->chunk[2] != 128 || a->st == S_I8 || a->st == S_F64))
        return fail("volcomp chunks are 128^3 of u8, u16, i16, u32, i32 or f32");
    if (a->sharded && (a->shard[0] / a->chunk[0]) * (a->shard[1] / a->chunk[1]) * (a->shard[2] / a->chunk[2]) > (1 << 24))
        return fail("zarr v3: more than 2^24 chunks a shard");
    return 0;
}

static nt_arr *arr_open(const char *path, int ch);
nt_arr *nt_arr_open(const char *path) { return arr_open(path, -1); }
nt_arr *nt_arr_open_channel(const char *path, int ch) { return arr_open(path, ch < 0 ? 0 : ch); }
static nt_arr *arr_open(const char *path, int ch)
{
    nt_arr *a = calloc(1, sizeof *a);
    a->dir = strdup(path);
    pthread_mutex_init(&a->mu, 0), pthread_cond_init(&a->cv, 0);
    const char *cm = getenv("NT_ZARR_CACHE_MB");
    a->cap = (cm ? atoll(cm) : 1024) << 20;
    char *fn = malloc(strlen(path) + 16);
    void *txt = 0;
    size_t n;
    jv root = {0};
    int bad = 1;
    sprintf(fn, "%s/zarr.json", path);
    a->v3 = !read_file(fn, &txt, &n);
    if (!a->v3) {
        sprintf(fn, "%s/.zarray", path);
        if (read_file(fn, &txt, &n)) {
            fail("no zarr array at '%s'", path);
            goto out;
        }
    }
    const char *p = txt;
    if (jparse(&p, &root, 0)) {
        fail("bad json in %s", fn);
        goto out;
    }
    bad = parse_meta(a, &root);
    const int nc = a->nch ? a->nch : a->nsep;
    if (!bad && nc == 0 && ch > 0) bad = fail("%s is rank 3: no channel %d", path, ch);
    if (!bad && nc > 0 && ch < 0) bad = fail("%s is rank 4 (%d channels): open it with nt_arr_open_channel", path, nc);
    if (!bad && nc > 0 && ch >= nc) bad = fail("%s has %d channels: no channel %d", path, nc, ch);
    a->chsel = ch < 0 ? 0 : ch;
out:
    jfree(&root), free(txt), free(fn);
    if (bad) nt_arr_close(a), a = 0;
    return a;
}

/* the object holding chunk (or shard) index c */
static void okey(const nt_arr *a, const int64_t c[3], char *fn)
{
    char lead[16] = {0};   /* rank 4: the channel axis' one chunk, or the channel's own */
    if (a->nch || a->nsep) sprintf(lead, "%d%c", a->nsep ? a->chsel : 0, a->sep);
    if (a->v3 && a->prefix) sprintf(fn, "%s/c%c%s%lld%c%lld%c%lld", a->dir, a->sep, lead, (long long)c[0], a->sep, (long long)c[1], a->sep, (long long)c[2]);
    else sprintf(fn, "%s/%s%lld%c%lld%c%lld", a->dir, lead, (long long)c[0], a->sep, (long long)c[1], a->sep, (long long)c[2]);
}

/* a shard's index, loaded once: entry e (state 1: e->ix, or null when the shard is absent); null and a message on failure */
static sentry *shard_index(nt_arr *a, const int64_t s[3])
{
    const int64_t g[3] = {a->shard[0] / a->chunk[0], a->shard[1] / a->chunk[1], a->shard[2] / a->chunk[2]};
    const int64_t key = (s[0] * ((a->grid[1] + g[1] - 1) / g[1]) + s[1]) * ((a->grid[2] + g[2] - 1) / g[2]) + s[2];
    const int b = (int)((uint64_t)key * 0x9e3779b97f4a7c15ull >> 52);
    pthread_mutex_lock(&a->mu);
    sentry *e = a->sh[b];
    while (e && e->key != key) e = e->hnext;
    if (e) {
        while (!e->state) pthread_cond_wait(&a->cv, &a->mu);
        pthread_mutex_unlock(&a->mu);
        return e->state == 1 ? e : (fail("bad shard (another reader)"), (sentry *)0);
    }
    e = calloc(1, sizeof *e), e->key = key, e->hnext = a->sh[b], a->sh[b] = e;
    pthread_mutex_unlock(&a->mu);
    const int64_t nc = g[0] * g[1] * g[2];
    const size_t il = (size_t)nc * 16 + (a->ix_crc ? 4 : 0);
    char *fn = malloc(strlen(a->dir) + 80);
    okey(a, s, fn);
    int ok = 1;
    const int fd = open(fn, O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        uint8_t *ix = malloc(il);
        ok = !fstat(fd, &st) && st.st_size >= (off_t)il && pread(fd, ix, il, a->ix_end ? st.st_size - (off_t)il : 0) == (ssize_t)il;
        if (ok && a->ix_crc) {
            uint32_t want;
            memcpy(&want, ix + il - 4, 4);
            ok = crc32c(ix, il - 4) == want;
        }
        if (ok) {
            e->ix = malloc((size_t)nc * 16);
            memcpy(e->ix, ix, (size_t)nc * 16);
            for (int64_t i = 0; i < nc && ok; i++) {   /* (little endian, as stored) */
                const uint64_t off = e->ix[2 * i], len = e->ix[2 * i + 1];
                if (off == UINT64_MAX && len == UINT64_MAX) continue;
                ok = off <= (uint64_t)st.st_size && len <= (uint64_t)st.st_size - off;
            }
        }
        free(ix), close(fd);
    } else ok = errno == ENOENT || errno == ENOTDIR;
    if (!ok) fail("bad shard %s", fn);
    free(fn);
    pthread_mutex_lock(&a->mu);
    e->state = ok ? 1 : 2;
    if (!ok) {   /* (taken out of the table, so a later read tries again; those waiting now fail; the entry is not freed) */
        sentry **q = &a->sh[b];
        while (*q && *q != e) q = &(*q)->hnext;
        if (*q) *q = e->hnext;
        free(e->ix), e->ix = 0;
    }
    pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mu);
    return ok ? e : 0;
}

/* the stored bytes of chunk c: 1 absent, 0 ok (*raw, *n), -1 error */
static int fetch(nt_arr *a, const int64_t c[3], void **raw, size_t *n)
{
    char *fn = malloc(strlen(a->dir) + 80);
    if (!a->sharded) {
        okey(a, c, fn);
        const int miss = read_file(fn, raw, n);
        free(fn);
        return miss ? 1 : 0;
    }
    int64_t s[3], g[3];
    for (int d = 0; d < 3; d++) g[d] = a->shard[d] / a->chunk[d], s[d] = c[d] / g[d];
    const sentry *e = shard_index(a, s);
    if (!e) return free(fn), -1;
    if (!e->ix) return free(fn), 1;
    const int64_t i = (c[0] % g[0] * g[1] + c[1] % g[1]) * g[2] + c[2] % g[2];
    const uint64_t off = e->ix[2 * i], len = e->ix[2 * i + 1];
    if (off == UINT64_MAX && len == UINT64_MAX) return free(fn), 1;
    okey(a, s, fn);
    const int fd = open(fn, O_RDONLY);
    *raw = malloc(len + 1), *n = len;
    const int ok = fd >= 0 && pread(fd, *raw, len, (off_t)off) == (ssize_t)len;
    if (fd >= 0) close(fd);
    if (!ok) fail("cannot read shard %s", fn), free(*raw), *raw = 0;
    free(fn);
    return ok ? 0 : -1;
}

static int decode1(const nt_arr *a, const uint8_t *raw, size_t n, uint8_t *out, size_t ce);
/* a chunk's bytes -> its ce bytes (rank 4: every channel decoded, the selected one kept) */
static int decode(const nt_arr *a, const uint8_t *raw, size_t n, uint8_t *out, size_t ce)
{
    if (!a->nch) return decode1(a, raw, n, out, ce);
    uint8_t *all = malloc(ce * (size_t)a->nch);
    if (!all) return fail("out of memory");
    const int r = decode1(a, raw, n, all, ce * (size_t)a->nch);
    if (!r) memcpy(out, all + ce * (size_t)a->chsel, ce);
    free(all);
    return r;
}
static int decode1(const nt_arr *a, const uint8_t *raw, size_t n, uint8_t *out, size_t ce)
{
    if (a->crc) {
        uint32_t want;
        if (n < 4) return fail("chunk shorter than its crc32c");
        memcpy(&want, raw + n - 4, 4);
        if (crc32c(raw, n - 4) != want) return fail("chunk crc32c mismatch");
        n -= 4;
    }
    switch (a->codec) {
    case C_RAW:
        if (n != ce) return fail("chunk size %zu, want %zu", n, ce);
        memcpy(out, raw, ce);
        return 0;
    case C_ZSTD: {
        const size_t g = ZSTD_decompress(out, ce, raw, n);
        return ZSTD_isError(g) || g != ce ? fail("zstd chunk failed") : 0;
    }
    case C_BLOSC: return blosc_decompress_ctx(raw, out, ce, 1) != (int)ce ? fail("blosc chunk failed") : 0;
    case C_ZLIB: {
        z_stream z = {0};
        z.next_in = (uint8_t *)raw, z.avail_in = (uInt)n, z.next_out = out, z.avail_out = (uInt)ce;
        if (inflateInit2(&z, 15 + 32) != Z_OK) return fail("zlib init failed");
        const int e = inflate(&z, Z_FINISH);
        inflateEnd(&z);
        return e != Z_STREAM_END || z.total_out != ce ? fail("zlib chunk failed") : 0;
    }
    case C_VOLCOMP: {
        static const volcomp_dtype vd[] = {VOLCOMP_DTYPE_U8, VOLCOMP_DTYPE_U8, VOLCOMP_DTYPE_U16, VOLCOMP_DTYPE_I16,
                                           VOLCOMP_DTYPE_U32, VOLCOMP_DTYPE_I32, VOLCOMP_DTYPE_F32, VOLCOMP_DTYPE_F32};
        const volcomp_status s = volcomp_decode_typed(raw, n, out, ce, vd[a->st]);
        if (s != VOLCOMP_OK) return fail("volcomp chunk failed: %s", volcomp_status_string(s));
        float q = 0;
        if (volcomp_stream_q(raw, n, &q) == VOLCOMP_OK) {
            const int q16 = (int)(q * 16 + 0.5f);
            for (int v = atomic_load(&a->vq16); q16 > v && !atomic_compare_exchange_weak(&a->vq16, &v, q16);) {}
        }
        atomic_store(&a->vseen, 1);
        return 0;
    }
    case C_VCD3:
#ifndef NWC_FROZEN
        return vc_decompress(raw, n, out, ce) ? 0 : fail("vc-delta3d chunk failed");
#else
        return fail("vc-delta3d is not built into frozen programs");
#endif
    }
    return -1;
}

/* LRU list */
static void lru_unlink(nt_arr *a, centry *e)
{
    if (e->prev) e->prev->next = e->next;
    else a->head = e->next;
    if (e->next) e->next->prev = e->prev;
    else a->tail = e->prev;
    e->prev = e->next = 0;
}
static void lru_front(nt_arr *a, centry *e)
{
    e->next = a->head, e->prev = 0;
    if (a->head) a->head->prev = e;
    a->head = e;
    if (!a->tail) a->tail = e;
}
static int cbucket(int64_t key) { return (int)((uint64_t)key * 0x9e3779b97f4a7c15ull >> 52); }
static void hash_remove(nt_arr *a, centry *e)
{
    centry **p = &a->ch[cbucket(e->key)];
    while (*p && *p != e) p = &(*p)->hnext;
    if (*p) *p = e->hnext;
}
static void evict(nt_arr *a, size_t ce)   /* (with a->mu held) the least recently used unreferenced chunks, down to the cap */
{
    for (centry *e = a->tail, *p; e && a->bytes > a->cap; e = p) {
        p = e->prev;
        if (e->refs || e->state != 1) continue;
        lru_unlink(a, e), hash_remove(a, e);
        a->bytes -= e->data ? (int64_t)ce : ABSENT_BYTES;
        free(e->data), free(e);
    }
}

/* chunk c decoded (pinned until crelease); null on failure */
static centry *cget(nt_arr *a, const int64_t c[3], size_t ce)
{
    const int64_t key = (c[0] * a->grid[1] + c[1]) * a->grid[2] + c[2];
    const int b = cbucket(key);
    pthread_mutex_lock(&a->mu);
    centry *e = a->ch[b];
    while (e && e->key != key) e = e->hnext;
    if (e) {
        e->refs++;
        while (!e->state) pthread_cond_wait(&a->cv, &a->mu);
        if (e->state == 2) {
            if (!--e->refs) free(e->data), free(e);
            pthread_mutex_unlock(&a->mu);
            return fail("chunk failed in another reader"), (centry *)0;
        }
        lru_unlink(a, e), lru_front(a, e);
        pthread_mutex_unlock(&a->mu);
        return e;
    }
    e = calloc(1, sizeof *e), e->key = key, e->refs = 1, e->hnext = a->ch[b], a->ch[b] = e;
    pthread_mutex_unlock(&a->mu);
    void *raw = 0;
    size_t n = 0;
    int r = fetch(a, c, &raw, &n);
    if (!r) {
        e->data = malloc(ce);
        if (!e->data) r = fail("out of memory");
        else if (decode(a, raw, n, e->data, ce)) r = -1;
        if (r) free(e->data), e->data = 0;
    }
    free(raw);
    pthread_mutex_lock(&a->mu);
    if (r < 0) {
        e->state = 2, hash_remove(a, e);
        pthread_cond_broadcast(&a->cv);
        if (!--e->refs) free(e);
        pthread_mutex_unlock(&a->mu);
        return 0;
    }
    e->state = 1, lru_front(a, e);
    a->bytes += e->data ? (int64_t)ce : ABSENT_BYTES;
    evict(a, ce);
    pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mu);
    return e;
}
static void crelease(nt_arr *a, centry *e, size_t ce)
{
    pthread_mutex_lock(&a->mu);
    e->refs--;
    evict(a, ce);
    pthread_mutex_unlock(&a->mu);
}

static inline double sload(stype t, const uint8_t *p)
{
    switch (t) {
    case S_U8: return *p;
    case S_I8: return *(const int8_t *)p;
    case S_U16: { uint16_t v; memcpy(&v, p, 2); return v; }
    case S_I16: { int16_t v; memcpy(&v, p, 2); return v; }
    case S_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
    case S_I32: { int32_t v; memcpy(&v, p, 4); return v; }
    case S_F32: { float v; memcpy(&v, p, 4); return v; }
    default: { double v; memcpy(&v, p, 8); return v; }
    }
}
static inline void dstore(nt_dtype_host as, uint8_t *dst, int64_t i, double v)
{
    switch (as) {
    case NT_D_U8: dst[i] = v != v ? 0 : v <= 0 ? 0 : v >= 255 ? 255 : (uint8_t)(v + 0.5); break;
    case NT_D_U16: ((uint16_t *)dst)[i] = v != v ? 0 : v <= 0 ? 0 : v >= 65535 ? 65535 : (uint16_t)(v + 0.5); break;
    case NT_D_F32: ((float *)dst)[i] = (float)v; break;
    }
}
static const int hsize[] = {1, 2, 4};

/* a row of n stored elements (src null: the fill value) into dst at element oi, converted */
static void put_row(const nt_arr *a, nt_dtype_host as, uint8_t *out, int64_t oi, const uint8_t *src, int64_t n)
{
    if (!src) {
        if (as == NT_D_F32) {
            float *d = (float *)out + oi, f = (float)a->fill;
            for (int64_t x = 0; x < n; x++) d[x] = f;
        } else for (int64_t x = 0; x < n; x++) dstore(as, out, oi + x, a->fill);
    } else if ((a->st == S_U8 && as == NT_D_U8) || (a->st == S_U16 && as == NT_D_U16) || (a->st == S_F32 && as == NT_D_F32))
        memcpy(out + (size_t)oi * hsize[as], src, (size_t)n * hsize[as]);
    else if (a->st == S_U8 && as == NT_D_F32) {
        float *d = (float *)out + oi;
        for (int64_t x = 0; x < n; x++) d[x] = src[x];
    } else if (a->st == S_U16 && as == NT_D_F32) {
        float *d = (float *)out + oi;
        for (int64_t x = 0; x < n; x++) {
            uint16_t v;
            memcpy(&v, src + 2 * x, 2);
            d[x] = v;
        }
    } else for (int64_t x = 0; x < n; x++) dstore(as, out, oi + x, sload(a->st, src + x * ssize[a->st]));
}

typedef struct {
    nt_arr *a;
    const int64_t *o, *sz;
    nt_dtype_host as;
    uint8_t *out;
    size_t ce;
    int64_t lo[3], n[3], count;
    _Atomic int64_t next;
    _Atomic int err;
    char msg[256];
} rjob;
static void *rwork(void *arg)
{
    rjob *j = arg;
    nt_arr *a = j->a;
    const int64_t *o = j->o, *sz = j->sz, *S = a->shape, *C = a->chunk;
    for (int64_t k; !atomic_load(&j->err) && (k = atomic_fetch_add(&j->next, 1)) < j->count;) {
        const int64_t ci[3] = {j->lo[0] + k / (j->n[1] * j->n[2]), j->lo[1] + k / j->n[2] % j->n[1], j->lo[2] + k % j->n[2]};
        centry *e = cget(a, ci, j->ce);
        if (!e) {
            if (!atomic_exchange(&j->err, 1)) snprintf(j->msg, sizeof j->msg, "%s", errbuf);
            break;
        }
        int64_t b[3], en[3];   /* intersection, array coords */
        for (int d = 0; d < 3; d++) {
            b[d] = ci[d] * C[d] > o[d] ? ci[d] * C[d] : o[d];
            en[d] = (ci[d] + 1) * C[d] < o[d] + sz[d] ? (ci[d] + 1) * C[d] : o[d] + sz[d];
            if (en[d] > S[d]) en[d] = S[d];
        }
        for (int64_t z = b[0]; z < en[0]; z++)
            for (int64_t y = b[1]; y < en[1]; y++) {
                const int64_t oi = ((z - o[0]) * sz[1] + (y - o[1])) * sz[2] + (b[2] - o[2]);
                const uint8_t *src = e->data ? e->data + (size_t)(((z - ci[0] * C[0]) * C[1] + (y - ci[1] * C[1])) * C[2] + (b[2] - ci[2] * C[2])) * ssize[a->st] : 0;
                put_row(a, j->as, j->out, oi, src, en[2] - b[2]);
            }
        crelease(a, e, j->ce);
    }
    return 0;
}
static int read_threads(void)
{
    static int n;
    if (!n) {
        const char *e = getenv("NT_READ_THREADS");
        int t = e ? atoi(e) : (int)sysconf(_SC_NPROCESSORS_ONLN);
        n = t < 1 ? 1 : t > 32 ? 32 : t;
    }
    return n;
}

static int read_plain(nt_arr *a, const int64_t crop[6], nt_dtype_host as, void *dst)
{
    const int64_t *o = crop, *sz = crop + 3, *S = a->shape, *C = a->chunk;
    if (sz[0] < 0 || sz[1] < 0 || sz[2] < 0) return fail("negative crop size");
    const int64_t total = sz[0] * sz[1] * sz[2];
    if (!total) return 0;
    rjob j = {.a = a, .o = o, .sz = sz, .as = as, .out = dst, .ce = (size_t)(C[0] * C[1] * C[2]) * ssize[a->st]};
    int inside = 1;
    for (int d = 0; d < 3; d++) {   /* chunk index range of the crop, clipped to the array */
        const int64_t b = o[d] < 0 ? 0 : o[d], e = o[d] + sz[d] > S[d] ? S[d] : o[d] + sz[d];
        j.lo[d] = b / C[d], j.n[d] = e > b ? (e - 1) / C[d] - j.lo[d] + 1 : 0;
        inside &= o[d] >= 0 && o[d] + sz[d] <= S[d];
    }
    if (!inside) memset(dst, 0, (size_t)total * hsize[as]);   /* outside the array reads 0 */
    j.count = j.n[0] * j.n[1] * j.n[2];
    const int T = j.count < read_threads() ? (int)j.count : read_threads();
    pthread_t th[32];
    int nt = 0;
    for (int i = 1; i < T; i++)
        if (!pthread_create(&th[nt], 0, rwork, &j)) nt++;
    rwork(&j);
    for (int i = 0; i < nt; i++) pthread_join(th[i], 0);
    if (j.err) return fail("%s", j.msg);
    return 0;
}

/* Decode-side deblocking of lossy volcomp data (mega 12-19: +0.15 dB at q8 to +0.4 dB at q32 on scroll CT, blocking 1.5x -> ~1.1x,
   ~5% of decode; volcomp.h): a u8 volcomp array whose chunks were encoded at q >= 8 (volcomp_stream_q, the largest seen) is read as a
   region grown to the 16-voxel block grid plus one block on each side (clipped to the array: the crop's own block faces are then
   interior), filtered by volcomp_deblock_ex with VOLCOMP_DEBLOCK_ZERO_GUARD (masked air's exact zeros and the faces touching them are
   left alone), and the crop copied out. q < 8 (q1 banks, lossless; q4 measured +0.01 dB) reads as before. NT_VC_DEBLOCK=0: off. */
static int vc_deblock_on(void)
{
    const char *e = getenv("NT_VC_DEBLOCK");   /* (read each time: cheap beside a region read, and a test can toggle it) */
    return !e || strcmp(e, "0");
}
/* ---- a box of a lossy volcomp array, past the chunk cache ----
   What nt_arr_read below does with a box larger than the cache holds, byte for byte what the way through the cache gives: a layer of chunks at a
   time is unpacked straight into a buffer of 128 + 2 planes (of the chunks at the box's rim only the 16^3 blocks the box and its deblocking
   touch), filtered there and copied out, every step by all threads. The whole box is never held twice, and the deblocking, once one thread's
   work and mostly cache misses along x, is a tenth of it. */
/* blocks [lo, hi) of a lossy chunk to dst, block lo's first voxel (sz a plane, sy a row): vf_decode_sub's loop; blocks not asked for are only read past, and nothing after the last one asked for */
static int vc_blocks(const vf_parsed *p, const int lo[3], const int hi[3], uint8_t *dst, size_t sz, size_t sy)
{
    float blk[VF_BLKV] = {0}, vox[VF_BLKV];
    for (int s = 0; s < (int)VF_NSUB; s++) {   /* (a substream: 2 rows of 8 blocks) */
        const int z = s / 4, y0 = s % 4 * 2;
        if (z < lo[0] || z >= hi[0] || y0 + 1 < lo[1] || y0 >= hi[1]) continue;
        const int last = y0 + 1 < hi[1] ? 8 + hi[2] : hi[2];   /* (one past the last block asked for) */
        const uint8_t *rb = p->payload + p->off[s];
        vf_rdec rd;
        vf_bitr br;
        if (!vf_rdec_init(&rd, rb, p->tok_n[s])) return -1;
        vf_br_init(&br, rb + p->tok_n[s], p->byp_n[s]);
        int64_t dc = 0;
        for (int i = 0; i < last; i++) {
            const int y = y0 + i / 8, x = i % 8;
            int t = vf_rdec_get(&rd, &p->models[VF_DC_CTX]);
            uint32_t u, pos = 1, nac = 0, zmask = 1, hmask = 0;
            if (t < 0 || (uint32_t)t > VF_TOKMAX_DC || !vf_hyb_read(&br, (uint32_t)t, &u)) return -1;
            dc += vf_unzigzag(u);
            if (dc < -VF_DC_ABS_MAX || dc > VF_DC_ABS_MAX) return -1;
            if (dc) {
                const float mag = vf_dequant_dc((uint32_t)(dc < 0 ? -dc : dc), p->step[0]) * 0.015625f;
                blk[0] = dc < 0 ? -mag : mag;
            }
            for (;;) {
                if ((t = vf_rdec_get(&rd, &p->models[vf_run_ctx(pos)])) < 0) return -1;
                if ((uint32_t)t == VF_TOK_EOB) break;
                uint32_t run, mag1, sign;
                if ((uint32_t)t > VF_TOKMAX_RUN || !vf_hyb_read(&br, (uint32_t)t, &run) || (pos += run) >= VF_BLKV) return -1;
                const int lt = vf_rdec_get(&rd, &p->models[vf_level_ctx(pos, run)]);
                if (lt < 0 || (uint32_t)lt > VF_TOKMAX_LVL || !vf_hyb_read(&br, (uint32_t)lt, &mag1) || !vf_br_get(&br, 1, &sign) || mag1 + 1 > VF_AC_MAG_MAX) return -1;
                const uint32_t nat = VF_SCAN16[pos++];
                const float v = vf_dequant_ac(mag1 + 1, p->step[vf_radius(nat)]) * vf_dct_scale(nat);
                blk[nat] = sign ? -v : v, zmask |= 1u << (nat >> 8), hmask |= (nat >> 7 & 1u) << (nat >> 8), nac++;
            }
            if (y < lo[1] || y >= hi[1] || x < lo[2] || x >= hi[2]) { vf_clear_planes(blk, zmask); continue; }
            uint8_t *d = dst + ((size_t)(z - lo[0]) * sz + (size_t)(y - lo[1]) * sy + (size_t)(x - lo[2])) * 16;
            if (nac) vf_dct16_inv(blk, zmask, hmask, vox), vf_clear_planes(blk, zmask), vf_scatter_block(d, sz, sy, vox);
            else {
                const uint8_t bv = vf_flat_value(blk[0]);
                blk[0] = 0;
                for (int k = 0; k < 16; k++) for (int j = 0; j < 16; j++) memset(d + (size_t)k * sz + (size_t)j * sy, bv, 16);
            }
        }
        if (last == 16 && (!vf_rdec_finished(&rd) || !vf_br_finished(&br))) return -1;
    }
    return 0;
}
/* volcomp_deblock_ex's step across x on one row, zero-guarded: the faces at 16, 32, .. < n - 1 */
#if VF_HAVE_AVX2
VF_TARGET_AVX2 static int64_t vc_xrow8(uint8_t *r, int64_t n, int c)
{
    const __m256i at = _mm256_setr_epi32(0, 16, 32, 48, 64, 80, 96, 112), b = _mm256_set1_epi32(255), z = _mm256_setzero_si256(), cc = _mm256_set1_epi32(c), c4 = _mm256_set1_epi32(4 * c), four = _mm256_set1_epi32(4);
    int64_t f = 16;
    for (; f + 112 < n - 1; f += 128) {
        const __m256i v = _mm256_i32gather_epi32((const int *)(const void *)(r + f - 2), at, 1);   /* p1 p0 | q0 q1 */
        const __m256i p1 = _mm256_and_si256(v, b), p0 = _mm256_and_si256(_mm256_srli_epi32(v, 8), b), q0 = _mm256_and_si256(_mm256_srli_epi32(v, 16), b), q1 = _mm256_srli_epi32(v, 24);
        const __m256i d = _mm256_sub_epi32(q0, p0), ad = _mm256_abs_epi32(d);
        __m256i on = _mm256_and_si256(_mm256_cmpgt_epi32(ad, z), _mm256_cmpgt_epi32(c4, ad));
        on = _mm256_and_si256(on, _mm256_and_si256(_mm256_cmpgt_epi32(cc, _mm256_abs_epi32(_mm256_sub_epi32(p1, p0))), _mm256_cmpgt_epi32(cc, _mm256_abs_epi32(_mm256_sub_epi32(q1, q0)))));
        on = _mm256_andnot_si256(_mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi32(p1, z), _mm256_cmpeq_epi32(p0, z)), _mm256_or_si256(_mm256_cmpeq_epi32(q0, z), _mm256_cmpeq_epi32(q1, z))), on);
        const int m = _mm256_movemask_epi8(on);
        if (!m) continue;
        __m256i t = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(ad, ad), ad), four), 3);
        t = _mm256_and_si256(_mm256_sign_epi32(t, d), on);
        uint32_t w[8];
        _mm256_storeu_si256((__m256i *)(void *)w, _mm256_or_si256(_mm256_add_epi32(p0, t), _mm256_slli_epi32(_mm256_sub_epi32(q0, t), 8)));
        for (int i = 0; i < 8; i++) {
            const uint16_t h = (uint16_t)w[i];
            memcpy(r + f + 16 * i - 1, &h, 2);
        }
    }
    return f;
}
#endif
static void vc_xrow(uint8_t *r, int64_t n, int c)
{
    int64_t f = 16;
#if VF_HAVE_AVX2
    if (vf_use_avx2()) f = vc_xrow8(r, n, c);
#endif
    for (; f < n - 1; f += 16) vf_deblock_1(r + f - 1, r + f, 1, c, 1);
}

typedef struct {
    nt_arr *a;
    const int64_t *o, *sz;       /* the box asked for */
    nt_dtype_host as;
    uint8_t *out, *t, fill;      /* t: planes base .. of the grown box g */
    int64_t g[3], e[3], C, A;    /* g, e: the grown box's ends; a row C, a plane A */
    int c, T, nl;                /* the filter's bound (0: none); threads; layers */
    int64_t lo[3], n[3];         /* its chunks */
    int64_t base, zl, zh, done;  /* the layer: planes [zl, zh) unpacked, those under done written out */
    _Atomic int64_t next;
    _Atomic int err;
    int in, turn;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    char msg[256];
} vjob;
static int vc_meet(vjob *j)   /* all threads here; true for the one that came last, which the others wait for again (vc_go) */
{
    pthread_mutex_lock(&j->mu);
    if (++j->in == j->T) return 1;
    for (const int t = j->turn; t == j->turn;) pthread_cond_wait(&j->cv, &j->mu);
    pthread_mutex_unlock(&j->mu);
    return 0;
}
static void vc_go(vjob *j) { j->in = 0, j->turn++, atomic_store(&j->next, 0), pthread_cond_broadcast(&j->cv), pthread_mutex_unlock(&j->mu); }
static int vc_chunk(vjob *j, const int64_t ci[3], uint8_t **tmp)   /* chunk ci's part of the grown box into t */
{
    nt_arr *a = j->a;
    int64_t b[3], e[3];
    int l[3], h[3], whole = 1;
    for (int d = 0; d < 3; d++) {
        const int64_t c0 = ci[d] * 128;
        b[d] = c0 > j->g[d] ? c0 : j->g[d], e[d] = c0 + 128 < j->e[d] ? c0 + 128 : j->e[d];
        l[d] = (int)(b[d] - c0) / 16, h[d] = (int)(e[d] - c0) / 16, whole &= (e[d] - c0) % 16 == 0;
    }
    uint8_t *dst = j->t + ((b[0] - j->base) * j->A + (b[1] - j->g[1]) * j->C + b[2] - j->g[2]);
    void *raw = 0;
    size_t n = 0;
    const int r = fetch(a, ci, &raw, &n);
    if (r < 0) return -1;
    if (r) {
        for (int64_t z = 0; z < e[0] - b[0]; z++) for (int64_t y = 0; y < e[1] - b[1]; y++) memset(dst + z * j->A + y * j->C, j->fill, (size_t)(e[2] - b[2]));
        return 0;
    }
    int bad = 0;
    vf_parsed p;
    if (whole && !a->crc && vf_parse(raw, n, &p) == VOLCOMP_OK) {
        const int q16 = (int)(p.q * 16 + 0.5f);
        for (int v = atomic_load(&a->vq16); q16 > v && !atomic_compare_exchange_weak(&a->vq16, &v, q16);) {}
        if (vc_blocks(&p, l, h, dst, (size_t)j->A, (size_t)j->C)) bad = fail("volcomp chunk failed: corrupt stream");
    } else {   /* (another kind of chunk, or the array's end inside a block) */
        if (!*tmp) *tmp = malloc(1 << 21);
        bad = !*tmp ? fail("out of memory") : decode(a, raw, n, *tmp, 1 << 21);
        for (int64_t z = b[0]; !bad && z < e[0]; z++) for (int64_t y = b[1]; y < e[1]; y++)
            memcpy(j->t + ((z - j->base) * j->A + (y - j->g[1]) * j->C + b[2] - j->g[2]), *tmp + ((z - ci[0] * 128) * 128 + y - ci[1] * 128) * 128 + b[2] - ci[2] * 128, (size_t)(e[2] - b[2]));
    }
    free(raw);
    return bad;
}
static void *vc_work(void *arg)
{
    vjob *j = arg;
    nt_arr *a = j->a;
    const int64_t R = j->e[1] - j->g[1];
    uint8_t *tmp = 0;
    for (int L = 0; L < j->nl; L++) {
        for (int64_t k; !atomic_load(&j->err) && (k = atomic_fetch_add(&j->next, 1)) < j->n[1] * j->n[2];)
            if (vc_chunk(j, (int64_t[]){j->lo[0] + L, j->lo[1] + k / j->n[2], j->lo[2] + k % j->n[2]}, &tmp) && !atomic_exchange(&j->err, 1)) snprintf(j->msg, sizeof j->msg, "%s", errbuf);
        if (vc_meet(j)) vc_go(j);
        if (atomic_load(&j->err)) break;
        if (j->c) {   /* across x and y, a plane at a time */
            for (int64_t k; (k = atomic_fetch_add(&j->next, 1)) < j->zh - j->zl;) {
                uint8_t *p = j->t + (j->zl - j->base + k) * j->A;
                for (int64_t y = 0; y < R; y++) vc_xrow(p + y * j->C, j->C, j->c);
                vf_deblock_axis(p, 1, (size_t)j->C, (size_t)R, 0, 1, (size_t)j->C, j->c, 1);
            }
            if (vc_meet(j)) vc_go(j);
        }
        /* across z, and what is finished (all but the last plane, a face's side) copied out: 32 rows at a time */
        const int64_t end = j->c && L + 1 < j->nl ? j->zh - 1 : j->zh, *o = j->o, *sz = j->sz;
        for (int64_t k; (k = 32 * atomic_fetch_add(&j->next, 1)) < R;) {
            const int64_t m = R - k < 32 ? R - k : 32;
            if (j->c) for (int64_t f = j->zl; f + 1 < j->zh; f += 16) if (f > j->g[0])
                vf_deblock_axis(j->t + ((f - j->base - 16) * j->A + k * j->C), (size_t)m, (size_t)j->C, 18, (size_t)j->C, 1, (size_t)j->A, j->c, 1);
            for (int64_t z = j->done > o[0] ? j->done : o[0]; z < end && z < o[0] + sz[0]; z++)
                for (int64_t y = j->g[1] + k > o[1] ? j->g[1] + k : o[1]; y < j->g[1] + k + m && y < o[1] + sz[1]; y++) {
                    const int64_t x0 = o[2] > 0 ? o[2] : 0, x1 = o[2] + sz[2] < a->shape[2] ? o[2] + sz[2] : a->shape[2];
                    put_row(a, j->as, j->out, ((z - o[0]) * sz[1] + y - o[1]) * sz[2] + x0 - o[2], j->t + ((z - j->base) * j->A + (y - j->g[1]) * j->C + x0 - j->g[2]), x1 - x0);
                }
        }
        if (vc_meet(j)) {   /* the next layer: the two planes before it stay */
            if (L + 1 < j->nl) {
                memmove(j->t, j->t + (j->zh - 2 - j->base) * j->A, (size_t)(2 * j->A));
                j->base = j->zh - 2, j->done = end, j->zl = j->zh, j->zh = j->zh + 128 < j->e[0] ? j->zh + 128 : j->e[0];
            }
            vc_go(j);
        }
    }
    free(tmp);
    return 0;
}
/* 0 read, -1 failed, 1: not a box for this way */
static int vc_box(nt_arr *a, const int64_t crop[6], nt_dtype_host as, void *dst)
{
    const int64_t *o = crop, *sz = crop + 3, *S = a->shape;
    const int q0 = atomic_load(&a->vq16);
    if (!atomic_load(&a->vseen) || a->nch || a->chunk[0] != 128 || a->chunk[1] != 128 || a->chunk[2] != 128) return 1;   /* (the first read tells the step) */
    vjob j = {.a = a, .o = o, .sz = sz, .as = as, .out = dst, .c = q0 >= 128 && vc_deblock_on()};
    int inside = 1;
    for (int d = 0; d < 3; d++) {
        const int64_t b = o[d] < 0 ? 0 : o[d], e = o[d] + sz[d] > S[d] ? S[d] : o[d] + sz[d], m = j.c ? 16 : 0;
        if (e <= b) return 1;
        j.g[d] = b / 16 * 16 - m, j.e[d] = (e + 15) / 16 * 16 + m;
        if (j.g[d] < 0) j.g[d] = 0;
        if (j.e[d] > S[d]) j.e[d] = S[d];
        j.lo[d] = j.g[d] / 128, j.n[d] = (j.e[d] - 1) / 128 - j.lo[d] + 1, inside &= o[d] >= 0 && o[d] + sz[d] <= S[d];
    }
    const int64_t n = j.n[0] * j.n[1] * j.n[2];
    if (n << 21 <= a->cap || n < 8) return 1;   /* (the cache holds it, for the next box; a few chunks are not worth it) */
    if (j.c) {
        const float cf = 0.8f * ((float)q0 / 16) + 1.0f;
        j.c = (int)(cf < 1.0f ? 1.0f : cf > 24.0f ? 24.0f : cf);
    }
    j.C = j.e[2] - j.g[2], j.A = j.C * (j.e[1] - j.g[1]), j.nl = (int)j.n[0];
    j.base = j.zl = j.done = j.g[0], j.zh = (j.lo[0] + 1) * 128 < j.e[0] ? (j.lo[0] + 1) * 128 : j.e[0];
    dstore(NT_D_U8, &j.fill, 0, a->fill);
    if (!(j.t = malloc((size_t)(130 * j.A)))) return fail("out of memory (a layer of chunks)");
    if (!inside) memset(dst, 0, (size_t)(sz[0] * sz[1] * sz[2]) * hsize[as]);
    j.T = j.n[1] * j.n[2] < read_threads() ? (int)(j.n[1] * j.n[2]) : read_threads();
    pthread_mutex_init(&j.mu, 0), pthread_cond_init(&j.cv, 0);
    pthread_t th[32];
    int nt = 0;
    pthread_mutex_lock(&j.mu);   /* (T is what was started) */
    for (int i = 1; i < j.T; i++) if (!pthread_create(&th[nt], 0, vc_work, &j)) nt++;
    j.T = nt + 1;
    pthread_mutex_unlock(&j.mu);
    vc_work(&j);
    for (int i = 0; i < nt; i++) pthread_join(th[i], 0);
    free(j.t), pthread_mutex_destroy(&j.mu), pthread_cond_destroy(&j.cv);
    if (j.err) return fail("%s", j.msg);
    return atomic_load(&a->vq16) != q0;   /* (chunks of a larger step than any before: again, the other way) */
}
int nt_arr_read(nt_arr *a, const int64_t crop[6], nt_dtype_host as, void *dst)
{
    if (a->codec == C_VOLCOMP && a->st == S_U8) {
        const int r = vc_box(a, crop, as, dst);
        if (r <= 0) return r;
    }
    if (a->codec != C_VOLCOMP || a->st != S_U8 || !vc_deblock_on() || (atomic_load(&a->vseen) && atomic_load(&a->vq16) < 128))
        return read_plain(a, crop, as, dst);
    const int64_t *o = crop, *sz = crop + 3, *S = a->shape;
    if (sz[0] <= 0 || sz[1] <= 0 || sz[2] <= 0) return read_plain(a, crop, as, dst);
    int64_t g[6];   /* the grown region: block-aligned, one block of context each side, inside the array */
    for (int d = 0; d < 3; d++) {
        int64_t lo = o[d] < 0 ? 0 : o[d], hi = o[d] + sz[d] > S[d] ? S[d] : o[d] + sz[d];
        if (hi <= lo) return read_plain(a, crop, as, dst);   /* (wholly outside: zeros) */
        lo = lo / 16 * 16 - 16, hi = (hi + 15) / 16 * 16 + 16;
        g[d] = lo < 0 ? 0 : lo, g[3 + d] = (hi > S[d] ? S[d] : hi) - g[d];
    }
    const size_t gn = (size_t)(g[3] * g[4] * g[5]);
    uint8_t *t = malloc(gn);
    if (!t) return fail("out of memory (deblock region)");
    if (read_plain(a, g, NT_D_U8, t)) return free(t), -1;
    const int q16 = atomic_load(&a->vq16);
    if (q16 >= 128) volcomp_deblock_ex(t, (size_t)g[3], (size_t)g[4], (size_t)g[5], (float)q16 / 16, VOLCOMP_DEBLOCK_ZERO_GUARD);
    const int64_t total = sz[0] * sz[1] * sz[2];
    int inside = 1;
    for (int d = 0; d < 3; d++) inside &= o[d] >= 0 && o[d] + sz[d] <= S[d];
    if (!inside) memset(dst, 0, (size_t)total * hsize[as]);
    int64_t b[3], e[3];
    for (int d = 0; d < 3; d++) b[d] = o[d] < 0 ? 0 : o[d], e[d] = o[d] + sz[d] > S[d] ? S[d] : o[d] + sz[d];
    for (int64_t z = b[0]; z < e[0]; z++)
        for (int64_t y = b[1]; y < e[1]; y++)
            put_row(a, as, dst, ((z - o[0]) * sz[1] + (y - o[1])) * sz[2] + (b[2] - o[2]),
                    t + (size_t)(((z - g[0]) * g[4] + (y - g[1])) * g[5] + (b[2] - g[2])), e[2] - b[2]);
    free(t);
    return 0;
}

#ifndef NWC_FROZEN   /* (a frozen program, src/freeze.c, has no tensors) */
nt nt_arr_input(nt_arr *a, const int64_t crop[6], nt_dtype dt)
{
    const int64_t n = crop[3] * crop[4] * crop[5];
    void *p = malloc(n > 0 ? (size_t)n * 4 : 1);
    const int bad = nt_arr_read(a, crop, dt == NT_U8 ? NT_D_U8 : NT_D_F32, p);
    nt t = bad ? 0 : nt_input(dt == NT_U8 ? NT_U8 : NT_F32, 3, crop + 3, p);
    free(p);
    return t;
}
#endif

/* ---- sampler ---- */
struct nt_sampler {
    nt_arr *a, *mask;
    int64_t size[3];
    nt_dtype_host as;
    uint64_t seed;
    int slots, nthreads, stop;
    size_t bytes;
    uint8_t *buf;          /* slots * bytes */
    int64_t *org;          /* slots * 3 */
    int *state;            /* 0 free, 1 claimed, 2 ready, 3 failed */
    uint64_t claim, take;  /* next ticket to fill / to hand out */
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t *th;
};

static uint64_t splitmix(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static int pick(nt_sampler *s, uint64_t ticket, int64_t org[3])
{
    uint64_t rs = s->seed ^ (ticket * 0xd1342543de82ef95ull);
    const int64_t *S = s->a->shape;
    int64_t c[3];
    for (int t = 0; t < 1000; t++) {
        for (int d = 0; d < 3; d++) c[d] = S[d] ? (int64_t)(splitmix(&rs) % (uint64_t)S[d]) : 0;
        if (!s->mask) break;
        const int64_t *M = s->mask->shape;
        int64_t mc[6] = {0, 0, 0, 1, 1, 1};
        for (int d = 0; d < 3; d++) mc[d] = c[d] * M[d] / (S[d] ? S[d] : 1);
        uint8_t v = 0;
        if (nt_arr_read(s->mask, mc, NT_D_U8, &v)) return -1;
        if (v) break;
    }
    for (int d = 0; d < 3; d++) org[d] = c[d] - s->size[d] / 2;
    return 0;
}

static void *worker(void *arg)
{
    nt_sampler *s = arg;
    pthread_mutex_lock(&s->mu);
    for (;;) {
        while (!s->stop && s->claim >= s->take + (uint64_t)s->slots) pthread_cond_wait(&s->cv, &s->mu);
        if (s->stop) break;
        const uint64_t t = s->claim++;
        const int k = (int)(t % (uint64_t)s->slots);
        s->state[k] = 1;
        pthread_mutex_unlock(&s->mu);
        int64_t crop[6];
        int bad = pick(s, t, crop);
        for (int d = 0; d < 3; d++) crop[3 + d] = s->size[d];
        if (!bad) bad = nt_arr_read(s->a, crop, s->as, s->buf + k * s->bytes);
        pthread_mutex_lock(&s->mu);
        for (int d = 0; d < 3; d++) s->org[3 * k + d] = crop[d];
        s->state[k] = bad ? 3 : 2;
        pthread_cond_broadcast(&s->cv);
    }
    pthread_mutex_unlock(&s->mu);
    return 0;
}

nt_sampler *nt_sampler_open(nt_arr *a, nt_arr *mask, const int64_t size[3], nt_dtype_host as, int slots, int threads, uint64_t seed)
{
    if (!a || slots < 1 || threads < 1 || size[0] < 1 || size[1] < 1 || size[2] < 1) return fail("bad sampler arguments"), (nt_sampler *)0;
    nt_sampler *s = calloc(1, sizeof *s);
    s->a = a, s->mask = mask, s->as = as, s->seed = seed, s->slots = slots, s->nthreads = threads;
    memcpy(s->size, size, sizeof s->size);
    s->bytes = (size_t)(size[0] * size[1] * size[2]) * hsize[as];
    s->buf = malloc(s->bytes * slots), s->org = calloc(3 * (size_t)slots, sizeof *s->org), s->state = calloc(slots, sizeof *s->state);
    s->th = calloc(threads, sizeof *s->th);
    pthread_mutex_init(&s->mu, 0), pthread_cond_init(&s->cv, 0);
    for (int i = 0; i < threads; i++) pthread_create(&s->th[i], 0, worker, s);
    return s;
}

int nt_sampler_next(nt_sampler *s, void *dst, int64_t origin[3])
{
    pthread_mutex_lock(&s->mu);
    const int k = (int)(s->take % (uint64_t)s->slots);
    while (s->state[k] < 2) pthread_cond_wait(&s->cv, &s->mu);
    const int bad = s->state[k] == 3;
    if (!bad) {
        memcpy(dst, s->buf + k * s->bytes, s->bytes);   /* no worker touches slot k until take advances */
        if (origin) memcpy(origin, s->org + 3 * k, 3 * sizeof *origin);
    }
    s->state[k] = 0, s->take++;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
    return bad ? fail("sampler read failed") : 0;
}

#ifndef NWC_FROZEN
nt nt_sampler_input(nt_sampler *s, int64_t origin[3])
{
    void *p = malloc(s->bytes);
    nt t = 0;
    if (!nt_sampler_next(s, p, origin)) {
        if (s->as == NT_D_U16) {   /* tensors are U8 or F32 */
            float *f = malloc(s->bytes * 2);
            for (size_t i = 0; i < s->bytes / 2; i++) f[i] = ((uint16_t *)p)[i];
            t = nt_input(NT_F32, 3, s->size, f), free(f);
        } else t = nt_input(s->as == NT_D_U8 ? NT_U8 : NT_F32, 3, s->size, p);
    }
    free(p);
    return t;
}
#endif

void nt_sampler_close(nt_sampler *s)
{
    if (!s) return;
    pthread_mutex_lock(&s->mu);
    s->stop = 1;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
    for (int i = 0; i < s->nthreads; i++) pthread_join(s->th[i], 0);
    free(s->th), free(s->buf), free(s->org), free(s->state), free(s);
}
