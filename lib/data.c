/* nt_data: zarr v2/v3 reader and background crop sampler (see include/nt_data.h). */
#include <blosc.h>
#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#include <zstd.h>
#include "nt_data.h"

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

/* ---- arrays ---- */
typedef enum { C_RAW, C_ZSTD, C_BLOSC, C_ZLIB } codec;
typedef enum { S_U8, S_I8, S_U16, S_I16, S_U32, S_I32, S_F32, S_F64 } stype;
static const int ssize[] = {1, 1, 2, 2, 4, 4, 4, 8};

struct nt_arr {
    char *dir;
    int v3, sep, prefix;   /* v3 keys are "c" + sep + ...; v2 keys "i.j.k" */
    int64_t shape[3], chunk[3];
    stype st;
    codec codec;
    double fill;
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
    return fail("unsupported zarr codec '%s'", n);
}

void nt_arr_shape(const nt_arr *a, int64_t s[3]) { memcpy(s, a->shape, sizeof a->shape); }
void nt_arr_chunks(const nt_arr *a, int64_t c[3]) { memcpy(c, a->chunk, sizeof a->chunk); }
void nt_arr_close(nt_arr *a)
{
    if (a) free(a->dir), free(a);
}

static int get3(const jv *v, int64_t out[3], const char *what)
{
    if (!v || v->t != 'a' || v->n != 3) return fail("zarr %s: only rank 3 arrays are supported", what);
    for (int i = 0; i < 3; i++) out[i] = (int64_t)v->kid[i].num;
    return 0;
}

static int parse_meta(nt_arr *a, const jv *root)
{
    a->sep = '.', a->codec = C_RAW;
    if (!a->v3) {
        const jv *comp = jget(root, "compressor"), *ord = jget(root, "order"), *ds = jget(root, "dimension_separator"), *fv = jget(root, "fill_value"), *fl = jget(root, "filters");
        if (get3(jget(root, "shape"), a->shape, "shape") || get3(jget(root, "chunks"), a->chunk, "chunks")) return -1;
        if (parse_dtype(jstr(jget(root, "dtype")), &a->st, 0)) return -1;
        if (jstr(ord) && jstr(ord)[0] != 'C') return fail("zarr order F is not supported");
        if (fl && fl->t == 'a' && fl->n) return fail("zarr filters are not supported");
        if (comp && comp->t == 'o' && (!jstr(jget(comp, "id")) || parse_codec_name(jstr(jget(comp, "id")), &a->codec))) return -1;
        if (jstr(ds)) a->sep = jstr(ds)[0];
        if (fv && fv->t == 'd') a->fill = fv->num;
    } else {
        const jv *cg = jget(jget(root, "chunk_grid"), "configuration"), *cke = jget(root, "chunk_key_encoding"), *cs = jget(root, "codecs"), *fv = jget(root, "fill_value");
        if (!jstr(jget(root, "node_type")) || strcmp(jstr(jget(root, "node_type")), "array")) return fail("zarr.json is not an array");
        if (get3(jget(root, "shape"), a->shape, "shape") || get3(jget(cg, "chunk_shape"), a->chunk, "chunk_shape")) return -1;
        if (parse_dtype(jstr(jget(root, "data_type")), &a->st, 1)) return -1;
        a->sep = '/', a->prefix = 1;
        if (jstr(jget(cke, "name")) && !strcmp(jstr(jget(cke, "name")), "v2")) a->sep = '.', a->prefix = 0;
        if (jstr(jget(jget(cke, "configuration"), "separator"))) a->sep = jstr(jget(jget(cke, "configuration"), "separator"))[0];
        if (fv && fv->t == 'd') a->fill = fv->num;
        for (int i = 0; cs && i < cs->n; i++) {
            const char *name = jstr(jget(&cs->kid[i], "name"));
            if (!name) continue;
            if (!strcmp(name, "bytes")) {
                const char *e = jstr(jget(jget(&cs->kid[i], "configuration"), "endian"));
                if (e && strcmp(e, "little") && ssize[a->st] > 1) return fail("big endian zarr data is not supported");
            } else if (!strcmp(name, "crc32c")) {
                return fail("zarr v3 codec 'crc32c' is not supported");
            } else if (parse_codec_name(name, &a->codec)) return -1;
        }
    }
    for (int i = 0; i < 3; i++)
        if (a->shape[i] < 0 || a->chunk[i] <= 0) return fail("bad zarr shape/chunks");
    return 0;
}

nt_arr *nt_arr_open(const char *path)
{
    nt_arr *a = calloc(1, sizeof *a);
    a->dir = strdup(path);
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
out:
    jfree(&root), free(txt), free(fn);
    if (bad) nt_arr_close(a), a = 0;
    return a;
}

/* decode one chunk file to ce bytes at out; 1 = missing (fill), 0 = ok, -1 = error */
static int load_chunk(const nt_arr *a, const int64_t ci[3], uint8_t *out, size_t ce)
{
    char *fn = malloc(strlen(a->dir) + 80);
    if (a->v3 && a->prefix) sprintf(fn, "%s/c%c%lld%c%lld%c%lld", a->dir, a->sep, (long long)ci[0], a->sep, (long long)ci[1], a->sep, (long long)ci[2]);
    else sprintf(fn, "%s/%lld%c%lld%c%lld", a->dir, (long long)ci[0], a->sep, (long long)ci[1], a->sep, (long long)ci[2]);
    void *raw;
    size_t n;
    const int miss = read_file(fn, &raw, &n);
    free(fn);
    if (miss) return 1;
    int r = 0;
    switch (a->codec) {
    case C_RAW:
        if (n != ce) r = fail("chunk size %zu, want %zu", n, ce);
        else memcpy(out, raw, ce);
        break;
    case C_ZSTD: {
        const size_t g = ZSTD_decompress(out, ce, raw, n);
        if (ZSTD_isError(g) || g != ce) r = fail("zstd chunk failed");
        break;
    }
    case C_BLOSC:
        if (blosc_decompress_ctx(raw, out, ce, 1) != (int)ce) r = fail("blosc chunk failed");
        break;
    case C_ZLIB: {
        z_stream z = {0};
        z.next_in = raw, z.avail_in = (uInt)n, z.next_out = out, z.avail_out = (uInt)ce;
        if (inflateInit2(&z, 15 + 32) != Z_OK) r = fail("zlib init failed");
        else {
            const int e = inflate(&z, Z_FINISH);
            if (e != Z_STREAM_END || z.total_out != ce) r = fail("zlib chunk failed");
            inflateEnd(&z);
        }
        break;
    }
    }
    free(raw);
    return r;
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

int nt_arr_read(nt_arr *a, const int64_t crop[6], nt_dtype_host as, void *dst)
{
    const int64_t *o = crop, *sz = crop + 3, *S = a->shape, *C = a->chunk;
    if (sz[0] < 0 || sz[1] < 0 || sz[2] < 0) return fail("negative crop size");
    uint8_t *out = dst;
    const int64_t total = sz[0] * sz[1] * sz[2];
    if (!total) return 0;
    const size_t ce = (size_t)(C[0] * C[1] * C[2]) * ssize[a->st];
    uint8_t *buf = malloc(ce);
    int64_t lo[3], hi[3];   /* chunk index range of the crop, clipped to the array */
    for (int d = 0; d < 3; d++) {
        const int64_t b = o[d] < 0 ? 0 : o[d], e = o[d] + sz[d] > S[d] ? S[d] : o[d] + sz[d];
        lo[d] = b / C[d], hi[d] = e > b ? (e - 1) / C[d] : lo[d] - 1;
    }
    memset(out, 0, (size_t)total * hsize[as]);   /* outside the array reads 0 */
    int r = 0;
    for (int64_t cz = lo[0]; cz <= hi[0] && !r; cz++)
        for (int64_t cy = lo[1]; cy <= hi[1] && !r; cy++)
            for (int64_t cx = lo[2]; cx <= hi[2] && !r; cx++) {
                const int64_t ci[3] = {cz, cy, cx};
                const int m = load_chunk(a, ci, buf, ce);
                if (m < 0) {
                    r = -1;
                    break;
                }
                int64_t b[3], e[3];   /* intersection, array coords */
                for (int d = 0; d < 3; d++) {
                    b[d] = ci[d] * C[d] > o[d] ? ci[d] * C[d] : o[d];
                    e[d] = (ci[d] + 1) * C[d] < o[d] + sz[d] ? (ci[d] + 1) * C[d] : o[d] + sz[d];
                    if (e[d] > S[d]) e[d] = S[d];
                }
                for (int64_t z = b[0]; z < e[0]; z++)
                    for (int64_t y = b[1]; y < e[1]; y++) {
                        const int64_t oi = ((z - o[0]) * sz[1] + (y - o[1])) * sz[2] + (b[2] - o[2]);
                        const uint8_t *src = buf + (size_t)(((z - ci[0] * C[0]) * C[1] + (y - ci[1] * C[1])) * C[2] + (b[2] - ci[2] * C[2])) * ssize[a->st];
                        const int64_t n = e[2] - b[2];
                        if (m) for (int64_t x = 0; x < n; x++) dstore(as, out, oi + x, a->fill);
                        else if ((a->st == S_U8 && as == NT_D_U8) || (a->st == S_U16 && as == NT_D_U16) || (a->st == S_F32 && as == NT_D_F32))
                            memcpy(out + (size_t)oi * hsize[as], src, (size_t)n * hsize[as]);
                        else for (int64_t x = 0; x < n; x++) dstore(as, out, oi + x, sload(a->st, src + x * ssize[a->st]));
                    }
            }
    free(buf);
    return r;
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
