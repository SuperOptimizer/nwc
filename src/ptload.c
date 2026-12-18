/* PyTorch checkpoints (torch.save's zip format) without torch: the zip's central directory, a pickle virtual machine for the
   subset torch writes (dicts, OrderedDict, lists, tuples, scalars, strings, globals, persistent ids, _rebuild_tensor_v2 /
   _rebuild_parameter), and the storages read in place from the mmapped file. nt_load_pt sets every nwc parameter or state whose
   name matches a tensor of the chosen dict ("model", "ema", ...; null: the top level), converting f32 / bf16 / f16 / f64 and
   any strides to f32. Opaque objects (an optimiser's state, a config) are skipped as values that are never looked at. */
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>
#include "nwc.h"
#include "jit.h"

typedef enum { PV_NONE, PV_BOOL, PV_INT, PV_FLOAT, PV_STR, PV_TUPLE, PV_LIST, PV_DICT, PV_GLOBAL, PV_OBJ, PV_STORAGE, PV_TENSOR, PV_MARK } pvk;

typedef struct pv pv;
struct pv {
    pvk k;
    int64_t i;
    double f;
    char *s;           /* STR, GLOBAL "module.name", STORAGE key */
    int n, cap;        /* TUPLE / LIST: items; DICT: 2 n items (key, value) */
    pv **it;
    /* STORAGE: dtype (0 f32, 1 bf16, 2 f16, 3 f64, 4 other); TENSOR: storage, offset, shape, strides */
    int dt;
    pv *st;
    int rank;
    int64_t off, shape[NT_MAXDIM], stride[NT_MAXDIM];
};

typedef struct {
    pv **stk;
    int sp, cap;
    pv **memo;
    int64_t nmemo, memolen;
    pv **all;   /* every value made, freed at the end */
    int64_t nall, capall;
} vm;

static pv *mk(vm *m, pvk k)
{
    pv *v = calloc(1, sizeof *v);
    v->k = k;
    if (m->nall == m->capall) m->capall = m->capall ? 2 * m->capall : 1024, m->all = realloc(m->all, sizeof(pv *) * (size_t)m->capall);
    m->all[m->nall++] = v;
    return v;
}
static void push(vm *m, pv *v)
{
    if (m->sp == m->cap) m->cap = m->cap ? 2 * m->cap : 256, m->stk = realloc(m->stk, sizeof(pv *) * (size_t)m->cap);
    m->stk[m->sp++] = v;
}
static pv *pop(vm *m)
{
    if (!m->sp) nwc_fail("pt: pickle stack underflow");
    return m->stk[--m->sp];
}
static void add(pv *c, pv *x)
{
    if (c->n == c->cap) c->cap = c->cap ? 2 * c->cap : 8, c->it = realloc(c->it, sizeof(pv *) * (size_t)c->cap);
    c->it[c->n++] = x;
}
static int markpos(vm *m)
{
    for (int i = m->sp - 1; i >= 0; i--)
        if (m->stk[i]->k == PV_MARK) return i;
    nwc_fail("pt: pickle MARK not found");
}
static void memo_put(vm *m, int64_t i, pv *v)
{
    if (i >= m->nmemo) {
        const int64_t n = i + 1 > 2 * m->nmemo ? i + 1 : 2 * m->nmemo;
        m->memo = realloc(m->memo, sizeof(pv *) * (size_t)n);
        memset(m->memo + m->nmemo, 0, sizeof(pv *) * (size_t)(n - m->nmemo));
        m->nmemo = n;
    }
    m->memo[i] = v;
    if (i + 1 > m->memolen) m->memolen = i + 1;
}
static pv *dict_get(const pv *d, const char *key)
{
    if (!d || d->k != PV_DICT) return nullptr;
    for (int i = 0; i < d->n; i++)
        if (d->it[2 * i]->k == PV_STR && !strcmp(d->it[2 * i]->s, key)) return d->it[2 * i + 1];
    return nullptr;
}
static void dict_set(pv *d, pv *k, pv *v)
{
    if (d->k != PV_DICT) return;   /* items set on an opaque object: ignored */
    if (2 * d->n + 2 > d->cap) d->cap = 2 * d->n + 16, d->it = realloc(d->it, sizeof(pv *) * (size_t)d->cap);
    d->it[2 * d->n] = k, d->it[2 * d->n + 1] = v, d->n++;
}

static pv *call(vm *m, pv *fn, pv *args)
{
    const char *f = fn->k == PV_GLOBAL ? fn->s : "";
    if (!strcmp(f, "collections.OrderedDict") || !strcmp(f, "builtins.dict")) return mk(m, PV_DICT);
    if (!strcmp(f, "torch._utils._rebuild_tensor_v2") || !strcmp(f, "torch._utils._rebuild_tensor")) {
        if (args->k != PV_TUPLE || args->n < 4 || args->it[0]->k != PV_STORAGE) nwc_fail("pt: malformed _rebuild_tensor_v2");
        pv *t = mk(m, PV_TENSOR), *sz = args->it[2], *sd = args->it[3];
        t->st = args->it[0], t->off = args->it[1]->i, t->rank = sz->n;
        if (sz->n > NT_MAXDIM || sd->n != sz->n) nwc_fail("pt: tensor of rank %d", sz->n);
        for (int i = 0; i < sz->n; i++) t->shape[i] = sz->it[i]->i, t->stride[i] = sd->it[i]->i;
        return t;
    }
    if (!strcmp(f, "torch._utils._rebuild_parameter") || !strcmp(f, "torch._utils._rebuild_parameter_with_state"))
        return args->n ? args->it[0] : mk(m, PV_NONE);
    pv *o = mk(m, PV_OBJ);
    o->s = fn->s;
    return o;
}

static int storage_dtype(const char *g)
{
    if (strstr(g, "BFloat16")) return 1;
    if (strstr(g, "Half")) return 2;
    if (strstr(g, "Double")) return 3;
    if (strstr(g, "Float")) return 0;
    return 4;
}

static uint64_t rd(const uint8_t *p, int n)
{
    uint64_t v = 0;
    for (int i = n - 1; i >= 0; i--) v = v << 8 | p[i];
    return v;
}
static char *dupn(const uint8_t *p, size_t n)
{
    char *s = malloc(n + 1);
    memcpy(s, p, n), s[n] = 0;
    return s;
}

/* runs the pickle; returns its result */
static pv *unpickle(vm *m, const uint8_t *p, size_t len)
{
    const uint8_t *e = p + len;
    while (p < e) {
        const uint8_t op = *p++;
        switch (op) {
        case 0x80: p++; break;                      /* PROTO */
        case 0x95: p += 8; break;                   /* FRAME */
        case '.': return pop(m);                    /* STOP */
        case '(': push(m, mk(m, PV_MARK)); break;
        case '}': push(m, mk(m, PV_DICT)); break;
        case ']': push(m, mk(m, PV_LIST)); break;
        case ')': push(m, mk(m, PV_TUPLE)); break;
        case 'N': push(m, mk(m, PV_NONE)); break;
        case 0x88: case 0x89: { pv *v = mk(m, PV_BOOL); v->i = op == 0x88; push(m, v); break; }
        case 'J': { pv *v = mk(m, PV_INT); v->i = (int32_t)rd(p, 4); p += 4; push(m, v); break; }
        case 'K': { pv *v = mk(m, PV_INT); v->i = p[0]; p += 1; push(m, v); break; }
        case 'M': { pv *v = mk(m, PV_INT); v->i = (int64_t)rd(p, 2); p += 2; push(m, v); break; }
        case 0x8a: {                                /* LONG1 */
            const int n = *p++;
            pv *v = mk(m, PV_INT);
            uint64_t u = n ? rd(p, n > 8 ? 8 : n) : 0;
            if (n && n < 8 && (p[n - 1] & 0x80)) u |= ~0ull << (8 * n);
            v->i = (int64_t)u, p += n;
            push(m, v);
            break;
        }
        case 'G': {                                 /* BINFLOAT, big-endian */
            uint64_t u = 0;
            for (int i = 0; i < 8; i++) u = u << 8 | p[i];
            pv *v = mk(m, PV_FLOAT);
            memcpy(&v->f, &u, 8), p += 8;
            push(m, v);
            break;
        }
        case 'X': case 0x8c: case 0x8d: case 'T': case 'U': case 'B': case 'C': case 0x8e: {   /* strings and bytes */
            const int nb = op == 0x8c || op == 'U' || op == 'C' ? 1 : op == 0x8d || op == 0x8e ? 8 : 4;
            const size_t n = (size_t)rd(p, nb);
            p += nb;
            pv *v = mk(m, PV_STR);
            v->s = dupn(p, n), p += n;
            push(m, v);
            break;
        }
        case 'c': {                                 /* GLOBAL module\nname\n */
            const uint8_t *a = p, *nl = memchr(p, '\n', (size_t)(e - p)), *b = nl + 1, *nl2 = memchr(b, '\n', (size_t)(e - b));
            pv *v = mk(m, PV_GLOBAL);
            v->s = malloc((size_t)(nl2 - a) + 1);
            memcpy(v->s, a, (size_t)(nl - a)), v->s[nl - a] = '.';
            memcpy(v->s + (nl - a) + 1, b, (size_t)(nl2 - b)), v->s[nl2 - a] = 0;
            p = nl2 + 1;
            push(m, v);
            break;
        }
        case 0x93: {                                /* STACK_GLOBAL */
            pv *nm = pop(m), *md = pop(m), *v = mk(m, PV_GLOBAL);
            v->s = malloc(strlen(md->s) + strlen(nm->s) + 2);
            sprintf(v->s, "%s.%s", md->s, nm->s);
            push(m, v);
            break;
        }
        case 't': case 'l': case 'd': {             /* TUPLE / LIST / DICT from the mark */
            const int mk0 = markpos(m);
            pv *v = mk(m, op == 't' ? PV_TUPLE : op == 'l' ? PV_LIST : PV_DICT);
            if (op == 'd') for (int i = mk0 + 1; i + 1 < m->sp; i += 2) dict_set(v, m->stk[i], m->stk[i + 1]);
            else for (int i = mk0 + 1; i < m->sp; i++) add(v, m->stk[i]);
            m->sp = mk0;
            push(m, v);
            break;
        }
        case 0x85: case 0x86: case 0x87: {          /* TUPLE1..3 */
            const int n = op - 0x84;
            pv *v = mk(m, PV_TUPLE);
            for (int i = m->sp - n; i < m->sp; i++) add(v, m->stk[i]);
            m->sp -= n;
            push(m, v);
            break;
        }
        case 'a': { pv *x = pop(m); if (m->stk[m->sp - 1]->k == PV_LIST) add(m->stk[m->sp - 1], x); break; }
        case 'e': {
            const int mk0 = markpos(m);
            pv *l = m->stk[mk0 - 1];
            if (l->k == PV_LIST) for (int i = mk0 + 1; i < m->sp; i++) add(l, m->stk[i]);
            m->sp = mk0;
            break;
        }
        case 's': { pv *v = pop(m), *k = pop(m); dict_set(m->stk[m->sp - 1], k, v); break; }
        case 'u': {
            const int mk0 = markpos(m);
            pv *d = m->stk[mk0 - 1];
            for (int i = mk0 + 1; i + 1 < m->sp; i += 2) dict_set(d, m->stk[i], m->stk[i + 1]);
            m->sp = mk0;
            break;
        }
        case 0x8f: push(m, mk(m, PV_LIST)); break;  /* EMPTY_SET (a list will do) */
        case 0x90: { const int mk0 = markpos(m); m->sp = mk0; break; }   /* ADDITEMS */
        case 0x91: { const int mk0 = markpos(m); m->sp = mk0; push(m, mk(m, PV_LIST)); break; }   /* FROZENSET */
        case 'R': { pv *a = pop(m), *f = pop(m); push(m, call(m, f, a)); break; }
        case 0x81: { pv *a = pop(m), *c = pop(m); push(m, call(m, c, a)); break; }   /* NEWOBJ */
        case 'b': pop(m); break;                    /* BUILD: state ignored */
        case 'Q': {                                 /* BINPERSID: ('storage', type, key, location, numel) */
            pv *id = pop(m), *v = mk(m, PV_STORAGE);
            if (id->k != PV_TUPLE || id->n < 3) nwc_fail("pt: unknown persistent id");
            v->dt = storage_dtype(id->it[1]->k == PV_GLOBAL ? id->it[1]->s : "");
            v->s = id->it[2]->s;
            push(m, v);
            break;
        }
        case 'q': memo_put(m, p[0], m->stk[m->sp - 1]); p += 1; break;
        case 'r': memo_put(m, (int64_t)rd(p, 4), m->stk[m->sp - 1]); p += 4; break;
        case 0x94: memo_put(m, m->memolen, m->stk[m->sp - 1]); break;   /* MEMOIZE: the next index */
        case 'h': push(m, m->memo[p[0]]); p += 1; break;
        case 'j': push(m, m->memo[rd(p, 4)]); p += 4; break;
        case '0': pop(m); break;
        case '1': m->sp = markpos(m); break;
        case '2': push(m, m->stk[m->sp - 1]); break;
        default: nwc_fail("pt: unsupported pickle opcode 0x%02x", op);
        }
    }
    nwc_fail("pt: pickle without STOP");
}

/* ---- zip ---- */
typedef struct { char *name; uint64_t off, size; } zent;
typedef struct { const uint8_t *b; size_t len; zent *e; int n; } zipf;

static int zip_open(zipf *z, const uint8_t *b, size_t len)
{
    z->b = b, z->len = len, z->e = nullptr, z->n = 0;
    int64_t eocd = -1;
    for (int64_t i = (int64_t)len - 22; i >= 0 && i >= (int64_t)len - 65557; i--)
        if (rd(b + i, 4) == 0x06054b50) { eocd = i; break; }
    if (eocd < 0) return -1;
    uint64_t n = rd(b + eocd + 10, 2), cd = rd(b + eocd + 16, 4);
    if ((n == 0xffff || cd == 0xffffffffu) && eocd >= 20 && rd(b + eocd - 20, 4) == 0x07064b50) {
        const uint64_t z64 = rd(b + eocd - 20 + 8, 8);
        if (z64 + 56 > len || rd(b + z64, 4) != 0x06064b50) return -1;
        n = rd(b + z64 + 32, 8), cd = rd(b + z64 + 48, 8);
    }
    z->e = calloc(n ? n : 1, sizeof *z->e);
    uint64_t p = cd;
    for (uint64_t i = 0; i < n; i++) {
        if (p + 46 > len || rd(b + p, 4) != 0x02014b50) return -1;
        const int meth = (int)rd(b + p + 10, 2), nl = (int)rd(b + p + 28, 2), xl = (int)rd(b + p + 30, 2), cl = (int)rd(b + p + 32, 2);
        uint64_t csz = rd(b + p + 20, 4), usz = rd(b + p + 24, 4), loc = rd(b + p + 42, 4);
        for (uint64_t x = p + 46 + (uint64_t)nl; x + 4 <= p + 46 + (uint64_t)nl + (uint64_t)xl;) {   /* zip64 extra */
            const int id = (int)rd(b + x, 2), sz = (int)rd(b + x + 2, 2);
            if (id == 1) {
                uint64_t q = x + 4;
                if (usz == 0xffffffffu) usz = rd(b + q, 8), q += 8;
                if (csz == 0xffffffffu) csz = rd(b + q, 8), q += 8;
                if (loc == 0xffffffffu) loc = rd(b + q, 8);
            }
            x += 4 + (uint64_t)sz;
        }
        if (meth != 0) return -1;   /* torch stores, never deflates */
        if (loc + 30 > len) return -1;
        const uint64_t data = loc + 30 + rd(b + loc + 26, 2) + rd(b + loc + 28, 2);
        z->e[z->n++] = (zent){dupn(b + p + 46, (size_t)nl), data, usz};
        p += 46 + (uint64_t)nl + (uint64_t)xl + (uint64_t)cl;
    }
    return 0;
}
static const zent *zip_find(const zipf *z, const char *suffix)
{
    const size_t ls = strlen(suffix);
    for (int i = 0; i < z->n; i++) {
        const size_t ln = strlen(z->e[i].name);
        if (ln >= ls && !strcmp(z->e[i].name + ln - ls, suffix) && (ln == ls || z->e[i].name[ln - ls - 1] == '/')) return &z->e[i];
    }
    return nullptr;
}

static float bf16f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static float f16f(uint16_t h)
{
    const uint32_t s = (uint32_t)(h >> 15) << 31, ex = (h >> 10) & 31, mt = h & 1023;
    float f;
    if (ex == 31) { uint32_t u = s | 0x7f800000u | mt << 13; memcpy(&f, &u, 4); return f; }
    f = ex ? ldexpf((float)(1024 + mt), (int)ex - 25) : ldexpf((float)mt, -24);
    return s ? -f : f;
}

/* name as nwc keys it: "_orig_mod." and "module." removed, then `strip` if it begins the name */
static void norm_name(const char *in, const char *strip, char *out, size_t cap)
{
    size_t o = 0;
    for (const char *s = in; *s && o + 1 < cap;) {
        if (!strncmp(s, "_orig_mod.", 10)) { s += 10; continue; }
        if ((s == in || s[-1] == '.') && !strncmp(s, "module.", 7)) { s += 7; continue; }
        out[o++] = *s++;
    }
    out[o] = 0;
    const size_t ls = strip ? strlen(strip) : 0;
    if (ls && !strncmp(out, strip, ls)) memmove(out, out + ls, strlen(out + ls) + 1);
}

/* a checkpoint open: its bytes mapped, its zip directory, its pickle run */
typedef struct {
    const uint8_t *b;
    size_t len;
    int heap;   /* b is malloc'd (a .pt.zst decompressed), not mapped */
    zipf z;
    vm m;
    pv *root;
    char dir[512];   /* the archive's folder: "<name>/" before data.pkl */
} ptf;
static void pt_unmap(ptf *f)
{
    if (f->heap) free((void *)f->b);
    else munmap((void *)f->b, f->len);
}
/* a zstd-compressed checkpoint (`zstd x.pt`: mega's files are compressed at rest) decompressed whole into memory; -1 on error */
static int pt_unzstd(ptf *f, const char *path)
{
    const unsigned long long n = ZSTD_getFrameContentSize(f->b, f->len);
    size_t cap = n != ZSTD_CONTENTSIZE_UNKNOWN && n != ZSTD_CONTENTSIZE_ERROR ? (size_t)n : 4 * f->len, used = 0;
    uint8_t *o = malloc(cap ? cap : 1);
    ZSTD_DStream *ds = ZSTD_createDStream();
    ZSTD_initDStream(ds);
    ZSTD_inBuffer in = {f->b, f->len, 0};
    size_t r = 1;
    while (o && (in.pos < in.size || r)) {
        if (used == cap) { cap *= 2; uint8_t *g = realloc(o, cap); if (!g) { free(o), o = nullptr; break; } o = g; }
        ZSTD_outBuffer out = {o + used, cap - used, 0};
        r = ZSTD_decompressStream(ds, &out, &in);
        used += out.pos;
        if (ZSTD_isError(r)) { fprintf(stderr, "nwc: %s: zstd: %s\n", path, ZSTD_getErrorName(r)); free(o), o = nullptr; break; }
        if (!r && in.pos == in.size) break;
    }
    ZSTD_freeDStream(ds);
    munmap((void *)f->b, f->len);
    if (!o) return -1;
    f->b = o, f->len = used, f->heap = 1;
    return 0;
}
static int pt_open(ptf *f, const char *path)
{
    char dp[1200];
    path = nwc_ckpt_path(path, 0, dp, sizeof dp);   /* (a dry run's own checkpoint: ckpt.c) */
    memset(f, 0, sizeof *f);
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) < 0) { close(fd); return -1; }
    f->len = (size_t)st.st_size;
    f->b = mmap(nullptr, f->len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (f->b == MAP_FAILED) return -1;
    if (f->len >= 4 && f->b[0] == 0x28 && f->b[1] == 0xB5 && f->b[2] == 0x2F && f->b[3] == 0xFD && pt_unzstd(f, path)) return -1;
    const zent *pk = nullptr;
    if (zip_open(&f->z, f->b, f->len) || !(pk = zip_find(&f->z, "data.pkl"))) {
        fprintf(stderr, "nwc: %s: not a torch zip checkpoint\n", path);
        pt_unmap(f);
        return -1;
    }
    snprintf(f->dir, sizeof f->dir, "%.*s", (int)(strlen(pk->name) - 8), pk->name);
    f->root = unpickle(&f->m, f->b + pk->off, (size_t)pk->size);
    return 0;
}
static void pt_close(ptf *f)
{
    for (int64_t i = 0; i < f->m.nall; i++) {
        pv *v = f->m.all[i];
        if (v->k == PV_STR || v->k == PV_GLOBAL) free(v->s);
        free(v->it), free(v);
    }
    free(f->m.all), free(f->m.stk), free(f->m.memo);
    for (int i = 0; i < f->z.n; i++) free(f->z.e[i].name);
    free(f->z.e);
    pt_unmap(f);
}

/* ---- a value as JSON (nt_pt_json): opaque objects, storages and tensors as null ---- */
typedef struct { char *s; size_t n, cap; } sbuf;
static void sputs(sbuf *o, const char *t)
{
    const size_t n = strlen(t);
    if (o->n + n + 1 > o->cap) o->cap = 2 * (o->n + n + 1) + 64, o->s = realloc(o->s, o->cap);
    memcpy(o->s + o->n, t, n + 1), o->n += n;
}
static void jstr_out(sbuf *o, const char *s)
{
    sputs(o, "\"");
    for (const unsigned char *c = (const unsigned char *)s; *c; c++) {
        char e[8];
        if (*c == '"' || *c == '\\') e[0] = '\\', e[1] = (char)*c, e[2] = 0;
        else if (*c < 0x20) snprintf(e, sizeof e, "\\u%04x", *c);
        else e[0] = (char)*c, e[1] = 0;
        sputs(o, e);
    }
    sputs(o, "\"");
}
static void json_out(sbuf *o, const pv *v, int depth)
{
    char t[40];
    if (!v || depth > 64) { sputs(o, "null"); return; }
    switch (v->k) {
    case PV_BOOL: sputs(o, v->i ? "true" : "false"); break;
    case PV_INT: snprintf(t, sizeof t, "%lld", (long long)v->i), sputs(o, t); break;
    case PV_FLOAT:
        if (isfinite(v->f)) snprintf(t, sizeof t, "%.17g", v->f), sputs(o, t);
        else sputs(o, "null");
        break;
    case PV_STR: jstr_out(o, v->s); break;
    case PV_TUPLE: case PV_LIST:
        sputs(o, "[");
        for (int i = 0; i < v->n; i++) { if (i) sputs(o, ","); json_out(o, v->it[i], depth + 1); }
        sputs(o, "]");
        break;
    case PV_DICT:
        sputs(o, "{");
        for (int i = 0; i < v->n; i++) {
            const pv *k = v->it[2 * i];
            if (i) sputs(o, ",");
            if (k->k == PV_STR) jstr_out(o, k->s);
            else { sbuf kb = {0}; json_out(&kb, k, depth + 1); jstr_out(o, kb.s ? kb.s : ""); free(kb.s); }
            sputs(o, ":");
            json_out(o, v->it[2 * i + 1], depth + 1);
        }
        sputs(o, "}");
        break;
    default: sputs(o, "null");
    }
}
char *nt_pt_json(const char *path, const char *key)
{
    ptf f;
    if (pt_open(&f, path)) return nullptr;
    const pv *v = key ? dict_get(f.root, key) : f.root;
    sbuf o = {0};
    if (v) json_out(&o, v, 0);
    pt_close(&f);
    return o.s;
}

/* the parameters a load filled (any nt_load_pt of the process): nt_pt_loaded, for a caller's check that nothing it needs kept its
   initial values (megadv: a checkpoint whose names miss a parameter) */
static const nt_node **ptl;
static int nptl, captl;
static void pt_mark(const nt_node *p)
{
    for (int i = 0; i < nptl; i++)
        if (ptl[i] == p) return;
    if (nptl == captl) ptl = realloc(ptl, sizeof *ptl * (size_t)(captl = captl ? 2 * captl : 256));
    ptl[nptl++] = p;
}
int nt_pt_loaded(nt p)
{
    for (int i = 0; i < nptl; i++)
        if (ptl[i] == p) return 1;
    return 0;
}

/* a tensor's values as f32, contiguous (malloc'd); null if it is not floating point */
static float *pt_f32(const ptf *f, const char *path, const pv *t, const char *nm)
{
    char sk[600];
    snprintf(sk, sizeof sk, "%sdata/%s", f->dir, t->st->s);
    const zent *ze = zip_find(&f->z, sk);
    if (!ze) nwc_fail("%s: storage %s missing", path, sk);
    const int esz = t->st->dt == 0 ? 4 : t->st->dt == 3 ? 8 : t->st->dt == 4 ? 0 : 2;
    if (!esz) return nullptr;
    int64_t n = 1;
    for (int a = 0; a < t->rank; a++) n *= t->shape[a];
    float *o = malloc(sizeof(float) * (size_t)(n ? n : 1));
    const uint8_t *base = f->b + ze->off;
    int64_t want = 1, dense = 1;   /* (row-major and whole: read straight through, not an index per element) */
    for (int a = t->rank - 1; a >= 0; a--) dense &= t->shape[a] == 1 || t->stride[a] == want, want *= t->shape[a];
    if (dense && n > 0) {
        if ((uint64_t)(t->off + n) * (uint64_t)esz > ze->size) nwc_fail("%s: tensor '%s' reads past its storage", path, nm);
        const uint8_t *q = base + t->off * esz;
        if (t->st->dt == 0) memcpy(o, q, (size_t)n * 4);
        else if (t->st->dt == 3) for (int64_t e = 0; e < n; e++) { double x; memcpy(&x, q + 8 * e, 8); o[e] = (float)x; }
        else if (t->st->dt == 1) for (int64_t e = 0; e < n; e++) o[e] = bf16f((uint16_t)rd(q + 2 * e, 2));
        else for (int64_t e = 0; e < n; e++) o[e] = f16f((uint16_t)rd(q + 2 * e, 2));
        return o;
    }
    for (int64_t e = 0; e < n; e++) {
        int64_t r = e, src = t->off;
        for (int a = t->rank - 1; a >= 0; a--) src += (r % t->shape[a]) * t->stride[a], r /= t->shape[a];
        if ((uint64_t)(src + 1) * (uint64_t)esz > ze->size) nwc_fail("%s: tensor '%s' reads past its storage", path, nm);
        const uint8_t *q = base + src * esz;
        if (t->st->dt == 0) memcpy(o + e, q, 4);
        else if (t->st->dt == 3) { double x; memcpy(&x, q, 8); o[e] = (float)x; }
        else o[e] = t->st->dt == 1 ? bf16f((uint16_t)rd(q, 2)) : f16f((uint16_t)rd(q, 2));
    }
    return o;
}
int nwc_pt_each(const char *path, const char *key, void (*fn)(void *u, const char *name, int rank, const int64_t *shape, const float *v), void *u)
{
    ptf f;
    if (pt_open(&f, path)) return -1;
    pv *d = key ? dict_get(f.root, key) : f.root;
    int c = -1;
    if (d && d->k == PV_DICT) {
        c = 0;
        for (int i = 0; i < d->n; i++) {
            pv *k = d->it[2 * i], *t = d->it[2 * i + 1];
            if (k->k != PV_STR || t->k != PV_TENSOR) continue;
            char nm[512];
            norm_name(k->s, nullptr, nm, sizeof nm);
            float *o = pt_f32(&f, path, t, nm);
            if (!o) continue;
            fn(u, nm, t->rank, t->shape, o), c++;
            free(o);
        }
    }
    pt_close(&f);
    return c;
}
int nt_load_pt(const char *path, const char *key, const char *strip)
{
    ptf f;
    if (pt_open(&f, path)) return -1;
    nwc_ckpt_loaded_prec(nullptr);   /* (a torch checkpoint carries no training precision: f32) */
    pv *d = key ? dict_get(f.root, key) : f.root;
    if (!d || d->k != PV_DICT) {
        fprintf(stderr, "nwc: %s: no dict '%s' at the top level\n", path, key ? key : "");
        pt_close(&f);
        return -1;
    }
    int np = 0;
    for (nt_node *p = nwc_persist_head(); p; p = p->pnext) np++;
    nt_node **ps = malloc(sizeof *ps * (size_t)(np + 1));
    np = 0;
    for (nt_node *p = nwc_persist_head(); p; p = p->pnext) ps[np++] = p;
    char *used = calloc((size_t)np + 1, 1);
    int loaded = 0, skipped = 0;
    const int verbose = getenv("NWC_PT_VERBOSE") && atoi(getenv("NWC_PT_VERBOSE"));
    const int rowsok = getenv("NWC_PT_ROWS") && atoi(getenv("NWC_PT_ROWS"));
    for (int i = 0; i < d->n; i++) {
        pv *k = d->it[2 * i], *t = d->it[2 * i + 1];
        if (k->k != PV_STR || t->k != PV_TENSOR) continue;
        char nm[512];
        norm_name(k->s, strip, nm, sizeof nm);
        int hit = -1;
        for (int j = 0; j < np && hit < 0; j++) if (!used[j] && ps[j]->name && !strcmp(ps[j]->name, nm)) hit = j;
        if (hit < 0) {
            if (verbose) fprintf(stderr, "nwc: %s: no tensor for '%s'\n", path, nm);
            skipped++;
            continue;
        }
        nt_node *p = ps[hit];
        int ok = p->rank == t->rank;
        int64_t n = 1;
        for (int a = 0; ok && a < p->rank; a++) ok = p->shape[a] == t->shape[a], n *= t->shape[a];
        int rows = 0;   /* NWC_PT_ROWS=1: a tensor with more rows (axis 0) than the program's, the rest equal, gives its first rows
                           (megadv ssl's DINO / iBOT prototypes: fewer than the checkpoint's 131072, initialised from a subset) */
        if (!ok && rowsok && p->rank == t->rank && p->rank >= 1 && t->shape[0] > p->shape[0]) {
            rows = 1;
            for (int a = 1; a < p->rank; a++) rows &= p->shape[a] == t->shape[a];
            ok = rows;
        }
        if (!ok) {
            char sb[96];
            nwc_fail("%s: tensor '%s' has a different shape (the program's is %s)", path, nm, nwc_shape_str(p, sb, sizeof sb));
        }
        float *o = pt_f32(&f, path, t, nm);
        if (!o) nwc_fail("%s: tensor '%s' is not floating point", path, nm);
        if (rows) {   /* (row-major: the first rows are the leading part; the rest dropped) */
            int64_t pn = 1;
            for (int a = 0; a < p->rank; a++) pn *= p->shape[a];
            o = realloc(o, sizeof *o * (size_t)pn);
            if (verbose) fprintf(stderr, "nwc: %s: '%s': the first %lld of %lld rows\n", path, nm, (long long)p->shape[0], (long long)t->shape[0]);
        }
        nwc_param_take(p, o);   /* (o is its value now: not copied, nor made doubles) */
        used[hit] = 1, loaded++;
        pt_mark(p);
    }
    int missing = 0;
    for (int j = 0; j < np; j++)
        if (!used[j] && ps[j]->op == OP_PARAM) {
            if (verbose || missing < 8) fprintf(stderr, "nwc: %s: parameter '%s' not in the checkpoint\n", path, ps[j]->name);
            missing++;
        }
    if (verbose || missing || skipped)
        fprintf(stderr, "nwc: %s[%s]: %d tensors loaded, %d not in the program, %d parameters not loaded\n", path, key ? key : "", loaded,
                skipped, missing);
    free(used), free(ps);
    pt_close(&f);
    return loaded;
}
