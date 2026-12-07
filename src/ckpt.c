/* Checkpoints of every persistent tensor (params and optimiser state) by name: nwc's own format and safetensors. */
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nwc.h"

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "checkpoints are little-endian on disk");

/* the persistent tensors in creation order */
static int persist_list(nt_node ***out)
{
    int n = 0;
    for (nt_node *p = nwc_persist_head(); p; p = p->pnext) n++;
    nt_node **a = calloc((size_t)n + 1, sizeof *a);
    int i = n;
    for (nt_node *p = nwc_persist_head(); p; p = p->pnext) a[--i] = p;
    *out = a;
    return n;
}

typedef struct { char *name; int rank; int64_t shape[NT_MAXDIM]; float *data; } entry;

/* apply loaded entries by name: shape mismatch fails, unknown names are skipped with a warning */
static void apply(const char *path, int n, entry *e)
{
    nt_node **ps;
    const int np = persist_list(&ps);
    char *used = calloc((size_t)np + 1, 1);
    for (int i = 0; i < n; i++) {
        int hit = -1;
        for (int j = 0; j < np && hit < 0; j++) if (!used[j] && !strcmp(ps[j]->name, e[i].name)) hit = j;
        if (hit < 0) { fprintf(stderr, "nwc: %s: skipping unknown tensor '%s'\n", path, e[i].name); continue; }
        nt_node *p = ps[hit];
        int ok = p->rank == e[i].rank;
        for (int d = 0; ok && d < p->rank; d++) ok = p->shape[d] == e[i].shape[d];
        if (!ok) {
            char b[96];
            free(used), free(ps);
            nwc_fail("checkpoint %s: tensor '%s' has a different shape (the program's is %s)", path, e[i].name, nwc_shape_str(p, b, sizeof b));
        }
        used[hit] = 1;
        nt_param_set(p, e[i].data);
    }
    free(used), free(ps);
}

static void free_entries(int n, entry *e)
{
    for (int i = 0; i < n; i++) free(e[i].name), free(e[i].data);
    free(e);
}

static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)sz + 1);
    if (sz < 0 || fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f), free(b); return nullptr; }
    fclose(f);
    b[sz] = 0, *len = (size_t)sz;
    return b;
}

/* host f32 copy of a persistent tensor (synced from whichever backend holds the current value) */
static float *tensor_f32(nt_node *p)
{
    const int64_t m = nwc_numel(p);
    float *d = malloc((size_t)(m ? m : 1) * 4);
    nt_param_get(p, d);
    return d;
}

/* ---- nwc format: "NWCKPT\0\0", u32 version, u32 count, then per tensor: u32 name length, name, u32 dtype (0 = f32),
   u32 rank, i64 shape[rank], f32 data ---- */
int nt_save(const char *path)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    nt_node **ps;
    const int n = persist_list(&ps);
    const uint32_t ver = 1, cnt = (uint32_t)n;
    fwrite("NWCKPT\0\0", 1, 8, f), fwrite(&ver, 4, 1, f), fwrite(&cnt, 4, 1, f);
    for (int i = 0; i < n; i++) {
        const nt_node *p = ps[i];
        const uint32_t nl = (uint32_t)strlen(p->name), dt = 0, rk = (uint32_t)p->rank;
        fwrite(&nl, 4, 1, f), fwrite(p->name, 1, nl, f), fwrite(&dt, 4, 1, f), fwrite(&rk, 4, 1, f);
        fwrite(p->shape, 8, (size_t)p->rank, f);
        float *d = tensor_f32(ps[i]);
        fwrite(d, 4, (size_t)nwc_numel(p), f);
        free(d);
    }
    free(ps);
    return fclose(f) ? -1 : 0;
}

int nt_load(const char *path)
{
    size_t len;
    char *b = slurp(path, &len);
    if (!b) return -1;
    entry *e = nullptr;
    uint32_t cnt = 0, ver;
    int got = 0, bad = 1;
    size_t o = 16;
    if (len < 16 || memcmp(b, "NWCKPT\0\0", 8)) goto done;
    memcpy(&ver, b + 8, 4), memcpy(&cnt, b + 12, 4);
    if (ver != 1 || cnt > 1000000) goto done;
    e = calloc((size_t)cnt + 1, sizeof *e);
    for (; got < (int)cnt; got++) {
        uint32_t nl, dt, rk;
        entry *t = &e[got];
        if (o + 4 > len) goto done;
        memcpy(&nl, b + o, 4), o += 4;
        if (o + nl + 8 > len) goto done;
        t->name = strndup(b + o, nl), o += nl;
        memcpy(&dt, b + o, 4), memcpy(&rk, b + o + 4, 4), o += 8;
        if (dt != 0 || rk > NT_MAXDIM || o + 8 * (size_t)rk > len) goto done;
        memcpy(t->shape, b + o, 8 * (size_t)rk), o += 8 * (size_t)rk, t->rank = (int)rk;
        size_t m = 1;
        for (uint32_t d = 0; d < rk; d++) m *= (size_t)t->shape[d];
        if (o + 4 * m > len) goto done;
        t->data = malloc((m ? m : 1) * 4), memcpy(t->data, b + o, 4 * m), o += 4 * m;
    }
    bad = 0;
done:
    free(b);
    if (bad) { free_entries(got < (int)cnt ? got + 1 : (int)cnt, e); return -1; }
    apply(path, (int)cnt, e);
    free_entries((int)cnt, e);
    return 0;
}

/* ---- safetensors ---- */
static void jstr(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f), fputc(*s, f);
        else if ((unsigned char)*s < 32) fprintf(f, "\\u%04x", *s);
        else fputc(*s, f);
    }
    fputc('"', f);
}

int nt_save_safetensors(const char *path)
{
    nt_node **ps;
    const int n = persist_list(&ps);
    char *tmp = nullptr;
    size_t sz = 0;
    FILE *h = open_memstream(&tmp, &sz);
    fputc('{', h);
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        const nt_node *p = ps[i];
        const uint64_t bytes = (uint64_t)nwc_numel(p) * 4;
        if (i) fputc(',', h);
        jstr(h, p->name);
        fputs(":{\"dtype\":\"F32\",\"shape\":[", h);
        for (int d = 0; d < p->rank; d++) fprintf(h, "%s%lld", d ? "," : "", (long long)p->shape[d]);
        fprintf(h, "],\"data_offsets\":[%llu,%llu]}", (unsigned long long)off, (unsigned long long)(off + bytes));
        off += bytes;
    }
    fputc('}', h);
    fflush(h);
    while (ftell(h) % 8) fputc(' ', h);
    fclose(h);
    FILE *f = fopen(path, "wb");
    if (!f) { free(tmp), free(ps); return -1; }
    const uint64_t hl = sz;
    fwrite(&hl, 8, 1, f), fwrite(tmp, 1, sz, f);
    free(tmp);
    for (int i = 0; i < n; i++) {
        float *d = tensor_f32(ps[i]);
        fwrite(d, 4, (size_t)nwc_numel(ps[i]), f);
        free(d);
    }
    free(ps);
    return fclose(f) ? -1 : 0;
}

/* a minimal JSON reader for the safetensors header */
typedef struct { const char *s, *end; } jp;
static void ws(jp *j) { while (j->s < j->end && isspace((unsigned char)*j->s)) j->s++; }
static int eat(jp *j, char c) { ws(j); if (j->s < j->end && *j->s == c) { j->s++; return 1; } return 0; }
static char *jstring(jp *j)
{
    ws(j);
    if (j->s >= j->end || *j->s != '"') return nullptr;
    j->s++;
    char *r = malloc((size_t)(j->end - j->s) + 1), *w = r;
    while (j->s < j->end && *j->s != '"') {
        if (*j->s == '\\' && j->s + 1 < j->end) {
            j->s++;
            if (*j->s == 'u' && j->s + 4 < j->end) {
                const char h[5] = {j->s[1], j->s[2], j->s[3], j->s[4], 0};
                *w++ = (char)strtol(h, nullptr, 16), j->s += 5;
                continue;
            }
            *w++ = *j->s == 'n' ? '\n' : *j->s == 't' ? '\t' : *j->s;
            j->s++;
        } else *w++ = *j->s++;
    }
    if (j->s >= j->end) { free(r); return nullptr; }
    j->s++, *w = 0;
    return r;
}
static int jnum(jp *j, long long *v)
{
    ws(j);
    char *e;
    *v = strtoll(j->s, &e, 10);
    if (e == j->s) return 0;
    j->s = e;
    return 1;
}
/* skip any value (used for __metadata__ and unknown keys) */
static int jskip(jp *j)
{
    ws(j);
    if (j->s >= j->end) return 0;
    if (*j->s == '"') { char *t = jstring(j); free(t); return t != nullptr; }
    if (*j->s == '{' || *j->s == '[') {
        int depth = 0;
        while (j->s < j->end) {
            if (*j->s == '"') { char *t = jstring(j); if (!t) return 0; free(t); continue; }
            if (*j->s == '{' || *j->s == '[') depth++;
            if (*j->s == '}' || *j->s == ']') depth--;
            j->s++;
            if (!depth) return 1;
        }
        return 0;
    }
    while (j->s < j->end && *j->s != ',' && *j->s != '}' && *j->s != ']') j->s++;
    return 1;
}

/* one tensor's object {dtype, shape, data_offsets}; fills t (shape) and the offsets */
static int jtensor(jp *j, entry *t, const char *path, long long off[2])
{
    char *dtype = nullptr;
    int haveoff = 0, ok = eat(j, '{');
    if (!ok) return 0;
    do {
        char *k = jstring(j);
        if (!k || !eat(j, ':')) { free(k); free(dtype); return 0; }
        if (!strcmp(k, "dtype")) dtype = jstring(j), ok = dtype != nullptr;
        else if (!strcmp(k, "shape")) {
            ok = eat(j, '[');
            if (ok && !eat(j, ']')) {
                do {
                    long long v;
                    if (t->rank >= NT_MAXDIM || !jnum(j, &v)) { ok = 0; break; }
                    t->shape[t->rank++] = v;
                } while (eat(j, ','));
                ok = ok && eat(j, ']');
            }
        } else if (!strcmp(k, "data_offsets")) {
            ok = eat(j, '[') && jnum(j, &off[0]) && eat(j, ',') && jnum(j, &off[1]) && eat(j, ']');
            haveoff = ok;
        } else ok = jskip(j);
        free(k);
        if (!ok) { free(dtype); return 0; }
    } while (eat(j, ','));
    ok = eat(j, '}') && dtype && haveoff;
    if (ok && strcmp(dtype, "F32")) {
        fprintf(stderr, "nwc: %s: tensor '%s' has unsupported dtype %s\n", path, t->name, dtype);
        ok = 0;
    }
    free(dtype);
    return ok;
}

int nt_load_safetensors(const char *path)
{
    size_t len;
    char *b = slurp(path, &len);
    if (!b) return -1;
    uint64_t hl;
    entry *e = nullptr;
    int n = 0, cap = 0, bad = 1;
    if (len < 8) goto done;
    memcpy(&hl, b, 8);
    if (hl > len - 8) goto done;
    {
        jp j = {b + 8, b + 8 + hl};
        const char *data = b + 8 + hl;
        const size_t dlen = len - 8 - hl;
        if (!eat(&j, '{')) goto done;
        if (!eat(&j, '}')) do {
            char *name = jstring(&j);
            if (!name || !eat(&j, ':')) { free(name); goto done; }
            if (!strcmp(name, "__metadata__")) {
                free(name);
                if (!jskip(&j)) goto done;
                continue;
            }
            if (n == cap) e = realloc(e, (size_t)(cap = cap ? 2 * cap : 16) * sizeof *e);
            entry *t = &e[n++];
            memset(t, 0, sizeof *t);
            t->name = name;
            long long off[2] = {0, 0};
            if (!jtensor(&j, t, path, off)) goto done;
            size_t m = 1;
            for (int d = 0; d < t->rank; d++) m *= (size_t)t->shape[d];
            if (off[0] < 0 || off[1] != off[0] + (long long)(4 * m) || (size_t)off[1] > dlen) goto done;
            t->data = malloc((m ? m : 1) * 4), memcpy(t->data, data + off[0], 4 * m);
        } while (eat(&j, ','));
    }
    bad = 0;
done:
    free(b);
    if (bad) { free_entries(n, e); return -1; }
    apply(path, n, e);
    free_entries(n, e);
    return 0;
}
