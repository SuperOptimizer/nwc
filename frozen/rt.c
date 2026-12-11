/* The runtime of a frozen program: parameters (load / save), the arena, and one step of a program on the CPU pool or the GPU.
   Written by nwc (src/freeze.c); see rt.h. Nothing here compiles or looks anything up: every launch is a table entry. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <zstd.h>
#include "rt.h"
#ifdef FZ_GPU
#include <cuda_runtime.h>
#endif

struct fz_meta fz_meta;

void nwc_fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "frozen: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

#ifdef FZ_GPU
static void ck(int e, const char *what)
{
    if (e) nwc_fail("%s: CUDA error %d (%s)", what, e, cudaGetErrorString((cudaError_t)e));
}
#endif

/* ---- files ---- */
const char *fz_path(const char *rel)
{
    static char buf[4096];
    char exe[4000];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (rel[0] == '/' || n <= 0) return rel;
    exe[n] = 0;
    char *sl = strrchr(exe, '/');
    if (sl) *sl = 0;
    snprintf(buf, sizeof buf, "%s/%s", exe, rel);
    return buf;
}
void *fz_read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)sz + 1);
    if (sz < 0 || !b || fread(b, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f), free(b);
        return nullptr;
    }
    fclose(f);
    b[sz] = 0, *len = (size_t)sz;
    return b;
}

/* ---- parameters: one buffer each (device memory on the GPU), shared by every program ---- */
static void **pbuf;
static void pinit(void)
{
    if (pbuf) return;
    pbuf = calloc((size_t)fz_nparams + 1, sizeof *pbuf);
    for (int i = 0; i < fz_nparams; i++) {
        const size_t bytes = (size_t)fz_params[i].numel * 4 + 4;
#ifdef FZ_GPU
        ck(cudaMalloc(&pbuf[i], bytes), "parameter alloc");
        ck(cudaMemset(pbuf[i], 0, bytes), "parameter clear");
#else
        pbuf[i] = calloc(1, bytes);
        if (!pbuf[i]) nwc_fail("out of memory");
#endif
    }
}
static void pput(int i, const float *src)
{
#ifdef FZ_GPU
    ck(cudaMemcpy(pbuf[i], src, (size_t)fz_params[i].numel * 4, cudaMemcpyHostToDevice), "parameter upload");
#else
    memcpy(pbuf[i], src, (size_t)fz_params[i].numel * 4);
#endif
}
static void pget(int i, float *dst)
{
#ifdef FZ_GPU
    ck(cudaMemcpy(dst, pbuf[i], (size_t)fz_params[i].numel * 4, cudaMemcpyDeviceToHost), "parameter download");
#else
    memcpy(dst, pbuf[i], (size_t)fz_params[i].numel * 4);
#endif
}

/* a loaded tensor: by name into the program's parameter, shape checked; unknown names are skipped */
static int tput(const char *path, const char *name, int rank, const int64_t *shape, const float *data)
{
    for (int i = 0; i < fz_nparams; i++) {
        const fz_param *p = &fz_params[i];
        if (strcmp(p->name, name)) continue;
        int ok = p->rank == rank;
        for (int d = 0; ok && d < rank; d++) ok = p->shape[d] == shape[d];
        if (!ok) {
            fprintf(stderr, "frozen: %s: tensor '%s' has a different shape\n", path, name);
            return -1;
        }
        pput(i, data);
        return 1;
    }
    return 0;
}
static void meta_set(const char *k, const char *v)
{
    if (!strcmp(k, "t")) fz_meta.t = strtoll(v, nullptr, 10);
    else if (!strcmp(k, "lr")) fz_meta.lr = strtod(v, nullptr);
    else if (!strcmp(k, "adam_lr")) fz_meta.adam_lr = strtod(v, nullptr);
    else if (!strcmp(k, "beta1")) fz_meta.beta1 = strtod(v, nullptr);
    else if (!strcmp(k, "beta2")) fz_meta.beta2 = strtod(v, nullptr);
}

/* nwc format: "NWCKPT\0\0", u32 version, u32 count, per tensor u32 name length, name, u32 dtype (0 f32), u32 rank, i64 shape[rank], f32
   data; version 2 then u32 count and string pairs (u32 length, bytes) */
static char *lstr(const char *b, size_t len, size_t *o)
{
    uint32_t l;
    if (*o + 4 > len) return nullptr;
    memcpy(&l, b + *o, 4), *o += 4;
    if (*o + l > len) return nullptr;
    char *r = strndup(b + *o, l);
    *o += l;
    return r;
}
static int load_nwc(const char *path, const char *b, size_t len)
{
    uint32_t cnt, ver;
    size_t pos = 16;
    if (len < 16) return -1;
    memcpy(&ver, b + 8, 4), memcpy(&cnt, b + 12, 4);
    if ((ver != 1 && ver != 2) || cnt > 1000000) return -1;
    for (uint32_t i = 0; i < cnt; i++) {
        uint32_t dt, rk;
        char *name = lstr(b, len, &pos);
        if (!name || pos + 8 > len) return -1;
        memcpy(&dt, b + pos, 4), memcpy(&rk, b + pos + 4, 4), pos += 8;
        if (dt || rk > 8 || pos + 8 * (size_t)rk > len) return free(name), -1;
        int64_t shape[8];
        memcpy(shape, b + pos, 8 * (size_t)rk), pos += 8 * (size_t)rk;
        size_t m = 1;
        for (uint32_t d = 0; d < rk; d++) m *= (size_t)shape[d];
        if (pos + 4 * m > len) return free(name), -1;
        float *tmp = malloc((m ? m : 1) * 4);
        memcpy(tmp, b + pos, 4 * m), pos += 4 * m;
        const int r = tput(path, name, (int)rk, shape, tmp);
        free(tmp), free(name);
        if (r < 0) return -1;
    }
    if (ver == 2) {
        uint32_t mc;
        if (pos + 4 > len) return -1;
        memcpy(&mc, b + pos, 4), pos += 4;
        for (uint32_t i = 0; i < mc && mc < 1000; i++) {
            char *k = lstr(b, len, &pos), *v = k ? lstr(b, len, &pos) : nullptr;
            if (!v) return free(k), -1;
            meta_set(k, v);
            free(k), free(v);
        }
    }
    return 0;
}

/* safetensors: u64 header length, a JSON object of name -> {dtype, shape, data_offsets}, "__metadata__" string pairs, then the data */
typedef struct { const char *s, *e; } jp;
static void ws(jp *j) { while (j->s < j->e && (*j->s == ' ' || *j->s == '\n' || *j->s == '\t' || *j->s == '\r')) j->s++; }
static int eat(jp *j, char c) { ws(j); if (j->s < j->e && *j->s == c) { j->s++; return 1; } return 0; }
static char *jstring(jp *j)
{
    ws(j);
    if (j->s >= j->e || *j->s != '"') return nullptr;
    j->s++;
    char *r = malloc((size_t)(j->e - j->s) + 1), *w = r;
    while (j->s < j->e && *j->s != '"') {
        if (*j->s == '\\' && j->s + 1 < j->e) {
            j->s++;
            if (*j->s == 'u' && j->s + 4 < j->e) {
                const char h[5] = {j->s[1], j->s[2], j->s[3], j->s[4], 0};
                *w++ = (char)strtol(h, nullptr, 16), j->s += 5;
                continue;
            }
            *w++ = *j->s == 'n' ? '\n' : *j->s == 't' ? '\t' : *j->s;
            j->s++;
        } else *w++ = *j->s++;
    }
    if (j->s >= j->e) return free(r), nullptr;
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
static int jskip(jp *j)
{
    ws(j);
    if (j->s >= j->e) return 0;
    if (*j->s == '"') { char *t = jstring(j); free(t); return t != nullptr; }
    if (*j->s == '{' || *j->s == '[') {
        int depth = 0;
        while (j->s < j->e) {
            if (*j->s == '"') { char *t = jstring(j); if (!t) return 0; free(t); continue; }
            if (*j->s == '{' || *j->s == '[') depth++;
            if (*j->s == '}' || *j->s == ']') depth--;
            j->s++;
            if (!depth) return 1;
        }
        return 0;
    }
    while (j->s < j->e && *j->s != ',' && *j->s != '}' && *j->s != ']') j->s++;
    return 1;
}
static int load_st(const char *path, const char *b, size_t len)
{
    uint64_t hl;
    if (len < 8) return -1;
    memcpy(&hl, b, 8);
    if (hl > len - 8) return -1;
    jp j = {b + 8, b + 8 + hl};
    const char *data = b + 8 + hl;
    const size_t dlen = len - 8 - hl;
    if (!eat(&j, '{')) return -1;
    if (eat(&j, '}')) return 0;
    do {
        char *name = jstring(&j);
        if (!name || !eat(&j, ':')) return free(name), -1;
        if (!strcmp(name, "__metadata__")) {
            free(name);
            if (!eat(&j, '{')) return -1;
            if (!eat(&j, '}')) do {
                char *k = jstring(&j);
                if (!k || !eat(&j, ':')) return free(k), -1;
                ws(&j);
                if (j.s < j.e && *j.s == '"') {
                    char *v = jstring(&j);
                    if (!v) return free(k), -1;
                    meta_set(k, v), free(v);
                } else if (!jskip(&j)) return free(k), -1;
                free(k);
            } while (eat(&j, ','));
            if (!eat(&j, '}')) return -1;
            continue;
        }
        int64_t shape[8];
        int rank = 0, f32 = 0, ok = eat(&j, '{');
        long long off[2] = {0, 0};
        if (!ok) return free(name), -1;
        do {
            char *k = jstring(&j);
            if (!k || !eat(&j, ':')) return free(k), free(name), -1;
            if (!strcmp(k, "dtype")) {
                char *d = jstring(&j);
                ok = d != nullptr;
                f32 = d && !strcmp(d, "F32");
                free(d);
            } else if (!strcmp(k, "shape")) {
                ok = eat(&j, '[');
                if (ok && !eat(&j, ']')) {
                    do {
                        long long v;
                        if (rank >= 8 || !jnum(&j, &v)) { ok = 0; break; }
                        shape[rank++] = v;
                    } while (eat(&j, ','));
                    ok = ok && eat(&j, ']');
                }
            } else if (!strcmp(k, "data_offsets")) ok = eat(&j, '[') && jnum(&j, &off[0]) && eat(&j, ',') && jnum(&j, &off[1]) && eat(&j, ']');
            else ok = jskip(&j);
            free(k);
            if (!ok) return free(name), -1;
        } while (eat(&j, ','));
        if (!eat(&j, '}') || !f32) {
            fprintf(stderr, "frozen: %s: tensor '%s': not F32\n", path, name);
            return free(name), -1;
        }
        size_t m = 1;
        for (int d = 0; d < rank; d++) m *= (size_t)shape[d];
        if (off[0] < 0 || off[1] != off[0] + (long long)(4 * m) || (size_t)off[1] > dlen) return free(name), -1;
        float *tmp = malloc((m ? m : 1) * 4);
        memcpy(tmp, data + off[0], 4 * m);
        const int r = tput(path, name, rank, shape, tmp);
        free(tmp), free(name);
        if (r < 0) return -1;
    } while (eat(&j, ','));
    return 0;
}

int fz_load(const char *path)
{
    pinit();
    size_t len;
    char *b = fz_read_file(path, &len);
    if (!b) return fprintf(stderr, "frozen: cannot read %s\n", path), -1;
    if (len >= 20 && !memcmp(b, "NWCKPTZ1", 8)) {   /* (nwc's compressed form, ckpt.c nwc_ckpt_pack: zstd of the blob shuffled in lanes of 4) */
        uint64_t rl;
        uint32_t st;
        memcpy(&rl, b + 8, 8), memcpy(&st, b + 16, 4);
        char *sh = st == 4 && rl < ((uint64_t)1 << 40) ? malloc(rl ? rl : 1) : nullptr, *raw = sh ? malloc(rl ? rl : 1) : nullptr;
        const size_t r = raw ? ZSTD_decompress(sh, rl, b + 20, len - 20) : 1;
        free(b);
        if (!raw || ZSTD_isError(r) || r != rl) return free(sh), free(raw), fprintf(stderr, "frozen: %s: a damaged compressed checkpoint\n", path), -1;
        const size_t m = rl / 4;
        for (size_t i = 0; i < m; i++)
            for (size_t k = 0; k < 4; k++) raw[4 * i + k] = sh[k * m + i];
        memcpy(raw + 4 * m, sh + 4 * m, rl - 4 * m);
        free(sh);
        b = raw, len = rl;
    }
    const int rc = len >= 8 && !memcmp(b, "NWCKPT\0\0", 8) ? load_nwc(path, b, len) : load_st(path, b, len);
    free(b);
    if (rc) fprintf(stderr, "frozen: %s: not a checkpoint (or malformed)\n", path);
    return rc;
}

static void put_str(FILE *f, const char *s)
{
    const uint32_t l = (uint32_t)strlen(s);
    fwrite(&l, 4, 1, f), fwrite(s, 1, l, f);
}
int fz_save(const char *path)
{
    pinit();
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const uint32_t ver = 2, cnt = (uint32_t)fz_nparams;
    fwrite("NWCKPT\0\0", 1, 8, f), fwrite(&ver, 4, 1, f), fwrite(&cnt, 4, 1, f);
    for (int i = 0; i < fz_nparams; i++) {
        const fz_param *p = &fz_params[i];
        const uint32_t nl = (uint32_t)strlen(p->name), dt = 0, rk = (uint32_t)p->rank;
        fwrite(&nl, 4, 1, f), fwrite(p->name, 1, nl, f), fwrite(&dt, 4, 1, f), fwrite(&rk, 4, 1, f);
        fwrite(p->shape, 8, (size_t)p->rank, f);
        float *d = malloc((size_t)(p->numel ? p->numel : 1) * 4);
        pget(i, d);
        fwrite(d, 4, (size_t)p->numel, f);
        free(d);
    }
    const uint32_t mc = 5;
    char v[5][32];
    snprintf(v[0], 32, "%lld", (long long)fz_meta.t);
    snprintf(v[1], 32, "%.17g", fz_meta.lr), snprintf(v[2], 32, "%.17g", fz_meta.adam_lr);
    snprintf(v[3], 32, "%.17g", fz_meta.beta1), snprintf(v[4], 32, "%.17g", fz_meta.beta2);
    static const char *const keys[5] = {"t", "lr", "adam_lr", "beta1", "beta2"};
    fwrite(&mc, 4, 1, f);
    for (int i = 0; i < 5; i++) put_str(f, keys[i]), put_str(f, v[i]);
    return fclose(f) ? -1 : 0;
}

/* ---- a program's state: its arena, the argument table, the stream and CUDA graph ---- */
struct fz_state {
    const fz_prog *P;
    void **B;
    char *arena;
    void **ostage;
    void *stream, *gexec;
    int runs, nograph;
};

struct libm { float (*expf)(float), (*logf)(float), (*sqrtf)(float), (*tanhf)(float), (*sinf)(float), (*cosf)(float),
    (*floorf)(float), (*truncf)(float), (*rintf)(float), (*erff)(float); };

fz_state *fz_open(int prog)
{
    pinit();
    fz_state *S = calloc(1, sizeof *S);
    const fz_prog *P = S->P = &fz_progs[prog];
    S->B = calloc((size_t)P->nslot + 1, sizeof *S->B);
    S->ostage = calloc((size_t)P->nroot + 1, sizeof *S->ostage);
    if (P->arena_bytes) {
#ifdef FZ_GPU
        ck(cudaMalloc((void **)&S->arena, P->arena_bytes), "arena alloc");
        ck(cudaMemset(S->arena, 0, P->arena_bytes), "arena clear");
#else
        if (!(S->arena = calloc(1, P->arena_bytes))) nwc_fail("out of memory (arena %zu bytes)", P->arena_bytes);
#endif
    }
    for (int s = 0; s < P->nslot; s++) {
        const fz_slot *q = &P->slot[s];
        if (q->kind == FZ_PARAM) S->B[s] = pbuf[q->param];
        else if (q->kind == FZ_TEMP || fz_gpu) S->B[s] = S->arena + q->off;
    }
#ifdef FZ_GPU
    ck(cudaStreamCreate((cudaStream_t *)&S->stream), "stream");
    for (int i = 0; i < P->nroot; i++)
        if (P->root[i].kind == 0) ck(cudaMallocHost(&S->ostage[i], (size_t)P->root[i].numel * 4 + 4), "output buffer");
#else
    const struct libm lm = {expf, logf, sqrtf, tanhf, sinf, cosf, floorf, truncf, rintf, erff};
    memcpy(P->libm(), &lm, sizeof lm);
#endif
    return S;
}
const fz_prog *fz_prog_of(const fz_state *S) { return S->P; }

static size_t esize(int dt) { return dt == FZ_U8 ? 1 : 4; }
static void to_float(const void *src, int dt, int64_t n, float *dst)
{
    if (dt == FZ_F32) memcpy(dst, src, (size_t)n * 4);
    else for (int64_t i = 0; i < n; i++) dst[i] = dt == FZ_I32 ? (float)((const int32_t *)src)[i] : (float)((const uint8_t *)src)[i];
}

#ifdef FZ_GPU
static void enqueue(fz_state *S)
{
    const fz_prog *P = S->P;
    for (int i = 0; i < P->nk; i++) {
        const fz_kern *k = &P->k[i];
        if (k->zero >= 0) ck(cudaMemsetAsync(S->B[k->zero], 0, k->zbytes, (cudaStream_t)S->stream), "memset");
        P->gpu(i, k->grid, k->block, k->shm, S->stream, S->B);
    }
    for (int i = 0; i < P->nroot; i++) {
        const fz_root *r = &P->root[i];
        if (r->kind == 0)
            ck(cudaMemcpyAsync(S->ostage[i], S->B[r->slot], (size_t)r->numel * esize(r->dt), cudaMemcpyDeviceToHost, (cudaStream_t)S->stream), "output download");
    }
    for (int i = 0; i < P->nroot; i++) {   /* (the outputs first: they may read parameters the assignments change) */
        const fz_root *r = &P->root[i];
        if (r->kind == 1 && pbuf[r->param] != S->B[r->slot])
            ck(cudaMemcpyAsync(pbuf[r->param], S->B[r->slot], (size_t)r->numel * 4, cudaMemcpyDeviceToDevice, (cudaStream_t)S->stream), "assign");
    }
}
#else
typedef struct { void (*fn)(void *const *, int64_t, int64_t); void *const *B; } cjob;
static void cslice(void *ctx, int64_t lo, int64_t hi)
{
    const cjob *j = ctx;
    j->fn(j->B, lo, hi);
}
#endif

int fz_step(fz_state *S, const void *const *in, float *const *out)
{
    const fz_prog *P = S->P;
#ifdef FZ_GPU
    cudaStream_t st = (cudaStream_t)S->stream;
    for (int i = 0; i < P->ninput; i++) {
        const fz_slot *q = &P->slot[P->input_slot[i]];
        ck(cudaMemcpyAsync(S->B[P->input_slot[i]], in[i], q->bytes, cudaMemcpyHostToDevice, st), "input upload");
    }
    if (S->gexec) ck(cudaGraphLaunch((cudaGraphExec_t)S->gexec, st), "graph launch");
    else if (S->runs >= 1 && !S->nograph) {   /* the second run captures the step: the buffers are the same from now on */
        cudaGraph_t g;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal)) {   /* (the CPU run time has none) */
            cudaGetLastError();
            S->nograph = 1;
            enqueue(S);
        } else {
            enqueue(S);
            ck(cudaStreamEndCapture(st, &g), "capture end");
            ck(cudaGraphInstantiateWithFlags((cudaGraphExec_t *)&S->gexec, g, 0), "graph instantiate");
            cudaGraphDestroy(g);
            ck(cudaGraphLaunch((cudaGraphExec_t)S->gexec, st), "graph launch");
        }
    } else enqueue(S);
    S->runs++;
    ck(cudaStreamSynchronize(st), "kernels");
    ck(cudaGetLastError(), "kernels");
    for (int i = 0, j = 0; i < P->nroot; i++)
        if (P->root[i].kind == 0) to_float(S->ostage[i], P->root[i].dt, P->root[i].numel, out[j++]);
#else
    for (int i = 0; i < P->ninput; i++) S->B[P->input_slot[i]] = (void *)in[i];
    for (int i = 0; i < P->nk; i++) {
        const fz_kern *k = &P->k[i];
        if (k->zero >= 0) memset(S->B[k->zero], 0, k->zbytes);
        cjob j = {P->cpu[i], S->B};
        if (k->serial) cslice(&j, 0, k->ntask);
        else nwc_pfor(k->ntask, 1, cslice, &j);
    }
    for (int i = 0, j = 0; i < P->nroot; i++) {
        const fz_root *r = &P->root[i];
        if (r->kind == 0) to_float(S->B[r->slot], r->dt, r->numel, out[j++]);
    }
    for (int i = 0; i < P->nroot; i++) {
        const fz_root *r = &P->root[i];
        if (r->kind == 1 && pbuf[r->param] != S->B[r->slot]) memcpy(pbuf[r->param], S->B[r->slot], (size_t)r->numel * 4);
    }
#endif
    (void)esize;
    return 0;
}
