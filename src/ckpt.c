/* Checkpoints of every persistent tensor (params and optimiser state) by name: nwc's own format and safetensors. */
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>
#include "nwc.h"

void nwc_param_take(nt_node *p, float *h);   /* (jit.h, whose names clash with some here) */
int nwc_threads(void);

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "checkpoints are little-endian on disk");

/* the persistent tensors in creation order */
static int persist_list(nt_node ***out)
{
    int n = 0;
    for (nt_node *p = nwc_persist_head(); p; p = p->pnext) n += *p->name != '~';   /* (a name with ~ in front: scratch between steps, not saved) */
    nt_node **a = calloc((size_t)n + 1, sizeof *a);
    int i = n;
    for (nt_node *p = nwc_persist_head(); p; p = p->pnext) if (*p->name != '~') a[--i] = p;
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
    int skip = 0;   /* (the first few named: a checkpoint with optimiser state, loaded before the optimiser exists, has hundreds) */
    for (int i = 0; i < n; i++) {
        int hit = -1;
        for (int j = 0; j < np && hit < 0; j++) if (!used[j] && !strcmp(ps[j]->name, e[i].name)) hit = j;
        if (hit < 0) {
            if (skip++ < 3) fprintf(stderr, "nwc: %s: skipping unknown tensor '%s'\n", path, e[i].name);
            continue;
        }
        nt_node *p = ps[hit];
        int ok = p->rank == e[i].rank;
        for (int d = 0; ok && d < p->rank; d++) ok = p->shape[d] == e[i].shape[d];
        if (!ok) {
            char b[96];
            free(used), free(ps);
            nwc_fail("checkpoint %s: tensor '%s' has a different shape (the program's is %s)", path, e[i].name, nwc_shape_str(p, b, sizeof b));
        }
        used[hit] = 1;
        if (p->dt == NT_F32) nwc_param_take(p, e[i].data), e[i].data = nullptr;   /* (its memory becomes the parameter's: no copy) */
        else nt_param_set(p, e[i].data);
    }
    if (skip > 3) fprintf(stderr, "nwc: %s: skipping %d more unknown tensors\n", path, skip - 3);
    free(used), free(ps);
}

static void free_entries(int n, entry *e)
{
    for (int i = 0; i < n; i++) free(e[i].name), free(e[i].data);
    free(e);
}

/* gpurun's dry pass (MCUDA_DRY, scripts/gpurun.sh: the program runs on the host before the real run) writes its checkpoints
   under /tmp/nwc-dry-<pid>/ (the path with '/' as '%'), removed at exit, and reads them back from there: a dry run's save then
   load still works, and the real run never finds a dry run's checkpoint in its OUTDIR (distill / ft2 resumed from one at their
   last step and trained nothing, scrollsr's ckpt-2000 was the dry run's, 2026-12-18) */
static int ckpt_isdry(void)
{
    static int d = -1;
    if (d < 0) d = getenv("MCUDA_DRY") && *getenv("MCUDA_DRY") && strcmp(getenv("MCUDA_DRY"), "0");
    return d;
}
static char ckpt_drydir[64];
static void ckpt_dryclean(void)
{
    char c[96];
    snprintf(c, sizeof c, "rm -rf '%s'", ckpt_drydir);
    if (system(c)) {}
}
const char *nwc_ckpt_path(const char *path, int wr, char *buf, size_t cap)
{
    if (!ckpt_isdry()) return path;
    if (!ckpt_drydir[0]) {
        snprintf(ckpt_drydir, sizeof ckpt_drydir, "/tmp/nwc-dry-%ld", (long)getpid());
        DIR *td = opendir("/tmp");   /* (a dry run killed by gpurun's timeout runs no atexit: its dead process's directory goes here) */
        for (struct dirent *e; td && (e = readdir(td));) {
            long pid;
            char c[300];
            if (sscanf(e->d_name, "nwc-dry-%ld", &pid) == 1 && pid > 0 && kill((pid_t)pid, 0) && errno == ESRCH &&
                (size_t)snprintf(c, sizeof c, "rm -rf '/tmp/%s'", e->d_name) < sizeof c && system(c)) {}
        }
        if (td) closedir(td);
        mkdir(ckpt_drydir, 0700);
        atexit(ckpt_dryclean);
    }
    int k = snprintf(buf, cap, "%s/", ckpt_drydir);
    for (const char *q = path; *q && (size_t)k + 1 < cap; q++) buf[k++] = *q == '/' ? '%' : *q;
    buf[k] = 0;
    if (wr) {
        static int said;
        if (!said++) fprintf(stderr, "nwc: a dry run (MCUDA_DRY): checkpoints go to %s, not their paths\n", ckpt_drydir);
        return buf;
    }
    FILE *f = fopen(buf, "rb");
    return f ? (fclose(f), buf) : path;
}

static char *slurp(const char *path, size_t *len)
{
    char dp[1200];
    path = nwc_ckpt_path(path, 0, dp, sizeof dp);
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

/* optimiser metadata: the host-side scalars of an nt_opt as string key/value pairs (the step count t and the
   hyper-parameters; kind, n and the state tensors are structure, not metadata) */
#define NOKEYS 8
static const char *const okeys[NOKEYS] = {"t", "lr", "momentum", "beta1", "beta2", "eps", "wd", "adam_lr"};
static void opt_vals(const nt_opt *o, char v[NOKEYS][32])
{
    snprintf(v[0], 32, "%lld", (long long)o->t);
    snprintf(v[1], 32, "%.17g", o->lr), snprintf(v[2], 32, "%.17g", o->momentum);
    snprintf(v[3], 32, "%.17g", o->beta1), snprintf(v[4], 32, "%.17g", o->beta2);
    snprintf(v[5], 32, "%.17g", o->eps), snprintf(v[6], 32, "%.17g", o->wd), snprintf(v[7], 32, "%.17g", o->adam_lr);
}
/* unknown keys are ignored, so files from other tools (or older ones) load */
static void opt_set(nt_opt *o, const char *k, const char *v)
{
    double *f[NOKEYS] = {nullptr, &o->lr, &o->momentum, &o->beta1, &o->beta2, &o->eps, &o->wd, &o->adam_lr};
    for (int i = 0; i < NOKEYS; i++)
        if (!strcmp(k, okeys[i])) {
            if (i) *f[i] = strtod(v, nullptr);
            else o->t = strtoll(v, nullptr, 10);
        }
}

/* ---- nwc format: "NWCKPT\0\0", u32 version, u32 count, then per tensor: u32 name length, name, u32 dtype (0 = f32),
   u32 rank, i64 shape[rank], f32 data; version 2 adds, after the tensors, u32 count then string pairs (u32 length, bytes)
   of optimiser metadata ---- */
/* where the bytes go: counted only (W_COUNT, p unread), into a buffer of cap bytes as they are (W_MEM) or byte-transposed (W_SHUF:
   the compressed form's order, below), or into a file (W_FILE). A state of gigabytes is held once, not as a buffer that doubles,
   its transposed copy and room for the frame: Windows gives a process with much GPU memory little more than it has */
enum { W_COUNT, W_MEM, W_SHUF, W_FILE };
typedef struct { int to; uint8_t *b; size_t n, cap; FILE *f; int bad; } wbuf;
static void shuffle_at(uint8_t *dst, size_t total, size_t at, const uint8_t *src, size_t n)
{
    const size_t m = total / 4;
    size_t i = 0;
    for (; i < n && (at + i) % 4 && at + i < 4 * m; i++) dst[(at + i) % 4 * m + (at + i) / 4] = src[i];
    if ((at + i) % 4 == 0 && at + i < 4 * m) {
        const size_t q0 = (at + i) / 4, q = (n - i) / 4 < m - q0 ? (n - i) / 4 : m - q0;
        for (size_t j = 0; j < q; j++)
            for (size_t k = 0; k < 4; k++) dst[k * m + q0 + j] = src[i + 4 * j + k];
        i += 4 * q;
    }
    for (; i < n; i++) dst[at + i < 4 * m ? (at + i) % 4 * m + (at + i) / 4 : at + i] = src[i];
}
static void wput(wbuf *w, const void *p, size_t sz, size_t cnt)
{
    const size_t m = sz * cnt;
    if (w->to != W_COUNT && w->to != W_FILE && w->n + m > w->cap) nwc_fail("checkpoint: %zu bytes, %zu counted", w->n + m, w->cap);
    if (w->to == W_MEM) memcpy(w->b + w->n, p, m);
    else if (w->to == W_SHUF) shuffle_at(w->b, w->cap, w->n, p, m);
    else if (w->to == W_FILE) w->bad |= fwrite(p, 1, m, w->f) != m;
    w->n += m;
}
static void put_str(wbuf *f, const char *s)
{
    const uint32_t l = (uint32_t)strlen(s);
    wput(f, &l, 4, 1), wput(f, s, 1, l);
}
/* a length-prefixed string at b + *o (nullptr when truncated) */
static char *get_str(const char *b, size_t len, size_t *o)
{
    uint32_t l;
    if (*o + 4 > len) return nullptr;
    memcpy(&l, b + *o, 4), *o += 4;
    if (*o + l > len) return nullptr;
    char *r = strndup(b + *o, l);
    *o += l;
    return r;
}

/* ---- extra host state in checkpoints (multi-node: the outer optimiser's vectors, the data loader's position): f32
   vectors saved as tensors after the persistent ones and key / value strings saved with the optimiser metadata;
   loaded ones are copied back into the registered vectors, loaded keys are kept for nwc_ckpt_meta_get ---- */
static struct { int n; nwc_ckpt_extra x[16]; } extras;
static struct { int n; char *k[64], *v[64]; } meta, lmeta;
void nwc_ckpt_extras(int n, const nwc_ckpt_extra *x)
{
    extras.n = n < 16 ? n : 16;
    for (int i = 0; i < extras.n; i++) extras.x[i] = x[i];
}
static void kv_set(int *n, char **k, char **v, const char *key, const char *val)
{
    for (int i = 0; i < *n; i++)
        if (!strcmp(k[i], key)) { free(v[i]), v[i] = val ? strdup(val) : nullptr; return; }
    if (*n < 64 && val) k[*n] = strdup(key), v[(*n)++] = strdup(val);
}
void nwc_ckpt_meta_set(const char *k, const char *v) { kv_set(&meta.n, meta.k, meta.v, k, v); }
/* the precision the weights were trained in (meta "nwc.prec.train": f32, bf16, fp8, mx4): saved from this process's training
   (prec.c nwc_prec_train_fmt), else the loaded checkpoint's carried over; an untagged checkpoint (a converted upstream one,
   a torch .pt) f32. NWC_PREC's inference search compares against inference at it (prec.c) */
static char ld_prec[8] = "f32";
const char *nwc_ckpt_trained(void) { return ld_prec; }
const char *nt_prec_trained(void) { return nwc_prec_train_fmt() ? nwc_prec_train_fmt() : ld_prec; }
void nwc_ckpt_loaded_prec(const char *p)
{
    snprintf(ld_prec, sizeof ld_prec, "%s", p && (!strcmp(p, "bf16") || !strcmp(p, "fp8") || !strcmp(p, "mx4")) ? p : "f32");
}
static void tag_prec(void)
{
    const char *t = nwc_prec_train_fmt();
    if (!t && strcmp(ld_prec, "f32")) t = ld_prec;
    nwc_ckpt_meta_set("nwc.prec.train", t);   /* (null: untagged, f32) */
}
const char *nwc_ckpt_meta_get(const char *k)
{
    for (int i = 0; i < lmeta.n; i++)
        if (!strcmp(lmeta.k[i], k)) return lmeta.v[i];
    return nullptr;
}

static void ckpt_write(wbuf *f, const nt_opt *o)
{
    nt_node **ps;
    const int n = persist_list(&ps);
    int nm = 0;
    for (int i = 0; i < meta.n; i++) nm += meta.v[i] != nullptr;
    const uint32_t ver = o || nm ? 2 : 1, cnt = (uint32_t)(n + extras.n);
    wput(f, "NWCKPT\0\0", 1, 8), wput(f, &ver, 4, 1), wput(f, &cnt, 4, 1);
    for (int i = 0; i < n + extras.n; i++) {
        const nt_node *p = i < n ? ps[i] : nullptr;
        const char *name = p ? p->name : extras.x[i - n].name;
        const int64_t one = i < n ? 0 : extras.x[i - n].n;
        const uint32_t nl = (uint32_t)strlen(name), dt = 0, rk = p ? (uint32_t)p->rank : 1;
        wput(f, &nl, 4, 1), wput(f, name, 1, nl), wput(f, &dt, 4, 1), wput(f, &rk, 4, 1);
        wput(f, p ? p->shape : &one, 8, rk);
        if (!p) { wput(f, extras.x[i - n].data, 4, (size_t)one); continue; }
        if (f->to == W_COUNT) { wput(f, nullptr, 4, (size_t)nwc_numel(p)); continue; }
        float *d = tensor_f32(ps[i]);
        wput(f, d, 4, (size_t)nwc_numel(p));
        free(d);
    }
    free(ps);
    if (ver == 2) {
        char v[NOKEYS][32];
        const uint32_t mc = (o ? NOKEYS : 0) + (uint32_t)nm;
        wput(f, &mc, 4, 1);
        if (o) {
            opt_vals(o, v);
            for (int i = 0; i < NOKEYS; i++) put_str(f, okeys[i]), put_str(f, v[i]);
        }
        for (int i = 0; i < meta.n; i++)
            if (meta.v[i]) put_str(f, meta.k[i]), put_str(f, meta.v[i]);
    }
}
static size_t ckpt_size(const nt_opt *o)
{
    wbuf w = {.to = W_COUNT};
    tag_prec(), ckpt_write(&w, o);
    return w.n;
}
void *nwc_ckpt_blob(const nt_opt *o, size_t *len)
{
    wbuf w = {.to = W_MEM, .cap = ckpt_size(o)};
    if (!(w.b = malloc(w.cap))) nwc_fail("checkpoint: no memory for its %zu bytes", w.cap);
    ckpt_write(&w, o);
    *len = w.n;
    return w.b;
}

/* the compressed form of a checkpoint blob (vast instances pay for the bytes they download): "NWCKPTZ1", the raw length (u64),
   the shuffle stride (u32: 4, the bytes of an f32 value; the raw blob byte-transposed in lanes of 4, so the values' exponent
   and high mantissa bytes sit together and a bf16-trained weight's zero low bytes become long runs), then one zstd frame of
   the shuffled bytes. Lossless. NWC_CKPT_ZLEVEL (default 3), NWC_CKPT_RAW=1: the plain blob. */
static const char zmagic[8] = {'N', 'W', 'C', 'K', 'P', 'T', 'Z', '1'};
static void unshuffle(uint8_t *dst, const uint8_t *src, size_t n)
{
    const size_t m = n / 4;
    for (size_t i = 0; i < m; i++)
        for (size_t k = 0; k < 4; k++) dst[4 * i + k] = src[k * m + i];
    memcpy(dst + 4 * m, src + 4 * m, n - 4 * m);   /* (the tail as it is) */
}
static int ckpt_raw(void)
{
    const char *e = getenv("NWC_CKPT_RAW");
    return e && atoi(e);
}
/* the file form of the len shuffled bytes sh into w: the header and the frame, a piece at a time */
static void ckpt_frame(wbuf *w, const uint8_t *sh, size_t len)
{
    const uint64_t rl = len;
    const uint32_t st = 4;
    wput(w, zmagic, 1, 8), wput(w, &rl, 8, 1), wput(w, &st, 4, 1);
    ZSTD_CCtx *cx = ZSTD_createCCtx();
    const size_t cap = (size_t)1 << 20;
    void *o = malloc(cap);
    if (!cx || !o) nwc_fail("checkpoint: no memory to compress it");
    const char *zl = getenv("NWC_CKPT_ZLEVEL");
    ZSTD_CCtx_setParameter(cx, ZSTD_c_compressionLevel, zl ? atoi(zl) : 3);
    ZSTD_CCtx_setParameter(cx, ZSTD_c_nbWorkers, 4);   /* (fails quietly in a single-threaded libzstd) */
    ZSTD_CCtx_setPledgedSrcSize(cx, len);
    ZSTD_inBuffer in = {sh, len, 0};
    for (size_t left = 1; left && !w->bad;) {
        ZSTD_outBuffer out = {o, cap, 0};
        left = ZSTD_compressStream2(cx, &out, &in, ZSTD_e_end);
        if (ZSTD_isError(left)) nwc_fail("checkpoint: zstd: %s", ZSTD_getErrorName(left));
        wput(w, o, 1, out.pos);
    }
    ZSTD_freeCCtx(cx), free(o);
}
void *nwc_ckpt_pack(const void *blob, size_t len, size_t *zlen)
{
    const int raw = ckpt_raw();
    wbuf w = {.to = W_MEM, .cap = raw ? len : 20 + ZSTD_compressBound(len)};
    w.b = malloc(w.cap ? w.cap : 1);
    uint8_t *sh = raw ? nullptr : malloc(len ? len : 1);
    if (!w.b || (!raw && !sh)) nwc_fail("checkpoint: no memory to pack its %zu bytes", len);
    if (raw) wput(&w, blob, 1, len);
    else shuffle_at(sh, len, 0, blob, len), ckpt_frame(&w, sh, len), free(sh);
    *zlen = w.n;
    return w.b;
}
/* a compressed blob's raw bytes (malloc'd), null if b is not one (an old, plain checkpoint) */
static void *ckpt_unpack(const void *b, size_t len, size_t *rlen)
{
    if (len < 20 || memcmp(b, zmagic, 8)) return nullptr;
    uint64_t rl;
    uint32_t st;
    memcpy(&rl, (const uint8_t *)b + 8, 8), memcpy(&st, (const uint8_t *)b + 16, 4);
    if (st != 4 || rl > ((uint64_t)1 << 40)) return nullptr;
    uint8_t *sh = malloc(rl ? rl : 1), *raw = malloc(rl ? rl : 1);
    if (!sh || !raw) { free(sh), free(raw); return nullptr; }
    const size_t r = ZSTD_decompress(sh, rl, (const uint8_t *)b + 20, len - 20);
    if (ZSTD_isError(r) || r != rl) { free(sh), free(raw); return nullptr; }
    unshuffle(raw, sh, rl);
    free(sh);
    *rlen = rl;
    return raw;
}

/* from's bytes into to as it lies there; 0 if all of them are */
static int copy_over(const char *from, const char *to)
{
    FILE *const a = fopen(from, "rb"), *const b = a ? fopen(to, "wb") : nullptr;
    const size_t cap = (size_t)1 << 20;
    char *const c = malloc(cap);
    int bad = !a || !b || !c;
    for (size_t n; !bad && (n = fread(c, 1, cap, a)) > 0;) bad = fwrite(c, 1, n, b) != n;
    if (a) bad |= ferror(a) != 0, fclose(a);
    if (b) bad |= fclose(b) != 0;
    free(c);
    return bad;
}
/* written beside path and put in its place when it is whole: a run that dies in the middle of it, or a full disk, leaves the
   checkpoint before. Windows lets no file be replaced that a program holds open to read (Python's open): then it is copied over the
   old one, and path.part stays until that is done. (What is no plain file, a pipe, is written to as it is.) */
int nt_save_opt(const char *path, const nt_opt *o)
{
    char dp[1200];
    path = nwc_ckpt_path(path, 1, dp, sizeof dp);
    struct stat sb;
    const int plain = lstat(path, &sb) || S_ISREG(sb.st_mode);
    char *part = malloc(strlen(path) + 8);
    if (!part) return -1;
    sprintf(part, plain ? "%s.part" : "%s", path);
    const size_t n = ckpt_size(o);
    uint8_t *sh = ckpt_raw() ? nullptr : malloc(n);
    wbuf w = {.to = W_FILE, .f = fopen(part, "wb")};
    if (!w.f) { free(part), free(sh); return -1; }
    if (sh) {
        wbuf s = {.to = W_SHUF, .b = sh, .cap = n};
        ckpt_write(&s, o), ckpt_frame(&w, sh, n), free(sh);
    } else if (ckpt_raw()) ckpt_write(&w, o);
    else w.bad = 1, fprintf(stderr, "nwc: checkpoint: no memory for its %zu bytes (NWC_CKPT_RAW=1 needs none)\n", n);
    w.bad |= fclose(w.f) != 0;
    if (plain && w.bad) remove(part);
    else if (plain && rename(part, path)) {
        if (!copy_over(part, path)) remove(part);
        else w.bad = 1, fprintf(stderr, "nwc: checkpoint: %s is whole, but cannot take the place of %s: %s\n", part, path, strerror(errno));
    }
    free(part);
    return w.bad ? -1 : 0;
}

int nwc_ckpt_load_blob(const void *blob, size_t len, nt_opt *o, const char *path)
{
    if (len >= 8 && !memcmp(blob, zmagic, 8)) {   /* (compressed: nwc_ckpt_pack) */
        size_t rl;
        void *raw = ckpt_unpack(blob, len, &rl);
        if (!raw) return fprintf(stderr, "nwc: %s: a damaged compressed checkpoint\n", path), -1;
        const int r = nwc_ckpt_load_blob(raw, rl, o, path);
        free(raw);
        return r;
    }
    const char *b = blob;
    entry *e = nullptr;
    uint32_t cnt = 0, ver;
    int got = 0, bad = 1;
    size_t pos = 16;
    nt_opt tmp = o ? *o : (nt_opt){0};
    if (len < 16 || memcmp(b, "NWCKPT\0\0", 8)) goto done;
    memcpy(&ver, b + 8, 4), memcpy(&cnt, b + 12, 4);
    if ((ver != 1 && ver != 2) || cnt > 1000000) goto done;
    e = calloc((size_t)cnt + 1, sizeof *e);
    for (; got < (int)cnt; got++) {
        uint32_t nl, dt, rk;
        entry *t = &e[got];
        if (pos + 4 > len) goto done;
        memcpy(&nl, b + pos, 4), pos += 4;
        if (pos + nl + 8 > len) goto done;
        t->name = strndup(b + pos, nl), pos += nl;
        memcpy(&dt, b + pos, 4), memcpy(&rk, b + pos + 4, 4), pos += 8;
        if (dt != 0 || rk > NT_MAXDIM || pos + 8 * (size_t)rk > len) goto done;
        memcpy(t->shape, b + pos, 8 * (size_t)rk), pos += 8 * (size_t)rk, t->rank = (int)rk;
        size_t m = 1;
        for (uint32_t d = 0; d < rk; d++) m *= (size_t)t->shape[d];
        if (pos + 4 * m > len) goto done;
        t->data = malloc((m ? m : 1) * 4), memcpy(t->data, b + pos, 4 * m), pos += 4 * m;
    }
    for (int i = 0; i < lmeta.n; i++) free(lmeta.k[i]), free(lmeta.v[i]);
    lmeta.n = 0;
    if (ver == 2) {
        uint32_t mc;
        if (pos + 4 > len) goto done;
        memcpy(&mc, b + pos, 4), pos += 4;
        if (mc > 1000) goto done;
        for (uint32_t i = 0; i < mc; i++) {
            char *k = get_str(b, len, &pos), *v = k ? get_str(b, len, &pos) : nullptr;
            if (!v) { free(k); goto done; }
            if (o) opt_set(&tmp, k, v);
            kv_set(&lmeta.n, lmeta.k, lmeta.v, k, v);
            free(k), free(v);
        }
    }
    nwc_ckpt_loaded_prec(nwc_ckpt_meta_get("nwc.prec.train"));
    bad = 0;
done:
    if (bad) { free_entries(got < (int)cnt ? got + 1 : (int)cnt, e); return -1; }
    int kept = 0;   /* the registered extras first, the rest by name onto the persistent tensors */
    for (int i = 0; i < (int)cnt; i++) {
        int x = -1;
        for (int j = 0; j < extras.n && x < 0; j++)
            if (!strcmp(extras.x[j].name, e[i].name)) x = j;
        if (x >= 0 && e[i].rank == 1 && e[i].shape[0] == extras.x[x].n) {
            memcpy(extras.x[x].data, e[i].data, (size_t)extras.x[x].n * 4);
            free(e[i].name), free(e[i].data);
        } else e[kept++] = e[i];
    }
    apply(path, kept, e);
    free_entries(kept, e);
    if (o) *o = tmp;
    return 0;
}

int nt_load_opt(const char *path, nt_opt *o)
{
    size_t len;
    char *b = slurp(path, &len);
    if (!b) return -1;
    const int r = nwc_ckpt_load_blob(b, len, o, path);
    free(b);
    return r;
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

int nt_save_safetensors_opt(const char *path, const nt_opt *o)
{
    nt_node **ps;
    const int n = persist_list(&ps);
    char *tmp = nullptr;
    size_t sz = 0;
    FILE *h = open_memstream(&tmp, &sz);
    fputc('{', h);
    int sep = 0, nm = 0;
    tag_prec();
    for (int i = 0; i < meta.n; i++) nm += meta.v[i] != nullptr;
    if (o || nm) {
        char v[NOKEYS][32];
        fputs("\"__metadata__\":{", h);
        int c = 0;
        if (o) {
            opt_vals(o, v);
            for (int i = 0; i < NOKEYS; i++) {
                if (c++) fputc(',', h);
                jstr(h, okeys[i]), fputc(':', h), jstr(h, v[i]);
            }
        }
        for (int i = 0; i < meta.n; i++)
            if (meta.v[i]) {
                if (c++) fputc(',', h);
                jstr(h, meta.k[i]), fputc(':', h), jstr(h, meta.v[i]);
            }
        fputc('}', h);
        sep = 1;
    }
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        const nt_node *p = ps[i];
        const uint64_t bytes = (uint64_t)nwc_numel(p) * 4;
        if (sep) fputc(',', h);
        sep = 1;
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
    char dp[1200];
    path = nwc_ckpt_path(path, 1, dp, sizeof dp);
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

/* the __metadata__ object: string values are optimiser scalars (kept if want), other values are skipped */
static int jmeta(jp *j, nt_opt *tmp, int want)
{
    if (!eat(j, '{')) return 0;
    if (eat(j, '}')) return 1;
    do {
        char *k = jstring(j);
        if (!k || !eat(j, ':')) { free(k); return 0; }
        ws(j);
        if (j->s < j->end && *j->s == '"') {
            char *v = jstring(j);
            if (!v) { free(k); return 0; }
            if (want) opt_set(tmp, k, v);
            kv_set(&lmeta.n, lmeta.k, lmeta.v, k, v);
            free(v);
        } else if (!jskip(j)) { free(k); return 0; }
        free(k);
    } while (eat(j, ','));
    return eat(j, '}');
}

/* safetensors dtypes: the floating ones are converted to f32, integer / bool tensors (BatchNorm's num_batches_tracked) skipped */
enum { ST_F32, ST_F16, ST_BF16, ST_F64, ST_SKIP };
static int st_dtype(const char *d, int *size)
{
    static const struct { const char *n; int k, sz; } T[] = {{"F32", ST_F32, 4}, {"F16", ST_F16, 2}, {"BF16", ST_BF16, 2}, {"F64", ST_F64, 8},
        {"I64", ST_SKIP, 8}, {"I32", ST_SKIP, 4}, {"I16", ST_SKIP, 2}, {"I8", ST_SKIP, 1}, {"U8", ST_SKIP, 1}, {"BOOL", ST_SKIP, 1},
        {"U16", ST_SKIP, 2}, {"U32", ST_SKIP, 4}, {"U64", ST_SKIP, 8}};
    for (size_t i = 0; i < sizeof T / sizeof T[0]; i++)
        if (!strcmp(d, T[i].n)) return *size = T[i].sz, T[i].k;
    return -1;
}
static float st_f16(uint16_t h)
{
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    float f;
    if (e == 31) { uint32_t u = s | 0x7f800000u | m << 13; memcpy(&f, &u, 4); return f; }
    if (e == 0) { f = ldexpf((float)m, -24); return s ? -f : f; }
    uint32_t u = s | (e + 112) << 23 | m << 13;
    memcpy(&f, &u, 4);
    return f;
}

/* one tensor's object {dtype, shape, data_offsets}; fills t (shape), the offsets, the dtype (st_dtype) and its size */
static int jtensor(jp *j, entry *t, const char *path, long long off[2], int *kind, int *esz)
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
    if (ok && (*kind = st_dtype(dtype, esz)) < 0) {
        fprintf(stderr, "nwc: %s: tensor '%s' has unsupported dtype %s\n", path, t->name, dtype);
        ok = 0;
    }
    free(dtype);
    return ok;
}

/* the tensors' values, each read straight into its own memory by a few threads, a file open in each (Studio's 894 MB) */
typedef struct { int64_t off; size_t m; int kind, esz; } st_src;
typedef struct { const char *path; entry *e; const st_src *s; int n; _Atomic int next, bad; } st_job;
static void *st_reader(void *v)
{
    st_job *j = v;
    const int fd = open(j->path, O_RDONLY);
    if (fd < 0) return j->bad = 1, nullptr;
    for (int i; !j->bad && (i = j->next++) < j->n;) {
        const st_src *s = &j->s[i];
        float *d = malloc((s->m ? s->m : 1) * 4);
        unsigned char *q = s->kind == ST_F32 ? (unsigned char *)d : malloc(s->m * (size_t)s->esz + 1);
        j->e[i].data = d;
        const size_t nb = s->m * (size_t)s->esz;
        size_t at = 0;
        while (d && q && at < nb) {
            const ssize_t r = pread(fd, q + at, nb - at < 1 << 24 ? nb - at : 1 << 24, (off_t)(s->off + (int64_t)at));
            if (r <= 0) break;
            at += (size_t)r;
        }
        if (at < nb || !d || !q) j->bad = 1;
        else if (s->kind != ST_F32)
            for (size_t k = 0; k < s->m; k++) {   /* little-endian */
                if (s->kind == ST_F64) { double f; memcpy(&f, q + 8 * k, 8); d[k] = (float)f; }
                else {
                    const uint16_t h = (uint16_t)(q[2 * k] | q[2 * k + 1] << 8);
                    if (s->kind == ST_F16) d[k] = st_f16(h);
                    else { const uint32_t u = (uint32_t)h << 16; memcpy(d + k, &u, 4); }
                }
            }
        if (q != (unsigned char *)d) free(q);
    }
    close(fd);
    return nullptr;
}
static int st_read(const char *path, int n, entry *e, const st_src *s)
{
    st_job j = {path, e, s, n};
    pthread_t t[8];
    int k = nwc_threads() < 8 ? nwc_threads() : 8, up = 0;
    while (up + 1 < k && up + 1 < n && !pthread_create(&t[up], nullptr, st_reader, &j)) up++;
    st_reader(&j);
    for (int i = 0; i < up; i++) pthread_join(t[i], nullptr);
    return j.bad;
}
int nt_load_safetensors_opt(const char *path, nt_opt *o)
{
    char dp[1200];
    const char *fpath = nwc_ckpt_path(path, 0, dp, sizeof dp);
    const int fd = open(fpath, O_RDONLY);
    struct stat sst;
    if (fd < 0) return -1;
    const size_t len = fstat(fd, &sst) ? 0 : (size_t)sst.st_size;
    uint64_t hl = 0;
    char *b = nullptr;   /* the header alone */
    if (len >= 8 && pread(fd, &hl, 8, 0) == 8 && hl <= len - 8 && (b = malloc(hl + 9))) {
        size_t at = 0;
        for (ssize_t r; at < hl && (r = pread(fd, b + 8 + at, hl - at, (off_t)(8 + at))) > 0;) at += (size_t)r;
        if (at < hl) free(b), b = nullptr;
        else b[8 + hl] = 0;
    }
    close(fd);
    if (!b) return -1;
    st_src *src = nullptr;
    entry *e = nullptr;
    int n = 0, cap = 0, bad = 1;
    nt_opt tmp = o ? *o : (nt_opt){0};
    for (int q = 0; q < lmeta.n; q++) free(lmeta.k[q]), free(lmeta.v[q]);
    lmeta.n = 0;
    {
        jp j = {b + 8, b + 8 + hl};
        const size_t dlen = len - 8 - hl;
        if (!eat(&j, '{')) goto done;
        if (!eat(&j, '}')) do {
            char *name = jstring(&j);
            if (!name || !eat(&j, ':')) { free(name); goto done; }
            if (!strcmp(name, "__metadata__")) {
                free(name);
                if (!jmeta(&j, &tmp, o != nullptr)) goto done;
                continue;
            }
            if (n == cap) e = realloc(e, (size_t)(cap = cap ? 2 * cap : 16) * sizeof *e), src = realloc(src, (size_t)cap * sizeof *src);
            entry *t = &e[n++];
            memset(t, 0, sizeof *t);
            t->name = name;
            long long off[2] = {0, 0};
            int kind = ST_F32, esz = 4;
            if (!jtensor(&j, t, path, off, &kind, &esz)) goto done;
            size_t m = 1;
            for (int d = 0; d < t->rank; d++) m *= (size_t)t->shape[d];
            if (off[0] < 0 || off[1] != off[0] + (long long)(esz * m) || (size_t)off[1] > dlen) goto done;
            if (kind == ST_SKIP) { free(name), n--; continue; }
            src[n - 1] = (st_src){(int64_t)(8 + hl) + off[0], m, kind, esz};
        } while (eat(&j, ','));
    }
    if (st_read(fpath, n, e, src)) goto done;
    nwc_ckpt_loaded_prec(nwc_ckpt_meta_get("nwc.prec.train"));
    bad = 0;
done:
    free(b), free(src);
    if (bad) { free_entries(n, e); return -1; }
    apply(path, n, e);
    free_entries(n, e);
    if (o) *o = tmp;
    return 0;
}

/* ---- a PyTorch checkpoint (torch.save's zip: archive/data.pkl, archive/data/<i>, archive/version), read by torch.load
   (weights_only too): {key: {name: tensor}} of the trainable parameters, f32, contiguous; key null: the state dict at the
   top. The zip is stored (no compression), each storage 64-byte aligned as torch writes it; no zip64 (under 4 GB). ---- */
static uint32_t crc_tab[256];
static uint32_t crc32_of(uint32_t c, const void *p, size_t n)
{
    if (!crc_tab[1])
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t r = i;
            for (int k = 0; k < 8; k++) r = r & 1 ? 0xedb88320u ^ (r >> 1) : r >> 1;
            crc_tab[i] = r;
        }
    const unsigned char *b = p;
    c = ~c;
    for (size_t i = 0; i < n; i++) c = crc_tab[(c ^ b[i]) & 0xff] ^ (c >> 8);
    return ~c;
}
typedef struct { FILE *f; uint64_t off; int n, cap; struct ze { char *name; uint32_t crc, size, off; } *e; int bad; } zipw;
static void le16(unsigned char *b, unsigned v) { b[0] = (unsigned char)v, b[1] = (unsigned char)(v >> 8); }
static void le32(unsigned char *b, uint32_t v) { le16(b, v & 0xffff), le16(b + 2, v >> 16); }
static void zip_add(zipw *z, const char *name, const void *data, size_t len)
{
    const size_t nl = strlen(name);
    unsigned char h[30];
    /* (the extra field pads the data to 64 bytes, as torch's writer does: "FB" and its length) */
    size_t pad = (64 - (z->off + 30 + nl + 4) % 64) % 64;
    const uint32_t crc = crc32_of(0, data, len);
    if (z->off + 30 + nl + 4 + pad + len >= 0xffffffffu) z->bad = 1;
    memset(h, 0, sizeof h);
    le32(h, 0x04034b50), le16(h + 4, 20), le32(h + 14, crc), le32(h + 18, (uint32_t)len), le32(h + 22, (uint32_t)len);
    le16(h + 26, (unsigned)nl), le16(h + 28, (unsigned)(4 + pad));
    unsigned char x[4 + 64] = {'F', 'B'};
    le16(x + 2, (unsigned)pad);
    memset(x + 4, 'Z', pad);
    fwrite(h, 1, 30, z->f), fwrite(name, 1, nl, z->f), fwrite(x, 1, 4 + pad, z->f), fwrite(data, 1, len, z->f);
    if (z->n == z->cap) z->cap = z->cap ? 2 * z->cap : 64, z->e = realloc(z->e, sizeof *z->e * (size_t)z->cap);
    z->e[z->n++] = (struct ze){strdup(name), crc, (uint32_t)len, (uint32_t)z->off};
    z->off += 30 + nl + 4 + pad + len;
}
static void zip_end(zipw *z)
{
    const uint64_t cd = z->off;
    for (int i = 0; i < z->n; i++) {
        unsigned char h[46];
        const size_t nl = strlen(z->e[i].name);
        memset(h, 0, sizeof h);
        le32(h, 0x02014b50), le16(h + 4, 20), le16(h + 6, 20), le32(h + 16, z->e[i].crc), le32(h + 20, z->e[i].size), le32(h + 24, z->e[i].size);
        le16(h + 28, (unsigned)nl), le32(h + 42, z->e[i].off);
        fwrite(h, 1, 46, z->f), fwrite(z->e[i].name, 1, nl, z->f);
        z->off += 46 + nl;
        free(z->e[i].name);
    }
    unsigned char e[22];
    memset(e, 0, sizeof e);
    if (z->n > 0xffff || z->off >= 0xffffffffu) z->bad = 1;
    le32(e, 0x06054b50), le16(e + 8, (unsigned)z->n), le16(e + 10, (unsigned)z->n), le32(e + 12, (uint32_t)(z->off - cd)), le32(e + 16, (uint32_t)cd);
    fwrite(e, 1, 22, z->f);
    free(z->e);
}
static void pk_str(FILE *h, const char *s)   /* BINUNICODE */
{
    const uint32_t n = (uint32_t)strlen(s);
    unsigned char b[4];
    le32(b, n);
    fputc('X', h), fwrite(b, 1, 4, h), fwrite(s, 1, n, h);
}
static void pk_int(FILE *h, int64_t v)   /* BININT (signed 32) */
{
    unsigned char b[4];
    le32(b, (uint32_t)(int32_t)v);
    fputc('J', h), fwrite(b, 1, 4, h);
}
typedef struct { int n, cap; entry *e; const char **skip; int ns; } bents;
static void base_ent(void *u, const char *name, int rank, const int64_t *shape, const float *v)
{
    bents *b = u;
    for (int i = 0; i < b->ns; i++)
        if (!strcmp(b->skip[i], name)) return;
    if (b->n == b->cap) b->cap = b->cap ? 2 * b->cap : 64, b->e = realloc(b->e, sizeof *b->e * (size_t)b->cap);
    entry *e = &b->e[b->n++];
    int64_t m = 1;
    e->name = strdup(name), e->rank = rank;
    for (int d = 0; d < rank; d++) e->shape[d] = shape[d], m *= shape[d];
    e->data = malloc(sizeof(float) * (size_t)(m ? m : 1));
    memcpy(e->data, v, sizeof(float) * (size_t)m);
}
static void pk_tensor(FILE *h, const char *name, int sk, int rank, const int64_t *shape)
{
    char k[16];
    snprintf(k, sizeof k, "%d", sk);
    int64_t numel = 1;
    for (int d = 0; d < rank; d++) numel *= shape[d];
    pk_str(h, name);
    fputs("ctorch._utils\n_rebuild_tensor_v2\n((", h);
    pk_str(h, "storage"), fputs("ctorch\nFloatStorage\n", h), pk_str(h, k), pk_str(h, "cpu"), pk_int(h, numel);
    fputs("tQ", h);   /* the persistent id */
    pk_int(h, 0);
    fputc('(', h);
    for (int d = 0; d < rank; d++) pk_int(h, shape[d]);
    fputc('t', h), fputc('(', h);
    for (int d = 0; d < rank; d++) {
        int64_t s = 1;
        for (int e = d + 1; e < rank; e++) s *= shape[e];
        pk_int(h, s);
    }
    fputs("t\x89" "ccollections\nOrderedDict\n)RtR", h);
}
int nt_save_pt(const char *path, const char *key, const char *base)
{
    nt_node **ps;
    const int n = persist_list(&ps);
    bents be = {0};
    if (base) {   /* (the base checkpoint's tensors the program has no parameter for: buffers, modules it does not build) */
        be.skip = malloc(sizeof *be.skip * (size_t)(n + 1));
        for (int i = 0; i < n; i++)
            if (ps[i]->trainable) be.skip[be.ns++] = ps[i]->name;
        const int r = nwc_pt_each(base, key, base_ent, &be);
        free(be.skip);
        if (r < 0) { free(ps); return -1; }
    }
    char *pk = nullptr;
    size_t pn = 0;
    FILE *h = open_memstream(&pk, &pn);
    fputs("\x80\x02}", h);   /* PROTO 2, the outer dict */
    if (key) pk_str(h, key), fputc('}', h);
    fputc('(', h);
    int ns = 0;
    for (int i = 0; i < n; i++)
        if (ps[i]->trainable) pk_tensor(h, ps[i]->name, ns++, ps[i]->rank, ps[i]->shape);
    for (int i = 0; i < be.n; i++) pk_tensor(h, be.e[i].name, ns++, be.e[i].rank, be.e[i].shape);
    fputc('u', h);   /* SETITEMS */
    if (key) fputc('s', h);
    fputc('.', h);
    fclose(h);
    char dp[1200];
    path = nwc_ckpt_path(path, 1, dp, sizeof dp);
    zipw z = {fopen(path, "wb")};
    if (!z.f) { free(pk), free(ps); return -1; }
    zip_add(&z, "archive/data.pkl", pk, pn);
    zip_add(&z, "archive/byteorder", "little", 6);
    free(pk);
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (!ps[i]->trainable) continue;
        char nm[32];
        snprintf(nm, sizeof nm, "archive/data/%d", k++);
        float *d = tensor_f32(ps[i]);
        zip_add(&z, nm, d, (size_t)nwc_numel(ps[i]) * 4);
        free(d);
    }
    for (int i = 0; i < be.n; i++) {
        char nm[32];
        int64_t m = 1;
        for (int d = 0; d < be.e[i].rank; d++) m *= be.e[i].shape[d];
        snprintf(nm, sizeof nm, "archive/data/%d", k++);
        zip_add(&z, nm, be.e[i].data, (size_t)m * 4);
    }
    free_entries(be.n, be.e);
    zip_add(&z, "archive/version", "3\n", 2);
    zip_end(&z);
    free(ps);
    const int bad = z.bad;
    return fclose(z.f) || bad ? -1 : 0;
}
