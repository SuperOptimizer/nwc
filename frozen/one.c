/*@HEADER@*/
/* ---- the interface ----
   To call the net from another program: compile this file with -DNWCX_NO_MAIN beside yours, and get the declarations with
       #define NWCX_DECLS_ONLY
       #include "this file"
   Nothing is global: several nets (several of these files, each exported under its own name) and several copies of one net
   can live in one program. One nwcx_net is for one thread at a time. */
#if !defined(NWCX_DECLS_ONLY) && !defined(_GNU_SOURCE) && !defined(_WIN32)
#define _GNU_SOURCE 1
#endif
#if !defined(NWCX_DECLS_ONLY) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS 1
#endif
#ifndef NWCX_DECLS
#define NWCX_DECLS
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct nwcx_net nwcx_net;
enum { NWCX_F32 = 0, NWCX_I32 = 1, NWCX_U8 = 2 };      /* float, int32_t, uint8_t */
typedef struct {
    const char *name;
    int type, rank;
    int64_t shape[8];                                  /* row-major */
    size_t bytes;
} nwcx_tensor;
/* what the net takes and gives: how many, and *t their descriptions in the order nwcx_run has them */
int nwcx_inputs(const nwcx_tensor **t);
int nwcx_outputs(const nwcx_tensor **t);
/* weights: a safetensors file (null: the weights inside this file, when it has them). device: null or "auto" (the first GPU this
   file has code for, else the CPU), "gpu", "gpu:1", "cpu", "cpu:8" (8 threads). Null on failure, the reason in err (n bytes) */
nwcx_net *nwcx_open(const char *weights, const char *device, char *err, size_t n);
/* one run: in[i] and out[i] point at the bytes of input and output i. 0, or -1 (nwcx_error says why) */
int nwcx_run(nwcx_net *, const void *const *in, void *const *out);
/* memory the net's device copies from and to fastest (page-locked, on a GPU), for the bytes of inputs and outputs: any memory
   does, this saves a GPU's run a copy on each side. Null when there is none; to be freed before nwcx_close */
void *nwcx_alloc(nwcx_net *, size_t bytes);
void nwcx_free(nwcx_net *, void *);
const char *nwcx_error(const nwcx_net *);
const char *nwcx_device(const nwcx_net *);             /* what it runs on, in words */
void nwcx_close(nwcx_net *);
#ifdef __cplusplus
}
#endif
#endif

#ifndef NWCX_DECLS_ONLY
/* ---- the run time ---- */
#ifdef NWCX_NO_GRAPH
#define X_GRAPH 0
#else
#define X_GRAPH 1
#endif
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(NWCX_NO_AVX2)
#define X_AVX2 1
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

#if defined(_MSC_VER) && !defined(__clang__)
typedef volatile __int64 x_i64;
#define X_ADD64(p, v) _InterlockedExchangeAdd64(p, v)
#define X_LOAD32(p) _InterlockedOr((volatile long *)(p), 0)
#define X_STORE32(p, v) ((void)_InterlockedExchange((volatile long *)(p), (long)(v)))
#else
typedef volatile int64_t x_i64;
#define X_ADD64(p, v) __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST)
#define X_LOAD32(p) __atomic_load_n(p, __ATOMIC_ACQUIRE)
#define X_STORE32(p, v) __atomic_store_n(p, v, __ATOMIC_RELEASE)
#endif

/* the tables at the end of the file */
typedef void (*x_cfn)(void *const *, int64_t, int64_t);
enum { X_TEMP, X_INPUT, X_FIXED, X_PARAM };
enum { X_BF16 = 16 };                                   /* a type beside NWCX_F32 .. NWCX_U8 */
typedef struct { int kind, idx; uint64_t off; } x_slot;  /* TEMP, INPUT, FIXED: its place in the arena; PARAM: which */
typedef struct { x_cfn fn; int64_t tasks; int serial, zero; uint64_t zbytes; } x_ck;   /* a CPU kernel; zero: the slot cleared before it, or -1 */
typedef struct { int fn; unsigned g[3], b[3], shm; int a, na, v, nv; uint64_t zbytes; } x_gk;   /* a launch: fn an entry of the names; a, na its
                                                                          buffers in gargs; v, nv its numbers in gvals. fn -1: slot a cleared */
typedef struct { int fn, ptx; uint64_t off, len; } x_img;   /* a kernel's machine code (or PTX text) in the set's data */
typedef struct {
    const x_slot *slot;
    int nslot;
    const x_gk *gk;
    int ngk;
    const int *out;
    uint64_t arena;
    const short *args;
    const uint64_t *vals;
    const char *const *name;
    int nname;
} x_gprog;
typedef struct { int sm, text; const x_gprog *p; const x_img *img; int nimg; const char *const *data; uint64_t bytes; } x_gset;   /* text 0: machine
                                                                          code for sm; 1: PTX for sm and later GPUs; 2: PTX for sm alone */
typedef struct { const char *name; int type, rank; int64_t shape[8]; uint64_t numel, off; } x_param;
typedef struct { uint64_t off, bytes; } x_fixed;
typedef struct {
    const nwcx_tensor *in, *out;
    int nin, nout;
    const x_param *par;
    int npar;
    const x_fixed *fix;
    int nfix;
    const char *const *fixdata;
    uint64_t fixbytes;
    const char *const *wdata;                           /* the weights, when they are in the file */
    uint64_t wbytes;
    /* the CPU's program */
    const x_slot *cslot;
    int ncslot;
    const x_ck *ck;
    int nck;
    const int *cout;
    uint64_t carena, turnbytes;
    /* the GPU's, one for each kind of GPU */
    const x_gset *gset;
    int ngset;
} x_model;
static const x_model *x_the_model(void);

typedef unsigned long long x_dptr;
#ifdef _WIN32
#define X_API __stdcall
#else
#define X_API
#endif
#define X_CU(X) \
    X(Init, "cuInit", (unsigned)) \
    X(DriverGetVersion, "cuDriverGetVersion", (int *)) \
    X(DeviceGetCount, "cuDeviceGetCount", (int *)) \
    X(DeviceGet, "cuDeviceGet", (int *, int)) \
    X(DeviceGetName, "cuDeviceGetName", (char *, int, int)) \
    X(DeviceGetAttribute, "cuDeviceGetAttribute", (int *, int, int)) \
    X(PrimaryCtxRetain, "cuDevicePrimaryCtxRetain", (void **, int)) \
    X(PrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", (int)) \
    X(CtxPush, "cuCtxPushCurrent_v2", (void *)) \
    X(CtxPop, "cuCtxPopCurrent_v2", (void **)) \
    X(MemAlloc, "cuMemAlloc_v2", (x_dptr *, size_t)) \
    X(MemFree, "cuMemFree_v2", (x_dptr)) \
    X(HtoD, "cuMemcpyHtoD_v2", (x_dptr, const void *, size_t)) \
    X(MemHostAlloc, "cuMemHostAlloc", (void **, size_t, unsigned)) \
    X(MemFreeHost, "cuMemFreeHost", (void *)) \
    X(DtoH, "cuMemcpyDtoH_v2", (void *, x_dptr, size_t)) \
    X(MemsetD8Async, "cuMemsetD8Async", (x_dptr, unsigned char, size_t, void *)) \
    X(ModuleLoadDataEx, "cuModuleLoadDataEx", (void **, const void *, unsigned, int *, void **)) \
    X(ModuleUnload, "cuModuleUnload", (void *)) \
    X(ModuleGetFunction, "cuModuleGetFunction", (void **, void *, const char *)) \
    X(FuncSetAttribute, "cuFuncSetAttribute", (void *, int, int)) \
    X(FuncGetAttribute, "cuFuncGetAttribute", (int *, int, void *)) \
    X(LaunchKernel, "cuLaunchKernel", (void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **)) \
    X(StreamCreate, "cuStreamCreate", (void **, unsigned)) \
    X(StreamDestroy, "cuStreamDestroy_v2", (void *)) \
    X(StreamSynchronize, "cuStreamSynchronize", (void *)) \
    X(StreamBeginCapture, "cuStreamBeginCapture_v2", (void *, int)) \
    X(StreamEndCapture, "cuStreamEndCapture", (void *, void **)) \
    X(GraphInstantiate, "cuGraphInstantiateWithFlags", (void **, void *, unsigned)) \
    X(GraphLaunch, "cuGraphLaunch", (void *, void *)) \
    X(GraphDestroy, "cuGraphDestroy", (void *)) \
    X(GraphExecDestroy, "cuGraphExecDestroy", (void *))
typedef struct {
#define X(f, name, args) int (X_API *f) args;
    X_CU(X)
#undef X
} x_cuda;

#define X_MAXT 256
struct nwcx_net {
    const x_model *m;
    char err[600], dev[400];
    int gpu;
    /* the weights */
    void *map;                                          /* the file's bytes */
    size_t mapn;
#ifdef _WIN32
    HANDLE mfile, mmap;
#endif
    void **par, **own;                                  /* each parameter's bytes; those not in the map: allocated */
    char *wmem;
    char *fix;
    /* the CPU */
    char *arena0, *arena, *turn;
    void **B;
    int nthr;
    struct x_pool *pool;
    /* the GPU */
    void *lib;
    x_cuda cu;
    int cudev, ctxheld;
    void *ctx, *stream, *gexec;
    const x_gprog *gp;
    void **mod, **fn;
    x_dptr dmem, *D;
    void **pack;                                        /* every launch's argument pointers */
    int runs;
};

static int x_fail(nwcx_net *N, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(N->err, sizeof N->err, fmt, ap);
    va_end(ap);
    return -1;
}
static uint64_t x_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

/* the data in the file: base 85, five characters (from '(' on, '?' and '\' written as '}' and '~') four bytes, in strings of 13,000 characters */
static int x_decode(const char *const *s, uint64_t n, unsigned char *o)
{
    uint64_t at = 0;
    unsigned bad = 0;
    for (; at < n; s++) {
        const unsigned char *p = (const unsigned char *)*s;
        for (; *p && at < n; p += 5) {
            uint32_t v = 0;
            int i;
            for (i = 0; i < 5; i++) {
                const unsigned c = p[i] == '}' ? '?' - 40u : p[i] == '~' ? '\\' - 40u : p[i] - 40u;
                bad |= c > 84u;
                v = v * 85u + c;
            }
            for (i = 0; i < 4 && at < n; i++) o[at++] = (unsigned char)(v >> 8 * i);
        }
    }
    return bad ? -1 : 0;
}

/* ---- the weights ---- */
static int x_map_file(nwcx_net *N, const char *path)
{
#ifdef _WIN32
    LARGE_INTEGER z;
    N->mfile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (N->mfile == INVALID_HANDLE_VALUE) return N->mfile = NULL, x_fail(N, "cannot open the weights %s", path);
    if (!GetFileSizeEx(N->mfile, &z) || z.QuadPart < 8) return x_fail(N, "%s: not a safetensors file", path);
    N->mmap = CreateFileMappingA(N->mfile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (N->mmap) N->map = MapViewOfFile(N->mmap, FILE_MAP_READ, 0, 0, 0);
    if (!N->map) return x_fail(N, "%s: cannot be mapped", path);
    N->mapn = (size_t)z.QuadPart;
#else
    struct stat st;
    void *p;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return x_fail(N, "cannot open the weights %s", path);
    if (fstat(fd, &st) || st.st_size < 8) return close(fd), x_fail(N, "%s: not a safetensors file", path);
    p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return x_fail(N, "%s: cannot be mapped", path);
    N->map = p, N->mapn = (size_t)st.st_size;
#endif
    return 0;
}

/* the safetensors header: { "name": {"dtype": "F32", "shape": [..], "data_offsets": [a, b]}, .. } */
typedef struct { const char *p, *e; } x_js;
static void x_ws(x_js *j) { while (j->p < j->e && (*j->p == ' ' || *j->p == '\n' || *j->p == '\t' || *j->p == '\r')) j->p++; }
static int x_eat(x_js *j, char c)
{
    x_ws(j);
    if (j->p >= j->e || *j->p != c) return 0;
    return j->p++, 1;
}
static int x_str(x_js *j, char *o, size_t n)              /* (a longer one is cut: it then matches no name) */
{
    size_t k = 0;
    if (!x_eat(j, '"')) return 0;
    while (j->p < j->e && *j->p != '"') {
        if (*j->p == '\\' && ++j->p >= j->e) return 0;
        if (o && k + 1 < n) o[k++] = *j->p;
        else if (o) o[0] = 0, k = n;
        j->p++;
    }
    if (o && k < n) o[k] = 0;
    return j->p < j->e ? j->p++, 1 : 0;
}
static int x_num(x_js *j, uint64_t *v)
{
    int any = 0;
    x_ws(j);
    for (*v = 0; j->p < j->e && *j->p >= '0' && *j->p <= '9'; j->p++, any = 1) {
        if (*v > (UINT64_MAX - 9) / 10) return 0;
        *v = *v * 10 + (uint64_t)(*j->p - '0');
    }
    return any;
}
static int x_skip(x_js *j)                               /* any value */
{
    int depth = 0;
    do {
        x_ws(j);
        if (j->p >= j->e) return 0;
        if (*j->p == '"') { if (!x_str(j, NULL, 0)) return 0; }
        else {
            if (*j->p == '{' || *j->p == '[') depth++;
            else if (*j->p == '}' || *j->p == ']') depth--;
            else if (!depth) {
                while (j->p < j->e && *j->p != ',' && *j->p != '}' && *j->p != ']') j->p++;
                return 1;
            }
            j->p++;
        }
    } while (depth > 0);
    return depth == 0;
}
static const char *x_tname(int t) { return t == NWCX_F32 ? "F32" : t == NWCX_I32 ? "I32" : t == NWCX_U8 ? "U8" : "BF16"; }
static size_t x_tsize(int t) { return t == NWCX_U8 ? 1 : t == X_BF16 ? 2 : 4; }
static float x_f16(uint16_t h)
{
    const float s = h >> 15 ? -1.f : 1.f;
    const int e = h >> 10 & 31, m = h & 1023;
    if (e == 31) return m ? (float)NAN : s * (float)INFINITY;
    return s * (e ? ldexpf((float)(m + 1024), e - 25) : ldexpf((float)m, -24));
}
/* tensor d of the file, of type dt, as parameter i wants it */
static int x_param_from(nwcx_net *N, int i, const char *dt, const unsigned char *d, uint64_t bytes)
{
    const x_param *q = &N->m->par[i];
    const uint64_t n = q->numel;
    const int ff = !strcmp(dt, "F32") ? 4 : !strcmp(dt, "F16") ? 2 : !strcmp(dt, "BF16") ? 3 : !strcmp(dt, "F64") ? 8 : 0;
    uint64_t k;
    if (!strcmp(dt, x_tname(q->type))) {
        if (bytes != n * x_tsize(q->type)) return x_fail(N, "the weights' '%s' has %llu bytes, not %llu", q->name, (unsigned long long)bytes, (unsigned long long)(n * x_tsize(q->type)));
        if ((uintptr_t)d % x_tsize(q->type) == 0) return N->par[i] = (void *)(uintptr_t)d, 0;
        if (!(N->own[i] = malloc(bytes ? bytes : 1))) return x_fail(N, "out of memory");
        return memcpy(N->own[i], d, bytes), N->par[i] = N->own[i], 0;
    }
    if (!ff || (q->type != NWCX_F32 && q->type != X_BF16)) return x_fail(N, "the weights' '%s' is %s, not %s", q->name, dt, x_tname(q->type));
    if (bytes != n * (ff == 3 ? 2 : (unsigned)ff)) return x_fail(N, "the weights' '%s' has %llu bytes of %s for %llu values", q->name, (unsigned long long)bytes, dt, (unsigned long long)n);
    if (!(N->own[i] = malloc(n * x_tsize(q->type) + 1))) return x_fail(N, "out of memory");
    for (k = 0; k < n; k++) {
        float f;
        uint16_t h;
        uint32_t u;
        double g;
        if (ff == 4) memcpy(&f, d + 4 * k, 4);
        else if (ff == 8) memcpy(&g, d + 8 * k, 8), f = (float)g;
        else {
            memcpy(&h, d + 2 * k, 2);
            if (ff == 3) u = (uint32_t)h << 16, memcpy(&f, &u, 4);
            else f = x_f16(h);
        }
        if (q->type == NWCX_F32) ((float *)N->own[i])[k] = f;
        else {
            memcpy(&u, &f, 4);
            ((uint16_t *)N->own[i])[k] = (uint16_t)((u & 0x7fffffffu) > 0x7f800000u ? u >> 16 | 0x40 : (u + 0x7fffu + (u >> 16 & 1)) >> 16);
        }
    }
    return N->par[i] = N->own[i], 0;
}
static int x_weights(nwcx_net *N, const char *path)
{
    const x_model *m = N->m;
    const unsigned char *b;
    uint64_t hl;
    x_js j;
    int i;
    N->par = (void **)calloc((size_t)m->npar + 1, sizeof *N->par), N->own = (void **)calloc((size_t)m->npar + 1, sizeof *N->own);
    if (!N->par || !N->own) return x_fail(N, "out of memory");
    if (!path) {
        if (!m->npar) return 0;
        if (!m->wdata) return x_fail(N, "no weights: this file holds none, name a safetensors file");
        if (!(N->wmem = (char *)malloc((size_t)m->wbytes + 1))) return x_fail(N, "out of memory");
        if (x_decode(m->wdata, m->wbytes, (unsigned char *)N->wmem)) return x_fail(N, "the weights in this file are damaged");
        for (i = 0; i < m->npar; i++) N->par[i] = N->wmem + m->par[i].off;
        return 0;
    }
    if (x_map_file(N, path)) return -1;
    b = (const unsigned char *)N->map;
    memcpy(&hl, b, 8);
    if (hl > N->mapn - 8) return x_fail(N, "%s: not a safetensors file", path);
    j.p = (const char *)b + 8, j.e = j.p + hl;
    if (!x_eat(&j, '{')) return x_fail(N, "%s: not a safetensors file", path);
    if (!x_eat(&j, '}')) do {
        char nm[512], key[32], dt[16] = "";
        uint64_t sh[8] = {0}, off[2] = {1, 0}, r = 0, d;
        if (!x_str(&j, nm, sizeof nm) || !x_eat(&j, ':')) return x_fail(N, "%s: its header does not parse", path);
        if (!strcmp(nm, "__metadata__")) {
            if (!x_skip(&j)) return x_fail(N, "%s: its header does not parse", path);
            continue;
        }
        if (!x_eat(&j, '{')) return x_fail(N, "%s: its header does not parse", path);
        do {
            int ok = x_str(&j, key, sizeof key) && x_eat(&j, ':');
            if (ok && !strcmp(key, "dtype")) ok = x_str(&j, dt, sizeof dt);
            else if (ok && !strcmp(key, "shape")) {
                ok = x_eat(&j, '[');
                if (ok && !x_eat(&j, ']')) {
                    do ok = x_num(&j, &d), sh[r < 8 ? r : 7] = d, r++;
                    while (ok && x_eat(&j, ','));
                    ok = ok && x_eat(&j, ']');
                }
            } else if (ok && !strcmp(key, "data_offsets")) ok = x_eat(&j, '[') && x_num(&j, &off[0]) && x_eat(&j, ',') && x_num(&j, &off[1]) && x_eat(&j, ']');
            else if (ok) ok = x_skip(&j);
            if (!ok) return x_fail(N, "%s: its header does not parse", path);
        } while (x_eat(&j, ','));
        if (!x_eat(&j, '}')) return x_fail(N, "%s: its header does not parse", path);
        for (i = 0; i < m->npar; i++) {
            const x_param *q = &m->par[i];
            int same = (uint64_t)q->rank == r, k;
            if (strcmp(q->name, nm)) continue;
            for (k = 0; same && k < q->rank; k++) same = (uint64_t)q->shape[k] == sh[k];
            if (!same) {
                char w[120] = "", g[120] = "";
                for (k = 0; k < q->rank; k++) snprintf(w + strlen(w), sizeof w - strlen(w), "%s%lld", k ? " x " : "", (long long)q->shape[k]);
                for (k = 0; k < (int)r && k < 8; k++) snprintf(g + strlen(g), sizeof g - strlen(g), "%s%llu", k ? " x " : "", (unsigned long long)sh[k]);
                return x_fail(N, "%s: '%s' is %s, the net wants %s", path, nm, g, w);
            }
            if (off[0] > off[1] || off[1] > N->mapn - 8 - hl) return x_fail(N, "%s: '%s' lies outside the file (cut short?)", path, nm);
            if (N->par[i]) return x_fail(N, "%s: '%s' is there twice", path, nm);
            if (x_param_from(N, i, dt, b + 8 + hl + off[0], off[1] - off[0])) return -1;
        }
    } while (x_eat(&j, ','));
    for (i = 0; i < m->npar; i++)
        if (!N->par[i]) return x_fail(N, "%s has no '%s'", path, m->par[i].name);
    return 0;
}

/* ---- threads: the pool of one net ---- */
#ifdef _WIN32
typedef struct { SRWLOCK l; } x_mutex;
typedef CONDITION_VARIABLE x_cond;
typedef HANDLE x_thread;
#define x_lock(m) AcquireSRWLockExclusive(&(m)->l)
#define x_unlock(m) ReleaseSRWLockExclusive(&(m)->l)
#define x_wait(c, m) SleepConditionVariableSRW(c, &(m)->l, INFINITE, 0)
#define x_wake(c) WakeAllConditionVariable(c)
#define X_THREAD unsigned __stdcall
static int x_start(x_thread *t, unsigned(__stdcall *f)(void *), void *a) { return (*t = (HANDLE)_beginthreadex(NULL, 0, f, a, 0, NULL)) == NULL; }
static void x_join(x_thread t) { WaitForSingleObject(t, INFINITE), CloseHandle(t); }
static void x_yield(void) { SwitchToThread(); }
static int x_ncpu(void)
{
    SYSTEM_INFO s;
    GetSystemInfo(&s);
    return (int)s.dwNumberOfProcessors;
}
static double x_now(void)
{
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f), QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
typedef struct { pthread_mutex_t l; } x_mutex;
typedef pthread_cond_t x_cond;
typedef pthread_t x_thread;
#define x_lock(m) pthread_mutex_lock(&(m)->l)
#define x_unlock(m) pthread_mutex_unlock(&(m)->l)
#define x_wait(c, m) pthread_cond_wait(c, &(m)->l)
#define x_wake(c) pthread_cond_broadcast(c)
#define X_THREAD void *
static int x_start(x_thread *t, void *(*f)(void *), void *a) { return pthread_create(t, NULL, f, a) != 0; }
static void x_join(x_thread t) { pthread_join(t, NULL); }
static void x_yield(void) { sched_yield(); }
static int x_ncpu(void)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#if defined(__linux__) && defined(CPU_COUNT)
    cpu_set_t s;
    if (!sched_getaffinity(0, sizeof s, &s)) n = CPU_COUNT(&s);
#endif
    return n < 1 ? 1 : (int)n;
}
static double x_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
#endif
typedef struct x_pool {
    x_mutex mu;
    x_cond go, done;
    int n, busy, stop, started;
    unsigned gen;
    x_cfn fn;
    void *const *B;
    int64_t tasks, chunk;
    x_i64 next;
    x_thread t[X_MAXT];
} x_pool;
static void x_work(x_pool *P)
{
    for (;;) {
        const int64_t lo = X_ADD64(&P->next, P->chunk);
        if (lo >= P->tasks) return;
        P->fn(P->B, lo, lo + P->chunk < P->tasks ? lo + P->chunk : P->tasks);
    }
}
static X_THREAD x_worker(void *a)
{
    x_pool *P = (x_pool *)a;
    unsigned seen = 0;
    x_lock(&P->mu);
    for (;;) {
        while (P->gen == seen && !P->stop) x_wait(&P->go, &P->mu);
        if (P->stop) break;
        seen = P->gen;
        x_unlock(&P->mu);
        x_work(P);
        x_lock(&P->mu);
        if (--P->busy == 0) x_wake(&P->done);
    }
    x_unlock(&P->mu);
    return 0;
}
static int x_pool_open(nwcx_net *N)
{
    x_pool *P = (x_pool *)calloc(1, sizeof *P);
    int i;
    if (!P) return x_fail(N, "out of memory");
#ifdef _WIN32
    InitializeSRWLock(&P->mu.l), InitializeConditionVariable(&P->go), InitializeConditionVariable(&P->done);
#else
    pthread_mutex_init(&P->mu.l, NULL), pthread_cond_init(&P->go, NULL), pthread_cond_init(&P->done, NULL);
#endif
    N->pool = P, P->n = N->nthr;
    for (i = 1; i < P->n; i++) {
        if (x_start(&P->t[i], x_worker, P)) return x_fail(N, "cannot start thread %d", i);
        P->started++;
    }
    return 0;
}
static void x_pool_close(x_pool *P)
{
    int i;
    if (!P) return;
    x_lock(&P->mu);
    P->stop = 1;
    x_wake(&P->go);
    x_unlock(&P->mu);
    for (i = 1; i <= P->started; i++) x_join(P->t[i]);
#ifndef _WIN32
    pthread_mutex_destroy(&P->mu.l), pthread_cond_destroy(&P->go), pthread_cond_destroy(&P->done);
#endif
    free(P);
}
static void x_pfor(x_pool *P, x_cfn fn, void *const *B, int64_t n)
{
    if (P->n == 1 || n <= 1) { fn(B, 0, n); return; }
    x_lock(&P->mu);
    P->fn = fn, P->B = B, P->tasks = n, P->chunk = n / (4 * (int64_t)P->n), P->next = 0, P->busy = P->started;
    if (P->chunk < 1) P->chunk = 1;
    P->gen++;
    x_wake(&P->go);
    x_unlock(&P->mu);
    x_work(P);
    x_lock(&P->mu);
    while (P->busy) x_wait(&P->done, &P->mu);
    x_unlock(&P->mu);
}

/* ---- on the CPU ---- */
#ifdef X_AVX2
static void x_cpuid(unsigned leaf, unsigned r[4])
{
#ifdef _MSC_VER
    __cpuidex((int *)r, (int)leaf, 0);
#else
    __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "0"(leaf), "2"(0));
#endif
}
static int x_has_avx2(void)
{
    unsigned r[4], lo;
    x_cpuid(0, r);
    if (r[0] < 7) return 0;
    x_cpuid(1, r);
    if ((r[2] & 0x18001000u) != 0x18001000u) return 0;   /* FMA, OSXSAVE, AVX */
#if defined(_MSC_VER) && !defined(__clang__)
    lo = (unsigned)_xgetbv(0);
#else
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(r[3]) : "c"(0));
#endif
    x_cpuid(7, r);
    return (lo & 6) == 6 && (r[1] >> 5 & 1);
}
#endif
static int x_open_cpu(nwcx_net *N, int threads)
{
    const x_model *m = N->m;
    int i;
    if (!m->ck) return x_fail(N, "this file has no CPU kernels");
#ifdef X_AVX2
    if (!x_has_avx2()) return x_fail(N, "this CPU has no AVX2 and FMA: compile the file with -DNWCX_NO_AVX2");
#endif
    N->nthr = threads > 0 ? threads : x_ncpu();
    if (N->nthr > X_MAXT) N->nthr = X_MAXT;
    N->arena0 = (char *)malloc((size_t)m->carena + 64), N->turn = (char *)calloc(1, (size_t)m->turnbytes + 1);
    N->B = (void **)calloc((size_t)m->ncslot + 1, sizeof *N->B);
    if (!N->arena0 || !N->turn || !N->B) return x_fail(N, "out of memory: the net needs %llu MB", (unsigned long long)(m->carena >> 20) + 1);
    N->arena = (char *)(((uintptr_t)N->arena0 + 63) & ~(uintptr_t)63);
    N->B[0] = N->turn;                                   /* (B[-1] of the kernels: the order in which parts of a sum are added) */
    for (i = 0; i < m->ncslot; i++) {
        const x_slot *s = &m->cslot[i];
        N->B[i + 1] = s->kind == X_TEMP ? N->arena + s->off : s->kind == X_PARAM ? N->par[s->idx] : s->kind == X_FIXED ? N->fix + m->fix[s->idx].off : NULL;
    }
    snprintf(N->dev, sizeof N->dev, "the CPU, %d threads", N->nthr);
    return x_pool_open(N);
}
static int x_run_cpu(nwcx_net *N, const void *const *in, void *const *out)
{
    const x_model *m = N->m;
    void **B = N->B + 1;
    int i;
    for (i = 0; i < m->ncslot; i++)
        if (m->cslot[i].kind == X_INPUT) B[i] = (void *)(uintptr_t)in[m->cslot[i].idx];
    for (i = 0; i < m->nck; i++) {
        const x_ck *k = &m->ck[i];
        if (k->zero >= 0) memset(B[k->zero], 0, (size_t)k->zbytes);
        if (k->serial) k->fn(B, 0, k->tasks);
        else x_pfor(N->pool, k->fn, B, k->tasks);
    }
    for (i = 0; i < m->nout; i++) memcpy(out[i], B[m->cout[i]], m->out[i].bytes);
    return 0;
}

/* ---- on the GPU: NVIDIA's driver library, found at run time ---- */
static int x_cufail(nwcx_net *N, const char *what, int e)
{
    return x_fail(N, "%s: the driver's error %d%s", what, e, e == 2 ? " (out of memory)" : e == 209 || e == 300 ? " (no code for this GPU)" : e == 700 || e == 716 || e == 719 ? " (a kernel faulted)" : "");
}
#define X_CK(what, call) do { const int e_ = (call); if (e_) return x_cufail(N, what, e_); } while (0)
static int x_driver(nwcx_net *N)
{
#ifdef _WIN32
    N->lib = (void *)LoadLibraryExA("nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!N->lib) return x_fail(N, "no NVIDIA driver (nvcuda.dll)");
#define X(f, name, args) *(FARPROC *)(void *)&N->cu.f = GetProcAddress((HMODULE)N->lib, name); if (!N->cu.f) return x_fail(N, "the NVIDIA driver is too old: no %s", name);
#else
    N->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!N->lib) return x_fail(N, "no NVIDIA driver (libcuda.so.1)");
#define X(f, name, args) *(void **)(void *)&N->cu.f = dlsym(N->lib, name); if (!N->cu.f) return x_fail(N, "the NVIDIA driver is too old: no %s", name);
#endif
    X_CU(X)
#undef X
    X_CK("starting the driver", N->cu.Init(0));
    return 0;
}
/* the set for compute capability sm: its own machine code, else the PTX (text the driver compiles) made for the latest GPU before it */
static const x_gset *x_pick(const x_model *m, int sm)
{
    const x_gset *best = NULL;
    int i;
    for (i = 0; i < m->ngset; i++)
        if (m->gset[i].sm == sm && !m->gset[i].text) return &m->gset[i];
    for (i = 0; i < m->ngset; i++)
        if (m->gset[i].text && (m->gset[i].text == 2 ? m->gset[i].sm == sm : m->gset[i].sm <= sm) && (!best || m->gset[i].sm > best->sm)) best = &m->gset[i];
    return best;
}
static int x_open_gpu(nwcx_net *N, int want)
{
    const x_model *m = N->m;
    const x_gset *G = NULL;
    const x_gprog *g;
    unsigned char *code;
    uint64_t parb = 0, fixat;
    char nm[100] = "";
    int n = 0, i, k, sm = 0, drv = 0, r = 0;
    if (!m->ngset) return x_fail(N, "this file has no GPU kernels");
    if (x_driver(N)) return -1;
    N->cu.DriverGetVersion(&drv);
    X_CK("counting the GPUs", N->cu.DeviceGetCount(&n));
    if (!n || want >= n) return x_fail(N, want > 0 ? "no GPU %d" : "no NVIDIA GPU", want);
    for (i = want >= 0 ? want : 0; i < (want >= 0 ? want + 1 : n) && !G; i++) {
        int a = 0, b = 0;
        X_CK("asking for a GPU", N->cu.DeviceGet(&N->cudev, i));
        N->cu.DeviceGetAttribute(&a, 75, N->cudev), N->cu.DeviceGetAttribute(&b, 76, N->cudev);
        sm = a * 10 + b;
        N->cu.DeviceGetName(nm, (int)sizeof nm - 1, N->cudev);
        G = x_pick(m, sm);
    }
    if (!G) return x_fail(N, "no kernels in this file for %s (compute capability %d.%d)", nm, sm / 10, sm % 10);
    N->gp = g = G->p;
    X_CK("opening the GPU", N->cu.PrimaryCtxRetain(&N->ctx, N->cudev));
    N->ctxheld = 1;
    X_CK("opening the GPU", N->cu.CtxPush(N->ctx));
    N->mod = (void **)calloc((size_t)g->nname + 1, sizeof *N->mod), N->fn = (void **)calloc((size_t)g->nname + 1, sizeof *N->fn);
    N->D = (x_dptr *)calloc((size_t)g->nslot + 1, sizeof *N->D);
    code = (unsigned char *)malloc((size_t)G->bytes + 1);
    if (!N->mod || !N->fn || !N->D || !code) r = x_fail(N, "out of memory");
    if (!r && x_decode(G->data, G->bytes, code)) r = x_fail(N, "the kernels in this file are damaged");
    for (i = 0; !r && i < G->nimg; i++) {
        const x_img *q = &G->img[i];
        char log[2000] = "";
        int opt[2] = {5, 6}, e;                          /* the error log and its size */
        void *val[2];
        val[0] = log, val[1] = (void *)(size_t)sizeof log;
        e = N->cu.ModuleLoadDataEx(&N->mod[q->fn], code + q->off, q->ptx ? 2u : 0u, q->ptx ? opt : NULL, q->ptx ? val : NULL);
        if (e) {
            r = x_cufail(N, "loading a kernel", e);
            if (log[0]) snprintf(N->err + strlen(N->err), sizeof N->err - strlen(N->err), ": %.300s", log);
        } else if ((e = N->cu.ModuleGetFunction(&N->fn[q->fn], N->mod[q->fn], g->name[q->fn])) != 0) r = x_cufail(N, "finding a kernel", e);
    }
    free(code);
    if (r) return -1;
    /* one block: the arena, the parameters, the fixed inputs */
    for (i = 0; i < m->npar; i++) parb += x_up(m->par[i].numel * x_tsize(m->par[i].type), 256);
    fixat = x_up(g->arena, 256) + parb;
    {
        const uint64_t all = fixat + m->fixbytes + 256;
        const int e = N->cu.MemAlloc(&N->dmem, (size_t)all);
        if (e) return x_fail(N, "%s: no room for the net's %llu MB (the driver's error %d)", nm, (unsigned long long)(all >> 20) + 1, e);
    }
    {
        uint64_t at = x_up(g->arena, 256);
        x_dptr *pd = (x_dptr *)calloc((size_t)m->npar + 1, sizeof *pd);
        if (!pd) return x_fail(N, "out of memory");
        for (i = 0; !r && i < m->npar; i++) {
            const uint64_t b = m->par[i].numel * x_tsize(m->par[i].type);
            pd[i] = N->dmem + at, at += x_up(b, 256);
            if (b && (r = N->cu.HtoD(pd[i], N->par[i], (size_t)b)) != 0) x_cufail(N, "sending the weights", r);
        }
        for (i = 0; i < g->nslot; i++) {
            const x_slot *s = &g->slot[i];
            N->D[i] = s->kind == X_PARAM ? pd[s->idx] : s->kind == X_FIXED ? N->dmem + fixat + m->fix[s->idx].off : N->dmem + s->off;
        }
        free(pd);
        if (r) return -1;
        if (m->fixbytes) X_CK("sending the fixed inputs", N->cu.HtoD(N->dmem + fixat, N->fix, (size_t)m->fixbytes));
    }
    X_CK("making a stream", N->cu.StreamCreate(&N->stream, 0));
    /* every launch's arguments: the addresses of its buffers, then its numbers */
    for (i = 0, k = 0; i < g->ngk; i++) k += g->gk[i].na + g->gk[i].nv;
    if (!(N->pack = (void **)malloc(((size_t)k + 1) * sizeof *N->pack))) return x_fail(N, "out of memory");
    for (i = 0, k = 0; i < g->ngk; i++) {
        const x_gk *q = &g->gk[i];
        int a, have = 0;
        if (q->fn < 0) continue;
        for (a = 0; a < q->na; a++) N->pack[k++] = &N->D[g->args[q->a + a]];
        for (a = 0; a < q->nv; a++) N->pack[k++] = (void *)(uintptr_t)&g->vals[q->v + a];
        if (q->shm && !N->cu.FuncGetAttribute(&have, 8, N->fn[q->fn]) && (unsigned)have < q->shm) N->cu.FuncSetAttribute(N->fn[q->fn], 8, (int)q->shm);
    }
    snprintf(N->dev, sizeof N->dev, "%s (compute capability %d.%d, driver for CUDA %d.%d), %s sm_%d%s", nm, sm / 10, sm % 10, drv / 1000, drv / 10 % 100,
             G->text ? "PTX for" : "machine code for", G->sm, G->text ? ", compiled by the driver" : "");
    N->gpu = 1;
    return 0;
}
static int x_enqueue(nwcx_net *N)
{
    const x_gprog *g = N->gp;
    int i, k = 0;
    for (i = 0; i < g->ngk; i++) {
        const x_gk *q = &g->gk[i];
        int e;
        if (q->fn < 0) e = N->cu.MemsetD8Async(N->D[q->a], 0, (size_t)q->zbytes, N->stream);
        else {
            e = N->cu.LaunchKernel(N->fn[q->fn], q->g[0], q->g[1], q->g[2], q->b[0], q->b[1], q->b[2], q->shm, N->stream, N->pack + k, NULL);
            k += q->na + q->nv;
        }
        if (e) return x_cufail(N, q->fn < 0 ? "clearing a buffer" : g->name[q->fn], e);
    }
    return 0;
}
static int x_run_gpu(nwcx_net *N, const void *const *in, void *const *out)
{
    const x_model *m = N->m;
    const x_gprog *p = N->gp;
    int i;
    for (i = 0; i < p->nslot; i++)
        if (p->slot[i].kind == X_INPUT) {
            const int t = p->slot[i].idx;
            X_CK("sending an input", N->cu.HtoD(N->D[i], in[t], m->in[t].bytes));
        }
    /* (-DNWCX_NO_GRAPH: each run's launches one by one) */
    if (N->gexec) X_CK("starting the net", N->cu.GraphLaunch(N->gexec, N->stream));
    else if (N->runs == 1 && X_GRAPH) {              /* the second run: the launches recorded as one graph, replayed from now on */
        void *g = NULL;
        X_CK("recording the net", N->cu.StreamBeginCapture(N->stream, 0));
        if (x_enqueue(N)) {
            N->cu.StreamEndCapture(N->stream, &g);
            return -1;
        }
        X_CK("recording the net", N->cu.StreamEndCapture(N->stream, &g));
        i = N->cu.GraphInstantiate(&N->gexec, g, 0);
        N->cu.GraphDestroy(g);
        if (i) return N->gexec = NULL, x_cufail(N, "recording the net", i);
        X_CK("starting the net", N->cu.GraphLaunch(N->gexec, N->stream));
    } else if (x_enqueue(N)) return -1;
    X_CK("running the net", N->cu.StreamSynchronize(N->stream));
    for (i = 0; i < m->nout; i++) X_CK("fetching an output", N->cu.DtoH(out[i], N->D[p->out[i]], m->out[i].bytes));
    N->runs++;
    return 0;
}
static void x_close_gpu(nwcx_net *N)
{
    int i;
    if (N->ctxheld) {
        void *c;
        const int pushed = !N->cu.CtxPush(N->ctx);
        if (N->stream) N->cu.StreamSynchronize(N->stream);
        if (N->gexec) N->cu.GraphExecDestroy(N->gexec);
        for (i = 0; N->mod && i < N->gp->nname; i++)
            if (N->mod[i]) N->cu.ModuleUnload(N->mod[i]);
        if (N->stream) N->cu.StreamDestroy(N->stream);
        if (N->dmem) N->cu.MemFree(N->dmem);
        if (pushed) N->cu.CtxPop(&c);
        N->cu.PrimaryCtxRelease(N->cudev);
    }
    free(N->mod), free(N->fn), free(N->D), free(N->pack);
    N->mod = N->fn = N->pack = NULL, N->D = NULL, N->ctxheld = 0, N->dmem = 0, N->stream = N->gexec = NULL;
    if (N->lib) {
#ifdef _WIN32
        FreeLibrary((HMODULE)N->lib);
#else
        dlclose(N->lib);
#endif
    }
    N->lib = NULL;
}

/* ---- the interface ---- */
int nwcx_inputs(const nwcx_tensor **t)
{
    if (t) *t = x_the_model()->in;
    return x_the_model()->nin;
}
int nwcx_outputs(const nwcx_tensor **t)
{
    if (t) *t = x_the_model()->out;
    return x_the_model()->nout;
}
void *nwcx_alloc(nwcx_net *N, size_t bytes)
{
    void *p = NULL, *c;
    if (!N->gpu) return malloc(bytes ? bytes : 1);
    if (N->cu.CtxPush(N->ctx)) return NULL;
    if (N->cu.MemHostAlloc(&p, bytes ? bytes : 1, 0)) p = NULL;
    N->cu.CtxPop(&c);
    return p;
}
void nwcx_free(nwcx_net *N, void *p)
{
    void *c;
    if (!p) return;
    if (!N->gpu) { free(p); return; }
    if (N->cu.CtxPush(N->ctx)) return;
    N->cu.MemFreeHost(p);
    N->cu.CtxPop(&c);
}
const char *nwcx_error(const nwcx_net *N) { return N->err; }
const char *nwcx_device(const nwcx_net *N) { return N->dev; }
void nwcx_close(nwcx_net *N)
{
    int i;
    if (!N) return;
    x_close_gpu(N);
    x_pool_close(N->pool);
    for (i = 0; N->own && i < N->m->npar; i++) free(N->own[i]);
#ifdef _WIN32
    if (N->map) UnmapViewOfFile(N->map);
    if (N->mmap) CloseHandle(N->mmap);
    if (N->mfile) CloseHandle(N->mfile);
#else
    if (N->map) munmap(N->map, N->mapn);
#endif
    free(N->own), free(N->par), free(N->wmem), free(N->fix), free(N->arena0), free(N->turn), free(N->B), free(N);
}
nwcx_net *nwcx_open(const char *weights, const char *device, char *err, size_t n)
{
    nwcx_net *N = (nwcx_net *)calloc(1, sizeof *N);
    int r = 0, idx = -1, kind = 0;                       /* 0 auto, 1 gpu, 2 cpu */
    if (err && n) err[0] = 0;
    if (!N) {
        if (err && n) snprintf(err, n, "out of memory");
        return NULL;
    }
    N->m = x_the_model();
    if (device && strcmp(device, "auto")) {
        const char *c = strchr(device, ':');
        char *e = NULL;
        kind = !strncmp(device, "gpu", 3) ? 1 : !strncmp(device, "cpu", 3) ? 2 : 0;
        if (c) idx = (int)strtol(c + 1, &e, 10);
        if (!kind || (device[3] && device[3] != ':') || (c && (e == c + 1 || *e || idx < 0))) r = x_fail(N, "device '%s': auto, gpu, gpu:N, cpu or cpu:N", device);
    }
    if (!r && N->m->fixbytes) {
        if (!(N->fix = (char *)malloc((size_t)N->m->fixbytes))) r = x_fail(N, "out of memory");
        else if (x_decode(N->m->fixdata, N->m->fixbytes, (unsigned char *)N->fix)) r = x_fail(N, "the fixed inputs in this file are damaged");
    }
    if (!r) r = x_weights(N, weights);
    if (!r && kind != 2) {
        void *c;
        r = x_open_gpu(N, idx);
        if (N->ctxheld) N->cu.CtxPop(&c);
        if (r && !kind && N->m->ck) {                     /* (auto: the CPU when there is no GPU for it, and the reason said) */
            char why[300];
            snprintf(why, sizeof why, "%.299s", N->err);
            x_close_gpu(N);
            N->err[0] = 0;
            r = x_open_cpu(N, 0);
            if (!r) snprintf(N->dev + strlen(N->dev), sizeof N->dev - strlen(N->dev), " (%.120s)", why);
        }
    } else if (!r) r = x_open_cpu(N, idx);
    if (r) {
        if (err && n) snprintf(err, n, "%s", N->err);
        nwcx_close(N);
        return NULL;
    }
    return N;
}
int nwcx_run(nwcx_net *N, const void *const *in, void *const *out)
{
    void *c;
    int r;
    N->err[0] = 0;
    if (!N->gpu) return x_run_cpu(N, in, out);
    if ((r = N->cu.CtxPush(N->ctx)) != 0) return x_cufail(N, "taking the GPU", r);
    r = x_run_gpu(N, in, out);
    N->cu.CtxPop(&c);
    return r;
}

/*@KERNELS@*/

/*@TABLES@*/

/* ---- the program ---- */
#ifndef NWCX_NO_MAIN
static int x_usage(const char *me)
{
    const nwcx_tensor *t;
    int n, i, o, d;
    fprintf(stderr, "usage: %s run [--weights file.safetensors] [--device auto|gpu|gpu:N|cpu|cpu:N] --in name=file .. --out name=file .. [--bench n]\n"
                    "files are raw arrays, row-major, of these types and shapes:\n", me);
    for (o = 0; o < 2; o++) {
        n = o ? nwcx_outputs(&t) : nwcx_inputs(&t);
        for (i = 0; i < n; i++) {
            fprintf(stderr, "  %s %s: %s", o ? "out" : "in ", t[i].name, t[i].type == NWCX_F32 ? "float32" : t[i].type == NWCX_I32 ? "int32" : "uint8");
            for (d = 0; d < t[i].rank; d++) fprintf(stderr, "%s%lld", d ? " x " : " ", (long long)t[i].shape[d]);
            fprintf(stderr, "\n");
        }
    }
    return 2;
}
static const char *x_arg(char **v, int n, const char *name)
{
    const size_t l = strlen(name);
    int i;
    for (i = 0; i < n; i++)
        if (!strncmp(v[i], name, l) && v[i][l] == '=') return v[i] + l + 1;
    return NULL;
}
int main(int argc, char **argv)
{
    const nwcx_tensor *it, *ot;
    const int ni = nwcx_inputs(&it), no = nwcx_outputs(&ot);
    const char *weights = NULL, *device = NULL;
    char err[600], **iv = (char **)calloc((size_t)argc + 1, sizeof *iv), **ov = (char **)calloc((size_t)argc + 1, sizeof *ov);
    void **in = (void **)calloc((size_t)ni + 1, sizeof *in), **out = (void **)calloc((size_t)no + 1, sizeof *out);
    int i, k, niv = 0, nov = 0, bench = 0, rc = 1;
    double t0, t1;
    nwcx_net *N = NULL;
    if (!iv || !ov || !in || !out) return 1;
    if (argc < 2 || strcmp(argv[1], "run")) return x_usage(argv[0]);
    for (i = 2; i < argc; i++) {
        if (i + 1 >= argc) return x_usage(argv[0]);
        if (!strcmp(argv[i], "--in")) iv[niv++] = argv[++i];
        else if (!strcmp(argv[i], "--out")) ov[nov++] = argv[++i];
        else if (!strcmp(argv[i], "--weights")) weights = argv[++i];
        else if (!strcmp(argv[i], "--device")) device = argv[++i];
        else if (!strcmp(argv[i], "--bench")) bench = atoi(argv[++i]);
        else return x_usage(argv[0]);
    }
    for (k = 0; k < niv + nov; k++) {                    /* a name that is none of the net's */
        const char *a = k < niv ? iv[k] : ov[k - niv];
        int known = 0;
        for (i = 0; i < (k < niv ? ni : no); i++) {
            const char *nm = k < niv ? it[i].name : ot[i].name;
            known |= !strncmp(a, nm, strlen(nm)) && a[strlen(nm)] == '=';
        }
        if (!known) return fprintf(stderr, "the net has no such %s: %s\n", k < niv ? "input" : "output", a), x_usage(argv[0]);
    }
    for (i = 0; i < ni; i++) {
        const char *f = x_arg(iv, niv, it[i].name);
        FILE *h;
        size_t got;
        if (!f) return fprintf(stderr, "input '%s': no file (--in %s=file)\n", it[i].name, it[i].name), 2;
        if (!(in[i] = malloc(it[i].bytes + 1))) return fprintf(stderr, "out of memory\n"), 1;
        if (!(h = fopen(f, "rb"))) return fprintf(stderr, "cannot read %s\n", f), 1;
        got = fread(in[i], 1, it[i].bytes + 1, h);
        fclose(h);
        if (got != it[i].bytes) return fprintf(stderr, "%s: %s bytes than the %llu of input '%s'\n", f, got > it[i].bytes ? "more" : "fewer", (unsigned long long)it[i].bytes, it[i].name), 1;
    }
    t0 = x_now();
    N = nwcx_open(weights, device, err, sizeof err);
    if (!N) return fprintf(stderr, "%s\n", err), 1;
    t1 = x_now();
    fprintf(stderr, "on %s: ready in %.3f s\n", nwcx_device(N), t1 - t0);
    for (i = 0; i < ni; i++) {                           /* (the inputs into the device's kind of memory) */
        void *p = nwcx_alloc(N, it[i].bytes);
        if (!p) return fprintf(stderr, "out of memory\n"), 1;
        memcpy(p, in[i], it[i].bytes), free(in[i]), in[i] = p;
    }
    for (i = 0; i < no; i++)
        if (!(out[i] = nwcx_alloc(N, ot[i].bytes))) return fprintf(stderr, "out of memory\n"), 1;
    t1 = x_now();
    if (nwcx_run(N, (const void *const *)in, out)) goto fail;
    fprintf(stderr, "first run %.3f ms\n", 1e3 * (x_now() - t1));
    if (bench > 0) {
        double best = 1e30, sum = 0;
        for (i = 0; i < bench + 2; i++) {                /* (two not counted: the second run records the GPU's graph) */
            t0 = x_now();
            if (nwcx_run(N, (const void *const *)in, out)) goto fail;
            t1 = x_now() - t0;
            if (i >= 2) sum += t1, best = t1 < best ? t1 : best;
        }
        fprintf(stderr, "%d runs: %.3f ms each, the best %.3f ms\n", bench, 1e3 * sum / bench, 1e3 * best);
    }
    rc = 0;
    for (i = 0; i < no; i++) {
        const char *f = x_arg(ov, nov, ot[i].name);
        FILE *h;
        if (!f) continue;
        h = fopen(f, "wb");
        if (!h || fwrite(out[i], 1, ot[i].bytes, h) != ot[i].bytes) rc = 1, fprintf(stderr, "cannot write %s\n", f);
        if (h && fclose(h)) rc = 1, fprintf(stderr, "cannot write %s\n", f);
    }
    if (0) {
fail:
        fprintf(stderr, "%s\n", nwcx_error(N));
    }
    for (i = 0; i < ni; i++) nwcx_free(N, in[i]);
    for (i = 0; i < no; i++) nwcx_free(N, out[i]);
    nwcx_close(N);
    free(in), free(out), free(iv), free(ov);
    return rc;
}
#endif
#endif
