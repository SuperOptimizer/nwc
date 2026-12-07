/* The runtime of compiled programs: a cache from graph key to program, buffer binding, running the kernels on the CPU
   pool or the GPU, and the copies of parameters each backend keeps. NWC_BACKEND=ref|cpu|gpu picks the backend
   (default cpu). */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <mcuda.h>
#include "jit.h"

int nwc_kslots(const jprog *p, const kern *k, int *s);
int nwc_c_split(const kern *k);

/* generated CPU kernels take their math from this program through a table (emit.c) */
#include <math.h>
struct nwc_libm { float (*expf)(float), (*logf)(float), (*sqrtf)(float), (*tanhf)(float), (*sinf)(float), (*cosf)(float),
    (*floorf)(float), (*truncf)(float), (*rintf)(float); };
static const struct nwc_libm libm = {expf, logf, sqrtf, tanhf, sinf, cosf, floorf, truncf, rintf};

static int backend = -1;
static jprog **tab;
static size_t tabcap, tabn;
static nwc_jit_stats stats;

int nwc_backend(void)
{
    if (backend < 0) {
        const char *e = getenv("NWC_BACKEND");
        backend = !e || !strcmp(e, "cpu") ? BK_CPU : !strcmp(e, "gpu") ? BK_GPU : !strcmp(e, "ref") ? BK_REF : -1;
        if (backend < 0) nwc_fail("NWC_BACKEND=%s: ref, cpu or gpu", e);
    }
    return backend;
}
void nwc_set_backend(int b) { backend = b; }
nwc_jit_stats nwc_jit_get_stats(void) { return stats; }

static void ck(cudaError_t e, const char *what)
{
    if (e) nwc_fail("%s: CUDA error %d (%s)", what, (int)e, cudaGetErrorString(e));
}

/* ---- parameters: a double value for the reference, a float copy per backend ---- */
static size_t pbytes(const nt_node *p) { return (size_t)nwc_numel(p) * sizeof(float); }

static float *host_copy(nt_node *p)
{
    const int64_t n = nwc_numel(p);
    if (!p->hbuf && !(p->hbuf = malloc(pbytes(p) ? pbytes(p) : 4))) nwc_fail("out of memory");
    if (!(p->fresh & NWC_F_H)) {
        if (p->fresh & NWC_F_D) ck(cudaMemcpy(p->hbuf, p->dbuf, pbytes(p), cudaMemcpyDeviceToHost), "parameter download");
        else for (int64_t i = 0; i < n; i++) p->hbuf[i] = (float)p->val[i];
        p->fresh |= NWC_F_H;
    }
    return p->hbuf;
}
static void *dev_copy(nt_node *p)
{
    if (!p->dbuf) ck(cudaMalloc(&p->dbuf, pbytes(p) ? pbytes(p) : 4), "parameter alloc");
    if (!(p->fresh & NWC_F_D)) {
        ck(cudaMemcpy(p->dbuf, host_copy(p), pbytes(p), cudaMemcpyHostToDevice), "parameter upload");
        p->fresh |= NWC_F_D;
    }
    return p->dbuf;
}
void nwc_sync_val(nt_node *p)
{
    if (p->op != OP_PARAM || p->fresh & NWC_F_VAL || !p->fresh) return;
    const float *h = host_copy(p);
    for (int64_t i = 0, n = nwc_numel(p); i < n; i++) p->val[i] = h[i];
    p->fresh |= NWC_F_VAL;
}
void nwc_param_dirty_val(nt_node *p) { p->fresh = NWC_F_VAL; }

void nwc_jit_free_node(nt_node *t)
{
    if (t->op == OP_PARAM) {
        free(t->hbuf);
        if (t->dbuf) cudaFree(t->dbuf);
        t->hbuf = nullptr, t->dbuf = nullptr;
    }
    if (t->xbuf) {
        if (t->xdev) cudaFree(t->xbuf);
        else free(t->xbuf);
        t->xbuf = nullptr;
    }
    free(t->raw), t->raw = nullptr;
}

/* ---- building ---- */
static void build(jprog *p)
{
    if (!p->nk) {   /* only copies: nothing to compile */
        if (p->arena_bytes) {
            if (p->backend == BK_GPU) ck(cudaMalloc(&p->arena, p->arena_bytes), "arena alloc");
            else if (!(p->arena = malloc(p->arena_bytes))) nwc_fail("out of memory");
        }
        return;
    }
    stats.compiles++;
    if (p->backend == BK_CPU) {
        char *src = nwc_emit_c(p);
        char *so = nwc_cc(src, 0);
        free(src);
        p->so = dlopen(so, RTLD_NOW);
        if (!p->so) nwc_fail("dlopen %s: %s", so, dlerror());
        free(so);
        void (*const *tbl)(void *const *, int64_t, int64_t) = dlsym(p->so, "nwc_kernels");
        if (!tbl) nwc_fail("no kernel table in the generated library");
        struct nwc_libm *lm = dlsym(p->so, "nwc_libm");
        if (!lm) nwc_fail("no math table in the generated library");
        *lm = libm;
        p->cfn = malloc((size_t)(p->nk ? p->nk : 1) * sizeof *p->cfn);
        for (int i = 0; i < p->nk; i++) p->cfn[i] = tbl[i];
        if (p->arena_bytes && !(p->arena = malloc(p->arena_bytes))) nwc_fail("out of memory (arena %zu bytes)", p->arena_bytes);
    } else {
        char *src = nwc_emit_cu(p);
        char *path = nwc_cc(src, 1);
        free(src);
        FILE *f = fopen(path, "rb");
        if (!f) nwc_fail("cannot read %s", path);
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        p->ptx = malloc((size_t)n + 1);
        if (!p->ptx || fread(p->ptx, 1, (size_t)n, f) != (size_t)n) nwc_fail("cannot read %s", path);
        p->ptx[n] = 0;
        fclose(f);
        free(path);
        struct __mcuda_module *m = calloc(1, sizeof *m);
        m->ptx = p->ptx, m->name = "nwc";
        p->mod = m;
        if (p->arena_bytes) ck(cudaMalloc(&p->arena, p->arena_bytes), "arena alloc");
    }
}

/* ---- running ---- */
typedef struct { void (*fn)(void *const *, int64_t, int64_t); void *const *B; int64_t inner; } cjob;

static void cpu_slice(void *ctx, int64_t lo, int64_t hi)
{
    const cjob *j = ctx;
    j->fn(j->B, lo, hi);
}

static size_t esize(nt_dtype dt) { return dt == NT_U8 ? 1 : 4; }

static void run_cpu(jprog *p, void **B)
{
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        if (k->kind == K_SCATTER) memset(B[k->out], 0, (size_t)p->slot[k->out].numel * esize(p->slot[k->out].dt));
        int64_t n;
        if (k->kind == K_MX4) n = p->slot[k->out].numel / 32;
        else {
            const int P = nwc_c_split(k);
            n = 1;
            for (int d = 0; d < P; d++) n *= k->shape[d];
        }
        cjob j = {p->cfn[i], B, 0};
        if (k->kind == K_SCATTER) cpu_slice(&j, 0, n);   /* one thread: the additions must not race */
        else nwc_pfor(n, 1, cpu_slice, &j);
    }
}

/* "k<i>", one string per i for the life of the process: mcuda caches a launch by the address of its kernel name (the
   string literal a compiled <<< >>> passes), so a reused buffer would find the previous kernel */
static const char *kname(int i)
{
    static char **names;
    static int n;
    if (i >= n) {
        const int m = i + 64;
        names = realloc(names, (size_t)m * sizeof *names);
        if (!names) nwc_fail("out of memory");
        for (int k = n; k < m; k++) {
            char b[24];
            snprintf(b, sizeof b, "k%d", k);
            names[k] = strdup(b);
        }
        n = m;
    }
    return names[i];
}

static void run_gpu(jprog *p, void **B)
{
    struct __mcuda_module *m = p->mod;
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        if (k->kind == K_SCATTER) ck(cudaMemset(B[k->out], 0, (size_t)p->slot[k->out].numel * esize(p->slot[k->out].dt)), "memset");
        int sl[256];
        const int ns = nwc_kslots(p, k, sl);
        void *args[256];
        for (int s = 0; s < ns; s++) args[s] = &B[sl[s]];
        int64_t work;
        unsigned grid[3] = {1, 1, 1}, block[3] = {256, 1, 1};
        if (k->kind == K_MX4) work = p->slot[k->out].numel / 32;
        else {
            work = 1;
            for (int d = 0; d < k->rank; d++) work *= k->shape[d];
        }
        if (nwc_cu_blockred(k)) grid[0] = (unsigned)(work < 65535 ? work : 65535);
        else {
            const int64_t g = (work + 255) / 256;
            grid[0] = (unsigned)(g < 1 ? 1 : g > 65535 ? 65535 : g);
        }
        const char *name = kname(i);
        const int e = __mcuda_launch(m, name, grid, block, 0, nullptr, args);
        if (e) nwc_fail("launch %s: CUDA error %d (%s)", name, e, cudaGetErrorString((cudaError_t)e));
    }
}

static uint64_t fnv(const char *s)
{
    uint64_t h = 1469598103934665603ull;
    for (; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    return h;
}

static jprog *lookup(const char *key, uint64_t h)
{
    if (!tabcap) return nullptr;
    for (size_t i = h & (tabcap - 1);; i = (i + 1) & (tabcap - 1)) {
        if (!tab[i]) return nullptr;
        if (tab[i]->hash == h && !strcmp(tab[i]->key, key)) return tab[i];
    }
}
static void insert(jprog *p)
{
    if (2 * (tabn + 1) > tabcap) {
        jprog **old = tab;
        const size_t oc = tabcap;
        tabcap = tabcap ? 2 * tabcap : 64;
        tab = calloc(tabcap, sizeof *tab);
        tabn = 0;
        for (size_t i = 0; i < oc; i++)
            if (old[i]) insert(old[i]);
        free(old);
    }
    size_t i = p->hash & (tabcap - 1);
    while (tab[i]) i = (i + 1) & (tabcap - 1);
    tab[i] = p, tabn++;
}

void nwc_jit_reset(void)
{
    for (size_t i = 0; i < tabcap; i++)
        if (tab[i]) {
            jprog *p = tab[i];
            if (p->backend == BK_GPU) {
                if (p->arena) cudaFree(p->arena);
                /* mcuda keeps every module it was shown, and its PTX, for the life of the process (there is no unregister):
                   both are kept, and live on in the module record */
                p->ptx = nullptr;
            } else free(p->arena);
            /* the dlopen'd library stays loaded: a kernel table may be shared by an identical later program */
            nwc_prog_free(p);
        }
    free(tab), tab = nullptr, tabcap = tabn = 0;
}

/* the leaves of the graph in canonical order: what each run binds to the program's leaf slots */
typedef struct { nt_node **v; int n, cap; } nlist;
static int by_id(const void *a, const void *b)
{
    const uint64_t x = (*(nt_node *const *)a)->id, y = (*(nt_node *const *)b)->id;
    return (x > y) - (x < y);
}
static void leaves(int nr, nt_node *const *roots, nlist *L)
{
    nlist all = {0}, st = {0};
    for (int i = 0; i < nr; i++) {
        if (st.n == st.cap) st.v = realloc(st.v, (size_t)(st.cap = st.cap * 2 + 64) * sizeof *st.v);
        if (!roots[i]->lix) roots[i]->lix = -1, st.v[st.n++] = roots[i];
    }
    while (st.n) {
        nt_node *t = st.v[--st.n];
        if (all.n == all.cap) all.v = realloc(all.v, (size_t)(all.cap = all.cap * 2 + 64) * sizeof *all.v);
        all.v[all.n++] = t;
        if (t->op == OP_INPUT || t->op == OP_PARAM || t->xbuf) continue;
        for (int i = 0; i < t->nin; i++)
            if (!t->in[i]->lix) {
                if (st.n + 1 >= st.cap) st.v = realloc(st.v, (size_t)(st.cap = st.cap * 2 + 64) * sizeof *st.v);
                t->in[i]->lix = -1, st.v[st.n++] = t->in[i];
            }
    }
    qsort(all.v, (size_t)all.n, sizeof *all.v, by_id);
    L->n = 0;
    for (int i = 0; i < all.n; i++) {
        nt_node *t = all.v[i];
        t->lix = 0;
        if (t->op == OP_INPUT || t->op == OP_PARAM || t->xbuf) {
            if (L->n == L->cap) L->v = realloc(L->v, (size_t)(L->cap = L->cap * 2 + 64) * sizeof *L->v);
            L->v[L->n++] = t;
        }
    }
    free(all.v), free(st.v);
}

static void to_float(const void *src, nt_dtype dt, int64_t n, float *dst)
{
    for (int64_t i = 0; i < n; i++)
        dst[i] = dt == NT_F32 ? ((const float *)src)[i] : dt == NT_I32 ? (float)((const int32_t *)src)[i] : (float)((const uint8_t *)src)[i];
}

void nwc_jit_run(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, float *const *dst)
{
    const int bk = nwc_backend();
    char *key = nwc_graph_key(nr, roots, kinds, targets, bk);
    const uint64_t h = fnv(key);
    jprog *p = lookup(key, h);
    if (!p) {
        p = nwc_lower(nr, roots, kinds, targets, bk, key);
        p->hash = h;
        build(p);
        insert(p);
        stats.programs++;
    }
    free(key);
    stats.runs++;
    /* bind */
    nlist L = {0};
    leaves(nr, roots, &L);
    void **B = calloc((size_t)p->nslot, sizeof *B);
    int li = 0;
    for (int s = 0; s < p->nslot; s++) {
        jslot *q = &p->slot[s];
        if (q->kind == SB_TEMP) { B[s] = (char *)p->arena + q->off; continue; }
        if (li >= L.n) nwc_fail("jit: the graph has fewer leaves than its program");
        nt_node *t = L.v[li++];
        if (q->kind == SB_PARAM) B[s] = bk == BK_GPU ? dev_copy(t) : (void *)host_copy(t);
        else if (q->kind == SB_EXT) {
            if (t->xdev != (bk == BK_GPU)) nwc_fail("jit: a tensor realised on another backend");
            B[s] = t->xbuf;
        } else if (bk == BK_GPU) {
            B[s] = (char *)p->arena + q->off;
            ck(cudaMemcpy(B[s], t->raw, (size_t)q->numel * esize(q->dt), cudaMemcpyHostToDevice), "input upload");
        } else B[s] = t->raw;
    }
    free(L.v);
    if (bk == BK_GPU) run_gpu(p, B), ck(cudaDeviceSynchronize(), "kernels");
    else run_cpu(p, B);
    /* outputs and reads first (they may read parameters the assignments change), then the assignments */
    for (int i = 0; i < nr; i++) {
        const jroot *r = &p->root[i];
        const jslot *q = &p->slot[r->slot];
        const size_t bytes = (size_t)q->numel * esize(q->dt);
        if (r->kind == 0) {
            if (bk == BK_GPU) {
                void *h = malloc(bytes ? bytes : 1);
                ck(cudaMemcpy(h, B[r->slot], bytes, cudaMemcpyDeviceToHost), "output download");
                to_float(h, q->dt, q->numel, dst[i]);
                free(h);
            } else to_float(B[r->slot], q->dt, q->numel, dst[i]);
        } else if (r->kind == 2) {
            nt_node *t = roots[i];
            if (t->xbuf) continue;
            if (bk == BK_GPU) {
                ck(cudaMalloc(&t->xbuf, bytes ? bytes : 1), "read alloc");
                ck(cudaMemcpy(t->xbuf, B[r->slot], bytes, cudaMemcpyDeviceToDevice), "read copy");
                t->xdev = 1;
            } else {
                t->xbuf = malloc(bytes ? bytes : 1);
                memcpy(t->xbuf, B[r->slot], bytes);
                t->xdev = 0;
            }
        }
    }
    for (int i = 0; i < nr; i++) {
        const jroot *r = &p->root[i];
        if (r->kind != 1) continue;
        nt_node *t = targets[i];
        void *dstp = bk == BK_GPU ? dev_copy(t) : (void *)host_copy(t);
        if (dstp != B[r->slot]) {
            if (bk == BK_GPU) ck(cudaMemcpy(dstp, B[r->slot], pbytes(t), cudaMemcpyDeviceToDevice), "assign");
            else memcpy(dstp, B[r->slot], pbytes(t));
        }
        t->fresh = bk == BK_GPU ? NWC_F_D : NWC_F_H;
    }
    free(B);
}
