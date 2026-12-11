/* The memory planner (after lowering): buffer offsets in the arena from their live ranges, and, when the step does not fit
   the memory budget (nt_set_vram / NWC_VRAM, minus the parameters), live ranges split by recomputation (activation
   checkpointing: the buffer's kernel runs again just before its first use after the gap) or by a round trip to host memory
   (copied out after its last use before the gap, back in before the first after), chosen greedily by the memory they save at
   the peak per second they cost (roofline estimates: kernel time against PCIe copies).

   Time: kernel i runs at T(i) = 1000 i + 500; what is inserted before kernel i (recomputations, uploads) runs in
   (1000 i, 1000 i + 500), what is inserted after it (downloads) at 1000 i + 501. A buffer lives from its first to its last
   use, inclusive; the GPU's inputs (uploaded before the step) from the start, outputs to the end. */
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "jit.h"

static int64_t vram_set = -1;
void nt_set_vram(int64_t bytes) { vram_set = bytes; }
int nwc_plan_nobudget;   /* tile.c: estimating a program's size, no budget */
static nt_mem_info last;
nt_mem_info nt_mem_last(void) { return last; }

int64_t nwc_parse_bytes(const char *s)
{
    if (!s || !*s) return 0;
    char *e;
    double v = strtod(s, &e);
    switch (*e) {
    case 'k': case 'K': v *= 1024; break;
    case 'm': case 'M': v *= 1024.0 * 1024; break;
    case 'g': case 'G': v *= 1024.0 * 1024 * 1024; break;
    default: break;
    }
    return (int64_t)v;
}
/* the budget for a step's device memory (arena and parameters) the program set (nt_set_vram, NWC_VRAM), 0: none */
static int vram_is_set(void) { return vram_set >= 0 || getenv("NWC_VRAM"); }
int64_t nwc_vram_set_bytes(void)
{
    if (vram_set >= 0) return vram_set;
    return nwc_parse_bytes(getenv("NWC_VRAM"));
}
/* the persistent tensors' bytes already on the device (in cudaMemGetInfo's used memory) */
static int64_t persist_dev_bytes(void)
{
    int64_t b = 0;
    for (nt_node *p = nwc_persist_head(); p; p = p->pnext)
        if (p->dbuf) b += (nwc_numel(p) * 4 + 255) & ~(int64_t)255;
    return b;
}
/* the GPU's budget when none is set: what the device has free now (other programs' arenas and other processes already
   out), plus the parameters already there (the budget counts them), less a reserve for what is not in the plan
   (NWC_VRAM_RESERVE, default max(512 MB, 4% of the device): the context's growth, modules, the step's graph, reads kept on
   the device, the tuner's scratch) */
int64_t nwc_vram_free_test = -1;
static int64_t vram_auto(void)
{
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) || !tot) return 0;
    if (nwc_vram_free_test >= 0) fr = (size_t)nwc_vram_free_test;
    const char *e = getenv("NWC_VRAM_RESERVE");
    const int64_t res = e ? nwc_parse_bytes(e) : (int64_t)fmax(512e6, 0.04 * (double)tot);
    const int64_t b = (int64_t)fr + persist_dev_bytes() - res;
    return b > 1 ? b : 1;
}
/* the planner's budget: the one set, else on the GPU vram_auto's */
int64_t nwc_vram_budget(void) { return vram_is_set() ? nwc_vram_set_bytes() : nwc_backend() == BK_GPU ? vram_auto() : 0; }
int64_t nwc_persist_bytes(void)
{
    int64_t b = 0;
    for (nt_node *p = nwc_persist_head(); p; p = p->pnext) b += (nwc_numel(p) * 4 + 255) & ~(int64_t)255;
    return b;
}

enum { PL_SCORE = 64, PL_TOP = 8 };   /* candidates scored an iteration (the largest), best kept */
static size_t al(size_t b) { return (b + 255) & ~(size_t)255; }
static double T(int i) { return 1000.0 * i + 500; }

typedef struct {
    double s0, e0, s1, e1;
    int mode;     /* 0, PM_RE (recomputed), PM_OFF (host round trip) */
    int cut, lastb;
} sv;
enum { PM_RE = 1, PM_OFF = 2 };

typedef struct {
    jprog *p;
    int ns, nk;
    char *inarena;        /* slot in the arena */
    char *pinned;         /* slot lives the whole step (integers, indices: never share memory) */
    size_t *bytes;
    int *writer;          /* the single kernel writing it, -1 */
    int **use, *nuse;     /* kernels touching it, ascending */
    int **in, *nin;       /* the writer's other slots */
    char *cand;
    double *kt;           /* estimated kernel seconds */
    double bw_pcie;
} pctx;

static int cmpi(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

/* make sure some version of slot s holds its value for a kernel reading it at time t: live through t, or (a second version
   not yet made) recomputed / uploaded just before it, at t - 1. (Required only until t - 1, an input lost its live range at
   its consumer's own time: the full winding net's training packed a recompute's output over the packed weights of the conv
   recomputing it, read at that time) */
static void require(const pctx *c, sv *v, int s, double t, int depth)
{
    if (!c->inarena[s] || c->pinned[s] || depth > 64) return;
    sv *q = &v[s];
    if (t >= q->s0 && t <= q->e0) return;
    /* (live from s1 means made at s1: a reader at s1 itself, a recompute's copy at the same T(cut) - 100, ran before it - the
       ops' order at one time puts kernels and copies before uploads, and copies by slot. The full winding net's mx4 training at
       192^3 on 16 GB read an offloaded f32 tensor one kernel before its upload, random host bytes: NaN from step 1) */
    if (q->mode && t > q->s1 && t <= q->e1) return;
    if (q->mode && t - 1 < q->s1 && t - 1 > q->e0) {
        q->s1 = t - 1;
        if (q->mode == PM_RE)
            for (int j = 0; j < c->nin[s]; j++) require(c, v, c->in[s][j], q->s1, depth + 1);
        return;
    }
    if (q->mode) {
        if (t > q->e1) q->e1 = t;
    } else if (t > q->e0) q->e0 = t;
}

/* a recomputed slot's writer's split-K partials (a GEMM's k->part) in the arena, else -1: the recompute sums through partials
   of its own, live at its time (rewrite), in the order the writer did. Recomputed without them (atomic adds into its output)
   it summed in another order: not the same bits. The full winding net's training at 192^3 on 16 GB recomputed a split-K GEMM's
   output whose max an argmax gradient compares against (x == max, counted): rows matched none, 0 / 0, NaN gradients from step
   0 and f32's loss NaN from step 1. (Other writers' partials: a conv's hold its fused statistics too, which the recompute
   leaves out; without partials its recompute gives the same bits, checked over winding's 405) */
static int re_part(const pctx *c, const sv *v, int s)
{
    if (v[s].mode != PM_RE) return -1;
    const kern *w = &c->p->k[c->writer[s]];
    return w->kind == K_GEMM && w->part && c->inarena[w->part - 1] ? w->part - 1 : -1;
}

typedef struct { double t; int64_t d; } ev;
static int cmpev(const void *a, const void *b)
{
    const ev *x = a, *y = b;
    if (x->t != y->t) return x->t < y->t ? -1 : 1;
    return (y->d > 0) - (x->d > 0);   /* additions first: inclusive ends overlap */
}
/* peak bytes live (at time *tpk), and the excess over target integrated over time (normalised) */
static double peak(const pctx *c, const sv *v, double target, double *excess, ev *E, double *tpk)
{
    int n = 0;
    for (int s = 0; s < c->ns; s++) {
        if (!c->inarena[s]) continue;
        E[n++] = (ev){v[s].s0, (int64_t)c->bytes[s]}, E[n++] = (ev){v[s].e0 + 1e-6, -(int64_t)c->bytes[s]};
        if (v[s].mode) E[n++] = (ev){v[s].s1, (int64_t)c->bytes[s]}, E[n++] = (ev){v[s].e1 + 1e-6, -(int64_t)c->bytes[s]};
        const int ps = re_part(c, v, s);
        if (ps >= 0) E[n++] = (ev){v[s].s1, (int64_t)c->bytes[ps]}, E[n++] = (ev){v[s].s1 + 1e-6, -(int64_t)c->bytes[ps]};
    }
    qsort(E, (size_t)n, sizeof *E, cmpev);
    double cur = 0, pk = 0, ex = 0;
    for (int i = 0; i < n; i++) {
        if (i && cur > target) ex += (cur - target) * (E[i].t - E[i - 1].t);
        cur += (double)E[i].d;
        if (cur > pk) {
            pk = cur;
            if (tpk) *tpk = E[i].t;
        }
    }
    if (excess) *excess = ex / (1000.0 * (c->nk + 1));
    return pk;
}

static void apply(const pctx *c, sv *v, int s, int mode)
{
    sv *q = &v[s];
    q->mode = mode;
    q->e1 = q->e0;
    q->e0 = T(q->lastb);
    q->s1 = T(q->cut) - 100;
    /* every recomputation's inputs at its time (this one's, and those an earlier one needed of s) */
    for (int pass = 0; pass < 3; pass++)
        for (int r = 0; r < c->ns; r++)
            if (v[r].mode == PM_RE)
                for (int j = 0; j < c->nin[r]; j++) require(c, v, c->in[r][j], v[r].s1, 0);
}

/* ---- offsets: biggest first, each at the lowest address free over its live range ---- */
typedef struct { size_t b, off; double s, e; } item;
static int cmpitem(const void *a, const void *b)
{
    const item *x = *(item *const *)a, *y = *(item *const *)b;
    return x->b != y->b ? (x->b < y->b) - (x->b > y->b) : (x->s > y->s) - (x->s < y->s);
}
static int cmpoff(const void *a, const void *b)
{
    const item *x = *(item *const *)a, *y = *(item *const *)b;
    return (x->off > y->off) - (x->off < y->off);
}
static size_t pack(item *it, int n)
{
    item **o = malloc((size_t)(n + 1) * sizeof *o), **pl = malloc((size_t)(n + 1) * sizeof *pl), **ov = malloc((size_t)(n + 1) * sizeof *ov);
    for (int i = 0; i < n; i++) o[i] = &it[i];
    qsort(o, (size_t)n, sizeof *o, cmpitem);
    size_t top = 0;
    int np = 0;
    for (int i = 0; i < n; i++) {
        item *a = o[i];
        int no = 0;
        for (int j = 0; j < np; j++)
            if (pl[j]->s <= a->e && a->s <= pl[j]->e) ov[no++] = pl[j];
        qsort(ov, (size_t)no, sizeof *ov, cmpoff);
        size_t at = 0;
        for (int j = 0; j < no; j++) {
            if (ov[j]->off >= at + a->b) break;
            if (ov[j]->off + ov[j]->b > at) at = ov[j]->off + ov[j]->b;
        }
        a->off = at, pl[np++] = a;
        if (at + a->b > top) top = at + a->b;
    }
    free(o), free(pl), free(ov);
    return top;
}

/* the packed arena of a plan (offsets not kept) */
static size_t packed(const pctx *c, const sv *v)
{
    item *it = malloc((size_t)(2 * c->ns + 1) * sizeof *it);
    int n = 0;
    for (int s = 0; s < c->ns; s++) {
        if (!c->inarena[s]) continue;
        it[n++] = (item){c->bytes[s], 0, c->pinned[s] ? -1e300 : v[s].s0, c->pinned[s] ? 1e300 : v[s].e0};
        if (v[s].mode) it[n++] = (item){c->bytes[s], 0, v[s].s1, v[s].e1};
    }
    const size_t r = pack(it, n);
    free(it);
    return r;
}

/* ---- the program rewritten: new slots, kernels duplicated, loads remapped, transfers ---- */
/* (the pool rebuilt; a kernel's original pool is left alone: a later recompute copies its writer from p->k, rewrite frees
   them at its end) */
static void remap_pool(xpool *x, const int *map, int own)
{
    xpool q = {0};
    memcpy(q.vext, x->vext, sizeof q.vext);
    q.prog = x->prog;
    for (int i = 0; i < x->n; i++) {
        xn e = x->x[i];
        if (e.k == X_LOAD && map[e.a] >= 0) e.a = map[e.a];
        if (x_node(&q, e) != i) nwc_fail("plan: a kernel's expressions do not copy");
    }
    if (own) x_free(x);
    *x = q;
}
int nwc_plan_hf_remaps, nwc_plan_last_rp, nwc_plan_last_rpg;
static void remap_kern(kern *k, const int *map, int own)
{
    remap_pool(&k->p, map, own);
    if ((k->kind == K_MX4 || k->kind == K_CONV) && k->aux >= 0 && map[k->aux] >= 0) k->aux = map[k->aux];
    if (k->hm > 1) {   /* (lower.c hfuse: the members' buffers, the parameters emit_cu_kernel declares, a copy remapped (the original
                          freed with the pool). Left alone, the leader's body read a recomputed / uploaded version its parameters
                          did not declare: the full winding net's training, "'b6' undeclared") */
        const int n = k->hm * k->hsl[-1];
        int *h = malloc(sizeof *h * (size_t)(n + 1));
        if (!h) nwc_fail("out of memory");
        h[0] = k->hsl[-1];
        for (int i = 0; i < n; i++) h[i + 1] = map[k->hsl[i]] >= 0 ? map[k->hsl[i]] : k->hsl[i];
        nwc_plan_hf_remaps += memcmp(h + 1, k->hsl, sizeof *h * (size_t)n) != 0;
        k->hsl = h + 1;
    }
}

typedef struct { double t; int type, a; } op;   /* type 0 a kernel (a its index), 1 recompute of slot a, 2 download, 3 upload */
static int cmpop(const void *x, const void *y)
{
    const op *a = x, *b = y;
    if (a->t != b->t) return a->t < b->t ? -1 : 1;
    if ((a->type == 2) != (b->type == 2)) return a->type == 2 ? -1 : 1;   /* (downloads first; a consistent order: two downloads at
                                                                           one time made microc's qsort read out of bounds) */
    if (a->type != b->type) return a->type < b->type ? -1 : 1;
    return (a->a > b->a) - (a->a < b->a);
}

static void rewrite(pctx *c, sv *v)
{
    jprog *p = c->p;
    const int ns = c->ns, nk = c->nk;
    int *nslot = malloc((size_t)ns * sizeof *nslot);   /* the second version's slot */
    int nv = 0;
    for (int s = 0; s < ns; s++) nslot[s] = v[s].mode ? ns + nv++ : -1;
    int *pslot = malloc((size_t)ns * sizeof *pslot), np = 0;   /* (a recompute's own partials: re_part) */
    for (int s = 0; s < ns; s++) pslot[s] = re_part(c, v, s) >= 0 ? ns + nv + np++ : -1;
    p->slot = realloc(p->slot, (size_t)(ns + nv + np) * sizeof *p->slot);
    for (int s = 0; s < ns; s++) {
        if (v[s].mode) p->slot[nslot[s]] = p->slot[s], p->slot[nslot[s]].node = nullptr;
        if (pslot[s] >= 0) p->slot[pslot[s]] = p->slot[re_part(c, v, s)], p->slot[pslot[s]].node = nullptr;
    }
    p->nslot = ns + nv + np;
    nwc_plan_last_rp = np, nwc_plan_last_rpg = 0;
    for (int s = 0; s < ns; s++) nwc_plan_last_rpg += pslot[s] >= 0 && p->k[c->writer[s]].kind == K_GEMM;
    /* the operations in time order */
    op *ops = malloc((size_t)(nk + 3 * ns + 1) * sizeof *ops);
    int no = 0;
    for (int i = 0; i < nk; i++) ops[no++] = (op){T(i), 0, i};
    for (int s = 0; s < ns; s++) {
        if (v[s].mode == PM_RE) ops[no++] = (op){v[s].s1, 1, s};
        if (v[s].mode == PM_OFF) ops[no++] = (op){T(v[s].lastb) + 1, 2, s}, ops[no++] = (op){v[s].s1, 3, s};
    }
    qsort(ops, (size_t)no, sizeof *ops, cmpop);
    /* every kernel reads the version of each slot live at its time */
    int *map = malloc((size_t)(ns + nv + np) * sizeof *map);
    kern *nk2 = calloc((size_t)(no + 1), sizeof *nk2);
    double *kt = malloc((size_t)(no + 1) * sizeof *kt);
    int nkn = 0, nxf = 0;
    char *remapped = calloc((size_t)nk + 1, 1);   /* (type 0 kernels given a pool of their own) */
    jxfer *xf = calloc((size_t)(2 * ns + 1), sizeof *xf);
    size_t hoff = 0;
    for (int o = 0; o < no; o++) {
        const double t = ops[o].t;
        for (int s = 0; s < ns + nv + np; s++) map[s] = -1;
        for (int s = 0; s < ns; s++)
            if (v[s].mode && !(t >= v[s].s0 && t <= v[s].e0) && t >= v[s].s1) map[s] = nslot[s];
        if (ops[o].type == 0 || ops[o].type == 1) {
            kern k;
            if (ops[o].type == 0) k = p->k[ops[o].a];
            else {   /* a copy of the writer, its statistics (atomics another kernel zeroes) left out */
                const int s = ops[o].a;
                k = p->k[c->writer[s]];
                xpool q;
                x_clone(&q, &k.p);
                k.p = q;
                k.nst = 0, k.shs1 = 0, k.part = pslot[s] >= 0 ? pslot[s] + 1 : 0;
                map[s] = nslot[s];
                k.out = nslot[s];
            }
            int any = 0;
            for (int s = 0; s < ns; s++) any |= map[s] >= 0;
            if (any) remap_kern(&k, map, ops[o].type == 1);
            if (any && ops[o].type == 0) remapped[ops[o].a] = 1;
            if (ops[o].type == 0 && k.out < ns && map[k.out] >= 0) k.out = map[k.out];
            kt[nkn] = c->kt[ops[o].type == 0 ? ops[o].a : c->writer[ops[o].a]];
            nk2[nkn++] = k;
        } else {
            const int s = ops[o].a;
            jxfer *x = &xf[nxf++];
            x->at = -1, x->dir = ops[o].type == 2 ? 0 : 1, x->slot = ops[o].type == 2 ? s : nslot[s], x->bytes = nwc_slot_bytes(&p->slot[s]);
            if (x->dir == 0) x->hoff = hoff, hoff += al(x->bytes);
            else
                for (int j = 0; j < nxf - 1; j++)
                    if (xf[j].dir == 0 && xf[j].slot == s) x->hoff = xf[j].hoff;
            ops[o].a = nxf - 1;
        }
    }
    /* transfers run before the next kernel */
    for (int o = 0, kn = 0; o < no; o++) {
        if (ops[o].type <= 1) kn++;
        else xf[ops[o].a].at = kn;
    }
    /* (a remapped kernel's pool was copied: the original freed only now. Freed as the kernel was remapped, a recompute of a
       slot it writes, later in the step, copied freed memory (vesuvius_ps128 at NWC_VRAM=8G under the schedule search: 7
       such recomputes, a chain every 12 kernels): an expression half another kernel's, integer sums of floats, the likely
       cause of a conv source's "'v0' undeclared" seen once under a recomputing plan) */
    for (int i = 0; i < nk; i++)
        if (remapped[i]) x_free(&p->k[i].p), free(p->k[i].hm > 1 ? p->k[i].hsl - 1 : nullptr);
    free(remapped);
    free(p->k);
    p->k = nk2, p->nk = nkn;
    p->xf = xf, p->nxf = nxf, p->host_bytes = hoff;
    p->xfi = malloc((size_t)(nkn + 2) * sizeof *p->xfi);
    for (int i = 0, j = 0; i <= nkn; i++) {
        while (j < nxf && xf[j].at < i) j++;
        p->xfi[i] = j;
    }
    p->xfi[nkn + 1] = nxf;
    /* every kernel reading a second version reads it made: by a kernel before it (or itself: a copy, its partials) or uploaded */
    {
        int *fw = malloc((size_t)(ns + nv + np + 1) * sizeof *fw);
        for (int s = ns; s < ns + nv + np; s++) fw[s] = INT_MAX;
        for (int j = 0; j < nxf; j++)
            if (xf[j].dir && xf[j].at < fw[xf[j].slot]) fw[xf[j].slot] = xf[j].at;
        for (int i = nkn - 1; i >= 0; i--) {
            const kern *k = &nk2[i];
            const int w[4] = {k->out, k->part - 1, k->wpart - 1, k->shs1 - 1};
            for (int j = 0; j < 4; j++)
                if (w[j] >= ns && i < fw[w[j]]) fw[w[j]] = i;
            for (int j = 0; j < k->nxo; j++)
                if (k->xo[j] >= ns && i < fw[k->xo[j]]) fw[k->xo[j]] = i;
            for (int j = 0; j < k->nst; j++)
                if (k->sts[j] >= ns && i < fw[k->sts[j]]) fw[k->sts[j]] = i;
        }
        for (int i = 0; i < nkn; i++) {
            int sl[256];
            const int n = nwc_kslots(p, &nk2[i], sl);
            for (int j = 0; j < n; j++)
                if (sl[j] >= ns && fw[sl[j]] > i)
                    nwc_fail("plan: kernel %d (kind %d) reads slot %d's second version before %s", i, (int)nk2[i].kind, sl[j],
                             fw[sl[j]] == INT_MAX ? "anything makes it" : "it is made");
        }
        free(fw);
    }
    /* offsets: the versions' live ranges in the new order */
    item *it = calloc((size_t)(ns + nv + np + 1), sizeof *it);
    for (int s = 0; s < ns; s++) {
        if (!c->inarena[s]) continue;
        it[s] = (item){c->bytes[s], 0, c->pinned[s] ? -1e300 : v[s].s0, c->pinned[s] ? 1e300 : v[s].e0};
        if (v[s].mode) it[nslot[s]] = (item){c->bytes[s], 0, v[s].s1, v[s].e1};
        if (pslot[s] >= 0) it[pslot[s]] = (item){c->bytes[re_part(c, v, s)], 0, v[s].s1, v[s].s1};
    }
    /* (slots outside the arena get no item: size 0, never in conflict) */
    p->arena_bytes = pack(it, ns + nv + np);
    for (int s = 0; s < ns + nv + np; s++)
        if ((s < ns && c->inarena[s]) || (s >= ns)) p->slot[s].off = it[s].off;
    free(it), free(map), free(nslot), free(pslot), free(ops), free(kt);
}

static double now_s(void);
int nwc_plan_last_bd;
void nwc_plan(jprog *p)
{
    const int ns = p->nslot, nk = p->nk, gpu = p->backend == BK_GPU;
    nwc_plan_last_rp = nwc_plan_last_rpg = 0;
    pctx c = {.p = p, .ns = ns, .nk = nk, .bw_pcie = 12e9};
    c.inarena = calloc((size_t)ns + 1, 1), c.pinned = calloc((size_t)ns + 1, 1), c.cand = calloc((size_t)ns + 1, 1);
    c.bytes = calloc((size_t)ns + 1, sizeof *c.bytes), c.writer = malloc(((size_t)ns + 1) * sizeof *c.writer);
    c.use = calloc((size_t)ns + 1, sizeof *c.use), c.nuse = calloc((size_t)ns + 1, sizeof *c.nuse);
    c.in = calloc((size_t)ns + 1, sizeof *c.in), c.nin = calloc((size_t)ns + 1, sizeof *c.nin);
    c.kt = calloc((size_t)nk + 1, sizeof *c.kt);
    char *multi = calloc((size_t)ns + 1, 1), *isroot = calloc((size_t)ns + 1, 1);
    size_t naive = 0;
    for (int s = 0; s < ns; s++) {
        const jslot *q = &p->slot[s];
        c.writer[s] = -1;
        c.inarena[s] = q->kind == SB_TEMP || (q->kind == SB_INPUT && gpu);
        c.bytes[s] = al(nwc_slot_bytes(q));
        if (c.inarena[s]) naive += c.bytes[s];
        c.pinned[s] = c.inarena[s] && (q->dt == NT_I32 || q->dt == NT_U8);
    }
    /* uses */
    const double bw = gpu ? 700e9 : 40e9, mac = gpu ? 40e12 : 0.4e12;
    for (int i = 0; i < nk; i++) {
        const kern *k = &p->k[i];
        int sl[256];
        const int n = nwc_kslots(p, k, sl);
        for (int j = 0; j < n; j++) {
            const int s = sl[j];
            c.use[s] = realloc(c.use[s], (size_t)(c.nuse[s] + 1) * sizeof **c.use);
            c.use[s][c.nuse[s]++] = i;
        }
        if (c.writer[k->out] == -1) c.writer[k->out] = i;
        else multi[k->out] = 1;
        for (int j = 0; j < k->nxo; j++) c.writer[k->xo[j]] = i, multi[k->xo[j]] = 1;
        for (int j = 0; j < k->nst; j++) multi[k->sts[j]] = 1;
        if (k->shs1) multi[k->shs1 - 1] = 1;
        if (k->part) multi[k->part - 1] = 1;
        if (k->wpart) multi[k->wpart - 1] = 1;
        if (k->ar) multi[k->out] = 1;   /* (an all-reduced gradient: neither recomputed nor moved) */
        if (k->hm > 1) multi[k->out] = 1;   /* (lower.c hfuse: its members' outputs are among its buffers) */
        c.kt[i] = k->rbytes / bw + k->rmacs / mac + 3e-6;
    }
    /* (a direct conv's packed weights, int32 words of bf16 / e4m3 / e2m1, are data, not indices: they share the arena by
       live range. Pinned whole-step they were 1.8 of plan_budget's 3.4 MB arena under NWC_GEMM=bf16, a 1.8 MB live peak) */
    for (int s = 0; s < ns; s++)
        if (c.pinned[s] && c.writer[s] >= 0 && p->k[c.writer[s]].kind == K_CONVW) c.pinned[s] = 0;
    for (int r = 0; r < p->nroot; r++) isroot[p->root[r].slot] = 1;
    sv *v = calloc((size_t)ns + 1, sizeof *v);
    for (int s = 0; s < ns; s++) {
        if (c.nuse[s]) qsort(c.use[s], (size_t)c.nuse[s], sizeof **c.use, cmpi);
        sv *q = &v[s];
        q->s0 = c.nuse[s] ? T(c.use[s][0]) : 0, q->e0 = c.nuse[s] ? T(c.use[s][c.nuse[s] - 1]) : 0;
        if (p->slot[s].kind == SB_INPUT) q->s0 = 0;
        if (isroot[s]) q->e0 = T(nk);
        if (!c.nuse[s] && !isroot[s]) q->s0 = q->e0 = 0;
        /* a candidate: one writer, its first use, and a gap of 3 kernels or more between two uses */
        if (!c.inarena[s] || c.pinned[s] || isroot[s] || multi[s] || p->slot[s].kind != SB_TEMP || c.writer[s] < 0 || c.nuse[s] < 2 ||
            c.use[s][0] != c.writer[s])
            continue;
        int best = -1, gap = 2;
        for (int j = 0; j + 1 < c.nuse[s]; j++)
            if (c.use[s][j + 1] - c.use[s][j] > gap) gap = c.use[s][j + 1] - c.use[s][j], best = j;
        if (best < 0) continue;
        q->lastb = c.use[s][best], q->cut = c.use[s][best + 1];
        const kern *w = &p->k[c.writer[s]];
        if (w->kind == K_CONVW) continue;
        c.cand[s] = 1;
        int sl[256];
        const int n = nwc_kslots(p, w, sl);
        c.in[s] = malloc((size_t)(n + 1) * sizeof **c.in);
        /* (its inputs: every buffer the copy touches but its output and its partials, its own. The statistics too: the copy
           (nst 0) still names them, its expressions loading them. Left out, they were free at the recompute's time and the
           packing put other buffers over them: 8807 pairs sharing bytes in the full winding net's training plan at 192^3 on
           16 GB, NaN from step 4) */
        for (int j = 0; j < n; j++)
            if (sl[j] != s && !(w->part && sl[j] == w->part - 1)) c.in[s][c.nin[s]++] = sl[j];
    }
    ev *E = malloc((size_t)(6 * ns + 4) * sizeof *E);
    const double live = peak(&c, v, 0, nullptr, E, nullptr);
    const int64_t budget = nwc_plan_nobudget ? 0 : nwc_vram_budget();
    const double target0 = budget ? (double)budget - (double)nwc_persist_bytes() : 0;
    const char *pm = getenv("NWC_PLAN");   /* recompute | offload: one remedy only (tests) */
    int allow_re = !pm || strcmp(pm, "offload");
    /* (the budget: the program's, else on the GPU the device's free memory; data-parallel replicas cannot offload: dp.c) */
    const int autob = budget && !vram_is_set() && gpu;
    const int allow_off = (!pm || strcmp(pm, "recompute")) && !(autob && nt_devices() > 1);
    int nre = 0, noff = 0, nit = 0, ncand = 0;
    for (int s = 0; s < ns; s++) ncand += c.cand[s];
    double extra = 0;
    size_t arena = packed(&c, v);
    sv *w = malloc(((size_t)ns + 1) * sizeof *w), *v0 = malloc(((size_t)ns + 1) * sizeof *v0);
    memcpy(v0, v, (size_t)ns * sizeof *v);
    double t0 = now_s(), ta = t0;
    int *sc = malloc(((size_t)ns + 1) * sizeof *sc);
    /* (a greedy mix of both remedies can stall above the budget, its recomputations keeping inputs live: then offload alone) */
    for (int attempt = 0; attempt < 2 && budget && target0 > 0 && (double)arena > target0; attempt++) {
        if (attempt) {
            if (!allow_re || !allow_off) break;
            allow_re = 0, nre = noff = 0, extra = 0, ta = now_s();
            memcpy(v, v0, (size_t)ns * sizeof *v);
        }
        double target = target0;
        for (int round = 0; round < 6 && (double)arena > target0; round++) {
            for (int it = 0; it < 4 * ns; it++) {
                double ex0, tpk = 0;
                const double pk0 = peak(&c, v, target, &ex0, E, &tpk);
                if (pk0 <= target) break;
                /* scored: the candidates whose gap (freed between their last use before it and the next use) spans the peak, the
                   only ones that can lower it; all of them when none does; of those the PL_SCORE largest. (Scoring every
                   candidate, a full peak() each, is cubic in the slots: hours on a training step of thousands of buffers; scoring
                   all 2000 spanning ones of dinovol_vit's step took 1.5 s an iteration, and the minute ran out before it fit.) */
                int span = 0, nsc = 0;
                for (int s = 0; s < ns; s++) span |= c.cand[s] && !v[s].mode && T(v[s].lastb) < tpk && tpk < T(v[s].cut);
                for (int s = 0; s < ns; s++)
                    if (c.cand[s] && !v[s].mode && (!span || (T(v[s].lastb) < tpk && tpk < T(v[s].cut)))) sc[nsc++] = s;
                if (nsc > PL_SCORE) {   /* (the PL_SCORE largest first: a partial selection) */
                    for (int i = 0; i < PL_SCORE; i++)
                        for (int j = i + 1; j < nsc; j++)
                            if (c.bytes[sc[j]] > c.bytes[sc[i]]) { const int x = sc[i]; sc[i] = sc[j], sc[j] = x; }
                    nsc = PL_SCORE;
                }
                /* the PL_TOP best by gain per second: the best applied, and while the peak is still far over the target the next
                   ones too (their gains, each scored alone, roughly add while the peak stays where it was) */
                double bs[PL_TOP], bc[PL_TOP];
                int bsl[PL_TOP], bm[PL_TOP], nb = 0;
                for (int q = 0; q < nsc; q++) {
                    const int s = sc[q];
                    for (int m = PM_RE; m <= PM_OFF; m++) {
                        if ((m == PM_RE && !allow_re) || (m == PM_OFF && !allow_off)) continue;
                        memcpy(w, v, (size_t)ns * sizeof *w);
                        apply(&c, w, s, m);
                        double ex1;
                        const double pk1 = peak(&c, w, target, &ex1, E, nullptr);
                        const double gain = (pk0 - pk1) + 0.5 * (ex0 - ex1);
                        const double cost = m == PM_RE ? c.kt[c.writer[s]] : 2.0 * (double)c.bytes[s] / c.bw_pcie;
                        if (gain <= 0) continue;
                        int j = nb < PL_TOP ? nb++ : PL_TOP;
                        if (j == PL_TOP && gain / cost <= bs[PL_TOP - 1]) continue;
                        if (j == PL_TOP) j = PL_TOP - 1;
                        for (; j > 0 && bs[j - 1] < gain / cost; j--) bs[j] = bs[j - 1], bc[j] = bc[j - 1], bsl[j] = bsl[j - 1], bm[j] = bm[j - 1];
                        bs[j] = gain / cost, bc[j] = cost, bsl[j] = s, bm[j] = m;
                    }
                }
                nit++;
                double freed = 0;
                for (int j = 0; j < nb; j++) {
                    if (v[bsl[j]].mode || (j && freed + (double)c.bytes[bsl[j]] > 0.5 * (pk0 - target))) continue;
                    apply(&c, v, bsl[j], bm[j]);
                    freed += (double)c.bytes[bsl[j]], extra += bc[j];
                    if (bm[j] == PM_RE) nre++;
                    else noff++;
                }
                if (!nb || now_s() - ta > 60) break;
            }
            arena = packed(&c, v);
            target -= (double)arena - peak(&c, v, 0, nullptr, E, nullptr);   /* fragmentation: aim lower */
            if (now_s() - ta > 60) break;
        }
    }
    nwc_plan_last_bd = 0;
    for (int s = 0; s < ns; s++) nwc_plan_last_bd += v[s].mode == PM_RE && p->k[c.writer[s]].kind == K_CONV && p->k[c.writer[s]].bd;
    if (nre + noff) rewrite(&c, v);
    else {
        item *it = calloc((size_t)ns + 1, sizeof *it);
        for (int s = 0; s < ns; s++)
            if (c.inarena[s]) it[s] = (item){c.bytes[s], 0, c.pinned[s] ? -1e300 : v[s].s0, c.pinned[s] ? 1e300 : v[s].e0};
        p->arena_bytes = pack(it, ns);
        for (int s = 0; s < ns; s++)
            if (c.inarena[s]) p->slot[s].off = it[s].off;
        free(it);
    }
    if (getenv("NWC_NO_PLAN") && strcmp(getenv("NWC_NO_PLAN"), "0")) {   /* every buffer its own memory (as before the planner) */
        size_t off = 0;
        for (int s = 0; s < p->nslot; s++)
            if (p->slot[s].kind == SB_TEMP || (p->slot[s].kind == SB_INPUT && gpu)) p->slot[s].off = off, off += al(nwc_slot_bytes(&p->slot[s]));
        p->arena_bytes = off;
    }
    p->mem = (nt_mem_info){.budget = budget, .naive = (int64_t)naive, .live = (int64_t)live, .arena = (int64_t)p->arena_bytes,
                           .params = nwc_persist_bytes(), .host = (int64_t)p->host_bytes, .recompute = nre, .offload = noff, .extra_s = extra,
                           .kernels = p->nk};
    last = p->mem;
    if (budget && (double)p->arena_bytes > target0) {   /* (no plan found within the budget: say why, once a program) */
        fprintf(stderr, "nwc plan: the step does not fit the %s budget of %.1f MB: parameters and optimiser state %.1f MB, live peak %.1f MB, "
                        "arena %.1f MB after %d recomputed and %d offloaded (%s); a smaller patch or batch, NWC_ACT=bf16, or a larger NWC_VRAM\n",
                autob ? "device's" : "set", budget / 1e6, nwc_persist_bytes() / 1e6, live / 1e6, p->arena_bytes / 1e6, nre, noff,
                target0 <= 0 ? "the parameters alone exceed it" : "no more buffers can be recomputed or offloaded");
    }
    if (getenv("NWC_PLAN_VERBOSE") && strcmp(getenv("NWC_PLAN_VERBOSE"), "0"))
        fprintf(stderr, "nwc plan: %d kernels, buffers %.1f MB, live peak %.1f MB, arena %.1f MB (budget %.1f MB%s less %.1f MB parameters): "
                        "%d recomputed, %d offloaded (%.1f MB host), +%.2f ms estimated; %d candidates, %d rounds, %.1f s\n",
                nk, naive / 1e6, live / 1e6, p->arena_bytes / 1e6, budget / 1e6, autob ? " free" : "", nwc_persist_bytes() / 1e6, nre, noff, p->host_bytes / 1e6, extra * 1e3,
                ncand, nit, now_s() - t0);
    for (int s = 0; s < ns; s++) free(c.use[s]), free(c.in[s]);
    free(c.inarena), free(c.pinned), free(c.cand), free(c.bytes), free(c.writer), free(c.use), free(c.nuse), free(c.in), free(c.nin), free(c.kt);
    free(multi), free(isroot), free(v), free(v0), free(w), free(E), free(sc);
}

#include <time.h>
static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* the transfers before kernel i (i = nk: after the last) */
void nwc_plan_xfer(jprog *p, int i, void **B, void *stream)
{
    if (!p->nxf || p->xfi[i] >= p->xfi[i + 1]) return;
    if (!p->xhost) {
        if (p->backend == BK_GPU) {
            if (cudaMallocHost(&p->xhost, p->host_bytes ? p->host_bytes : 1)) nwc_fail("plan: %zu bytes of pinned host memory", p->host_bytes);
        } else if (!(p->xhost = malloc(p->host_bytes ? p->host_bytes : 1))) nwc_fail("out of memory");
    }
    for (int j = p->xfi[i]; j < p->xfi[i + 1]; j++) {
        const jxfer *x = &p->xf[j];
        char *h = (char *)p->xhost + x->hoff;
        if (p->backend == BK_GPU) {
            const cudaError_t e = x->dir ? cudaMemcpyAsync(B[x->slot], h, x->bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream)
                                         : cudaMemcpyAsync(h, B[x->slot], x->bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream);
            if (e) nwc_fail("plan: transfer: CUDA error %d", (int)e);
        } else if (x->dir) memcpy(B[x->slot], h, x->bytes);
        else memcpy(h, B[x->slot], x->bytes);
    }
}
void nwc_plan_free(jprog *p)
{
    if (p->xhost) {
        if (p->backend == BK_GPU) cudaFreeHost(p->xhost);
        else free(p->xhost);
    }
    free(p->xf), free(p->xfi);
    p->xhost = nullptr, p->xf = nullptr, p->xfi = nullptr;
}
