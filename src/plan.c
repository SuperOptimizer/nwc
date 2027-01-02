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
#include <pthread.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include "jit.h"

static int64_t vram_set = -1;
void nt_set_vram(int64_t bytes) { vram_set = bytes; }
int nwc_plan_nobudget;   /* tile.c: estimating a program's size, no budget */
static nt_mem_info last;
nt_mem_info nt_mem_last(void) { return last; }
int nt_mem_split(int batch)
{
    const char *e = getenv("NWC_MEM_SPLIT");
    if (e && *e && strcmp(e, "auto")) return atoi(e) < 1 ? 1 : atoi(e);
    const nt_mem_info m = last;
    const double avail = (double)(m.budget - m.params) * 0.95;   /* (live / n of the activations, the arena's packing slack) */
    if (!m.budget || (m.arena + m.params <= m.budget && !m.recompute && !m.offload && !m.compress)) return 1;
    if (avail <= 0) return batch > 0 ? batch : 1;
    const int fits = m.arena + m.params <= m.budget;
    for (int n = 2; batch ? n <= batch : n <= 4096; n++) {
        if (batch && batch % n) continue;
        if ((double)m.live / n > avail) continue;
        /* (a part's own costs: its kernels' launches, a read of the parameters, the accumulation of the gradients: n - 1 more) */
        const double over = (n - 1) * (m.kernels * 3e-6 + 2.0 * (double)m.params / 400e9);
        return !fits || over < m.extra_s ? n : 1;
    }
    return batch > 0 ? batch : 1;
}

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
        if (p->dbuf) b += ((int64_t)nwc_param_bytes(p) + 255) & ~(int64_t)255;
    return b;
}
/* the GPU's budget when none is set: what the device has free now (other programs' own arenas and other processes already
   out), plus the parameters already there (the budget counts them) and the shared arena (the program takes it over), less a reserve for what is not in the plan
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
    const int64_t b = (int64_t)fr + persist_dev_bytes() + nwc_shared_arena_bytes() - res;   /* (the shared arena: this program's to reuse, jit.c) */
    return b > 1 ? b : 1;
}
int64_t nwc_vram_room(void)
{
    size_t fr = 0, tot = 0;
    if (nwc_backend() != BK_GPU || cudaMemGetInfo(&fr, &tot) || !tot) return 0;
    if (nwc_vram_free_test >= 0) fr = (size_t)nwc_vram_free_test;
    return (int64_t)fr + persist_dev_bytes() + nwc_shared_arena_bytes();
}
/* the planner's budget: the one set, else on the GPU vram_auto's */
/* (a set budget above vram_auto's is cut to it on the GPU: the modules a step loads at its kernels' first launches, after the
   arena, found the device full - M3 at 256^3 under NWC_VRAM=15000M on a 16 GB card: "the driver does not load what it
   compiled", a 40 KB image refused. NWC_VRAM_CLAMP=0: as set) */
int64_t nwc_vram_budget(void)
{
    if (!vram_is_set()) return nwc_backend() == BK_GPU ? vram_auto() : 0;
    const int64_t b = nwc_vram_set_bytes();
    const char *e = getenv("NWC_VRAM_CLAMP");
    if (nwc_backend() != BK_GPU || (e && !strcmp(e, "0"))) return b;
    const int64_t a = vram_auto();
    if (a <= 1 || b <= a) return b;
    static int said;
    if (!said++)
        fprintf(stderr, "nwc: the memory budget set, %.1f MB, is more than the device can give the plan (%.1f MB: its free memory and this "
                        "program's own, less NWC_VRAM_RESERVE): planned for that (NWC_VRAM_CLAMP=0: as set)\n", b / 1e6, a / 1e6);
    return a;
}
int64_t nwc_persist_bytes(void)
{
    int64_t b = 0;
    for (nt_node *p = nwc_persist_head(); p; p = p->pnext) b += ((int64_t)nwc_param_bytes(p) + 255) & ~(int64_t)255;
    return b;
}

enum { PL_SCORE = 64, PL_TOP = 8, PL_WIN = 16 };   /* candidates scored an iteration (the largest), best kept; windows scored */
/* window recompute (checkpointing a stretch of the forward): every candidate a window of kernels [a, a + W) writes whose gap
   spans time tpk, not yet remedied, recomputed together (require chains them: one window's recomputes read each other's, the
   window's inputs kept). A slot alone gains little when its recompute keeps its inputs live; a ViT block's SwiGLU (fc1's
   output, the gate, their product) and its norms gain together. Widths PL_WSCALE kernels */
static size_t al(size_t b) { return (b + 255) & ~(size_t)255; }
static double T(int i) { return 1000.0 * i + 500; }

typedef struct {
    double s0, e0, s1, e1;
    int mode;     /* 0, PM_RE (recomputed), PM_OFF (host round trip) */
    int cut, lastb;
} sv;
enum { PM_RE = 1, PM_OFF = 2, PM_CMP = 3, PM_OFFA = 4, PM_WIN0 = 16 };   /* PM_WIN0 + scale: a window (the greedy's picks only) */
   /* PM_OFFA: offloaded on a copy stream (NWC_MEM_OVERLAP) */   /* PM_CMP: a bf16 copy held across the gap (NWC_MEM_COMPRESS) */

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
    double *kcum;         /* kcum[i]: the estimated seconds of kernels 0 .. i-1 */
    char *nocmp;          /* not to be compressed: its bits needed (a replan's) */
    int *over, *overby;   /* over[b] = a + 1: b's writer may store it over a, which it is the last to read; overby[a] = b + 1 */
    int *ovl, novl;       /* those b, by their writers' order */
} pctx;
static const int pl_wscale[3] = {6, 24, 96};
/* kernel k writes slot s: its output, extra outputs, statistics, partials, or (an hfused kernel: lower.c hfuse) a member's
   parameter stored in place */
static int kwrote(const jprog *p, const kern *k, int s)
{
    if (k->out == s || (k->shs1 && k->shs1 - 1 == s) || (k->part && k->part - 1 == s) || (k->wpart && k->wpart - 1 == s)) return 1;
    for (int j = 0; j < k->nxo; j++)
        if (k->xo[j] == s) return 1;
    for (int j = 0; j < k->nst; j++)
        if (k->sts[j] == s) return 1;
    if (k->hm > 1 && p->slot[s].wr) return 1;
    return 0;
}
static int win_members(const pctx *c, const sv *v, const char *ban, int a, int W, double tpk, int *out)
{
    int n = 0;
    for (int s = 0; s < c->ns; s++) {
        const int wr = c->writer[s];
        if (c->cand[s] && !(ban && ban[s]) && !v[s].mode && wr >= a && wr < a + W && T(v[s].lastb) < tpk && tpk < T(v[s].cut)) out[n++] = s;
    }
    return n;
}
/* NWC_ACT set to a lower precision than f32 */
static int act_low(void)
{
    const char *e = getenv("NWC_ACT");
    return e && (!strcmp(e, "bf16") || !strcmp(e, "fp8") || !strcmp(e, "mx4"));
}
/* NWC_MEM_COMPRESS=fp8: the compressed copies e4m3 with a scale a block of 32 consecutive elements (an ST_MX8 slot, cl 32:
   its readers decode it), rounded to nearest; else bf16 */
static int cmp_fp8(void)
{
    const char *e = getenv("NWC_MEM_COMPRESS");
    return e && !strcmp(e, "fp8");
}
/* the compressed copy's bytes (bf16, or e4m3 and a scale byte a block of 32; 256-aligned) */
static size_t cmp_bytes(const pctx *c, int s)
{
    const size_t n = (size_t)c->p->slot[s].numel;
    return al(cmp_fp8() ? n + n / 32 : n * 2);
}
/* the end of a slot's first live range: under PM_CMP past its copy to bf16 (at e0 + 1, reading it). Ended at e0, the copy's
   own bytes (live from e0 + 1) were packed over the slot they read: megadv train at 192^3 on a 5060 Ti (MEGADV_CROPS=2,
   15000M, 153 buffers compressed), a GPU copy overwriting elements its other threads had still to read, NaN from step 2 */
static double e0x(const sv *q) { return q->mode == PM_CMP ? q->e0 + 1 : q->e0; }
int nwc_plan_last_cmpshare;
int nwc_plan_last_cmpexact;   /* (tests: compressed buffers the last plan offloaded instead, their bits needed) */   /* (tests: compressed slots sharing bytes with a buffer live at their copy's time) */
/* a slot that may be compressed: f32 (row-major or channels-last: copied element by element over its numel) */
static int cmp_ok(const pctx *c, int s)
{
    static int lo = -1, hi;   /* (NWC_MEM_CMP_SLOTS=lo:hi, debugging: only slots lo..hi compressed, to bisect) */
    if (lo < 0) {
        const char *e = getenv("NWC_MEM_CMP_SLOTS");
        lo = 0, hi = 1 << 30;
        if (e && sscanf(e, "%d:%d", &lo, &hi) != 2) lo = 0, hi = 1 << 30;
    }
    return c->p->slot[s].dt == NT_F32 && s >= lo && s <= hi && !(c->nocmp && c->nocmp[s]) && (!cmp_fp8() || c->p->slot[s].numel % 32 == 0);
}

static int cmpi(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

/* make sure some version of slot s holds its value for a kernel reading it at time t: live through t, or (a second version
   not yet made) recomputed / uploaded just before it, at t - 1. (Required only until t - 1, an input lost its live range at
   its consumer's own time: the full winding net's training packed a recompute's output over the packed weights of the conv
   recomputing it, read at that time) */
/* the slots a candidate's apply may have written (require, apply), while a plan scores candidates: their copy is put back
   from v after each, and peak_delta looks at those alone - a copy of every slot for each candidate and a compare of every
   slot in peak_delta were a fifth of a planned step's build */
static thread_local int *dl, ndl, dcap, dtrack;
static thread_local unsigned char *dmark;
static void touch(const pctx *c, int s)   /* (and who may be stored over it: its live range's start goes by s's end, slot_events) */
{
    if (!dtrack || dmark[s]) return;
    dmark[s] = 1, dl[ndl++] = s;
    if (c->overby && c->overby[s]) touch(c, c->overby[s] - 1);
}
static void require(const pctx *c, sv *v, int s, double t, int depth)
{
    if (!c->inarena[s] || c->pinned[s] || depth > 64) return;
    touch(c, s);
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
    return (w->kind == K_GEMM || (w->kind == K_MAP && !w->dw)) && w->part && c->inarena[w->part - 1] ? w->part - 1 : -1;
}

/* ---- a map stored over the map it is made from ----
   An elementwise kernel's output takes the memory of an input of the same size, format and layout, when the kernel is the last to read it
   and reads it only at the element that it writes (nwc_same_index): a gradient taken through a norm and its activation. Two maps and not
   three while it runs: wind96's step at 1024^3 had five maps of 6.4 GB live in the gradient of its first blocks. The bits are the same.
   Which input: found once (find_over). Whether under a plan: the input's last live range must end at that very kernel (a recomputation
   may need it later; a first version that is downloaded after it may not be written over either, its copy runs afterwards). In the arena
   the two are one item. Only on the GPU, and only kernels without a second output, a reduction or a fused member. NWC_MEM_OVER=0: off */
static int ovr(const pctx *c, const sv *v, int b)   /* the slot that b is stored over in the plan v, or -1 */
{
    if (!c->over || !c->over[b]) return -1;
    const int a = c->over[b] - 1;
    return (v[a].mode ? v[a].e1 : v[a].e0) == T(c->writer[b]) && v[b].s0 == T(c->writer[b]) ? a : -1;
}
/* the items of it, first[s] and last[s] those of slot s's first and last live range: a slot stored over another made one with it, its own
   left empty; top[i]: the item that i went into (itself) */
static int top_of(const int *top, int i) { while (top[i] != i) i = top[i]; return i; }

typedef struct { double t; int64_t d; } ev;
static int cmpev(const void *a, const void *b)
{
    const ev *x = a, *y = b;
    if (x->t != y->t) return x->t < y->t ? -1 : 1;
    return (y->d > 0) - (x->d > 0);   /* additions first: inclusive ends overlap */
}
/* (cmpev's order, by a sort of its own: qsort - a call through cmpev and a byte swap per step - was 61 % of a dry winding
   train's first step, peak() run for every candidate of every mix. What peak() computes does not depend on the order of
   equal events: equal times add up before the peak's next test, additions first) */
static inline int ev_lt(const ev *x, const ev *y) { return x->t != y->t ? x->t < y->t : (x->d > 0) > (y->d > 0); }
static void ev_sort(ev *E, int n)
{
    while (n > 24) {   /* (quicksort, median of three, the smaller side recursed) */
        ev *a = &E[0], *m = &E[n / 2], *b = &E[n - 1], t;
        if (ev_lt(m, a)) t = *a, *a = *m, *m = t;
        if (ev_lt(b, m)) {
            t = *m, *m = *b, *b = t;
            if (ev_lt(m, a)) t = *a, *a = *m, *m = t;
        }
        const ev pv = *m;
        int i = 0, j = n - 1;
        for (;;) {
            while (ev_lt(&E[i], &pv)) i++;
            while (ev_lt(&pv, &E[j])) j--;
            if (i >= j) break;
            t = E[i], E[i] = E[j], E[j] = t;
            i++, j--;
        }
        if (j + 1 < n - j - 1) ev_sort(E, j + 1), E += j + 1, n -= j + 1;
        else ev_sort(E + j + 1, n - j - 1), n = j + 1;
    }
    for (int i = 1; i < n; i++) {
        const ev x = E[i];
        int j = i;
        for (; j > 0 && ev_lt(&x, &E[j - 1]); j--) E[j] = E[j - 1];
        E[j] = x;
    }
}
/* a slot's events (at most 8): its live ranges' starts and ends */
static int slot_events(const pctx *c, const sv *v, int s, ev *E)
{
    int n = 0;
    if (!c->inarena[s]) return 0;
    /* (stored over another: from just after that one's end) */
    const double st = ovr(c, v, s) >= 0 ? v[s].s0 + 2e-6 : v[s].s0;
    E[n++] = (ev){st, (int64_t)c->bytes[s]}, E[n++] = (ev){fmax(e0x(&v[s]), st) + 1e-6, -(int64_t)c->bytes[s]};
    if (v[s].mode) E[n++] = (ev){v[s].s1, (int64_t)c->bytes[s]}, E[n++] = (ev){v[s].e1 + 1e-6, -(int64_t)c->bytes[s]};
    const int ps = re_part(c, v, s);
    if (ps >= 0) E[n++] = (ev){v[s].s1, (int64_t)c->bytes[ps]}, E[n++] = (ev){v[s].s1 + 1e-6, -(int64_t)c->bytes[ps]};
    if (v[s].mode == PM_CMP) E[n++] = (ev){v[s].e0 + 1, (int64_t)cmp_bytes(c, s)}, E[n++] = (ev){v[s].s1 + 1e-6, -(int64_t)cmp_bytes(c, s)};
    return n;
}
/* peak bytes live (at time *tpk), and the excess over target integrated over time (normalised); *nev: E's events, sorted */
static double peak_n(const pctx *c, const sv *v, double target, double *excess, ev *E, double *tpk, int *nev)
{
    int n = 0;
    for (int s = 0; s < c->ns; s++) n += slot_events(c, v, s, E + n);
    ev_sort(E, n);
    if (nev) *nev = n;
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
static double peak(const pctx *c, const sv *v, double target, double *excess, ev *E, double *tpk) { return peak_n(c, v, target, excess, E, tpk, nullptr); }

/* peak() of w, a copy of v with some slots changed (a candidate), from v's sorted events B: the changed slots' events of v
   taken out and of w put in, merged by time - not all of w's sorted again (that was most of a planned step's build: a
   full sort for each of the ~270 candidates an iteration). The same numbers as peak(c, w, ...): at a time the additions
   come first, so the peak there is the level before it plus its additions; the excess is summed over the same intervals
   between the times that have events, in the same order (NWC_PLAN_CHECKDELTA=1 checks it against peak) */
typedef struct { double t; int64_t d; int add, cnt; } dv;
static int cmpdv(const void *a, const void *b)
{
    const double x = ((const dv *)a)->t, y = ((const dv *)b)->t;
    return (x > y) - (x < y);
}
/* The merge's state before each time of B (pfx_build, once an iteration: v's events and target do not change while its
   candidates are scored): a candidate's merge starts at its first event's time from the state there, not from B's first
   event - the same steps in the same order before it (only B's events there), so the same numbers to the last bit. Half of
   the merge, on the average, was spent before the candidate's first event (megadv SSL's plan: peak_delta 14% of a warm
   start's host instructions) */
typedef struct { double cur, pk, ex, tprev; int first; } pfx_st;
static thread_local pfx_st *pfx;
static thread_local int pfx_cap, pfx_nb = -1;
static thread_local const ev *pfx_b;
static thread_local double pfx_target;
static void pfx_build(const ev *B, int nb, double target)
{
    if (pfx_cap < nb + 1) free(pfx), pfx_cap = nb + 1, pfx = malloc((size_t)pfx_cap * sizeof *pfx);
    double cur = 0, pk = 0, ex = 0, tprev = 0;
    int i = 0, first = 1;
    while (i < nb) {
        const double t = B[i].t;
        double a = 0, r = 0;
        const int g = i;
        pfx[g] = (pfx_st){cur, pk, ex, tprev, first};
        for (; i < nb && B[i].t == t; i++)
            if (B[i].d > 0) a += (double)B[i].d;
            else r += (double)B[i].d;
        if (!first && cur > target) ex += (cur - target) * (t - tprev);
        first = 0, tprev = t;
        if (cur + a > pk) pk = cur + a;
        cur += a + r;
    }
    pfx[nb] = (pfx_st){cur, pk, ex, tprev, first};
    pfx_b = B, pfx_nb = nb, pfx_target = target;
}
static void pfx_drop(void) { pfx_b = nullptr, pfx_nb = -1; }
static double peak_delta(const pctx *c, const sv *v, const sv *w, double target, double *excess, const ev *B, int nb, dv *D)
{
    int nd = 0;
    ev t8[8];
    const int nl = dtrack ? ndl : c->ns;   /* (the written slots in order, or every slot) */
    for (int q = 0; q < nl; q++) {
        const int s = dtrack ? dl[q] : q;
        if (!c->inarena[s] || (!memcmp(&v[s], &w[s], sizeof *v) && ovr(c, v, s) == ovr(c, w, s))) continue;
        int k = slot_events(c, v, s, t8);
        for (int i = 0; i < k; i++) D[nd++] = (dv){t8[i].t, -t8[i].d, t8[i].d > 0, -1};
        k = slot_events(c, w, s, t8);
        for (int i = 0; i < k; i++) D[nd++] = (dv){t8[i].t, t8[i].d, t8[i].d > 0, 1};
    }
    if (nd > 1) qsort(D, (size_t)nd, sizeof *D, cmpdv);
    double cur = 0, pk = 0, ex = 0, tprev = 0;
    int i = 0, j = 0, first = 1;
    if (pfx_b == B && pfx_nb == nb && pfx_target == target) {   /* (from the state before the first of D's times) */
        const double t0 = nd ? D[0].t : 0;
        int lo = 0, hi = nb;
        if (!nd) lo = nb;
        else
            while (lo < hi) { const int m = (lo + hi) / 2; if (B[m].t < t0) lo = m + 1; else hi = m; }
        const pfx_st *q = &pfx[lo];
        cur = q->cur, pk = q->pk, ex = q->ex, tprev = q->tprev, first = q->first, i = lo;
    }
    while (i < nb || j < nd) {
        const double t = j >= nd || (i < nb && B[i].t <= D[j].t) ? B[i].t : D[j].t;
        double a = 0, r = 0;
        int cnt = 0;
        for (; i < nb && B[i].t == t; i++, cnt++)
            if (B[i].d > 0) a += (double)B[i].d;
            else r += (double)B[i].d;
        for (; j < nd && D[j].t == t; j++) {
            cnt += D[j].cnt;
            if (D[j].add) a += (double)D[j].d;
            else r += (double)D[j].d;
        }
        if (!cnt) continue;   /* (a time only v had: none of w's events there) */
        if (!first && cur > target) ex += (cur - target) * (t - tprev);
        first = 0, tprev = t;
        if (cur + a > pk) pk = cur + a;
        cur += a + r;
    }
    if (excess) *excess = ex / (1000.0 * (c->nk + 1));
    return pk;
}
/* w back to v in the slots a candidate wrote (dtrack), and none marked */
static void untouch(sv *w, const sv *v)
{
    for (int i = 0; i < ndl; i++) w[dl[i]] = v[dl[i]], dmark[dl[i]] = 0;
    ndl = 0;
}
/* scoring candidates on w: w a copy of v, the written slots tracked */
static void track_begin(int ns, sv *w, const sv *v)
{
    if (dcap < ns) free(dl), free(dmark), dcap = ns, dl = malloc((size_t)ns * sizeof *dl), dmark = malloc((size_t)ns);
    memset(dmark, 0, (size_t)ns), ndl = 0;
    memcpy(w, v, (size_t)ns * sizeof *w);
    dtrack = 1;
}
static void track_end(sv *w, const sv *v)
{
    untouch(w, v);
    dtrack = 0;
}
/* a candidate's peak: peak_delta (NWC_PLAN_CHECKDELTA=1: and peak() of w, which must give the same numbers) */
static double cand_peak(const pctx *c, const sv *v, const sv *w, double target, double *ex, const ev *B, int nb, dv *D)
{
    static int chk = -1;
    if (chk < 0) chk = getenv("NWC_PLAN_CHECKDELTA") && atoi(getenv("NWC_PLAN_CHECKDELTA"));
    if (dtrack)   /* (the written slots in slot order, as the scan of every slot met them) */
        for (int i = 1; i < ndl; i++)
            for (int k = i; k > 0 && dl[k - 1] > dl[k]; k--) { const int x = dl[k]; dl[k] = dl[k - 1], dl[k - 1] = x; }
    const double pk = peak_delta(c, v, w, target, ex, B, nb, D);
    if (chk) {
        double ex2;
        ev *F = malloc((size_t)(8 * c->ns + 4) * sizeof *F);
        const double pk2 = peak(c, w, target, &ex2, F, nullptr);
        free(F);
        if (pk2 != pk || ex2 != *ex) nwc_fail("plan: peak_delta %.17g %.17g, peak %.17g %.17g", pk, *ex, pk2, ex2);
    }
    return pk;
}

/* every recomputation's inputs at its time, three passes (require changes no slot's mode: the recomputed slots are found
   once, not by three scans of every slot - the scans were 11% of winding train's step-0 host time) */
static void require_res(const pctx *c, sv *v)
{
    static thread_local int *re, cap;
    if (cap < c->ns) free(re), cap = c->ns, re = malloc((size_t)cap * sizeof *re);
    int n = 0;
    for (int r = 0; r < c->ns; r++)
        if (v[r].mode == PM_RE) re[n++] = r;
    for (int pass = 0; pass < 3; pass++)
        for (int i = 0; i < n; i++) {
            const int r = re[i];
            for (int j = 0; j < c->nin[r]; j++) require(c, v, c->in[r][j], v[r].s1, 0);
        }
}
static void apply(const pctx *c, sv *v, int s, int mode)
{
    touch(c, s);
    sv *q = &v[s];
    q->mode = mode;
    q->e1 = q->e0;
    q->e0 = T(q->lastb);
    q->s1 = T(q->cut) - 100;
    /* every recomputation's inputs at its time (this one's, and those an earlier one needed of s) */
    require_res(c, v);
}

/* PM_OFFA (NWC_MEM_OVERLAP): the round trip on a copy stream while the kernels run. The download starts after the last use
   before the gap and holds the buffer until the kernels after it have run about as long as it takes (bytes / PCIe); the
   upload starts that long before the next use (no earlier than the download's end), the kernels waiting for it only there.
   Where the gap is shorter than the copies the wait is the rest (estimated) */
static void apply_m(const pctx *c, sv *v, int s, int mode)
{
    if (mode != PM_OFFA) {
        apply(c, v, s, mode);
        return;
    }
    apply(c, v, s, PM_OFF);
    sv *q = &v[s];
    q->mode = PM_OFFA;
    const double dur = (double)c->bytes[s] / c->bw_pcie;
    int jd = q->lastb + 1;
    while (jd < q->cut && c->kcum[jd] - c->kcum[q->lastb + 1] < dur) jd++;
    int u = q->cut;
    while (u > jd && c->kcum[q->cut] - c->kcum[u] < dur) u--;
    if (jd - 1 > q->lastb) q->e0 = T(jd - 1);
    if (T(u) - 100 < q->s1) q->s1 = T(u) - 100;
    /* (the recomputes' inputs again: one at the moved upload's own time, a copy at T(u) - 100, sorts before the upload, cmpop) */
    require_res(c, v);
}
static int tl_floor(void)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_PLAN_TL") && !strcmp(getenv("NWC_PLAN_TL"), "0"));
    return on;
}
/* its estimated cost: the copies' time the kernels in its gap do not cover, each way, less what the other overlapped copies
   already take of that direction's stream in the gap (a download from the gap's start, an upload ending at its end: the
   full winding net at 192^3 on 16 GB offloaded 26 GB "at +12 ms" without it), and the launches */
static double offa_cost(const pctx *c, const sv *v, int s)
{
    const double dur = (double)c->bytes[s] / c->bw_pcie, g0 = c->kcum[v[s].lastb + 1], g1 = c->kcum[v[s].cut];
    double busy[2] = {0, 0};
    for (int t = 0; t < c->ns; t++) {
        if (t == s || v[t].mode != PM_OFFA) continue;
        const double d = (double)c->bytes[t] / c->bw_pcie, a0 = c->kcum[v[t].lastb + 1], b1 = c->kcum[v[t].cut];
        busy[0] += fmax(0, fmin(a0 + d, g1) - fmax(a0, g0));   /* (its download) */
        busy[1] += fmax(0, fmin(b1, g1) - fmax(b1 - d, g0));   /* (its upload) */
    }
    return fmax(0, dur - (g1 - g0 - busy[0])) + fmax(0, dur - (g1 - g0 - busy[1])) + 1e-5;
}

/* ---- offsets: the buffers placed one at a time, each at an address free over its live range ----
   Orders (NWC_MEM_PACK: a bit each, the smallest arena kept; default 1): 1 biggest first (ties by start), 2 by size times
   lifetime, 4 by start then size, 8 longest lifetime first; placements: the lowest free address (first fit), and best fit (the
   smallest gap that holds it, else the top). The full winding net's training at 192^3 (35.64 GB arena over a 34.4 GB live
   peak): biggest first, first fit, the best of the 8 (35.64; the others 35.66 - 37.49 GB), as under NWC_ACT=mx4 (26.80; 26.80
   - 29.35); random swaps among its 400 largest found none smaller (the gap is one 906 MB buffer) */
typedef struct { size_t b, off; double s, e; } item;
static thread_local int pk_order;   /* (the chooser plans its mixes in threads) */
static int cmpitem(const void *a, const void *b)
{
    const item *x = *(item *const *)a, *y = *(item *const *)b;
    switch (pk_order) {
    case 1: {   /* (size x lifetime) */
        const double ax = (double)x->b * fmin(x->e - x->s, 1e9), ay = (double)y->b * fmin(y->e - y->s, 1e9);
        if (ax != ay) return ax < ay ? 1 : -1;
        break;
    }
    case 2:
        if (x->s != y->s) return x->s < y->s ? -1 : 1;
        break;
    case 3: {
        const double dx = fmin(x->e - x->s, 1e9), dy = fmin(y->e - y->s, 1e9);
        if (dx != dy) return dx < dy ? 1 : -1;
        break;
    }
    default: break;
    }
    return x->b != y->b ? (x->b < y->b) - (x->b > y->b) : (x->s > y->s) - (x->s < y->s);
}
static int cmpoff(const void *a, const void *b)
{
    const item *x = *(item *const *)a, *y = *(item *const *)b;
    return (x->off > y->off) - (x->off < y->off);
}
/* the items placed in the order o (top: the item that set the arena's top, if asked) */
static size_t pack_in(item **o, int n, int best, int *topi)
{
    item **pl = malloc((size_t)(n + 1) * sizeof *pl);
    size_t top = 0;
    int np = 0;
    for (int i = 0; i < n; i++) {
        item *a = o[i];
        /* (pl is kept in offset order, so the items overlapping a in time come in offset order without a sort of
           their own: that sort was 41% of winding train's step-0 host time. The order of equal offsets does not
           change the result: the first of them that fits breaks or records the same gap, the rest end at or past it) */
        size_t at = 0, bat = (size_t)-1, bgap = (size_t)-1;
        for (int j = 0; j < np; j++) {
            const item *q = pl[j];
            if (!(q->s <= a->e && a->s <= q->e)) continue;
            if (q->off >= at + a->b) {
                if (!best) break;
                if (q->off - at < bgap) bgap = q->off - at, bat = at;
            }
            if (q->off + q->b > at) at = q->off + q->b;
        }
        if (best && bat != (size_t)-1) at = bat;
        a->off = at;
        int lo = 0, hi = np;   /* (after the equal offsets) */
        while (lo < hi) { const int m = (lo + hi) / 2; if (pl[m]->off <= at) lo = m + 1; else hi = m; }
        memmove(pl + lo + 1, pl + lo, (size_t)(np - lo) * sizeof *pl), pl[lo] = a, np++;
        if (at + a->b > top) {
            top = at + a->b;
            if (topi) *topi = i;
        }
    }
    free(pl);
    return top;
}
static size_t pack1(item *it, int n, int order, int best)
{
    item **o = malloc((size_t)(n + 1) * sizeof *o);
    for (int i = 0; i < n; i++) o[i] = &it[i];
    pk_order = order;
    qsort(o, (size_t)n, sizeof *o, cmpitem);
    const size_t top = pack_in(o, n, best, nullptr);
    free(o);
    return top;
}
/* NWC_MEM_SEARCH=n: n orders tried after the best of the 8 (a seeded local search: the item that set the top moved earlier,
   or two of the 400 placed first swapped; kept when the arena is no larger) - the offsets only, the same every run. mega2's
   P512 training at 12G (a4t): the live peak 92.6 B/vox, packed 106.9 -> 99.6 in 7000 orders */
/* (each try placed from where its order first differs from the kept one, the kept placement's prefix taken as it was - the
   placements of the first m items do not depend on the rest - and stopped once its top passes the kept top, the top only
   growing: the same offsets and top as placing every try whole, a third less time on mega2's P512 distill plan) */
/* o[m..n) placed after a prefix already placed: pl its items in offset order (np), top / ti its top and the top's
   position; the top returned (past lim: stopped there, the rest unplaced); rt / rti: the running top and its position at
   each position */
static size_t pack_from(item **o, int n, int m, int best, item **pl, int np, size_t top, int ti, size_t lim, int *topi, size_t *rt, int *rti)
{
    for (int i = m; i < n; i++) {
        item *a = o[i];
        /* (pl is kept in offset order, so the items overlapping a in time come in offset order without a sort of
           their own: that sort was 41% of winding train's step-0 host time. The order of equal offsets does not
           change the result: the first of them that fits breaks or records the same gap, the rest end at or past it) */
        size_t at = 0, bat = (size_t)-1, bgap = (size_t)-1;
        for (int j = 0; j < np; j++) {
            const item *q = pl[j];
            if (!(q->s <= a->e && a->s <= q->e)) continue;
            if (q->off >= at + a->b) {
                if (!best) break;
                if (q->off - at < bgap) bgap = q->off - at, bat = at;
            }
            if (q->off + q->b > at) at = q->off + q->b;
        }
        if (best && bat != (size_t)-1) at = bat;
        a->off = at;
        int lo = 0, hi = np;   /* (after the equal offsets) */
        while (lo < hi) { const int h = (lo + hi) / 2; if (pl[h]->off <= at) lo = h + 1; else hi = h; }
        memmove(pl + lo + 1, pl + lo, (size_t)(np - lo) * sizeof *pl), pl[lo] = a, np++;
        if (at + a->b > top) {
            top = at + a->b, ti = i;
            if (top > lim) return top;
        }
        if (rt) rt[i] = top, rti[i] = ti;
    }
    if (topi) *topi = ti;
    return top;
}
static size_t pack_search(item *it, int n, int order, int best, size_t cur, long iters)
{
    const size_t nn = (size_t)(n + 1);
    item **o = malloc(nn * sizeof *o), **p = malloc(nn * sizeof *p), **opl = malloc(nn * sizeof *opl), **pl = malloc(nn * sizeof *pl);
    size_t *rt = malloc(nn * sizeof *rt), *rt2 = malloc(nn * sizeof *rt2), *off = malloc(nn * sizeof *off);   /* off, pos: the kept placement's, by item */
    int *rti = malloc(nn * sizeof *rti), *rti2 = malloc(nn * sizeof *rti2), *pos = malloc(nn * sizeof *pos);
    for (int i = 0; i < n; i++) o[i] = &it[i];
    pk_order = order;
    qsort(o, (size_t)n, sizeof *o, cmpitem);
    int ti = 0, tj = 0;
    size_t t = pack_from(o, n, 0, best, pl, 0, 0, 0, (size_t)-1, &ti, rt, rti);
    memcpy(opl, pl, sizeof *pl * (size_t)n);
    for (int i = 0; i < n; i++) pos[o[i] - it] = i, off[o[i] - it] = o[i]->off;
    uint64_t r = 0x9e3779b97f4a7c15ull;
    const int big = n < 400 ? n : 400;
    for (long k = 0; k < iters && n > 1; k++) {
        int m;
        r ^= r << 13, r ^= r >> 7, r ^= r << 17;
        if (r & 1) {   /* (the top's item placed earlier) */
            const int j = (int)((r >> 1) % (uint64_t)(ti + 1));
            if (j == ti) continue;   /* (the kept order itself: kept as it is) */
            memcpy(p, o, sizeof *p * (size_t)n);
            item *a = p[ti];
            memmove(p + j + 1, p + j, sizeof *p * (size_t)(ti - j)), p[j] = a;
            m = j;
        } else {   /* (two of the 400 placed first swapped) */
            const int a = (int)((r >> 1) % (uint64_t)big), b = (int)((r >> 21) % (uint64_t)big);
            if (a == b) continue;
            memcpy(p, o, sizeof *p * (size_t)n);
            item *x = p[a];
            p[a] = p[b], p[b] = x;
            m = a < b ? a : b;
        }
        int np = 0;   /* (p[0..m) = o[0..m), placed as the kept order placed them) */
        for (int q = 0; q < n; q++)
            if (pos[opl[q] - it] < m) pl[np++] = opl[q];
        for (int q = 0; q < m; q++) o[q]->off = off[o[q] - it];
        const size_t u = pack_from(p, n, m, best, pl, np, m ? rt[m - 1] : 0, m ? rti[m - 1] : 0, t, &tj, rt2, rti2);
        if (u <= t) {
            t = u, ti = tj;
            memcpy(o, p, sizeof *o * (size_t)n), memcpy(opl, pl, sizeof *pl * (size_t)n);
            memcpy(rt + m, rt2 + m, sizeof *rt * (size_t)(n - m)), memcpy(rti + m, rti2 + m, sizeof *rti * (size_t)(n - m));
            for (int q = m; q < n; q++) pos[o[q] - it] = q, off[o[q] - it] = o[q]->off;
        }
    }
    if (t <= cur)   /* (its offsets left in it[]) */
        for (int i = 0; i < n; i++) it[i].off = off[i];
    free(o), free(p), free(opl), free(pl), free(rt), free(rt2), free(off), free(rti), free(rti2), free(pos);
    return t;
}
/* The search's answers kept (NWC_MEM_SEARCH): a program's builds pack the same items again (distill: ~11 searches a build,
   several the same), and every run of it does. Keyed by two hashes of everything the search reads - the items' sizes and
   live ranges, the order and placement it starts from, the arena to beat, the tries - the top and the offsets (when it beat
   that arena) kept in this process and in <cache>/mempack (a few hundred kB a program), shipped in the warm bundles
   (warmash.sh): a pod's first build finds a search another run on that device made. */
static void pack_key(const item *it, int n, int order, int best, size_t cur, long iters, uint64_t key[2])
{
    uint64_t h = 1469598103934665603ull, g = 0x84222325cbf29ce4ull;
    const uint64_t hd[5] = {(uint64_t)n, (uint64_t)order, (uint64_t)best, (uint64_t)cur, (uint64_t)iters};
    for (int i = 0; i < 5 + 3 * n; i++) {
        uint64_t w;
        if (i < 5) w = hd[i];
        else {
            const item *a = &it[(i - 5) / 3];
            const int f = (i - 5) % 3;
            if (f == 0) w = (uint64_t)a->b;
            else memcpy(&w, f == 1 ? &a->s : &a->e, sizeof w);
        }
        for (int k = 0; k < 8; k++, w >>= 8) h = (h ^ (w & 255)) * 1099511628211ull, g = (g ^ (w & 255)) * 0x100000001b3ull + 0x9e3779b97f4a7c15ull;
    }
    key[0] = h, key[1] = g;
}
typedef struct pmemo { uint64_t key[2]; int n, have; size_t t, *off; struct pmemo *next; } pmemo;
static pmemo *pmemos;
static pthread_mutex_t pmemo_mu = PTHREAD_MUTEX_INITIALIZER;
static char *pack_memo_path(const uint64_t key[2])
{
    char k[40];
    snprintf(k, sizeof k, "%016llx%016llx", (unsigned long long)key[0], (unsigned long long)key[1]);
    return nwc_cache_dev_path("mempack", k);
}
static int pack_memo_on(void)
{
    const char *e = getenv("NWC_MEM_MEMO");   /* (0: searched every time) */
    return !e || atoi(e) != 0;
}
static int pack_memo_get(const uint64_t key[2], item *it, int n, size_t *t)
{
    if (!pack_memo_on()) return 0;
    pthread_mutex_lock(&pmemo_mu);
    for (pmemo *m = pmemos; m; m = m->next)
        if (m->key[0] == key[0] && m->key[1] == key[1] && m->n == n) {
            *t = m->t;
            if (m->have)
                for (int i = 0; i < n; i++) it[i].off = m->off[i];
            pthread_mutex_unlock(&pmemo_mu);
            return 1;
        }
    pthread_mutex_unlock(&pmemo_mu);
    char *path = pack_memo_path(key);
    FILE *f = fopen(path, "rb");
    free(path);
    if (!f) return 0;
    uint64_t h[5];   /* (the keys, n, have, the top) */
    int ok = fread(h, sizeof h, 1, f) == 1 && h[0] == key[0] && h[1] == key[1] && h[2] == (uint64_t)n && h[3] <= 1;
    size_t *off = ok && h[3] ? malloc(sizeof *off * (size_t)(n + 1)) : nullptr;
    if (ok && h[3]) ok = fread(off, sizeof *off, (size_t)n, f) == (size_t)n;
    fclose(f);
    if (!ok) return free(off), 0;
    *t = (size_t)h[4];
    if (h[3])
        for (int i = 0; i < n; i++) it[i].off = off[i];
    free(off);
    return 1;
}
static void pack_memo_put(const uint64_t key[2], const item *it, int n, size_t t, int have)
{
    if (!pack_memo_on()) return;
    pmemo *m = calloc(1, sizeof *m);
    m->key[0] = key[0], m->key[1] = key[1], m->n = n, m->have = have, m->t = t;
    if (have) {
        m->off = malloc(sizeof *m->off * (size_t)(n + 1));
        for (int i = 0; i < n; i++) m->off[i] = it[i].off;
    }
    pthread_mutex_lock(&pmemo_mu);
    m->next = pmemos, pmemos = m;
    pthread_mutex_unlock(&pmemo_mu);
    char *path = pack_memo_path(key), tp[1400];
    FILE *f = nwc_cache_wopen(path, tp, sizeof tp);
    if (f) {
        const uint64_t h[5] = {key[0], key[1], (uint64_t)n, (uint64_t)have, (uint64_t)t};
        fwrite(h, sizeof h, 1, f);
        if (have) fwrite(m->off, sizeof *m->off, (size_t)n, f);
        nwc_cache_wclose(f, tp, path);
    }
    free(path);
}
static size_t pack(item *it, int n)
{
    const char *e = getenv("NWC_MEM_PACK");
    /* (every order, the smallest kept: winding's 192^3 training, auto and mx4, packed smallest biggest first, first fit; megadv
       M3's per-crop programs (MEGADV_CROPS=2) 13.58 -> 12.55 and 12.87 -> 12.74 GB by order 3. NWC_MEM_PACK=1: order 0 alone) */
    const int orders = e ? atoi(e) & 15 : 15;
    const char *dp = getenv("NWC_MEM_DUMP");   /* (the items, for packing offline: size start end a line) */
    FILE *df = dp ? fopen(dp, "a") : nullptr;
    if (df) {
        fprintf(df, "# %d\n", n);
        for (int i = 0; i < n; i++) fprintf(df, "%zu %.17g %.17g\n", it[i].b, it[i].s, it[i].e);
        fclose(df);
    }
    size_t best = (size_t)-1;
    size_t *off = malloc(sizeof *off * (size_t)(n + 1));
    int bo = 0, bb = 0;
    for (int o = 0; o < 4; o++)
        for (int bf = 0; bf < 2; bf++) {
            if (!(orders & (1 << o)) && !(o == 0 && !orders)) continue;
            const size_t t = pack1(it, n, o, bf);
            if (nwc_mem_report()) fprintf(stderr, "nwc mem pack: order %d %s fit: %.1f MB\n", o, bf ? "best" : "first", (double)t / 1e6);
            if (t < best) {
                best = t, bo = o, bb = bf;
                for (int i = 0; i < n; i++) off[i] = it[i].off;
            }
        }
    const char *ms = getenv("NWC_MEM_SEARCH");
    const long iters = ms ? atol(ms) : 0;
    size_t t = (size_t)-1;
    int memo = 0;
    double st = 0;
    if (iters > 0) {   /* (the search's answer for these items found again: pack_memo) */
        uint64_t key[2];
        pack_key(it, n, bo, bb, best, iters, key);
        const double s0 = nwc_wall();
        memo = pack_memo_get(key, it, n, &t);
        if (!memo) {
            t = pack_search(it, n, bo, bb, best, iters);
            pack_memo_put(key, it, n, t, t <= best);
        }
        st = nwc_wall() - s0;
    }
    if (iters > 0 && nwc_mem_report())
        fprintf(stderr, "nwc mem pack: searched %ld orders: %.1f -> %.1f MB (%s, %.1f s)\n", iters, (double)best / 1e6, (double)(t < best ? t : best) / 1e6,
                memo ? "remembered" : "searched", st);
    if (t <= best) best = t;
    else
        for (int i = 0; i < n; i++) it[i].off = off[i];
    free(off);
    if (nwc_mem_report()) {   /* (the placement's fingerprint: two runs or builds that should pack alike compared) */
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < n; i++) h = (h ^ it[i].off) * 1099511628211ull;
        fprintf(stderr, "nwc mem pack: %d buffers, offsets %016llx\n", n, (unsigned long long)h);
    }
    if (getenv("NWC_PACK_CHECK")) {   /* (debugging: no two buffers live at once share an address) */
        int bad = 0;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                if (it[i].s <= it[j].e && it[j].s <= it[i].e && it[i].off < it[j].off + it[j].b && it[j].off < it[i].off + it[i].b && bad++ < 10)
                    fprintf(stderr, "nwc pack check: items %d [%zu, +%zu) %g..%g and %d [%zu, +%zu) %g..%g overlap\n", i, it[i].off, it[i].b, it[i].s, it[i].e, j,
                            it[j].off, it[j].b, it[j].s, it[j].e);
        fprintf(stderr, "nwc pack check: %d items, %d overlaps\n", n, bad);
    }
    return best;
}

static void join_over(const pctx *c, const sv *v, item *it, const int *first, const int *last, int *top, int n)
{
    for (int i = 0; i < n; i++) top[i] = i;
    for (int j = 0; j < c->novl; j++) {
        const int b = c->ovl[j], a = ovr(c, v, b);
        if (a < 0) continue;
        const int ia = top_of(top, last[a]), ib = first[b];
        it[ia].e = fmax(it[ia].e, it[ib].e), it[ib].b = 0, top[ib] = ia;
    }
}
/* the packed arena of a plan (offsets not kept) */
static size_t packed(const pctx *c, const sv *v)
{
    item *it = malloc((size_t)(3 * c->ns + 1) * sizeof *it);
    int n = 0, *first = malloc(3 * (size_t)(3 * c->ns + 1) * sizeof *first), *lst = first + 3 * c->ns + 1, *top = lst + 3 * c->ns + 1;
    for (int s = 0; s < c->ns; s++) {
        if (!c->inarena[s]) continue;
        first[s] = lst[s] = n;
        it[n++] = (item){c->bytes[s], 0, c->pinned[s] ? -1e300 : v[s].s0, c->pinned[s] ? 1e300 : e0x(&v[s])};
        if (v[s].mode) lst[s] = n, it[n++] = (item){c->bytes[s], 0, v[s].s1, v[s].e1};
        if (v[s].mode == PM_CMP) it[n++] = (item){cmp_bytes(c, s), 0, v[s].e0 + 1, v[s].s1};
    }
    join_over(c, v, it, first, lst, top, n);
    const size_t r = pack1(it, n, 0, 0);
    free(it), free(first);
    return r;
}

/* ---- the program rewritten: new slots, kernels duplicated, loads remapped, transfers ---- */
/* (the pool rebuilt; a kernel's original pool is left alone: a later recompute copies its writer from p->k, rewrite frees
   them at its end) */
static void remap_pool(xpool *x, const int *map, int own)
{
    xpool q;
    x_remap(&q, x, map);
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

int nwc_plan_last_over;   /* (the maps of the last plan that are stored over an input: tests) */
/* the program's offsets: items it[s] a slot's first live range, nslot[s] (none: null) its second, packed */
static void place(const pctx *c, const sv *v, item *it, const int *nslot, int nall)
{
    jprog *p = c->p;
    int *first = malloc(3 * (size_t)(nall + 1) * sizeof *first), *lst = first + nall + 1, *top = lst + nall + 1;
    for (int s = 0; s < c->ns; s++) first[s] = s, lst[s] = nslot && v[s].mode ? nslot[s] : s;
    nwc_plan_last_over = 0;
    for (int j = 0; j < c->novl; j++) nwc_plan_last_over += ovr(c, v, c->ovl[j]) >= 0;
    join_over(c, v, it, first, lst, top, nall);
    p->arena_bytes = pack(it, nall);
    for (int s = 0; s < nall; s++)
        if (s >= c->ns || c->inarena[s]) p->slot[s].off = it[top_of(top, s)].off;
    free(first);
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
    int *cslot = malloc((size_t)ns * sizeof *cslot), nc = 0;   /* (a compressed copy: PM_CMP) */
    for (int s = 0; s < ns; s++) cslot[s] = v[s].mode == PM_CMP ? ns + nv + np + nc++ : -1;
    if (getenv("NWC_PLAN_WHY"))   /* (each compressed buffer: what it is, its writer and readers) */
        for (int s = 0; s < ns; s++) {
            if (cslot[s] < 0) continue;
            const kern *w = &p->k[c->writer[s]];
            fprintf(stderr, "nwc plan cmp: b%d %.1f MB numel %lld cl %lld dt %d writer k%d kind %d dw %d part %d nst %d (%s) uses %d gap k%d..k%d:", s, c->bytes[s] / 1e6,
                    (long long)p->slot[s].numel, (long long)p->slot[s].cl, (int)p->slot[s].dt, c->writer[s], w->kind, w->dw, w->part, w->nst, w->lop ? w->lop : "?", c->nuse[s],
                    v[s].lastb, v[s].cut);
            for (int u = 0; u < c->nuse[s] && u < 8; u++) fprintf(stderr, " k%d/%d%s", c->use[s][u], p->k[c->use[s][u]].kind, kwrote(p, &p->k[c->use[s][u]], s) ? "w" : "");
            fprintf(stderr, "\n");
        }
    p->slot = realloc(p->slot, (size_t)(ns + nv + np + nc) * sizeof *p->slot);
    for (int s = 0; s < ns; s++) {
        if (v[s].mode) p->slot[nslot[s]] = p->slot[s], p->slot[nslot[s]].node = nullptr;
        if (pslot[s] >= 0) p->slot[pslot[s]] = p->slot[re_part(c, v, s)], p->slot[pslot[s]].node = nullptr;
        if (cslot[s] >= 0)
            p->slot[cslot[s]] = cmp_fp8() ? (jslot){.kind = SB_TEMP, .dt = (nt_dtype)ST_MX8, .numel = p->slot[s].numel, .cl = 32}
                                          : (jslot){.kind = SB_TEMP, .dt = (nt_dtype)ST_BF16, .numel = p->slot[s].numel};
    }
    const int nall = ns + nv + np + nc;
    p->nslot = nall;
    nwc_plan_last_rp = np, nwc_plan_last_rpg = 0;
    for (int s = 0; s < ns; s++) nwc_plan_last_rpg += pslot[s] >= 0 && p->k[c->writer[s]].kind == K_GEMM;
    /* the operations in time order */
    op *ops = malloc((size_t)(nk + 3 * ns + 1) * sizeof *ops);
    int no = 0;
    for (int i = 0; i < nk; i++) ops[no++] = (op){T(i), 0, i};
    for (int s = 0; s < ns; s++) {
        if (v[s].mode == PM_RE) ops[no++] = (op){v[s].s1, 1, s};
        if (v[s].mode == PM_OFF || v[s].mode == PM_OFFA) ops[no++] = (op){T(v[s].lastb) + 1, 2, s}, ops[no++] = (op){v[s].s1, 3, s};
        if (v[s].mode == PM_CMP) ops[no++] = (op){T(v[s].lastb) + 1, 4, s}, ops[no++] = (op){v[s].s1, 5, s};
    }
    qsort(ops, (size_t)no, sizeof *ops, cmpop);
    /* every kernel reads the version of each slot live at its time */
    int *map = malloc((size_t)nall * sizeof *map);
    kern *nk2 = calloc((size_t)(no + 1), sizeof *nk2);
    double *kt = malloc((size_t)(no + 1) * sizeof *kt), *ktm = malloc((size_t)(no + 1) * sizeof *ktm);   /* (ktm: a new kernel's time) */
    int nkn = 0, nxf = 0;
    char *remapped = calloc((size_t)nk + 1, 1);   /* (type 0 kernels given a pool of their own) */
    jxfer *xf = calloc((size_t)(2 * ns + 1), sizeof *xf);
    size_t hoff = 0;
    for (int o = 0; o < no; o++) {
        const double t = ops[o].t;
        for (int s = 0; s < nall; s++) map[s] = -1;
        for (int s = 0; s < ns; s++)
            if (v[s].mode && !(t >= v[s].s0 && t <= v[s].e0) && t >= v[s].s1) map[s] = nslot[s];
        if (ops[o].type >= 4) {   /* PM_CMP: s to its bf16 copy after its last use before the gap, back before the next */
            const int s = ops[o].a, from = ops[o].type == 4 ? s : cslot[s], to = ops[o].type == 4 ? cslot[s] : nslot[s];
            kern k = {.kind = K_MAP, .out = to, .rank = 1, .shape = {p->slot[s].numel}, .aux = -1};
            k.p.prog = p, k.p.vext[0] = p->slot[s].numel;
            if (ops[o].type == 4 && cmp_fp8()) {   /* (to e4m3: the stored-format writer, a block of 32 a thread - lower.c qst_kernel) */
                k.kind = K_QST, k.rank = 2, k.shape[0] = p->slot[s].numel / 32, k.shape[1] = 1, k.nred = 1, k.red[0] = 32;
                k.p.vext[0] = k.shape[0], k.p.vext[1] = 1, k.p.vext[2] = 32;
                k.dc[0] = NT_FMT_MX8, k.dc[1] = 0, k.dc[2] = 32, k.dc[3] = 1;
                k.root = x_load(&k.p, from, x_bin(&k.p, B_ADD, x_bin(&k.p, B_MUL, x_var(&k.p, 0), x_ci(&k.p, 32)), x_var(&k.p, 2)));
            } else k.root = x_load(&k.p, from, x_var(&k.p, 0));
            k.rbytes = (cmp_fp8() ? 4 + 33.0 / 32 : 6.0) * (double)p->slot[s].numel;
            kt[nkn] = k.rbytes / 700e9 + 3e-6;
            ktm[nkn] = t;
            nk2[nkn++] = k;
        } else if (ops[o].type == 0 || ops[o].type == 1) {
            kern k;
            if (ops[o].type == 0) k = p->k[ops[o].a];
            else {   /* a copy of the writer, its statistics (atomics another kernel zeroes) left out */
                const int s = ops[o].a;
                k = p->k[c->writer[s]];
                xpool q;
                x_clone(&q, &k.p);
                k.p = q;
                k.nst = 0, k.shs1 = 0, k.part = pslot[s] >= 0 ? pslot[s] + 1 : 0;
                k.lop = k.lop ? strdup(k.lop) : nullptr;   /* (its own: nwc_prog_free frees each kernel's; NWC_PERFLINT's net op) */
                map[s] = nslot[s];
                k.out = nslot[s];
            }
            int any = 0;
            for (int s = 0; s < ns; s++) any |= map[s] >= 0;
            if (any) remap_kern(&k, map, ops[o].type == 1);
            if (any && ops[o].type == 0) remapped[ops[o].a] = 1;
            if (ops[o].type == 0 && k.out < ns && map[k.out] >= 0) k.out = map[k.out];
            kt[nkn] = c->kt[ops[o].type == 0 ? ops[o].a : c->writer[ops[o].a]];
            ktm[nkn] = t;
            nk2[nkn++] = k;
        } else {
            const int s = ops[o].a;
            jxfer *x = &xf[nxf++];
            x->at = -1, x->dir = ops[o].type == 2 ? 0 : 1, x->slot = ops[o].type == 2 ? s : nslot[s], x->bytes = nwc_slot_bytes(&p->slot[s]);
            x->join = v[s].mode == PM_OFFA ? s : -1;   /* (the slot, for now: its kernel index below) */
            if (x->dir == 0) x->hoff = hoff, hoff += al(x->bytes);
            else
                for (int j = 0; j < nxf - 1; j++)
                    if (xf[j].dir == 0 && xf[j].slot == s) x->hoff = xf[j].hoff;
            ops[o].a = nxf - 1;
        }
    }
    /* transfers run before the next kernel */
    for (int o = 0, kn = 0; o < no; o++) {
        if (ops[o].type <= 1 || ops[o].type >= 4) kn++;
        else xf[ops[o].a].at = kn;
    }
    /* (PM_OFFA: a download joined before the first kernel past its buffer's hold, an upload before the first kernel reading it) */
    for (int j = 0; j < nxf; j++) {
        jxfer *x = &xf[j];
        if (x->join < 0) continue;
        const int s = x->join;
        int kn = x->at;
        if (x->dir == 0)
            while (kn < nkn && ktm[kn] <= v[s].e0) kn++;
        else
            for (int found = 0; kn < nkn && !found; kn += !found) {
                int sl[256];
                const int n = nwc_kslots(p, &nk2[kn], sl);
                for (int q = 0; q < n; q++) found |= sl[q] == nslot[s];
            }
        x->join = kn;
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
        int *fw = malloc((size_t)(nall + 1) * sizeof *fw);   /* (and the compressed copies, PM_CMP) */
        for (int s = ns; s < nall; s++) fw[s] = INT_MAX;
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
    /* NWC_PLAN_CHECK=1 with NWC_PLAN_WHO=b (debugging): a slot of the rewritten program, what it is, its transfers, writers and readers */
    if (getenv("NWC_PLAN_CHECK") && strcmp(getenv("NWC_PLAN_CHECK"), "0")) {
        const char *who = getenv("NWC_PLAN_WHO");   /* (a slot of the rewritten program: what it is, who writes and reads it) */
        if (who && *who == 'k') {   /* (k<i>: kernel i's buffers, which version of which) */
            const int i = atoi(who + 1);
            if (i >= 0 && i < nkn) {
                int sl[256];
                const int n = nwc_kslots(p, &nk2[i], sl);
                fprintf(stderr, "nwc plan who k%d (time %.0f, kind %d, out b%d): %s\n", i, ktm[i], nk2[i].kind, nk2[i].out, nk2[i].lop ? nk2[i].lop : "?");
                for (int q = 0; q < n; q++) {
                    int o2 = -1, k2 = 0;
                    for (int s2 = 0; s2 < ns && o2 < 0; s2++)
                        if (sl[q] == s2) o2 = s2;
                        else if (nslot[s2] == sl[q]) o2 = s2, k2 = 1;
                        else if (pslot[s2] == sl[q]) o2 = s2, k2 = 2;
                        else if (cslot[s2] == sl[q]) o2 = s2, k2 = 3;
                    if (o2 >= 0)
                        fprintf(stderr, "  b%d: %s of b%d (%.1f MB, %s), mode %d, writer %d, lastb %d cut %d, s0 %.0f e0 %.0f s1 %.0f e1 %.0f\n", sl[q],
                                (const char *[]){"original", "second version", "partials", "compressed"}[k2], o2, (double)c->bytes[o2] * 1e-6,
                                c->writer[o2] >= 0 && p->k[c->writer[o2]].lop ? p->k[c->writer[o2]].lop : "?", v[o2].mode, c->writer[o2],
                                v[o2].lastb, v[o2].cut, v[o2].s0, v[o2].e0, v[o2].s1, v[o2].e1);
                }
            }
        } else if (who) {
            const int t = atoi(who);
            int o = -1, kind = t < ns ? 0 : t < ns + nv ? 1 : t < ns + nv + np ? 2 : 3;
            for (int s2 = 0; s2 < ns; s2++)
                if (t < ns ? s2 == t : (nslot[s2] == t || pslot[s2] == t || cslot[s2] == t)) o = s2;
            fprintf(stderr, "nwc plan who b%d: %s of b%d", t, (const char *[]){"original", "second version", "partials", "compressed"}[kind], o);
            if (o >= 0)
                fprintf(stderr, " (mode %d, bytes %zu, writer %d, lastb %d cut %d, s0 %.0f e0 %.0f s1 %.0f e1 %.0f)", v[o].mode, c->bytes[o], c->writer[o],
                        v[o].lastb, v[o].cut, v[o].s0, v[o].e0, v[o].s1, v[o].e1);
            fprintf(stderr, "\n");
            for (int j = 0; j < nxf; j++)
                if (xf[j].slot == t || (o >= 0 && xf[j].slot == o))
                    fprintf(stderr, "  transfer %d: %s b%d before kernel %d, join %d, host %zu\n", j, xf[j].dir ? "upload" : "download", xf[j].slot, xf[j].at, xf[j].join, xf[j].hoff);
            for (int i = 0; i < nkn; i++) {
                int sl[256], rd = 0;
                const int n = nwc_kslots(p, &nk2[i], sl);
                for (int q = 0; q < n; q++) rd |= sl[q] == t;
                if (rd || nk2[i].out == t) fprintf(stderr, "  kernel %d (time %.0f, kind %d dw %d part %d wpart %d nst %d, %s): %s\n", i, ktm[i], nk2[i].kind, nk2[i].dw, nk2[i].part,
                                                   nk2[i].wpart, nk2[i].nst, nk2[i].lop ? nk2[i].lop : "?", nk2[i].out == t ? "writes" : "reads");
                if (nk2[i].out == t)   /* (the writer's buffers: which version of which, its live ranges) */
                    for (int q = 0; q < n; q++) {
                        int o2 = -1, k2 = 0;
                        for (int s2 = 0; s2 < ns && o2 < 0; s2++)
                            if (sl[q] == s2) o2 = s2;
                            else if (nslot[s2] == sl[q]) o2 = s2, k2 = 1;
                            else if (pslot[s2] == sl[q]) o2 = s2, k2 = 2;
                            else if (cslot[s2] == sl[q]) o2 = s2, k2 = 3;
                        if (o2 >= 0)
                            fprintf(stderr, "    b%d: %s of b%d, mode %d, writer %d, s0 %.0f e0 %.0f s1 %.0f e1 %.0f\n", sl[q], (const char *[]){"original", "second version", "partials", "compressed"}[k2],
                                    o2, v[o2].mode, c->writer[o2], v[o2].s0, v[o2].e0, v[o2].s1, v[o2].e1);
                    }
            }
        }
    }
    /* offsets: the versions' live ranges in the new order */
    item *it = calloc((size_t)(nall + 1), sizeof *it);
    for (int s = 0; s < ns; s++) {
        if (!c->inarena[s]) continue;
        it[s] = (item){c->bytes[s], 0, c->pinned[s] ? -1e300 : v[s].s0, c->pinned[s] ? 1e300 : e0x(&v[s])};
        if (v[s].mode) it[nslot[s]] = (item){c->bytes[s], 0, v[s].s1, v[s].e1};
        /* (the partials' size from their own slot: re_part reads the writer from p->k, by now the rewritten kernels - another
           kernel there, the size 0 or another's, and the partials packed over live buffers: a recomputed split-K GEMM's partials
           at the arena's start under NWC_MEM_OVERLAP, winding 128^3 at 5G, its losses off and differing run to run) */
        if (pslot[s] >= 0) it[pslot[s]] = (item){al(nwc_slot_bytes(&p->slot[pslot[s]])), 0, v[s].s1, v[s].s1};
        if (cslot[s] >= 0) it[cslot[s]] = (item){cmp_bytes(c, s), 0, v[s].e0 + 1, v[s].s1};
    }
    for (int s = ns; s < nall; s++)   /* (a new slot packed at size 0 would sit over live buffers) */
        if (it[s].b < nwc_slot_bytes(&p->slot[s])) nwc_fail("plan: slot %d (of %d new) packed at %zu bytes, %zu wanted", s, nall - ns, it[s].b, nwc_slot_bytes(&p->slot[s]));
    /* (slots outside the arena get no item: size 0, never in conflict) */
    place(c, v, it, nslot, nall);
    nwc_plan_last_cmpshare = 0;
    for (int s = 0; s < ns; s++) {   /* (a compressed slot's bytes, while its copy reads them, are no other buffer's) */
        if (cslot[s] < 0) continue;
        const double tc = v[s].e0 + 1;
        for (int j = 0; j < nall; j++)
            if (j != s && it[j].b && it[j].s <= tc && tc <= it[j].e && it[j].off < it[s].off + c->bytes[s] && it[s].off < it[j].off + it[j].b) {
                nwc_plan_last_cmpshare++;
                break;
            }
    }
    if (nwc_plan_last_cmpshare && getenv("NWC_PLAN_VERBOSE"))
        fprintf(stderr, "nwc plan: %d compressed buffers share bytes with a buffer live at their copy\n", nwc_plan_last_cmpshare);
    if (getenv("NWC_PLAN_WHO") && getenv("NWC_PLAN_CHECK")) {   /* (and the buffers sharing its memory: their live ranges) */
        const int t = atoi(getenv("NWC_PLAN_WHO"));
        if (t >= 0 && t < nall && it[t].b) {
            fprintf(stderr, "nwc plan who b%d: at %zu..%zu, live %.0f..%.0f; sharing its memory:\n", t, it[t].off, it[t].off + it[t].b, it[t].s, it[t].e);
            for (int s = 0; s < nall; s++)
                if (s != t && it[s].b && it[s].off < it[t].off + it[t].b && it[t].off < it[s].off + it[s].b)
                    fprintf(stderr, "  b%d at %zu..%zu, live %.0f..%.0f%s\n", s, it[s].off, it[s].off + it[s].b, it[s].s, it[s].e,
                            s >= ns ? " (a second version, partials or copy)" : "");
        }
    }
    free(it), free(map), free(nslot), free(pslot), free(cslot), free(ops), free(kt), free(ktm);
}

/* ---- NWC_MEM_REPORT: what the step's device memory holds at its live peak ----
   Each arena buffer live at the peak by role: inputs; integer / index buffers (never shared); workspaces (split-K and block
   partials, fused statistics); the optimiser's results (the parameters' and their state's new values, kept to the end of the
   step and copied over); gradients and optimiser temporaries (read by a kernel writing an optimiser result); stashed (a gap
   of 3 or more kernels across the peak: kept from a forward kernel for one far later, activation checkpointing's targets);
   working (read within 2 kernels of the peak). The persistent tensors by name (the optimiser's moments: ".m", ".v").
   The 12 largest stashed buffers with the net op that wrote them. Fragmentation: the arena less the live peak. */
enum { MR_INPUT, MR_INT, MR_WS, MR_OPTOUT, MR_OUT, MR_GRAD, MR_STASH, MR_WORK, MR_CMP, MR_N };
static const char *const mr_name[MR_N] = {"inputs", "integer/index", "workspace", "optimiser results", "outputs",
                                           "gradients+opt temps", "stashed for later", "working set", "bf16 copies (compress)"};
int nwc_mem_report(void)
{
    static int on = -1;
    if (on < 0) on = getenv("NWC_MEM_REPORT") ? atoi(getenv("NWC_MEM_REPORT")) : 0;   /* (2: every buffer live at the peak) */
    return on;
}
static const size_t *cmpsz_by;
static int cmpsz(const void *a, const void *b)
{
    const int x = *(const int *)a, y = *(const int *)b;
    return (cmpsz_by[x] < cmpsz_by[y]) - (cmpsz_by[x] > cmpsz_by[y]);
}
static void mem_report(const pctx *c, const sv *v, const char *what, size_t arena)
{
    const jprog *p = c->p;
    const int ns = c->ns, nk = c->nk;
    char *ws = calloc((size_t)ns + 1, 1), *optk = calloc((size_t)nk + 1, 1);
    int8_t *root = malloc((size_t)ns + 1);
    memset(root, -1, (size_t)ns + 1);
    for (int r = 0; r < p->nroot; r++) root[p->root[r].slot] = (int8_t)p->root[r].kind;
    for (int i = 0; i < nk; i++) {
        const kern *k = &p->k[i];
        for (int j = 0; j < k->nst; j++) ws[k->sts[j]] = 1;
        if (k->shs1) ws[k->shs1 - 1] = 1;
        if (k->part) ws[k->part - 1] = 1;
        if (k->wpart) ws[k->wpart - 1] = 1;
        optk[i] = root[k->out] == 1;
        for (int j = 0; j < k->nxo; j++) optk[i] |= root[k->xo[j]] == 1;
    }
    /* the peak */
    ev *E = malloc((size_t)(8 * ns + 4) * sizeof *E);
    double tpk = 0;
    const double pk = peak(c, v, 0, nullptr, E, &tpk);
    const int kpk = (int)(tpk / 1000);
    double by[MR_N] = {0};
    int cnt[MR_N] = {0};
    int *st = malloc(((size_t)ns + 1) * sizeof *st), nst = 0;
    for (int s = 0; s < ns; s++) {
        if (!c->inarena[s]) continue;
        if (v[s].mode == PM_CMP && tpk >= v[s].e0 + 1 && tpk < v[s].s1) {   /* (its bf16 copy held across the gap) */
            by[MR_CMP] += (double)cmp_bytes(c, s), cnt[MR_CMP]++;
            if (nwc_mem_report() > 1) fprintf(stderr, "nwc mem   copy %8.1f MB of %s\n", cmp_bytes(c, s) / 1e6, c->writer[s] >= 0 && p->k[c->writer[s]].lop ? p->k[c->writer[s]].lop : "?");
            continue;
        }
        const int live = (tpk >= v[s].s0 && tpk <= v[s].e0 + 1e-6) || (v[s].mode && tpk >= v[s].s1 && tpk <= v[s].e1 + 1e-6) || c->pinned[s];
        if (!live) continue;
        int r;
        if (p->slot[s].kind == SB_INPUT) r = MR_INPUT;
        else if (c->pinned[s]) r = MR_INT;
        else if (ws[s]) r = MR_WS;
        else if (root[s] == 1) r = MR_OPTOUT;
        else if (root[s] >= 0) r = MR_OUT;
        else {
            int g = 0, before = -1, after = -1;
            for (int j = 0; j < c->nuse[s]; j++) {
                const int u = c->use[s][j];
                g |= optk[u] && u != c->writer[s];
                if (u <= kpk) before = u;
                else if (after < 0) after = u;
            }
            r = g ? MR_GRAD : (before >= 0 && after >= 0 && after - before >= 3) || (after < 0 && kpk - before >= 3) ? MR_STASH : MR_WORK;
            if (r == MR_STASH) st[nst++] = s;
        }
        by[r] += (double)c->bytes[s], cnt[r]++;
        if (nwc_mem_report() > 1 && r != MR_STASH)
            fprintf(stderr, "nwc mem   %s %8.1f MB b%d mode %d k%d %s\n", mr_name[r], c->bytes[s] / 1e6, s, v[s].mode, c->writer[s],
                    c->writer[s] >= 0 && p->k[c->writer[s]].lop ? p->k[c->writer[s]].lop : "?");
    }
    double par = 0, state = 0;
    int npar = 0, nstate = 0;
    for (nt_node *q = nwc_persist_head(); q; q = q->pnext) {
        const double b = (double)((nwc_numel(q) * 4 + 255) & ~(int64_t)255);
        const char *nm = q->name ? q->name : "", *dot = strrchr(nm, '.');
        if (dot && (!strcmp(dot, ".m") || !strcmp(dot, ".v") || !strcmp(dot, ".e") || !strcmp(dot, ".gv"))) state += b, nstate++;
        else par += b, npar++;
    }
    fprintf(stderr, "nwc mem (%s): %d kernels, live peak %.1f MB at kernel %d of %d, arena %.1f MB (fragmentation %.1f MB)\n", what, nk, pk / 1e6, kpk,
            nk, (double)arena / 1e6, ((double)arena - pk) / 1e6);
    fprintf(stderr, "nwc mem   persistent: parameters %.1f MB (%d), optimiser state %.1f MB (%d)\n", par / 1e6, npar, state / 1e6, nstate);
    for (int r = 0; r < MR_N; r++)
        if (cnt[r]) fprintf(stderr, "nwc mem   %-20s %9.1f MB  %5d buffers\n", mr_name[r], by[r] / 1e6, cnt[r]);
    cmpsz_by = c->bytes;
    qsort(st, (size_t)nst, sizeof *st, cmpsz);
    for (int j = 0; j < nst && (j < 12 || nwc_mem_report() > 2); j++) {   /* (NWC_MEM_REPORT=3: every one; 4: and their readers) */
        const int s = st[j], w = c->writer[s];
        const kern *k = w >= 0 ? &p->k[w] : nullptr;
        int last = -1, next = -1;
        for (int u = 0; u < c->nuse[s]; u++)
            if (c->use[s][u] <= kpk) last = c->use[s][u];
            else if (next < 0) next = c->use[s][u];
        const int dt = (int)p->slot[s].dt;
        fprintf(stderr, "nwc mem     %8.1f MB %-5s k%d..%d..%d (%d uses) %s\n", (double)c->bytes[s] / 1e6,
                dt == ST_BF16 ? "bf16" : dt == ST_MX8 ? "e4m3" : dt == ST_MX4 ? "e2m1" : dt == NT_F32 ? "f32" : "other", w, last, next,
                c->nuse[s], k && k->lop ? k->lop : "?");
        if (nwc_mem_report() > 3)
            for (int u = 0; u < c->nuse[s]; u++) {
                const kern *q = &p->k[c->use[s][u]];
                fprintf(stderr, "nwc mem         use k%d kind %d %s\n", c->use[s][u], q->kind, q->lop ? q->lop : "?");
            }
    }
    /* the stashed bytes by storage format, by the writer's kind, and by module (the net op's parameter, its first 4 names) */
    double bdt[4] = {0}, bkind[8] = {0};
    enum { NG = 48 };
    char gname[NG][96];
    double gby[NG] = {0};
    int ng = 0;
    for (int j = 0; j < nst; j++) {
        const int s = st[j], dt = (int)p->slot[s].dt, w = c->writer[s];
        bdt[dt == NT_F32 ? 0 : dt == ST_BF16 ? 1 : dt == ST_MX8 ? 2 : 3] += (double)c->bytes[s];
        if (w >= 0) bkind[p->k[w].kind & 7] += (double)c->bytes[s];
        const char *op = w >= 0 && p->k[w].lop ? p->k[w].lop : "?", *at = strstr(op, " of ");
        if (!at) at = strstr(op, " near ");
        char g[96] = "?";
        if (at) {
            at = strchr(at + 1, ' ') + 1;
            int n = 0, dots = 0;
            while (at[n] && at[n] != ' ' && n < 95 && !(at[n] == '.' && ++dots == 4)) n++;
            memcpy(g, at, (size_t)n), g[n] = 0;
        }
        int gi = 0;
        while (gi < ng && strcmp(gname[gi], g)) gi++;
        if (gi == ng && ng < NG) strcpy(gname[ng++], g);
        if (gi < NG) gby[gi] += (double)c->bytes[s];
    }
    fprintf(stderr, "nwc mem   stashed by format: f32 %.1f, bf16 %.1f, e4m3 %.1f, e2m1/other %.1f MB; by writer: map %.1f, scatter %.1f, mx4 %.1f, gemm %.1f, "
                    "conv %.1f, convw %.1f, qst %.1f, attn %.1f MB\n",
            bdt[0] / 1e6, bdt[1] / 1e6, bdt[2] / 1e6, bdt[3] / 1e6, bkind[K_MAP] / 1e6, bkind[K_SCATTER] / 1e6, bkind[K_MX4] / 1e6, bkind[K_GEMM] / 1e6,
            bkind[K_CONV] / 1e6, bkind[K_CONVW] / 1e6, bkind[K_QST] / 1e6, bkind[K_ATTN] / 1e6);
    for (int a = 0; a < ng; a++)
        for (int b2 = a + 1; b2 < ng; b2++)
            if (gby[b2] > gby[a]) {
                char t[96];
                const double x = gby[a];
                strcpy(t, gname[a]), strcpy(gname[a], gname[b2]), strcpy(gname[b2], t), gby[a] = gby[b2], gby[b2] = x;
            }
    for (int a = 0; a < ng && a < 16; a++) fprintf(stderr, "nwc mem   stashed in %-60s %9.1f MB\n", gname[a], gby[a] / 1e6);
    /* by the writer's net op, its shape and module (what a storage rule would take: a ViT's tensors are no precision sites) */
    enum { NO = 256 };
    char (*oname)[160] = calloc(NO, sizeof *oname);
    double *oby = calloc(NO, sizeof *oby);
    int *on = calloc(NO, sizeof *on), no = 0;
    for (int j = 0; j < nst; j++) {
        const int s = st[j], w = c->writer[s];
        const char *op = w >= 0 && p->k[w].lop ? p->k[w].lop : "?", *at = strstr(op, " of ");
        if (!at) at = strstr(op, " near ");
        char g[96] = "?", o[160];
        if (at) {
            const char *m = strchr(at + 1, ' ') + 1;
            int n = 0, dots = 0;
            while (m[n] && m[n] != ' ' && n < 95 && !(m[n] == '.' && ++dots == 4)) n++;
            memcpy(g, m, (size_t)n), g[n] = 0;
        }
        const int lo = at ? (int)(at - op) : (int)strlen(op);
        snprintf(o, sizeof o, "%.*s %s %s", lo < 70 ? lo : 70, op, p->slot[s].dt == NT_F32 ? "f32" : "low", g);
        int oi = 0;
        while (oi < no && strcmp(oname[oi], o)) oi++;
        if (oi == no && no < NO) strcpy(oname[no++], o);
        if (oi < NO) oby[oi] += (double)c->bytes[s], on[oi]++;
    }
    for (int a = 0; a < no && a < 24; a++) {
        int b = a;
        for (int x = a + 1; x < no; x++) b = oby[x] > oby[b] ? x : b;
        char t[160];
        const double y = oby[a];
        const int z = on[a];
        strcpy(t, oname[a]), strcpy(oname[a], oname[b]), strcpy(oname[b], t), oby[a] = oby[b], oby[b] = y, on[a] = on[b], on[b] = z;
        fprintf(stderr, "nwc mem   stashed op %-110s %9.1f MB %4d\n", oname[a], oby[a] / 1e6, on[a]);
    }
    if (nwc_mem_report() > 3) {   /* (4: the remedies by the writer's op: what is recomputed, offloaded, compressed) */
        static const char *const mn[5] = {"", "recomputed", "offloaded", "compressed", "offloaded (copy stream)"};
        for (int m = 1; m < 5; m++) {
            no = 0;
            memset(oby, 0, NO * sizeof *oby), memset(on, 0, NO * sizeof *on);
            for (int s = 0; s < ns; s++) {
                if (v[s].mode != m || c->writer[s] < 0) continue;
                const char *op = p->k[c->writer[s]].lop ? p->k[c->writer[s]].lop : "?", *at = strstr(op, " of ");
                if (!at) at = strstr(op, " near ");
                char o[160];
                snprintf(o, sizeof o, "%.*s", at ? (int)(at - op) : 100, op);
                int oi = 0;
                while (oi < no && strcmp(oname[oi], o)) oi++;
                if (oi == no && no < NO) strcpy(oname[no++], o);
                if (oi < NO) oby[oi] += (double)c->bytes[s], on[oi]++;
            }
            for (int a = 0; a < no; a++) {
                int b = a;
                for (int x = a + 1; x < no; x++) b = oby[x] > oby[b] ? x : b;
                char t[160];
                const double y = oby[a];
                const int z = on[a];
                strcpy(t, oname[a]), strcpy(oname[a], oname[b]), strcpy(oname[b], t), oby[a] = oby[b], oby[b] = y, on[a] = on[b], on[b] = z;
                if (a < 16) fprintf(stderr, "nwc mem   %s %-80s %9.1f MB %4d\n", mn[m], oname[a], oby[a] / 1e6, on[a]);
            }
        }
    }
    free(oname), free(oby), free(on);
    free(ws), free(optk), free(root), free(E), free(st);
}

static double now_s(void);
/* ---- a remedy taken back, when no further one helps ----
   A buffer made again is made from others, and those have to stay (or be made again themselves) from there on, each once. wind96 at 1024^3:
   the three maps of the first block all made again at one kernel, the last from the other two, so that five of 6.4 GB were live where the
   last one kept leaves two. So where the greedy stalls above its target, its plan is put aside (the best so far), the recomputed buffer whose
   taking back leaves least live at the peak's time is taken back for good, and the greedy goes on: the peaks that the buffer raises elsewhere
   have remedies of their own. Where that stalls at a higher peak, the plan put aside is taken up again and the next one tried, TB_TRY of them in all.
   NWC_MEM_BACK=0: off */
enum { TB_TRY = 24 };
typedef struct { int s, m; double cost; } remedy;   /* (a slot, its mode, the seconds it was priced at) */
typedef struct {
    remedy *r;   /* the remedies so far, in order, one of a slot at most */
    int n;
    char *ban;   /* taken back: not recomputed again */
} remset;
/* the plan v of the remedies of q but the i-th (-1: of them all) */
static void plan_of(const pctx *c, const sv *v0, sv *v, const remset *q, int i)
{
    memcpy(v, v0, (size_t)c->ns * sizeof *v);
    for (int k = 0; k < q->n; k++)
        if (k != i && !v[q->r[k].s].mode) apply_m(c, v, q->r[k].s, q->r[k].m);
}
static double live_at(const pctx *c, const sv *v, double t)
{
    double b = 0;
    ev e[8];
    for (int s = 0; s < c->ns; s++)
        for (int k = slot_events(c, v, s, e) - 1; k >= 0; k--) b += e[k].t <= t ? (double)e[k].d : 0;
    return b;
}
static void take_out(remset *q, int i) { q->ban[q->r[i].s] = 1, q->n--, memmove(&q->r[i], &q->r[i + 1], (size_t)(q->n - i) * sizeof *q->r); }
/* the one of q's recomputed buffers live at the peak's time (v its plan) to take back, -1: none left that is not in tried (then it is) and leaves less there */
static int take_back(const pctx *c, const sv *v0, const sv *v, sv *w, const remset *q, char *tried, double tpk, double pk0)
{
    int best = -1, n = 0;
    double bl = .99 * pk0;
    for (int i = 0; i < q->n && n < 32; i++) {
        const int s = q->r[i].s;
        if (q->r[i].m != PM_RE || tried[s] || v[s].mode != PM_RE || (double)c->bytes[s] < .01 * pk0 || tpk < v[s].s1 || tpk > v[s].e1) continue;
        n++, plan_of(c, v0, w, q, i);
        const double l = live_at(c, w, tpk);
        if (l < bl) bl = l, best = i;
    }
    if (best >= 0) tried[q->r[best].s] = 1;
    return best;
}
/* one mix of the chooser (a thread each): the greedy from the unplanned state under its remedies */
typedef struct {
    pctx *c;
    const sv *v0;
    sv *v;
    int allow_re, allow_off, allow_cmp, allow_win, overlap, gpu;
    double target0, hcap;   /* (hcap: the offloads' host bytes at most, 0 none: NWC_MEM_HOSTCAP / the automatic overlap's) */
    int nre, noff, ncmp, nwin, nit, nback;
    double extra;
    size_t arena;
} mixjob;
static void *mix_run(void *arg)
{
    mixjob *j = arg;
    pctx *c = j->c;
    /* (NWC_MEM_WINDOW=only, testing: recomputes in windows alone) */
    const int win_only = getenv("NWC_MEM_WINDOW") && !strcmp(getenv("NWC_MEM_WINDOW"), "only");
    const int ns = c->ns, allow_re = j->allow_re, allow_off = j->allow_off, allow_cmp = j->allow_cmp, allow_win = j->allow_win,
              overlap = j->overlap, gpu = j->gpu;
    const double target0 = j->target0, hcap = j->hcap;
    sv *v = j->v, *w = malloc(((size_t)ns + 1) * sizeof *w);
    const sv *v0 = j->v0;
    ev *E = malloc((size_t)(8 * ns + 4) * sizeof *E);
    dv *D = malloc((size_t)(16 * ns + 4) * sizeof *D);
    int *sc = malloc(((size_t)ns + 1) * sizeof *sc);
    const int back_on = allow_re && !(getenv("NWC_MEM_BACK") && !atoi(getenv("NWC_MEM_BACK")));
    remset q0, qb;   /* (the remedies so far; those of the best plan put aside: take_back) */
    q0.n = qb.n = 0, q0.r = malloc(((size_t)ns + 1) * sizeof *q0.r), qb.r = malloc(((size_t)ns + 1) * sizeof *qb.r), q0.ban = calloc((size_t)ns + 1, 1), qb.ban = calloc((size_t)ns + 1, 1);
    char *tried = malloc((size_t)ns + 1), *ban = q0.ban;
    double bpk = 0, btpk = 0;   /* (the plan put aside: its peak, 0 none, and when) */
    int ntry = 0;
    int nre = 0, noff = 0, ncmp = 0, nwin = 0, nit = 0;
    double extra = 0, ta, xoff = 0;   /* (xoff: the overlapped offloads' costs as picked) */
    size_t arena;
    nre = noff = ncmp = nwin = 0, extra = 0, ta = now_s();
    memcpy(v, v0, (size_t)ns * sizeof *v);
    arena = packed(c, v);
    double target = target0;
    for (int round = 0; round < 6 && (double)arena > target0; round++) {
        for (int it = 0; it < 4 * ns; it++) {
            double ex0, tpk = 0;
            int nE = 0;
            const double pk0 = peak_n(c, v, target, &ex0, E, &tpk, &nE);
            if (pk0 <= target) break;
            pfx_build(E, nE, target);
            /* scored: the candidates whose gap (freed between their last use before it and the next use) spans the peak, the
               only ones that can lower it; all of them when none does; of those the PL_SCORE largest. (Scoring every
               candidate, a full peak() each, is cubic in the slots: hours on a training step of thousands of buffers; scoring
               all 2000 spanning ones of dinovol_vit's step took 1.5 s an iteration, and the minute ran out before it fit.) */
            int span = 0, nsc = 0;
            for (int s = 0; s < ns; s++) span |= c->cand[s] && !v[s].mode && T(v[s].lastb) < tpk && tpk < T(v[s].cut);
            for (int s = 0; s < ns; s++)
                if (c->cand[s] && !v[s].mode && (!span || (T(v[s].lastb) < tpk && tpk < T(v[s].cut)))) sc[nsc++] = s;
            if (nsc > PL_SCORE) {   /* (the PL_SCORE largest first: a partial selection) */
                for (int i = 0; i < PL_SCORE; i++)
                    for (int j = i + 1; j < nsc; j++)
                        if (c->bytes[sc[j]] > c->bytes[sc[i]]) { const int x = sc[i]; sc[i] = sc[j], sc[j] = x; }
                nsc = PL_SCORE;
            }
            /* the PL_TOP best by gain per second: the best applied, and while the peak is still far over the target the next
               ones too (their gains, each scored alone, roughly add while the peak stays where it was) */
            double bs[PL_TOP], bc[PL_TOP];
            int bsl[PL_TOP], bm[PL_TOP], nb = 0;
            double hsum = 0;   /* (the offloads' host bytes so far: under hcap) */
            if (hcap > 0)
                for (int s = 0; s < ns; s++) hsum += v[s].mode == PM_OFF || v[s].mode == PM_OFFA ? (double)c->bytes[s] : 0;
            track_begin(ns, w, v);
            for (int q = 0; q < nsc; q++) {
                const int s = sc[q];
                for (int m = PM_RE; m <= PM_OFFA; m++) {
                    if ((m == PM_RE && (!allow_re || win_only || ban[s])) || (m == PM_OFF && (!allow_off || overlap)) || (m == PM_OFFA && (!allow_off || !overlap)) ||
                        (m == PM_CMP && (!allow_cmp || !cmp_ok(c, s))) || ((m == PM_OFF || m == PM_OFFA) && hcap > 0 && hsum + (double)c->bytes[s] > hcap))
                        continue;
                    untouch(w, v);
                    apply_m(c, w, s, m);
                    double ex1;
                    const double pk1 = cand_peak(c, v, w, target, &ex1, E, nE, D);
                    const double gain = (pk0 - pk1) + 0.5 * (ex0 - ex1);
                    const double cost = m == PM_RE    ? c->kt[c->writer[s]]
                                        : m == PM_CMP ? 3.0 * (double)c->bytes[s] / (gpu ? 700e9 : 40e9) + 6e-6
                                        : m == PM_OFFA && !(hcap < 0) ? offa_cost(c, w, s)
                                                      : 2.0 * (double)c->bytes[s] / c->bw_pcie;   /* (hcap < 0: overlapped offloads chosen as if synchronous, host-frugal) */
                    if (gain <= 0) continue;
                    int j = nb < PL_TOP ? nb++ : PL_TOP;
                    if (j == PL_TOP && gain / cost <= bs[PL_TOP - 1]) continue;
                    if (j == PL_TOP) j = PL_TOP - 1;
                    for (; j > 0 && bs[j - 1] < gain / cost; j--) bs[j] = bs[j - 1], bc[j] = bc[j - 1], bsl[j] = bsl[j - 1], bm[j] = bm[j - 1];
                    bs[j] = gain / cost, bc[j] = cost, bsl[j] = s, bm[j] = m;
                }
            }
            /* windows (recompute only): the PL_WIN with the most bytes spanning the peak, of 2 slots or more */
            if (allow_re && (allow_win || win_only)) {
                const int kpk = (int)(tpk / 1000);
                int wa[PL_WIN], wsc[PL_WIN], nw = 0;
                double wb[PL_WIN];
                for (int si = 0; si < 3; si++)
                    for (int a = 0; a < kpk; a += pl_wscale[si] / 2) {
                        const int n = win_members(c, v, ban, a, pl_wscale[si], tpk, sc);
                        if (n < 2) continue;
                        double b = 0;
                        for (int i = 0; i < n; i++) b += (double)c->bytes[sc[i]];
                        int j = nw < PL_WIN ? nw++ : PL_WIN;
                        if (j == PL_WIN && b <= wb[PL_WIN - 1]) continue;
                        if (j == PL_WIN) j = PL_WIN - 1;
                        for (; j > 0 && wb[j - 1] < b; j--) wb[j] = wb[j - 1], wa[j] = wa[j - 1], wsc[j] = wsc[j - 1];
                        wb[j] = b, wa[j] = a, wsc[j] = si;
                    }
                for (int q = 0; q < nw; q++) {
                    const int n = win_members(c, v, ban, wa[q], pl_wscale[wsc[q]], tpk, sc);
                    untouch(w, v);
                    double cost = 0;
                    for (int i = 0; i < n; i++) apply(c, w, sc[i], PM_RE), cost += c->kt[c->writer[sc[i]]];
                    double ex1;
                    const double pk1 = cand_peak(c, v, w, target, &ex1, E, nE, D), gain = (pk0 - pk1) + 0.5 * (ex0 - ex1);
                    if (gain <= 0 || cost <= 0) continue;
                    int j = nb < PL_TOP ? nb++ : PL_TOP;
                    if (j == PL_TOP && gain / cost <= bs[PL_TOP - 1]) continue;
                    if (j == PL_TOP) j = PL_TOP - 1;
                    for (; j > 0 && bs[j - 1] < gain / cost; j--) bs[j] = bs[j - 1], bc[j] = bc[j - 1], bsl[j] = bsl[j - 1], bm[j] = bm[j - 1];
                    bs[j] = gain / cost, bc[j] = cost, bsl[j] = wa[q], bm[j] = PM_WIN0 + wsc[q];
                }
            }
            track_end(w, v);
            pfx_drop();
            nit++;
            double freed = 0;
            for (int j = 0; j < nb; j++) {
                if (bm[j] >= PM_WIN0) {   /* (a window: its members now; none left when an earlier pick took them) */
                    const int n = win_members(c, v, ban, bsl[j], pl_wscale[bm[j] - PM_WIN0], tpk, sc);
                    double b = 0;
                    for (int i = 0; i < n; i++) b += (double)c->bytes[sc[i]];
                    if (n < 2 || (j && freed + b > 0.5 * (pk0 - target))) continue;
                    for (int i = 0; i < n; i++) apply(c, v, sc[i], PM_RE), q0.r[q0.n++] = (remedy){sc[i], PM_RE, c->kt[c->writer[sc[i]]]};
                    freed += b, nwin++;
                    continue;
                }
                if (v[bsl[j]].mode || (j && freed + (double)c->bytes[bsl[j]] > 0.5 * (pk0 - target))) continue;
                if ((bm[j] == PM_OFF || bm[j] == PM_OFFA) && hcap > 0) {
                    if (hsum + (double)c->bytes[bsl[j]] > hcap) continue;
                    hsum += (double)c->bytes[bsl[j]];
                }
                apply_m(c, v, bsl[j], bm[j]);
                q0.r[q0.n++] = (remedy){bsl[j], bm[j], bc[j]};
                freed += (double)c->bytes[bsl[j]];
            }
            if (!nb && back_on && ntry < TB_TRY) {
                if (!bpk || pk0 < .999 * bpk) {   /* (the best so far: put aside) */
                    bpk = pk0, btpk = tpk, qb.n = q0.n;
                    memcpy(qb.r, q0.r, (size_t)q0.n * sizeof *q0.r), memcpy(qb.ban, ban, (size_t)ns), memset(tried, 0, (size_t)ns);
                } else {
                    q0.n = qb.n;
                    memcpy(q0.r, qb.r, (size_t)q0.n * sizeof *q0.r), memcpy(ban, qb.ban, (size_t)ns), plan_of(c, v0, v, &q0, -1);
                }
                const int b = take_back(c, v0, v, w, &q0, tried, btpk, bpk);
                if (b >= 0) take_out(&q0, b), plan_of(c, v0, v, &q0, -1), ntry++, j->nback++, nb = 1;
            }
            if (!nb || now_s() - ta > 60) break;
        }
        if (bpk && peak(c, v, 0, nullptr, E, nullptr) > bpk) {   /* (the plan put aside is the best) */
            q0.n = qb.n;
            memcpy(q0.r, qb.r, (size_t)q0.n * sizeof *q0.r), memcpy(ban, qb.ban, (size_t)ns), plan_of(c, v0, v, &q0, -1);
        }
        bpk = 0;
        arena = packed(c, v);
        target -= (double)arena - peak(c, v, 0, nullptr, E, nullptr);   /* fragmentation: aim lower */
        if (now_s() - ta > 60) break;
    }
    /* (the overlapped offloads' cost as the plan has them all: each was priced as it was picked, and later picks share the copy
       streams in its gap - mega ft2 P512 on a 5090 (S2): 13 offloads priced 0.1 ms in all, 366 ms by the plan they made, 330 ms
       measured against the plan recomputing (vast job 1483) - so the mixes compare at what their copies will cost) */
    nre = noff = ncmp = 0, extra = xoff = 0;
    for (int i = 0; i < q0.n; i++) {
        const int m = q0.r[i].m;
        nre += m == PM_RE, ncmp += m == PM_CMP, noff += m == PM_OFF || m == PM_OFFA, extra += q0.r[i].cost, xoff += m == PM_OFFA ? q0.r[i].cost : 0;
    }
    if (overlap && !(hcap < 0) && tl_floor()) {   /* (NWC_PLAN_TL=0: as picked) */
        double xo = 0;
        for (int s = 0; s < ns; s++)
            if (v[s].mode == PM_OFFA) xo += offa_cost(c, v, s);
        extra += xo - xoff;
    }
    j->nre = nre, j->noff = noff, j->ncmp = ncmp, j->nwin = nwin, j->nit = nit, j->extra = extra, j->arena = arena;
    free(w), free(E), free(D), free(sc), free(q0.r), free(qb.r), free(q0.ban), free(qb.ban), free(tried);
    return nullptr;
}

/* the host's memory, bytes: its cgroup's limit when lower than the machine's (a container on a rented host) */
static double host_ram(void)
{
    double ram = 0, lim = 0;
    FILE *f = fopen("/proc/meminfo", "r");
    char ln[256];
    while (f && fgets(ln, sizeof ln, f)) {
        long long kb;
        if (sscanf(ln, "MemTotal: %lld kB", &kb) == 1) ram = (double)kb * 1024;
    }
    if (f) fclose(f);
    static const char *const cg[2] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
    for (int i = 0; i < 2 && !lim; i++)
        if ((f = fopen(cg[i], "r"))) {
            double x;
            if (fscanf(f, "%lf", &x) == 1 && x > 0) lim = x;   /* ("max": none) */
            fclose(f);
        }
    return lim > 0 && (ram <= 0 || lim < ram) ? lim : ram;
}
/* this process's resident host memory (kB field of /proc/self/status: VmRSS now, VmHWM its peak), bytes */
static double proc_mem(const char *field)
{
    FILE *f = fopen("/proc/self/status", "r");
    char ln[256];
    double b = 0;
    const size_t n = strlen(field);
    while (f && fgets(ln, sizeof ln, f))
        if (!strncmp(ln, field, n) && ln[n] == ':') b = atof(ln + n + 1) * 1024;
    if (f) fclose(f);
    return b;
}
/* NWC_MEM_FRUGAL=0: the automatic overlap goes from overlapped straight to the compute stream, not through the host-frugal plan */
static int ov_frugal(void) { return !(getenv("NWC_MEM_FRUGAL") && !strcmp(getenv("NWC_MEM_FRUGAL"), "0")); }
static double ov_pred;   /* (the automatic choice's last predicted host peak, bytes: said with the measured one at exit) */
static void ov_peak_say(void)
{
    if (!getenv("NWC_QUIET")) fprintf(stderr, "nwc plan: host peak %.1f GB (VmHWM; the offload choice predicted %.1f GB)\n", proc_mem("VmHWM") / 1e9, ov_pred / 1e9);
}
static size_t pin_room_held(void);
/* ovr's pairs: each elementwise kernel's output and the input it may be stored over (the uses still in the kernels' order) */
static void find_over(pctx *c, const char *multi, const char *isroot)
{
    const jprog *p = c->p;
    const int64_t omin = getenv("NWC_MEM_OVER_MIN") ? atoll(getenv("NWC_MEM_OVER_MIN")) : 1 << 20;   /* (bytes; gfuzz_over: small graphs too) */
    for (int i = 0; i < c->nk; i++) {
        const kern *k = &p->k[i];
        const int b = k->out;
        const jslot *q = &p->slot[b];
        if (k->kind != K_MAP || k->redop != R_NONE || k->nred || k->nxo || k->nst || k->part || k->wpart || k->shs1 || k->hm > 1 || k->ar || k->dw || k->q2) continue;
        if (q->kind != SB_TEMP || !c->inarena[b] || c->pinned[b] || multi[b] || c->writer[b] != i || c->nuse[b] < 2 || c->use[b][0] != i || q->cl || (int64_t)c->bytes[b] < omin) continue;
        int64_t dn = 1;
        for (int d = 0; d < k->rank; d++) dn *= k->shape[d];
        if (dn != q->numel) continue;
        int best = -1, sl[256];
        const int n = nwc_kslots(p, k, sl);
        for (int j = 0; j < n; j++) {
            const int a = sl[j];
            const jslot *r = &p->slot[a];
            if (a == b || r->kind != SB_TEMP || !c->inarena[a] || c->pinned[a] || isroot[a] || r->cl || r->dt != q->dt || r->numel != q->numel || c->writer[a] < 0) continue;
            int last = -1;
            for (int u = 0; u < c->nuse[a]; u++) last = c->use[a][u] > last ? c->use[a][u] : last;
            if (last != i || !nwc_same_index(k, a)) continue;
            if (best < 0 || (multi[a] && !multi[best])) best = a;   /* (rather one that the planner cannot move or make again) */
        }
        if (best >= 0) c->over[b] = best + 1, c->overby[best] = b + 1, c->ovl[c->novl++] = b;
    }
}
int nwc_plan_last_bd, nwc_plan_last_rsplit, nwc_plan_last_written;   /* (tests: recomputed convs with bd; recomputed reductions with partials of their own; candidates refused, a buffer they read written again) */
void nwc_plan(jprog *p)
{
    const int ns = p->nslot, nk = p->nk, gpu = p->backend == BK_GPU;
    nwc_plan_last_rp = nwc_plan_last_rpg = nwc_plan_last_written = 0;
    pctx c = {.p = p, .ns = ns, .nk = nk, .bw_pcie = gpu ? nwc_pcie_bw() : 12e9};
    c.inarena = calloc((size_t)ns + 1, 1), c.pinned = calloc((size_t)ns + 1, 1), c.cand = calloc((size_t)ns + 1, 1);
    c.bytes = calloc((size_t)ns + 1, sizeof *c.bytes), c.writer = malloc(((size_t)ns + 1) * sizeof *c.writer);
    c.use = calloc((size_t)ns + 1, sizeof *c.use), c.nuse = calloc((size_t)ns + 1, sizeof *c.nuse);
    c.in = calloc((size_t)ns + 1, sizeof *c.in), c.nin = calloc((size_t)ns + 1, sizeof *c.nin);
    c.kt = calloc((size_t)nk + 1, sizeof *c.kt), c.kcum = calloc((size_t)nk + 2, sizeof *c.kcum);
    char *multi = calloc((size_t)ns + 1, 1), *isroot = calloc((size_t)ns + 1, 1);
    size_t naive = 0;
    for (int s = 0; s < ns; s++) {
        const jslot *q = &p->slot[s];
        c.writer[s] = -1;
        c.inarena[s] = q->kind == SB_TEMP || (q->kind == SB_INPUT && gpu);
        c.bytes[s] = al(nwc_slot_bytes(q));
        if (c.inarena[s]) naive += c.bytes[s];
        /* (indices stay for the whole program; an 8-bit input is data, a scan's cube, and goes after its last reader as an f32 one does:
           1.07 GB of a 1024^3 window, held through a reading net that looks at it twice. NWC_PLAN_IN8=0: held, as before) */
        c.pinned[s] = c.inarena[s] && (q->dt == NT_I32 || (q->dt == NT_U8 && (q->kind != SB_INPUT || (getenv("NWC_PLAN_IN8") && !atoi(getenv("NWC_PLAN_IN8"))))));
    }
    /* uses */
    const double bw = gpu ? 700e9 : 40e9, mac = gpu ? 40e12 : 0.4e12;
    double kts = 0;   /* (the kernels' estimated time, the old model: p->mem.step_s) */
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
        /* (the copies' timeline: the kernels at their floors on this GPU - a lower bound, so a copy fitted into a gap has at least
           that long. The fixed 700 GB/s + 40 TMAC/s model ran 3.3x the kernels' real time on a 5090 (3031 ms estimated against
           ~900): uploads went 15 kernels (~1 ms) before their readers, which waited ~28 ms for 606 MB each, mega ft2 P512 (S2)
           1859-1922 ms a step overlapped against 1576 recomputing (vast jobs 1483, 1496). NWC_PLAN_TL=0: the old model) */
        const double fl = gpu && tl_floor() ? nwc_kern_floor(k) : 0;
        c.kcum[i + 1] = c.kcum[i] + (fl > 0 ? fl + 2e-6 : c.kt[i]);
        kts += c.kt[i];
    }
    /* (a direct conv's packed weights, int32 words of bf16 / e4m3 / e2m1, are data, not indices: they share the arena by
       live range. Pinned whole-step they were 1.8 of plan_budget's 3.4 MB arena under NWC_GEMM=bf16, a 1.8 MB live peak) */
    for (int s = 0; s < ns; s++)
        if (c.pinned[s] && c.writer[s] >= 0 && p->k[c.writer[s]].kind == K_CONVW) c.pinned[s] = 0;
    for (int r = 0; r < p->nroot; r++) isroot[p->root[r].slot] = 1;
    c.over = calloc((size_t)ns + 1, sizeof *c.over), c.overby = calloc((size_t)ns + 1, sizeof *c.overby), c.ovl = malloc(((size_t)ns + 1) * sizeof *c.ovl);
    if (gpu && !(getenv("NWC_MEM_OVER") && !atoi(getenv("NWC_MEM_OVER")))) find_over(&c, multi, isroot);
    sv *v = calloc((size_t)ns + 1, sizeof *v);
    for (int s = 0; s < ns; s++) {
        if (c.nuse[s]) qsort(c.use[s], (size_t)c.nuse[s], sizeof **c.use, cmpi);
        sv *q = &v[s];
        q->s0 = c.nuse[s] ? T(c.use[s][0]) : 0, q->e0 = c.nuse[s] ? T(c.use[s][c.nuse[s] - 1]) : 0;
        if (p->slot[s].kind == SB_INPUT) q->s0 = 0;
        if (isroot[s]) q->e0 = T(nk);
        if (!c.nuse[s] && !isroot[s]) q->s0 = q->e0 = 0;
        /* a candidate: one writer, its first use, and a gap of 3 kernels or more between two uses */
        static double vwhy = -1;   /* (NWC_PLAN_WHY=MB: why each buffer of MB or more is no candidate) */
        if (vwhy < 0) vwhy = getenv("NWC_PLAN_WHY") ? atof(getenv("NWC_PLAN_WHY")) * 1e6 : 0;
        if (vwhy > 0 && (double)c.bytes[s] >= vwhy)
            fprintf(stderr, "nwc plan why: b%d %.1f MB writer k%d (%s) inarena %d pinned %d root %d multi %d kind %d uses %d first-is-writer %d\n", s, c.bytes[s] / 1e6,
                    c.writer[s], c.writer[s] >= 0 && p->k[c.writer[s]].lop ? p->k[c.writer[s]].lop : "?", c.inarena[s], c.pinned[s], isroot[s], multi[s], p->slot[s].kind,
                    c.nuse[s], c.nuse[s] ? c.use[s][0] == c.writer[s] : -1);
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
        /* (nor a conv's weight gradient, dw 2: summed atomically into a zeroed output, or through partials (wpart) its copy would
           share with the original, not live at the recompute; small, read once by the optimiser: nothing to gain) */
        if (w->dw == 2 || w->wpart) continue;
        /* (nor a writer summing through partials of its own other than a GEMM's (re_part) or a conv's (its statistics: the same
           bits without): a recompute's copy without them adds atomically, in another order each run - the full winding net at
           192^3 on 16 GB, 6 windows recomputed: the loss off from step 1, a different value each run) */
        if (w->part && w->kind != K_GEMM && w->kind != K_CONV && !(w->kind == K_MAP && !w->dw) && !(getenv("NWC_MEM_RE_PARTIALS") && !strcmp(getenv("NWC_MEM_RE_PARTIALS"), "1")))
            continue;   /* (NWC_MEM_RE_PARTIALS=1, debugging: candidates all the same) */
        int sl[256];
        const int n = nwc_kslots(p, w, sl);
        /* (not when a buffer it reads is written again before the recompute would run - a parameter an assignment stores in
           place, an hfused optimiser step's among them (its other members' parameters have no writer of their own), a sum
           written in parts: the copy read the new value. Winding 128^3 --ref at 5G under NWC_MEM_OVERLAP recomputed a conv
           whose weights hfused AdamW kernels had updated: the AdamW reading it got other bits, the loss off from step 1) */
        int inpl = 0;
        const int wa = !(getenv("NWC_MEM_RE_WRITTEN") && !strcmp(getenv("NWC_MEM_RE_WRITTEN"), "0"));   /* (0: the parameter rule alone: debugging, tests) */
        for (int j = 0; j < n && !inpl; j++) {
            const int r = sl[j];
            if (r == s) continue;
            if (p->slot[r].kind == SB_PARAM && p->slot[r].wr && c.writer[r] >= 0 && q->cut > c.writer[r]) inpl = 1;
            for (int u = 0; u < c.nuse[r] && !inpl && wa; u++) {
                const int ku = c.use[r][u];
                if (ku <= c.writer[s] || ku >= q->cut) continue;
                inpl = kwrote(p, &p->k[ku], r);
            }
        }
        nwc_plan_last_written += inpl;
        if (vwhy > 0 && (double)c.bytes[s] >= vwhy) fprintf(stderr, "nwc plan why: b%d %s\n", s, inpl ? "an input written again before the cut" : "a candidate");
        if (inpl) continue;
        c.cand[s] = 1;
        c.in[s] = malloc((size_t)(n + 1) * sizeof **c.in);
        /* (its inputs: every buffer the copy touches but its output and its partials, its own. The statistics too: the copy
           (nst 0) still names them, its expressions loading them. Left out, they were free at the recompute's time and the
           packing put other buffers over them: 8807 pairs sharing bytes in the full winding net's training plan at 192^3 on
           16 GB, NaN from step 4) */
        for (int j = 0; j < n; j++)
            if (sl[j] != s && !(w->part && sl[j] == w->part - 1)) c.in[s][c.nin[s]++] = sl[j];
    }
    ev *E = malloc((size_t)(8 * ns + 4) * sizeof *E);
    const double live = peak(&c, v, 0, nullptr, E, nullptr);
    const int64_t budget = nwc_plan_nobudget ? 0 : nwc_vram_budget();
    const double target0 = budget ? (double)budget - (double)nwc_persist_bytes() : 0;
    const char *pm = getenv("NWC_PLAN");   /* recompute | offload: one remedy only (tests) */
    /* (compress: a lossy remedy: NWC_MEM_COMPRESS=bf16 on, 0 off; unset, only where no exact plan fits and the step stores
       activations in a lower precision already (NWC_ACT bf16 / fp8 / mx4 set; not NWC_PREC auto, whose training rule stores f32);
       NWC_PLAN=compress that alone. Allowed from the start, it made the losses depend on which plan the budget and the measured
       host link gave) */
    const char *mc = getenv("NWC_MEM_COMPRESS");
    const int only_cmp = pm && !strcmp(pm, "compress");
    int auto_cmp = !mc && !only_cmp && act_low();
    size_t exact_arena = 0;   /* (the smallest exact plan's, where none fits) */
    int allow_cmp = only_cmp || (mc && (!strcmp(mc, "bf16") || !strcmp(mc, "fp8")));
    int allow_re = (!pm || strcmp(pm, "offload")) && !only_cmp;
    /* (the budget: the program's, else on the GPU the device's free memory; data-parallel replicas cannot offload: dp.c) */
    const int autob = budget && !vram_is_set() && gpu;
    /* (not in a data parallel step - replicas or all-reduces over the nodes, dp.c: its runs do not take transfers; it recomputes.
       NWC_VRAM below a net test's step stopped its workers with "planned with host offload: not supported") */
    int allow_off = (!pm || strcmp(pm, "recompute")) && !only_cmp && !nwc_net_sync;
    const char *mo = getenv("NWC_MEM_OVERLAP");   /* (offloads on a copy stream: GPU) */
    /* (unset, on the GPU under the device's own budget (not NWC_VRAM): overlapped while the predicted host peak stays within 85%
       of the host's memory (its cgroup's limit, NWC_MEM_HOSTFRAC; below), planned again on the compute stream otherwise - mega2 P1024 on
       a PRO 6000 (job 1381): 8978 ms a step overlapped against 9570, its 72 GB pinned killing a 123 GB pod (job 1375)) */
    const int ov_auto = !mo && gpu && autob;
    int overlap = (gpu && mo && strcmp(mo, "0")) || (mo && !strcmp(mo, "cpu")) || ov_auto;   /* (cpu: the plan on the CPU too, its copies in order: debugging) */
    int nre = 0, noff = 0, ncmp = 0, nit = 0, ncand = 0, nwin = 0;
    for (int s = 0; s < ns; s++) ncand += c.cand[s];
    double extra = 0;
    size_t arena = packed(&c, v);
    const size_t arena0v = arena;
    if (nwc_mem_report()) mem_report(&c, v, "unplanned", arena);
    sv *w = malloc(((size_t)ns + 1) * sizeof *w), *v0 = malloc(((size_t)ns + 1) * sizeof *v0);
    memcpy(v0, v, (size_t)ns * sizeof *v);
    double t0 = now_s();
    int *sc = malloc(((size_t)ns + 1) * sizeof *sc);
    /* (a greedy mix of both remedies can stall above the budget, its recomputations keeping inputs live: then offload alone) */
    /* the chooser: the greedy under several mixes of the remedies, the one that fits at the least estimated time kept (else the
       smallest arena): 0 every remedy allowed, 1 recompute alone, 2 single buffers (no windows), 3 offload alone;
       NWC_MEM_CHOOSE=0: the first that fits (0, then 3) */
    static const char *const aname[4] = {"every remedy", "recompute alone", "single-buffer remedies", "offload alone"};
    const char *ce = getenv("NWC_MEM_CHOOSE"), *wenv = getenv("NWC_MEM_WINDOW");
    const int choose = !(ce && !strcmp(ce, "0")), allow_re0 = allow_re, allow_off0 = allow_off;
    /* (the mixes at once, a thread each: the full winding net at 192^3 on 16 GB planned 7 s one mix, 22 s four in turn, 11 -
       13 s mix 0 then the others at once) */
    enum { CMP_PASSES = 6 };
    int npass = 0;
    /* (NWC_MEM_HOSTCAP=GB: the offloads' host bytes at most, recomputing the rest) */
    double hcap = getenv("NWC_MEM_HOSTCAP") ? atof(getenv("NWC_MEM_HOSTCAP")) * 1e9 : 0;   /* (< 0: none, offloads chosen at their synchronous cost) */
    nwc_plan_last_cmpexact = 0;
replan:;
    int bat = -1, nat = 0;
    const size_t arena0 = arena;   /* (unplanned) */
    mixjob J[4];
    int run[4] = {0};
    if (budget && target0 > 0 && (double)arena0 > target0) {
        const int wok = !(wenv && !strcmp(wenv, "0"));
        for (int m = 0; m < 4; m++) {
            J[m] = (mixjob){.c = &c, .v0 = v0, .allow_re = m == 3 ? 0 : allow_re0, .allow_off = m == 1 ? 0 : allow_off0, .allow_cmp = allow_cmp,
                            .allow_win = m != 2 && wok, .overlap = overlap, .gpu = gpu, .target0 = target0, .hcap = hcap};
            run[m] = m == 0 || (m == 3 && allow_off0 && allow_re0) || (choose && allow_re0 && ((m == 1 && allow_off0) || (m == 2 && wok)));
            J[m].v = m ? malloc(((size_t)ns + 1) * sizeof *v) : v;
        }
        /* (choosing: every mix at once, mix 0 on this thread; else mix 0, then offload alone if it does not fit) */
        pthread_t th[4];
        int started[4] = {0};
        if (choose)
            for (int m = 1; m < 4; m++)
                if (run[m]) started[m] = !pthread_create(&th[m], nullptr, mix_run, &J[m]);
        mix_run(&J[0]);
        const int done0 = !choose && (double)J[0].arena <= target0;
        for (int m = 1; m < 4 && !done0; m++)
            if (run[m] && !started[m]) mix_run(&J[m]);   /* (no thread, or not choosing: in turn) */
        for (int m = 1; m < 4; m++)
            if (started[m]) pthread_join(th[m], nullptr);
        int bfit = 0;
        for (int m = 0; m < 4; m++) {
            if (!run[m] || (m && done0)) continue;
            const int fit = (double)J[m].arena <= target0;
            nat++;
            if (nwc_perflint())
                nwc_remark("mem", 3, p, -1, nullptr, "mem-choice", -1, nullptr,
                           "plan with %s: arena %.1f MB %s the budget, %d recomputed (%d windows), %d offloaded, %d compressed, +%.1f ms estimated",
                           aname[m], (double)J[m].arena / 1e6, fit ? "within" : "over", J[m].nre, J[m].nwin, J[m].noff, J[m].ncmp, J[m].extra * 1e3);
            if (getenv("NWC_PLAN_VERBOSE") && !strcmp(getenv("NWC_PLAN_VERBOSE"), "5"))
                fprintf(stderr, "nwc plan: %s: arena %.1f MB (at most %.1f), %d recomputed, %d taken back, %d offloaded, +%.1f ms, %d rounds\n", aname[m], (double)J[m].arena / 1e6, target0 / 1e6, J[m].nre, J[m].nback,
                        J[m].noff, J[m].extra * 1e3, J[m].nit);
            /* (NWC_MEM_CHOOSE=0: the first that fits, mix 0 then 3, as before the chooser) */
            if (bat < 0 || (fit && (!bfit || (choose && J[m].extra < J[bat].extra))) || (!fit && !bfit && J[m].arena < J[bat].arena)) bat = m, bfit = fit;
        }
        if (bat > 0) memcpy(v, J[bat].v, (size_t)ns * sizeof *v);
        nre = J[bat].nre, noff = J[bat].noff, ncmp = J[bat].ncmp, nwin = J[bat].nwin, nit = J[bat].nit, extra = J[bat].extra;
        for (int m = 1; m < 4; m++) free(J[m].v);
        /* (no exact plan fits: again with bf16 copies; and back to the exact one where they do not make it fit or 1 % smaller) */
        const int tryc = auto_cmp && !allow_cmp && !bfit, back = auto_cmp && allow_cmp && !bfit && (double)J[bat].arena > 0.99 * (double)exact_arena;
        if (tryc || back) {
            if (tryc) exact_arena = J[bat].arena;
            else auto_cmp = 0;
            allow_cmp = tryc;
            memcpy(v, v0, (size_t)ns * sizeof *v);
            nre = noff = ncmp = nit = nwin = 0, extra = 0;
            goto replan;
        }
        if (getenv("NWC_PLAN_VERBOSE") && strcmp(getenv("NWC_PLAN_VERBOSE"), "0") && nat > 1)
            fprintf(stderr, "nwc plan: %d mixes planned, %s kept (+%.1f ms estimated), %.1f s\n", nat, aname[bat], extra * 1e3, now_s() - t0);
    }
    if (budget && getenv("NWC_MEM_RE_ALL") && strcmp(getenv("NWC_MEM_RE_ALL"), "0"))   /* (tests: every candidate left recomputed too) */
        for (int s = 0; s < ns; s++)
            if (c.cand[s] && !v[s].mode) apply_m(&c, v, s, PM_RE), nre++;
    /* a compressed buffer is offloaded instead (exact) where its bf16 copy's rounding would break a step that needs its bits: read
       back by a recomputation (the recomputed values differ from the ones the forward pass kept beside them) or by a kernel
       comparing for equality (an argmax's gradient: x == max). megadv train at gside 64 (MEGADV_CROPS=2, NWC_VRAM=6500M, CPU):
       attention's qkv compressed, its rotary maps recomputed from the bf16 copy for the backward, the scores no longer matching
       the kept row maxima - NaN gradients in step 1, the loss NaN from step 2 (the same at 192^3 on a 5060 Ti) */
    int nbad = 0, nox = 0;   /* (this pass's; offloaded instead) */
    for (int s = 0; s < ns; s++) {
        if (v[s].mode != PM_CMP) continue;
        int bad = 0;
        for (int r = 0; r < ns && !bad; r++)
            if (v[r].mode == PM_RE && v[r].s1 > e0x(&v[s]))
                for (int j = 0; j < c.nin[r] && !bad; j++) bad = c.in[r][j] == s;
        for (int u = 0; u < c.nuse[s] && !bad; u++) {
            const kern *k = &p->k[c.use[s][u]];
            if (c.use[s][u] <= v[s].lastb) continue;
            for (int e = 0; e < k->p.n && !bad; e++) {   /* (two computed floats compared: not a mask's test against a constant) */
                const xn *x = &k->p.x[e];
                bad = x->k == X_BIN && x->op == B_EQ && k->p.x[x->a].ty == TY_F && k->p.x[x->a].k != X_CF && k->p.x[x->b].k != X_CF;
            }
        }
        /* (planned again without it: the chooser's other remedies, not a PCIe round trip. Each pass's plan may compress other
           such buffers: a second pass's offloaded 70 of NWC_MEM_COMPRESS=fp8's 86 in megadv M3 crops, 1 s a step on a 4.4 GB/s
           link (coord job 513); so up to CMP_PASSES passes, then offloaded) */
        if (bad && npass < CMP_PASSES) {
            if (!c.nocmp) c.nocmp = calloc((size_t)ns + 1, 1);
            c.nocmp[s] = 1, nwc_plan_last_cmpexact++, nbad++;
        } else if (bad) v[s].mode = PM_OFF, ncmp--, noff++, nwc_plan_last_cmpexact++, nox++;
    }
    if (nbad && npass++ < CMP_PASSES) {
        if (getenv("NWC_PLAN_VERBOSE") && strcmp(getenv("NWC_PLAN_VERBOSE"), "0"))
            fprintf(stderr, "nwc plan: %d compressed buffers read by a recomputation or an equality: planned again without compressing them\n", nwc_plan_last_cmpexact);
        memcpy(v, v0, (size_t)ns * sizeof *v);
        nre = noff = ncmp = nit = nwin = 0, extra = 0;
        goto replan;
    }
    if (nox && getenv("NWC_PLAN_VERBOSE") && strcmp(getenv("NWC_PLAN_VERBOSE"), "0"))
        fprintf(stderr, "nwc plan: %d compressed buffers offloaded instead (read by a recomputation or an equality)\n", nox);
    if (ov_auto && noff) {   /* (overlapped or not: the host's predicted peak with the host memory its offloads pin) */
        /* predicted: the process's resident memory now, plus the offloads' host bytes beyond the shared pinned room it holds (in
           the resident already), plus headroom for what grows later (loaders, other programs: NWC_MEM_HOSTRES GB, default 16);
           overlapped while it stays within 85% of the host's memory (its cgroup's limit; NWC_MEM_HOSTFRAC). mega2 P1024: 72.3 GB
           pinned overlapped, killed on a 118 GB cgroup (job 1375); the distill peaked at 142 GB on 551 (job 1393) */
        double hb = 0;
        for (int s = 0; s < ns; s++) hb += v[s].mode == PM_OFF || v[s].mode == PM_OFFA ? (double)c.bytes[s] : 0;
        const char *fe = getenv("NWC_MEM_HOSTFRAC"), *re = getenv("NWC_MEM_HOSTRES");
        const double fr = fe && atof(fe) > 0 ? atof(fe) : 0.85, ram = host_ram(), rss = proc_mem("VmRSS"), held = (double)pin_room_held(),
                     res = (re ? atof(re) : 16) * 1e9, pred = rss + fmax(hb - held, 0) + res;
        /* (and the device: an overlapped copy holds its buffer on the device until its download is done, so an overlapped plan
           may not fit where the compute stream's does - plan_auto's 1 MB budget: 1.11 MB after 12 offloads overlapped) */
        const int dev_ok = !overlap || (double)packed(&c, v) <= target0, fits = pred <= fr * ram && dev_ok;
        if (!getenv("NWC_QUIET"))
            fprintf(stderr,
                    "nwc plan: offloads %s: %.1f GB of host memory pinned; host peak predicted %.1f GB (resident %.1f, pinned room held %.1f, "
                    "headroom %.1f), %s %.0f%% of %.1f GB (NWC_MEM_OVERLAP unset)\n",
                    overlap ? (fits ? (hcap < 0 ? "overlapped on the copy stream, host-frugal" : "overlapped on the copy stream")
                                    : !dev_ok ? (hcap < 0 ? "overlapped, host-frugal, over the device's budget" : "overlapped, over the device's budget")
                                    : (hcap < 0 ? "too many to overlap, host-frugal too" : "too many to overlap"))
                            : "on the compute stream", hb / 1e9, pred / 1e9,
                    rss / 1e9, held / 1e9, res / 1e9, pred <= fr * ram ? "within" : "over", fr * 100, ram / 1e9);
        static int said;
        if (!said++) atexit(ov_peak_say);
        ov_pred = fmax(ov_pred, pred);
        if (overlap && !fits) {   /* (planned again: overlapped, its offloads chosen at their synchronous cost (host-frugal), then on the compute stream) */
            if (hcap < 0 || !ov_frugal()) overlap = 0;
            else hcap = -1;
            memcpy(v, v0, (size_t)ns * sizeof *v);
            nre = noff = ncmp = nit = nwin = 0, extra = 0;
            goto replan;
        }
    }
    /* the estimate that is told (the plan's line, nt_mem_info: what a batch in parts and the joint search weigh): the kernels run again at
       this GPU's rated speeds. The fixed 700 GB/s + 40 TMAC/s they are picked by were 1.3 to 1.5 x too low on an RTX 5060 Ti (the step
       times of six nets at half their arenas) and 2 x too high on an RTX PRO 5000. Picking by the rated speeds was no faster: of 24 cases on
       the 5060 Ti 19 within .6 %, two faster by .8 and 1.3 %, three slower by 1.2, 1.2 and 5.5 % */
    for (int s = 0; gpu && s < ns; s++)
        if (v[s].mode == PM_RE) {
            const double t = nwc_kern_rated(&p->k[c.writer[s]]);
            if (t > 0) extra += t + 2e-6 - c.kt[c.writer[s]];
        }
    nwc_plan_last_bd = nwc_plan_last_rsplit = 0;
    for (int s = 0; s < ns; s++) {
        const kern *w = &p->k[c.writer[s]];
        nwc_plan_last_bd += v[s].mode == PM_RE && w->kind == K_CONV && w->bd;
        nwc_plan_last_rsplit += v[s].mode == PM_RE && w->part && w->kind == K_MAP;
    }
    if (nwc_mem_report() && nre + noff + ncmp) mem_report(&c, v, "planned", packed(&c, v));
    if (nwc_perflint() && nre + noff + ncmp) {   /* (nwc-remark v1, layer mem: each decision, its bytes and estimated cost) */
        static const char *const mname[5] = {"", "recomputed", "offloaded", "compressed (bf16)", "offloaded (copy stream)"},
                                 *const mcat[5] = {"", "mem-recompute", "mem-offload", "mem-compress", "mem-offload"};
        for (int s = 0; s < ns; s++) {
            if (!v[s].mode) continue;
            const int m = v[s].mode, w = c.writer[s];
            const double ms = 1e3 * (m == PM_RE    ? c.kt[w]
                                     : m == PM_CMP ? 3.0 * (double)c.bytes[s] / (gpu ? 700e9 : 40e9)
                                     : m == PM_OFFA ? offa_cost(&c, v, s)
                                                   : 2.0 * (double)c.bytes[s] / c.bw_pcie);
            nwc_remark("mem", 3, p, -1, nullptr, mcat[m], -1, "a larger budget (NWC_VRAM), a smaller patch or batch, or lower-precision activations (NWC_ACT)",
                       "%.1f MB %s between kernels %d and %d (%s), ~%.2f ms a step: %s", (double)c.bytes[s] / 1e6, mname[m], v[s].lastb, v[s].cut,
                       w >= 0 && p->k[w].lop ? p->k[w].lop : "?", ms, "the step's live peak over the memory budget");
        }
        nwc_remark("mem", 3, p, -1, nullptr, "mem-plan", -1, nullptr,
                   "budget %.1f MB (%s) less %.1f MB parameters and optimiser state: live peak %.1f MB, %d recomputed, %d offloaded (%.1f MB host), %d compressed, "
                   "+%.1f ms estimated", budget / 1e6, autob ? "the device's free memory" : "NWC_VRAM", nwc_persist_bytes() / 1e6, live / 1e6, nre, noff,
                   0.0, ncmp, extra * 1e3);
    }
    if (getenv("NWC_PLAN_VERBOSE") && !strcmp(getenv("NWC_PLAN_VERBOSE"), "4")) {   /* (4: the offloads, their gaps and copies in the plan's time) */
        fprintf(stderr, "nwc plan: offloads: step estimated %.1f ms, bw %.1f GB/s\n", c.kcum[nk] * 1e3, c.bw_pcie / 1e9);
        for (int s = 0; s < ns; s++)
            if (v[s].mode == PM_OFFA || v[s].mode == PM_OFF)
                fprintf(stderr, "nwc plan:   s%d %.1f MB mode %d lastb %d cut %d gap %.1f..%.1f ms (%.1f) dur %.1f cost %.2f\n", s, c.bytes[s] / 1e6, v[s].mode, v[s].lastb, v[s].cut,
                        c.kcum[v[s].lastb + 1] * 1e3, c.kcum[v[s].cut] * 1e3, (c.kcum[v[s].cut] - c.kcum[v[s].lastb + 1]) * 1e3, c.bytes[s] / c.bw_pcie * 1e3, offa_cost(&c, v, s) * 1e3);
    }
    if (ncmp) fprintf(stderr, "nwc plan: %d buffers held as %s copies to fit the budget: the step's values differ from an exact plan's (NWC_MEM_COMPRESS=0: never)\n", ncmp, cmp_fp8() ? "e4m3" : "bf16");
    if (nre + noff + ncmp) rewrite(&c, v);
    else {
        item *it = calloc((size_t)ns + 1, sizeof *it);
        for (int s = 0; s < ns; s++)
            if (c.inarena[s]) it[s] = (item){c.bytes[s], 0, c.pinned[s] ? -1e300 : v[s].s0, c.pinned[s] ? 1e300 : e0x(&v[s])};
        place(&c, v, it, nullptr, ns);
        free(it);
    }
    if (getenv("NWC_NO_PLAN") && strcmp(getenv("NWC_NO_PLAN"), "0")) {   /* every buffer its own memory (as before the planner) */
        size_t off = 0;
        for (int s = 0; s < p->nslot; s++)
            if (p->slot[s].kind == SB_TEMP || (p->slot[s].kind == SB_INPUT && gpu)) p->slot[s].off = off, off += al(nwc_slot_bytes(&p->slot[s]));
        p->arena_bytes = off;
    }
    p->mem = (nt_mem_info){.budget = budget, .naive = (int64_t)naive, .live = (int64_t)live, .arena = (int64_t)p->arena_bytes,
                           .params = nwc_persist_bytes(), .host = (int64_t)p->host_bytes, .recompute = nre, .offload = noff, .compress = ncmp, .extra_s = extra,
                           .kernels = p->nk, .step_s = kts};
    last = p->mem;
    if (budget && (double)p->arena_bytes > target0) {   /* (no plan found within the budget: say why, once a program) */
        fprintf(stderr, "nwc plan: the step does not fit the %s budget of %.1f MB: parameters and optimiser state %.1f MB, live peak %.1f MB, "
                        "arena %.1f MB after %d recomputed and %d offloaded (%s); a smaller patch or batch, NWC_ACT=bf16, or a larger NWC_VRAM\n",
                autob ? "device's" : "set", budget / 1e6, nwc_persist_bytes() / 1e6, live / 1e6, p->arena_bytes / 1e6, nre, noff,
                target0 <= 0 ? "the parameters alone exceed it" : "no more buffers can be recomputed or offloaded");
        if (gpu) {   /* (the device's budget is what is free: what else holds it) */
            char held[400];
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            nwc_dev_held(held, sizeof held);
            fprintf(stderr, "nwc plan: the device: %.2f GB, %.2f GB free; persistent tensors %.2f GB on it; %s\n", tot / 1e9, fr / 1e9,
                    persist_dev_bytes() / 1e9, held);
        }
    }
    double inb = 0;   /* (jit.c inputs_prefetch's, for a step that another follows) */
    for (int s = 0; s < ns && gpu; s++) inb += p->slot[s].kind == SB_INPUT && c.bytes[s] >= 1 << 20 ? (double)c.bytes[s] : 0;
    if (getenv("NWC_PLAN_VERBOSE") && strcmp(getenv("NWC_PLAN_VERBOSE"), "0"))
        fprintf(stderr, "nwc plan: %d kernels, buffers %.1f MB, live peak %.1f MB, arena %.1f MB (budget %.1f MB%s less %.1f MB parameters): "
                        "%d recomputed (%d windows), %d offloaded (%.1f MB host), +%.2f ms estimated, %d compressed; %d candidates, %d rounds, %.1f s; %d stored over an input; on the card besides, up to %.1f MB: second copies of the inputs\n",
                nk, naive / 1e6, live / 1e6, p->arena_bytes / 1e6, budget / 1e6, autob ? " free" : "", nwc_persist_bytes() / 1e6, nre, nwin, noff, p->host_bytes / 1e6,
                extra * 1e3, ncmp, ncand, nit, now_s() - t0, nwc_plan_last_over, inb / 1e6);
    if (getenv("NWC_PLAN_VERBOSE") && !strcmp(getenv("NWC_PLAN_VERBOSE"), "5") && budget && (double)arena0v > target0) {   /* (5: what is live at the plan's peak, and what making it again reads) */
        double tpk = 0;
        peak(&c, v, 0, nullptr, E, &tpk);
        for (int s = 0; s < ns; s++)
            if (v[s].mode && (double)c.bytes[s] >= 3e-2 * live)
                fprintf(stderr, "nwc plan: %s b%d %.1f MB (k%d %s) %.1f..%.1f, %.1f..%.1f\n", v[s].mode == PM_RE ? "recomputed" : "moved", s, c.bytes[s] / 1e6, c.writer[s], p->k[c.writer[s]].lop ? p->k[c.writer[s]].lop : "?",
                        v[s].s0 / 1e3, v[s].e0 / 1e3, v[s].s1 / 1e3, v[s].e1 / 1e3);
        for (int s = 0; s < ns; s++) {
            const int live1 = tpk >= v[s].s0 && tpk <= v[s].e0, live2 = v[s].mode && tpk >= v[s].s1 && tpk <= v[s].e1;
            if (!c.inarena[s] || (!live1 && !live2) || (double)c.bytes[s] < 1e-2 * live) continue;
            fprintf(stderr, "nwc plan: at %.1f: b%d %.1f MB mode %d %.1f..%.1f, %.1f..%.1f lastb %d cut %d%s; writer k%d reads", tpk / 1e3, s, c.bytes[s] / 1e6, v[s].mode, v[s].s0 / 1e3,
                    v[s].e0 / 1e3, v[s].s1 / 1e3, v[s].e1 / 1e3, v[s].lastb, v[s].cut, c.cand[s] ? " (a candidate)" : "", c.writer[s]);
            for (int j = 0; j < c.nin[s]; j++) if (c.bytes[c.in[s][j]] > 1 << 20) fprintf(stderr, " b%d(%.1f MB, to %.1f)", c.in[s][j], c.bytes[c.in[s][j]] / 1e6, v[c.in[s][j]].e0 / 1e3);
            fprintf(stderr, "\n");
        }
    }
    if (getenv("NWC_PLAN_VERBOSE") && !strcmp(getenv("NWC_PLAN_VERBOSE"), "2"))   /* (2: the buffers written by reductions through partials) */
        for (int s = 0; s < ns; s++)
            if (c.writer[s] >= 0 && p->k[c.writer[s]].part && p->k[c.writer[s]].out == s)
                fprintf(stderr, "nwc plan:   b%d (%.2f MB) written by kernel %d (kind %d) through partials: %s, mode %d, uses %d, multi %d, root %d\n", s,
                        c.bytes[s] / 1e6, c.writer[s], p->k[c.writer[s]].kind, c.cand[s] ? "a candidate" : "no candidate", v[s].mode, c.nuse[s], multi[s], isroot[s]);
    if (getenv("NWC_PLAN_VERBOSE") && !strcmp(getenv("NWC_PLAN_VERBOSE"), "3"))   /* (3: the buffers whose writer reads a parameter, their uses) */
        for (int s = 0; s < ns; s++) {
            if (c.writer[s] < 0 || p->k[c.writer[s]].out != s) continue;
            int sl[256], par = -1;
            const int n = nwc_kslots(p, &p->k[c.writer[s]], sl);
            for (int j = 0; j < n; j++)
                if (p->slot[sl[j]].kind == SB_PARAM) par = sl[j];
            if (par < 0) continue;
            fprintf(stderr, "nwc plan:   b%d (%.2f MB, kind %d writer %d) reads parameter b%d (wr %d, writer %d): %s, multi %d, root %d, uses", s, c.bytes[s] / 1e6,
                    p->k[c.writer[s]].kind, c.writer[s], par, p->slot[par].wr, c.writer[par], c.cand[s] ? "a candidate" : "no candidate", multi[s], isroot[s]);
            for (int u = 0; u < c.nuse[s]; u++) fprintf(stderr, " %d", c.use[s][u]);
            fprintf(stderr, "; the parameter's");
            for (int u = 0; u < c.nuse[par]; u++) fprintf(stderr, " %d%s", c.use[par][u], kwrote(p, &p->k[c.use[par][u]], par) ? "w" : "");
            fprintf(stderr, "\n");
        }
    for (int s = 0; s < ns; s++) free(c.use[s]), free(c.in[s]);
    free(c.nocmp), free(c.inarena), free(c.pinned), free(c.cand), free(c.bytes), free(c.writer), free(c.use), free(c.nuse), free(c.in), free(c.nin), free(c.kt), free(c.kcum), free(c.over), free(c.overby), free(c.ovl);
    free(multi), free(isroot), free(v), free(v0), free(w), free(E), free(sc);
}

#include <time.h>
static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* the transfers before kernel i (i = nk: after the last). A transfer with a join (NWC_MEM_OVERLAP, GPU, a stream given) runs on
   the program's copy stream for its direction, after the kernels before it (an event), and the stream waits for it before kernel `join`; at the
   end (i = nk) for every one still out, so a step (and its captured graph) ends with them all */
static void xfer_issue(jprog *p, int i, void **B, void *stream, jxstate *X);
/* NWC_MEM_OVERLAP_LATE=1 (testing, CPU with NWC_MEM_OVERLAP=cpu): each overlapped copy made as late as its joins allow - a
   download as its join's kernel is reached (its source read then: a kernel before it overwriting the buffer shows), an upload
   likewise (a kernel before its join reading the buffer reads what was there) - the copy streams at their slowest, so a missing
   join changes the step's values on the CPU, not only a GPU's timing. An upload makes its download first */
static int late_on(const jprog *p)
{
    const char *e = p->backend != BK_GPU && p->nxf ? getenv("NWC_MEM_OVERLAP_LATE") : nullptr;   /* (read each time: plan_test sets it) */
    return e && !strcmp(e, "1");
}
static _Thread_local const jprog *late_p;
static _Thread_local char *late_pend;   /* (per transfer: issued, not yet made) */
static void late_do(jprog *p, int j, void **B, jxstate *X)
{
    if (!late_pend[j]) return;
    const jxfer *x = &p->xf[j];
    if (x->dir)
        for (int d = j - 1; d >= 0; d--)
            if (!p->xf[d].dir && p->xf[d].hoff == x->hoff) {
                late_do(p, d, B, X);
                break;
            }
    char *h = (char *)X->xhost + x->hoff;
    if (x->dir) memcpy(B[x->slot], h, x->bytes);
    else memcpy(h, B[x->slot], x->bytes);
    late_pend[j] = 0;
}
static void late_run(jprog *p, int i, void **B, jxstate *X)
{
    if (late_p != p) late_p = p, free(late_pend), late_pend = calloc((size_t)p->nxf + 1, 1);
    for (int j = 0; j < p->nxf; j++)
        if (late_pend[j] && (p->xf[j].join <= i || i >= p->nk)) late_do(p, j, B, X);
}
/* NWC_JOIN_TIME=1 (measuring; uncaptured): the compute stream's time at each overlapped transfer's join - an event either side
   of the wait, so a copy not done by its join shows as that join's stall - summed per transfer, printed at exit (the largest
   first, with each one's bytes and direction). A profile charges such a stall to the kernel after the join. Libcuda only: under
   nvrm a stream's wait holds its next kernel, not the event after it, so the joins read ~0 there (vast job 1496) */
typedef struct { const jprog *p; int j; cudaEvent_t a, b; int pend; double sum; long n; jxfer x; int nk; } jtent;   /* (x, nk: copies - the program may be gone at exit) */
static jtent *jt;
static int njt, cjt;
static pthread_mutex_t jt_mu = PTHREAD_MUTEX_INITIALIZER;
int nwc_plan_jointime(void)
{
    static int on = -1;
    if (on < 0) on = getenv("NWC_JOIN_TIME") && strcmp(getenv("NWC_JOIN_TIME"), "0");
    return on;
}
static void jt_take(jtent *e)
{
    if (!e->pend) return;
    float ms = 0;
    cudaEventSynchronize(e->b);
    if (!cudaEventElapsedTime(&ms, e->a, e->b)) e->sum += ms, e->n++;
    e->pend = 0;
}
static int jt_cmp(const void *x, const void *y)
{
    const jtent *a = x, *b = y;
    return (a->sum < b->sum) - (a->sum > b->sum);
}
static void jt_say(void)
{
    double tot = 0;
    long n = 0;
    for (int i = 0; i < njt; i++) jt_take(&jt[i]), tot += jt[i].sum, n += jt[i].n;
    qsort(jt, (size_t)njt, sizeof *jt, jt_cmp);
    fprintf(stderr, "nwc join time: %.1f ms waiting at %ld overlapped-transfer joins (NWC_JOIN_TIME)\n", tot, n);
    for (int i = 0; i < njt && i < 30 && jt[i].sum > 0; i++) {
        const jxfer *x = &jt[i].x;
        fprintf(stderr, "  %9.1f ms %5ld joins  %s %8.1f MB s%d (issued before kernel %d, joined before %d of %d)\n", jt[i].sum, jt[i].n, x->dir ? "up  " : "down",
                x->bytes / 1e6, x->slot, x->at, x->join, jt[i].nk);
    }
}
static jtent *jt_get(const jprog *p, int j)
{
    pthread_mutex_lock(&jt_mu);
    jtent *e = nullptr;
    for (int i = 0; i < njt && !e; i++)
        if (jt[i].p == p && jt[i].j == j) e = &jt[i];
    if (!e) {
        if (njt == cjt) cjt = cjt ? 2 * cjt : 256, jt = realloc(jt, (size_t)cjt * sizeof *jt);
        e = &jt[njt++];
        *e = (jtent){.p = p, .j = j, .x = p->xf[j], .nk = p->nk};
        cudaEventCreate(&e->a), cudaEventCreate(&e->b);
        if (njt == 1) atexit(jt_say);
    }
    pthread_mutex_unlock(&jt_mu);
    return e;
}
void nwc_plan_xfer(jprog *p, int i, void **B, void *stream) { nwc_plan_xfer_on(p, i, B, stream, &p->xs); }
void nwc_plan_xfer_on(jprog *p, int i, void **B, void *stream, jxstate *X)
{
    /* (a dry run, MCUDA_DRY: no transfers - their copies do nothing there, but a download wrote its zeros into the pinned host
       buffer, which is the offloaded bytes' full size: the SSL step's dry plans at 16 GB took 150 GB of host RAM and the host's
       OOM killer took other jobs) */
    static int dry = -1;
    if (dry < 0) dry = p->backend == BK_GPU && getenv("MCUDA_DRY") && strcmp(getenv("MCUDA_DRY"), "0");
    if (!p->nxf || dry) return;
    /* the joins of transfers issued before kernel i's own, then its transfers, then the joins of those (one may join at once:
       its done event is recorded only as it is issued - waited on before, a captured graph's wait named the previous step's
       record, uncaptured work, and CUDA refused the capture). An upload issued at i after a download joined at i (the gap
       no longer than the copies) must not start before it: the joins first (the full winding net at 128^3, NWC_VRAM=5G: the
       loss off from step 0 and run to run) */
    static int dbg_sync = -1;   /* (NWC_MEM_OVERLAP_SYNC=1, debugging: each overlapped transfer joined as it is issued) */
    if (dbg_sync < 0) dbg_sync = getenv("NWC_MEM_OVERLAP_SYNC") && strcmp(getenv("NWC_MEM_OVERLAP_SYNC"), "0");
    const int i0 = i < p->nk ? p->xfi[i] : p->nxf, i1 = i < p->nk ? p->xfi[i + 1] : p->nxf;
    if (late_on(p)) late_run(p, i, B, X);   /* (NWC_MEM_OVERLAP_LATE: the copies due by kernel i, at their latest) */
    for (int pass = 0; pass < 2; pass++) {
        if (pass) xfer_issue(p, i, B, stream, X);
        if (!(p->backend == BK_GPU && stream && X->xev)) continue;
        for (int j = 0; j < p->nxf; j++)
            if ((j >= i0 && j < i1) == pass && p->xf[j].join >= 0 && (p->xf[j].join == i || (i == p->nk && p->xf[j].join > i) || (pass && dbg_sync))) {
                jtent *te = nwc_plan_jointime() ? jt_get(p, j) : nullptr;   /* (NWC_JOIN_TIME: the wait timed) */
                if (te) jt_take(te), cudaEventRecord(te->a, (cudaStream_t)stream);
                const cudaError_t e = cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)X->xev[2 * j + 1], 0);
                if (e) nwc_fail("plan: transfer join: %s", cudaGetErrorString(e));
                if (te) cudaEventRecord(te->b, (cudaStream_t)stream), te->pend = 1;
            }
    }
}
/* A plan's pinned host memory (the offloaded buffers' room: megadv SSL on a 16 GB card, 21 GB): mapped here, its pages made by
   threads at once, then registered with the driver - cudaMallocHost made them one at a time in the kernel, 8.2 s for 22.5 GB
   on a vast 5060 Ti box (2.7 GB/s) and 3.2 s to free them at exit, before the first step could start. NWC_PIN_PAR=0: by
   cudaMallocHost, as before (also the fallback where the driver refuses to register) */
typedef struct { char *p; size_t n; } pin_part;
static void *pin_touch(void *a)
{
    const pin_part *c = a;
    for (size_t i = 0; i < c->n; i += 4096) c->p[i] = 0;
    return nullptr;
}
static size_t pin_bytes;   /* (the rooms held, bytes) */
size_t nwc_plan_pin_bytes(void) { return pin_bytes; }
static void *nwc_pin_alloc0(size_t n, int *reg);
static void *nwc_pin_alloc(size_t n, int *reg)
{
    void *h = nwc_pin_alloc0(n, reg);
    if (h) __atomic_fetch_add(&pin_bytes, n, __ATOMIC_RELAXED);
    return h;
}
/* MemAvailable, bytes; -1: not told */
long long nwc_host_avail(void)
{
    long long avail = -1, kb;
    FILE *f = fopen("/proc/meminfo", "r");
    char ln[256];
    while (f && fgets(ln, sizeof ln, f))
        if (sscanf(ln, "MemAvailable: %lld kB", &kb) == 1) avail = kb * 1024;
    if (f) fclose(f);
    return avail;
}
/* whether n bytes of host memory can be had: Windows is asked to promise them all once, which a limit on the process (a job's) refuses too;
   elsewhere MemAvailable tells. malloc and mmap say yes to everything, and the first touch of a page that cannot be had ends the process -
   a plan's 9.5 GB of moved buffers under a limit of 9 was a SIGSEGV in pin_touch's threads, with no word of what was too large */
int nwc_host_room(size_t n)
{
    void *k = dlopen("kernel32.dll", RTLD_NOW);
    if (!k) {
        const long long a = nwc_host_avail();
        return a < 0 || (long long)n <= a;
    }
    typedef long (*fn)(...);
    const fn get = (fn)dlsym(k, "VirtualAlloc"), put = (fn)dlsym(k, "VirtualFree");
    const long p = get && put ? get(0L, (long)n, 0x3000L /* reserve, commit */, 4L /* read, write */) : 1;
    if (p > 1) put(p, 0L, 0x8000L);
    dlclose(k);
    return p != 0;
}
static void *nwc_pin_alloc0(size_t n, int *reg)
{
    void *h = nullptr;
    *reg = 0;
    if (!nwc_host_room(n)) return nullptr;
    const char *e = getenv("NWC_PIN_PAR");
    if (!(e && !strcmp(e, "0")) && n >= ((size_t)64 << 20)) {
        char *m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m != MAP_FAILED) {
            int t = nwc_cpus();
            if (t > 16) t = 16;
            if (t < 1) t = 1;
            pthread_t th[16];
            pin_part c[16];
            const size_t per = (n / (size_t)t + 4095) & ~(size_t)4095;
            int nt = 0;
            for (int i = 0; i < t; i++) {
                const size_t o = per * (size_t)i;
                if (o >= n) break;
                c[i] = (pin_part){m + o, o + per > n ? n - o : per};
                if (pthread_create(&th[i], nullptr, pin_touch, &c[i])) pin_touch(&c[i]);
                else nt = i + 1;
            }
            for (int i = 0; i < nt; i++) pthread_join(th[i], nullptr);
            if (!cudaHostRegister(m, n, cudaHostRegisterDefault)) return *reg = 1, m;
            cudaGetLastError();
            munmap(m, n);
        }
    }
    if (cudaMallocHost(&h, n)) return nullptr;
    return h;
}
static void nwc_pin_free(void *h, size_t n, int reg)
{
    __atomic_fetch_sub(&pin_bytes, n, __ATOMIC_RELAXED);
    nwc_gfreed(h, n);
    if (!reg) {
        cudaFreeHost(h);
        return;
    }
    cudaHostUnregister(h);
    munmap(h, n);
}
/* the programs' pinned host room, one for all (a program's own state, not a data-parallel replica's): a run's offloads come back
   within the run and the runs are enqueued one after another, so every program's offloaded buffers can use the same bytes, the
   room the largest program needs - as the device arena is shared. Each its own: mega's P1024 distill held a 35 GB room for each
   student program it built (its augmentation variants), 125 GB of host before step 1 on a 170 GB pod (job 1314). Grown, the old
   room is freed after the device has finished with it. NWC_PIN_SHARE=0: a room each, as before */
static struct { void *h; size_t n; int reg; } pin_room;
static pthread_mutex_t pin_mu = PTHREAD_MUTEX_INITIALIZER;
static int pin_share(void)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_PIN_SHARE") && !strcmp(getenv("NWC_PIN_SHARE"), "0"));
    return on;
}
static size_t pin_room_held(void)
{
    if (!pin_share()) return 0;
    pthread_mutex_lock(&pin_mu);
    const size_t n = pin_room.n;
    pthread_mutex_unlock(&pin_mu);
    return n;
}
static void *pin_room_get(size_t n, size_t *got)
{
    pthread_mutex_lock(&pin_mu);
    if (pin_room.n < n) {
        if (pin_room.h) {
            cudaDeviceSynchronize();
            nwc_pin_free(pin_room.h, pin_room.n, pin_room.reg);
        }
        pin_room.n = n, pin_room.h = nwc_pin_alloc(n, &pin_room.reg);
        if (!pin_room.h) pin_room.n = 0;
    }
    void *h = pin_room.h;
    *got = pin_room.n;
    pthread_mutex_unlock(&pin_mu);
    return h;
}
/* the shared room as p's transfers' host memory: fetched each time, it may have grown */
static void xhost_fetch(jprog *p)
{
    jxstate *X = &p->xs;
    if (p->backend == BK_GPU && pin_share() && (!X->xhost || X->xreg == -1)) {
        X->xhost = pin_room_get(p->host_bytes ? p->host_bytes : 1, &X->xhn);
        X->xreg = -1;
        if (!X->xhost) X->xreg = 0;
    }
}
/* (a captured run's transfers name the room's address: its replay is the same run only while the room is where it was) */
void *nwc_plan_xhost(jprog *p)
{
    if (!p->nxf) return nullptr;
    xhost_fetch(p);
    return p->xs.xhost;
}
static void xfer_issue(jprog *p, int i, void **B, void *stream, jxstate *X)
{
    const int ov = p->backend == BK_GPU && stream;
    if (i >= p->nk || p->xfi[i] >= p->xfi[i + 1]) return;
    if (X == &p->xs) xhost_fetch(p);
    if (!X->xhost) {
        if (p->backend == BK_GPU) {
            X->xhn = p->host_bytes ? p->host_bytes : 1;
            if (!(X->xhost = nwc_pin_alloc(X->xhn, &X->xreg))) {
                /* (the offloaded buffers' pinned host copy: with too little RAM, or the driver's mapping refused, say which and how much) */
                const long long avail = nwc_host_avail();
                nwc_fail("plan: %.1f GB of pinned host memory for the offloaded buffers refused (the host: %.1f GB available%s); "
                         "a larger NWC_VRAM, a smaller patch or batch, or a host with more memory",
                         p->host_bytes / 1e9, avail / 1e9,
                         avail >= 0 && (long long)p->host_bytes > avail ? ": not enough" : ": a limit on this process, or the driver refused it");
            }
        } else {
            X->xhn = p->host_bytes ? p->host_bytes : 1;
            if (!nwc_host_room(X->xhn) || !(X->xhost = malloc(X->xhn))) nwc_fail("plan: %.1f GB of host memory for the buffers moved out refused (%.1f GB available)", X->xhn / 1e9, nwc_host_avail() / 1e9);
            __atomic_fetch_add(&pin_bytes, X->xhn, __ATOMIC_RELAXED);   /* (counted as a room: NWC_HOST_REPORT) */
        }
    }
    if (ov && !X->xev) {
        int any = 0;
        for (int j = 0; j < p->nxf; j++) any |= p->xf[j].join >= 0;
        if (any) {
            for (int d = 0; d < 2; d++) {
                cudaStream_t cs;
                if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking)) nwc_fail("plan: copy stream");
                X->xcs[d] = cs;
            }
            X->xev = calloc((size_t)(2 * p->nxf + 1), sizeof *X->xev);
            for (int j = 0; j < 2 * p->nxf; j++)
                if (cudaEventCreateWithFlags((cudaEvent_t *)&X->xev[j], cudaEventDisableTiming)) nwc_fail("plan: transfer event");
        }
    }
    for (int j = p->xfi[i]; j < p->xfi[i + 1]; j++) {
        const jxfer *x = &p->xf[j];
        char *h = (char *)X->xhost + x->hoff;
        if (p->backend == BK_GPU) {
            cudaStream_t st = (cudaStream_t)stream;
            if (ov && x->join >= 0 && X->xev) {
                st = (cudaStream_t)X->xcs[x->dir];
                if (cudaEventRecord((cudaEvent_t)X->xev[2 * j], (cudaStream_t)stream) || cudaStreamWaitEvent(st, (cudaEvent_t)X->xev[2 * j], 0))
                    nwc_fail("plan: transfer start");
                if (x->dir)   /* (an upload after its download, whatever the joins: the host copy complete) */
                    for (int d = j - 1; d >= 0; d--)
                        if (!p->xf[d].dir && p->xf[d].hoff == x->hoff) {
                            if (p->xf[d].join >= 0 && cudaStreamWaitEvent(st, (cudaEvent_t)X->xev[2 * d + 1], 0)) nwc_fail("plan: transfer order");
                            break;
                        }
            }
            const cudaError_t e = x->dir ? cudaMemcpyAsync(B[x->slot], h, x->bytes, cudaMemcpyHostToDevice, st)
                                         : cudaMemcpyAsync(h, B[x->slot], x->bytes, cudaMemcpyDeviceToHost, st);
            if (e) nwc_fail("plan: transfer: CUDA error %d", (int)e);
            if (st != (cudaStream_t)stream && cudaEventRecord((cudaEvent_t)X->xev[2 * j + 1], st)) nwc_fail("plan: transfer done");
        } else if (late_on(p) && x->join >= 0) {
            if (late_p != p) late_p = p, free(late_pend), late_pend = calloc((size_t)p->nxf + 1, 1);
            late_pend[j] = 1;
            if (x->join <= i) late_do(p, j, B, X);   /* (joined at once) */
        } else if (x->dir) memcpy(B[x->slot], h, x->bytes);
        else memcpy(h, B[x->slot], x->bytes);
    }
}
void nwc_plan_xstate_free(const jprog *p, jxstate *X)
{
    if (X->xhost && X->xreg != -1) {   /* (-1: the shared room's, not this program's) */
        if (p->backend == BK_GPU) nwc_pin_free(X->xhost, X->xhn, X->xreg);
        else free(X->xhost), __atomic_fetch_sub(&pin_bytes, X->xhn, __ATOMIC_RELAXED);
    }
    if (X->xev) {
        for (int j = 0; j < 2 * p->nxf; j++) cudaEventDestroy((cudaEvent_t)X->xev[j]);
        cudaStreamDestroy((cudaStream_t)X->xcs[0]), cudaStreamDestroy((cudaStream_t)X->xcs[1]);
    }
    free(X->xev);
    X->xhost = nullptr, X->xev = nullptr, X->xcs[0] = X->xcs[1] = nullptr;
}
void nwc_plan_free(jprog *p)
{
    nwc_plan_xstate_free(p, &p->xs);
    free(p->xf), free(p->xfi);
    p->xf = nullptr, p->xfi = nullptr;
}
