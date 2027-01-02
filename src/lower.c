/* Lowering: the graph a step needs, its canonical key, which nodes get buffers, and one kernel per buffer.
   Movement ops become index arithmetic; elementwise chains fuse into their one consumer; reductions, matmuls and convs
   are kernels whose loop body reads their inputs' fused expressions. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jit.h"
const char *mcuda_backend(void);

/* ---- the graph of a set of roots ---- */
typedef struct {
    nt_node **list;   /* every node, in creation order (inputs before users) */
    int n;
    int *users;       /* users within the graph, by list index */
} graph;

static int is_leaf(const nt_node *t) { return t->op == OP_INPUT || t->op == OP_PARAM || t->xbuf; }

/* creation order, but a gradient's all-reduce (data parallel) right after the gradient: its reduction overlaps the rest of the
   backward pass. An all-reduce of an elementwise sum or product made after the backward pass (a micro-batch's gradient plus
   the earlier ones' accumulated sum: megadv) goes, with that sum, right after the latest of the sum's computed operands. */
typedef struct { nt_node *t; uint64_t k; } keyed;
static int is_chain(const nt_node *n) { return n->op == OP_ADD || n->op == OP_SUB || n->op == OP_MUL || n->op == OP_CONST; }
static uint64_t ar_key(nt_node *n, int d, keyed *ks)
{
    if (is_leaf(n)) return 0;
    if (d >= 4 || !is_chain(n)) return n->id;
    uint64_t m = 0;
    for (int i = 0; i < n->nin; i++) {
        const uint64_t k = ar_key(n->in[i], d + 1, ks);
        if (k > m) m = k;
    }
    keyed *e = &ks[n->lix - 1];
    if (m < e->k) e->k = m;   /* (the earliest of its all-reduces' places) */
    return m;
}
static int by_key(const void *a, const void *b)
{
    const keyed *s = a, *t = b;
    if (s->k != t->k) return (s->k > t->k) - (s->k < t->k);
    const int x = s->t->op == OP_ALLREDUCE, y = t->t->op == OP_ALLREDUCE;
    return x != y ? x - y : (s->t->id > t->t->id) - (s->t->id < t->t->id);
}

/* a loss term computed as soon as its operands are: a sum to a few values (64 or fewer) of a large tensor (2^20 or more) and the
   elementwise and movement nodes below it, one of them reading the step's data (an input: the target), at the place of the
   latest node they read that is not theirs, not where they were made (constants first). mega2 at P1024 made its 16 level-0
   slabs and their heads, then their 16 loss terms (MEGA2_SLAB: nt_slice of the heads' concat, each a slab's own): every
   slab's 1 GB bf16 head output kept to the forward pass's end, 16 GB at the step's peak. Now each term follows its head: dry, RTX PRO 6000 (NWC_VRAM=94000M, e2m1 weights)
   live peak 184 -> 159 GB, planned host (offloads) 34.0 -> 23.7 GB, arena 93.6 -> 91.2 GB, offloads' estimate 5.96 -> 4.21 s.
   The order stays a topological one: a node's key at least its operands', ties by creation. NWC_LOSS_ASAP=0: creation order */
static int la_op(nwc_op o)
{
    return (o >= OP_NEG && o <= OP_CAST) || (o >= OP_ADD && o <= OP_WHERE) || o == OP_SUM || o == OP_AMAX || (o >= OP_RESHAPE && o <= OP_FLIP);
}
static uint64_t la_key(nt_node *n, int d, keyed *ks, uint64_t *memo, int *data)
{
    if (n->op == OP_INPUT) return *data = 1, 0;
    if (is_leaf(n)) return 0;
    keyed *e = &ks[n->lix - 1];
    if (n->op == OP_CONST || n->op == OP_ARANGE) return memo[n->lix - 1] = 1, 0;   /* (no operands: placed first) */
    if (d >= 24 || !la_op(n->op)) return e->k;
    if (memo[n->lix - 1]) return memo[n->lix - 1] - 1;
    uint64_t m = 0;
    for (int i = 0; i < n->nin; i++) {
        const uint64_t k = la_key(n->in[i], d + 1, ks, memo, data);
        if (k > m) m = k;
    }
    memo[n->lix - 1] = m + 1;
    return m;
}
static void la_set(nt_node *n, int d, keyed *ks, uint64_t *memo)
{
    if (is_leaf(n) || d >= 24 || !memo[n->lix - 1]) return;   /* (memo: the nodes la_key placed) */
    keyed *e = &ks[n->lix - 1];
    if (memo[n->lix - 1] - 1 < e->k) e->k = memo[n->lix - 1] - 1;
    memo[n->lix - 1] = 0;   /* (set once) */
    for (int i = 0; i < n->nin; i++) la_set(n->in[i], d + 1, ks, memo);
}
static void loss_asap(graph *g, keyed *ks)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_LOSS_ASAP") && !strcmp(getenv("NWC_LOSS_ASAP"), "0"));
    if (!on) return;
    uint64_t *memo = nullptr;
    for (int i = 0; i < g->n; i++) {
        nt_node *t = g->list[i];
        if (t->op != OP_SUM || nwc_numel(t) > 64 || nwc_numel(t->in[0]) < (1 << 20)) continue;
        if (!memo) memo = calloc((size_t)g->n + 1, sizeof *memo);
        else memset(memo, 0, ((size_t)g->n + 1) * sizeof *memo);
        int data = 0;
        const uint64_t k = la_key(t, 0, ks, memo, &data);
        if (data && k < ks[i].k) la_set(t, 0, ks, memo);
    }
    free(memo);
}
static void collect(int nr, nt_node *const *roots, graph *g)
{
    int cap = 256, top = 0, sc = nr + 256;   /* (every root may go on the stack at once) */
    nt_node **stack = malloc((size_t)sc * sizeof *stack);
    g->list = malloc((size_t)cap * sizeof *g->list), g->n = 0;
    if (!stack || !g->list) nwc_fail("out of memory");
    for (int i = 0; i < nr; i++)
        if (!roots[i]->lix) roots[i]->lix = -1, stack[top++] = roots[i];
    while (top) {
        nt_node *t = stack[--top];
        if (g->n == cap) g->list = realloc(g->list, (size_t)(cap *= 2) * sizeof *g->list);
        g->list[g->n++] = t;
        if (is_leaf(t)) continue;
        for (int i = 0; i < t->nin; i++)
            if (!t->in[i]->lix) {
                if (top + 1 >= sc) stack = realloc(stack, (size_t)(sc *= 2) * sizeof *stack);
                t->in[i]->lix = -1, stack[top++] = t->in[i];
            }
    }
    free(stack);
    keyed *ks = malloc((size_t)(g->n + 1) * sizeof *ks);
    for (int i = 0; i < g->n; i++) ks[i].t = g->list[i], ks[i].k = g->list[i]->id, g->list[i]->lix = i + 1;
    int nar = 0;
    for (int i = 0; i < g->n; i++)
        if (ks[i].t->op == OP_ALLREDUCE) ks[i].k = ar_key(ks[i].t->in[0], 0, ks), nar++;
    if (!nar) loss_asap(g, ks);
    /* nodes made after their readers (prec.c qa_wrap: a GEMM's A stored by its producer, made when the choice is applied) take
       their readers' place, and the order is a topological one by key (Kahn's, the smallest key first): any graph whose ids are
       in creation order the sorted order, as before */
    int viol = 0;
    for (int i = 0; i < g->n; i++)
        if (!is_leaf(ks[i].t))
            for (int k = 0; k < ks[i].t->nin; k++) viol |= ks[i].t->in[k]->id > ks[i].t->id;
    if (!viol) {
        qsort(ks, (size_t)g->n, sizeof *ks, by_key);
        for (int i = 0; i < g->n; i++) g->list[i] = ks[i].t;
    } else {
        char *fl = calloc((size_t)g->n, 1);
        for (int ch = 1; ch;) {   /* (a late node, and the late nodes below it, at its readers' smallest key) */
            ch = 0;
            for (int i = 0; i < g->n; i++) {
                const nt_node *u = ks[i].t;
                if (is_leaf(u)) continue;
                for (int k = 0; k < u->nin; k++) {
                    const int v = u->in[k]->lix - 1;
                    if ((u->in[k]->id > u->id || fl[i]) && ks[i].k < ks[v].k && u->op != OP_ALLREDUCE && u->in[k]->op != OP_ALLREDUCE) ks[v].k = ks[i].k, fl[v] = 1, ch = 1;
                    else if (u->in[k]->id > u->id && !fl[v]) fl[v] = 1, ch = 1;
                }
            }
        }
        int *deg = calloc((size_t)g->n, sizeof *deg), *hp = malloc((size_t)g->n * sizeof *hp), nh = 0, no = 0;
        nt_node **out = malloc((size_t)g->n * sizeof *out);
        for (int i = 0; i < g->n; i++)
            if (!is_leaf(ks[i].t)) deg[i] = ks[i].t->nin;
        /* (users: a node's readers, by scanning; the heap holds indices into ks) */
        int *nu = calloc((size_t)g->n + 1, sizeof *nu), *ul;
        for (int i = 0; i < g->n; i++)
            if (!is_leaf(ks[i].t))
                for (int k = 0; k < ks[i].t->nin; k++) nu[ks[i].t->in[k]->lix]++;
        for (int i = 0; i < g->n; i++) nu[i + 1] += nu[i];
        ul = malloc((size_t)(nu[g->n] + 1) * sizeof *ul);
        int *pos = calloc((size_t)g->n, sizeof *pos);
        for (int i = 0; i < g->n; i++)
            if (!is_leaf(ks[i].t))
                for (int k = 0; k < ks[i].t->nin; k++) { const int v = ks[i].t->in[k]->lix - 1; ul[nu[v] + pos[v]++] = i; }
#define HLESS(a, b) (by_key(&ks[a], &ks[b]) < 0)
        for (int i = 0; i < g->n; i++)
            if (!deg[i]) {
                int c = nh++;
                hp[c] = i;
                while (c && HLESS(hp[c], hp[(c - 1) / 2])) { const int t = hp[c]; hp[c] = hp[(c - 1) / 2], hp[(c - 1) / 2] = t, c = (c - 1) / 2; }
            }
        while (nh) {
            const int i = hp[0];
            hp[0] = hp[--nh];
            for (int c = 0;;) {
                int m = c;
                const int l = 2 * c + 1, r = l + 1;
                if (l < nh && HLESS(hp[l], hp[m])) m = l;
                if (r < nh && HLESS(hp[r], hp[m])) m = r;
                if (m == c) break;
                const int t = hp[c]; hp[c] = hp[m], hp[m] = t, c = m;
            }
            out[no++] = ks[i].t;
            for (int e = nu[i]; e < nu[i + 1]; e++)
                if (!--deg[ul[e]]) {
                    int c = nh++;
                    hp[c] = ul[e];
                    while (c && HLESS(hp[c], hp[(c - 1) / 2])) { const int t = hp[c]; hp[c] = hp[(c - 1) / 2], hp[(c - 1) / 2] = t, c = (c - 1) / 2; }
                }
        }
#undef HLESS
        if (no != g->n) nwc_fail("lower: the graph has a cycle (%d of %d nodes ordered)", no, g->n);
        for (int i = 0; i < g->n; i++) g->list[i] = out[i];
        free(fl), free(deg), free(hp), free(out), free(nu), free(ul), free(pos);
    }
    free(ks);
    g->users = calloc((size_t)g->n, sizeof *g->users);
    for (int i = 0; i < g->n; i++) g->list[i]->lix = i + 1;
    for (int i = 0; i < g->n; i++)
        if (!is_leaf(g->list[i]))
            for (int k = 0; k < g->list[i]->nin; k++) g->users[g->list[i]->in[k]->lix - 1]++;
}
static void release(graph *g)
{
    for (int i = 0; i < g->n; i++) g->list[i]->lix = 0;
    free(g->list), free(g->users);
}

/* ---- the key: the graph's structure, with leaves by kind and position, parameters by identity ---- */
typedef struct { char *s; size_t n, cap; } sbuf;
/* (the key is built often, so its pieces are appended by hand: no printf) */
static void sbr(sbuf *b, size_t k)
{
    if (b->n + k + 1 < b->cap) return;
    b->cap = b->cap * 2 + k + 256;
    b->s = realloc(b->s, b->cap);
    if (!b->s) nwc_fail("out of memory");
}
static void sbs(sbuf *b, const char *s)
{
    const size_t k = strlen(s);
    sbr(b, k);
    memcpy(b->s + b->n, s, k), b->n += k;
}
static void sbu(sbuf *b, unsigned long long v, int base)
{
    char t[24];
    int k = 0;
    do t[k++] = "0123456789abcdef"[v % (unsigned)base], v /= (unsigned)base;
    while (v);
    sbr(b, 24);
    while (k) b->s[b->n++] = t[--k];
}
static void sbi(sbuf *b, long long v)
{
    sbr(b, 24);
    if (v < 0) b->s[b->n++] = '-';
    sbu(b, v < 0 ? 0ull - (unsigned long long)v : (unsigned long long)v, 10);
}
static void sbc(sbuf *b, char c)
{
    sbr(b, 1);
    b->s[b->n++] = c;
}

/* shapes 0: the structure alone (jit.c's program-churn guard): no sizes, no constants' values, no attributes (a[] / b[]: offsets,
   reshape targets, random seeds); ops, dtypes, ranks, edges, parameters by identity and conv attributes kept */
static void key_of(const graph *g, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend, int shapes, sbuf *b)
{
    sbc(b, 'b'), sbi(b, backend), sbs(b, ";g"), sbs(b, backend == BK_GPU && getenv("NWC_GEMM") ? getenv("NWC_GEMM") : "f32"), sbc(b, ';');
    if (backend == BK_GPU) {
        static const char *const nm[8][2] = {{"NWC_NO_DCONV", "nd"}, {"NWC_NO_CL", "ncl"}, {"NWC_NO_GNFUSE", "ngn"}, {"NWC_NO_MXMMA", "nmx"},
                                             {"NWC_SCHED", "sc"}, {"NWC_NO_QEPI", "nqe"}, {"NWC_NO_SPARSE", "nss"}, {"NWC_NO_SPMMA", "nsp"}};
        for (int i = 0; i < 8; i++)
            if (getenv(nm[i][0])) sbs(b, nm[i][1]), sbs(b, getenv(nm[i][0])), sbc(b, ';');
        sbs(b, "ar"), sbi(b, nwc_gpu_arch()), sbc(b, ';');   /* (what the kernels may use) */
    }
    for (int i = 0; i < g->n; i++) {
        const nt_node *t = g->list[i];
        sbi(b, t->op), sbc(b, ':'), sbi(b, t->dt), sbc(b, ':');
        for (int d = 0; shapes && d < t->rank; d++) sbi(b, t->shape[d]), sbc(b, ',');
        if (!shapes) sbi(b, t->rank), sbc(b, ',');
        if (t->op == OP_PARAM) { sbc(b, t->pbf ? 'Q' : 'P'), sbu(b, t->id, 10), sbc(b, ';'); continue; }   /* (Q: stored as bf16) */
        if (t->op == OP_INPUT && t->a[0] > 1) sbc(b, 'x'), sbi(b, t->a[0]);   /* (split over replicas: nt_input_split) */
        if (is_leaf(t)) { sbs(b, t->op == OP_INPUT ? "I;" : "E;"); continue; }
        for (int k = 0; k < t->nin; k++) sbc(b, '<'), sbi(b, t->in[k]->lix - 1);
        uint64_t c;
        memcpy(&c, &t->c, 8);
        if (t->op == OP_CONST && shapes == 1) sbc(b, 'c'), sbu(b, c, 16);
        for (int d = 0; shapes && d < NT_MAXDIM; d++)
            if (t->a[d] || t->b[d]) sbc(b, 'a'), sbi(b, d), sbc(b, '='), sbi(b, t->a[d]), sbc(b, '/'), sbi(b, t->b[d]);
        if (t->op >= OP_CONV && shapes < 2)
            for (int d = 0; d < 11; d++) sbc(b, '.'), sbi(b, t->cv[d]);
        if (t->smask && t->smask->lix > 0) sbc(b, 'm'), sbi(b, t->smask->lix - 1), sbc(b, '/'), sbi(b, t->sblk[0]);
        sbc(b, ';');
    }
    for (int i = 0; i < nr; i++) {
        sbc(b, 'R'), sbi(b, roots[i]->lix - 1), sbc(b, '.'), sbi(b, kinds[i]), sbc(b, '.');
        sbu(b, targets && targets[i] ? targets[i]->id : 0, 10), sbc(b, ';');
    }
    sbr(b, 1);
    b->s[b->n] = 0;
}

/* shapes 2: the sizes, but no constants and no conv attributes (stride, padding, dilation): the schedule search's siblings */
char *nwc_graph_shkey(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend)
{
    graph g;
    collect(nr, roots, &g);
    sbuf b = {0};
    key_of(&g, nr, roots, kinds, targets, backend, 2, &b);
    release(&g);
    return b.s;
}
char *nwc_graph_key(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend)
{
    graph g;
    collect(nr, roots, &g);
    sbuf b = {0};
    key_of(&g, nr, roots, kinds, targets, backend, 1, &b);
    release(&g);
    return b.s;
}
char *nwc_graph_skey(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend)
{
    graph g;
    collect(nr, roots, &g);
    sbuf b = {0};
    key_of(&g, nr, roots, kinds, targets, backend, 0, &b);
    release(&g);
    return b.s;
}

/* ---- lowering ---- */
typedef struct {
    jprog *p;
    graph g;
    int *slot;        /* by list index: the node's buffer, or -1 */
    kern *k;          /* the kernel being built */
    int *stat_of;     /* by list index: a SUM a direct conv's epilogue computes, the conv's list index; else -1 */
    int *m2_of;       /* by list index: a SUM of squares about the mean a direct conv's epilogue and a kernel after it compute (find_stats) */
    int *m2s;         /* of those, 3 slots each: the sums of x - c and (x - c)^2, the shift c */
    char *fq;         /* by list index: a stored format (NWC_ACT) whose conv's epilogue writes it (the conv gets no buffer) */
    int *fqx;         /* ... the conv whose epilogue evaluates its value (an elementwise expression of it: a data gradient's,
                         find_dg_epi, a forward conv's bias / mask / ReLU, fq_conv): list index + 1 */
    char *sq;         /* by list index: a staged OP_QUANT (nwc_act_staged) its convs' staging rounds (no buffer) */
    int *qsum;        /* by list index: a QST kernel that also sums its value per channel (the value's one other reader, a SUM over
                         the spatial axes: a bias gradient), the SUM's index; at that SUM, the QST's (find_qsums); else -1 */
    nt_node *epi;     /* while building a conv's statistics: its output, read as the epilogue's value epi_load */
    int epi_load;
    int epi_off, epi_load2;   /* (a paired GEMM's: the slices' start along the last axis below, the load of the second half) */
    int *gp;          /* by list index: a map a GEMM's epilogue computes from its paired columns (find_gpairs), the GEMM's list index + 1 */
    int *gs;          /* ... a map a GEMM's epilogue computes two columns of from each output (find_gsplits), the GEMM's list index + 1 */
    int sched;        /* SC_* (jit.h) */
    char *absorb;     /* by list index: 1 a root computed and stored by the kernel of the node it flows into, 2 that kernel (absorb) */
    const char **epw; /* NWC_PERFLINT, by list index: why a map reading a direct conv's output is not its epilogue (find_epis) */
    const char **matw; /* NWC_PERFLINT, by list index: why an elementwise node got a buffer of its own (its first reason) */
    const char *mwhy;  /* ... the reason mat_below records */
    int *ep;          /* by list index: an elementwise node a direct conv's epilogue computes from its output (find_epis), the conv's
                         list index + 1 (the conv gets no buffer); else 0 */
    char *bfm;   /* NWC_INF_BF16: the node's buffer stored bf16 by a QST kernel of its own value (null: none) */
    char *few;   /* NWC_STORE_BF16: a field of 1 to 3 channels, in whatever shape (few_mark) */
    char *upd;   /* NWC_STORE_BF16: the node feeds only assignments (an optimiser's step: its moments, the new weights), through maps,
                    reductions and views (null: not computed) */
    int *vst_of;      /* by list index: a SUM over the channels a direct conv's epilogue computes per voxel (find_vstats), the
                         conv's list index; else -1 */
    int nvsub, vsubx[4];   /* while building those: nodes expr reads as the expressions vsubx (a sum's total) */
    int *qab;         /* by list index: a map node the QST kernel of list index qab - 1 computes and stores, its operand (find_qabs); else 0 */
    char *qsk;        /* ... and those QSTs (built at the map's place) */
    int *vn;          /* by list index: a direct conv whose epilogue computes the map vn - 1 from its output and its per-voxel sums
                         (find_vnorm; built at the conv's place); else 0 */
    char *vnsk;       /* ... those maps (not built at their own place) */
    int qcur;         /* the list index + 1 of the node whose kernel is being built */
    int *qcs, *qcq;   /* find_qcat: a concat's piece read as its stored copy (node index + 1) in the writer qcq (list index + 1) */
    char *qnost;      /* ... a piece no kernel reads f32 then: its stored copy's writer (find_qabs) computes it, stores only the format */
    nt_node *vsub[4], *vsy;   /* ... and the conv: an elementwise node after it is evaluated, not read from its buffer */
} lw;

static int is_move(nwc_op op) { return op >= OP_RESHAPE && op <= OP_FLIP; }
static void add_vstats(lw *L, nt_node *t, nt_node *sy);
static int is_elem(nwc_op op);
static int is_cheap(nwc_op op) { return is_move(op) || op == OP_CONST || op == OP_ARANGE || op == OP_CAST; }
/* (a computed value narrowed to bytes - a picture's greys between two passes - is worth a buffer when several read it: written
   once at a byte, where each reader would do its f32 expression again. NWC_STORE_U8=0: a cast like another, recomputed) */
static int narrows(const nt_node *t)
{
    const char *e = getenv("NWC_STORE_U8");   /* (read each lowering: tests switch it) */
    return !(e && !strcmp(e, "0")) && t->op == OP_CAST && t->dt == NT_U8 && t->nin && !is_leaf(t->in[0]) && t->in[0]->dt == NT_F32 && nwc_numel(t) >= 1 << 20;
}
static int is_kernel_op(const nt_node *t)
{
    return t->op == OP_SUM || t->op == OP_AMAX || t->op == OP_MATMUL || t->op >= OP_CONV || t->op == OP_SCATTER_ADD || t->op == OP_ALLREDUCE ||
           (t->op == OP_QUANT && (t->a[0] == NT_FMT_MX4 || t->a[1]));
}
static int is_qst(const nt_node *t) { return t->op == OP_QUANT && t->a[1]; }

size_t nwc_slot_bytes(const jslot *q)
{
    const size_t n = (size_t)q->numel;
    switch ((int)q->dt) {
    case NT_U8: return n;
    case ST_BF16: return 2 * n;
    case ST_MX8: return n + n / (size_t)nwc_slot_bw(q);
    case ST_MX4: return n / 2 + n / (size_t)nwc_slot_bw(q);
    default: return 4 * n;
    }
}
/* a stored slot's block: its channels up to 32, else 32 (MX: cl a multiple of 32); bf16 (cl only a multiple of 4): the largest
   power of two up to 32 dividing cl, so the writer's blocks cover every channel (40 channels were stored 32) */
int nwc_slot_bw(const jslot *q)
{
    if (!q->cl && ((int)q->dt == ST_MX8 || (int)q->dt == ST_MX4)) return 32;   /* (row-major MX: blocks of 32 along the flat index; gemm_mx_store) */
    if (q->cl <= 32) return (int)q->cl;
    if ((int)q->dt != ST_BF16) return 32;
    int bw = 32;
    while (q->cl % bw) bw /= 2;
    return bw;
}
int64_t nwc_slot_so(const jslot *q) { return (int)q->dt == ST_MX4 ? q->numel / 2 : q->numel; }
/* a stored format's slot: channels-last, C padded to 4 (bf16, or C <= 32: one block a position) or to a multiple of 32 */
static void qst_slot(jslot *q, const nt_node *t)
{
    if (t->a[1] != 2) nwc_fail("a stored format along axis %lld (only the channels)", (long long)t->a[1] - 1);
    const int64_t C = t->shape[1];
    q->dt = (nt_dtype)(t->a[0] == NT_FMT_BF16 ? ST_BF16 : t->a[0] == NT_FMT_MX8 ? ST_MX8 : ST_MX4);
    q->cl = t->a[0] == NT_FMT_BF16 || C <= 32 ? (C + 3) / 4 * 4 : (C + 31) / 32 * 32;
    q->numel = nwc_numel(t) / C * q->cl;
}

static int add_slot(jprog *p, sbkind kind, nt_node *t)
{
    p->slot = realloc(p->slot, (size_t)(p->nslot + 1) * sizeof *p->slot);
    if (!p->slot) nwc_fail("out of memory");
    p->slot[p->nslot] = (jslot){kind, kind == SB_PARAM ? (nt_dtype)nwc_param_sdt(t) : t->dt, nwc_numel(t), t, 0};
    return p->nslot++;
}

/* below a node that reads its input many times per element (matmul, conv, a broadcast, a gather source): the first
   non-movement node gets a buffer, so the work behind it is done once */
static void mat_why(lw *L, int i, const char *why)
{
    if (L->matw && !L->matw[i]) L->matw[i] = why;
}
static void mat_below(lw *L, nt_node *t, int *mat)
{
    while (is_move(t->op) && !is_leaf(t)) t = t->in[0];
    if (!is_leaf(t) && t->op != OP_CONST && t->op != OP_ARANGE) mat[t->lix - 1] = 1, mat_why(L, t->lix - 1, L->mwhy);
}

/* (NWC_INF_MAT: not an operand stored in a format, or rounded by the staging as stored: NWC_ACT's, written or not by its own rule) */
/* the reads an elementwise expression makes a value of the tensors (an eighth of its size or more, to 1/64: an upsample's input)
   it is computed from - kernels' outputs, stored ones, leaves - counted along every path (a concat with a 2x linear upsample,
   lib/ops.c up2: 18) */
static int nreads(const nt_node *t, int64_t big, int *bud)
{
    if (--*bud < 0) return 1 << 20;
    if (nwc_numel(t) * 64 < big) return 0;
    if (is_leaf(t) || is_kernel_op(t) || is_qst(t) || !((is_elem(t->op)) || is_move(t->op))) return 1;
    int n = 0;
    for (int k = 0; k < t->nin && n < 1 << 20; k++) n += nreads(t->in[k], big, bud);
    return n;
}
/* a GPU attention forward's q, k or v operand evaluated as its expression where the kernel reads it, not stored first: q once
   a query row (its tile's staging), k and v once a key row by the k<i>_p kernel that rounds them into tile records (attn_cu.c:
   the forward's pre path, past the resident key counts: 1024 keys or more here). ViT q / k RMSNorm + RoPE (winding's EVA
   blocks): the normalised q and its rotation were f32 maps of their own, each written and read back. An expression reading
   its large inputs 16 times or fewer a value. NWC_ATTN_FUSE=0: stored as before */
static int attn_fuse(const lw *L, const nt_node *t, int k)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_ATTN_FUSE") && !strcmp(getenv("NWC_ATTN_FUSE"), "0"));
    if (!on || t->op != OP_ATTN || L->p->backend != BK_GPU || k > 2 || t->rank < 2) return 0;
    if (k > 0 && t->in[1]->shape[t->in[1]->rank - 2] < 1024) return 0;
    int bud = 4096;
    return nreads(t->in[k], nwc_numel(t->in[k]), &bud) <= 16;
}
/* a 2x nearest expand along one axis (lib/ops.c up2: [..n..] -> [..n 2..], each source element read twice), with NWC_UP_MAT=0:
   not a broadcast whose source must be stored. A 3D trilinear 2x is three stored axis stages, the last [C][P][P][P/2]; fused,
   its consumer reads the coarse source 8 times a value (a direct conv's staging still gets a stored operand: stage_guard).
   mega2 a4 inference P256 107 -> 59 B a voxel (the f32 [32][P][P][P/2] stage gone); training the same with its concat stored
   (NWC_STAGE_STORE). Default stored (1) until timed on the nets that upsample (WSM, n2i, ufsm_tiny) */
static int up2_exp(const nt_node *t)
{
    if (nwc_numel(t) != 2 * nwc_numel(t->in[0]) || t->rank != t->in[0]->rank) return 0;
    int grow = 0;
    for (int d = 0; d < t->rank; d++)
        if (t->shape[d] != t->in[0]->shape[d]) grow += t->in[0]->shape[d] == 1 && t->shape[d] == 2 ? 1 : 100;
    return grow == 1;
}
static int up2_fuse(void)   /* (read each lowering: tests switch it) */
{
    const char *e = getenv("NWC_UP_MAT");
    return e && !strcmp(e, "0");
}
/* (NWC_MAT_LOG=MB: which pass gave a node of MB or more (as f32) its buffer) */
static void mat_trace(const lw *L, const int *mat, const char *pass)
{
    static int *was, wn;
    const char *e = getenv("NWC_MAT_LOG");
    if (!e) return;
    const int n = L->g.n;
    if (wn != n) free(was), was = calloc((size_t)n, sizeof *was), wn = n;
    for (int i = 0; i < n; i++) {
        const nt_node *t = L->g.list[i];
        char b1[96];
        if (!!mat[i] != !!was[i] && !is_leaf(t) && (double)nwc_numel(t) * 4 >= atof(e) * 1e6)
            fprintf(stderr, "nwc mat trace: %s: %s %s %s\n", pass, nwc_op_name[t->op], nwc_shape_str(t, b1, sizeof b1), mat[i] ? "stored" : "unstored");
        was[i] = mat[i];
    }
}
static int heavy_operand(const nt_node *t)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_INF_HEAVY") && !strcmp(getenv("NWC_INF_HEAVY"), "0"));   /* (NWC_INF_HEAVY=0: not) */
    if (!on) return 0;
    int bud = 4096;
    return nreads(t, nwc_numel(t), &bud) > 8;
}
static int dconv_fwd(const lw *L, const nt_node *t);
/* z = h + x, h a forward direct conv's output nothing else reads, x of its size, z read once (as a group norm's view) */
static int gn_src(const lw *L, const nt_node *z)
{
    const char *e = getenv("NWC_GN_SRC");
    if (z->op != OP_ADD || z->rank != 5 || z->dt != NT_F32 || L->g.users[z->lix - 1] != 1 || (e && !strcmp(e, "0"))) return 0;
    for (int k = 0; k < 2; k++) {
        const nt_node *h = z->in[k], *x = z->in[1 - k];
        if (h->op == OP_CONV && dconv_fwd(L, h) && L->g.users[h->lix - 1] == 1 && nwc_numel(x) == nwc_numel(z) && x->op != OP_EXPAND) return 1;
    }
    return 0;
}
/* (z = x + h or x + (h + a bias), h a forward direct conv's output nothing else reads, z read more than once: the conv's epilogue
   stores z where it would store h, so that each reader loads one map, not two, and a norm's statistics are added up there (stat_epi) */
static int res_src(const lw *L, const nt_node *z)
{
    const char *e = getenv("NWC_RES_SRC");
    if (z->op != OP_ADD || z->rank != 5 || z->dt != NT_F32 || L->g.users[z->lix - 1] < 2 || (e && !strcmp(e, "0"))) return 0;
    for (int k = 0; k < 2; k++) {
        const nt_node *h = z->in[k], *x = z->in[1 - k];
        if (nwc_numel(x) != nwc_numel(z) || x->op == OP_EXPAND) continue;
        for (int d = 0; d < 2; d++) {
            if (is_leaf(h) || L->g.users[h->lix - 1] != 1) break;
            if (h->op == OP_CONV) return dconv_fwd(L, h);
            if (h->op != OP_ADD || (h->in[0]->op != OP_EXPAND && h->in[1]->op != OP_EXPAND)) break;
            h = h->in[h->in[0]->op == OP_EXPAND];
        }
    }
    return 0;
}
static int below_quant(const nt_node *t)
{
    while (is_move(t->op) && !is_leaf(t)) t = t->in[0];
    return t->op == OP_QUANT;
}
static int flat(xpool *x, const int *idx, const nt_node *t)
{
    int f = x_ci(x, 0);
    int64_t s = 1;
    for (int d = t->rank - 1; d >= 0; d--) {
        f = x_bin(x, B_ADD, f, x_bin(x, B_MUL, idx[d], x_ci(x, s)));
        s *= t->shape[d];
    }
    return f;
}
static void unravel(xpool *x, int f, const nt_node *t, int *idx)
{
    int64_t s = 1;
    for (int d = t->rank - 1; d >= 0; d--) {
        idx[d] = x_bin(x, B_MOD, x_bin(x, B_DIV, f, x_ci(x, s)), x_ci(x, t->shape[d]));
        s *= t->shape[d];
    }
}

static int expr(lw *L, nt_node *t, const int *idx, int top);

/* the flat index of element idx of node t in its buffer s: row-major, or channels-last (lower_layout) */
static int sflat(lw *L, int s, const int *idx, const nt_node *t)
{
    xpool *x = &L->k->p;
    const int64_t cp = L->p->slot[s].cl;
    if (!cp) return flat(x, idx, t);
    int64_t st[NT_MAXDIM], m = cp;   /* [N][spatial...][C padded] */
    st[1] = 1;
    for (int d = t->rank - 1; d >= 2; d--) st[d] = m, m *= t->shape[d];
    st[0] = m;
    int f = x_ci(x, 0);
    for (int d = 0; d < t->rank; d++) f = x_bin(x, B_ADD, f, x_bin(x, B_MUL, idx[d], x_ci(x, st[d])));
    return f;
}

static int zero_of(xpool *x, const nt_node *t) { return t->dt == NT_F32 ? x_cf(x, 0) : x_ci(x, 0); }

/* block sparsity (nt_sparse_begin): the direct conv t skips its inactive blocks' tiles (mask_ok); exactly the masking MUL
   when its blocks are whole tiles (multiples of 8 voxels: conv_cu.c's plan keeps TZ a divisor), so the MUL reads as t itself */
static int dconv_fwd(const lw *L, const nt_node *t);
static int mask_ok(const lw *L, const nt_node *t)
{
    const char *e = getenv("NWC_NO_SPARSE");
    if (t->op != OP_CONV || !t->smask || t->smask->lix <= 0 || L->g.users[t->lix - 1] != 1 || (e && strcmp(e, "0")) || !dconv_fwd(L, t)) return 0;
    const int ms = L->slot[t->smask->lix - 1];
    return ms >= 0 && L->p->slot[ms].dt == NT_F32 && !L->p->slot[ms].cl;
}
static int mask_exact(const lw *L, const nt_node *t) { return mask_ok(L, t) && t->sblk[0] % 8 == 0 && t->sblk[1] % 8 == 0 && t->sblk[2] % 8 == 0; }

/* a concat (nt_concat: a sum of zero pads tiling one axis) whose pieces are all slices along that axis of one node X (or X
   itself), like a reflect padding: X read once, at an index chosen by piece - not every piece's expression computed and selected
   (a 3-axis reflect padding of a norm's output computed it 27 times a voxel: its channels-last map at x8-11 its floor). -1: not one */
static int cat_leaves(nt_node *t, nt_node **pc, int *np)
{
    if (t->op == OP_ADD) return cat_leaves(t->in[0], pc, np) && cat_leaves(t->in[1], pc, np);
    if (t->op != OP_PAD || *np == 16) return 0;
    pc[(*np)++] = t;
    return 1;
}
static int cat_expr(lw *L, nt_node *t, const int *idx)
{
    const int off = !(getenv("NWC_CAT_INDEX") && !strcmp(getenv("NWC_CAT_INDEX"), "0"));
    nt_node *pc[16];
    int np = 0, ax = -1;
    if (!off || L->epi || !cat_leaves(t, pc, &np) || np < 2) return -1;
    nt_node *X = nullptr;
    int64_t lo[16], so[16];
    for (int i = 0; i < np; i++) {
        const nt_node *p = pc[i];
        for (int d = 0; d < t->rank; d++)
            if (p->a[d] || p->b[d]) {
                if (ax >= 0 && ax != d) return -1;
                ax = d;
            }
        if (ax < 0) return -1;
        nt_node *u = p->in[0], *b = u;
        so[i] = 0;
        if (u->op == OP_SLICE) {
            for (int d = 0; d < t->rank; d++)
                if (d != ax && (u->a[d] || u->shape[d] != u->in[0]->shape[d])) return -1;
            b = u->in[0], so[i] = u->a[ax];
        }
        if (X && b != X) return -1;
        X = b, lo[i] = p->a[ax];
    }
    for (int d = 0; d < t->rank; d++)
        if (d != ax && X->shape[d] != t->shape[d]) return -1;
    /* the pieces in order, tiling [0, n) */
    for (int i = 1; i < np; i++)
        for (int k = i; k > 0 && lo[k] < lo[k - 1]; k--) {
            nt_node *q = pc[k]; pc[k] = pc[k - 1], pc[k - 1] = q;
            int64_t v = lo[k]; lo[k] = lo[k - 1], lo[k - 1] = v;
            v = so[k], so[k] = so[k - 1], so[k - 1] = v;
        }
    int64_t e = 0;
    for (int i = 0; i < np; i++) {
        if (lo[i] != e) return -1;
        e += pc[i]->in[0]->shape[ax];
    }
    if (e != t->shape[ax]) return -1;
    xpool *x = &L->k->p;
    int j[NT_MAXDIM];
    for (int d = 0; d < t->rank; d++) j[d] = idx[d];
    int v = x_bin(x, B_ADD, idx[ax], x_ci(x, so[np - 1] - lo[np - 1]));
    for (int i = np - 2; i >= 0; i--) v = x_sel(x, x_bin(x, B_LT, idx[ax], x_ci(x, lo[i + 1])), x_bin(x, B_ADD, idx[ax], x_ci(x, so[i] - lo[i])), v);
    j[ax] = v;
    return expr(L, X, j, 0);
}
static int expr(lw *L, nt_node *t, const int *idx, int top)
{
    xpool *x = &L->k->p;
    if (t == L->epi) return L->epi_off ? L->epi_load2 : L->epi_load;
    for (int j = 0; j < L->nvsub; j++)
        if (t == L->vsub[j]) return L->vsubx[j];
    if (L->qcs && L->qcs[t->lix - 1] && L->qcq[t->lix - 1] == L->qcur) t = L->g.list[L->qcs[t->lix - 1] - 1];   /* (find_qcat) */
    const int s = L->slot[t->lix - 1];
    if (s >= 0 && !top && L->vsy && !is_leaf(t) && t->id > L->vsy->id && ((is_elem(t->op) && t->op != OP_QUANT) || t->op == OP_EXPAND)) return expr(L, t, idx, 1);
    if (s >= 0 && !top && L->qab && L->qab[t->lix - 1] && L->qab[t->lix - 1] == L->qcur) {
        const int r = expr(L, t, idx, 1);   /* (its value, stored by this QST kernel as a further output at its own index) */
        if (L->qnost && L->qnost[t->lix - 1]) return r;   /* (find_qcat: none reads it f32) */
        kern *k = L->k;
        int j = 0;
        while (j < k->nxo && k->xo[j] != s) j++;
        if (j == k->nxo) {
            if (k->nxo == 1 || k->kind != K_QST) nwc_fail("lower: a QST's operand in a kernel that cannot store it");
            k->xo[k->nxo] = s, k->xr[k->nxo] = r, k->xi[k->nxo++] = sflat(L, s, idx, t);
        }
        return r;
    }
    if (s >= 0 && !top) {
        if (!(L->absorb[t->lix - 1] & 1)) return x_load(x, s, sflat(L, s, idx, t));
        const int r = expr(L, t, idx, 1);   /* (its value, stored by this kernel as a further output) */
        kern *k = L->k;
        int j = 0;
        while (j < k->nxo && k->xo[j] != s) j++;
        if (j == k->nxo) {
            if (k->nxo == 8 || k->kind != K_MAP || k->nred) nwc_fail("lower: an absorbed node in a kernel that cannot store it");
            k->xo[k->nxo] = s, k->xr[k->nxo++] = r;
        }
        return r;
    }
    if (t->op == OP_MUL && t->sblk[0] < 0 && mask_exact(L, t->in[0])) return expr(L, t->in[0], idx, 0);   /* (block sparsity) */
    if (t->op == OP_ADD) {
        const int r = cat_expr(L, t, idx);
        if (r >= 0) return r;
    }
    nt_node *a = t->nin ? t->in[0] : nullptr;
    int j[NT_MAXDIM];
    switch (t->op) {
    case OP_CONST: return t->dt == NT_F32 ? x_cf(x, t->c) : x_ci(x, (int64_t)t->c);
    case OP_ARANGE: return idx[0];
    case OP_RAND: return x_rand(x, (uint64_t)t->a[0], flat(x, idx, t));
    case OP_NEG: case OP_EXP: case OP_LOG: case OP_SQRT: case OP_RECIP: case OP_RELU: case OP_SIGMOID: case OP_TANH: case OP_ABS:
    case OP_SIN: case OP_COS: case OP_FLOOR: case OP_ERF:
        return x_un(x, (xun)(t->op - OP_NEG), expr(L, a, idx, 0));
    case OP_CAST: return x_cast(x, expr(L, a, idx, 0), t->dt);
    case OP_ALLREDUCE: return expr(L, a, idx, 0);   /* (its kernel: a copy the runtime reduces in place) */
    case OP_QUANT: return x_quant(x, expr(L, a, idx, 0), (int)t->a[0]);
    case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_MAX: case OP_MIN: case OP_LT: case OP_EQ: {
        static const xbin m[] = {B_ADD, B_SUB, B_MUL, B_DIV, B_MAX, B_MIN, B_LT, B_EQ};
        return x_bin(x, m[t->op - OP_ADD], expr(L, a, idx, 0), expr(L, t->in[1], idx, 0));
    }
    case OP_WHERE: {
        int c = expr(L, a, idx, 0);
        const int u = expr(L, t->in[1], idx, 0), v = expr(L, t->in[2], idx, 0);
        if (x->x[c].ty == TY_F) return x_sel(x, x_bin(x, B_EQ, c, x_cf(x, 0)), v, u);
        return x_sel(x, c, u, v);
    }
    case OP_RESHAPE: {
        if (!nwc_numel(t)) {
            unravel(x, flat(x, idx, t), a, j);
            return expr(L, a, j, 0);
        }
        /* by groups of axes whose extents multiply to the same, each flattened and unravelled on its own (an axis of 1 is
           index 0): splitting or merging a few axes costs a few div / mod, not one per axis of the whole shape */
        int i = 0, k = 0;
        while (i < t->rank || k < a->rank) {
            if (k < a->rank && a->shape[k] == 1) { j[k++] = x_ci(x, 0); continue; }
            if (i < t->rank && t->shape[i] == 1) { i++; continue; }
            const int i0 = i, k0 = k;
            int64_t po = t->shape[i++], pi = a->shape[k++];
            while (po != pi) {
                if (po < pi) po *= t->shape[i++];
                else pi *= a->shape[k++];
            }
            if (i - i0 == 1 && k - k0 == 1) { j[k0] = idx[i0]; continue; }
            int f = x_ci(x, 0);
            int64_t s = 1;
            for (int d = i - 1; d >= i0; d--) f = x_bin(x, B_ADD, f, x_bin(x, B_MUL, idx[d], x_ci(x, s))), s *= t->shape[d];
            s = 1;
            for (int d = k - 1; d >= k0; d--) j[d] = x_bin(x, B_MOD, x_bin(x, B_DIV, f, x_ci(x, s)), x_ci(x, a->shape[d])), s *= a->shape[d];
        }
        return expr(L, a, j, 0);
    }
    case OP_PERMUTE:
        for (int d = 0; d < t->rank; d++) j[t->a[d]] = idx[d];
        return expr(L, a, j, 0);
    case OP_EXPAND:
        for (int d = 0; d < t->rank; d++) j[d] = a->shape[d] == 1 ? x_ci(x, 0) : idx[d];
        return expr(L, a, j, 0);
    case OP_SLICE: {
        for (int d = 0; d < t->rank; d++) j[d] = x_bin(x, B_ADD, idx[d], x_ci(x, t->a[d]));
        const int o = L->epi_off;
        if (L->epi) L->epi_off += (int)t->a[t->rank - 1];   /* (find_gpairs: which half of the paired GEMM) */
        const int r = expr(L, a, j, 0);
        L->epi_off = o;
        return r;
    }
    case OP_FLIP:
        for (int d = 0; d < t->rank; d++) j[d] = t->a[0] >> d & 1 ? x_bin(x, B_SUB, x_ci(x, t->shape[d] - 1), idx[d]) : idx[d];
        return expr(L, a, j, 0);
    case OP_PAD: {
        int ok = x_ci(x, 1);
        for (int d = 0; d < t->rank; d++) {
            if (!t->a[d] && !t->b[d]) { j[d] = idx[d]; continue; }
            j[d] = x_bin(x, B_SUB, idx[d], x_ci(x, t->a[d]));
            ok = x_bin(x, B_AND, ok, x_bin(x, B_AND, x_bin(x, B_LT, x_ci(x, -1), j[d]), x_bin(x, B_LT, j[d], x_ci(x, a->shape[d]))));
            if (a->shape[d] == 1) j[d] = x_ci(x, 0);   /* (where it is read, the index is 0: loads of x the same as elsewhere) */
        }
        return x_sel(x, ok, expr(L, a, j, 0), zero_of(x, t));
    }
    case OP_GATHER: {
        unravel(x, expr(L, t->in[1], idx, 0), a, j);
        return expr(L, a, j, 0);
    }
    default: nwc_fail("lower: %s has no buffer and no expression", nwc_op_name[t->op]);
    }
}

static void var_ext(kern *k)
{
    for (int d = 0; d < k->rank; d++) k->p.vext[d] = k->shape[d];
    for (int r = 0; r < k->nred; r++) k->p.vext[k->rank + r] = k->red[r];
}

/* the conv kernels: forward, data gradient and weight gradient read x, w and g through their geometry */
static void conv_kernel(lw *L, nt_node *t)
{
    kern *k = L->k;
    xpool *x = &k->p;
    const int nd = t->cv[10], G = t->cv[9];
    const nt_node *X = t->op == OP_CONV ? t->in[0] : t->op == OP_CONV_BWD_DATA ? t : t->in[0];
    const nt_node *W = t->op == OP_CONV ? t->in[1] : t->op == OP_CONV_BWD_DATA ? t->in[1] : t;
    const nt_node *Y = t->op == OP_CONV ? t : t->op == OP_CONV_BWD_DATA ? t->in[0] : t->in[1];
    const int64_t Cig = W->shape[1], Cog = W->shape[0] / G;
    int v[2 * NT_MAXDIM + 4], ix[NT_MAXDIM], iw[NT_MAXDIM], iy[NT_MAXDIM];
    k->rank = t->rank;
    memcpy(k->shape, t->shape, sizeof k->shape);
    k->redop = R_SUM;
    if (t->op == OP_CONV) {   /* out [n][co][o]; sum over ci, taps */
        k->nred = 1 + nd, k->red[0] = Cig;
        for (int i = 0; i < nd; i++) k->red[1 + i] = W->shape[2 + i];
    } else if (t->op == OP_CONV_BWD_DATA) {   /* out [n][ci][i]; sum over co in the group, taps */
        k->nred = 1 + nd, k->red[0] = Cog;
        for (int i = 0; i < nd; i++) k->red[1 + i] = W->shape[2 + i];
    } else {   /* out [co][ci][k]; sum over n, output positions */
        k->nred = 1 + nd, k->red[0] = X->shape[0];
        for (int i = 0; i < nd; i++) k->red[1 + i] = Y->shape[2 + i];
    }
    var_ext(k);
    for (int d = 0; d < k->rank + k->nred; d++) v[d] = x_var(x, d);
    const int r = k->rank;
    int ok = x_ci(x, 1);
    if (t->op == OP_CONV) {
        const int g = x_bin(x, B_DIV, v[1], x_ci(x, Cog));
        ix[0] = v[0], ix[1] = x_bin(x, B_ADD, x_bin(x, B_MUL, g, x_ci(x, Cig)), v[r]);
        iw[0] = v[1], iw[1] = v[r];
        for (int i = 0; i < nd; i++) {
            const int pos = x_bin(x, B_ADD, x_bin(x, B_MUL, v[2 + i], x_ci(x, t->cv[i])),
                                  x_bin(x, B_SUB, x_bin(x, B_MUL, v[r + 1 + i], x_ci(x, t->cv[6 + i])), x_ci(x, t->cv[3 + i])));
            ix[2 + i] = pos, iw[2 + i] = v[r + 1 + i];
            ok = x_bin(x, B_AND, ok, x_bin(x, B_AND, x_bin(x, B_LT, x_ci(x, -1), pos), x_bin(x, B_LT, pos, x_ci(x, X->shape[2 + i]))));
        }
        const int xv = x_sel(x, ok, expr(L, t->in[0], ix, 0), x_cf(x, 0));
        k->root = x_bin(x, B_MUL, xv, expr(L, t->in[1], iw, 0));
    } else if (t->op == OP_CONV_BWD_DATA) {
        const int g = x_bin(x, B_DIV, v[1], x_ci(x, Cig));
        iy[0] = v[0], iy[1] = x_bin(x, B_ADD, x_bin(x, B_MUL, g, x_ci(x, Cog)), v[r]);
        iw[0] = iy[1], iw[1] = x_bin(x, B_MOD, v[1], x_ci(x, Cig));
        for (int i = 0; i < nd; i++) {
            const int s = t->cv[i];
            const int tp = x_bin(x, B_SUB, x_bin(x, B_ADD, v[2 + i], x_ci(x, t->cv[3 + i])), x_bin(x, B_MUL, v[r + 1 + i], x_ci(x, t->cv[6 + i])));
            const int o = x_bin(x, B_DIV, tp, x_ci(x, s));
            iy[2 + i] = o, iw[2 + i] = v[r + 1 + i];
            ok = x_bin(x, B_AND, ok, x_bin(x, B_AND, x_bin(x, B_LT, x_ci(x, -1), tp), x_bin(x, B_LT, o, x_ci(x, Y->shape[2 + i]))));
            if (s > 1) ok = x_bin(x, B_AND, ok, x_bin(x, B_EQ, x_bin(x, B_MOD, tp, x_ci(x, s)), x_ci(x, 0)));
        }
        const int gv = x_sel(x, ok, expr(L, t->in[0], iy, 0), x_cf(x, 0));
        k->root = x_bin(x, B_MUL, gv, expr(L, t->in[1], iw, 0));
    } else {
        const int g = x_bin(x, B_DIV, v[0], x_ci(x, Cog));
        ix[0] = v[r], ix[1] = x_bin(x, B_ADD, x_bin(x, B_MUL, g, x_ci(x, Cig)), v[1]);
        iy[0] = v[r], iy[1] = v[0];
        for (int i = 0; i < nd; i++) {
            const int pos = x_bin(x, B_ADD, x_bin(x, B_MUL, v[r + 1 + i], x_ci(x, t->cv[i])),
                                  x_bin(x, B_SUB, x_bin(x, B_MUL, v[2 + i], x_ci(x, t->cv[6 + i])), x_ci(x, t->cv[3 + i])));
            ix[2 + i] = pos, iy[2 + i] = v[r + 1 + i];
            ok = x_bin(x, B_AND, ok, x_bin(x, B_AND, x_bin(x, B_LT, x_ci(x, -1), pos), x_bin(x, B_LT, pos, x_ci(x, X->shape[2 + i]))));
        }
        const int xv = x_sel(x, ok, expr(L, t->in[0], ix, 0), x_cf(x, 0));
        k->root = x_bin(x, B_MUL, xv, expr(L, t->in[1], iy, 0));
    }
}

/* the GPU's direct conv (conv_cu.c): 3D, stride 1, dilation 1, one group, kernels up to 3 with pad below the kernel, in
   bf16 (NWC_GEMM=bf16) or f32; NWC_NO_DCONV=1 keeps the GEMM. Two forms: Y[n][co][o] = sum over ci, t of
   X[n][ci][o + t - P] Wt[co][ci][t] (the forward conv; the data gradient as the forward conv of g with Wt[ci][co][t] =
   W[co][ci][K - 1 - t] and pad K - 1 - P), its weights packed first by a CONVW kernel into a buffer of their own; and the
   weight gradient dW[co][ci][t] = sum over n, o of g[n][co][o] X[n][ci][o + t - P] */
/* a strided conv's data gradient as S^3 phases (ufsm's parity decomposition): dx at S m + r along an axis takes the taps
   t = S j + q (q = (r + P) mod S) from g at m + c - j (c = (r + P - q) / S), a stride-1 forward-form conv of g with the J
   flipped taps W[S (J - 1 - s) + q] and pad J - 1 - c, O outputs. Phase r of axis d of conv t, 0 when the direct conv cannot
   take it. */
typedef struct { int64_t J, P, O, tap0; } dphase;
static int conv_phase(const nt_node *t, const nt_node *W, int d, int r, dphase *f)
{
    const int64_t S = t->cv[d], K = W->shape[2 + d], P = t->cv[3 + d], D = t->shape[2 + d], q = (r + P) % S, c = (r + P - q) / S;
    f->J = K > q ? (K - q + S - 1) / S : 0, f->P = f->J - 1 - c, f->O = (D - r + S - 1) / S, f->tap0 = S * (f->J - 1) + q;
    return f->J >= 1 && f->J <= 3 && f->P >= 0 && f->P <= f->J - 1 && f->O >= 1;
}
static int conv_strided(const nt_node *t) { return t->cv[0] != 1 || t->cv[1] != 1 || t->cv[2] != 1; }
/* a strided forward conv and its weight gradient as stride-1 direct convs on the input's space-to-depth (ufsm's stride-2 conv):
   along an axis of stride 2 the input's phases q < Q = min(2, K) become channels (ci' = q Ci + ci, q over the axes x fastest),
   x'[m] = x[2 m + q - P] (zero outside), J = ceil(K / 2) taps W'[j] = W[2 j + q] (zero past K), no pad, O + J - 1 positions.
   An axis of stride 1 keeps its taps and pad. s2d_geo: the geometry dc[2], [4..6], [10..15] of conv t (input X, weights W). */
static void s2d_geo(const nt_node *t, const nt_node *X, const nt_node *W, const nt_node *Y, int64_t dc[16], int64_t Q[3])
{
    dc[2] = X->shape[1];
    for (int i = 0; i < 3; i++) {
        const int64_t S = t->cv[i], K = W->shape[2 + i];
        Q[i] = S == 1 ? 1 : K < S ? K : S;
        dc[2] *= Q[i];
        dc[10 + i] = S == 1 ? K : (K + S - 1) / S, dc[13 + i] = S == 1 ? t->cv[3 + i] : 0;
        dc[4 + i] = S == 1 ? X->shape[2 + i] : Y->shape[2 + i] + dc[10 + i] - 1;
    }
}
/* the most taps along axis i the direct conv takes: 3; at stride 2 a data gradient's phases of 2 and 3 taps make 6 (conv_phase has the
   limit; the im2col GEMM ran each output voxel through all K^3 taps, 7 of 8 of them zeros: the ink net's 8 -> 48 of 4^3 onto 256^3,
   482 -> 8 ms on the RTX 5080 laptop), a weight gradient and the forward conv 4 (from 256^3 27.7 -> 7.7 ms on the 5060 Ti; the forward 7.3 ->
   8.6 there alone, but its epilogue adds the bias and stores bf16, 8.7 -> 5.4 in the ink net's step). NWC_STR_WIDE=0: 3; 1: the forward the GEMM */
static int str_taps(const nt_node *t, int i)
{
    const char *e = getenv("NWC_STR_WIDE");
    return t->cv[i] != 2 || (e && !strcmp(e, "0")) ? 3 : t->op == OP_CONV_BWD_DATA ? 6 : t->op == OP_CONV_BWD_WEIGHT || !(e && !strcmp(e, "1")) ? 4 : 3;
}
static int s2d_ok(const nt_node *t, const nt_node *W)
{
    const char *ns = getenv("NWC_NO_DCONV_STRIDE");
    if (ns && strcmp(ns, "0")) return 0;
    for (int i = 0; i < 3; i++) {
        const int64_t S = t->cv[i], K = W->shape[2 + i];
        if (S > 2 || t->cv[6 + i] != 1 || K > str_taps(t, i) || (S == 1 && t->cv[3 + i] > K - 1)) return 0;
    }
    return 1;
}
/* x' at the variables v (n, ci', z, y, x) of the kernel being built: the input of conv t through its space-to-depth */
/* ci' = ci Q + q as (ci, q): the phases of a channel next to each other (a block's channels read whole lines of x; measured a
   little faster than q Ci + ci) */
static void s2d_split(xpool *x, int c, const int64_t Q[3], int *ci, int *q)
{
    const int64_t Qt = Q[0] * Q[1] * Q[2];
    *ci = x_bin(x, B_DIV, c, x_ci(x, Qt)), *q = x_bin(x, B_MOD, c, x_ci(x, Qt));
}
static int s2d_x(lw *L, nt_node *t, const int *v, const int64_t Q[3])
{
    xpool *x = &L->k->p;
    nt_node *X = t->in[0];
    int j[5] = {v[0]}, q, ok = x_ci(x, 1);
    s2d_split(x, v[1], Q, &j[1], &q);
    for (int d = 2; d >= 0; d--) {
        if (t->cv[d] == 1) { j[2 + d] = v[2 + d]; continue; }
        const int qd = Q[d] > 1 ? x_bin(x, B_MOD, q, x_ci(x, Q[d])) : x_ci(x, 0);
        q = x_bin(x, B_DIV, q, x_ci(x, Q[d]));
        j[2 + d] = x_bin(x, B_SUB, x_bin(x, B_ADD, x_bin(x, B_MUL, v[2 + d], x_ci(x, t->cv[d])), qd), x_ci(x, t->cv[3 + d]));
        ok = x_bin(x, B_AND, ok, x_bin(x, B_AND, x_bin(x, B_LT, x_ci(x, -1), j[2 + d]), x_bin(x, B_LT, j[2 + d], x_ci(x, X->shape[2 + d]))));
    }
    return x_sel(x, ok, expr(L, X, j, 0), zero_of(x, X));
}

/* NWC_WG1_DIRECT=1: a 1^3 weight gradient of 32 or fewer in and out channels direct, its operand staged (evaluated from the
   stored tensors it is made of), not a GEMM over a stored operand: mega2's 16 -> 8 head at full resolution, whose input
   (dec0's GroupNorm + SiLU) was stored bf16 for it, 32 B a voxel at the forward's end. =n: n or fewer channels. The ink net's 8 x 16 at 256^3
   3.9 -> 1.6 ms (RTX 5080 laptop) but nothing in its step, its 96 x 48 at 128^3 2.9 -> 5.3 */
static int wg1_direct(const nt_node *t)
{
    const char *e = getenv("NWC_WG1_DIRECT");
    const int m = e ? atoi(e) : 0, l = m == 1 ? 32 : m;
    return l > 0 && t->shape[0] <= l && t->shape[1] <= l;
}
static int dconv_ok(const lw *L, const nt_node *t)
{
    const char *e = getenv("NWC_NO_DCONV"), *gm = getenv("NWC_GEMM");
    if (L->p->backend != BK_GPU || t->dt != NT_F32 || (e && strcmp(e, "0")) || (gm && strcmp(gm, "f32") && strcmp(gm, "bf16"))) return 0;
    if (t->op != OP_CONV && t->op != OP_CONV_BWD_DATA && t->op != OP_CONV_BWD_WEIGHT) return 0;
    if (t->cv[10] != 3 || t->cv[9] != 1) return 0;
    if (L->sched & (t->op == OP_CONV_BWD_WEIGHT ? SC_GEMM_WG : SC_GEMM_FWD)) return 0;
    const nt_node *W = t->op == OP_CONV_BWD_WEIGHT ? t : t->in[1];
    /* (not under NWC_ACT=fp8 / mx4: the GEMM decodes the stored operand an element at a time, the direct conv reads it onto
       the block-scaled mma; ultra 128^3 mx4 on the 5060 Ti 99.5 -> 96.1 ms with its 8^3 / 4^3 convs direct) */
    const char *ea = getenv("NWC_ACT");
    int act8 = ea && (!strcmp(ea, "fp8") || !strcmp(ea, "mx4")) && !nwc_prec_on();
    /* (likewise a conv whose stored input is e4m3 / e2m1 under NWC_PREC: mega ft's Q3 ("* 88888"), its 6^3 and 3^3 320-channel
       convs as im2col GEMMs 30.6 ms a step, 7.9 direct; kernels 431 -> 414 ms a step, step 0.551 -> 0.545 s, vast job 813.
       Forward and data gradient, as NWC_DCONV_MINTILES=0 measured. NWC_DCONV_PREC8=0: the GEMM) */
    const char *dp8 = getenv("NWC_DCONV_PREC8");
    if (!act8 && t->op != OP_CONV_BWD_WEIGHT && nwc_prec_on() && !(dp8 && !atoi(dp8))) {
        const int xs = L->slot[t->in[0]->lix - 1];
        act8 = xs >= 0 && ((int)L->p->slot[xs].dt == ST_MX8 || (int)L->p->slot[xs].dt == ST_MX4) && t->a[5] == NWC_W_E4M3;   /* (its weights e4m3 too: the block-scaled mma; mx_test prec_mixed) */
    }
    if (t->op != OP_CONV_BWD_WEIGHT && !getenv("NWC_DCONV_ANY") && !act8) {
        /* too few voxel tiles to fill the device (a 1024 -> 160 conv at 8^3: 6 blocks, 46x its floor): the GEMM, which splits
           k. Below 8 (256-voxel, 64-channel tiles; RTX PRO 6000: 4-20 within 4% on hecate96, resnet3d_ink at 8 the best of
           16 and 30 by 8-20%); NWC_DCONV_MINTILES sets it */
        const int64_t co = t->op == OP_CONV ? W->shape[0] : W->shape[1];
        const char *mt = getenv("NWC_DCONV_MINTILES"), *fl = getenv("NWC_CONV_FLAT");
        /* (a flat 3^2 conv runs in tiles of 64 voxels and 32 channels, conv_cu.c "flat convs of many channels": 320 x 320 at 12^2, batch 2,
           .13 ms as a GEMM of 25 blocks, .05 direct; the twelve of Reader V3 .495 -> .472 s for 64 tiles, RTX 4070 Ti Super) */
        const int flat = t->op == OP_CONV && t->shape[2] == 1 && W->shape[2] == 1 && W->shape[3] == 3 && W->shape[4] == 3 && W->shape[1] >= 128 && !(fl && !strcmp(fl, "0"));
        if (nwc_numel(t) / t->shape[1] / (flat ? 64 : 256) * (flat ? (co + 31) / 32 : (co + 63) / 64) < (mt ? atoi(mt) : 8)) return 0;
    }
    if (t->op == OP_CONV_BWD_WEIGHT && !getenv("NWC_DCONV_ANY") && !act8) {
        /* a weight gradient over few voxels an image: the GEMM (K the voxels of every image, split), not the direct conv's
           8 x 8 x TZ voxel tiles, mostly padding there and walked serially in a block. hecate96 train (RTX 5060 Ti): its 2^3,
           4^3 and 8^3 weight gradients 20.2 -> 8.0 ms (4^3 256 x 256, 35 of them, 9.4 -> 3.1); at 16^3 the GEMM lost (384 x 256
           5.5 -> 16.6 ms), as at winding's 12^3 (12.7 -> 14.1) and 24^3 (5.1 -> 8.4), and at 8^3 in ultra (1024 -> 160, 160 x
           27648 x 512: ultra 418.6 -> 434.0 ms in kernels). NWC_WG_GEMM_VOX: the voxels an image at or below which (64; train
           kernel ms at 64 / 512 / direct: hecate96 512.7 / 510.5 / 566.8, resnet3d_ink 368.1 / 368.6 / 432.2, ultra 416.2 /
           434.0 / 418.6) */
        const nt_node *Yg = t->in[1];
        const char *gv = getenv("NWC_WG_GEMM_VOX");
        if (Yg->shape[2] * Yg->shape[3] * Yg->shape[4] <= (gv ? atoll(gv) : 64)) return 0;
    }
    const char *ns = getenv("NWC_NO_DCONV_STRIDE");
    if (t->op == OP_CONV_BWD_DATA && conv_strided(t) && !(ns && strcmp(ns, "0"))) {   /* the phases (stride 2 at most) */
        for (int i = 0; i < 3; i++) {
            if (t->cv[i] > 2 || t->cv[6 + i] != 1 || W->shape[2 + i] > str_taps(t, i)) return 0;
            for (int r = 0; r < t->cv[i]; r++) {
                dphase f;
                if (!conv_phase(t, W, i, r, &f)) return 0;
            }
        }
        return 1;
    }
    if (conv_strided(t)) {   /* the space-to-depth (a weight gradient of 1^3 taps there: the GEMM, as below) */
        if (!s2d_ok(t, W)) return 0;
        /* (NWC_S2D_WG=gemm: the strided weight gradient as the implicit GEMM on the plain input, its own taps, not the
           space-to-depth's 2^3 of 8x the channels - experiment) */
        const char *sw = getenv("NWC_S2D_WG");
        if (t->op == OP_CONV_BWD_WEIGHT && sw && !strcmp(sw, "gemm")) return 0;
        int one = 1;
        for (int i = 0; i < 3; i++) one &= (t->cv[i] == 1 ? W->shape[2 + i] : (W->shape[2 + i] + 1) / 2) == 1;
        return !(t->op == OP_CONV_BWD_WEIGHT && one);
    }
    for (int i = 0; i < 3; i++)
        if (t->cv[i] != 1 || t->cv[6 + i] != 1 || W->shape[2 + i] > 3 || t->cv[3 + i] > W->shape[2 + i] - 1) return 0;
    /* a 1^3 weight gradient is a plain GEMM (a convT's 1^3 conv to 8 Co channels: 64 -> 256 at 32^3 x 2 took 568 ms as a
       direct conv, its chunks of voxel tiles reduced one tap at a time) */
    if (t->op == OP_CONV_BWD_WEIGHT && W->shape[2] == 1 && W->shape[3] == 1 && W->shape[4] == 1 && !wg1_direct(t)) return 0;
    return 1;
}

static int dconv_fwd(const lw *L, const nt_node *t) { return (t->op == OP_CONV || t->op == OP_CONV_BWD_DATA) && dconv_ok(L, t); }
/* a direct conv on f32 FMA (under NWC_GEMM=bf16): SC_FMA with 8 or fewer in or out channels, or its weights' format f32 (NWC_PREC) */
static int conv_fma(const lw *L, const nt_node *t)
{
    const nt_node *X = t->in[0], *Y = t->op == OP_CONV_BWD_WEIGHT ? t->in[1] : t;
    return t->a[5] == NWC_W_F32 || ((L->sched & SC_FMA) && (X->shape[1] <= 8 || Y->shape[1] <= 8));
}

/* a strided forward conv done as a stride-1 one on its input's space-to-depth (lower.c s2d_x) gathers x' an element at a time
   through 50 integer operations, its positions' loads 2 apart (half of each sector), and multiplies the zero taps of J^3 2^3
   phases (64 for a 3^3's 27). Natively strided instead (conv_cu.c plan cs): the staging copies the plain halo of a tile, S (T - 1)
   + K positions along a strided axis, and the mma's rows pick the strided positions from shared memory. The bf16 forward form,
   not f32 FMA nor the block-scaled or sparse kinds (a space-to-depth there). NWC_S2D_NATIVE=0: off */
/* a natively strided forward conv on the block-scaled mma (conv_cu.c plan: kern cs with dmx 1): its input stored e4m3
   (NWC_ACT's MX8), the weights not bf16, strides of 2 at most, a GPU with the block-scaled mma (not Ada's plain e4m3 one).
   The ink net's strided encoder convs ran the bf16 mma on a stored e4m3 input, decoded in staging. NWC_STR_MX=0: not */
static int str_mx(const lw *L, const nt_node *t)
{
    const char *e = getenv("NWC_STR_MX"), *gm = getenv("NWC_GEMM"), *nm = getenv("NWC_NO_MXMMA");
    if (t->op != OP_CONV || !conv_strided(t) || (e && !strcmp(e, "0")) || !gm || strcmp(gm, "bf16") || (nm && strcmp(nm, "0")) || !nwc_gpu_has(GPU_MXMMA) ||
        t->a[5] == NWC_W_BF16 || t->a[5] == NWC_W_F32 || conv_fma(L, t))
        return 0;
    for (int i = 0; i < 3; i++)
        if (t->cv[i] > 2) return 0;
    const int xs = L->slot[t->in[0]->lix - 1];
    return xs >= 0 && (int)L->p->slot[xs].dt == ST_MX8;
}
static int s2d_native(const lw *L, const nt_node *t)
{
    const char *e = getenv("NWC_S2D_NATIVE"), *gm = getenv("NWC_GEMM");
    if ((t->op != OP_CONV && t->op != OP_CONV_BWD_WEIGHT) || !conv_strided(t) || (e && !strcmp(e, "0")) || !gm || strcmp(gm, "bf16") || conv_fma(L, t)) return 0;
    return t->a[5] != NWC_W_E4M3 || str_mx(L, t);
}

/* ---- layout: a buffer only direct convs read, written by a kernel that handles it (an elementwise map, a direct conv's
   forward form), is stored channels-last with its channels padded to a multiple of 4: a conv stages it a channel run at a
   time. Everything else (inputs, outputs, what the host or other kernels read) stays row-major. ---- */
static int is_elem(nwc_op op);
/* (an inference graph's elementwise maps read channels-last buffers too: a full-resolution chain of a conv's group norm,
   activation and residual add then stays channels-last between its convs instead of being transposed to row-major and back.
   winding's encoder 1225 -> 1180 ms, ufsm_tiny infer 23.4 -> 22.3 ms; not in training graphs: ufsm_tiny's train step went
   74.7 -> 97.4 ms (73.1 -> 81.4 with the rule below for maps computed again: forward activations and their
   gradients still meet in one map in two layouts). NWC_CL_MAPS=0: off, =2: training graphs too) */
static int cl_maps;
/* (an up-convolution's channels split [N][C][z][y][x] -> [N][s..][c][z][y][x], c whole blocks of 32: the shuffle after it reads
   a voxel's c channels as runs of a channels-last buffer - with the shuffle's factors inside (C = c s^3 as nt_pixel_shuffle takes
   it) they lie s^3 apart, 32 strided loads a block in the writer of the concat after it. Inference graphs (cl_maps 1). mega's resenc
   at 256^3 with NWC_QCAT_WIDE=1 and NWC_STORE_BF16=100: the fp8 writers 41.5 -> 27.6 ms of 216 a window; without those two the
   whole net 2.4 % slower (vast job 1550). NWC_CL_SPLIT=0: not) */
static int cl_split(const nt_node *u)
{
    const nt_node *t = u->in[0];
    const char *e = getenv("NWC_CL_SPLIT");
    if (u->op != OP_RESHAPE || t->rank != 5 || u->rank <= 5 || (e && !strcmp(e, "0")) || u->shape[0] != t->shape[0] || u->shape[u->rank - 4] % 32) return 0;
    for (int d = 1; d <= 3; d++)
        if (u->shape[u->rank - d] != t->shape[5 - d]) return 0;
    return 1;
}
/* (a group norm's view, nt_group_norm: x [N][C][z][y][x] as [N][G][rest], the elementwise nodes on it, and back, none stored: the
   map after it still reads each element at its own place. Inference graphs; 32 channels or more (fewer leave the transposing
   map's 32 x 32 tiles part empty: 16 at 16x384x384 n2 .84 -> 1.61 ms). reader5 on the RTX 5060 Ti 65.9 -> 64.9 ms a tile (runs
   .4 apart). NWC_CL_GN=0: a reshape ends it) */
static int cl_gview(const lw *L, const nt_node *u, int k)
{
    const nt_node *t = u->in[k];
    const char *e = getenv("NWC_CL_GN");
    if (cl_maps != 1 || L->slot[u->lix - 1] >= 0 || (e && !strcmp(e, "0"))) return 0;
    if (u->op == OP_RESHAPE) {
        const nt_node *a = u->rank == 5 ? u : t, *b = u->rank == 5 ? t : u;   /* (the 5D side, the grouped one) */
        return a->rank == 5 && b->rank == 3 && a->shape[0] == b->shape[0] && a->shape[1] >= 32 && a->shape[1] % b->shape[1] == 0;
    }
    return is_elem(u->op) && !is_kernel_op(u) && u->rank == 3 && nwc_numel(u) == nwc_numel(t);
}
/* (an MX writer reads a channels-last map a block of 32 channels at once, in registers (emit.c qst_v32), a row-major one a value a
   plane apart through shared memory: Studio's group norm + SiLU writers of 48 and 96 channels ran at 3 to 6 times their floor.
   Inference graphs. NWC_CL_QST=0: a writer keeps what it reads row-major) */
static int cl_qst(const nt_node *u)
{
    const char *e = getenv("NWC_CL_QST");
    return cl_maps == 1 && is_qst(u) && u->rank == 5 && !(e && !strcmp(e, "0"));
}
/* (the weight gradient of a 2^3 conv of stride 2, a GEMM of its own (s2d_ok's one tap a phase): the 8 taps x C channels of a voxel are
   its rows, and channels-last they lie in runs of C. Its forward conv stages runs of channels as well. bignet at 1024^3 on an RTX
   5060 Ti, the map of 8 channels at 512^3: the conv 23.0 -> 19.1 ms, the weight gradient 11.8 -> 8.0, the step .794 -> .789 s.
   NWC_CL_DOWN=0: it keeps the map row-major) */
static int cl_down(const nt_node *u)
{
    const char *e = getenv("NWC_CL_DOWN");
    if (u->op != OP_CONV_BWD_WEIGHT || u->cv[10] != 3 || u->cv[9] != 1 || (e && !strcmp(e, "0"))) return 0;
    for (int i = 0; i < 3; i++)
        if (u->shape[2 + i] != 2 || u->cv[i] != 2 || u->cv[3 + i] || u->cv[6 + i] != 1) return 0;
    return 1;
}
/* (a movement that every kernel computes in a direct conv's staging: a concat's pads along the channels, an up-convolution's channels
   split [C] -> [c][s..], whatever c. The staging takes a tile's voxels by its channels; row-major each channel is a plane of its own,
   of which a tile's row is 16 bytes, 8 after a shuffle, in as many pages as there are channels. Inference graphs. NWC_CL_MOVE=0: not) */
_Atomic int nwc_cl_moves;   /* (counted for conv_test) */
static int cl_move(const lw *L, const nt_node *u, const char *dc)
{
    const char *e = getenv("NWC_CL_MOVE");
    const nt_node *t = u->in[0];
    const int i = u->lix - 1;
    if (cl_maps != 1 || !dc[i] || L->slot[i] >= 0 || t->rank != 5 || u->shape[0] != t->shape[0] || (e && !strcmp(e, "0"))) return 0;
    if (u->op != OP_PAD && (u->op != OP_RESHAPE || u->rank <= 5)) return 0;
    for (int d = 1; d <= 3; d++)
        if (u->shape[u->rank - d] != t->shape[5 - d]) return 0;
    return nwc_cl_moves++, 1;
}
static int cl_reader(const lw *L, const nt_node *u, int k)
{
    if (k == 0 && (cl_qst(u) || cl_down(u))) return 1;
    if (cl_maps == 1 && (cl_split(u) || cl_gview(L, u, k))) return 1;
    if (cl_maps && is_elem(u->op) && !is_kernel_op(u) && u->rank == 5 && nwc_numel(u) >= nwc_numel(u->in[k])) return 1;   /* (not a reduction: a pool) */
    if (!dconv_ok(L, u)) return 0;
    return u->op == OP_CONV_BWD_WEIGHT ? k < 2 : k == 0;
}
_Atomic int nwc_cl_slots;   /* (the buffers laid out channels-last so far: fuse_test.c) */
static void lower_layout(lw *L, int nr, nt_node *const *roots)
{
    const char *e = getenv("NWC_NO_CL");
    if (L->p->backend != BK_GPU || (e && strcmp(e, "0")) || (L->sched & SC_ROWMAJOR)) return;
    const int n = L->g.n;
    char *ok = calloc((size_t)n, 1);
    /* (a training step's map that a kernel of its own computes, of a twelfth of the memory's budget and more, stays row-major: the planner
       stores it over the map it is made from only where both lie alike (plan.c find_over). wind96 at 1024^3 in 30 GB, 6.4 GB a map: 332
       offloads and 1.34 s a step as planned with one channels-last, 38 maps computed again and .27 s without. NWC_CL_BIG=1: it may be) */
    const double big = nwc_plan_nobudget || (getenv("NWC_CL_BIG") && atoi(getenv("NWC_CL_BIG"))) ? 0 : (double)nwc_vram_budget() / 12;
    const char *cm = getenv("NWC_CL_MAPS");
    cl_maps = cm ? atoi(cm) : 1;
    for (int i = 0; i < n && cl_maps == 1; i++) cl_maps = L->g.list[i]->op != OP_CONV_BWD_WEIGHT && L->g.list[i]->op != OP_CONV_BWD_DATA;
    for (int i = 0; i < n; i++) {
        const nt_node *t = L->g.list[i];
        if (L->slot[i] < 0 || L->p->slot[L->slot[i]].kind != SB_TEMP || t->rank != 5 || t->dt != NT_F32 || L->stat_of[i] >= 0 || L->vst_of[i] >= 0) continue;
        ok[i] = dconv_fwd(L, t) || (!is_kernel_op(t) && t->op != OP_GATHER && !L->absorb[i]);
        if (!cl_maps && big > 0 && !is_kernel_op(t) && (double)nwc_numel(t) * 2 >= big) ok[i] = 0;
    }
    for (int i = 0; i < nr; i++) ok[roots[i]->lix - 1] = 0;
    /* (a map that is not stored is computed again in each kernel that reads it: it reads channels-last only if all of those
       do. A norm's gradient computed again in the reduction of its statistics walked a channels-last operand along x: with
       NWC_CL_MAPS=2 ufsm_tiny's train step 98 ms, 81 with this rule; winding's encoder 1004 -> 970 ms a cube) */
    char *cap = malloc((size_t)n), *live = calloc((size_t)n + 1, 1), *qr = calloc((size_t)n + 1, 1);   /* (qr: an MX writer reads it) */
    char *dc = malloc((size_t)n);   /* (every kernel that computes the node is a direct conv, in the staging of its input: cl_move) */
    memset(cap, 1, (size_t)n), memset(dc, 1, (size_t)n);
    /* (what only the sums in a conv's epilogue read - find_stats: the reshape into groups, a variance's squares - is no reader
       of the conv's buffer: the group norm's statistics kept every normed conv output row-major, transposed by the map after
       it. NWC_CL_STATS=0: it is) */
    const char *cs = getenv("NWC_CL_STATS");
    const int cst = !(cs && !strcmp(cs, "0"));
    for (int i = 0; i < nr; i++) live[roots[i]->lix - 1] = 1, dc[roots[i]->lix - 1] = 0;
    for (int i = n - 1; i >= 0; i--) {
        const nt_node *u = L->g.list[i];
        if (is_leaf(u) || (cst && (L->stat_of[i] >= 0 || L->m2_of[i] >= 0))) continue;
        if (cst && !live[i] && L->slot[i] < 0) continue;
        for (int k = 0; k < u->nin; k++) live[u->in[k]->lix - 1] = 1;
        const int inl = L->slot[i] < 0 && ((is_elem(u->op) && !is_kernel_op(u)) || (u->op == OP_RESHAPE && cl_gview(L, u, 0)));
        const int mxr = (cl_qst(u) && L->slot[i] >= 0 && u->a[0] != NT_FMT_BF16) || (inl && qr[i]);
        for (int k = 0; mxr && k < u->nin; k++) qr[u->in[k]->lix - 1] = 1;
        for (int k = 0; k < u->nin; k++) {
            const int j = u->in[k]->lix - 1;
            const int rm = !(cl_reader(L, u, k) || (k == 0 && cl_move(L, u, dc))) || (inl && !cap[i]);
            dc[j] &= L->slot[i] < 0 ? dc[i] : k == 0 && dconv_fwd(L, u);
            if (rm && getenv("NWC_CL_LOG") && nwc_numel(u->in[k]) >= atoll(getenv("NWC_CL_LOG")) && (ok[j] || L->slot[j] < 0))
                fprintf(stderr, "nwc cl: node %d %s %s slot %d: row-major for node %d %s rank %d slot %d%s\n", j, nwc_op_name[u->in[k]->op], nwc_shape_str(u->in[k], (char[96]){0}, 96), L->slot[j], i,
                        nwc_op_name[u->op], u->rank, L->slot[i], inl && !cap[i] ? " (itself read by a row-major reader)" : "");
            if (rm) ok[j] = 0, cap[j] = 0;
        }
    }
    free(cap), free(live), free(dc);
    for (int i = 0; i < n; i++)
        if (ok[i] && L->g.users[i]) {
            jslot *q = &L->p->slot[L->slot[i]];
            const nt_node *t = L->g.list[i];
            /* (an MX writer's operand: whole blocks of 32, a position's first channel at a multiple of 32) */
            const int64_t m = qr[i] && t->shape[1] > 32 ? 32 : 4;
            q->cl = (t->shape[1] + m - 1) / m * m;
            q->numel = nwc_numel(t) / t->shape[1] * q->cl;
            nwc_cl_slots++;
        }
    free(ok), free(qr);
}

/* the tensors of a size comparable to big (an eighth or more) an elementwise expression reads through movement ops: distinct
   stored ones counted in *nb (one: the last); 0 if it reads anything else of that size. A staged rounding whose expression reads
   one (a group norm's input) stages cheaply; one that reads several (a norm's gradient) is stored by a kernel of its own. */
static int is_elem(nwc_op op);
static int big_reads(const nt_node *t, int64_t big, const nt_node **one, int *nb, int *bud)
{
    if (--*bud < 0) return 0;
    if (nwc_numel(t) * 8 < big) return 1;
    if (is_qst(t) && t->a[3] != 2) {
        if (t != *one) ++*nb, *one = t;
        return 1;
    }
    if (is_leaf(t) || !((is_elem(t->op) && !is_kernel_op(t)) || is_move(t->op))) return 0;
    for (int k = 0; k < t->nin; k++)
        if (!big_reads(t->in[k], big, one, nb, bud)) return 0;
    return 1;
}
/* NWC_STAGE_PART=1 (grad.c stage_part): a staged rounding of a channel concat whose parts start at 32-channel block boundaries,
   each part reading one stored tensor - each block of the staging reads one, as big_reads asks of the whole */
static int cat_blocks(const nt_node *t)
{
    const char *e = getenv("NWC_STAGE_PART");
    if (!(e && !strcmp(e, "1"))) return 0;
    const nt_node *s = t->in[0], *p[8];
    int n = 0;
    while (s->op == OP_ADD && s->nin == 2 && n < 7) p[n++] = s->in[1], s = s->in[0];
    p[n++] = s;
    if (n < 2) return 0;
    for (int i = 0; i < n; i++) {
        const nt_node *q = p[i], *one = nullptr;
        int nb = 0, bud = 256;
        if (q->op != OP_PAD || q->a[1] % 32 || !big_reads(q->in[0], nwc_numel(q), &one, &nb, &bud) || nb != 1) return 0;
        for (int d = 0; d < q->rank; d++)
            if (d != 1 && (q->a[d] || q->b[d])) return 0;
    }
    return 1;
}
/* an integer expression's value at the variables var (ok cleared where it is not one: a load, a float) */
static int64_t ieval(const xpool *x, int e, const int64_t *var, int *ok)
{
    const xn *n = &x->x[e];
    if (!*ok || n->ty != TY_I) return *ok = 0;
    switch (n->k) {
    case X_CI: return n->i;
    case X_VAR: return var[n->a];
    case X_CAST: return ieval(x, n->a, var, ok);
    case X_SEL: return ieval(x, n->a, var, ok) ? ieval(x, n->b, var, ok) : ieval(x, n->c, var, ok);
    case X_BIN: {
        const int64_t a = ieval(x, n->a, var, ok), b = ieval(x, n->b, var, ok);
        if (!*ok) return 0;
        switch ((xbin)n->op) {
        case B_ADD: return a + b;
        case B_SUB: return a - b;
        case B_MUL: return a * b;
        case B_DIV: case B_MOD: {
            if (b <= 0) return *ok = 0;
            const int64_t q = a / b - (a % b < 0);
            return n->op == B_DIV ? q : a - q * b;
        }
        case B_MAX: return a > b ? a : b;
        case B_MIN: return a < b ? a : b;
        case B_LT: return a < b;
        case B_EQ: return a == b;
        case B_AND: return a && b;
        }
        return *ok = 0;
    }
    default: return *ok = 0;
    }
}
/* kern rperm: a GPU block reduction (few outputs, one long axis) whose largest operand is channels-last with the axis' outer
   factor F its channels (a step of R / F in the axis one byte or element on): F, the threads stepping along the channels */
static int red_perm(const jprog *p, const kern *k)
{
    const xpool *x = &k->p;
    if (k->nred != 1 || !nwc_cu_blockred(k)) return 0;
    const int64_t R = k->red[0];
    int ld = -1, rm = -1;   /* the operand of the most bytes, if channels-last */
    for (int i = 0; i < x->n; i++)
        if (x->x[i].k == X_LOAD && (ld < 0 || nwc_slot_bytes(&p->slot[x->x[i].a]) > nwc_slot_bytes(&p->slot[x->x[ld].a]))) ld = i;
    /* (or the largest channels-last one beside a larger row-major one read along the axis, for F <= 4: the row-major reads then
       whole 32-byte sectors of F rows, the channels-last ones F channels of a position at a time, not one of 16 bytes - a group
       norm's gradient sums at 192^3, 1.9x their floor. NWC_RPERM_MIX=0: not) */
    const char *em = getenv("NWC_RPERM_MIX");
    if (ld >= 0 && !p->slot[x->x[ld].a].cl && !(em && !strcmp(em, "0"))) {
        rm = ld, ld = -1;
        for (int i = 0; i < x->n; i++)
            if (x->x[i].k == X_LOAD && p->slot[x->x[i].a].cl && (ld < 0 || nwc_slot_bytes(&p->slot[x->x[i].a]) > nwc_slot_bytes(&p->slot[x->x[ld].a]))) ld = i;
    }
    if (ld < 0 || !p->slot[x->x[ld].a].cl || p->slot[x->x[ld].a].numel * 4 < R) return 0;
    int64_t var[2 * NT_MAXDIM + 4] = {0};
    int ok = 1;
    const int vr = k->rank;
    const int64_t i0 = ieval(x, x->x[ld].b, var, &ok);
    var[vr] = 1;
    const int64_t i1 = ieval(x, x->x[ld].b, var, &ok);
    if (!ok || (i1 - i0 != 1 && i1 - i0 != -1 ? 0 : 1)) return 0;   /* (already along the channels) */
    if (rm >= 0) {   /* (the row-major one contiguous along the axis) */
        var[vr] = 0;
        const int64_t r0 = ieval(x, x->x[rm].b, var, &ok);
        var[vr] = 1;
        if (!ok || ieval(x, x->x[rm].b, var, &ok) - r0 != 1 || !ok) return 0;
    }
    for (int F = 2; F <= (rm >= 0 ? 4 : 64); F++) {
        if (R % F) continue;
        var[vr] = R / F;
        const int64_t i2 = ieval(x, x->x[ld].b, var, &ok);
        if (ok && i2 - i0 == 1) return F;
    }
    return 0;
}

/* kern fast, fastf: a reduction of a few values a thread (a 2^3 pool) into a row-major output reading a channels-last operand,
   its threads in the output's order, read one value of a 32-byte sector each (winding's skip pools reading the strided convs'
   channels-last input, 28 ms at 12x their floor; the ink net's under NWC_ACT=fp8 reading e4m3 conv outputs, 22-44 ms at 30-50x).
   Consecutive threads take 32 channels of the variable the operand's channels step along,
   then the output's other variables: whole sectors read, half sectors written. NWC_CL_FAST=0: not */
static void cl_fast(const jprog *p, kern *k)
{
    const char *e = getenv("NWC_CL_FAST");
    if ((e && !strcmp(e, "0")) || k->kind != K_MAP || k->redop == R_NONE || p->slot[k->out].cl || nwc_cu_blockred(k) || nwc_cu_warpred(k)) return;
    const xpool *x = &k->p;
    int64_t T = 1, R = 1;
    for (int d = 0; d < k->rank; d++) T *= k->shape[d];
    for (int r = 0; r < k->nred; r++) R *= k->red[r];
    if (R > 64 || T >= (1ll << 30) || getenv("NWC_MAP_I64")) return;
    int ld = -1;
    for (int i = 0; i < x->n; i++)
        if (x->x[i].k == X_LOAD && (ld < 0 || nwc_slot_bytes(&p->slot[x->x[i].a]) > nwc_slot_bytes(&p->slot[x->x[ld].a]))) ld = i;
    if (ld < 0 || !p->slot[x->x[ld].a].cl) return;
    /* (32 channels: an e4m3 operand's 32-byte sectors whole, an f32 one's four; 16 or 8 where the channels do not divide) */
    for (int d = 0; d < k->rank; d++) {
        int F = 32;
        while (F > 8 && k->shape[d] % F) F /= 2;
        if (k->shape[d] % F) continue;
        int64_t var[2 * NT_MAXDIM + 4] = {0};
        int ok = 1;
        const int64_t i0 = ieval(x, x->x[ld].b, var, &ok);
        var[d] = 1;
        if (ok && ieval(x, x->x[ld].b, var, &ok) - i0 == 1 && ok) {
            k->fast = d + 1, k->fastf = F;
            return;
        }
    }
}

static void add_stat(lw *L, nt_node *y, nt_node *s);
static void add_m2(lw *L, nt_node *y, int si);
/* a staged operand's (kern sxl) one load of a stored MX tensor, if it is at the operand's own (n, ci, z, y, x) in a
   channels-last buffer of a multiple of 8 channels (the index node hash-consed: the same linear form is the same node); with
   no MX load, its one bf16 load the same way (8 channels a 16-byte load in the staging, not 8 two-byte ones: a norm's input
   at winding / megadv's 32-channel 192^3 levels. NWC_SQ_BF8=0: not) */
static int staged_load(lw *L, kern *k, const int *v, const int64_t *dc)
{
    xpool *x = &k->p;
    const jprog *p = L->p;
    int found = -1, bf = -1, *st = malloc(sizeof *st * (size_t)(3 * x->n + 1)), top = 0;
    char *u = calloc((size_t)x->n + 1, 1);
    st[top++] = k->ga;
    while (top) {
        const int e = st[--top];
        if (e < 0 || u[e]) continue;
        u[e] = 1;
        const xn *n = &x->x[e];
        if (n->k == X_LOAD && ((int)p->slot[n->a].dt == ST_MX8 || (int)p->slot[n->a].dt == ST_MX4)) found = found == -1 ? e : -2;
        if (n->k == X_LOAD && (int)p->slot[n->a].dt == ST_BF16) bf = bf == -1 ? e : -2;
        if (n->k == X_LOAD || n->k == X_RAND) st[top++] = n->b;
        if (n->k == X_UN || n->k == X_CAST || n->k == X_QUANT || n->k == X_BIN || n->k == X_SEL) st[top++] = n->a;
        if (n->k == X_BIN || n->k == X_SEL) st[top++] = n->b;
        if (n->k == X_SEL) st[top++] = n->c;
    }
    free(st), free(u);
    const char *be = getenv("NWC_SQ_BF8");
    if (found == -1 && bf >= 0 && !(be && !strcmp(be, "0"))) found = bf;
    if (found < 0) return 0;
    const xn n = x->x[found];
    const jslot *q = &p->slot[n.a];
    if (!q->cl || q->cl % 8) return 0;
    int pos = v[0];
    for (int d = 0; d < 3; d++) pos = x_bin(x, B_ADD, x_bin(x, B_MUL, pos, x_ci(x, dc[4 + d])), v[2 + d]);
    const int idx = x_bin(x, B_ADD, x_bin(x, B_MUL, pos, x_ci(x, q->cl)), v[1]);
    return idx == n.b ? found + 1 : 0;
}
/* a temporary buffer of its own; a kernel after the others, writing slot out (L->k) */
int64_t nwc_conv_part_floats(const kern *k);
int nwc_cu_split(const jprog *, const kern *);
int64_t nwc_gemm_part_floats(const jprog *, const kern *);
static int new_slot(jprog *p, nt_dtype dt, int64_t n)
{
    p->slot = realloc(p->slot, (size_t)(p->nslot + 1) * sizeof *p->slot);
    if (!p->slot) nwc_fail("out of memory");
    p->slot[p->nslot] = (jslot){SB_TEMP, dt, n, nullptr, 0};
    return p->nslot++;
}
static kern *new_kern(lw *L, int out)
{
    jprog *p = L->p;
    p->k = realloc(p->k, (size_t)(p->nk + 1) * sizeof *p->k);
    if (!p->k) nwc_fail("out of memory");
    kern *k = L->k = &p->k[p->nk++];
    memset(k, 0, sizeof *k);
    k->out = out, k->p.prog = p, k->aux = -1;
    return k;
}
/* a data gradient c whose stored format q reads it through an elementwise expression (dg_epi): the epilogue's value is that
   expression of the conv's output (kern qx, at v10..v14), and the value's channel sums (find_qsums' SUM of it: a bias
   gradient) are the epilogue's statistics, zeroed by the CONVW kernel cw */
static void dg_epi_setup(lw *L, nt_node *c, nt_node *q, kern *cw)
{
    kern *k = L->k;
    xpool *x = &k->p;
    int v[5];
    for (int d = 0; d < 5; d++) x->vext[10 + d] = c->shape[d], v[d] = x_var(x, 10 + d);
    k->epi = x_load(x, k->out, x_ci(x, 0));
    L->epi = c, L->epi_load = k->epi;
    k->qx = expr(L, q->in[0], v, 0) + 1;
    L->epi = nullptr;
    const int si = L->qsum[q->lix - 1];
    if (si < 0) return;
    const int ss = L->slot[si];
    x_load(x, ss, x_ci(x, 0));   /* (a parameter of the kernel) */
    if (L->g.list[si]->a[0] & 1) k->stnb |= 1 << k->nst;
    k->st[k->nst] = k->epi, k->sts[k->nst] = ss, k->stk[k->nst] = 0, k->stg[k->nst++] = c->shape[1];
    cw->sts[cw->nst++] = ss, x_load(&cw->p, ss, x_ci(&cw->p, 0));
}
/* one direct conv (and the CONVW kernel packing its weights) into L->k on: geometry dc, phase dph, the flipped taps of a data
   gradient W[tap0 - S v]; sy the node whose statistics (and, a QUANT, whose stored format: kern qo) its
   epilogue adds; Q (or null) the phases of a space-to-depth (s2d_geo) */
/* a weight gradient's mma has 16 rows for g's channels and 8 columns for x's: 16 -> 8 channels (a net's first conv) left half its
   rows empty. The sum is the same with the two in each other's places - g the input, x the output, the taps counted from the other
   end (W'[ci][co][K - 1 - tap], pad K - 1 - P) - so they are where that takes fewer products a tap. NWC_WG_SWAP=0: not */
static int wg_swaps(const int64_t dc[16])
{
    const char *e = getenv("NWC_WG_SWAP");
    const int64_t a = (dc[3] + 15) / 16 * ((dc[2] + 7) / 8), b = (dc[2] + 15) / 16 * ((dc[3] + 7) / 8);
    return b < a && dc[13] < dc[10] && dc[14] < dc[11] && dc[15] < dc[12] && !(e && !strcmp(e, "0"));
}
static void dconv_one(lw *L, nt_node *t, nt_node *sy, const int64_t dc_[16], const int64_t dph[9], const int64_t tap0[3], const int64_t *Q, int xq)
{
    jprog *p = L->p;
    int64_t dc[16];
    memcpy(dc, dc_, sizeof dc);
    const int wg = t->op == OP_CONV_BWD_WEIGHT, bd = t->op == OP_CONV_BWD_DATA;
    nt_node *X = t->in[0];
    int v[10];
    /* an input stored e4m3 (e2m1) meets weights the packing kernel rounds to e4m3 (e2m1) per 32 input channels, on the
       block-scaled mma, dmx 1 (2); rounded so by the staging, dmx 3 (4) (NWC_GEMM=bf16; NWC_NO_MXMMA=1: dequantised to bf16) */
    const char *gm = getenv("NWC_GEMM"), *nm = getenv("NWC_NO_MXMMA");
    const int xs = L->slot[X->lix - 1];
    /* SC_FMA: a conv with a tiny channel count (a stem, a head) wastes most of a bf16 mma's 16 channels: f32 FMA instead */
    const int fma = conv_fma(L, t) && gm && !strcmp(gm, "bf16") && !strcmp(mcuda_backend(), "gpu");
    const int sdt = xs >= 0 ? (int)p->slot[xs].dt : 0;   /* (e2m1 widened to e4m3 in staging: 2) */
    const int sq = !wg && L->sq[X->lix - 1];   /* (the staging rounds it: 3 e4m3, 4 e2m1; never strided: lower sq) */
    /* (a space-to-depth's staging decodes its input, dmx 0) */
    const int dmx = sq ? 3 + (X->a[0] == NT_FMT_MX4)
                    : !fma && !wg && !Q && !(t->op == OP_CONV && conv_strided(t) && !str_mx(L, t)) && t->a[5] != NWC_W_BF16 && gm && !strcmp(gm, "bf16") && !(nm && strcmp(nm, "0")) && nwc_gpu_has(GPU_F8MMA) &&
                            (sdt == ST_MX8 || (sdt == ST_MX4 && p->slot[xs].cl % 8 == 0)) ? 1 + (sdt == ST_MX4) : 0;
    /* weights 2:4 (pair-wise 4:8) along the input channels (nt_sparse24, nt_sparse48p; a data gradient's when transposable,
       nt_sparse24t): the sparse mma (NWC_NO_SPMMA=1: dense); conv_cu.c plan picks the kind the format has one for, the bits
       NWC_CSP_*. (At 16 input channels or fewer its 32-channel steps would be half padding) */
    const char *ns = getenv("NWC_NO_SPMMA");
    const int dsp = !wg && !Q && !(t->op == OP_CONV && conv_strided(t)) && !fma && gm && !strcmp(gm, "bf16") && !(ns && strcmp(ns, "0")) && dc[2] > 16 ? (int)(t->a[0] & (NWC_CSP_CI | NWC_CSP_PAIR)) : 0;
    /* SC_DIRECT: a forward-form conv Winograd could take (conv_cu.c: bf16, 3^3, not block-scaled) stays on the direct plans */
    const int dir = !wg && (L->sched & SC_DIRECT) && gm && !strcmp(gm, "bf16") && !fma && !dmx && dc[10] == 3 && dc[11] == 3 && dc[12] == 3;
    if (wg && t->a[6] && !Q && xq < 0 && !fma && gm && !strcmp(gm, "bf16")) {
        /* the weight gradient on the block-scaled mma (graph.c wg_mx; dmx 2 e2m1, 1 e4m3): a CONVW kernel rounds g and the x views
           into a buffer of their own (conv_cu.c emit_wgq_prep), the conv multiplies them (emit_wgq_mm) */
        kern *k = L->k;
        const int out = k->out, wdmx = t->a[6] == NT_FMT_MX4 ? 2 : 1;
        k->kind = K_CONVW, k->dmx = wdmx, k->qseed = (uint64_t)t->a[7];
        memcpy(k->dc, dc, sizeof k->dc);
        const int64_t ext[10] = {dc[1], dc[2], dc[4], dc[5], dc[6], dc[1], dc[3], dc[7], dc[8], dc[9]};
        for (int d = 0; d < 10; d++) k->p.vext[d] = ext[d], v[d] = x_var(&k->p, d);
        k->ga = expr(L, X, v, 0), k->gbx = expr(L, t->in[1], v + 5, 0);
        const int xd = k->wxd = nwc_wgq_xdirect(p, k);
        /* NWC_WGQ_ZCAP=<bytes> (K/M/G suffixes): the workspace past it split along z into zn (prep, conv) pairs, each over its
           chunk's output planes (4-plane units) and a plane either side, the later conv adding to the sums */
        const char *zc = getenv("NWC_WGQ_ZCAP");
        int zn = 1;
        if (zc && *zc) {
            char *e;
            double cap = strtod(zc, &e);
            cap *= *e == 'G' || *e == 'g' ? 0x1p30 : *e == 'M' || *e == 'm' ? 0x1p20 : *e == 'K' || *e == 'k' ? 0x1p10 : 1;
            const int64_t zmax = (dc[7] + 2 * (dc[13] == 0) + 3) / 4;   /* (z pad 0: the D + 2 planes of conv_cu.c plan wo) */
            for (zn = 1; zn < zmax; zn++) {
                k->wzn = zn > 1 ? zn : 0, k->wzs = 0;
                if ((double)nwc_conv_wgq_bytes(k) <= cap) break;
            }
        }
        k->wzn = zn > 1 ? zn : 0, k->wzs = 0;
        const int ws = new_slot(p, NT_I32, (nwc_conv_wgq_bytes(k) + 3) / 4);
        int pi = (int)(k - p->k);
        for (int s = 0; s < zn; s++) {
            if (s) {   /* (the chunk's prep: the operands' expressions again) */
                kern *q = new_kern(L, ws);
                q->kind = K_CONVW, q->dmx = wdmx, q->qseed = (uint64_t)t->a[7], q->wxd = xd, q->wzn = zn, q->wzs = s;
                memcpy(q->dc, dc, sizeof q->dc);
                for (int d = 0; d < 10; d++) q->p.vext[d] = ext[d], v[d] = x_var(&q->p, d);
                q->ga = expr(L, X, v, 0), q->gbx = expr(L, t->in[1], v + 5, 0);
                pi = (int)(q - p->k);
            }
            p->k[pi].out = ws;
            kern *c = new_kern(L, out);
            c->kind = K_CONV, c->dmx = wdmx, c->aux = ws, c->wxd = xd, c->wzn = zn > 1 ? zn : 0, c->wzs = s;
            memcpy(c->dc, dc, sizeof c->dc);
            if (xd) {   /* (the CONV's own x load, v0..v4 as the prep's) */
                for (int d = 0; d < 10; d++) c->p.vext[d] = ext[d], v[d] = x_var(&c->p, d);
                c->ga = expr(L, X, v, 0);
            }
        }
        return;
    }
    if (!wg) {   /* this kernel packs the weights into a buffer of their own; the conv follows */
        kern *k = L->k;
        k->kind = K_CONVW, k->dmx = dmx, k->dfma = fma, k->w8 = t->a[5] == NWC_W_E4M3, k->dsp = dsp, k->wino = dir;
        memcpy(k->dc, dc, sizeof k->dc);
        const int64_t ext[5] = {dc[3], dc[2], dc[10], dc[11], dc[12]};
        for (int d = 0; d < 5; d++) k->p.vext[d] = ext[d], v[d] = x_var(&k->p, d);
        int iw[5] = {v[0], v[1], v[2], v[3], v[4]};
        if (bd) {
            iw[0] = v[1], iw[1] = v[0];
            for (int d = 0; d < 3; d++)
                iw[2 + d] = x_bin(&k->p, B_SUB, x_ci(&k->p, tap0[d]), t->cv[d] > 1 ? x_bin(&k->p, B_MUL, v[2 + d], x_ci(&k->p, t->cv[d])) : v[2 + d]);
        }
        int ok = x_ci(&k->p, 1);
        if (Q) {   /* W'[co][q Ci + ci][j] = W[co][ci][2 j + q], zero past the taps */
            xpool *x = &k->p;
            int q;
            s2d_split(x, v[1], Q, &iw[1], &q);
            for (int d = 2; d >= 0; d--) {
                if (t->cv[d] == 1) continue;
                const int qd = Q[d] > 1 ? x_bin(x, B_MOD, q, x_ci(x, Q[d])) : x_ci(x, 0);
                q = x_bin(x, B_DIV, q, x_ci(x, Q[d]));
                iw[2 + d] = x_bin(x, B_ADD, x_bin(x, B_MUL, v[2 + d], x_ci(x, t->cv[d])), qd);
                ok = x_bin(x, B_AND, ok, x_bin(x, B_LT, iw[2 + d], x_ci(x, t->in[1]->shape[2 + d])));
            }
        }
        k->root = x_sel(&k->p, ok, expr(L, t->in[1], iw, 0), x_cf(&k->p, 0));
        nt_dtype wdt;
        const int64_t wn = nwc_conv_wsize(k, &wdt);
        p->slot = realloc(p->slot, (size_t)(p->nslot + 1) * sizeof *p->slot);
        if (!p->slot) nwc_fail("out of memory");
        p->slot[p->nslot] = (jslot){SB_TEMP, wdt, wn, nullptr, 0};
        const int ws = p->nslot++, out = k->out;
        k->out = ws;
        p->k = realloc(p->k, (size_t)(p->nk + 1) * sizeof *p->k);
        if (!p->k) nwc_fail("out of memory");
        kern *c = L->k = &p->k[p->nk++];
        memset(c, 0, sizeof *c);
        c->out = out, c->p.prog = p, c->aux = ws;
    }
    kern *k = L->k;
    const int sw = wg && !Q && xq < 0 && !conv_strided(t) && !fma && gm && !strcmp(gm, "bf16") && p->backend == BK_GPU && wg_swaps(dc);
    if (sw) {
        dc[2] = dc_[3], dc[3] = dc_[2];
        for (int d = 0; d < 3; d++) dc[4 + d] = dc_[7 + d], dc[7 + d] = dc_[4 + d], dc[13 + d] = dc_[10 + d] - 1 - dc_[13 + d];
        k->wsw = 1;
    }
    k->kind = K_CONV, k->dmx = dmx, k->dfma = fma, k->w8 = t->a[5] == NWC_W_E4M3, k->dsp = dsp, k->wino = dir, k->bd = bd;
    memcpy(k->dc, dc, sizeof k->dc);
    memcpy(k->dph, dph, sizeof k->dph);
    const int64_t ext[10] = {dc[1], dc[2], dc[4], dc[5], dc[6], dc[1], dc[3], dc[7], dc[8], dc[9]};
    for (int d = 0; d < 10; d++) k->p.vext[d] = ext[d], v[d] = x_var(&k->p, d);
    if (xq >= 0) {   /* x' materialized: [N][Ci'][M] */
        int f = v[0];
        for (int d = 1; d < 5; d++) f = x_bin(&k->p, B_ADD, x_bin(&k->p, B_MUL, f, x_ci(&k->p, dc[d == 1 ? 2 : 2 + d])), v[d]);
        k->ga = x_load(&k->p, xq, f);
    } else k->ga = Q ? s2d_x(L, t, v, Q) : expr(L, sq ? X->in[0] : sw ? t->in[1] : X, v, 0);
    if (sq) k->sxl = staged_load(L, k, v, dc), k->sqseed = (uint64_t)X->a[2];
    if (sy != t && L->vn && L->vn[t->lix - 1] == sy->lix) {
        k->vn = 1;   /* (find_vnorm: its value after the sums, below; a stored format's, kern qo / qx) */
        k->nos = L->qnost && L->qnost[sy->lix - 1];   /* (find_qcat: read only as its stored copy) */
        if (sy->op == OP_QUANT) k->qo = (int)p->slot[k->out].dt, k->qseed = (uint64_t)sy->a[2];
    } else if (sy != t && sy->op == OP_QUANT) {
        /* (each phase's; the stored value a function of the output, find_dg_epi / fq_conv: kern qx, dg_epi_setup below) */
        k->qo = (int)p->slot[k->out].dt, k->qseed = (uint64_t)sy->a[2];
    } else if (sy != t) {   /* find_epis: sy elementwise in the conv's output, at the epilogue's v10 .. v14 (n, co, z, y, x) */
        xpool *x = &k->p;
        int ve[5];
        for (int d = 0; d < 5; d++) x->vext[10 + d] = t->shape[d], ve[d] = x_var(x, 10 + d);
        if (!k->epi) k->epi = x_load(x, k->out, x_ci(x, 0));
        L->epi = t, L->epi_load = k->epi;
        k->oex = expr(L, sy, ve, 1);
        for (int j = 0; j < L->g.n; j++)
            if (L->ep[j] == -sy->lix) {   /* (find_epis: its stored format too, a function of sy read as the load epi) */
                nt_node *q = L->g.list[j];
                L->epi = sy;
                k->q2 = L->slot[j] + 1, k->qseed = (uint64_t)q->a[2], k->q2x = expr(L, q->in[0], ve, 0);
            }
        L->epi = nullptr;
    }
    /* (an output buffer stored bf16, NWC_STORE_BF16: the epilogue rounds its stores, as a stored format's) */
    if (!wg && !k->qo && (int)p->slot[k->out].dt == ST_BF16) {
        k->qo = ST_BF16;
        /* (an epilogue's map stored: its value, kern qx, not the conv's accumulator; a normed epilogue's map is built below, vn) */
        if (sy != t && !k->qx && !k->vn) k->qx = k->oex + 1;
    }
    if (Q) {   /* the roofline's multiply-adds: the strided conv's own (not the space-to-depth's zero taps) */
        k->s2d = 1;
        k->tmacs = (double)dc[1] * (double)nwc_numel(wg ? t : t->in[1]) * (double)(dc[7] * dc[8] * dc[9]);
    }
    if (wg) k->gbx = expr(L, sw ? X : t->in[1], v + 5, 0);
    if (wg || dph[0]) return;
    /* block sparsity (nt_sparse_begin): the mask's buffer, if it has one, row-major f32, and the conv's one user the masking MUL */
    if (mask_ok(L, t)) {
        const int ms = L->slot[t->smask->lix - 1];
        k->msk = ms + 1;
        for (int a = 0; a < 3; a++) k->mblk[a] = t->sblk[a], k->mnb[a] = t->smask->shape[2 + a];
        x_load(&k->p, ms, x_ci(&k->p, 0));   /* (an argument of the kernel) */
    }
    kern *cw = &p->k[p->nk - 2];
    if (sy != t && sy->op == OP_QUANT && sy->in[0] != t && !k->vn) dg_epi_setup(L, t, sy, cw);
    for (int i = 0; i < L->g.n; i++)
        if (L->stat_of[i] == sy->lix - 1) {
            add_stat(L, sy, L->g.list[i]);
            const int ss = k->sts[k->nst - 1];
            cw->sts[cw->nst++] = ss, x_load(&cw->p, ss, x_ci(&cw->p, 0));   /* the CONVW kernel zeroes the sums */
        } else if (L->m2_of[i] == sy->lix - 1) {
            add_m2(L, sy, i);
            for (int j = 0; j < 3; j++) {
                const int ss = L->m2s[3 * i + j];
                cw->sts[cw->nst++] = ss, x_load(&cw->p, ss, x_ci(&cw->p, 0));
            }
        }
    add_vstats(L, t, k->vn ? t : sy);
    if (k->vn) {   /* find_vnorm: sy of the accumulator (the load epi) and of the sums' voxel totals (v15 + j), after them */
        xpool *x = &k->p;
        int ve[5];
        for (int d = 0; d < 5; d++) x->vext[10 + d] = t->shape[d], ve[d] = x_var(x, 10 + d);
        if (k->nxo > 4) nwc_fail("lower: a normed epilogue of %d sums", k->nxo);
        L->vsy = t, L->nvsub = k->nxo;
        for (int j = 0; j < k->nxo; j++) {
            int si = -1;
            for (int i = 0; i < L->g.n && si < 0; i++)
                if (L->vst_of[i] == t->lix - 1 && L->slot[i] == k->xo[j]) si = i;
            if (si < 0) nwc_fail("lower: a normed epilogue's sum not found");
            L->vsub[j] = L->g.list[si], L->vsubx[j] = x_fvar(x, 15 + j), x->vext[15 + j] = 2;
        }
        L->epi = t, L->epi_load = k->epi;
        if (sy->op == OP_QUANT) k->qx = expr(L, sy->in[0], ve, 0) + 1;   /* (its stored format only: fwd_store_q) */
        else {
            k->oex = expr(L, sy, ve, 1);
            if (k->qo == ST_BF16 && !k->qx) k->qx = k->oex + 1;   /* (stored bf16: the map's value, as above; was node 0, megadv ssl's undeclared v0) */
        }
        L->vsy = nullptr, L->nvsub = 0;
        for (int j = 0; j < L->g.n; j++)
            if (L->ep[j] == -sy->lix) {   /* (its stored format too, a function of sy read as the load epi) */
                nt_node *q = L->g.list[j];
                L->epi = sy;
                k->q2 = L->slot[j] + 1, k->qseed = (uint64_t)q->a[2], k->q2x = expr(L, q->in[0], ve, 0);
            }
        L->epi = nullptr;
    }
    if (k->nst) {   /* the sums' exact accumulators, flags and counter (conv_cu.c stats_part), zeroed by the CONVW kernel too */
        const int ps = new_slot(p, NT_F32, nwc_conv_part_floats(k));
        k->part = ps + 1;
        cw->sts[cw->nst++] = ps, x_load(&cw->p, ps, x_ci(&cw->p, 0));
    }
}
static void dconv_kernel(lw *L, nt_node *t, nt_node *sy)
{
    jprog *p = L->p;
    const int wg = t->op == OP_CONV_BWD_WEIGHT, bd = t->op == OP_CONV_BWD_DATA, out = L->k->out;
    const nt_node *X = t->in[0], *W = wg ? t : t->in[1], *Y = wg ? t->in[1] : t;
    if (conv_strided(t) && !bd) {   /* the space-to-depth: forward, or the weight gradient into W' then gathered to W */
        int64_t dc[16] = {wg, X->shape[0], 0, Y->shape[1], 0, 0, 0, Y->shape[2], Y->shape[3], Y->shape[4]}, dph[9] = {0}, tap0[3] = {0}, Q[3];
        s2d_geo(t, X, W, Y, dc, Q);
        /* (the weight gradient so too, unless on the block-scaled mma, graph.c wg_mx, which takes no stride: x' was
           materialized, 2x the bytes of x in bf16 - megadv M3's 32 -> 64 at 192^3 0.93 GB at the live peak - and multiplied
           through 64 taps of which 27 are the conv's. NWC_S2D_NATIVE_WG=0: that) */
        const char *nwg = getenv("NWC_S2D_NATIVE_WG");
        if (s2d_native(L, t) && (!wg || (!t->a[6] && !(nwg && !strcmp(nwg, "0"))))) {   /* the plain input, its strided positions picked in shared memory */
            int64_t dn[16] = {wg, X->shape[0], X->shape[1], Y->shape[1], X->shape[2], X->shape[3], X->shape[4], Y->shape[2], Y->shape[3], Y->shape[4],
                              W->shape[2], W->shape[3], W->shape[4], t->cv[3], t->cv[4], t->cv[5]};
            dconv_one(L, t, sy, dn, dph, tap0, nullptr, -1);
            for (int i = 0; i < 3; i++) L->k->cs[i] = (int)t->cv[i];
            return;
        }
        if (!wg) {   /* (x' through the expression: as fast as a plain input here) */
            dconv_one(L, t, sy, dc, dph, tap0, Q, -1);
            return;
        }
        /* x' materialized first (its expression in the weight gradient's staging, 50 integer operations an element, ran 2x
           slower than the copy and a plain staging), W' into a buffer of its own */
        const int64_t xshape[5] = {dc[1], dc[2], dc[4], dc[5], dc[6]};
        /* (bf16 when the weight gradient runs the bf16 mma, which rounds it so when staging: megadv M3's 32 -> 64 stride-2
           conv at 192^3, x' [2,256,97^3] 1.87 GB f32 at the step's live peak. NWC_S2D_BF16=0: f32) */
        const char *gm = getenv("NWC_GEMM"), *sb16 = getenv("NWC_S2D_BF16");
        const int xbf = !(sb16 && !strcmp(sb16, "0")) && gm && !strcmp(gm, "bf16") && !conv_fma(L, t) && L->p->backend == BK_GPU;
        const int xq = new_slot(p, xbf ? (nt_dtype)ST_BF16 : NT_F32, xshape[0] * xshape[1] * xshape[2] * xshape[3] * xshape[4]);
        const int ws = new_slot(p, NT_F32, dc[3] * dc[2] * dc[10] * dc[11] * dc[12]);
        kern *m = L->k;
        m->out = xq, m->kind = K_MAP, m->rank = 5;
        memcpy(m->shape, xshape, sizeof xshape);
        var_ext(m);
        int v[5], q = x_ci(&m->p, 0), j[3];
        for (int d = 0; d < 5; d++) v[d] = x_var(&m->p, d);
        m->root = s2d_x(L, t, v, Q);
        new_kern(L, ws);
        dconv_one(L, t, sy, dc, dph, tap0, Q, xq);
        kern *g = new_kern(L, out);
        g->kind = K_MAP, g->rank = t->rank;
        memcpy(g->shape, t->shape, sizeof g->shape);
        var_ext(g);
        xpool *x = &g->p;
        q = x_ci(x, 0);
        for (int d = 0; d < 5; d++) v[d] = x_var(x, d);
        for (int d = 0; d < 3; d++) {   /* tap w = 2 j + q along a strided axis */
            const int S = t->cv[d];
            j[d] = S == 1 ? v[2 + d] : x_bin(x, B_DIV, v[2 + d], x_ci(x, S));
            if (S > 1 && Q[d] > 1) q = x_bin(x, B_ADD, x_bin(x, B_MUL, q, x_ci(x, Q[d])), x_bin(x, B_MOD, v[2 + d], x_ci(x, S)));
        }
        int f = x_bin(x, B_ADD, x_bin(x, B_MUL, v[0], x_ci(x, dc[2])), x_bin(x, B_ADD, x_bin(x, B_MUL, v[1], x_ci(x, Q[0] * Q[1] * Q[2])), q));
        for (int d = 0; d < 3; d++) f = x_bin(x, B_ADD, x_bin(x, B_MUL, f, x_ci(x, dc[10 + d])), j[d]);
        g->root = x_load(x, ws, f);
        return;
    }
    const int phased = bd && conv_strided(t), nph = phased ? (int)(t->cv[0] * t->cv[1] * t->cv[2]) : 1;
    for (int ph = 0; ph < nph; ph++) {
        int64_t dc[16] = {wg, X->shape[0], X->shape[1], Y->shape[1]}, dph[9] = {0}, tap0[3];
        for (int i = 0; i < 3; i++) {
            dc[4 + i] = X->shape[2 + i], dc[7 + i] = Y->shape[2 + i], dc[10 + i] = W->shape[2 + i];
            dc[13 + i] = bd ? W->shape[2 + i] - 1 - t->cv[3 + i] : t->cv[3 + i];
            tap0[i] = W->shape[2 + i] - 1;
        }
        for (int a = 2, rest = ph; phased && a >= 0; a--) {   /* phase ph: its offset r along z, y, x (x fastest) */
            const int S = t->cv[a], r = rest % S;
            rest /= S;
            dphase f;
            conv_phase(t, W, a, r, &f);
            dc[7 + a] = f.O, dc[10 + a] = f.J, dc[13 + a] = f.P, tap0[a] = f.tap0;
            dph[a] = S, dph[3 + a] = r, dph[6 + a] = Y->shape[2 + a];
        }
        if (ph) new_kern(L, out);   /* the next phase: its own CONVW and conv, writing the same output */
        dconv_one(L, t, sy, dc, dph, tap0, nullptr, -1);
    }
}

/* ---- group statistics in a direct conv's epilogue ----
   A SUM over the last axis of [N][G][M] whose operand is elementwise in the conv's output y [N][C][D][H][W], seen through one
   reshape to [N][G][C / G * DHW], and otherwise reads only what is computed before y (sum and sum of squares of a group
   norm's input, lib/nn.c): the conv adds it up as it stores y, and the SUM gets no kernel of its own. */
static int is_elem(nwc_op op) { return (op >= OP_NEG && op <= OP_WHERE); }
static int dconv_fwd(const lw *L, const nt_node *t);

/* t reads y, or a buffer computed after y */
static int after(const lw *L, const nt_node *t, const nt_node *y)
{
    if (t == y) return 1;
    if (L->slot[t->lix - 1] >= 0) return !is_leaf(t) && t->id > y->id;
    for (int k = 0; k < t->nin; k++)
        if (after(L, t->in[k], y)) return 1;
    return 0;
}
/* the operand t of the sum s, below the reshape or not: an elementwise function of y and of what comes before it */
static int stat_ok(const lw *L, const nt_node *t, const nt_node *y, const nt_node *s, int below)
{
    if (t == y) return below;
    if (L->slot[t->lix - 1] >= 0) return is_leaf(t) || t->id < y->id;
    if (is_elem(t->op) && !(t->op == OP_QUANT && (t->a[0] == NT_FMT_MX4 || t->a[1]))) {
        for (int k = 0; k < t->nin; k++)
            if (!stat_ok(L, t->in[k], y, s, below)) return 0;
        return 1;
    }
    if (t->op == OP_RESHAPE && !below && t->rank == 3 && t->in[0]->rank == 5 && !memcmp(t->shape, s->in[0]->shape, 3 * sizeof *t->shape) &&
        !memcmp(t->in[0]->shape, y->shape, 5 * sizeof *y->shape))
        return stat_ok(L, t->in[0], y, s, 1);
    return !after(L, t, y);
}
/* the operand t of a sum over y's epilogue reads a large buffer other than y (a quarter of y's elements or more): the epilogue
   would load it an element at a time at the output's places, unstaged. A data gradient's GN-backward sums reloading the
   forward's 4-bit x and recomputing its norm and SiLU ran 10.2 ms where the conv alone runs 4.5 (winding 32 x 32 at 192^3,
   RTX 5060 Ti) and a reduction after it reads both once. NWC_STAT_BIGLD=0: fused anyway */
/* (or many smaller ones adding up to a quarter: a concat's parts, each loaded under its bounds test - mega2's MEGA2_SLAB=64
   level-1 GN backward at P1024, 16 slabs' 4-bit outputs of 1/16 each: 21k lines, out of local memory on a 96 GB GPU) */
static int64_t stat_bigsum(const lw *L, const nt_node *t, const nt_node *y, int depth, int *seen, int *ns)
{
    if (t == y || depth > 64) return 0;
    if (L->slot[t->lix - 1] >= 0 || is_leaf(t)) {
        if (nwc_numel(t) * 64 < nwc_numel(y)) return 0;
        for (int j = 0; j < *ns; j++)
            if (seen[j] == t->lix) return 0;   /* (each buffer once) */
        if (*ns < 64) seen[(*ns)++] = t->lix;
        return nwc_numel(t);
    }
    int64_t s = 0;
    for (int k = 0; k < t->nin; k++) s += stat_bigsum(L, t->in[k], y, depth + 1, seen, ns);
    return s;
}
static int stat_bigld(const lw *L, const nt_node *t, const nt_node *y, int depth)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_STAT_BIGLD") && !strcmp(getenv("NWC_STAT_BIGLD"), "0"));
    if (!on || t == y || depth > 64) return 0;
    int seen[64], ns = 0;
    return stat_bigsum(L, t, y, depth, seen, &ns) * 4 >= nwc_numel(y);
}
/* the map z a forward conv's epilogue computes from its sums and stores (find_epis: a residual sum, h + x): the epilogue adds up z's
   statistics too, a group norm after it reads z once, not three times. Not with a stored format of z beside it (the epilogue's
   values are that format's by then). Inference graphs: on a training step's nothing has been measured. NWC_STAT_EPI=0: a kernel
   of their own, =1: every graph */
static int stat_epi(const lw *L, const nt_node *z)
{
    const int c = L->ep[z->lix - 1] - 1;
    const char *e = getenv("NWC_STAT_EPI");
    if (c < 0 || (e && !strcmp(e, "0")) || L->g.list[c]->op != OP_CONV || !dconv_fwd(L, L->g.list[c]) || conv_fma(L, L->g.list[c])) return 0;
    for (int j = 0; j < L->g.n; j++) {
        if (L->ep[j] == -z->lix) return 0;
        if (!e && (L->g.list[j]->op == OP_CONV_BWD_DATA || L->g.list[j]->op == OP_CONV_BWD_WEIGHT)) return 0;
    }
    return 1;
}
/* the direct conv below the operand t, through elementwise ops and reshapes (or the map its epilogue stores: stat_epi) */
static nt_node *stat_conv(const lw *L, nt_node *t, int depth)
{
    if (depth > 64) return nullptr;
    if (L->fqx[t->lix - 1]) return nullptr;   /* (a data gradient's epilogue expression: its statistics are its channel sums) */
    if (L->slot[t->lix - 1] >= 0 && !is_leaf(t) && stat_epi(L, t)) return t;
    if (L->slot[t->lix - 1] >= 0) {   /* (a strided data gradient's phases add no statistics) */
        const nt_node *c = L->fq[t->lix - 1] ? t->in[0] : t;
        return !is_leaf(t) && (dconv_fwd(L, t) || L->fq[t->lix - 1]) && !(c->op == OP_CONV_BWD_DATA && conv_strided(c)) ? t : nullptr;
    }
    if (!is_elem(t->op) && t->op != OP_RESHAPE) return nullptr;
    for (int k = 0; k < t->nin; k++) {
        nt_node *y = stat_conv(L, t->in[k], depth + 1);
        if (y) return y;
    }
    return nullptr;
}
/* s = sum over [N][G][M] of (v - m)^2, v the reshape of an elementwise function of a direct conv's output y, m [N][G][1]
   (what a group norm's variance is, lib/nn.c; m the group's mean from another sum): the conv's epilogue adds up x - c and
   (x - c)^2 about a shift c it picks (a value of the group, so nothing cancels when the mean is far from the spread), and a
   kernel at s's place finishes sum (x - m)^2 = sum (x - c)^2 - 2 (m - c) sum (x - c) + M (m - c)^2 from them and m.
   Returns the conv, and the reshape v and the mean m; or null */
static nt_node *m2_match(const lw *L, const nt_node *s, nt_node **vp, nt_node **mp)
{
    if (s->op != OP_SUM || s->rank != 3 || s->a[0] != 4 || s->shape[2] != 1 || s->dt != NT_F32) return nullptr;
    const nt_node *q = s->in[0];
    if (q->op != OP_MUL || q->in[0] != q->in[1]) return nullptr;
    const nt_node *d = q->in[0];
    if (d->op != OP_SUB) return nullptr;
    nt_node *v = d->in[0], *e = d->in[1];
    if (e->op != OP_EXPAND || e->in[0]->rank != 3 || e->in[0]->shape[2] != 1 || e->in[0]->shape[0] != s->shape[0] || e->in[0]->shape[1] != s->shape[1] ||
        L->slot[e->lix - 1] >= 0 || v->op != OP_RESHAPE || L->slot[v->lix - 1] >= 0)
        return nullptr;
    nt_node *y = stat_conv(L, v, 0);
    if (!y || y->rank != 5 || y->shape[0] != s->shape[0] || y->shape[1] % s->shape[1] || !stat_ok(L, v, y, s, 0) || stat_bigld(L, v, y, 0)) return nullptr;
    *vp = v, *mp = e->in[0];
    return y;
}
/* NWC_ACT: an elementwise value read only by its stored format's writer (QST) and by a SUM over the spatial axes (and maybe
   the batch: a bias or gain gradient) is not written out: the QST kernel evaluates it and adds each tile's channel sums into the SUM's zeroed buffer
   (emit.c emit_qst; the f32 value was written, read back by both: 3 passes over it). GPU; NWC_NO_QSUM=1: off */
static void find_qsums(lw *L, int *mat, int nr, nt_node *const *roots, int backend)
{
    const int n = L->g.n;
    L->qsum = malloc((size_t)n * sizeof *L->qsum);
    for (int i = 0; i < n; i++) L->qsum[i] = -1;
    const char *e = getenv("NWC_NO_QSUM");
    if (backend != BK_GPU || (e && strcmp(e, "0"))) return;
    const char *ve = getenv("NWC_QSUM_VIEW");   /* (the value through a reshape, a group norm's gradient from [G][C / G][voxels]: 0 as before) */
    const int view = !(ve && !strcmp(ve, "0"));
    for (int i = 0; i < n; i++) {
        nt_node *t = L->g.list[i], *y = t->nin ? t->in[0] : nullptr;
        if (!is_qst(t) || L->fq[i] || L->sq[i] || t->rank != 5 || is_leaf(y) || is_kernel_op(y) || !(is_elem(y->op) || (view && y->op == OP_RESHAPE))) continue;
        const int yi = y->lix - 1;
        if (mat[yi] != (y->op == OP_RESHAPE ? 0 : 2) || L->g.users[yi] != 2 || L->qsum[i] >= 0) continue;
        int si = -1, root = 0;
        for (int r = 0; r < nr; r++) root |= roots[r] == y || roots[r] == t;
        for (int j = 0; j < n && !root; j++) {
            const nt_node *u = L->g.list[j];
            if (u != t && !is_leaf(u))
                for (int k = 0; k < u->nin; k++)
                    if (u->in[k] == y) si = j;
        }
        if (root || si < 0) continue;
        const nt_node *s = L->g.list[si];
        int sroot = 0;
        for (int r = 0; r < nr; r++) sroot |= roots[r] == s;
        /* (over the spatial axes and maybe the batch; a tile of 32 positions within one batch entry when it is kept) */
        if (sroot || s->op != OP_SUM || s->in[0] != y || s->nin != 1 || s->rank != 5 || (s->a[0] & 30) != 28 || s->dt != NT_F32 || L->qsum[si] >= 0 ||
            (!(s->a[0] & 1) && y->shape[0] > 1 && (y->shape[2] * y->shape[3] * y->shape[4]) % 32))
            continue;
        L->qsum[i] = si, L->qsum[si] = i, mat[yi] = 0;
    }
}

/* NWC_ACT: a stored format q whose value is elementwise in one direct data gradient c (through elementwise nodes of q's shape,
   each read by nothing else; the value itself maybe also by find_qsums' SUM): the conv's epilogue evaluates it and stores q, so
   neither c nor the value is written in f32 and read back (ultra's conv.cu backward-data epilogue: mask, residual, rounding).
   Returns c, or null. NWC_NO_DGEPI=1: off */
static nt_node *dg_walk(const lw *L, nt_node *u, const nt_node *q, int *mat, int depth)
{
    if (depth > 32 || is_leaf(u) || u->rank != 5 || memcmp(u->shape, q->shape, 5 * sizeof *u->shape)) return nullptr;
    if (u->op == OP_CONV_BWD_DATA)
        return L->g.users[u->lix - 1] == 1 && u->dt == NT_F32 && dconv_fwd(L, u) && !conv_strided(u) && !conv_fma(L, u) ? u : nullptr;
    if (!is_elem(u->op) || (depth && L->g.users[u->lix - 1] != 1) || (depth && mat[u->lix - 1])) return nullptr;
    nt_node *c = nullptr;
    for (int k = 0; k < u->nin; k++) {
        nt_node *r = dg_walk(L, u->in[k], q, mat, depth + 1);
        if (r && c && r != c) return nullptr;
        if (r) c = r;
    }
    return c;
}
static void find_dg_epi(lw *L, int *mat, int nr, nt_node *const *roots, int backend)
{
    const char *e = getenv("NWC_NO_DGEPI"), *qe = getenv("NWC_NO_QEPI"), *gm = getenv("NWC_GEMM");
    if (backend != BK_GPU || (e && strcmp(e, "0")) || (qe && strcmp(qe, "0")) || !gm || strcmp(gm, "bf16")) return;
    for (int i = 0; i < L->g.n; i++) {
        nt_node *t = L->g.list[i], *y = t->nin ? t->in[0] : nullptr;
        if (!is_qst(t) || L->fq[i] || L->sq[i] || t->rank != 5 || is_leaf(y) || !is_elem(y->op) || mat[y->lix - 1]) continue;
        if (L->g.users[y->lix - 1] != (L->qsum[i] >= 0 ? 2 : 1)) continue;
        int root = 0;
        for (int r = 0; r < nr; r++) root |= roots[r] == y || roots[r] == t;
        nt_node *c = root ? nullptr : dg_walk(L, y, t, mat, 0);
        if (!c) continue;
        for (int r = 0; r < nr; r++) root |= roots[r] == c;
        if (root) continue;
        L->fq[i] = 1, L->fqx[i] = c->lix, mat[c->lix - 1] = 0;
    }
}

/* A channel norm applied in the conv's epilogue: a map z of a direct forward conv's output y and of y's per-voxel channel sums
   (find_vstats: the epilogue totals them per voxel) - a channel LayerNorm's (y - m) r g + b, its ReLU, a residual added - is
   computed by the conv's epilogue after its sums (kern vn): y is not written, nor read back by z's map kernel (mega's ink
   encoder at 192^3: its stem and stage 0's convs, 905 MB written and read each). z reads y at its own index, the sums through
   a broadcast along the channels and elementwise nodes (those after y with buffers evaluated there, expr's vsy), small
   things, and buffers ready before the conv (the kernel is built at y's place: what reads the sums' buffers after it, a norm's
   statistics kernels, finds them written); y has no other reader. A stored format of a function of z alone is written by the
   same epilogue (kern q2); a stored format of such a map read by nothing else, by the epilogue alone (kern qo / qx). GPU,
   NWC_GEMM=bf16; NWC_VNORM=0: off; NWC_VNORM_CMAX: the most output channels (32); NWC_VNORM_LOG=1 (2, 3: more): its choices */
static int vs_conv(const lw *L, const nt_node *y);
static int ep_fz(const lw *L, const int *mat, const nt_node *t, const nt_node *z, int64_t n, int depth);
static int ep_lim;
static int vn_walk(const lw *L, const nt_node *t, const nt_node *y, int iy, int64_t n, int same, int mv, int *nbig, int depth)
{
    if (depth > 64) return 0;
    if (t->op == OP_CONST) return 1;
    const int i = t->lix - 1;
    if (t == y) return same;
    if (L->vst_of[i] == y->lix - 1) return !mv;   /* (its voxel's total) */
    if (is_leaf(t)) return nwc_numel(t) * 8 < n || (same && t->rank == y->rank && !memcmp(t->shape, y->shape, sizeof *t->shape * (size_t)t->rank) && ++*nbig <= 2);
    const int s = L->slot[i];
    const int inl = !is_leaf(t) && t->id > y->id && ((is_elem(t->op) && t->op != OP_QUANT) || t->op == OP_EXPAND);   /* (expr's vsy rule) */
    if (s >= 0 && !inl) {   /* (read from its buffer: written before the conv) */
        const int at = L->vnsk && L->vnsk[i] ? L->ep[i] - 1 : i;   /* (a map a conv's epilogue computes: written at the conv's place) */
        if (at >= iy || (L->vn && L->vn[i])) return 0;
        if (getenv("NWC_VNORM_LOG") && atoi(getenv("NWC_VNORM_LOG")) > 2) fprintf(stderr, "nwc vnorm:   reads node %d %s slot %d (conv %d)\n", i, nwc_op_name[t->op], s, iy);
        return nwc_numel(t) * 8 < n || (same && t->rank == y->rank && !memcmp(t->shape, y->shape, sizeof *t->shape * (size_t)t->rank) && ++*nbig <= 2);
    }
    if (is_kernel_op(t) || t->op == OP_RAND || t->op == OP_QUANT || t->op == OP_GATHER) return 0;
    int sm = same, m2 = mv;
    if (t->op == OP_EXPAND) {   /* (a broadcast along the channels of [N][1][spatial]: the voxel's own) */
        const nt_node *a = t->in[0];
        sm = 0;
        if (!(a->rank == 5 && a->shape[0] == y->shape[0] && a->shape[1] == 1 && !memcmp(a->shape + 2, y->shape + 2, 3 * sizeof *a->shape))) m2 = 1;
    } else if (is_move(t->op)) sm = 0, m2 = 1;
    else if (!is_elem(t->op)) return 0;
    else if (t->rank != y->rank || memcmp(t->shape, y->shape, sizeof *t->shape * (size_t)t->rank)) sm = 0;
    for (int k = 0; k < t->nin; k++)
        if (!vn_walk(L, t->in[k], y, iy, n, sm, m2, nbig, depth + 1)) return 0;
    return 1;
}
/* every reader of t (y, or a node without a buffer of y) is z's expression, a sum of y's the epilogue adds, or such a node */
static int vn_users(const lw *L, const nt_node *t, const nt_node *z, const nt_node *y, int depth)
{
    if (depth > 64) return 0;
    for (int u = t->lix; u < L->g.n; u++) {
        const nt_node *w = L->g.list[u];
        int rd = 0;
        for (int k = 0; k < w->nin; k++) rd |= w->in[k] == t;
        if (!rd || w == z || L->vst_of[u] == y->lix - 1) continue;
        if (L->slot[u] >= 0 || is_kernel_op(w) || is_leaf(w) || !vn_users(L, w, z, y, depth + 1)) return 0;
    }
    return 1;
}
static void find_vnorm(lw *L, const int *mat, int nr, nt_node *const *roots, int backend)
{
    const char *e = getenv("NWC_VNORM"), *gm = getenv("NWC_GEMM");
    if (backend != BK_GPU || (e && !strcmp(e, "0")) || !gm || strcmp(gm, "bf16")) return;
    const jprog *p = L->p;
    const int n = L->g.n;
    for (int iy = 0; iy < n; iy++) {
        nt_node *y = L->g.list[iy];
        if (is_leaf(y) || y->op != OP_CONV || !vs_conv(L, y) || L->slot[iy] < 0 || p->slot[L->slot[iy]].kind != SB_TEMP || L->ep[iy] || L->fq[iy] ||
            L->absorb[iy] || L->stat_of[iy] >= 0 || L->vst_of[iy] >= 0 || L->m2_of[iy] >= 0)
            continue;
        /* (the most output channels, NWC_VNORM_CMAX (default 32): on the ink window (job 700) the 32-channel convs at 192^3
           saved 4.5 ms of 31.5, the 64-channel ones at 96^3 lost as much; 0: any) */
        const char *cm = getenv("NWC_VNORM_CMAX");
        const int64_t cmax = cm ? atoll(cm) : 32;
        if (cmax > 0 && y->shape[1] > cmax) continue;
        int nv = 0, ok = 1;
        for (int i = 0; i < n; i++) nv += L->vst_of[i] == iy;
        for (int i = 0; i < n && ok; i++) ok = L->ep[i] != iy + 1 && L->stat_of[i] != iy && L->m2_of[i] != iy;
        for (int r = 0; r < nr && ok; r++) ok = roots[r] != y;
        if (getenv("NWC_VNORM_LOG") && atoi(getenv("NWC_VNORM_LOG")) > 1) fprintf(stderr, "nwc vnorm: conv %d: %d sums, ok %d\n", iy, nv, ok);
        if (!nv || nv > 4 || !ok) continue;
        /* (the map: the first after y of y's shape, with a buffer, that the walk accepts) */
        int iz = -1;
        for (int i = iy + 1; i < n && iz < 0; i++) {
            nt_node *z = L->g.list[i];
            const int s = L->slot[i];
            if (s < 0 || is_leaf(z) || is_kernel_op(z) || !is_elem(z->op) || z->op == OP_QUANT || z->dt != NT_F32 || p->slot[s].kind != SB_TEMP ||
                p->slot[s].dt != NT_F32 || z->rank != 5 || memcmp(z->shape, y->shape, sizeof z->shape) || L->ep[i] || L->absorb[i] || L->fq[i] || L->sq[i] ||
                L->stat_of[i] >= 0 || L->vst_of[i] >= 0 || L->m2_of[i] >= 0 || L->qsum[i] >= 0 || (L->bfm && L->bfm[i]))
                continue;
            int nbig = 0;
            const int w = vn_walk(L, z, y, iy, nwc_numel(z), 1, 0, &nbig, 0), u = w && vn_users(L, y, z, y, 0);
            if (getenv("NWC_VNORM_LOG") && atoi(getenv("NWC_VNORM_LOG")) > 1) fprintf(stderr, "nwc vnorm: conv %d, map %d %s: walk %d users %d\n", iy, i, nwc_op_name[z->op], w, u);
            if (u) iz = i;
        }
        /* (or a stored format of such a map read by nothing else, written by a QST kernel: the epilogue stores the format only) */
        for (int i = iy + 1; i < n && iz == -1; i++) {
            nt_node *q = L->g.list[i];
            if (!is_qst(q) || is_leaf(q->in[0]) || L->slot[i] < 0 || p->slot[L->slot[i]].kind != SB_TEMP || L->fq[i] || L->sq[i] || L->qsum[i] >= 0 || L->ep[i] ||
                (L->bfm && L->bfm[i]) || q->rank != 5 || memcmp(q->shape, y->shape, sizeof q->shape) || (q->a[0] != NT_FMT_MX8 && q->a[0] != NT_FMT_MX4))
                continue;
            int nbig = 0;
            const int w = vn_walk(L, q->in[0], y, iy, nwc_numel(q), 1, 0, &nbig, 0), u = w && vn_users(L, y, q, y, 0);
            if (getenv("NWC_VNORM_LOG") && atoi(getenv("NWC_VNORM_LOG")) > 1) fprintf(stderr, "nwc vnorm: conv %d, stored format %d: walk %d users %d\n", iy, i, w, u);
            if (u) {
                if (!L->vn) L->vn = calloc((size_t)n, sizeof *L->vn), L->vnsk = calloc((size_t)n, 1);
                L->vn[iy] = i + 1, L->vnsk[i] = 1, L->fq[i] = 1, L->fqx[i] = iy + 1;
                if (getenv("NWC_VNORM_LOG")) fprintf(stderr, "nwc vnorm: conv %d -> stored format %d [%lld x %lld]\n", iy, i, (long long)q->shape[1], (long long)(nwc_numel(q) / q->shape[1]));
                iz = -2;
            }
        }
        if (iz < 0) continue;
        nt_node *z = L->g.list[iz];
        if (!L->vn) L->vn = calloc((size_t)n, sizeof *L->vn), L->vnsk = calloc((size_t)n, 1);
        L->vn[iy] = iz + 1, L->vnsk[iz] = 1, L->ep[iz] = iy + 1;
        if (getenv("NWC_VNORM_LOG")) fprintf(stderr, "nwc vnorm: conv %d -> map %d [%lld x %lld], %d sums\n", iy, iz, (long long)z->shape[1], (long long)(nwc_numel(z) / z->shape[1]), nv);
        /* (a stored format of a function of z alone: the epilogue writes it too) */
        for (int j = iz + 1; j < n; j++) {
            nt_node *q = L->g.list[j];
            if (!is_qst(q) || L->slot[j] < 0 || L->fq[j] || L->sq[j] || L->qsum[j] >= 0 || L->ep[j] || q->rank != 5 || memcmp(q->shape, z->shape, sizeof z->shape))
                continue;
            int rq = 0;
            for (int r = 0; r < nr; r++) rq |= roots[r] == q;
            ep_lim = iy;
            const int fz = rq ? -1 : ep_fz(L, mat, q->in[0], z, nwc_numel(z), 0);
            ep_lim = 1 << 30;
            if (fz == 1) {
                L->ep[j] = -(iz + 1);
                break;
            }
        }
    }
}

/* A stored format's writer (QST) of a map node's value that other kernels read too (a residual stream: the stem's channel
   LayerNorm + ReLU, read by the next conv in e4m3 and by the residual add in f32): the writer computes the map and stores it,
   f32 at its own index, besides its format - the map kernel wrote it and the writer read it back. mega's ink window (192^3, fp8):
   the stem's and stage 0's (k5 + k6 4.84 + 2.80 ms, k16 + k23 6.98 + 2.79). The writer is built where the map was (its other
   readers - a pool - may come before it); its channels a multiple of the format's block (no padding), the plain writer (not a
   conv's epilogue, not staged).
   GPU; NWC_NO_QABS=1: off */
static void find_qabs(lw *L, const int *mat, int backend)
{
    const char *e = getenv("NWC_NO_QABS");
    if (backend != BK_GPU || (e && strcmp(e, "0"))) return;
    const jprog *p = L->p;
    const int n = L->g.n;
    for (int i = 0; i < n; i++) {
        nt_node *q = L->g.list[i], *a = q->nin ? q->in[0] : nullptr;
        if (!is_qst(q) || is_leaf(a) || L->slot[i] < 0 || p->slot[L->slot[i]].kind != SB_TEMP || L->fq[i] || L->sq[i] || L->qsum[i] >= 0 ||
            (L->bfm && L->bfm[i]) || L->ep[i])
            continue;
        const int j = a->lix - 1, s = L->slot[j];
        if (!mat[j] || s < 0 || p->slot[s].kind != SB_TEMP || p->slot[s].dt != NT_F32 || is_kernel_op(a) || !is_elem(a->op) || a->op == OP_QUANT ||
            a->dt != NT_F32 || L->ep[j] || L->absorb[j] || L->stat_of[j] >= 0 || L->vst_of[j] >= 0 || L->m2_of[j] >= 0 || L->qsum[j] >= 0 ||
            (L->gp && L->gp[j]) || (L->gs && L->gs[j]) || (L->bfm && L->bfm[j]) || L->fq[j] || L->sq[j] || (L->qab && L->qab[j]) ||
            q->rank != a->rank || memcmp(q->shape, a->shape, sizeof(int64_t) * (size_t)q->rank) || p->slot[L->slot[i]].cl != a->shape[1])
            continue;
        if (!L->qab) L->qab = calloc((size_t)n, sizeof *L->qab), L->qsk = calloc((size_t)n, 1);
        L->qab[j] = i + 1, L->qsk[i] = 1;   /* (the writer built where the map was: its other readers may come before the writer) */
    }
}

/* A stored format (MX, nearest) of a concat along the channels (nt_concat's zero pads) whose piece, whole blocks of it, has a
   stored copy of that format written before: the writer reads the copy's codes for that piece, not the piece's f32 (the same
   bits: a block requantised from its codes is itself). mega's ink decoder: its 192^3 concat of the up-convolution and stage
   0's output, whose e4m3 the stage-1 conv reads. GPU; NWC_NO_QCAT=1: off */
/* the reads of P by the concat a's tree (its sums and pads; -1000: a node of it buffered or read elsewhere) */
static int np_users(const lw *L, const nt_node *a, const nt_node *P)
{
    if (a == P) return 1;
    if (a->op != OP_ADD && a->op != OP_PAD) return 0;   /* (another piece) */
    if (L->slot[a->lix - 1] >= 0 || L->g.users[a->lix - 1] != 1) return -1000;
    int n = 0;
    for (int k = 0; k < a->nin; k++) n += np_users(L, a->in[k], P);
    return n;
}
static int qst_at(const lw *L, int i)   /* the list index where a stored format's writer is built */
{
    const nt_node *q = L->g.list[i];
    if (L->qsk && L->qsk[i]) return q->in[0]->lix - 1;
    if (L->fq[i]) return L->fqx[i] ? L->fqx[i] - 1 : q->in[0]->lix - 1;
    return i;
}
static void find_qcat(lw *L, const int *mat, int nr, nt_node *const *roots, int backend)
{
    const char *e = getenv("NWC_NO_QCAT");
    if (backend != BK_GPU || (e && strcmp(e, "0"))) return;
    const jprog *p = L->p;
    const int n = L->g.n;
    for (int i = 0; i < n; i++) {
        nt_node *q = L->g.list[i], *a = q->nin ? q->in[0] : nullptr, *pc[16];
        int np = 0;
        if (!is_qst(q) || is_leaf(a) || q->a[0] != NT_FMT_MX8 || q->a[2] || q->rank != 5 || L->slot[i] < 0 || p->slot[L->slot[i]].kind != SB_TEMP ||
            L->fq[i] || L->sq[i] || L->qsum[i] >= 0 || L->ep[i] || (L->bfm && L->bfm[i]) || (L->vnsk && L->vnsk[i]) || a->op != OP_ADD || !cat_leaves(a, pc, &np) || np < 2)
            continue;
        const int at = qst_at(L, i);
        for (int c = 0; c < np; c++) {
            nt_node *d = pc[c], *P = d->in[0];
            /* (a piece of one block: job 701, the 192^3 concat's 32-channel piece 6.51 -> 5.43 ms, the 96^3 one's 64-channel piece
               1.75 -> 1.93; NWC_QCAT_WIDE=1: any number of blocks) */
            const int wide = getenv("NWC_QCAT_WIDE") && !strcmp(getenv("NWC_QCAT_WIDE"), "1");
            int ok = !is_leaf(P) && d->a[1] % 32 == 0 && (wide ? P->shape[1] % 32 == 0 : P->shape[1] == 32);
            for (int x = 0; x < 5 && ok; x++) ok = x == 1 || (!d->a[x] && !d->b[x]);
            if (!ok) continue;
            for (int j = 0; j < n; j++) {
                const nt_node *u = L->g.list[j];
                if (j == i || !is_qst(u) || u->in[0] != P || u->a[0] != q->a[0] || u->a[2] || !mat[j] || L->slot[j] < 0 || L->sq[j] || qst_at(L, j) >= at ||
                    p->slot[L->slot[j]].dt != p->slot[L->slot[i]].dt || p->slot[L->slot[j]].cl != P->shape[1])
                    continue;
                if (!L->qcs) L->qcs = calloc((size_t)n, sizeof *L->qcs), L->qcq = calloc((size_t)n, sizeof *L->qcq);
                if (L->qcs[P->lix - 1]) break;   /* (one writer a piece) */
                L->qcs[P->lix - 1] = j + 1, L->qcq[P->lix - 1] = i + 1;
                /* (P read by nothing else - the concat's pads and sums inline in this writer only, its copy's writer computing it
                   (find_qabs): that writer stores only the format) */
                /* (or a conv's epilogue computes it from its sums and stores the copy alongside, find_vnorm's q2: the conv stores
                   only the copy, kern nos) */
                const int wr = (L->qab && L->qab[P->lix - 1] == j + 1) || (L->vnsk && L->vnsk[P->lix - 1] && L->ep[j] == -P->lix);
                int only = wr && L->g.users[P->lix - 1] == np_users(L, a, P) + 1;
                for (int r = 0; r < nr && only; r++) only = roots[r] != P;
                if (only) {
                    if (!L->qnost) L->qnost = calloc((size_t)n, 1);
                    L->qnost[P->lix - 1] = 1;
                }
                if (getenv("NWC_QCAT_LOG")) fprintf(stderr, "nwc qcat: writer %d reads piece %d (channels %lld..) as stored %d%s (qab %d, users %d, in the concat %d)\n", i, P->lix - 1, (long long)d->a[1], j, only ? ", not stored f32" : "", L->qab ? L->qab[P->lix - 1] : -1, L->g.users[P->lix - 1], np_users(L, a, P));
                break;
            }
        }
    }
}

static const char *mx_switch(const char *name, const char *mx);
static void find_stats(lw *L)
{
    const char *e = getenv("NWC_NO_GNFUSE"), *xe = mx_switch("NWC_GNFUSE_MX", "1");
    if ((e && strcmp(e, "0")) || (L->sched & SC_NOGN)) return;
    /* (not into a block-scaled conv's epilogue (e4m3 / e2m1 weights): its exact sums took more than the 27-tap mma - mega2's student
       at P512 (RTX PRO 6000, job 1180): its e2m1-input convs 876 -> 591 ms a step, all its kernels 2302 -> 1943, the statistics
       computed after them bit for bit the same (mx_test gn_unfused). NWC_GNFUSE_MX=1: fused) */
    const int mxf = xe && strcmp(xe, "0");
    int *cnt = calloc((size_t)L->g.n, sizeof *cnt);
    for (int i = 0; i < L->g.n; i++) {
        nt_node *s = L->g.list[i], *v, *m;
        nt_node *y2 = L->slot[i] >= 0 && L->p->slot[L->slot[i]].kind == SB_TEMP ? m2_match(L, s, &v, &m) : nullptr;
        if (y2 && xe && !mxf) {   /* (NWC_GNFUSE_MX=0: the variance neither; unset, only the mean is a kernel of its own) */
            const nt_node *c = L->ep[y2->lix - 1] > 0 ? L->g.list[L->ep[y2->lix - 1] - 1] : L->fq[y2->lix - 1] ? y2->in[0] : y2;
            if (c->op == OP_CONV && c->a[5] != NWC_W_BF16 && is_qst(c->in[0])) continue;
        }
        if (y2 && cnt[y2->lix - 1] <= 1) {
            L->m2_of[i] = y2->lix - 1, cnt[y2->lix - 1] += 2;
            continue;
        }
        if (s->op != OP_SUM || L->slot[i] < 0 || L->p->slot[L->slot[i]].kind != SB_TEMP || s->dt != NT_F32 || s->rank != 3 || s->a[0] != 4)
            continue;
        nt_node *y = stat_conv(L, s->in[0], 0);
        if (!y || y->rank != 5 || y->shape[0] != s->shape[0] || y->shape[1] % s->shape[1] || cnt[y->lix - 1] == 3) continue;
        if (!mxf) {   /* (a block-scaled conv: its statistics a kernel of their own, below) */
            const nt_node *c = L->ep[y->lix - 1] > 0 ? L->g.list[L->ep[y->lix - 1] - 1] : L->fq[y->lix - 1] ? y->in[0] : y;
            /* (its weights e4m3 with an input that is not an MX format: the bf16 mma - NWC_PREC=auto's rules on an inference
               graph. NWC_GNFUSE_W8=0: not fused, by the weights' format alone) */
            const char *w8 = getenv("NWC_GNFUSE_W8");
            if (c->op == OP_CONV && c->a[5] != NWC_W_BF16 && (is_qst(c->in[0]) || (w8 && !strcmp(w8, "0")))) continue;
        }
        if (!stat_ok(L, s->in[0], y, s, 0) || stat_bigld(L, s->in[0], y, 0)) continue;
        L->stat_of[i] = y->lix - 1, cnt[y->lix - 1]++;
    }
    free(cnt);
}
/* Per-voxel channel statistics in a direct conv's epilogue (a channel LayerNorm's, LayerNormNd over [N][C][...]): a SUM over
   the channels (axis 1, kept) of an elementwise function of the conv's output y, at most 64 channels (all of them in one warp's
   tiles: conv_cu.c plan, one warp along the channels): the epilogue adds each voxel's values up in registers and across the
   warp's lanes (a fixed order: the same in every run), and stores the voxel's sum. A second such SUM may read the first through
   elementwise nodes (its mean m = s / C, the centred value (x - m)^2 of a variance): the epilogue evaluates those from the
   first's sum (exact two-pass, nothing cancels), so neither sum is a kernel reading the conv's output again. GPU, NWC_GEMM=bf16;
   NWC_NO_VSTAT=1: off */
static int vs_ok(const lw *L, const nt_node *t, const nt_node *y, const nt_node *s1, int depth)
{
    if (t == y || (s1 && t == s1)) return 1;
    if (depth > 24) return 0;
    const int sl = L->slot[t->lix - 1] >= 0;
    if (sl && (is_leaf(t) || t->id < y->id)) return 1;   /* (read from its buffer) */
    if ((is_elem(t->op) && t->op != OP_QUANT) || t->op == OP_EXPAND) {   /* (evaluated in the epilogue, buffer or not: expr, vsy) */
        for (int k = 0; k < t->nin; k++)
            if (!vs_ok(L, t->in[k], y, s1, depth + 1)) return 0;
        return 1;
    }
    return !sl && !after(L, t, y);
}
/* a conv that runs Winograd by default (conv_cu.c plan: 3^3, dense, its input not in 8 or 4 bits). Statistics in its epilogue would
   take it to the direct kernel, which costs more than the pass over its output they save: bignet's training step at 1024^3, RTX 5060
   Ti, its four 64 x 64 convs at 128^3 46.7 -> 29 ms without them, the step .800 -> .789 s. NWC_VSTAT_WINO=1: in the epilogue all the same */
static int vs_wino(const lw *L, const nt_node *y)
{
    const nt_node *X = y->in[0], *W = y->in[1];
    const char *e = getenv("NWC_VSTAT_WINO");
    const int xs = L->slot[X->lix - 1], sdt = xs >= 0 ? (int)L->p->slot[xs].dt : 0;
    if ((e && atoi(e)) || is_qst(X) || sdt == ST_MX8 || sdt == ST_MX4 || (L->sched & SC_DIRECT) || (y->a[0] & (NWC_CSP_CI | NWC_CSP_PAIR))) return 0;
    return W->shape[2] == 3 && W->shape[3] == 3 && W->shape[4] == 3 && nwc_wino_default(W->shape[1], W->shape[0]);
}
static int vs_conv(const lw *L, const nt_node *y)
{
    return y->op == OP_CONV && y->rank == 5 && y->dt == NT_F32 && y->shape[1] <= 64 && dconv_ok(L, y) && !conv_strided(y) && !conv_fma(L, y) && !y->smask && !vs_wino(L, y);
}
/* the conv's output below the operand t: the conv (its own buffer) or the node its epilogue computes (find_epis) */
static nt_node *vs_find(const lw *L, nt_node *t, int depth)
{
    if (depth > 24 || is_leaf(t)) return nullptr;
    const int i = t->lix - 1;
    if (L->slot[i] >= 0) {
        if (t->op == OP_CONV) return vs_conv(L, t) ? t : nullptr;
        if (L->ep[i] > 0) return vs_conv(L, L->g.list[L->ep[i] - 1]) ? t : nullptr;
    }
    if ((!is_elem(t->op) || t->op == OP_QUANT) && t->op != OP_EXPAND) return nullptr;
    for (int k = 0; k < t->nin; k++) {
        nt_node *y = vs_find(L, t->in[k], depth + 1);
        if (y) return y;
    }
    return nullptr;
}
static int vs_sum(const lw *L, const nt_node *s, int i)
{
    return s->op == OP_SUM && s->rank == 5 && s->a[0] == 2 && s->shape[1] == 1 && s->dt == NT_F32 && L->slot[i] >= 0 && L->p->slot[L->slot[i]].kind == SB_TEMP &&
           L->stat_of[i] < 0 && L->m2_of[i] < 0;
}
static void find_vstats(lw *L, int nr, nt_node *const *roots)
{
    const char *e = getenv("NWC_NO_VSTAT"), *gm = getenv("NWC_GEMM");
    if ((e && strcmp(e, "0")) || !gm || strcmp(gm, "bf16")) return;
    const int n = L->g.n;
    int *cnt = calloc((size_t)n, sizeof *cnt);
    for (int pass = 0; pass < 2; pass++)   /* (the plain sums, then those reading one) */
        for (int i = 0; i < n; i++) {
            nt_node *s = L->g.list[i], *o = s->in[0];
            if (!vs_sum(L, s, i) || L->vst_of[i] >= 0 || memcmp(o->shape, s->shape, sizeof *s->shape) || o->rank != 5) continue;
            int root = 0;
            for (int r = 0; r < nr; r++) root |= roots[r] == s;
            if (root) continue;
            if (!pass) {
                nt_node *y = vs_find(L, o, 0);
                if (!y || memcmp(o->shape + 2, y->shape + 2, 3 * sizeof *y->shape) || o->shape[0] != y->shape[0] || o->shape[1] != y->shape[1] ||
                    !vs_ok(L, o, y, nullptr, 0) || cnt[y->lix - 1] >= 2)
                    continue;
                L->vst_of[i] = y->lix - 1, cnt[y->lix - 1]++;
                continue;
            }
            for (int j = 0; j < i; j++) {   /* (a sum reading the plain sum j of the same conv) */
                if (L->vst_of[j] < 0 || cnt[L->vst_of[j]] >= 3) continue;
                nt_node *y = L->g.list[L->vst_of[j]], *s1 = L->g.list[j];
                /* (at y's own places, and reading it: a sum over 8 channels of something else altogether - a loss mask's 2^3 cells
                   as channels, computed from inputs - passed vs_ok and was added up at the conv's voxels, a wrong loss) */
                if (memcmp(o->shape, y->shape, 5 * sizeof *y->shape) || !after(L, o, y) || !vs_ok(L, o, y, s1, 0)) continue;
                L->vst_of[i] = L->vst_of[j], cnt[L->vst_of[j]] = 3;
                break;
            }
        }
    free(cnt);
}
/* the group's element of the sum operand a (reshape of an elementwise function of y to [N][G][M]) at the epilogue's variables
   n, co, z, y, x (v10..v14) and the output value */
static int epi_expr(lw *L, nt_node *y, nt_node *a, int64_t G)
{
    kern *k = L->k;
    xpool *x = &k->p;
    const int64_t Cg = y->shape[1] / G, DHW = y->shape[2] * y->shape[3] * y->shape[4];
    int v[5];
    for (int d = 0; d < 5; d++) x->vext[10 + d] = y->shape[d], v[d] = x_var(x, 10 + d);
    if (!k->nst) k->epi = x_load(x, k->out, x_ci(x, 0));
    L->epi = y, L->epi_load = k->epi;
    const int sp = x_bin(x, B_ADD, x_bin(x, B_MUL, x_bin(x, B_ADD, x_bin(x, B_MUL, v[2], x_ci(x, y->shape[3])), v[3]), x_ci(x, y->shape[4])), v[4]);
    int ia[3] = {v[0], x_bin(x, B_DIV, v[1], x_ci(x, Cg)), x_bin(x, B_ADD, x_bin(x, B_MUL, x_bin(x, B_MOD, v[1], x_ci(x, Cg)), x_ci(x, DHW)), sp)};
    const int r = expr(L, a, ia, 0);
    L->epi = nullptr;
    return r;
}
/* find_vstats' sums of the conv t (its output sy: t, or its epilogue's node) as the kernel's further outputs: xo[j] the sum's
   slot, xr[j] the summand at v10..v14 (n, co, z, y, x), sy read as the load epi (the epilogue's value); vsk[j] -1 a plain sum,
   else the plain sum j' whose voxel total it reads (the float variable 15 + j': the sum, and through it its mean) */
static void add_vstats(lw *L, nt_node *t, nt_node *sy)
{
    kern *k = L->k;
    xpool *x = &k->p;
    int ve[5], ord[8], no = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < L->g.n; i++)
            if (L->vst_of[i] == sy->lix - 1 && no < 8) {
                const nt_node *o = L->g.list[i]->in[0];
                int dep = 0;
                for (int j = 0; j < no && !dep; j++) dep = vs_ok(L, o, sy, L->g.list[ord[j]], 0) && !vs_ok(L, o, sy, nullptr, 0);
                if (dep == pass) ord[no++] = i;
            }
    if (!no) return;
    for (int d = 0; d < 5; d++) x->vext[10 + d] = t->shape[d], ve[d] = x_var(x, 10 + d);
    if (!k->epi) k->epi = x_load(x, k->out, x_ci(x, 0));
    L->vsy = sy, L->nvsub = 0;
    for (int j = 0; j < no; j++) {
        nt_node *s = L->g.list[ord[j]];
        int dep = -1;
        for (int q = 0; q < j && dep < 0; q++)
            if (k->vsk[q] < 0 && vs_ok(L, s->in[0], sy, L->g.list[ord[q]], 0) && !vs_ok(L, s->in[0], sy, nullptr, 0)) dep = q;
        L->nvsub = 0;
        if (dep >= 0) {
            L->vsub[0] = L->g.list[ord[dep]], L->vsubx[0] = x_fvar(x, 15 + dep), L->nvsub = 1;
            x->vext[15 + dep] = 2;
        }
        L->epi = sy, L->epi_load = k->epi;
        const int r = expr(L, s->in[0], ve, 0);
        L->epi = nullptr;
        const int ss = L->slot[ord[j]];
        x_load(x, ss, x_ci(x, 0));   /* (a parameter of the kernel) */
        k->xo[k->nxo] = ss, k->xr[k->nxo] = r, k->vsk[k->nxo++] = dep;
    }
    L->vsy = nullptr, L->nvsub = 0;
}
static void add_stat(lw *L, nt_node *y, nt_node *s)
{
    kern *k = L->k;
    const int r = epi_expr(L, y, s->in[0], s->shape[1]);
    const int ss = L->slot[s->lix - 1];
    x_load(&k->p, ss, x_ci(&k->p, 0));   /* (a parameter of the kernel) */
    k->st[k->nst] = r, k->sts[k->nst] = ss, k->stk[k->nst] = 0, k->stg[k->nst++] = s->shape[1];
}
/* the sums of x - c and (x - c)^2 of the m2 SUM at list index si, about the shift c the epilogue takes from its first value */
static void add_m2(lw *L, nt_node *y, int si)
{
    kern *k = L->k;
    xpool *x = &k->p;
    nt_node *s = L->g.list[si], *v, *m;
    m2_match(L, s, &v, &m);
    const int64_t G = s->shape[1];
    const int f = epi_expr(L, y, v, G);
    for (int j = 0; j < 3; j++) L->m2s[3 * si + j] = add_slot(L->p, SB_TEMP, s);
    const int sh = L->m2s[3 * si + 2], z = x_ci(x, 0);
    const int cl = x_load(x, sh, z), d = x_bin(x, B_SUB, f, cl);
    k->shs1 = sh + 1, k->shx = z, k->shf = f, k->shg = G;
    for (int j = 0; j < 2; j++) {
        x_load(x, L->m2s[3 * si + j], z);
        k->st[k->nst] = j ? x_bin(x, B_MUL, d, d) : d, k->sts[k->nst] = L->m2s[3 * si + j], k->stk[k->nst] = 1 + j, k->stg[k->nst++] = G;
    }
}
/* the kernel at an m2 SUM: sum (x - m)^2 from the epilogue's sums */
static void m2_kernel(lw *L, nt_node *s, int si)
{
    kern *k = L->k;
    xpool *x = &k->p;
    nt_node *v, *m;
    nt_node *y = m2_match(L, s, &v, &m);
    k->kind = K_MAP, k->rank = 3;
    memcpy(k->shape, s->shape, sizeof k->shape);
    var_ext(k);
    int idx[3];
    for (int d = 0; d < 3; d++) idx[d] = x_var(x, d);
    const int f = flat(x, idx, s);
    const int t1 = x_load(x, L->m2s[3 * si], f), t2 = x_load(x, L->m2s[3 * si + 1], f), c = x_load(x, L->m2s[3 * si + 2], f);
    const int d = x_bin(x, B_SUB, expr(L, m, idx, 0), c);
    const double M = (double)(y->shape[1] / s->shape[1]) * (double)(y->shape[2] * y->shape[3] * y->shape[4]);
    int r = x_bin(x, B_SUB, t2, x_bin(x, B_MUL, x_bin(x, B_MUL, x_cf(x, 2), d), t1));
    r = x_bin(x, B_ADD, r, x_bin(x, B_MUL, x_cf(x, M), x_bin(x, B_MUL, d, d)));
    k->root = x_bin(x, B_MAX, r, x_cf(x, 0));
}

/* matmul and the three convs as one implicit GEMM: A and B are their operands' fused expressions, read through the
   (b, m, k) and (b, k, n) coordinates; nothing like im2col is ever stored */
static int64_t prodd(const int64_t *s, int a, int b)
{
    int64_t n = 1;
    for (int i = a; i < b; i++) n *= s[i];
    return n;
}
/* coordinates of a flat index f over extents e[0..n-1] */
static void split(xpool *x, int f, const int64_t *e, int n, int *c)
{
    int64_t s = 1;
    for (int d = n - 1; d >= 0; d--) {
        c[d] = x_bin(x, B_MOD, x_bin(x, B_DIV, f, x_ci(x, s)), x_ci(x, e[d]));
        s *= e[d];
    }
}
static int flat_of(xpool *x, const int *c, const nt_node *t) { return flat(x, c, t); }

/* a conv's k on the GPU = tap C + c (taps outer, channel inner: a k tile within one tap when its size divides C; the CPU
   keeps c outer, its packing reads taps contiguously); e: C, taps;
   c[0] the channel, c[1..] the taps */
static void ksplit_taps(xpool *x, int f, const int64_t *e, int nd, int *c)
{
    int64_t o[4];
    int r[4];
    for (int i = 0; i < nd; i++) o[i] = e[1 + i];
    o[nd] = e[0];
    split(x, f, o, nd + 1, r);
    c[0] = r[nd];
    for (int i = 0; i < nd; i++) c[1 + i] = r[i];
}

/* a matmul operand the same for every batch index: an expand of something of extent 1 along each batch axis */
static int mm_bcast(const nt_node *a, int R)
{
    if (a->op != OP_EXPAND) return 0;
    for (int d = 0; d < R - 2; d++)
        if (a->in[0]->shape[d] != 1) return 0;
    return 1;
}
/* a matmul whose result is symmetric: X X^T (B a transpose of the last two axes of A itself), or A A with A such a product */
static int mm_sym(const nt_node *t)
{
    const int R = t->rank;
    if (t->op != OP_MATMUL || t->shape[R - 2] != t->shape[R - 1]) return 0;
    const nt_node *a = t->in[0], *b = t->in[1];
    if (b->op == OP_PERMUTE && b->in[0] == a) {
        for (int d = 0; d < R - 2; d++)
            if (b->a[d] != d) return 0;
        return b->a[R - 2] == R - 1 && b->a[R - 1] == R - 2;
    }
    return a == b && mm_sym(a);
}

static void gemm_kernel(lw *L, nt_node *t, nt_node *z)
{
    kern *k = L->k;
    xpool *x = &k->p;
    k->kind = K_GEMM;
    const int gpu = L->p->backend == BK_GPU;
    int fold = 0;   /* a batched matmul whose B (A) is the same for every batch: one GEMM with the batch folded into m (n) */
    if (t->op == OP_MATMUL) {
        const int R = t->rank;
        k->dfma = (int)t->a[0];   /* (nt_matmul_f32) */
        /* the block-scaled GEMM (jit.h gmx): the site's choice (a[5]: NWC_W_E4M3 e4m3, NWC_W_DEF e2m1), or NWC_GEMM_MX=8|4 */
        const char *gx = getenv("NWC_GEMM_MX");
        if (gpu && !k->dfma && gx && *gx) {   /* (or one of prec.c's mixed choices: x y e f g, A's grid and B's) */
            static const char mc[] = "xyefg";
            static const int mg[] = {1 | 2 << 4, 2 | 1 << 4, 3 | 1 << 4, 1 | 3 << 4, 3 | 2 << 4};
            k->gmx = !strcmp(gx, "4") ? 2 : !strcmp(gx, "8") ? 1 : !strcmp(gx, "n") ? 3 : 0;
            if (strlen(gx) == 1 && strchr(mc, *gx)) k->gmx = 1, k->gfa = mg[strchr(mc, *gx) - mc] & 15, k->gfb = mg[strchr(mc, *gx) - mc] >> 4;
        }
        else if (gpu && !k->dfma && t->a[4] > 0) k->gmx = t->a[5] == NWC_W_E4M3 ? 1 : t->a[5] == NWC_W_DEF ? 2 : t->a[5] == NWC_W_NV4 ? 3 : 0;
        if (t->a[4] > 0) { int64_t par; k->grole = nwc_mm_role(t->a[4], &par); }
        if (k->gmx && t->a[6]) k->sqseed = (uint64_t)t->a[6];
        /* (nvfp4: the gradient operand - a data gradient's A, a weight gradient's B - rounded stochastically, emit.c gemm_sr;
           the mx kinds nearest whatever their seed) */
        if (k->gmx == 1 && !(gx && *gx) && t->a[1] > 0) k->gfa = (int)(t->a[1] & 15), k->gfb = (int)(t->a[1] >> 4 & 15);   /* (prec.c: a mixed choice) */
        k->gb = prodd(t->shape, 0, R - 2), k->gm = t->shape[R - 2], k->gn = t->shape[R - 1], k->gk = t->in[0]->shape[R - 1];
        const char *ef = getenv("NWC_NO_BFOLD");
        if (k->gb > 1 && !(ef && strcmp(ef, "0"))) {
            /* (not when the broadcast is stored, expanded (a GEMM site's operand under NWC_PREC): its index then has the
               batch, which the GEMM's staging, hoisting B along n and A along m, cannot take) */
            if (mm_bcast(t->in[1], R) && L->slot[t->in[1]->lix - 1] < 0) fold = 1, k->gm *= k->gb, k->gb = 1;
            else if (mm_bcast(t->in[0], R) && L->slot[t->in[0]->lix - 1] < 0) fold = 2, k->gn *= k->gb, k->gb = 1;
        }
        const char *es = getenv("NWC_GEMM_SYM");
        k->gsym = gpu && !fold && mm_sym(t) && !(es && !strcmp(es, "0"));
    } else {
        const int nd = t->cv[10], G = t->cv[9];
        const nt_node *W = t->op == OP_CONV_BWD_WEIGHT ? t : t->in[1];
        const nt_node *Y = t->op == OP_CONV ? t : t->op == OP_CONV_BWD_DATA ? t->in[0] : t->in[1];
        const nt_node *X = t->op == OP_CONV ? t->in[0] : t->op == OP_CONV_BWD_DATA ? t : t->in[0];
        const int64_t Cig = W->shape[1], Cog = W->shape[0] / G, KV = prodd(W->shape, 2, 2 + nd), N = X->shape[0];
        const int64_t OV = prodd(Y->shape, 2, 2 + nd), XV = prodd(X->shape, 2, 2 + nd);
        k->gb = G;
        if (t->op == OP_CONV) k->gm = Cog, k->gn = N * OV, k->gk = Cig * KV;
        else if (t->op == OP_CONV_BWD_DATA) k->gm = Cig, k->gn = N * XV, k->gk = Cog * KV;
        else k->gm = Cog, k->gn = Cig * KV, k->gk = N * OV;
    }
    k->p.vext[0] = k->gb, k->p.vext[1] = k->gm, k->p.vext[2] = k->gn, k->p.vext[3] = k->gk;
    const int vb = x_var(x, 0), vm = x_var(x, 1), vn = x_var(x, 2), vk = x_var(x, 3);
    int ia[NT_MAXDIM], ib[NT_MAXDIM], io[NT_MAXDIM];
    if (t->op == OP_MATMUL) {
        const int R = t->rank;
        const int64_t M = t->shape[R - 2], N = t->shape[R - 1];
        const int bi = fold == 1 ? x_bin(x, B_DIV, vm, x_ci(x, M)) : fold == 2 ? x_bin(x, B_DIV, vn, x_ci(x, N)) : vb;
        const int mi = fold == 1 ? x_bin(x, B_MOD, vm, x_ci(x, M)) : vm, ni = fold == 2 ? x_bin(x, B_MOD, vn, x_ci(x, N)) : vn;
        split(x, bi, t->shape, R - 2, io);
        for (int d = 0; d < R - 2; d++) ia[d] = ib[d] = io[d];
        ia[R - 2] = mi, ia[R - 1] = vk, ib[R - 2] = vk, ib[R - 1] = ni, io[R - 2] = mi, io[R - 1] = ni;
        if (z && L->gs && L->gs[z->lix - 1] > 0) {   /* (find_gsplits: z's columns v2 and v2 + N from the accumulator at v2) */
            int io2[NT_MAXDIM];
            memcpy(io2, io, sizeof io2);
            io2[R - 1] = x_bin(x, B_ADD, ni, x_ci(x, N));
            k->gsplit = N;
            k->ga = expr(L, t->in[0], ia, 0), k->gbx = expr(L, t->in[1], ib, 0), k->gout = flat_of(x, io, z), k->gout2 = flat_of(x, io2, z);
            k->epi = k->epi2 = x_load(x, k->out, x_ci(x, 0));
            L->epi = t, L->epi_load = L->epi_load2 = k->epi, L->epi_off = 0;
            k->oex = expr(L, z, io, 1), k->oex2 = expr(L, z, io2, 1);
            L->epi = nullptr;
            return;
        }
        if (z) {   /* (find_gpairs: B's columns interleaved, column n the original's n / 2 + (n % 2) H; z at v2, the half column) */
            const int64_t H = N / 2;
            k->gpair = H;
            ib[R - 1] = x_bin(x, B_ADD, x_bin(x, B_DIV, ni, x_ci(x, 2)), x_bin(x, B_MUL, x_bin(x, B_MOD, ni, x_ci(x, 2)), x_ci(x, H)));
            k->ga = expr(L, t->in[0], ia, 0), k->gbx = expr(L, t->in[1], ib, 0), k->gout = flat_of(x, io, z);
            k->epi = x_load(x, k->out, x_ci(x, 0)), k->epi2 = x_load(x, k->out, x_ci(x, 1));
            L->epi = t, L->epi_load = k->epi, L->epi_load2 = k->epi2, L->epi_off = 0;
            k->oex = expr(L, z, io, 1);
            L->epi = nullptr;
            return;
        }
        k->ga = expr(L, t->in[0], ia, 0), k->gbx = expr(L, t->in[1], ib, 0), k->gout = flat_of(x, io, t);
        return;
    }
    const int nd = t->cv[10];
    const nt_node *W = t->op == OP_CONV_BWD_WEIGHT ? t : t->in[1];
    const nt_node *Y = t->op == OP_CONV ? t : t->op == OP_CONV_BWD_DATA ? t->in[0] : t->in[1];
    const nt_node *X = t->op == OP_CONV ? t->in[0] : t->op == OP_CONV_BWD_DATA ? t : t->in[0];
    const int64_t Cig = W->shape[1], Cog = W->shape[0] / t->cv[9];
    int64_t ke[4] = {0}, oe[4] = {X->shape[0]}, xe[4] = {X->shape[0]};
    for (int i = 0; i < nd; i++) ke[1 + i] = W->shape[2 + i], oe[1 + i] = Y->shape[2 + i], xe[1 + i] = X->shape[2 + i];
    /* tap coordinates t[i], output position o[i], input position: o s - p + t d */
    int tc[4], oc[4], ok = x_ci(x, 1);
    int ix[NT_MAXDIM], iw[NT_MAXDIM], iy[NT_MAXDIM];
    if (t->op == OP_CONV || t->op == OP_CONV_BWD_WEIGHT) {
        /* conv: m co, n (img, o), k (ci, t); weight grad: m co, n (ci, t), k (img, o) */
        const int nidx = t->op == OP_CONV ? vn : vk, kidx = t->op == OP_CONV ? vk : vn;
        ke[0] = Cig;
        if (t->op == OP_CONV && gpu) ksplit_taps(x, kidx, ke, nd, tc);
        else split(x, kidx, ke, 1 + nd, tc);   /* tc[0] ci, tc[1..] taps */
        split(x, nidx, oe, 1 + nd, oc);   /* oc[0] image, oc[1..] output position */
        const int co = x_bin(x, B_ADD, x_bin(x, B_MUL, vb, x_ci(x, Cog)), vm);
        ix[0] = oc[0], ix[1] = x_bin(x, B_ADD, x_bin(x, B_MUL, vb, x_ci(x, Cig)), tc[0]);
        iw[0] = co, iw[1] = tc[0];
        iy[0] = oc[0], iy[1] = co;
        for (int i = 0; i < nd; i++) {
            const int pos = x_bin(x, B_ADD, x_bin(x, B_MUL, oc[1 + i], x_ci(x, t->cv[i])),
                                  x_bin(x, B_SUB, x_bin(x, B_MUL, tc[1 + i], x_ci(x, t->cv[6 + i])), x_ci(x, t->cv[3 + i])));
            ix[2 + i] = pos, iw[2 + i] = tc[1 + i], iy[2 + i] = oc[1 + i];
            ok = x_bin(x, B_AND, ok, x_bin(x, B_AND, x_bin(x, B_LT, x_ci(x, -1), pos), x_bin(x, B_LT, pos, x_ci(x, X->shape[2 + i]))));
        }
        const int xv = x_sel(x, ok, expr(L, t->in[0], ix, 0), x_cf(x, 0));
        if (t->op == OP_CONV) {
            k->ga = expr(L, t->in[1], iw, 0), k->gbx = xv, k->gout = flat_of(x, iy, t);
        } else {
            k->ga = expr(L, t->in[1], iy, 0), k->gbx = xv, k->gout = flat_of(x, iw, t);
        }
        return;
    }
    /* data gradient: m ci, n (img, i), k (co, t); g read at o = (i + p - t d) / s where that divides */
    ke[0] = Cog;
    if (gpu) ksplit_taps(x, vk, ke, nd, tc);
    else split(x, vk, ke, 1 + nd, tc);
    split(x, vn, xe, 1 + nd, oc);   /* oc: image, input position */
    const int co = x_bin(x, B_ADD, x_bin(x, B_MUL, vb, x_ci(x, Cog)), tc[0]);
    iy[0] = oc[0], iy[1] = co;
    iw[0] = co, iw[1] = vm;
    ix[0] = oc[0], ix[1] = x_bin(x, B_ADD, x_bin(x, B_MUL, vb, x_ci(x, Cig)), vm);
    for (int i = 0; i < nd; i++) {
        const int s = t->cv[i];
        const int tp = x_bin(x, B_SUB, x_bin(x, B_ADD, oc[1 + i], x_ci(x, t->cv[3 + i])), x_bin(x, B_MUL, tc[1 + i], x_ci(x, t->cv[6 + i])));
        const int o = x_bin(x, B_DIV, tp, x_ci(x, s));
        iy[2 + i] = o, iw[2 + i] = tc[1 + i], ix[2 + i] = oc[1 + i];
        ok = x_bin(x, B_AND, ok, x_bin(x, B_AND, x_bin(x, B_LT, x_ci(x, -1), tp), x_bin(x, B_LT, o, x_ci(x, Y->shape[2 + i]))));
        if (s > 1) ok = x_bin(x, B_AND, ok, x_bin(x, B_EQ, x_bin(x, B_MOD, tp, x_ci(x, s)), x_ci(x, 0)));
    }
    k->ga = expr(L, t->in[1], iw, 0);
    k->gbx = x_sel(x, ok, expr(L, t->in[0], iy, 0), x_cf(x, 0));
    k->gout = flat_of(x, ix, t);
}

/* a stored format's writer: a thread a block of channels at one position, the value evaluated for each (zero in the padding),
   then quantised (mxq.inc) */
static void qst_kernel(lw *L, nt_node *t)
{
    kern *k = L->k;
    xpool *x = &k->p;
    const jslot *q = &L->p->slot[k->out];
    const int r = t->rank;
    const int64_t C = t->shape[1], cl = q->cl, bw = nwc_slot_bw(q);
    k->kind = K_QST, k->rank = r, k->nred = 1, k->red[0] = bw;
    k->shape[0] = t->shape[0], k->shape[r - 1] = cl / bw;
    int64_t S = 1;
    for (int d = 2; d < r; d++) k->shape[d - 1] = t->shape[d], S *= t->shape[d];
    var_ext(k);
    int v[NT_MAXDIM + 1], idx[NT_MAXDIM];
    for (int d = 0; d <= r; d++) v[d] = x_var(x, d);
    const int ch = x_bin(x, B_ADD, x_bin(x, B_MUL, v[r - 1], x_ci(x, bw)), v[r]);
    idx[0] = v[0], idx[1] = cl > C ? x_bin(x, B_MIN, ch, x_ci(x, C - 1)) : ch;
    for (int d = 2; d < r; d++) idx[d] = v[d - 1];
    k->root = expr(L, t->in[0], idx, 0);
    if (cl > C) k->root = x_sel(x, x_bin(x, B_LT, ch, x_ci(x, C)), k->root, x_cf(x, 0));
    k->dc[0] = t->a[0], k->dc[1] = t->a[2], k->dc[2] = C, k->dc[3] = S;
}

/* an inference graph's conv operand stored bf16 (lower: NWC_INF_BF16): its writer is a QST kernel of the node's own value */
static void qst_self(lw *L, nt_node *t)
{
    kern *k = L->k;
    xpool *x = &k->p;
    const jslot *q = &L->p->slot[k->out];
    const int r = t->rank;
    const int64_t C = t->shape[1], cl = q->cl, bw = nwc_slot_bw(q);
    k->kind = K_QST, k->rank = r, k->nred = 1, k->red[0] = bw;
    k->shape[0] = t->shape[0], k->shape[r - 1] = cl / bw;
    int64_t S = 1;
    for (int d = 2; d < r; d++) k->shape[d - 1] = t->shape[d], S *= t->shape[d];
    var_ext(k);
    int v[NT_MAXDIM + 1], idx[NT_MAXDIM];
    for (int d = 0; d <= r; d++) v[d] = x_var(x, d);
    const int ch = x_bin(x, B_ADD, x_bin(x, B_MUL, v[r - 1], x_ci(x, bw)), v[r]);
    idx[0] = v[0], idx[1] = cl > C ? x_bin(x, B_MIN, ch, x_ci(x, C - 1)) : ch;
    for (int d = 2; d < r; d++) idx[d] = v[d - 1];
    k->root = expr(L, t, idx, 1);
    if (cl > C) k->root = x_sel(x, x_bin(x, B_LT, ch, x_ci(x, C)), k->root, x_cf(x, 0));
    k->dc[0] = NT_FMT_BF16, k->dc[1] = 0, k->dc[2] = C, k->dc[3] = S;
}

/* a QST kernel's channel sums (find_qsums) are deterministic: each tile of 32 positions stores its sums in a row of partials
   [tiles][C] (stg 32: its own row, added once into zeroes), and a kernel after it sums the rows in order into the SUM's
   buffer ([C], or [N][C] when the batch is kept: a batch entry's tiles are consecutive, its positions a multiple of 32).
   They were added atomically, so a bias gradient's low bits changed from run to run. NWC_QSUM_ATOMIC=1: as before */
static void qsum_partials(lw *L, int ki)
{
    const char *e = getenv("NWC_QSUM_ATOMIC");
    if (e && strcmp(e, "0")) return;
    jprog *p = L->p;
    const int ss = p->k[ki].sts[0];
    const int64_t nb = p->k[ki].shape[p->k[ki].rank - 1], PT = nwc_qst_tiles(&p->k[ki]) / nb, C = p->k[ki].dc[2], S = p->k[ki].dc[3];
    const int64_t Nn = p->k[ki].stg[0] ? p->k[ki].shape[0] : 1, PTn = Nn > 1 ? S / 32 : PT;
    if ((Nn > 1 && (S % 32 || PTn * Nn != PT)) || p->slot[ss].cl) return;
    const int ps = new_slot(p, NT_F32, PT * C);
    kern *q = &p->k[ki];
    q->sts[0] = ps, q->stg[0] = 32;
    for (int i = 0; i < q->p.n; i++)
        if (q->p.x[i].k == X_LOAD && q->p.x[i].a == ss) q->p.x[i].a = ps;
    kern *k = new_kern(L, ss);
    xpool *x = &k->p;
    k->kind = K_MAP, k->redop = R_SUM, k->rank = 2, k->nred = 1;
    k->shape[0] = Nn, k->shape[1] = C, k->red[0] = PTn;
    var_ext(k);
    const int n = x_var(x, 0), c = x_var(x, 1), t = x_var(x, 2);
    const int row = x_bin(x, B_ADD, x_bin(x, B_MUL, n, x_ci(x, PTn)), t);
    k->root = x_load(x, ps, x_bin(x, B_ADD, x_bin(x, B_MUL, row, x_ci(x, C)), c));
}

/* a depthwise weight gradient (dw_setup, emit.c emit_dw) is deterministic: each tile stores its taps' sums in a row of partials
   [tile][taps] (tiles batch entry, channel, then space), and a map after it sums a channel's rows in order (batch entries,
   then tiles). They were added atomically. NWC_DW_ATOMIC=1: as before */
int64_t nwc_cu_dw_tiles(const kern *k);
static void dw_partials(lw *L, int ki)
{
    const char *e = getenv("NWC_DW_ATOMIC");
    if (e && strcmp(e, "0")) return;
    jprog *p = L->p;
    const kern *d = &p->k[ki];
    const int64_t N = d->dc[1], C = d->dc[2], NT = nwc_cu_dw_tiles(d), NS = NT / (N * C), T = d->dc[10] * d->dc[11] * d->dc[12];
    const int out = d->out, ps = new_slot(p, NT_F32, NT * T);
    p->k[ki].wpart = ps + 1;
    x_load(&p->k[ki].p, ps, x_ci(&p->k[ki].p, 0));   /* (a parameter of the kernel) */
    kern *k = new_kern(L, out);
    xpool *x = &k->p;
    k->kind = K_MAP, k->redop = R_SUM, k->rank = 2, k->nred = 1;
    k->shape[0] = C, k->shape[1] = T, k->red[0] = N * NS;
    var_ext(k);
    const int c = x_var(x, 0), t = x_var(x, 1), r = x_var(x, 2);
    const int n = x_bin(x, B_DIV, r, x_ci(x, NS)), sp = x_bin(x, B_MOD, r, x_ci(x, NS));
    const int tile = x_bin(x, B_ADD, x_bin(x, B_MUL, x_bin(x, B_ADD, x_bin(x, B_MUL, n, x_ci(x, C)), c), x_ci(x, NS)), sp);
    k->root = x_load(x, ps, x_bin(x, B_ADD, x_bin(x, B_MUL, tile, x_ci(x, T)), t));
}

/* a direct conv weight gradient split over chunks of voxels (conv_cu.c plan) is deterministic: each chunk stores its sums in
   a row of partials [chunk][weights] (at most its default chunk count: a tuned variant with more is held to it), and a map
   after it sums the rows in order. They were added atomically into the output. NWC_WG_ATOMIC=1: as before */
static void conv_partials(lw *L, int ki)
{
    const char *e = getenv("NWC_WG_ATOMIC");
    jprog *p = L->p;
    const int out = p->k[ki].out;
    /* a z-chunked weight gradient (kern wzn, NWC_WGQ_ZCAP): its chunks' convs (ki, the first, to kl) share the partials, the
       first storing its rows and the later adding theirs (the rows past the first's zeroed: jit.c), one sum after the last. Each
       chunk had partials and a sum of its own: every sum stored the output over the last, and a later chunk added its rows into
       partials no kernel had written - garbage, NaN where the arena held NaN bit patterns: mega2 P1024's student, its weight
       gradients non-finite (jobs 1347 1353), wg_mx under NWC_POISON (job 1367) */
    if ((e && strcmp(e, "0")) || p->slot[out].cl || p->slot[out].dt != NT_F32 || p->k[ki].wpart || (p->k[ki].wzn > 1 && p->k[ki].wzs)) return;
    int kl = ki;
    int64_t ch = nwc_conv_chunks(&p->k[ki]);
    const int64_t W = p->slot[out].numel;
    if (p->k[ki].wzn > 1)
        for (int j = ki + 1, s = 1; j < p->nk && s < p->k[ki].wzn; j++)
            if (p->k[j].kind == K_CONV && p->k[j].out == out && p->k[j].wzn == p->k[ki].wzn && p->k[j].wzs == s) {
                const int64_t c = nwc_conv_chunks(&p->k[j]);
                ch = c > ch ? c : ch, kl = j, s++;
            }
    if (ch <= 1) return;
    const int ps = new_slot(p, NT_F32, ch * W);
    for (int j = ki; j <= kl; j++)
        if (j == ki || (p->k[j].kind == K_CONV && p->k[j].out == out && p->k[j].wzn > 1)) {
            p->k[j].wpart = ps + 1, p->k[j].wpartn = (int)ch;
            x_load(&p->k[j].p, ps, x_ci(&p->k[j].p, 0));   /* (a parameter of the kernel) */
        }
    kern *k = new_kern(L, out);
    xpool *x = &k->p;
    k->kind = K_MAP, k->redop = R_SUM, k->rank = 1, k->nred = 1;
    k->shape[0] = W, k->red[0] = ch;
    var_ext(k);
    const int i = x_var(x, 0), r = x_var(x, 1);
    k->root = x_load(x, ps, x_bin(x, B_ADD, x_bin(x, B_MUL, r, x_ci(x, W)), i));
    ki = kl;
    if (ki + 2 < p->nk) {   /* right after the conv (a strided one's gather into W reads its output next) */
        const kern s = *k;
        memmove(&p->k[ki + 2], &p->k[ki + 1], (size_t)(p->nk - 2 - ki) * sizeof *p->k);
        p->k[ki + 1] = s, L->k = &p->k[ki + 1];
    }
}

/* attention: the operands' expressions at (batch entry, row, column); the batch entry split over the leading axes */
static void attn_kernel(lw *L, nt_node *t)
{
    kern *k = L->k;
    xpool *x = &k->p;
    const int bwd = t->op == OP_ATTN_BWD;
    nt_node *f = bwd ? t->in[3] : t;
    const int r = f->rank;
    const int64_t Sq = f->shape[r - 2], D = f->in[0]->shape[r - 1], Sk = f->in[1]->shape[r - 2], Dv = f->in[2]->shape[r - 1];
    const int64_t B = prodd(f->shape, 0, r - 2);
    k->kind = K_ATTN, k->rank = 1;
    k->shape[0] = bwd ? B * (Sq + Sk) : B * Sq;
    /* the fp8 forward: NWC_ATTN_FP8=1, or by default under NWC_ACT=fp8 (NWC_ATTN_FP8=0: bf16) */
    const char *a8 = getenv("NWC_ATTN_FP8");
    const char *act = getenv("NWC_ACT");
    const char *b8 = getenv("NWC_ATTN_FP8_BWD");   /* (the backward's dV and dP products in e4m3: NWC_ATTN_FP8_BWD=1; 2: dK and dQ too) */
    const int f8 = bwd ? (b8 && !strcmp(b8, "1") ? 2 : b8 && !strcmp(b8, "2") ? 3 : 0) : a8 && *a8 ? 2 * !strcmp(a8, "1") : nwc_prec_on() ? f->a[4] > 0 && f->a[5] == 1 : act && !strcmp(act, "fp8");   /* (NWC_PREC: the site's choice, prec.c) */
    const int64_t dc[9] = {B, Sq, Sk, D, Dv, f->a[0], f->a[1], bwd, f8};
    memcpy(k->dc, dc, sizeof dc);
    const int64_t ext[5] = {B, Sq, Sk, D, Dv};
    int v[5], bi[NT_MAXDIM], ix[NT_MAXDIM];
    for (int d = 0; d < 5; d++) k->p.vext[d] = ext[d], v[d] = x_var(x, d);
    split(x, v[0], f->shape, r - 2, bi);
    memcpy(ix, bi, sizeof ix);
#define AT(n, node, a, b) (ix[r - 2] = (a), ix[r - 1] = (b), k->at[n] = expr(L, (node), ix, 0))
    for (int i = 0; i < 8; i++) k->at[i] = -1;
    AT(0, f->in[0], v[1], v[3]);
    AT(1, f->in[1], v[2], v[3]);
    AT(2, f->in[2], v[2], v[4]);
    if (f->a[2]) AT(3, f->in[3], v[1], v[2]);
    if (bwd) {
        if (t->a[3]) {   /* (o and the log-sum-exp from the bf16 copy: graph.c nwc_attention) */
            nt_node *sv = t->in[t->a[3] - 1];
            AT(4, sv, v[1], v[4]);
            ix[r - 2] = v[1], ix[r - 1] = x_ci(x, Dv);
            const int hi = expr(L, sv, ix, 0);
            ix[r - 2] = v[1], ix[r - 1] = x_ci(x, Dv + 1);
            k->at[5] = x_bin(x, B_ADD, hi, expr(L, sv, ix, 0));
        } else {
            AT(4, f, v[1], v[4]);
            AT(5, f, v[1], x_ci(x, Dv));
        }
        AT(6, t->in[4], v[1], v[4]);
        if (t->a[6]) AT(7, t->in[t->a[6] - 1], v[1], x_ci(x, 0));
    }
#undef AT
}

/* a depthwise conv (one input and one output channel a group: MedNeXt's) is a map over its taps, not a batch of 1-row GEMMs
   (gemm 1 x DHW x 27 b C ran 35-226x its floor); NWC_DW_GEMM=1 keeps the GEMM */
static int conv_depthwise(const nt_node *t)
{
    const char *e = getenv("NWC_DW_GEMM");
    if (t->op < OP_CONV || t->cv[9] < 2 || (e && strcmp(e, "0"))) return 0;
    const nt_node *W = t->op == OP_CONV_BWD_WEIGHT ? t : t->in[1];
    return W->shape[1] == 1 && W->shape[0] == t->cv[9];
}

/* GPU: a depthwise conv's forward or data gradient (stride 1, same size) as a tiled stencil (emit.c emit_dw) instead of a
   map over the taps (ran 7-16x its floor in MedNeXt); its weight gradient (3^3 taps at most) as the same tiles, each adding
   its taps' sums into the output (a block reduction over the voxels re-read the input for every tap: 10-18x its floor).
   NWC_NO_DW=1 keeps the maps */
static void dw_setup(lw *L, nt_node *t)
{
    const char *e = getenv("NWC_NO_DW");
    if (L->p->backend != BK_GPU || (e && strcmp(e, "0")) || !conv_depthwise(t) || t->cv[10] != 3 || L->p->slot[L->k->out].cl) return;
    const int bd = t->op == OP_CONV_BWD_DATA, wg = t->op == OP_CONV_BWD_WEIGHT;
    nt_node *X = t->in[0], *W = wg ? t : t->in[1], *Y = wg ? t->in[1] : t;
    for (int i = 0; i < 3; i++)
        if (t->cv[i] != 1 || t->cv[6 + i] != 1 || W->shape[2 + i] > (wg ? 3 : 7) || X->shape[2 + i] != Y->shape[2 + i]) return;
    kern *k = L->k;
    xpool *x = &k->p;
    k->dw = wg ? 2 : 1;
    k->dc[1] = Y->shape[0], k->dc[2] = Y->shape[1];
    for (int i = 0; i < 3; i++)
        k->dc[7 + i] = Y->shape[2 + i], k->dc[10 + i] = W->shape[2 + i], k->dc[13 + i] = bd ? W->shape[2 + i] - 1 - t->cv[3 + i] : t->cv[3 + i];
    int v[5], iw[5];
    for (int d = 0; d < 5; d++) v[d] = x_var(x, d);
    if (wg) {   /* x and the output gradient at (n, c, z, y, x): the map's variables 5, 0, 6..8 (their extents) */
        const int u[5] = {x_var(x, 5), v[0], x_var(x, 6), x_var(x, 7), x_var(x, 8)};
        k->ga = expr(L, X, u, 0), k->gbx = expr(L, t->in[1], u, 0);
        return;
    }
    k->ga = expr(L, X, v, 0);
    iw[0] = v[1], iw[1] = x_ci(x, 0);
    for (int i = 0; i < 3; i++) {
        const int tv = x_var(x, 6 + i);
        iw[2 + i] = bd ? x_bin(x, B_SUB, x_ci(x, W->shape[2 + i] - 1), tv) : tv;
    }
    k->gbx = expr(L, W, iw, 0);
}

/* a matmul of tiny matrices (both sides 16 or less, or k 8 or less: hecate96's 2 x 4 x 2 a batch of 65536 ran 300x its floor in
   64-row GEMM tiles): a map, a thread an output; NWC_TINY_GEMM=1 keeps the GEMM */
static int mm_tiny(const nt_node *t)
{
    const char *e = getenv("NWC_TINY_GEMM");
    if (t->op != OP_MATMUL || (e && strcmp(e, "0"))) return 0;
    const int64_t M = t->shape[t->rank - 2], N = t->shape[t->rank - 1], K = t->in[0]->shape[t->rank - 1];
    return (M <= 16 && N <= 16 && (K <= 256 || nwc_numel(t) <= 4096)) || K <= 8;   /* (a long k over many outputs: the GEMM) */
}

/* a 1x1 conv's weight gradient to one output channel and at most 256 weights (papyrus' 16 -> 1 head): a reduction over the
   voxels, a block all its outputs (emit.c nwc_cu_chred), as fast as the GEMM and in f32. To more output channels the GEMM:
   measured on an RTX 5060 Ti at 96^3 and 192^3, 2 - 4 interleaved rounds, the reduction is far behind where its chop body does
   not fit (at 192^3 32 -> 5 145.6 ms against 2.6, 16 -> 12 82.5 against 3.9, 32 -> 3 85.1 against 2.4) and little ahead where
   it does (16 -> 16 3.2 against 4.4, 8 -> 8 1.2 against 2.3 there, .46 against .59 and .23 against .33 at 96^3; 8 -> 32 there
   .53 against .72, but 4.0 against 2.7 at 192^3).
   NWC_TINY_GEMM=1: always the GEMM; 0: the reduction to any number of outputs */
static int wg_tiny(const nt_node *t)
{
    const char *e = getenv("NWC_TINY_GEMM");
    if (t->op != OP_CONV_BWD_WEIGHT || (e && strcmp(e, "0")) || nwc_numel(t) > 256 || (t->shape[0] > 1 && !e)) return 0;
    for (int d = 2; d < t->rank; d++)
        if (t->shape[d] != 1) return 0;
    return 1;
}

static void build_kernel(lw *L, nt_node *t, int out)
{
    jprog *p = L->p;
    p->k = realloc(p->k, (size_t)(p->nk + 1) * sizeof *p->k);
    if (!p->k) nwc_fail("out of memory");
    kern *k = L->k = &p->k[p->nk++];
    memset(k, 0, sizeof *k);
    k->out = out, k->p.prog = p, k->aux = -1;
    L->qcur = t->lix;
    xpool *x = &k->p;
    int v[2 * NT_MAXDIM + 4];
    if (L->m2_of[t->lix - 1] >= 0) {
        m2_kernel(L, t, t->lix - 1);
        return;
    }
    if (L->bfm && L->bfm[t->lix - 1]) {   /* (NWC_INF_BF16) */
        qst_self(L, t);
        return;
    }
    if (L->gp && L->gp[t->lix - 1] > 0) {   /* a GEMM's paired epilogue computes it (find_gpairs) */
        gemm_kernel(L, L->g.list[L->gp[t->lix - 1] - 1], t);
        return;
    }
    if (L->gs && L->gs[t->lix - 1] > 0) {   /* a GEMM's epilogue computes it, two columns an output (find_gsplits) */
        gemm_kernel(L, L->g.list[L->gs[t->lix - 1] - 1], t);
        return;
    }
    if (L->ep[t->lix - 1] > 0) {   /* the conv's epilogue computes it (find_epis) */
        dconv_kernel(L, L->g.list[L->ep[t->lix - 1] - 1], t);
        return;
    }
    switch (t->op) {
    case OP_SUM: case OP_AMAX: {
        k->kind = K_MAP, k->redop = t->op == OP_SUM ? R_SUM : R_MAX, k->rank = t->rank;
        memcpy(k->shape, t->shape, sizeof k->shape);
        for (int d = 0; d < t->rank; d++)
            if (t->a[0] >> d & 1) k->red[k->nred++] = t->in[0]->shape[d];
        var_ext(k);
        int j[NT_MAXDIM], r = 0;
        for (int d = 0; d < t->rank; d++) j[d] = t->a[0] >> d & 1 ? x_var(x, t->rank + r++) : x_var(x, d);
        k->root = expr(L, t->in[0], j, 0);
        if (p->backend == BK_GPU) k->rperm = red_perm(p, k);
        if (p->backend == BK_GPU && !k->rperm) cl_fast(p, k);
        break;
    }
    case OP_MATMUL: case OP_CONV: case OP_CONV_BWD_DATA: case OP_CONV_BWD_WEIGHT:
        if (dconv_ok(L, t)) {
            dconv_kernel(L, t, t);
            break;
        }
        if (t->dt == NT_F32 && !getenv("NWC_NO_GEMM") && !conv_depthwise(t) && !mm_tiny(t) && !(p->backend == BK_GPU && wg_tiny(t))) {
            gemm_kernel(L, t, nullptr);
            break;
        }
        if (t->op != OP_MATMUL) {
            k->kind = K_MAP;
            conv_kernel(L, t);
            dw_setup(L, t);
            break;
        }
        {
        const int R = t->rank;
        k->kind = K_MAP, k->redop = R_SUM, k->rank = R, k->nred = 1;
        memcpy(k->shape, t->shape, sizeof k->shape);
        k->red[0] = t->in[0]->shape[R - 1];
        var_ext(k);
        int ia[NT_MAXDIM], ib[NT_MAXDIM];
        for (int d = 0; d < R - 2; d++) ia[d] = ib[d] = x_var(x, d);
        ia[R - 2] = x_var(x, R - 2), ia[R - 1] = x_var(x, R), ib[R - 2] = x_var(x, R), ib[R - 1] = x_var(x, R - 1);
        k->root = x_bin(x, B_MUL, expr(L, t->in[0], ia, 0), expr(L, t->in[1], ib, 0));
        break;
        }
    case OP_ATTN: case OP_ATTN_BWD: attn_kernel(L, t); break;
    case OP_SCATTER_ADD: {
        nt_node *idx = t->in[0];
        k->kind = K_SCATTER, k->rank = idx->rank;
        memcpy(k->shape, idx->shape, sizeof k->shape);
        var_ext(k);
        for (int d = 0; d < k->rank; d++) v[d] = x_var(x, d);
        k->aux = expr(L, idx, v, 0);
        k->root = expr(L, t->in[1], v, 0);
        break;
    }
    case OP_QUANT:
        if (is_qst(t) && L->fq[t->lix - 1]) {   /* the conv's epilogue stores it */
            dconv_kernel(L, L->fqx[t->lix - 1] ? L->g.list[L->fqx[t->lix - 1] - 1] : t->in[0], t);
            break;
        }
        if (is_qst(t)) {
            qst_kernel(L, t);
            if (L->qsum[t->lix - 1] >= 0) {   /* (find_qsums) */
                const int ss = L->slot[L->qsum[t->lix - 1]];
                x_load(&k->p, ss, x_ci(&k->p, 0));   /* (a parameter of the kernel) */
                k->nst = 1, k->sts[0] = ss, k->stg[0] = L->g.list[L->qsum[t->lix - 1]]->a[0] & 1 ? 0 : k->dc[3];   /* (per batch entry: its positions) */
            }
            break;
        }
        if (t->a[0] == NT_FMT_MX4) {
            k->kind = K_MX4, k->rank = t->rank;
            memcpy(k->shape, t->shape, sizeof k->shape);
            k->aux = L->slot[t->in[0]->lix - 1];
            break;
        }
        [[fallthrough]];
    default:
        k->kind = K_MAP, k->rank = t->rank;
        memcpy(k->shape, t->shape, sizeof k->shape);
        if (p->slot[out].cl) {   /* channels-last: the domain [N][D][H][W][C padded], the padding zeroes */
            const int64_t cp = p->slot[out].cl, C = t->shape[1];
            k->shape[1] = t->shape[2], k->shape[2] = t->shape[3], k->shape[3] = t->shape[4], k->shape[4] = cp;
            var_ext(k);
            for (int d = 0; d < 5; d++) v[d] = x_var(x, d);
            int idx[5] = {v[0], cp > C ? x_bin(x, B_MIN, v[4], x_ci(x, C - 1)) : v[4], v[1], v[2], v[3]};
            k->root = expr(L, t, idx, 1);
            if (cp > C) k->root = x_sel(x, x_bin(x, B_LT, v[4], x_ci(x, C)), k->root, zero_of(x, t));
            /* threads step along the channels, so the stores coalesce; an expression reading row-major buffers of the output's
               size at several places (an upsample's neighbours) has its threads step along x instead, so those loads do */
            int rm = 0;
            for (int i = 0; i < x->n; i++)
                if (x->x[i].k == X_LOAD && !p->slot[x->x[i].a].cl && p->slot[x->x[i].a].numel * 16 >= p->slot[out].numel) rm++;
            if (rm >= 8 && k->shape[3] >= 16) k->fast = 3 + 1;
            break;
        }
        var_ext(k);
        for (int d = 0; d < k->rank; d++) v[d] = x_var(x, d);
        k->root = expr(L, t, v, 1);
        break;
    }
    if (t->op == OP_ALLREDUCE) k->ar = (int)t->a[0];
}

int nwc_kslots(const jprog *p, const kern *k, int *s);
int nwc_conv_bf(const kern *k);
/* The arena: temporaries, and on the GPU the inputs too, each 256-byte aligned. Two buffers share bytes when their lives do not
   overlap: a buffer lives from the first kernel that touches it to the last (an input from the start of the step, a root to its
   end, after the kernels, where the outputs are copied and the assignments made); the kernels run in order, one at a time on
   one stream. Placed largest first at the lowest offset clear of the placed buffers it overlaps in time (NWC_ARENA_FLAT=1:
   every buffer its own bytes, as before). A training step's arena was the sum of all its temporaries: 64^3 x 2 through a
   102M-parameter ResEnc U-Net took tens of GB. */
typedef struct { size_t off, sz; int a, b; } abuf;
static int by_off(const void *x, const void *y)
{
    const abuf *a = *(abuf *const *)x, *b = *(abuf *const *)y;
    return (a->off > b->off) - (a->off < b->off);
}
static size_t pack_arena(jprog *p, int backend)
{
    const int ns = p->nslot, nk = p->nk;
    abuf *bf = calloc((size_t)ns, sizeof *bf);
    int *use = calloc((size_t)ns, sizeof *use), *ord = malloc((size_t)ns * sizeof *ord), n = 0;
    for (int s = 0; s < ns; s++) bf[s].a = nk + 1, bf[s].b = -2;
    for (int i = 0; i < nk; i++) {
        int sl[256];
        const int m = nwc_kslots(p, &p->k[i], sl);
        for (int j = 0; j < m; j++) {
            if (bf[sl[j]].a > i) bf[sl[j]].a = i;
            if (bf[sl[j]].b < i) bf[sl[j]].b = i;
        }
        for (int j = 0; j < p->k[i].nst; j++) {
            const int t = p->k[i].sts[j];
            if (bf[t].a > i) bf[t].a = i;
            if (bf[t].b < i) bf[t].b = i;
        }
    }
    for (int r = 0; r < p->nroot; r++)
        if (p->root[r].slot >= 0) bf[p->root[r].slot].b = nk;
    const int flat = getenv("NWC_ARENA_FLAT") && strcmp(getenv("NWC_ARENA_FLAT"), "0");
    for (int s = 0; s < ns; s++) {
        jslot *q = &p->slot[s];
        if (q->kind == SB_TEMP || (q->kind == SB_INPUT && backend == BK_GPU)) {
            use[s] = 1, ord[n++] = s;
            bf[s].sz = (nwc_slot_bytes(q) + 255) & ~(size_t)255;
            if (q->kind == SB_INPUT || bf[s].b < bf[s].a || flat) bf[s].a = -1, bf[s].b = nk;   /* (untouched: kept apart) */
        }
    }
    for (int i = 1; i < n; i++)   /* largest first (insertion sort on the few thousand buffers) */
        for (int j = i; j > 0 && bf[ord[j]].sz > bf[ord[j - 1]].sz; j--) { const int t = ord[j]; ord[j] = ord[j - 1], ord[j - 1] = t; }
    abuf **c = malloc((size_t)(n ? n : 1) * sizeof *c);
    size_t top = 0;
    for (int i = 0; i < n; i++) {
        abuf *x = &bf[ord[i]];
        int nc = 0;
        for (int j = 0; j < i; j++) {
            abuf *y = &bf[ord[j]];
            if (y->a <= x->b && x->a <= y->b) c[nc++] = y;
        }
        qsort(c, (size_t)nc, sizeof *c, by_off);
        size_t at = 0;
        for (int j = 0; j < nc; j++) {
            if (c[j]->off >= at + x->sz) break;
            if (c[j]->off + c[j]->sz > at) at = c[j]->off + c[j]->sz;
        }
        x->off = at;
        if (at + x->sz > top) top = at + x->sz;
        p->slot[ord[i]].off = at;
    }
    if (getenv("NWC_ARENA_VERBOSE")) {
        size_t sum = 0;
        for (int i = 0; i < n; i++) sum += bf[ord[i]].sz;
        fprintf(stderr, "nwc arena: %d kernels, %d buffers, %.1f MB (%.1f MB unshared)\n", nk, n, top / 1e6, sum / 1e6);
    }
    free(c), free(bf), free(use), free(ord);
    return top;
}
/* NWC_PROFILE's roofline: the DRAM bytes and multiply-adds of a kernel, from its shapes */
static void roofline(jprog *p)
{
    for (int i = 0; i < p->nk; i++) {
        kern *k = &p->k[i];
        int sl[256];
        const int ns = nwc_kslots(p, k, sl);
        double b = 0;
        for (int s = 0; s < ns; s++) b += (double)nwc_slot_bytes(&p->slot[sl[s]]);
        k->rbytes = b;
        if (k->kind == K_GEMM) k->rmacs = (double)k->gb * (double)k->gm * (double)k->gn * (double)k->gk;
        else if (k->kind == K_ATTN)   /* q k^T and p v (backward: those again and dP, dQ, dK, dV) */
            k->rmacs = (double)k->dc[0] * (double)k->dc[1] * (double)k->dc[2] * (double)(k->dc[3] + k->dc[4]) * (k->dc[7] ? 2.5 : 1) *
                       (k->dc[5] ? 0.5 : 1);
        else if (k->kind == K_CONV) {   /* N * Ci * Co * output voxels * taps */
            k->rmacs = (double)k->dc[1] * (double)k->dc[2] * (double)k->dc[3];
            for (int d = 0; d < 3; d++) k->rmacs *= (double)k->dc[7 + d] * (double)k->dc[10 + d];
            if (k->tmacs > 0) k->rmacs = k->tmacs;
            if (k->wzn > 1) k->rmacs /= (double)k->wzn;   /* (a wgq z-chunk's share: NWC_WGQ_ZCAP's chunks each counted the whole conv) */
            k->rbf = nwc_conv_bf(k);
        }
    }
}

/* ---- recompute instead of store ----
   An elementwise node with several users and nothing else asking for its buffer (mat 2) is recomputed in each user instead
   when what it reads, through nodes without buffers, is at most its own size of large buffers (plus small ones: a norm's
   statistics and affine, biases) in a small expression, and nothing above it reads it at shifted places (a slice or a
   gather: a pool or a stencil would evaluate it many times an element). A group norm's apply and activation are then
   evaluated in the next conv's staging (its forward and weight gradient) and in the backward maps, never stored: the
   conv prologue of a hand-written trainer. Decided producers first, so a node's region below is final. NWC_NO_RECOMP=1,
   schedule SC_STORE: every such node stored. */
/* (bigs: the same with operands under 1/rc_small() of the node's size small, a row statistic of 32 or more values broadcast
   back over its row: taken where no conv reads the node, rc_noconv) */
typedef struct { const int *mat; const char *pure; int *seen, mark, nodes; int64_t big, bigs, lim, cap; } rcw;
static int64_t rc_small(void)   /* (NWC_RC_SMALL=n, default 32; 64: none beyond big's) */
{
    static int64_t n = 0;
    if (!n) n = getenv("NWC_RC_SMALL") && atoi(getenv("NWC_RC_SMALL")) > 0 ? atoi(getenv("NWC_RC_SMALL")) : 32;
    return n;
}
static void rc_below(rcw *w, const nt_node *a)
{
    const int i = a->lix - 1;
    if (w->seen[i] == w->mark) return;
    w->seen[i] = w->mark;
    if (w->pure[i] || a->op == OP_CONST) return;
    /* (a slice of a buffer reads the slice's bytes, not the buffer's: a SwiGLU's gate, half of the fc1 output, made its sigmoid
       and silu look twice as costly to recompute as to store - winding's backbone at 192^3 stored both, 3.8 GB) */
    if (a->op == OP_SLICE && !w->mat[i] && (is_leaf(a->in[0]) || w->mat[a->in[0]->lix - 1])) {
        if (nwc_numel(a) * 64 > w->lim) w->big += nwc_numel(a);
        if (nwc_numel(a) * rc_small() > w->lim) w->bigs += nwc_numel(a);
        w->nodes++;
        return;
    }
    if (is_leaf(a) || w->mat[i]) {
        const int64_t m = w->cap && w->cap < nwc_numel(a) ? w->cap : nwc_numel(a);
        if (nwc_numel(a) * 64 > w->lim) w->big += m;
        if (nwc_numel(a) * rc_small() > w->lim) w->bigs += m;
        return;
    }
    w->nodes++;
    /* (a slice over an expression - fc1's bias add, computed in its GEMM's epilogue, between the slice and the buffer - reads at
       most the slice's elements of each buffer below: dinovol's SwiGLU gate stored its sigmoid and silu, f32, 764 MB a block. NWC_RC_SLICECAP=0: not) */
    const int64_t cap = w->cap;
    static int on = -1;   /* (NWC_RC_SLICECAP=0: counted whole, as before) */
    if (on < 0) on = !(getenv("NWC_RC_SLICECAP") && !strcmp(getenv("NWC_RC_SLICECAP"), "0"));
    if (on && a->op == OP_SLICE && (!w->cap || nwc_numel(a) < w->cap)) w->cap = nwc_numel(a);
    for (int k = 0; k < a->nin; k++) rc_below(w, a->in[k]);
    w->cap = cap;
}
/* a user above t (through nodes that may go without a buffer) reads it shifted: 1. A slice reads each element once: up to two
   slices on the way (*ns) are taken (a SwiGLU's two halves of fc1's biased output: the bias add recomputed in the map that reads
   both, not stored - 382 MB written and read back a block, winding's 10 blocks 1.7 ms each on an RTX 5060 Ti), more (a stencil
   written as shifted slices) are not. A slice of under an eighth of t is not counted: a reflect pad's edges (concat of a 1-voxel
   slice, x, a 1-voxel slice, a spatial axis at a time) recompute a few voxels, and counting them kept DINOVOL's LayerNormNd
   centring stored under the reflect-padded conv that follows. NWC_RECOMP_SLICE=0: no slice; 2: every slice counted */
static int rc_slices(void)
{
    const char *e = getenv("NWC_RECOMP_SLICE");
    return e ? atoi(e) : 1;
}
/* (each node above visited once, however many paths lead to it: a gradient's mul, mul, sub and mul of a sigmoid meet in one product, and
   the slices of that one are read once each. Before, paths were counted, 16 nodes up at most, and a longer one was taken for a shifted
   read: a training graph's x - mean, sigmoid and scaled value under its group norm's gradient were each stored beside x.
   NWC_RECOMP_DEEP=0: that) */
static int rc_deep(void)
{
    const char *e = getenv("NWC_RECOMP_DEEP");
    return !(e && !strcmp(e, "0"));
}
static int rc_above(const lw *L, const int *uo, const int *ul, const int *mat, const nt_node *t, int depth, int *ns, int *seen, int mark)
{
    const int i = t->lix - 1;
    if (seen ? depth > 400 : depth > 16) return 1;
    if (seen && seen[i] == mark) return 0;
    if (seen) seen[i] = mark;
    /* (slices of t that tile it without overlap - RoPE's two halves of a head, x1 and x2 - read each element once between them:
       one slice. NWC_RECOMP_TILE=0: each counted) */
    static int tl = -1;
    if (tl < 0) tl = !(getenv("NWC_RECOMP_TILE") && !strcmp(getenv("NWC_RECOMP_TILE"), "0"));
    int tiled = tl, nsl = 0;
    for (int e = uo[i]; e < uo[i + 1] && tiled; e++) {
        const nt_node *u = L->g.list[ul[e]];
        if (u->op != OP_SLICE) continue;
        nsl++;
        for (int f = uo[i]; f < e && tiled; f++) {
            const nt_node *v = L->g.list[ul[f]];
            if (v->op != OP_SLICE) continue;
            int apart = 0;
            for (int d = 0; d < t->rank; d++) apart |= u->b[d] <= v->a[d] || v->b[d] <= u->a[d];
            tiled = apart;
        }
    }
    int took = 0;
    for (int e = uo[i]; e < uo[i + 1]; e++) {
        const nt_node *u = L->g.list[ul[e]];
        if (u->op == OP_GATHER && u->in[0] == t) return 1;
        if (u->op == OP_SLICE && (rc_slices() == 2 || nwc_numel(u) * 8 > nwc_numel(t)) && !(tiled && nsl > 1 && took++) && (!rc_slices() || ++*ns > 2)) return 1;
        if (mat[ul[e]] != 1 && !is_kernel_op(u) && rc_above(L, uo, ul, mat, u, depth + 1, ns, seen, mark)) return 1;
    }
    return 0;
}
static int same_shape(const nt_node *a, const nt_node *b);
static int map_node(const nt_node *t);
/* no conv, GEMM or stored format (a staged rounding a conv evaluates) reads t through nodes without buffers of their own (a
   conv staging evaluates it several times an element) */
static int rc_noconv(const lw *L, const int *uo, const int *ul, const int *mat, const nt_node *t, int depth)
{
    const int i = t->lix - 1;
    if (depth > 16) return 0;
    for (int e = uo[i]; e < uo[i + 1]; e++) {
        const nt_node *u = L->g.list[ul[e]];
        if (u->op == OP_MATMUL || u->op == OP_QUANT || (u->op >= OP_CONV && u->op != OP_ATTN)) return 0;
        if (mat[ul[e]] != 1 && !is_kernel_op(u) && !rc_noconv(L, uo, ul, mat, u, depth + 1)) return 0;
    }
    return 1;
}

static int rc_cost(void)
{
    static int on = -1;
    if (on < 0) on = !(getenv("NWC_RECOMP_COST") && !strcmp(getenv("NWC_RECOMP_COST"), "0"));
    return on;
}
/* (the most users the short rule takes: NWC_RECOMP_SHORT=n, 0 off; default 8: a channel LayerNorm's centring x - mean with its
   gradient's readers has 6, each reading x and the mean instead of the centred value - the same bytes, the write saved) */
static int rc_short(void) { return getenv("NWC_RECOMP_SHORT") ? atoi(getenv("NWC_RECOMP_SHORT")) : 8; }
static int rc_dry(void)
{
    const char *e = getenv("NWC_RECOMP_DRY");
    return !(e && !strcmp(e, "0"));
}
/* what t's readers' kernels read anyway: a node over several large operands, most of which its readers read beside it (a gradient times
   an activation's slope, a function of the conv's output x: the norm's sums and gradient after it read x too), costs less computed in
   each of them than written and read back. The readers: the nearest stored or kernel nodes above; sums of one shape over the same axes are
   one kernel (hfuse). Counted in elements: stored, t's operands read once, t written and read by each kernel; else each kernel reads the operands it does
   not read already. Not where a conv or a GEMM evaluates t. NWC_RECOMP_SHARE=0: off */
enum { RS_ROOTS = 16, RS_BIGS = 24 };
typedef struct { int id[RS_BIGS], n, over; } rcset;
static int rc_share(void)
{
    const char *e = getenv("NWC_RECOMP_SHARE");
    return !(e && !strcmp(e, "0"));
}
static void rcs_add(rcset *s, int id)
{
    for (int k = 0; k < s->n; k++)
        if (s->id[k] == id) return;
    if (s->n == RS_BIGS) s->over = 1;
    else s->id[s->n++] = id;
}
/* the large buffers read below a, not through node `skip` */
static void rcs_below(const lw *L, const int *mat, const char *pure, const nt_node *a, int skip, int64_t lim, int *seen, int mark, rcset *s)
{
    const int i = a->lix - 1;
    if (i == skip || seen[i] == mark) return;
    seen[i] = mark;
    if (pure[i] || a->op == OP_CONST) return;
    if (is_leaf(a) || mat[i]) {
        if (nwc_numel(a) * 64 > lim) rcs_add(s, i);
        return;
    }
    for (int k = 0; k < a->nin; k++) rcs_below(L, mat, pure, a->in[k], skip, lim, seen, mark, s);
}
static int rcs_roots(const lw *L, const int *uo, const int *ul, const int *mat, int i, int *seen, int mark, int *root, int n)
{
    for (int e = uo[i]; e < uo[i + 1] && n >= 0; e++) {
        const int j = ul[e];
        const nt_node *u = L->g.list[j];
        if (seen[j] == mark) continue;
        seen[j] = mark;
        if (is_kernel_op(u) && u->op != OP_SUM && !(u->op == OP_QUANT && mat[j])) return -1;
        if (!mat[j] && !is_kernel_op(u)) n = rcs_roots(L, uo, ul, mat, j, seen, mark, root, n);
        else if (n == RS_ROOTS) return -1;
        else root[n++] = j;
    }
    return n;
}
static int rc_shared(const lw *L, const int *uo, const int *ul, const int *mat, const char *pure, const nt_node *t, int64_t lim, int *seen, int *mark)
{
    const nt_node *const *g = (const nt_node *const *)L->g.list;
    const int i = t->lix - 1;
    int root[RS_ROOTS];
    rcset b = {0}, r[RS_ROOTS];
    ++*mark;
    for (int k = 0; k < t->nin; k++) rcs_below(L, mat, pure, t->in[k], i, lim, seen, *mark, &b);
    const int nr = rcs_roots(L, uo, ul, mat, i, seen, ++*mark, root, 0);
    if (nr < 2 || b.over || b.n < 2) return 0;
    double again = 0, once = (double)lim;
    for (int k = 0; k < b.n; k++) once += (double)nwc_numel(g[b.id[k]]);
    for (int q = 0; q < nr; q++) {
        const nt_node *u = g[root[q]];
        int m = q;
        for (int p = 0; p < q && m == q && u->op == OP_SUM; p++) {
            if (root[p] < 0) continue;
            const nt_node *v = g[root[p]];
            if (v->op == OP_SUM && v->a[0] == u->a[0] && v->in[0]->rank == u->in[0]->rank && !memcmp(v->in[0]->shape, u->in[0]->shape, (size_t)u->in[0]->rank * sizeof *u->shape)) m = p;
        }
        if (m == q) r[q] = (rcset){0};
        ++*mark;
        for (int k = 0; k < u->nin; k++) rcs_below(L, mat, pure, u->in[k], i, lim, seen, *mark, &r[m]);
        if (r[m].over) return 0;
        if (m != q) root[q] = -1;
    }
    for (int q = 0; q < nr; q++) {
        if (root[q] < 0) continue;
        once += (double)lim;
        for (int k = 0; k < b.n; k++) {
            int has = 0;
            for (int p = 0; p < r[q].n; p++) has |= r[q].id[p] == b.id[k];
            if (!has) again += (double)nwc_numel(g[b.id[k]]);
        }
    }
    return again * 1.25 <= once;
}
static void recompute(lw *L, int *mat, const char *pure)
{
    const char *e = getenv("NWC_NO_RECOMP");
    if ((e && strcmp(e, "0")) || (L->sched & SC_STORE)) return;
    const int n = L->g.n;
    int *uo = calloc((size_t)n + 1, sizeof *uo), *ul, *seen = calloc((size_t)n, sizeof *seen);
    for (int i = 0; i < n; i++) uo[i + 1] = uo[i] + L->g.users[i];
    ul = malloc((size_t)uo[n] * sizeof *ul + 1);
    int *fill = calloc((size_t)n, sizeof *fill);
    for (int i = 0; i < n; i++) {
        const nt_node *u = L->g.list[i];
        if (!is_leaf(u))
            for (int k = 0; k < u->nin; k++) {
                const int j = u->in[k]->lix - 1;
                ul[uo[j] + fill[j]++] = i;
            }
    }
    /* (rc_above without its limit of 16 nodes up, which a noise used at the end of a long expression runs into: is it read, through
       what has no buffer for sure, as a gather's source or by a large slice) */
    char *shifted = calloc((size_t)n + 1, 1);
    for (int i = n - 1; i >= 0; i--)
        for (int e2 = uo[i]; e2 < uo[i + 1]; e2++) {
            const nt_node *u = L->g.list[ul[e2]];
            shifted[i] |= (u->op == OP_GATHER && u->in[0] == L->g.list[i]) || (u->op == OP_SLICE && nwc_numel(u) * 8 > nwc_numel(L->g.list[i])) ||
                          (mat[ul[e2]] != 1 && !is_kernel_op(u) && shifted[ul[e2]]);
        }
    int *up = rc_deep() ? calloc((size_t)n, sizeof *up) : nullptr, *sh = calloc((size_t)n + 1, sizeof *sh), shm = 0;
    rcw w = {.mat = mat, .pure = pure, .seen = seen};
    for (int i = 0; i < n; i++) {
        const nt_node *t = L->g.list[i];
        if (mat[i] != 2 || !is_elem(t->op)) continue;
        w.mark++, w.nodes = 0, w.big = 0, w.bigs = 0, w.lim = nwc_numel(t);
        seen[i] = w.mark;
        for (int k = 0; k < t->nin; k++) rc_below(&w, t->in[k]);
        if (narrows(t) && w.big) continue;
        /* (or by bytes: recomputed in its U users it reads its large operands U times; stored, once, plus itself written once and
           read U times - (U - 1) big <= (U + 1) numel; taken for U = 2, big <= 2 numel, a few nodes. Only when its users are elementwise maps or sums: a conv's staging evaluates
           it about twice an element and more. A residual add of two 48-channel tensors read by two maps at 192^3 was stored, 1.36 GB
           a step. NWC_RECOMP_COST=0: big <= numel only) */
        int cost = 0;
        if (rc_cost() && w.big > w.lim && w.lim >= (1 << 20)) {   /* (large ones: a small store is latency, not bytes) */
            const int64_t U = L->g.users[i];
            cost = U == 2 && w.big <= 2 * w.lim && w.nodes <= 16;   /* (a node over two operands into two users: more users (U = 3)
                                                                         a longer chain recomputed cost papyrus and ufsm_tiny 1-2 %) */
            /* (a single op over one large operand and a small one - x minus a statistic broadcast, a channel norm's centring - into
               U <= 4 users: U reads of the operand against a write and U reads of the result. dinovol's LayerNormNd at 192^3,
               x - mean read by its variance's sum and its scaling: 906 MB written, 6.9 ms a layer. NWC_RECOMP_SHORT=0: not) */
            if (!cost && U >= 3 && U <= rc_short() && w.nodes <= 4 && U * w.big < (U + 1) * w.lim) cost = 1;
            for (int e2 = uo[i]; e2 < uo[i + 1] && cost; e2++) {
                const nt_node *u = L->g.list[ul[e2]];
                cost = (map_node(u) && same_shape(u, t)) || u->op == OP_SUM;
            }
        }
        /* (a per-row statistic of 48-wide rows - a ViT head's q / k RMSNorm - is small where only maps and attention read the
           node: it kept the normalised q stored, written and read back, 26.5 MB a head set. Under a conv's staging, not: the
           decoder's 192^3 convs re-evaluating a per-voxel 32-channel statistic cost 6 ms a window, RTX 5060 Ti) */
        if (!cost && w.big > w.lim && w.bigs <= w.lim && rc_noconv(L, uo, ul, mat, t, 0)) cost = 1;
        if (!cost && w.big > w.lim && w.lim >= (1 << 20) && w.nodes <= 32 && rc_share() && rc_shared(L, uo, ul, mat, pure, t, w.lim, sh, &shm)) cost = 1;
        /* (from small tensors alone - a random field's noise, a grid's places - up to 96 nodes: a GPU does about a hundred operations in
           the time of four bytes' traffic, and the store is a write and a read a user. NWC_RECOMP_DRY=0: 48 too) */
        const int dry = w.big == 0 && w.lim >= (1 << 20) && rc_dry();
        if ((w.big <= w.lim || cost) && w.nodes < (dry ? 96 : 48) && ((dry && !shifted[i]) || !rc_above(L, uo, ul, mat, t, 0, &(int){0}, up, i + 1))) mat[i] = 0;
        else if (getenv("NWC_MAT_LOG") && (double)w.lim * 4 >= atof(getenv("NWC_MAT_LOG")) * 1e6) {
            char b1[96];
            fprintf(stderr, "nwc mat keep: %s %s, %d users, reads %.1f M large of its %.1f, %d nodes, shifted %d, above %d:", nwc_op_name[t->op], nwc_shape_str(t, b1, sizeof b1), L->g.users[i], (double)w.big / 1e6, (double)w.lim / 1e6, w.nodes, shifted[i], rc_above(L, uo, ul, mat, t, 0, &(int){0}, up, n + i + 1));
            for (int e2 = uo[i]; e2 < uo[i + 1]; e2++) fprintf(stderr, " %s%s", nwc_op_name[L->g.list[ul[e2]]->op], mat[ul[e2]] ? "*" : "");
            fputc('\n', stderr);
        }
    }
    free(uo), free(ul), free(seen), free(fill), free(shifted), free(up), free(sh);
}

/* ---- one map, several outputs ----
   A buffered elementwise node whose every use reaches, through elementwise nodes of its shape without buffers, one other such
   node B (an elementwise map kernel) is computed in B's kernel: stored there as a further output when it is a root (an
   optimiser's moments beside the parameter: three kernels become one, the moments not read back), not stored at all
   otherwise. Decided producers first; a chain A -> B -> C ends in C's kernel. NWC_NO_MULTI=1: off. */
static int same_shape(const nt_node *a, const nt_node *b) { return a->rank == b->rank && !memcmp(a->shape, b->shape, (size_t)a->rank * sizeof *a->shape); }
static int map_node(const nt_node *t) { return is_elem(t->op) && !is_kernel_op(t); }
/* (a gather is elementwise in its indices: one of them computed from t - a picture's places, turned and stretched - reads t at
   its own element. NWC_SINK_GATHER=0: not) */
static int by_index(const nt_node *u, const nt_node *t)
{
    const char *e = getenv("NWC_SINK_GATHER");   /* (read each lowering: tests switch it) */
    return !(e && !strcmp(e, "0")) && u->op == OP_GATHER && u->in[1] == t && u->in[0] != t;
}
/* the node every use of t flows into (list index), -1 none, -2 not one */
static int sink_of(const lw *L, const int *uo, const int *ul, const int *mat, const nt_node *t, int depth)
{
    const int i = t->lix - 1;
    int b = -1;
    if (depth > 32) return -2;
    for (int e = uo[i]; e < uo[i + 1]; e++) {
        const nt_node *u = L->g.list[ul[e]];
        if ((!map_node(u) && !by_index(u, t)) || !same_shape(u, t)) return -2;
        const int c = mat[ul[e]] ? ul[e] : sink_of(L, uo, ul, mat, u, depth + 1);
        if (c == -2 || (c >= 0 && b >= 0 && c != b)) return -2;
        if (c >= 0) b = c;
    }
    return b;
}
static void absorb(lw *L, int *mat, int nr, nt_node *const *roots)
{
    const char *e = getenv("NWC_NO_MULTI");
    if (e && strcmp(e, "0")) return;
    const int n = L->g.n;
    int *uo = calloc((size_t)n + 1, sizeof *uo), *ul, *fill = calloc((size_t)n, sizeof *fill), *into = malloc((size_t)n * sizeof *into),
        *cnt = calloc((size_t)n, sizeof *cnt);
    char *root = calloc((size_t)n, 1);
    for (int i = 0; i < nr; i++) root[roots[i]->lix - 1] = 1;
    for (int i = 0; i < n; i++) uo[i + 1] = uo[i] + L->g.users[i], into[i] = -1;
    ul = malloc((size_t)uo[n] * sizeof *ul + 1);
    for (int i = 0; i < n; i++) {
        const nt_node *u = L->g.list[i];
        if (!is_leaf(u))
            for (int k = 0; k < u->nin; k++) {
                const int j = u->in[k]->lix - 1;
                ul[uo[j] + fill[j]++] = i;
            }
    }
    /* (again while a buffer went: one whose uses ran into two others is free once those are gone. NWC_ABSORB_ONCE=1: one pass) */
    const char *once = getenv("NWC_ABSORB_ONCE");
    for (int i = 0, went = 0; i < n || (went && !(once && !strcmp(once, "1"))); i++) {
        if (i == n) i = went = 0;
        const nt_node *t = L->g.list[i];
        if (!mat[i] || L->absorb[i] || is_leaf(t) || !map_node(t) || t->op == OP_ALLREDUCE) continue;
        /* (only a root, or a buffer kept for its users alone, may go; not one a GEMM, a gather or a broadcast needs) */
        if (!root[i] && mat[i] != 2) continue;
        const int b = sink_of(L, uo, ul, mat, t, 0);
        if (b < 0 || (!map_node(L->g.list[b]) && (root[i] || L->g.list[b]->op != OP_GATHER))) continue;
        int f = b;
        while (into[f] >= 0) f = into[f];
        if (root[i] && cnt[f] == 8) continue;
        into[i] = b, cnt[f] += root[i];
        if (root[i]) L->absorb[i] = 1;
        else mat[i] = 0, went = 1;
    }
    for (int i = 0; i < n; i++)
        if (L->absorb[i] & 1) {   /* (an absorbed root; bit 2 alone, set below on a sink further on, has no into) */
            int f = into[i];
            while (into[f] >= 0) f = into[f];
            L->absorb[f] |= 2;   /* (its kernel stores row-major: lower_layout) */
        }
    free(uo), free(ul), free(fill), free(into), free(cnt), free(root);
}

/* ---- the buffers a kernel touches ----
   A kernel's arguments are its buffers, at most NWC_KSLOTS (jit.h). An elementwise tree over hundreds of tensors (a sum of
   every parameter's gradient norm) would fuse into one kernel reading them all: its region (what it reads through nodes
   without buffers, absorbed roots included) is cut by giving buffers to inner elementwise / movement nodes, each the largest
   whose own region fits, until every kernel's does. Producers first, so a cut node's region is already final. */
enum { KG_CAP = NWC_KSLOTS - 16 };   /* (room for extra outputs, statistics, an aux buffer) */
static int kg_bound(const lw *L, const int *mat, const nt_node *a) { return is_leaf(a) || (mat[a->lix - 1] && !(L->absorb[a->lix - 1] & 1)); }
static int kg_walk(const lw *L, const int *mat, int *seen, int mark, const nt_node *a, int top, int *in, int *nin)
{
    const int i = a->lix - 1;
    if (seen[i] == mark) return 0;
    seen[i] = mark;
    if (!top && kg_bound(L, mat, a)) return 1;
    if (in && !top) in[(*nin)++] = i;
    int c = 0;
    for (int k = 0; k < a->nin; k++) c += kg_walk(L, mat, seen, mark, a->in[k], 0, in, nin);
    return c;
}
static int kg_cut_ok(const lw *L, const nt_node *x)
{
    const int i = x->lix - 1;
    return ((is_elem(x->op) && !is_kernel_op(x)) || is_move(x->op)) && !is_qst(x) && !L->sq[i] && !L->ep[i] && !L->fq[i] && L->qsum[i] < 0;
}
static void kslot_guard(lw *L, int *mat)
{
    const int n = L->g.n;
    int *seen = calloc((size_t)n, sizeof *seen), *in = malloc((size_t)n * sizeof *in), mark = 0;
    for (int i = 0; i < n; i++) {
        const nt_node *t = L->g.list[i];
        if (is_leaf(t) || !mat[i] || (L->absorb[i] & 1) || L->ep[i] < 0) continue;
        for (;;) {
            int nin = 0;
            if (kg_walk(L, mat, seen, ++mark, t, 1, in, &nin) <= KG_CAP) break;
            int best = -1, bc = 1;
            for (int j = 0; j < nin; j++) {
                const nt_node *x = L->g.list[in[j]];
                if (!kg_cut_ok(L, x)) continue;
                const int c = kg_walk(L, mat, seen, ++mark, x, 1, nullptr, nullptr);
                if (c <= KG_CAP && c > bc) best = in[j], bc = c;
            }
            if (best < 0) break;   /* (nothing to cut: nwc_kslots says so) */
            mat[best] = 1, L->absorb[best] = 0, mat_why(L, best, "a cut for the kernel's buffer limit (kslot_guard: its expression read too many buffers)");
        }
    }
    free(seen), free(in);
}

/* ---- an expression read at many shifted places: a transcendental (a SiLU's sigmoid of a group norm) under a stencil written
   as concats of shifted slices - mega's WSM decoder upsamples x2 with three reads an axis, 27 for 3D, of a 1^3 conv's
   GroupNorm + SiLU at half resolution - was evaluated 27 times a value by the 192^3 kernel reading it (and by the direct
   convs staging that again: 8 a thread, 224 exps), 28-90x their floors, 640 of 955 ms a full WSM window on an RTX 5060 Ti.
   The highest such node read along 8 or more paths a value of the kernel's output gets a buffer of its own (an elementwise
   kernel evaluates it once). NWC_MAT_TAPS=n: n paths (0: off) ---- */
static int tp_heavy(const lw *L, const int *mat, const nt_node *t, int depth)
{
    if (depth > 24 || is_leaf(t) || mat[t->lix - 1] || is_kernel_op(t) || is_qst(t)) return 0;
    if (t->op == OP_EXP || t->op == OP_LOG || t->op == OP_SIGMOID || t->op == OP_TANH || t->op == OP_ERF || t->op == OP_SIN || t->op == OP_COS ||
        t->op == OP_DIV || t->op == OP_RECIP || t->op == OP_SQRT)
        return 1;
    for (int k = 0; k < t->nin; k++)
        if (tp_heavy(L, mat, t->in[k], depth + 1)) return 1;
    return 0;
}
/* (paths from the kernel's root into each node, counted in cnt; nodes of under 1/64 of the root - broadcast statistics - not) */
static void tp_count(const lw *L, const int *mat, const nt_node *t, int64_t big, int *cnt, int *stamp, int mark, int *bud)
{
    for (int k = 0; k < t->nin && *bud > 0; k++) {
        const nt_node *a = t->in[k];
        const int j = a->lix - 1;
        if (is_leaf(a) || mat[j] || is_kernel_op(a) || nwc_numel(a) * 64 < big) continue;
        if (stamp[j] != mark) stamp[j] = mark, cnt[j] = 0;
        cnt[j]++, --*bud;
        tp_count(L, mat, a, big, cnt, stamp, mark, bud);
    }
}
static void tp_mat(lw *L, int *mat, nt_node *t, int64_t big, const int *cnt, const int *stamp, int mark, int min, int *bud)
{
    for (int k = 0; k < t->nin && *bud > 0; k++) {
        nt_node *a = t->in[k];
        const int j = a->lix - 1;
        if (is_leaf(a) || mat[j] || is_kernel_op(a) || nwc_numel(a) * 64 < big || stamp[j] != mark) continue;
        --*bud;
        if (cnt[j] >= min && is_elem(a->op) && a->op != OP_QUANT && tp_heavy(L, mat, a, 0)) {
            mat[j] = 1, mat_why(L, j, "an expression read at many shifted places (a stencil's taps: evaluated once, not at each)");
            continue;
        }
        tp_mat(L, mat, a, big, cnt, stamp, mark, min, bud);
    }
}
static void mat_taps(lw *L, int *mat, int nr, nt_node *const *roots)
{
    const char *e = getenv("NWC_MAT_TAPS");
    const int min = e ? atoi(e) : 8, n = L->g.n;
    if (min <= 0) return;
    int *cnt = calloc((size_t)n, sizeof *cnt), *stamp = calloc((size_t)n, sizeof *stamp), mark = 0;
    char *root = calloc((size_t)n, 1);
    for (int r = 0; r < nr; r++) root[roots[r]->lix - 1] = 1;
    for (int i = n - 1; i >= 0; i--) {   /* (consumers first: a buffer made here is a kernel's root further down) */
        nt_node *t = L->g.list[i];
        if (is_leaf(t) || !(mat[i] || root[i] || is_kernel_op(t) || is_qst(t))) continue;
        int bud = 1 << 16;
        tp_count(L, mat, t, nwc_numel(t), cnt, stamp, ++mark, &bud);
        if (bud <= 0) continue;
        bud = 1 << 16;
        tp_mat(L, mat, t, nwc_numel(t), cnt, stamp, mark, min, &bud);
    }
    free(cnt), free(stamp), free(root);
}

/* a direct conv stages its operand's expression a few times an element, unrolled and branch free: a stencil in it (the
   27 shifted reads of a fused trilinear upsample) made a 48 -> 16 conv at 96^3 875x its floor. Such an operand gets a
   buffer (an elementwise kernel evaluates it once) */
/* (pads: a concat of many parts, nt_concat's sum of zero pads, each part's bounds tested a value - mega2's MEGA2_SLAB=64 level-1
   operand, the 8 slabs' down-conv outputs concatenated under their group norm: 16k lines, 31 KB of local memory a thread, out of
   memory on a 96 GB GPU at P512. 6 or more: a buffer; NWC_STAGE_PADS=n) */
static int st_walk(const lw *L, const int *mat, int *seen, int mark, const nt_node *a, int *nodes, int *pads)
{
    const int i = a->lix - 1;
    if (seen[i] == mark || is_leaf(a) || mat[i]) return 0;
    seen[i] = mark, ++*nodes, *pads += a->op == OP_PAD;
    int n = a->op == OP_SLICE;
    for (int k = 0; k < a->nin; k++) n += st_walk(L, mat, seen, mark, a->in[k], nodes, pads);
    return n;
}
static void stage_guard(lw *L, int *mat)
{
    int *seen = calloc((size_t)L->g.n, sizeof *seen), mark = 0;
    const char *ep = getenv("NWC_STAGE_PADS");
    const int maxp = ep ? atoi(ep) : 6;
    for (int i = 0; i < L->g.n; i++) {
        nt_node *u = L->g.list[i];
        if (is_leaf(u) || !dconv_ok(L, u)) continue;
        for (int k = 0; k < (u->op == OP_CONV_BWD_WEIGHT ? 2 : 1); k++) {
            int nodes = 0, pads = 0;
            if (st_walk(L, mat, seen, ++mark, u->in[k], &nodes, &pads) < 4 && nodes < 64 && (maxp <= 0 || pads < maxp)) continue;
            mat_below(L, u->in[k], mat);
            /* (a staged rounding so stored is read as stored: the conv staged its expression all the same, the store's kernel
               beside it - full WSM's 192^3 decoder convs 224 exps a thread) */
            const nt_node *x = u->in[k];
            while (is_move(x->op) && !is_leaf(x)) x = x->in[0];
            if (!is_leaf(x) && L->sq) L->sq[x->lix - 1] = 0;
        }
    }
    free(seen);
}

/* ---- elementwise epilogues: z = f(y, ...) for a direct conv's output y read by nothing else, every other operand of f small
   (a bias, a mask of 1 / C the size: broadcast) or of z's shape and read at z's own index (a ReLU's mask in the backward):
   the conv's epilogue computes z from its accumulators (kern oex) and stores it, y is never written (one f32 pass over the
   output instead of three: y written, read back with the rest, z written). GPU, bf16 forward form; NWC_NO_EPI=1: off ---- */
/* -1: not so; 1: the conv is below t (every node between read by one user only, so nothing else needs y); 0: it is not */
static int ep_reshape(void) { return !(getenv("NWC_EPI_RESHAPE") && !strcmp(getenv("NWC_EPI_RESHAPE"), "0")); }
static const char *ep_why, *ep_fail;   /* (ep_fail: NWC_EPI_LOG, why the walk gave up) */
static const nt_node *ep_fnode;      /* (NWC_EPI_LOG: the node it gave up at) */
#define EPF(w) (ep_fail ? 0 : (ep_fnode = t), ep_fail = ep_fail ? ep_fail : (w), -1)
/* (ref: the shape a large operand must have to be read at z's index - z's, or below a reshape of as many elements its operand's:
   a row-major view, the same flat index. A group norm's input gradient, computed [N][G][C/G x S], is read through one by the
   gradient sum its data-gradient conv could add in its epilogue: winding's decoder, 6 of 9 at 192^3. NWC_EPI_RESHAPE=0: not) */
/* (a node z's expression reads more than once - silu(x) = x * sigmoid(x) of a conv's sum: its readers all within the expression
   (ep_in, set by ep_count), the walk's answer for it kept (ep_res) - is no node with other readers, nor two operands. NWC_EPI_DAG=0: not) */
static int *ep_in, *ep_seen, *ep_res, ep_stamp;
static int ep_skip = -1;   /* (the conv find_epis' second walk takes for a buffer) */
static int ep_dag(void) { return !(getenv("NWC_EPI_DAG") && !strcmp(getenv("NWC_EPI_DAG"), "0")); }
static int ep_other(const lw *L, int i) { return L->g.users[i] != 1 && !(ep_in && ep_seen[i] == ep_stamp && ep_in[i] == L->g.users[i]); }
static void ep_count(const lw *L, const int *mat, const nt_node *t, const nt_node *z, int depth)
{
    if (depth > 48 || t->op == OP_CONST || (t != z && (mat[t->lix - 1] || is_leaf(t)))) return;
    for (int k = 0; k < t->nin; k++) {
        const int j = t->in[k]->lix - 1;
        if (t->in[k]->op == OP_CONST) continue;
        if (ep_seen[j] != ep_stamp) ep_seen[j] = ep_stamp, ep_in[j] = 0, ep_res[j] = 1 << 30;
        if (ep_in[j]++ == 0) ep_count(L, mat, t->in[k], z, depth + 1);
    }
}
static int ep_walk(const lw *L, const int *mat, const nt_node *t, const nt_node *z, const nt_node *ref, int64_t n, int same, int *nbig, int *conv, int depth)
{
    if (depth > 48) return EPF("too deep");
    if (t->op == OP_CONST) return 0;
    const int i = t->lix - 1;
    if (t != z && ep_in && ep_seen[i] == ep_stamp && ep_res[i] != 1 << 30 && (ep_res[i] >> 1) == same) return ep_res[i] & 1 ? 1 : 0;
    if (t != z && ep_in && ep_seen[i] == ep_stamp && ep_res[i] == 1 << 30 && ep_in[i] > 1) {   /* (read more than once: walked once) */
        ep_res[i] = -2;
        const int q = ep_walk(L, mat, t, z, ref, n, same, nbig, conv, depth);
        if (q < 0) return -1;
        ep_res[i] = same << 1 | q;
        return q;
    }
    if (t != z && (mat[i] || is_leaf(t))) {
        if (nwc_numel(t) * 8 < n) return 0;   /* (small: read through any index) */
        if (!same || t->rank != ref->rank || memcmp(t->shape, ref->shape, sizeof *t->shape * (size_t)t->rank)) return EPF("a large operand of another shape");
        if (ref == z && i != ep_skip && !is_leaf(t) && dconv_fwd(L, t) && !conv_strided(t) && !ep_other(L, i) && !L->fq[i] && *conv < 0) {
            *conv = i;
            return 1;
        }
        if (!is_leaf(t) && dconv_fwd(L, t) && !ep_why)   /* (NWC_PERFLINT: why a conv below is not the epilogue's) */
            ep_why = conv_strided(t) ? "the conv is strided" : ep_other(L, i) ? "the conv's output has other readers (so it is written anyway)"
                   : L->fq[i] ? "the conv's output is stored in a format (NWC_ACT) its epilogue writes" : "another conv already feeds this map";
        return ++*nbig <= 2 ? 0 : EPF("more than two large operands besides the conv");
    }
    if (t->op == OP_RESHAPE && same && nwc_numel(t->in[0]) == n && ep_reshape()) {
        const int q = ep_walk(L, mat, t->in[0], z, t->in[0], n, 1, nbig, conv, depth + 1);
        return q < 0 ? -1 : q && ep_other(L, i) ? EPF("a node between the conv and the map has other readers") : q;
    }
    if (t->op == OP_EXPAND || t->op == OP_RESHAPE) {
        if (nwc_numel(t->in[0]) * 8 >= n) return EPF("a large broadcast or reshape");   /* (only small things broadcast) */
        return ep_walk(L, mat, t->in[0], z, z, n, 0, nbig, conv, depth + 1) < 0 ? -1 : 0;
    }
    if (!is_elem(t->op) || is_kernel_op(t) || t->op == OP_QUANT || t->op == OP_RAND) return EPF(t->op == OP_QUANT ? "a quantisation on the way" : "a non-elementwise op on the way");
    int r = 0;
    for (int k = 0; k < t->nin; k++) {
        const int q = ep_walk(L, mat, t->in[k], z, ref, n, same && t->in[k]->rank == t->rank, nbig, conv, depth + 1);
        if (q < 0) return -1;
        r |= q;
    }
    return r && t != z && ep_other(L, i) ? EPF("a node between the conv and the map has other readers") : r;
}
/* t elementwise in z (read at its own index; 1) and in small things only (0); -1 not so */
static int ep_lim = 1 << 30;   /* (find_epis' stored format: the conv's node index; a buffer it reads is one written before it) */
static int ep_fz(const lw *L, const int *mat, const nt_node *t, const nt_node *z, int64_t n, int depth)
{
    if (t == z) return 1;
    if (depth > 32) return -1;
    if (t->op == OP_CONST) return 0;
    if (!is_leaf(t) && mat[t->lix - 1] && t->lix - 1 > ep_lim) return -1;
    if (mat[t->lix - 1] || is_leaf(t)) return nwc_numel(t) * 8 < n ? 0 : -1;
    if (t->op == OP_EXPAND || t->op == OP_RESHAPE) return nwc_numel(t->in[0]) * 8 < n && ep_fz(L, mat, t->in[0], z, n, depth + 1) == 0 ? 0 : -1;
    if (!is_elem(t->op) || is_kernel_op(t) || t->op == OP_QUANT || t->op == OP_RAND || t->rank != z->rank) return -1;
    int r = 0;
    for (int k = 0; k < t->nin; k++) {
        const int q = ep_fz(L, mat, t->in[k], z, n, depth + 1);
        if (q < 0) return -1;
        r |= q;
    }
    return r;
}
/* the direct forward conv t (n elements) is a function of, through unbuffered single-user elementwise ops whose other operands
   are small (ep_fz), else null */
static nt_node *fq_conv(const lw *L, const int *mat, nt_node *t, int64_t n, int depth)
{
    if (depth > 32 || is_leaf(t)) return nullptr;
    if (depth && dconv_fwd(L, t)) return t;
    if (mat[t->lix - 1] || L->g.users[t->lix - 1] != 1 || !is_elem(t->op) || is_kernel_op(t) || t->op == OP_QUANT || t->op == OP_RAND ||
        nwc_numel(t) != n)
        return nullptr;
    nt_node *c = nullptr;
    for (int k = 0; k < t->nin; k++) {
        nt_node *u = t->in[k];
        if (u->op == OP_CONST || nwc_numel(u) * 8 < n || ((u->op == OP_EXPAND || u->op == OP_RESHAPE) && nwc_numel(u->in[0]) * 8 < n)) continue;
        if (c) return nullptr;   /* (two big operands) */
        if (!(c = fq_conv(L, mat, u, n, depth + 1))) return nullptr;
    }
    return depth || (c && ep_fz(L, mat, t, c, n, 0) == 1) ? c : nullptr;
}
static void find_epis(lw *L, int *mat, int nr, nt_node *const *roots)
{
    const char *e = getenv("NWC_NO_EPI"), *gm = getenv("NWC_GEMM");
    L->ep = calloc((size_t)L->g.n, sizeof *L->ep);
    if (L->p->backend != BK_GPU || (e && strcmp(e, "0")) || !gm || strcmp(gm, "bf16")) return;
    if (ep_dag()) ep_in = calloc((size_t)L->g.n, sizeof *ep_in), ep_seen = calloc((size_t)L->g.n, sizeof *ep_seen), ep_res = calloc((size_t)L->g.n, sizeof *ep_res), ep_stamp = 0;
    int inf = !(getenv("NWC_RES_SRC") && !strcmp(getenv("NWC_RES_SRC"), "0"));
    for (int i = 0; i < L->g.n; i++) inf &= L->g.list[i]->op != OP_CONV_BWD_WEIGHT && L->g.list[i]->op != OP_CONV_BWD_DATA;
    if (getenv("NWC_EPI_USERS"))   /* (debugging: the readers of the nodes listed, "a,b,c") */
        for (const char *p = getenv("NWC_EPI_USERS"); *p; p += *p == ',') {
            char *q;
            const long v = strtol(p, &q, 10);
            if (q == p) break;
            p = q;
            if (v < 0 || v >= L->g.n) continue;
            fprintf(stderr, "nwc epi users of %ld %s:", v, nwc_op_name[L->g.list[v]->op]);
            for (int j = 0; j < L->g.n; j++)
                for (int k = 0; k < L->g.list[j]->nin; k++)
                    if (L->g.list[j]->in[k] == L->g.list[v]) fprintf(stderr, " %d %s%s", j, nwc_op_name[L->g.list[j]->op], mat[j] ? "(mat)" : "");
            fprintf(stderr, "\n");
        }
    for (int i = 0; i < L->g.n; i++) {
        nt_node *z = L->g.list[i];
        if (!mat[i] || L->absorb[i] || is_leaf(z) || is_kernel_op(z) || !is_elem(z->op) || z->op == OP_QUANT || z->rank != 5 || z->dt != NT_F32) continue;
        int nbig = 0, c = -1;
        ep_why = nullptr, ep_fail = nullptr, ep_fnode = nullptr;
        if (ep_in) ep_stamp++, ep_seen[i] = ep_stamp, ep_in[i] = 1, ep_res[i] = 1 << 30, ep_count(L, mat, z, z, 0);
        int ew = ep_walk(L, mat, z, z, z, nwc_numel(z), 1, &nbig, &c, 0);
        /* (a residual sum x + h whose x is a conv's output and its bias, which others compute too: the first conv the walk meets. Its
           output is a buffer to read; the walk again for h's conv. Inference graphs) */
        if (ew < 0 && inf && c >= 0 && ep_fail && !strncmp(ep_fail, "a node between", 14)) {
            ep_skip = c, nbig = 0, c = -1, ep_why = ep_fail = nullptr, ep_fnode = nullptr;
            if (ep_in) ep_stamp++, ep_seen[i] = ep_stamp, ep_in[i] = 1, ep_res[i] = 1 << 30, ep_count(L, mat, z, z, 0);
            ew = ep_walk(L, mat, z, z, z, nwc_numel(z), 1, &nbig, &c, 0), ep_skip = -1;
        }
        if (getenv("NWC_EPI_LOG") && nwc_numel(z) >= atoll(getenv("NWC_EPI_LOG")))
            fprintf(stderr, "nwc epi: node %d %s [%lld x %lld]: walk %d%s%s%s%s\n", i, nwc_op_name[z->op], (long long)z->shape[1], (long long)(nwc_numel(z) / z->shape[1]), ew,
                    ep_fail ? ": " : "", ep_fail ? ep_fail : "", ep_why ? "; " : "", ep_why ? ep_why : "");
        if (getenv("NWC_EPI_LOG") && nwc_numel(z) >= atoll(getenv("NWC_EPI_LOG")) && ep_fnode) {
            const nt_node *f = ep_fnode;
            fprintf(stderr, "nwc epi:   at node %d %s [", f->lix - 1, nwc_op_name[f->op]);
            for (int d = 0; d < f->rank; d++) fprintf(stderr, "%s%lld", d ? " " : "", (long long)f->shape[d]);
            fprintf(stderr, "] users %d, in:", L->g.users[f->lix - 1]);
            for (int k = 0; k < f->nin; k++) fprintf(stderr, " %d %s%s", f->in[k]->lix - 1, nwc_op_name[f->in[k]->op], is_leaf(f->in[k]) ? "(leaf)" : mat[f->in[k]->lix - 1] ? "(mat)" : "");
            fprintf(stderr, "\n");
        }
        if (ew != 1) {
            if (ep_why && L->epw) L->epw[i] = ep_why;
            continue;
        }
        nt_node *y = L->g.list[c];
        int root = 0;
        for (int r = 0; r < nr; r++) root |= roots[r] == y;
        if (getenv("NWC_EPI_LOG") && nwc_numel(z) >= atoll(getenv("NWC_EPI_LOG")))
            fprintf(stderr, "nwc epi: node %d: conv node %d %s, root %d fma %d taken %d\n", i, c, nwc_op_name[y->op], root, conv_fma(L, y), L->ep[c]);
        if (root || conv_fma(L, y) || y->rank != 5 || L->ep[c]) {
            if (L->epw) L->epw[i] = root ? "the conv's output is also a step output" : conv_fma(L, y) ? "the conv runs on f32 FMA" : L->ep[c] ? "the conv's epilogue computes another map" : "not 3D";
            continue;
        }
        /* (an epilogue costs the conv more than the map it saves where the conv would run Winograd - 64 channels or more in
           and out, 3x3x3: no epilogue there, the direct form ~1.5x slower: winding's 24^3 data gradients, +4.4 ms for 0.1 ms
           of maps - or writes a few channels (its 3-channel data gradient at 192^3: +4.3 ms, 85 MB of map saved).
           NWC_EPI_ALL=1: not) */
        {
            const nt_node *w = y->in[1];
            const int64_t ci = w->rank == 5 ? w->shape[1] : 0, co = w->rank == 5 ? w->shape[0] : 0;
            const int k3 = w->rank == 5 && w->shape[2] == 3 && w->shape[3] == 3 && w->shape[4] == 3;
            const char *we = getenv("NWC_WINO"), *ea = mx_switch("NWC_EPI_ALL", "1");
            const int wino = k3 && ci >= 64 && co >= 64 && !(we && !strcmp(we, "0"));
            const int nb = getenv("NWC_EPI_NBIG") ? atoi(getenv("NWC_EPI_NBIG")) : 2;
            if (!(ea && strcmp(ea, "0")) && (wino || (ci && co && (ci < 8 || co < 8)) || nbig > nb)) {
                if (getenv("NWC_EPI_LOG") && nwc_numel(z) >= atoll(getenv("NWC_EPI_LOG")))
                    fprintf(stderr, "nwc epi: node %d: not taken (%s)\n", i, wino ? "winograd" : nbig > nb ? "large operands" : "few channels");
                if (L->epw) L->epw[i] = wino ? "the conv would run Winograd" : nbig > nb ? "more large operands than NWC_EPI_NBIG" : "few channels";
                continue;
            }
        }
        if (getenv("NWC_EPI_LOG") && nwc_numel(z) >= atoll(getenv("NWC_EPI_LOG")))
            fprintf(stderr, "nwc epi: node %d: taken, %d large operands, conv %s Ci %lld Co %lld\n", i, nbig, nwc_op_name[y->op],
                    (long long)(y->in[1]->rank == 5 ? y->in[1]->shape[1] : 0), (long long)(y->in[1]->rank == 5 ? y->in[1]->shape[0] : 0));
        L->ep[i] = c + 1, mat[c] = 0;
        /* a stored format of a function of z alone (and small things: a ReLU) written by a QST kernel of its own: the same
           epilogue writes it too (kern q2), z is not read back for it */
        for (int j = i + 1; j < L->g.n; j++) {
            nt_node *q = L->g.list[j];
            if (!is_qst(q) || !mat[j] || L->fq[j] || L->sq[j] || L->qsum[j] >= 0 || q->rank != 5 || memcmp(q->shape, z->shape, sizeof z->shape))
                continue;
            int rq = 0;
            for (int r = 0; r < nr; r++) rq |= roots[r] == q;
            /* (its other operands computed before the conv: a loss's scale, its kernel after the forward conv, was read by the
               conv's epilogue before it was written - the fp8 / mx4 modes' freeze_train, "loads temporary s26 before kernel 10
               writes it", its gradient the last step's scale or none: no descent) */
            ep_lim = c;
            const int fz = rq ? -1 : ep_fz(L, mat, q->in[0], z, nwc_numel(z), 0);
            ep_lim = 1 << 30;
            if (fz == 1) {
                L->ep[j] = -(i + 1);
                break;
            }
        }
    }
    free(ep_in), free(ep_seen), free(ep_res), ep_in = ep_seen = ep_res = nullptr;
}

/* ---- paired GEMM epilogues: z[.., j] = f(y[.., j], y[.., j + H], small) for a GEMM's output y [.., 2H] read only through
   z's expression, by two slices of its last axis (a SwiGLU: silu(a) * b of fc1's halves, with fc1's bias): the GEMM runs on B's
   columns interleaved (column n the original's n / 2 + (n % 2) H), so a thread's even and odd accumulators are y[.., j] and
   y[.., j + H]; its epilogue computes z and stores it, y never written (winding's fc1, 13829 x 6912: 382 MB of f32 written and
   read back a block). GPU, NWC_GEMM=bf16; NWC_NO_GPAIR=1: off ---- */
static int gp_walk(const lw *L, const int *mat, const nt_node *t, const nt_node *z, int64_t n, int64_t off, int64_t H, nt_node **y,
                   int *halves, const nt_node **seen, int *ns, int depth)
{
    if (depth > 48 || *ns >= 64) return -1;
    if (t->op == OP_CONST) return 0;
    const int i = t->lix - 1;
    const int R = z->rank;
    if (t != z && (mat[i] || is_leaf(t))) {
        if (nwc_numel(t) * 8 < n) return 0;   /* (small: a bias, read through any index, the slices' offsets included) */
        if (is_leaf(t) || t->op != OP_MATMUL || t->rank != R || t->shape[R - 1] != 2 * H || (off != 0 && off != H) || (*y && *y != t)) return -1;
        for (int d = 0; d < R - 1; d++)
            if (t->shape[d] != z->shape[d]) return -1;
        *y = (nt_node *)t, *halves |= off ? 2 : 1;
        return 0;
    }
    if (t != z) seen[(*ns)++] = t;
    if (t->op == OP_EXPAND || t->op == OP_RESHAPE) return nwc_numel(t->in[0]) * 8 < n ? 0 : -1;
    if (t->op == OP_SLICE) {
        if (t->rank != R || off) return -1;
        for (int d = 0; d < R - 1; d++)
            if (t->a[d] != 0 || t->shape[d] != t->in[0]->shape[d]) return -1;
        if (t->shape[R - 1] != H || (t->a[R - 1] != 0 && t->a[R - 1] != H)) return -1;
        return gp_walk(L, mat, t->in[0], z, n, t->a[R - 1], H, y, halves, seen, ns, depth + 1);
    }
    if (!is_elem(t->op) || is_kernel_op(t) || t->op == OP_QUANT || t->op == OP_RAND || t->rank != R) return -1;
    for (int k = 0; k < t->nin; k++)
        if (gp_walk(L, mat, t->in[k], z, n, off, H, y, halves, seen, ns, depth + 1) < 0) return -1;
    return 0;
}
/* a block-scaled GEMM site (8 e4m3, 4 e2m1) keeps its paired epilogue (emit_gemm_mxq stores through
   gemm_store_pair as the bf16 one does): else the SwiGLU's [tokens][2H] product is materialised f32 under the fp8 recipe (megadv's
   fc1: 27658 x 6912, 12 ms a step). NWC_GEMM_PAIR_MX=0: not */
static int mx_pair_ok(const nt_node *y)
{
    const char *e = getenv("NWC_GEMM_PAIR_MX");
    return !(e && !strcmp(e, "0")) && (y->a[5] == NWC_W_E4M3 || y->a[5] == NWC_W_DEF);
}
/* the split one (find_gsplits) only under NWC_GEMM_SPLIT_MX=1: in the mxq epilogue it is slower than the GEMM and the gate's map
   (megadv fc2's data gradient 27658 x 3456 x 480 at e4m3: 2.5 ms split, 0.68 + 1.22 not; bf16 split 2.0; step 1146.6 vs 1139.6 ms) */
static int mx_split_ok(const nt_node *y)
{
    const char *e = getenv("NWC_GEMM_SPLIT_MX");
    return e && !strcmp(e, "1") && mx_pair_ok(y);
}
static void find_gpairs(lw *L, int *mat, int nr, nt_node *const *roots)
{
    const char *e = getenv("NWC_NO_GPAIR"), *gm = getenv("NWC_GEMM");
    const int n = L->g.n;
    L->gp = calloc((size_t)n, sizeof *L->gp);
    const int lg = getenv("NWC_GPAIR_LOG") != nullptr;   /* (debugging: each candidate and why it was or was not paired) */
    if (L->p->backend != BK_GPU || (e && strcmp(e, "0")) || !gm || strcmp(gm, "bf16")) return;
    for (int i = 0; i < n; i++) {
        nt_node *z = L->g.list[i];
        if (!mat[i] || L->absorb[i] || L->ep[i] || is_leaf(z) || is_kernel_op(z) || !is_elem(z->op) || z->op == OP_QUANT || z->dt != NT_F32 ||
            z->rank < 2 || z->rank > 4)
            continue;
        const int R = z->rank;
        const int64_t H = z->shape[R - 1];
        const nt_node *seen[64];
        int ns = 0, halves = 0;
        nt_node *y = nullptr;
        const int w = H < 8 || H % 2 ? -2 : gp_walk(L, mat, z, z, nwc_numel(z), 0, H, &y, &halves, seen, &ns, 0);
        if (lg && H >= 64 && w > -2) fprintf(stderr, "nwc gpair: node %d (op %d, last axis %lld): walk %d, GEMM %d, halves %d\n", i, z->op, (long long)H, w, y ? y->lix - 1 : -1, halves);
        if (w < 0 || !y || halves != 3) continue;
        const int c = y->lix - 1;
        /* (gemm_kernel's GEMM, not folded along n - A broadcast over the batch - nor symmetric; plain bf16, not block-scaled: an
           NWC_PREC site only where it chose bf16) */
        int ok = !L->absorb[c] && !L->ep[c] && y->dt == NT_F32 && !y->a[0] && !(y->a[4] > 0 && y->a[5] != NWC_W_BF16 && !mx_pair_ok(y)) && !getenv("NWC_NO_GEMM") && !getenv("NWC_GEMM_MX") &&
                 !mm_tiny(y) && !dconv_ok(L, y) && !mm_sym(y) && !mm_bcast(y->in[0], R);
        for (int r = 0; r < nr && ok; r++) ok = roots[r] != y;
        /* (nothing outside z's expression reads y or the nodes between) */
        for (int j = 0; j < n && ok; j++) {
            const nt_node *u = L->g.list[j];
            if (u == z || is_leaf(u)) continue;
            int inside = 0;
            for (int s = 0; s < ns && !inside; s++) inside = seen[s] == u;
            if (inside) continue;
            for (int k = 0; k < u->nin && ok; k++) {
                ok = u->in[k] != y;
                for (int s = 0; s < ns && ok; s++) ok = u->in[k] != seen[s];
            }
        }
        if (lg) {
            int rt = 0, rd = -1;
            for (int r = 0; r < nr; r++) rt |= roots[r] == y;
            for (int j = 0; j < n && rd < 0; j++)
                for (int k = 0; k < L->g.list[j]->nin; k++)
                    if (L->g.list[j]->in[k] == y && L->g.list[j] != z) {
                        int inside = 0;
                        for (int q = 0; q < ns && !inside; q++) inside = seen[q] == L->g.list[j];
                        if (!inside) rd = j;
                    }
            fprintf(stderr, "nwc gpair: node %d of GEMM %d (%lld x %lld): %s (absorb %d ep %d dt %d a0 %lld site %lld fmt %lld tiny %d dconv %d sym %d bcast %d root %d other reader %d op %d)\n", i, c,
                    (long long)nwc_numel(y) / y->shape[R - 1], (long long)y->shape[R - 1], ok ? "paired" : "not eligible", L->absorb[c], L->ep[c], (int)y->dt,
                    (long long)y->a[0], (long long)y->a[4], (long long)y->a[5], mm_tiny(y), dconv_ok(L, y), mm_sym(y), mm_bcast(y->in[0], R), rt, rd, rd >= 0 ? (int)L->g.list[rd]->op : -1);
        }
        if (!ok) continue;
        L->gp[i] = c + 1, mat[c] = 0;
    }
}

/* ---- split GEMM epilogues: z[.., j] for j < 2H, an elementwise function of a GEMM's output y [.., H] at column j (j < H) or
   j - H (j >= H), through pads of the last axis, and of same-row buffers: a gate's backward, dh = pad(dz b silu'(a)) +
   pad(dz silu(a)) of fc2's data gradient dz and fc1's output h = [a b] (winding: 13829 x 3456, a 3.85 ms map a block that
   reads dz back). The GEMM's epilogue computes z at columns v2 and v2 + H from its accumulator at v2 and stores both; y is never
   written. GPU, NWC_GEMM=bf16; NWC_NO_GSPLIT=1: off ---- */
/* whether a GEMM of z's rows and H columns is under t through elementwise maps and pads / slices of the last axis */
static int gs_reach(const nt_node *t, const nt_node *z, int64_t H, int depth)
{
    const int R = z->rank;
    if (depth > 24 || is_leaf(t) || t->rank != R) return 0;
    if (t->op == OP_MATMUL) {
        for (int d = 0; d < R - 1; d++)
            if (t->shape[d] != z->shape[d]) return 0;
        return t->shape[R - 1] == H;
    }
    if (!(is_elem(t->op) && !is_kernel_op(t)) && t->op != OP_PAD && t->op != OP_SLICE) return 0;
    for (int k = 0; k < t->nin; k++)
        if (gs_reach(t->in[k], z, H, depth + 1)) return 1;
    return 0;
}
static int gs_walk(const lw *L, const int *mat, const nt_node *t, const nt_node *z, int64_t n, int64_t H, int pads, int sl, nt_node **y,
                   int *halves, const nt_node **seen, int *ns, int depth)
{
    if (depth > 48 || *ns >= 64) return -1;
    if (t->op == OP_CONST) return 0;
    const int R = z->rank;
    /* (a map between z and the GEMM stored for its several readers there - dz b, read twice by silu's backward: computed in
       the epilogue instead, find_gsplits unstoring it when nothing else reads it) */
    const int inl = t != z && mat[t->lix - 1] && !is_leaf(t) && is_elem(t->op) && !is_kernel_op(t) && t->op != OP_QUANT && t->op != OP_RAND &&
                    t->rank == R && t->dt == NT_F32 && !L->absorb[t->lix - 1] && !L->ep[t->lix - 1] && !L->gp[t->lix - 1] && gs_reach(t, z, H, 0);
    if (t != z && !inl && (mat[t->lix - 1] || is_leaf(t))) {
        if (nwc_numel(t) * 8 < n) return 0;   /* (small: a bias) */
        if (t->rank != R) return -1;
        for (int d = 0; d < R - 1; d++)
            if (t->shape[d] != z->shape[d]) return -1;
        if (t->op != OP_MATMUL || t->shape[R - 1] != H) return 0;   /* (a same-row buffer: h, read through its slices) */
        /* (the GEMM, read at its own column: through one pad of the last axis, no slice) */
        if (is_leaf(t) || pads != 1 || sl || (*y && *y != t)) return -1;
        *y = (nt_node *)t, *halves |= 4;   /* (4: reached under the current pad) */
        return 0;
    }
    if (t != z) seen[(*ns)++] = t;
    if (t->op == OP_EXPAND || t->op == OP_RESHAPE) return nwc_numel(t->in[0]) * 8 < n ? 0 : -1;
    if (t->rank != R) return -1;
    if (t->op == OP_PAD || t->op == OP_SLICE) {
        for (int d = 0; d < R - 1; d++)
            if (t->a[d] != 0 || t->shape[d] != t->in[0]->shape[d]) return -1;
        if (t->op == OP_SLICE) return gs_walk(L, mat, t->in[0], z, n, H, pads, sl + 1, y, halves, seen, ns, depth + 1);
        if (pads || sl || t->shape[R - 1] != 2 * H || t->in[0]->shape[R - 1] != H || (t->a[R - 1] != 0 && t->a[R - 1] != H)) return -1;
        const int h0 = *halves & 4;
        *halves &= ~4;
        if (gs_walk(L, mat, t->in[0], z, n, H, 1, 0, y, halves, seen, ns, depth + 1) < 0) return -1;
        if (*halves & 4) *halves |= t->a[R - 1] ? 2 : 1;
        *halves = (*halves & ~4) | h0;
        return 0;
    }
    if (!is_elem(t->op) || is_kernel_op(t) || t->op == OP_QUANT || t->op == OP_RAND) return -1;
    for (int k = 0; k < t->nin; k++)
        if (gs_walk(L, mat, t->in[k], z, n, H, pads, sl, y, halves, seen, ns, depth + 1) < 0) return -1;
    return 0;
}
static void find_gsplits(lw *L, int *mat, int nr, nt_node *const *roots)
{
    const char *e = getenv("NWC_NO_GSPLIT"), *gm = getenv("NWC_GEMM");
    const int n = L->g.n;
    L->gs = calloc((size_t)n, sizeof *L->gs);
    const int lg = getenv("NWC_GPAIR_LOG") != nullptr;
    if (L->p->backend != BK_GPU || (e && strcmp(e, "0")) || !gm || strcmp(gm, "bf16")) return;
    for (int i = 0; i < n; i++) {
        nt_node *z = L->g.list[i];
        if (!mat[i] || L->absorb[i] || L->ep[i] || L->gp[i] || is_leaf(z) || is_kernel_op(z) || !is_elem(z->op) || z->op == OP_QUANT ||
            z->dt != NT_F32 || z->rank < 2 || z->rank > 4)
            continue;
        const int R = z->rank;
        if (z->shape[R - 1] % 2) continue;
        const int64_t H = z->shape[R - 1] / 2;
        const nt_node *seen[64];
        int ns = 0, halves = 0;
        nt_node *y = nullptr;
        const int w = H < 8 ? -2 : gs_walk(L, mat, z, z, nwc_numel(z), H, 0, 0, &y, &halves, seen, &ns, 0);
        if (!y || w < 0 || (halves & 3) != 3) continue;
        const int c = y->lix - 1;
        int inr = 0;   /* (the stored maps it would compute: none a step output) */
        for (int s = 0; s < ns; s++)
            for (int r = 0; r < nr; r++) inr |= mat[seen[s]->lix - 1] && roots[r] == seen[s];
        if (inr) continue;
        int ok = !L->absorb[c] && !L->ep[c] && !L->gs[c] && y->dt == NT_F32 && !y->a[0] && !(y->a[4] > 0 && y->a[5] != NWC_W_BF16 && !mx_split_ok(y)) && !getenv("NWC_NO_GEMM") &&
                 !getenv("NWC_GEMM_MX") && !mm_tiny(y) && !dconv_ok(L, y) && !mm_sym(y) && !mm_bcast(y->in[0], R);
        for (int j = 0; j < n && ok; j++) ok = L->gp[j] != c + 1 && L->gs[j] != c + 1;
        for (int r = 0; r < nr && ok; r++) ok = roots[r] != y;
        /* (nothing outside z's expression reads y or the nodes between that depend on it: a map of h alone, sigmoid(a), is
           shared with the forward's SwiGLU, each computing it) */
        for (int j = 0; j < n && ok; j++) {
            const nt_node *u = L->g.list[j];
            if (u == z || is_leaf(u)) continue;
            int inside = 0;
            for (int s = 0; s < ns && !inside; s++) inside = seen[s] == u;
            if (inside) continue;
            for (int k = 0; k < u->nin && ok; k++) {
                ok = u->in[k] != y;
                for (int s = 0; s < ns && ok; s++) ok = u->in[k] != seen[s] || !gs_reach(seen[s], z, H, 0);
            }
        }
        if (lg) fprintf(stderr, "nwc gsplit: node %d (%lld x %lld) of GEMM %d: %s (absorb %d ep %d dt %d a0 %lld tiny %d dconv %d sym %d bcast %d)\n", i,
                        (long long)(nwc_numel(z) / (2 * H)), (long long)(2 * H), c, ok ? "split" : "not eligible", L->absorb[c], L->ep[c], (int)y->dt, (long long)y->a[0],
                        mm_tiny(y), dconv_ok(L, y), mm_sym(y), mm_bcast(y->in[0], R));
        if (!ok) continue;
        L->gs[i] = c + 1, mat[c] = 0;
        for (int s = 0; s < ns; s++) mat[seen[s]->lix - 1] = 0;
    }
}

/* NWC_GEMM=bf16 (auto's): a tensor an elementwise map writes and only bf16 GEMMs read (through views) is stored bf16. Each GEMM
   rounds its f32 operand to bf16, nearest even, as the store does (mxq.inc nwc_bfc): the same operands to the bit, half the bytes
   kept and read. Training keeps such tensors for the weight gradient: winding's SwiGLU product (fc2's input) and the norms feeding
   qkv and fc1 at 192^3, stored f32 for the backward. On by default (NWC_GEMM_BF16_STORE=0: off): winding 192^3 train stashes
   1.22 GB less (live peak 34.4 -> 33.2 GB on the RTX PRO 4500), the losses the same bits; its kernel time 6980 -> 6985 ms on
   the RTX 5060 Ti at mcc cc8e81e (own SASS's bf16-operand GEMMs ran 1.7-2.5x slower before microc's pxshared, now at par) */
/* A block-scaled GEMM's reader takes it bf16 too (NWC_GEMM_BF16_STORE_MX=0: not): its pre-pass reads half the bytes (the K = 3456
   operand of megadv's fc2, its SwiGLU product, 382 MB f32), at the cost of rounding twice (f32 -> bf16 -> e4m3 / e2m1: four or
   more bits finer than the codes, a tie at most moved one code) */
/* A sum over it (a bias's gradient: megadv fc1's, of the SwiGLU backward's [27658][6912]) is a reader too when a block-scaled GEMM
   reads it (the GEMMs round it to e4m3 anyway; the sum of its bf16 values in f32): else that f32 tensor is read twice by the
   rounding pre-passes, 765 MB each (NWC_GEMM_BF16_STORE_SUM=0: not; the bf16 recipe's tensors as before) */
static int gemm_bf16_reader_r(const lw *L, const int *mat, const nt_node *t, int depth, int *nmx, int *nsum);
static int gemm_bf16_reader(const lw *L, const int *mat, const nt_node *t, int depth)
{
    int nmx = 0, nsum = 0;
    const int ok = gemm_bf16_reader_r(L, mat, t, depth, &nmx, &nsum);
    return ok && (!nsum || nmx);
}
static int gemm_bf16_reader_r(const lw *L, const int *mat, const nt_node *t, int depth, int *nmx, int *nsum)
{
    const char *gx = getenv("NWC_GEMM_MX"), *bm = getenv("NWC_GEMM_BF16_STORE_MX"), *es = getenv("NWC_GEMM_BF16_STORE_SUM");
    const int mxok = !(bm && !strcmp(bm, "0")), sok = !(es && !strcmp(es, "0"));
    int nu = 0, ok = 1;
    for (int j = t->lix; ok && j < L->g.n; j++) {
        const nt_node *u = L->g.list[j];
        for (int k = 0; ok && k < u->nin; k++) {
            if (u->in[k] != t) continue;
            nu++;
            if (u->op == OP_RESHAPE || u->op == OP_PERMUTE)   /* (a view the GEMM's operand expression reads through) */
                ok = depth < 4 && !mat[j] && L->slot[j] < 0 && gemm_bf16_reader_r(L, mat, u, depth + 1, nmx, nsum);
            else if (u->op == OP_SUM && sok)
                (*nsum)++;
            else {
                ok = u->op == OP_MATMUL && u->dt == NT_F32 && !u->a[0] && !mm_tiny(u) && (mxok || !(gx && *gx)) &&
                     (mxok || !(u->a[4] > 0 && (u->a[5] == NWC_W_E4M3 || u->a[5] == NWC_W_DEF || u->a[5] == NWC_W_NV4)));
                *nmx += ok && ((gx && *gx) || (u->a[4] > 0 && (u->a[5] == NWC_W_E4M3 || u->a[5] == NWC_W_DEF || u->a[5] == NWC_W_NV4)));
            }
        }
    }
    return ok && nu == L->g.users[t->lix - 1] && nu > 0;
}
/* NWC_BF16_STORE_MLP (lossy, an A/B): 1: a GEMM's own output (winding's fc1, its bias in the epilogue: 3.8 GB stashed f32 at
   192^3) stored bf16 when only maps, views, slices and GEMMs read it (each load decodes it, nwc_ldbf); 2: also a GEMM's
   elementwise successor (the residual stream's adds) */
static int map_reader(const lw *L, const int *mat, const nt_node *t, int depth)
{
    int nu = 0, ok = 1;
    for (int j = t->lix; ok && j < L->g.n; j++) {
        const nt_node *u = L->g.list[j];
        for (int k = 0; ok && k < u->nin; k++) {
            if (u->in[k] != t) continue;
            nu++;
            if (u->op == OP_RESHAPE || u->op == OP_PERMUTE || u->op == OP_SLICE)
                ok = depth < 4 && (mat[j] ? !is_kernel_op(u) : L->slot[j] < 0 && map_reader(L, mat, u, depth + 1));
            else ok = (is_elem(u->op) && !is_kernel_op(u)) || u->op == OP_MATMUL;
        }
    }
    return ok && nu == L->g.users[t->lix - 1] && nu > 0;
}
static int after_gemm(const nt_node *t)
{
    for (int k = 0; k < t->nin; k++)
        if (t->in[k]->op == OP_MATMUL) return 1;
    return 0;
}
int nwc_gemm_bf16_last, nwc_store_bf16_last;   /* (the last lowering's tensors stored so: tests) */
static void gemm_bf16_store(lw *L, const int *mat, int nr, nt_node *const *roots)
{
    jprog *p = L->p;
    nwc_gemm_bf16_last = 0;
    const char *e = getenv("NWC_GEMM_BF16_STORE"), *gm = getenv("NWC_GEMM"), *em = getenv("NWC_BF16_STORE_MLP");
    const int on = !e || strcmp(e, "0"), mlp = em ? atoi(em) : 0;
    if (p->backend != BK_GPU || !(on || mlp) || !gm || strcmp(gm, "bf16")) return;
    for (int i = 0; i < L->g.n; i++) {
        nt_node *t = L->g.list[i];
        const int s = L->slot[i];
        const int mm = mlp && t->op == OP_MATMUL && !mm_tiny(t) && !t->a[0];   /* (a GEMM's own output: fc1's, its bias in the epilogue) */
        if (s < 0 || !mat[i] || is_leaf(t) || (!mm && (is_kernel_op(t) || !is_elem(t->op))) || t->dt != NT_F32 || p->slot[s].kind != SB_TEMP || p->slot[s].cl ||
            p->slot[s].dt != NT_F32 || L->ep[i] || L->absorb[i] || L->stat_of[i] >= 0 || L->vst_of[i] >= 0 || L->m2_of[i] >= 0 || L->qsum[i] >= 0 ||
            (L->bfm && L->bfm[i]) || (L->fq && L->fq[i]) || (L->sq && L->sq[i]))
            continue;
        int root = 0;
        for (int r = 0; r < nr; r++) root |= roots[r] == t;
        if (root) continue;
        if (!(on && gemm_bf16_reader(L, mat, t, 0))) {
            if (!(mlp && (mm || (mlp > 1 && after_gemm(t))) && map_reader(L, mat, t, 0))) continue;
            p->slot[s].dt = (nt_dtype)ST_BF16, nwc_gemm_bf16_last++;
            nwc_remark("lower", 3, p, -1, t, "storage", -1, "(NWC_BF16_STORE_MLP=1: an A/B)", "stored bf16 (lossy): a GEMM's elementwise successor");
            continue;
        }
        p->slot[s].dt = (nt_dtype)ST_BF16, nwc_gemm_bf16_last++;
        nwc_remark("lower", 3, p, -1, t, "storage", -1, "(NWC_GEMM_BF16_STORE, the default; =0 off)", "stored bf16: read only by bf16 GEMMs, which round it so");
    }
}

/* a paired GEMM's output (find_gpairs: fc1's SwiGLU product) read only as the A operand of block-scaled e4m3 GEMMs (fc2):
   stored MX e4m3 row-major (a scale byte a 32 of its last axis, after the codes; cl 0) by the paired epilogue itself
   (emit.c gemm_mxst), which fc2 reads as it lies (emit.c gemm_qd) - not bf16 that fc2's pre-pass read back and rounded again.
   The same bits (the epilogue rounds to bf16 first). The ViT block's fc1 -> fc2 of mega's ink window, 13829 x 3456.
   NWC_GEMM_MXST=0: off */
int nwc_gemm_mxst_last;
static void gemm_mx_store(lw *L, const int *mat, int nr, nt_node *const *roots)
{
    jprog *p = L->p;
    nwc_gemm_mxst_last = 0;
    const char *e = getenv("NWC_GEMM_MXST"), *gm = getenv("NWC_GEMM"), *lg = getenv("NWC_GEMM_MXST_LOG");
    if (p->backend != BK_GPU || !L->gp || (e && !strcmp(e, "0")) || !gm || strcmp(gm, "bf16") || !nwc_gpu_has(GPU_MXMMA) || getenv("NWC_GEMM_MX")) return;
    for (int i = 0; i < L->g.n; i++) {
        if (!L->gp[i]) continue;
        nt_node *t = L->g.list[i];
        const nt_node *y = L->g.list[L->gp[i] - 1];
        const int s = L->slot[i], R = t->rank;
        const int64_t H = t->shape[R - 1];
        /* (fc1 on the block-scaled ring - its epilogue's tile in the ring's shared memory - its A e4m3, no stochastic rounding) */
        int ok = s >= 0 && mat[i] && p->slot[s].kind == SB_TEMP && !p->slot[s].cl && (p->slot[s].dt == NT_F32 || (int)p->slot[s].dt == ST_BF16) &&
                 H % 32 == 0 && y->a[4] > 0 && y->a[5] == NWC_W_E4M3 && (y->a[1] & 15) <= 1 && !y->a[6] && !y->a[0];
        for (int r = 0; r < nr && ok; r++) ok = roots[r] != t;
        int nu = 0;
        for (int j = i + 1; ok && j < L->g.n; j++) {
            const nt_node *u = L->g.list[j];
            for (int k = 0; ok && k < u->nin; k++)
                if (u->in[k] == t)
                    nu++, ok = k == 0 && u->op == OP_MATMUL && u->dt == NT_F32 && !u->a[0] && !mm_tiny(u) && u->a[4] > 0 && u->a[5] == NWC_W_E4M3 &&
                               (u->a[1] & 15) <= 1 && !u->a[6];
        }
        ok &= nu > 0 && nu == L->g.users[i];
        if (lg) fprintf(stderr, "nwc gemm mxst: node %d [.. x %lld], GEMM %d: %s (readers %d of %d)\n", i, (long long)H, L->gp[i] - 1, ok ? "stored mx8" : "not", nu, L->g.users[i]);
        if (!ok) continue;
        p->slot[s].dt = (nt_dtype)ST_MX8, nwc_gemm_mxst_last++;
        nwc_remark("lower", 3, p, -1, t, "storage", -1, "(NWC_GEMM_MXST, the default; =0 off)", "stored MX e4m3 by its GEMM's paired epilogue: read only by e4m3 GEMMs' A");
    }
}

/* NWC_STORE_BF16: every reader of t decodes its loads by the slot's format (through views not materialised: reshape, permute,
   slice, pad; a materialised view is a map) */
static int store_reader(const lw *L, const int *mat, const nt_node *t, int depth, int wide)
{
    int nu = 0, ok = 1;
    /* (an attention in bf16 rounds its q, k and v to bf16 in its tiles anyway. NWC_STORE_BF16_ATTN=0: they stay f32) */
    const char *ae = getenv("NWC_STORE_BF16_ATTN"), *ag = getenv("NWC_GEMM");
    const int attn16 = !(ae && !atoi(ae)) && ag && !strcmp(ag, "bf16");
    for (int j = t->lix; ok && j < L->g.n; j++) {
        const nt_node *u = L->g.list[j];
        for (int k = 0; ok && k < u->nin; k++) {
            if (u->in[k] != t) continue;
            nu++;
            if (wide && (u->op == OP_RESHAPE || u->op == OP_PERMUTE || u->op == OP_SLICE || u->op == OP_PAD || u->op == OP_EXPAND) && !is_leaf(u))
                ok = mat[j] ? !is_kernel_op(u) : depth < 6 && L->slot[j] < 0 && store_reader(L, mat, u, depth + 1, wide);
            else if ((u->op >= OP_NEG && u->op <= OP_WHERE && !is_kernel_op(u)) || u->op == OP_SUM || u->op == OP_AMAX || is_qst(u))
                ok = 1;
            else
                ok = wide && ((u->op == OP_MATMUL && u->dt == NT_F32 && !mm_tiny(u)) || (u->op == OP_CONV && k == 0) ||
                              u->op == OP_CONV_BWD_DATA || u->op == OP_CONV_BWD_WEIGHT || ((u->op == OP_ATTN || u->op == OP_ATTN_BWD) && k < 3 && attn16));
        }
    }
    return ok && nu == L->g.users[t->lix - 1] && nu > 0;
}

static int sum_ok(void)   /* (NWC_STORE_BF16_SUM=1: a reduction's output too - a 2x upsample's backward, axis by axis) */
{
    static int on = -1;
    if (on < 0) on = getenv("NWC_STORE_BF16_SUM") && atoi(getenv("NWC_STORE_BF16_SUM"));
    return on;
}
static int store16;
void nt_store16(int on) { store16 = on; }
static int s16_now(void)
{
    const char *g = getenv("NWC_GEMM");
    return store16 && g && !strcmp(g, "bf16");
}
/* a switch of NWC_EPI_ALL's, NWC_GNFUSE_MX's or NWC_SQ's kind: the environment's, else what an 8-bit program (nt_store16(NT_S16_MX)) wants */
static const char *mx_switch(const char *name, const char *mx)
{
    const char *e = getenv(name);
    return e ? e : store16 == NT_S16_MX && s16_now() ? mx : nullptr;
}
/* a Winograd conv's products in f16 (kern whf: set here, once, for the conv and its packed weights; conv_cu.c, "Winograd's
   products in f16"): NWC_WINO_F16, else nt_store16's, but not on Ampere and Ada, where bf16's are faster */
static int nwc_wino_f16(void)
{
    const char *e = getenv("NWC_WINO_F16");
    return e ? strcmp(e, "0") != 0 : s16_now() && nwc_gpu_arch() >= 1000;
}
/* the nodes that are fields of 1 to 3 channels: [n][c < 4][d][h][w], and what elementwise ops and views make of one in a shape without a
   channel axis: a net's answer brought to [d][h][w], less its label there, is the loss's field still (a winding net's: the loss 1 % up). Not one
   that an expand gives to 4 channels or more: a norm's mask of the cells that hold scan, times the map, is a map (12.9 GB of f32 at 1024^3) */
static char *few_mark(const lw *L)
{
    const char *e = getenv("NWC_STORE_BF16_FEW");
    char *few = calloc((size_t)L->g.n + 1, 1);
    for (int j = 0; j < L->g.n && !(e && atoi(e)); j++) {
        const nt_node *t = L->g.list[j];
        const int view = t->op >= OP_RESHAPE && t->op <= OP_FLIP, ew = t->op >= OP_NEG && t->op <= OP_WHERE && !is_kernel_op(t);
        if (t->rank == 5) few[j] = t->shape[1] < 4;
        else for (int k = 0; (view || ew) && !is_leaf(t) && k < t->nin; k++) {
            const nt_node *u = t->in[k];
            const int a = u->lix - 1;
            few[j] |= a >= 0 && a < j && L->g.list[a] == u && few[a] && (view ? t->op != OP_EXPAND || nwc_numel(t) < 4 * nwc_numel(u) : nwc_numel(u) == nwc_numel(t));
        }
    }
    return few;
}
/* NWC_STORE_BF16: why node i's buffer stays f32 (a short reason), or null: stored bf16 */
static const char *store_skip(lw *Lp, const int *mat, nt_node *const *roots, int nr, int i, double mb, int wide, int sbc)
{
    lw L = *Lp;   /* (read only) */
    const jprog *p = L.p;
    nt_node *t = L.g.list[i];
    const int s = L.slot[i];
    const char *gm = getenv("NWC_GEMM");
    /* (a direct conv's output, or the map its epilogue computes - find_epis, L.ep: a data gradient plus the skip path's,
       ink ft's 7.2 GB f32 [1,32,384^3] at the peak - its stores rounded by the conv's epilogue: kern qo) */
    const nt_node *y = L.ep[i] > 0 ? L.g.list[L.ep[i] - 1] : t;
    const int cv = wide && sbc && gm && !strcmp(gm, "bf16") && dconv_fwd(&L, y) && !conv_fma(&L, y) && !y->smask && s >= 0 &&
                   (!p->slot[s].cl || p->slot[s].cl >= t->shape[1]);
    const int prod = (t->op >= OP_NEG && t->op <= OP_WHERE && !is_kernel_op(t)) || (wide && t->op == OP_SUM && sum_ok()) || (wide && t->op == OP_MATMUL && !mm_tiny(t) && !t->a[0]) || cv;
    if (s < 0 || is_leaf(t) || p->slot[s].kind != SB_TEMP || p->slot[s].dt != NT_F32 || t->dt != NT_F32) return "kind";
    if (t->op == OP_QUANT || !prod) return "producer";
    if ((p->slot[s].cl && !wide) || t->rank < (wide ? 2 : 4) || (double)nwc_numel(t) * 4 < mb) return "size";
    /* (1 to 3 channels: a loss's fields, not features - a phase, its neighbours' differences, a direction. bf16's 8 bits are noise
       in a difference of neighbours, and the memory is small. NWC_STORE_BF16_FEW=1: rounded too, as before) */
    if (L.few && L.few[i]) return "few channels";
    if ((L.ep[i] && !(L.ep[i] > 0 && cv)) || L.absorb[i]) return "fused";
    if (L.stat_of[i] >= 0 || L.vst_of[i] >= 0 || L.m2_of[i] >= 0 || L.qsum[i] >= 0) return "stats";
    if ((L.gp && L.gp[i]) || (L.gs && L.gs[i]) || (L.bfm && L.bfm[i]) || (L.fq && L.fq[i]) || (L.sq && L.sq[i])) return "format";
    if (L.upd && L.upd[i]) return "update";
    for (int r = 0; r < nr; r++)
        if (roots[r] == t) return "root";
    return store_reader(&L, mat, t, 0, wide) ? nullptr : "readers";
}

/* NWC_KDUMP=1: each kernel, its output and the slots it reads (the node each holds, dtype, elements), to stderr */
static void kdump_slot(const jprog *p, int s)
{
    static const char *const kn[] = {"temp", "in", "param", "ext"};
    const jslot *q = &p->slot[s];
    const nt_node *t = q->node;
    const int qd = (int)q->dt;   /* (an nt_dtype or a stored format, ST_*) */
    const char *dt = qd == ST_BF16 ? "bf16" : qd == ST_MX8 ? "mx8" : qd == ST_MX4 ? "mx4" : qd == NT_F32 ? "f32" : "i";
    fprintf(stderr, " s%d:%s:%s:%s%s:%lld", s, kn[q->kind], t ? nwc_op_name[t->op] : "?", dt, q->cl ? "cl" : "", (long long)q->numel);
    if (t && t->nin) {
        fprintf(stderr, "(");
        for (int i = 0; i < t->nin; i++) fprintf(stderr, "%s%s", i ? "," : "", nwc_op_name[t->in[i]->op]);
        fprintf(stderr, ")");
    }
}
static void kdump(const jprog *p)
{
    static const char *const kk[] = {"map", "scatter", "mx4", "gemm", "conv", "convw", "qst", "attn"};
    int *s = malloc(sizeof *s * (size_t)(p->nslot + 1));
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        int nop[OP_COUNT + 16] = {0};
        for (int e = 0; e < k->p.n; e++) nop[k->p.x[e].k]++;
        fprintf(stderr, "K%d %s red%d xn%d ld%d out", i, kk[k->kind], k->nred, k->p.n, nop[X_LOAD]);
        kdump_slot(p, k->out);
        for (int j = 0; j < k->nxo; j++) kdump_slot(p, k->xo[j]);
        fprintf(stderr, " <-");
        const int n = nwc_kslots(p, k, s);
        for (int j = 0; j < n; j++)
            if (s[j] != k->out) kdump_slot(p, s[j]);
        fprintf(stderr, "\n");
    }
    free(s);
}

/* ---- horizontal fusion (GPU): maps whose kernels are the same text but for their buffers, and independent of each other
   (a parameter's optimiser step and the same-shaped ones of the others: foreach), run as one launch, member m at blockIdx.y m.
   A later kernel joins an earlier one's launch when nothing in between writes what it reads or touches what it writes, nor
   does a member already there. Only maps of at most 4 MB of buffers; not maps whose outputs are cleared first (split
   reductions), nor 2D or 3D grids. NWC_HFUSE=0: off ---- */
enum { HF_MAXM = 32, HF_MAXS = 192 };
typedef struct { char *sig; uint64_t h; int no, *sl; int nr, nw, *rd, *wr; } hfk;
static int hf_id(char c) { return c == '_' || (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z'); }
/* the text with each buffer b<slot> of the body renamed by its order of appearance; sl the slots in that order */
static char *hf_norm(const jprog *p, const char *src, int **slp, int *nop)
{
    const char *body = strstr(src, ") {\n");
    if (!body || strstr(src, "blockIdx.y") || strstr(src, "blockIdx.z") || strstr(src, "gridDim.y") || strstr(src, "gridDim.z")) return nullptr;
    size_t cap = strlen(body) + 64 * 8 + 1, n = 0;
    char *o = malloc(cap);
    int *sl = malloc(sizeof *sl * 260), no = 0;
    for (const char *q = body; *q;) {
        if (*q == 'b' && (q == body || !hf_id(q[-1])) && q[1] >= '0' && q[1] <= '9') {
            char *e;
            const long v = strtol(q + 1, &e, 10);
            if (!hf_id(*e)) {
                int i = 0;
                while (i < no && sl[i] != v) i++;
                if (i == no) {
                    if (no == 256) { free(o), free(sl); return nullptr; }
                    sl[no++] = (int)v;
                }
                if (n + 32 > cap) o = realloc(o, cap *= 2);
                n += (size_t)snprintf(o + n, 32, "b@%d:%d", i, (int)p->slot[v].dt);
                q = e;
                continue;
            }
        }
        if (n + 2 > cap) o = realloc(o, cap *= 2);
        o[n++] = *q++;
    }
    o[n] = 0;
    *slp = sl, *nop = no;
    return o;
}
/* node e of pool s into pool d (the same variables), hash-consed: what the two share is computed once */
static int x_import(xpool *d, const xpool *s, int e, int *memo)
{
    if (e < 0) return e;
    if (memo[e] >= 0) return memo[e];
    xn n = s->x[e];
    switch (n.k) {
    case X_LOAD: case X_RAND: n.b = x_import(d, s, n.b, memo); break;
    case X_UN: case X_CAST: case X_QUANT: n.a = x_import(d, s, n.a, memo); break;
    case X_BIN: n.a = x_import(d, s, n.a, memo), n.b = x_import(d, s, n.b, memo); break;
    case X_SEL: n.a = x_import(d, s, n.a, memo), n.b = x_import(d, s, n.b, memo), n.c = x_import(d, s, n.c, memo); break;
    default: break;
    }
    return memo[e] = x_node(d, n);
}
/* the slots kernel k may write (conservative: every slot it touches but does not load) */
/* (its outputs: out, the further outputs, the epilogue's sums or partials - sts, which it reads as a parameter, so not by the
   load test below: a QST kernel's channel-sum partials (qsum_partials) were taken as only read, and redfuse moved the kernel
   summing them above it; villawind's loss was NaN once recompute() changed which sums fused) */
static int kouts(const kern *k, int s)   /* (the outputs it surely writes: kwrites, and hfuse's write lists) */
{
    if (s == k->out || (k->wpart && s == k->wpart - 1) || (k->shs1 && s == k->shs1 - 1) || (k->kind == K_CONV && k->q2 && s == k->q2 - 1)) return 1;
    for (int j = 0; j < k->nxo; j++)
        if (s == k->xo[j]) return 1;
    for (int j = 0; j < k->nst; j++)
        if (s == k->sts[j]) return 1;
    return 0;
}
static int kwrites(const jprog *p, const kern *k, int s)
{
    if (kouts(k, s)) return 1;
    for (int e = 0; e < k->p.n; e++)
        if (k->p.x[e].k == X_LOAD && k->p.x[e].a == s) return 0;
    int sl[256];
    const int n = nwc_kslots(p, k, sl);
    for (int j = 0; j < n; j++)
        if (sl[j] == s) return 1;
    return 0;
}
static int kloads(const kern *k, int s)
{
    for (int e = 0; e < k->p.n; e++)
        if (k->p.x[e].k == X_LOAD && k->p.x[e].a == s) return 1;
    return 0;
}
/* the kernels' order (after redfuse and hfuse moved them): a kernel that loads a temporary nothing before it writes, while a
   later kernel does, reads the last step's bytes or another tensor's (redfuse once moved a norm's backward sums above the conv
   adding into the statistics they read: vwt's train finite by luck, NaN once the attention backward's scratch had those
   bytes). And one that no kernel writes at all: a node some fusion took for written by another (find_vnorm gave one conv two
   stored formats, of which it wrote the last; found by nwc fuzz -c, let through here until then).
   NWC_ORDER_CHECK=0: not checked; warn: reported, not fatal */
static void order_check(const jprog *p)
{
    const char *e = getenv("NWC_ORDER_CHECK");
    if (e && !strcmp(e, "0")) return;
    int *fw = malloc(sizeof *fw * (size_t)(p->nslot + 1));
    for (int s = 0; s < p->nslot; s++) fw[s] = p->nk;
    for (int i = p->nk - 1; i >= 0; i--) {
        int sl[256];
        const int n = nwc_kslots(p, &p->k[i], sl);
        for (int j = 0; j < n; j++)
            if (kwrites(p, &p->k[i], sl[j])) fw[sl[j]] = i;
        for (int j = 0; j < p->k[i].nst; j++) fw[p->k[i].sts[j]] = i;
        if (p->k[i].wpart) fw[p->k[i].wpart - 1] = i;
        if (p->k[i].shs1) fw[p->k[i].shs1 - 1] = i;
    }
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        for (int x = 0; x < k->p.n; x++) {
            const int s = k->p.x[x].a;
            if (k->p.x[x].k == X_LOAD && s >= 0 && s < p->nslot && p->slot[s].kind == SB_TEMP && fw[s] > i)
            {
                const int warn = e && !strcmp(e, "warn");
                if (fw[s] == p->nk) {
                    if (!warn) nwc_fail("kernel %d (kind %d) loads temporary s%d, which no kernel writes", i, k->kind, s);
                    fprintf(stderr, "nwc: order: kernel %d (kind %d) loads temporary s%d, which no kernel writes\n", i, k->kind, s);
                    continue;
                }
                if (!warn)
                    nwc_fail("kernel %d (kind %d) loads temporary s%d before kernel %d (kind %d) writes it", i, k->kind, s, fw[s], p->k[fw[s]].kind);
                fprintf(stderr, "nwc: order: kernel %d (kind %d) loads temporary s%d before kernel %d (kind %d) writes it\n", i, k->kind, s, fw[s],
                        p->k[fw[s]].kind);
            }
        }
    }
    free(fw);
}
/* ---- a scatter's exact sums in chunks ----
   A GPU scatter (a gather's gradient) adds into 24 bytes of 128-bit fixed point a target (emit.c), the whole output's at once:
   6x the output, live at the backward's peak. The full winding net's training at 192^3: one [1,32,192^3] scatter's 5.4 GB of its
   37.5 GB live peak. Over NWC_MEM_SCATTER_MB (default 256; 0: never) of scratch it runs in chunks of targets, each a kernel
   adding the sources whose target falls in its range and finishing those (the sources evaluated once a chunk), each chunk's
   scratch its own slot: the planner shares their bytes, one chunk's live at a time. The sums are the same integers. */
static int scatter_exact(const kern *k)
{
    const char *e = getenv("NWC_SCATTER_ATOMIC");
    return !(e && strcmp(e, "0")) && k->hm <= 1;
}
static void scatter_chunks(jprog *p)
{
    const char *e = getenv("NWC_MEM_SCATTER_MB");
    const double lim = (e ? atof(e) : 256) * 1e6;
    if (lim <= 0) return;
    int nk2 = 0;
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        const int64_t n = p->slot[k->out].numel;
        nk2 += k->kind == K_SCATTER && scatter_exact(k) && 24.0 * (double)n > lim ? (int)((24.0 * (double)n + lim - 1) / lim) + 1 : 1;
    }
    if (nk2 == p->nk) return;
    kern *K = calloc((size_t)nk2 + 1, sizeof *K);
    int w = 0;
    for (int i = 0; i < p->nk; i++) {
        kern *k = &p->k[i];
        const int64_t n = p->slot[k->out].numel;
        if (!(k->kind == K_SCATTER && scatter_exact(k) && 24.0 * (double)n > lim)) { K[w++] = *k; continue; }
        const int nc = (int)((24.0 * (double)n + lim - 1) / lim);
        const int64_t step = (n + nc - 1) / nc;
        int64_t dn = 1;
        for (int d = 0; d < k->rank; d++) dn *= k->shape[d];
        /* (sources few against the scratch (8 bytes each under the chunk's): their values and targets evaluated once, a map
           storing them, each chunk reading them back. Winding's at 128^3, 7 chunks each evaluating the sources: +18 ms a step) */
        const char *pe = getenv("NWC_MEM_SCATTER_PRE");
        const int pre = !(pe && !strcmp(pe, "0")) && 8.0 * (double)dn <= lim && n < ((int64_t)1 << 31) && k->rank <= NT_MAXDIM;
        int vs = -1, is = -1;
        if (pre) {
            vs = new_slot(p, NT_F32, dn), is = new_slot(p, NT_I32, dn);
            kern m = *k;
            x_clone(&m.p, &k->p);
            m.kind = K_MAP, m.out = vs, m.aux = -1, m.nxo = 1, m.xo[0] = is, m.xr[0] = k->aux, m.part = 0;
            m.lop = k->lop ? strdup(k->lop) : nullptr;
            m.rbytes = k->rbytes - 4.0 * (double)n + 8.0 * (double)dn;
            K[w++] = m;
        }
        for (int c = 0; c < nc; c++) {
            kern q = *k;
            if (pre) {   /* (a pool of its own: the value and the target loaded at the domain's flat index) */
                if (c) q.lop = k->lop ? strdup(k->lop) : nullptr;
                else x_free(&k->p);
                q.p = (xpool){0};
                memcpy(q.p.vext, k->p.vext, sizeof q.p.vext);
                q.p.prog = p;
                int f = x_ci(&q.p, 0);
                for (int d = 0; d < q.rank; d++) f = x_bin(&q.p, B_ADD, x_bin(&q.p, B_MUL, f, x_ci(&q.p, q.shape[d])), x_var(&q.p, d));
                q.root = x_load(&q.p, vs, f), q.aux = x_load(&q.p, is, f);
                q.rbytes = 8.0 * (double)dn + 4.0 * (double)n / nc;
            } else {
                if (c) x_clone(&q.p, &k->p), q.lop = k->lop ? strdup(k->lop) : nullptr;
                q.rbytes = k->rbytes / nc + (double)n / nc * 4;   /* (roofline: the sources each chunk, its share of the targets) */
            }
            q.slo = (int64_t)c * step, q.sn = n - q.slo < step ? n - q.slo : step;
            K[w++] = q;
        }
    }
    free(p->k);
    p->k = K, p->nk = w;
}

/* ---- assignments in place ----
   An assignment's value (nt_assign: the optimiser's new parameter and moments) was a temporary kept in the arena to the end of
   the step and then copied over the parameter: AdamW's three per parameter, 12 bytes a parameter of arena at the step's end and
   as many bytes copied. Its writer stores it into the parameter itself instead when that is the same: a map without a
   reduction, row-major, of the parameter's f32 elements, the last kernel to read the parameter, and reading it (if at all)
   only at the element it writes (checked by evaluating each load's index at the domain's corners and at pseudo-random points:
   the indices are affine in the variables, or divisions and remainders of them). Kernels after it read the new value where
   they read the assignment's temporary; the root names the parameter's slot, so the runtime copies nothing (jit.c dstp). Not
   for data-parallel steps, nor a parameter that is also an output or read. Timed runs (the schedule search, joint.c's
   calibration) bind such a parameter to a scratch copy (jslot wr). NWC_MEM_INPLACE=0: not */
int nwc_mem_inplace_last;   /* (tests: the assignments the last program makes in place) */
static uint64_t ip_rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
int nwc_same_index(const kern *k, int ps)   /* kernel k, a map, reads slot ps only at the element it writes */
{
    uint64_t seed = 12345;
    for (int t = 0; t < 40; t++) {
        int64_t var[NT_MAXDIM + 8] = {0}, flat = 0;
        for (int d = 0; d < k->rank; d++) {
            const int64_t n = k->shape[d];
            var[d] = t == 0 ? 0 : t == 1 ? n - 1 : t < 2 + k->rank ? (d == t - 2 ? n - 1 : 0) : (int64_t)(ip_rng(&seed) % (uint64_t)n);
            flat = flat * n + var[d];
        }
        for (int e = 0; e < k->p.n; e++) {
            const xn *x = &k->p.x[e];
            if (x->k != X_LOAD || x->a != ps) continue;
            int ok = 1;
            if (ieval(&k->p, x->b, var, &ok) != flat || !ok) return 0;
        }
    }
    return 1;
}
static void assign_inplace(jprog *p)
{
    const char *e = getenv("NWC_MEM_INPLACE");
    nwc_mem_inplace_last = 0;
    if ((e && !strcmp(e, "0")) || p->nrep > 1) return;
    const int nk = p->nk, ns = p->nslot;
    int *map = malloc(sizeof *map * (size_t)(ns + 1)), done = 0;
    for (int s = 0; s < ns; s++) map[s] = -1;
    /* each slot's kernels (ascending), made once: asked per assignment over every kernel it was roots x kernels kslots calls,
       ~9M for winding train (2000 assignments, 4600 kernels) and most of its first step's host time */
    int *ucnt = calloc((size_t)ns + 2, sizeof *ucnt), *uat, *ul, sl[256];
    for (int i = 0; i < nk; i++) {
        const int n = nwc_kslots(p, &p->k[i], sl);
        for (int j = 0; j < n; j++) ucnt[sl[j] + 1]++;
    }
    for (int s = 0; s < ns; s++) ucnt[s + 1] += ucnt[s];
    uat = malloc(sizeof *uat * (size_t)(ns + 1)), ul = malloc(sizeof *ul * (size_t)(ucnt[ns] + 1));
    memcpy(uat, ucnt, sizeof *uat * (size_t)(ns + 1));
    for (int i = 0; i < nk; i++) {
        const int n = nwc_kslots(p, &p->k[i], sl);
        for (int j = 0; j < n; j++) ul[uat[sl[j]]++] = i;
    }
    free(uat);
    int *params = malloc(sizeof *params * (size_t)(ns + 1)), npar = 0;
    for (int s = 0; s < ns; s++)
        if (p->slot[s].kind == SB_PARAM) params[npar++] = s;
    for (int r = 0; r < p->nroot; r++) {
        jroot *ro = &p->root[r];
        const int rs = ro->slot;
        const jslot *q = &p->slot[rs];
        if (ro->kind != 1 || !ro->target || q->kind != SB_TEMP || (int)q->dt != (ro->target->pbf ? ST_BF16 : NT_F32) || q->cl || q->numel != nwc_numel(ro->target)) continue;
        int ps = -1;
        for (int i = 0; i < npar && ps < 0; i++)
            if (p->slot[params[i]].node == ro->target && !p->slot[params[i]].wr) ps = params[i];
        if (ps < 0 || p->slot[ps].numel != q->numel) continue;
        int ok = 1;
        for (int j = 0; j < p->nroot && ok; j++) ok = j == r || (p->root[j].slot != ps && p->root[j].slot != rs);
        int w = -1, nw = 0;
        for (int u = ucnt[rs]; u < ucnt[rs + 1] && ok; u++)   /* (a kernel writing rs touches it) */
            if (kouts(&p->k[ul[u]], rs)) w = ul[u], nw++;
        if (!ok || nw != 1) continue;
        const kern *k = &p->k[w];
        int64_t dn = 1;
        for (int d = 0; d < k->rank; d++) dn *= k->shape[d];
        if (k->kind != K_MAP || k->redop != R_NONE || k->nred || k->part || k->wpart || k->nst || k->hm > 1 || k->ar || k->dw || dn != q->numel) continue;
        for (int u = ucnt[ps]; u < ucnt[ps + 1] && ok; u++) {
            const int i = ul[u];
            ok = i < w || (i == w && nwc_same_index(k, ps));
        }
        for (int u = ucnt[rs]; u < ucnt[rs + 1] && ok; u++) {
            const int i = ul[u];
            ok = i >= w && p->k[i].kind == K_MAP && p->k[i].hm <= 1;
        }
        if (!ok) continue;
        map[rs] = ps, ro->slot = ps, p->slot[ps].wr = 1, done++;
    }
    free(ucnt), free(ul), free(params);
    if (done)
        for (int i = 0; i < nk; i++) {
            kern *k = &p->k[i];
            int any = 0;
            const int n = nwc_kslots(p, k, sl);
            for (int j = 0; j < n; j++) any |= map[sl[j]] >= 0;
            if (!any) continue;
            xpool q;
            x_remap(&q, &k->p, map);
            x_free(&k->p);
            k->p = q;
            if (map[k->out] >= 0) k->out = map[k->out];
            for (int j = 0; j < k->nxo; j++)
                if (map[k->xo[j]] >= 0) k->xo[j] = map[k->xo[j]];
        }
    nwc_mem_inplace_last = done;
    free(map);
}
/* sibling channel reductions (emit.c nwc_cu_chred: a norm's backward sums dy, dy x^ of the same recomputed dy; a bias gradient
   with them) are one kernel: the later one's value another output (kern xo, xr) of the earlier, moved up to it when nothing
   between them writes what it reads or touches its output. Each was compute bound on recomputing the same operand (a stored
   format decoded, the activation's gradient): papyrus' three 16-channel sums at 256^3 3.1 ms each. NWC_NO_REDFUSE=1: not */
int nwc_cu_chred(const jprog *, const kern *);
/* a row-major map whose domain is a reshape's that hides a layout change (a group norm's gradient [N][G][C/G * S] written
   row-major from a channels-last operand: its loads read v2 / S, v2 % S, a channel's 32-byte stride between neighbours, so
   nwc_cu_tmap sees no axis to tile along): the same flat index refactored at the boundaries its divisions mark, the coarsest
   one that tiles taken (there [N][C][S], the channels gathered from the groups). NWC_TMAP_SPLIT=0: not */
static int rd_rebuild(const kern *k, const int64_t *ext, int r, xpool *q)
{
    *q = (xpool){0};
    q->prog = k->p.prog;
    for (int d = 0; d < r; d++) q->vext[d] = ext[d];
    int f = x_ci(q, 0);
    int64_t st = 1;
    for (int d = r - 1; d >= 0; d--) {
        if (ext[d] > 1) f = x_bin(q, B_ADD, f, st == 1 ? x_var(q, d) : x_bin(q, B_MUL, x_var(q, d), x_ci(q, st)));
        st *= ext[d];
    }
    int ov[NT_MAXDIM];
    st = 1;
    for (int d = k->rank - 1; d >= 0; d--) {
        int e = st == 1 ? f : x_bin(q, B_DIV, f, x_ci(q, st));
        if (d) e = x_bin(q, B_MOD, e, x_ci(q, k->shape[d]));
        ov[d] = k->shape[d] == 1 ? x_ci(q, 0) : e;
        st *= k->shape[d];
    }
    const int n = k->root + 1;
    int *m = malloc((size_t)n * sizeof *m);
    for (int i = 0; i < n; i++) {
        const xn x = k->p.x[i];
        int v = -1;
        switch (x.k) {
        case X_CI: v = x_ci(q, x.i); break;
        case X_CF: v = x_cf(q, x.f); break;
        case X_VAR: v = x.a < k->rank ? ov[x.a] : -1; break;
        case X_LOAD: v = x_load(q, x.a, m[x.b]); break;
        case X_RAND: v = x_rand(q, (uint64_t)x.i, m[x.b]); break;
        case X_UN: v = x_un(q, (xun)x.op, m[x.a]); break;
        case X_BIN: v = x_bin(q, (xbin)x.op, m[x.a], m[x.b]); break;
        case X_SEL: v = x_sel(q, m[x.a], m[x.b], m[x.c]); break;
        case X_CAST: v = x_cast(q, m[x.a], (nt_dtype)x.op); break;
        case X_QUANT: v = x_quant(q, m[x.a], x.op); break;
        default: break;
        }
        if (v < 0) {
            free(m), x_free(q);
            return -1;
        }
        m[i] = v;
    }
    const int root = m[k->root];
    free(m);
    return root;
}
static void tmap_split(jprog *p, kern *k)
{
    static int off = -1;
    if (off < 0) off = getenv("NWC_TMAP_SPLIT") && !strcmp(getenv("NWC_TMAP_SPLIT"), "0");
    int vo, vi;
    if (off || k->kind != K_MAP || k->redop != R_NONE || k->fast || k->dw || k->nxo || k->hm > 1 || p->slot[k->out].cl ||
        k->p.x[k->root].ty != TY_F || nwc_cu_tmap(k, &vo, &vi))
        return;
    /* the boundaries: each axis' stride, and S times it where an axis is divided by S */
    int64_t bd[24], total = 1;
    int nb = 0;
    for (int d = k->rank - 1; d >= 0; d--) {
        if (total > 1 && k->shape[d] > 1) bd[nb++] = total;
        total *= k->shape[d];
    }
    const int nb0 = nb;
    for (int i = 0; i <= k->root && nb < 24; i++) {
        const xn *x = &k->p.x[i];
        if (x->k != X_BIN || (x->op != B_DIV && x->op != B_MOD) || k->p.x[x->a].k != X_VAR || k->p.x[x->b].k != X_CI) continue;
        const int d = k->p.x[x->a].a;
        const int64_t S = k->p.x[x->b].i;
        if (d >= k->rank || S <= 1 || S >= k->shape[d] || k->shape[d] % S) continue;
        const int64_t b = S * prodd(k->shape, d + 1, k->rank);
        int dup = 0;
        for (int j = 0; j < nb; j++) dup |= bd[j] == b;
        if (!dup) bd[nb++] = b;
    }
    if (nb == nb0 || nb > 10) return;
    for (int i = 1; i < nb; i++)   /* (ascending) */
        for (int j = i; j > 0 && bd[j] < bd[j - 1]; j--) {
            const int64_t t = bd[j];
            bd[j] = bd[j - 1], bd[j - 1] = t;
        }
    for (int i = 1; i < nb; i++)
        if (bd[i] % bd[i - 1]) return;
    if (total % bd[nb - 1]) return;
    /* each subset of the boundaries a domain, the fewest axes first */
    for (int na = 1; na <= nb && na + 1 <= NT_MAXDIM; na++)
        for (unsigned m = 0; m < 1u << nb; m++) {
            if (__builtin_popcount(m) != na) continue;
            int64_t ext[NT_MAXDIM], lo = 1;
            int r = na + 1, d = r - 1;
            for (int j = 0; j < nb; j++)
                if (m >> j & 1) ext[d--] = bd[j] / lo, lo = bd[j];
            ext[0] = total / lo;
            kern t = *k;
            xpool q;
            const int root = rd_rebuild(k, ext, r, &q);
            if (root < 0) continue;
            t.p = q, t.root = root, t.rank = r, t.tsplit = k->rank;
            memcpy(t.shape, ext, sizeof ext);
            if (nwc_cu_tmap(&t, &vo, &vi) && t.shape[vi] % 32 == 0) {   /* (whole tiles: papyrus' 16 channels left half of each
                                                                              idle, 2x slower than the strided reads it replaced) */
                x_free(&k->p);
                *k = t;
                return;
            }
            x_free(&q);
        }
}
/* a warp reduction (a warp an output, emit.c nwc_cu_warpred) redfuse may give siblings: a float sum or max, no split */
static int wr_fusable(const kern *k)
{
    return k->kind == K_MAP && k->nred && (k->redop == R_SUM || k->redop == R_MAX) && nwc_cu_warpred(k) && k->p.x[k->root].ty == TY_F &&
           !k->part && !k->dw && !k->ar && !k->nst;
}
/* ---- a GEMM's row statistics in its epilogue (GPU): a product [rows][n] whose only readers are reductions along its rows
   (a large head's max, sum of exp(x - max), argmax at the max, logsumexp, a target's logit: online-softmax statistics) is
   not stored. Each output tile reduces its rows to partials ([row][n tile][rspf]: a max, a sum, a max relative to the tile's
   max), the GEMM's finish (emit.c emit_cu_gemm_rsfin) combines a row's tiles in order and writes the statistics. ssl_heads'
   inference assignment wrote 1.07 GB of logits (32^3) its reductions read back. NWC_ROWSTATS=0: off ---- */
typedef struct {
    int64_t gn;
    int O, acc, bad, badslot, ns, gi, ri;
    const int *sout;                  /* slots of the statistics so far */
    int rowv[NT_MAXDIM], colv[NT_MAXDIM + 4];
    const jprog *p;
} rsctx;
static int64_t rs_lin(const int64_t *v, const int64_t *ext, int n)
{
    int64_t l = 0;
    for (int d = 0; d < n; d++) l = l * ext[d] + v[d];
    return l;
}
/* R's index node ix is row * gn + col (withcol) or the row, at sampled variables (the corners among them) */
static int rs_index_ok(const kern *R, int ix, int64_t gn, int withcol)
{
    uint64_t st = 0x9e3779b97f4a7c15ull ^ (uint64_t)ix;
    for (int s = 0; s < 24; s++) {
        int64_t v[2 * NT_MAXDIM + 4] = {0};
        for (int d = 0; d < R->rank + R->nred; d++) {
            const int64_t e = d < R->rank ? R->shape[d] : R->red[d - R->rank];
            st = st * 6364136223846793005ull + 1442695040888963407ull;
            v[d] = s == 0 ? 0 : s == 1 ? e - 1 : (int64_t)((st >> 33) % (uint64_t)e);
        }
        const int64_t row = rs_lin(v, R->shape, R->rank), col = rs_lin(v + R->rank, R->red, R->nred);
        if (nwc_ieval(&R->p, ix, v) != (withcol ? row * gn + col : row)) return 0;
    }
    return 1;
}
/* a slot the GEMM's epilogue may read: not written from the GEMM up to the reduction */
static int rs_ready(const rsctx *c, int s)
{
    if (c->p->slot[s].kind != SB_TEMP) return 1;
    for (int m = c->gi; m < c->ri; m++)
        if (kwrites(c->p, &c->p->k[m], s)) return 0;
    return 1;
}
static int rs_imp(xpool *d, const kern *R, int e, int *memo, rsctx *c)
{
    if (e < 0) return e;
    if (memo[e] >= 0) return memo[e];
    xn n = R->p.x[e];
    int r = -1;
    if (n.k == X_VAR) r = n.a < R->rank ? c->rowv[n.a] : c->colv[n.a - R->rank];
    else if (n.k == X_LOAD && n.a == c->O) {
        if (!rs_index_ok(R, n.b, c->gn, 1)) c->bad = 1;
        r = c->acc;
    } else {
        int j = -1;
        for (int i = 0; n.k == X_LOAD && i < c->ns; i++)
            if (c->sout[i] == n.a) j = i;
        if (j >= 0) {
            if (!rs_index_ok(R, n.b, c->gn, 0)) c->bad = 1;
            r = x_node(d, (xn){.k = X_VAR, .ty = TY_F, .a = 5 + j});
        } else {
            switch (n.k) {
            case X_LOAD:
                if (!rs_ready(c, n.a)) c->bad = 2, c->badslot = n.a;
                n.b = rs_imp(d, R, n.b, memo, c);
                break;
            case X_RAND: n.b = rs_imp(d, R, n.b, memo, c); break;
            case X_UN: case X_CAST: case X_QUANT: n.a = rs_imp(d, R, n.a, memo, c); break;
            case X_BIN: n.a = rs_imp(d, R, n.a, memo, c), n.b = rs_imp(d, R, n.b, memo, c); break;
            case X_SEL: n.a = rs_imp(d, R, n.a, memo, c), n.b = rs_imp(d, R, n.b, memo, c), n.c = rs_imp(d, R, n.c, memo, c); break;
            default: break;
            }
            r = x_node(d, n);
        }
    }
    return memo[e] = r;
}
/* the statistics' row values an expression reads (bit j: var 5 + j) */
static unsigned rs_mask(const xpool *x, int e, int depth)
{
    if (e < 0 || depth > 200) return 0;
    const xn *n = &x->x[e];
    switch (n->k) {
    case X_VAR: return n->ty == TY_F && n->a >= 5 ? 1u << (n->a - 5) : 0;
    case X_LOAD: case X_RAND: return rs_mask(x, n->b, depth + 1);
    case X_UN: case X_CAST: case X_QUANT: return rs_mask(x, n->a, depth + 1);
    case X_BIN: return rs_mask(x, n->a, depth + 1) | rs_mask(x, n->b, depth + 1);
    case X_SEL: return rs_mask(x, n->a, depth + 1) | rs_mask(x, n->b, depth + 1) | rs_mask(x, n->c, depth + 1);
    default: return 0;
    }
}
/* statistic j's max M (node mv) appears in e only compared with its own summand g: g < M, M < g, g == M (whether an element is
   at the row's max). Then the max of e over a row is, per tile, its max with M the tile's max (the tile at the row's max) or
   with M = +inf (every element below it): emit.c */
static int rs_cmp_only(const xpool *x, int e, int mv, int g, int depth)
{
    if (e < 0 || depth > 200) return 1;
    const xn *n = &x->x[e];
    if (e == mv) return 0;
    if (n->k == X_BIN && (n->op == B_LT || n->op == B_EQ) && ((n->a == g && n->b == mv) || (n->a == mv && n->b == g))) return 1;
    switch (n->k) {
    case X_LOAD: case X_RAND: return rs_cmp_only(x, n->b, mv, g, depth + 1);
    case X_UN: case X_CAST: case X_QUANT: return rs_cmp_only(x, n->a, mv, g, depth + 1);
    case X_BIN: return rs_cmp_only(x, n->a, mv, g, depth + 1) && rs_cmp_only(x, n->b, mv, g, depth + 1);
    case X_SEL: return rs_cmp_only(x, n->a, mv, g, depth + 1) && rs_cmp_only(x, n->b, mv, g, depth + 1) && rs_cmp_only(x, n->c, mv, g, depth + 1);
    default: return 1;
    }
}
static int rf_hoistable(const jprog *p, int i, int m, const int *hz, int nh);
static int rs_dbg(void) { const char *e = getenv("NWC_ROWSTATS_DEBUG"); return e && strcmp(e, "0"); }
static void gemm_rowstats(jprog *p)
{
    const char *e = getenv("NWC_ROWSTATS");
    if ((e && !strcmp(e, "0")) || nwc_freeze_on) return;
    for (int gi = 0; gi < p->nk; gi++) {
        kern *G = &p->k[gi];
        if (G->kind != K_GEMM || G->gsym || G->gpair || G->nxo || G->rs) continue;
        const int O = G->out;
        const int64_t rows = G->gb * G->gm, gn = G->gn;
        const jslot *so = &p->slot[O];
        if (so->kind != SB_TEMP || so->dt != NT_F32 || so->cl || so->numel != rows * gn || gn < 64) continue;
        int ok = 1;
        for (int r = 0; ok && r < p->nroot; r++) ok = p->root[r].slot != O;
        for (int s = 0; ok && s < 8; s++) {   /* (stored row-major: [b][m][n]) */
            int64_t v[2 * NT_MAXDIM + 4] = {0};
            v[0] = s % 2 ? G->gb - 1 : 0, v[1] = s & 2 ? G->gm - 1 : s % 3, v[2] = s & 4 ? gn - 1 : s % 5;
            if (v[1] >= G->gm) v[1] = G->gm - 1;
            ok = nwc_ieval(&G->p, G->gout, v) == (v[0] * G->gm + v[1]) * gn + v[2];
        }
        int rd[8], nr = 0;
        for (int m = gi + 1; ok && m < p->nk; m++) {
            const kern *R = &p->k[m];
            if (kloads(R, O)) ok = nr < 8 && (rd[nr++] = m, 1);
            else if (kwrites(p, R, O)) ok = 0;
        }
        if (!ok || !nr) continue;
        /* (a kernel between the GEMM and its readers writing what they read besides the product and each other's
           statistics - nt_arange's cast, a one-hot - moves above the GEMM where it may: rf_hoistable) */
        for (int i = 0; i < nr; i++) {
            const kern *R = &p->k[rd[i]];
            for (int e = 0; e < R->p.n; e++) {
                const xn *x = &R->p.x[e];
                if (x->k != X_LOAD || x->a == O || p->slot[x->a].kind != SB_TEMP) continue;
                for (int m = gi + 1; m < rd[i]; m++) {
                    int rdr = 0;
                    for (int q = 0; q < nr; q++) rdr |= rd[q] == m;
                    if (rdr || !kwrites(p, &p->k[m], x->a) || !rf_hoistable(p, gi, m, nullptr, 0)) continue;
                    const kern t = p->k[m];
                    memmove(&p->k[gi + 1], &p->k[gi], sizeof *p->k * (size_t)(m - gi));
                    p->k[gi++] = t;
                    for (int q = 0; q < nr; q++) rd[q] += rd[q] < m;   /* (those between moved down one) */
                    R = &p->k[rd[i]];
                    x = &R->p.x[e];
                }
            }
        }
        G = &p->k[gi];
        xpool np;
        x_clone(&np, &G->p);
        rsctx c = {.gn = gn, .O = O, .gi = gi, .p = p};
        c.acc = x_node(&np, (xn){.k = X_VAR, .ty = TY_F, .a = 4});
        const int row = x_bin(&np, B_ADD, x_bin(&np, B_MUL, x_var(&np, 0), x_ci(&np, G->gm)), x_var(&np, 1));
        int sout[8], sroot[8], skind[8], sdep[8], ns = 0;
        const char *why = "";
        for (int i = 0; ok && i < nr; i++) {
            const kern *R = &p->k[rd[i]];
            if (R->kind != K_MAP || R->nred < 1 || (R->redop != R_SUM && R->redop != R_MAX) || R->nxo || R->hm > 1 || R->dw || R->ar || R->part ||
                R->nst || R->rperm || R->p.x[R->root].ty != TY_F || prodd(R->red, 0, R->nred) != gn || prodd(R->shape, 0, R->rank) != rows ||
                p->slot[R->out].kind != SB_TEMP || p->slot[R->out].dt != NT_F32 || p->slot[R->out].cl || p->slot[R->out].numel != rows) {
                ok = 0, why = "a reader not a row reduction of it";
                break;
            }
            for (int d = 0, st = 1; d < R->rank; d++) {   /* (its variables from the GEMM's: row = v0 gm + v1, column v2) */
                int64_t sd = 1;
                for (int q = d + 1; q < R->rank; q++) sd *= R->shape[q];
                c.rowv[d] = x_bin(&np, B_MOD, x_bin(&np, B_DIV, row, x_ci(&np, sd)), x_ci(&np, R->shape[d]));
                (void)st;
            }
            for (int d = 0; d < R->nred; d++) {
                int64_t sd = 1;
                for (int q = d + 1; q < R->nred; q++) sd *= R->red[q];
                c.colv[d] = x_bin(&np, B_MOD, x_bin(&np, B_DIV, x_var(&np, 2), x_ci(&np, sd)), x_ci(&np, R->red[d]));
            }
            c.sout = sout, c.ns = ns, c.ri = rd[i], c.bad = 0;
            int *memo = malloc(sizeof *memo * (size_t)(R->p.n + 1));
            for (int q = 0; q <= R->p.n; q++) memo[q] = -1;
            const int r = rs_imp(&np, R, R->root, memo, &c);
            free(memo);
            if (c.bad) {
                ok = 0, why = c.bad == 2 ? "a load not ready before the GEMM" : "an index not the row's";
                if (rs_dbg()) fprintf(stderr, "rowstats: reader kernel %d (slot %d)\n", rd[i], c.badslot);
                break;
            }
            const unsigned mk = rs_mask(&np, r, 0);
            int kind = -1, dep = -1;
            if (!mk) kind = R->redop == R_MAX ? RS_MAX : RS_SUM;
            else if (!(mk & (mk - 1))) {
                const int j = __builtin_ctz(mk);
                const int mv = x_node(&np, (xn){.k = X_VAR, .ty = TY_F, .a = 5 + j});
                const xn *x = &np.x[r];
                if (skind[j] == RS_MAX && R->redop == R_SUM && x->k == X_UN && x->op == U_EXP && np.x[x->a].k == X_BIN && np.x[x->a].op == B_SUB &&
                    np.x[x->a].a == sroot[j] && np.x[x->a].b == mv)
                    kind = RS_SEXP, dep = j;
                else if (skind[j] == RS_MAX && R->redop == R_MAX && rs_cmp_only(&np, r, mv, sroot[j], 0)) kind = RS_SELMAX, dep = j;
            }
            if (kind < 0) {
                ok = 0, why = "a statistic of another form";
                break;
            }
            sout[ns] = R->out, sroot[ns] = r, skind[ns] = kind, sdep[ns++] = dep;
        }
        if (rs_dbg()) fprintf(stderr, "rowstats: GEMM %d (%lld x %lld x %lld, b %lld): %d readers, %s\n", gi, (long long)G->gm, (long long)gn, (long long)G->gk,
                              (long long)G->gb, nr, ok ? "in its epilogue" : why);
        if (!ok) {
            x_free(&np);
            continue;
        }
        x_free(&G->p);
        G->p = np;
        int f = 0;
        for (int j = 0; j < ns; j++) {
            G->xo[j] = sout[j], G->xr[j] = sroot[j], G->xop[j] = 0, G->rsk[j] = skind[j], G->rsd[j] = sdep[j], G->rsf[j] = f;
            f += skind[j] == RS_SELMAX ? 2 : 1;
        }
        G->nxo = G->rs = ns, G->rspf = f;
        G->out = new_slot(p, NT_F32, rows * ((gn + 63) / 64) * f);   /* (the partials: n tiles of 64 columns at least, emit.c) */
        G = nullptr;
        for (int i = nr - 1; i >= 0; i--) {
            x_free(&p->k[rd[i]].p);
            memmove(&p->k[rd[i]], &p->k[rd[i] + 1], sizeof *p->k * (size_t)(p->nk - rd[i] - 1));
            p->nk--;
        }
    }
}

/* kernel m may run before kernels i .. m - 1 (but those in hz[0 .. nh), moved too): none of them writes what it reads, nor
   reads or writes what it writes */
static int rf_hoistable(const jprog *p, int i, int m, const int *hz, int nh)
{
    const kern *c = &p->k[m];
    int sc[256];
    const int nc = nwc_kslots(p, c, sc);
    for (int d = i; d < m; d++) {
        int skip = 0;
        for (int h = 0; h < nh; h++) skip |= hz[h] == d;
        if (skip) continue;
        const kern *k = &p->k[d];
        for (int q = 0; q < nc; q++) {
            const int s = sc[q];
            if (kwrites(p, c, s) ? kloads(k, s) || kwrites(p, k, s) : kwrites(p, k, s)) return 0;
        }
    }
    return 1;
}
static int rf_dbg(void);
/* a block reduction's index arithmetic rebuilt over another domain: each variable of k (output dims 0..rank-1, reduction dims
   rank..) replaced by vm[var], an expression of q */
static int vm_rebuild(const kern *k, xpool *q, const int *vm)
{
    const int n = k->root + 1;
    int *m = malloc((size_t)n * sizeof *m);
    for (int i = 0; i < n; i++) {
        const xn x = k->p.x[i];
        int v = -1;
        switch (x.k) {
        case X_CI: v = x_ci(q, x.i); break;
        case X_CF: v = x_cf(q, x.f); break;
        case X_VAR: v = x.a < k->rank + k->nred ? vm[x.a] : -1; break;
        case X_LOAD: v = x_load(q, x.a, m[x.b]); break;
        case X_RAND: v = x_rand(q, (uint64_t)x.i, m[x.b]); break;
        case X_UN: v = x_un(q, (xun)x.op, m[x.a]); break;
        case X_BIN: v = x_bin(q, (xbin)x.op, m[x.a], m[x.b]); break;
        case X_SEL: v = x_sel(q, m[x.a], m[x.b], m[x.c]); break;
        case X_CAST: v = x_cast(q, m[x.a], (nt_dtype)x.op); break;
        case X_QUANT: v = x_quant(q, m[x.a], x.op); break;
        default: break;
        }
        if (v < 0) {
            free(m);
            return -1;
        }
        m[i] = v;
    }
    const int r = m[k->root];
    free(m);
    return r;
}
/* the flat index of variables v0 .. v0+r-1 over extents ext */
static int vm_flat(xpool *q, int v0, int r, const int64_t *ext)
{
    int f = x_ci(q, 0);
    int64_t st = 1;
    for (int d = r - 1; d >= 0; d--) {
        if (ext[d] > 1) f = x_bin(q, B_ADD, f, st == 1 ? x_var(q, v0 + d) : x_bin(q, B_MUL, x_var(q, v0 + d), x_ci(q, st)));
        st *= ext[d];
    }
    return f;
}
/* flat unravelled into ext's dims: their expressions in e[] */
static void vm_unravel(xpool *q, int f, int r, const int64_t *ext, int *e)
{
    int64_t st = 1;
    for (int d = r - 1; d >= 0; d--) {
        int v = st == 1 ? f : x_bin(q, B_DIV, f, x_ci(q, st));
        if (d) v = x_bin(q, B_MOD, v, x_ci(q, ext[d]));
        e[d] = ext[d] == 1 ? x_ci(q, 0) : v;
        st *= ext[d];
    }
}
static int br_fusable(const jprog *p, const kern *k)   /* a block reduction (not a channel one) redfuse may give siblings: a float sum */
{
    return k->kind == K_MAP && k->nred && k->redop == R_SUM && nwc_cu_blockred(k) && !nwc_cu_chred(p, k) && p->slot[k->out].dt == NT_F32 &&
           k->p.x[k->root].ty == TY_F && !k->part && !k->dw && !k->ar && !k->nst && k->hm <= 1 && !k->rperm && !k->fast;
}
/* a group norm's backward (row-major [N][C][spatial], G groups): per channel the sums of dy and dy x^ (its gain and bias
   gradients), per group two sums its input gradient needs - four passes over the same tensors, two of them block reductions
   to N G outputs of C/G x spatial each. A group's sum is its channels' sums added: the group reduction becomes one to the N C
   channels (another output of the channel sums' kernel, redfuse) and a kernel adding each group's C/G of them. Done when a
   block-reduction sibling of the finer domain is near (within redfuse's reach). As many groups as channels: the channel sums' shape alone.
   NWC_NO_GSPLIT=1: not */
static void gsplit(jprog *p)
{
    const char *e = getenv("NWC_NO_GSPLIT");
    if ((e && strcmp(e, "0")) || nwc_freeze_on) return;
    for (int j = 0; j < p->nk; j++) {
        kern *b = &p->k[j];
        if (!br_fusable(p, b) || b->root < 0 || b->nxo) continue;
        const int64_t Tb = prodd(b->shape, 0, b->rank), Rb = prodd(b->red, 0, b->nred);
        int ai = -1;
        int64_t Cg = 0;
        for (int i = j - 64 < 0 ? 0 : j - 64; i < p->nk && i <= j + 64 && ai < 0; i++) {
            const kern *a = &p->k[i];
            if (i == j || !br_fusable(p, a)) continue;
            const int64_t Ta = prodd(a->shape, 0, a->rank), Ra = prodd(a->red, 0, a->nred);
            const int same = a->rank == b->rank && a->nred == b->nred && !memcmp(a->shape, b->shape, (size_t)a->rank * sizeof *a->shape) && !memcmp(a->red, b->red, (size_t)a->nred * sizeof *a->red);
            if (Ta >= Tb && !same && Ta % Tb == 0 && Ra * (Ta / Tb) == Rb) ai = i, Cg = Ta / Tb;
        }
        if (ai < 0) continue;
        const kern *a = &p->k[ai];
        const int64_t Ta = prodd(a->shape, 0, a->rank), Ra = prodd(a->red, 0, a->nred);
        /* b' over a's domain: o = flat(a's output) / Cg, its group's channel c = flat % Cg, the reduction's flat c Ra + flat(a's) */
        xpool q = {0};
        q.prog = b->p.prog;
        for (int d = 0; d < a->rank; d++) q.vext[d] = a->shape[d];
        for (int d = 0; d < a->nred; d++) q.vext[a->rank + d] = a->red[d];
        const int fo = vm_flat(&q, 0, a->rank, a->shape), fr = vm_flat(&q, a->rank, a->nred, a->red);
        const int ob = x_bin(&q, B_DIV, fo, x_ci(&q, Cg)), cg = x_bin(&q, B_MOD, fo, x_ci(&q, Cg));
        const int rb = x_bin(&q, B_ADD, x_bin(&q, B_MUL, cg, x_ci(&q, Ra)), fr);
        int vm[2 * NT_MAXDIM + 4];
        vm_unravel(&q, ob, b->rank, b->shape, vm);
        vm_unravel(&q, rb, b->nred, b->red, vm + b->rank);
        const int root = vm_rebuild(b, &q, vm);
        if (root < 0) {
            x_free(&q);
            continue;
        }
        const int out = b->out, tmp = Cg > 1 ? new_slot(p, NT_F32, Ta) : out;
        b = &p->k[j];
        kern t = *b;
        t.p = q, t.root = root, t.out = tmp, t.rank = a->rank, t.nred = a->nred;
        memcpy(t.shape, a->shape, sizeof t.shape), memcpy(t.red, a->red, sizeof t.red);
        if (Cg == 1) {   /* (groups of one channel: the same sums over the finer domain's shape, for redfuse) */
            x_free(&b->p), *b = t;
            continue;
        }
        /* the groups' sums: out[o] = sum of tmp[o Cg + c], c < Cg, in order */
        kern f = *b;
        f.p = (xpool){0};
        f.p.prog = b->p.prog;
        for (int d = 0; d < b->rank; d++) f.p.vext[d] = b->shape[d];
        f.p.vext[b->rank] = Cg;
        f.nred = 1, f.red[0] = Cg, f.out = out, f.lop = b->lop ? strdup(b->lop) : nullptr, f.pv = nullptr, f.npv = 0, f.hsl = nullptr;
        f.root = x_load(&f.p, tmp, x_bin(&f.p, B_ADD, x_bin(&f.p, B_MUL, vm_flat(&f.p, 0, b->rank, b->shape), x_ci(&f.p, Cg)), x_var(&f.p, b->rank)));
        x_free(&b->p);
        *b = t;
        p->k = realloc(p->k, (size_t)(p->nk + 1) * sizeof *p->k);
        if (!p->k) nwc_fail("out of memory");
        memmove(&p->k[j + 2], &p->k[j + 1], sizeof *p->k * (size_t)(p->nk - j - 1));
        p->k[j + 1] = f, p->nk++;
        if (rf_dbg()) fprintf(stderr, "gsplit: kernel %d: %lld outputs of %lld as %lld of %lld (kernel %d's), and their groups' sums\n", j, (long long)Tb, (long long)Rb,
                              (long long)Ta, (long long)Ra, ai);
        j++;
    }
}
/* a conv's packing kernel also zeroes the sums its conv's epilogue adds to (a group norm's statistics), so it ran every step though
   an inference program's weights stay as they are: the zeroing a kernel of its own, and the packing reads parameters alone
   (jit.c konst_find: once). Studio (223 M parameters, 57 such convs): 10.6 ms of 287 a step on an RTX 5080 Laptop.
   NWC_PACK_SPLIT=0: together */
static void pack_split(jprog *p)
{
    const char *e = getenv("NWC_PACK_SPLIT"), *ke = getenv("NWC_KONST");
    if ((e && !strcmp(e, "0")) || (ke && !strcmp(ke, "0"))) return;
    for (int i = 0; i < p->nk; i++) {
        kern *k = &p->k[i];
        if (k->kind != K_CONVW || !k->nst || k->zs || k->nxo || k->part || k->wxd) continue;
        int ok = 1;
        for (int x = 0; x < k->p.n && ok; x++) {
            if (k->p.x[x].k == X_RAND) ok = 0;
            if (k->p.x[x].k != X_LOAD) continue;
            int st = 0;
            for (int j = 0; j < k->nst; j++) st |= k->sts[j] == k->p.x[x].a;
            ok = st || (p->slot[k->p.x[x].a].kind == SB_PARAM && !p->slot[k->p.x[x].a].wr);
        }
        if (!ok) continue;
        kern z = *k;
        z.p = (xpool){0}, z.p.prog = k->p.prog, z.zs = 1, z.lop = k->lop ? strdup(k->lop) : nullptr, z.pv = nullptr, z.npv = 0, z.hsl = nullptr, z.root = 0;
        z.out = k->sts[0], z.nst = k->nst - 1;
        for (int j = 0; j < z.nst; j++) z.sts[j] = k->sts[j + 1], x_load(&z.p, z.sts[j], x_ci(&z.p, 0));
        for (int x = 0; x < k->p.n; x++)
            for (int j = 0; j < k->nst; j++)
                if (k->p.x[x].k == X_LOAD && k->p.x[x].a == k->sts[j]) k->p.x[x] = (xn){.k = X_CF, .ty = TY_F, .a = -1, .b = -1, .c = -1};
        k->nst = 0;
        p->k = realloc(p->k, (size_t)(p->nk + 1) * sizeof *p->k);
        if (!p->k) nwc_fail("out of memory");
        memmove(&p->k[i + 2], &p->k[i + 1], sizeof *p->k * (size_t)(p->nk - i - 1));
        p->k[i + 1] = z, p->nk++, i++;
    }
}
static int rf_dbg(void) { const char *e = getenv("NWC_REDFUSE_DEBUG"); return e && strcmp(e, "0"); }
static void redfuse(jprog *p)
{
    const char *e = getenv("NWC_NO_REDFUSE");
    if ((e && strcmp(e, "0")) || nwc_freeze_on) return;
    for (int i = 0; i < p->nk; i++) {
        kern *a = &p->k[i];
        const int ach = a->kind == K_MAP && a->nred && nwc_cu_chred(p, a), awr = !ach && wr_fusable(a), abr = !ach && !awr && br_fusable(p, a);
        if (!ach && !awr && !abr) {
            if (rf_dbg() && a->kind == K_MAP && a->nred) fprintf(stderr, "redfuse: kernel %d not a candidate (chred %d warpred %d redop %d part %d)\n", i, nwc_cu_chred(p, a), nwc_cu_warpred(a), a->redop, a->part);
            continue;
        }
        for (int j = i + 1; j < p->nk && j <= i + 64 && a->nxo < 4; j++) {
            kern *b = &p->k[j];
            /* (a warp reduction's siblings may reduce by another op: a row's sum of exp(x - max) and its argmax, both after the max) */
            if (b->kind != K_MAP || b->nred != a->nred || b->rank != a->rank || (ach && b->redop != a->redop) || b->rperm != a->rperm || b->fast != a->fast || b->fastf != a->fastf || b->nxo ||
                memcmp(b->shape, a->shape, sizeof a->shape) || memcmp(b->red, a->red, sizeof(int64_t) * (size_t)a->nred) ||
                (ach ? !nwc_cu_chred(p, b) : abr ? !br_fusable(p, b) : !wr_fusable(b) || b->hm != a->hm || b->fast != a->fast)) {
                if (rf_dbg() && b->kind == K_MAP && b->nred)
                    fprintf(stderr, "redfuse: %d + %d: nred %d/%d rank %d/%d redop %d/%d shape0 %lld/%lld red0 %lld/%lld wr %d hm %d/%d fast %d/%d\n", i, j, a->nred, b->nred, a->rank, b->rank, a->redop, b->redop,
                            (long long)a->shape[0], (long long)b->shape[0], (long long)a->red[0], (long long)b->red[0], wr_fusable(b), a->hm, b->hm, a->fast, b->fast);
                continue;
            }
            int ok = !kloads(b, a->out) && !kloads(a, b->out), hz[8], nh = 0;
            for (int x = 0; ok && x < a->nxo; x++) ok = !kloads(b, a->xo[x]);
            for (int m = i + 1; ok && m < j; m++) {
                const kern *c = &p->k[m];
                int sl[256], feeds = 0;
                const int n = nwc_kslots(p, c, sl);
                for (int q = 0; ok && q < n; q++) {
                    ok = sl[q] != b->out;
                    feeds |= kloads(b, sl[q]) && kwrites(p, c, sl[q]);
                }
                /* (a kernel between them writing what b reads - a broadcast index, nt_arange's cast - moves above a when it
                   neither reads what a .. it writes nor touches what they read or write: then b may join a) */
                if (ok && feeds) ok = nh < 8 && rf_hoistable(p, i, m, hz, nh) && (hz[nh++] = m, 1);
            }
            if (!ok) {
                if (rf_dbg()) fprintf(stderr, "redfuse: %d + %d: a dependence\n", i, j);
                continue;
            }
            {   /* (the merged kernel's buffers within a launch's) */
                int sa[256], sbb[256], nu = 0;
                const int na = nwc_kslots(p, a, sa), nb = nwc_kslots(p, b, sbb);
                for (int q = 0; q < nb; q++) {
                    int in = 0;
                    for (int r = 0; r < na; r++) in |= sa[r] == sbb[q];
                    nu += !in;
                }
                if (na + nu > 200) continue;
            }
            for (int h = 0; h < nh; h++) {   /* (the hoisted, in their order, above a) */
                const kern t = p->k[hz[h]];
                memmove(&p->k[i + 1], &p->k[i], sizeof *p->k * (size_t)(hz[h] - i));
                p->k[i++] = t;
            }
            a = &p->k[i];
            int *memo = malloc(sizeof *memo * (size_t)(b->p.n + 1));
            for (int q = 0; q <= b->p.n; q++) memo[q] = -1;
            const int r = x_import(&a->p, &b->p, b->root, memo);
            free(memo);
            if (rf_dbg()) fprintf(stderr, "redfuse: %d + %d: merged\n", i, j);
            a->xo[a->nxo] = b->out, a->xop[a->nxo] = b->redop, a->xr[a->nxo++] = r;
            x_free(&b->p);
            memmove(b, b + 1, sizeof *b * (size_t)(p->nk - j - 1));
            p->nk--, j--;
            a = &p->k[i];
        }
    }
}

static void hfuse(jprog *p)
{
    const char *e = getenv("NWC_HFUSE");
    if ((e && !strcmp(e, "0")) || nwc_freeze_on) return;
    const int nk = p->nk;
    hfk *H = calloc((size_t)nk + 1, sizeof *H);
    for (int i = 0; i < nk; i++) {
        kern *k = &p->k[i];
        /* (not one with partials (k->part): its counters, zeroed at its launch (jit.c plan_gpu l->zero), are the leader's only.
           A member's were whatever the arena held there: a column sum split over blocks (a bias gradient) read stale counters
           and summed garbage into a few columns - the full winding net's training at 192^3 on 16 GB, whose offloading plan
           reused that memory, a decoder bias NaN after step 0 (offload only) or step 3 (auto)) */
        if (k->kind != K_MAP || k->dw || k->ar || k->part || (nwc_cu_blockred(k) && nwc_cu_split(p, k) > 1) || nwc_cu_chred(p, k) ||
            p->slot[k->out].dt != NT_F32)   /* (a bf16 output: gemm_bf16_store) */
            continue;
        {   /* (small ones only: a launch saves ~0.5 us; a large map moved away from its producer loses its reads from L2) */
            int sl[256];
            const int n = nwc_kslots(p, k, sl);
            size_t by = 0;
            for (int j = 0; j < n; j++) by += nwc_slot_bytes(&p->slot[sl[j]]);
            if (by > ((size_t)4 << 20)) continue;
        }
        char *src = nwc_emit_cu_one(p, i);
        H[i].sig = hf_norm(p, src, &H[i].sl, &H[i].no);
        free(src);
        if (!H[i].sig) continue;
        uint64_t h = 1469598103934665603ull;
        for (const char *q = H[i].sig; *q; q++) h = (h ^ (uint8_t)*q) * 1099511628211ull;
        H[i].h = h;
    }
    /* reads and writes of every kernel */
    for (int i = 0; i < nk; i++) {
        kern *k = &p->k[i];
        int sl[256];
        const int n = nwc_kslots(p, k, sl);
        /* (the writes kouts names, one definition with kwrites: the side outputs need not be among the slots it loads) */
        H[i].rd = malloc(sizeof(int) * (size_t)(n + 1)), H[i].wr = malloc(sizeof(int) * (size_t)(k->nxo + k->nst + 5));
        H[i].wr[H[i].nw++] = k->out;
        for (int j = 0; j < k->nxo; j++) H[i].wr[H[i].nw++] = k->xo[j];
        for (int j = 0; j < k->nst; j++) H[i].wr[H[i].nw++] = k->sts[j];
        if (k->kind == K_CONV && k->q2) H[i].wr[H[i].nw++] = k->q2 - 1;
        if (k->wpart) H[i].wr[H[i].nw++] = k->wpart - 1;
        if (k->shs1) H[i].wr[H[i].nw++] = k->shs1 - 1;
        for (int j = 0; j < n; j++)
            if (!kouts(k, sl[j])) H[i].rd[H[i].nr++] = sl[j];
    }
    char *mr = calloc((size_t)p->nslot + 1, 1), *mw = calloc((size_t)p->nslot + 1, 1);
    int *lead = malloc(sizeof *lead * (size_t)(nk + 1)), *mem = malloc(sizeof *mem * HF_MAXM), nf = 0;
    for (int i = 0; i < nk; i++) lead[i] = -1;
    for (int i = 0; i < nk; i++) {
        if (!H[i].sig || lead[i] >= 0) continue;
        int nm = 1;
        mem[0] = i;
        for (int j = i + 1; j < nk && nm < HF_MAXM && (nm + 1) * H[i].no <= HF_MAXS; j++) {
            if (!H[j].sig || lead[j] >= 0 || H[j].h != H[i].h || strcmp(H[j].sig, H[i].sig)) continue;
            for (int q = 0; q < H[j].nr; q++) mr[H[j].rd[q]] = 1;
            for (int q = 0; q < H[j].nw; q++) mw[H[j].wr[q]] = 1;
            int ok = 1;
            /* the kernels in between still in place, and the members at i */
            for (int q = i; q < j && ok; q++) {
                if (lead[q] >= 0 || (q == i ? 0 : 0)) continue;
                for (int x = 0; x < H[q].nw && ok; x++) ok = !mr[H[q].wr[x]] && !mw[H[q].wr[x]];
                for (int x = 0; x < H[q].nr && ok; x++) ok = !mw[H[q].rd[x]];
            }
            for (int m = 1; m < nm && ok; m++) {
                const int q = mem[m];
                for (int x = 0; x < H[q].nw && ok; x++) ok = !mr[H[q].wr[x]] && !mw[H[q].wr[x]];
                for (int x = 0; x < H[q].nr && ok; x++) ok = !mw[H[q].rd[x]];
            }
            for (int q = 0; q < H[j].nr; q++) mr[H[j].rd[q]] = 0;
            for (int q = 0; q < H[j].nw; q++) mw[H[j].wr[q]] = 0;
            if (ok) mem[nm++] = j, lead[j] = i;
        }
        if (nm < 2) continue;
        kern *k = &p->k[i];
        const int no = H[i].no;
        int *hs = malloc(sizeof *hs * (size_t)(nm * no + 1));
        hs[0] = no, k->hsl = hs + 1, k->hm = nm;
        for (int m = 0; m < nm; m++) memcpy(k->hsl + m * no, H[mem[m]].sl, sizeof *hs * (size_t)no);
        /* (the members' outputs: kern xo of the leader is not used for them; the planner takes them from nwc_kslots) */
        nf += nm - 1;
    }
    if (nf) {   /* the members go */
        int w = 0;
        for (int i = 0; i < nk; i++) {
            if (lead[i] >= 0) {
                x_free(&p->k[i].p);
                continue;
            }
            p->k[w++] = p->k[i];
        }
        p->nk = w;
    }
    for (int i = 0; i < nk; i++) free(H[i].sig), free(H[i].sl), free(H[i].rd), free(H[i].wr);
    free(H), free(mr), free(mw), free(lead), free(mem);
}

/* NWC_PERFLINT: a direct conv's operand as its staging reads it: a row-major buffer (a channel at a time, scalar loads strided
   by the volume) or an expression of several buffers and transcendentals evaluated for every staged element (2.3x an element
   with the halo, once per block of output channels) */
static void lint_convs(const jprog *p)
{
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        if (k->kind == K_MAP && !k->nred && !k->dw && k->root >= 0 && p->slot[k->out].numel >= (1 << 20)) {   /* layouts */
            const xpool *x = &k->p;
            char *r = calloc((size_t)k->root + 1, 1);
            r[k->root] = 1;
            int ncl = 0, nrm = 0, nl = 0, ops = 0;
            for (int e = k->root; e >= 0; e--) {
                if (!r[e]) continue;
                const xn *n = &x->x[e];
                ops += n->k == X_UN || (n->k == X_BIN && n->ty == TY_F);
                if (n->k == X_LOAD) {
                    const jslot *q = &p->slot[n->a];
                    r[n->b] = 1, nl++;
                    if (q->numel * 4 >= p->slot[k->out].numel) q->cl ? ncl++ : nrm++;
                } else if (n->k == X_UN || n->k == X_CAST || n->k == X_QUANT) r[n->a] = 1;
                else if (n->k == X_BIN) r[n->a] = r[n->b] = 1;
                else if (n->k == X_SEL) r[n->a] = r[n->b] = r[n->c] = 1;
                else if (n->k == X_RAND) r[n->b] = 1;
            }
            free(r);
            const int ocl = p->slot[k->out].cl != 0;
            /* (the path it takes: tiled through shared memory, both sides coalesced, or strided) */
            char path[200];
            int vo, vi;
            const int tiled = nwc_cu_tmap(k, &vo, &vi);
            if (tiled) {
                const int cut = nwc_cu_tmap_cut(k, vo);
                snprintf(path, sizeof path, "tiled 32 x 32 through shared memory (axes %d x %d of %lld x %lld%s%s)", vi, vo, (long long)k->shape[vi],
                         (long long)k->shape[vo], k->tsplit ? ", its reshape's domain refactored" : "",
                         cut >= 0 ? ", its loads along the output in the store pass" : "");
            } else
                snprintf(path, sizeof path, "strided: not tiled (%s)",
                         k->kind != K_MAP || k->redop != R_NONE ? "a reduction" : k->fast ? "its threads along another axis (lower.c fast)" :
                         k->nxo ? "several outputs" : "no axis of 8 or more the large operands are contiguous along, or whole 32-wide tiles only after a refactor");
            const double mb = (double)nwc_slot_bytes(&p->slot[k->out]) / 1e6;
            if (tiled && (ncl || ocl) && nrm) {   /* (a tiled map: the transpose through shared memory, both sides coalesced - said, at no cost) */
                nwc_remark("lower", 3, p, i, nullptr, "map-mixed-layout", 0, nullptr, "an elementwise map changes the layout (%d channels-last, %d row-major operands, %s out, %.1f MB), %s",
                           ncl, nrm, ocl ? "channels-last" : "row-major", mb, path);
                continue;
            }
            if (nl == 1 && !ops && (ncl + nrm) == 1 && (ncl == 1) != ocl)
                nwc_lint(p, i, "layout-copy", -1, nullptr, "its readers and its producer in one layout (a conv's operand read by a map too: NWC_CL_MAPS)",
                         "a copy that only changes the layout (%s -> %s, %.1f MB written), %s", ncl ? "channels-last" : "row-major",
                         ocl ? "channels-last" : "row-major", mb, path);
            else if (ncl && nrm)
                nwc_lint(p, i, "map-mixed-layout", -1, nullptr, "its operands in one layout (NWC_CL_MAPS; the producers' other readers)",
                         "an elementwise map reads %d channels-last and %d row-major operands (%.1f MB out), %s", ncl, nrm, mb, path);
            else if (!ncl && nrm && ocl)
                nwc_lint(p, i, "map-mixed-layout", -1, nullptr, "its operands in one layout (NWC_CL_MAPS; the producers' other readers)",
                         "an elementwise map reads row-major operands and writes channels-last (%.1f MB out), %s", mb, path);
            else if (ncl && !ocl)
                nwc_lint(p, i, "map-mixed-layout", -1, nullptr, "its operands in one layout (NWC_CL_MAPS; the producers' other readers)",
                         "an elementwise map reads channels-last operands and writes row-major (%.1f MB out), %s", mb, path);
            continue;
        }
        if (k->kind != K_CONV || k->dc[0] || k->ga < 0) continue;
        const xpool *x = &k->p;
        char *r = calloc((size_t)k->ga + 1, 1);
        r[k->ga] = 1;
        int nl = 0, nu = 0, rm = -1;
        for (int e = k->ga; e >= 0; e--) {
            if (!r[e]) continue;
            const xn *n = &x->x[e];
            switch (n->k) {
            case X_LOAD: {
                nl++, r[n->b] = 1;
                const jslot *q = &p->slot[n->a];
                if (q->kind != SB_PARAM && !q->cl && (int)q->dt < ST_BF16 && q->numel >= (1 << 20)) rm = n->a;
                break;
            }
            case X_UN: nu += n->op != U_NEG && n->op != U_ABS && n->op != U_RELU, r[n->a] = 1; break;
            case X_CAST: case X_QUANT: r[n->a] = 1; break;
            case X_RAND: r[n->b] = 1; break;
            case X_BIN: r[n->a] = r[n->b] = 1; break;
            case X_SEL: r[n->a] = r[n->b] = r[n->c] = 1; break;
            default: break;
            }
        }
        free(r);
        if (rm >= 0)
            nwc_lint(p, i, "conv-rowmajor", -1, nullptr,
                     "its producer's other readers channels-last too (a map: NWC_CL_MAPS), or the operand materialised (NWC_INF_MAT, schedule SC_MAT)",
                     "the direct conv stages a row-major buffer (%lld floats): scalar loads a channel at a time, not channel runs", (long long)p->slot[rm].numel);
        if (nl >= 3 || nu >= 1)
            nwc_lint(p, i, "conv-staging", -1, nullptr,
                     "the operand materialised by an elementwise kernel (inference: NWC_INF_MAT, on by default above 32 out channels; training: schedule SC_MAT)",
                     "the direct conv's staging evaluates its operand, %d loads and %d transcendentals, for each staged element (about 2.3x an element with the halo, once a block of output channels)",
                     nl, nu);
    }
}
/* What is compared with its own maximum (grad.c: the gradient of nt_amax, and through it of nt_max_pool, goes where x == max) is stored
   where two kernels that each evaluate it may differ in the last bit: a product added to something becomes one rounding (fused) in the
   one, two in the other, where the product is read by something else too. No element was the maximum then and the gradient was lost
   without a word (nwc fuzz -c, seed 33089: .064 for 20.66). After recompute(), which decides what is evaluated again. NWC_AMAX_MAT=0: not */
static int two_roundings(const nt_node *t, const int *mat, int add, int *left)   /* (add: t's value goes into a sum; left: nodes to look at yet) */
{
    if (is_leaf(t) || mat[t->lix - 1] || is_kernel_op(t)) return 0;
    if (--*left < 0) return 1;
    if (add && t->op == OP_MUL) return 1;
    const int a = t->op == OP_ADD || t->op == OP_SUB || (add && (is_move(t->op) || t->op == OP_NEG));
    for (int k = 0; k < t->nin; k++)
        if (two_roundings(t->in[k], mat, a, left)) return 1;
    return 0;
}
static void amax_mat(lw *L, int *mat)
{
    const char *e = getenv("NWC_AMAX_MAT");
    if (e && !strcmp(e, "0")) return;
    for (int i = 0; i < L->g.n; i++) {
        const nt_node *t = L->g.list[i];
        if (is_leaf(t) || t->op != OP_EQ) continue;
        for (int k = 0; k < 2; k++) {
            const nt_node *m = t->in[k], *x = t->in[!k];
            while (!is_leaf(m) && is_move(m->op)) m = m->in[0];
            if (is_leaf(m) || m->op != OP_AMAX || m->in[0] != x) continue;
            while (!is_leaf(x) && is_move(x->op)) x = x->in[0];   /* (a pool's windows: the map under them) */
            if (two_roundings(x, mat, 0, &(int){1000})) mat[x->lix - 1] = 1, mat_why(L, x->lix - 1, "compared with its maximum");
        }
    }
}
jprog *nwc_lower(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int backend, const char *key, int sched)
{
    lw L = {.sched = backend == BK_GPU ? sched : 0};
    jprog *p = L.p = calloc(1, sizeof *p);
    if (!p) nwc_fail("out of memory");
    p->key = strdup(key), p->backend = backend, p->sched = L.sched;
    collect(nr, roots, &L.g);
    const int n = L.g.n;
    int *mat = calloc((size_t)n, sizeof *mat);
    L.slot = malloc((size_t)n * sizeof *L.slot);
    for (int i = 0; i < n; i++) L.slot[i] = -1;
    const double matlog = getenv("NWC_MAT_LOG") ? atof(getenv("NWC_MAT_LOG")) : 0;   /* (NWC_MAT_LOG=MB: each node of MB or more given a buffer, and why) */
    if (nwc_perflint() || matlog > 0) L.matw = calloc((size_t)n, sizeof *L.matw);
    for (int i = 0; i < nr; i++) mat[roots[i]->lix - 1] = 1, mat_why(&L, roots[i]->lix - 1, "a step output");
    /* a small function of the indices alone (constants, aranges, elementwise and movement ops of them: an upsample's weights)
       is recomputed wherever it is read, not given a kernel and a buffer */
    char *pure = calloc((size_t)n, 1);
    for (int i = 0; i < n; i++) {
        const nt_node *t = L.g.list[i];
        if (t->op == OP_CONST || t->op == OP_ARANGE) { pure[i] = 1; continue; }
        if (is_leaf(t) || !(is_elem(t->op) || is_move(t->op)) || nwc_numel(t) > 4096) continue;
        pure[i] = 1;
        for (int k = 0; k < t->nin; k++) pure[i] &= pure[t->in[k]->lix - 1];
    }
    /* NWC_ACT at the producers: an elementwise function of stored tensors (and of small ones: statistics, parameters), a group
       norm and activation of a stored conv output or their gradients, is recomputed where it is read (a few operations on a
       1-byte load), never written out, however many read it (ufsm: the normalised activations are never materialised) */
    char *sfed = calloc((size_t)n, 1);
    for (int i = 0; nwc_act_out() && i < n; i++) {
        const nt_node *t = L.g.list[i];
        if (is_qst(t)) { sfed[i] = 1; continue; }
        if (is_leaf(t) || !((is_elem(t->op) && !is_kernel_op(t)) || is_move(t->op))) continue;
        int any = 0, ok = 1;
        for (int k = 0; k < t->nin; k++)
            if (sfed[t->in[k]->lix - 1] == 1) any = 1;
            else if (sfed[t->in[k]->lix - 1] != 2 && nwc_numel(t->in[k]) * 8 >= nwc_numel(t)) ok = 0;
        sfed[i] = ok ? (any ? 1 : 2) : 0;   /* (2: from small tensors only, a broadcast statistic) */
    }
    /* an inference graph's forward direct convs read their operands from a buffer too: the operand of a 192^3 decoder conv, a
       concat of row-major tensors or a group norm's apply, staged 2.3x an element with scalar strided loads, cost more than an
       elementwise kernel writing it channels-last once. Convs of 32 or more output channels (NWC_INF_MAT=n: n or more; 0 off):
       below, mem bound, the buffer is traffic added (ufsm_tiny's 16-channel convs at 96^3 +6% with all). RTX PRO 4500, untuned,
       infer: winding 485 -> 456 ms, primus 33.4 -> 28.0, villawind 123.2 -> 118.2, lasagna 69.5 -> 67.0, wind96 27.3 -> 26.2,
       ufsm_tiny 11.9 -> 11.8, hecate96 20.5 -> 20.6; arenas up to 1.4x. Below 32 too when the operand reads its inputs more than 8
       times a value (heavy_operand: a concat with an up2 upsample; n2i's full-resolution 48 -> 16 conv staged it at x4.1). Not in training graphs (SC_MAT, the search's, decides
       there: the buffers live until the backward pass) */
    int inf_mat = 0, inf = backend == BK_GPU;
    for (int i = 0; i < n; i++) inf &= L.g.list[i]->op != OP_CONV_BWD_WEIGHT && L.g.list[i]->op != OP_CONV_BWD_DATA;
    {
        const char *im = getenv("NWC_INF_MAT");
        inf_mat = backend == BK_GPU && !(im && !strcmp(im, "0")) ? im ? atoi(im) : 32 : 0;
        for (int i = 0; i < n && inf_mat; i++)
            if (L.g.list[i]->op == OP_CONV_BWD_WEIGHT || L.g.list[i]->op == OP_CONV_BWD_DATA) inf_mat = 0;
    }
    /* (the shifted reads of each node: slices of an eighth of it or more, a stencil's or a pool's taps) */
    int *nsh = calloc((size_t)n, sizeof *nsh);
    for (int i = 0; i < n; i++) {
        const nt_node *u = L.g.list[i];
        if (!is_leaf(u) && u->op == OP_SLICE && nwc_numel(u) * 8 > nwc_numel(u->in[0])) nsh[u->in[0]->lix - 1]++;
    }
    /* consumers before producers: what each node's users need decides it */
    for (int i = n - 1; i >= 0; i--) {
        nt_node *t = L.g.list[i];
        if (is_leaf(t)) continue;
        /* (a view - a pad - of an expression read at more than 4 shifted places: the expression stored, not evaluated at each
           tap. A separable pool's second pass reads the first's padded output 25 times; inlined, a 25^3 mean was one kernel of
           16030 loads and 456 KB of local memory a thread, refused) */
        if (is_move(t->op) && nsh[i] > 4) L.mwhy = "a stencil's source, read at several shifted places", mat_below(&L, t, mat);
        if (is_kernel_op(t)) mat[i] = 1;
        if (L.g.users[i] > 1 && (!is_cheap(t->op) || narrows(t)) && !pure[i] && sfed[i] != 1 && !mat[i])
            mat[i] = 2, mat_why(&L, i, "several consumers (each would recompute it; recompute() keeps it when that is too costly)");   /* (2: for its users only, see recompute) */
        if (L.g.users[i] > 1 && is_cheap(t->op) && t->nin) {   /* (the bytes read again as floats, by several) */
            nt_node *u = t->in[0];
            while (!is_leaf(u) && is_cheap(u->op) && u->nin && !narrows(u)) u = u->in[0];
            if (narrows(u) && !is_leaf(u) && !pure[u->lix - 1] && !mat[u->lix - 1]) mat[u->lix - 1] = 2, mat_why(&L, u->lix - 1, "bytes several consumers read");
        }
        /* (a residual sum of a conv's output that only a group norm reads - its mean, its variance and its map, each both terms: stored
           by the conv's epilogue, which adds the statistics up too (stat_epi). The norm before Studio's last conv; inference graphs.
           NWC_GN_SRC=0: not) */
        if (inf_mat && t->op == OP_RESHAPE && L.g.users[i] > 1 && t->rank == 3 && gn_src(&L, t->in[0]))
            mat[t->in[0]->lix - 1] = 1, mat_why(&L, t->in[0]->lix - 1, "a group norm's input: read by its mean, its variance and its map");
        if (inf && mat[i] == 2 && res_src(&L, t)) mat[i] = 1, mat_why(&L, i, "a residual sum read more than once: a conv's epilogue stores it");
        /* (a direct conv evaluates its operands while staging them, each element a few times at most: they fuse in) */
        L.mwhy = t->op == OP_MATMUL ? "a GEMM's operand (a reduction boundary: each element read once a tile)"
                                    : "an operand of a conv the direct path does not take (a reduction boundary)";
        if ((t->op == OP_MATMUL || t->op >= OP_CONV) && !dconv_ok(&L, t)) {
            if (getenv("NWC_MAT_LOG") && (double)nwc_numel(t->in[0]) * 4 >= atof(getenv("NWC_MAT_LOG")) * 1e6) {
                char b1[96], b2[96];
                fprintf(stderr, "nwc mat: %s %s not direct, operand %s\n", nwc_op_name[t->op], nwc_shape_str(t, b1, sizeof b1), nwc_shape_str(t->in[0], b2, sizeof b2));
            }
            for (int k = 0; k < t->nin; k++)
                if (!attn_fuse(&L, t, k)) mat_below(&L, t->in[k], mat);
        }
        /* (SC_MAT: they get a buffer instead, an elementwise kernel computing each element once; the forward weights are
           packed anyway) */
        else if (t->op >= OP_CONV && ((L.sched & SC_MAT) || (inf_mat && t->op == OP_CONV && (t->shape[1] >= inf_mat || heavy_operand(t->in[0])) && !below_quant(t->in[0]))))
            for (int k = 0; k < t->nin && (L.mwhy = L.sched & SC_MAT ? "a direct conv's operand, materialised by schedule SC_MAT"
                                                                     : "a direct conv's operand, materialised for inference (NWC_INF_MAT)"); k++)
                if (k == 0 || t->op == OP_CONV_BWD_WEIGHT) mat_below(&L, t->in[k], mat);
        if (t->op == OP_GATHER) L.mwhy = "a gather's source (read at data-dependent places)", mat_below(&L, t->in[0], mat);
        if (t->op == OP_QUANT && t->a[0] == NT_FMT_MX4 && !t->a[1] && !is_leaf(t->in[0]))
            mat[t->in[0]->lix - 1] = 1, mat_why(&L, t->in[0]->lix - 1, "a precision change: the input of an MX4 rounding");
        if (t->op == OP_EXPAND && nwc_numel(t) > nwc_numel(t->in[0]) && !(up2_exp(t) && up2_fuse()))
            L.mwhy = "a broadcast's source (each element read many times)", mat_below(&L, t->in[0], mat);
    }
    mat_trace(&L, mat, "before mat_taps");
    mat_taps(&L, mat, nr, roots);
    mat_trace(&L, mat, "mat_taps");
    /* a stored format (NWC_ACT) of a direct conv's output read by nothing else: the conv's epilogue quantises and stores it
       (bf16 mma; NWC_NO_QEPI=1: a kernel of its own) */
    L.fq = calloc((size_t)n, 1), L.fqx = calloc((size_t)n, sizeof *L.fqx);
    {
        const char *qe = getenv("NWC_NO_QEPI"), *gm = getenv("NWC_GEMM");
        const int on = backend == BK_GPU && !(qe && strcmp(qe, "0")) && gm && !strcmp(gm, "bf16");
        const char *fx = getenv("NWC_NO_QEPIX");
        for (int i = 0; on && i < n; i++) {
            nt_node *t = L.g.list[i], *y = t->nin ? t->in[0] : nullptr;
            if (!is_qst(t) || is_leaf(y)) continue;
            /* (or a function of the conv's output alone and of small things, the bias, the ReLU: the epilogue evaluates it,
               find_epis' rule; NWC_NO_QEPIX=1: not so) */
            if (!dconv_fwd(&L, y) && !(fx && strcmp(fx, "0")) && y->rank == 5) y = fq_conv(&L, mat, y, nwc_numel(y), 0);
            if (!y || is_leaf(y) || !dconv_fwd(&L, y) || conv_strided(y) || L.g.users[y->lix - 1] != 1 || y->rank != 5) continue;
            int root = 0;
            for (int r = 0; r < nr; r++) root |= roots[r] == y;
            if (root || conv_fma(&L, y)) continue;
            L.fq[i] = 1, L.fqx[i] = y == t->in[0] ? 0 : y->lix, mat[y->lix - 1] = 0;
        }
    }
    /* a staged rounding (nwc_act_staged) read only by direct forward convs on the block-scaled mma: each one's staging rounds
       the expression a 32-channel block of a position at a time, as the reference stores it (else a QST kernel stores it) */
    L.sq = calloc((size_t)n, 1);
    {
        const char *nm = getenv("NWC_NO_MXMMA"), *gm = getenv("NWC_GEMM");
        /* (an e4m3 mma: block-scaled on sm_120a, plain on Ada; none before sm_89) */
        const char *sqe = mx_switch("NWC_SQ", "0");   /* (NWC_SQ=0: none staged, each stored once by a QST kernel) */
        const int on = backend == BK_GPU && !(nm && strcmp(nm, "0")) && gm && !strcmp(gm, "bf16") && nwc_gpu_has(GPU_F8MMA) && !(sqe && !strcmp(sqe, "0"));
        for (int i = 0; on && i < n; i++) {
            nt_node *t = L.g.list[i];
            if (!is_qst(t) || t->a[3] != 2 || t->rank != 5 || (t->a[0] != NT_FMT_MX8 && t->a[0] != NT_FMT_MX4)) continue;
            /* (a heavy one - an up2 upsample's 8 reads a value, concatenated with a skip: full WSM's 192^3 decoder convs staged it
               at x8.4 and x6.4 of their floors, 48 ms a window on an RTX 5060 Ti - stored once instead, its convs reading e4m3.
               NWC_SQ_HEAVY=0: staged) */
            static int sqh = -1;
            if (sqh < 0) sqh = !(getenv("NWC_SQ_HEAVY") && !strcmp(getenv("NWC_SQ_HEAVY"), "0"));
            if (sqh && heavy_operand(t->in[0])) {
                mat[i] = 1, mat_why(&L, i, "a staged rounding of a heavy operand (stored once, not staged by each conv)");
                continue;
            }
            /* (not an e2m1 rounding read by convs on e4m3 weights, the e2m1 widened onto the e4m3 mma: stored once, its convs read
               it as stored - mega2's student at P512 on an RTX PRO 6000 (job 1201): those convs staged 596 ms a step at x5.4-8.3
               their floor, stored 371 at x2.7 with 111 more in the writers, all its kernels 1780 -> 1557 ms; the same bits
               (mx_test sq_stored). NWC_SQ_W4=1: staged) */
            const int sw4 = getenv("NWC_SQ_W4") && strcmp(getenv("NWC_SQ_W4"), "0");   /* (read each time: mx_test sq_stored sets it) */
            const int f4off = getenv("NWC_MXF4") && !strcmp(getenv("NWC_MXF4"), "0");   /* (conv_cu.c plan's w4: e4m3 weights, NWC_MXF4=0, no kind::mxf4) */
            /* (nor one read by convs on e2m1 weights, kind::mxf4: the student with e2m1 weights at P512 on an RTX PRO 6000 (job 1264):
               staged mxf4q convs x8-23 their floor, all kernels 2092 ms a step; stored once (NWC_SQ=0) 1404, against 1677 for the
               e4m3 weights. NWC_SQ_F4=1: staged) */
            const int sf4 = getenv("NWC_SQ_F4") && strcmp(getenv("NWC_SQ_F4"), "0");
            int ok = 1, nu = 0, nb = 0, bud = 256;
            const nt_node *one = nullptr;
            ok &= (big_reads(t->in[0], nwc_numel(t), &one, &nb, &bud) && nb == 1) || cat_blocks(t);
            for (int r = 0; r < nr; r++) ok &= roots[r] != t;
            for (int j = i + 1; ok && j < n; j++) {
                const nt_node *u = L.g.list[j];
                for (int k = 0; k < u->nin; k++)
                    if (u->in[k] == t) {
                        nu++;
                        ok &= k == 0 && (u->op == OP_CONV || u->op == OP_CONV_BWD_DATA) && dconv_ok(&L, u) && !conv_strided(u) && !conv_fma(&L, u) &&
                              u->a[5] != NWC_W_BF16 && (t->a[0] != NT_FMT_MX4 || ((u->a[5] == NWC_W_E4M3 || f4off || !nwc_gpu_has(GPU_MXMMA)) ? sw4 : sf4));
                    }
            }
            if (ok && nu == L.g.users[i]) L.sq[i] = 1, mat[i] = 0;
        }
    }
    find_qsums(&L, mat, nr, roots, backend);
    find_dg_epi(&L, mat, nr, roots, backend);
    mat_trace(&L, mat, "before recompute");
    recompute(&L, mat, pure);
    mat_trace(&L, mat, "recompute");
    amax_mat(&L, mat);
    L.absorb = calloc((size_t)n, 1);
    mat_trace(&L, mat, "before stage_guard");
    stage_guard(&L, mat);
    mat_trace(&L, mat, "stage_guard");
    mat_trace(&L, mat, "before absorb");
    absorb(&L, mat, nr, roots);
    mat_trace(&L, mat, "absorb");
    if (nwc_perflint()) L.epw = calloc((size_t)n, sizeof *L.epw);
    mat_trace(&L, mat, "before find_epis");
    find_epis(&L, mat, nr, roots);
    mat_trace(&L, mat, "find_epis");
    mat_trace(&L, mat, "before find_gpairs");
    find_gpairs(&L, mat, nr, roots);
    mat_trace(&L, mat, "find_gpairs");
    mat_trace(&L, mat, "before find_gsplits");
    find_gsplits(&L, mat, nr, roots);
    mat_trace(&L, mat, "find_gsplits");
    mat_trace(&L, mat, "before kslot_guard");
    kslot_guard(&L, mat);
    mat_trace(&L, mat, "kslot_guard");
    /* slots: leaves in graph order (the binding order of every run), then the buffers */
    for (int i = 0; i < n; i++) {
        nt_node *t = L.g.list[i];
        if (is_leaf(t)) L.slot[i] = add_slot(p, t->op == OP_INPUT ? SB_INPUT : t->op == OP_PARAM ? SB_PARAM : SB_EXT, t);
    }
    for (int i = 0; i < n; i++)
        if (L.slot[i] < 0 && mat[i]) {
            L.slot[i] = add_slot(p, SB_TEMP, L.g.list[i]);
            if (L.g.list[i]->op == OP_SCATTER_ADD) p->slot[L.slot[i]].dt = NT_F32;
        }
    for (int i = 0; i < n; i++)
        if (is_qst(L.g.list[i]) && L.slot[i] >= 0 && p->slot[L.slot[i]].kind == SB_TEMP) qst_slot(&p->slot[L.slot[i]], L.g.list[i]);
    for (int i = 0; i < nr; i++)
        if (is_qst(roots[i])) nwc_fail("a stored format (NWC_ACT) as an output");
    L.stat_of = malloc((size_t)n * sizeof *L.stat_of), L.m2_of = malloc((size_t)n * sizeof *L.m2_of), L.m2s = calloc((size_t)n * 3, sizeof *L.m2s);
    for (int i = 0; i < n; i++) L.stat_of[i] = L.m2_of[i] = -1;
    if (backend == BK_GPU) find_stats(&L);
    L.vst_of = malloc((size_t)n * sizeof *L.vst_of);
    for (int i = 0; i < n; i++) L.vst_of[i] = -1;
    if (backend == BK_GPU) find_vstats(&L, nr, roots);
    lower_layout(&L, nr, roots);
    mat_trace(&L, mat, "before find_vnorm");
    find_vnorm(&L, mat, nr, roots, backend);
    mat_trace(&L, mat, "find_vnorm");
    /* an inference graph's materialised conv operand (NWC_INF_MAT) read only by direct forward convs on the bf16 mma: stored
       bf16 (each conv rounds it so when staging it anyway), written by a QST kernel. NWC_INF_BF16=1; off by default: winding infer
       (PRO 4500, untuned) 465 -> 466 ms, the 192^3 concat writers 6.65 -> 5.11 and 5.52 -> 3.64 ms but the 3x3 convs staging the
       bf16 operand slower than the f32 one (65x32 8.85 -> 11.13, 64x48 10.2 -> 11.6 ms; the 1x1 ones 4.24 -> 3.63) */
    {
        const char *ib = getenv("NWC_INF_BF16"), *gm = getenv("NWC_GEMM"), *hb = getenv("NWC_INF_HEAVY_BF16");
        const int on = inf_mat && ib && strcmp(ib, "0") && gm && !strcmp(gm, "bf16");
        /* (a heavy operand's buffer (heavy_operand: a concat with an up2 upsample) bf16 by default: n2i's 48 -> 16 full-resolution
           conv's operand, written f32 at x1.4 its floor, half the bytes written and read. NWC_INF_HEAVY_BF16=0: f32) */
        const int onh = inf_mat && gm && !strcmp(gm, "bf16") && !(hb && !strcmp(hb, "0"));
        for (int i = 0; (on || onh) && i < n; i++) {
            nt_node *t = L.g.list[i];
            const int s = L.slot[i];
            const int hv = onh && s >= 0 && !is_leaf(t) && heavy_operand(t);
            if (!on && !hv) continue;
            if (s < 0 || is_leaf(t) || is_kernel_op(t) || t->op == OP_QUANT || p->slot[s].kind != SB_TEMP || !p->slot[s].cl || p->slot[s].dt != NT_F32 ||
                t->rank != 5 || t->dt != NT_F32 || L.ep[i] || L.absorb[i] || L.stat_of[i] >= 0 || L.vst_of[i] >= 0 || L.m2_of[i] >= 0 || L.qsum[i] >= 0)
                continue;
            int ok = 1, nu = 0;
            for (int r = 0; r < nr; r++) ok &= roots[r] != t;
            for (int j = i + 1; ok && j < n; j++) {
                const nt_node *u = L.g.list[j];
                for (int k = 0; k < u->nin; k++)
                    if (u->in[k] == t) {
                        nu++;
                        ok &= k == 0 && u->op == OP_CONV && (u->shape[1] >= inf_mat || hv) && dconv_ok(&L, u) && !conv_strided(u) && !conv_fma(&L, u);
                    }
            }
            if (!ok || nu != L.g.users[i]) continue;
            if (!L.bfm) L.bfm = calloc((size_t)n, 1);
            L.bfm[i] = 1, p->slot[s].dt = (nt_dtype)ST_BF16;
        }
    }
    mat_trace(&L, mat, "before find_qabs");
    find_qabs(&L, mat, backend);
    mat_trace(&L, mat, "find_qabs");
    mat_trace(&L, mat, "before find_qcat");
    find_qcat(&L, mat, nr, roots, backend);
    mat_trace(&L, mat, "find_qcat");
    if (matlog > 0)
        for (int i = 0; i < n; i++) {
            const nt_node *t = L.g.list[i];
            char b1[96];
            if (mat[i] && !is_leaf(t) && (double)nwc_numel(t) * 4 >= matlog * 1e6)
                fprintf(stderr, "nwc mat: %s %s %.1f MB (f32), mat %d: %s\n", nwc_op_name[t->op], nwc_shape_str(t, b1, sizeof b1),
                        (double)nwc_numel(t) * 4 / 1e6, mat[i], L.matw[i] ? L.matw[i] : (is_kernel_op(t) ? "a kernel op" : "?"));
        }
    /* a training step's large buffers stored bf16 (NWC_STORE_BF16=MB: those of MB or more): an elementwise node's (a norm's centred
       and scaled volumes, the residual stream, the gradients through an activation: f32 1.8 GB each in megadv M3's 192^3
       encoder, five of them live at once in its backward) or a GEMM's output, when every reader decodes its loads (store_reader:
       maps, reductions, QST stores, GEMMs, the convs' operands, through views), or a direct conv's output (its epilogue rounds
       the stores, kern qo; NWC_STORE_BF16_CONV=0: not). Rounds them, a numerics change: off by default.
       NWC_STORE_BF16_WIDE=0: the first rule (elementwise producers, not channels-last, read by maps, reductions and QSTs only) */
    nwc_store_bf16_last = 0;
    {
        const char *sb = getenv("NWC_STORE_BF16"), *sw = getenv("NWC_STORE_BF16_WIDE");
        int asg = 0;   /* (nt_store16: an inference step's) */
        for (int r = 0; r < nr; r++) asg |= kinds[r] == 1;
        const double mb = sb ? atof(sb) * 1e6 : s16_now() && !asg ? 0.1 * 1e6 : 0;
        const char *sc = getenv("NWC_STORE_BF16_CONV");
        const int wide = !(sw && !strcmp(sw, "0")), sbc = !(sc && !strcmp(sc, "0"));
        /* (not an optimiser's step: what feeds only assignments, through maps, reductions and views - its moments, the new
           weights - stays f32; rounded, a bf16 master weight's stochastic rounding had nothing left to round: megadv M3's
           parameters under NWC_MASTER_BF16 and NWC_ADAMW8 did not move) */
        if (mb > 0 && backend == BK_GPU) {
            char *ok = malloc((size_t)n + 1), *has = calloc((size_t)n + 1, 1);
            L.upd = calloc((size_t)n + 1, 1);
            memset(ok, 1, (size_t)n + 1);
            for (int r = 0; r < nr; r++) {
                const int j = roots[r]->lix - 1;
                if (kinds[r] == 1 && targets && targets[r]) L.upd[j] = 2;   /* (an assignment's value) */
                else ok[j] = 0;                                              /* (an output) */
            }
            for (int j = n - 1; j >= 0; j--) {
                nt_node *u = L.g.list[j];
                if (L.upd[j] != 2) L.upd[j] = has[j] && ok[j];
                const int pass = L.upd[j] && !(u->op == OP_MATMUL || u->op >= OP_CONV || u->op == OP_SCATTER_ADD || u->op == OP_ALLREDUCE);
                for (int k = 0; k < u->nin; k++) {
                    const int a = u->in[k]->lix - 1;
                    if (a < 0 || a >= n || L.g.list[a] != u->in[k]) continue;
                    has[a] = 1, ok[a] &= pass;
                }
            }
            free(ok), free(has);
        }
        /* (never a coordinate: what a floor or a cast to an integer reads, and back through elementwise ops and views - a sampler's
           lattice and its floors, nt_sample3; bf16's 8 bits move an index past 256 and a voxel's fraction everywhere; nor a sine's
           or cosine's argument, whose error counts whole and not beside its size: a phase of 50 turns is right to .1 turn) */
        char *crd = mb > 0 && backend == BK_GPU ? calloc((size_t)n + 1, 1) : nullptr;
        for (int j = n - 1; crd && j >= 0; j--) {
            const nt_node *u = L.g.list[j];
            const int src = u->op == OP_FLOOR || u->op == OP_SIN || u->op == OP_COS || (u->op == OP_CAST && u->dt != NT_F32);
            if (!src && !(crd[j] && ((u->op >= OP_NEG && u->op <= OP_WHERE) || (u->op >= OP_RESHAPE && u->op <= OP_FLIP)))) continue;
            crd[j] = 1;
            for (int k = 0; k < u->nin; k++) {
                const int a = u->in[k]->lix - 1;
                if (a >= 0 && a < n && L.g.list[a] == u->in[k]) crd[a] = 1;
            }
        }
        if (mb > 0 && backend == BK_GPU) L.few = few_mark(&L);
        for (int i = 0; mb > 0 && backend == BK_GPU && i < n; i++)
            if (!crd[i] && !store_skip(&L, mat, roots, nr, i, mb, wide, sbc)) p->slot[L.slot[i]].dt = (nt_dtype)ST_BF16, nwc_store_bf16_last++;
        free(crd);
    }
    if (getenv("NWC_STORE_WHY") && backend == BK_GPU)   /* (the large f32 temporaries left and what reads them) */
        for (int i = 0; i < n; i++) {
            nt_node *t = L.g.list[i];
            const int s = L.slot[i];
            if (s < 0 || p->slot[s].kind != SB_TEMP || p->slot[s].dt != NT_F32 || (double)nwc_numel(t) * 4 < 1e8) continue;
            const char *sb = getenv("NWC_STORE_BF16"), *sc = getenv("NWC_STORE_BF16_CONV"), *sw = getenv("NWC_STORE_BF16_WIDE");
            const char *why = store_skip(&L, mat, roots, nr, i, sb ? atof(sb) * 1e6 : 0, !(sw && !strcmp(sw, "0")), !(sc && !strcmp(sc, "0")));
            fprintf(stderr, "nwc store: %s %.0f MB%s (%s; STORE_BF16 %s) users:", nwc_op_name[t->op], (double)nwc_numel(t) * 4e-6, p->slot[s].cl ? " cl" : "", why ? why : "?", sb ? sb : "unset");
            for (int j = i + 1; j < n; j++)
                for (int k = 0; k < L.g.list[j]->nin; k++)
                    if (L.g.list[j]->in[k] == t) fprintf(stderr, " %s/%d", nwc_op_name[L.g.list[j]->op], k);
            fprintf(stderr, "\n");
        }
    gemm_bf16_store(&L, mat, nr, roots);
    gemm_mx_store(&L, mat, nr, roots);
    for (int i = 0; i < n; i++) {
        const int q = L.qsum[i];
        if (q >= 0 && q < i) continue;   /* (a QST and the SUM it computes: built at the first of the two) */
        const int b0 = q >= 0 && L.g.list[i]->op == OP_SUM ? q : i;
        if ((L.qsk && L.qsk[b0]) || (L.vnsk && L.vnsk[b0])) continue;   /* (find_qabs, find_vnorm: built at another's place) */
        const int b = L.qab && L.qab[b0] ? L.qab[b0] - 1 : L.vn && L.vn[b0] ? L.vn[b0] - 1 : b0;   /* (... the kernel that computes it, there) */
        if (L.slot[b0] >= 0 && p->slot[L.slot[b0]].kind == SB_TEMP && L.stat_of[b0] < 0 && L.vst_of[b0] < 0 && !(L.absorb[b0] & 1) && L.ep[b0] >= 0) {
            const int nk0 = p->nk;
            build_kernel(&L, L.g.list[b], L.slot[b]);
            if (p->nk == nk0 + 1 && p->k[nk0].kind == K_QST && p->k[nk0].nst) qsum_partials(&L, nk0);
            if (p->nk == nk0 + 1 && p->k[nk0].dw == 2) dw_partials(&L, nk0);
            for (int j = nk0; j < p->nk; j++)   /* (p->nk read each time: conv_partials adds a kernel after the conv) */
                if (p->k[j].kind == K_CONV && p->k[j].dc[0]) conv_partials(&L, j);
            if (nwc_perflint() || nwc_mem_report() || getenv("NWC_PROFILE_OPS")) {   /* (the kernel's net op: lints, reports, NWC_PROFILE_OPS) */
                char op[256];
                const nt_node *on = L.ep[b] > 0 ? L.g.list[L.ep[b] - 1] : L.g.list[b];   /* (a conv's epilogue: the conv) */
                if (on->op == OP_QUANT && on->in[0]->op >= OP_CONV && on->in[0]->op <= OP_CONV_BWD_WEIGHT) on = on->in[0];   /* (its stored format) */
                nwc_lint_op(on, op, sizeof op);
                for (int j = nk0; j < p->nk; j++)
                    if (!p->k[j].lop) p->k[j].lop = strdup(op), p->k[j].lid = on->id + 1;
            }
        }
    }
    {
        int asg = 0;
        for (int r = 0; r < nr; r++) asg |= kinds[r] == 1;
        if (backend == BK_GPU && !asg) pack_split(p);
    }
    if (backend == BK_GPU) gemm_rowstats(p);
    if (backend == BK_GPU) gsplit(p);
    if (backend == BK_GPU) redfuse(p);
    if (backend == BK_GPU)
        for (int i = 0; i < p->nk; i++) tmap_split(p, &p->k[i]);
    if (backend == BK_GPU) scatter_chunks(p);
    if (backend == BK_GPU)   /* a block reduction split over S blocks: their partial sums and counters, summed in a fixed order (emit.c) */
        for (int i = 0; i < p->nk; i++) {
            kern *k = &p->k[i];
            if (nwc_attn_fixed(k) || nwc_attn_pre(k)) {   /* the attention backward's dq in fixed point and a flag a query (attn_cu.c emit_bwd2) */
                k->part = new_slot(p, NT_F32, (int64_t)(nwc_attn_part_bytes(k, nullptr) / 4)) + 1;
                continue;
            }
            if (k->kind == K_GEMM && (p->slot[k->out].dt == NT_F32 || (int)p->slot[k->out].dt == ST_BF16 || (k->gpair && (int)p->slot[k->out].dt == ST_MX8))) {   /* split-K's partials (emit.c gemm_finish; a bf16 output rounds there) */
                const int64_t n = nwc_gemm_part_floats(p, k);
                if (n) k->part = new_slot(p, NT_F32, n) + 1;
                continue;
            }
            if (k->kind == K_SCATTER) {   /* exact sums (emit.c): 128-bit fixed point + a float for the rest, an output each */
                if (scatter_exact(k)) k->part = new_slot(p, NT_F32, 6 * (k->sn ? k->sn : p->slot[k->out].numel)) + 1;
                continue;
            }
            const int S = k->kind == K_MAP && p->slot[k->out].dt == NT_F32 ? nwc_cu_split(p, k) : 1;
            if (S > 1) {
                int64_t total = 1;
                for (int d = 0; d < k->rank; d++) total *= k->shape[d];
                k->part = new_slot(p, NT_F32, total * (S * (1 + (int64_t)k->nxo) + 1)) + 1;   /* (redfuse: a row of partials an output) */
            }
        }
    for (int s = 0; s < p->nslot; s++)
        if (p->slot[s].kind == SB_INPUT && p->slot[s].node->a[0] > p->nrep) p->nrep = (int)p->slot[s].node->a[0];
    for (int i = 0, h = nwc_wino_f16(); i < p->nk; i++)
        if (p->k[i].kind == K_CONV || p->k[i].kind == K_CONVW) p->k[i].whf = h;
    for (int i = 0; i < p->nk; i++)
        if (p->k[i].kind == K_ATTN && !p->k[i].dc[7]) {
            const char *e = getenv("NWC_ATTN_F16");
            p->k[i].phf = e && strcmp(e, "0");
        }
    for (int i = 0; i < p->nk; i++)
        if (p->k[i].ar) {
            if (p->slot[p->k[i].out].dt != NT_F32 || p->slot[p->k[i].out].cl) nwc_fail("an all-reduce of a stored format");
            p->nrep = p->k[i].ar;
        }
    p->root = calloc((size_t)nr, sizeof *p->root), p->nroot = nr;
    for (int i = 0; i < nr; i++) p->root[i] = (jroot){L.slot[roots[i]->lix - 1], kinds[i], targets ? targets[i] : nullptr};
    for (int i = 0; i < nr; i++) {   /* a parameter stored as bf16: the new value's buffer bf16 too (its store rounds; then copied as it is) */
        const jroot *r = &p->root[i];
        if (r->kind != 1 || !r->target || !r->target->pbf) continue;
        jslot *q = &p->slot[r->slot];
        if ((int)q->dt == ST_BF16) continue;
        int other = q->kind != SB_TEMP || q->dt != NT_F32;
        for (int j = 0; j < nr && !other; j++) other = j != i && p->root[j].slot == r->slot && p->root[j].kind != 1;
        if (other) nwc_fail("%s (stored as bf16): assigned a value that is also an output or not a computed f32 tensor", r->target->name);
        q->dt = (nt_dtype)ST_BF16;
    }
    assign_inplace(p);
    if (backend == BK_GPU) hfuse(p);
    order_check(p);
    if (L.matw && L.epw) {   /* NWC_PERFLINT: fusions blocked (after redfuse and hfuse moved the kernels: found by their node, kern lid) */
        int *ord = malloc(sizeof *ord * (size_t)(n + 1));
        for (int i = 0; i < n; i++) ord[i] = i;
        for (int i = 1; i < n; i++)   /* (list indices by node id; ids ascend in the list mostly: an insertion sort is near linear) */
            for (int j = i; j > 0 && L.g.list[ord[j]]->id < L.g.list[ord[j - 1]]->id; j--) {
                const int t = ord[j];
                ord[j] = ord[j - 1], ord[j - 1] = t;
            }
        for (int ki = 0; ki < p->nk; ki++) {
            const kern *k = &p->k[ki];
            if (!k->lid) continue;
            int lo = 0, hi = n - 1, b = -1;
            while (lo <= hi) {
                const int m = (lo + hi) / 2;
                const uint64_t id = L.g.list[ord[m]]->id;
                if (id == k->lid - 1) { b = ord[m]; break; }
                if (id < k->lid - 1) lo = m + 1; else hi = m - 1;
            }
            if (b < 0 || L.slot[b] < 0) continue;
            const double mb = (double)nwc_slot_bytes(&p->slot[L.slot[b]]) / 1e6;
            if (L.epw[b] && k->kind == K_MAP)   /* (by index at the build, it named the wrong kernel once redfuse and hfuse moved them) */
                nwc_lint(p, ki, "fusion-blocked", 1, nullptr, "a conv's output read by this elementwise chain alone (its epilogue then computes it, one f32 pass instead of three)",
                         "an elementwise map over a conv's output is a kernel of its own, not the conv's epilogue: %s", L.epw[b]);
            else if (k->kind == K_MAP && k->out == L.slot[b] && L.matw[b] && map_node(L.g.list[b]))
                /* (an elementwise result given a buffer: its bytes written and read back are what fusing it would save) */
                nwc_lint(p, ki, "fusion-blocked", -1, nullptr, "fewer consumers, or the consumer able to evaluate it in place (a direct conv stages its operand)",
                         "an elementwise result stored, %.1f MB written and read back by %d consumer(s): %s", mb, L.g.users[b], L.matw[b]);
            else if (k->kind == K_QST && k->out == L.slot[b])
                nwc_remark("lower", 3, p, ki, nullptr, "fusion-precision", -1, "its producer's epilogue storing it (a direct conv on the bf16 mma: NWC_GEMM=bf16)",
                           "a precision change stored by a kernel of its own (%s, %.1f MB): its producer is not a direct conv's epilogue",
                           (int)p->slot[k->out].dt == ST_MX4 ? "e2m1" : (int)p->slot[k->out].dt == ST_MX8 ? "e4m3" : "bf16", mb);
        }
        free(ord);
    }
    if (getenv("NWC_KDUMP")) kdump(p);
    for (int s = 0; s < p->nslot; s++) p->slot[s].node = nullptr;   /* nodes die with the step */
    free(mat), free(pure), free(sfed), free(nsh), free(L.absorb), free(L.slot), free(L.stat_of), free(L.vst_of), free(L.m2_of), free(L.m2s), free(L.fq), free(L.fqx), free(L.sq), free(L.qsum), free(L.ep), free(L.gp), free(L.gs), free(L.epw), free(L.matw), free(L.bfm), free(L.upd), free(L.few), free(L.qab), free(L.qsk), free(L.vn), free(L.vnsk), free(L.qcs), free(L.qcq), free(L.qnost);
    release(&L.g);
    roofline(p);
    nwc_plan(p);   /* the arena: temporaries, and on the GPU the inputs too (plan.c) */
    if (backend == BK_GPU && nwc_perflint()) lint_convs(p);
    return p;
}

void nwc_prog_free(jprog *p)
{
    nwc_lint_forget(p);
    for (int i = 0; i < p->nk; i++) x_free(&p->k[i].p), free(p->k[i].hsl ? p->k[i].hsl - 1 : nullptr), free(p->k[i].pv), free(p->k[i].lop);
    free(p->k), free(p->slot), free(p->root), free(p->xf), free(p->xfi), free(p->key), free(p->cfn), free(p->ptx), free(p->kn), free(p->kmod), free(p->ovk), free(p->ovq), free(p->ovld), free(p->ovst), free(p->cfg), free(p);
}
