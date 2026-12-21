/* The e-graph of NWC_GRAPHOPT (egraph.h): e-nodes, e-classes, congruence closure, analyses, pattern matching and the
   equality-saturation loop. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "egraph.h"

static double wall_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec * 1e-6;
}
/* The graph optimiser's clock (its budgets, NWC_GRAPHOPT_MS): work done, not time, so the same graph gets the same search
   and the same plan on a loaded machine as on an idle one (a wall-clock budget made the extraction, a weight gradient's
   GEMM form or its conv, vary run to run). Units: pattern-matching steps, e-nodes rebuilt, e-classes a cost walks, kernels
   lowered, weighted; NWC_GRAPHOPT_UPMS (300000) of them a "millisecond" (about one on a laptop CPU). The wall clock past 8x the
   work's time moves it on all the same (a far slower machine still ends). NWC_GRAPHOPT_WALL=1: the wall clock. */
long long nwc_gopt_work;
double nwc_gopt_ms(void)
{
    static int wall = -1;
    static double upms, w0;
    if (wall < 0) {
        const char *e = getenv("NWC_GRAPHOPT_WALL"), *u = getenv("NWC_GRAPHOPT_UPMS");
        wall = e && strcmp(e, "0");
        upms = u && atof(u) > 0 ? atof(u) : 300000;
        w0 = wall_ms();
    }
    const double w = wall_ms() - w0;
    if (wall) return w;
    const double v = (double)nwc_gopt_work / upms;
    return v > w / 8 ? v : w / 8;
}
#define now_ms nwc_gopt_ms
static void *xrealloc(void *p, size_t n)
{
    p = realloc(p, n ? n : 1);
    if (!p) nwc_fail("out of memory");
    return p;
}
#define GROW(p, n, cap) do { if ((n) == (cap)) { (cap) = (cap) ? 2 * (cap) : 16; (p) = xrealloc((p), (size_t)(cap) * sizeof *(p)); } } while (0)

eg *eg_new(void)
{
    eg *g = calloc(1, sizeof *g);
    g->htcap = 1 << 12;
    g->ht = calloc((size_t)g->htcap, sizeof *g->ht);
    g->maxnodes = 1 << 30;
    return g;
}
void eg_free(eg *g)
{
    if (!g) return;
    for (int i = 0; i < g->nc; i++) free(g->c[i].nodes), free(g->c[i].users);
    free(g->n), free(g->uf), free(g->c), free(g->ht), free(g);
}
int eg_find(eg *g, int c)
{
    int r = c;
    while (g->uf[r] != r) r = g->uf[r];
    while (g->uf[c] != r) { const int n = g->uf[c]; g->uf[c] = r, c = n; }
    return r;
}

/* ---- hash-consing ---- */
static int commutes(const enode *n)
{
    return (n->op == OP_ADD || n->op == OP_MAX || n->op == OP_MIN || n->op == OP_EQ || (n->op == OP_MUL && !n->a[0] && !n->a[1])) && !n->sb;
}
static void canon(eg *g, enode *n)
{
    for (int i = 0; i < n->nin; i++) n->ch[i] = eg_find(g, n->ch[i]);
    if (commutes(n) && n->ch[0] > n->ch[1]) { const int t = n->ch[0]; n->ch[0] = n->ch[1], n->ch[1] = t; }
}
static uint64_t mix(uint64_t h, uint64_t v) { return (h ^ v) * 0x100000001b3ull; }
static uint64_t nhash(const enode *n)
{
    uint64_t h = 1469598103934665603ull;
    h = mix(h, (uint64_t)n->op | (uint64_t)n->dt << 16 | (uint64_t)n->rank << 24 | (uint64_t)n->nin << 32 | (uint64_t)n->opq << 40);
    if (n->opq) return mix(mix(h, (uint64_t)(uintptr_t)n->orig), (uint64_t)n->a[0]);
    for (int i = 0; i < n->nin; i++) h = mix(h, (uint64_t)n->ch[i]);
    for (int i = 0; i < n->rank; i++) h = mix(h, (uint64_t)n->shape[i]);
    for (int i = 0; i < NT_MAXDIM; i++) h = mix(mix(h, (uint64_t)n->a[i]), (uint64_t)n->b[i]);
    for (int i = 0; i < 11; i++) h = mix(h, (uint64_t)n->cv[i]);
    uint64_t c;
    memcpy(&c, &n->c, 8);
    return mix(mix(h, c), (uint64_t)n->sb);
}
static int nsame(const enode *x, const enode *y)
{
    if (x->op != y->op || x->dt != y->dt || x->rank != y->rank || x->nin != y->nin || x->opq != y->opq) return 0;
    if (x->opq) return x->orig == y->orig && x->a[0] == y->a[0];
    for (int i = 0; i < x->nin; i++)
        if (x->ch[i] != y->ch[i]) return 0;
    return !memcmp(x->shape, y->shape, (size_t)x->rank * sizeof *x->shape) && !memcmp(x->a, y->a, sizeof x->a) && !memcmp(x->b, y->b, sizeof x->b) &&
           !memcmp(x->cv, y->cv, sizeof x->cv) && !memcmp(&x->c, &y->c, sizeof x->c) && x->sb == y->sb;
}
static void ht_grow(eg *g)
{
    free(g->ht);
    g->htcap *= 2;
    g->ht = calloc((size_t)g->htcap, sizeof *g->ht);
}
static int ht_find(eg *g, const enode *n, int insert_id)
{
    const uint64_t m = (uint64_t)g->htcap - 1;
    for (uint64_t i = nhash(n) & m;; i = (i + 1) & m) {
        const int k = g->ht[i];
        if (!k) {
            if (insert_id >= 0) g->ht[i] = insert_id + 1;
            return -1;
        }
        if (nsame(&g->n[k - 1], n)) return k - 1;
    }
}
static void ht_reset(eg *g)
{
    while (g->htcap < 4 * g->nn) g->htcap *= 2;
    free(g->ht);
    g->ht = calloc((size_t)g->htcap, sizeof *g->ht);
}

/* ---- analyses ---- */
static int64_t cnumel(const eclass *c)
{
    int64_t n = 1;
    for (int i = 0; i < c->rank; i++) n *= c->shape[i];
    return n;
}
static uint32_t ones(const eclass *c)
{
    uint32_t m = 0;
    for (int i = 0; i < c->rank; i++) m |= (c->shape[i] == 1) << i;
    return m;
}
/* a reshape's common refinement: the factors both shapes split into (strides that are boundaries on both sides); 0 when the
   boundaries do not nest (a reshape that is not a composition of splits and merges) */
static int refine(const int64_t *f, int fr, const int64_t *t, int tr, int64_t *b, int *nb)
{
    int64_t s[2 * NT_MAXDIM + 2];
    int n = 0;
    int64_t st = 1;
    s[n++] = 1;
    for (int i = fr - 1; i >= 0; i--) st *= f[i], s[n++] = st;
    st = 1;
    for (int i = tr - 1; i >= 0; i--) st *= t[i], s[n++] = st;
    for (int i = 1; i < n; i++)   /* sort, dedupe */
        for (int j = i; j > 0 && s[j] < s[j - 1]; j--) { const int64_t x = s[j]; s[j] = s[j - 1], s[j - 1] = x; }
    *nb = 0;
    for (int i = 0; i < n; i++)
        if (!*nb || s[i] != b[*nb - 1]) b[(*nb)++] = s[i];
    for (int i = 1; i < *nb; i++)
        if (b[i - 1] == 0 || b[i] % b[i - 1]) return 0;
    return 1;
}
/* the axes of `to` an axis mask of `from` maps to: exact 0 (constant axes): those all of whose factors lie in m's axes;
   exact 1 (a zero-sum set): those sharing a factor with m's axes (summing over them sums over all of m's) */
uint32_t eg_reshape_map(const int64_t *f, int fr, const int64_t *t, int tr, uint32_t m, int exact)
{
    int64_t b[2 * NT_MAXDIM + 2];
    int nb;
    if (!refine(f, fr, t, tr, b, &nb)) return 0;
    uint32_t out = 0;
    int64_t tl = 1;
    for (int j = tr - 1; j >= 0; j--) {
        const int64_t th = tl * t[j];
        int all = 1, any = 0;
        for (int k = 0; k + 1 < nb; k++) {
            if (b[k] < tl || b[k + 1] > th) continue;   /* factor [b[k], b[k+1]) within axis j */
            int64_t fl = 1;
            int in = 0;
            for (int i = fr - 1; i >= 0; i--) {
                const int64_t fh = fl * f[i];
                if (b[k] >= fl && b[k + 1] <= fh && f[i] > 1) in = (int)(m >> i & 1) ? 1 : 2;
                fl = fh;
            }
            if (in != 1) all = 0;
            if (in == 1) any = 1;
        }
        if (t[j] > 1 && (exact ? any : all)) out |= 1u << j;
        tl = th;
    }
    return out;
}

static int full_mask(const eclass *c) { return c->rank >= 32 ? -1 : (int)((1u << c->rank) - 1); }
static int zs_has(const eclass *c, uint32_t m)   /* the value sums to 0 over the axes m (some zero-sum set within m) */
{
    for (int i = 0; i < c->nzs; i++)
        if (c->zs[i] && (c->zs[i] & ~m) == 0) return 1;
    return 0;
}
static int zs_add(eclass *c, uint32_t m)
{
    if (!m || zs_has(c, m)) return 0;
    for (int i = 0; i < c->nzs; i++)
        if ((m & ~c->zs[i]) == 0) { c->zs[i] = m; return 1; }   /* (smaller set: stronger) */
    if (c->nzs < 2) { c->zs[c->nzs++] = m; return 1; }
    return 0;
}
static double fold1(int op, double x)
{
    switch (op) {
    case OP_NEG: return -x;
    case OP_EXP: return exp(x);
    case OP_LOG: return log(x);
    case OP_SQRT: return sqrt(x);
    case OP_RECIP: return 1 / x;
    case OP_RELU: return x > 0 ? x : 0;
    case OP_SIGMOID: return 1 / (1 + exp(-x));
    case OP_TANH: return tanh(x);
    case OP_ABS: return fabs(x);
    }
    return NAN;
}
static double fold2(int op, double a, double b)
{
    switch (op) {
    case OP_ADD: return a + b;
    case OP_SUB: return a - b;
    case OP_MUL: return a * b;
    case OP_DIV: return a / b;
    case OP_MAX: return a >= b ? a : b;
    case OP_MIN: return a <= b ? a : b;
    }
    return NAN;
}
/* centred along A: v - expand(mean_A v), or in the backward pass's form p + expand(sum_A(-p) / n) */
static int fillv(eg *g, int c, double *v)
{
    const eclass *k = &g->c[eg_find(g, c)];
    if (k->hasfill) *v = k->fill;
    return k->hasfill;
}
static int has_node(eg *g, int c, int op, int *out, int nmax)
{
    const eclass *k = &g->c[eg_find(g, c)];
    int n = 0;
    for (int i = 0; i < k->nn && n < nmax; i++)
        if (g->n[k->nodes[i]].op == op && !g->n[k->nodes[i]].dead) out[n++] = k->nodes[i];
    return n;
}
/* the class m is sum_A(v) / n_A (v's class given, or any: *v set) */
static uint32_t mean_of(eg *g, int m, int *v, int neg)
{
    int mu[4], sm[4];
    const int nm = has_node(g, m, OP_MUL, mu, 4);
    for (int i = 0; i < nm; i++) {
        const enode *x = &g->n[mu[i]];
        for (int o = 0; o < 2; o++) {
            double k;
            if (!fillv(g, x->ch[1 - o], &k)) continue;
            const int ns = has_node(g, x->ch[o], OP_SUM, sm, 4);
            for (int j = 0; j < ns; j++) {
                const enode *s = &g->n[sm[j]];
                const eclass *in = &g->c[eg_find(g, s->ch[0])];
                double n = 1;
                for (int d = 0; d < in->rank; d++)
                    if (s->a[0] >> d & 1) n *= (double)in->shape[d];
                if (fabs(k * n - 1) > 1e-9) continue;
                int u = eg_find(g, s->ch[0]);
                if (neg) {   /* sum_A(-p): u must hold neg(p) */
                    int ng[4], hit = -1;
                    const int nn = has_node(g, u, OP_NEG, ng, 4);
                    for (int q = 0; q < nn && hit < 0; q++)
                        if (*v < 0 || eg_find(g, g->n[ng[q]].ch[0]) == eg_find(g, *v)) hit = eg_find(g, g->n[ng[q]].ch[0]);
                    if (hit < 0) continue;
                    u = hit;
                } else if (*v >= 0 && u != eg_find(g, *v)) continue;
                *v = u;
                return (uint32_t)s->a[0];
            }
        }
    }
    return 0;
}
/* the contribution of node i to its class's analyses; returns 1 when the class changed */
static int make(eg *g, int i)
{
    const enode *n = &g->n[i];
    eclass *c = &g->c[eg_find(g, n->cls)];
    const eclass *x = n->nin ? &g->c[eg_find(g, n->ch[0])] : nullptr, *y = n->nin > 1 ? &g->c[eg_find(g, n->ch[1])] : nullptr;
    uint32_t cax = ones(c), z[4];
    int nz = 0, hf = 0;
    double fv = 0;
    if (!n->opq)   /* (an opaque node, a sparse conv or a node with its own buffer: no operands, n->nin 0) */
    switch (n->op) {
    case OP_CONST: cax = (uint32_t)full_mask(c), hf = 1, fv = n->c; break;
    case OP_EXPAND:
        cax |= x->cax | ones(x);
        if (x->hasfill) hf = 1, fv = x->fill;
        for (int k = 0; k < x->nzs; k++) z[nz++] = x->zs[k];
        break;
    case OP_RESHAPE:
        cax |= eg_reshape_map(x->shape, x->rank, c->shape, c->rank, x->cax | ones(x), 0);
        if (x->hasfill) hf = 1, fv = x->fill;
        for (int k = 0; k < x->nzs; k++) z[nz++] = eg_reshape_map(x->shape, x->rank, c->shape, c->rank, x->zs[k], 1);
        break;
    case OP_PERMUTE:
        for (int d = 0; d < c->rank; d++) cax |= (x->cax >> n->a[d] & 1) << d;
        for (int k = 0; k < x->nzs; k++) {
            uint32_t m = 0;
            for (int d = 0; d < c->rank; d++) m |= (x->zs[k] >> n->a[d] & 1) << d;
            z[nz++] = m;
        }
        if (x->hasfill) hf = 1, fv = x->fill;
        break;
    case OP_SLICE: case OP_FLIP: cax |= x->cax; if (x->hasfill) hf = 1, fv = x->fill; break;
    case OP_PAD: {
        uint32_t p = 0;
        for (int d = 0; d < c->rank; d++) p |= (n->a[d] || n->b[d]) << d;
        cax |= x->cax & ~p;
        if (x->hasfill && x->fill == 0) hf = 1, fv = 0;
        break;
    }
    case OP_CAST: case OP_ALLREDUCE:
        cax |= x->cax;
        if (x->hasfill && (n->op == OP_ALLREDUCE || n->dt == NT_F32)) hf = 1, fv = x->fill;
        for (int k = 0; k < x->nzs; k++) z[nz++] = x->zs[k];
        break;
    case OP_QUANT:
        if (!n->a[2]) cax |= x->cax;   /* (a stochastic rounding is keyed by the element: not constant) */
        if (x->hasfill && x->fill == 0) hf = 1, fv = 0;
        break;
    case OP_SUM: case OP_AMAX:
        cax |= x->cax | (uint32_t)n->a[0];
        if (x->hasfill) {
            double k = 1;
            for (int d = 0; d < x->rank; d++)
                if (n->a[0] >> d & 1) k *= (double)x->shape[d];
            hf = 1, fv = n->op == OP_SUM ? x->fill * k : x->fill;
        }
        if (n->op == OP_SUM && zs_has(x, (uint32_t)n->a[0])) hf = 1, fv = 0;   /* a zero-sum set summed over */
        if (n->op == OP_SUM)
            for (int k = 0; k < x->nzs; k++)
                if (!(x->zs[k] & (uint32_t)n->a[0])) z[nz++] = x->zs[k];
        break;
    case OP_MATMUL: case OP_CONV: case OP_CONV_BWD_DATA: case OP_CONV_BWD_WEIGHT:
        if ((x->hasfill && x->fill == 0) || (y->hasfill && y->fill == 0)) hf = 1, fv = 0;
        break;
    default:
        if (n->op >= OP_NEG && n->op <= OP_ABS) {
            cax |= x->cax;
            if (x->hasfill && n->dt == NT_F32) hf = 1, fv = fold1(n->op, x->fill);
            if (n->op == OP_NEG)
                for (int k = 0; k < x->nzs; k++) z[nz++] = x->zs[k];
        } else if (n->op >= OP_ADD && n->op <= OP_MIN && y) {
            cax |= x->cax & y->cax;
            if (x->hasfill && y->hasfill && n->dt == NT_F32) hf = 1, fv = fold2(n->op, x->fill, y->fill);
            else if (n->op == OP_MUL && !n->a[0] && ((x->hasfill && x->fill == 0) || (y->hasfill && y->fill == 0))) hf = 1, fv = 0;
            if (n->op == OP_ADD || n->op == OP_SUB) {   /* zero-sum over the union of the operands' sets */
                for (int a = 0; a < x->nzs; a++)
                    for (int b = 0; b < y->nzs; b++) z[nz < 4 ? nz++ : 3] = x->zs[a] | y->zs[b];
                if (x->hasfill && x->fill == 0)
                    for (int b = 0; b < y->nzs; b++) z[nz < 4 ? nz++ : 3] = y->zs[b];
                if (y->hasfill && y->fill == 0)
                    for (int a = 0; a < x->nzs; a++) z[nz < 4 ? nz++ : 3] = x->zs[a];
            }
            if (n->op == OP_MUL || n->op == OP_DIV) {   /* scaled by what is constant over the set */
                for (int a = 0; a < x->nzs; a++)
                    if ((x->zs[a] & ~(y->cax | ones(y))) == 0) z[nz < 4 ? nz++ : 3] = x->zs[a];
                if (n->op == OP_MUL)
                    for (int b = 0; b < y->nzs; b++)
                        if ((y->zs[b] & ~(x->cax | ones(x))) == 0) z[nz < 4 ? nz++ : 3] = y->zs[b];
            }
            /* centring: v - expand(sum_A(v) / n), p + expand(sum_A(-p) / n) */
            if ((n->op == OP_SUB || n->op == OP_ADD) && c->dt == NT_F32) {
                for (int o = 0; o < (n->op == OP_ADD ? 2 : 1); o++) {
                    int ex[4];
                    const int ne = has_node(g, n->ch[1 - o], OP_EXPAND, ex, 4);
                    for (int e = 0; e < ne; e++) {
                        int v = eg_find(g, n->ch[o]);
                        const uint32_t A = mean_of(g, g->n[ex[e]].ch[0], &v, n->op == OP_ADD);
                        if (A && v == eg_find(g, n->ch[o])) z[nz < 4 ? nz++ : 3] = A;
                    }
                }
            }
        }
    }
    int ch = 0;
    if ((c->cax | cax) != c->cax) c->cax |= cax, ch = 1;
    if (hf && !c->hasfill && isfinite(fv)) c->hasfill = 1, c->fill = fv, ch = 1;
    for (int k = 0; k < nz; k++) ch |= zs_add(c, z[k]);
    return ch;
}

/* ---- nodes and classes ---- */
static int new_class(eg *g, const enode *n)
{
    if (g->nc == g->cc) {
        g->cc = g->cc ? 2 * g->cc : 64;
        g->c = xrealloc(g->c, (size_t)g->cc * sizeof *g->c);
        g->uf = xrealloc(g->uf, (size_t)g->cc * sizeof *g->uf);
    }
    const int k = g->nc++;
    memset(&g->c[k], 0, sizeof g->c[k]);
    g->uf[k] = k;
    eclass *c = &g->c[k];
    c->dt = n->dt, c->rank = n->rank;
    memcpy(c->shape, n->shape, sizeof c->shape);
    return k;
}
int eg_add(eg *g, const enode *in)
{
    enode n = *in;
    canon(g, &n);
    n.dead = 0;
    if (4 * (g->nn + 1) > g->htcap) {
        ht_grow(g);
        for (int i = 0; i < g->nn; i++)
            if (!g->n[i].dead) ht_find(g, &g->n[i], i);
    }
    const int f = ht_find(g, &n, -1);
    if (f >= 0) return eg_find(g, g->n[f].cls);
    const int c = new_class(g, &n);
    n.cls = c;
    GROW(g->n, g->nn, g->cn);
    const int id = g->nn++;
    g->n[id] = n;
    g->n[id].orank = id;
    ht_find(g, &g->n[id], id);
    eclass *k = &g->c[c];
    GROW(k->nodes, k->nn, k->cn);
    k->nodes[k->nn++] = id;
    for (int i = 0; i < n.nin; i++) {
        eclass *u = &g->c[n.ch[i]];
        GROW(u->users, u->nu, u->cu);
        u->users[u->nu++] = id;
    }
    make(g, id);
    return c;
}
int eg_union(eg *g, int a, int b)
{
    a = eg_find(g, a), b = eg_find(g, b);
    if (a == b) return 0;
    eclass *x = &g->c[a], *y = &g->c[b];
    if (x->rank != y->rank || memcmp(x->shape, y->shape, (size_t)x->rank * sizeof *x->shape)) {
        static int warned;
        if (!warned++) fprintf(stderr, "nwc graphopt: a merge of classes of different shapes refused (a rule's bug)\n");
        return 0;
    }
    if (x->nn + x->nu < y->nn + y->nu) { const int t = a; a = b, b = t; x = &g->c[a], y = &g->c[b]; }
    g->uf[b] = a;
    for (int i = 0; i < y->nn; i++) { GROW(x->nodes, x->nn, x->cn); x->nodes[x->nn++] = y->nodes[i]; }
    for (int i = 0; i < y->nu; i++) { GROW(x->users, x->nu, x->cu); x->users[x->nu++] = y->users[i]; }
    x->cax |= y->cax;
    if (y->hasfill && !x->hasfill) x->hasfill = 1, x->fill = y->fill;
    for (int i = 0; i < y->nzs; i++) zs_add(x, y->zs[i]);
    free(y->nodes), free(y->users);
    y->nodes = y->users = nullptr, y->nn = y->nu = y->cn = y->cu = 0;
    g->dirty = 1;
    return 1;
}
/* congruence closure from scratch (batch): rehash every node with canonical children, merge collisions, until none; then
   the classes' node and user lists, and the analyses to a fixed point */
void eg_rebuild(eg *g)
{
    nwc_gopt_work += 4LL * g->nn;
    for (int round = 0; round < 64; round++) {
        ht_reset(g);
        int merged = 0;
        for (int i = 0; i < g->nn; i++) {
            enode *n = &g->n[i];
            canon(g, n);
            n->dead = 0;
            const int f = ht_find(g, n, i);
            if (f >= 0 && f != i) {
                merged |= eg_union(g, f >= 0 ? g->n[f].cls : 0, n->cls);
                n->dead = 1;
                /* (the survivor stands for the step's node: the original extraction keeps every class it had) */
                if (n->orig && n->rule == -1 && (g->n[f].rule != -1 || n->orank < g->n[f].orank))
                    g->n[f].orig = n->orig, g->n[f].rule = -1, g->n[f].orank = n->orank;
            }
        }
        if (!merged) break;
    }
    for (int k = 0; k < g->nc; k++) g->c[k].nn = g->c[k].nu = 0;
    for (int i = 0; i < g->nn; i++) {
        enode *n = &g->n[i];
        n->cls = eg_find(g, n->cls);
        if (n->dead) continue;
        eclass *c = &g->c[n->cls];
        GROW(c->nodes, c->nn, c->cn);
        c->nodes[c->nn++] = i;
        for (int j = 0; j < n->nin; j++) {
            eclass *u = &g->c[n->ch[j]];
            if (u->nu && u->users[u->nu - 1] == i) continue;
            GROW(u->users, u->nu, u->cu);
            u->users[u->nu++] = i;
        }
    }
    for (int pass = 0; pass < 8; pass++) {
        int ch = 0;
        for (int i = 0; i < g->nn; i++)
            if (!g->n[i].dead) ch |= make(g, i);
        if (!ch) break;
    }
    g->dirty = 0;
}

int eg_leaf(eg *g, int rank, const int64_t *shape, int id)
{
    enode n = {.op = OP_INPUT, .dt = NT_F32, .rank = (uint8_t)rank, .opq = 1, .rule = -1};
    memcpy(n.shape, shape, (size_t)rank * sizeof *shape);
    n.a[0] = id;
    return eg_add(g, &n);
}
int eg_fill_class(eg *g, int rank, const int64_t *shape, double v)
{
    enode n = {.op = OP_CONST, .dt = NT_F32, .rank = (uint8_t)rank, .rule = 1012 /* (gopt.c: H_CONST) */, .c = v};
    memcpy(n.shape, shape, (size_t)rank * sizeof *shape);
    return eg_add(g, &n);
}

/* ---- the step's graph in, by node pointer ---- */
typedef struct { nt_node **k; int *v; int cap, n; } pmap;
void *eg_memo_new(void)
{
    pmap *m = calloc(1, sizeof *m);
    m->cap = 1 << 12;
    m->k = calloc((size_t)m->cap, sizeof *m->k), m->v = calloc((size_t)m->cap, sizeof *m->v);
    return m;
}
void eg_memo_free(void *p)
{
    pmap *m = p;
    if (m) free(m->k), free(m->v), free(m);
}
static int *pm_slot(pmap *m, nt_node *t, int ins)
{
    if (ins && 2 * (m->n + 1) > m->cap) {
        pmap o = *m;
        m->cap *= 2, m->n = 0;
        m->k = calloc((size_t)m->cap, sizeof *m->k), m->v = calloc((size_t)m->cap, sizeof *m->v);
        for (int i = 0; i < o.cap; i++)
            if (o.k[i]) *pm_slot(m, o.k[i], 1) = o.v[i];
        free(o.k), free(o.v);
    }
    uint64_t h = (uint64_t)(uintptr_t)t * 0x9e3779b97f4a7c15ull;
    for (uint64_t i = (h >> 20) & (uint64_t)(m->cap - 1);; i = (i + 1) & (uint64_t)(m->cap - 1)) {
        if (m->k[i] == t) return &m->v[i];
        if (!m->k[i]) {
            if (!ins) return nullptr;
            m->k[i] = t, m->n++;
            return &m->v[i];
        }
    }
}
static int opaque(const nt_node *t) { return t->op == OP_INPUT || t->op == OP_PARAM || t->xbuf || t->smask; }
static void node_attrs(enode *n, const nt_node *t)
{
    n->op = (int16_t)t->op, n->dt = (uint8_t)t->dt, n->rank = (uint8_t)t->rank, n->nin = (uint8_t)t->nin;
    memcpy(n->shape, t->shape, sizeof n->shape), memcpy(n->a, t->a, sizeof n->a), memcpy(n->b, t->b, sizeof n->b);
    memcpy(n->cv, t->cv, sizeof n->cv);
    n->c = t->c, n->sb = t->sblk[0], n->orig = (nt_node *)t, n->rule = -1;
}
int eg_of_nt(eg *g, nt_node *root, void *memo)
{
    pmap *m = memo;
    int *s = pm_slot(m, root, 0);
    if (s) return eg_find(g, *s - 1);
    /* iterative post-order (training graphs are deep) */
    int cap = 256, top = 0;
    nt_node **st = malloc((size_t)cap * sizeof *st);
    st[top++] = root;
    while (top) {
        nt_node *t = st[top - 1];
        if (pm_slot(m, t, 0)) { top--; continue; }
        int ready = 1;
        if (!opaque(t))
            for (int i = 0; i < t->nin; i++)
                if (!pm_slot(m, t->in[i], 0)) {
                    if (top == cap) st = xrealloc(st, (size_t)(cap *= 2) * sizeof *st);
                    st[top++] = t->in[i], ready = 0;
                }
        if (!ready) continue;
        top--;
        enode n = {0};
        node_attrs(&n, t);
        if (opaque(t)) n.opq = 1, n.nin = 0;
        else
            for (int i = 0; i < t->nin; i++) n.ch[i] = *pm_slot(m, t->in[i], 0) - 1;
        *pm_slot(m, t, 1) = eg_add(g, &n) + 1;
    }
    free(st);
    return eg_find(g, *pm_slot(m, root, 0) - 1);
}

/* ---- patterns ---- */
static int geo_eq(const ggeo *a, const ggeo *b) { return !memcmp(a->cv, b->cv, sizeof a->cv) && a->a0 == b->a0 && a->a4 == b->a4 && a->a5 == b->a5; }
static void geo_of(eg *g, const enode *n, ggeo *o)
{
    memset(o, 0, sizeof *o);
    memcpy(o->cv, n->cv, sizeof o->cv);
    o->a0 = n->a[0], o->a4 = n->a[4], o->a5 = n->a[5], o->rank = n->rank;
    const eclass *x = &g->c[eg_find(g, n->ch[0])], *y = &g->c[eg_find(g, n->ch[1])];
    if (n->op == OP_CONV) memcpy(o->xs, x->shape, sizeof o->xs), memcpy(o->ws, y->shape, sizeof o->ws);
    else if (n->op == OP_CONV_BWD_DATA) memcpy(o->xs, n->shape, sizeof o->xs), memcpy(o->ws, y->shape, sizeof o->ws);
    else memcpy(o->xs, x->shape, sizeof o->xs), memcpy(o->ws, n->shape, sizeof o->ws);
}
typedef struct { const gpat *p; int cls; } goal;
typedef struct { ematch_fn fn; void *ctx; int root; long budget; } mctx;
static int solve(eg *g, goal *st, int top, gbind *b, mctx *M);
/* the node n against p (its op already equal); children pushed as goals */
static int try_node(eg *g, const gpat *p, int ni, goal *st, int top, gbind *b, mctx *M)
{
    const enode *n = &g->n[ni];
    if ((n->op == OP_MUL && (n->a[0] || n->a[1])) || n->sb || n->opq) return 0;   /* (a sparsity mask's MUL: kept as it is) */
    if (n->op == OP_MATMUL && (n->a[0] || n->a[4])) return 0;   /* (nt_matmul_f32, a precision site: the rules' products have neither mark, so the f32 or the site's format would be lost) */
    const int k = gp_attr_kind(p->op);
    int bound = 0;
    if (k == 'A' || k == 'P' || k == 'G') {
        const int kk = k == 'A' ? 0 : k == 'P' ? 1 : 2;
        gattr *a = &b->at[kk][p->var];
        gattr v = {.set = 1};
        if (k == 'A') v.m = n->a[0];
        else if (k == 'P') {   /* (the generated rules were verified on transpositions: a transposition only) */
            int sw = 0;
            for (int d = 0; d < n->rank; d++) v.perm[d] = (int)n->a[d], sw += n->a[d] != d;
            if (sw != 2) return 0;
        }
        else geo_of(g, n, &v.g);
        if (a->set) {
            if (k == 'A' && a->m != v.m) return 0;
            if (k == 'P' && memcmp(a->perm, v.perm, sizeof v.perm)) return 0;
            if (k == 'G' && !geo_eq(&a->g, &v.g)) return 0;
        } else *a = v, bound = 1;
    }
    int r = 0;
    const int orders = commutes(n) && p->nin == 2 ? 2 : 1;
    for (int o = 0; o < orders && !r; o++) {
        for (int i = 0; i < p->nin; i++) st[top + i] = (goal){p->in[i], n->ch[o ? 1 - i : i]};
        r = solve(g, st, top + p->nin, b, M);
    }
    if (bound) b->at[k == 'A' ? 0 : k == 'P' ? 1 : 2][p->var].set = 0;
    return r;
}
static int solve(eg *g, goal *st, int top, gbind *b, mctx *M)
{
    nwc_gopt_work += 16;
    if (--M->budget < 0) return 1;
    if (!top) return M->fn(g, M->root, b, M->ctx);
    const goal gl = st[--top];
    const gpat *p = gl.p;
    const int c = eg_find(g, gl.cls);
    int r = 0;
    if (p->op == GP_VAR) {
        if (b->cls[p->var] >= 0) r = eg_find(g, b->cls[p->var]) == c ? solve(g, st, top, b, M) : 0;
        else b->cls[p->var] = c, r = solve(g, st, top, b, M), b->cls[p->var] = -1;
    } else if (p->op == GP_FILL) {
        const eclass *k = &g->c[c];
        if (k->hasfill) {
            if (p->var < 0) r = k->fill == p->c ? solve(g, st, top, b, M) : 0;
            else if (b->at[3][p->var].set) r = b->at[3][p->var].c == k->fill ? solve(g, st, top, b, M) : 0;
            else b->at[3][p->var] = (gattr){.set = 1, .c = k->fill}, r = solve(g, st, top, b, M), b->at[3][p->var].set = 0;
        }
    } else {
        const int op = p->op == GP_BC ? OP_EXPAND : p->op;
        const eclass *k = &g->c[c];
        for (int i = 0; i < k->nn && !r; i++) {
            const int ni = g->c[c].nodes[i];
            if (g->n[ni].op != op || g->n[ni].dead) continue;
            r = try_node(g, p, ni, st, top, b, M);
        }
    }
    st[top] = gl;
    return r;
}
static void bind_clear(gbind *b)
{
    for (int i = 0; i < GP_MAXV; i++) b->cls[i] = -1;
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < GP_MAXV; i++) b->at[k][i].set = 0;
}
/* every match of p rooted at node ni (p's op is the node's) */
static int match_node(eg *g, const gpat *p, int ni, ematch_fn fn, void *ctx, long budget)
{
    goal st[64];
    gbind b;
    bind_clear(&b);
    mctx M = {fn, ctx, eg_find(g, g->n[ni].cls), budget};
    if (g->c[M.root].dt != NT_F32) return 0;   /* (rules are about reals) */
    return try_node(g, p, ni, st, 0, &b, &M);
}
int eg_match(eg *g, const gpat *p, int cls, gbind *b, ematch_fn fn, void *ctx)
{
    goal st[64];
    mctx M = {fn, ctx, eg_find(g, cls), 1L << 40};
    st[0] = (goal){p, cls};
    bind_clear(b);
    return solve(g, st, 1, b, &M);
}

static int free_shape(const gpat *p) { return p->op == GP_BC || p->op == GP_FILL; }
static int64_t clen(int64_t in, int k, int s, int p, int d) { return (in + 2 * p - d * (k - 1) - 1) / s + 1; }
int eg_build(eg *g, const gpat *p, gbind *b, int rule, const int64_t *expect, int erank)
{
    nwc_gopt_work += 64;
    if (p->op == GP_VAR) return b->cls[p->var] >= 0 ? eg_find(g, b->cls[p->var]) : -1;
    if (p->op == GP_FILL) {
        if (!expect) return -1;
        const double v = p->var < 0 ? p->c : b->at[3][p->var].c;
        if (p->var >= 0 && !b->at[3][p->var].set) return -1;
        return eg_fill_class(g, erank, expect, v);
    }
    int in[3] = {-1, -1, -1};
    for (int i = 0; i < p->nin; i++)
        if (!free_shape(p->in[i]) && (in[i] = eg_build(g, p->in[i], b, rule, nullptr, 0)) < 0) return -1;
    const int ew = (p->op >= OP_NEG && p->op <= OP_MIN) || p->op == GP_BC;
    for (int i = 0; i < p->nin; i++)
        if (free_shape(p->in[i])) {
            int o = -1;
            for (int j = 0; j < p->nin; j++)
                if (in[j] >= 0) o = in[j];
            if (p->op == GP_BC) return -1;
            if (o >= 0 && ew) in[i] = eg_build(g, p->in[i], b, rule, g->c[o].shape, g->c[o].rank);
            else if (ew && expect) in[i] = eg_build(g, p->in[i], b, rule, expect, erank);
            if (in[i] < 0) return -1;
        }
    const eclass *x = p->nin ? &g->c[eg_find(g, in[0])] : nullptr, *y = p->nin > 1 ? &g->c[eg_find(g, in[1])] : nullptr;
    enode n = {.op = (int16_t)(p->op == GP_BC ? OP_EXPAND : p->op), .dt = NT_F32, .nin = (uint8_t)p->nin, .rule = rule};
    for (int i = 0; i < p->nin; i++) n.ch[i] = in[i];
    if (x && x->dt != NT_F32) return -1;
    if (y && y->dt != NT_F32) return -1;
    switch (p->op) {
    case GP_BC: {
        if (!expect || x->rank != erank) return -1;
        int same = 1;
        for (int d = 0; d < erank; d++) {
            if (x->shape[d] != expect[d] && x->shape[d] != 1) return -1;
            same &= x->shape[d] == expect[d];
        }
        if (same) return -1;
        n.rank = (uint8_t)erank;
        memcpy(n.shape, expect, (size_t)erank * sizeof *expect);
        break;
    }
    case OP_SUM: case OP_AMAX: {
        if (!b->at[0][p->var].set) return -1;
        const int64_t m = b->at[0][p->var].m;
        if (!m || m >> x->rank) return -1;
        n.rank = x->rank;
        for (int d = 0; d < x->rank; d++) n.shape[d] = m >> d & 1 ? 1 : x->shape[d];
        n.a[0] = m;
        break;
    }
    case OP_PERMUTE: {
        if (!b->at[1][p->var].set) return -1;
        const int *q = b->at[1][p->var].perm;
        n.rank = x->rank;
        for (int d = 0; d < x->rank; d++) {
            if (q[d] < 0 || q[d] >= x->rank) return -1;
            n.shape[d] = x->shape[q[d]], n.a[d] = q[d];
        }
        break;
    }
    case OP_MATMUL: {
        const int r = x->rank;
        if (r < 2 || y->rank != r || x->shape[r - 1] != y->shape[r - 2]) return -1;
        for (int d = 0; d < r - 2; d++)
            if (x->shape[d] != y->shape[d]) return -1;
        n.rank = (uint8_t)r;
        memcpy(n.shape, x->shape, sizeof n.shape);
        n.shape[r - 1] = y->shape[r - 1];
        break;
    }
    case OP_CONV: case OP_CONV_BWD_DATA: case OP_CONV_BWD_WEIGHT: {
        if (!b->at[2][p->var].set) return -1;
        const ggeo *G = &b->at[2][p->var].g;
        const int nd = G->cv[10];
        if (x->rank != nd + 2 || y->rank != nd + 2) return -1;
        int64_t X[NT_MAXDIM], W[NT_MAXDIM], Y[NT_MAXDIM];
        if (p->op == OP_CONV) memcpy(X, x->shape, sizeof X), memcpy(W, y->shape, sizeof W);
        else if (p->op == OP_CONV_BWD_DATA) memcpy(X, G->xs, sizeof X), memcpy(W, y->shape, sizeof W);
        else memcpy(X, x->shape, sizeof X), memcpy(W, G->ws, sizeof W);
        if (X[1] != W[1] * G->cv[9] || W[0] % G->cv[9]) return -1;
        Y[0] = X[0], Y[1] = W[0];
        for (int d = 0; d < nd; d++)
            if ((Y[2 + d] = clen(X[2 + d], (int)W[2 + d], G->cv[d], G->cv[3 + d], G->cv[6 + d])) < 1) return -1;
        const eclass *gg = p->op == OP_CONV_BWD_DATA ? x : p->op == OP_CONV_BWD_WEIGHT ? y : nullptr;
        if (gg && memcmp(gg->shape, Y, (size_t)(nd + 2) * sizeof *Y)) return -1;
        if (p->op == OP_CONV_BWD_DATA && memcmp(x->shape, Y, sizeof(int64_t) * 2) == 0 && 0) return -1;
        n.rank = (uint8_t)(nd + 2);
        memcpy(n.shape, p->op == OP_CONV ? Y : p->op == OP_CONV_BWD_DATA ? X : W, (size_t)(nd + 2) * sizeof *Y);
        memcpy(n.cv, G->cv, sizeof n.cv);
        n.a[0] = G->a0, n.a[4] = G->a4, n.a[5] = G->a5;
        break;
    }
    default:
        if (p->op >= OP_NEG && p->op <= OP_ABS) {
            n.rank = x->rank;
            memcpy(n.shape, x->shape, sizeof n.shape);
        } else if (p->op >= OP_ADD && p->op <= OP_MIN) {
            if (x->rank != y->rank || memcmp(x->shape, y->shape, (size_t)x->rank * sizeof *x->shape)) return -1;
            n.rank = x->rank;
            memcpy(n.shape, x->shape, sizeof n.shape);
        } else return -1;
    }
    if (expect && (n.rank != erank || memcmp(n.shape, expect, (size_t)erank * sizeof *expect))) return -1;
    return eg_add(g, &n);
}

/* ---- equality saturation ---- */
typedef struct { int cls; gbind b; } amatch;
typedef struct { amatch *m; int n, cap, lim; const gpat *rhs; } mlist;
static int collect_match(eg *g, int cls, gbind *b, void *ctx)
{
    (void)g;
    mlist *L = ctx;
    if (L->n >= L->lim) return 1;
    GROW(L->m, L->n, L->cap);
    L->m[L->n].cls = cls, L->m[L->n++].b = *b;
    return 0;
}
static unsigned attr_vars(const gpat *p, int kind)
{
    unsigned m = 0;
    if (p->op != GP_VAR && gp_attr_kind(p->op) == kind && p->var >= 0) m |= 1u << p->var;
    for (int i = 0; i < p->nin; i++) m |= attr_vars(p->in[i], kind);
    return m;
}
static int dir_ok(const gpat *l, const gpat *r)
{
    if (l->op == GP_VAR || l->op == GP_FILL) return 0;
    if (gp_vars(r) & ~gp_vars(l)) return 0;
    const int k[4] = {'A', 'P', 'G', 'c'};
    for (int i = 0; i < 4; i++)
        if (attr_vars(r, k[i]) & ~attr_vars(l, k[i])) return 0;
    return 1;
}
/* constant folding (egg's): a class the analysis proves constant gets a constant node */
int eg_fold(eg *g)
{
    int m = 0;
    const int nc = g->nc;
    for (int k = 0; k < nc; k++) {
        if (eg_find(g, k) != k || !g->c[k].hasfill || g->c[k].dt != NT_F32) continue;
        int has = 0;
        for (int i = 0; i < g->c[k].nn && !has; i++) has = g->n[g->c[k].nodes[i]].op == OP_CONST;
        if (has) continue;
        int64_t sh[NT_MAXDIM];
        memcpy(sh, g->c[k].shape, sizeof sh);
        m += eg_union(g, k, eg_fill_class(g, g->c[k].rank, sh, g->c[k].fill));
    }
    return m;
}
void eg_run(eg *g, const grule *R, int nr, int allow, eg_hand hand, void *hctx, int maxrounds, double ms, egstats *S)
{
    const double t0 = now_ms();
    const int ndir = 2 * nr;
    int *ban = calloc((size_t)ndir + 1, sizeof *ban), *bans = calloc((size_t)ndir + 1, sizeof *bans);
    mlist L = {0};
    S->stop = 0, S->applied = 0;
    int round = 0;
    eg_rebuild(g);
    int *opl = nullptr, *opo = calloc(OP_COUNT + 2, sizeof *opo);
    /* the hand rules first, to their own fixed point (few, targeted; the generated rules then explore around them, and
       the node limit cannot starve them) */
    for (int k = 0; hand && k < 4; k++) {
        int m = hand(g, hctx);
        m += eg_fold(g);
        eg_rebuild(g);
        S->applied += m;
        if (!m) break;
    }
    for (; round < maxrounds; round++) {
        const int nn0 = g->nn;
        int merges = 0;
        /* nodes by op */
        memset(opo, 0, (OP_COUNT + 2) * sizeof *opo);
        for (int i = 0; i < g->nn; i++)
            if (!g->n[i].dead) opo[g->n[i].op + 1]++;
        for (int o = 0; o < OP_COUNT + 1; o++) opo[o + 1] += opo[o];
        opl = xrealloc(opl, (size_t)(g->nn + 1) * sizeof *opl);
        int *fillp = calloc(OP_COUNT + 1, sizeof *fillp);
        for (int i = 0; i < g->nn; i++)
            if (!g->n[i].dead) opl[opo[g->n[i].op] + fillp[g->n[i].op]++] = i;
        free(fillp);
        for (int d = 0; d < ndir; d++) {
            const grule *r = &R[d / 2];
            if (r->exact > allow) continue;
            const gpat *l = d & 1 ? r->rhs : r->lhs, *rh = d & 1 ? r->lhs : r->rhs;
            if ((d & 1) && r->dir != 2) continue;
            if (!dir_ok(l, rh)) continue;
            if (ban[d] > round) continue;
            const int op = l->op == GP_BC ? OP_EXPAND : l->op;
            L.n = 0, L.lim = 4000 << bans[d];
            for (int j = opo[op]; j < opo[op + 1] && L.n < L.lim; j++) match_node(g, l, opl[j], collect_match, &L, 100000);
            if (L.n >= L.lim) {   /* (egg's backoff: a rule matching too often sits out rounds) */
                ban[d] = round + (1 << bans[d]), bans[d]++;
                continue;
            }
            for (int i = 0; i < L.n; i++) {
                const eclass *c = &g->c[eg_find(g, L.m[i].cls)];
                int ok = 1;
                for (int v = 0; v < GP_MAXV && ok; v++)   /* (a variable verified as reduced along A0 / A1) */
                    if (r->vred[v] && L.m[i].b.cls[v] >= 0) {
                        const eclass *x = &g->c[eg_find(g, L.m[i].b.cls[v])];
                        const gattr *A = &L.m[i].b.at[0][r->vred[v] - 1];
                        for (int d = 0; d < x->rank && ok; d++)
                            if (!A->set || (A->m >> d & 1 && x->shape[d] != 1)) ok = 0;
                    }
                if (!ok) continue;
                int64_t sh[NT_MAXDIM];
                memcpy(sh, c->shape, sizeof sh);
                const int rk = c->rank;
                const int nb = eg_build(g, rh, &L.m[i].b, d / 2, sh, rk);
                if (nb >= 0 && eg_union(g, L.m[i].cls, nb)) {
                    merges++;
                    if (S->fired) S->fired[d / 2]++;
                }
                if (g->nn > g->maxnodes) break;
            }
            if (g->nn > g->maxnodes || now_ms() - t0 > ms) break;
        }
        if (hand) merges += hand(g, hctx);
        merges += eg_fold(g);
        eg_rebuild(g);
        S->applied += merges;
        if (g->nn > g->maxnodes) {   /* (a last pass of the hand rules over what the generated ones found) */
            if (hand) S->applied += hand(g, hctx) + eg_fold(g), eg_rebuild(g);
            S->stop = 1, round++;
            break;
        }
        if (now_ms() - t0 > ms) { S->stop = 3; round++; break; }
        if (!merges && g->nn == nn0) { round++; break; }
        if (round + 1 == maxrounds) S->stop = 2;
    }
    S->rounds = round, S->nodes = g->nn, S->ms = now_ms() - t0;
    int nc = 0;
    for (int i = 0; i < g->nc; i++) nc += eg_find(g, i) == i;
    S->classes = nc;
    free(L.m), free(ban), free(bans), free(opl), free(opo);
}
