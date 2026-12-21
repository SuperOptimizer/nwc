/* NWC_GRAPHOPT=0|1|search: graph-level superoptimisation of a step's graph before lowering (docs/graphopt.md).
   The step's graph (forward, or forward and backward after nt_grad) goes into an e-graph; the generated rules
   (gopt_rules.inc, `nwc rulegen`) and the hand-written ones below are applied by equality saturation under a time, round
   and node bound; a graph is extracted by cost (greedy by a per-node roofline cost, then a local search over the
   rewritten classes with a fusion-aware cost of the whole DAG; NWC_GRAPHOPT_ALGO=taso: TASO's cost-based backtracking
   search over the same rewrites instead, both: the better of the two), and accepted only if lowering it (lower.c, the
   real fusion decisions) costs less on the roofline than lowering the original (search: if it runs faster on the device).
   The result is a plan replayed every step (new nodes over the step's own), cached per graph in memory and in
   <cache>/graphopt. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "egraph.h"
#include "joint.h"

/* ---- the rules ---- */
static const char *const gen_rules[][6] = {
#include "gopt_rules.inc"
    {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
};
enum { H_NORM, H_MERGE, H_MERGEW, H_MERGED, H_MERGEMM, H_FOLD1, H_AFFINE, H_POOL, H_PADCH, H_UPCONV, H_PERM, H_RESHAPE, H_CONST, H_N };
static const char *const hname[H_N] = {"norm-shift (bias before a normalisation)", "merge parallel convs", "merge parallel weight gradients",
                                       "merge data gradients", "merge parallel matmuls", "fold 1x1 conv into its producer",
                                       "fold affine into conv (PET correction)", "avg-pool + 1x1 conv = 2^3 stride-2 conv",
                                       "conv of a channel concat: weight slices", "1x1 conv commutes with linear upsample",
                                       "transposes compose", "reshapes compose", "constant folding (analyses)"};
static const int hexact[H_N] = {GX_REAL, GX_REAL, GX_REAL, GX_REAL, GX_REAL, GX_FMT, GX_FMT, GX_FMT, GX_BIT, GX_REAL, GX_BIT, GX_BIT, GX_REAL};

int gp_rules(const grule **out)
{
    static grule *R;
    static int n;
    if (!R) {
        const int m = (int)(sizeof gen_rules / sizeof *gen_rules) - 1;
        R = calloc((size_t)m + 1, sizeof *R);
        for (int i = 0; i < m; i++) {
            const char *e;
            grule *r = &R[n];
            r->lhs = gp_parse(gen_rules[i][0], &e), r->rhs = gp_parse(gen_rules[i][1], &e);
            if (!r->lhs || !r->rhs) nwc_fail("graphopt: rule %d does not parse: %s = %s", i, gen_rules[i][0], gen_rules[i][1]);
            r->name = gen_rules[i][0], r->dir = 2;
            r->exact = !strcmp(gen_rules[i][3], "bit") ? GX_BIT : !strcmp(gen_rules[i][3], "real") ? GX_REAL : GX_FMT;
            r->verified = !strcmp(gen_rules[i][4], "proved") ? GV_PROVED : GV_TESTED;
            const char *t = gen_rules[i][5];   /* the variables' types, in order */
            for (int v = 0; v < GP_MAXV && *t; v++) {
                while (v < GP_MAXV && !((gp_vars(r->lhs) | gp_vars(r->rhs)) >> v & 1)) v++;
                if (v >= GP_MAXV) break;
                r->vred[v] = t[0] == 'R' ? (char)(t[1] - '0' + 1) : 0;
                while (*t && *t != ' ') t++;
                while (*t == ' ') t++;
            }
            n++;
        }
    }
    *out = R;
    return n;
}

double nwc_gopt_ms(void);   /* (egraph.c: work done, not time) */
extern long long nwc_gopt_work;
#define now_ms nwc_gopt_ms
static double wall_now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec * 1e-6;
}
static double envf(const char *n, double d)
{
    const char *e = getenv(n);
    return e && *e ? atof(e) : d;
}
static int verbose(void)
{
    const char *e = getenv("NWC_GRAPHOPT_VERBOSE");
    return e && *e && strcmp(e, "0");
}
int nwc_graphopt_mode(void)   /* 0 off, 1 on, 2 search */
{
    const char *e = getenv("NWC_GRAPHOPT");
    if (!e || !*e || !strcmp(e, "0")) return 0;
    return !strcmp(e, "search") ? 2 : 1;
}
static int allow_exact(void)
{
    const char *e = getenv("NWC_GRAPHOPT_EXACT");
    return !e || !*e ? GX_FMT : !strcmp(e, "bit") ? GX_BIT : !strcmp(e, "real") ? GX_REAL : GX_FMT;
}

/* ---- e-graph helpers ---- */
static eclass *C(eg *g, int c) { return &g->c[eg_find(g, c)]; }
static int64_t numel_c(const eclass *c)
{
    int64_t n = 1;
    for (int i = 0; i < c->rank; i++) n *= c->shape[i];
    return n;
}
static int mk(eg *g, int op, int rank, const int64_t *shape, int nin, int a, int b, int rule)
{
    enode n = {.op = (int16_t)op, .dt = NT_F32, .rank = (uint8_t)rank, .nin = (uint8_t)nin, .rule = rule};
    memcpy(n.shape, shape, (size_t)rank * sizeof *shape);
    n.ch[0] = a, n.ch[1] = b;
    return eg_add(g, &n);
}
static int mk_attr(eg *g, int op, int rank, const int64_t *shape, int nin, int a, int b, const int64_t *aa, const int64_t *bb, int rule)
{
    enode n = {.op = (int16_t)op, .dt = NT_F32, .rank = (uint8_t)rank, .nin = (uint8_t)nin, .rule = rule};
    memcpy(n.shape, shape, (size_t)rank * sizeof *shape);
    n.ch[0] = a, n.ch[1] = b;
    if (aa) memcpy(n.a, aa, sizeof n.a);
    if (bb) memcpy(n.b, bb, sizeof n.b);
    return eg_add(g, &n);
}
/* x concatenated with y along axis ax (pads and an add, as nt_concat) */
static int concat2(eg *g, int x, int y, int ax, int rule)
{
    const eclass X = *C(g, x), Y = *C(g, y);
    int64_t s[NT_MAXDIM], lo[NT_MAXDIM] = {0}, hi[NT_MAXDIM] = {0};
    memcpy(s, X.shape, sizeof s);
    s[ax] = X.shape[ax] + Y.shape[ax];
    hi[ax] = Y.shape[ax];
    const int px = mk_attr(g, OP_PAD, X.rank, s, 1, x, 0, lo, hi, rule);
    hi[ax] = 0, lo[ax] = X.shape[ax];
    const int py = mk_attr(g, OP_PAD, X.rank, s, 1, y, 0, lo, hi, rule);
    return mk(g, OP_ADD, X.rank, s, 2, px, py, rule);
}
static int slice_ax(eg *g, int x, int ax, int64_t a, int64_t b, int rule)
{
    const eclass X = *C(g, x);
    int64_t s[NT_MAXDIM], st[NT_MAXDIM] = {0}, sp[NT_MAXDIM];
    memcpy(s, X.shape, sizeof s), memcpy(sp, X.shape, sizeof sp);
    s[ax] = b - a, st[ax] = a, sp[ax] = b;
    return mk_attr(g, OP_SLICE, X.rank, s, 1, x, 0, st, sp, rule);
}
static int nodes_of(eg *g, int c, int op, int *out, int nmax)
{
    const eclass *k = C(g, c);
    int n = 0;
    for (int i = 0; i < k->nn && n < nmax; i++)
        if (g->n[k->nodes[i]].op == op && !g->n[k->nodes[i]].dead) out[n++] = k->nodes[i];
    return n;
}
static int same_shape(const eclass *a, const eclass *b) { return a->rank == b->rank && !memcmp(a->shape, b->shape, (size_t)a->rank * sizeof *a->shape); }
static uint32_t ones_of(const eclass *c)
{
    uint32_t m = 0;
    for (int i = 0; i < c->rank; i++) m |= (c->shape[i] == 1) << i;
    return m;
}
static int conv_plain(const enode *u)   /* one group, no 2:4 sparsity, no block mask */
{
    return u->cv[9] == 1 && !u->a[0] && !u->sb;
}
static int conv_1x1(const eg *g, const enode *u)
{
    const eclass *w = &g->c[eg_find((eg *)g, u->ch[1])];
    for (int d = 0; d < u->cv[10]; d++)
        if (u->cv[d] != 1 || u->cv[3 + d] || u->cv[6 + d] != 1 || w->shape[2 + d] != 1) return 0;
    return conv_plain(u);
}

/* ---- hand-written rules ---- */
typedef struct { int on[H_N]; int fired[H_N]; int allow; } hctx;
#define RULE(h) (1000 + (h))

/* the mean m = sum_A(v) / n of class v: A, and the 1 / n class */
static uint32_t mean_cls(eg *g, int m, int v, int *kc)
{
    int mu[4], sm[4];
    const int nm = nodes_of(g, m, OP_MUL, mu, 4);
    for (int i = 0; i < nm; i++)
        for (int o = 0; o < 2; o++) {
            const enode *x = &g->n[mu[i]];
            const eclass *k = C(g, x->ch[1 - o]);
            if (!k->hasfill) continue;
            const int ns = nodes_of(g, x->ch[o], OP_SUM, sm, 4);
            for (int j = 0; j < ns; j++) {
                const enode *s = &g->n[sm[j]];
                if (eg_find(g, s->ch[0]) != eg_find(g, v)) continue;
                const eclass *in = C(g, s->ch[0]);
                double n = 1;
                for (int d = 0; d < in->rank; d++)
                    if (s->a[0] >> d & 1) n *= (double)in->shape[d];
                if (fabs(k->fill * n - 1) > 1e-9) continue;
                *kc = eg_find(g, x->ch[1 - o]);
                return (uint32_t)s->a[0];
            }
        }
    return 0;
}
/* x - expand(sum_A(x) / n) for x of v's shape */
static int centred(eg *g, int x, uint32_t A, int kc, int rule)
{
    const eclass X = *C(g, x), K = *C(g, kc);
    int64_t a[NT_MAXDIM] = {A};
    const int s = mk_attr(g, OP_SUM, X.rank, K.shape, 1, x, 0, a, nullptr, rule);
    const int m = mk(g, OP_MUL, X.rank, K.shape, 2, s, kc, rule);
    const int e = mk(g, OP_EXPAND, X.rank, X.shape, 1, m, 0, rule);
    return mk(g, OP_SUB, X.rank, X.shape, 2, x, e, rule);
}
/* norm-shift: v - mean_A(v) with v = x + b (or a reshape of it), b constant along A: x - mean_A(x). A bias before an
   instance norm (a group norm of one channel a group) cancels; the analyses then prove its gradient zero (egraph.c zs) */
static int h_norm(eg *g, hctx *H)
{
    int merges = 0;
    const int nn = g->nn;
    for (int i = 0; i < nn; i++) {
        const enode n = g->n[i];
        if (n.dead || n.op != OP_SUB || n.dt != NT_F32) continue;
        int ex[4];
        const int ne = nodes_of(g, n.ch[1], OP_EXPAND, ex, 4);
        for (int e = 0; e < ne; e++) {
            int kc;
            const uint32_t A = mean_cls(g, g->n[ex[e]].ch[0], n.ch[0], &kc);
            if (!A) continue;
            const eclass V = *C(g, n.ch[0]);
            int ad[8], rs[4];
            /* v = x + b */
            const int na = nodes_of(g, n.ch[0], OP_ADD, ad, 8);
            for (int j = 0; j < na; j++)
                for (int o = 0; o < 2; o++) {
                    const eclass *b = C(g, g->n[ad[j]].ch[1 - o]);
                    if (((b->cax | ones_of(b)) & A) != A) continue;
                    if (eg_union(g, g->n[i].cls, centred(g, g->n[ad[j]].ch[o], A, kc, RULE(H_NORM)))) merges++, H->fired[H_NORM]++;
                }
            /* v = reshape(x + b) */
            const int nr = nodes_of(g, n.ch[0], OP_RESHAPE, rs, 4);
            for (int r = 0; r < nr; r++) {
                const int na2 = nodes_of(g, g->n[rs[r]].ch[0], OP_ADD, ad, 8);
                for (int j = 0; j < na2; j++)
                    for (int o = 0; o < 2; o++) {
                        const int b = mk(g, OP_RESHAPE, V.rank, V.shape, 1, g->n[ad[j]].ch[1 - o], 0, RULE(H_NORM));
                        const eclass *B = C(g, b);
                        if (((B->cax | ones_of(B)) & A) != A) continue;
                        const int x = mk(g, OP_RESHAPE, V.rank, V.shape, 1, g->n[ad[j]].ch[o], 0, RULE(H_NORM));
                        if (eg_union(g, g->n[i].cls, centred(g, x, A, kc, RULE(H_NORM)))) merges++, H->fired[H_NORM]++;
                    }
            }
        }
    }
    return merges;
}

/* parallel convs of one input and geometry: one conv to both channel sets, sliced */
static int geo_same(const enode *a, const enode *b) { return !memcmp(a->cv, b->cv, sizeof a->cv) && a->a[4] == b->a[4] && a->a[5] == b->a[5]; }
static int h_merge(eg *g, hctx *H)
{
    int merges = 0;
    const int nc = g->nc;
    for (int c = 0; c < nc; c++) {
        if (eg_find(g, c) != c || g->c[c].dt != NT_F32) continue;
        int us[16], nu = 0;
        for (int i = 0; i < g->c[c].nu && nu < 16; i++) {
            const int u = g->c[c].users[i];
            const enode *n = &g->n[u];
            if (n->dead || n->rule != -1 || n->nin != 2 || eg_find(g, n->ch[0]) != c) continue;
            if ((n->op == OP_CONV || n->op == OP_CONV_BWD_WEIGHT) && conv_plain(n)) {
                int dup = 0;
                for (int k = 0; k < nu; k++) dup |= eg_find(g, g->n[us[k]].cls) == eg_find(g, n->cls);
                if (!dup) us[nu++] = u;
            }
            if (n->op == OP_MATMUL && !n->a[0] && !n->a[4] && H->on[H_MERGEMM]) {   /* (an f32 product or a precision site: its mark would be lost) */
                int dup = 0;
                for (int k = 0; k < nu; k++) dup |= eg_find(g, g->n[us[k]].cls) == eg_find(g, n->cls);
                if (!dup) us[nu++] = u;
            }
        }
        for (int a = 0; a < nu; a++)
            for (int b = a + 1; b < nu; b++) {
                const enode p = g->n[us[a]], q = g->n[us[b]];
                if (p.op != q.op) continue;
                const eclass Y1 = *C(g, p.cls), Y2 = *C(g, q.cls), W1 = *C(g, p.ch[1]), W2 = *C(g, q.ch[1]);
                if (p.op == OP_CONV && H->on[H_MERGE]) {
                    if (!geo_same(&p, &q) || W1.rank != W2.rank || memcmp(W1.shape + 1, W2.shape + 1, (size_t)(W1.rank - 1) * sizeof *W1.shape)) continue;
                    const int w = concat2(g, p.ch[1], q.ch[1], 0, 1000 + H_MERGE);
                    int64_t s[NT_MAXDIM];
                    memcpy(s, Y1.shape, sizeof s);
                    s[1] = Y1.shape[1] + Y2.shape[1];
                    enode n = p;
                    n.ch[1] = w, n.rule = 1000 + H_MERGE, n.orig = nullptr;
                    memcpy(n.shape, s, sizeof s);
                    const int y = eg_add(g, &n);
                    int m = eg_union(g, p.cls, slice_ax(g, y, 1, 0, Y1.shape[1], 1000 + H_MERGE));
                    m += eg_union(g, q.cls, slice_ax(g, y, 1, Y1.shape[1], s[1], 1000 + H_MERGE));
                    merges += m, H->fired[H_MERGE] += m > 0;
                } else if (p.op == OP_CONV_BWD_WEIGHT && H->on[H_MERGEW]) {
                    /* convw(x, g1), convw(x, g2): one weight gradient of the gradients' concatenation, sliced */
                    if (!geo_same(&p, &q) || memcmp(Y1.shape + 1, Y2.shape + 1, (size_t)(Y1.rank - 1) * sizeof *Y1.shape)) continue;
                    const int gg = concat2(g, p.ch[1], q.ch[1], 1, 1000 + H_MERGEW);
                    enode n = p;
                    n.ch[1] = gg, n.rule = 1000 + H_MERGEW, n.orig = nullptr;
                    n.shape[0] = Y1.shape[0] + Y2.shape[0];
                    const int y = eg_add(g, &n);
                    int m = eg_union(g, p.cls, slice_ax(g, y, 0, 0, Y1.shape[0], 1000 + H_MERGEW));
                    m += eg_union(g, q.cls, slice_ax(g, y, 0, Y1.shape[0], n.shape[0], 1000 + H_MERGEW));
                    merges += m, H->fired[H_MERGEW] += m > 0;
                } else if (p.op == OP_MATMUL) {
                    const int r = Y1.rank;
                    if (W1.rank != W2.rank || W1.shape[r - 2] != W2.shape[r - 2] || memcmp(W1.shape, W2.shape, (size_t)(r - 2) * sizeof *W1.shape)) continue;
                    int w;
                    int e1[2], e2[2];
                    /* weights broadcast over the batch: concatenated before the broadcast */
                    if (nodes_of(g, p.ch[1], OP_EXPAND, e1, 1) && nodes_of(g, q.ch[1], OP_EXPAND, e2, 1) &&
                        C(g, g->n[e1[0]].ch[0])->rank == r && C(g, g->n[e2[0]].ch[0])->rank == r &&
                        !memcmp(C(g, g->n[e1[0]].ch[0])->shape, C(g, g->n[e2[0]].ch[0])->shape, (size_t)(r - 1) * sizeof(int64_t))) {
                        const int wc = concat2(g, g->n[e1[0]].ch[0], g->n[e2[0]].ch[0], r - 1, 1000 + H_MERGEMM);
                        int64_t s[NT_MAXDIM];
                        memcpy(s, W1.shape, sizeof s);
                        s[r - 1] = W1.shape[r - 1] + W2.shape[r - 1];
                        w = mk(g, OP_EXPAND, r, s, 1, wc, 0, 1000 + H_MERGEMM);
                    } else w = concat2(g, p.ch[1], q.ch[1], r - 1, 1000 + H_MERGEMM);
                    int64_t s[NT_MAXDIM];
                    memcpy(s, Y1.shape, sizeof s);
                    s[r - 1] = Y1.shape[r - 1] + Y2.shape[r - 1];
                    const int y = mk(g, OP_MATMUL, r, s, 2, p.ch[0], w, 1000 + H_MERGEMM);
                    int m = eg_union(g, p.cls, slice_ax(g, y, r - 1, 0, Y1.shape[r - 1], 1000 + H_MERGEMM));
                    m += eg_union(g, q.cls, slice_ax(g, y, r - 1, Y1.shape[r - 1], s[r - 1], 1000 + H_MERGEMM));
                    merges += m, H->fired[H_MERGEMM] += m > 0;
                }
            }
    }
    /* data gradients: convd(g1, w1) + convd(g2, w2) = convd(g1 | g2, w1 | w2) */
    if (H->on[H_MERGED]) {
        const int nn = g->nn;
        for (int i = 0; i < nn; i++) {
            const enode n = g->n[i];
            if (n.dead || n.op != OP_ADD || n.rule != -1) continue;
            int d1[2], d2[2];
            if (!nodes_of(g, n.ch[0], OP_CONV_BWD_DATA, d1, 1) || !nodes_of(g, n.ch[1], OP_CONV_BWD_DATA, d2, 1)) continue;
            const enode p = g->n[d1[0]], q = g->n[d2[0]];
            if (!conv_plain(&p) || !conv_plain(&q) || !geo_same(&p, &q)) continue;
            const eclass G1 = *C(g, p.ch[0]), G2 = *C(g, q.ch[0]), W1 = *C(g, p.ch[1]), W2 = *C(g, q.ch[1]);
            if (memcmp(W1.shape + 1, W2.shape + 1, (size_t)(W1.rank - 1) * sizeof *W1.shape) || G1.shape[0] != G2.shape[0]) continue;
            const int gg = concat2(g, p.ch[0], q.ch[0], 1, 1000 + H_MERGED), w = concat2(g, p.ch[1], q.ch[1], 0, 1000 + H_MERGED);
            enode m = p;
            m.ch[0] = gg, m.ch[1] = w, m.rule = 1000 + H_MERGED, m.orig = nullptr;
            if (eg_union(g, n.cls, eg_add(g, &m))) merges++, H->fired[H_MERGED]++;
        }
    }
    return merges;
}

/* 1x1 conv of a conv: one conv with the weights multiplied (inference); a bias between: its image added after */
static int h_fold1(eg *g, hctx *H)
{
    int merges = 0;
    const int nn = g->nn;
    for (int i = 0; i < nn; i++) {
        const enode u = g->n[i];
        if (u.dead || u.op != OP_CONV || !conv_1x1(g, &u) || u.cv[10] != 3) continue;
        int cv[4];
        const int k = nodes_of(g, u.ch[0], OP_CONV, cv, 4);
        for (int j = 0; j < k; j++) {
            const enode in = g->n[cv[j]];
            if (!conv_plain(&in) || in.cv[10] != 3) continue;
            const eclass W1 = *C(g, u.ch[1]), W3 = *C(g, in.ch[1]), Y = *C(g, u.cls);
            const int64_t Co = W1.shape[0], M = W1.shape[1], Ci = W3.shape[1], K = W3.shape[2] * W3.shape[3] * W3.shape[4];
            const int r1 = mk(g, OP_RESHAPE, 2, (int64_t[]){Co, M}, 1, u.ch[1], 0, 1000 + H_FOLD1);
            const int r3 = mk(g, OP_RESHAPE, 2, (int64_t[]){M, Ci * K}, 1, in.ch[1], 0, 1000 + H_FOLD1);
            const int mm = mk(g, OP_MATMUL, 2, (int64_t[]){Co, Ci * K}, 2, r1, r3, 1000 + H_FOLD1);
            int64_t ws[5] = {Co, Ci, W3.shape[2], W3.shape[3], W3.shape[4]};
            const int w = mk(g, OP_RESHAPE, 5, ws, 1, mm, 0, 1000 + H_FOLD1);
            enode n = in;
            n.ch[1] = w, n.rule = 1000 + H_FOLD1, n.orig = nullptr;
            memcpy(n.shape, Y.shape, sizeof n.shape);
            const int y = eg_add(g, &n);
            if (eg_union(g, u.cls, y)) merges++, H->fired[H_FOLD1]++;
        }
    }
    return merges;
}

/* conv(y * s + t, W), s, t per input channel: conv(y, W s) + the image of t. Pad 0: a constant per output channel; padded:
   PET's correction, a one-channel conv of the all-ones volume with the weights summed against t (exact at the borders) */
static int chan_vec(eg *g, int c, int *v)   /* c = expand of a [1][C][1..] tensor: v */
{
    const eclass *k = C(g, c);
    if (((k->cax | ones_of(k)) | 2u) != (k->rank >= 32 ? ~0u : (1u << k->rank) - 1)) return 0;
    int ex[2];
    if (!nodes_of(g, c, OP_EXPAND, ex, 1)) return 0;
    const eclass *s = C(g, g->n[ex[0]].ch[0]);
    for (int d = 0; d < s->rank; d++)
        if (d != 1 && s->shape[d] != 1) return 0;
    *v = eg_find(g, g->n[ex[0]].ch[0]);
    return 1;
}
static int h_affine(eg *g, hctx *H)
{
    int merges = 0;
    const int nn = g->nn;
    for (int i = 0; i < nn; i++) {
        const enode u = g->n[i];
        if (u.dead || u.op != OP_CONV || !conv_plain(&u) || u.cv[10] != 3 || u.rule != -1) continue;
        int ad[2], mu[2], s = -1, t = -1, y = -1;
        if (nodes_of(g, u.ch[0], OP_ADD, ad, 1))
            for (int o = 0; o < 2 && y < 0; o++)
                if (chan_vec(g, g->n[ad[0]].ch[1 - o], &t) && nodes_of(g, g->n[ad[0]].ch[o], OP_MUL, mu, 1))
                    for (int p = 0; p < 2 && y < 0; p++)
                        if (chan_vec(g, g->n[mu[0]].ch[1 - p], &s)) y = g->n[mu[0]].ch[p];
        if (y < 0) continue;
        const eclass W = *C(g, u.ch[1]), Y = *C(g, u.cls), X = *C(g, y);
        const int rl = 1000 + H_AFFINE;
        const int sw = mk(g, OP_EXPAND, 5, W.shape, 1, s, 0, rl);
        const int w2 = mk(g, OP_MUL, 5, W.shape, 2, u.ch[1], sw, rl);
        enode n = u;
        n.ch[0] = y, n.ch[1] = w2, n.rule = rl, n.orig = nullptr;
        const int main = eg_add(g, &n);
        const int tw = mk(g, OP_MUL, 5, W.shape, 2, u.ch[1], mk(g, OP_EXPAND, 5, W.shape, 1, t, 0, rl), rl);
        int pad = 0;
        for (int d = 0; d < 3; d++) pad |= u.cv[3 + d];
        int corr;
        if (!pad) {
            int64_t a[NT_MAXDIM] = {2 | 4 | 8 | 16};
            const int sm = mk_attr(g, OP_SUM, 5, (int64_t[]){W.shape[0], 1, 1, 1, 1}, 1, tw, 0, a, nullptr, rl);
            const int rs = mk(g, OP_RESHAPE, 5, (int64_t[]){1, W.shape[0], 1, 1, 1}, 1, sm, 0, rl);
            corr = mk(g, OP_EXPAND, 5, Y.shape, 1, rs, 0, rl);
        } else {
            int64_t a[NT_MAXDIM] = {2};
            const int64_t vs[5] = {W.shape[0], 1, W.shape[2], W.shape[3], W.shape[4]};
            const int v = mk_attr(g, OP_SUM, 5, vs, 1, tw, 0, a, nullptr, rl);
            const int one = eg_fill_class(g, 5, (int64_t[]){X.shape[0], 1, X.shape[2], X.shape[3], X.shape[4]}, 1.0);
            enode cn = u;
            cn.ch[0] = one, cn.ch[1] = v, cn.rule = rl, cn.orig = nullptr;
            corr = eg_add(g, &cn);
        }
        if (eg_union(g, u.cls, mk(g, OP_ADD, 5, Y.shape, 2, main, corr, rl))) merges++, H->fired[H_AFFINE]++;
    }
    return merges;
}

/* avg_pool(x, 2) then a 1x1 conv: one 2^3 stride-2 conv, the weights / 8 */
static int h_pool(eg *g, hctx *H)
{
    int merges = 0;
    const int nn = g->nn;
    for (int i = 0; i < nn; i++) {
        const enode u = g->n[i];
        if (u.dead || u.op != OP_CONV || !conv_1x1(g, &u) || u.cv[10] != 3 || u.rule != -1) continue;
        int mu[2], rs[2], sm[2], r2[2];
        if (!nodes_of(g, u.ch[0], OP_MUL, mu, 1)) continue;
        for (int o = 0; o < 2; o++) {
            const enode m = g->n[mu[0]];
            const eclass *k = C(g, m.ch[1 - o]);
            if (!k->hasfill || fabs(k->fill * 8 - 1) > 1e-12) continue;
            if (!nodes_of(g, m.ch[o], OP_RESHAPE, rs, 1) || !nodes_of(g, g->n[rs[0]].ch[0], OP_SUM, sm, 1)) continue;
            const enode s = g->n[sm[0]];
            if (s.rank != 8 || s.a[0] != (8 | 32 | 128) || !nodes_of(g, s.ch[0], OP_RESHAPE, r2, 1)) continue;
            const eclass *x = C(g, g->n[r2[0]].ch[0]), *v = C(g, s.ch[0]);
            if (x->rank != 5 || v->shape[3] != 2 || v->shape[5] != 2 || v->shape[7] != 2) continue;
            const eclass W = *C(g, u.ch[1]);
            const int rl = 1000 + H_POOL;
            const int64_t ws[5] = {W.shape[0], W.shape[1], 2, 2, 2};
            const int w2 = mk(g, OP_MUL, 5, ws, 2, mk(g, OP_EXPAND, 5, ws, 1, u.ch[1], 0, rl), eg_fill_class(g, 5, ws, 0.125), rl);
            enode n = u;
            n.ch[0] = eg_find(g, g->n[r2[0]].ch[0]), n.ch[1] = w2, n.rule = rl, n.orig = nullptr;
            for (int d = 0; d < 3; d++) n.cv[d] = 2;
            if (eg_union(g, u.cls, eg_add(g, &n))) merges++, H->fired[H_POOL]++;
        }
    }
    return merges;
}

/* conv(pad of x along the channels, W) = conv(x, the slice of W's input channels) (a concat's part) */
static int h_padch(eg *g, hctx *H)
{
    int merges = 0;
    const int nn = g->nn;
    for (int i = 0; i < nn; i++) {
        const enode u = g->n[i];
        if (u.dead || u.op != OP_CONV || !conv_plain(&u)) continue;
        int pd[2], ad[2];
        /* a concat (the sum of channel pads): one conv a part, summed */
        if (nodes_of(g, u.ch[0], OP_ADD, ad, 1)) {
            int part[2], ok = 1;
            for (int o = 0; o < 2 && ok; o++) {
                ok = nodes_of(g, g->n[ad[0]].ch[o], OP_PAD, part + o, 1);
                for (int d = 0; ok && d < g->n[part[o]].rank; d++) ok = d == 1 || (!g->n[part[o]].a[d] && !g->n[part[o]].b[d]);
            }
            if (ok) {
                const int rl = 1000 + H_PADCH;
                int y[2];
                for (int o = 0; o < 2; o++) {
                    const enode q = g->n[part[o]];
                    const eclass X = *C(g, q.ch[0]);
                    enode n = u;
                    n.ch[0] = eg_find(g, q.ch[0]), n.ch[1] = slice_ax(g, u.ch[1], 1, q.a[1], q.a[1] + X.shape[1], rl), n.rule = rl, n.orig = nullptr;
                    y[o] = eg_add(g, &n);
                }
                const eclass Y = *C(g, u.cls);
                if (eg_union(g, u.cls, mk(g, OP_ADD, Y.rank, Y.shape, 2, y[0], y[1], rl))) merges++, H->fired[H_PADCH]++;
            }
        }
        if (!nodes_of(g, u.ch[0], OP_PAD, pd, 1)) continue;
        const enode p = g->n[pd[0]];
        int only = 1;
        for (int d = 0; d < p.rank; d++) only &= d == 1 || (!p.a[d] && !p.b[d]);
        if (!only) continue;
        const eclass X = *C(g, p.ch[0]);
        const int rl = 1000 + H_PADCH;
        const int w = slice_ax(g, u.ch[1], 1, p.a[1], p.a[1] + X.shape[1], rl);
        enode n = u;
        n.ch[0] = eg_find(g, p.ch[0]), n.ch[1] = w, n.rule = rl, n.orig = nullptr;
        if (eg_union(g, u.cls, eg_add(g, &n))) merges++, H->fired[H_PADCH]++;
    }
    return merges;
}

/* a 1x1 conv (channels) commutes with a linear map along a spatial axis (nt_upsample_linear's matmul by the interpolation
   matrix, the same for every channel): the conv at the lower resolution */
static int h_upconv(eg *g, hctx *H)
{
    int merges = 0;
    const int nn = g->nn;
    for (int i = 0; i < nn; i++) {
        const enode u = g->n[i];
        if (u.dead || u.op != OP_CONV || !conv_1x1(g, &u) || u.cv[10] != 3 || u.rule != -1) continue;
        const int rl = 1000 + H_UPCONV;
        int pm[2], mm[2], p2[2];
        const eclass W = *C(g, u.ch[1]);
        for (int form = 0; form < 2; form++) {
            int mc = u.ch[0], P = -1;
            if (form) {   /* permute(matmul(permute(y))) along axis a */
                if (!nodes_of(g, u.ch[0], OP_PERMUTE, pm, 1)) continue;
                P = pm[0], mc = g->n[pm[0]].ch[0];
            }
            if (!nodes_of(g, mc, OP_MATMUL, mm, 1)) continue;
            const enode m = g->n[mm[0]];
            if (m.a[0] || m.a[4]) continue;   /* (as H_MERGEMM) */
            int y = m.ch[0];
            if (form) {
                if (!nodes_of(g, m.ch[0], OP_PERMUTE, p2, 1) || memcmp(g->n[p2[0]].a, g->n[P].a, sizeof g->n[P].a)) continue;
                const int64_t *q = g->n[P].a;
                int sw = 0, ok = 1;
                for (int d = 0; d < 5; d++) sw += q[d] != d, ok &= q[d] == d || (d >= 2 && q[q[d]] == d);
                if (!ok || sw != 2 || q[4] < 2) continue;
                y = g->n[p2[0]].ch[0];
            }
            const eclass *M = C(g, m.ch[1]), Yc = *C(g, y);
            if (M->rank != 5 || ((M->cax | ones_of(M)) & 3u) != 3u || Yc.rank != 5) continue;
            int ex[2];
            if (!nodes_of(g, m.ch[1], OP_EXPAND, ex, 1)) continue;
            const eclass *ms = C(g, g->n[ex[0]].ch[0]);
            if (ms->shape[0] != 1 || ms->shape[1] != 1) continue;
            /* conv at the low resolution */
            int64_t cs[5];
            memcpy(cs, Yc.shape, sizeof cs);
            cs[1] = W.shape[0];
            enode n = u;
            n.ch[0] = eg_find(g, y), n.rule = rl, n.orig = nullptr;
            memcpy(n.shape, cs, sizeof cs);
            int z = eg_add(g, &n);
            int64_t ps[5], es[5];
            if (form) {
                const int64_t *q = g->n[P].a;
                for (int d = 0; d < 5; d++) ps[d] = cs[q[d]];
                z = mk_attr(g, OP_PERMUTE, 5, ps, 1, z, 0, q, nullptr, rl);
            } else memcpy(ps, cs, sizeof ps);
            memcpy(es, ps, sizeof es);
            es[3] = M->shape[3], es[4] = M->shape[4];
            const int me = mk(g, OP_EXPAND, 5, es, 1, g->n[ex[0]].ch[0], 0, rl);
            int64_t os[5];
            memcpy(os, ps, sizeof os);
            os[4] = M->shape[4];
            int r = mk(g, OP_MATMUL, 5, os, 2, z, me, rl);
            if (form) {
                const int64_t *q = g->n[P].a;
                int64_t fs[5];
                for (int d = 0; d < 5; d++) fs[d] = os[q[d]];
                r = mk_attr(g, OP_PERMUTE, 5, fs, 1, r, 0, q, nullptr, rl);
            }
            if (same_shape(C(g, r), C(g, u.cls)) && eg_union(g, u.cls, r)) merges++, H->fired[H_UPCONV]++;
        }
    }
    return merges;
}

/* permute(permute(x, p), q) = permute(x, p o q) (x if the identity); reshape(reshape(x)) = reshape(x); expand(expand(x)) likewise */
static int h_compose(eg *g, hctx *H)
{
    int merges = 0;
    const int nn = g->nn;
    for (int i = 0; i < nn; i++) {
        const enode u = g->n[i];
        if (u.dead || u.nin != 1 || (u.op != OP_PERMUTE && u.op != OP_RESHAPE && u.op != OP_EXPAND)) continue;
        if (u.op == OP_PERMUTE && !H->on[H_PERM]) continue;
        if (u.op != OP_PERMUTE && !H->on[H_RESHAPE]) continue;
        int in[2];
        if (!nodes_of(g, u.ch[0], u.op, in, 1)) continue;
        const enode v = g->n[in[0]];
        const eclass *x = C(g, v.ch[0]);
        int r;
        if (u.op == OP_PERMUTE) {
            int64_t q[NT_MAXDIM] = {0};
            int id = 1;
            for (int d = 0; d < u.rank; d++) q[d] = v.a[u.a[d]], id &= q[d] == d;
            r = id ? eg_find(g, v.ch[0]) : mk_attr(g, OP_PERMUTE, u.rank, u.shape, 1, v.ch[0], 0, q, nullptr, 1000 + H_PERM);
        } else if (u.op == OP_RESHAPE)
            r = same_shape(x, C(g, u.cls)) ? eg_find(g, v.ch[0]) : mk(g, OP_RESHAPE, u.rank, u.shape, 1, v.ch[0], 0, 1000 + H_RESHAPE);
        else r = mk(g, OP_EXPAND, u.rank, u.shape, 1, v.ch[0], 0, 1000 + H_RESHAPE);
        const int h = u.op == OP_PERMUTE ? H_PERM : H_RESHAPE;
        if (eg_union(g, u.cls, r)) merges++, H->fired[h]++;
    }
    return merges;
}

static int hand(eg *g, void *ctx)
{
    hctx *H = ctx;
    int m = 0;
    if (H->on[H_NORM]) m += h_norm(g, H);
    if (H->on[H_MERGE] || H->on[H_MERGEW] || H->on[H_MERGED] || H->on[H_MERGEMM]) m += h_merge(g, H);
    if (H->on[H_FOLD1]) m += h_fold1(g, H);
    if (H->on[H_AFFINE]) m += h_affine(g, H);
    if (H->on[H_POOL]) m += h_pool(g, H);
    if (H->on[H_PADCH]) m += h_padch(g, H);
    if (H->on[H_UPCONV]) m += h_upconv(g, H);
    if (H->on[H_PERM] || H->on[H_RESHAPE]) m += h_compose(g, H);
    return m;
}

/* ---- cost ---- */
typedef struct { double bw, rate, launch, kappa; int gpu; } roof;
static roof R0;
static void roof_init(void)
{
    double bw, r[3];
    nwc_roofline(&bw, r);
    const char *gm = getenv("NWC_GEMM");
    R0.bw = bw, R0.rate = gm && !strcmp(gm, "bf16") ? r[1] : r[0], R0.gpu = nwc_backend() == BK_GPU;
    R0.launch = R0.gpu ? 4e-6 : 2e-6;   /* (a kernel's launch and tail on a replayed CUDA graph; a CPU kernel's fork / join) */
    R0.kappa = envf("NWC_GRAPHOPT_KAPPA", 3);
}
/* a kernel's time: memory-bound kernels on the bandwidth; a conv or GEMM its MACs plus kappa x its operand bytes. Measured
   (RTX 5060 Ti, docs/graphopt.md): a direct conv does not hide operand traffic behind its MACs, each fused operand input is
   loaded through its staging at a fraction of DRAM bandwidth; a rewrite that moved one more buffer into a conv's operand
   cost it 3-6x the bytes' DRAM time. max(bytes, MACs) called those rewrites wins, and they were not */
static double ktime(double bytes, double macs)
{
    return macs > 0 ? macs / R0.rate + R0.kappa * bytes / R0.bw : bytes / R0.bw;
}
static int kernel_op(int op) { return op == OP_SUM || op == OP_AMAX || op == OP_MATMUL || op >= OP_CONV || op == OP_GATHER || op == OP_SCATTER_ADD; }
static int is_ew(int op) { return op >= OP_NEG && op <= OP_WHERE; }
static int is_move(int op) { return op >= OP_RESHAPE && op <= OP_FLIP; }
static double bytes_c(const eclass *c) { return (double)numel_c(c) * (c->dt == NT_U8 ? 1 : 4); }
static double macs_of(eg *g, const enode *n)
{
    const eclass *o = C(g, n->cls);
    switch (n->op) {
    case OP_MATMUL: return (double)numel_c(o) * (double)C(g, n->ch[0])->shape[n->rank - 1];
    case OP_CONV: case OP_CONV_BWD_DATA: case OP_CONV_BWD_WEIGHT: {
        const eclass *w = n->op == OP_CONV_BWD_WEIGHT ? o : C(g, n->ch[1]);
        const eclass *y = n->op == OP_CONV ? o : n->op == OP_CONV_BWD_DATA ? C(g, n->ch[0]) : C(g, n->ch[1]);
        double k = 1;
        for (int d = 1; d < w->rank; d++) k *= (double)w->shape[d];
        return (double)numel_c(y) * k;
    }
    case OP_ATTN: case OP_ATTN_BWD: {
        const eclass *q = C(g, n->ch[0]), *k = C(g, n->ch[1]);
        const int r = q->rank;
        return (double)numel_c(q) * (double)k->shape[r - 2] * 2 * (n->op == OP_ATTN_BWD ? 2.5 : 1);
    }
    }
    return 0;
}
/* a node's own cost alone (seconds): a kernel's roofline time and launch; elementwise and movement ops (fused) almost nothing */
static double own(eg *g, const enode *n)
{
    if (n->opq || n->op == OP_CONST || n->op == OP_ARANGE) return 0;
    const eclass *o = C(g, n->cls);
    if (is_ew(n->op) || is_move(n->op) || n->op == OP_CAST || (n->op == OP_QUANT && !n->a[1]) || n->op == OP_RAND)
        return 1e-13 * (double)numel_c(o) + 1e-12;
    double by = bytes_c(o);
    for (int i = 0; i < n->nin; i++) by += bytes_c(C(g, n->ch[i]));
    const double t = ktime(by, macs_of(g, n));
    return t + R0.launch;
}

static char *ban;   /* rules (generated by index, hand H at ng_ + H) the extraction may not use */
static int ng_;
static int banned(const enode *n) { return ban && n->rule >= 0 && ban[n->rule >= 1000 ? ng_ + n->rule - 1000 : n->rule]; }
static double prefer_rw = 1;   /* (NWC_GRAPHOPT_TEST: rewritten nodes preferred, every rewrite exercised) */
/* greedy extraction: each class's cheapest node by tree cost (fixed point) */
static double *greedy(eg *g, int *choice)
{
    double *cost = malloc((size_t)g->nc * sizeof *cost);
    for (int c = 0; c < g->nc; c++) cost[c] = INFINITY, choice[c] = -1;
    for (int pass = 0; pass < 64; pass++) {
        int ch = 0;
        for (int i = 0; i < g->nn; i++) {
            const enode *n = &g->n[i];
            if (n->dead || banned(n)) continue;
            double t = own(g, n) * (n->rule >= 1000 ? prefer_rw : 1);
            for (int k = 0; k < n->nin && t < INFINITY; k++) t += cost[eg_find(g, n->ch[k])];
            const int c = eg_find(g, n->cls);
            if (t < cost[c] * (1 - 1e-12) || (choice[c] < 0 && t < INFINITY)) cost[c] = t, choice[c] = i, ch = 1;
        }
        if (!ch) break;
    }
    return cost;
}

/* the DAG cost of an extraction, fusion-aware (lower.c's rules, approximately): kernel ops, roots, elementwise nodes with
   several users that read more than their own size, and the operands of GEMM-lowered convs and matmuls get buffers;
   a kernel reads its region's buffers and leaves and writes its own; time = max(bytes / bw, MACs / rate) + launch */
typedef struct { int *cls, n; } order;
static int direct_conv(eg *g, const enode *n)
{
    if (n->op < OP_CONV || n->op > OP_CONV_BWD_WEIGHT || n->cv[10] != 3 || n->cv[9] != 1) return 0;
    const eclass *w = n->op == OP_CONV_BWD_WEIGHT ? C(g, n->cls) : C(g, n->ch[1]);
    for (int d = 0; d < 3; d++)
        if (n->cv[6 + d] != 1 || w->shape[2 + d] > 3) return 0;
    return 1;
}
static double dag_cost(eg *g, const int *choice, int nr, const int *roots, int *nkern)
{
    const int nc = g->nc;
    nwc_gopt_work += nc;
    int *st = malloc((size_t)nc * sizeof *st), *ord = malloc((size_t)nc * sizeof *ord), *stk = malloc((size_t)(8 * nc + 8) * sizeof *stk);
    int *users = calloc((size_t)nc, sizeof *users);
    char *mat = calloc((size_t)nc, 1);
    for (int c = 0; c < nc; c++) st[c] = 0;
    int no = 0, top = 0, bad = 0;
    for (int r = 0; r < nr; r++) {
        const int rc = eg_find(g, roots[r]);
        mat[rc] = 1;
        if (st[rc]) continue;
        stk[top++] = rc;
        while (top) {
            const int c = stk[top - 1];
            if (st[c] == 2) { top--; continue; }
            const enode *n = choice[c] >= 0 ? &g->n[choice[c]] : nullptr;
            if (!n) { bad = 1; break; }
            if (st[c] == 0) {
                st[c] = 1;
                for (int k = 0; k < n->nin; k++) {
                    const int d = eg_find(g, n->ch[k]);
                    if (st[d] == 1) { bad = 1; break; }
                    if (!st[d]) stk[top++] = d;
                }
                if (bad) break;
            } else st[c] = 2, ord[no++] = c, top--;
        }
        if (bad) break;
    }
    if (bad) {
        if (getenv("NWC_GRAPHOPT_DEBUG")) {
            const int c = stk[top - 1];
            fprintf(stderr, "dag_cost: bad at class %d choice %d op %d\n", c, choice[c], choice[c] >= 0 ? g->n[choice[c]].op : -1);
            for (int i = 0; i < g->c[c].nn; i++) {
                const enode *n = &g->n[g->c[c].nodes[i]];
                fprintf(stderr, "  member %d op %d rule %d dead %d opq %d orig %lld\n", g->c[c].nodes[i], n->op, n->rule, n->dead, n->opq, n->orig ? (long long)n->orig->id : -1LL);
            }
            for (int i = top - 1; i >= 0 && i > top - 3; i--) {
                const int x = stk[i];
                const enode *n = choice[x] >= 0 ? &g->n[choice[x]] : nullptr;
                fprintf(stderr, "  stk cls %d st %d node %d op %d rule %d orig %lld ch %d %d\n", x, st[x], choice[x], n ? n->op : -1, n ? n->rule : -9,
                        n && n->orig ? (long long)n->orig->id : -1LL, n && n->nin ? eg_find(g, n->ch[0]) : -1, n && n->nin > 1 ? eg_find(g, n->ch[1]) : -1);
            }
        }
        free(st), free(ord), free(stk), free(users), free(mat);
        return INFINITY;
    }
    for (int i = 0; i < no; i++) {
        const enode *n = &g->n[choice[ord[i]]];
        for (int k = 0; k < n->nin; k++) users[eg_find(g, n->ch[k])]++;
    }
    for (int i = no - 1; i >= 0; i--) {
        const int c = ord[i];
        const enode *n = &g->n[choice[c]];
        if (n->opq || n->op == OP_CONST || n->op == OP_ARANGE) continue;
        if (kernel_op(n->op) || (n->op == OP_QUANT && n->a[1])) mat[c] = 1;
        if (users[c] > 1 && is_ew(n->op) && numel_c(C(g, c)) > 4096) mat[c] = 1;
        if ((n->op == OP_MATMUL || (n->op >= OP_CONV && n->op <= OP_CONV_BWD_WEIGHT && !direct_conv(g, n))))
            for (int k = 0; k < n->nin; k++) {
                const int d = eg_find(g, n->ch[k]);
                const enode *m = &g->n[choice[d]];
                if (!m->opq && m->op != OP_CONST && (is_ew(m->op) || m->op == OP_CAST)) mat[d] = 1;
            }
    }
    /* recompute (lower.c): a multi-user elementwise node reading no more than its own size of big buffers stays fused */
    double total = 0;
    int nk = 0;
    int *seen = calloc((size_t)nc, sizeof *seen), mark = 0;
    for (int i = 0; i < no; i++) {
        const int c = ord[i];
        const enode *n = &g->n[choice[c]];
        if (!mat[c] || n->opq || n->op == OP_CONST || n->op == OP_ARANGE) continue;
        /* the kernel's region: through unbuffered nodes to buffers and leaves */
        double by = bytes_c(C(g, c));
        mark++;
        int sp = 0;
        stk[sp++] = c;
        seen[c] = mark;
        while (sp) {
            const int x = stk[--sp];
            const enode *m = &g->n[choice[x]];
            for (int k = 0; k < m->nin; k++) {
                const int d = eg_find(g, m->ch[k]);
                if (seen[d] == mark) continue;
                seen[d] = mark;
                const enode *dn = &g->n[choice[d]];
                if (dn->op == OP_CONST || dn->op == OP_ARANGE) continue;
                if (mat[d] || dn->opq) by += bytes_c(C(g, d));
                else if (sp < 8 * nc) stk[sp++] = d;
            }
        }
        if (users[c] > 1 && is_ew(n->op) && mat[c] && by - bytes_c(C(g, c)) <= bytes_c(C(g, c)) * 1.01) {
            int root = 0;
            for (int r = 0; r < nr; r++) root |= eg_find(g, roots[r]) == c;
            if (!root) { mat[c] = 0; continue; }   /* (recomputed in its users) */
        }
        total += ktime(by, macs_of(g, n)) + R0.launch;
        nk++;
    }
    free(seen), free(st), free(ord), free(stk), free(users), free(mat);
    if (nkern) *nkern = nk;
    return total;
}

/* the original extraction: each class the step's own node where it has one, else the greedy choice */
static void original(eg *g, const int *greedy_choice, int *choice)
{
    /* (a class holding several of the step's nodes, now equal: the first made, whose inputs come before it, so the
       extraction has no cycle) */
    for (int c = 0; c < g->nc; c++) choice[c] = greedy_choice[c];
    char *set = calloc((size_t)g->nc, 1);
    for (int i = 0; i < g->nn; i++) {
        const enode *n = &g->n[i];
        if (n->dead || n->rule != -1 || !n->orig) continue;
        const int c = eg_find(g, n->cls);
        if (!set[c] || n->orank < g->n[choice[c]].orank) choice[c] = i, set[c] = 1;
    }
    free(set);
}

/* rewritten classes: a node from a rule beside another (the choices a search makes) */
static int *alt_classes(eg *g, int *n)
{
    int *out = malloc((size_t)g->nc * sizeof *out);
    *n = 0;
    for (int c = 0; c < g->nc; c++) {
        if (eg_find(g, c) != c || g->c[c].nn < 2) continue;
        int any = 0;
        for (int i = 0; i < g->c[c].nn; i++) any |= g->n[g->c[c].nodes[i]].rule != -1;
        if (any) out[(*n)++] = c;
    }
    return out;
}

/* local search from a start: the best single change of one rewritten class's choice, repeated */
static double local_search(eg *g, int *choice, int nr, const int *roots, double deadline)
{
    int na;
    int *alt = alt_classes(g, &na);
    double best = dag_cost(g, choice, nr, roots, nullptr);
    for (int pass = 0; pass < 8 && now_ms() < deadline; pass++) {
        int improved = 0;
        for (int a = 0; a < na && now_ms() < deadline; a++) {
            const eclass *k = &g->c[alt[a]];
            const int keep = choice[alt[a]];
            int bi = keep;
            for (int i = 0; i < k->nn && i < 8; i++) {
                if (k->nodes[i] == keep || banned(&g->n[k->nodes[i]])) continue;
                choice[alt[a]] = k->nodes[i];
                const double t = dag_cost(g, choice, nr, roots, nullptr);
                if (t < best * (1 - 1e-9)) best = t, bi = k->nodes[i], improved = 1;
            }
            choice[alt[a]] = bi;
        }
        if (!improved) break;
    }
    free(alt);
    return best;
}

/* TASO's search (Jia et al. 2019): a priority queue of graphs by cost, each expanded by every single rewrite (here: one
   rewritten class switched to another of its nodes), kept when within alpha of the best (1.05: a step may cost more
   first), until the budget */
typedef struct { int *ch; double cost; } tstate;
static uint64_t choice_hash(const int *ch, int nc)
{
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < nc; i++) h = (h ^ (uint64_t)(uint32_t)ch[i]) * 0x100000001b3ull;
    return h;
}
static double taso(eg *g, int *choice, int nr, const int *roots, double deadline, int *expanded)
{
    const double alpha = envf("NWC_GRAPHOPT_ALPHA", 1.05);
    int na;
    int *alt = alt_classes(g, &na);
    const int nc = g->nc;
    int cap = 64, nq = 0, nseen = 0, capseen = 1024;
    tstate *q = malloc((size_t)cap * sizeof *q);
    uint64_t *seen = malloc((size_t)capseen * sizeof *seen);
    int *best = malloc((size_t)nc * sizeof *best);
    memcpy(best, choice, (size_t)nc * sizeof *best);
    double bc = dag_cost(g, choice, nr, roots, nullptr);
    q[nq].ch = malloc((size_t)nc * sizeof(int)), memcpy(q[nq].ch, choice, (size_t)nc * sizeof(int)), q[nq++].cost = bc;
    seen[nseen++] = choice_hash(choice, nc);
    *expanded = 0;
    while (nq && now_ms() < deadline) {
        int bi = 0;   /* (a linear scan: the queue stays small) */
        for (int i = 1; i < nq; i++)
            if (q[i].cost < q[bi].cost) bi = i;
        tstate s = q[bi];
        q[bi] = q[--nq];
        ++*expanded;
        for (int a = 0; a < na && now_ms() < deadline; a++) {
            const eclass *k = &g->c[alt[a]];
            const int keep = s.ch[alt[a]];
            for (int i = 0; i < k->nn && i < 8; i++) {
                if (k->nodes[i] == keep || banned(&g->n[k->nodes[i]])) continue;
                s.ch[alt[a]] = k->nodes[i];
                const uint64_t h = choice_hash(s.ch, nc);
                int dup = 0;
                for (int j = 0; j < nseen && !dup; j++) dup = seen[j] == h;
                if (dup) continue;
                if (nseen == capseen) seen = realloc(seen, (size_t)(capseen *= 2) * sizeof *seen);
                seen[nseen++] = h;
                const double t = dag_cost(g, s.ch, nr, roots, nullptr);
                if (t < bc) bc = t, memcpy(best, s.ch, (size_t)nc * sizeof *best);
                if (t < alpha * bc && nq < 4096) {
                    if (nq == cap) q = realloc(q, (size_t)(cap *= 2) * sizeof *q);
                    q[nq].ch = malloc((size_t)nc * sizeof(int)), memcpy(q[nq].ch, s.ch, (size_t)nc * sizeof(int)), q[nq++].cost = t;
                }
            }
            s.ch[alt[a]] = keep;
        }
        free(s.ch);
    }
    for (int i = 0; i < nq; i++) free(q[i].ch);
    memcpy(choice, best, (size_t)nc * sizeof *best);
    free(q), free(seen), free(best), free(alt);
    return bc;
}

/* one extraction under the bans: eqsat's (greedy, then local search from it and from the original), TASO's, or the
   better; into best, its model cost returned */
typedef struct { eg *g; int nr, *rc, algo, *och, *ech, *tch, expanded; double c_eq, c_ta, t_eq, t_ta; } xctx;
static double extract(xctx *x, int *best, double until)
{
    eg *g = x->g;
    const int nc = g->nc;
    x->c_eq = x->c_ta = INFINITY;
    if (x->algo != 1) {
        const double a = now_ms(), lim = x->algo == 2 ? a + (until - a) * 0.4 : until;
        free(greedy(g, x->ech));
        double cg = local_search(g, x->ech, x->nr, x->rc, lim);
        memcpy(x->tch, x->och, (size_t)nc * sizeof *x->tch);
        const double co = local_search(g, x->tch, x->nr, x->rc, lim);
        if (co < cg) memcpy(x->ech, x->tch, (size_t)nc * sizeof *x->ech), cg = co;
        x->c_eq = cg, x->t_eq += now_ms() - a;
    }
    if (x->algo != 0) {
        const double a = now_ms();
        memcpy(x->tch, x->och, (size_t)nc * sizeof *x->tch);
        x->c_ta = taso(g, x->tch, x->nr, x->rc, until, &x->expanded);
        x->t_ta += now_ms() - a;
    }
    const int *b = x->algo == 1 || (x->algo == 2 && x->c_ta < x->c_eq) ? x->tch : x->ech;
    memcpy(best, b, (size_t)nc * sizeof *best);
    return fmin(x->c_eq, x->c_ta);
}

/* ---- plans: the extracted graph as new nodes over the step's ---- */
/* a reference: kind 0 a step node (its index in creation order), 1 a persistent node (its id), 2 a plan node */
typedef struct { int kind; int64_t i; } gref;
typedef struct {
    int16_t op;
    uint8_t dt, rank, nin;
    int64_t shape[NT_MAXDIM], a[NT_MAXDIM], b[NT_MAXDIM];
    int cv[11], sb;
    double c;
    gref in[7];
} pnode;
typedef struct { pnode *n; int nn; gref *root; int nr; int rules[64], nrules; int hfired[H_N]; } plan;
static void plan_free(plan *p)
{
    if (p) free(p->n), free(p->root), free(p);
}

typedef struct { nt_node **k; int64_t *v; int cap; } imap;   /* step node -> index */
static void im_put(imap *m, nt_node *t, int64_t v)
{
    for (uint64_t i = ((uint64_t)(uintptr_t)t * 0x9e3779b97f4a7c15ull >> 20) & (uint64_t)(m->cap - 1);; i = (i + 1) & (uint64_t)(m->cap - 1))
        if (!m->k[i] || m->k[i] == t) { m->k[i] = t, m->v[i] = v; return; }
}
static int64_t im_get(const imap *m, const nt_node *t)
{
    for (uint64_t i = ((uint64_t)(uintptr_t)t * 0x9e3779b97f4a7c15ull >> 20) & (uint64_t)(m->cap - 1);; i = (i + 1) & (uint64_t)(m->cap - 1)) {
        if (!m->k[i]) return -1;
        if (m->k[i] == t) return m->v[i];
    }
}
static nt_node **pv_;
static int np_;
static imap step_index(void)
{
    size_t n;
    nt_node *const *v = nwc_step_nodes(&n);
    imap m = {0};
    m.cap = 16;
    while ((size_t)m.cap < 2 * n + 16) m.cap *= 2;
    m.k = calloc((size_t)m.cap, sizeof *m.k), m.v = calloc((size_t)m.cap, sizeof *m.v);
    for (size_t i = 0; i < n; i++) im_put(&m, v[i], (int64_t)i);
    /* persistent nodes by their place from the oldest (the same in every step, and in a run that makes them again) */
    np_ = 0;
    for (nt_node *t = nwc_persist_head(); t; t = t->pnext) np_++;
    pv_ = realloc(pv_, (size_t)(np_ + 1) * sizeof *pv_);
    int i = np_;
    for (nt_node *t = nwc_persist_head(); t; t = t->pnext) pv_[--i] = t;
    for (int j = 0; j < np_; j++) {
        if (2 * (n + (size_t)j + 1) > (size_t)m.cap) {   /* (grown) */
            imap o = m;
            m.cap *= 2, m.k = calloc((size_t)m.cap, sizeof *m.k), m.v = calloc((size_t)m.cap, sizeof *m.v);
            for (int k = 0; k < o.cap; k++)
                if (o.k[k]) im_put(&m, o.k[k], o.v[k]);
            free(o.k), free(o.v);
        }
        im_put(&m, pv_[j], -(int64_t)j - 2);
    }
    return m;
}
static gref ref_of(const imap *m, nt_node *t)
{
    const int64_t i = im_get(m, t);
    if (i >= 0) return (gref){0, i};
    if (i < -1) return (gref){1, -i - 2};
    nwc_fail("graphopt: a node neither of the step nor persistent");
}

/* the extraction as a plan: original nodes referenced where kept whole */
static plan *make_plan(eg *g, const int *choice, int nr, const int *roots, const imap *im)
{
    plan *p = calloc(1, sizeof *p);
    const int nc = g->nc;
    gref *done = malloc((size_t)nc * sizeof *done);
    nt_node **orig = calloc((size_t)nc, sizeof *orig);   /* the class built as this original node (pointer-equal inputs) */
    char *st = calloc((size_t)nc, 1);
    int *stk = malloc((size_t)(8 * nc + 8) * sizeof *stk), cap = 0;
    p->root = malloc((size_t)nr * sizeof *p->root), p->nr = nr;
    for (int r = 0; r < nr; r++) {
        int top = 0;
        stk[top++] = eg_find(g, roots[r]);
        while (top) {
            const int c = stk[top - 1];
            if (st[c] == 2) { top--; continue; }
            const enode *n = &g->n[choice[c]];
            if (!st[c]) {
                st[c] = 1;
                if (!n->opq)
                    for (int k = 0; k < n->nin; k++) {
                        const int d = eg_find(g, n->ch[k]);
                        if (!st[d]) stk[top++] = d;
                    }
                continue;
            }
            top--, st[c] = 2;
            int keep = n->orig != nullptr && n->rule == -1;
            for (int k = 0; keep && !n->opq && k < n->nin; k++) keep = orig[eg_find(g, n->ch[k])] == n->orig->in[k];
            if (keep) { orig[c] = n->orig, done[c] = ref_of(im, n->orig); continue; }
            if (p->nn == cap) p->n = realloc(p->n, (size_t)(cap = cap ? 2 * cap : 64) * sizeof *p->n);
            pnode *q = &p->n[p->nn];
            memset(q, 0, sizeof *q);
            q->op = n->op, q->dt = n->dt, q->rank = n->rank, q->nin = n->nin, q->sb = n->sb, q->c = n->c;
            memcpy(q->shape, n->shape, sizeof q->shape), memcpy(q->a, n->a, sizeof q->a), memcpy(q->b, n->b, sizeof q->b);
            memcpy(q->cv, n->cv, sizeof q->cv);
            for (int k = 0; k < n->nin; k++) q->in[k] = done[eg_find(g, n->ch[k])];
            done[c] = (gref){2, p->nn++};
            if (n->rule >= 0) {
                int seen = 0;
                for (int j = 0; j < p->nrules; j++) seen |= p->rules[j] == n->rule;
                if (!seen && p->nrules < 64) p->rules[p->nrules++] = n->rule;
            }
        }
        p->root[r] = done[eg_find(g, roots[r])];
    }
    free(done), free(orig), free(st), free(stk);
    return p;
}
static nt_node *persist_by_id(int64_t i)   /* (pv_ as step_index made it) */
{
    if (i < 0 || i >= np_) nwc_fail("graphopt: no persistent node %lld", (long long)i);
    return pv_[i];
}
/* the plan's nodes made in the open step; the roots */
static void replay(const plan *p, int nr, nt_node **roots)
{
    size_t ns;
    nt_node *const *sv = nwc_step_nodes(&ns);
    nt_node **mine = malloc((size_t)(p->nn + 1) * sizeof *mine);
    nt_node **snap = malloc((ns + 1) * sizeof *snap);
    memcpy(snap, sv, ns * sizeof *snap);   /* (the step's list grows as nodes are made) */
    imap im = step_index();
    free(im.k), free(im.v);
#define RES(r) ((r).kind == 0 ? snap[(r).i] : (r).kind == 1 ? persist_by_id((r).i) : mine[(r).i])
    for (int i = 0; i < p->nn; i++) {
        const pnode *q = &p->n[i];
        nt_node *in[7];
        for (int k = 0; k < q->nin; k++) in[k] = RES(q->in[k]);
        nt_node *t = nwc_node((nwc_op)q->op, (nt_dtype)q->dt, q->rank, q->shape, q->nin, in);
        memcpy(t->a, q->a, sizeof t->a), memcpy(t->b, q->b, sizeof t->b), memcpy(t->cv, q->cv, sizeof t->cv);
        t->c = q->c, t->sblk[0] = q->sb;
        mine[i] = t;
    }
    for (int r = 0; r < nr; r++) roots[r] = RES(p->root[r]);
#undef RES
    free(mine), free(snap);
}
FILE *nwc_cache_wopen(const char *path, char *tmp, size_t n);
void nwc_cache_wclose(FILE *, const char *tmp, const char *path);
static void plan_write(const plan *p, const char *path)
{
    char tp[1400];
    FILE *f = nwc_cache_wopen(path, tp, sizeof tp);
    if (!f) return;
    fprintf(f, "nwc-graphopt 1 %d %d %d\n", p->nn, p->nr, p->nrules);
    for (int i = 0; i < p->nrules; i++) fprintf(f, "%d ", p->rules[i]);
    fprintf(f, "\n");
    for (int i = 0; i < p->nn; i++) {
        const pnode *q = &p->n[i];
        fprintf(f, "%d %d %d %d %d %a", q->op, q->dt, q->rank, q->nin, q->sb, q->c);
        for (int d = 0; d < NT_MAXDIM; d++) fprintf(f, " %lld %lld %lld", (long long)q->shape[d], (long long)q->a[d], (long long)q->b[d]);
        for (int d = 0; d < 11; d++) fprintf(f, " %d", q->cv[d]);
        for (int k = 0; k < q->nin; k++) fprintf(f, " %d %lld", q->in[k].kind, (long long)q->in[k].i);
        fprintf(f, "\n");
    }
    for (int r = 0; r < p->nr; r++) fprintf(f, "%d %lld\n", p->root[r].kind, (long long)p->root[r].i);
    nwc_cache_wclose(f, tp, path);
}
static plan *plan_read(const char *path, int nr)
{
    FILE *f = fopen(path, "r");
    if (!f) return nullptr;
    plan *p = calloc(1, sizeof *p);
    int ok = fscanf(f, "nwc-graphopt 1 %d %d %d", &p->nn, &p->nr, &p->nrules) == 3 && p->nr == nr && p->nrules <= 64;
    for (int i = 0; ok && i < p->nrules; i++) ok = fscanf(f, "%d", &p->rules[i]) == 1;
    p->n = calloc((size_t)p->nn + 1, sizeof *p->n), p->root = calloc((size_t)nr + 1, sizeof *p->root);
    for (int i = 0; ok && i < p->nn; i++) {
        pnode *q = &p->n[i];
        int op, dt, rank, nin;
        ok = fscanf(f, "%d %d %d %d %d %la", &op, &dt, &rank, &nin, &q->sb, &q->c) == 6;
        q->op = (int16_t)op, q->dt = (uint8_t)dt, q->rank = (uint8_t)rank, q->nin = (uint8_t)nin;
        for (int d = 0; ok && d < NT_MAXDIM; d++) {
            long long s, a, b;
            ok = fscanf(f, "%lld %lld %lld", &s, &a, &b) == 3;
            q->shape[d] = s, q->a[d] = a, q->b[d] = b;
        }
        for (int d = 0; ok && d < 11; d++) ok = fscanf(f, "%d", &q->cv[d]) == 1;
        for (int k = 0; ok && k < q->nin; k++) {
            long long v;
            ok = fscanf(f, "%d %lld", &q->in[k].kind, &v) == 2;
            q->in[k].i = v;
        }
    }
    for (int r = 0; ok && r < nr; r++) {
        long long v;
        ok = fscanf(f, "%d %lld", &p->root[r].kind, &v) == 2;
        p->root[r].i = v;
    }
    fclose(f);
    if (!ok) { plan_free(p); return nullptr; }
    return p;
}

/* ---- the roofline cost of the real lowering ---- */
static int joint_mode;   /* nwc_gopt_propose: the rewrite proposed to the joint search, not accepted here */
static int measured_cost(void)   /* NWC_GRAPHOPT_COST=measured: the joint search's calibrated model (joint.c) */
{
    const char *e = getenv("NWC_GRAPHOPT_COST");
    return e && !strcmp(e, "measured");
}
static size_t mem0;   /* (the original's memory, the first lowered) */
static double lowered_cost(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, int *nk)
{
    char *key = nwc_graph_key(nr, roots, kinds, targets, nwc_backend());
    nwc_plan_nobudget = 1;   /* (the arena of live-range sharing alone: no budget's recomputation or offload) */
    jprog *p = nwc_lower(nr, roots, kinds, targets, nwc_backend(), key, 0);
    nwc_plan_nobudget = 0;
    free(key);
    nwc_gopt_work += 60000LL * p->nk;   /* (a lowering: ~0.2 ms a kernel) */
    double t = 0;
    for (int i = 0; i < p->nk; i++) {
        const kern *k = &p->k[i];
        t += ktime(k->rbytes, k->rmacs) + R0.launch;
    }
    if (joint_mode || measured_cost()) t = nwc_cost_prog(p);   /* (the joint search's model: measured kernel times) */
    if (nk) *nk = p->nk;
    /* the memory planner's arena: a rewrite that needs more memory is refused (nets run near the device's memory;
       the original sets the bound; nwc_lower planned it) */
    const size_t mem = p->arena_bytes + p->host_bytes;
    nwc_plan_free(p), nwc_prog_free(p);
    if (!mem0) mem0 = mem;
    else if ((double)mem > (double)mem0 * 1.01 && !joint_mode) t = INFINITY;   /* (joint: whether it fits is the search's) */
    return t;
}

/* ---- the pass ---- */
static struct { uint64_t h; plan *p; } memo[64];
static int nmemo;
static char last_report[8192];
static int nsearches;
void nwc_graphopt_reset(void)
{
    for (int i = 0; i < nmemo; i++) plan_free(memo[i].p);
    nmemo = 0;
}
const char *nwc_graphopt_last(int *searches)
{
    if (searches) *searches = nsearches;
    return last_report;
}
static uint64_t fingerprint(const imap *im, int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets, const char *knobs)
{
    size_t n;
    nt_node *const *v = nwc_step_nodes(&n);
    uint64_t h = 1469598103934665603ull, c;
    for (const char *s = knobs; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    h ^= (uint64_t)nwc_backend() << 56;
#define MIX(x) (h = (h ^ (uint64_t)(x)) * 0x100000001b3ull)
    for (size_t i = 0; i < n; i++) {
        const nt_node *t = v[i];
        MIX(t->op | t->dt << 8 | t->rank << 16 | t->nin << 24);
        for (int d = 0; d < t->rank; d++) MIX(t->shape[d]);
        for (int d = 0; d < NT_MAXDIM; d++)
            if (t->a[d] | t->b[d]) MIX(d), MIX(t->a[d]), MIX(t->b[d]);
        for (int k = 0; k < t->nin; k++) MIX(im_get(im, t->in[k]));
        memcpy(&c, &t->c, 8), MIX(c);
        if (t->op >= OP_CONV)
            for (int d = 0; d < 11; d++) MIX(t->cv[d]);
    }
    for (int r = 0; r < nr; r++) MIX(im_get(im, roots[r])), MIX(kinds[r]), MIX(targets && targets[r] ? im_get(im, targets[r]) : 0);
#undef MIX
    return h;
}

static void hand_on(hctx *H)
{
    const char *off = getenv("NWC_GRAPHOPT_OFF");   /* hand rules off by number, e.g. "1,5" (docs/graphopt.md) */
    H->allow = allow_exact();
    for (int h = 0; h < H_N; h++) {
        H->on[h] = hexact[h] <= H->allow;
        char b[8];
        snprintf(b, sizeof b, "%d", h);
        if (off) {
            for (const char *s = off; *s;) {
                const size_t l = strcspn(s, ",");
                if (l == strlen(b) && !strncmp(s, b, l)) H->on[h] = 0;
                s += l + (s[l] == ',');
            }
        }
    }
    H->on[H_FOLD1] &= !nwc_act_out();   /* (weights rounded as stored formats: kept apart) */
}

/* the search: e-graph, saturation, extraction; a plan (empty: keep the graph) */
static plan *optimise(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets)
{
    const double t0 = now_ms(), budget = envf("NWC_GRAPHOPT_MS", 4000), tw0 = wall_now_ms();
    const long long u0 = nwc_gopt_work;
    roof_init();
    eg *g = eg_new();
    void *memo_ = eg_memo_new();
    int *rc = malloc((size_t)nr * sizeof *rc);
    for (int r = 0; r < nr; r++) rc[r] = eg_of_nt(g, roots[r], memo_);
    eg_memo_free(memo_);
    eg_rebuild(g);
    const int n0 = g->nn;
    g->maxnodes = (int)envf("NWC_GRAPHOPT_NODES", 6) * n0 + 2000;
    const grule *R;
    const int ng = envf("NWC_GRAPHOPT_GEN", 1) > 0 ? gp_rules(&R) : (gp_rules(&R), 0);   /* (0: the hand rules only) */
    hctx H = {0};
    hand_on(&H);
    egstats S = {0};
    int *fired = calloc((size_t)ng + 1, sizeof *fired);
    S.fired = fired;
    eg_run(g, R, ng, H.allow, hand, &H, (int)envf("NWC_GRAPHOPT_ROUNDS", 8), budget * 0.5, &S);
    for (int r = 0; r < nr; r++) rc[r] = eg_find(g, rc[r]);
    const double t_sat = now_ms() - t0;
    /* extraction */
    ng_ = ng, ban = calloc((size_t)ng + H_N, 1);
    const int nc = g->nc;
    int *gch = malloc((size_t)nc * sizeof *gch), *och = malloc((size_t)nc * sizeof *och), *ech = malloc((size_t)nc * sizeof *ech);
    int *tch = malloc((size_t)nc * sizeof *tch), *bch = malloc((size_t)nc * sizeof *bch), *xch = malloc((size_t)nc * sizeof *xch);
    free(greedy(g, gch));
    original(g, gch, och);
    const double c_orig = dag_cost(g, och, nr, rc, nullptr);
    const char *ae = getenv("NWC_GRAPHOPT_ALGO");
    xctx X = {.g = g, .nr = nr, .rc = rc, .algo = !ae || !strcmp(ae, "eqsat") ? 0 : !strcmp(ae, "taso") ? 1 : 2, .och = och, .ech = ech, .tch = tch};
    const double cb = extract(&X, bch, t0 + budget);
    imap im = step_index();
    plan *p = nullptr;
    char rep[8192];
    int o = snprintf(rep, sizeof rep, "nwc graphopt: %d -> %d nodes, %d classes, %d rounds (%s), %d merges, saturation %.0f ms; model cost %.3f -> %.3f ms "
                     "(eqsat %.3f in %.0f ms, taso %.3f in %.0f ms / %d expanded)",
                     n0, S.nodes, S.classes, S.rounds, S.stop == 0 ? "saturated" : S.stop == 1 ? "node limit" : S.stop == 2 ? "round limit" : "time",
                     S.applied, t_sat, c_orig * 1e3, cb * 1e3, X.c_eq * 1e3, X.t_eq, X.c_ta * 1e3, X.t_ta, X.expanded);
    const int test = envf("NWC_GRAPHOPT_TEST", 0) > 0;
    nt_node **nr2 = malloc((size_t)nr * sizeof *nr2);
    if (test) {   /* the rewritten graph whatever it costs: the tests' check of the rewrites */
        prefer_rw = 1e-3;
        free(greedy(g, ech));
        prefer_rw = 1;
        p = make_plan(g, ech, nr, rc, &im);
        o += snprintf(rep + o, sizeof rep - (size_t)o, "; test: %d new nodes", p->nn);
    } else if (cb < c_orig * (1 - 1e-4)) {
        /* the real lowering decides (lower.c's fusion, which the model only approximates): the extraction lowered, then
           backward elimination of the rules it used, each banned in turn and the extraction redone, while one helps */
        int k0, k1;
        mem0 = 0;
        const double l0 = lowered_cost(nr, roots, kinds, targets, &k0);
        p = make_plan(g, bch, nr, rc, &im);
        replay(p, nr, nr2);
        double l1 = lowered_cost(nr, nr2, kinds, targets, &k1);
        const double l_first = l1;
        int nelim = 0, ntried = 0;
        const double until = t0 + 2 * budget;
        while (p->nrules && now_ms() < until) {
            plan *bp = nullptr;
            double bl = l1;
            int bk = k1, br = -1;
            for (int i = 0; i < p->nrules && now_ms() < until; i++) {
                const int r = p->rules[i], bi = r >= 1000 ? ng + r - 1000 : r;
                ban[bi] = 1;
                extract(&X, xch, fmin(until, now_ms() + budget * 0.1));
                plan *q = make_plan(g, xch, nr, rc, &im);
                ban[bi] = 0, ntried++;
                if (!q->nn) { plan_free(q); continue; }
                int kq;
                replay(q, nr, nr2);
                const double lq = lowered_cost(nr, nr2, kinds, targets, &kq);
                if (lq < bl * (1 - 1e-4)) plan_free(bp), bp = q, bl = lq, bk = kq, br = bi;
                else plan_free(q);
            }
            if (!bp) break;
            ban[br] = 1, plan_free(p), p = bp, l1 = bl, k1 = bk, nelim++;
        }
        o += snprintf(rep + o, sizeof rep - (size_t)o, "; lowered %d -> %d kernels, %.3f -> %.3f ms (first extraction %.3f, %d rules eliminated of %d tries)",
                      k0, k1, l0 * 1e3, l1 * 1e3, l_first * 1e3, nelim, ntried);
        if (!p->nn) plan_free(p), p = nullptr;
        else if (joint_mode) {}   /* (the joint search decides) */
        else if (nwc_graphopt_mode() == 2 && nwc_backend() == BK_GPU) {   /* search: timed on the device */
            replay(p, nr, nr2);
            double ta = INFINITY, tb = INFINITY;   /* (one program at a time: two arenas may not fit) */
            jprog *a = nwc_jit_trial(nr, roots, kinds, targets);
            for (int i = 0; i < 3; i++) ta = fmin(ta, nwc_jit_time(a, nr, roots));
            nwc_jit_drop(a);
            jprog *b = nwc_jit_trial(nr, nr2, kinds, targets);
            for (int i = 0; i < 3; i++) tb = fmin(tb, nwc_jit_time(b, nr, nr2));
            nwc_jit_drop(b);
            a = nwc_jit_trial(nr, roots, kinds, targets);   /* (again: a shared GPU's drift) */
            for (int i = 0; i < 3; i++) ta = fmin(ta, nwc_jit_time(a, nr, roots));
            nwc_jit_drop(a);
            o += snprintf(rep + o, sizeof rep - (size_t)o, "; timed %.3f -> %.3f ms", ta * 1e3, tb * 1e3);
            if (!(tb < ta * 0.99)) plan_free(p), p = nullptr;
        } else if (!(l1 < l0 * (1 - envf("NWC_GRAPHOPT_MIN", 0.01)))) plan_free(p), p = nullptr;
    }
    free(nr2), free(bch), free(xch);
    if (p) {
        for (int h = 0; h < H_N; h++) p->hfired[h] = H.fired[h];
        o += snprintf(rep + o, sizeof rep - (size_t)o, "; accepted, rules in the graph:");
        for (int i = 0; i < p->nrules; i++)
            o += snprintf(rep + o, sizeof rep - (size_t)o, " [%s]", p->rules[i] >= 1000 ? hname[p->rules[i] - 1000] : R[p->rules[i]].name);
    } else o += snprintf(rep + o, sizeof rep - (size_t)o, "; kept as it was");
    if (verbose()) {
        fprintf(stderr, "%s\n", rep);
        fprintf(stderr, "  hand rules applied:");
        for (int h = 0; h < H_N; h++)
            if (H.fired[h]) fprintf(stderr, " %s x%d;", hname[h], H.fired[h]);
        fprintf(stderr, "\n  generated rules applied:");
        for (int i = 0; i < ng; i++)
            if (fired[i]) fprintf(stderr, " %s x%d;", R[i].name, fired[i]);
        fprintf(stderr, "\n");
    }
    snprintf(last_report, sizeof last_report, "%s; search %.0f ms of work (%.0f ms, %lld units)", rep, now_ms() - t0, wall_now_ms() - tw0, nwc_gopt_work - u0);
    free(im.k), free(im.v), free(gch), free(och), free(ech), free(tch), free(rc), free(fired), free(ban);
    ban = nullptr;
    eg_free(g);
    if (!p) p = calloc(1, sizeof *p), p->nn = -1;   /* (kept: an empty plan) */
    return p;
}

nt_node **nwc_graphopt_roots(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets)
{
    nt_node **r = malloc((size_t)nr * sizeof *r);
    memcpy(r, roots, (size_t)nr * sizeof *r);
    char knobs[256];
    const grule *R_;
    snprintf(knobs, sizeof knobs, ";graphopt v2 r%d %d%s %s %s %s %s %s %s %s", gp_rules(&R_), nwc_graphopt_mode(), measured_cost() ? " measured" : "", getenv("NWC_GRAPHOPT_EXACT") ? getenv("NWC_GRAPHOPT_EXACT") : "",
             getenv("NWC_GRAPHOPT_ALGO") ? getenv("NWC_GRAPHOPT_ALGO") : "", getenv("NWC_GRAPHOPT_OFF") ? getenv("NWC_GRAPHOPT_OFF") : "", getenv("NWC_GRAPHOPT_GEN") ? getenv("NWC_GRAPHOPT_GEN") : "",
             getenv("NWC_GEMM") ? getenv("NWC_GEMM") : "", getenv("NWC_ACT") ? getenv("NWC_ACT") : "", getenv("NWC_PREC") ? getenv("NWC_PREC") : "");
    imap im = step_index();
    const uint64_t h = fingerprint(&im, nr, roots, kinds, targets, knobs);
    free(im.k), free(im.v);
    plan *p = nullptr;
    for (int i = 0; i < nmemo && !p; i++)
        if (memo[i].h == h && (memo[i].p->nn < 0 || memo[i].p->nr == nr)) p = memo[i].p;
    if (!p) {
        char *key = nwc_graph_key(nr, roots, kinds, targets, nwc_backend());
        key = realloc(key, strlen(key) + strlen(knobs) + 1), strcat(key, knobs);
        char *path = nwc_gopt_path(key);
        const char *ce = getenv("NWC_GRAPHOPT_CACHE");
        const int fresh = ce && !strcmp(ce, "0");
        if (!fresh) {
            p = plan_read(path, nr);
            if (!p) {   /* (a kept graph: a file saying so) */
                FILE *f = fopen(path, "r");
                char w[32] = "";
                if (f && fscanf(f, "%31s", w) == 1 && !strcmp(w, "kept")) p = calloc(1, sizeof *p), p->nn = -1;
                if (f) fclose(f);
            }
        }
        if (!p) {
            p = optimise(nr, roots, kinds, targets);
            nsearches++;
            if (p->nn < 0) {
                char tp[1400];
                FILE *f = nwc_cache_wopen(path, tp, sizeof tp);
                if (f) fprintf(f, "kept\n"), nwc_cache_wclose(f, tp, path);
            } else plan_write(p, path);
        } else snprintf(last_report, sizeof last_report, "nwc graphopt: cached plan, %d new nodes", p->nn < 0 ? 0 : p->nn);
        free(path), free(key);
        if (nmemo == 64) plan_free(memo[--nmemo].p);
        memmove(memo + 1, memo, (size_t)nmemo * sizeof *memo);
        memo[0].h = h, memo[0].p = p, nmemo++;
    }
    if (p->nn >= 0) replay(p, nr, r);
    return r;
}

/* joint.c: the rewrite the search proposes (its extraction after backward elimination by the lowered cost), neither accepted
   nor cached here; null: none */
void *nwc_gopt_propose(int nr, nt_node *const *roots, const int *kinds, nt_node *const *targets)
{
    joint_mode = 1;
    plan *p = optimise(nr, roots, kinds, targets);
    joint_mode = 0;
    nsearches++;
    if (p->nn <= 0) plan_free(p), p = nullptr;
    return p;
}
void nwc_gopt_replay(const void *p, int nr, nt_node **roots) { replay(p, nr, roots); }
void nwc_gopt_save(const void *p, const char *path) { plan_write(p, path); }
void *nwc_gopt_load(const char *path, int nr) { return plan_read(path, nr); }
void nwc_gopt_free(void *p) { plan_free(p); }
int nwc_gopt_size(const void *p) { return ((const plan *)p)->nn; }
