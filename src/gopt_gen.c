/* `nwc rulegen [k] [out]`: rewrite rules generated TASO-style (docs/graphopt.md).
   1. Enumeration: every well-typed term of up to k ops over a world's variables and ops (three worlds: elementwise and
      reductions, matmuls, convs and their gradients), bottom up by size. Each term is evaluated by the f64 reference
      (ref.c) on two random input sets and fingerprinted. A term whose fingerprint an earlier (no larger) term has is a
      candidate rule `term = earlier` and is not used to build larger terms (observational equivalence: a rule a larger
      term would give follows from a smaller one by congruence).
   2. Verification: each candidate, its variables renamed canonically (duplicates dropped), is checked on every shape and
      attribute configuration of its world (other sizes, axes, batch ranks; conv geometries: 1^3, 3^3 pad 1, stride 2,
      2^3 stride 2, dilation 2, two groups) on random reals, Gaussians, ties, zeros, large values and small integers.
      Polynomial rules (no relu / max / min) are equal exactly on the integer inputs in f64: two different polynomials of
      degree d agree on a uniform random point of {-8..8}^n with probability at most d/17 (Schwartz-Zippel), so 16 such
      trials a configuration (degree <= 4 at k = 3) prove the identity for that shape up to (4/17)^16 < 1e-10; the others
      are tested. (A candidate first gets a quick check on one configuration; one the kept rules derive is valid already.)
   3. Pruning (Ruler-style): in order of size, a verified rule is dropped when the rules kept so far (and the e-graph's
      analyses) already prove it: its two sides, put in a small e-graph, merge within 4 rounds.
   The kept rules are written as src/gopt_rules.inc. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "egraph.h"

typedef struct { const char *name; int nvar, vt[GP_MAXV]; int ops[24], nops; int ncfg; } world;
enum { T_F, T_R0, T_R1, T_MK, T_KN, T_NP, T_X, T_W, T_Y };   /* variable types */
static const world worlds[3] = {
    {"elem", 4, {T_F, T_F, T_F, T_R0},
     {OP_NEG, OP_RELU, OP_ADD, OP_SUB, OP_MUL, OP_MAX, OP_MIN, OP_SUM, OP_SUM + 100, OP_AMAX, GP_BC, GP_FILL, GP_FILL + 100}, 13, 6},
    {"matmul", 4, {T_MK, T_KN, T_KN, T_NP}, {OP_MATMUL, OP_ADD, OP_SUB, OP_NEG, OP_PERMUTE}, 5, 4},
    {"conv", 6, {T_X, T_X, T_W, T_W, T_Y, T_Y}, {OP_CONV, OP_CONV_BWD_DATA, OP_CONV_BWD_WEIGHT, OP_ADD, OP_SUB, OP_NEG}, 6, 7},
};
/* a configuration: each type's shape and the attributes A0, A1, P0, G0 */
typedef struct { int rank[9]; int64_t sh[9][NT_MAXDIM]; gattr at[4][GP_MAXV]; } config;
static void mk(config *c, int t, int r, const int64_t *s) { c->rank[t] = r, memcpy(c->sh[t], s, (size_t)r * sizeof *s); }
static void red(config *c, int t, int from, int64_t m)
{
    c->rank[t] = c->rank[from];
    for (int d = 0; d < c->rank[t]; d++) c->sh[t][d] = m >> d & 1 ? 1 : c->sh[from][d];
}
static int64_t clen(int64_t in, int k, int s, int p, int d) { return (in + 2 * p - d * (k - 1) - 1) / s + 1; }
static void cfg_of(int w, int i, config *c)
{
    memset(c, 0, sizeof *c);
    if (w == 0) {
        static const int64_t F[6][4] = {{2, 3, 4}, {3, 2, 5}, {2, 3, 4}, {2, 3, 4, 2}, {4, 3, 2}, {2, 3, 4}};
        static const int R[6] = {3, 3, 3, 4, 3, 3};
        static const int64_t A0[6] = {2, 2, 1, 10, 4, 2}, A1[6] = {4, 4, 4, 1, 2, 6};
        mk(c, T_F, R[i], F[i]);
        c->at[0][0] = (gattr){.set = 1, .m = A0[i]}, c->at[0][1] = (gattr){.set = 1, .m = A1[i]};
        red(c, T_R0, T_F, A0[i]), red(c, T_R1, T_F, A1[i]);
        c->at[3][0] = (gattr){.set = 1, .c = 0};
    } else if (w == 1) {
        static const int64_t D[4][4] = {{2, 3, 4, 5}, {3, 2, 5, 4}, {4, 4, 4, 4}, {2, 3, 4, 5}};
        const int b = i == 3;   /* a batch axis */
        const int64_t m = D[i][0], k = D[i][1], n = D[i][2], p = D[i][3];
        mk(c, T_MK, 2 + b, b ? (int64_t[]){2, m, k} : (int64_t[]){m, k});
        mk(c, T_KN, 2 + b, b ? (int64_t[]){2, k, n} : (int64_t[]){k, n});
        mk(c, T_NP, 2 + b, b ? (int64_t[]){2, n, p} : (int64_t[]){n, p});
        gattr P = {.set = 1};
        for (int d = 0; d < 2 + b; d++) P.perm[d] = d;
        P.perm[b] = b + 1, P.perm[b + 1] = b;
        c->at[1][0] = P;
    } else {
        /* k, pad, stride, dilation, groups, spatial size, channels in, out */
        static const int G[7][8] = {{3, 1, 1, 1, 1, 5, 2, 3}, {1, 0, 1, 1, 1, 4, 3, 2}, {3, 1, 2, 1, 1, 6, 2, 3}, {2, 0, 2, 1, 1, 6, 2, 2},
                                    {3, 2, 1, 2, 1, 5, 2, 2}, {3, 1, 1, 1, 2, 4, 4, 4}, {3, 0, 1, 1, 1, 5, 2, 3}};
        const int *q = G[i];
        ggeo g = {0};
        for (int d = 0; d < 3; d++) g.cv[d] = q[2], g.cv[3 + d] = q[1], g.cv[6 + d] = q[3];
        g.cv[9] = q[4], g.cv[10] = 3, g.rank = 5;
        const int64_t S = q[5], O = clen(S, q[0], q[2], q[1], q[3]);
        mk(c, T_X, 5, (int64_t[]){1, q[6], S, S, S});
        mk(c, T_W, 5, (int64_t[]){q[7], q[6] / q[4], q[0], q[0], q[0]});
        mk(c, T_Y, 5, (int64_t[]){1, q[7], O, O, O});
        memcpy(g.xs, c->sh[T_X], sizeof g.xs), memcpy(g.ws, c->sh[T_W], sizeof g.ws);
        c->at[2][0] = (gattr){.set = 1, .g = g};
    }
}

/* ---- terms ---- */
typedef struct { gpat *p; int size, type, rank; int64_t sh[NT_MAXDIM]; uint64_t fp; } term;
static term *T;
static int nt_, ct;
static uint64_t rng_s = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { rng_s ^= rng_s << 13, rng_s ^= rng_s >> 7, rng_s ^= rng_s << 17; return rng_s; }
static double unif(void) { return (double)(rnd() >> 11) * 0x1p-53; }

/* input data of each kind: 0 uniform reals, 1 Gaussian, 2 integers -8..8, 3 ties (variables of a type equal), 4 zeros,
   5 large, 6 half zeros */
static float *inputs[GP_MAXV];
static void fill_inputs(const world *w, const config *c, int kind, uint64_t seed)
{
    rng_s = seed * 0x2545f4914f6cdd1dull + 1;
    for (int v = 0; v < w->nvar; v++) {
        const int t = w->vt[v];
        int64_t n = 1;
        for (int d = 0; d < c->rank[t]; d++) n *= c->sh[t][d];
        inputs[v] = realloc(inputs[v], (size_t)n * sizeof(float));
        int tie = -1;
        if (kind == 3)
            for (int u = 0; u < v; u++)
                if (w->vt[u] == t) tie = u;
        for (int64_t i = 0; i < n; i++) {
            double x;
            switch (kind) {
            case 1: x = sqrt(-2 * log(unif() + 1e-300)) * cos(6.283185307179586 * unif()); break;
            case 2: x = (double)(int)(rnd() % 17) - 8; break;
            case 3: x = tie >= 0 ? inputs[tie][i] : unif() * 2 - 1; break;
            case 4: x = 0; break;
            case 5: x = (unif() * 2 - 1) * 1e6; break;
            case 6: x = (rnd() & 1) ? unif() * 2 - 1 : 0; break;
            default: x = unif() * 2 - 1;
            }
            inputs[v][i] = (float)x;
        }
    }
}
/* evaluate p (root shape expect when it has none of its own); values into o (malloc'd), shape out; 0: does not build */
static int eval(const world *w, const config *c, const gpat *p, const int64_t *expect, int erank, double **o, int *rank, int64_t *sh)
{
    nt_step_begin();
    nt xs[GP_MAXV] = {0};
    for (int v = 0; v < w->nvar; v++) xs[v] = nt_input(NT_F32, c->rank[w->vt[v]], c->sh[w->vt[v]], inputs[v]);
    gattr at[4][GP_MAXV];
    memcpy(at, c->at, sizeof at);
    nt r = gp_build(p, xs, at, expect, erank);
    if (!r) return nwc_step_abort(), 0;
    nt_node *rt = r;
    nwc_ref_run(1, &rt);
    const int64_t n = nwc_numel(rt);
    *o = malloc((size_t)(n ? n : 1) * sizeof **o);
    memcpy(*o, rt->val, (size_t)n * sizeof **o);
    *rank = rt->rank;
    memcpy(sh, rt->shape, sizeof(int64_t) * NT_MAXDIM);
    nwc_step_abort();
    return 1;
}
static uint64_t qhash(uint64_t h, double v)
{
    if (fabs(v) < 1e-9) v = 0;
    int e = 0;
    const double m = v ? frexp(v, &e) : 0;
    const int64_t q = (int64_t)nearbyint(m * 1048576.0);   /* 20 bits: equal up to rounding of the order of evaluation */
    return (h ^ (uint64_t)q ^ (uint64_t)(int64_t)e << 40) * 0x100000001b3ull;
}

/* ---- fingerprint table ---- */
static int *fpt, fpcap;
static int fp_find(uint64_t fp)
{
    for (int i = (int)(fp & (uint64_t)(fpcap - 1));; i = (i + 1) & (fpcap - 1)) {
        if (!fpt[i]) return -1 - i;
        if (T[fpt[i] - 1].fp == fp) return fpt[i] - 1;
    }
}
static void fp_put(int t)
{
    if (4 * (nt_ + 1) > fpcap) {
        free(fpt);
        fpcap = fpcap ? 2 * fpcap : 1 << 16;
        fpt = calloc((size_t)fpcap, sizeof *fpt);
        for (int i = 0; i < t; i++)
            if (T[i].fp) { const int s = -1 - fp_find(T[i].fp); if (s >= 0) fpt[s] = i + 1; }
    }
    const int s = fp_find(T[t].fp);
    if (s < 0) fpt[-1 - s] = t + 1;
}

typedef struct { char l[512], r[512]; int w, vt[GP_MAXV], size, rt; } cand;   /* rt: a type of the root's shape, or -1 */
static cand *C;
static int nc, cc;

static gpat *node(int op, int var, gpat *a, gpat *b)
{
    gpat *g = calloc(1, sizeof *g);
    g->op = op, g->var = var, g->in[0] = a, g->in[1] = b, g->nin = (a != nullptr) + (b != nullptr);
    return g;
}
/* the variables renamed in order of first appearance (lhs then rhs) */
static void rename_vars(gpat *p, int *map, int *next)
{
    if (p->op == GP_VAR) {
        if (map[p->var] < 0) map[p->var] = (*next)++;
        p->var = map[p->var];
        return;
    }
    for (int i = 0; i < p->nin; i++) rename_vars(p->in[i], map, next);
}
static gpat *copy(const gpat *p)
{
    gpat *g = malloc(sizeof *g);
    *g = *p;
    for (int i = 0; i < p->nin; i++) g->in[i] = copy(p->in[i]);
    return g;
}
static uint64_t *seen_h;
static int seen_cap, seen_n;
static int seen_rule(const char *l, const char *r)   /* (a hash set of the rules' texts) */
{
    uint64_t h = 1469598103934665603ull;
    for (const char *s = l; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    h = (h ^ '=') * 1099511628211ull;
    for (const char *s = r; *s; s++) h = (h ^ (uint8_t)*s) * 1099511628211ull;
    h |= 1;
    if (2 * (seen_n + 1) > seen_cap) {
        uint64_t *o = seen_h;
        const int oc = seen_cap;
        seen_cap = seen_cap ? 2 * seen_cap : 1 << 14;
        seen_h = calloc((size_t)seen_cap, sizeof *seen_h);
        for (int i = 0; i < oc; i++)
            if (o[i])
                for (int j = (int)(o[i] & (uint64_t)(seen_cap - 1));; j = (j + 1) & (seen_cap - 1))
                    if (!seen_h[j]) { seen_h[j] = o[i]; break; }
        free(o);
    }
    for (int j = (int)(h & (uint64_t)(seen_cap - 1));; j = (j + 1) & (seen_cap - 1)) {
        if (seen_h[j] == h) return 1;
        if (!seen_h[j]) { seen_h[j] = h, seen_n++; return 0; }
    }
}
static void add_cand(int w, const term *a, const term *b)
{
    if (a->p->op == GP_BC || a->p->op == GP_FILL) {   /* (a root with no shape of its own: the other side first) */
        if (b->p->op == GP_BC || b->p->op == GP_FILL || b->size == 0) return;
        const term *t = a;
        a = b, b = t;
    }
    gpat *l = copy(a->p), *r = copy(b->p);
    int map[GP_MAXV], next = 0;
    for (int i = 0; i < GP_MAXV; i++) map[i] = -1;
    rename_vars(l, map, &next), rename_vars(r, map, &next);
    if (gp_vars(r) & ~gp_vars(l)) { gp_free(l), gp_free(r); return; }   /* (the right side must not invent a tensor) */
    cand k = {.w = w, .size = a->size + b->size, .rt = -1};
    config c0;
    cfg_of(w, 0, &c0);
    for (int v = 0; v < worlds[w].nvar && k.rt < 0; v++) {
        const int t = worlds[w].vt[v];
        if (c0.rank[t] == a->rank && !memcmp(c0.sh[t], a->sh, (size_t)a->rank * sizeof *a->sh)) k.rt = t;
    }
    gp_print(l, k.l, sizeof k.l), gp_print(r, k.r, sizeof k.r);
    for (int v = 0; v < GP_MAXV; v++)
        if (map[v] >= 0) k.vt[map[v]] = worlds[w].vt[v];
    gp_free(l), gp_free(r);
    if (seen_rule(k.l, k.r)) return;
    if (nc == cc) C = realloc(C, (size_t)(cc = cc ? 2 * cc : 256) * sizeof *C);
    C[nc++] = k;
}

static int poly(const gpat *p)
{
    if (p->op == OP_RELU || p->op == OP_MAX || p->op == OP_MIN || p->op == OP_AMAX || p->op == OP_ABS) return 0;
    for (int i = 0; i < p->nin; i++)
        if (!poly(p->in[i])) return 0;
    return 1;
}
static int rounding(const gpat *p)
{
    if (p->op >= OP_ADD && p->op <= OP_DIV) return 1;
    if (p->op == OP_SUM || p->op == OP_MATMUL || p->op == OP_CONV || p->op == OP_CONV_BWD_DATA || p->op == OP_CONV_BWD_WEIGHT) return 1;
    for (int i = 0; i < p->nin; i++)
        if (rounding(p->in[i])) return 1;
    return 0;
}
static int moved_operand(const gpat *p)   /* a conv / matmul operand that is not a variable: its rounding moves */
{
    if ((p->op == OP_MATMUL || p->op >= OP_CONV) && p->op < OP_COUNT)
        for (int i = 0; i < p->nin; i++)
            if (p->in[i]->op != GP_VAR) return 1;
    for (int i = 0; i < p->nin; i++)
        if (moved_operand(p->in[i])) return 1;
    return 0;
}

/* the enumeration's state */
static const world *W;
static config EC;
static int EW, *pool[8], np[8], cp[8];
static long built;
static void push(int s, int t)
{
    if (np[s] == cp[s]) pool[s] = realloc(pool[s], (size_t)(cp[s] = cp[s] ? 2 * cp[s] : 64) * sizeof *pool[s]);
    pool[s][np[s]++] = t;
}
/* one term: evaluated on two input sets, fingerprinted; a rule, or a new representative */
static void consider(gpat *p, int size, const int64_t *expect, int erank)
{
    int r1, r2;
    int64_t s1[NT_MAXDIM], s2[NT_MAXDIM];
    double *v1 = nullptr, *v2 = nullptr;
    fill_inputs(W, &EC, 0, 1);
    if (!eval(W, &EC, p, expect, erank, &v1, &r1, s1)) { free(p); return; }
    fill_inputs(W, &EC, 1, 2);
    eval(W, &EC, p, expect, erank, &v2, &r2, s2);
    built++;
    uint64_t h = 1469598103934665603ull;
    h = (h ^ (uint64_t)r1) * 0x100000001b3ull;
    int64_t n = 1;
    for (int d = 0; d < r1; d++) h = (h ^ (uint64_t)s1[d]) * 0x100000001b3ull, n *= s1[d];
    for (int64_t i = 0; i < n; i++) h = qhash(h, v1[i]);
    for (int64_t i = 0; i < n; i++) h = qhash(h, v2[i]);
    free(v1), free(v2);
    if (!h) h = 1;
    if (nt_ == ct) T = realloc(T, (size_t)(ct = ct ? 2 * ct : 4096) * sizeof *T);
    term t = {.p = p, .size = size, .rank = r1, .fp = h};
    memcpy(t.sh, s1, sizeof t.sh);
    const int f = fpcap ? fp_find(h) : -1;
    if (f >= 0) {
        if (size > 0) add_cand(EW, &t, &T[f]);
        return;   /* (not a representative: larger terms are built from the first one only) */
    }
    T[nt_] = t;
    fp_put(nt_);
    push(size, nt_);
    nt_++;
}
static void enumerate(int w, int K)
{
    W = &worlds[w], EW = w;
    cfg_of(w, 0, &EC);
    memset(np, 0, sizeof np);
    nt_ = 0, built = 0;
    if (fpt) memset(fpt, 0, (size_t)fpcap * sizeof *fpt);
    for (int v = 0; v < W->nvar; v++) consider(node(GP_VAR, v, nullptr, nullptr), 0, nullptr, 0);
    /* fills, of each variable type's shape */
    for (int o = 0; o < W->nops; o++)
        if (W->ops[o] % 100 == GP_FILL)
            for (int v = 0; v < W->nvar; v++) {
                int dup = 0;
                for (int u = 0; u < v; u++) dup |= W->vt[u] == W->vt[v];
                if (dup) continue;
                gpat *f = node(GP_FILL, -1, nullptr, nullptr);
                f->c = W->ops[o] >= 100 ? 1 : 0;
                consider(f, 0, EC.sh[W->vt[v]], EC.rank[W->vt[v]]);
            }
    for (int s = 1; s <= K; s++) {
        for (int o = 0; o < W->nops; o++) {
            const int op = W->ops[o] % 100, var = W->ops[o] >= 100;
            if (op == GP_FILL) continue;
            const int un = op == GP_BC || (op >= OP_NEG && op <= OP_ABS) || op == OP_SUM || op == OP_AMAX || op == OP_PERMUTE;
            if (un) {
                const int n0 = np[s - 1];
                for (int i = 0; i < n0; i++) {
                    const term a = T[pool[s - 1][i]];
                    if (a.p->op == GP_FILL) continue;
                    if (op == GP_BC) {   /* to each variable type's shape it broadcasts to */
                        for (int v = 0; v < W->nvar; v++) {
                            const int ty = W->vt[v];
                            int ok = EC.rank[ty] == a.rank, same = 1;
                            for (int d = 0; ok && d < a.rank; d++) ok = a.sh[d] == EC.sh[ty][d] || a.sh[d] == 1, same &= a.sh[d] == EC.sh[ty][d];
                            int dup = 0;
                            for (int u = 0; u < v; u++) dup |= W->vt[u] == ty;
                            if (ok && !same && !dup) consider(node(GP_BC, -1, a.p, nullptr), s, EC.sh[ty], EC.rank[ty]);
                        }
                        continue;
                    }
                    const int fr = a.p->op == GP_BC;   /* (an elementwise op of a broadcast: shaped like it) */
                    consider(node(op, op == OP_SUM || op == OP_AMAX || op == OP_PERMUTE ? var : -1, a.p, nullptr), s, fr ? a.sh : nullptr, fr ? a.rank : 0);
                }
                continue;
            }
            for (int s1 = 0; s1 < s; s1++) {
                const int s2 = s - 1 - s1, n1 = np[s1], n2 = np[s2];
                for (int i = 0; i < n1; i++)
                    for (int j = 0; j < n2; j++) {
                        const term a = T[pool[s1][i]], b = T[pool[s2][j]];
                        const int ab = a.p->op == GP_BC || a.p->op == GP_FILL, bb = b.p->op == GP_BC || b.p->op == GP_FILL;
                        if (ab && bb) continue;
                        if (op >= OP_ADD && op <= OP_MIN && (a.rank != b.rank || memcmp(a.sh, b.sh, (size_t)a.rank * sizeof *a.sh))) continue;
                        if ((op == OP_MATMUL || op >= OP_CONV) && (ab || bb)) continue;
                        consider(node(op, op >= OP_CONV ? 0 : -1, a.p, b.p), s, nullptr, 0);
                    }
            }
        }
        fprintf(stderr, "rulegen %s: size %d: %d representatives, %ld terms built, %d candidates so far\n", W->name, s, np[s], built, nc);
    }
}


/* ---- verification ---- */
typedef struct { int ok, proved, cfgs; double err; } vres;
static vres verify(const cand *k, int full)
{
    vres R = {1, 1, 0, 0};
    world V = worlds[k->w];
    memcpy(V.vt, k->vt, sizeof V.vt);
    const char *e;
    gpat *l = gp_parse(k->l, &e), *r = gp_parse(k->r, &e);
    V.nvar = 0;
    while (V.nvar < GP_MAXV && ((gp_vars(l) | gp_vars(r)) >> V.nvar)) V.nvar++;
    const int pl = poly(l) && poly(r);
    for (int ci = 0; ci < (full ? worlds[k->w].ncfg : 1); ci++) {
        config c;
        cfg_of(k->w, ci, &c);
        int built = 0;
        const int ni = full ? 16 : 2, nt = full ? ni + 7 : 4;
        for (int trial = 0; trial < nt && R.ok; trial++) {
            const int kind = trial < ni ? 2 : (trial - ni) % 7;
            fill_inputs(&V, &c, kind, 1000 + (uint64_t)trial * 7 + (uint64_t)ci * 131);
            double *a = nullptr, *b = nullptr;
            int ra, rb;
            int64_t sa[NT_MAXDIM], sb[NT_MAXDIM];
            if (!eval(&V, &c, l, k->rt >= 0 ? c.sh[k->rt] : nullptr, k->rt >= 0 ? c.rank[k->rt] : 0, &a, &ra, sa)) break;   /* (the left side does not type-check here) */
            if (!eval(&V, &c, r, sa, ra, &b, &rb, sb)) { free(a); R.ok = 0; break; }
            built = 1;
            if (ra != rb || memcmp(sa, sb, (size_t)ra * sizeof *sa)) { free(a), free(b); R.ok = 0; break; }
            int64_t n = 1;
            for (int d = 0; d < ra; d++) n *= sa[d];
            double sc = 0;
            for (int64_t i = 0; i < n; i++) sc = fmax(sc, fmax(fabs(a[i]), fabs(b[i])));
            for (int64_t i = 0; i < n; i++) {
                const double d = fabs(a[i] - b[i]);
                if (kind == 2 && pl && d != 0) R.proved = 0;
                if (!(d <= 1e-9 * (sc + 1e-300) + 1e-12) && !(isnan(a[i]) && isnan(b[i]))) R.ok = 0;
                if (sc > 0 && d / sc > R.err) R.err = d / sc;
            }
            free(a), free(b);
        }
        R.cfgs += built;
    }
    if (!pl) R.proved = 0;
    if (!R.cfgs) R.ok = 0;
    gp_free(l), gp_free(r);
    return R;
}

/* ---- pruning: does the kept set prove it? ---- */
static int derivable(const cand *k, const grule *kept, int nk)
{
    if (!nk) return 0;
    config c;
    cfg_of(k->w, 0, &c);
    const char *e;
    gpat *l = gp_parse(k->l, &e), *r = gp_parse(k->r, &e);
    eg *g = eg_new();
    g->maxnodes = 4000;
    gbind b;
    for (int v = 0; v < GP_MAXV; v++) b.cls[v] = -1;
    memcpy(b.at, c.at, sizeof b.at);
    const unsigned vs = gp_vars(l) | gp_vars(r);
    for (int v = 0; v < GP_MAXV; v++)
        if (vs >> v & 1) b.cls[v] = eg_leaf(g, c.rank[k->vt[v]], c.sh[k->vt[v]], v + 1);
    const int cl = eg_build(g, l, &b, -1, k->rt >= 0 ? c.sh[k->rt] : nullptr, k->rt >= 0 ? c.rank[k->rt] : 0);
    const int cr = cl >= 0 ? eg_build(g, r, &b, -1, g->c[eg_find(g, cl)].shape, g->c[eg_find(g, cl)].rank) : -1;
    int same = 0;
    if (cl >= 0 && cr >= 0) {
        egstats S = {0};
        eg_rebuild(g);
        same = eg_find(g, cl) == eg_find(g, cr);
        if (!same) eg_run(g, kept, nk, GX_FMT, nullptr, nullptr, 4, 2000, &S), same = eg_find(g, cl) == eg_find(g, cr);
    }
    eg_free(g), gp_free(l), gp_free(r);
    return same;
}

static unsigned gp_vars_str(const cand *k)
{
    unsigned m = 0;
    for (const char *s = k->l; *s; s++)
        if (*s == 'x' && s[1] >= '0' && s[1] <= '9') m |= 1u << (s[1] - '0');
    return m;
}
static int by_size(const void *a, const void *b)
{
    const cand *x = a, *y = b;
    if (x->size != y->size) return x->size - y->size;
    const int vx = __builtin_popcount(gp_vars_str(x)), vy = __builtin_popcount(gp_vars_str(y));
    if (vx != vy) return vy - vx;   /* (the general rule before its instances) */
    return strcmp(x->l, y->l);
}

int nwc_rulegen(int argc, char **argv)
{
    const int K = argc > 0 ? atoi(argv[0]) : 3;
    const char *out = argc > 1 ? argv[1] : "src/gopt_rules.inc";
    const int bk = nwc_backend();
    nwc_set_backend(BK_REF);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int w = 0; w < 3; w++) enumerate(w, w == 0 ? K : K + (w == 2 ? 0 : 0));
    const int ncand = nc;
    qsort(C, (size_t)nc, sizeof *C, by_size);
    int nver = 0, nproved = 0, nkept = 0;
    grule *kept = calloc((size_t)nc + 1, sizeof *kept);
    int *ex = calloc((size_t)nc + 1, sizeof *ex), *pr = calloc((size_t)nc + 1, sizeof *pr), *ki = calloc((size_t)nc + 1, sizeof *ki);
    int nderiv = 0, nquick = 0;
    for (int i = 0; i < nc; i++) {
        if (!verify(&C[i], 0).ok) continue;   /* (a fingerprint collision) */
        nquick++;
        /* proved by the rules kept so far (each verified): valid, and redundant */
        if (derivable(&C[i], kept, nkept)) { nderiv++; continue; }
        const vres R = verify(&C[i], 1);
        if (!R.ok) continue;
        nver++, nproved += R.proved;
        if (i % 500 == 0) fprintf(stderr, "rulegen: %d of %d candidates, %d kept\n", i, nc, nkept);
        const char *e;
        grule *g = &kept[nkept];
        g->lhs = gp_parse(C[i].l, &e), g->rhs = gp_parse(C[i].r, &e);
        g->dir = 2, g->verified = R.proved ? GV_PROVED : GV_TESTED;
        g->exact = moved_operand(g->lhs) || moved_operand(g->rhs) ? GX_FMT : rounding(g->lhs) || rounding(g->rhs) ? GX_REAL : GX_BIT;
        for (int v = 0; v < GP_MAXV; v++) g->vred[v] = C[i].vt[v] == T_R0 ? 1 : C[i].vt[v] == T_R1 ? 2 : 0;
        ki[nkept++] = i;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double sec = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "/* generated by `nwc rulegen %d` (src/gopt_gen.c): %d candidates (%d pass a quick check), %d derived from kept rules,\n"
               "   %d verified on every configuration (%d proved), %d kept, %.0f s.\n"
               "   lhs, rhs, world, exactness (bit / real / fmt), verification (proved / tested), the variables' types (R0 / R1:\n"
               "   of extent 1 along A0 / A1, a condition the e-graph checks) */\n",
            K, ncand, nquick, nderiv, nver, nproved, nkept, sec);
    static const char *const xn[3] = {"bit", "real", "fmt"}, *const tn[9] = {"F", "R0", "R1", "MK", "KN", "NP", "X", "W", "Y"};
    for (int i = 0; i < nkept; i++) {
        const cand *k = &C[ki[i]];
        char ty[64] = "";
        const unsigned vs = gp_vars(kept[i].lhs) | gp_vars(kept[i].rhs);
        for (int v = 0; v < GP_MAXV; v++)
            if (vs >> v & 1) snprintf(ty + strlen(ty), sizeof ty - strlen(ty), "%s%s", ty[0] ? " " : "", tn[k->vt[v]]);
        fprintf(f, "{\"%s\", \"%s\", \"%s\", \"%s\", \"%s\", \"%s\"},\n", k->l, k->r, worlds[k->w].name, xn[kept[i].exact],
                kept[i].verified == GV_PROVED ? "proved" : "tested", ty);
    }
    fclose(f);
    printf("rulegen: %d candidates, %d pass the quick check, %d derived from kept rules, %d verified (%d proved), %d kept, %.1f s -> %s\n", ncand,
           nquick, nderiv, nver, nproved, nkept, sec, out);
    nwc_set_backend(bk);
    free(ex), free(pr), free(ki);
    return 0;
}
