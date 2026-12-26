/* Scalar expressions: hash-consed (every subexpression exists once per kernel, so common subexpressions are shared),
   integer bounds on every node, and index arithmetic kept in a canonical linear form, which turns the div / mod of
   reshapes back into the plain variables they came from. */
#include <stdlib.h>
#include <string.h>
#include "jit.h"

#define LIMIT ((int64_t)1 << 62)   /* (not an enum: gcc gives an enum constant above INT_MAX the type unsigned long, and -LIMIT
                                     is then 3 * 2^62: sat() returned -2^62 for every value) */
static int64_t sat(__int128 v) { return v > LIMIT ? LIMIT : v < -LIMIT ? -LIMIT : (int64_t)v; }
static int64_t fdiv(int64_t a, int64_t n) { int64_t q = a / n; return q * n > a ? q - 1 : q; }   /* floor, n > 0 */
static int64_t fmod_(int64_t a, int64_t n) { return a - fdiv(a, n) * n; }

static uint64_t xhash(const xn *e)
{
    uint64_t h = 1469598103934665603ull;
    uint64_t f;
    memcpy(&f, &e->f, 8);
    const uint64_t w[7] = {e->k | (uint64_t)e->ty << 8 | (uint64_t)e->op << 16, (uint64_t)(uint32_t)e->a, (uint64_t)(uint32_t)e->b,
                           (uint64_t)(uint32_t)e->c, f, (uint64_t)e->i, 0};
    for (int i = 0; i < 6; i++) h = (h ^ w[i]) * 1099511628211ull, h ^= h >> 29;
    return h;
}
static int same(const xn *x, const xn *y)
{
    return x->k == y->k && x->ty == y->ty && x->op == y->op && x->a == y->a && x->b == y->b && x->c == y->c &&
           !memcmp(&x->f, &y->f, 8) && x->i == y->i;
}

static void rehash(xpool *p)
{
    free(p->ht);
    p->htcap = p->htcap ? 2 * p->htcap : 256;
    while (p->htcap < 2 * (p->n + 1)) p->htcap *= 2;   /* (x_clone: a pool of any size from no table) */
    p->ht = calloc((size_t)p->htcap, sizeof *p->ht);
    if (!p->ht) nwc_fail("out of memory");
    for (int i = 0; i < p->n; i++) {
        size_t h = xhash(&p->x[i]) & (size_t)(p->htcap - 1);
        while (p->ht[h]) h = (h + 1) & (size_t)(p->htcap - 1);
        p->ht[h] = i + 1;
    }
}

static int64_t slot_numel(const xpool *p, int s);
static nt_dtype slot_dt(const xpool *p, int s);

/* the node, made once; bounds from the children */
static int mk(xpool *p, xn e)
{
    if (2 * (p->n + 1) > p->htcap) rehash(p);
    size_t h = xhash(&e) & (size_t)(p->htcap - 1);
    while (p->ht[h]) {
        if (same(&p->x[p->ht[h] - 1], &e)) return p->ht[h] - 1;
        h = (h + 1) & (size_t)(p->htcap - 1);
    }
    if (e.ty == TY_I) {
        const xn *a = e.k == X_UN || e.k == X_BIN || e.k == X_CAST || e.k == X_SEL ? &p->x[e.k == X_SEL ? e.b : e.a] : nullptr;
        const xn *b = e.k == X_BIN ? &p->x[e.b] : e.k == X_SEL ? &p->x[e.c] : nullptr;
        switch (e.k) {
        case X_CI: e.lo = e.hi = e.i; break;
        case X_VAR: e.lo = 0, e.hi = p->vext[e.a] - 1; break;
        case X_LOAD: e.lo = slot_dt(p, e.a) == NT_U8 ? 0 : INT32_MIN, e.hi = slot_dt(p, e.a) == NT_U8 ? 255 : INT32_MAX; break;
        case X_CAST: e.lo = e.op == NT_U8 ? 0 : INT32_MIN, e.hi = e.op == NT_U8 ? 255 : INT32_MAX; break;
        case X_SEL: e.lo = a->lo < b->lo ? a->lo : b->lo, e.hi = a->hi > b->hi ? a->hi : b->hi; break;
        case X_UN:
            if (e.op == U_NEG) e.lo = -a->hi, e.hi = -a->lo;
            else if (e.op == U_ABS) e.lo = a->lo > 0 ? a->lo : a->hi < 0 ? -a->hi : 0, e.hi = a->hi > -a->lo ? a->hi : -a->lo;
            else e.lo = a->lo > 0 ? a->lo : 0, e.hi = a->hi > 0 ? a->hi : 0;   /* RELU */
            break;
        case X_BIN:
            switch (e.op) {
            case B_ADD: e.lo = sat((__int128)a->lo + b->lo), e.hi = sat((__int128)a->hi + b->hi); break;
            case B_SUB: e.lo = sat((__int128)a->lo - b->hi), e.hi = sat((__int128)a->hi - b->lo); break;
            case B_MUL: {
                const __int128 c[4] = {(__int128)a->lo * b->lo, (__int128)a->lo * b->hi, (__int128)a->hi * b->lo, (__int128)a->hi * b->hi};
                __int128 lo = c[0], hi = c[0];
                for (int i = 1; i < 4; i++) lo = c[i] < lo ? c[i] : lo, hi = c[i] > hi ? c[i] : hi;
                e.lo = sat(lo), e.hi = sat(hi);
                break;
            }
            case B_DIV: e.lo = fdiv(a->lo, b->i), e.hi = fdiv(a->hi, b->i); break;   /* by a positive constant only */
            case B_MOD: e.lo = 0, e.hi = b->i - 1; break;
            case B_MAX: e.lo = a->lo > b->lo ? a->lo : b->lo, e.hi = a->hi > b->hi ? a->hi : b->hi; break;
            case B_MIN: e.lo = a->lo < b->lo ? a->lo : b->lo, e.hi = a->hi < b->hi ? a->hi : b->hi; break;
            default: e.lo = 0, e.hi = 1; break;
            }
            break;
        }
    }
    if (p->n == p->cap) {
        p->cap = p->cap ? 2 * p->cap : 256;
        p->x = realloc(p->x, (size_t)p->cap * sizeof *p->x);
        if (!p->x) nwc_fail("out of memory");
    }
    p->x[p->n] = e;
    p->ht[h] = p->n + 1;
    return p->n++;
}

void x_free(xpool *p)
{
    free(p->x), free(p->ht);
    p->x = nullptr, p->ht = nullptr, p->n = p->cap = p->htcap = 0;
}
/* a copy with every node at its index (x_node per node merges equal ones, as a remapped pool can hold, and shifts the
   references of every node after them) */
void x_clone(xpool *d, const xpool *s)
{
    *d = *s;
    d->x = malloc(((size_t)s->n + 1) * sizeof *d->x), d->cap = s->n + 1, d->ht = nullptr, d->htcap = 0;
    if (!d->x) nwc_fail("out of memory");
    memcpy(d->x, s->x, (size_t)s->n * sizeof *d->x);
    rehash(d);
}
/* the same with its loads' slots mapped (map[s] < 0: kept). Rebuilt node by node (mk) instead, two equal nodes became one and those
   after them no longer sat at their index: two loads that now name one slot, or lower.c pack_split's zeros for two statistics */
void x_remap(xpool *d, const xpool *s, const int *map)
{
    xpool m = *s;
    m.x = malloc(((size_t)s->n + 1) * sizeof *m.x);
    if (!m.x) nwc_fail("out of memory");
    memcpy(m.x, s->x, (size_t)s->n * sizeof *m.x);
    for (int i = 0; i < m.n; i++)
        if (m.x[i].k == X_LOAD && map[m.x[i].a] >= 0) m.x[i].a = map[m.x[i].a];
    x_clone(d, &m);
    free(m.x);
}

int x_cf(xpool *p, double v) { return mk(p, (xn){.k = X_CF, .ty = TY_F, .f = (double)(float)v}); }
int x_ci(xpool *p, int64_t v) { return mk(p, (xn){.k = X_CI, .ty = TY_I, .i = v}); }
int x_var(xpool *p, int v) { return p->vext[v] == 1 ? x_ci(p, 0) : mk(p, (xn){.k = X_VAR, .ty = TY_I, .a = v}); }
int x_fvar(xpool *p, int v) { return mk(p, (xn){.k = X_VAR, .ty = TY_F, .a = v}); }

int x_load(xpool *p, int slot, int index)
{
    const xn *ix = &p->x[index];
    if (slot_numel(p, slot) == 1) index = x_ci(p, 0);
    else if (ix->lo < 0 || ix->hi >= slot_numel(p, slot))   /* out of range only where a select will discard it: clamp */
        index = x_bin(p, B_MIN, x_bin(p, B_MAX, index, x_ci(p, 0)), x_ci(p, slot_numel(p, slot) - 1));
    return mk(p, (xn){.k = X_LOAD, .ty = slot_dt(p, slot) == NT_F32 || (int)slot_dt(p, slot) >= ST_BF16 ? TY_F : TY_I, .a = slot, .b = index});
}

int x_un(xpool *p, xun op, int a)
{
    const xn *x = &p->x[a];
    if (x->ty == TY_I) {
        if (x->k == X_CI) {
            const int64_t v = x->i;
            return x_ci(p, op == U_NEG ? -v : op == U_ABS ? (v < 0 ? -v : v) : v > 0 ? v : 0);
        }
        if (op == U_RELU && x->lo >= 0) return a;
        if (op == U_ABS && x->lo >= 0) return a;
        if (op == U_NEG) return x_bin(p, B_MUL, a, x_ci(p, -1));
    }
    return mk(p, (xn){.k = X_UN, .ty = x->ty, .op = op, .a = a});
}

/* ---- linear forms of integer expressions: sum of coef * atom, plus a constant ---- */
enum { LT = 24 };
typedef struct { int n; int64_t c; int atom[LT]; int64_t coef[LT]; int over; } lin;

static void lin_add(lin *l, int atom, int64_t coef)
{
    if (!coef) return;
    for (int i = 0; i < l->n; i++)
        if (l->atom[i] == atom) {
            l->coef[i] += coef;
            if (!l->coef[i]) l->atom[i] = l->atom[--l->n], l->coef[i] = l->coef[l->n];
            return;
        }
    if (l->n == LT) { l->over = 1; return; }
    l->atom[l->n] = atom, l->coef[l->n++] = coef;
}
static void lin_of(const xpool *p, int e, int64_t s, lin *l)
{
    const xn *x = &p->x[e];
    if (x->k == X_CI) { l->c += s * x->i; return; }
    if (x->k == X_BIN && x->op == B_ADD) { lin_of(p, x->a, s, l), lin_of(p, x->b, s, l); return; }
    if (x->k == X_BIN && x->op == B_SUB) { lin_of(p, x->a, s, l), lin_of(p, x->b, -s, l); return; }
    if (x->k == X_BIN && x->op == B_MUL && p->x[x->b].k == X_CI) { lin_of(p, x->a, s * p->x[x->b].i, l); return; }
    if (x->k == X_BIN && x->op == B_MUL && p->x[x->a].k == X_CI) { lin_of(p, x->b, s * p->x[x->a].i, l); return; }
    lin_add(l, e, s);
}
static int raw_bin(xpool *p, xbin op, int a, int b) { return mk(p, (xn){.k = X_BIN, .ty = TY_I, .op = op, .a = a, .b = b}); }
static int lin_build(xpool *p, lin *l)
{
    for (int i = 1; i < l->n; i++)   /* canonical: atoms in id order */
        for (int j = i; j > 0 && l->atom[j - 1] > l->atom[j]; j--) {
            int t = l->atom[j]; l->atom[j] = l->atom[j - 1], l->atom[j - 1] = t;
            int64_t c = l->coef[j]; l->coef[j] = l->coef[j - 1], l->coef[j - 1] = c;
        }
    int e = -1;
    for (int i = 0; i < l->n; i++) {
        const int t = l->coef[i] == 1 ? l->atom[i] : raw_bin(p, B_MUL, l->atom[i], x_ci(p, l->coef[i]));
        e = e < 0 ? t : raw_bin(p, B_ADD, e, t);
    }
    if (e < 0) return x_ci(p, l->c);
    return l->c ? raw_bin(p, B_ADD, e, x_ci(p, l->c)) : e;
}
static void lin_bounds(const xpool *p, const lin *l, int64_t *lo, int64_t *hi)
{
    __int128 a = l->c, b = l->c;
    for (int i = 0; i < l->n; i++) {
        const xn *x = &p->x[l->atom[i]];
        const __int128 u = (__int128)l->coef[i] * x->lo, v = (__int128)l->coef[i] * x->hi;
        a += u < v ? u : v, b += u < v ? v : u;
    }
    *lo = sat(a), *hi = sat(b);
}

/* recombine digits: x % a + (x / a) a = x and x % a + ((x / a) % b) a = x % (a b), for floor division by a, b > 0 (an index
   split into coordinates and flattened again comes back whole) */
static int is_dm(const xpool *p, int e, int op, int *x, int64_t *n)
{
    const xn *q = &p->x[e];
    if (q->k != X_BIN || q->op != op || p->x[q->b].k != X_CI || p->x[q->b].i <= 0) return 0;
    *x = q->a, *n = p->x[q->b].i;
    return 1;
}
static void lin_fold(xpool *p, lin *l)
{
    for (int again = 1; again && !l->over;) {
        again = 0;
        for (int i = 0; i < l->n && !again; i++) {
            int X, D, X2;
            int64_t a, a2, b;
            if (!is_dm(p, l->atom[i], B_MOD, &X, &a)) continue;
            for (int j = 0; j < l->n && !again; j++) {
                if (j == i || l->coef[j] != l->coef[i] * a) continue;
                const int64_t c = l->coef[i];
                if (is_dm(p, l->atom[j], B_DIV, &X2, &a2) && X2 == X && a2 == a) {
                    const int ai = l->atom[i], aj = l->atom[j];
                    lin_add(l, ai, -c), lin_add(l, aj, -c * a);
                    lin_of(p, X, c, l);
                    again = 1;
                } else if (is_dm(p, l->atom[j], B_MOD, &D, &b) && is_dm(p, D, B_DIV, &X2, &a2) && X2 == X && a2 == a) {
                    const int ai = l->atom[i], aj = l->atom[j];
                    lin_add(l, ai, -c), lin_add(l, aj, -c * a);
                    lin_of(p, x_bin(p, B_MOD, X, x_ci(p, a * b)), c, l);
                    again = 1;
                }
            }
        }
    }
}

/* a / n and a % n (floor) by a positive constant: the terms whose coefficients n divides come out whole */
static int divmod(xpool *p, int a, int64_t n, int mod)
{
    if (n == 1) return mod ? x_ci(p, 0) : a;
    lin l = {0}, d = {0}, r = {0};
    lin_of(p, a, 1, &l);
    if (l.over) return raw_bin(p, mod ? B_MOD : B_DIV, a, x_ci(p, n));
    for (int i = 0; i < l.n; i++) {
        if (l.coef[i] % n == 0) lin_add(&d, l.atom[i], l.coef[i] / n);
        else lin_add(&r, l.atom[i], l.coef[i]);
    }
    d.c = fdiv(l.c, n), r.c = fmod_(l.c, n);
    int64_t lo, hi;
    lin_bounds(p, &r, &lo, &hi);
    if (lo >= 0 && hi < n) return mod ? lin_build(p, &r) : lin_build(p, &d);
    /* a term c h with c | n and the rest R in [0, c): (c h + R) / n = h / (n / c), (c h + R) % n = c (h % (n / c)) + R
       (an index split into whole tiles h of c and an offset in one: the tile alone decides the quotient) */
    for (int i = 0; i < r.n; i++) {
        const int64_t c = r.coef[i];
        if (c <= 1 || n % c) continue;
        lin R = r;
        R.atom[i] = R.atom[--R.n], R.coef[i] = R.coef[R.n];
        int64_t rl, rh;
        lin_bounds(p, &R, &rl, &rh);
        if (rl < 0 || rh >= c) continue;
        const int h = r.atom[i];
        if (mod) {
            lin o = R;
            lin_add(&o, x_bin(p, B_MOD, h, x_ci(p, n / c)), c);
            return lin_build(p, &o);
        }
        lin o = d;
        lin_add(&o, x_bin(p, B_DIV, h, x_ci(p, n / c)), 1);
        return lin_build(p, &o);
    }
    const int re = lin_build(p, &r);
    if (mod) return raw_bin(p, B_MOD, re, x_ci(p, n));
    const int q = raw_bin(p, B_DIV, re, x_ci(p, n));
    if (!d.n && !d.c) return q;
    lin dq = d;
    lin_add(&dq, q, 1);
    return lin_build(p, &dq);
}

int x_bin(xpool *p, xbin op, int a, int b)
{
    const xn *x = &p->x[a], *y = &p->x[b];
    if (x->ty != y->ty) nwc_fail("x_bin: operand types differ");
    if (x->ty == TY_F) {
        if (x->k == X_CF && y->k == X_CF && op != B_MOD && op != B_AND) {
            const double u = x->f, v = y->f;
            switch (op) {
            case B_ADD: return x_cf(p, u + v);
            case B_SUB: return x_cf(p, u - v);
            case B_MUL: return x_cf(p, u * v);
            case B_DIV: return x_cf(p, u / v);
            case B_MAX: return x_cf(p, u >= v ? u : v);
            case B_MIN: return x_cf(p, u <= v ? u : v);
            case B_LT: return x_ci(p, u < v);
            case B_EQ: return x_ci(p, u == v);
            default: break;
            }
        }
        if (op == B_ADD && y->k == X_CF && y->f == 0) return a;
        if (op == B_ADD && x->k == X_CF && x->f == 0) return b;
        if (op == B_SUB && y->k == X_CF && y->f == 0) return a;
        if (op == B_MUL && y->k == X_CF && y->f == 1) return a;
        if (op == B_MUL && x->k == X_CF && x->f == 1) return b;
        if (op == B_DIV && y->k == X_CF && y->f == 1) return a;
        const xty t = op == B_LT || op == B_EQ ? TY_I : TY_F;
        return mk(p, (xn){.k = X_BIN, .ty = t, .op = op, .a = a, .b = b});
    }
    /* integers */
    if (x->k == X_CI && y->k == X_CI) {
        const int64_t u = x->i, v = y->i;
        switch (op) {
        case B_ADD: return x_ci(p, u + v);
        case B_SUB: return x_ci(p, u - v);
        case B_MUL: return x_ci(p, u * v);
        case B_DIV: if (v > 0) return x_ci(p, fdiv(u, v)); break;
        case B_MOD: if (v > 0) return x_ci(p, fmod_(u, v)); break;
        case B_MAX: return x_ci(p, u >= v ? u : v);
        case B_MIN: return x_ci(p, u <= v ? u : v);
        case B_LT: return x_ci(p, u < v);
        case B_EQ: return x_ci(p, u == v);
        case B_AND: return x_ci(p, u && v);
        }
    }
    switch (op) {
    case B_ADD: case B_SUB: {
        lin l = {0};
        lin_of(p, a, 1, &l), lin_of(p, b, op == B_ADD ? 1 : -1, &l);
        lin_fold(p, &l);
        if (!l.over) return lin_build(p, &l);
        break;
    }
    case B_MUL:
        if (x->k == X_CI || y->k == X_CI) {
            lin l = {0};
            if (x->k == X_CI) lin_of(p, b, x->i, &l);
            else lin_of(p, a, y->i, &l);
            if (!l.over) return lin_build(p, &l);
        }
        break;
    case B_DIV: case B_MOD:
        if (y->k == X_CI && y->i > 0) return divmod(p, a, y->i, op == B_MOD);
        nwc_fail("x_bin: integer division by a non-constant");
    case B_MAX:
        if (x->lo >= y->hi) return a;
        if (y->lo >= x->hi) return b;
        break;
    case B_MIN:
        if (x->hi <= y->lo) return a;
        if (y->hi <= x->lo) return b;
        break;
    case B_LT:
        if (x->hi < y->lo) return x_ci(p, 1);
        if (x->lo >= y->hi) return x_ci(p, 0);
        break;
    case B_EQ:
        if (x->hi < y->lo || y->hi < x->lo) return x_ci(p, 0);
        if (a == b) return x_ci(p, 1);
        break;
    case B_AND:
        if (x->k == X_CI) return x->i ? b : x_ci(p, 0);
        if (y->k == X_CI) return y->i ? a : x_ci(p, 0);
        if (a == b) return a;
        break;
    }
    return raw_bin(p, op, a, b);
}

int x_sel(xpool *p, int c, int a, int b)
{
    const xn *x = &p->x[c];
    if (x->k == X_CI) return x->i ? a : b;
    if (x->lo > 0 || x->hi < 0) return a;
    if (a == b) return a;
    return mk(p, (xn){.k = X_SEL, .ty = p->x[a].ty, .a = c, .b = a, .c = b});
}

int x_cast(xpool *p, int a, nt_dtype to)
{
    const xn *x = &p->x[a];
    if (to == NT_F32) {
        if (x->ty == TY_F) return a;
        if (x->k == X_CI) return x_cf(p, (double)x->i);
        return mk(p, (xn){.k = X_CAST, .ty = TY_F, .op = to, .a = a});
    }
    if (x->ty == TY_I) {
        if (to == NT_I32 && x->lo >= INT32_MIN && x->hi <= INT32_MAX) return a;
        if (to == NT_U8 && x->lo >= 0 && x->hi <= 255) return a;
        if (to == NT_U8 && x->k == X_CI) return x_ci(p, x->i & 255);
    }
    return mk(p, (xn){.k = X_CAST, .ty = TY_I, .op = to, .a = a});
}

int x_rand(xpool *p, uint64_t seed, int index) { return mk(p, (xn){.k = X_RAND, .ty = TY_F, .i = (int64_t)seed, .b = index}); }
int x_quant(xpool *p, int a, int fmt) { return mk(p, (xn){.k = X_QUANT, .ty = TY_F, .op = (uint16_t)fmt, .a = a}); }

static int64_t slot_numel(const xpool *p, int s) { return p->prog->slot[s].numel; }
static nt_dtype slot_dt(const xpool *p, int s) { return p->prog->slot[s].dt; }

/* e with variable v replaced by the expression with: every node rebuilt (and simplified again) */
int x_subst(xpool *p, int e, int v, int with)
{
    const int n0 = p->n;
    int *m = malloc((size_t)(n0 ? n0 : 1) * sizeof *m);
    for (int i = 0; i <= e; i++) {
        const xn x = p->x[i];
        int r = i;
        switch (x.k) {
        case X_VAR: r = x.a == v ? with : i; break;
        case X_LOAD: r = x_load(p, x.a, m[x.b]); break;
        case X_RAND: r = x_rand(p, (uint64_t)x.i, m[x.b]); break;
        case X_UN: r = x_un(p, (xun)x.op, m[x.a]); break;
        case X_BIN: r = x_bin(p, (xbin)x.op, m[x.a], m[x.b]); break;
        case X_SEL: r = x_sel(p, m[x.a], m[x.b], m[x.c]); break;
        case X_CAST: r = x_cast(p, m[x.a], (nt_dtype)x.op); break;
        case X_QUANT: r = x_quant(p, m[x.a], x.op); break;
        default: break;
        }
        m[i] = r;
    }
    const int out = m[e];
    free(m);
    return out;
}

/* the node as given, unsimplified (its bounds from its children) */
int x_node(xpool *p, xn e) { return mk(p, e); }
