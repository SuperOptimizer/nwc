/* The rule language (gopt.h): parsing, printing, shape inference and the instantiation of a pattern as nt nodes. */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gopt.h"

static const struct { const char *n; int op; } names[] = {
    {"neg", OP_NEG}, {"exp", OP_EXP}, {"log", OP_LOG}, {"sqrt", OP_SQRT}, {"recip", OP_RECIP}, {"relu", OP_RELU},
    {"sigmoid", OP_SIGMOID}, {"tanh", OP_TANH}, {"abs", OP_ABS}, {"add", OP_ADD}, {"sub", OP_SUB}, {"mul", OP_MUL},
    {"div", OP_DIV}, {"max", OP_MAX}, {"min", OP_MIN}, {"sum", OP_SUM}, {"amax", OP_AMAX}, {"perm", OP_PERMUTE},
    {"matmul", OP_MATMUL}, {"conv", OP_CONV}, {"convd", OP_CONV_BWD_DATA}, {"convw", OP_CONV_BWD_WEIGHT},
    {"fill", GP_FILL}, {"bc", GP_BC},
};

int gp_name_op(const char *s)
{
    for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        if (!strcmp(names[i].n, s)) return names[i].op;
    return -1;
}
const char *gp_op_name(int op)
{
    for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        if (names[i].op == op) return names[i].n;
    return op < OP_COUNT ? nwc_op_name[op] : "?";
}
int gp_attr_kind(int op)
{
    switch (op) {
    case OP_SUM: case OP_AMAX: return 'A';
    case OP_PERMUTE: return 'P';
    case OP_CONV: case OP_CONV_BWD_DATA: case OP_CONV_BWD_WEIGHT: return 'G';
    case GP_FILL: return 'c';
    }
    return 0;
}
static int arity(int op)
{
    if (op == GP_FILL) return 0;
    if (op == GP_BC || (op >= OP_NEG && op <= OP_ABS) || op == OP_SUM || op == OP_AMAX || op == OP_PERMUTE) return 1;
    return 2;
}

static void skip(const char **p)
{
    while (isspace((unsigned char)**p)) ++*p;
}
gpat *gp_parse(const char *s, const char **end)
{
    skip(&s);
    gpat *g = calloc(1, sizeof *g);
    g->var = -1;
    if (*s == 'x' && isdigit((unsigned char)s[1])) {
        g->op = GP_VAR, g->var = (int)strtol(s + 1, (char **)&s, 10);
        if (end) *end = s;
        return g->var < GP_MAXV ? g : (free(g), nullptr);
    }
    if (*s != '(') return free(g), nullptr;
    s++, skip(&s);
    char w[16];
    int n = 0;
    while (isalnum((unsigned char)*s) && n < 15) w[n++] = *s++;
    w[n] = 0;
    if ((g->op = gp_name_op(w)) < 0) return free(g), nullptr;
    const int k = gp_attr_kind(g->op);
    if (k) {
        skip(&s);
        if (g->op == GP_FILL && (isdigit((unsigned char)*s) || *s == '-' || *s == '.')) g->c = strtod(s, (char **)&s);
        else if (*s == k) g->var = (int)strtol(s + 1, (char **)&s, 10);
        else return free(g), nullptr;
    }
    g->nin = arity(g->op);
    for (int i = 0; i < g->nin; i++)
        if (!(g->in[i] = gp_parse(s, &s))) return gp_free(g), nullptr;
    skip(&s);
    if (*s != ')') return gp_free(g), nullptr;
    if (end) *end = s + 1;
    return g;
}
void gp_free(gpat *g)
{
    if (!g) return;
    for (int i = 0; i < g->nin; i++) gp_free(g->in[i]);
    free(g);
}
int gp_print(const gpat *g, char *b, int n)
{
    if (g->op == GP_VAR) return snprintf(b, (size_t)n, "x%d", g->var);
    int o = snprintf(b, (size_t)n, "(%s", gp_op_name(g->op));
    const int k = gp_attr_kind(g->op);
    if (g->op == GP_FILL && g->var < 0) o += snprintf(b + o, (size_t)(n > o ? n - o : 0), " %g", g->c);
    else if (k) o += snprintf(b + o, (size_t)(n > o ? n - o : 0), " %c%d", k, g->var);
    for (int i = 0; i < g->nin; i++) {
        o += snprintf(b + o, (size_t)(n > o ? n - o : 0), " ");
        o += gp_print(g->in[i], b + o, n > o ? n - o : 0);
    }
    return o + snprintf(b + o, (size_t)(n > o ? n - o : 0), ")");
}
int gp_size(const gpat *g)
{
    if (g->op == GP_VAR) return 0;
    int s = g->op != GP_BC && g->op != GP_FILL;
    for (int i = 0; i < g->nin; i++) s += gp_size(g->in[i]);
    return s;
}
unsigned gp_vars(const gpat *g)
{
    if (g->op == GP_VAR) return 1u << g->var;
    unsigned m = 0;
    for (int i = 0; i < g->nin; i++) m |= gp_vars(g->in[i]);
    return m;
}

/* ---- instantiation as nt nodes ---- */
static int free_shape(const gpat *g) { return g->op == GP_BC || g->op == GP_FILL; }
static int64_t conv_len(int64_t in, int k, int s, int p, int d) { return (in + 2 * p - d * (k - 1) - 1) / s + 1; }

nt gp_build(const gpat *g, nt *xs, gattr at[4][GP_MAXV], const int64_t *expect, int erank)
{
    if (g->op == GP_VAR) return xs[g->var];
    if (g->op == GP_FILL) {
        if (!expect) return nullptr;
        nt_node *t = nwc_node(OP_CONST, NT_F32, erank, expect, 0, nullptr);
        t->c = g->var < 0 ? g->c : at[3][g->var].c;
        return t;
    }
    nt in[3] = {0};
    /* operands: the ones with a shape of their own first, then the others shaped like them (or like the context) */
    for (int i = 0; i < g->nin; i++)
        if (!free_shape(g->in[i]) && !(in[i] = gp_build(g->in[i], xs, at, nullptr, 0))) return nullptr;
    const int ew = (g->op >= OP_NEG && g->op <= OP_MIN) || g->op == GP_BC;
    for (int i = 0; i < g->nin; i++)
        if (free_shape(g->in[i])) {
            const nt_node *o = nullptr;
            for (int j = 0; j < g->nin; j++)
                if (in[j]) o = in[j];
            if (g->op == GP_BC) return nullptr;   /* (bc of bc) */
            if (o && ew) in[i] = gp_build(g->in[i], xs, at, o->shape, o->rank);
            else if (ew && expect) in[i] = gp_build(g->in[i], xs, at, expect, erank);
            if (!in[i]) return nullptr;
        }
    nt x = in[0], y = in[1];
    int64_t s[NT_MAXDIM];
    switch (g->op) {
    case GP_BC: {
        if (!expect || x->rank != erank) return nullptr;
        int same = 1;
        for (int d = 0; d < erank; d++) {
            if (x->shape[d] != expect[d] && x->shape[d] != 1) return nullptr;
            same &= x->shape[d] == expect[d];
        }
        if (same) return nullptr;   /* (an expand that does nothing is not a node) */
        return nwc_node(OP_EXPAND, x->dt, erank, expect, 1, &x);
    }
    case OP_SUM: case OP_AMAX: {
        const int64_t m = at[0][g->var].m;
        if (!m || m >> x->rank) return nullptr;
        for (int d = 0; d < x->rank; d++) s[d] = m >> d & 1 ? 1 : x->shape[d];
        nt_node *t = nwc_node(g->op, x->dt, x->rank, s, 1, &x);
        t->a[0] = m;
        return t;
    }
    case OP_PERMUTE: {
        const int *p = at[1][g->var].perm;
        for (int d = 0; d < x->rank; d++) {
            if (p[d] < 0 || p[d] >= x->rank) return nullptr;
            s[d] = x->shape[p[d]];
        }
        nt_node *t = nwc_node(OP_PERMUTE, x->dt, x->rank, s, 1, &x);
        for (int d = 0; d < x->rank; d++) t->a[d] = p[d];
        return t;
    }
    case OP_MATMUL: {
        const int r = x->rank;
        if (r < 2 || y->rank != r || x->shape[r - 1] != y->shape[r - 2]) return nullptr;
        for (int d = 0; d < r - 2; d++)
            if (x->shape[d] != y->shape[d]) return nullptr;
        memcpy(s, x->shape, sizeof s);
        s[r - 1] = y->shape[r - 1];
        return nwc_node(OP_MATMUL, NT_F32, r, s, 2, in);
    }
    case OP_CONV: case OP_CONV_BWD_DATA: case OP_CONV_BWD_WEIGHT: {
        const ggeo *G = &at[2][g->var].g;
        const int nd = G->cv[10];
        if (x->rank != nd + 2 || y->rank != nd + 2) return nullptr;
        /* the forward conv's x, w and output shapes, checked against the operands */
        int64_t X[NT_MAXDIM], W[NT_MAXDIM], Y[NT_MAXDIM];
        if (g->op == OP_CONV) memcpy(X, x->shape, sizeof X), memcpy(W, y->shape, sizeof W);
        else if (g->op == OP_CONV_BWD_DATA) memcpy(X, G->xs, sizeof X), memcpy(W, y->shape, sizeof W);
        else memcpy(X, x->shape, sizeof X), memcpy(W, G->ws, sizeof W);
        if (g->op != OP_CONV && G->rank != nd + 2) return nullptr;
        if (X[1] != W[1] * G->cv[9] || W[0] % G->cv[9]) return nullptr;
        Y[0] = X[0], Y[1] = W[0];
        for (int d = 0; d < nd; d++)
            if ((Y[2 + d] = conv_len(X[2 + d], (int)W[2 + d], G->cv[d], G->cv[3 + d], G->cv[6 + d])) < 1) return nullptr;
        const nt_node *gg = g->op == OP_CONV_BWD_DATA ? x : g->op == OP_CONV_BWD_WEIGHT ? y : nullptr;
        if (gg && memcmp(gg->shape, Y, (size_t)(nd + 2) * sizeof *Y)) return nullptr;
        const int64_t *o = g->op == OP_CONV ? Y : g->op == OP_CONV_BWD_DATA ? X : W;
        nt_node *t = nwc_node(g->op, NT_F32, nd + 2, o, 2, in);
        memcpy(t->cv, G->cv, sizeof t->cv);
        t->a[0] = G->a0, t->a[4] = G->a4, t->a[5] = G->a5;
        return t;
    }
    default:
        if (g->op >= OP_NEG && g->op <= OP_ABS) return nwc_node(g->op, NT_F32, x->rank, x->shape, 1, &x);
        if (g->op >= OP_ADD && g->op <= OP_MIN) {
            if (x->rank != y->rank || memcmp(x->shape, y->shape, (size_t)x->rank * sizeof *x->shape)) return nullptr;
            return nwc_node(g->op, NT_F32, x->rank, x->shape, 2, in);
        }
    }
    return nullptr;
}
