#pragma once
/* The e-graph (egraph.c): hash-consed e-nodes over nwc's ops in e-classes, rebuilt in batches (egg's deferred rebuild),
   with three e-class analyses the rules consult:
     cax   the axes along which the value is constant (a broadcast bias, a statistic)
     fill  the value is one constant everywhere (constant folding)
     zs    sets of axes over which the value sums to zero (a centred tensor, a normalisation's input gradient)
   Rules (gopt.h patterns, and hand-written ones in gopt.c) add e-nodes and merge e-classes; equality saturation runs
   them in rounds under a node, round and time limit. */
#include "gopt.h"

typedef struct {
    int16_t op;
    uint8_t dt, rank, nin, opq;   /* opq: an opaque leaf (a leaf of the step, or a node kept whole), keyed by orig / a[0] */
    int ch[6];
    int64_t shape[NT_MAXDIM], a[NT_MAXDIM], b[NT_MAXDIM];
    int cv[11];
    int sb;                       /* sblk[0] (the block mask's MUL marker) */
    double c;
    nt_node *orig;                /* the step's node it stands for (provenance; the identity of an opaque leaf) */
    int rule;                     /* the rule that added it, -1 the step's own */
    int orank;                    /* the step's own: the first made of the nodes it stands for (a topological order) */
    int cls;
    int dead;                     /* a duplicate after a merge (congruent to another node) */
} enode;

typedef struct {
    int *nodes, nn, cn;
    int *users, nu, cu;           /* nodes with this class as a child */
    uint8_t dt, rank;
    int64_t shape[NT_MAXDIM];
    uint32_t cax;
    int hasfill;
    double fill;
    uint32_t zs[2];
    int nzs;
} eclass;

typedef struct eg {
    enode *n;
    int nn, cn;
    int *uf;                      /* union-find over classes */
    eclass *c;
    int nc, cc;
    int *ht, htcap;               /* hash-consing: node ids + 1 */
    int dirty;
    int maxnodes;
} eg;

eg *eg_new(void);
void eg_free(eg *);
int eg_find(eg *, int c);
int eg_add(eg *, const enode *);                      /* the class of the node (added, or the existing congruent one) */
int eg_union(eg *, int a, int b);                     /* 1 when they were different */
void eg_rebuild(eg *);                                /* congruence closure and the analyses, after merges */
int eg_leaf(eg *, int rank, const int64_t *shape, int id);
int eg_of_nt(eg *, nt_node *, void *memo);            /* the class of a step node, adding its graph (memo: eg_memo_new) */
void *eg_memo_new(void);
void eg_memo_free(void *);
int eg_fill_class(eg *, int rank, const int64_t *shape, double v);
static inline int eg_numel_ok(const eclass *c) { return c->rank <= NT_MAXDIM; }

/* patterns */
typedef struct { int cls[GP_MAXV]; gattr at[4][GP_MAXV]; } gbind;
typedef int (*ematch_fn)(eg *, int cls, gbind *, void *ctx);   /* return nonzero to stop */
int eg_match(eg *, const gpat *, int cls, gbind *, ematch_fn, void *ctx);
int eg_build(eg *, const gpat *, gbind *, int rule, const int64_t *expect, int erank);   /* -1: does not type-check */

typedef struct {
    int rounds, nodes, classes, applied, stop;   /* stop: 0 saturated, 1 node limit, 2 round limit, 3 time */
    double ms;
    int *fired;                                  /* per rule: merges it made (caller-allocated, may be null) */
} egstats;
/* hand-written rules: called once a round, add nodes and merge (returns merges made) */
typedef int (*eg_hand)(eg *, void *ctx);
void eg_run(eg *, const grule *rules, int nrules, int allow_exact, eg_hand hand, void *hctx, int maxrounds, double ms, egstats *);
int eg_fold(eg *);   /* constant nodes for the classes the analysis proves constant (merges made) */
uint32_t eg_reshape_map(const int64_t *from, int fr, const int64_t *to, int tr, uint32_t m, int exact);
