#pragma once
/* Graph-level superoptimisation (NWC_GRAPHOPT, docs/graphopt.md): the rule language shared by the rule generator
   (gopt_gen.c), the e-graph (egraph.c) and the pass (gopt.c).

   A rule is two patterns, `lhs = rhs`, s-expressions over nwc's ops:
     x0 .. x7              tensor variables (an e-class, or a tensor when the rule is instantiated for checking)
     (neg a) (add a b) ..  elementwise ops, operands of one shape
     (sum A0 a)            OP_SUM keepdim over the axes A0 (an attribute variable: a mask); (amax A0 a) likewise
     (perm P0 a)           OP_PERMUTE by P0
     (bc a)                OP_EXPAND to the shape the context asks for (the other operand of a binary op, or the root's)
     (matmul a b)          OP_MATMUL (batch axes equal)
     (conv G0 x w) (convd G0 g w) (convw G0 x g)   a conv and its data / weight gradients of geometry G0 (stride, pad,
                           dilation, groups, the gradients' output shape)
     (fill 0) (fill c0)    a tensor every element of which is the constant (literal or variable), of the context's shape
   Attribute variables bind on the left and are copied to the right. Both directions of a rule are rewrites when each
   side's variables are the other's. */
#include "jit.h"

enum { GP_VAR = OP_COUNT + 1, GP_FILL, GP_BC };   /* pattern node kinds beyond nwc's ops */
enum { GP_MAXV = 8 };                            /* variables of each kind */

typedef struct gpat {
    int op;                 /* nwc_op, GP_VAR, GP_FILL, GP_BC */
    int nin;
    struct gpat *in[3];
    int var;                /* GP_VAR: the tensor variable; SUM / AMAX / PERMUTE / CONV*: the attribute variable; FILL: the
                               constant's variable, -1 a literal */
    double c;               /* FILL: the literal */
} gpat;

/* exactness of a rule (docs/graphopt.md): bitwise in every precision mode; exact in real arithmetic (f32 rounding may
   differ); exact in real arithmetic but moving a stored format's rounding (NWC_ACT fp8 / mx4) or a weight's bf16 rounding */
enum { GX_BIT, GX_REAL, GX_FMT };
/* how a rule was verified: a polynomial identity checked exactly on integers (Schwartz-Zippel), or tested on random and
   structured inputs over several shapes and geometries */
enum { GV_PROVED, GV_TESTED };

typedef struct {
    const char *name;
    gpat *lhs, *rhs;
    int exact, verified;
    int dir;                /* 1 lhs -> rhs only, 2 both ways */
    char vred[GP_MAXV];     /* a variable's shape condition: k + 1 = of extent 1 along the axes Ak (it was verified so) */
} grule;

gpat *gp_parse(const char *s, const char **end);   /* null on a syntax error */
void gp_free(gpat *);
int gp_print(const gpat *, char *buf, int n);
int gp_size(const gpat *);                        /* ops (not variables) */
unsigned gp_vars(const gpat *);                   /* the tensor variables, a mask */
int gp_name_op(const char *name);                 /* -1: none */
const char *gp_op_name(int op);
/* attribute kinds of an op: 'A' axes, 'P' perm, 'G' geometry, 0 none */
int gp_attr_kind(int op);

/* the rule table: generated (gopt_rules.inc) and hand-written ones */
int gp_rules(const grule **);

/* a conv geometry, as an attribute value */
/* (xs, ws: the forward conv's input and weight shapes, the gradients' output shapes) */
typedef struct { int cv[11]; int64_t a0, a4, a5; int rank; int64_t xs[NT_MAXDIM], ws[NT_MAXDIM]; } ggeo;
/* an attribute value: axes, a permutation, a geometry, a constant */
typedef struct { int set; int64_t m; int perm[NT_MAXDIM]; ggeo g; double c; } gattr;

/* a pattern built as nt nodes in the open step (the checker's instantiation): tensor variables bound to xs, attribute
   variables of each kind to at (A, P, G, c in that order, GP_MAXV each); null when it does not type-check */
nt gp_build(const gpat *, nt *xs, gattr at[4][GP_MAXV], const int64_t *expect, int erank);
