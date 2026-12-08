/* Reverse-mode autodiff: nt_grad builds the gradient graph out of ordinary nt_* nodes, so the backward pass is compiled,
   fused and scheduled like the forward one. */
#include <stdlib.h>
#include <string.h>
#include "nwc.h"

static void acc(nt_node *x, nt g)
{
    if (x->dt != NT_F32 || !x->gneed) return;   /* integers carry no gradient; neither does what no wrt tensor feeds */
    x->gacc = x->gacc ? nt_add(x->gacc, g) : g;
}

/* the gradient of an expanded tensor: summed over the axes the expansion made */
static nt unexpand(nt g, const nt_node *x)
{
    unsigned axes = 0;
    for (int d = 0; d < x->rank; d++)
        if (x->shape[d] == 1 && g->shape[d] != 1) axes |= 1u << d;
    return nt_sum(g, axes, 1);
}

static nt zeros_like(const nt_node *x) { return nt_full(NT_F32, x->rank, x->shape, 0); }

static void back(nt_node *t, nt g)
{
    nt_node *x = t->nin ? t->in[0] : nullptr, *y = t->nin > 1 ? t->in[1] : nullptr;
    switch (t->op) {
    case OP_INPUT: case OP_PARAM: case OP_CONST: case OP_ARANGE: case OP_RAND: case OP_FLOOR: case OP_LT: case OP_EQ: break;
    case OP_NEG: acc(x, nt_neg(g)); break;
    case OP_EXP: acc(x, nt_mul(g, t)); break;
    case OP_LOG: acc(x, nt_div(g, x)); break;
    case OP_SQRT: acc(x, nt_div(nt_muls(g, 0.5), t)); break;
    case OP_RECIP: acc(x, nt_neg(nt_mul(g, nt_mul(t, t)))); break;
    case OP_RELU: acc(x, nt_where(nt_lt(nt_const(0), x), g, nt_const(0))); break;
    case OP_SIGMOID: acc(x, nt_mul(g, nt_mul(t, nt_sub(nt_const(1), t)))); break;
    case OP_TANH: acc(x, nt_mul(g, nt_sub(nt_const(1), nt_mul(t, t)))); break;
    case OP_ABS: acc(x, nt_where(nt_lt(x, nt_const(0)), nt_neg(g), g)); break;
    case OP_SIN: acc(x, nt_mul(g, nt_cos(x))); break;
    case OP_COS: acc(x, nt_neg(nt_mul(g, nt_sin(x)))); break;
    case OP_CAST: case OP_QUANT: acc(x, g); break;   /* quantisation: straight through */
    case OP_ADD: acc(x, g), acc(y, g); break;
    case OP_SUB: acc(x, g), acc(y, nt_neg(g)); break;
    case OP_MUL: acc(x, nt_mul(g, y)), acc(y, nt_mul(g, x)); break;
    case OP_DIV: acc(x, nt_div(g, y)), acc(y, nt_neg(nt_mul(g, nt_div(t, y)))); break;
    case OP_MAX: case OP_MIN: {   /* ties go to the first operand */
        nt m = t->op == OP_MAX ? nt_lt(x, y) : nt_lt(y, x);   /* 1 where the second operand is the result */
        acc(x, nt_where(m, nt_const(0), g)), acc(y, nt_where(m, g, nt_const(0)));
        break;
    }
    case OP_WHERE: acc(y, nt_where(x, g, nt_const(0))), acc(t->in[2], nt_where(x, nt_const(0), g)); break;
    case OP_SUM: acc(x, nt_expand(g, x->rank, x->shape)); break;
    case OP_AMAX: {   /* shared equally among the maxima */
        nt m = nt_cast(nt_eq(x, nt_expand(t, x->rank, x->shape)), NT_F32);
        nt cnt = nt_sum(m, (unsigned)t->a[0], 1);
        acc(x, nt_mul(m, nt_expand(nt_div(g, cnt), x->rank, x->shape)));
        break;
    }
    case OP_RESHAPE: acc(x, nt_reshape(g, x->rank, x->shape)); break;
    case OP_PERMUTE: {
        int inv[NT_MAXDIM];
        for (int i = 0; i < t->rank; i++) inv[t->a[i]] = i;
        acc(x, nt_permute(g, inv));
        break;
    }
    case OP_EXPAND: acc(x, unexpand(g, x)); break;
    case OP_SLICE: {
        int64_t lo[NT_MAXDIM], hi[NT_MAXDIM];
        for (int d = 0; d < t->rank; d++) lo[d] = t->a[d], hi[d] = x->shape[d] - t->b[d];
        acc(x, nt_pad(g, lo, hi));
        break;
    }
    case OP_PAD: {
        int64_t st[NT_MAXDIM], sp[NT_MAXDIM];
        for (int d = 0; d < t->rank; d++) st[d] = t->a[d], sp[d] = t->a[d] + x->shape[d];
        acc(x, nt_slice(g, st, sp));
        break;
    }
    case OP_FLIP: acc(x, nt_flip(g, (unsigned)t->a[0])); break;
    case OP_GATHER: acc(x, nt_reshape(nt_scatter_add(y, g, nwc_numel(x)), x->rank, x->shape)); break;
    case OP_SCATTER_ADD: acc(y, nt_gather(g, x)); break;
    case OP_ALLREDUCE: acc(x, nwc_allreduce(g)); break;
    case OP_MATMUL: {
        const int R = t->rank;
        int bc = R > 2 && y->op == OP_EXPAND;
        for (int d = 0; bc && d < R - 2; d++) bc = y->in[0]->shape[d] == 1;
        if (bc) {   /* B the same for every batch index (a linear layer's weights): its gradient one GEMM over the batch rows, not
                       a batched one summed after (timesformer: [832][512][2048] written, then reduced) */
            nt_node *w = y->in[0];
            const int64_t K = y->shape[R - 2], N = y->shape[R - 1], BM = nwc_numel(x) / K;
            acc(x, nt_matmul(g, nt_transpose(nt_reshape(w, 2, (int64_t[]){K, N}), -1, -2)));
            if (w->gneed)
                acc(w, nt_reshape(nt_matmul(nt_transpose(nt_reshape(x, 2, (int64_t[]){BM, K}), -1, -2), nt_reshape(g, 2, (int64_t[]){BM, N})), w->rank,
                                  w->shape));
            break;
        }
        acc(x, nt_matmul(g, nt_transpose(y, -1, -2))), acc(y, nt_matmul(nt_transpose(x, -1, -2), g));
        break;
    }
    case OP_CONV:
        /* (once for both gradients; computed from stored ones, a direct conv's: rounded in the data gradient's staging, the
           weight gradient reads it unrounded) */
        nt gd = g;
        if (!nwc_conv_direct(t) || !nwc_stored_fed(g, 1)) g = gd = nwc_act_quant(g, 1);
        else gd = nwc_act_staged(g, 1);
        if (x->gneed) {
            nt d = nwc_conv_bwd_data(t, gd, y);
            /* producers' placement: an operand computed from stored activations gets its data gradient stored (its epilogue) */
            if (!nwc_is_stored(x) && nwc_stored_fed(x, 0)) d = nwc_act_quant(d, 1);
            acc(x, d);
        }
        /* (a staged operand: the weight gradient reads the expression, rounded by the mma as without NWC_ACT) */
        if (y->gneed) acc(y, nwc_conv_bwd_weight(t, x->op == OP_QUANT && x->a[1] && x->a[3] == 2 ? x->in[0] : x, g));
        break;
    case OP_CONV_BWD_DATA: case OP_CONV_BWD_WEIGHT: nwc_fail("nt_grad: no second derivative of a conv");
    case OP_COUNT: break;
    }
}

static int by_id_desc(const void *a, const void *b)
{
    const uint64_t x = (*(nt_node *const *)a)->id, y = (*(nt_node *const *)b)->id;
    return (x < y) - (x > y);
}

void nt_grad(nt loss, int n, const nt *wrt, nt *g)
{
    if (nwc_numel(loss) != 1) nwc_fail("nt_grad: the loss has %lld elements, not 1", (long long)nwc_numel(loss));
    if (loss->dt != NT_F32) nwc_fail("nt_grad: an integer loss");
    /* every node the loss depends on, in reverse creation order (users before what they use) */
    size_t cap = 256, nl = 0, top = 0;
    nt_node **list = malloc(cap * sizeof *list), **stack = malloc(cap * sizeof *stack);
    if (!list || !stack) nwc_fail("out of memory");
    stack[top++] = loss;
    loss->gneed = -1;   /* -1: visited, need not yet known */
    while (top) {
        nt_node *t = stack[--top];
        if (nl == cap || top + 3 >= cap) {
            cap *= 2;
            list = realloc(list, cap * sizeof *list), stack = realloc(stack, cap * sizeof *stack);
            if (!list || !stack) nwc_fail("out of memory");
        }
        list[nl++] = t;
        for (int i = 0; i < t->nin; i++)
            if (!t->in[i]->gneed) t->in[i]->gneed = -1, stack[top++] = t->in[i];
    }
    for (size_t i = 0; i < nl; i++) list[i]->gneed = 0;
    for (int i = 0; i < n; i++) wrt[i]->gneed = 1;
    qsort(list, nl, sizeof *list, by_id_desc);
    for (size_t i = nl; i-- > 0;)   /* forward order: a node needs a gradient when one of its inputs does */
        for (int k = 0; k < list[i]->nin; k++) list[i]->gneed |= list[i]->in[k]->gneed;
    loss->gacc = nt_full(NT_F32, loss->rank, loss->shape, 1.0);
    for (size_t i = 0; i < nl; i++) {
        nt_node *t = list[i];
        if (t->gacc && t->gneed && t->nin) back(t, t->gacc);
    }
    /* data parallel: a parameter's gradient is the mean of the replicas' (dp.c) */
    for (int i = 0; i < n; i++) g[i] = wrt[i]->gacc ? wrt[i]->op == OP_PARAM ? nwc_allreduce(wrt[i]->gacc) : wrt[i]->gacc : zeros_like(wrt[i]);
    for (size_t i = 0; i < nl; i++) list[i]->gacc = nullptr, list[i]->gneed = 0;
    for (int i = 0; i < n; i++) wrt[i]->gacc = nullptr, wrt[i]->gneed = 0;
    free(list), free(stack);
}
