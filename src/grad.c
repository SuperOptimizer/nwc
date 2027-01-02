/* Reverse-mode autodiff: nt_grad builds the gradient graph out of ordinary nt_* nodes, so the backward pass is compiled,
   fused and scheduled like the forward one. */
#include <stdlib.h>
#include <string.h>
#include "nwc.h"
#include "jit.h"
#include <math.h>

static nt_node *scatter_of(nt g)   /* g a scatter-add (reshaped), else null */
{
    if (g->op == OP_RESHAPE) g = g->in[0];
    return g->op == OP_SCATTER_ADD ? g : nullptr;
}
enum { QPART = 0x5a17 };   /* (b[0] of a stored part stage_part made: not in nt_grad's list) */
static nt flat1(nt x) { return nt_reshape(x, 1, (int64_t[]){nwc_numel(x)}); }
static void acc(nt_node *x, nt g)
{
    if (x->op == OP_QUANT && x->b[0] == QPART) x = x->in[0];   /* (stage_part's store, made in the backward: straight through) */
    if (x->dt != NT_F32 || !x->gneed) return;   /* integers carry no gradient; neither does what no wrt tensor feeds */
    nt_node *a = x->gacc ? scatter_of(x->gacc) : nullptr, *b = scatter_of(g);
    if (a && b && a->a[0] == b->a[0]) {   /* two scatters into x: one, its indices and values concatenated (the 8 gathers of
                                             a grid_sample each scattered into a buffer of the volume's size, all live until summed) */
        nt s = nt_scatter_add(nt_concat(2, (nt[]){flat1(a->in[0]), flat1(b->in[0])}, 0), nt_concat(2, (nt[]){flat1(a->in[1]), flat1(b->in[1])}, 0), a->a[0]);
        x->gacc = nt_reshape(s, g->rank, g->shape);
        return;
    }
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

static nt last_range(nt x, int64_t lo, int64_t hi)
{
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    for (int d = 0; d < x->rank; d++) b[d] = x->shape[d];
    a[x->rank - 1] = lo, b[x->rank - 1] = hi;
    return nt_slice(x, a, b);
}
/* OP_ATTN: dq, dk, dv from one OP_ATTN_BWD node; a mask that needs one gets dS = P (dP - rowsum(dO O)), materialised */
static void attn_back(nt_node *t, nt g)
{
    nt_node *q = t->in[0], *k = t->in[1], *v = t->in[2], *m = t->a[2] ? t->in[3] : nullptr;
    const int r = t->rank;
    const int64_t Sq = t->shape[r - 2], D = q->shape[r - 1], Sk = k->shape[r - 2], Dv = v->shape[r - 1];
    nt dO = last_range(g, 0, Dv);
    if (q->gneed || k->gneed || v->gneed) {
        nt b = nwc_attn_bwd(t, dO);
        if (q->gneed) acc(q, nt_reshape(last_range(b, 0, Sq * D), r, q->shape));
        if (k->gneed) acc(k, nt_reshape(last_range(b, Sq * D, Sq * D + Sk * D), r, k->shape));
        if (v->gneed) acc(v, nt_reshape(last_range(b, Sq * D + Sk * D, Sq * D + Sk * D + Sk * Dv), r, v->shape));
    }
    if (m && m->gneed) {
        int64_t bs[NT_MAXDIM];
        memcpy(bs, m->shape, sizeof bs);
        nt s = nt_add(nt_muls(nt_matmul(q, nt_transpose(k, -1, -2)), 1 / sqrt((double)D)), m);
        nt P = nt_exp(nt_sub(s, nt_expand(last_range(t, Dv, Dv + 1), r, bs)));
        if (t->a[0] || t->a[1]) {   /* hidden keys: P 0 */
            uint8_t *vis = malloc((size_t)(Sq * Sk));
            for (int64_t i = 0; i < Sq; i++)
                for (int64_t j = 0; j < Sk; j++) vis[i * Sk + j] = !(t->a[0] && j > i) && !(t->a[1] && (i - j >= t->a[1] || j - i >= t->a[1]));
            nt w = nt_input(NT_U8, 2, (int64_t[]){Sq, Sk}, vis);
            free(vis);
            P = nt_where(w, P, nt_const(0));
        }
        nt Di = nt_sum(nt_mul(dO, last_range(t, 0, Dv)), 1u << (r - 1), 1);
        acc(m, nt_mul(P, nt_sub(nt_matmul(dO, nt_transpose(v, -1, -2)), nt_expand(Di, r, bs))));
    }
}

/* A conv's input made by a concat along the channels (graph.c nt_concat: pads added; through a straight-through
   quantisation), some of whose parts need no gradient (winding's 32 + 32 + the 1-channel input volume): the data gradient
   only over the channels [*lo, *hi) of the parts that need one. Their pads in p[] (at most n); 0 when nothing is saved.
   NWC_DG_CAT=0: off */
static int cat_parts(nt_node *x, nt_node **p, int n, int *np, int64_t *lo, int64_t *hi)
{
    if (x->op == OP_QUANT) return cat_parts(x->in[0], p, n, np, lo, hi);
    if (x->op == OP_ADD && x->nin == 2) {
        for (int i = 0; i < 2; i++)
            if (memcmp(x->in[i]->shape, x->shape, sizeof(int64_t) * (size_t)x->rank) || !cat_parts(x->in[i], p, n, np, lo, hi)) return 0;
        return 1;
    }
    if (x->op != OP_PAD || x->dt != NT_F32) return 0;
    for (int d = 0; d < x->rank; d++)
        if (d != 1 && (x->a[d] || x->b[d])) return 0;
    if (!x->in[0]->gneed) return 1;   /* (no gradient wanted: its channels are not computed) */
    if (*np >= n) return 0;
    p[(*np)++] = x;
    if (x->a[1] < *lo) *lo = x->a[1];
    if (x->a[1] + x->in[0]->shape[1] > *hi) *hi = x->a[1] + x->in[0]->shape[1];
    return 1;
}
static int dg_cat(const nt_node *t, nt_node *x, nt_node **p, int *np, int64_t *lo, int64_t *hi)
{
    const char *e = getenv("NWC_DG_CAT");
    if ((e && !strcmp(e, "0")) || t->cv[9] != 1 || x->rank < 3) return 0;
    *np = 0, *lo = x->shape[1], *hi = 0;
    if (!cat_parts(x, p, 8, np, lo, hi) || !*np) return 0;
    return *hi - *lo < x->shape[1];
}

/* dg_cat's parts each a data gradient of their own (above): NWC_DG_SPLIT=1 always, 0 never; unset when the parts' f32
   gradient is 1 GB or more (memory-bound steps: a second read of the output gradient for the bytes of the parts' gradients) */
static int dg_parts(const nt_node *t, nt_node *x, nt_node **p, int *np, int64_t *lo, int64_t *hi)
{
    if (t->cv[9] != 1 || x->rank < 3) return 0;
    *np = 0, *lo = x->shape[1], *hi = 0;
    return cat_parts(x, p, 8, np, lo, hi) && *np;
}
/* NWC_DG_STORE=fp8|mx4: a conv's data gradient of 2^24 elements or more that nothing else rounds (a decoder concat's upsampled
   part, read by the upsample's backward sums: mega2's dec0 [32][P^3], 64 B a voxel in bf16 at the backward's peak; a concat
   part's or a plain conv's own - mega2's level-0 down conv, [16][P^3] in bf16 at the encoder's backward) stored
   e4m3 / e2m1 with an MX scale per 32 channels (rounded to nearest; NWC_DG_SR=1: stochastically, the same seeds every step).
   A precision mode (mega docs/plan.md's rules), off by default */
static nt dg_store(nt d, const nt_node *to)   /* (to: the part; not a leaf's own gradient, a step output) */
{
    const char *e = getenv("NWC_DG_STORE");
    const char *mn = getenv("NWC_DG_MIN");   /* (the elements below which not: tests) */
    if (!e || !*e || d->op == OP_QUANT || to->op == OP_INPUT || to->op == OP_PARAM || nwc_numel(d) < (mn ? atoll(mn) : 1 << 24)) return d;
    const int f = !strcmp(e, "fp8") ? NT_FMT_MX8 : !strcmp(e, "mx4") ? NT_FMT_MX4 : !strcmp(e, "bf16") ? NT_FMT_BF16 : -1;
    if (f < 0) nwc_fail("NWC_DG_STORE=%s: fp8, mx4 or bf16", e);
    const char *sr = getenv("NWC_DG_SR");   /* (seeded by the shape: the same every step) */
    nt t = nwc_quant_store(d, f, sr && strcmp(sr, "0") && f != NT_FMT_BF16 ? nwc_hash(0xd65eedull, (uint64_t)d->shape[1] * 1000003u + (uint64_t)nwc_numel(d)) | 1 : 0);
    t->a[3] = 1;
    return t;
}
/* NWC_SLAB_GSTORE=fp8|mx4|bf16: the gradient of a slab - a slice of a tensor along one axis, its gradient padded and summed with
   the other slabs' when the last is done (mega2's MEGA2_SLAB decoder: the upsample's backward sums of each slab's coarse planes,
   [32][S/2][P/2]^2 f32 a slab, all live from their slab's backward to level 1's; ft2's 0.9 GB in bf16 at P512) - stored in the
   format (MX: a scale per 32 channels; NWC_DG_SR=1: stochastically, the same seeds every step) by the kernel that computes it, so
   each slab's piece waits in it. Of 2^24 elements or more (NWC_DG_MIN). A precision mode, off by default */
static nt slab_gstore(nt g, const nt_node *t, const nt_node *x)
{
    const char *e = getenv("NWC_SLAB_GSTORE"), *mn = getenv("NWC_DG_MIN");
    if (!e || !*e || !strcmp(e, "0") || x->op == OP_INPUT || x->op == OP_PARAM || (x->op >= OP_RESHAPE && x->op <= OP_FLIP) || t->rank < 3 ||
        nwc_numel(g) < (mn ? atoll(mn) : 1 << 24))
        return g;   /* (not a view's slice: up2's shifts of its nearest upsampling) */
    int cut = 0;
    for (int d = 0; d < t->rank; d++) cut += t->shape[d] != x->shape[d] ? 1 + (d < 2) * 8 : 0;   /* (a spatial axis) */
    const nt_node *b = g;
    while (b->op >= OP_RESHAPE && b->op <= OP_FLIP) b = b->in[0];   /* (a view of a stored gradient: stored already) */
    if (cut != 1 || b->op == OP_QUANT) return g;
    const int f = !strcmp(e, "fp8") ? NT_FMT_MX8 : !strcmp(e, "mx4") ? NT_FMT_MX4 : !strcmp(e, "bf16") ? NT_FMT_BF16 : -1;
    if (f < 0) nwc_fail("NWC_SLAB_GSTORE=%s: fp8, mx4 or bf16", e);
    const char *sr = getenv("NWC_DG_SR");
    nt q = nwc_quant_store(g, f, sr && strcmp(sr, "0") && f != NT_FMT_BF16 ? nwc_hash(0x51ab5eedull, (uint64_t)t->a[2] * 1000003u + (uint64_t)nwc_numel(g)) | 1 : 0);
    q->a[3] = 1;
    return q;
}
/* a conv operand stored, or staged over a stored one (NWC_CONV_FP8, graph.c: the stored tensor rounded again in the staging):
   its producer stores its data gradient already, a second store would round that gradient twice */
static int stored_in(const nt_node *x) { return nwc_is_stored(x) || (x->op == OP_QUANT && x->a[1] && x->a[3] == 2 && nwc_is_stored(x->in[0])); }
/* NWC_STAGE_PART=1: a conv operand STAGE_STORE would store whole (a U-Net's concat [up2(x), skip]: mega2's dec0 48 channels in
   MX-fp4 padded to 64, 34 B a voxel from the forward's end to the weight gradient) stored by part instead - only the parts
   staging reads many times a value (the upsample), each at a block boundary of the stored format (MX: 32 channels, so the
   blocks and scales are the concat's own); the rest (the skip, its group norm and activation over its stored conv output) staged
   from what is stored already. The forward rounds the same values (a stored part rounded again in the staging is itself); the
   weight gradient reads the staged parts unrounded, as a staged operand's (a precision mode: off by default) */
static int stage_part(nt_node *x)
{
    const char *e = getenv("NWC_STAGE_PART");
    if (!(e && !strcmp(e, "1"))) return 0;
    nt_node *s = x->in[0], *p[8];
    int n = 0;
    while (s->op == OP_ADD && s->nin == 2 && n < 7 && !memcmp(s->in[1]->shape, s->shape, sizeof(int64_t) * (size_t)s->rank))
        p[n++] = s->in[1], s = s->in[0];
    p[n++] = s;
    const int64_t blk = x->a[0] == NT_FMT_BF16 ? 1 : 32;
    int heavy = 0;
    for (int i = 0; i < n; i++) {
        const nt_node *q = p[i];
        if (q->op != OP_PAD || q->in[0]->op == OP_QUANT) return 0;
        for (int d = 0; d < q->rank; d++)
            if (d != 1 && (q->a[d] || q->b[d])) return 0;
        if (q->a[1] % blk) return 0;
        heavy += nwc_stage_reads(q->in[0]) > 2;
        if (getenv("NWC_STAGE_STORE_VERBOSE")) fprintf(stderr, "nwc: stage part %d: channels at %lld, %d reads a value\n", i, (long long)q->a[1], nwc_stage_reads(q->in[0]));
    }
    if (!heavy || heavy == n) return 0;
    for (int i = 0; i < n; i++) {
        nt_node *q = p[i];
        if (nwc_stage_reads(q->in[0]) <= 2) continue;
        nt_node *st = nwc_quant_store(q->in[0], (int)x->a[0], (uint64_t)x->a[2]);
        st->a[3] = 0, st->b[0] = QPART, st->gneed = q->in[0]->gneed;   /* (cleared by nt_grad's end) */
        if (x->a[4]) nwc_site_late(st);   /* (its format the precision choice's: an act site of its own) */
        q->in[0] = st;
    }
    return nwc_stage_reads(x->in[0]) <= 8;
}
static int dg_split(const nt_node *x, int64_t lo, int64_t hi)
{
    const char *e = getenv("NWC_DG_SPLIT");
    if (e && *e) return strcmp(e, "0") != 0;
    return (double)nwc_numel(x) / (double)x->shape[1] * (double)(hi - lo) * 4 >= 1e9;
}

int nwc_norm_bwd_last;   /* (closed-form norm gradients made: tests) */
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
    case OP_RELU: acc(x, nt_where(nt_lt(nt_const(0), t->qz ? t->qz : x), g, nt_const(0))); break;   /* (qz: graph.c nt_conv) */
    case OP_SIGMOID: acc(x, nt_mul(g, nt_mul(t, nt_sub(nt_const(1), t)))); break;
    case OP_TANH: acc(x, nt_mul(g, nt_sub(nt_const(1), nt_mul(t, t)))); break;
    case OP_ABS: acc(x, nt_where(nt_lt(x, nt_const(0)), nt_neg(g), g)); break;
    case OP_SIN: acc(x, nt_mul(g, nt_cos(x))); break;
    case OP_COS: acc(x, nt_neg(nt_mul(g, nt_sin(x)))); break;
    case OP_ERF: acc(x, nt_mul(g, nt_muls(nt_exp(nt_neg(nt_square(x))), 1.1283791670955126))); break;   /* 2 / sqrt(pi) e^-x^2 */
    case OP_CAST: case OP_QUANT: if (!(t->op == OP_CAST && t->a[0] == 1)) acc(x, g); break;   /* quantisation: straight through */
    case OP_SUB: acc(x, g), acc(y, nt_neg(g)); break;
    case OP_ADD:
        if (t->a[0] == NWC_ADD_NORMAFF) {
            nwc_norm_bwd_last++;
            /* S1 = sum g, S2 = sum g x^ over each (n, c): b's gradient sum_n S1, g's sum_n S2, v's rstd g_c (g - S1 / M - x^ S2 / M):
               one pass for the sums, one for v's (autodiff's: four passes of sums, their chain, then v's) */
            nt_node *mg = x, *xh = mg->in[0]->in[0], *gr = mg->in[1]->in[0], *br = y->in[0], *v = xh->in[0]->in[0], *rs = xh->in[1];
            const double M = (double)xh->shape[2];
            const int64_t N = xh->shape[0], G = xh->shape[1], c = nwc_numel(gr) / G;
            if (c > 1) {   /* groups of c channels: v's from sum_c g_c S1 and sum_c g_c S2 over the group, S1 and S2 a channel's all the same */
                const int64_t s4[4] = {N, G, c, xh->shape[2] / c};
                nt gg = nt_reshape(g, 4, s4), xc = nt_reshape(xh, 4, s4), s1 = nt_sum(gg, 8, 1), s2 = nt_sum(nt_mul(gg, xc), 8, 1);
                acc(br, nt_reshape(nt_sum(s1, 1, 1), br->rank, br->shape)), acc(gr, nt_reshape(nt_sum(s2, 1, 1), gr->rank, gr->shape));
                nt gc = nt_reshape(gr, 4, (int64_t[]){1, G, c, 1}), t1 = nt_sum(nt_mul(s1, gc), 4, 1), t2 = nt_sum(nt_mul(s2, gc), 4, 1);
                nt d = nt_sub(nt_sub(nt_mul(gg, gc), nt_muls(t1, 1 / M)), nt_mul(xc, nt_muls(t2, 1 / M)));
                acc(v, nt_reshape(nt_mul(nt_reshape(rs->op == OP_EXPAND ? rs->in[0] : rs, 4, (int64_t[]){N, G, 1, 1}), d), v->rank, v->shape));
                break;
            }
            nt gg = nt_reshape(g, 3, xh->shape), s1 = nt_sum(gg, 4, 1), s2 = nt_sum(nt_mul(gg, xh), 4, 1);
            acc(br, nt_reshape(nt_sum(s1, 1, 1), br->rank, br->shape)), acc(gr, nt_reshape(nt_sum(s2, 1, 1), gr->rank, gr->shape));
            nt gc = nt_reshape(gr, 3, (int64_t[]){1, G, 1});
            acc(v, nt_mul(nt_mul(rs, gc), nt_sub(nt_sub(gg, nt_muls(s1, 1 / M)), nt_mul(xh, nt_muls(s2, 1 / M)))));
            break;
        }
        acc(x, g), acc(y, g);
        break;
    case OP_MUL:
        if (t->a[0] == NWC_MUL_STE) acc(x, g);   /* a sparsity mask (nt_sparse24): straight through */
        else if (t->a[0] == NWC_MUL_NORM) {
            nwc_norm_bwd_last++;
            /* (autodiff's form sums g through the variance and then the mean: each sum waits on the one before, a pass over the
               volume each; this one's two sums read g and v only, one pass) */
            nt_node *v = x->in[0];
            nt m1 = nt_mean(g, 4, 1), m2 = nt_mean(nt_mul(g, t), 4, 1);
            acc(v, nt_mul(y, nt_sub(nt_sub(g, m1), nt_mul(t, m2))));
        }
        else acc(x, nt_mul(g, y)), acc(y, nt_mul(g, x));
        break;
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
        acc(x, nt_pad(slab_gstore(g, t, x), lo, hi));
        break;
    }
    case OP_PAD: {
        int64_t st[NT_MAXDIM], sp[NT_MAXDIM];
        for (int d = 0; d < t->rank; d++) st[d] = t->a[d], sp[d] = t->a[d] + x->shape[d];
        acc(x, nt_slice(g, st, sp));
        break;
    }
    case OP_FLIP: acc(x, nt_flip(g, (unsigned)t->a[0])); break;
    case OP_GATHER:
        if (t->a[0] == 1 && t->in[2]) acc(x, nwc_slice_dyn_grad(t, g));   /* nt_slice_dyn */
        else acc(x, nt_reshape(nt_scatter_add(y, g, nwc_numel(x)), x->rank, x->shape));
        break;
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
            int64_t s0 = nwc_psite_last();
            acc(x, nt_matmul(g, nt_transpose(nt_reshape(w, 2, (int64_t[]){K, N}), -1, -2)));
            if (nwc_psite_last() > s0) nwc_mm_tag(nwc_psite_last(), 1, t->a[4]);   /* (the NWC_PREC_SITES dump: a layer's GEMMs grouped) */
            if (w->gneed) {
                s0 = nwc_psite_last();
                acc(w, nt_reshape(nt_matmul(nt_transpose(nt_reshape(x, 2, (int64_t[]){BM, K}), -1, -2), nt_reshape(g, 2, (int64_t[]){BM, N})), w->rank,
                                  w->shape));
                if (nwc_psite_last() > s0) nwc_mm_tag(nwc_psite_last(), 2, t->a[4]);
            }
            break;
        }
        int64_t s0 = nwc_psite_last();
        acc(x, nt_matmul(g, nt_transpose(y, -1, -2)));
        if (nwc_psite_last() > s0) nwc_mm_tag(nwc_psite_last(), 1, t->a[4]);
        s0 = nwc_psite_last();
        acc(y, nt_matmul(nt_transpose(x, -1, -2), g));
        if (nwc_psite_last() > s0) nwc_mm_tag(nwc_psite_last(), 2, t->a[4]);
        break;
    }
    case OP_CONV: {
        int pst = 0;   /* (stage_part: the operand stored by part) */
        /* an operand staged into the conv (nwc_act_staged) that its weight gradient would evaluate again, made of more than 8
           reads a value (a U-Net's concat with its 2x linear upsample, lib/ops.c up2: 18; winding's 120-channel 24^3 operand, 6, stays), stored once instead, by its producer: staged, the
           forward and the weight gradient each recomputed it (ufsm_tiny's training 27% slower than the matmul upsample's stored
           concat; inference keeps it staged). NWC_STAGE_STORE=0: not */
        if (y->gneed && x->op == OP_QUANT && x->a[1] && x->a[3] == 2 && nwc_stage_reads(x->in[0]) > 8) {
            const char *ss = getenv("NWC_STAGE_STORE");
            if (!(ss && !strcmp(ss, "0")) && !(pst = stage_part(x))) x->a[3] = 0;
            if (getenv("NWC_STAGE_STORE_VERBOSE")) {
                char b1[96];
                fprintf(stderr, "nwc: stage store: conv %lld->%lld, operand %s, %d reads a value\n", (long long)y->shape[1], (long long)y->shape[0],
                        nwc_shape_str(x, b1, sizeof b1), nwc_stage_reads(x->in[0]));
            }
        }
        /* (once for both gradients; computed from stored ones, a direct conv's: rounded in the data gradient's staging, the
           weight gradient reads it unrounded) */
        nt gd = g;
        if (!nwc_conv_direct(t) || !nwc_stored_fed(g, 1)) g = gd = nwc_act_quant(g, 1);
        else gd = nwc_act_staged(g, 1);
        nt_node *cp[8];
        int ncp = 0;
        int64_t clo = 0, chi = 0;
        if (x->gneed && dg_parts(t, x, cp, &ncp, &clo, &chi) && ncp > 1 && dg_split(x, clo, chi)) {
            /* a data gradient per concat part: each its own buffer, freed when its part's backward is done. One buffer for
               every part kept the decoder's part alive with the skip's to the encoder's backward: megadv M3's 192^3 concat,
               [2,64,192^3] f32 3.6 GB held from the decoder's backward to the encoder's (the same sums, exact) */
            for (int i = 0; i < ncp; i++) {
                int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
                for (int d = 0; d < y->rank; d++) b[d] = y->shape[d];
                a[1] = cp[i]->a[1], b[1] = a[1] + cp[i]->in[0]->shape[1];
                nt d = nwc_conv_bwd_data(t, gd, nt_slice(y, a, b));
                if (!pst && !stored_in(x) && nwc_stored_fed(x, 0)) d = nwc_act_quant(d, 1);
                acc(cp[i]->in[0], dg_store(d, cp[i]->in[0]));
            }
        } else if (x->gneed && dg_cat(t, x, cp, &ncp, &clo, &chi)) {
            int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
            for (int d = 0; d < y->rank; d++) b[d] = y->shape[d];
            a[1] = clo, b[1] = chi;
            nt d = nwc_conv_bwd_data(t, gd, nt_slice(y, a, b));
            if (!pst && !stored_in(x) && nwc_stored_fed(x, 0)) d = nwc_act_quant(d, 1);
            for (int i = 0; i < ncp; i++) {
                int64_t u[NT_MAXDIM] = {0}, v[NT_MAXDIM];
                for (int k = 0; k < d->rank; k++) v[k] = d->shape[k];
                u[1] = cp[i]->a[1] - clo, v[1] = u[1] + cp[i]->in[0]->shape[1];
                acc(cp[i]->in[0], u[1] == 0 && v[1] == d->shape[1] ? d : nt_slice(d, u, v));
            }
        } else if (x->gneed) {
            nt d = nwc_conv_bwd_data(t, gd, y);
            /* producers' placement: an operand computed from stored activations gets its data gradient stored (its epilogue) */
            if (!pst && !stored_in(x) && nwc_stored_fed(x, 0)) d = nwc_act_quant(d, 1);
            acc(x, dg_store(d, x));
        }
        /* (a staged operand: the weight gradient reads the expression, rounded by the mma as without NWC_ACT) */
        /* NWC_STAGE_PART_WG=1: an operand stored by part (stage_part) gets a weight gradient per part, concatenated along the input
           channels - the stored part read as stored (conv_cu.c wxd: no shifted copies of it in the block-scaled weight
           gradient's workspace, mega2's dec1 5.5 GB at P512), the rest staged as before */
        const char *pw = getenv("NWC_STAGE_PART_WG");
        if (y->gneed && pst && pw && !strcmp(pw, "1") && nwc_conv_direct(t)) {
            nt_node *s = x->in[0], *pp[8];
            int n = 0;
            while (s->op == OP_ADD && s->nin == 2 && n < 7) pp[n++] = s->in[1], s = s->in[0];
            pp[n++] = s;
            for (int i = 1; i < n; i++)   /* (by channel offset) */
                for (int j = i; j > 0 && pp[j]->a[1] < pp[j - 1]->a[1]; j--) { nt_node *q = pp[j]; pp[j] = pp[j - 1], pp[j - 1] = q; }
            nt ws[8];
            for (int i = 0; i < n; i++) ws[i] = nwc_conv_bwd_weight_ci(t, pp[i]->in[0], g, pp[i]->in[0]->shape[1]);
            acc(y, nt_concat(n, ws, 1));
        } else if (y->gneed) {
            nt xw = x->op == OP_QUANT && x->a[1] && x->a[3] == 2 ? x->in[0] : x, w = nwc_conv_bwd_weight(t, xw, g);
            /* a bf16 direct weight gradient whose g is recomputed from stored tensors (a norm's backward through its activation)
               evaluates g once per block of 16 input channels: above 16 of them g is stored once as bf16 instead, the rounding
               its mma applies anyway (winding's 65 -> 32 head conv at 192^3: g five times). Elsewhere where its
               expression reads two maps or more (nwc_wg_gexpr). NWC_WG_GSTORE=0: off */
            const char *gs = getenv("NWC_WG_GSTORE");
            if (!(gs && !strcmp(gs, "0")) && !w->a[6] && nwc_backend() == BK_GPU && nwc_conv_direct(t) && g->op != OP_QUANT && nwc_stored_fed(g, 1) &&
                xw->rank == 5 && xw->shape[1] > 16)
                w = nwc_conv_bwd_weight(t, xw, nwc_quant_store(g, NT_FMT_BF16, 0));
            else if (nwc_wg_gexpr(w)) w = nwc_conv_bwd_weight(t, xw, nwc_quant_store(g, NT_FMT_BF16, 0));   /* (a g with a site: prec.c) */
            if (nwc_wg_xexpr(w)) w = nwc_conv_bwd_weight(t, nwc_quant_store(w->in[0], NT_FMT_BF16, 0), w->in[1]);
            acc(y, w);
        }
        break;
    }
    case OP_CONV_BWD_DATA: case OP_CONV_BWD_WEIGHT: nwc_fail("nt_grad: no second derivative of a conv");
    case OP_ATTN: attn_back(t, g); break;
    case OP_ATTN_BWD: nwc_fail("nt_grad: no second derivative of attention");
    case OP_COUNT: break;
    }
}

static int by_id_desc(const void *a, const void *b)
{
    const uint64_t x = (*(nt_node *const *)a)->id, y = (*(nt_node *const *)b)->id;
    return (x < y) - (x > y);
}

static int grad_reduce = 1;   /* (nt_grad_reduce) */
void nt_grad_reduce(int on) { grad_reduce = on != 0; }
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
        if (nl == cap || top + 6 >= cap) {
            cap *= 2;
            list = realloc(list, cap * sizeof *list), stack = realloc(stack, cap * sizeof *stack);
            if (!list || !stack) nwc_fail("out of memory");
        }
        list[nl++] = t;
        if (t->op == OP_CAST && t->a[0] == 1) continue;   /* nt_detach: nothing under it gets a gradient (a checkpointed step differentiates
                                                             a hundred slabs, each on the kept, detached output of all before it) */
        for (int i = 0; i < t->nin; i++)
            if (!t->in[i]->gneed) t->in[i]->gneed = -1, stack[top++] = t->in[i];
    }
    for (size_t i = 0; i < nl; i++) list[i]->gneed = 0;
    for (int i = 0; i < n; i++) wrt[i]->gneed = 1;
    qsort(list, nl, sizeof *list, by_id_desc);
    for (size_t i = nl; i-- > 0;)   /* forward order: a node needs a gradient when one of its inputs does */
        if (!(list[i]->op == OP_CAST && list[i]->a[0] == 1))   /* nt_detach: no gradient through it */
            for (int k = 0; k < list[i]->nin; k++) list[i]->gneed |= list[i]->in[k]->gneed;
    loss->gacc = nt_full(NT_F32, loss->rank, loss->shape, 1.0);
    for (size_t i = 0; i < nl; i++) {
        nt_node *t = list[i];
        if (t->gacc && t->gneed && t->nin) back(t, t->gacc);
    }
    /* data parallel: a parameter's gradient is the mean of the replicas' (dp.c) */
    for (int i = 0; i < n; i++)
        g[i] = wrt[i]->gacc ? wrt[i]->op == OP_PARAM && grad_reduce ? nwc_allreduce(wrt[i]->gacc) : wrt[i]->gacc : zeros_like(wrt[i]);
    for (size_t i = 0; i < nl; i++) {
        if (list[i]->op == OP_PAD && list[i]->in[0]->op == OP_QUANT && list[i]->in[0]->b[0] == QPART) list[i]->in[0]->gneed = 0;
        list[i]->gacc = nullptr, list[i]->gneed = 0;
    }
    for (int i = 0; i < n; i++) wrt[i]->gacc = nullptr, wrt[i]->gneed = 0;
    free(list), free(stack);
}
