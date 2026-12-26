/* Layers and losses, composed from nt_* primitives (fusion makes them single kernels). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/nwc.h"

static unsigned ax(nt x, int axis) { return 1u << (axis < 0 ? axis + nt_rank(x) : axis); }

nt nt_linear(nt x, nt w, nt b)
{
    nt y = nt_matmul(x, w);
    return b ? nt_add(y, b) : y;
}

nt nt_logsumexp(nt x, int axis, int keepdim)
{
    nt m = nt_amax(x, ax(x, axis), 1);
    nt s = nt_add(nt_log(nt_sum(nt_exp(nt_sub(x, m)), ax(x, axis), 1)), m);
    if (keepdim) return s;
    int64_t sh[NT_MAXDIM];
    int r = 0;
    for (int i = 0; i < nt_rank(x); i++)
        if (!(ax(x, axis) >> i & 1)) sh[r++] = nt_dim(x, i);
    return nt_reshape(s, r, sh);
}

nt nt_softmax(nt x, int axis)
{
    nt e = nt_exp(nt_sub(x, nt_amax(x, ax(x, axis), 1)));
    return nt_div(e, nt_sum(e, ax(x, axis), 1));
}

nt nt_log_softmax(nt x, int axis) { return nt_sub(x, nt_logsumexp(x, axis, 1)); }

nt nt_cross_entropy(nt logits, nt labels)
{
    const int r = nt_rank(logits);
    if (nt_rank(labels) != r - 1) nwc_fail("nt_cross_entropy: logits rank %d, labels rank %d", r, nt_rank(labels));
    int64_t sh[NT_MAXDIM];
    for (int i = 0; i < r - 1; i++) sh[i] = nt_dim(labels, i);
    sh[r - 1] = 1;
    nt onehot = nt_cast(nt_eq(nt_arange(nt_dim(logits, -1)), nt_reshape(labels, r, sh)), NT_F32);
    nt picked = nt_sum(nt_mul(logits, onehot), ax(logits, -1), 0);
    return nt_sub(nt_logsumexp(logits, -1, 0), picked);
}

nt nt_mse(nt a, nt b) { return nt_mean_all(nt_square(nt_sub(a, b))); }

nt nt_layer_norm(nt x, nt g, nt b, double eps)
{
    const unsigned a = ax(x, -1);
    nt c = nt_sub(x, nt_mean(x, a, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), a, 1), eps)));
    if (g) y = nt_mul(y, g);
    if (b) y = nt_add(y, b);
    return y;
}

/* x + a per-channel constant (a conv's bias) under a norm of a group a channel (InstanceNorm): the norm's output does not depend on
   it, so the norm reads x alone. Its gradient is zero (autodiff's is a per-channel sum of the norm's input gradient, rounding noise
   about 0: a 192^3 pass of a map for each such conv in the backward; mega ft Q3: 77 maps, ~27 ms of ~398 ms a step). The forward
   rounds x, not x + b, where the conv's output is stored (e4m3): a rounding-level change. NWC_GN_BIAS=1: the sum as before */
static nt chan_const_off(nt x, int groups)
{
    const int r = nt_rank(x);
    const char *e = getenv("NWC_GN_BIAS");
    if (r < 3 || groups != nt_dim(x, 1) || x->op != OP_ADD || (e && strcmp(e, "0"))) return x;
    for (int i = 0; i < 2; i++) {
        const nt_node *c = x->in[i];
        if (c->op == OP_EXPAND) c = c->in[0];
        if (c->rank != r || c->shape[1] != x->shape[1]) continue;
        int chan = 1;
        for (int a = 0; a < r; a++) chan &= a == 1 || c->shape[a] == 1;
        if (chan && x->in[1 - i]->rank == r) {
            int same = 1;
            for (int a = 0; a < r; a++) same &= x->in[1 - i]->shape[a] == x->shape[a];
            if (same) return x->in[1 - i];
        }
    }
    return x;
}
nt nt_group_norm(nt x, int groups, nt g, nt b, double eps)
{
    const int r = nt_rank(x);
    const int64_t N = nt_dim(x, 0), C = nt_dim(x, 1);
    if (r < 2 || C % groups) nwc_fail("nt_group_norm: %lld channels in %d groups", (long long)C, groups);
    x = chan_const_off(x, groups);
    x = nwc_act_store_out(x);   /* NWC_ACT: a conv's output stored by its epilogue, the norm applied where it is read */
    /* the variance as the mean of (x - mean)^2, not E[x^2] - E[x]^2, which cancels when |mean| >> std. A direct conv producing x
       gets both sums from its epilogue (lower.c find_stats: the second about a shift it picks, finished with the mean) */
    nt v = nt_reshape(x, 3, (int64_t[]){N, groups, -1});
    nt c = nt_sub(v, nt_mean(v, 4, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 4, 1), eps)));
    /* (its gradient in closed form, grad.c NWC_MUL_NORM: one pass for the two sums, not autodiff's chain of four reductions;
       mega ft Q3 on a 5060 Ti, vast job 791: the maps 163.5 -> 109.6 ms a step, kernels -9.8%; k2 AUC within the ink rule,
       a385's job 806: seeds 8-10 mean frag6 -.0001, p4h +.0008. NWC_NORM_BWD=0: autodiff's) */
    const char *nb = getenv("NWC_NORM_BWD");
    if (!(nb && !strcmp(nb, "0")) && y->op == OP_MUL && c->op == OP_SUB && c->in[0] == v) y->a[0] = NWC_MUL_NORM;
    int64_t sh[NT_MAXDIM], cs[NT_MAXDIM];
    for (int i = 0; i < r; i++) sh[i] = nt_dim(x, i), cs[i] = i == 1 ? C : 1;
    y = nt_reshape(y, r, sh);
    if (g) y = nt_mul(y, nt_reshape(g, r, cs));
    if (b) y = nt_add(y, nt_reshape(b, r, cs));
    /* (the affine's gradients from the norm's own two sums, grad.c NWC_ADD_NORMAFF: where groups = channels. NWC_NORM_BWD=2: for groups of
       more channels too, whose sums by channel and by group read g and v twice else: faster (synth's cube net 4 % of its step), but fewer of
       its buffers can be recomputed: under a tight memory budget the plan is worse (mega2 at 12 GB: +105 ms a step for +49; at 10 GB it
       does not fit), and mega2 is no faster with it) */
    nt_node *mg = g && b && y->op == OP_ADD ? y->in[0] : nullptr;
    if (mg && (groups == C || (nb && !strcmp(nb, "2"))) && mg->op == OP_MUL && mg->in[0]->op == OP_RESHAPE && mg->in[0]->in[0]->a[0] == NWC_MUL_NORM && mg->in[1]->op == OP_EXPAND &&
        y->in[1]->op == OP_EXPAND)
        y->a[0] = NWC_ADD_NORMAFF;
    return y;
}

/* ---- GroupNorm variants (ufsm --l0-norm none|ema|ws|slab; src/nn_l0norm.cu, src/nn_lp.h) ---- */

static nt gn_affine(nt y, nt x, nt g, nt b)
{
    const int r = nt_rank(x);
    int64_t sh[NT_MAXDIM], cs[NT_MAXDIM];
    for (int i = 0; i < r; i++) sh[i] = nt_dim(x, i), cs[i] = i == 1 ? nt_dim(x, 1) : 1;
    y = nt_reshape(y, r, sh);
    if (g) y = nt_mul(y, nt_reshape(g, r, cs));
    if (b) y = nt_add(y, nt_reshape(b, r, cs));
    return y;
}

/* Frozen statistics (--l0-norm none: mean and var null -> mean 0, rstd 1; ema / --gn-frozen: running mean and variance, [groups]).
   y = (x - mean) / sqrt(var + eps) with the statistics constants: the gradient reaches x, g, b only (nn_set_gn_const). */
nt nt_group_norm_frozen(nt x, int groups, nt g, nt b, nt mean, nt var, double eps)
{
    const int64_t N = nt_dim(x, 0), C = nt_dim(x, 1);
    if (nt_rank(x) < 2 || C % groups) nwc_fail("nt_group_norm_frozen: %lld channels in %d groups", (long long)C, groups);
    nt v = nt_reshape(x, 3, (int64_t[]){N, groups, -1});
    if (mean) v = nt_sub(v, nt_reshape(mean, 3, (int64_t[]){1, groups, 1}));
    if (var) v = nt_mul(v, nt_rsqrt(nt_adds(nt_reshape(var, 3, (int64_t[]){1, groups, 1}), eps)));
    return gn_affine(v, x, g, b);
}

/* Slab-local statistics (--l0-norm slab): axis 2 is cut into slabs of sz planes; each (sample, slab, group) is normalised on its own
   (unet cfg.l0_slab; nn_lp.h: plane z belongs to slab z / sz). Axis 2 must be a multiple of sz. */
nt nt_group_norm_slab(nt x, int groups, int sz, nt g, nt b, double eps)
{
    const int64_t N = nt_dim(x, 0), C = nt_dim(x, 1), D = nt_rank(x) > 2 ? nt_dim(x, 2) : 0;
    if (nt_rank(x) < 3 || C % groups || sz < 1 || D % sz) nwc_fail("nt_group_norm_slab: C %lld groups %d D %lld slab %d", (long long)C, groups, (long long)D, sz);
    nt v = nt_reshape(x, 5, (int64_t[]){N, groups, C / groups, D / sz, -1});
    const unsigned a = (1u << 2) | (1u << 4);
    nt c = nt_sub(v, nt_mean(v, a, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), a, 1), eps)));
    return gn_affine(y, x, g, b);
}

/* Batch statistics per group, pooled over the samples: mean [groups], biased variance [groups] (what nn_gn_ema_update tracks). */
void nt_group_stats(nt x, int groups, nt *mean, nt *var)
{
    const int64_t N = nt_dim(x, 0);
    nt v = nt_reshape(x, 4, (int64_t[]){N, groups, 1, -1});
    nt mn = nt_mean(v, 8, 1);   /* [N][G][1][1] */
    nt vn = nt_mean(nt_square(nt_sub(v, mn)), 8, 1);
    nt m = nt_mean(mn, 1, 1), e2 = nt_mean(nt_add(vn, nt_square(mn)), 1, 1);   /* law of total variance */
    *mean = nt_reshape(m, 1, (int64_t[]){groups});
    *var = nt_reshape(nt_sub(e2, nt_square(m)), 1, (int64_t[]){groups});
}

/* EMA statistics (--l0-norm ema): normalises with the running statistics run_mean / run_var (states [groups], constants for the
   gradient) and at nt_step_end moves them toward the batch's: run <- (1 - mom) run + mom batch (mom >= 1: replaced). */
nt nt_group_norm_ema(nt x, int groups, nt g, nt b, nt run_mean, nt run_var, double mom, double eps)
{
    nt m, v;
    nt_group_stats(x, groups, &m, &v);
    nt y = nt_group_norm_frozen(x, groups, g, b, run_mean, run_var, eps);
    if (mom >= 1) {
        nt_assign(run_mean, m);
        nt_assign(run_var, v);
    } else {
        nt_assign(run_mean, nt_add(nt_muls(run_mean, 1 - mom), nt_muls(m, mom)));
        nt_assign(run_var, nt_add(nt_muls(run_var, 1 - mom), nt_muls(v, mom)));
    }
    return y;
}

/* Scaled weight standardisation (--l0-norm ws; nn_ws_fwd): per output channel o over its fan-in n,
   wh = gain (w - mean) / (std sqrt(n) + eps), std biased. w [Co][...]; gain [Co] or null (1). */
nt nt_weight_std(nt w, nt gain, double eps)
{
    const int64_t Co = nt_dim(w, 0), n = nt_numel(w) / Co;
    nt v = nt_reshape(w, 2, (int64_t[]){Co, n});
    nt c = nt_sub(v, nt_mean(v, 2, 1));
    nt sd = nt_sqrt(nt_mean(nt_square(c), 2, 1));
    nt y = nt_div(c, nt_adds(nt_muls(sd, sqrt((double)n)), eps));
    if (gain) y = nt_mul(y, nt_reshape(gain, 2, (int64_t[]){Co, 1}));
    int64_t sh[NT_MAXDIM];
    for (int i = 0; i < nt_rank(w); i++) sh[i] = nt_dim(w, i);
    return nt_reshape(y, nt_rank(w), sh);
}

nt nt_attention(nt q, nt k, nt v, nt mask)
{
    if (nwc_attn_fused(q, v)) return nwc_attention(q, k, v, mask, 0, 0);
    nt s = nt_muls(nt_matmul(q, nt_transpose(k, -1, -2)), 1.0 / sqrt((double)nt_dim(q, -1)));
    if (mask) s = nt_add(s, mask);
    return nt_matmul(nt_softmax(s, -1), v);
}

/* 2:4 structured sparsity (SR-STE): of each 4 consecutive entries along axis, the 2 largest |w| kept (ties to the lower
   index), the rest zero; the mask is recomputed from w at every step, and the gradient passes to w dense (straight through) */
nt nt_sparse24(nt w, int axis)
{
    const int r = nt_rank(w), a = axis < 0 ? axis + r : axis;
    if (a < 0 || a >= r || nt_dim(w, a) % 4) nwc_fail("nt_sparse24: axis %d of a rank %d tensor (want a multiple of 4)", axis, r);
    int64_t pre = 1, post = 1, sh[NT_MAXDIM];
    for (int i = 0; i < r; i++) sh[i] = nt_dim(w, i), pre *= i < a ? sh[i] : 1, post *= i > a ? sh[i] : 1;
    const int64_t G = sh[a] / 4;
    nt m = nt_abs(w);
    nt ai = nt_reshape(m, 5, (int64_t[]){pre, G, 4, 1, post}), aj = nt_reshape(m, 5, (int64_t[]){pre, G, 1, 4, post});
    nt ii = nt_reshape(nt_arange(4), 5, (int64_t[]){1, 1, 4, 1, 1}), jj = nt_reshape(nt_arange(4), 5, (int64_t[]){1, 1, 1, 4, 1});
    /* j beats i: |w_j| > |w_i|, or equal and j < i; i is kept when fewer than 2 beat it */
    nt beats = nt_add(nt_cast(nt_gt(aj, ai), NT_F32), nt_mul(nt_cast(nt_eq(aj, ai), NT_F32), nt_cast(nt_lt(jj, ii), NT_F32)));
    nt keep = nt_cast(nt_lt(nt_sum(beats, 1u << 3, 0), nt_const(1.5)), NT_F32);
    nt_node *y = nt_mul(w, nt_reshape(keep, r, sh));
    y->a[0] = NWC_MUL_STE, y->a[1] = a + 1;
    return y;
}

/* pair-wise 4:8 (the e2m1 sparse mma's pattern, kind::mxf4): of each 8 consecutive entries along axis, the 2 pairs (2i, 2i + 1)
   of the largest |w_2i| + |w_2i+1| kept (ties to the lower pair); SR-STE as nt_sparse24 */
nt nt_sparse48p(nt w, int axis)
{
    const int r = nt_rank(w), a = axis < 0 ? axis + r : axis;
    if (a < 0 || a >= r || nt_dim(w, a) % 8) nwc_fail("nt_sparse48p: axis %d of a rank %d tensor (want a multiple of 8)", axis, r);
    int64_t pre = 1, post = 1, sh[NT_MAXDIM];
    for (int i = 0; i < r; i++) sh[i] = nt_dim(w, i), pre *= i < a ? sh[i] : 1, post *= i > a ? sh[i] : 1;
    const int64_t G = sh[a] / 8;
    nt m = nt_sum(nt_reshape(nt_abs(w), 5, (int64_t[]){pre, G, 4, 2, post}), 1u << 3, 0);   /* [pre][G][4][post] */
    nt ai = nt_reshape(m, 5, (int64_t[]){pre, G, 4, 1, post}), aj = nt_reshape(m, 5, (int64_t[]){pre, G, 1, 4, post});
    nt ii = nt_reshape(nt_arange(4), 5, (int64_t[]){1, 1, 4, 1, 1}), jj = nt_reshape(nt_arange(4), 5, (int64_t[]){1, 1, 1, 4, 1});
    nt beats = nt_add(nt_cast(nt_gt(aj, ai), NT_F32), nt_mul(nt_cast(nt_eq(aj, ai), NT_F32), nt_cast(nt_lt(jj, ii), NT_F32)));
    nt keep = nt_cast(nt_lt(nt_sum(beats, 1u << 3, 0), nt_const(1.5)), NT_F32);   /* [pre][G][4][post] */
    keep = nt_expand(nt_reshape(keep, 5, (int64_t[]){pre, G, 4, 1, post}), 5, (int64_t[]){pre, G, 4, 2, post});
    nt_node *y = nt_mul(w, nt_reshape(keep, r, sh));
    y->a[0] = NWC_MUL_STE, y->a[1] = a + 1, y->a[2] = NWC_SP_PAIR;
    return y;
}

/* transposable 2:4 (w [Co][Ci][...]): of each 4 x 4 block of (output, input) channels at a tap, the 2:4 pattern along both
   axes (2 kept in each row and each column: 90 of them) of the largest sum of |w| kept, so the data gradient's weights, the
   transpose, are 2:4 along its input channels as well ("transposable N:M"). One reduction kernel: per block and pattern p
   the score S (the 16 |w| times the pattern's 0 / 1 column of the table, in a fixed order: the kept 8 summed exactly the
   same way on every backend), its key floor(2^16 S / (the block's sum)) 128 + 127 - p (an integer below 2^24: exact),
   their maximum: the best pattern (scores within 2^-16 of the block's sum of each other count as ties: the first). The mask
   a gather from the table at (pattern, element). SR-STE as nt_sparse24 */
nt nt_sparse24t(nt w)
{
    const int r = nt_rank(w);
    if (r < 2 || nt_dim(w, 0) % 4 || nt_dim(w, 1) % 4) nwc_fail("nt_sparse24t: want a rank >= 2 tensor with axes 0 and 1 multiples of 4");
    int64_t T = 1, sh[NT_MAXDIM];
    for (int i = 0; i < r; i++) sh[i] = nt_dim(w, i), T *= i > 1 ? sh[i] : 1;
    const int64_t G0 = sh[0] / 4, G1 = sh[1] / 4;
    static float tab[90 * 16], tabt[16 * 90];   /* tab[16 p + 4 i + j]: element (i: output channel, j: input) of pattern p; tabt its transpose */
    static int np;
    if (!np) {
        static const int pr[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
        for (int c = 0; c < 6 * 6 * 6 * 6; c++) {   /* each row one of the 6 pairs; columns twice each */
            int cnt[4] = {0}, k[4];
            for (int i = 0, x = c; i < 4; i++, x /= 6) k[i] = x % 6, cnt[pr[k[i]][0]]++, cnt[pr[k[i]][1]]++;
            if (cnt[0] != 2 || cnt[1] != 2 || cnt[2] != 2 || cnt[3] != 2) continue;
            for (int i = 0; i < 4; i++) tab[16 * np + 4 * i + pr[k[i]][0]] = tab[16 * np + 4 * i + pr[k[i]][1]] = 1;
            np++;
        }
        if (np != 90) nwc_fail("nt_sparse24t: %d patterns", np);
        for (int q = 0; q < 90; q++)
            for (int e = 0; e < 16; e++) tabt[e * 90 + q] = tab[16 * q + e];
    }
    nt m = nt_reshape(nt_abs(w), 5, (int64_t[]){G0, 4, G1, 4, T}), TB = nt_input(NT_F32, 2, (int64_t[]){16, 90}, tabt), S = nullptr, tot = nullptr;
    for (int e = 0; e < 16; e++) {
        const int i = e / 4, j = e % 4;
        nt a = nt_reshape(nt_slice(m, (int64_t[]){0, i, 0, j, 0}, (int64_t[]){G0, i + 1, G1, j + 1, T}), 4, (int64_t[]){G0, G1, T, 1});
        nt t = nt_mul(a, nt_reshape(nt_slice(TB, (int64_t[]){e, 0}, (int64_t[]){e + 1, 90}), 4, (int64_t[]){1, 1, 1, 90}));
        S = S ? nt_add(S, t) : t, tot = tot ? nt_add(tot, a) : a;
    }
    nt p = nt_reshape(nt_cast(nt_arange(90), NT_F32), 4, (int64_t[]){1, 1, 1, 90});
    nt key = nt_sub(nt_muls(nt_floor(nt_muls(nt_div(S, nt_max(tot, nt_const(1e-30))), 65536)), 128), nt_adds(p, -127));
    nt K = nt_amax(key, 1u << 3, 1);   /* [G0][G1][T][1] */
    nt idx = nt_sub(nt_const(127), nt_sub(K, nt_muls(nt_floor(nt_muls(K, 1.0 / 128)), 128)));
    nt e = nt_reshape(nt_arange(16), 5, (int64_t[]){1, 4, 1, 4, 1});
    nt gi = nt_add(nt_cast(nt_muls(nt_reshape(idx, 5, (int64_t[]){G0, 1, G1, 1, T}), 16), NT_I32), e);
    nt mk = nt_gather(nt_input(NT_F32, 1, (int64_t[]){90 * 16}, tab), gi);
    nt_node *y = nt_mul(w, nt_reshape(mk, r, sh));
    y->a[0] = NWC_MUL_STE, y->a[1] = 2, y->a[2] = NWC_SP_T;
    return y;
}
