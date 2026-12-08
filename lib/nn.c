/* Layers and losses, composed from nt_* primitives (fusion makes them single kernels). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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

nt nt_group_norm(nt x, int groups, nt g, nt b, double eps)
{
    const int r = nt_rank(x);
    const int64_t N = nt_dim(x, 0), C = nt_dim(x, 1);
    if (r < 2 || C % groups) nwc_fail("nt_group_norm: %lld channels in %d groups", (long long)C, groups);
    x = nwc_act_store_out(x);   /* NWC_ACT: a conv's output stored by its epilogue, the norm applied where it is read */
    /* the variance as the mean of (x - mean)^2, not E[x^2] - E[x]^2, which cancels when |mean| >> std. A direct conv producing x
       gets both sums from its epilogue (lower.c find_stats: the second about a shift it picks, finished with the mean) */
    nt v = nt_reshape(x, 3, (int64_t[]){N, groups, -1});
    nt c = nt_sub(v, nt_mean(v, 4, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 4, 1), eps)));
    int64_t sh[NT_MAXDIM], cs[NT_MAXDIM];
    for (int i = 0; i < r; i++) sh[i] = nt_dim(x, i), cs[i] = i == 1 ? C : 1;
    y = nt_reshape(y, r, sh);
    if (g) y = nt_mul(y, nt_reshape(g, r, cs));
    if (b) y = nt_add(y, nt_reshape(b, r, cs));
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
