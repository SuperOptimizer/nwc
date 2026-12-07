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

nt nt_attention(nt q, nt k, nt v, nt mask)
{
    nt s = nt_muls(nt_matmul(q, nt_transpose(k, -1, -2)), 1.0 / sqrt((double)nt_dim(q, -1)));
    if (mask) s = nt_add(s, mask);
    return nt_matmul(nt_softmax(s, -1), v);
}
