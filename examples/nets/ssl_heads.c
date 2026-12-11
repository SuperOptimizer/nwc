/* 14. ultra SSL heads (ultra src/ssl_head*.c, docs/SSL.md; not the backbone): the dense head on level-3 cells (128 -> 2048 ->
   2048 -> 256 GELU MLP, L2 norm, weight-normed prototypes 256 -> 8192) and the global head on the mean-pooled bottleneck
   (192 -> 2048 -> 2048 -> 256, prototypes 4096), trained by cross-entropy against an EMA teacher's (0.994) sharpened softmax.
   Input: the level-3 features [1][128][c^3] (the backbone's output, random here) and the bottleneck [1][192][(c/4)^3].
   Real: 64^3 cells at a 512^3 window (262144 rows); 32^3 cells here (patch = cells a side). */
#define NET_NAME "ssl_heads"
#include "net.h"
static nt ident(nt y, nt x) { (void)x; return y; }
static net_cfg net_main(void)
{
    const int64_t P = patch(32);
    return (net_cfg){5, {1, 128, P, P, P}, 3, "64^3 cells (512^3 window)", 1e-4, ident};
}
/* what inference reads back of the dense logits [S][8192]: per cell its prototype assignment (the argmax, the lowest index
   of the maximum) and that prototype's softmax probability - what ultra's SSL watch reads of the teacher (argmax
   agreement, usage entropy; docs/SSL.md); the heads are not used at inference otherwise (ultra feat taps the backbone).
   [S][2]: 2 floats a cell instead of 8192, so the step downloads 2 MB, not 8.6 GB, at 64^3 cells (PCIe-bound: 300 of a
   337 ms step). NET_SSL_LOGITS=1: the whole logits, as before (the reference's view) */
static nt assign(nt d)
{
    const int64_t K = nt_dim(d, 1);
    nt m = nt_amax(d, 2u, 1);                                     /* [S][1] */
    nt p = nt_recip(nt_sum(nt_exp(nt_sub(d, m)), 2u, 1));   /* [S][1]: the max's probability (m reused: one pass less than logsumexp) */
    nt ix = nt_cast(nt_arange(K), NT_F32);                       /* [K] */
    nt big = nt_const((double)K);
    nt a = nt_neg(nt_amax(nt_neg(nt_where(nt_ge(d, m), ix, big)), 2u, 1));   /* [S][1]: the lowest index at the max */
    return nt_concat(2, (nt[]){a, p}, 1);
}
static int full_logits(void) { const char *e = getenv("NET_SSL_LOGITS"); return e && strcmp(e, "0"); }
static nt heads_out(nt x, int train);
static nt heads(nt x) { return heads_out(x, 1); }
static nt heads_out(nt x, int train)   /* -> dense logits [S][8192] (inference: assign's [S][2]), global logits [1][4096], packed as a pair through out */
{
    nt t = nt_reshape(tokens(x), 2, (int64_t[]){-1, 128});
    nt d = dino_head(t, 8192);
    if (!train && !full_logits()) d = assign(d);
    const int64_t c = nt_dim(x, 2) / 4;
    /* the bottleneck: the 4^3-pooled features through a fixed 128 -> 192 map stand in for it */
    nt b = nt_avg_pool(x, (int[]){4, 4, 4}, nullptr, nullptr);
    nt m = nt_mean(nt_reshape(tokens(b), 2, (int64_t[]){c * c * c, 128}), 1, 1);
    const int fz = NP.frozen;
    NP.frozen = 1;
    m = lin(m, 192, 0);
    NP.frozen = fz;
    nt g = dino_head(m, 4096);
    return nt_concat(2, (nt[]){nt_reshape(d, 2, (int64_t[]){1, -1}), nt_reshape(g, 2, (int64_t[]){1, -1})}, 1);
}
static nt net_forward(nt x, int train)
{
    const int64_t S = nt_numel(x) / 128;
    const int s0 = NP.k;
    nt sv = heads_out(x, train);
    if (!train) return sv;
    const int s1 = NP.k;
    NP.frozen = 1;
    nt tv = heads(x);
    NP.frozen = 0;
    nt_ema(s1 - s0, NP.p + s0, NP.p + s1, 0.994);
    nt sd = nt_reshape(nt_slice(sv, (int64_t[]){0, 0}, (int64_t[]){1, S * 8192}), 2, (int64_t[]){S, 8192});
    nt td = nt_reshape(nt_slice(tv, (int64_t[]){0, 0}, (int64_t[]){1, S * 8192}), 2, (int64_t[]){S, 8192});
    nt sg = nt_slice(sv, (int64_t[]){0, S * 8192}, (int64_t[]){1, S * 8192 + 4096});
    nt tg = nt_slice(tv, (int64_t[]){0, S * 8192}, (int64_t[]){1, S * 8192 + 4096});
    return nt_add(dino_ce(sd, td), dino_ce(sg, tg));
}
