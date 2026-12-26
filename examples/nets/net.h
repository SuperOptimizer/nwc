/* Shared harness and building blocks of the Vesuvius net ports (examples/nets/<name>.c, docs/nets.md).
   A net file defines NET_NAME, a net_cfg net_main(void) describing its run, and net_forward() building the forward graph
   from the input; this header supplies main: build/examples/nets/<name> [train|infer] [steps] [patch] (or volume: below)
   prints one line "net <name> <mode> ... step_ms <min> <median>" after `warm` untimed steps (compile, tune, search).
   Parameters are created in build order on the first step and returned in the same order after, so a forward is
   written once, inline, and called every step. Data is random (a pure function of the step). */
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nt.h"
#include "nt_net.h"

typedef struct {
    int rank;            /* the input's rank: 5 (N C D H W) or 4 (N C H W) */
    int64_t in[5];       /* input shape at the run patch */
    int loss;            /* 0 BCE, 1 MSE, 2 CE over out_c classes, 3 custom (net_loss) */
    const char *real;    /* the patch the net trains / infers at for real (docs/nets.md) */
    double lr;
    nt (*lossfn)(nt y, nt x);   /* loss 3 */
} net_cfg;

/* ---- parameters ---- */
static struct {
    nt *p;
    int n, cap, k;
    nt *tr;
    int ntr;
    int frozen;       /* params made while set are not trained */
    uint64_t seed;
    int64_t count;
    const char *name;   /* the next parameter's name (a checkpoint's: NET_PT), else p<n> */
} NP;
enum { I_ZERO, I_ONE, I_HE, I_NORM };
static nt par(int rank, const int64_t *sh, int init, double a)
{
    if (NP.k < NP.n) {
        nt p = NP.p[NP.k++];
        for (int i = 0; i < rank; i++)
            if (nt_dim(p, i) != sh[i]) { fprintf(stderr, "par %d: shape changed\n", NP.k - 1); exit(1); }
        return p;
    }
    char name[96];
    if (NP.name) snprintf(name, sizeof name, "%s", NP.name);
    else snprintf(name, sizeof name, "p%d", NP.n);
    NP.name = nullptr;
    nt p = nt_param(name, rank, sh);
    int64_t n = 1;
    for (int i = 0; i < rank; i++) n *= sh[i];
    NP.count += n;
    if (init == I_ONE) nt_init_uniform(p, 1, 1, 0);
    else if (init == I_HE) nt_init_he(p, (int64_t)a, ++NP.seed);
    else if (init == I_NORM) nt_init_normal(p, a, ++NP.seed);
    if (NP.n == NP.cap) NP.p = realloc(NP.p, (size_t)(NP.cap = NP.cap ? 2 * NP.cap : 256) * sizeof *NP.p),
                        NP.tr = realloc(NP.tr, (size_t)NP.cap * sizeof *NP.tr);
    NP.p[NP.n++] = p, NP.k++;
    if (!NP.frozen) NP.tr[NP.ntr++] = p;
    return p;
}
static nt par1(int64_t n, int init) { return par(1, (int64_t[]){n}, init, 0); }

/* ---- shapes ---- */
static int nsp(nt x) { return nt_rank(x) - 2; }
static nt chan(nt v, nt x)   /* [C] -> [1][C][1..] broadcastable on x */
{
    int64_t s[NT_MAXDIM];
    for (int i = 0; i < nt_rank(x); i++) s[i] = i == 1 ? nt_dim(x, 1) : 1;
    return nt_reshape(v, nt_rank(x), s);
}
static nt bias(nt x) { return nt_add(x, chan(par1(nt_dim(x, 1), I_ZERO), x)); }

/* ---- convolutions ---- */
/* NET_SP24=s|t|p: conv weights [Co][Ci][k..] with more than 16 input channels (Ci a multiple of 8, Co of 4) 2:4 sparse along Ci
   (nt_sparse24: the forward on the sparse mma), transposable 2:4 (nt_sparse24t: the data gradient too), or pair-wise 4:8
   (nt_sparse48p: the e2m1 forward under NWC_ACT=mx4); SR-STE, the mask recomputed every step */
static nt net_sp(nt w)
{
    const char *e = getenv("NET_SP24");
    if (!e || !e[0] || nt_rank(w) < 3 || nt_dim(w, 1) <= 16 || nt_dim(w, 1) % 8 || nt_dim(w, 0) % 4) return w;
    return e[0] == 't' ? nt_sparse24t(w) : e[0] == 'p' ? nt_sparse48p(w, 1) : nt_sparse24(w, 1);
}
/* general: k, s, p per spatial axis (p null: (k - 1) / 2 for odd k, else (k - s) / 2), groups */
static nt convg(nt x, int64_t co, const int *k, const int *s, const int *p, int groups, int b)
{
    const int nd = nsp(x);
    int64_t ws[NT_MAXDIM] = {co, nt_dim(x, 1) / groups}, fan = nt_dim(x, 1) / groups;
    int pp[3], one[3] = {1, 1, 1};
    if (!s) s = one;
    for (int i = 0; i < nd; i++) ws[2 + i] = k[i], fan *= k[i], pp[i] = p ? p[i] : k[i] % 2 ? (k[i] - 1) / 2 : (k[i] - s[i]) / 2;
    nt w = par(2 + nd, ws, I_HE, (double)fan);
    nt y = nt_conv(x, groups == 1 ? net_sp(w) : w, s, pp, nullptr, groups);
    return b ? bias(y) : y;
}
static nt conv(nt x, int64_t co, int k, int s, int b)
{
    const int kk[3] = {k, k, k}, ss[3] = {s, s, s};
    return convg(x, co, kk, ss, nullptr, 1, b);
}
/* ConvTranspose k = s = 2: a 1^3 conv to co 2^nd channels, then voxel shuffle */
static nt convT2(nt x, int64_t co, int b)
{
    const int nd = nsp(x), r[3] = {2, 2, 2};
    nt y = nt_pixel_shuffle(conv(x, co << nd, 1, 1, 0), r);
    return b ? bias(y) : y;
}

/* ---- norms and activations ---- */
static nt gnorm(nt x, int groups) { return nt_group_norm(x, groups, par1(nt_dim(x, 1), I_ONE), par1(nt_dim(x, 1), I_ZERO), 1e-5); }
static nt inorm(nt x) { return gnorm(x, (int)nt_dim(x, 1)); }
static nt gn8(nt x) { return gnorm(x, nt_dim(x, 1) < 8 ? (int)nt_dim(x, 1) : 8); }
static nt cln(nt x)   /* LayerNorm over the channel axis of [N][C][...] */
{
    nt c = nt_sub(x, nt_mean(x, 2, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 2, 1), 1e-6)));
    return nt_add(nt_mul(y, chan(par1(nt_dim(x, 1), I_ONE), x)), chan(par1(nt_dim(x, 1), I_ZERO), x));
}
static nt ln(nt x) { return nt_layer_norm(x, par1(nt_dim(x, -1), I_ONE), par1(nt_dim(x, -1), I_ZERO), 1e-6); }
static nt lrelu(nt x) { return nt_max(x, nt_muls(x, 0.01)); }
static nt softplus(nt x) { return nt_add(nt_relu(x), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(x))), 1))); }

/* ---- dense ---- */
static nt lin(nt x, int64_t out, int b)
{
    const int64_t in = nt_dim(x, -1);
    nt y = nt_matmul(x, par(2, (int64_t[]){in, out}, I_NORM, 1 / sqrt((double)in)));
    return b ? nt_add(y, par1(out, I_ZERO)) : y;
}
static nt tokens(nt x)   /* [N][C][s...] -> [N][S][C] */
{
    const int64_t N = nt_dim(x, 0), C = nt_dim(x, 1);
    return nt_transpose(nt_reshape(x, 3, (int64_t[]){N, C, -1}), 1, 2);
}
static nt untokens(nt t, nt like)   /* [N][S][C] -> [N][C][s... of like] */
{
    int64_t s[NT_MAXDIM];
    for (int i = 0; i < nt_rank(like); i++) s[i] = i == 1 ? nt_dim(t, 2) : nt_dim(like, i);
    return nt_reshape(nt_transpose(t, 1, 2), nt_rank(like), s);
}
static nt slice_last(nt x, int64_t lo, int64_t hi)
{
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    for (int i = 0; i < nt_rank(x); i++) b[i] = nt_dim(x, i);
    a[nt_rank(x) - 1] = lo, b[nt_rank(x) - 1] = hi;
    return nt_slice(x, a, b);
}
static nt heads_of(nt x, int h)   /* [B][S][C] -> [B][h][S][C/h] */
{
    return nt_permute(nt_reshape(x, 4, (int64_t[]){nt_dim(x, 0), nt_dim(x, 1), h, nt_dim(x, 2) / h}), (int[]){0, 2, 1, 3});
}
static nt merge_heads(nt x)
{
    return nt_reshape(nt_permute(x, (int[]){0, 2, 1, 3}), 3, (int64_t[]){nt_dim(x, 0), nt_dim(x, 2), nt_dim(x, 1) * nt_dim(x, 3)});
}

/* a pre-LN transformer block on [B][S][C]: MHA (qkv bias, optional QK-norm, optional axial RoPE on pos [S][3], optional
   additive bias [h][S][S]), MLP (SwiGLU of hidden f, else GELU), optional layer scale */
typedef struct { int heads; int64_t mlp; int swiglu, qknorm, lscale; const float *pos; nt abias; int64_t inner; } vit_opt;   /* inner: attention width (0: C) */
static nt vit_block(nt x, const vit_opt *o)
{
    const int64_t B = nt_dim(x, 0), S = nt_dim(x, 1), C = nt_dim(x, 2), I = o->inner ? o->inner : C, hd = I / o->heads;
    nt qkv = lin(ln(x), 3 * I, 1);
    nt q = slice_last(qkv, 0, I), k = slice_last(qkv, I, 2 * I), v = slice_last(qkv, 2 * I, 3 * I);
    if (o->qknorm) q = nt_qk_norm(q, o->heads, par1(I, I_ONE)), k = nt_qk_norm(k, o->heads, par1(I, I_ONE));
    if (o->pos) {
        q = nt_reshape(nt_rope3(nt_reshape(q, 4, (int64_t[]){B, S, o->heads, hd}), o->pos, 10000), 3, (int64_t[]){B, S, I});
        k = nt_reshape(nt_rope3(nt_reshape(k, 4, (int64_t[]){B, S, o->heads, hd}), o->pos, 10000), 3, (int64_t[]){B, S, I});
    }
    nt a = merge_heads(nt_attention(heads_of(q, o->heads), heads_of(k, o->heads), heads_of(v, o->heads), o->abias));
    a = lin(a, C, 1);
    if (o->lscale) a = nt_mul(a, par1(C, I_ONE));
    x = nt_add(x, a);
    nt h = o->swiglu ? lin(nt_swiglu(lin(ln(x), 2 * o->mlp, 1)), C, 1) : lin(nt_gelu(lin(ln(x), o->mlp, 1)), C, 1);
    if (o->lscale) h = nt_mul(h, par1(C, I_ONE));
    return nt_add(x, h);
}
/* nreg learned tokens (CLS, registers) before the tokens of t [B][S][C] */
static nt prepend(nt t, int nreg)
{
    const int64_t B = nt_dim(t, 0), C = nt_dim(t, 2);
    nt r = nt_expand(par(3, (int64_t[]){1, nreg, C}, I_NORM, 0.02), 3, (int64_t[]){B, nreg, C});
    return nt_concat(2, (nt[]){r, t}, 1);
}
/* the tokens of t after the first n */
static nt drop_first(nt t, int n)
{
    return nt_slice(t, (int64_t[]){0, n, 0}, (int64_t[]){nt_dim(t, 0), nt_dim(t, 1), nt_dim(t, 2)});
}
/* axial RoPE positions of nreg tokens then a D H W grid, kept for the process */
static const float *grid_pos(int nreg, int64_t D, int64_t H, int64_t W)
{
    float *p = malloc(sizeof(float) * 3 * (size_t)(nreg + D * H * W));
    nt_grid_pos(p, nreg, (int)D, (int)H, (int)W);
    return p;
}
/* L2 normalisation over the last axis */
static nt l2n(nt x) { return nt_mul(x, nt_rsqrt(nt_adds(nt_sum(nt_square(x), 1u << (nt_rank(x) - 1), 1), 1e-12))); }
/* DINO / iBOT head: MLP in -> 2048 -> 2048 -> 256 (GELU), L2 norm, weight-normed prototypes 256 -> K */
static nt dino_head(nt x, int64_t K)
{
    nt h = l2n(lin(nt_gelu(lin(nt_gelu(lin(x, 2048, 1)), 2048, 1)), 256, 1));
    nt w = par(2, (int64_t[]){256, K}, I_NORM, 0.06);
    w = nt_mul(w, nt_rsqrt(nt_sum(nt_square(w), 1, 1)));
    return nt_matmul(h, w);
}
/* cross-entropy of student logits s against the teacher's sharpened softmax (temperatures .1 / .04), mean over rows */
static nt dino_ce(nt s, nt t)
{
    nt tp = nt_softmax(nt_muls(t, 25), -1);
    return nt_neg(nt_mean_all(nt_sum(nt_mul(tp, nt_log_softmax(nt_muls(s, 10), -1)), 1u << (nt_rank(s) - 1), 0)));
}

/* ---- U-Net building blocks ---- */
/* nnU-Net BasicBlockD: conv3(s) IN LReLU, conv3 IN, + skip (AvgPool(s), 1^3 conv + IN if the shape changes), LReLU;
   scse > 0: a concurrent spatial / channel squeeze-excitation gate (channel reduction scse) on the residual branch */
static nt scse_gate(nt x, int r)
{
    const int nd = nsp(x);
    const int64_t C = nt_dim(x, 1);
    unsigned sp = 0;
    for (int i = 0; i < nd; i++) sp |= 1u << (2 + i);
    nt z = nt_mean(x, sp, 1);   /* [N][C][1..] */
    nt c = nt_sigmoid(conv(nt_relu(conv(z, C / r > 1 ? C / r : 1, 1, 1, 1)), C, 1, 1, 1));
    nt s = nt_sigmoid(conv(x, 1, 1, 1, 1));
    return nt_add(nt_mul(x, c), nt_mul(x, s));
}
static nt block_d(nt x, int64_t co, int s, int scse)
{
    nt h = lrelu(inorm(conv(x, co, 3, s, 1)));
    h = inorm(conv(h, co, 3, 1, 1));
    if (scse) h = scse_gate(h, scse);
    nt sk = x;
    if (s > 1) {
        const int k[3] = {s, s, s};
        sk = nt_avg_pool(sk, k, nullptr, nullptr);
    }
    if (s > 1 || co != nt_dim(x, 1)) sk = inorm(conv(sk, co, 1, 1, 0));
    return lrelu(nt_add(h, sk));
}
static nt cbl(nt x, int64_t co) { return lrelu(inorm(conv(x, co, 3, 1, 1))); }   /* conv IN LReLU */

/* nnU-Net ResidualEncoderUNet: stem conv3 IN LReLU to w[0] (stem 0: none, the first block reads the input); stage i has
   blocks[i] BasicBlockD at w[i], the first strided 2 for i > 0; decoder per stage convT2 -> concat skip -> dconv x
   (conv3 IN LReLU); 1^3 head to out */
static nt resenc_unet(nt x, int ns, const int *w, const int *blocks, int stem, int dconv, int out, const int *scse)
{
    nt skip[8];
    nt h = stem ? cbl(x, w[0]) : x;
    for (int i = 0; i < ns; i++) {
        for (int b = 0; b < blocks[i]; b++) h = block_d(h, w[i], b == 0 && i > 0 ? 2 : 1, scse ? scse[i] : 0);
        skip[i] = h;
    }
    for (int i = ns - 2; i >= 0; i--) {
        h = convT2(h, w[i], 1);
        h = nt_concat(2, (nt[]){h, skip[i]}, 1);
        for (int c = 0; c < dconv; c++) h = cbl(h, w[i]);
    }
    return conv(h, out, 1, 1, 1);
}

/* ufsm GN U-Net (src/unet.c): per level conv3 GN SiLU x 2 (GroupNorm(8)), stride-2 conv3 GN SiLU down, trilinear 2x up +
   concat + 2 convs (decoder widths dw, null: w), 1^3 head. bott: hook run on the bottleneck (transformer), may be null */
static nt gn_unet(nt x, int L, const int *w, const int *dw, int out, nt (*bott)(nt))
{
    nt skip[8];
    nt h = x;
    for (int i = 0; i < L; i++) {
        if (i > 0) h = nt_silu(gn8(conv(h, w[i], 3, 2, 1)));
        h = nt_silu(gn8(conv(h, w[i], 3, 1, 1)));
        h = nt_silu(gn8(conv(h, w[i], 3, 1, 1)));
        skip[i] = h;
    }
    if (bott) h = bott(h);
    for (int i = L - 2; i >= 0; i--) {
        int64_t sz[3];
        for (int d = 0; d < nsp(h); d++) sz[d] = nt_dim(skip[i], 2 + d);
        h = nt_concat(2, (nt[]){nt_upsample_linear(h, sz, 0), skip[i]}, 1);
        h = nt_silu(gn8(conv(h, dw ? dw[i] : w[i], 3, 1, 1)));
        h = nt_silu(gn8(conv(h, dw ? dw[i] : w[i], 3, 1, 1)));
    }
    return conv(h, out, 1, 1, 1);
}

/* ufsm's GN U-Net as its checkpoints hold it (ufsm src/unet.c unet_create, cfg down_norm 0, no extras): level i two conv3 + GN +
   SiLU (enc[i].c1 from the level above's width), between levels a stride-2 conv3 of w[i] channels without norm or activation
   (down[i]), the decoder levels L-2 .. 0 trilinear 2x up (align_corners false) of the coarser output, then the skip, two conv3 + GN
   + SiLU, a 1^3 head to cout. Its parameters (NP's indices) noted in the checkpoint's order: per encoder level c1 w b, n1 gamma
   beta, c2 w b, n2 gamma beta; the downs' w b; the decoder levels L-2 .. 0 as the encoder's; the head's w b */
static struct { int ix[512], n, L, cout; const int *w; } UF;
static int uf_mark(void) { return NP.n; }   /* (the first build: the next parameter's index) */
static nt uf_cbs(nt h, int64_t co, int *at)   /* conv3 + GN + SiLU, its 4 parameters' indices into at */
{
    const int a = uf_mark();
    nt c = conv(h, co, 3, 1, 1);
    const int b = uf_mark();
    nt y = nt_silu(gn8(c));
    at[0] = a, at[1] = a + 1, at[2] = b, at[3] = b + 1;
    return y;
}
static nt ufsm_unet(nt x, int L, const int *w, int cout)
{
    nt skip[8], h = x;
    int enc[8][8], dn[8][2], dec[8][8], hd[2];
    for (int i = 0; i < L; i++) {
        if (i > 0) dn[i - 1][0] = uf_mark(), dn[i - 1][1] = dn[i - 1][0] + 1, h = conv(h, w[i - 1], 3, 2, 1);
        h = uf_cbs(h, w[i], enc[i]);
        h = uf_cbs(h, w[i], enc[i] + 4);
        skip[i] = h;
    }
    for (int i = L - 2; i >= 0; i--) {
        int64_t sz[3];
        for (int d = 0; d < nsp(h); d++) sz[d] = nt_dim(skip[i], 2 + d);
        h = nt_concat(2, (nt[]){nt_upsample_linear(h, sz, 0), skip[i]}, 1);
        h = uf_cbs(h, w[i], dec[i]);
        h = uf_cbs(h, w[i], dec[i] + 4);
    }
    hd[0] = uf_mark(), hd[1] = hd[0] + 1;
    nt y = conv(h, cout, 1, 1, 1);
    if (!UF.n) {   /* (the first build) */
        for (int i = 0; i < L; i++) for (int k = 0; k < 8; k++) UF.ix[UF.n++] = enc[i][k];
        for (int i = 0; i < L - 1; i++) for (int k = 0; k < 2; k++) UF.ix[UF.n++] = dn[i][k];
        for (int i = L - 2; i >= 0; i--) for (int k = 0; k < 8; k++) UF.ix[UF.n++] = dec[i][k];
        UF.ix[UF.n++] = hd[0], UF.ix[UF.n++] = hd[1];
        UF.L = L, UF.w = w, UF.cout = cout;
    }
    return y;
}
/* NET_CKPT=file.ckpt: a ufsm checkpoint ("UFSM", a JSON header line, then float32 params, ema, adam m, v) into a ufsm_unet net's
   parameters (NET_CKPT_EMA=1: the EMA weights); its nlev, widths, cin, cout must be the net's. 0, else a message and -1 */
static int ufsm_load(const char *path)
{
    if (!UF.n) return fprintf(stderr, "net %s: NET_CKPT: not a ufsm U-Net\n", NET_NAME), -1;
    FILE *f = fopen(path, "rb");
    char mg[4], *hl = nullptr;
    size_t cap = 0;
    if (!f || fread(mg, 1, 4, f) != 4 || memcmp(mg, "UFSM", 4) || getline(&hl, &cap, f) <= 0) {
        if (f) fclose(f);
        free(hl);
        return fprintf(stderr, "net %s: %s: not a ufsm checkpoint\n", NET_NAME, path), -1;
    }
    const char *q = strstr(hl, "\"nlev\":"), *wq = strstr(hl, "\"widths\":["), *cq = strstr(hl, "\"cout\":"), *dq = strstr(hl, "\"down_norm\":");
    long long npar = 0;
    const char *nq = strstr(hl, "\"nparams\":");
    int bad = !q || atoi(q + 7) != UF.L || !wq || !cq || atoi(cq + 7) != UF.cout || (dq && atoi(dq + 12)) || !nq;
    if (nq) npar = atoll(nq + 10);
    if (!bad) {   /* "widths":[a,b,...] */
        const char *wp = wq + 10;
        char *e;
        for (int i = 0; !bad && i < UF.L; i++, wp = e + 1) bad |= strtol(wp, &e, 10) != UF.w[i] || *e != (i == UF.L - 1 ? ']' : ',');
    }
    int64_t tot = 0;
    for (int i = 0; i < UF.n; i++) tot += nt_numel(NP.p[UF.ix[i]]);
    if (bad || tot != npar) {
        fprintf(stderr, "net %s: %s: another net (%lld parameters against the net's %lld; nlev, widths, cout, down_norm 0 checked): %.200s\n", NET_NAME, path, npar,
                (long long)tot, hl);
        fclose(f), free(hl);
        return -1;
    }
    const int ema = getenv("NET_CKPT_EMA") && atoi(getenv("NET_CKPT_EMA"));
    if (ema && fseek(f, (long)(npar * 4), SEEK_CUR)) bad = 1;
    for (int i = 0; !bad && i < UF.n; i++) {
        nt p = NP.p[UF.ix[i]];
        const int64_t n = nt_numel(p);
        float *v = malloc((size_t)n * sizeof *v);
        bad |= fread(v, sizeof *v, (size_t)n, f) != (size_t)n;
        if (!bad) nt_param_set(p, v);
        free(v);
    }
    fclose(f), free(hl);
    if (bad) return fprintf(stderr, "net %s: %s: short\n", NET_NAME, path), -1;
    fprintf(stderr, "net %s: %s: %lld parameters (%s)\n", NET_NAME, path, npar, ema ? "ema" : "model");
    return 0;
}

/* NET_PT=file.pt: a PyTorch checkpoint's state dict (its top-level NET_PT_KEY, default the net's NET_PT_DICT, else the top
   level) into the parameters of the same names (a net names them: NP.name before par); every parameter must be filled.
   0, else a message and -1 */
#ifndef NET_PT_DICT
#define NET_PT_DICT nullptr
#endif
static int net_pt(void)
{
    const char *f = getenv("NET_PT"), *k = getenv("NET_PT_KEY") ? getenv("NET_PT_KEY") : NET_PT_DICT;
    if (!f || !*f) return 0;
    const int n = nt_load_pt(f, k, nullptr);
    if (n < 0) return fprintf(stderr, "net %s: NET_PT %s: not a torch checkpoint\n", NET_NAME, f), -1;
    for (int i = 0; i < NP.n; i++)
        if (!nt_pt_loaded(NP.p[i])) return fprintf(stderr, "net %s: NET_PT %s: parameter %d not in it (NWC_PT_VERBOSE=1 lists names)\n", NET_NAME, f, i), -1;
    return 0;
}
#ifdef NET_MAIN_EXTRA
static int NET_MAIN_EXTRA(int argc, char **argv);
#endif

/* the hybrid depth-fusion stem (vesuvius hybrid_3d2d.py, Koine): [N][1][Z][H][W] -> conv3 IN LReLU x 2 to c, 1^3 attention
   logits, softmax over Z, the attention-weighted sum and the max over Z -> [N][2c][H][W] */
static nt depth_stem(nt x, int64_t c)
{
    nt f = cbl(cbl(x, c), c);
    nt a = nt_softmax(conv(f, 1, 1, 1, 1), 2);
    return nt_concat(2, (nt[]){nt_sum(nt_mul(f, a), 4, 0), nt_amax(f, 4, 0)}, 1);
}

/* 3D ResNet (BN folded into conv biases): stem conv k7 stride stem_s (pad 3) + ReLU + max pool k3 s2 over the axes stem_s
   strides; stages of planes 64 128 256 512, blocks nb[i] (bottleneck x4 if bott, else basic), stride 2 at the first block of
   stages 1-3. The output of every stage into f[0..3]. */
static nt res_basic(nt x, int64_t c, int s)
{
    nt h = conv(nt_relu(conv(x, c, 3, s, 1)), c, 3, 1, 1);
    nt sk = s > 1 || nt_dim(x, 1) != c ? conv(x, c, 1, s, 1) : x;
    return nt_relu(nt_add(h, sk));
}
static nt res_bott(nt x, int64_t c, int s)
{
    nt h = nt_relu(conv(x, c, 1, 1, 1));
    h = conv(nt_relu(conv(h, c, 3, s, 1)), 4 * c, 1, 1, 1);
    nt sk = s > 1 || nt_dim(x, 1) != 4 * c ? conv(x, 4 * c, 1, s, 1) : x;
    return nt_relu(nt_add(h, sk));
}
static void resnet3d(nt x, const int *stem_s, const int *nb, int bott, nt *f)
{
    nt h = nt_relu(convg(x, 64, (int[]){7, 7, 7}, stem_s, (int[]){3, 3, 3}, 1, 1));
    int k[3], p[3];
    for (int i = 0; i < 3; i++) k[i] = stem_s[i] > 1 ? 3 : 1, p[i] = stem_s[i] > 1;
    h = nt_max_pool(h, k, stem_s, p);
    for (int i = 0; i < 4; i++) {
        for (int b = 0; b < nb[i]; b++) h = (bott ? res_bott : res_basic)(h, 64 << i, b == 0 && i > 0 ? 2 : 1);
        f[i] = h;
    }
}
/* the 2D decoder of the ink ResNets: depth-max of each stage, top-down bilinear up + concat + conv3 ReLU, 1^3 logit,
   bilinear up to H W */
static nt depthmax_decoder(nt *f, int64_t H, int64_t W)
{
    nt d[4];
    for (int i = 0; i < 4; i++) d[i] = nt_amax(f[i], 4, 0);
    nt h = d[3];
    for (int i = 2; i >= 0; i--) {
        h = nt_upsample_linear(h, (int64_t[]){nt_dim(d[i], 2), nt_dim(d[i], 3)}, 0);
        h = nt_relu(conv(nt_concat(2, (nt[]){h, d[i]}, 1), nt_dim(d[i], 1) < 256 ? nt_dim(d[i], 1) : 256, 3, 1, 1));
    }
    return nt_upsample_linear(conv(h, 1, 1, 1, 1), (int64_t[]){H, W}, 0);
}

/* ---- harness ---- */
static nt net_forward(nt x, int train);
static net_cfg net_main(void);

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static uint64_t rng(uint64_t *s)
{
    *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17;
    return *s;
}
static int cmpd(const void *a, const void *b) { return *(const double *)a < *(const double *)b ? -1 : *(const double *)a > *(const double *)b; }

static int64_t PATCH;   /* the run patch from argv (0: the net's default); nets read it through patch() */
static int64_t patch(int64_t dflt) { return PATCH ? PATCH : dflt; }

/* Multi-node (NWC_NET, or NWC_NET_MODE / NWC_CKPT_DIR alone; include/nt_net.h): `steps` steps of the run, each node
   at NWC_NET_BATCH samples a step (default the net's batch times NWC_DEVICES). Sample k's input is noise seeded by k and its
   target a function of it (BCE / MSE: channel 0 > 0; CE: channel 0 in three bands), so the loss can fall; where the output's
   shape differs from the input's, targets are noise seeded by k. Prints the usual line with the mean loss of the last
   10 steps; NET_LOSS_LOG=file writes step, samples, loss, group loss and seconds a line; NET_LR, NET_OPT=muon: the inner
   optimiser's lr and kind. */
static int net_multi(net_cfg cfg, int steps)
{
    const char *nb = getenv("NWC_NET_BATCH");
    const int64_t B = nb && atoll(nb) > 0 ? atoll(nb) : cfg.in[0] * nt_devices();
    if (B % nt_devices()) { fprintf(stderr, "NWC_NET_BATCH=%lld: not a multiple of NWC_DEVICES\n", (long long)B); return 1; }
    cfg.in[0] = B;
    int64_t n = 1;
    for (int i = 0; i < cfg.rank; i++) n *= cfg.in[i];
    const int64_t per = n / B;   /* floats a sample */
    float *x = malloc((size_t)n * sizeof *x), *t = nullptr;
    int32_t *lab = nullptr;
    int64_t ys[NT_MAXDIM], no = 0;
    int yr = 0;
    nt_opt o = {0};
    nt_step_begin();   /* (the parameters and optimiser state before the first step, as in main) */
    NP.k = 0;
    (void)net_forward(nt_input_split(NT_F32, cfg.rank, cfg.in, x), 1);
    nt_step_end();
    nt_opt_init(&o, getenv("NET_OPT") && !strcmp(getenv("NET_OPT"), "muon") ? NT_MUON : NT_ADAMW, NP.ntr, NP.tr);
    o.lr = getenv("NET_LR") ? atof(getenv("NET_LR")) : cfg.lr > 0 ? cfg.lr : 1e-4;
    nt_net_cfg c;
    nt_net_defaults(&c);
    c.steps = steps, c.batch = B;
    nt_net *net = nt_net_start(&c, NP.ntr, NP.tr, &o);
    FILE *ll = getenv("NET_LOSS_LOG") ? fopen(getenv("NET_LOSS_LOG"), "a") : nullptr;
    double last[10] = {0}, t0 = now(), ts = 0;
    int nl = 0, ran = 0;
    while (nt_net_more(net)) {
        const int64_t st = nt_net_step(net);
        for (int64_t i = 0; i < B; i++) {
            uint64_t s = (uint64_t)nt_net_sample(net, i) * 0x9e3779b97f4a7c15ull + 0x632be59bd9b4e019ull;
            for (int k = 0; k < 4; k++) rng(&s);
            for (int64_t j = 0; j < per; j++) x[i * per + j] = (float)((double)(rng(&s) >> 11) / 9007199254740992.0 * 2 - 1);
        }
        const double t1 = now();
        nt_step_begin();
        NP.k = 0;
        nt X = nt_input_split(NT_F32, cfg.rank, cfg.in, x);
        nt Y = net_forward(X, 1);
        if (!no) {
            yr = nt_rank(Y), no = nt_numel(Y) * nt_devices();
            for (int i = 0; i < yr; i++) ys[i] = nt_dim(Y, i);
            ys[0] = B;
        }
        int same = yr == cfg.rank;   /* the output's spatial shape is the input's: targets from channel 0 */
        for (int i = 2; i < yr && same; i++) same = ys[i] == cfg.in[i];
        const int64_t sp = same ? per / cfg.in[1] : 0, oc = ys[1], ope = no / B;
        float l = 0;
        nt L;
        if (cfg.loss == 3) L = cfg.lossfn(Y, X);
        else if (cfg.loss == 2) {
            int perm[NT_MAXDIM] = {0}, lr = 0;
            int64_t ls[NT_MAXDIM];
            for (int i = 1; i < yr - 1; i++) perm[i] = i + 1;
            perm[yr - 1] = 1;
            for (int i = 0; i < yr; i++) if (i != 1) ls[lr++] = ys[i];
            if (!lab) lab = malloc((size_t)(no / oc) * sizeof *lab);
            for (int64_t i = 0; i < B; i++)
                for (int64_t j = 0; j < ope / oc; j++) {
                    uint64_t s = (uint64_t)nt_net_sample(net, i) ^ (uint64_t)j * 0xd1b54a32d192ed03ull;
                    const float v = same ? x[i * per + j] : (float)((double)(rng(&s) >> 11) / 4503599627370496.0 - 1);
                    lab[i * (ope / oc) + j] = (v > 0.33f) + (v > -0.33f);
                }
            L = nt_mean_all(nt_cross_entropy(nt_permute(Y, perm), nt_input_split(NT_I32, lr, ls, lab)));
        } else {
            if (!t) t = malloc((size_t)no * sizeof *t);
            for (int64_t i = 0; i < B; i++)
                for (int64_t q = 0; q < oc; q++)
                    for (int64_t j = 0; j < ope / oc; j++) {
                        uint64_t s = (uint64_t)nt_net_sample(net, i) ^ (uint64_t)(q * (ope / oc) + j) * 0xd1b54a32d192ed03ull;
                        t[i * ope + q * (ope / oc) + j] = same && j < sp ? x[i * per + j] > 0 : (float)(rng(&s) >> 63);
                    }
            nt T = nt_input_split(NT_F32, yr, ys, t);
            L = cfg.loss == 1 ? nt_mse(nt_sigmoid(Y), T) : nt_mean_all(nt_sub(softplus(Y), nt_mul(Y, T)));
        }
        nt *g = malloc((size_t)NP.ntr * sizeof *g);
        nt_grad(L, NP.ntr, NP.tr, g);
        nt_opt_step(&o, g);
        free(g);
        nt_out(L, &l);
        nt_step_end();
        nt_net_end_step(net, l);
        if (ran++ >= 3) ts += now() - t1;
        last[nl++ % 10] = l;
        if (ll) fprintf(ll, "%lld %lld %.6f %.6f %.3f\n", (long long)st, (long long)nt_net_samples(net), l, nt_net_loss(net), now() - t0), fflush(ll);
        if (getenv("NET_VERBOSE")) fprintf(stderr, "step %lld %.2f ms loss %.5f\n", (long long)st, (now() - t1) * 1e3, l);
    }
    double m = 0;
    for (int i = 0; i < (nl < 10 ? nl : 10); i++) m += last[i] / (nl < 10 ? nl : 10);
    printf("net %s mode multi in", NET_NAME);
    for (int i = 0; i < cfg.rank; i++) printf("%c%lld", i ? 'x' : ' ', (long long)cfg.in[i]);
    printf(" params %.2fM slot %d steps %d samples %lld loss %.4f group %.4f seconds %.2f step_ms %.2f\n", (double)NP.count / 1e6, nt_net_slot(net), ran,
           (long long)nt_net_samples(net), m, nt_net_loss(net), now() - t0, ran > 3 ? ts / (ran - 3) * 1e3 : 0.0);
    nt_net_stop(net);
    if (ll) fclose(ll);
    nt_opt_free(&o);
    nt_free_all();
    return 0;
}

/* Volume mode: build/examples/nets/<name> volume VOL LEVEL z y x d h w [tile=128] [halo=tile/8]
   the net (random weights) over a box of the OME-Zarr pyramid VOL (VOL/0; every input channel reads it), in sliding windows
   (nt_infer_volume's window mode: tiles keep all but `halo` voxels at each side, origins multiples of NET_PERIOD, default 32;
   gaussian blending): dense, then the coarse mask VOL/LEVEL (tiles the mask calls empty unread, skip_below) at NET_BATCH tiles
   a step. Prints end-to-end times and the difference to dense, everywhere and where the mask is non-zero. */
#include "nt_data.h"
static nt vol_net(void *ctx, nt x)
{
    (void)ctx;
    NP.k = 0;
    return net_forward(x, 0);
}
static int net_volume(net_cfg cfg, int argc, char **argv)
{
    if (argc < 10) return fprintf(stderr, "usage: %s volume VOL LEVEL z y x d h w [tile] [halo]\n", argv[0]), 2;
    char p0[1024], pk[1024];
    snprintf(p0, sizeof p0, "%s/0", argv[2]), snprintf(pk, sizeof pk, "%s/%s", argv[2], argv[3]);
    int64_t box[6];
    for (int i = 0; i < 6; i++) box[i] = atoll(argv[4 + i]);
    const int64_t tile = argc > 10 ? atoll(argv[10]) : 128, halo = argc > 11 ? atoll(argv[11]) : tile / 8;
    const int cin = (int)cfg.in[1], batch = getenv("NET_BATCH") ? atoi(getenv("NET_BATCH")) : 1;
    nt_arr *a = nt_arr_open(p0), *ak = nt_arr_open(pk);
    if (!a || !ak) return fprintf(stderr, "open: %s\n", nt_data_error()), 1;
    int64_t S[3], Ms[3], f[3];
    nt_arr_shape(a, S), nt_arr_shape(ak, Ms);
    for (int i = 0; i < 3; i++) f[i] = (S[i] + Ms[i] - 1) / Ms[i];
    uint8_t *M = malloc((size_t)(Ms[0] * Ms[1] * Ms[2]));
    if (nt_arr_read(ak, (int64_t[]){0, 0, 0, Ms[0], Ms[1], Ms[2]}, NT_D_U8, M)) return fprintf(stderr, "read: %s\n", nt_data_error()), 1;
    nt_arr_close(ak);
    nt_arr **arr = malloc((size_t)cin * sizeof *arr);
    for (int c = 0; c < cin; c++) arr[c] = a;
    {   /* the parameters, made once */
        float *z = calloc((size_t)(cin * 64 * 64 * 64), sizeof *z);
        nt_step_begin();
        NP.k = 0;
        (void)net_forward(nt_input(NT_F32, 5, (int64_t[]){1, cin, 64, 64, 64}, z), 0);
        nt_step_end();
        free(z);
    }
    const int64_t period = getenv("NET_PERIOD") ? atoll(getenv("NET_PERIOD")) : 32;
    nt_vol_opts base = {.cin = cin, .arr = arr, .tile = {tile, tile, tile}, .halo = halo, .period = period, .blend = NT_BLEND_GAUSS, .verbose = 1};
    /* warm-up: a small box compiles and tunes the programs (batch 1 and NET_BATCH) */
    float *out[2] = {nullptr, nullptr};
    for (int r = 0; r < (batch > 1 ? 2 : 1); r++) {
        nt_vol_opts w = base;
        memcpy(w.box, box, sizeof w.box);
        w.box[3] = w.box[4] = tile, w.box[5] = r ? 2 * tile : tile, w.batch = r ? batch : 1, w.verbose = 0;
        float *t = malloc((size_t)(tile * tile * 2 * tile) * 16 * sizeof *t);
        w.dst = t;
        if (nt_infer_volume(vol_net, nullptr, &w)) return 1;
        if (!r) out[0] = malloc((size_t)(box[3] * box[4] * box[5] * w.cout) * sizeof(float)), out[1] = malloc((size_t)(box[3] * box[4] * box[5] * w.cout) * sizeof(float));
        free(t);
    }
    int cout = 0;
    for (int r = 0; r < 2; r++) {
        nt_vol_opts o = base;
        memcpy(o.box, box, sizeof o.box);
        o.dst = out[r];
        if (r && !getenv("NET_DENSE2")) o.mask_zarr = pk, o.empty = NT_EMPTY_NET, o.skip_below = 1;
        if (r) o.batch = batch;
        const double t0 = now();
        if (nt_infer_volume(vol_net, nullptr, &o)) return 1;
        const double t = now() - t0;
        cout = o.cout;
        printf("net %s volume %s: %lld tiles run of %lld (tile %lld^3, halo %lld%s): %.2f s end to end (tiles %.2f s; waiting for reads %.2f s, reading %.2f s, "
               "writing %.2f s), %.3g voxels/s",
               NET_NAME, r ? "sparse" : "dense", (long long)o.tiles_run, (long long)o.ntiles, (long long)o.tile_used[0], (long long)halo,
               o.batch > 1 ? ", batched" : "", t, o.first_s + o.seconds, o.wait_s, o.read_s, o.write_s, (double)box[3] * box[4] * box[5] / t);
        if (r) {
            const int64_t V = box[3] * box[4] * box[5];
            double md = 0, mm = 0;
            int64_t nm = 0;
            for (int c = 0; c < cout; c++)
                for (int64_t z = 0; z < box[3]; z++)
                    for (int64_t y = 0; y < box[4]; y++) {
                        const uint8_t *mr = M + (((box[0] + z) / f[0]) * Ms[1] + (box[1] + y) / f[1]) * Ms[2];
                        for (int64_t x = 0; x < box[5]; x++) {
                            const int64_t i = c * V + (z * box[4] + y) * box[5] + x;
                            const double e = fabs(out[1][i] - out[0][i]);
                            md = fmax(md, e);
                            if (mr[(box[2] + x) / f[2]]) mm = fmax(mm, e), nm++;
                        }
                    }
            printf("; vs dense: max diff %.2e, where the mask is non-zero (%.1f%%) %.2e", md, 100.0 * nm / (V * cout), mm);
        }
        printf("\n");
        fflush(stdout);
    }
    free(out[0]), free(out[1]), free(M), free(arr);
    nt_arr_close(a);
    nt_free_all();
    return 0;
}

/* NET_GRADS=file (training): one step without the optimiser's update; its loss and every parameter's gradient are written there, raw
   f32 (the loss first), and the run ends. NET_GRADS_REF=file: compared with such a file, one line: the loss's relative difference, and of the
   gradients |g - r| / |r| (norms), over all of them and the largest of one parameter. NET_JITTER=e: every weight times 1 + e or 1 - e at
   random before it: how far the net's own gradient moves for a change of the weights' last bits (e 1e-7), which no other order of its
   sums can be asked to stay below. scripts/fusecmp.sh: the fusions on against off */
static float *GRADS;
static void jitter(double e)
{
    uint64_t s = 1;
    for (int i = 0; i < NP.ntr; i++) {
        const int64_t m = nt_numel(NP.tr[i]);
        float *v = malloc((size_t)m * sizeof *v);
        nt_param_get(NP.tr[i], v);
        for (int64_t k = 0; k < m; k++) v[k] = (float)(v[k] * (1 + (rng(&s) >> 63 ? e : -e)));
        nt_param_set(NP.tr[i], v);
        free(v);
    }
}
static int64_t grads_n(void)
{
    int64_t n = 0;
    for (int i = 0; i < NP.ntr; i++) n += nt_numel(NP.tr[i]);
    return n;
}
static int grads_done(double loss)
{
    const int64_t n = grads_n();
    const float l = (float)loss;
    const char *w = getenv("NET_GRADS"), *rf = getenv("NET_GRADS_REF");
    FILE *f = fopen(w, "wb");
    if (!f || fwrite(&l, sizeof l, 1, f) != 1 || fwrite(GRADS, sizeof *GRADS, (size_t)n, f) != (size_t)n || fclose(f)) return fprintf(stderr, "net %s: cannot write %s\n", NET_NAME, w), 1;
    double worst = 0, top = 0, dd = 0, rr = 0, l0 = loss;
    int at = -1;
    if (rf) {
        float *r = malloc((size_t)(n + 1) * sizeof *r);
        if (!(f = fopen(rf, "rb")) || fread(r, sizeof *r, (size_t)(n + 1), f) != (size_t)(n + 1)) return fprintf(stderr, "net %s: %s: not this net's gradients\n", NET_NAME, rf), 1;
        fclose(f), l0 = r[0];
        for (int pass = 0; pass < 2; pass++) {   /* (a parameter's gradient far below the others' counts against 1e-3 of the largest: it is rounding) */
            const float *g = GRADS, *q = r + 1;
            for (int i = 0; i < NP.ntr; i++) {
                const int64_t m = nt_numel(NP.tr[i]);
                double d = 0, s = 0;
                for (int64_t k = 0; k < m; k++) d += ((double)g[k] - q[k]) * ((double)g[k] - q[k]), s += (double)q[k] * q[k];
                g += m, q += m;
                if (!pass) { top = fmax(top, sqrt(s / (double)m)), dd += d, rr += s; continue; }
                const double e = sqrt(d / (double)m) / fmax(fmax(sqrt(s / (double)m), 1e-3 * top), 1e-300);
                if (!(e <= worst)) worst = isfinite(e) ? e : INFINITY, at = i;
            }
        }
        free(r);
    }
    printf("net %s grads loss %.7g ref %.7g off %.2e gradient off %.2e worst %.2e (parameter %d of %d)\n", NET_NAME, loss, l0, fabs(loss - l0) / fmax(fabs(l0), 1e-30), sqrt(dd / fmax(rr, 1e-300)), worst, at, NP.ntr);
    return !isfinite(loss);
}

/* a training step's loss of the output Y of X (its gradients and the optimiser's step added; acc: the gradients summed into
   those instead, k the micro-batch: 0 assigns) */
static nt net_loss_step(const net_cfg *cfg, nt_opt *o, nt X, nt Y, int yr, const int64_t *ys, int64_t no, float *t, int32_t **lab, uint64_t *s, nt *acc, int k)
{
    nt L;
    if (cfg->loss == 3) L = cfg->lossfn(Y, X);
    else if (cfg->loss == 2) {   /* CE over channel axis 1 */
        int perm[NT_MAXDIM] = {0}, lr = 0;
        int64_t ls[NT_MAXDIM];
        for (int i = 1; i < yr - 1; i++) perm[i] = i + 1;
        perm[yr - 1] = 1;
        for (int i = 0; i < yr; i++) if (i != 1) ls[lr++] = ys[i];
        if (!*lab) {
            *lab = nt_host_alloc((size_t)(no / ys[1]) * sizeof **lab);
            for (int64_t i = 0; i < no / ys[1]; i++) (*lab)[i] = (int32_t)(rng(s) % (uint64_t)ys[1]);
        }
        L = nt_mean_all(nt_cross_entropy(nt_permute(Y, perm), nt_input_ref(NT_I32, lr, ls, *lab)));
    } else {
        nt T = nt_input_ref(NT_F32, yr, ys, t);
        L = cfg->loss == 1 ? nt_mse(nt_sigmoid(Y), T) : nt_mean_all(nt_sub(softplus(Y), nt_mul(Y, T)));
    }
    nt *g = malloc((size_t)NP.ntr * sizeof *g);
    nt_grad(L, NP.ntr, NP.tr, g);
    if (getenv("NET_GRADS")) {
        if (!GRADS) GRADS = malloc((size_t)grads_n() * sizeof *GRADS);
        float *p = GRADS;
        for (int i = 0; i < NP.ntr; i++) nt_out(g[i], p), p += nt_numel(NP.tr[i]);
    } else if (acc)
        for (int i = 0; i < NP.ntr; i++) nt_assign(acc[i], k ? nt_add(acc[i], g[i]) : g[i]);
    else nt_opt_step(o, g);
    free(g);
    return L;
}

/* NET_MICRO=n|auto (training): the step's batch in n micro-batches, a program each, their gradients summed into persistent
   accumulators and the optimiser's step a program of its own (the update program shares the step's arena, jit.c sharena);
   auto: nt_mem_split's choice after the first step, which runs the whole batch planned (the chooser's remedies outside one
   program: micro-batching where the plan's recompute / offload costs more than the parts' launches) */
static nt *MICRO_ACC;
static void micro_step(const net_cfg *cfg, nt_opt *o, float *x, int nm, float *t, int32_t **lab, uint64_t *s, float *l)
{
    if (!MICRO_ACC) {
        MICRO_ACC = malloc((size_t)NP.ntr * sizeof *MICRO_ACC);
        for (int i = 0; i < NP.ntr; i++) {
            char nm_[48];
            int64_t sh[NT_MAXDIM];
            for (int d = 0; d < nt_rank(NP.tr[i]); d++) sh[d] = nt_dim(NP.tr[i], d);
            snprintf(nm_, sizeof nm_, "net.micro_acc.%d", i);
            MICRO_ACC[i] = nt_state(nm_, nt_rank(NP.tr[i]), sh);
        }
    }
    int64_t in[NT_MAXDIM], n = 1;
    for (int i = 0; i < cfg->rank; i++) in[i] = cfg->in[i];
    in[0] /= nm;
    for (int i = 0; i < cfg->rank; i++) n *= in[i];
    float sum = 0;
    for (int k = 0; k < nm; k++) {
        nt_step_begin();
        NP.k = 0;
        nt X = nt_input_ref(NT_F32, cfg->rank, in, x + (size_t)k * (size_t)n), Y = net_forward(X, 1);
        int64_t ys[NT_MAXDIM], no = nt_numel(Y);
        const int yr = nt_rank(Y);
        for (int i = 0; i < yr; i++) ys[i] = nt_dim(Y, i);
        if (cfg->loss == 2 && !*lab) {   /* (the labels of the whole batch: drawn once, each micro-batch its slice) */
            *lab = nt_host_alloc((size_t)(no * nm / ys[1]) * sizeof **lab);
            for (int64_t i = 0; i < no * nm / ys[1]; i++) (*lab)[i] = (int32_t)(rng(s) % (uint64_t)ys[1]);
        }
        int32_t *lk = *lab ? *lab + (size_t)k * (size_t)(no / ys[1]) : nullptr;
        float lv = 0;
        nt_out(net_loss_step(cfg, o, X, Y, yr, ys, no, t + (size_t)k * (size_t)no, &lk, s, MICRO_ACC, k), &lv);
        nt_step_end();
        sum += lv;
    }
    nt_step_begin();
    nt *g = malloc((size_t)NP.ntr * sizeof *g);
    for (int i = 0; i < NP.ntr; i++) g[i] = nt_muls(MICRO_ACC[i], 1.0 / nm);   /* (the batch's mean: each micro-batch's loss a mean) */
    nt_opt_step(o, g);
    nt_step_end();
    free(g);
    *l = sum / nm;
}

/* NET_EXPORT=file.c (inference): the net as one C file with its weights in a safetensors file beside it (nt_export_c), and a test
   vector: file.x.raw the input, file.y0.raw the output on the first of its targets (the GPU, where there is one), file.y1.raw on
   the CPU. NET_EXPORT_TARGETS=cpu|gpu one alone; NET_EXPORT_EMBED=1 the weights in the C file; NET_EXPORT_PTX=1 the kernels as PTX too;
   NET_EXPORT_ARCHS=120,89 the GPUs to write code for */
typedef struct { net_cfg cfg; float *x, *y; int64_t nx, no; int runs; const char *path; } net_exp;
static void net_raw(const char *path, const char *ext, const float *d, int64_t n)
{
    char p[1100];
    snprintf(p, sizeof p, "%.*s%s", (int)(strlen(path) - (strlen(path) > 2 && !strcmp(path + strlen(path) - 2, ".c") ? 2 : 0)), path, ext);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(d, sizeof *d, (size_t)n, f) != (size_t)n) fprintf(stderr, "cannot write %s\n", p);
    if (f) fclose(f);
}
static void net_exp_step(void *v)
{
    net_exp *e = v;
    nt_step_begin();
    NP.k = 0;
    nt X = nt_input_ref(NT_F32, e->cfg.rank, e->cfg.in, e->x), Y = net_forward(X, 0);
    if (!e->y) e->no = nt_numel(Y), e->y = malloc((size_t)e->no * sizeof *e->y);
    nt_name(X, "x"), nt_name(Y, "y"), nt_out(Y, e->y);
    nt_step_end();
    net_raw(e->path, e->runs++ ? ".y1.raw" : ".y0.raw", e->y, e->no);
}
static int net_export(net_cfg cfg, float *x, int64_t n)
{
    net_exp e = {.cfg = cfg, .x = x, .nx = n, .path = getenv("NET_EXPORT")};
    const char *tg = getenv("NET_EXPORT_TARGETS"), *em = getenv("NET_EXPORT_EMBED"), *px = getenv("NET_EXPORT_PTX");
    char nm[80];
    int i = 0;
    if (isdigit((unsigned char)*NET_NAME)) nm[i++] = 'n';
    for (const char *s = NET_NAME; *s && i < 79; s++) nm[i++] = isalnum((unsigned char)*s) ? *s : '_';
    nm[i] = 0;
    net_raw(e.path, ".x.raw", x, n);
    const int r = nt_export_c(e.path, &(nt_export_opts){.name = nm, .step = net_exp_step, .ctx = &e, .archs = getenv("NET_EXPORT_ARCHS"), .embed = em && atoi(em), .ptx = px && atoi(px),
                                                       .targets = !tg ? 0 : !strcmp(tg, "cpu") ? NT_EXPORT_CPU : !strcmp(tg, "gpu") ? NT_EXPORT_GPU : 0});
    free(e.y);
    return r != 0;
}

int main(int argc, char **argv)
{
    nt_prec_net(NET_NAME);   /* (its precision table lines: one orphaned by a graph change is reported, NWC_PREC_STRICT fails) */
#ifdef NET_MAIN_EXTRA
    {   /* (a net's own modes: -1 when argv is not one of them) */
        const int r = NET_MAIN_EXTRA(argc, argv);
        if (r >= 0) return r;
    }
#endif
    if (argc > 1 && !strcmp(argv[1], "volume")) return net_volume(net_main(), argc, argv);
    const int train = argc < 2 || strcmp(argv[1], "infer");
    const int steps = argc > 2 ? atoi(argv[2]) : 10, warm = getenv("NET_WARM") ? atoi(getenv("NET_WARM")) : 3;   /* (NET_WARM: untimed steps) */
    PATCH = argc > 3 ? atoll(argv[3]) : 0;
    net_cfg cfg = net_main();
    if (train && (getenv("NWC_NET") || getenv("NWC_NET_MODE") || getenv("NWC_CKPT_DIR"))) return net_multi(cfg, steps);
    if (train) cfg.in[0] *= nt_devices();   /* NWC_DEVICES=n: n replicas, each at the net's batch */
    int64_t n = 1, no = 0;
    for (int i = 0; i < cfg.rank; i++) n *= cfg.in[i];
    float *x = nt_host_alloc((size_t)n * sizeof *x), *y = nullptr, *t = nullptr;   /* (page-locked: uploaded and downloaded in place) */
    int32_t *lab = nullptr;
    nt_opt o = {0};
    double *ts = malloc(sizeof(double) * (size_t)(steps + warm)), loss = 0, first = 0;
    int64_t ys[NT_MAXDIM];
    int yr = 0;
    uint64_t s = 0x9e3779b97f4a7c15ull;
    /* a step that only builds the forward: every parameter and the optimiser's state exist before the first real step, so
       the graphs of all steps list their leaves in one order (one program, not one for the first step and one after) */
    nt_step_begin();
    NP.k = 0;
    (void)net_forward((train ? nt_input_split : nt_input)(NT_F32, cfg.rank, cfg.in, x), train);   /* (NWC_DEVICES: replicas) */
    nt_step_end();
    if (train) {
        nt_opt_init(&o, NT_ADAMW, NP.ntr, NP.tr);
        o.lr = cfg.lr > 0 ? cfg.lr : 1e-4;
    }
    if (getenv("NET_CKPT") && *getenv("NET_CKPT") && ufsm_load(getenv("NET_CKPT"))) return 1;   /* (weights: a real checkpoint) */
    if (net_pt()) return 1;
    /* NET_PRETRAIN=n (inference): n f32 training steps of the net on its random data first, so that the weights inferred with
       (and NWC_PREC's A/B against f32) are trained ones, not a random init's (whose GroupNorm U-Nets amplify any rounding) */
    const int pre = !train && getenv("NET_PRETRAIN") ? atoi(getenv("NET_PRETRAIN")) : 0;
    if (pre > 0) {
        char *pe = getenv("NWC_PREC") ? strdup(getenv("NWC_PREC")) : nullptr;
        setenv("NWC_PREC", "f32", 1);
        nt_opt_init(&o, NT_ADAMW, NP.ntr, NP.tr);
        o.lr = cfg.lr > 0 ? cfg.lr : 1e-4;
        float *pt = nullptr, pl = 0, p0 = 0;
        int32_t *plab = nullptr;
        int64_t pno = 0, pys[NT_MAXDIM];
        int pyr = 0;
        for (int it = 0; it < pre; it++) {
            for (int64_t i = 0; i < n; i++) x[i] = (float)((double)(rng(&s) >> 11) / 9007199254740992.0 * 2 - 1);
            nt_step_begin();
            NP.k = 0;
            nt X = nt_input_ref(NT_F32, cfg.rank, cfg.in, x), Y = net_forward(X, 1);
            if (!pno) {
                pyr = nt_rank(Y), pno = nt_numel(Y);
                for (int i = 0; i < pyr; i++) pys[i] = nt_dim(Y, i);
                pt = nt_host_alloc((size_t)pno * sizeof *pt);
            }
            /* a learnable target (random labels collapse the output to a constant: no output to compare): each output element
               the sign of the input's channel (c mod Ci) at the same, scaled, position (CE: its class); custom losses keep their own */
            const int lrn = pyr == cfg.rank && pys[0] == cfg.in[0] && cfg.loss != 3;
            for (int64_t i = 0; i < pno; i++) {
                if (!lrn) { pt[i] = (float)(rng(&s) >> 63); continue; }
                int64_t r = i, ix = 0, st = 1, co[NT_MAXDIM];
                for (int d = pyr - 1; d >= 0; d--) co[d] = r % pys[d], r /= pys[d];
                for (int d = pyr - 1; d >= 2; d--) ix += co[d] * cfg.in[d] / pys[d] * st, st *= cfg.in[d];
                ix += (co[1] % cfg.in[1]) * st + co[0] * st * cfg.in[1];
                pt[i] = x[ix] > 0;
            }
            if (cfg.loss == 2 && lrn) {   /* (CE: the class of each position, from the input's first channel's sign) */
                const int64_t np = pno / pys[1], C = pys[1];
                if (!plab) plab = nt_host_alloc((size_t)np * sizeof *plab);
                for (int64_t q = 0, k = 0; q < pno; q++) {
                    int64_t r = q, c = (r / (pno / pys[0] / C)) % C;
                    if (c) continue;
                    plab[k++] = (int32_t)(pt[q] > 0 ? 1 % C : 0);
                }
            }
            nt_out(net_loss_step(&cfg, &o, X, Y, pyr, pys, pno, pt, &plab, &s, nullptr, 0), &pl);
            nt_step_end();
            if (!it) p0 = pl;
        }
        fprintf(stderr, "net %s: pretrained %d steps, loss %.5f -> %.5f\n", NET_NAME, pre, p0, pl);
        nt_profile_reset();   /* (NWC_PROFILE: the inference's kernels only) */
        if (pe) setenv("NWC_PREC", pe, 1), free(pe);
        else unsetenv("NWC_PREC");
    }
    if (!train && getenv("NET_EXPORT") && *getenv("NET_EXPORT")) {
        for (int64_t i = 0; i < n; i++) x[i] = (float)((double)(rng(&s) >> 11) / 9007199254740992.0 * 2 - 1);
        return net_export(cfg, x, n);
    }
    /* NET_SAME=1 (inference): every step the same input, the output's largest difference to the first step's printed
       (repeatability: 0 when every kernel reduces in a fixed order), NET_DUMP=file writes it; NET_XMEAN=m: the input's mean m (uniform in m +- 1) */
    const int same = getenv("NET_SAME") && strcmp(getenv("NET_SAME"), "0") && !train;
    const char *me = getenv("NET_MICRO");
    int micro = !train || nt_devices() > 1 || !me ? 1 : !strcmp(me, "auto") ? -1 : atoi(me);
    if (micro > 1 && cfg.in[0] % micro) { fprintf(stderr, "net %s: NET_MICRO=%d does not divide the batch %lld\n", NET_NAME, micro, (long long)cfg.in[0]); return 2; }
    const double xmean = getenv("NET_XMEAN") ? atof(getenv("NET_XMEAN")) : 0;
    float *y0 = nullptr;
    double drift = 0;
    int nonfin = 0;   /* steps whose loss was not finite (the exit status is 3 then) */
    if (train && getenv("NET_JITTER")) jitter(atof(getenv("NET_JITTER")));
    for (int it = 0; it < steps + warm; it++) {
        if (!same || !it)
            for (int64_t i = 0; i < n; i++) x[i] = (float)((double)(rng(&s) >> 11) / 9007199254740992.0 * 2 - 1 + xmean);
        const double t0 = now();
        if (micro > 1 && no) {
            float l = 0;
            micro_step(&cfg, &o, x, micro, t, &lab, &s, &l);
            ts[it] = (now() - t0) * 1e3;
            if (it == 0) first = l;
            loss = l, nonfin += !isfinite(l);
            if (getenv("NET_VERBOSE")) fprintf(stderr, "step %d %.2f ms loss %.5f (%d micro-batches)\n", it, ts[it], l, micro);
            continue;
        }
        nt_step_begin();
        NP.k = 0;
        nt X = (train && nt_devices() > 1 ? nt_input_split : nt_input_ref)(NT_F32, cfg.rank, cfg.in, x);
        nt Y = net_forward(X, train);
        if (!no) {
            yr = nt_rank(Y), no = nt_numel(Y);
            for (int i = 0; i < yr; i++) ys[i] = nt_dim(Y, i);
            y = nt_host_alloc((size_t)no * sizeof *y), t = nt_host_alloc((size_t)no * sizeof *t);
            for (int64_t i = 0; i < no; i++) t[i] = (float)(rng(&s) >> 63);
        }
        float l = 0;
        if (train) nt_out(net_loss_step(&cfg, &o, X, Y, yr, ys, no, t, &lab, &s, nullptr, 0), &l);
        else nt_out(Y, y);
        if (getenv("NET_DRY")) {   /* the graph builds: report and stop */
            printf("net %s dry: %.2fM params, output", NET_NAME, (double)NP.count / 1e6);
            for (int i = 0; i < yr; i++) printf(" %lld", (long long)ys[i]);
            printf("\n");
            return 0;
        }
        nt_step_end();
        ts[it] = (now() - t0) * 1e3;
        if (train && GRADS) return grads_done(l);
        if (same && !it) {
            y0 = malloc((size_t)no * sizeof *y0), memcpy(y0, y, (size_t)no * sizeof *y0);
            FILE *df = getenv("NET_DUMP") ? fopen(getenv("NET_DUMP"), "wb") : nullptr;   /* (NET_DUMP=file: the first output, raw f32) */
            if (df) fwrite(y, sizeof *y, (size_t)no, df), fclose(df);
        }
        else if (same)
            for (int64_t i = 0; i < no; i++) drift = fmax(drift, isfinite(y[i]) ? fabs((double)y[i] - y0[i]) : INFINITY);
        if (it == 0) first = l;
        loss = l;
        nonfin += train && !isfinite(l);
        if (train && micro < 0 && !it) {   /* (auto: the chooser's split from the whole batch's plan) */
            const nt_mem_info mi = nt_mem_last();
            micro = nt_mem_split((int)cfg.in[0]);
            fprintf(stderr, "net %s: %d micro-batches of %lld (the whole batch's plan: arena %.1f MB, live peak %.1f MB, budget %.1f MB, "
                            "%d recomputed, %d offloaded, +%.1f ms estimated)\n", NET_NAME, micro, (long long)(cfg.in[0] / micro), mi.arena / 1e6,
                    mi.live / 1e6, mi.budget / 1e6, mi.recompute, mi.offload, mi.extra_s * 1e3);
        }
        if (getenv("NET_MEM") && !it) {   /* (NET_MEM=1: the first step's memory plan, a sample's bytes a voxel of the input) */
            const nt_mem_info mi = nt_mem_last();
            const double vox = (double)n / (double)cfg.in[1];
            printf("net %s mem: naive %.1f live %.1f arena %.1f params %.1f host %.1f budget %.1f MB; arena %.1f B/voxel (live %.1f, naive %.1f); "
                   "%d recomputed, %d offloaded, +%.1f ms; %d kernels, roofline %.1f ms\n", NET_NAME, mi.naive / 1e6, mi.live / 1e6, mi.arena / 1e6,
                   mi.params / 1e6, mi.host / 1e6, mi.budget / 1e6, (double)mi.arena / vox, (double)mi.live / vox, (double)mi.naive / vox, mi.recompute,
                   mi.offload, mi.extra_s * 1e3, mi.kernels, mi.step_s * 1e3);
            fflush(stdout);
        }
        if (getenv("NET_VERBOSE")) fprintf(stderr, "step %d %.2f ms loss %.5f\n", it, ts[it], l);
    }
    qsort(ts + warm, (size_t)steps, sizeof *ts, cmpd);
    printf("net %s mode %s in", NET_NAME, train ? "train" : "infer");
    for (int i = 0; i < cfg.rank; i++) printf("%c%lld", i ? 'x' : ' ', (long long)cfg.in[i]);
    printf(" real %s params %.2fM step_ms %.3f %.3f", cfg.real, (double)NP.count / 1e6, ts[warm], ts[warm + steps / 2]);
    /* (the bytes a step moves between host and device: the input up, and the output down (inference) or the target up
       (training); netbench's floor counts them at the link's rate) */
    printf(" host_mb %.1f", (double)(n + no) * sizeof(float) / 1e6);
    if (train) printf(" loss %.4f %.4f", first, loss);
    if (train && nt_devices() > 1) printf(" devices %d", nt_devices());
    if (micro > 1) printf(" micro %d", micro);
    if (same) printf(" drift %.3g", drift);
    if (nonfin) printf(" non-finite loss in %d steps", nonfin);
    printf("\n");
    free(y0);
    nt_opt_free(&o);
    nt_free_all();
    return nonfin ? 3 : 0;
}
