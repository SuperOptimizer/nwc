/* megadv: mega arm B - the upstream DINOVOL encoder and arm B's nnU-Net decoder, for loading, checking and timing.

   Encoder: the teacher backbone of huggingface scrollprize dinovol_8um_ps192_102126/teacher_step_640000.pt, ported from
   ScrollPrize/dinovol a72fda2 dinovol_2/model/{dinov2_eva,patch_encode_decode,rope}.py with that checkpoint's config (model_type
   v3, embedding "deeper"). The public PatchEmbedDeeper derives log2(patch) = 3 stages from the patch size; the checkpoint was
   trained with explicit stage channels 32 64 128 256, strides 1 2 2 2, depths 1 2 2 1 (deeper_embed_*), so the stages are built
   from those:
     robust normalisation (per crop: clip to the 1st / 99th percentile, minus the median, over 1.4826 MAD; host statistics from
     the u8 histogram, applied on the device) -> stem conv3 (bias) + channel LayerNorm (eps 1e-5) + ReLU -> BasicBlockD stages
     (conv3 without bias, reflect padding, channel LN, ReLU; skip avg-pool(s) + 1^3 conv + LN) -> 1^3 to 480 (bias) -> CLS + 4
     registers + (S/8)^3 tokens -> 10 EVA blocks (LN eps 1e-5, qkv without bias, 10 heads of 48, mixed RoPE: per head and pair a
     learned 3-vector frequency, angle 2 pi coords . f, rotate-half, the 5 prefix tokens unrotated; layer scale; SwiGLU 3456)
     -> LN. For the winding surface model v2's backbone (scrollprize winding_surface_model_v2): MEGADV_QKNORM=1 adds qk_norm
     (RMSNorm of q and k per head, before RoPE), MEGADV_ZEROPAD=1 pads the stem's and stages' convs with zeros, and
     MEGADV_NORM=zscore normalises each crop by its mean and max(std, 1) (its standardise()).
   Parameter names and layouts are the checkpoint's state-dict keys under teacher, so nt_load_pt(ckpt, "teacher", "backbone.")
   loads it as it is.

   Decoder (mega docs/plan.md, arm B v0): the tokens [480] concatenated with the stride-8 stage output [256], 1^3 to 256; at
   strides 4 2 1 a transposed 2^3 conv up, concat the stage output there, 2 x (conv3 + instance norm + LeakyReLU), widths 128 64
   32; 1^3 heads at stride 1: ink and surface logits. The up-res branch (--uphr): a 64^3 window of the stride-1 features, 2 x
   (transposed 2^3 conv + 2 x conv3 IN LReLU) at 32 then 16 channels, the window at random offsets each step (nt_slice_dyn: one program) to 256^3, 1^3 heads: SR intensity and ink at 4x. The
   losses are stand-ins (BCE on the logits, MSE on SR) on random targets: the timing is the point.

     build/examples/megadv ref CKPT DIR
         the encoder on DIR/ct.u8 (S^3 bytes) against DIR's *.f32 from scripts/dvref.py (the PyTorch model): the normalised
         input, stem, stages, final_proj, block 0, the normed patch and CLS tokens; max |difference| and relative RMS each
     build/examples/megadv bench CKPT|none [--side S] [--batch B] [--train frozen|last4|full|infer] [--uphr] [--steps N] [--warm N]
         steps of arm B at B x S^3 (default 256, 1, frozen, 10 steps after 3 warm-up): wall time a step (min / median) and
         input Mvox/s; infer: the forward to the heads, and the volume rate with 50% overlap (S^3 / 8 new voxels a crop). frozen
         trains the decoder only (the encoder's outputs detached), last4 also blocks 6..9 and the final LN, full everything. */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zstd.h>
#include "nt.h"

enum { EMB = 480, NHEAD = 10, HD = 48, MLPH = 3456, DEPTH = 10, NPRE = 5 };
static const int CH[4] = {32, 64, 128, 256}, ST[4] = {1, 2, 2, 2}, DEP[4] = {1, 2, 2, 1};

/* ---- parameters by state-dict name ---- */
static struct { nt p; char *name; } PS[1024];
static int NPS;
/* MEGADV_SEED=N (unset / 0: the fixed run): a different run for the noise band of an accept - the random init of every parameter
   not loaded, the SSL step's random views / iBOT token order and the start in the --data batches (N * 7919 on, cyclic) */
static uint64_t seed(void) { const char *e = getenv("MEGADV_SEED"); return e ? strtoull(e, nullptr, 10) : 0; }
/* MEGADV_QKNORM=1: dinovol's qk_norm in every block (attn.q_norm / attn.k_norm, RMSNorm over each head's 48 before RoPE): the
   winding surface model v2's backbone (scrollprize winding_surface_model_v2, mega tools/wsmextract.py: its Compass RoPE converted
   to mix_frequencies exactly) */
/* MEGADV_ZEROPAD=1: the stem and stages pad their 3^3 convs with zeros (dinovol's current PatchEmbedDeeper; the WSM v2 backbone),
   not reflect (the dinovol_8um checkpoint's) */
static int zeropad(void) { static int z = -1; if (z < 0) { const char *e = getenv("MEGADV_ZEROPAD"); z = e && strcmp(e, "0"); } return z; }
/* MEGADV_NORM=zscore: each crop's input is (v - mean) / max(std, 1) over all its voxels, u8 scale, std unbiased (the WSM v2
   model's standardise(), atlas_winding/atlas_mini_h.py), not dinovol's robust normalisation */
static int zscore(void) { static int z = -1; if (z < 0) { const char *e = getenv("MEGADV_NORM"); z = e && !strcmp(e, "zscore"); } return z; }
static int qknorm(void) { static int q = -1; if (q < 0) { const char *e = getenv("MEGADV_QKNORM"); q = e && strcmp(e, "0"); } return q; }
static const char *PFX = "";   /* a prefix to every name made: "t." for the SSL step's teacher, a second copy of the weights */
static nt P(int rank, const int64_t *sh, double init, const char *fmt, ...)   /* init: >0 normal std, 0 zeros, <0 constant -init */
{
    char nm[256];
    va_list ap;
    va_start(ap, fmt);
    const int pl = snprintf(nm, sizeof nm, "%s", PFX);
    vsnprintf(nm + pl, sizeof nm - (size_t)pl, fmt, ap);
    va_end(ap);
    for (int i = 0; i < NPS; i++)
        if (!strcmp(PS[i].name, nm)) return PS[i].p;
    nt p = nt_param(nm, rank, sh);
    if (init > 0) nt_init_normal(p, init, (uint64_t)NPS + 1 + (seed() << 32));
    else if (init < 0) nt_init_uniform(p, -init, -init, 0);
    PS[NPS].p = p, PS[NPS].name = strdup(nm);
    NPS++;
    return p;
}
static nt P1(int64_t n, double init, const char *name) { return P(1, (int64_t[]){n}, init, "%s", name); }
static char *cat(const char *a, const char *b)   /* a rotating buffer of joined names */
{
    static char buf[16][256];
    static int i;
    char *o = buf[i++ & 15];
    snprintf(o, 256, "%s%s", a, b);
    return o;
}
#define rs(x, r, ...) nt_reshape((x), (r), (int64_t[]){__VA_ARGS__})   /* every dim as int64_t */
static nt sl(nt x, int axis, int64_t lo, int64_t hi)
{
    int64_t a[NT_MAXDIM] = {0}, b[NT_MAXDIM];
    const int r = nt_rank(x);
    if (axis < 0) axis += r;
    for (int i = 0; i < r; i++) b[i] = nt_dim(x, i);
    a[axis] = lo, b[axis] = hi;
    return nt_slice(x, a, b);
}
static nt cat2(nt a, nt b, int axis) { return nt_concat(2, (nt[]){a, b}, axis < 0 ? axis + nt_rank(a) : axis); }
static nt chanv(nt v, int rank)   /* [C] -> [1][C][1..] */
{
    int64_t s[NT_MAXDIM];
    for (int i = 0; i < rank; i++) s[i] = i == 1 ? nt_dim(v, 0) : 1;
    return nt_reshape(v, rank, s);
}

/* ---- layers in torch's layouts ---- */
static nt rpad1(nt x)   /* padding_mode "reflect", 1 voxel on every spatial side */
{
    for (int a = 2; a < nt_rank(x); a++) {
        const int64_t n = nt_dim(x, a);
        x = nt_concat(3, (nt[]){sl(x, a, 1, 2), x, sl(x, a, n - 2, n - 1)}, a);
    }
    return x;
}
/* Conv3d: weight [Co][Ci][k][k][k] named pre.weight, bias pre.bias; refl: reflect padding (k 3), else zeros */
static nt conv(nt x, const char *pre, int64_t co, int k, int stride, int refl, int bias)
{
    int64_t ws[5] = {co, nt_dim(x, 1), k, k, k};
    const int s[3] = {stride, stride, stride}, p0 = refl ? 0 : (k - 1) / 2, p[3] = {p0, p0, p0};
    nt w = P(5, ws, 1 / sqrt((double)(nt_dim(x, 1) * k * k * k)), "%s.weight", pre);
    nt y = nt_conv(refl && k == 3 ? rpad1(x) : x, w, s, p, nullptr, 1);
    return bias ? nt_add(y, chanv(P1(co, 0, cat(pre, ".bias")), 5)) : y;
}
/* ConvTranspose3d k = s = 2: weight [Ci][Co][2][2][2] as a 1^3 conv to Co 8 channels, then the voxel shuffle */
static nt convT2(nt x, const char *pre, int64_t co)
{
    const int64_t ci = nt_dim(x, 1);
    nt w = P(5, (int64_t[]){ci, co, 2, 2, 2}, 1 / sqrt((double)ci), "%s.weight", pre);
    nt w1 = nt_reshape(nt_transpose(nt_reshape(w, 2, (int64_t[]){ci, co * 8}), 0, 1), 5, (int64_t[]){co * 8, ci, 1, 1, 1});
    nt y = nt_pixel_shuffle(nt_conv(x, w1, nullptr, nullptr, nullptr, 1), (int[]){2, 2, 2});
    return nt_add(y, chanv(P1(co, 0, cat(pre, ".bias")), 5));
}
static nt linear(nt x, const char *pre, int64_t out, int bias)   /* Linear: weight [out][in], y = x W^T + b */
{
    const int64_t in = nt_dim(x, -1);
    nt w = P(2, (int64_t[]){out, in}, 1 / sqrt((double)in), "%s.weight", pre);
    nt y = nt_matmul(x, nt_transpose(w, 0, 1));
    return bias ? nt_add(y, P1(out, 0, cat(pre, ".bias"))) : y;
}
static nt ln(nt x, const char *pre) { return nt_layer_norm(x, P1(nt_dim(x, -1), -1, cat(pre, ".weight")), P1(nt_dim(x, -1), 0, cat(pre, ".bias")), 1e-5); }
static nt cln(nt x, const char *pre)   /* LayerNormNd: over the channels of [N][C][...], eps 1e-5 */
{
    nt c = nt_sub(x, nt_mean(x, 2, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 2, 1), 1e-5)));
    return nt_add(nt_mul(y, chanv(P1(nt_dim(x, 1), -1, cat(pre, ".weight")), 5)), chanv(P1(nt_dim(x, 1), 0, cat(pre, ".bias")), 5));
}

/* ---- the encoder ---- */
static nt conv_norm(nt x, const char *pre, int64_t co, int k, int stride, int bias, int relu)   /* ConvDropoutNormReLU */
{
    nt y = cln(conv(x, cat(pre, ".conv"), co, k, stride, !zeropad(), bias), cat(pre, ".norm"));
    return relu ? nt_relu(y) : y;
}
static nt basic_block(nt x, const char *pre, int64_t co, int stride)   /* BasicBlockD */
{
    nt r = x;
    if (stride > 1) r = nt_avg_pool(r, (int[]){2, 2, 2}, nullptr, nullptr);
    if (nt_dim(x, 1) != co) r = conv_norm(r, cat(pre, stride > 1 ? ".skip.1" : ".skip.0"), co, 1, 1, 0, 0);
    nt y = conv_norm(conv_norm(x, cat(pre, ".conv1"), co, 3, stride, 0, 1), cat(pre, ".conv2"), co, 3, 1, 0, 0);
    return nt_relu(nt_add(y, r));
}
/* MixedRopePositionEmbedding: angle[h][t][p] = 2 pi coords[t] . mix[h][p], tiled twice to hd; c [T][3] */
static nt eva_block(nt x, int b, nt c)
{
    char pre[64];
    snprintf(pre, sizeof pre, "blocks.%d", b);
    const int64_t B = nt_dim(x, 0), N = nt_dim(x, 1);
    /* (nt_act_store: the tensors the backward pass reads, precision sites under NWC_TOK_SITES=1) */
    nt qkv = nt_permute(rs(nt_act_store(linear(nt_act_store(ln(x, cat(pre, ".norm1"))), cat(pre, ".attn.qkv"), 3 * EMB, 0)), 5, B, N, (int64_t)3, (int64_t)NHEAD, (int64_t)HD),
                        (int[]){2, 0, 3, 1, 4});
    nt q = rs(sl(qkv, 0, 0, 1), 4, B, (int64_t)NHEAD, N, (int64_t)HD), k = rs(sl(qkv, 0, 1, 2), 4, B, (int64_t)NHEAD, N, (int64_t)HD);
    nt v = rs(sl(qkv, 0, 2, 3), 4, B, (int64_t)NHEAD, N, (int64_t)HD);
    if (qknorm()) {   /* (dinovol's qk_norm: RMSNorm(48, eps 1e-6, weight) over each head's q and k, before RoPE) */
        nt wq = P1(HD, -1, cat(pre, ".attn.q_norm.weight")), wk = P1(HD, -1, cat(pre, ".attn.k_norm.weight"));
        q = nt_mul(nt_mul(q, nt_rsqrt(nt_adds(nt_mean(nt_mul(q, q), 1u << 3, 1), 1e-6))), wq);
        k = nt_mul(nt_mul(k, nt_rsqrt(nt_adds(nt_mean(nt_mul(k, k), 1u << 3, 1), 1e-6))), wk);
    }
    nt mix = P(3, (int64_t[]){NHEAD, HD / 2, 3}, 0.1, "%s.rope_embed.mix_frequencies", pre);
    nt ph = nt_muls(nt_matmul(c, nt_transpose(mix, 1, 2)), 2 * M_PI);   /* [H][T][P] */
    ph = cat2(ph, ph, 2);
    nt sn = nt_sin(ph), cs = nt_cos(ph);
    q = nt_rope_apply(q, sn, cs, NPRE), k = nt_rope_apply(k, sn, cs, NPRE);
    nt a = rs(nt_transpose(nt_attention(q, k, v, nullptr), 1, 2), 3, B, N, (int64_t)EMB);
    a = linear(nt_act_store(a), cat(pre, ".attn.proj"), EMB, 1);
    x = nt_add(x, nt_mul(P1(EMB, -1e-5, cat(pre, ".gamma_1")), a));
    nt m = nt_act_store(linear(nt_act_store(ln(x, cat(pre, ".norm2"))), cat(pre, ".mlp.fc1"), 2 * MLPH, 1));
    m = linear(nt_act_store(nt_mul(nt_silu(sl(m, -1, 0, MLPH)), sl(m, -1, MLPH, 2 * MLPH))), cat(pre, ".mlp.fc2"), EMB, 1);
    return nt_add(x, nt_mul(P1(EMB, -1e-5, cat(pre, ".gamma_2")), m));
}
typedef struct {
    nt x, stem, stage[4], proj, blk0, tok, cls, pt;   /* tok [B][480][g][g][g] normed patch tokens; cls [B][480]; pt [B][T][480] */
    nt pre;   /* the last block's output [B][NPRE + T][480], before the final norm */
} enc_t;
/* ct [B][1][S][S][S] u8, nrm [B][4] (lo, hi, median, 1 / scale); train_from: the first block that trains (0: everything; the
   stem and stages train only at 0; 11: nothing - the outputs detached); mask: null, or U8 [B][T], 1 where the patch token is
   replaced by mask_token (iBOT's masked view) */
static enc_t encode(nt ct, nt nrm, int train_from, nt mask)
{
    enc_t e = {0};
    const int64_t B = nt_dim(ct, 0);
    nt lo = rs(sl(nrm, 1, 0, 1), 5, B, 1, 1, 1, 1), hi = rs(sl(nrm, 1, 1, 2), 5, B, 1, 1, 1, 1);
    nt md = rs(sl(nrm, 1, 2, 3), 5, B, 1, 1, 1, 1), is = rs(sl(nrm, 1, 3, 4), 5, B, 1, 1, 1, 1);
    nt h = e.x = nt_mul(nt_sub(nt_min(nt_max(nt_cast(ct, NT_F32), lo), hi), md), is);
    const char *dp = "down_projection";
    h = e.stem = conv_norm(h, cat(dp, ".stem.convs.0"), 32, 3, 1, 1, 1);
    for (int s = 0; s < 4; s++) {
        for (int b = 0; b < DEP[s]; b++) {
            char pre[128];
            snprintf(pre, sizeof pre, "%s.stages.%d.blocks.%d", dp, s, b);
            h = basic_block(h, pre, CH[s], b == 0 ? ST[s] : 1);
        }
        e.stage[s] = train_from > 0 ? nt_detach(h) : h;
    }
    h = e.proj = conv(h, cat(dp, ".final_proj"), EMB, 1, 1, 0, 1);
    const int64_t g = nt_dim(h, 2), T = g * g * g;
    nt t = nt_transpose(rs(h, 3, B, (int64_t)EMB, T), 1, 2);
    if (mask)
        t = nt_where(rs(mask, 3, B, T, 1), nt_expand(P(3, (int64_t[]){1, 1, EMB}, 1e-6, "mask_token"), 3, (int64_t[]){B, T, EMB}), t);
    nt pre = cat2(P(3, (int64_t[]){1, 1, EMB}, 1e-6, "cls_token"), P(3, (int64_t[]){1, 4, EMB}, 1e-6, "reg_token"), 1);
    t = cat2(nt_expand(pre, 3, (int64_t[]){B, NPRE, EMB}), t, 1);
    float *co = malloc(sizeof(float) * 3 * (size_t)T);
    nt_rope_grid_coords(co, g, g, g);
    nt c = nt_input(NT_F32, 2, (int64_t[]){T, 3}, co);
    free(co);
    for (int b = 0; b < DEPTH; b++) {
        if (b == train_from && b > 0) t = nt_detach(t);
        t = eva_block(t, b, c);
        if (!b) e.blk0 = t;
    }
    e.pre = t;
    t = ln(t, "norm");
    if (train_from > DEPTH) t = nt_detach(t);
    e.cls = rs(sl(t, 1, 0, 1), 2, B, (int64_t)EMB);
    e.pt = sl(t, 1, NPRE, NPRE + T);
    e.tok = rs(nt_transpose(e.pt, 1, 2), 5, B, (int64_t)EMB, g, g, g);
    return e;
}

/* ---- arm B's decoder ---- */
static nt cbl(nt x, const char *pre, int64_t co)   /* conv3 + InstanceNorm (affine) + LeakyReLU(0.01) */
{
    nt y = conv(x, cat(pre, ".conv"), co, 3, 1, 0, 1);
    y = nt_group_norm(y, (int)co, P1(co, -1, cat(pre, ".norm.weight")), P1(co, 0, cat(pre, ".norm.bias")), 1e-5);
    return nt_max(y, nt_muls(y, 0.01));
}
static nt dec_stage(nt h, nt skip, const char *pre, int64_t w)
{
    char a[64], b[64], c[64];
    snprintf(a, sizeof a, "%s.up", pre), snprintf(b, sizeof b, "%s.c0", pre), snprintf(c, sizeof c, "%s.c1", pre);
    h = convT2(h, a, w);
    if (skip) h = cat2(h, skip, 1);
    return cbl(cbl(h, b, w), c, w);
}
static nt decode(const enc_t *e, nt *s1)   /* -> heads [B][2][S][S][S]; s1: the stride-1 features */
{
    nt h = conv(cat2(e->tok, e->stage[3], 1), "dec.bottleneck", 256, 1, 1, 0, 1);
    static const int64_t W[3] = {128, 64, 32};
    for (int i = 0; i < 3; i++) {
        char pre[32];
        snprintf(pre, sizeof pre, "dec.s%d", i);
        h = dec_stage(h, e->stage[2 - i], pre, W[i]);
    }
    *s1 = h;
    return conv(h, "dec.head", 2, 1, 1, 0, 1);
}
/* a 64^3 window of the stride-1 features at the runtime offsets zyx [3] (data: every window one program) -> heads [B][2][256]^3 */
static nt uphr(nt s1, const int32_t *zyx)
{
    const int32_t o[5] = {0, 0, zyx[0], zyx[1], zyx[2]};
    nt w = nt_slice_dyn(s1, nt_input(NT_I32, 1, (int64_t[]){5}, o), (int64_t[]){nt_dim(s1, 0), nt_dim(s1, 1), 64, 64, 64});
    w = dec_stage(dec_stage(w, nullptr, "up.s0", 32), nullptr, "up.s1", 16);
    return conv(w, "up.head", 2, 1, 1, 0, 1);
}
static nt bce(nt x, nt t) { return nt_mean_all(nt_add(nt_sub(nt_relu(x), nt_mul(x, t)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(x))), 1)))); }

/* ---- host side ---- */
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
/* dinovol normalize_robust (no mask, clip 1 / 99) of n bytes: lo, hi, median, 1 / scale from the histogram, numpy's order
   statistics (percentile: linear interpolation; median: the mean of the middle two) */
static double hist_at(const int64_t *h, int64_t k)   /* the k-th smallest value (0-based) */
{
    int64_t c = 0;
    for (int v = 0; v < 256; v++)
        if ((c += h[v]) > k) return v;
    return 255;
}
static double pctl(const int64_t *h, int64_t n, double p)
{
    const double pos = (double)(n - 1) * p / 100;
    const int64_t k = (int64_t)floor(pos);
    const double a = hist_at(h, k), b = k + 1 < n ? hist_at(h, k + 1) : a;
    return a + (b - a) * (pos - (double)k);
}
static void robust(const uint8_t *u, int64_t n, float *o)
{
    int64_t h[256] = {0};
    for (int64_t i = 0; i < n; i++) h[u[i]]++;
    double s1 = 0, s2 = 0;
    int vmin = 255, vmax = 0;
    for (int v = 0; v < 256; v++)
        if (h[v]) s1 += (double)h[v] * v, s2 += (double)h[v] * v * v, vmin = v < vmin ? v : vmin, vmax = v;
    if (zscore()) {   /* (MEGADV_NORM=zscore: no clip, minus the mean, over max(std, 1)) */
        const double mu = s1 / (double)n, var = n > 1 ? (s2 - (double)n * mu * mu) / (double)(n - 1) : 0, sd = sqrt(fmax(var, 0));
        o[0] = 0, o[1] = 255, o[2] = (float)mu, o[3] = (float)(1 / (sd > 1 ? sd : 1));
        return;
    }
    const double lo = pctl(h, n, 1), hi = pctl(h, n, 99);
    /* clipped values: each byte v maps to min(max(v, lo), hi), monotone, so the order statistics are the clipped ones */
#define CL(v) ((v) < lo ? lo : (v) > hi ? hi : (double)(v))
    const double ma = CL(hist_at(h, (n - 1) / 2)), mb = CL(hist_at(h, n / 2)), med = (ma + mb) / 2;
    struct { double d; int64_t c; } dv[256];
    int nd = 0;
    for (int v = 0; v < 256; v++)
        if (h[v]) dv[nd].d = fabs(CL(v) - med), dv[nd].c = h[v], nd++;
    for (int i = 1; i < nd; i++)   /* (insertion sort by deviation: at most 256) */
        for (int j = i; j > 0 && dv[j].d < dv[j - 1].d; j--) {
            const double td = dv[j].d;
            const int64_t tc = dv[j].c;
            dv[j] = dv[j - 1], dv[j - 1].d = td, dv[j - 1].c = tc;
        }
    double mad[2];
    for (int w = 0; w < 2; w++) {
        const int64_t k = w ? n / 2 : (n - 1) / 2;
        int64_t c = 0;
        for (int i = 0; i < nd; i++)
            if ((c += dv[i].c) > k) { mad[w] = dv[i].d; break; }
    }
#undef CL
    double sc = 1.4826 * (mad[0] + mad[1]) / 2;
    if (!(sc >= 1e-6)) {   /* the source's fallbacks: the raw std, half the percentile span, 1 */
        const double sd = sqrt(fmax(0, s2 / (double)n - (s1 / (double)n) * (s1 / (double)n)));
        sc = sd >= 1e-6 ? sd : (hi - lo) / 2 >= 1e-6 ? (hi - lo) / 2 : 1;
    }
    (void)vmin, (void)vmax;
    o[0] = (float)lo, o[1] = (float)hi, o[2] = (float)med, o[3] = (float)(1 / sc);
}
static float *readf(const char *dir, const char *name, int64_t n)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) return nullptr;
    float *v = malloc(sizeof(float) * (size_t)n);
    const size_t got = fread(v, sizeof(float), (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) { free(v); return nullptr; }
    return v;
}
static int cmp(const char *what, const float *a, const float *r, int64_t n, double tol)
{
    double md = 0, mr = 0, se = 0, sr = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - r[i]);
        md = d > md ? d : md, mr = fabs(r[i]) > mr ? fabs(r[i]) : mr, se += d * d, sr += (double)r[i] * r[i];
    }
    const double rel = sqrt(se / (sr > 0 ? sr : 1));
    printf("  %-20s max |d| %.3e (max |ref| %.3e)  rel rms %.3e %s\n", what, md, mr, rel, rel <= tol ? "ok" : "FAIL");
    return rel <= tol;
}
/* the teacher ("t." names) a copy of the student after a checkpoint loads into the student's names: nt_load_pt matches names
   exactly, so teacher.backbone.X and the heads land in X only and the teacher kept its own random init (student = teacher at step
   0, as upstream's continued pretraining); the parameters with no student pair keep theirs. Returns the tensors copied */
static char *COPIED;   /* (teacher_copy: PS indices given the student's values) */
static int teacher_copy(void)
{
    int n = 0;
    for (int j = 0; j < NPS; j++) {
        if (strncmp(PS[j].name, "t.", 2)) continue;
        for (int i = 0; i < NPS; i++)
            if (!strcmp(PS[i].name, PS[j].name + 2) && nt_numel(PS[i].p) == nt_numel(PS[j].p)) {
                float *v = malloc(sizeof *v * (size_t)nt_numel(PS[i].p));
                nt_param_get(PS[i].p, v);
                nt_param_set(PS[j].p, v);
                free(v);
                if (!COPIED) COPIED = calloc(1024, 1);
                COPIED[j] = 1;
                n++;
                break;
            }
    }
    return n;
}
/* after a checkpoint's load and teacher_copy: every parameter, student and teacher, must hold the checkpoint's values, unless its
   name (less "t.") starts with one of NEWP (megadv's own additions, new in both copies: the reconstruction and up-res decoders)
   or MEGADV_NEW_OK's comma list. Fails, not warns: a teacher left at its random init (nt_load_pt matches names exactly) went
   unnoticed behind "1073 parameters not loaded" */
static const char *NEWP[] = {"rec.", "up.", nullptr};
static int new_ok(const char *nm)
{
    for (int i = 0; NEWP[i]; i++)
        if (!strncmp(nm, NEWP[i], strlen(NEWP[i]))) return 1;
    const char *e = getenv("MEGADV_NEW_OK");
    for (const char *q = e; q && *q;) {
        const char *c = strchr(q, ',');
        const size_t l = c ? (size_t)(c - q) : strlen(q);
        if (l && !strncmp(nm, q, l)) return 1;
        q = c ? c + 1 : nullptr;
    }
    return 0;
}
/* max |teacher - student| over every "t." pair, and the largest |student| (MEGADV_CHECK_COPY=1: after the copy, then each of the
   first steps) */
static void teacher_gap(const char *when)
{
    double d = 0, m = 0;
    int np = 0;
    for (int j = 0; j < NPS; j++) {
        if (strncmp(PS[j].name, "t.", 2)) continue;
        for (int i = 0; i < NPS; i++) {
            if (strcmp(PS[i].name, PS[j].name + 2) || nt_numel(PS[i].p) != nt_numel(PS[j].p)) continue;
            const int64_t n = nt_numel(PS[i].p);
            float *a = malloc(sizeof *a * (size_t)n), *b = malloc(sizeof *b * (size_t)n);
            nt_param_get(PS[i].p, a), nt_param_get(PS[j].p, b);
            for (int64_t k = 0; k < n; k++) d = fmax(d, fabs((double)a[k] - b[k])), m = fmax(m, fabs((double)a[k]));
            free(a), free(b);
            np++;
            break;
        }
    }
    fprintf(stderr, "megadv: teacher vs student %s: %d pairs, max |t - s| %.3g (max |s| %.3g)\n", when, np, d, m);
}
static int load_check(const char *who)
{
    int bad = 0;
    for (int i = 0; i < NPS; i++) {
        const int t = !strncmp(PS[i].name, "t.", 2);
        const char *nm = PS[i].name + (t ? 2 : 0);
        int src = i;   /* (a teacher holds the checkpoint's values when the student it was copied from does) */
        if (t) {
            src = -1;
            for (int j = 0; j < NPS && src < 0; j++)
                if (!strcmp(PS[j].name, nm)) src = COPIED && COPIED[i] ? j : -1;
        }
        if ((src >= 0 && nt_pt_loaded(PS[src].p)) || new_ok(nm)) continue;
        if (bad < 40) fprintf(stderr, "%s: parameter '%s' not loaded from the checkpoint%s\n", who, PS[i].name, t && src < 0 ? " (not copied from the student)" : "");
        bad++;
    }
    if (bad) fprintf(stderr, "%s: %d parameters keep their initial values (MEGADV_NEW_OK=prefix,...: allowed as new)\n", who, bad);
    return bad ? -1 : 0;
}
static int load(const char *ckpt)
{
    if (!strcmp(ckpt, "none")) return 0;
    const int n = nt_load_pt(ckpt, "teacher", "backbone.");
    if (n <= 0) { fprintf(stderr, "megadv: cannot load %s\n", ckpt); return -1; }
    fprintf(stderr, "megadv: %d tensors from %s\n", n, ckpt);
    return 0;
}

static int ref(const char *ckpt, const char *dir)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/ct.u8", dir);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "megadv: no %s\n", p); return 1; }
    fseek(f, 0, SEEK_END);
    const int64_t n = ftell(f), S = (int64_t)llround(cbrt((double)n)), g = S / 8, T = g * g * g;
    rewind(f);
    uint8_t *u = malloc((size_t)n);
    if (fread(u, 1, (size_t)n, f) != (size_t)n || S * S * S != n || S % 8) { fprintf(stderr, "megadv: %s is not a cube of 8k\n", p); return 1; }
    fclose(f);
    float nrm[4];
    robust(u, n, nrm);
    const int64_t sh[5] = {1, 1, S, S, S};
    nt_step_begin();   /* (the parameters, then the checkpoint into them) */
    encode(nt_input(NT_U8, 5, sh, u), nt_input(NT_F32, 2, (int64_t[]){1, 4}, nrm), 0, nullptr);
    nt_step_end();
    if (load(ckpt)) return 1;
    const int64_t sz[] = {n, 32 * n, 32 * n, 64 * n / 8, 128 * n / 64, 256 * T, EMB * T, (T + NPRE) * EMB, T * EMB, EMB};
    static const char *nm[] = {"x", "stem", "stage0", "stage1", "stage2", "stage3", "final_proj", "block0", "x_norm_patchtokens", "x_norm_clstoken"};
    float *o[10];
    for (int i = 0; i < 10; i++) o[i] = malloc(sizeof(float) * (size_t)sz[i]);
    nt_step_begin();
    enc_t e = encode(nt_input(NT_U8, 5, sh, u), nt_input(NT_F32, 2, (int64_t[]){1, 4}, nrm), 0, nullptr);
    nt outs[10] = {e.x, e.stem, e.stage[0], e.stage[1], e.stage[2], e.stage[3], e.proj, e.blk0, nt_transpose(rs(e.tok, 3, 1, (int64_t)EMB, T), 1, 2), e.cls};
    for (int i = 0; i < 10; i++) nt_out(outs[i], o[i]);
    nt_step_end();
    printf("megadv ref %s: %lld^3, normalisation lo %g hi %g median %g scale %g\n", dir, (long long)S, nrm[0], nrm[1], nrm[2], 1 / nrm[3]);
    int ok = 1;
    for (int i = 0; i < 10; i++) {
        char fn[64];
        snprintf(fn, sizeof fn, "%s.f32", nm[i]);
        float *r = readf(dir, fn, sz[i]);
        if (!r) { printf("  %-20s (no reference)\n", nm[i]); continue; }
        ok &= cmp(nm[i], o[i], r, sz[i], 1e-3);
        free(r);
    }
    printf("megadv ref: %s\n", ok ? "ok" : "FAIL");
    return !ok;
}

static uint64_t xs(uint64_t *r) { return *r ^= *r << 13, *r ^= *r >> 7, *r ^= *r << 17; }   /* xorshift64 */
static int bench(int argc, char **argv)
{
    const char *ckpt = argv[2], *tr = "frozen";
    int64_t S = 256, B = 1;
    int steps = 10, warm = 3, up = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--uphr")) { up = 1; continue; }
        if (i + 1 >= argc) break;
        if (!strcmp(argv[i], "--side")) S = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--batch")) B = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--train")) tr = argv[++i];
        else if (!strcmp(argv[i], "--steps")) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm")) warm = atoi(argv[++i]);
    }
    const int infer = !strcmp(tr, "infer"), from = !strcmp(tr, "full") ? 0 : !strcmp(tr, "last4") ? 6 : 11;
    if (S % 16 || (up && S < 64)) { fprintf(stderr, "megadv: --side must be a multiple of 16 (64+ with --uphr)\n"); return 2; }
    const int64_t n = S * S * S, sh[5] = {B, 1, S, S, S}, th[5] = {B, 2, S, S, S}, uh[5] = {B, 2, 256, 256, 256};
    /* two random volumes (smoothed bytes, as dvref.py makes) alternated, and random targets: no host work in the timed steps */
    uint8_t *ct[2], *tg = nt_host_alloc((size_t)(2 * B * n)), *tu = up ? nt_host_alloc((size_t)(2 * B * 256 * 256 * 256)) : nullptr;
    float *nrm[2];
    uint64_t r = 0x9e3779b97f4a7c15ull;
#define RNG() xs(&r)
    for (int v = 0; v < 2; v++) {
        ct[v] = nt_host_alloc((size_t)(B * n)), nrm[v] = malloc(sizeof(float) * 4 * (size_t)B);
        for (int64_t i = 0; i < B * n; i++) ct[v][i] = (uint8_t)(64 + (RNG() >> 58) + (RNG() >> 58));
        for (int64_t b = 0; b < B; b++) robust(ct[v] + b * n, n, nrm[v] + 4 * b);
    }
    for (int64_t i = 0; i < 2 * B * n; i++) tg[i] = (uint8_t)(RNG() >> 63);
    for (int64_t i = 0; up && i < 2 * B * 256 * 256 * 256; i++) tu[i] = (uint8_t)(RNG() >> 56);
    nt_step_begin();   /* (every parameter exists before the checkpoint loads and the optimiser starts) */
    {
        enc_t e = encode(nt_input(NT_U8, 5, sh, ct[0]), nt_input(NT_F32, 2, (int64_t[]){B, 4}, nrm[0]), from, nullptr);
        nt s1, hd = decode(&e, &s1);
        (void)hd;
        if (up) (void)uphr(s1, (int32_t[]){0, 0, 0});
    }
    nt_step_end();
    if (load(ckpt)) return 1;
    nt tr_p[1024];
    int ntr = 0;
    for (int i = 0; i < NPS; i++) {
        const char *m = PS[i].name;
        int blk = -1;
        if (!strncmp(m, "blocks.", 7)) blk = atoi(m + 7);
        const int t = !strncmp(m, "dec.", 4) || !strncmp(m, "up.", 3) || from == 0 || (from <= DEPTH && (blk >= from || !strncmp(m, "norm.", 5)));
        if (t) tr_p[ntr++] = PS[i].p;
    }
    int64_t np = 0, nptr = 0;
    for (int i = 0; i < NPS; i++) np += nt_numel(PS[i].p);
    for (int i = 0; i < ntr; i++) nptr += nt_numel(tr_p[i]);
    nt_opt o = {0};
    if (!infer) nt_opt_init(&o, NT_ADAMW, ntr, tr_p), o.lr = 1e-4, o.wd = 0.04;
    double *ts = malloc(sizeof(double) * (size_t)(steps + warm));
    float loss = 0, *y = infer ? nt_host_alloc(sizeof(float) * (size_t)(2 * B * n)) : nullptr;
    double tw = 0;
    for (int it = 0; it < steps + warm; it++) {
        if (it == warm) nt_profile_reset(), tw = now();
        const double t0 = now();
        const int v = it & 1;
        nt_step_begin();
        enc_t e = encode(nt_input_ref(NT_U8, 5, sh, ct[v]), nt_input(NT_F32, 2, (int64_t[]){B, 4}, nrm[v]), infer ? 11 : from, nullptr);
        nt s1, hd = decode(&e, &s1);
        if (infer) nt_out(hd, y);
        else {
            nt l = bce(hd, nt_cast(nt_input_ref(NT_U8, 5, th, tg), NT_F32));
            if (up) {
                const int32_t zyx[3] = {(int32_t)(RNG() % (uint64_t)(S - 63)), (int32_t)(RNG() % (uint64_t)(S - 63)), (int32_t)(RNG() % (uint64_t)(S - 63))};
                nt uo = uphr(s1, zyx), t = nt_cast(nt_input_ref(NT_U8, 5, uh, tu), NT_F32);
                l = nt_add(l, nt_add(nt_mse(sl(uo, 1, 0, 1), nt_muls(sl(t, 1, 0, 1), 1.0 / 255)), bce(sl(uo, 1, 1, 2), nt_cast(nt_gt(sl(t, 1, 1, 2), nt_const(127)), NT_F32))));
            }
            nt g[1024];
            nt_grad(l, ntr, tr_p, g);
            nt_opt_step(&o, g);
            nt_out(l, &loss);
        }
        nt_step_end();
        ts[it] = (now() - t0) * 1e3;
        if (getenv("MEGADV_VERBOSE")) fprintf(stderr, "step %d %.1f ms loss %.5f\n", it, ts[it], loss);
    }
    const double wall = (now() - tw) * 1e3 / steps;
    double mn = 1e30;
    for (int i = warm; i < steps + warm; i++) mn = ts[i] < mn ? ts[i] : mn;
    for (int i = warm; i < steps + warm; i++)   /* (sort the timed steps for the median) */
        for (int j = i + 1; j < steps + warm; j++)
            if (ts[j] < ts[i]) { const double t = ts[i]; ts[i] = ts[j], ts[j] = t; }
    const double med = ts[warm + steps / 2], mvox = (double)(B * n) / (med * 1e-3) / 1e6;
#undef RNG
    printf("megadv bench %s B %lld side %lld%s: params %.1fM (trained %.1fM) step ms min %.1f med %.1f mean %.1f  %.2f Mvox/s",
           tr, (long long)B, (long long)S, up ? " +uphr" : "", (double)np / 1e6, infer ? 0.0 : (double)nptr / 1e6, mn, med, wall, mvox);
    if (infer) printf("  volume (50%% overlap) %.2f Mvox/s", mvox / 8);
    else printf("  loss %.5f", loss);
    printf("\n");
    return 0;
}

/* ---- the SSL step (mega M2/M3: DINOVOL's pretraining continued) ----
   ScrollPrize/dinovol a72fda2 dinovol_2/{pretrain.py, loss/ (dino_clstoken, ibot_patch, koleo), model/model.py} with the checkpoint's config (centering
   sinkhorn_knopp, 131072 prototypes, student temperature 0.1, teacher 0.04 -> 0.07, KoLeo, no gram), plus mega's terms: masked
   reconstruction and the up-res pretext. One program a run: every view shape, the masked-token count and the window size are
   fixed; masks, gather indices, weights, temperatures and the EMA momentum are inputs. */
static int64_t KD = 65536, KI = 16384;   /* the DINO and iBOT heads' prototypes (--dproto, --iproto; the checkpoint's are 131072: mega's
                                            step uses fewer, initialised from a subset of them) */
/* DINOHead: Linear-GELU-Linear-GELU-Linear to the bottleneck, L2-normalised, then the weight-normed last layer (W = g v / |v|
   a row: parametrizations.weight.original0 g [K][1], original1 v [K][bott]) -> logits [N][K] */
static nt dhead(nt x, const char *pre, int64_t bott)
{
    const int64_t K = !strncmp(pre, "dino", 4) ? KD : KI;
    nt h = nt_gelu_erf(linear(x, cat(pre, ".mlp.0"), 2048, 1));
    h = nt_gelu_erf(linear(h, cat(pre, ".mlp.2"), 2048, 1));
    h = linear(h, cat(pre, ".mlp.4"), bott, 1);
    h = nt_mul(h, nt_rsqrt(nt_adds(nt_sum(nt_square(h), 2, 1), 1e-24)));
    nt g = P(2, (int64_t[]){K, 1}, -1, "%s.last_layer.parametrizations.weight.original0", pre);
    nt v = P(2, (int64_t[]){K, bott}, 0.02, "%s.last_layer.parametrizations.weight.original1", pre);
    return nt_matmul(h, nt_transpose(nt_mul(v, nt_mul(g, nt_rsqrt(nt_sum(nt_square(v), 2, 1)))), 0, 1));
}
/* sinkhorn_knopp_teacher (dinovol_2 / DINOv2, 3 iterations) on teacher logits t [N][K], itemp 1 / temperature [1][1], over every
   replica's rows (data parallel: the sums all-reduced, as upstream's dist.all_reduce; nt_allreduce is the mean, times R the sum):
   Q = exp(t / temp) / its total, then per iteration each prototype's column scaled to 1 / K, each row to 1 / B; the rows of Q B
   (summing to 1) are the targets, no gradient. rw [N][1]: which rows are real (iBOT's padding rows 0: out of every sum, B their
   count over the replicas, upstream's n_masked_patches), or nullptr. exp's argument less one constant common to the replicas
   (their maxima's mean), which the total cancels. A micro-batch's own rows only: micro-batches run one after another. */
static nt sinkhorn(nt t, nt itemp, nt rw)
{
    const double R = (double)nt_devices();
    const int64_t N = nt_dim(t, 0), K = nt_dim(t, 1);
    nt z = nt_mul(nt_detach(t), itemp);
    nt E = nt_exp(nt_sub(z, nt_allreduce(nt_amax(z, 3, 1))));
    if (rw) E = nt_mul(E, rw);
    nt Bt = rw ? nt_muls(nt_allreduce(nt_sum(rw, 3, 1)), R) : nt_reshape(nt_const(R * (double)N), 2, (int64_t[]){1, 1});
    E = nt_div(E, nt_muls(nt_allreduce(nt_sum(E, 3, 1)), R));
    for (int it = 0; it < 3; it++) {
        E = nt_div(E, nt_muls(nt_allreduce(nt_sum(E, 1, 1)), R * (double)K));
        E = nt_div(E, nt_mul(nt_adds(nt_sum(E, 2, 1), 1e-30), Bt));
    }
    return nt_detach(nt_mul(E, Bt));
}
/* DINO's centered teacher targets (dinovol_2 softmax_center_teacher): softmax((t - center) / temp) over the prototypes, the center
   [1][K] an EMA (momentum 0.9, once an optimiser step) of the teacher logits' mean over the step's samples (*bc, this micro-batch's,
   all-reduced over the replicas): independent of the batch, unlike Sinkhorn over a micro-batch's few rows */
static nt CTR, CACC;   /* DINO's center [1][KD] (made once: nt_state makes a new tensor each call) and, in train with micro-batches, their sum */
static nt centered(nt t, nt itemp, nt ctr, nt *bc)
{
    nt td = nt_detach(t);
    *bc = nt_allreduce(nt_muls(nt_sum(td, 1, 1), 1.0 / (double)nt_dim(t, 0)));
    return nt_detach(nt_softmax(nt_mul(nt_sub(td, ctr), itemp), 1));
}
/* sum over rows of sum_j p_ij log_softmax(s / 0.1)_ij (the student temperature), each row weighted by w [N][1] or not */
static nt pce(nt p, nt s, nt w)
{
    nt r = nt_sum(nt_mul(p, nt_log_softmax(nt_muls(s, 10), 1)), 2, 1);
    return nt_sum_all(w ? nt_mul(r, w) : r);
}
/* KoLeo on x [n][D] (n >= 2): -mean log of each L2-normalised row's distance to its nearest other row */
static nt koleo(nt x)
{
    const int64_t n = nt_dim(x, 0);
    x = nt_mul(x, nt_rsqrt(nt_adds(nt_sum(nt_square(x), 2, 1), 1e-16)));
    nt eye = nt_cast(nt_eq(rs(nt_arange(n), 2, n, 1), rs(nt_arange(n), 2, 1, n)), NT_F32);
    nt m = nt_amax(nt_sub(nt_matmul(x, nt_transpose(x, 0, 1)), nt_muls(eye, 4)), 2, 0);   /* the largest other dot product */
    return nt_neg(nt_mean_all(nt_log(nt_adds(nt_sqrt(nt_adds(nt_relu(nt_adds(nt_muls(m, -2), 2)), 1e-16)), 1e-8))));
}
static nt grad_diff(nt a, nt b)   /* gradient-difference loss: the mean |finite difference| mismatch along the 3 spatial axes */
{
    nt l = nullptr;
    for (int ax = 2; ax < 5; ax++) {
        const int64_t n = nt_dim(a, ax);
        nt da = nt_sub(sl(a, ax, 1, n), sl(a, ax, 0, n - 1)), db = nt_sub(sl(b, ax, 1, n), sl(b, ax, 0, n - 1));
        nt t = nt_mean_all(nt_abs(nt_sub(da, db)));
        l = l ? nt_add(l, t) : t;
    }
    return l;
}
/* the masked-reconstruction decoder: tokens to 128 at stride 8, then up through the stride 4 / 2 / 1 stage outputs (widths 64,
   32, 32) -> the stride-1 features (s1) and the intensity [B][1][S]^3 */
static nt recon(const enc_t *e, nt *s1)
{
    nt h = conv(e->tok, "rec.in", 128, 1, 1, 0, 1);
    static const int64_t W[3] = {64, 32, 32};
    for (int i = 0; i < 3; i++) {
        char pre[32];
        snprintf(pre, sizeof pre, "rec.s%d", i);
        h = dec_stage(h, e->stage[2 - i], pre, W[i]);
    }
    *s1 = h;
    return conv(h, "rec.head", 1, 1, 1, 0, 1);
}
typedef struct {
    int64_t B, S, s, L, M;   /* batch, global side, local side, local views, masked tokens a global view (padded) */
    int from, dino, ibot, kol, rec, up, loc, tea;   /* the student's first trained block; the terms on */
    int clssk;   /* DINO's targets by Sinkhorn over the replicas' rows (--cls-sk), else centered (the default) */
    int cr;      /* MEGADV_CROPS=2: the student on global view cr - 1 alone (and its half of the locals), 0 both (ssl_graph) */
} sslc;
typedef struct {   /* one step's host data */
    uint8_t *g, *l, *mask, *ut;   /* globals [2B][S^3] (view-major), locals [LB][s^3], masks [2B][T], up-res target [B][256^3] */
    float *gn, *ln, *w, *uw, it, mom;   /* robust stats [2B][4], [LB][4]; iBOT weights [N]; up-res weights [B]; 1 / temp; EMA */
    int32_t *is, *itk, zyx[3];   /* iBOT gathers [N][480] into the student's and the teacher's patch tokens; the up-res window */
} sslb;
typedef struct {
    nt loss, dino, ibot, kol, rec, up;
    nt dent, dhit, ient, ihit, bc;   /* teacher-collapse stats: the mean entropy of the teacher's targets; which prototypes are a row's argmax [1][K]; DINO, iBOT; bc: the batch's teacher-logit mean for the DINO center's update (centering) */
    nt duse, iuse, sstd, tstd;   /* MEGADV_STATS (ssl): prototypes used [K]; student / teacher feature std over the tokens */
} ssll;
/* the mean entropy of the target rows p [N][K] (each weighted by w [N][1] or not), and 1 for each prototype that is the argmax of a
   row (of weight > 0) [1][K], 0 else; no gradient. (Not the mean distribution's perplexity: Sinkhorn's targets have equal columns by
   construction, so it is 1 whatever the teacher does.) */
static void tstats(nt p, nt w, nt *ent, nt *hit)
{
    nt h = nt_neg(nt_sum(nt_mul(p, nt_log(nt_adds(p, 1e-30))), 2, 1));   /* [N][1] */
    nt sw = w ? nt_adds(nt_sum_all(w), 1e-12) : nt_const((double)nt_dim(p, 0));
    *ent = nt_div(nt_sum_all(w ? nt_mul(h, w) : h), sw);
    nt top = nt_cast(nt_eq(p, nt_amax(p, 2, 1)), NT_F32);   /* [N][K] */
    if (w) top = nt_mul(top, nt_cast(nt_gt(w, nt_const(0)), NT_F32));
    *hit = nt_amax(top, 1, 1);
}
static int STATS;   /* MEGADV_STATS=1: collapse statistics (below) each step, a second graph */
/* the prototypes that are some row's argmax ([K], > 0 used); the entropies are tstats' */
static nt argused(nt p) { return nt_sum(nt_cast(nt_eq(p, nt_amax(p, 2, 1)), NT_F32), 1, 0); }
/* tokens x [..][T][D]: the std over the tokens of each feature, averaged over the features (dimensional collapse: towards 0) */
static nt fstd(nt x)
{
    const int64_t D = nt_dim(x, -1), R = nt_numel(x) / D;
    x = rs(nt_detach(x), 2, R, D);
    nt c = nt_sub(x, nt_muls(nt_sum(x, 1, 1), 1.0 / (double)R));
    return nt_muls(nt_sum_all(nt_sqrt(nt_muls(nt_sum(nt_square(c), 1, 1), 1.0 / (double)R))), 1.0 / (double)D);
}
/* the step at one replica's batch B (data parallel: NWC_DEVICES; every per-sample input split by nt_input_split). Views are
   sample-major: global row 2 b + v, local row L b + l, iBOT row (2 b + v) M + j; the iBOT gathers index the replica's own rows */
static ssll ssl_graph(const sslc *c, const sslb *d)
{
    ssll o = {0};
    const int64_t Bg = c->B, B = Bg / nt_devices(), S = c->S, s = c->s, L = c->L, G = S / 8, T = G * G * G, N = 2 * B * c->M;
    const int64_t gs[5] = {2 * Bg, 1, S, S, S}, ls[5] = {L * Bg, 1, s, s, s};
    nt mask = nt_input_split(NT_U8, 2, (int64_t[]){2 * Bg, T}, d->mask);
    nt gnr = nt_input_split(NT_F32, 2, (int64_t[]){2 * Bg, 4}, d->gn), gin = nt_input_split(NT_U8, 5, gs, d->g);
    /* MEGADV_CROPS=2 (c->cr 1 or 2): the step in two programs, the student on one global view each (and half the locals), the
       gradients summed. Every term is a sum over the student's views against targets of the teacher's (no gradient: run whole in
       each), so the sum is the whole step's loss: DINO each global against the other's targets, the locals against both;
       iBOT a view's own rows; rec's L1 over a view's masked voxels, divided by both views' count; up-res on view 0; KoLeo needs
       B >= 2 (off). Every [2B]-row volume of the student halves (megadv M3: [2,32,192^3] f32 1.8 GB each) */
    const int cv = c->cr - 1;
    if (c->cr && (B != 1 || nt_devices() != 1)) fprintf(stderr, "megadv: MEGADV_CROPS=2 needs a batch of 1 on one device\n"), exit(2);
    nt smask = cv >= 0 ? sl(mask, 0, cv, cv + 1) : mask, sgnr = cv >= 0 ? sl(gnr, 0, cv, cv + 1) : gnr;
    enc_t e = encode(cv >= 0 ? sl(gin, 0, cv, cv + 1) : gin, sgnr, c->from, c->ibot || c->rec ? smask : nullptr);
    nt zero = nt_const(0);
    o.loss = o.dino = o.ibot = o.kol = o.rec = o.up = o.sstd = o.tstd = zero;   /* (dent, ient, the uses: null when off) */
    if (STATS) o.sstd = fstd(e.pt);
    nt itemp = nt_input(NT_F32, 2, (int64_t[]){1, 1}, &d->it);
    if (c->tea && (c->dino || c->ibot)) {
        /* (MEGADV_CROPS=2: the teacher once a step, in view 0's program; its targets kept in state for view 1's: DINO's [2B][K]
           and view 1's iBOT rows [M][K]. The teacher's weights change only after view 1's program (the EMA), so they are the
           same values. megadv M3 on a 5060 Ti: its second pass was ~170 ms of attention and the 192^3 encoder on both views.
           MEGADV_TEACHER_ONCE=0: in both programs) */
        static nt TPC, TPP;
        const int once = cv >= 0 && !(getenv("MEGADV_TEACHER_ONCE") && !strcmp(getenv("MEGADV_TEACHER_ONCE"), "0"));
        nt pc = nullptr, pp = nullptr;
        enc_t te = {0};
        if (once && cv == 1) {
            pc = c->dino ? TPC : nullptr, pp = c->ibot ? TPP : nullptr;
            if ((c->dino && !pc) || (c->ibot && !pp)) fprintf(stderr, "megadv: MEGADV_CROPS=2: view 1's program before view 0's\n"), exit(2);
        } else {
        PFX = "t.";
        te = encode(gin, gnr, DEPTH + 1, nullptr);
        if (c->dino) {
            nt tl = dhead(te.cls, "dino_head", 384);   /* [2B][K] */
            pc = c->clssk ? sinkhorn(tl, itemp, nullptr) : centered(tl, itemp, CTR ? CTR : (CTR = nt_state("dino_center", 2, (int64_t[]){1, KD})), &o.bc);
        }
        if (c->ibot) {
            nt rw = nt_cast(nt_gt(nt_input_split(NT_F32, 2, (int64_t[]){2 * Bg * c->M, 1}, d->w), nt_const(0)), NT_F32);
            pp = sinkhorn(dhead(rs(nt_gather(rs(te.pt, 1, 2 * B * T * EMB), nt_input_split(NT_I32, 2, (int64_t[]){2 * Bg * c->M, EMB}, d->itk)), 2, N, (int64_t)EMB),
                                "ibot_head", 256), itemp, rw);   /* [N][K] */
        }
        PFX = "";
        if (once) {
            if (pc) {
                if (!TPC) TPC = nt_state("crop.teacher.dino", 2, (int64_t[]){nt_dim(pc, 0), nt_dim(pc, 1)});
                nt_assign(TPC, pc);
            }
            if (pp) {
                if (!TPP) TPP = nt_state("crop.teacher.ibot", 2, (int64_t[]){c->M, nt_dim(pp, 1)});
                nt_assign(TPP, sl(pp, 0, c->M, 2 * c->M));
            }
        }
        }
        if (STATS && te.pt) {
            o.tstd = fstd(te.pt);
            if (pc) o.duse = argused(pc);
            if (pp) o.iuse = argused(pp);
        }
        if (c->dino) {   /* each global against the other's targets; each local against both; over the 2 + 2 L terms */
            nt p3 = rs(pc, 3, B, 2, KD);
            nt sg = dhead(e.cls, "dino_head", 384),
               psw = cv >= 0 ? rs(sl(p3, 1, 1 - cv, 2 - cv), 2, B, KD) : rs(cat2(sl(p3, 1, 1, 2), sl(p3, 1, 0, 1), 1), 2, 2 * B, KD);
            nt l = pce(psw, sg, nullptr);
            const int64_t l0 = cv > 0 ? L / 2 : 0, Lc = cv < 0 ? L : cv == 0 ? L / 2 : L - L / 2;   /* (crops: this view's share of the locals) */
            if (c->loc && Lc) {
                nt lin = nt_input_split(NT_U8, 5, ls, d->l), lnr = nt_input_split(NT_F32, 2, (int64_t[]){L * Bg, 4}, d->ln);
                if (cv >= 0) lin = sl(lin, 0, l0, l0 + Lc), lnr = sl(lnr, 0, l0, l0 + Lc);
                enc_t le = encode(lin, lnr, c->from, nullptr);
                nt ps = rs(nt_expand(nt_sum(p3, 2, 1), 3, (int64_t[]){B, Lc, KD}), 2, Lc * B, KD);
                /* (a local view's CLS through local_cls_norm, not the final norm: the checkpoint's backbone.local_cls_norm, a
                   parameter newer upstream code trains for that alone; MEGADV_LOCAL_CLS_NORM=0: the final norm) */
                const char *lc = getenv("MEGADV_LOCAL_CLS_NORM");
                nt lcls = lc && !strcmp(lc, "0") ? le.cls : rs(ln(sl(le.pre, 1, 0, 1), "local_cls_norm"), 2, nt_dim(le.cls, 0), (int64_t)EMB);
                l = nt_add(l, pce(ps, dhead(lcls, "dino_head", 384), nullptr));
            }
            o.dino = nt_muls(l, -1.0 / (double)B / (double)(2 + 2 * (c->loc ? L : 0)));
        }
        if (c->dino && cv <= 0) tstats(pc, nullptr, &o.dent, &o.dhit);
        if (c->ibot) {
            nt w = nt_input_split(NT_F32, 2, (int64_t[]){2 * Bg * c->M, 1}, d->w);
            if (cv <= 0) tstats(pp, w, &o.ient, &o.ihit);
            if (cv >= 0) {   /* (this view's rows; its indices into its own tokens: view cv's rows less cv T EMB, ibot_rows) */
                static int32_t *isv;
                static int64_t nisv;
                const int64_t ne = c->M * EMB;
                if (nisv < ne) free(isv), isv = malloc((size_t)ne * sizeof *isv), nisv = ne;
                for (int64_t j = 0; j < ne; j++) isv[j] = d->is[cv * ne + j] - (int32_t)(cv * T * EMB);
                nt sp = dhead(rs(nt_gather(rs(e.pt, 1, T * EMB), nt_input(NT_I32, 2, (int64_t[]){c->M, EMB}, isv)), 2, c->M, (int64_t)EMB), "ibot_head", 256);
                nt ppv = once && cv == 1 ? pp : sl(pp, 0, cv * c->M, (cv + 1) * c->M);
                o.ibot = nt_muls(pce(ppv, sp, sl(w, 0, cv * c->M, (cv + 1) * c->M)), -1.0 / (double)(2 * B));
            } else {
                nt sp = dhead(rs(nt_gather(rs(e.pt, 1, 2 * B * T * EMB), nt_input_split(NT_I32, 2, (int64_t[]){2 * Bg * c->M, EMB}, d->is)), 2, N, (int64_t)EMB), "ibot_head", 256);
                o.ibot = nt_muls(pce(pp, sp, w), -1.0 / (double)(2 * B));
            }
        }
    }
    if (c->kol && B >= 2 && cv < 0) {
        nt c3 = rs(e.cls, 3, B, 2, (int64_t)EMB);
        o.kol = nt_add(koleo(rs(sl(c3, 1, 0, 1), 2, B, (int64_t)EMB)), koleo(rs(sl(c3, 1, 1, 2), 2, B, (int64_t)EMB)));
    }
    nt s1 = nullptr;
    if (c->rec || c->up) {
        nt y = recon(&e, &s1);
        if (c->rec) {   /* L1 on the voxels under masked tokens: the token mask up 8x a side */
            const int64_t V = cv >= 0 ? B : 2 * B;
            nt vm = rs(nt_expand(rs(nt_cast(smask, NT_F32), 8, V, 1, G, 1, G, 1, G, 1), 8, (int64_t[]){V, 1, G, 8, G, 8, G, 8}), 5, V, 1, S, S, S);
            /* (the count over both views: 512 voxels a masked token) */
            nt cnt = cv >= 0 ? nt_muls(nt_sum_all(nt_cast(mask, NT_F32)), 512) : nt_sum_all(vm);
            o.rec = nt_div(nt_sum_all(nt_mul(nt_abs(nt_sub(y, nt_detach(e.x))), vm)), nt_adds(cnt, 1));
        }
    }
    if (c->up && cv == 0) {   /* (view 0's: the first program's) */
        nt u = sl(uphr(s1, d->zyx), 1, 0, 1);
        nt q = sl(gnr, 0, 0, 1), md = rs(sl(q, 1, 2, 3), 5, B, 1, 1, 1, 1), is = rs(sl(q, 1, 3, 4), 5, B, 1, 1, 1, 1);
        nt t = nt_mul(nt_sub(nt_cast(nt_input_split(NT_U8, 5, (int64_t[]){Bg, 1, 256, 256, 256}, d->ut), NT_F32), md), is);
        nt uw = rs(nt_input_split(NT_F32, 1, (int64_t[]){Bg}, d->uw), 5, B, 1, 1, 1, 1);
        o.up = nt_add(nt_mean_all(nt_mul(nt_abs(nt_sub(u, t)), uw)), grad_diff(nt_mul(u, uw), nt_mul(t, uw)));
    } else if (c->up && cv < 0) {   /* a 64^3 window of global view 0's stride-1 features to 256^3 against the 2.4 um target, normalised as the view */
        const int64_t C1 = nt_dim(s1, 1);
        nt u = sl(uphr(sl(rs(s1, 5, B, 2 * C1, S, S, S), 1, 0, C1), d->zyx), 1, 0, 1);
        nt q = rs(sl(rs(gnr, 3, B, 2, 4), 1, 0, 1), 2, B, 4), md = rs(sl(q, 1, 2, 3), 5, B, 1, 1, 1, 1), is = rs(sl(q, 1, 3, 4), 5, B, 1, 1, 1, 1);
        nt t = nt_mul(nt_sub(nt_cast(nt_input_split(NT_U8, 5, (int64_t[]){Bg, 1, 256, 256, 256}, d->ut), NT_F32), md), is);
        nt uw = rs(nt_input_split(NT_F32, 1, (int64_t[]){Bg}, d->uw), 5, B, 1, 1, 1, 1);
        o.up = nt_add(nt_mean_all(nt_mul(nt_abs(nt_sub(u, t)), uw)), grad_diff(nt_mul(u, uw), nt_mul(t, uw)));
    }
    o.loss = nt_add(nt_add(nt_add(o.dino, o.ibot), nt_add(nt_muls(o.kol, 0.1), o.rec)), o.up);
    return o;
}
/* --data DIR: real views, mega tools/sslbatches.py's B 1 batches DIR/b%05d.bin.zst (layout.json: globals u8 [1][2][192^3] at 0,
   stats, locals u8 [1][4][96^3] at 14155808, masks u8 [1][2][T] at 17694752, xres, upoff i32 [1][3] at 17722401, uptgt u8 [1][256^3]
   at 17722413, upw f32 at 34499629; 34499633 bytes), batch it % n each step. The robust statistics are computed here as for the
   synthetic views; the iBOT rows are the first M of each view's masked tokens in a seeded random order (fewer: the rest weight 0) */
static int feed(const char *dir, int it, const sslc *c, sslb *b, uint64_t *rng)
{
    enum { NB = 34499633, OG = 0, OL = 14155808, OM = 17694752, OU = 17722401, OT = 17722413, OW = 34499629 };
    static uint8_t *raw, *buf;
    static int nfile = -1;
    char p[1024];
    if (nfile < 0) {
        for (nfile = 0;; nfile++) {
            snprintf(p, sizeof p, "%s/b%05d.bin.zst", dir, nfile);
            FILE *f = fopen(p, "rb");
            if (!f) break;
            fclose(f);
        }
        if (!nfile) return fprintf(stderr, "megadv ssl: no %s/b00000.bin.zst\n", dir), -1;
        buf = malloc(NB), raw = malloc(64u << 20);
        fprintf(stderr, "megadv ssl: %d real batches in %s\n", nfile, dir);
    }
    if (c->B != 1 || c->S != 192 || c->s != 96 || c->L != 4) return fprintf(stderr, "megadv ssl --data: B 1, 192^3 globals, 4 96^3 locals\n"), -1;
    snprintf(p, sizeof p, "%s/b%05d.bin.zst", dir, (int)(((uint64_t)it + seed() * 7919) % (uint64_t)nfile));
    FILE *f = fopen(p, "rb");
    if (!f) return fprintf(stderr, "megadv ssl: cannot open %s\n", p), -1;
    const size_t nr = fread(raw, 1, 64u << 20, f);
    fclose(f);
    const size_t nd = ZSTD_decompress(buf, NB, raw, nr);
    if (ZSTD_isError(nd) || nd != NB) return fprintf(stderr, "megadv ssl: %s: not %d bytes of zstd\n", p, NB), -1;
    const int64_t S = c->S, n = S * S * S, ln = c->s * c->s * c->s, G = S / 8, T = G * G * G;
    memcpy(b->g, buf + OG, (size_t)(2 * n)), memcpy(b->l, buf + OL, (size_t)(4 * ln)), memcpy(b->mask, buf + OM, (size_t)(2 * T));
    for (int64_t i = 0; i < 2; i++) robust(b->g + i * n, n, b->gn + 4 * i);
    for (int64_t i = 0; i < 4; i++) robust(b->l + i * ln, ln, b->ln + 4 * i);
    int32_t uo[3];
    memcpy(uo, buf + OU, sizeof uo), memcpy(b->ut, buf + OT, (size_t)256 * 256 * 256), memcpy(&b->uw[0], buf + OW, sizeof(float));
    for (int k = 0; k < 3; k++) b->zyx[k] = uo[k] < 0 ? 0 : uo[k] > S - 64 ? (int32_t)(S - 64) : uo[k];
    int64_t *ord = malloc(sizeof *ord * (size_t)T);
    for (int64_t v = 0; v < 2; v++) {
        int64_t m = 0;
        for (int64_t t = 0; t < T; t++)
            if (b->mask[v * T + t]) ord[m++] = t;
        for (int64_t k = m - 1; k > 0; k--) { const int64_t j = (int64_t)(xs(rng) % (uint64_t)(k + 1)), x = ord[k]; ord[k] = ord[j], ord[j] = x; }
        const int64_t u = m < c->M ? m : c->M;
        for (int64_t j = 0; j < c->M; j++) {
            const int64_t t = j < u ? ord[j] : 0, row = v * c->M + j;
            for (int64_t e = 0; e < EMB; e++)
                b->is[row * EMB + e] = (int32_t)((v * T + t) * EMB + e), b->itk[row * EMB + e] = (int32_t)(((1 - v) * T + t) * EMB + e);
            b->w[row] = j < u ? 1.0f / (float)u : 0.0f;
        }
    }
    free(ord);
    return 0;
}
/* R0, the 16 GB recipe, the default of ssl and train where unset (each overridden by setting it; NWC_ATTN_FP8=0 /
   NWC_ATTN_FP8_BWD=0 / MEGADV_CROPS=0: off): every large temporary that can be stored bf16, a direct conv's output too (NWC_STORE_BF16=0.000001: a threshold of 1 byte;
   256 MB was 3581 ms a step, 100 3490, 50 3458, every one 3363, -6.1 %, reconstruction within 0.02 % of 256's on two seeds:
   a7da's jobs 546 / 547);
   the attention's P V forward and its backward's dV and dP in block-scaled e4m3 (NWC_ATTN_FP8=1, NWC_ATTN_FP8_SPLIT=pv,
   NWC_ATTN_FP8_BWD=1); each micro-batch as two programs, one global view each (MEGADV_CROPS=2: a batch of 1 on one device, not
   with MEGADV_OPT_APART). megadv M3 on a 16 GB RTX 5060 Ti: 12.9 % a step faster than bf16 on the same host, reconstruction
   within the accept rule on two seeds (a7da's acc jobs) */
static void r0_defaults(int64_t B)
{
    setenv("NWC_STORE_BF16", "0.000001", 0);
    setenv("NWC_ATTN_FP8", "1", 0), setenv("NWC_ATTN_FP8_SPLIT", "pv", 0), setenv("NWC_ATTN_FP8_BWD", "1", 0);
    if (B == 1 && nt_devices() == 1 && !getenv("MEGADV_OPT_APART")) setenv("MEGADV_CROPS", "2", 0);
}

static int ssl(int argc, char **argv)
{
    const char *ckpt = argv[2];
    sslc c = {.B = 1, .S = 192, .s = 96, .L = 4, .dino = 1, .ibot = 1, .kol = 1, .rec = 1, .up = 1, .loc = 1, .tea = 1};
    double mr = 0.5;
    int64_t cap = 4096;   /* (--icap N: at most N masked tokens a step, the iBOT loss on a random subset of them; 0: all) */
    int steps = 6, warm = 2;
    STATS = getenv("MEGADV_STATS") && strcmp(getenv("MEGADV_STATS"), "0");
    const char *tr = "full", *data = nullptr;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--cls-sk")) c.clssk = 1;
        else if (i + 1 >= argc) break;
        else if (!strcmp(argv[i], "--batch")) c.B = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--gside")) c.S = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--lside")) c.s = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--nlocal")) c.L = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--mask")) mr = atof(argv[++i]);
        else if (!strcmp(argv[i], "--icap")) cap = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--dproto")) KD = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--iproto")) KI = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--data")) data = argv[++i];
        else if (!strcmp(argv[i], "--train")) tr = argv[++i];
        else if (!strcmp(argv[i], "--steps")) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm")) warm = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--off")) {
            const char *o = argv[++i];
            c.dino &= !strstr(o, "dino"), c.ibot &= !strstr(o, "ibot"), c.kol &= !strstr(o, "koleo"), c.rec &= !strstr(o, "rec");
            c.up &= !strstr(o, "up"), c.loc &= !strstr(o, "local"), c.tea &= !strstr(o, "teacher");
        }
    }
    c.from = !strcmp(tr, "full") ? 0 : !strcmp(tr, "last6") ? 4 : !strcmp(tr, "last4") ? 6 : -1;
    if (c.from < 0 || c.S % 16 || c.s % 16 || (c.up && c.S < 64)) { fprintf(stderr, "megadv ssl: --train full|last6|last4, sides multiples of 16, --gside 64+ with up\n"); return 2; }
    const int64_t B = c.B, S = c.S, s = c.s, L = c.L, G = S / 8, T = G * G * G, n = S * S * S, ln = s * s * s;
    int64_t Mm = (int64_t)(mr * (double)T + 0.5);   /* masked tokens a global view; c.M of them in the iBOT loss */
    if (Mm < 1) Mm = 1;
    c.M = cap > 0 && 2 * B * Mm > cap ? cap / (2 * B) : Mm;
    if (c.M < 1) c.M = 1;
    const int64_t N = 2 * B * c.M, un = (int64_t)256 * 256 * 256, Br = B / nt_devices();
    if (B % nt_devices()) { fprintf(stderr, "megadv ssl: --batch %lld over %d replicas\n", (long long)B, nt_devices()); return 2; }
    r0_defaults(B);
    /* two sets of random views alternated (smoothed bytes), random block-free masks of exactly M tokens, their gathers */
    sslb d[2];
    uint64_t r = 0x9e3779b97f4a7c15ull ^ seed() * 0xbf58476d1ce4e5b9ull;
#define RNG() xs(&r)
    for (int v = 0; v < 2; v++) {
        sslb *b = &d[v];
        b->g = nt_host_alloc((size_t)(2 * B * n)), b->l = nt_host_alloc((size_t)(L * B * ln + 1)), b->mask = nt_host_alloc((size_t)(2 * B * T));
        b->ut = nt_host_alloc((size_t)(B * un));
        b->gn = malloc(sizeof(float) * 4 * (size_t)(2 * B)), b->ln = malloc(sizeof(float) * 4 * (size_t)(L * B + 1));
        b->w = nt_host_alloc(sizeof(float) * (size_t)N), b->uw = malloc(sizeof(float) * (size_t)B);
        b->is = nt_host_alloc(sizeof(int32_t) * (size_t)(N * EMB)), b->itk = nt_host_alloc(sizeof(int32_t) * (size_t)(N * EMB));
        for (int64_t i = 0; i < 2 * B * n; i++) b->g[i] = (uint8_t)(64 + (RNG() >> 58) + (RNG() >> 58));
        for (int64_t i = 0; i < L * B * ln; i++) b->l[i] = (uint8_t)(64 + (RNG() >> 58) + (RNG() >> 58));
        for (int64_t i = 0; i < B * un; i++) b->ut[i] = (uint8_t)(RNG() >> 56);
        for (int64_t i = 0; i < 2 * B; i++) robust(b->g + i * n, n, b->gn + 4 * i);
        for (int64_t i = 0; i < L * B; i++) robust(b->l + i * ln, ln, b->ln + 4 * i);
        memset(b->mask, 0, (size_t)(2 * B * T));
        int64_t *ord = malloc(sizeof *ord * (size_t)Mm);
        for (int64_t vb = 0; vb < 2 * B; vb++) {   /* Mm masked tokens in the order drawn; iBOT on the first M (a random subset) */
            for (int64_t k = 0; k < Mm;) {
                const int64_t t = (int64_t)(RNG() % (uint64_t)T);
                if (!b->mask[vb * T + t]) b->mask[vb * T + t] = 1, ord[k++] = t;
            }
            const int64_t bb = vb / 2, v = vb % 2, br = bb % Br;   /* (row vb = 2 b + v; indices into the replica's own rows) */
            for (int64_t j = 0; j < c.M; j++) {
                const int64_t t = ord[j], row = vb * c.M + j, tv = 2 * br + 1 - v;   /* (teacher: the other view, as a cross-resolution pair) */
                for (int64_t e = 0; e < EMB; e++)
                    b->is[row * EMB + e] = (int32_t)(((2 * br + v) * T + t) * EMB + e), b->itk[row * EMB + e] = (int32_t)((tv * T + t) * EMB + e);
                b->w[row] = 1.0f / (float)c.M;
            }
        }
        free(ord);
        for (int64_t i = 0; i < B; i++) b->uw[i] = 1;
        b->it = 1 / 0.07f;
    }
    nt_step_begin();   /* every parameter, student and teacher, before the checkpoint loads */
    (void)ssl_graph(&c, &d[0]);
    nt_step_end();
    setenv("NWC_PT_ROWS", "1", 0);   /* (the heads' first KD / KI prototypes of the checkpoint's 131072) */
    if (load(ckpt)) return 1;
    if (strcmp(ckpt, "none")) {
        fprintf(stderr, "megadv ssl: heads: %d tensors\n", nt_load_pt(ckpt, "teacher", ""));
        fprintf(stderr, "megadv ssl: teacher: %d tensors copied from the student\n", teacher_copy());
        if (load_check("megadv ssl")) return 1;
    }
    nt sp[1024], tp[1024], trp[1024];   /* the EMA pairs (student, teacher) and the trained */
    int ne = 0, ntr = 0;
    for (int i = 0; i < NPS; i++) {
        const char *m = PS[i].name;
        if (!strncmp(m, "t.", 2)) continue;
        for (int j = 0; j < NPS; j++)
            if (!strncmp(PS[j].name, "t.", 2) && !strcmp(PS[j].name + 2, m)) sp[ne] = PS[i].p, tp[ne++] = PS[j].p;
        const int blk = !strncmp(m, "blocks.", 7) ? atoi(m + 7) : -1, head = !strncmp(m, "dino_head", 9) || !strncmp(m, "ibot_head", 9);
        if (c.from == 0 || head || !strncmp(m, "rec.", 4) || !strncmp(m, "up.", 3) || !strncmp(m, "norm.", 5) || blk >= c.from) trp[ntr++] = PS[i].p;
    }
    int64_t np = 0, ntrn = 0;
    for (int i = 0; i < NPS; i++) np += nt_numel(PS[i].p);
    for (int i = 0; i < ntr; i++) ntrn += nt_numel(trp[i]);
    float *du = calloc((size_t)KD, sizeof *du), *iu = calloc((size_t)KI, sizeof *iu), sv[4] = {0};
    unsigned char *wd = calloc((size_t)KD, 1), *wi = calloc((size_t)KI, 1);   /* the prototypes used in this 100-step window */
    nt_opt o = {0};
    nt_opt_init(&o, NT_ADAMW, ntr, trp), o.lr = 1e-5, o.wd = 0.04;
    double *ts = malloc(sizeof(double) * (size_t)(steps + warm)), tw = 0;
    float lv[6] = {0};
    const int crops = getenv("MEGADV_CROPS") && atoi(getenv("MEGADV_CROPS")) == 2;
    for (int it = 0; it < steps + warm; it++) {
        if (it == warm) nt_profile_reset(), tw = now();
        const double t0 = now();
        sslb *b = &d[it & 1];
        b->mom = it ? 0.994f : 0;   /* (the first step copies the student into the teacher) */
        for (int k = 0; k < 3; k++) b->zyx[k] = (int32_t)(RNG() % (uint64_t)(S - 63));
        if (data && feed(data, it, &c, b, &r)) return 1;
        if (crops) {   /* MEGADV_CROPS=2: view 0's program, its gradients kept; view 1's adds them and steps (ssl_graph) */
            static nt acc[1024];
            for (int i = 0; i < ntr && !acc[i]; i++) {
                char an[64];
                int64_t sh[8];
                for (int k = 0; k < nt_rank(trp[i]); k++) sh[k] = nt_dim(trp[i], k);
                snprintf(an, sizeof an, "crop.acc.%d", i);
                acc[i] = nt_state(an, nt_rank(trp[i]), sh);
            }
            float l0[6];
            nt_step_begin();
            c.cr = 1;
            ssll l = ssl_graph(&c, b);
            nt g[1024];
            nt_grad(l.loss, ntr, trp, g);
            for (int i = 0; i < ntr; i++) nt_assign(acc[i], g[i]);
            nt_out(l.loss, l0), nt_out(l.dino, l0 + 1), nt_out(l.ibot, l0 + 2), nt_out(l.kol, l0 + 3), nt_out(l.rec, l0 + 4), nt_out(l.up, l0 + 5);
            nt_step_end();
            c.cr = 2;
            nt_step_begin();
            l = ssl_graph(&c, b);
            nt_grad(l.loss, ntr, trp, g);
            for (int i = 0; i < ntr; i++) g[i] = nt_add(acc[i], g[i]);
            nt_opt_step(&o, g);
            nt m = nt_input(NT_F32, 1, (int64_t[]){1}, &b->mom);
            for (int i = 0; i < ne; i++) nt_assign(tp[i], nt_add(nt_mul(tp[i], m), nt_mul(nt_detach(sp[i]), nt_adds(nt_neg(m), 1))));
            nt_out(l.loss, lv), nt_out(l.dino, lv + 1), nt_out(l.ibot, lv + 2), nt_out(l.kol, lv + 3), nt_out(l.rec, lv + 4), nt_out(l.up, lv + 5);
            nt_step_end();
            for (int j = 0; j < 6; j++) lv[j] += l0[j];
            if (STATS)   /* (the losses only: the entropies, prototype use and feature stds are the whole step's graph's, 0 here) */
                fprintf(stderr, "stats %d loss %.5f dino %.5f ibot %.5f koleo %.5f rec %.5f up %.5f dent 0 ient 0 duse 0/0 iuse 0/0 sstd 0 tstd 0\n",
                        it, lv[0], lv[1], lv[2], lv[3], lv[4], lv[5]);
            ts[it] = (now() - t0) * 1e3;
            if (getenv("MEGADV_VERBOSE")) fprintf(stderr, "step %d %.1f ms loss %.4f dino %.4f ibot %.4f koleo %.4f rec %.4f up %.4f\n", it, ts[it], lv[0], lv[1], lv[2], lv[3], lv[4], lv[5]);
            continue;
        }
        nt_step_begin();
        ssll l = ssl_graph(&c, b);
        nt g[1024];
        nt_grad(l.loss, ntr, trp, g);
        nt_opt_step(&o, g);
        nt m = nt_input(NT_F32, 1, (int64_t[]){1}, &b->mom);
        for (int i = 0; i < ne; i++) nt_assign(tp[i], nt_add(nt_mul(tp[i], m), nt_mul(nt_detach(sp[i]), nt_adds(nt_neg(m), 1))));
        nt_out(l.loss, lv), nt_out(l.dino, lv + 1), nt_out(l.ibot, lv + 2), nt_out(l.kol, lv + 3), nt_out(l.rec, lv + 4), nt_out(l.up, lv + 5);
        if (STATS) {
            if (l.dent) nt_out(l.dent, sv);
            if (l.ient) nt_out(l.ient, sv + 1);
            nt_out(l.sstd, sv + 2), nt_out(l.tstd, sv + 3);
            if (l.duse) nt_out(l.duse, du);
            if (l.iuse) nt_out(l.iuse, iu);
        }
        nt_step_end();
        if (STATS) {   /* step, the six losses, the targets' entropies, prototypes used this step / this window, feature stds */
            int nd = 0, ni = 0, wnd = 0, wni = 0;
            if (it % 100 == 0) memset(wd, 0, (size_t)KD), memset(wi, 0, (size_t)KI);
            for (int64_t k = 0; k < KD; k++) nd += du[k] > 0, wd[k] |= du[k] > 0, wnd += wd[k];
            for (int64_t k = 0; k < KI; k++) ni += iu[k] > 0, wi[k] |= iu[k] > 0, wni += wi[k];
            fprintf(stderr, "stats %d loss %.5f dino %.5f ibot %.5f koleo %.5f rec %.5f up %.5f dent %.4f ient %.4f duse %d/%d iuse %d/%d sstd %.5f tstd %.5f\n",
                    it, lv[0], lv[1], lv[2], lv[3], lv[4], lv[5], sv[0], sv[1], nd, wnd, ni, wni, sv[2], sv[3]);
        }
        ts[it] = (now() - t0) * 1e3;
        if (getenv("MEGADV_VERBOSE"))
            fprintf(stderr, "step %d %.1f ms loss %.4f dino %.4f ibot %.4f koleo %.4f rec %.4f up %.4f\n", it, ts[it], lv[0], lv[1], lv[2], lv[3], lv[4], lv[5]);
    }
#undef RNG
    const double wall = (now() - tw) * 1e3 / steps;
    for (int i = warm; i < steps + warm; i++)
        for (int j = i + 1; j < steps + warm; j++)
            if (ts[j] < ts[i]) { const double t = ts[i]; ts[i] = ts[j], ts[j] = t; }
    const double med = ts[warm + steps / 2];
    printf("megadv ssl %s B %lld globals 2x%lld^3 locals %lldx%lld^3 masked %lld (iBOT %lld)/%lld, protos %lld/%lld%s%s%s%s%s%s%s: params %.1fM (trained %.1fM) step ms min %.1f med %.1f mean %.1f  %.2f Mvox/s (globals)  loss %.4f\n",
           tr, (long long)B, (long long)S, (long long)(c.loc ? L : 0), (long long)s, (long long)Mm, (long long)c.M, (long long)T, (long long)KD, (long long)KI, c.tea ? "" : " -teacher",
           c.dino ? "" : " -dino", c.ibot ? "" : " -ibot", c.kol ? "" : " -koleo", c.rec ? "" : " -rec", c.up ? "" : " -up", c.loc ? "" : " -local",
           (double)np / 1e6, (double)ntrn / 1e6, ts[warm], med, wall, (double)(2 * B * n) / (med * 1e-3) / 1e6, lv[0]);
    return 0;
}

/* ---- the SSL training loop (mega M3): megadv train ----
   A global batch of G samples a step: k = G / (NWC_DEVICES B) micro-batches, each B a replica (nt_input_split), their
   gradients kept per replica (nt_grad_reduce(0)) and summed into accumulators; the last micro-batch's program all-reduces
   (nt_allreduce) each sum with its own gradient as that is done, overlapped with the rest of its backward pass, and takes the
   optimiser step and the teacher's EMA (MEGADV_OPT_APART=1: all-reduced in a program of their own after the micro-batches'). The same G on fewer GPUs is more micro-batches: an elastic resume. Schedules (lr: linear
   warm-up then cosine to --min-lr; EMA momentum: cosine --mom0 -> --mom1; teacher temperature: linear --ttemp0 -> --ttemp over
   --ttwarm steps) run on global steps.
   Batches: --feed DIR, aab4's feed: a zstd frame a micro-batch (*.bin.zst; sNNNNNNN.kK.bin.zst), Bt = NWC_DEVICES B samples
   sample-major (global row 2 b + v, local row L b + l), its arrays (globals, locals, stats, masks, xres, upoff, uptgt, upw; lstats
   optional) where DIR/layout.json puts them. The oldest file is read, then removed (the feed keeps the next ones coming);
   --cycle: every *.bin.zst there in name order, again and again, none removed (a fixed set: smoke runs).
   No --feed: random bytes (timing). Checkpoints (compressed, nt_save_opt: student, teacher, optimiser) every --ckpt-min minutes,
   at the end and on SIGTERM, to $NWC_CKPT_DIR/ssl-NNNNNNNN.nwc (global steps done; the older one removed); a run resumes from
   the newest there, or with none, from $TRAIN_RESUME_URL (curl). Status lines: $MEGA_STATUS_DIR/RUN.jsonl (mega's status.c). */
#include <dirent.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>
static FILE *SF;
static char SRUN[160], SHOST[96];
static void st_open(const char *name)
{
    char h[64] = "host", ts[32];
    gethostname(h, sizeof h - 1);
    const char *g = getenv("CUDA_VISIBLE_DEVICES");
    snprintf(SHOST, sizeof SHOST, "%s%s%s", h, g && *g ? ":gpu" : "", g && *g ? g : "");
    const time_t t = time(nullptr);
    strftime(ts, sizeof ts, "%Y%m%d-%H%M%S", localtime(&t));
    if (name && *name) snprintf(SRUN, sizeof SRUN, "%s", name);
    else snprintf(SRUN, sizeof SRUN, "ssl-%s-%s", ts, h);
    for (char *q = SRUN; *q; q++)
        if (!((*q >= 'A' && *q <= 'Z') || (*q >= 'a' && *q <= 'z') || (*q >= '0' && *q <= '9') || *q == '.' || *q == '_' || *q == '-')) *q = '-';
    const char *d = getenv("MEGA_STATUS_DIR");
    if (!d) d = access("/data/mega", W_OK) ? "status" : "/data/mega/status";
    mkdir(d, 0775);
    char p[512];
    snprintf(p, sizeof p, "%s/%s.jsonl", d, SRUN);
    SF = fopen(p, "a");
}
/* the fraction of the n prototypes last an argmax (ls[j], a step) in the 100 steps to st */
static double used(const int64_t *ls, int64_t n, int64_t st)
{
    int64_t u = 0;
    for (int64_t j = 0; j < n; j++) u += ls[j] > st - 100;
    return (double)u / (double)n;
}
static void st_line(const char *ev, const char *fmt, ...)
{
    if (!SF) return;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    fprintf(SF, "{\"t\": %.1f, \"run\": \"%s\", \"kind\": \"ssl\", \"event\": \"%s\", \"host\": \"%s\"", (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9, SRUN, ev, SHOST);
    const char *q = getenv("NWCQ_JOB"), *cj = getenv("COORD_JOB");
    if (q && *q) fprintf(SF, ", \"nwcq\": \"%s\"", q);
    if (cj && *cj) fprintf(SF, ", \"coord\": \"%s\"", cj);
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        fputs(", ", SF);
        vfprintf(SF, fmt, ap);
        va_end(ap);
    }
    fputs("}\n", SF);
    fflush(SF);
}
static void sha256_of(const char *path, char *hx)   /* (sha256sum's hex, "" when it cannot) */
{
    char cmd[1200];
    snprintf(cmd, sizeof cmd, "sha256sum '%s' 2>/dev/null", path);
    hx[0] = 0;
    FILE *f = popen(cmd, "r");
    if (!f) return;
    if (fscanf(f, "%64s", hx) != 1) hx[0] = 0;
    pclose(f);
}
static int64_t jint(const char *js, const char *key, int64_t def)   /* "key": integer in a flat JSON object */
{
    char k[64];
    snprintf(k, sizeof k, "\"%s\"", key);
    const char *p = strstr(js, k);
    if (!p || !(p = strchr(p + strlen(k), ':'))) return def;
    return strtoll(p + 1, nullptr, 10);
}
static char *slurp(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)sz + 1);
    *n = fread(b, 1, (size_t)sz, f);
    b[*n] = 0;
    fclose(f);
    return b;
}
/* the iBOT rows from the masks: per global view up to M of its masked tokens (a random subset, rng), gathers into the replica's
   own rows of the student's and the teacher's patch tokens (the teacher's: the other view for a cross-resolution pair, else the
   same), weights 1 / the tokens used (0 on padding rows) */
static void ibot_rows(sslb *b, const sslc *c, int64_t Bt, int64_t T, const uint8_t *xres, uint64_t *rng)
{
    const int64_t Br = Bt / nt_devices();
    int64_t *ord = malloc(sizeof *ord * (size_t)T);
    for (int64_t vb = 0; vb < 2 * Bt; vb++) {
        int64_t n = 0;
        for (int64_t t = 0; t < T; t++)
            if (b->mask[vb * T + t]) ord[n++] = t;
        const int64_t m = n < c->M ? n : c->M;
        for (int64_t j = 0; j < m; j++) {   /* (a partial Fisher-Yates: the first m a uniform subset) */
            const int64_t r = j + (int64_t)(xs(rng) % (uint64_t)(n - j)), t = ord[j];
            ord[j] = ord[r], ord[r] = t;
        }
        const int64_t bb = vb / 2, v = vb % 2, br = bb % Br, tv = xres && xres[bb] ? 1 - v : v;
        for (int64_t j = 0; j < c->M; j++) {
            const int64_t row = vb * c->M + j, t = j < m ? ord[j] : 0;
            for (int64_t e = 0; e < EMB; e++)
                b->is[row * EMB + e] = (int32_t)(((2 * br + v) * T + t) * EMB + e), b->itk[row * EMB + e] = (int32_t)(((2 * br + tv) * T + t) * EMB + e);
            b->w[row] = j < m ? 1.0f / (float)m : 0.0f;
        }
    }
    free(ord);
}
/* the feed's layout.json: its arrays by name (offset, bytes, shape), the file's bytes */
typedef struct { char name[32]; int64_t off, bytes, sh[8]; int rank; } farr;
static farr FA[16];
static int NFA;
static int64_t FBYTES;
static const farr *fa(const char *name)
{
    for (int i = 0; i < NFA; i++)
        if (!strcmp(FA[i].name, name)) return &FA[i];
    return nullptr;
}
static int read_layout(const char *js)
{
    FBYTES = jint(js, "bytes", -1), NFA = 0;
    const char *p = strstr(js, "\"arrays\"");
    for (p = p ? strstr(p, "\"name\"") : nullptr; p && NFA < 16; p = strstr(p + 1, "\"name\"")) {
        farr *f = &FA[NFA++];
        const char *q = strchr(strchr(p + 6, ':'), '"') + 1;
        size_t n = (size_t)(strchr(q, '"') - q);
        snprintf(f->name, sizeof f->name, "%.*s", (int)(n < 31 ? n : 31), q);
        const char *d = strstr(p, "\"dtype\""), *sh = strstr(p, "\"shape\""), *o = strstr(p, "\"offset\"");
        if (!d || !sh || !o) return -1;
        const char *dv = strchr(strchr(d + 7, ':'), '"') + 1;
        const int esz = !strncmp(dv, "int32", 5) || !strncmp(dv, "float32", 7) ? 4 : 1;
        f->rank = 0, f->bytes = esz;
        for (const char *c = strchr(sh, '['); c && *c != ']' && f->rank < 8;) {
            char *e;
            const long long v = strtoll(c + 1, &e, 10);
            f->sh[f->rank++] = v, f->bytes *= v;
            c = e;
            while (*c == ' ' || *c == '\n' || *c == '\t') c++;
        }
        f->off = strtoll(strchr(o, ':') + 1, nullptr, 10);
    }
    return NFA ? 0 : -1;
}
/* one feed file (Bf samples, the layout's) into b's rows i0 .. i0 + Bf: the views, their robust stats (p1, p99, median, MAD ->
   1 / (1.4826 MAD); the locals' from the bytes when the feed has none), the iBOT masks, cross-resolution flags (xres), up-res
   targets and weights, and with i0 = 0 the up-res offset (the micro-batch's: its first sample's); 0, or -1 on a short or bad file */
/* a feed file decoded (the layout's FBYTES), or null */
static uint8_t *feed_load(const char *path)
{
    size_t zn;
    char *z = slurp(path, &zn);
    if (!z) return nullptr;
    uint8_t *r = malloc((size_t)FBYTES + 1);
    const size_t got = ZSTD_decompress(r, (size_t)FBYTES + 1, z, zn);   /* (a frame without its size too: the capacity bounds it) */
    free(z);
    if (ZSTD_isError(got) || got != (size_t)FBYTES) {
        fprintf(stderr, "megadv train: %s: %s\n", path, ZSTD_isError(got) ? ZSTD_getErrorName(got) : "not the layout's size");
        free(r);
        return nullptr;
    }
    return r;
}
/* a decoded feed file r (freed here) into the batch's samples from i0 */
static int read_feed(const uint8_t *r0, sslb *b, const sslc *c, int64_t i0, uint8_t *xres)
{
    uint8_t *r = (uint8_t *)r0;
    if (!r) return -1;
    const int64_t s3 = c->s * c->s * c->s, L = c->L;
    const farr *g = fa("globals"), *l = fa("locals"), *st = fa("stats"), *ls = fa("lstats"), *m = fa("masks"), *x = fa("xres"), *uo = fa("upoff"), *ut = fa("uptgt"), *uw = fa("upw");
    const int64_t Bf = g->sh[0], FG = g->sh[2], FL = L ? l->sh[2] : c->s;
    if (FG != c->S || FL != c->s) {   /* a feed of larger views (--gside / --lside smaller): each view's centre, its mask's centre
                                         tokens, its robust statistics of the crop; the up-res window moved with it (out of the crop:
                                         weight 0). (A DiLoCo check at gside 128 on the 192 feed) */
        const int64_t S = c->S, s = c->s, og = (FG - S) / 2, ol = (FL - s) / 2, FT = FG / 8, T = S / 8, ot = og / 8;
        for (int64_t i = 0; i < Bf; i++) {
            const int64_t I = i0 + i;
            for (int v = 0; v < 2; v++) {
                const uint8_t *src = r + g->off + (size_t)((i * 2 + v) * FG * FG * FG);
                uint8_t *dst = b->g + (size_t)((2 * I + v) * S * S * S);
                for (int64_t z = 0; z < S; z++)
                    for (int64_t y = 0; y < S; y++) memcpy(dst + (z * S + y) * S, src + ((z + og) * FG + y + og) * FG + og, (size_t)S);
                robust(dst, S * S * S, b->gn + 4 * (2 * I + v));
                const uint8_t *ms = r + m->off + (size_t)((i * 2 + v) * FT * FT * FT);
                uint8_t *md = b->mask + (size_t)((2 * I + v) * T * T * T);
                for (int64_t z = 0; z < T; z++)
                    for (int64_t y = 0; y < T; y++) memcpy(md + (z * T + y) * T, ms + ((z + ot) * FT + y + ot) * FT + ot, (size_t)T);
            }
            for (int64_t v = 0; v < L; v++) {
                const uint8_t *src = r + l->off + (size_t)((i * L + v) * FL * FL * FL);
                uint8_t *dst = b->l + (size_t)((L * I + v) * s3);
                for (int64_t z = 0; z < s; z++)
                    for (int64_t y = 0; y < s; y++) memcpy(dst + (z * s + y) * s, src + ((z + ol) * FL + y + ol) * FL + ol, (size_t)s);
                robust(dst, s3, b->ln + 4 * (L * I + v));
            }
            float f = 0;
            if (x && x->bytes == 4 * Bf) memcpy(&f, r + x->off + 4 * i, 4);
            xres[I] = x && x->bytes == Bf ? r[x->off + i] : f != 0;
        }
        memcpy(b->ut + (size_t)(i0 * (ut->bytes / Bf)), r + ut->off, (size_t)ut->bytes);
        memcpy(b->uw + i0, r + uw->off, (size_t)uw->bytes);
        if (!i0) {
            memcpy(b->zyx, r + uo->off, 12);
            for (int k = 0; k < 3; k++) {
                b->zyx[k] -= (int32_t)og;
                if (b->zyx[k] < 0 || b->zyx[k] > S - 64) b->uw[0] = 0, b->zyx[k] = b->zyx[k] < 0 ? 0 : (int32_t)(S - 64);
            }
        }
        free(r);
        return 0;
    }
    memcpy(b->g + (size_t)(i0 * (g->bytes / Bf)), r + g->off, (size_t)g->bytes);
    if (L) memcpy(b->l + (size_t)(i0 * (l->bytes / Bf)), r + l->off, (size_t)l->bytes);
    const int sv = (int)st->sh[1];   /* (stats [Bf][2][4], or [Bf][2 + L][4] with the locals') */
    for (int64_t i = 0; i < Bf; i++)
        for (int v = 0; v < 2 + L; v++) {
            float q[4];
            const int64_t I = i0 + i;
            float *o = v < 2 ? b->gn + 4 * (2 * I + v) : b->ln + 4 * (L * I + v - 2);
            if (zscore() && v < 2) { robust(b->g + (size_t)(2 * I + v) * (size_t)(g->bytes / (2 * Bf)), g->bytes / (2 * Bf), o); continue; }
            if (zscore()) { robust(b->l + (L * I + v - 2) * s3, s3, o); continue; }
            if (v < sv) memcpy(q, r + st->off + (size_t)((i * sv + v) * 16), 16);
            else if (ls) memcpy(q, r + ls->off + (size_t)((i * L + v - 2) * 16), 16);
            else { robust(b->l + (L * I + v - 2) * s3, s3, o); continue; }
            const double sc = 1.4826 * q[3];
            o[0] = q[0], o[1] = q[1], o[2] = q[2], o[3] = (float)(sc >= 1e-6 ? 1 / sc : 1);
        }
    memcpy(b->mask + (size_t)(i0 * (m->bytes / Bf)), r + m->off, (size_t)m->bytes);
    for (int64_t i = 0; i < Bf; i++) {
        float f = 0;
        if (x && x->bytes == 4 * Bf) memcpy(&f, r + x->off + 4 * i, 4);
        xres[i0 + i] = x && x->bytes == Bf ? r[x->off + i] : f != 0;
    }
    if (!i0) memcpy(b->zyx, r + uo->off, 12);
    memcpy(b->ut + (size_t)(i0 * (ut->bytes / Bf)), r + ut->off, (size_t)ut->bytes);
    memcpy(b->uw + i0, r + uw->off, (size_t)uw->bytes);
    free(r);
    for (int k = 0; k < 3; k++)
        if (b->zyx[k] < 0 || b->zyx[k] > c->S - 64) b->zyx[k] = b->zyx[k] < 0 ? 0 : (int32_t)(c->S - 64);
    return 0;
}
static int cmpstr(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static int list_feed(const char *dir, char ***out);
static void mb_name(char *b, size_t n, const char *fp)   /* MEGADV_VERBOSE=2: the micro-batch's files, by name (no dir, no .bin.zst) */
{
    const char *q = strrchr(fp, '/');
    q = q ? q + 1 : fp;
    const size_t l = strlen(b), ql = strlen(q) > 8 ? strlen(q) - 8 : strlen(q);
    if (l + ql + 2 < n) snprintf(b + l, n - l, "%s%.*s", l ? "," : "", (int)ql, q);
}
/* the feed read ahead (MEGADV_PREFETCH=0: not): a thread decodes the files in the order the step loop takes them - with --cycle
   the list's, else the live feed's oldest file not yet read ahead, as the loop took them - up to cap files ahead,
   while the GPU runs the step. The loop takes them in that order (deterministic); a live file is unlinked once taken, as before.
   (Each decode ~80 ms for a 31 MB file: G16 on 4 GPUs read 16 a step on the loop's thread, 4.75 -> ~6.1 s a step) */
#include <pthread.h>
typedef struct { char *path; uint8_t *buf; } pfent;
static struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t th;
    const char *dir;
    char **fl;
    int nf, cap, on, stop;
    int64_t made, taken;   /* files decoded, files taken (sequence numbers) */
    pfent *q;
} PF = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER};
static void *pf_main(void *arg)
{
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&PF.mu);
        while (!PF.stop && PF.made - PF.taken >= PF.cap) pthread_cond_wait(&PF.cv, &PF.mu);
        const int stop = PF.stop;
        const int64_t s = PF.made;
        pthread_mutex_unlock(&PF.mu);
        if (stop) return nullptr;
        char fp[1100];
        if (PF.fl) snprintf(fp, sizeof fp, "%s/%s", PF.dir, PF.fl[s % PF.nf]);
        else {   /* the oldest file there not already read ahead (a restarted feeder's names may start again from 0, so not
                    "after the last"); none: wait for the feeder. Under the lock: pf_take unlinks a file as it takes it */
            int got = 0;
            while (!got) {
                char **v = nullptr;
                const int n = list_feed(PF.dir, &v);
                pthread_mutex_lock(&PF.mu);
                for (int i = 0; i < n; i++) {
                    char cand[1100];
                    snprintf(cand, sizeof cand, "%s/%s", PF.dir, v[i]);
                    int held = 0;
                    for (int64_t j = PF.taken; j < PF.made && !held; j++) held = PF.q[j % PF.cap].path && !strcmp(PF.q[j % PF.cap].path, cand);
                    if (!got && !held && !access(cand, F_OK)) snprintf(fp, sizeof fp, "%s", cand), got = 1;
                    free(v[i]);
                }
                pthread_mutex_unlock(&PF.mu);
                free(v);
                if (!got) {
                    pthread_mutex_lock(&PF.mu);
                    const int st2 = PF.stop;
                    pthread_mutex_unlock(&PF.mu);
                    if (st2) return nullptr;
                    usleep(20000);
                }
            }
        }
        uint8_t *r = feed_load(fp);
        pthread_mutex_lock(&PF.mu);
        pfent *e = &PF.q[s % PF.cap];
        e->path = strdup(fp), e->buf = r;
        PF.made++;
        pthread_cond_broadcast(&PF.cv);
        pthread_mutex_unlock(&PF.mu);
    }
}
static void pf_start(const char *dir, char **fl, int nf, int cap, int64_t s0)
{
    PF.made = PF.taken = s0;   /* (a resumed --cycle run: the files it takes next) */
    PF.dir = dir, PF.fl = fl, PF.nf = nf, PF.cap = cap < 2 ? 2 : cap, PF.q = calloc((size_t)PF.cap, sizeof *PF.q), PF.on = 1;
    pthread_create(&PF.th, nullptr, pf_main, nullptr);
}
/* the next file in order: its decoded bytes (owned by the caller, null on a bad file) and path (malloc'd); 0 once TERM is set
   while waiting. Waits past 60 s a "probe" line, as the synchronous loop did */
static int pf_take(int64_t st, uint8_t **buf, char **path, volatile sig_atomic_t *term)
{
    pthread_mutex_lock(&PF.mu);
    double tw = now();
    while (PF.made <= PF.taken && !*term) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 100000000;
        if (ts.tv_nsec >= 1000000000) ts.tv_sec++, ts.tv_nsec -= 1000000000;
        pthread_cond_timedwait(&PF.cv, &PF.mu, &ts);
        if (now() - tw > 60) {
            pthread_mutex_unlock(&PF.mu);
            st_line("probe", "\"step\": %lld, \"msg\": \"waiting for the feed\"", (long long)st), tw = now();
            pthread_mutex_lock(&PF.mu);
        }
    }
    if (PF.made <= PF.taken) {
        pthread_mutex_unlock(&PF.mu);
        return 0;
    }
    pfent *e = &PF.q[PF.taken % PF.cap];
    if (!PF.fl && e->buf) unlink(e->path);   /* (a live file is gone once taken: its bytes are read) */
    *buf = e->buf, *path = e->path, e->buf = nullptr, e->path = nullptr;
    PF.taken++;
    pthread_cond_broadcast(&PF.cv);
    pthread_mutex_unlock(&PF.mu);
    return 1;
}
static void pf_stop(void)
{
    if (!PF.on) return;
    pthread_mutex_lock(&PF.mu);
    PF.stop = 1;
    pthread_cond_broadcast(&PF.cv);
    pthread_mutex_unlock(&PF.mu);
    pthread_join(PF.th, nullptr);
    for (int i = 0; i < PF.cap; i++) free(PF.q[i].buf), free(PF.q[i].path);
    free(PF.q), PF.on = 0;
}
static int list_feed(const char *dir, char ***out)   /* *.bin.zst in name order */
{
    DIR *d = opendir(dir);
    if (!d) return 0;
    int n = 0, cap = 64;
    char **v = malloc(sizeof *v * (size_t)cap);
    for (struct dirent *e; (e = readdir(d));) {
        const size_t l = strlen(e->d_name);
        if (l < 8 || strcmp(e->d_name + l - 8, ".bin.zst")) continue;
        if (n == cap) v = realloc(v, sizeof *v * (size_t)(cap *= 2));
        v[n++] = strdup(e->d_name);
    }
    closedir(d);
    if (!n) { free(v); return 0; }
    qsort(v, (size_t)n, sizeof *v, cmpstr);
    *out = v;
    return n;
}
static int64_t newest_ckpt(const char *dir, char *path, size_t pn)   /* the largest ssl-NNNNNNNN.nwc: its step, or -1 */
{
    DIR *d = opendir(dir);
    if (!d) return -1;
    int64_t best = -1;
    for (struct dirent *e; (e = readdir(d));) {
        long long st;
        char tail[8] = "";
        if (sscanf(e->d_name, "ssl-%lld.nwc%7s", &st, tail) == 1 && st > best) best = st, snprintf(path, pn, "%s/%s", dir, e->d_name);
    }
    closedir(d);
    return best;
}
static void zero_acc(nt *acc, int n)   /* (the accumulators zeroed before a checkpoint: they compress to nothing) */
{
    if (!n) return;
    nt_step_begin();
    for (int i = 0; i < n; i++) nt_assign(acc[i], nt_muls(acc[i], 0));
    nt_step_end();
}
static void opt_prog(nt_opt *o, const nt *acc, int ntr, const nt *sp, const nt *tp, int ne, int64_t K, float mom)
{
    static float m_;
    m_ = mom;
    nt_step_begin();
    nt g[1024];
    for (int i = 0; i < ntr; i++) g[i] = nt_muls(nt_allreduce(acc[i]), 1.0 / (double)K);
    nt_opt_step(o, g);
    nt m = nt_input(NT_F32, 1, (int64_t[]){1}, &m_);
    for (int i = 0; i < ne; i++) nt_assign(tp[i], nt_add(nt_mul(tp[i], m), nt_mul(nt_detach(sp[i]), nt_adds(nt_neg(m), 1))));
    if (CACC) nt_assign(CTR, nt_add(nt_muls(CTR, 0.9), nt_muls(CACC, 0.1 / (double)K)));
    nt_step_end();
}
/* megadv skcheck (NWC_DEVICES=R): the teacher targets' check against dinovol_2's (scripts/skcheck.py, its sinkhorn_knopp_teacher
   and softmax_center_teacher in numpy over the whole batch): on fixed logits t, student s [N][K], iBOT weights w [N][1] (some
   0), a center [1][K], each split over the replicas, prints sum over rows of sum_k P log_softmax(s / 0.1) for P = Sinkhorn of
   t, Sinkhorn of t's rows with w > 0 (weighted by w), centered t; the mean over the replicas (nt_out) of each one's sum */
static int skcheck(void)
{
    enum { N = 16, K = 40 };
    static float t[N * K], sv[N * K], w[N], ct[K], it = 1 / 0.05f, out[4];
    uint64_t r = 7;
    for (int i = 0; i < N * K; i++) t[i] = (float)((int64_t)(xs(&r) >> 40) % 2000) / 400.0f - 2.5f, sv[i] = (float)((int64_t)(xs(&r) >> 40) % 2000) / 500.0f - 2.0f;
    for (int i = 0; i < N; i++) w[i] = i % 3 == 2 ? 0.0f : 0.25f + 0.125f * (float)(i % 4);
    for (int k = 0; k < K; k++) ct[k] = 0.1f * (float)(k % 5) - 0.2f;
    nt_step_begin();
    nt T = nt_input_split(NT_F32, 2, (int64_t[]){N, K}, t), S = nt_input_split(NT_F32, 2, (int64_t[]){N, K}, sv);
    nt W = nt_input_split(NT_F32, 2, (int64_t[]){N, 1}, w), C = nt_input(NT_F32, 2, (int64_t[]){1, K}, ct), I = nt_input(NT_F32, 2, (int64_t[]){1, 1}, &it);
    nt bc, rw = nt_cast(nt_gt(W, nt_const(0)), NT_F32);
    nt l0 = pce(sinkhorn(T, I, nullptr), S, nullptr), l1 = pce(sinkhorn(T, I, rw), S, W), l2 = pce(centered(T, I, C, &bc), S, nullptr);
    nt_out(l0, out), nt_out(l1, out + 1), nt_out(l2, out + 2), nt_out(nt_sum_all(bc), out + 3);
    nt_step_end();
    printf("skcheck replicas %d: sinkhorn %.7g weighted %.7g centered %.7g batch-center-sum %.7g\n", nt_devices(), out[0], out[1], out[2], out[3]);
    return 0;
}
static volatile sig_atomic_t TERM;
static void on_term(int s) { (void)s, TERM = 1; }
static int train(int argc, char **argv)
{
    const char *ckpt = argv[2], *feed = nullptr, *tr = "full", *run = getenv("MEGA_RUN");
    sslc c = {.B = 1, .S = 192, .s = 96, .L = 4, .dino = 1, .ibot = 1, .kol = 1, .rec = 1, .up = 1, .loc = 1, .tea = 1};
    int64_t G = 0, steps = 1000, cap = 4096;
    double lr0 = 1e-5, lr1 = 1e-6, warm = 1000, mom0 = 0.994, mom1 = 0.994, temp0 = 0.04, temp = 0.07, twarm = 0, ckmin = 30;
    int64_t until = -1;   /* --until N: stop after global step N (the schedules still span --steps; mega's multi-instance M3 runs H steps a round) */
    int save0 = 0;        /* --save-start 1: a fresh run (no checkpoint to resume) also saves its step-0 weights (the round-0 global weights) */
    int cycle = 0, reinit = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--cycle")) { cycle = 1; continue; }
        if (!strcmp(argv[i], "--cls-sk")) { c.clssk = 1; continue; }
        if (!strcmp(argv[i], "--dino-reinit-last")) { reinit = 1; continue; }
        if (i + 1 >= argc) break;
        const char *a = argv[i], *v = argv[++i];
        if (!strcmp(a, "--feed")) feed = v;
        else if (!strcmp(a, "--batch")) c.B = atoll(v);
        else if (!strcmp(a, "--global")) G = atoll(v);
        else if (!strcmp(a, "--steps")) steps = atoll(v);
        else if (!strcmp(a, "--train")) tr = v;
        else if (!strcmp(a, "--gside")) c.S = atoll(v);
        else if (!strcmp(a, "--lside")) c.s = atoll(v);
        else if (!strcmp(a, "--nlocal")) c.L = atoll(v);
        else if (!strcmp(a, "--icap")) cap = atoll(v);
        else if (!strcmp(a, "--dproto")) KD = atoll(v);
        else if (!strcmp(a, "--iproto")) KI = atoll(v);
        else if (!strcmp(a, "--lr")) lr0 = atof(v);
        else if (!strcmp(a, "--min-lr")) lr1 = atof(v);
        else if (!strcmp(a, "--warmup")) warm = atof(v);
        else if (!strcmp(a, "--mom0")) mom0 = atof(v);
        else if (!strcmp(a, "--mom1")) mom1 = atof(v);
        else if (!strcmp(a, "--ttemp")) temp = atof(v);
        else if (!strcmp(a, "--ttemp0")) temp0 = atof(v);
        else if (!strcmp(a, "--ttwarm")) twarm = atof(v);
        else if (!strcmp(a, "--ckpt-min")) ckmin = atof(v);
        else if (!strcmp(a, "--until")) until = atoll(v);
        else if (!strcmp(a, "--save-start")) save0 = atoi(v);
        else if (!strcmp(a, "--run")) run = v;
        else { fprintf(stderr, "megadv train: unknown %s\n", a); return 2; }
    }
    c.from = !strcmp(tr, "full") ? 0 : !strcmp(tr, "last6") ? 4 : !strcmp(tr, "last4") ? 6 : -1;
    const int nd = nt_devices();
    const int64_t Bt = c.B * nd;
    if (!G) G = Bt;
    if (c.from < 0 || c.S % 16 || c.s % 16 || c.S < 64 || G % Bt) { fprintf(stderr, "megadv train: --train full|last6|last4; --global a multiple of %lld (NWC_DEVICES x --batch)\n", (long long)Bt); return 2; }
    const int64_t K = G / Bt, T = (c.S / 8) * (c.S / 8) * (c.S / 8), S3 = c.S * c.S * c.S, s3 = c.s * c.s * c.s, U = (int64_t)256 * 256 * 256;
    c.B = Bt;   /* (ssl_graph: the batch of the whole micro-batch, every replica's) */
    c.M = cap > 0 ? cap / (2 * Bt) : T;
    if (c.M < 1) c.M = 1;
    if (feed) {   /* the layout must be this run's */
        char lp[1024];
        snprintf(lp, sizeof lp, "%s/layout.json", feed);
        size_t ln;
        char *js = slurp(lp, &ln);
        /* (a live feed - mega feed - writes its layout when it starts: without --cycle, wait for it, up to 10 min) */
        for (int w = 0; !js && !cycle && w < 600; w++) {
            if (!w) fprintf(stderr, "megadv train: waiting for %s\n", lp);
            sleep(1);
            js = slurp(lp, &ln);
        }
        if (!js || read_layout(js)) { fprintf(stderr, "megadv train: no layout in %s\n", lp); return 2; }
        free(js);
        const farr *g = fa("globals"), *l = fa("locals"), *st = fa("stats"), *m = fa("masks"), *uo = fa("upoff"), *ut = fa("uptgt"), *uw = fa("upw");
        if (!g || !st || !m || !uo || !ut || !uw || (c.L && !l) || g->rank != 5 || Bt % g->sh[0] || g->sh[1] != 2 || g->sh[2] < c.S || (g->sh[2] - c.S) % 16 || (c.L && (l->sh[1] != c.L || l->sh[2] < c.s || (l->sh[2] - c.s) % 2))
            || m->bytes != g->sh[0] * 2 * (g->sh[2] / 8) * (g->sh[2] / 8) * (g->sh[2] / 8) || ut->bytes != g->sh[0] * U || uw->bytes != 4 * g->sh[0] || st->sh[0] != g->sh[0]) {
            fprintf(stderr, "megadv train: %s does not match this run (its B must divide %lld = NWC_DEVICES x --batch, gside %lld, lside %lld (or larger: the centre cropped), nlocal %lld)\n", lp, (long long)Bt,
                    (long long)c.S, (long long)c.s, (long long)c.L);
            return 2;
        }
    }
    const int64_t Bf = feed ? fa("globals")->sh[0] : Bt;
    sslb d = {0};
    d.g = nt_host_alloc((size_t)(2 * Bt * S3)), d.l = nt_host_alloc((size_t)(c.L * Bt * s3 + 1)), d.mask = nt_host_alloc((size_t)(2 * Bt * T));
    d.ut = nt_host_alloc((size_t)(Bt * U)), d.gn = malloc(sizeof(float) * 4 * (size_t)(2 * Bt)), d.ln = malloc(sizeof(float) * 4 * (size_t)(c.L * Bt + 1));
    d.w = nt_host_alloc(sizeof(float) * (size_t)(2 * Bt * c.M)), d.uw = malloc(sizeof(float) * (size_t)Bt);
    d.is = nt_host_alloc(sizeof(int32_t) * (size_t)(2 * Bt * c.M * EMB)), d.itk = nt_host_alloc(sizeof(int32_t) * (size_t)(2 * Bt * c.M * EMB));
    uint8_t *xres = calloc((size_t)Bt, 1);
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    if (!feed) {   /* random bytes (timing): views, block-free masks of half the tokens, no cross-resolution pairs */
        for (int64_t i = 0; i < 2 * Bt * S3; i++) d.g[i] = (uint8_t)(64 + (xs(&rng) >> 58) + (xs(&rng) >> 58));
        for (int64_t i = 0; i < c.L * Bt * s3; i++) d.l[i] = (uint8_t)(64 + (xs(&rng) >> 58) + (xs(&rng) >> 58));
        for (int64_t i = 0; i < Bt * U; i++) d.ut[i] = (uint8_t)(xs(&rng) >> 56);
        for (int64_t i = 0; i < 2 * Bt; i++) robust(d.g + i * S3, S3, d.gn + 4 * i);
        for (int64_t i = 0; i < c.L * Bt; i++) robust(d.l + i * s3, s3, d.ln + 4 * i);
        for (int64_t i = 0; i < 2 * Bt * T; i++) d.mask[i] = (uint8_t)(xs(&rng) >> 63);
        for (int64_t i = 0; i < Bt; i++) d.uw[i] = 1;
    }
    d.it = (float)(1 / temp);
    ibot_rows(&d, &c, Bt, T, xres, &rng);
    /* bf16 storage of the activations and gradients by default (NWC_ACT set: as given): -10.5 % a step on an RTX 5090 (coord job
       56), and 200 steps on sslb-v0 the same losses as f32 storage (job 74: per-step totals within 0.001 of ~24, every term's
       20-step means equal to 4 places) */
    setenv("NWC_ACT", "bf16", 0);
    /* (R0: r0_defaults) */
    r0_defaults(c.B);
    /* MEGADV_CROPS=2 (ssl()'s, a1c5's wf/mem): each micro-batch as two programs, the student on one global view each (and half
       the locals), the teacher once (view 0's), their gradients summed: the same step, its peak about half (megadv M3 on a 16 GB
       5060 Ti). Batch 1 on one device; not with MEGADV_OPT_APART */
    const int crops = getenv("MEGADV_CROPS") && atoi(getenv("MEGADV_CROPS")) == 2;
    if (crops && getenv("MEGADV_OPT_APART")) { fprintf(stderr, "megadv train: MEGADV_CROPS=2 and MEGADV_OPT_APART together: not supported\n"); return 2; }
    c.cr = crops;   /* (view 0's program makes every parameter, the teacher's too) */
    nt_step_begin();   /* every parameter, student and teacher, before the checkpoints load */
    (void)ssl_graph(&c, &d);
    nt_step_end();
    c.cr = 0;
    nt sp[1024], tp[1024], trp[1024], acc[1024];
    int ne = 0, ntr = 0;
    for (int i = 0; i < NPS; i++) {
        const char *m = PS[i].name;
        if (!strncmp(m, "t.", 2)) continue;
        for (int j = 0; j < NPS; j++)
            if (!strncmp(PS[j].name, "t.", 2) && !strcmp(PS[j].name + 2, m)) sp[ne] = PS[i].p, tp[ne++] = PS[j].p;
        const int blk = !strncmp(m, "blocks.", 7) ? atoi(m + 7) : -1, head = !strncmp(m, "dino_head", 9) || !strncmp(m, "ibot_head", 9);
        if (c.from == 0 || head || !strncmp(m, "rec.", 4) || !strncmp(m, "up.", 3) || !strncmp(m, "norm.", 5) || blk >= c.from) trp[ntr++] = PS[i].p;
    }
    if (K > 1 || crops)
        for (int i = 0; i < ntr; i++) {
            char an[300];
            int64_t sh[NT_MAXDIM];
            for (int a = 0; a < nt_rank(trp[i]); a++) sh[a] = nt_dim(trp[i], a);
            snprintf(an, sizeof an, "acc.%d", i);
            acc[i] = nt_state(an, nt_rank(trp[i]), sh);
        }
    if (!c.clssk && c.dino && c.tea) {
        if (!CTR) CTR = nt_state("dino_center", 2, (int64_t[]){1, KD});
        if (K > 1 || crops) CACC = nt_state("dino_center.acc", 2, (int64_t[]){1, KD});
    }
    nt_opt o = {0};
    nt_opt_init(&o, NT_ADAMW, ntr, trp), o.lr = lr0, o.wd = 0.04;
    if (K > 1 && getenv("MEGADV_OPT_APART")) {   /* (the optimiser's program compiled first, at lr 0 and momentum 1 on zero sums, which leaves every tensor as it is: under
                      data parallel each program holds an arena of its own, and the micro-batches' then plans around this one's) */
        o.lr = 0;
        opt_prog(&o, acc, ntr, sp, tp, ne, K, 1.0f);
        o.t = 0, o.lr = lr0;
    }
    /* resume: the newest checkpoint in NWC_CKPT_DIR, else TRAIN_RESUME_URL; else the starting weights, the teacher a copy */
    const char *cd = getenv("NWC_CKPT_DIR") ? getenv("NWC_CKPT_DIR") : "ckpt-ssl";
    mkdir(cd, 0775);
    char cp[1024], prev[1024] = "";
    int64_t start = newest_ckpt(cd, cp, sizeof cp);
    if (start < 0 && getenv("TRAIN_RESUME_URL") && *getenv("TRAIN_RESUME_URL")) {
        const char *u = getenv("TRAIN_RESUME_URL"), *bn = strrchr(u, '/');
        long long st;
        if (bn && sscanf(bn + 1, "ssl-%lld.nwc", &st) == 1) {
            char cmd[2048];
            snprintf(cp, sizeof cp, "%s/ssl-%08lld.nwc", cd, st);
            snprintf(cmd, sizeof cmd, "curl -fsSL --retry 5 -o '%s.part' '%s' && mv '%s.part' '%s'", cp, u, cp, cp);
            if (!system(cmd)) start = st;
        } else fprintf(stderr, "megadv train: TRAIN_RESUME_URL must end in ssl-NNNNNNNN.nwc\n");
    }
    if (start >= 0) {
        if (nt_load_opt(cp, &o)) { fprintf(stderr, "megadv train: cannot load %s\n", cp); return 1; }
        snprintf(prev, sizeof prev, "%s", cp);
        fprintf(stderr, "megadv train: resumed at step %lld from %s\n", (long long)start, cp);
    } else {
        start = 0;
        setenv("NWC_PT_ROWS", "1", 0);   /* (the heads' first KD / KI prototypes of the checkpoint's 131072) */
        if (load(ckpt)) return 1;
        if (strcmp(ckpt, "none")) fprintf(stderr, "megadv train: heads: %d tensors\n", nt_load_pt(ckpt, "teacher", ""));
        fprintf(stderr, "megadv train: teacher: %d tensors copied from the student\n", teacher_copy());   /* (from none too: the same start) */
        if (strcmp(ckpt, "none") && load_check("megadv train")) return 1;
        if (getenv("MEGADV_CHECK_COPY")) teacher_gap("after the copy");
        /* --dino-reinit-last: the DINO head's weight-normed last layer afresh (g = 1, v normal 0.02 as an untrained head's),
           student and teacher alike, its MLP kept from the checkpoint: does a fresh last layer cluster the CLS tokens richer */
        for (int j = 0; reinit && j < NPS; j++) {
            const char *nm = PS[j].name + (!strncmp(PS[j].name, "t.", 2) ? 2 : 0);
            if (!strcmp(nm, "dino_head.last_layer.parametrizations.weight.original0")) nt_init_uniform(PS[j].p, 1, 1, 0);
            else if (!strcmp(nm, "dino_head.last_layer.parametrizations.weight.original1")) nt_init_normal(PS[j].p, 0.02, 0x5eed1a57ull);
        }
        if (reinit) fprintf(stderr, "megadv train: the DINO head's last layer re-initialised (g 1, v normal 0.02; student and teacher)\n");
    }
    st_open(run);
    char av[4096] = "[", sh[1024] = "";   /* (the start line: argv, parent, the git HEADs and lock the launcher gives: PARENT_RUN, MEGA_SHA, NWC_SHA, MICROC_SHA, LOCK_HASH; the feed's layout.json sha256) */
    for (int i = 0; i < argc; i++) {
        size_t l = strlen(av);
        l += (size_t)snprintf(av + l, sizeof av - l, "%s\"", i ? ", " : "");
        for (const char *c = argv[i]; *c && l + 4 < sizeof av; c++) {
            if (*c == '"' || *c == '\\') av[l++] = '\\';
            av[l++] = (char)(*c < ' ' ? ' ' : *c);
        }
        snprintf(av + l, sizeof av - l, "\"");
    }
    strncat(av, "]", sizeof av - strlen(av) - 1);
    {
#define EV(k) (getenv(k) && *getenv(k) ? getenv(k) : "")
        char lh[80] = "";
        if (feed) {
            char lp[1100];
            snprintf(lp, sizeof lp, "%s/layout.json", feed);
            sha256_of(lp, lh);
        }
        snprintf(sh, sizeof sh, "\"parent\": \"%s\", \"shas\": {\"nwc\": \"%s\", \"mega\": \"%s\", \"microc\": \"%s\"}, \"lock\": \"%s\", \"data\": {\"%s\": \"%s\"}, ", EV("PARENT_RUN"),
                 EV("NWC_SHA"), EV("MEGA_SHA"), EV("MICROC_SHA"), EV("LOCK_HASH"), feed ? "layout" : "random", lh);
#undef EV
    }
    st_line("start", "\"step\": %lld, \"of\": %lld, \"argv\": %s, %s\"cfg\": {\"global\": %lld, \"batch\": %lld, \"devices\": %d, \"micro\": %lld, \"gside\": %lld, \"lside\": %lld, \"nlocal\": %lld, "
                     "\"train\": \"%s\", \"dproto\": %lld, \"iproto\": %lld, \"icap\": %lld, \"lr\": %g, \"feed\": \"%s\", \"cls_targets\": \"%s\"}",
            (long long)start, (long long)steps, av, sh, (long long)G, (long long)(Bt / nd), nd, (long long)K, (long long)c.S, (long long)c.s, (long long)c.L, tr, (long long)KD,
            (long long)KI, (long long)cap, lr0, feed ? feed : "random", c.clssk ? "sinkhorn" : "center");
    signal(SIGTERM, on_term), signal(SIGINT, on_term);
    char **fl = nullptr;
    const int nf = feed && cycle ? list_feed(feed, &fl) : 0;
    if (feed && cycle && !nf) { fprintf(stderr, "megadv train: no *.bin.zst in %s\n", feed); return 1; }
    double tck = now();
    int64_t st = start;
    if (feed && !(getenv("MEGADV_PREFETCH") && !strcmp(getenv("MEGADV_PREFETCH"), "0"))) {
        pf_start(feed, cycle ? fl : nullptr, nf, (int)(2 * (Bt / Bf)), cycle ? start * K * (Bt / Bf) : 0);   /* (two micro-batches ahead) */
    }
    /* teacher collapse: "entropy", the step's mean entropy of the teacher's target rows; "proto_usage", the fraction of the prototypes
       that were the argmax of a sample's targets in the last 100 steps (DINO: 2 rows a sample, so at most 200 G / KD of them) */
    float *dmv = calloc((size_t)KD, sizeof *dmv), *imv = calloc((size_t)KI, sizeof *imv);
    int64_t *dls = malloc((size_t)KD * sizeof *dls), *ils = malloc((size_t)KI * sizeof *ils);
    for (int64_t j = 0; j < KD; j++) dls[j] = -1000;
    for (int64_t j = 0; j < KI; j++) ils[j] = -1000;
    for (; st < steps && (until < 0 || st < until) && !TERM; st++) {
        const double t0 = now(), pr = steps > 1 ? (double)st / (double)(steps - 1) : 1;
        o.lr = st < warm ? lr0 * (double)(st + 1) / warm : lr1 + (lr0 - lr1) * 0.5 * (1 + cos(M_PI * (st - warm) / fmax(1, (double)steps - warm)));
        float mom = (float)(mom1 - (mom1 - mom0) * 0.5 * (1 + cos(M_PI * pr)));
        if (st == 0) mom = 0;   /* (the first step copies the student into the teacher) */
        d.it = (float)(1 / (st < twarm ? temp0 + (temp - temp0) * (double)st / twarm : temp));   /* (teacher temperature: --ttemp0 -> --ttemp over --ttwarm steps) */
        double ls[6] = {0}, ts[2] = {0};
        nt_mem_info mi = {0};
        int64_t k = 0;
        const int mbon = getenv("MEGADV_VERBOSE") && atoi(getenv("MEGADV_VERBOSE")) >= 2;   /* (2: each micro-batch's losses and file) */
        for (; k < K; k++) {
            char mbf[256] = "";
            for (int64_t f = 0; feed && f < Bt / Bf && !TERM; f++) {   /* (Bt / Bf files a micro-batch: the feed's batch need not be the run's) */
                char fp[1024];
                if (PF.on) {   /* (read ahead: the thread's next file) */
                    uint8_t *r = nullptr;
                    char *pp = nullptr;
                    if (!pf_take(st, &r, &pp, &TERM)) break;
                    snprintf(fp, sizeof fp, "%s", pp), free(pp);
                    if (read_feed(r, &d, &c, f * Bf, xres)) { st_line("error", "\"step\": %lld, \"msg\": \"bad batch %s\"", (long long)st, fp); return 1; }
                    if (mbon) mb_name(mbf, sizeof mbf, fp);
                    continue;
                }
                if (cycle) snprintf(fp, sizeof fp, "%s/%s", feed, fl[(int64_t)(((uint64_t)((st * K + k) * (Bt / Bf) + f) + seed() * 7919) % (uint64_t)nf)]);
                else {   /* the oldest file there (names sort in the feed's order); the feed is behind: wait */
                    char **v = nullptr;
                    int n = 0;
                    for (double tw = now(); !TERM && !(n = list_feed(feed, &v));) {
                        if (now() - tw > 60) st_line("probe", "\"step\": %lld, \"msg\": \"waiting for the feed\"", (long long)st), tw = now();
                        usleep(100000);
                    }
                    if (TERM) break;
                    snprintf(fp, sizeof fp, "%s/%s", feed, v[0]);
                    for (int i = 0; i < n; i++) free(v[i]);
                    free(v);
                }
                if (read_feed(feed_load(fp), &d, &c, f * Bf, xres)) { st_line("error", "\"step\": %lld, \"msg\": \"bad batch %s\"", (long long)st, fp); return 1; }
                if (mbon) mb_name(mbf, sizeof mbf, fp);
                if (!cycle) unlink(fp);
            }
            if (TERM) break;
            rng = 0x9e3779b97f4a7c15ull ^ ((uint64_t)st * 64 + (uint64_t)k) * 0xbf58476d1ce4e5b9ull ^ seed() * 0x94d049bb133111ebull;   /* (MEGADV_SEED) */
            ibot_rows(&d, &c, Bt, T, xres, &rng);
            for (int j = 0; j < 3 && !feed; j++) d.zyx[j] = (int32_t)(xs(&rng) % (uint64_t)(c.S - 63));
            float lv[6], te[2] = {0};
            ssll l;
            if (crops) {   /* view 0's program (the teacher, its targets kept; the gradients into acc, the DINO centre's batch term into
                              CACC), then view 1's (its gradients added; on the last micro-batch the optimiser, the centre and the EMA) */
                float l0[6];
                static float keep;
                keep = k ? 1.0f : 0.0f;
                c.cr = 1;
                nt_step_begin();
                l = ssl_graph(&c, &d);
                nt g[1024];
                nt_grad(l.loss, ntr, trp, g);
                nt kp = nt_input(NT_F32, 1, (int64_t[]){1}, &keep);
                for (int i = 0; i < ntr; i++) nt_assign(acc[i], nt_add(nt_mul(acc[i], kp), g[i]));
                if (l.bc && CACC) nt_assign(CACC, nt_add(nt_mul(CACC, rs(kp, 2, 1, 1)), l.bc));
                nt_out(l.loss, l0), nt_out(l.dino, l0 + 1), nt_out(l.ibot, l0 + 2), nt_out(l.kol, l0 + 3), nt_out(l.rec, l0 + 4), nt_out(l.up, l0 + 5);
                if (l.dent) nt_out(l.dent, te), nt_out(l.dhit, dmv);
                if (l.ient) nt_out(l.ient, te + 1), nt_out(l.ihit, imv);
                nt_step_end();
                const nt dent = l.dent, ient = l.ient;
                c.cr = 2;
                nt_step_begin();
                l = ssl_graph(&c, &d);
                nt_grad(l.loss, ntr, trp, g);
                if (k == K - 1) {
                    for (int i = 0; i < ntr; i++) g[i] = nt_muls(nt_add(acc[i], g[i]), 1.0 / (double)K);
                    nt_opt_step(&o, g);
                    if (CACC) nt_assign(CTR, nt_add(nt_muls(CTR, 0.9), nt_muls(CACC, 0.1 / (double)K)));
                    nt m = nt_input(NT_F32, 1, (int64_t[]){1}, &mom);
                    for (int i = 0; i < ne; i++) nt_assign(tp[i], nt_add(nt_mul(tp[i], m), nt_mul(nt_detach(sp[i]), nt_adds(nt_neg(m), 1))));
                } else
                    for (int i = 0; i < ntr; i++) nt_assign(acc[i], nt_add(acc[i], g[i]));
                nt_out(l.loss, lv), nt_out(l.dino, lv + 1), nt_out(l.ibot, lv + 2), nt_out(l.kol, lv + 3), nt_out(l.rec, lv + 4), nt_out(l.up, lv + 5);
                nt_step_end();
                c.cr = 0;
                for (int j = 0; j < 6; j++) lv[j] += l0[j];
                l.dent = dent, l.ient = ient;
            } else {
                nt_step_begin();
                l = ssl_graph(&c, &d);
                nt g[1024];
                const int last = K > 1 && k == K - 1 && !getenv("MEGADV_OPT_APART");
                nt_grad_reduce(K == 1);
                nt_grad(l.loss, ntr, trp, g);
                nt_grad_reduce(1);
                if (K == 1) {
                    nt_opt_step(&o, g);
                    if (l.bc) nt_assign(CTR, nt_add(nt_muls(CTR, 0.9), nt_muls(l.bc, 0.1)));
                } else if (last) {   /* (the last micro-batch's program: its gradients plus the others' sums all-reduced as each is
                                        done, under the rest of the backward pass, then the optimiser, the EMA and the center) */
                    for (int i = 0; i < ntr; i++) g[i] = nt_muls(nt_allreduce(nt_add(acc[i], g[i])), 1.0 / (double)K);
                    nt_opt_step(&o, g);
                    if (l.bc) nt_assign(CTR, nt_add(nt_muls(CTR, 0.9), nt_muls(nt_add(CACC, l.bc), 0.1 / (double)K)));
                } else {   /* (one program for every micro-batch: the first's keep 0 starts the sums afresh) */
                    static float keep;
                    keep = k ? 1.0f : 0.0f;
                    nt kp = nt_input(NT_F32, 1, (int64_t[]){1}, &keep);
                    for (int i = 0; i < ntr; i++) nt_assign(acc[i], nt_add(nt_mul(acc[i], kp), g[i]));
                    if (l.bc) nt_assign(CACC, nt_add(nt_mul(CACC, rs(kp, 2, 1, 1)), l.bc));
                }
                nt m = nt_input(NT_F32, 1, (int64_t[]){1}, &mom);
                if (K == 1 || last)
                    for (int i = 0; i < ne; i++) nt_assign(tp[i], nt_add(nt_mul(tp[i], m), nt_mul(nt_detach(sp[i]), nt_adds(nt_neg(m), 1))));
                nt_out(l.loss, lv), nt_out(l.dino, lv + 1), nt_out(l.ibot, lv + 2), nt_out(l.kol, lv + 3), nt_out(l.rec, lv + 4), nt_out(l.up, lv + 5);
                if (l.dent) nt_out(l.dent, te), nt_out(l.dhit, dmv);
                if (l.ient) nt_out(l.ient, te + 1), nt_out(l.ihit, imv);
                nt_step_end();
            }
            if (!k) mi = nt_mem_last();   /* (the micro-batch's program: the one that matters) */
            if (mbon)   /* (a step's losses are its micro-batches' mean: a spike traced to the batch file, and the feed's log to its source) */
                fprintf(stderr, "mb %lld.%lld loss %.4f dino %.4f ibot %.4f koleo %.4f rec %.4f up %.4f %s\n", (long long)st + 1, (long long)k, lv[0], lv[1], lv[2], lv[3],
                        lv[4], lv[5], mbf[0] ? mbf : "-");
            for (int j = 0; j < 6; j++) ls[j] += lv[j] / (double)K;
            for (int j = 0; j < 2; j++) ts[j] += te[j] / (double)K;
            if (l.dent) for (int64_t j = 0; j < KD; j++) if (dmv[j] > 0) dls[j] = st;
            if (l.ient) for (int64_t j = 0; j < KI; j++) if (imv[j] > 0) ils[j] = st;
        }
        if (k < K) break;   /* (a step cut short: not taken, resumed from its start) */
        if (K > 1 && getenv("MEGADV_OPT_APART")) opt_prog(&o, acc, ntr, sp, tp, ne, K, mom);   /* (the optimiser and the EMA a program of their own, after the micro-batches') */
        const double dt = now() - t0;
        if (getenv("MEGADV_CHECK_COPY") && st < start + 3) {
            char w[64];
            snprintf(w, sizeof w, "after step %lld", (long long)st + 1);
            teacher_gap(w);
        }
        st_line("step", "\"step\": %lld, \"of\": %lld, \"loss\": {\"total\": %.5f, \"dino\": %.5f, \"ibot\": %.5f, \"koleo\": %.5f, \"rec\": %.5f, \"uphr\": %.5f}, "
                        "\"entropy\": %.5f, \"proto_usage\": %.6f, \"ibot_entropy\": %.5f, \"ibot_proto_usage\": %.6f, "
                        "\"sps\": %.3f, \"mvox_s\": %.2f, \"lr\": %.3g, \"mom\": %.5f, \"gpu_s\": %.3f, \"vram_gb\": %.2f",
                (long long)st + 1, (long long)steps, ls[0], ls[1], ls[2], ls[3], ls[4], ls[5], ts[0], used(dls, KD, st), ts[1], used(ils, KI, st), (double)G / dt,
                (double)G * 2 * (double)S3 / dt / 1e6, o.lr, mom, dt, (double)(mi.arena + mi.params) / 1e9);
        if (getenv("MEGADV_VERBOSE"))
            fprintf(stderr, "step %lld %.1f ms loss %.4f dino %.4f ibot %.4f koleo %.4f rec %.4f up %.4f lr %.3g\n", (long long)st + 1, dt * 1e3, ls[0], ls[1], ls[2], ls[3],
                    ls[4], ls[5], o.lr);
        if (now() - tck > ckmin * 60 && st + 1 < steps) {
            zero_acc(acc, K > 1 || crops ? ntr : 0);
            snprintf(cp, sizeof cp, "%s/ssl-%08lld.nwc", cd, (long long)st + 1);
            char tmp[1100];
            snprintf(tmp, sizeof tmp, "%s.tmp", cp);
            if (!nt_save_opt(tmp, &o) && !rename(tmp, cp)) {
                char hx[80];
                sha256_of(cp, hx);
                st_line("ckpt", "\"step\": %lld, \"ckpt\": \"%s\", \"sha256\": \"%s\"", (long long)st + 1, cp, hx);
                if (*prev && strcmp(prev, cp)) unlink(prev);
                snprintf(prev, sizeof prev, "%s", cp);
            }
            tck = now();
        }
    }
    snprintf(cp, sizeof cp, "%s/ssl-%08lld.nwc", cd, (long long)st);
    char tmp[1100];
    snprintf(tmp, sizeof tmp, "%s.tmp", cp);
    zero_acc(acc, K > 1 || crops ? ntr : 0);
    if ((st > start || (save0 && !*prev)) && !nt_save_opt(tmp, &o) && !rename(tmp, cp)) {   /* (--save-start 1: a fresh run's step-0 weights too) */
        char hx[80];
        sha256_of(cp, hx);
        st_line("ckpt", "\"step\": %lld, \"ckpt\": \"%s\", \"sha256\": \"%s\"", (long long)st, cp, hx);
        if (*prev && strcmp(prev, cp)) unlink(prev);
    }
    free(dmv), free(imv), free(dls), free(ils);
    st_line("end", "\"step\": %lld, \"of\": %lld, \"msg\": \"%s\"", (long long)st, (long long)steps, TERM ? "stopped (signal)" : "done");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 4 && !strcmp(argv[1], "ref")) return ref(argv[2], argv[3]);
    if (argc >= 3 && !strcmp(argv[1], "bench")) return bench(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "skcheck")) return skcheck();
    if (argc >= 3 && !strcmp(argv[1], "ssl")) return ssl(argc, argv);
    if (argc >= 3 && !strcmp(argv[1], "train")) return train(argc, argv);
    fprintf(stderr, "usage: megadv ref CKPT DIR | bench CKPT|none [--side S] [--batch B] [--train frozen|last4|full|infer] [--uphr] [--steps N] [--warm N]\n"
                    "       megadv ssl CKPT|none [--batch B] [--gside S] [--lside s] [--nlocal L] [--mask R] [--train full|last6|last4] [--off TERMS] [--steps N] [--warm N] [--data DIR]\n"
                    "       megadv train CKPT|none [--feed DIR [--cycle]] [--global G] [--batch B] [--steps N] [--train full|last6|last4] [--lr X] [--min-lr X] [--warmup N] [--mom0 X] [--mom1 X] [--ttemp0 X] [--ttemp X] [--ttwarm N] [--icap N] [--cls-sk] [--dino-reinit-last] [--ckpt-min M] [--until N] [--save-start 1] [--run NAME]\n");
    return 2;
}
