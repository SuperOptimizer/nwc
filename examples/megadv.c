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
     -> LN.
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
    if (init > 0) nt_init_normal(p, init, (uint64_t)NPS + 1);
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
    nt y = cln(conv(x, cat(pre, ".conv"), co, k, stride, 1, bias), cat(pre, ".norm"));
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
    nt qkv = nt_permute(rs(linear(ln(x, cat(pre, ".norm1")), cat(pre, ".attn.qkv"), 3 * EMB, 0), 5, B, N, (int64_t)3, (int64_t)NHEAD, (int64_t)HD),
                        (int[]){2, 0, 3, 1, 4});
    nt q = rs(sl(qkv, 0, 0, 1), 4, B, (int64_t)NHEAD, N, (int64_t)HD), k = rs(sl(qkv, 0, 1, 2), 4, B, (int64_t)NHEAD, N, (int64_t)HD);
    nt v = rs(sl(qkv, 0, 2, 3), 4, B, (int64_t)NHEAD, N, (int64_t)HD);
    nt mix = P(3, (int64_t[]){NHEAD, HD / 2, 3}, 0.1, "%s.rope_embed.mix_frequencies", pre);
    nt ph = nt_muls(nt_matmul(c, nt_transpose(mix, 1, 2)), 2 * M_PI);   /* [H][T][P] */
    ph = cat2(ph, ph, 2);
    nt sn = nt_sin(ph), cs = nt_cos(ph);
    q = nt_rope_apply(q, sn, cs, NPRE), k = nt_rope_apply(k, sn, cs, NPRE);
    nt a = rs(nt_transpose(nt_attention(q, k, v, nullptr), 1, 2), 3, B, N, (int64_t)EMB);
    a = linear(a, cat(pre, ".attn.proj"), EMB, 1);
    x = nt_add(x, nt_mul(P1(EMB, -1e-5, cat(pre, ".gamma_1")), a));
    nt m = linear(ln(x, cat(pre, ".norm2")), cat(pre, ".mlp.fc1"), 2 * MLPH, 1);
    m = linear(nt_mul(nt_silu(sl(m, -1, 0, MLPH)), sl(m, -1, MLPH, 2 * MLPH)), cat(pre, ".mlp.fc2"), EMB, 1);
    return nt_add(x, nt_mul(P1(EMB, -1e-5, cat(pre, ".gamma_2")), m));
}
typedef struct {
    nt x, stem, stage[4], proj, blk0, tok, cls, pt;   /* tok [B][480][g][g][g] normed patch tokens; cls [B][480]; pt [B][T][480] */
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
/* sinkhorn_knopp_teacher (3 iterations) on teacher logits t [N][K], itemp 1 / temperature [1][1]: Q = N E_ij a_i b_j with
   E = exp(t / temp) (less each row's max: a_i absorbs it), the scalings a [N][1], b [1][K] alternating; E is never stored, each
   pass recomputes it from t -> the targets [N][K], rows summing to 1, no gradient */
static nt sinkhorn(nt t, nt itemp)
{
    const int64_t N = nt_dim(t, 0);
    nt z = nt_mul(nt_detach(t), itemp);
    nt E = nt_exp(nt_sub(z, nt_amax(z, 2, 1))), a = nullptr, b = nullptr;
    for (int it = 0; it < 3; it++) {
        b = nt_recip(nt_muls(nt_sum(a ? nt_mul(E, a) : E, 1, 1), (double)nt_dim(t, 1)));
        a = nt_recip(nt_muls(nt_sum(nt_mul(E, b), 2, 1), (double)N));
    }
    return nt_detach(nt_muls(nt_mul(nt_mul(E, a), b), (double)N));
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
} sslc;
typedef struct {   /* one step's host data */
    uint8_t *g, *l, *mask, *ut;   /* globals [2B][S^3] (view-major), locals [LB][s^3], masks [2B][T], up-res target [B][256^3] */
    float *gn, *ln, *w, *uw, it, mom;   /* robust stats [2B][4], [LB][4]; iBOT weights [N]; up-res weights [B]; 1 / temp; EMA */
    int32_t *is, *itk, zyx[3];   /* iBOT gathers [N][480] into the student's and the teacher's patch tokens; the up-res window */
} sslb;
typedef struct { nt loss, dino, ibot, kol, rec, up, dent, ient, duse, iuse, sstd, tstd; } ssll;
static int STATS;   /* MEGADV_STATS=1: collapse statistics (below) each step, a second graph */
/* the mean entropy of the target rows p [N][K]; the prototypes that are some row's argmax ([K], > 0 used) */
static nt ent(nt p) { return nt_neg(nt_muls(nt_sum_all(nt_mul(p, nt_log(nt_adds(p, 1e-12)))), 1.0 / (double)nt_dim(p, 0))); }
static nt used(nt p) { return nt_sum(nt_cast(nt_eq(p, nt_amax(p, 2, 1)), NT_F32), 1, 0); }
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
    enc_t e = encode(gin, gnr, c->from, c->ibot || c->rec ? mask : nullptr);
    nt zero = nt_const(0);
    o.loss = o.dino = o.ibot = o.kol = o.rec = o.up = o.dent = o.ient = o.sstd = o.tstd = zero;
    o.duse = o.iuse = nullptr;
    if (STATS) o.sstd = fstd(e.pt);
    nt itemp = nt_input(NT_F32, 2, (int64_t[]){1, 1}, &d->it);
    if (c->tea && (c->dino || c->ibot)) {
        PFX = "t.";
        enc_t te = encode(gin, gnr, DEPTH + 1, nullptr);
        nt pc = c->dino ? sinkhorn(dhead(te.cls, "dino_head", 384), itemp) : nullptr;   /* [2B][K] */
        nt pp = c->ibot ? sinkhorn(dhead(rs(nt_gather(rs(te.pt, 1, 2 * B * T * EMB), nt_input_split(NT_I32, 2, (int64_t[]){2 * Bg * c->M, EMB}, d->itk)), 2, N, (int64_t)EMB),
                                         "ibot_head", 256), itemp) : nullptr;   /* [N][K] */
        PFX = "";
        if (STATS) {
            o.tstd = fstd(te.pt);
            if (pc) o.dent = ent(pc), o.duse = used(pc);
            if (pp) o.ient = ent(pp), o.iuse = used(pp);
        }
        if (c->dino) {   /* each global against the other's targets; each local against both; over the 2 + 2 L terms */
            nt p3 = rs(pc, 3, B, 2, KD);
            nt sg = dhead(e.cls, "dino_head", 384), psw = rs(cat2(sl(p3, 1, 1, 2), sl(p3, 1, 0, 1), 1), 2, 2 * B, KD);
            nt l = pce(psw, sg, nullptr);
            if (c->loc && L) {
                enc_t le = encode(nt_input_split(NT_U8, 5, ls, d->l), nt_input_split(NT_F32, 2, (int64_t[]){L * Bg, 4}, d->ln), c->from, nullptr);
                nt ps = rs(nt_expand(nt_sum(p3, 2, 1), 3, (int64_t[]){B, L, KD}), 2, L * B, KD);
                l = nt_add(l, pce(ps, dhead(le.cls, "dino_head", 384), nullptr));
            }
            o.dino = nt_muls(l, -1.0 / (double)B / (double)(2 + 2 * (c->loc ? L : 0)));
        }
        if (c->ibot) {
            nt sp = dhead(rs(nt_gather(rs(e.pt, 1, 2 * B * T * EMB), nt_input_split(NT_I32, 2, (int64_t[]){2 * Bg * c->M, EMB}, d->is)), 2, N, (int64_t)EMB), "ibot_head", 256);
            o.ibot = nt_muls(pce(pp, sp, nt_input_split(NT_F32, 2, (int64_t[]){2 * Bg * c->M, 1}, d->w)), -1.0 / (double)(2 * B));
        }
    }
    if (c->kol && B >= 2) {
        nt c3 = rs(e.cls, 3, B, 2, (int64_t)EMB);
        o.kol = nt_add(koleo(rs(sl(c3, 1, 0, 1), 2, B, (int64_t)EMB)), koleo(rs(sl(c3, 1, 1, 2), 2, B, (int64_t)EMB)));
    }
    nt s1 = nullptr;
    if (c->rec || c->up) {
        nt y = recon(&e, &s1);
        if (c->rec) {   /* L1 on the voxels under masked tokens: the token mask up 8x a side */
            nt vm = rs(nt_expand(rs(nt_cast(mask, NT_F32), 8, 2 * B, 1, G, 1, G, 1, G, 1), 8, (int64_t[]){2 * B, 1, G, 8, G, 8, G, 8}), 5, 2 * B, 1, S, S, S);
            o.rec = nt_div(nt_sum_all(nt_mul(nt_abs(nt_sub(y, nt_detach(e.x))), vm)), nt_adds(nt_sum_all(vm), 1));
        }
    }
    if (c->up) {   /* a 64^3 window of global view 0's stride-1 features to 256^3 against the 2.4 um target, normalised as the view */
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
    snprintf(p, sizeof p, "%s/b%05d.bin.zst", dir, it % nfile);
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
static int ssl(int argc, char **argv)
{
    const char *ckpt = argv[2];
    sslc c = {.B = 1, .S = 192, .s = 96, .L = 4, .dino = 1, .ibot = 1, .kol = 1, .rec = 1, .up = 1, .loc = 1, .tea = 1};
    double mr = 0.5;
    int64_t cap = 4096;   /* (--icap N: at most N masked tokens a step, the iBOT loss on a random subset of them; 0: all) */
    int steps = 6, warm = 2;
    STATS = getenv("MEGADV_STATS") && strcmp(getenv("MEGADV_STATS"), "0");
    const char *tr = "full", *data = nullptr;
    for (int i = 3; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--batch")) c.B = atoll(argv[++i]);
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
    /* two sets of random views alternated (smoothed bytes), random block-free masks of exactly M tokens, their gathers */
    sslb d[2];
    uint64_t r = 0x9e3779b97f4a7c15ull;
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
    for (int it = 0; it < steps + warm; it++) {
        if (it == warm) nt_profile_reset(), tw = now();
        const double t0 = now();
        sslb *b = &d[it & 1];
        b->mom = it ? 0.994f : 0;   /* (the first step copies the student into the teacher) */
        for (int k = 0; k < 3; k++) b->zyx[k] = (int32_t)(RNG() % (uint64_t)(S - 63));
        if (data && feed(data, it, &c, b, &r)) return 1;
        nt_step_begin();
        ssll l = ssl_graph(&c, b);
        nt g[1024];
        nt_grad(l.loss, ntr, trp, g);
        nt_opt_step(&o, g);
        nt m = nt_input(NT_F32, 1, (int64_t[]){1}, &b->mom);
        for (int i = 0; i < ne; i++) nt_assign(tp[i], nt_add(nt_mul(tp[i], m), nt_mul(nt_detach(sp[i]), nt_adds(nt_neg(m), 1))));
        nt_out(l.loss, lv), nt_out(l.dino, lv + 1), nt_out(l.ibot, lv + 2), nt_out(l.kol, lv + 3), nt_out(l.rec, lv + 4), nt_out(l.up, lv + 5);
        if (STATS) {
            nt_out(l.dent, sv), nt_out(l.ient, sv + 1), nt_out(l.sstd, sv + 2), nt_out(l.tstd, sv + 3);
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

int main(int argc, char **argv)
{
    if (argc >= 4 && !strcmp(argv[1], "ref")) return ref(argv[2], argv[3]);
    if (argc >= 3 && !strcmp(argv[1], "bench")) return bench(argc, argv);
    if (argc >= 3 && !strcmp(argv[1], "ssl")) return ssl(argc, argv);
    fprintf(stderr, "usage: megadv ref CKPT DIR | bench CKPT|none [--side S] [--batch B] [--train frozen|last4|full|infer] [--uphr] [--steps N] [--warm N]\n"
                    "       megadv ssl CKPT|none [--batch B] [--gside S] [--lside s] [--nlocal L] [--mask R] [--train full|last6|last4] [--off TERMS] [--steps N] [--warm N] [--data DIR]\n");
    return 2;
}
