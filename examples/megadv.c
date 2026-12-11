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
#include "nt.h"

enum { EMB = 480, NHEAD = 10, HD = 48, MLPH = 3456, DEPTH = 10, NPRE = 5 };
static const int CH[4] = {32, 64, 128, 256}, ST[4] = {1, 2, 2, 2}, DEP[4] = {1, 2, 2, 1};

/* ---- parameters by state-dict name ---- */
static struct { nt p; char *name; } PS[1024];
static int NPS;
static nt P(int rank, const int64_t *sh, double init, const char *fmt, ...)   /* init: >0 normal std, 0 zeros, <0 constant -init */
{
    char nm[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(nm, sizeof nm, fmt, ap);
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
    nt x, stem, stage[4], proj, blk0, tok, cls;   /* tok [B][480][g][g][g] normed patch tokens; cls [B][480] */
} enc_t;
/* ct [B][1][S][S][S] u8, nrm [B][4] (lo, hi, median, 1 / scale); train_from: the first block that trains (0: everything; the
   stem and stages train only at 0; 11: nothing - the outputs detached) */
static enc_t encode(nt ct, nt nrm, int train_from)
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
    e.tok = rs(nt_transpose(sl(t, 1, NPRE, NPRE + T), 1, 2), 5, B, (int64_t)EMB, g, g, g);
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
    encode(nt_input(NT_U8, 5, sh, u), nt_input(NT_F32, 2, (int64_t[]){1, 4}, nrm), 0);
    nt_step_end();
    if (load(ckpt)) return 1;
    const int64_t sz[] = {n, 32 * n, 32 * n, 64 * n / 8, 128 * n / 64, 256 * T, EMB * T, (T + NPRE) * EMB, T * EMB, EMB};
    static const char *nm[] = {"x", "stem", "stage0", "stage1", "stage2", "stage3", "final_proj", "block0", "x_norm_patchtokens", "x_norm_clstoken"};
    float *o[10];
    for (int i = 0; i < 10; i++) o[i] = malloc(sizeof(float) * (size_t)sz[i]);
    nt_step_begin();
    enc_t e = encode(nt_input(NT_U8, 5, sh, u), nt_input(NT_F32, 2, (int64_t[]){1, 4}, nrm), 0);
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
        enc_t e = encode(nt_input(NT_U8, 5, sh, ct[0]), nt_input(NT_F32, 2, (int64_t[]){B, 4}, nrm[0]), from);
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
        enc_t e = encode(nt_input_ref(NT_U8, 5, sh, ct[v]), nt_input(NT_F32, 2, (int64_t[]){B, 4}, nrm[v]), infer ? 11 : from);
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

int main(int argc, char **argv)
{
    if (argc >= 4 && !strcmp(argv[1], "ref")) return ref(argv[2], argv[3]);
    if (argc >= 3 && !strcmp(argv[1], "bench")) return bench(argc, argv);
    fprintf(stderr, "usage: megadv ref CKPT DIR | bench CKPT|none [--side S] [--batch B] [--train frozen|last4|full|infer] [--uphr] [--steps N] [--warm N]\n");
    return 2;
}
