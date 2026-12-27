/* The SDK's 9 um lane (adapters/ink9um.py), which runs ScrollPrize/villa's own inference module (ink-detection,
   koine_machines.inference.infer: infer.py --overlap 0.5 --blend-mode hann --direction both --batch-size 1 --amp-dtype bf16
   --no-compile). Every profile's checkpoint is a repo-training payload {model, config, step, ...} whose config builds
   "vesuvius_unet_3d_stem_2d" (koine_machines/models/{make_model,hybrid_3d2d}.py, vesuvius/models/build):

   LocalDepthFusionStem(16): Conv3d(1, 16, 3, pad 1, no bias), InstanceNorm3d(affine), LeakyReLU(0.01), the same 16 -> 16,
   attention logits Conv3d(16, 1, 1); softmax over depth; [sum over depth of features x weights, max over depth] -> 32
   channels. Then the vesuvius NetworkFromConfig 2D U-Net (op_dims 2, in 32): stem conv 3^2 32 -> F0 + InstanceNorm2d(affine,
   eps 1e-5) + LeakyReLU(0.01); stages of BasicBlockD (ResNet-D: conv1 (stride) + IN + LReLU, conv2 + IN, skip avg-pool (stride)
   then 1^2 conv (no bias) + IN when the width changes, LReLU of the sum); the shared decoder: transposed conv (kernel = stride)
   up, concat with the skip, ConvBlock (conv + IN + LReLU) x n; the "ink" head 1^2 conv; sigmoid. Conv biases on (conv_bias).
   The config (read with nt_pt_json) gives the tile (crop_size, else patch_size: [z, y, x]), features_per_stage,
   n_blocks_per_stage, n_conv_per_stage_decoder, strides, stem_channels; absent (autoconfigure on 128 tiles): 32 64 128 256 320
   320, 1 3 4 6 6 6, 1 x 5, (1, 2, 2, 2, 2, 2) — what NetworkFromConfig chooses there.

   Pipeline (infer_single_zarr): the central `depth` layers (D / 2 - depth / 2 on), reversed for the reverse map; patches of the
   tile at stride round(tile / 2) on _sliding_positions_1d (range + the last; one at 0 when the side is at most the tile) with
   zero fill past the edge; a patch whose raw values are all 0 is skipped; vesuvius normalize_robust on the [depth][tile][tile]
   patch (clip to its 1st / 99th percentiles, minus the median, over 1.4826 MAD; f32) or divide_255 / clip_divide; sigmoid;
   stitched as sum(p w) / sum(w) with w the symmetric Hann window outer product / its max, floored at 1e-3 (cropped at the
   edge); pixels never covered 0; clipped to [0, 1]; the TIFF's uint8 (truncated p 255) read back / 255. */
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

enum { NORM_ROBUST, NORM_DIV255, NORM_CLIP200 };
enum { MAXS = 8 };
enum { OPT_SGD, OPT_ADAMW };
typedef struct {
    int tile, depth, stem, ns, norm;
    int feat[MAXS], blocks[MAXS], dconv[MAXS], stride[MAXS];
    /* the training recipe (koine_machines/training/train.py): optimiser, LabelSmoothedDCAndBCELoss weights; why not, if not */
    int opt, nesterov, logits;
    double lr, wd, mom, beta1, beta2, eps, clip, bce_ls, w_ce, w_dice;
    char notrain[96];
    nt *buf;   /* optimiser state per trainable tensor: momentum / Adam m, v */
    int64_t t;
} cfg9;

/* ---- the config's JSON: a value by key path, arrays of numbers (flattened) ---- */
static const char *jws(const char *p) { while (*p && isspace((unsigned char)*p)) p++; return p; }
static const char *jskip(const char *p)   /* past one value */
{
    p = jws(p);
    if (*p == '"') {
        for (p++; *p && *p != '"'; p++) if (*p == '\\' && p[1]) p++;
        return *p ? p + 1 : p;
    }
    if (*p == '{' || *p == '[') {
        int d = 0;
        for (; *p; p++) {
            if (*p == '"') { p = jskip(p) - 1; continue; }
            if (*p == '{' || *p == '[') d++;
            else if ((*p == '}' || *p == ']') && --d == 0) return p + 1;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']') p++;
    return p;
}
static const char *jkey(const char *o, const char *key)   /* the value of key in object o, or null */
{
    o = o ? jws(o) : nullptr;
    if (!o || *o != '{') return nullptr;
    const size_t n = strlen(key);
    for (const char *p = jws(o + 1); *p == '"';) {
        const char *k = p + 1, *v = jws(jskip(p));
        if (*v != ':') return nullptr;
        v = jws(v + 1);
        if ((size_t)(strchr(k, '"') - k) == n && !strncmp(k, key, n)) return v;
        p = jws(jskip(v));
        if (*p == ',') p = jws(p + 1);
    }
    return nullptr;
}
static int jnums(const char *v, int *out, int max)   /* numbers of a (nested) array, or a single number */
{
    if (!v) return 0;
    v = jws(v);
    if (*v != '[') return isdigit((unsigned char)*v) || *v == '-' ? (out[0] = atoi(v), 1) : 0;
    const char *e = jskip(v);
    int n = 0;
    for (const char *p = v; p < e && n < max; p++)
        if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)p[1]))) {
            out[n++] = (int)strtol(p, (char **)&p, 10);
            if (*p == '.') while (isdigit((unsigned char)p[1]) || p[1] == '.') p++;
        }
    return n;
}
static int jis(const char *v, const char *s)   /* v is the string s */
{
    if (!v || *(v = jws(v)) != '"') return 0;
    const size_t n = strlen(s);
    return !strncmp(v + 1, s, n) && v[1 + n] == '"';
}

static int jdbl(const char *v, double *out)   /* a number (null / other values: unchanged, 0) */
{
    if (!v || !(isdigit((unsigned char)*(v = jws(v))) || *v == '-' || *v == '.')) return 0;
    *out = strtod(v, nullptr);
    return 1;
}

/* arch (tests): {stem channels, stages n, features x n, blocks x n}; decoder 1 conv a stage, strides 1 then 2. The recipe
   without a checkpoint: scrollprize seed42's (sgd lr 0.01 momentum 0.99 nesterov, wd 3e-5, clip 1, bce smoothing 0.5) */
static const cfg9 AUTO = {128, 17, 16, 6, NORM_ROBUST, {32, 64, 128, 256, 320, 320}, {1, 3, 4, 6, 6, 6}, {1, 1, 1, 1, 1}, {1, 2, 2, 2, 2, 2},
                          OPT_SGD, 1, 0, 0.01, 3e-5, 0.99, 0.9, 0.999, 1e-8, 1.0, 0.5, 1.0, 0.25, "", nullptr, 0};
static int open9(ink_model *m, const char *ckpt)
{
    cfg9 *c = malloc(sizeof *c);
    *c = AUTO;
    c->tile = m->p->tile, c->depth = m->p->depth;
    m->cfg = c;
    if (m->p->arch) {
        const int *a = m->p->arch;
        c->stem = a[0], c->ns = a[1];
        for (int s = 0; s < c->ns; s++) c->feat[s] = a[2 + s], c->blocks[s] = a[2 + c->ns + s], c->stride[s] = s ? 2 : 1, c->dconv[s] = 1;
    }
    if (!ckpt) return 0;
    m->ptkey = "model";
    char *j = nt_pt_json(ckpt, "config");
    if (!j || *jws(j) != '{') { fprintf(stderr, "ink: %s: no config in the checkpoint\n", ckpt); free(j); return -1; }
    int v[64];
    const char *t = jkey(j, "model_type");
    if (!jis(t, "vesuvius_unet_3d_stem_2d") && !jis(t, "unet_3d_stem_2d")) {
        fprintf(stderr, "ink: %s: model_type %.40s is not vesuvius_unet_3d_stem_2d\n", ckpt, t ? t : "(none)");
        free(j);
        return -1;
    }
    const char *mode = jkey(j, "mode");
    if (mode && !jis(mode, "flat")) { fprintf(stderr, "ink: %s: mode %.30s (only flat)\n", ckpt, mode); free(j); return -1; }
    const char *cs = jkey(j, "crop_size");
    if (!cs || *jws(cs) == 'n') cs = jkey(j, "patch_size");
    if (jnums(cs, v, 3) != 3 || v[1] != v[2]) { fprintf(stderr, "ink: %s: no [z, y, x] crop_size / patch_size\n", ckpt); free(j); return -1; }
    c->depth = v[0], c->tile = v[1];
    const char *mc = jkey(j, "model_config");
    if (jnums(jkey(mc, "stem_channels"), v, 1) == 1) c->stem = v[0];
    const int nf = jnums(jkey(mc, "features_per_stage"), v, MAXS);
    if (nf) {
        c->ns = nf;
        for (int s = 0; s < nf; s++) c->feat[s] = v[s];
        if (jnums(jkey(mc, "n_blocks_per_stage"), v, MAXS) != nf) { fprintf(stderr, "ink: %s: n_blocks_per_stage\n", ckpt); free(j); return -1; }
        for (int s = 0; s < nf; s++) c->blocks[s] = v[s];
        if (jnums(jkey(mc, "n_conv_per_stage_decoder"), v, MAXS) == nf - 1)
            for (int s = 0; s < nf - 1; s++) c->dconv[s] = v[s];
        const char *st = jkey(mc, "strides");
        if (!st) st = jkey(mc, "pool_op_kernel_sizes");
        if (jnums(st, v, 2 * MAXS) == 2 * nf)
            for (int s = 0; s < nf; s++) {
                if (v[2 * s] != v[2 * s + 1]) { fprintf(stderr, "ink: %s: anisotropic strides\n", ckpt); free(j); return -1; }
                c->stride[s] = v[2 * s];
            }
    } else if (c->tile != 128) {
        fprintf(stderr, "ink: %s: autoconfigured network on %d tiles (only 128 is known)\n", ckpt, c->tile);
        free(j);
        return -1;
    }
    if (jkey(mc, "kernel_sizes") || jkey(mc, "norm_op") || jkey(mc, "nonlin") || jkey(mc, "squeeze_excitation") || jkey(mc, "conv_bias")) {
        fprintf(stderr, "ink: %s: model_config overrides kernels / norm / nonlinearity (not ported)\n", ckpt);
        free(j);
        return -1;
    }
    const char *in = jkey(j, "image_normalization"), *nm = in && *jws(in) == '{' ? jkey(in, "mode") : in;
    c->norm = jis(nm, "divide") || jis(nm, "divide_255") ? NORM_DIV255 : jis(nm, "clip_divide") ? NORM_CLIP200 : NORM_ROBUST;
    /* the training recipe: train.py's optimiser (create_optimizer: sgd momentum 0.99 nesterov, or adamw), grad_clip, the
       default loss term (LabelSmoothedDCAndBCELoss, dice 0.25, ce 1) */
    const char *op = jkey(j, "optimizer");
    c->opt = !op || jis(op, "sgd") ? OPT_SGD : jis(op, "adamw") ? OPT_ADAMW : -1;
    if (c->opt < 0) snprintf(c->notrain, sizeof c->notrain, "optimizer %.30s", op);
    jdbl(jkey(j, "learning_rate"), &c->lr), jdbl(jkey(j, "weight_decay"), &c->wd), jdbl(jkey(j, "optimizer_momentum"), &c->mom);
    const char *nv = jkey(j, "optimizer_nesterov");
    if (nv && *jws(nv) == 'f') c->nesterov = 0;
    c->clip = 0;
    jdbl(jkey(j, "grad_clip"), &c->clip);
    const char *lc = jkey(j, "loss");
    if (jkey(lc, "terms")) snprintf(c->notrain, sizeof c->notrain, "a loss.terms list (not the default LabelSmoothedDCAndBCELoss)");
    c->bce_ls = 0;
    jdbl(jkey(j, "bce_label_smoothing"), &c->bce_ls), jdbl(jkey(lc, "bce_label_smoothing"), &c->bce_ls);
    jdbl(jkey(lc, "dice_weight"), &c->w_dice), jdbl(jkey(lc, "ce_weight"), &c->w_ce);
    double dls = 0;
    if (jdbl(jkey(lc, "dice_label_smoothing"), &dls) && dls != 0) snprintf(c->notrain, sizeof c->notrain, "dice label smoothing");
    free(j);
    if (m->p->tile % 32 == 0) c->tile = m->p->tile;   /* (inksdk --tile: the net is convolutional) */
    if (c->tile != m->p->tile || c->depth != m->p->depth) {
        fprintf(stderr, "ink: %s: the checkpoint's tile %d x depth %d, the profile's %d x %d\n", ckpt, c->tile, c->depth, m->p->tile, m->p->depth);
        return -1;
    }
    return 0;
}

/* ---- the net ---- */
static nt lrelu(nt x) { return nt_max(x, nt_muls(x, 0.01)); }
static nt inorm(nt x, const char *pre) { return ink_gn(x, pre, (int)nt_dim(x, 1), 1e-5); }   /* InstanceNorm(affine) */
static nt cnl(nt x, const char *pre, int64_t co, int k, int s, int bias, int act)   /* ConvDropoutNormReLU: pre.conv, pre.norm */
{
    char a[160], b[160];
    snprintf(a, sizeof a, "%s.conv", pre), snprintf(b, sizeof b, "%s.norm", pre);
    nt y = inorm(ink_conv(x, a, co, (int[]){k, k}, (int[]){s, s}, (int[]){k / 2, k / 2}, bias), b);
    return act ? lrelu(y) : y;
}
static nt basic_block(nt x, const char *pre, int64_t co, int s)
{
    char nm[160];
    snprintf(nm, sizeof nm, "%s.conv1", pre);
    nt o = cnl(x, nm, co, 3, s, 1, 1);
    snprintf(nm, sizeof nm, "%s.conv2", pre);
    o = cnl(o, nm, co, 3, 1, 1, 0);
    nt r = x;
    if (s != 1) r = nt_avg_pool(r, (int[]){s, s}, (int[]){s, s}, nullptr);
    if (nt_dim(x, 1) != co) {
        snprintf(nm, sizeof nm, "%s.skip.%d", pre, s != 1);
        r = cnl(r, nm, co, 1, 1, 0, 0);
    }
    return lrelu(nt_add(o, r));
}
static nt transp(nt x, const char *pre, int64_t co, int s)   /* ConvTranspose2d(kernel = stride = s): a 1^2 conv to co s^2, pixel shuffle */
{
    const int64_t ci = nt_dim(x, 1);
    nt w = ink_P(4, (int64_t[]){ci, co, s, s}, sqrt(1.0 / (double)(co * s * s)), 0, "%s.weight", pre);
    nt w2 = ink_rs(nt_permute(w, (int[]){1, 2, 3, 0}), 4, co * s * s, ci, (int64_t)1, (int64_t)1);
    nt y = s == 1 ? nt_conv(x, w2, nullptr, nullptr, nullptr, 1) : nt_pixel_shuffle(nt_conv(x, w2, nullptr, nullptr, nullptr, 1), (int[]){s, s});
    return nt_add(y, ink_chanv(ink_P1(co, 0, "%s.bias", pre), 4));
}
/* the net's logits [B][1][T][T] of x [B][1][depth][T][T], its parameters under the prefix pre (reader v5's planar reader is this net: lib/ink_reader5.c) */
nt ink_stem2d(nt x, const char *pre, int S, int ns, const int *feat, const int *blocks, const int *stride, const int *dconv)
{
    char nm[160], n2[160];
    /* LocalDepthFusionStem */
    snprintf(nm, sizeof nm, "%sdepth_fusion.features.0", pre), snprintf(n2, sizeof n2, "%sdepth_fusion.features.1", pre);
    nt f = lrelu(inorm(ink_conv(x, nm, S, (int[]){3, 3, 3}, nullptr, (int[]){1, 1, 1}, 0), n2));
    snprintf(nm, sizeof nm, "%sdepth_fusion.features.3", pre), snprintf(n2, sizeof n2, "%sdepth_fusion.features.4", pre);
    f = lrelu(inorm(ink_conv(f, nm, S, (int[]){3, 3, 3}, nullptr, (int[]){1, 1, 1}, 0), n2));
    snprintf(nm, sizeof nm, "%sdepth_fusion.attention_logits", pre);
    nt w = nt_softmax(ink_conv(f, nm, 1, (int[]){1, 1, 1}, nullptr, nullptr, 1), 2);
    nt y = ink_cat2(nt_sum(nt_mul(f, w), 1u << 2, 0), nt_amax(f, 1u << 2, 0), 1);
    /* the 2D U-Net */
    snprintf(nm, sizeof nm, "%snetwork.shared_encoder.stem.convs.0", pre);
    y = cnl(y, nm, feat[0], 3, 1, 1, 1);
    nt sk[MAXS];
    for (int s = 0; s < ns; s++) {
        for (int b = 0; b < blocks[s]; b++) {
            snprintf(nm, sizeof nm, "%snetwork.shared_encoder.stages.%d.blocks.%d", pre, s, b);
            y = basic_block(y, nm, feat[s], b ? 1 : stride[s]);
        }
        sk[s] = y;
    }
    nt lr = sk[ns - 1];
    for (int s = 0; s < ns - 1; s++) {
        const int lo = ns - 1 - s;   /* the level below */
        snprintf(nm, sizeof nm, "%snetwork.shared_decoder.transpconvs.%d", pre, s);
        nt u = ink_cat2(transp(lr, nm, feat[lo - 1], stride[lo]), sk[lo - 1], 1);
        for (int k = 0; k < dconv[s]; k++) {
            snprintf(nm, sizeof nm, "%snetwork.shared_decoder.stages.%d.convs.%d", pre, s, k);
            u = cnl(u, nm, feat[lo - 1], 3, 1, 1, 1);
        }
        lr = u;
    }
    snprintf(nm, sizeof nm, "%snetwork.task_heads.ink", pre);
    return ink_conv(lr, nm, 1, (int[]){1, 1}, nullptr, nullptr, 1);
}
static nt forward(ink_model *m, nt x)
{
    const cfg9 *c = m->cfg;
    const int64_t B = nt_dim(x, 0), T = nt_dim(x, -1);
    nt z = ink_stem2d(x, "", c->stem, c->ns, c->feat, c->blocks, c->stride, c->dconv);
    if (c->logits) return z;   /* training: [B][1][T][T] logits */
    nt p = nt_sigmoid(z);
    if (nt_dim(p, 2) != T) p = nt_upsample_linear(p, (int64_t[]){T, T}, 0);   /* logits_to_probabilities */
    return ink_rs(p, 3, B, T, T);
}

/* ---- vesuvius normalize_robust on uint8 values (with zero fill): exact order statistics from the histogram ---- */
typedef struct { float v; int64_t n; } atom;
static float kth(const atom *a, int na, int64_t k)   /* the k-th (0-based) value of atoms sorted by v */
{
    for (int i = 0; i < na; i++) {
        if (k < a[i].n) return a[i].v;
        k -= a[i].n;
    }
    return a[na - 1].v;
}
static int cmpatom(const void *x, const void *y)
{
    const float a = ((const atom *)x)->v, b = ((const atom *)y)->v;
    return (a > b) - (a < b);
}
static double pct(const int64_t *h, int64_t n, double q)   /* np.percentile(linear) of the histogram's values */
{
    const double vi = q / 100.0 * (double)(n - 1);
    const int64_t lo = (int64_t)floor(vi);
    const double g = vi - (double)lo;
    double a = 0, b = 0;
    int64_t k = 0;
    int got = 0;
    for (int v = 0; v < 256 && got < 2; v++) {
        if (!h[v]) continue;
        if (!got && lo < k + h[v]) a = v, got = 1;
        if (got == 1 && lo + 1 < k + h[v]) b = v, got = 2;
        k += h[v];
    }
    if (got < 2) b = a;
    const double d = b - a;
    return g >= 0.5 ? b - d * (1 - g) : a + d * g;
}
/* lo, hi: the 1st and 99th percentile of the n values of histogram h; the median and the MAD of the values clipped to them */
void ink_robust_stats(const int64_t *h, int64_t n, float *plo, float *phi, float *pmed, float *pmad)
{
    const float lo = (float)pct(h, n, 1.0), hi = (float)pct(h, n, 99.0);
    /* the clipped values as atoms */
    atom a[258];
    int na = 0;
    int64_t below = 0, above = 0;
    for (int v = 0; v < 256; v++) {
        if (!h[v]) continue;
        if ((float)v <= lo) below += h[v];
        else if ((float)v >= hi) above += h[v];
        else a[na++] = (atom){(float)v, h[v]};
    }
    atom s[258];
    int ns = 0;
    if (below) s[ns++] = (atom){lo, below};
    for (int i = 0; i < na; i++) s[ns++] = a[i];
    if (above) s[ns++] = (atom){hi, above};
    const float med = n % 2 ? kth(s, ns, n / 2) : (float)(((double)kth(s, ns, n / 2 - 1) + (double)kth(s, ns, n / 2)) / 2);
    atom d[258];
    for (int i = 0; i < ns; i++) d[i] = (atom){fabsf(s[i].v - med), s[i].n};
    qsort(d, (size_t)ns, sizeof *d, cmpatom);
    const float mad = n % 2 ? kth(d, ns, n / 2) : (float)(((double)kth(d, ns, n / 2 - 1) + (double)kth(d, ns, n / 2)) / 2);
    *plo = lo, *phi = hi, *pmed = med, *pmad = mad;
}
static void robust(const uint8_t *u, int64_t n, float *out)
{
    int64_t h[256] = {0};
    for (int64_t i = 0; i < n; i++) h[u[i]]++;
    float lo, hi, med, mad;
    ink_robust_stats(h, n, &lo, &hi, &med, &mad);
    double sm = 1.4826 * (double)mad;
    if (!isfinite(sm) || sm < 1e-6) {   /* the fallbacks: the pre-clip std, half the percentile span, else 1 */
        double m1 = 0, m2 = 0;
        for (int v = 0; v < 256; v++) m1 += (double)v * (double)h[v];
        m1 /= (double)n;
        for (int v = 0; v < 256; v++) m2 += ((double)v - m1) * ((double)v - m1) * (double)h[v];
        const double sd = sqrt(m2 / (double)n), span = ((double)hi - (double)lo) / 2;
        sm = sd >= 1e-6 ? sd : span >= 1e-6 ? span : 1.0;
    }
    const float scale = (float)sm;
    float lut[256];
    for (int v = 0; v < 256; v++) {
        const float c = (float)v < lo ? lo : (float)v > hi ? hi : (float)v;
        lut[v] = (c - med) / scale;
    }
    for (int64_t i = 0; i < n; i++) out[i] = lut[u[i]];
}

/* the patch at (y0, x0), direction d (1 forward, 2 reverse) as OmeZarrBlockDataset prepares it, into out [depth][tile][tile]
   (raw: scratch of that size); 0 if its raw values are all 0 (skipped upstream) */
static int prep9(const cfg9 *c, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int d, int64_t y0, int64_t x0, uint8_t *raw, float *out)
{
    const int T = c->tile, ND = c->depth;
    const int64_t tv = (int64_t)ND * T * T, z0 = D / 2 - ND / 2, vh = H - y0 < T ? H - y0 : T, vw = W - x0 < T ? W - x0 : T;
    memset(raw, 0, (size_t)tv);
    int any = 0;
    for (int z = 0; z < ND; z++) {
        const int64_t zz = d == 2 ? z0 + ND - 1 - z : z0 + z;
        for (int64_t y = 0; y < vh; y++)
            for (int64_t x = 0; x < vw; x++) any |= raw[((int64_t)z * T + y) * T + x] = vol[(zz * H + y0 + y) * W + x0 + x];
    }
    if (!any) return 0;
    if (c->norm == NORM_ROBUST) robust(raw, tv, out);
    else
        for (int64_t i = 0; i < tv; i++) out[i] = (float)(c->norm == NORM_CLIP200 && raw[i] > 200 ? 200 : raw[i]) * (float)(1.0 / 255.0);
    return 1;
}
static int prepare9(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, float *out)
{
    const cfg9 *c = m->cfg;
    if (D < c->depth) return -1;
    uint8_t *raw = malloc((size_t)c->depth * (size_t)c->tile * (size_t)c->tile);
    const int r = prep9(c, vol, D, H, W, dir == INK_REVERSE ? 2 : 1, y0, x0, raw, out);
    free(raw);
    return r;
}
static int positions(int64_t len, int tile, int stride, int64_t *pos)   /* _sliding_positions_1d */
{
    if (len <= tile) return pos[0] = 0, 1;
    int n = 0;
    for (int64_t s = 0; s < len - tile + 1; s += stride) pos[n++] = s;
    if (pos[n - 1] != len - tile) pos[n++] = len - tile;
    return n;
}
typedef struct {
    const cfg9 *c;
    const uint8_t *vol;
    int64_t D, H, W;
    int d;
    const int64_t *by, *bx;
    const float *wm;
    float *num, *den;
} job;
static void prep_tile(void *v, int64_t i, float *x)
{
    const job *j = v;
    uint8_t *raw = malloc((size_t)j->c->depth * (size_t)j->c->tile * (size_t)j->c->tile);
    prep9(j->c, j->vol, j->D, j->H, j->W, j->d, j->by[i], j->bx[i], raw, x);
    free(raw);
}
static void blend_tile(void *v, int64_t i, const float *prob)
{
    const job *j = v;
    const int T = j->c->tile;
    const int64_t vh = j->H - j->by[i] < T ? j->H - j->by[i] : T, vw = j->W - j->bx[i] < T ? j->W - j->bx[i] : T;
    for (int64_t y = 0; y < vh; y++)
        for (int64_t x = 0; x < vw; x++) {
            const int64_t o = (j->by[i] + y) * j->W + j->bx[i] + x;
            const float w = j->wm[y * T + x];
            j->num[o] += prob[y * T + x] * w, j->den[o] += w;
        }
}
static int64_t infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    const cfg9 *c = m->cfg;
    const int T = c->tile, ND = c->depth, half = (int)lround(T * 0.5) > 1 ? (int)lround(T * 0.5) : 1;
    const int st = m->p->tile == T && m->p->stride > half ? m->p->stride : half;   /* (inksdk --stride: wider than the author's half a tile) */
    if (D < ND) { fprintf(stderr, "ink: %s needs %d layers, the volume has %lld\n", m->p->id, ND, (long long)D); return -1; }
    int64_t *py = malloc(sizeof(int64_t) * (size_t)(H / st + 3)), *px = malloc(sizeof(int64_t) * (size_t)(W / st + 3));
    const int ny = positions(H, T, st, py), nx = positions(W, T, st, px);
    /* the Hann importance map */
    float hw[T], *wm = malloc(sizeof(float) * (size_t)T * T), mx = 0;
    const float k2 = (float)(2 * M_PI / (T - 1));
    for (int i = 0; i < T; i++) hw[i] = T == 1 ? 1.0f : cosf((float)i * k2) * -0.5f + 0.5f;
    for (int i = 0; i < T * T; i++) wm[i] = hw[i / T] * hw[i % T], mx = fmaxf(mx, wm[i]);
    if (mx < 1.1920929e-07f) mx = 1.1920929e-07f;
    for (int i = 0; i < T * T; i++) wm[i] = fmaxf(wm[i] / mx, 1e-3f);
    float *num = malloc(sizeof(float) * (size_t)(H * W)), *den = malloc(sizeof(float) * (size_t)(H * W));
    const int64_t nb = (int64_t)ny * nx, z0 = D / 2 - ND / 2;
    uint8_t *ok = calloc((size_t)(H * W), 1);   /* CT in one of the planes read */
    for (int64_t z = z0; z < z0 + ND; z++)
        for (int64_t i = 0; i < H * W; i++) ok[i] |= vol[z * H * W + i] != 0;
    int64_t *by = malloc(sizeof(int64_t) * (size_t)nb), *bx = malloc(sizeof(int64_t) * (size_t)nb), n = 0, ran = 0;
    for (int64_t b = 0; b < nb; b++) {   /* all-zero patches are skipped upstream */
        const int64_t y0 = py[b / nx], x0 = px[b % nx];
        int any = 0;
        for (int64_t y = y0; y < y0 + T && y < H && !any; y++) any = memchr(ok + y * W + x0, 1, (size_t)(W - x0 < T ? W - x0 : T)) != nullptr;
        if (any) by[n] = y0, bx[n] = x0, n++;
    }
    for (int d = 1; d <= 2; d++) {
        float *out = d == 1 ? fwd : rev;
        if (!(dir & d) || !out) continue;
        memset(num, 0, sizeof(float) * (size_t)(H * W)), memset(den, 0, sizeof(float) * (size_t)(H * W));
        ink_run_piped(m, n, prep_tile, blend_tile, &(job){c, vol, D, H, W, d, by, bx, wm, num, den});
        ran += n;
        if (d == 1) ink_add_sums(num, den, H * W);
        const int fl = ink_float_maps();
        for (int64_t i = 0; i < H * W; i++) {   /* write_output_tiff, then the adapter's / 255 */
            float p = den[i] > 1e-6f ? num[i] / den[i] : num[i];
            p = isfinite(p) ? fminf(fmaxf(p, 0), 1) : 0;
            out[i] = fl ? p : (float)(uint8_t)(p * 255.0f) / 255.0f;
        }
    }
    if (valid) memset(valid, 1, (size_t)(H * W));   /* the SDK: the prepared validity, else everywhere */
    free(py), free(px), free(wm), free(ok), free(num), free(den), free(by), free(bx);
    return ran;
}

/* ---- one training step: train.py's (fp32; no autocast / grad scaler), the 2D "flat" mode's loss on the logits:
   LabelSmoothedDCAndBCELoss = w_ce sum(BCEWithLogits(z, y (1 - s) + s / 2) mask) / max(sum mask, 1e-8)
   - w_dice mean over samples of (2 sum(p y mask) + 1) / max(sum(y mask) + sum(p mask) + 1, 1e-8), p = sigmoid(z);
   clip_grad_norm_(grad_clip); SGD (momentum, dampening 0, nesterov, weight decay added to the gradient) or AdamW ---- */
static double train9(ink_model *m, const float *x, const float *y, const float *mask, double lr)
{
    cfg9 *c = m->cfg;
    if (c->notrain[0]) { fprintf(stderr, "ink: %s: training not ported: %s\n", m->p->id, c->notrain); return NAN; }
    const int64_t B = m->batch, T = c->tile;
    const int n = ink_reg_params(nullptr, nullptr);
    nt *P = malloc(sizeof(nt) * (size_t)n), *G = malloc(sizeof(nt) * (size_t)n);
    const char **nm = malloc(sizeof(char *) * (size_t)n);
    ink_reg_params(P, nm);
    const int nb = c->opt == OPT_ADAMW ? 2 : 1;
    c->t++;
    const float sc[3] = {(float)(lr >= 0 ? lr : -lr * c->lr), (float)(1 - pow(c->beta1, (double)c->t)), (float)(1 - pow(c->beta2, (double)c->t))};
    float L = NAN;
    nt_step_begin();
    if (!c->buf) {
        c->buf = malloc(sizeof(nt) * (size_t)(n * nb));
        for (int i = 0; i < n; i++)
            for (int k = 0; k < nb; k++) {
                char b[300];
                int64_t sh[NT_MAXDIM];
                for (int a = 0; a < nt_rank(P[i]); a++) sh[a] = nt_dim(P[i], a);
                snprintf(b, sizeof b, "opt.%s.%s", k ? "v" : "m", nm[i]);
                c->buf[i * nb + k] = nt_state(b, nt_rank(P[i]), sh);
            }
    }
    nt xi = nt_input(NT_F32, 5, (int64_t[]){B, 1, c->depth, T, T}, x), yt = nt_input(NT_F32, 4, (int64_t[]){B, 1, T, T}, y);
    nt mk = mask ? nt_input(NT_F32, 4, (int64_t[]){B, 1, T, T}, mask) : nt_full(NT_F32, 4, (int64_t[]){B, 1, T, T}, 1);
    nt s = nt_input(NT_F32, 1, (int64_t[]){3}, sc), lrt = ink_sl(s, 0, 0, 1), c1 = ink_sl(s, 0, 1, 2), c2 = ink_sl(s, 0, 2, 3);
    c->logits = 1;
    nt z = forward(m, xi);
    c->logits = 0;
    nt ts = nt_adds(nt_muls(yt, 1 - c->bce_ls), 0.5 * c->bce_ls);
    nt bce = nt_add(nt_sub(nt_relu(z), nt_mul(z, ts)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(z))), 1)));
    nt ce = nt_div(nt_sum_all(nt_mul(bce, mk)), nt_clamp(nt_sum_all(mk), 1e-8, HUGE_VAL));
    nt p = nt_sigmoid(z), ym = nt_mul(yt, mk);
    const unsigned hw = 1u << 2 | 1u << 3;
    nt I = nt_sum(nt_mul(p, ym), hw, 0), Ps = nt_sum(nt_mul(p, mk), hw, 0), Gs = nt_sum(ym, hw, 0);
    nt dc = nt_mean_all(nt_div(nt_adds(nt_muls(I, 2), 1), nt_clamp(nt_adds(nt_add(Gs, Ps), 1), 1e-8, HUGE_VAL)));
    nt loss = nt_sub(nt_muls(ce, c->w_ce), nt_muls(dc, c->w_dice));
    nt_out(loss, &L);
    nt_grad(loss, n, P, G);
    nt coef = nt_const(1);
    if (c->clip > 0) {
        /* the squared norms gathered 32 at a time (one kernel may touch at most 256 buffers) */
        nt part[64], sq = nullptr;
        int np = 0;
        for (int i0 = 0; i0 < n; i0 += 32) {
            nt e[32];
            const int k = n - i0 < 32 ? n - i0 : 32;
            for (int i = 0; i < k; i++) e[i] = ink_rs(nt_sum_all(nt_square(G[i0 + i])), 1, (int64_t)1);
            part[np++] = nt_sum_all(nt_concat(k, e, 0));
        }
        for (int i = 0; i < np; i++) sq = sq ? nt_add(sq, part[i]) : part[i];
        coef = nt_clamp(nt_muls(nt_recip(nt_adds(nt_sqrt(sq), 1e-6)), c->clip), -HUGE_VAL, 1);
    }
    for (int i = 0; i < n; i++) {
        nt g = nt_mul(G[i], coef), w = P[i], mb = c->buf[i * nb];
        if (c->opt == OPT_SGD) {
            nt d = c->wd ? nt_add(g, nt_muls(w, c->wd)) : g;
            nt b = nt_add(nt_muls(mb, c->mom), d);   /* torch's first buffer is the gradient: mb starts at 0 */
            nt u = c->nesterov ? nt_add(d, nt_muls(b, c->mom)) : b;
            nt_assign(w, nt_sub(w, nt_mul(u, lrt))), nt_assign(mb, b);
        } else {
            nt vb = c->buf[i * nb + 1];
            nt w1 = nt_sub(w, nt_mul(w, nt_muls(lrt, c->wd)));   /* decoupled decay */
            nt m1 = nt_add(nt_muls(mb, c->beta1), nt_muls(g, 1 - c->beta1)), v1 = nt_add(nt_muls(vb, c->beta2), nt_muls(nt_square(g), 1 - c->beta2));
            nt den = nt_adds(nt_div(nt_sqrt(v1), nt_sqrt(c2)), c->eps);
            nt_assign(w, nt_sub(w1, nt_div(nt_mul(m1, nt_div(lrt, c1)), den))), nt_assign(mb, m1), nt_assign(vb, v1);
        }
    }
    nt_step_end();
    free(P), free(G), free(nm);
    return L;
}

/* ---- distillation (ink_distill_step): soft targets y, pixel weights w: sum(w BCE(z, y)) / sum w + 0.5 (1 - the batch's soft
   Dice 2 sum(w p y) / sum(w (p^2 + y^2))) ---- */
static nt soft_loss(ink_model *m, nt x, nt y, nt w, void *arg)
{
    (void)arg;
    cfg9 *c = m->cfg;
    c->logits = 1;
    nt z = forward(m, x);
    c->logits = 0;
    nt bce = nt_add(nt_sub(nt_relu(z), nt_mul(z, y)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(z))), 1)));
    nt p = nt_sigmoid(z), wp = nt_mul(w, p);
    nt ce = nt_div(nt_sum_all(nt_mul(bce, w)), nt_adds(nt_sum_all(w), 1e-6));
    nt dc = nt_div(nt_adds(nt_muls(nt_sum_all(nt_mul(wp, y)), 2), 1),
                   nt_adds(nt_add(nt_sum_all(nt_mul(wp, p)), nt_sum_all(nt_mul(w, nt_square(y)))), 1));
    return nt_add(ce, nt_muls(nt_sub(nt_const(1), dc), 0.5));
}
double ink_distill_step(ink_model *m, const float *x, const float *y, const float *w, double lr, double wd)
{
    if (m->p->fam != INK_INK9UM) { fprintf(stderr, "ink: %s: distillation is the ink_9um nets' only\n", m->p->id); return NAN; }
    return ink_train_adamw(m, lr, wd, soft_loss, nullptr, x, y, w, lr);
}

const ink_ops ink_ink9um_ops = {open9, forward, nullptr, infer, train9, prepare9};
