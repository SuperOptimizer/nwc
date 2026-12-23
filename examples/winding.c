/* winding: the Vesuvius Challenge winding surface model (huggingface.co/scrollprize/winding_surface_model,
   atlas_joint_192_v4_step9000.pt), ported from its source: ScrollPrize/villa commit 514d256b8c73,
   vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/model.py (AtlasSurfaceModel), atlas_winding/model.py
   (AtlasWindingModel), atlas_winding/atlas_mini_h.py (AtlasMiniH: Decoder, standardise), and the backbone
   dinovol/dinovol_2/model/{dinov2_eva,patch_encode_decode,rope}.py (Eva with the 'deeper' CNN embedding and Compass RoPE),
   with the exact config configs/atlas_joint_192_v4.json. Parameter names and shapes are the checkpoint's (state-dict keys,
   torch layouts), so nt_load_pt loads it as it is.

   encode (one 192^3 cube): standardise -> CNN embedding (conv stem, BasicBlockD stages 32 64 128 256 at strides 1 2 2 2,
   channel LayerNorm + ReLU) -> 1^3 to 480 -> cls + 4 registers + 24^3 tokens -> 10 EVA blocks (10 heads of 48, QK RMSNorm,
   Compass RoPE, SwiGLU 3456, layer scale) -> LN -> two zero-init residual 3D blocks on the /8 tokens -> U-Net decoder over the
   CNN skips (120 88 56 32, transposed 2^3 convs, GN + SiLU residual blocks) -> band logits, unit normal; token context +
   embedding (32, unit) and phase heads at full resolution; tok_proj (480 -> 320).
   decode (M sheets of the cube, each an anchor, a frame (t_u, t_v, n), its phase phi and embedding): a 12-channel winding
   affinity at /8 from the detached heads -> scene (384) -> 2^3-pooled keys; 625 UV queries (25 x 25, sin-cos positions)
   through 10 blocks of self-attention, cross-attention to the scene and a GELU MLP; at blocks 2, 5, 8 a deformable block
   (the scene sampled trilinearly at the current coarse surface and +-8 voxels along its normals) and a cross-sheet block
   (attention to the other sheets' 5 x 5 pooled tokens and a null token); coarse 25^2 points (tanh-bounded offsets in the
   frame) and validity; then three 2D refiners at 49^2 on normal profiles of the full-resolution heads sampled along the
   local normals (radii 16 / 6 / 3, caps 24 / 8 / 3).

   The sheets come from the source's discover_windings_in_cube (a host-side clustering of the band, normal, embedding and
   phase: discover(), --discover) or a file; the training step uses band_normal_loss (exact) and surface_decoder_loss: by default its vertex and validity terms (decomposed
   normal / tangent vertex loss and BCE + Dice validity on every refinement step, without the curvature / tail / closest-point
   / grid-regularisation terms; --full-loss all of them), with the config's per-group AdamW learning rates.

     build/examples/winding infer|train CKPT.pt [options]
       --ref DIR      input ct.u8 (192^3), sheets.f32 (M x 45: anchor zyx, frame 3x3, phi, emb 32), targets for train;
                      outputs are compared with DIR's *.f32 (ref_winding.py) and written to --out
       --zarr PATH --zyx Z Y X   read the cube from a zarr instead
       --weights model|ema --steps N --bench N (timed steps)
       --out DIR      infer: the decoded surfaces (pts_r*, valid_r*), sheets.f32 and the encoder's band, phase and normal
                      (scripts/sheetcmp.py, scripts/normflip.py compare two runs' as sheet discovery sees them)
       --save F.nwck  train: the weights and AdamW's state; winding train F.nwck resumes from it (moments, step count)
       --export F.pt  the weights as a PyTorch checkpoint, {"model": state dict} (train --steps 0: a conversion); the tensors
                      nwc does not build (buffers, unused modules) from CKPT.pt, or --export-base F.pt (resuming a .nwck)
       --discover N   the sheets from discover_windings_in_cube on this run's own encoder outputs (at most N, 0 its default)
       --full-loss    train with the whole surface_decoder_loss (curvature weights, tail, closest point, partial-GT masks,
                      overhang, grid regularisation, winding consistency) instead of its vertex and validity terms */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zstd.h>
#include "nt.h"
#include "nt_data.h"
#include "nt_wds.h"

/* ---- configuration (atlas_joint_192_v4.json; AtlasMiniH / dinovol backbone constants) ---- */
static int SIDE = 192, TOK = 24;   /* the cube (--side, a multiple of 16; the model is trained at 192) and its token grid */
enum { EMB = 480, NHEAD = 10, HD = 48, DEPTH = 10, MLPH = 3456, NPRE = 5, EDIM = 32 };
enum { DIM = 384, SH = 12, SHD = 32, NLAYER = 10, GC = 25, GF = 49, NREF = 3, NRAD = 7, RC = 160, POOLG = 5 };
static const double SPACING = 5.0, SPAN_SCALE = 2.0;
static const double RADII[NREF][NRAD] = {{-16, -10, -5, 0, 5, 10, 16}, {-6, -3, -1.5, 0, 1.5, 3, 6}, {-3, -1.5, -0.75, 0, 0.75, 1.5, 3}};
static const double CAPS[NREF] = {24, 8, 3};
static const int RDIL[4] = {1, 2, 4, 1};
static const int TAPS[3] = {2, 5, 8}, AUX_TAP = 5;

/* ---- parameters by state-dict name ---- */
typedef enum { G_BACKBONE, G_DECODER, G_TREFINE, G_HEADS, G_SURFACE, NGROUP } pgroup;
static const double GROUP_LR[NGROUP] = {3e-6, 2e-5, 1.5e-5, 6e-5, 1.2e-4};
static struct { nt p; char *name; pgroup g; } PS[1024];
static int NPS;
static pgroup cur_group;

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
    PS[NPS].p = p, PS[NPS].name = strdup(nm), PS[NPS].g = cur_group;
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

/* ---- layers in torch's layouts ---- */
static nt chanv(nt v, int rank)   /* [C] -> [1][C][1..] */
{
    int64_t s[NT_MAXDIM];
    for (int i = 0; i < rank; i++) s[i] = i == 1 ? nt_dim(v, 0) : 1;
    return nt_reshape(v, rank, s);
}
/* Conv3d / Conv2d: weight [Co][Ci][k..] named pre.weight, bias pre.bias */
static nt conv(nt x, const char *pre, int64_t co, int k, int stride, int pad, int dil, int bias)
{
    const int nd = nt_rank(x) - 2;
    int64_t ws[5] = {co, nt_dim(x, 1), k, k, k};
    const int s[3] = {stride, stride, stride}, p[3] = {pad, pad, pad}, d[3] = {dil, dil, dil};
    nt w = P(2 + nd, ws, 1 / sqrt((double)(nt_dim(x, 1) * k * k * (nd == 3 ? k : 1))), "%s.weight", pre);
    nt y = nt_conv(x, w, s, p, d, 1);
    return bias ? nt_add(y, chanv(P1(co, 0, cat(pre, ".bias")), nt_rank(y))) : y;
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
/* Linear: weight [out][in], y = x W^T + b */
static nt linear(nt x, const char *pre, int64_t out, int bias)
{
    const int64_t in = nt_dim(x, -1);
    nt w = P(2, (int64_t[]){out, in}, 1 / sqrt((double)in), "%s.weight", pre);
    nt y = nt_matmul(x, nt_transpose(w, 0, 1));
    return bias ? nt_add(y, P1(out, 0, cat(pre, ".bias"))) : y;
}
static nt gn(nt x, const char *pre) { return nt_group_norm(x, 8, P1(nt_dim(x, 1), -1, cat(pre, ".weight")), P1(nt_dim(x, 1), 0, cat(pre, ".bias")), 1e-5); }
static nt ln(nt x, const char *pre) { return nt_layer_norm(x, P1(nt_dim(x, -1), -1, cat(pre, ".weight")), P1(nt_dim(x, -1), 0, cat(pre, ".bias")), 1e-5); }
static nt cln(nt x, const char *pre)   /* dinovol LayerNormNd: over the channels of [N][C][...], eps 1e-5 */
{
    const int r = nt_rank(x);
    nt c = nt_sub(x, nt_mean(x, 2, 1));
    nt y = nt_mul(c, nt_rsqrt(nt_adds(nt_mean(nt_square(c), 2, 1), 1e-5)));
    return nt_add(nt_mul(y, chanv(P1(nt_dim(x, 1), -1, cat(pre, ".weight")), r)), chanv(P1(nt_dim(x, 1), 0, cat(pre, ".bias")), r));
}
static nt l2norm(nt x, int axis)   /* F.normalize(x, dim=axis, eps=1e-6) */
{
    if (axis < 0) axis += nt_rank(x);
    return nt_div(x, nt_max(nt_sqrt(nt_sum(nt_square(x), 1u << axis, 1)), nt_const(1e-6)));
}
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
#define rs(x, r, ...) nt_reshape((x), (r), (int64_t[]){__VA_ARGS__})   /* every dim as int64_t */
static nt pool(nt x, int k, int is_max)
{
    const int kk[3] = {k, k, k};
    return is_max ? nt_max_pool(x, kk, nullptr, nullptr) : nt_avg_pool(x, kk, nullptr, nullptr);
}
static nt fin(int rank, const int64_t *sh, const float *v) { return nt_input(NT_F32, rank, sh, v); }

/* ---- the dinovol backbone (Eva + PatchEmbedDeeper) ---- */
static nt conv_norm(nt x, const char *pre, int64_t co, int k, int stride, int bias, int relu)   /* ConvDropoutNormReLU */
{
    nt y = cln(conv(x, cat(pre, ".conv"), co, k, stride, (k - 1) / 2, 1, bias), cat(pre, ".norm"));
    return relu ? nt_relu(y) : y;
}
static nt basic_block(nt x, const char *pre, int64_t co, int stride)   /* BasicBlockD */
{
    nt r = x;
    if (stride > 1) r = pool(r, 2, 0);
    if (nt_dim(x, 1) != co) r = conv_norm(r, cat(pre, stride > 1 ? ".skip.1" : ".skip.0"), co, 1, 1, 0, 0);
    nt y = conv_norm(conv_norm(x, cat(pre, ".conv1"), co, 3, stride, 0, 1), cat(pre, ".conv2"), co, 3, 1, 0, 0);
    return nt_relu(nt_add(y, r));
}
static nt eva_block(nt x, int b, const float *coords)
{
    char pre[64];
    snprintf(pre, sizeof pre, "winding.atlas.backbone.blocks.%d", b);
    const int64_t B = nt_dim(x, 0), N = nt_dim(x, 1);
    nt h = ln(x, cat(pre, ".norm1"));
    nt qkv = nt_permute(rs(linear(h, cat(pre, ".attn.qkv"), 3 * EMB, 0), 5, B, N, (int64_t)3, (int64_t)NHEAD, (int64_t)HD), (int[]){2, 0, 3, 1, 4});
    nt q = rs(sl(qkv, 0, 0, 1), 4, B, (int64_t)NHEAD, N, (int64_t)HD), k = rs(sl(qkv, 0, 1, 2), 4, B, (int64_t)NHEAD, N, (int64_t)HD);
    nt v = rs(sl(qkv, 0, 2, 3), 4, B, (int64_t)NHEAD, N, (int64_t)HD);
    nt qn = P1(HD, -1, cat(pre, ".attn.q_norm.weight")), kn = P1(HD, -1, cat(pre, ".attn.k_norm.weight"));
    q = nt_mul(nt_mul(q, nt_rsqrt(nt_adds(nt_mean(nt_square(q), 8, 1), 1e-6))), qn);
    k = nt_mul(nt_mul(k, nt_rsqrt(nt_adds(nt_mean(nt_square(k), 8, 1), 1e-6))), kn);
    nt radii = P(2, (int64_t[]){NHEAD, HD / 2}, 0.1, "%s.rope_embed.radii", pre);
    nt ang = P(3, (int64_t[]){NHEAD, HD / 2, 2}, 1.0, "%s.rope_embed.angles", pre);
    q = nt_rope_compass(q, radii, ang, coords, N - NPRE, NPRE), k = nt_rope_compass(k, radii, ang, coords, N - NPRE, NPRE);
    nt a = rs(nt_transpose(nt_attention(q, k, v, nullptr), 1, 2), 3, B, N, (int64_t)EMB);
    a = linear(a, cat(pre, ".attn.proj"), EMB, 1);
    x = nt_add(x, nt_mul(P1(EMB, -1e-5, cat(pre, ".gamma_1")), a));
    nt m = linear(ln(x, cat(pre, ".norm2")), cat(pre, ".mlp.fc1"), 2 * MLPH, 1);
    m = linear(nt_mul(nt_silu(sl(m, -1, 0, MLPH)), sl(m, -1, MLPH, 2 * MLPH)), cat(pre, ".mlp.fc2"), EMB, 1);
    return nt_add(x, nt_mul(P1(EMB, -1e-5, cat(pre, ".gamma_2")), m));
}
/* x [1][1][S][S][S] standardised -> tokens [1][480][S/8]^3; skips[0..2] at /1 /2 /4 */
static nt backbone(nt x, nt *skips)
{
    const char *dp = "winding.atlas.backbone.down_projection";
    nt h = conv_norm(x, cat(dp, ".stem.convs.0"), 32, 3, 1, 1, 1);
    static const int ch[4] = {32, 64, 128, 256}, st[4] = {1, 2, 2, 2}, dep[4] = {1, 2, 2, 1};
    for (int s = 0; s < 4; s++) {
        for (int b = 0; b < dep[s]; b++) {
            char pre[128];
            snprintf(pre, sizeof pre, "%s.stages.%d.blocks.%d", dp, s, b);
            h = basic_block(h, pre, ch[s], b == 0 ? st[s] : 1);
        }
        if (s < 3) skips[s] = h;
    }
    h = conv(h, cat(dp, ".final_proj"), EMB, 1, 1, 0, 1, 1);
    const int64_t g = nt_dim(h, 2), T = g * g * g;
    nt t = nt_transpose(rs(h, 3, (int64_t)1, (int64_t)EMB, T), 1, 2);
    nt pre = cat2(P(3, (int64_t[]){1, 1, EMB}, 1e-6, "winding.atlas.backbone.cls_token"), P(3, (int64_t[]){1, 4, EMB}, 1e-6, "winding.atlas.backbone.reg_token"), 1);
    P(3, (int64_t[]){1, 1, EMB}, 0, "winding.atlas.backbone.mask_token");   /* unused at inference (masks None) */
    t = cat2(pre, t, 1);
    float *coords = malloc(sizeof(float) * 3 * (size_t)T);
    nt_rope_grid_coords(coords, g, g, g);
    for (int b = 0; b < DEPTH; b++) t = eva_block(t, b, coords);
    free(coords);
    P1(EMB, -1, "winding.atlas.backbone.local_cls_norm.weight"), P1(EMB, 0, "winding.atlas.backbone.local_cls_norm.bias");   /* prefix norm, unused */
    t = ln(sl(t, 1, NPRE, NPRE + T), "winding.atlas.backbone.norm");
    return rs(nt_transpose(t, 1, 2), 5, (int64_t)1, (int64_t)EMB, g, g, g);
}

/* ---- AtlasMiniH decoder and the winding heads ---- */
static nt reduce(nt x, const char *pre, int64_t co)   /* ConvGNSiLU3d: 1^3 conv (no bias), GN 8, SiLU */
{
    return nt_silu(gn(conv(x, cat(pre, ".0"), co, 1, 1, 0, 1, 0), cat(pre, ".1")));
}
static nt ublock(nt x, const char *pre, int64_t co)   /* atlas_mini_h Block */
{
    nt y = nt_silu(gn(conv(x, cat(pre, ".first"), co, 3, 1, 1, 1, 0), cat(pre, ".norm_first")));
    nt z = gn(conv(y, cat(pre, ".second"), co, 3, 1, 1, 1, 0), cat(pre, ".norm_second"));
    nt s = nt_dim(x, 1) != co ? conv(x, cat(pre, ".skip"), co, 1, 1, 0, 1, 0) : x;
    return nt_silu(nt_add(z, s));
}
static nt zero_res(nt x, const char *pre, int dil)   /* _ZeroRes3dBlock */
{
    nt h = nt_silu(gn(x, cat(pre, ".net.0")));
    h = conv(h, cat(pre, ".net.2"), nt_dim(x, 1), 3, 1, dil, dil, 0);
    h = nt_silu(gn(h, cat(pre, ".net.3")));
    return nt_add(x, conv(h, cat(pre, ".net.5"), nt_dim(x, 1), 3, 1, 1, 1, 0));
}

typedef struct {
    nt band, normal, embedding, phase, feat, tok_proj;   /* [1][..][S^3]; normal x y z */
    nt band_p, normal_zyx, band_64, normal_64, emb_64, phase_64;
} enc_t;

static enc_t encode(nt ct)
{
    enc_t e;
    const int64_t n = nt_numel(ct);
    nt mean = nt_mean(ct, 28, 1);
    nt c = nt_sub(ct, mean);
    nt sd = nt_max(nt_sqrt(nt_muls(nt_sum(nt_square(c), 28, 1), 1.0 / (double)(n - 1))), nt_const(1.0));   /* unbiased std, clamp 1 */
    nt x = nt_div(c, sd);
    nt skips[3];
    cur_group = G_BACKBONE;
    nt tok = backbone(x, skips);
    cur_group = G_TREFINE;
    tok = zero_res(tok, "winding.token_refine.0", 1);
    tok = zero_res(tok, "winding.token_refine.1", 2);
    cur_group = G_DECODER;
    const char *dp = "winding.atlas.decoder";
    nt y = ublock(reduce(tok, cat(dp, ".tokens"), 120), cat(dp, ".bottom"), 120);
    y = ublock(cat2(convT2(y, cat(dp, ".up2"), 88), reduce(skips[2], cat(dp, ".skip2"), 88), 1), cat(dp, ".block2"), 88);
    y = ublock(cat2(convT2(y, cat(dp, ".up1"), 56), reduce(skips[1], cat(dp, ".skip1"), 56), 1), cat(dp, ".block1"), 56);
    y = ublock(nt_concat(3, (nt[]){convT2(y, cat(dp, ".up0"), 32), reduce(skips[0], cat(dp, ".skip0"), 32), x}, 1), cat(dp, ".block0"), 32);
    nt feat = ublock(y, cat(dp, ".refine"), 32);
    e.feat = feat;
    e.band = conv(feat, cat(dp, ".band"), 1, 1, 1, 0, 1, 1);
    nt nh = nt_silu(gn(conv(feat, cat(dp, ".normal.0"), 32, 3, 1, 1, 1, 0), cat(dp, ".normal.1")));
    e.normal = l2norm(conv(nh, cat(dp, ".normal.3"), 3, 1, 1, 0, 1, 1), 1);
    cur_group = G_HEADS;
    const int64_t S = nt_dim(ct, 2);
    nt ctx = nt_upsample_linear(reduce(tok, "winding.token_ctx", 32), (int64_t[]){S, S, S}, 0);
    nt fused = cat2(feat, ctx, 1);
    e.embedding = l2norm(conv(ublock(fused, "winding.embed_head.0", 48), "winding.embed_head.1", EDIM, 1, 1, 0, 1, 1), 1);
    e.phase = conv(ublock(ublock(fused, "winding.phase_head.0", 48), "winding.phase_head.1", 32), "winding.phase_head.2", 1, 1, 1, 0, 1, 1);
    cur_group = G_SURFACE;
    e.tok_proj = reduce(tok, "tok_proj", DIM - 64);
    e.band_p = nt_sigmoid(e.band);
    e.normal_zyx = nt_flip(e.normal, 2);
    e.band_64 = pool(e.band_p, 2, 0);
    e.normal_64 = l2norm(pool(e.normal_zyx, 2, 0), 1);
    e.emb_64 = l2norm(pool(e.embedding, 2, 0), 1);
    e.phase_64 = pool(e.phase, 2, 0);
    return e;
}

/* ---- surface decoder geometry (atlas_surface/geometry.py) ---- */
static nt dot3(nt a, nt b) { return nt_sum(nt_mul(a, b), 1u << (nt_rank(a) - 1), 1); }
static nt cross3(nt a, nt b)
{
    nt a0 = sl(a, -1, 0, 1), a1 = sl(a, -1, 1, 2), a2 = sl(a, -1, 2, 3), b0 = sl(b, -1, 0, 1), b1 = sl(b, -1, 1, 2), b2 = sl(b, -1, 2, 3);
    return nt_concat(3, (nt[]){nt_sub(nt_mul(a1, b2), nt_mul(a2, b1)), nt_sub(nt_mul(a2, b0), nt_mul(a0, b2)), nt_sub(nt_mul(a0, b1), nt_mul(a1, b0))},
                     nt_rank(a) - 1);
}
static nt grid_diff(nt p, int axis)   /* central differences along a grid axis of [M][G][G][3], one-sided at the ends */
{
    const int64_t G = nt_dim(p, axis);
    nt first = nt_sub(sl(p, axis, 1, 2), sl(p, axis, 0, 1)), last = nt_sub(sl(p, axis, G - 1, G), sl(p, axis, G - 2, G - 1));
    nt mid = nt_muls(nt_sub(sl(p, axis, 2, G), sl(p, axis, 0, G - 2)), 0.5);
    return nt_concat(3, (nt[]){first, mid, last}, axis);
}
/* grid_normals_torch (valid None): unit normals of [M][G][G][3], one orientation a sheet, fallback fb [M][3] */
static nt grid_normals(nt p, nt fb3)
{
    const int64_t M = nt_dim(p, 0), G = nt_dim(p, 1);
    nt n = cross3(grid_diff(p, 1), grid_diff(p, 2));
    nt len = nt_sqrt(dot3(n, n));
    nt fb = rs(l2norm(fb3, -1), 4, M, (int64_t)1, (int64_t)1, (int64_t)3);
    nt ok = nt_gt(len, nt_const(1e-4));
    nt nu = nt_where(ok, nt_div(n, nt_max(len, nt_const(1e-6))), fb);
    nt dots = dot3(nu, fb);   /* [M][G][G][1] */
    const int64_t c = G / 2;
    nt okf = nt_cast(ok, NT_F32);
    nt cdot = rs(sl(sl(dots, 1, c, c + 1), 2, c, c + 1), 1, M), cok = rs(sl(sl(ok, 1, c, c + 1), 2, c, c + 1), 1, M);
    nt ref = nt_where(cok, cdot, rs(nt_sum(nt_mul(dots, okf), 6, 0), 1, M));
    nt sign = rs(nt_where(nt_ge(ref, nt_const(0)), nt_const(1), nt_const(-1)), 4, M, (int64_t)1, (int64_t)1, (int64_t)1);
    return nt_where(ok, nt_mul(nu, sign), nt_expand(fb, 4, (int64_t[]){M, G, G, 3}));
}
/* local_grid_frame_torch: per-vertex (t_u, t_v, n) of [M][G][G][3]; frame [M][3][3] rows t_u t_v n */
static void local_frame(nt p, nt frame, nt *tu, nt *tv, nt *n)
{
    const int64_t M = nt_dim(p, 0);
    nt fr0 = rs(sl(frame, 1, 0, 1), 4, M, (int64_t)1, (int64_t)1, (int64_t)3), fr1 = rs(sl(frame, 1, 1, 2), 4, M, (int64_t)1, (int64_t)1, (int64_t)3);
    nt nl = grid_normals(p, rs(sl(frame, 1, 2, 3), 2, M, (int64_t)3));
    nt du = grid_diff(p, 1);
    nt traw = nt_sub(du, nt_mul(dot3(du, nl), nl));
    nt tfb = nt_sub(fr0, nt_mul(dot3(fr0, nl), nl)), tfb2 = nt_sub(fr1, nt_mul(dot3(fr1, nl), nl));
    nt use = nt_where(nt_gt(nt_sqrt(dot3(traw, traw)), nt_const(1e-4)), traw, nt_where(nt_gt(nt_sqrt(dot3(tfb, tfb)), nt_const(1e-4)), tfb, tfb2));
    *tu = l2norm(use, -1);
    *tv = l2norm(cross3(nl, *tu), -1);
    *n = nl;
}
static nt plane_grid(nt anchor, nt frame, int g, double spacing)   /* make_plane_grid_torch: [M][g][g][3] */
{
    const int64_t M = nt_dim(anchor, 0);
    const double half = 0.5 * (g - 1) * spacing;
    float *uu = malloc(sizeof(float) * (size_t)g * g * 2), *vv = uu + g * g;
    for (int i = 0; i < g; i++)
        for (int j = 0; j < g; j++) uu[i * g + j] = (float)(-half + 2 * half * i / (g - 1)), vv[i * g + j] = (float)(-half + 2 * half * j / (g - 1));
    nt U = fin(4, (int64_t[]){1, g, g, 1}, uu), V = fin(4, (int64_t[]){1, g, g, 1}, vv);
    free(uu);
    nt tu = rs(sl(frame, 1, 0, 1), 4, M, (int64_t)1, (int64_t)1, (int64_t)3), tv = rs(sl(frame, 1, 1, 2), 4, M, (int64_t)1, (int64_t)1, (int64_t)3);
    return nt_add(rs(anchor, 4, M, (int64_t)1, (int64_t)1, (int64_t)3), nt_add(nt_mul(U, tu), nt_mul(V, tv)));
}
/* frame [M][3][3] applied to [M][G][G][3] vectors: einsum("mij,muvj->miuv") -> [M][3][G][G] */
static nt in_frame(nt frame, nt v)
{
    const int64_t M = nt_dim(v, 0), G = nt_dim(v, 1);
    return rs(nt_matmul(frame, nt_transpose(rs(v, 3, M, G * G, (int64_t)3), 1, 2)), 4, M, (int64_t)3, G, G);
}
/* _sample_grouped_3d for one cube: vol [1][C][D][H][W] at pts [M][N][3] (z y x voxels) -> [M][N][C]; coordinates normalised with
   align_corners 1 (the volume's own resolution) */
static nt sample_vol(nt vol, nt pts, int padding)
{
    const int64_t M = nt_dim(pts, 0), N = nt_dim(pts, 1), C = nt_dim(vol, 1);
    const double d = (double)nt_dim(vol, 2) - 1, h = (double)nt_dim(vol, 3) - 1, w = (double)nt_dim(vol, 4) - 1;
    nt g = nt_concat(3, (nt[]){nt_adds(nt_muls(sl(pts, 2, 2, 3), 2 / w), -1), nt_adds(nt_muls(sl(pts, 2, 1, 2), 2 / h), -1),
                               nt_adds(nt_muls(sl(pts, 2, 0, 1), 2 / d), -1)}, 2);
    nt s = nt_grid_sample(vol, rs(g, 3, (int64_t)1, M * N, (int64_t)3), 1, padding);   /* [1][C][M N] */
    return nt_transpose(rs(s, 3, C, M, N), 0, 1) /* [M][C][N] */ ;
}

/* ---- surface decoder blocks ---- */
static nt heads(nt x, int64_t h) { const int64_t B = nt_dim(x, 0), N = nt_dim(x, 1); return nt_transpose(rs(x, 4, B, N, h, nt_dim(x, 2) / h), 1, 2); }
static nt unheads(nt x) { const int64_t B = nt_dim(x, 0), N = nt_dim(x, 2); return rs(nt_transpose(x, 1, 2), 3, B, N, nt_dim(x, 1) * nt_dim(x, 3)); }

static nt cross_block(nt x, nt kv, int b)   /* _CrossAttnBlock */
{
    char pre[32];
    snprintf(pre, sizeof pre, "blocks.%d", b);
    const int64_t B = nt_dim(x, 0), N = nt_dim(x, 1), Mk = nt_dim(kv, 1);
    nt qkv = nt_permute(rs(linear(ln(x, cat(pre, ".norm1")), cat(pre, ".self_qkv"), 3 * DIM, 0), 5, B, N, (int64_t)3, (int64_t)SH, (int64_t)SHD), (int[]){2, 0, 3, 1, 4});
    nt q = rs(sl(qkv, 0, 0, 1), 4, B, (int64_t)SH, N, (int64_t)SHD), k = rs(sl(qkv, 0, 1, 2), 4, B, (int64_t)SH, N, (int64_t)SHD);
    nt v = rs(sl(qkv, 0, 2, 3), 4, B, (int64_t)SH, N, (int64_t)SHD);
    x = nt_add(x, linear(unheads(nt_attention(q, k, v, nullptr)), cat(pre, ".self_out"), DIM, 1));
    q = heads(linear(ln(x, cat(pre, ".norm2")), cat(pre, ".cross_q"), DIM, 0), SH);
    nt kvp = nt_permute(rs(linear(ln(kv, cat(pre, ".norm_kv")), cat(pre, ".cross_kv"), 2 * DIM, 0), 5, B, Mk, (int64_t)2, (int64_t)SH, (int64_t)SHD), (int[]){2, 0, 3, 1, 4});
    k = rs(sl(kvp, 0, 0, 1), 4, B, (int64_t)SH, Mk, (int64_t)SHD), v = rs(sl(kvp, 0, 1, 2), 4, B, (int64_t)SH, Mk, (int64_t)SHD);
    x = nt_add(x, linear(unheads(nt_attention(q, k, v, nullptr)), cat(pre, ".cross_out"), DIM, 1));
    nt m = linear(nt_gelu_erf(linear(ln(x, cat(pre, ".norm3")), cat(pre, ".mlp.0"), 4 * DIM, 1)), cat(pre, ".mlp.2"), DIM, 1);
    return nt_add(x, m);
}
/* _Deformable3dSampleBlock: scene [M][D][24^3] at pts and +-8 voxels along n (align_corners 0, zeros) */
static nt deform_block(nt q, nt scene, nt pts, nt n, int b)
{
    char pre[32];
    snprintf(pre, sizeof pre, "deform_blocks.%d", b);
    const int64_t M = nt_dim(pts, 0), NQ = nt_dim(pts, 1) * nt_dim(pts, 2), C = nt_dim(scene, 1);
    nt pf = rs(pts, 3, M, NQ, (int64_t)3), nf = rs(n, 3, M, NQ, (int64_t)3);
    nt all = nt_concat(3, (nt[]){nt_add(pf, nt_muls(nf, -8)), pf, nt_add(pf, nt_muls(nf, 8))}, 1);   /* [M][3 NQ][3] */
    const double s = 2.0 / SIDE;
    nt g = nt_concat(3, (nt[]){nt_adds(nt_muls(nt_adds(sl(all, 2, 2, 3), 0.5), s), -1), nt_adds(nt_muls(nt_adds(sl(all, 2, 1, 2), 0.5), s), -1),
                               nt_adds(nt_muls(nt_adds(sl(all, 2, 0, 1), 0.5), s), -1)}, 2);
    nt smp = nt_grid_sample(scene, g, 0, NT_PAD_ZEROS);   /* [M][C][3 NQ] */
    nt feat = rs(nt_permute(rs(smp, 4, M, C, (int64_t)3, NQ), (int[]){0, 3, 2, 1}), 3, M, NQ, 3 * C);
    return nt_add(q, linear(ln(feat, cat(pre, ".norm")), cat(pre, ".proj"), DIM, 1));
}
/* _CrossSheetAttnBlock (one cube): every sheet's queries attend to the other sheets' 5 x 5 pooled tokens and a null token */
static nt cross_sheet_block(nt q, nt pts, nt phi, int b)
{
    char pre[32];
    snprintf(pre, sizeof pre, "cross_sheet_blocks.%d", b);
    const int64_t M = nt_dim(q, 0), NQ = nt_dim(q, 1), C = nt_dim(q, 2), G = nt_dim(pts, 1), K = POOLG * POOLG;
    nt pn = nt_adds(nt_muls(pts, 2.0 / SIDE), -1);   /* [M][G][G][3] in [-1, 1] */
    const int kp[2] = {(int)(G / POOLG), (int)(G / POOLG)};
    nt sfeat = nt_transpose(rs(nt_avg_pool(rs(nt_transpose(q, 1, 2), 4, M, C, G, G), kp, nullptr, nullptr), 3, M, C, K), 1, 2);
    nt spts = nt_transpose(rs(nt_avg_pool(nt_permute(pn, (int[]){0, 3, 1, 2}), kp, nullptr, nullptr), 3, M, (int64_t)3, K), 1, 2);
    nt qpts = rs(pn, 3, M, NQ, (int64_t)3);
    nt rel = nt_clamp(nt_muls(nt_sub(phi, nt_mean(phi, 1, 1)), 0.25), -3, 3);   /* [M] */
    nt relq = nt_expand(rs(rel, 3, M, (int64_t)1, (int64_t)1), 3, (int64_t[]){M, NQ, 1});
    nt relk = nt_expand(rs(rel, 3, M, (int64_t)1, (int64_t)1), 3, (int64_t[]){M, K, 1});
    #define PE(c) linear(nt_silu(linear(c, cat(pre, ".pos_enc.0"), C, 1)), cat(pre, ".pos_enc.2"), C, 1)
    nt peq = PE(cat2(qpts, relq, 2)), pek = PE(cat2(spts, relk, 2));
    #undef PE
    nt qh = heads(linear(nt_add(ln(q, cat(pre, ".norm_q")), peq), cat(pre, ".q_proj"), C, 0), SH);   /* [M][h][NQ][hd] */
    nt stok = rs(nt_add(ln(sfeat, cat(pre, ".norm_kv")), pek), 3, (int64_t)1, M * K, C);
    nt pool_kv = cat2(stok, P(3, (int64_t[]){1, 1, C}, 0, "%s.null_kv", pre), 1);
    const int64_t L = M * K + 1;
    nt kvp = nt_permute(rs(linear(pool_kv, cat(pre, ".kv_proj"), 2 * C, 0), 5, (int64_t)1, L, (int64_t)2, (int64_t)SH, C / SH), (int[]){2, 0, 3, 1, 4});
    nt k = rs(sl(kvp, 0, 0, 1), 4, (int64_t)1, (int64_t)SH, L, C / SH), v = rs(sl(kvp, 0, 1, 2), 4, (int64_t)1, (int64_t)SH, L, C / SH);
    float *mk = malloc(sizeof(float) * (size_t)(M * L));
    for (int64_t i = 0; i < M; i++)
        for (int64_t j = 0; j < L; j++) mk[i * L + j] = j < M * K && j / K == i ? -1e9f : 0.f;
    nt mask = fin(4, (int64_t[]){M, 1, 1, L}, mk);
    free(mk);
    return nt_add(q, linear(unheads(nt_attention(qh, k, v, mask)), cat(pre, ".out_proj"), C, 1));
}
static nt res2d(nt x, const char *pre, int dil)   /* _Res2dBlock */
{
    nt h = conv(nt_silu(gn(x, cat(pre, ".net.0"))), cat(pre, ".net.2"), nt_dim(x, 1), 3, 1, dil, dil, 0);
    return nt_add(x, conv(nt_silu(gn(h, cat(pre, ".net.3"))), cat(pre, ".net.5"), nt_dim(x, 1), 3, 1, 1, 1, 0));
}

typedef struct { nt pts_c, valid_c, pts_aux, pts[NREF], valid[NREF]; } dec_t;

static nt coarse_pts(nt qn, nt pinit, nt frame)   /* _coarse_pts_from_norm_q */
{
    const int64_t M = nt_dim(qn, 0);
    const double span = 0.5 * (GF - 1) * SPACING;
    nt raw = rs(linear(qn, "coarse_delta", 3, 1), 4, M, (int64_t)GC, (int64_t)GC, (int64_t)3);
    raw = nt_muls(nt_tanh(nt_muls(raw, 1 / SPAN_SCALE)), span * SPAN_SCALE);
    nt out = pinit;
    for (int i = 0; i < 3; i++)
        out = nt_add(out, nt_mul(sl(raw, 3, i, i + 1), rs(sl(frame, 1, i, i + 1), 4, M, (int64_t)1, (int64_t)1, (int64_t)3)));
    return out;
}

/* _sample_normal_profile: [M][4 R + 32][G][G] */
static nt profile(const enc_t *e, nt pts, nt nloc, nt phi, nt emb, const double *offs)
{
    const int64_t M = nt_dim(pts, 0), G = nt_dim(pts, 1), N = G * G;
    nt pf = rs(pts, 3, M, N, (int64_t)3), nf = rs(nloc, 3, M, N, (int64_t)3);
    nt parts[NRAD];
    for (int o = 0; o < NRAD; o++) parts[o] = nt_add(pf, nt_muls(nf, offs[o]));
    nt all = nt_concat(NRAD, parts, 1);   /* [M][R N][3] */
    nt inb = nullptr;
    for (int a = 0; a < 3; a++) {
        nt c = sl(all, 2, a, a + 1);
        nt ok = nt_cast(nt_mul(nt_cast(nt_ge(c, nt_const(0)), NT_F32), nt_cast(nt_le(c, nt_const(SIDE - 1)), NT_F32)), NT_F32);
        inb = inb ? nt_mul(inb, ok) : ok;
    }
    nt in = nt_gt(inb, nt_const(0.5));   /* [M][R N][1] */
    nt bs = nt_transpose(sample_vol(nt_detach(e->band_p), all, NT_PAD_ZEROS), 1, 2);
    nt ps = nt_transpose(sample_vol(nt_detach(e->phase), all, NT_PAD_BORDER), 1, 2);
    nt es = nt_transpose(sample_vol(nt_detach(e->embedding), all, NT_PAD_ZEROS), 1, 2);
    nt ns = nt_transpose(sample_vol(nt_detach(e->normal_zyx), all, NT_PAD_ZEROS), 1, 2);
    nt cosr = dot3(l2norm(es, -1), rs(emb, 3, M, (int64_t)1, (int64_t)EDIM));
    nt coss = nt_where(in, cosr, nt_const(0));
    nt dph = nt_where(in, nt_muls(nt_clamp(nt_sub(ps, rs(phi, 3, M, (int64_t)1, (int64_t)1)), -3, 3), 1.0 / 3), nt_const(1));
    nt nrep = nt_concat(NRAD, (nt[]){nf, nf, nf, nf, nf, nf, nf}, 1);
    nt ncs = nt_where(in, nt_abs(dot3(l2norm(ns, -1), nrep)), nt_const(0));
    nt prof = nt_concat(4, (nt[]){bs, coss, dph, ncs}, 2);   /* [M][R N][4] */
    prof = rs(nt_permute(rs(prof, 5, M, (int64_t)NRAD, G, G, (int64_t)4), (int[]){0, 1, 4, 2, 3}), 4, M, (int64_t)(NRAD * 4), G, G);
    nt f0 = rs(sample_vol(e->feat, pf, NT_PAD_ZEROS), 4, M, (int64_t)32, G, G);
    return cat2(prof, f0, 1);
}

static float *sincos2d(void)   /* _sincos_2d(GC, DIM) */
{
    const int half = DIM / 4;
    float *o = malloc(sizeof(float) * GC * GC * DIM);
    for (int i = 0; i < GC; i++)
        for (int j = 0; j < GC; j++)
            for (int f = 0; f < half; f++) {
                const float fr = expf((float)f * (float)(-log(10000.0) / (half - 1)));
                const float u = -1.0f + 2.0f * (float)i / (GC - 1), v = -1.0f + 2.0f * (float)j / (GC - 1);
                const float au = u * fr * (float)M_PI, av = v * fr * (float)M_PI;
                float *r = o + (i * GC + j) * DIM;
                r[f] = sinf(au), r[half + f] = cosf(au), r[2 * half + f] = sinf(av), r[3 * half + f] = cosf(av);
            }
    return o;
}

/* decode_windings for M sheets of the cube: anchor [M][3], frame [M][3][3], phi [M], emb [M][32] */
static dec_t decode(const enc_t *e, nt anchor, nt frame, nt phi, nt emb)
{
    cur_group = G_SURFACE;
    dec_t d;
    const int64_t M = nt_dim(anchor, 0), g8 = SIDE / 8;
    /* _build_winding_affinity_tok */
    nt bh = nt_detach(e->band_64), eh = nt_detach(e->emb_64), nh = nt_detach(e->normal_64), ph = nt_detach(e->phase_64);
    const int64_t S2 = nt_dim(bh, 2), V2 = S2 * S2 * S2;
    nt cosh = rs(nt_matmul(emb, rs(eh, 2, (int64_t)EDIM, V2)), 5, M, (int64_t)1, S2, S2, S2);
    nt dphi = nt_clamp(nt_sub(ph, rs(phi, 5, M, (int64_t)1, (int64_t)1, (int64_t)1, (int64_t)1)), -4, 4);
    nt gs = nt_exp(nt_muls(nt_square(nt_muls(dphi, 1 / 0.35)), -0.5));
    nt wself = nt_mul(nt_mul(bh, nt_sigmoid(nt_muls(nt_adds(cosh, -0.5), 8))), gs);
    nt wadj = nt_mul(bh, nt_exp(nt_muls(nt_square(nt_muls(nt_adds(nt_abs(dphi), -1), 1 / 0.35)), -0.5)));
    nt bmax = nt_expand(pool(bh, 4, 1), 5, (int64_t[]){M, 1, g8, g8, g8});
    nt nt4 = rs(pool(nh, 4, 0), 2, (int64_t)3, g8 * g8 * g8);
    nt nloc = rs(nt_matmul(frame, nt4), 5, M, (int64_t)3, g8, g8, g8);
    float *ct = malloc(sizeof(float) * 3 * (size_t)(g8 * g8 * g8));
    for (int64_t i = 0; i < g8 * g8 * g8; i++)
        ct[3 * i] = (float)(i / (g8 * g8) * 8 + 4), ct[3 * i + 1] = (float)(i / g8 % g8 * 8 + 4), ct[3 * i + 2] = (float)(i % g8 * 8 + 4);
    nt ctok = fin(3, (int64_t[]){1, g8 * g8 * g8, 3}, ct);
    free(ct);
    nt rel = nt_muls(nt_sub(ctok, rs(anchor, 3, M, (int64_t)1, (int64_t)3)), 1.0 / (0.5 * SIDE));
    nt rloc = rs(nt_matmul(frame, nt_transpose(rel, 1, 2)), 5, M, (int64_t)3, g8, g8, g8);
    nt aff = nt_concat(8, (nt[]){pool(wself, 4, 1), pool(wself, 4, 0), pool(wadj, 4, 1), pool(cosh, 4, 1), nt_muls(pool(dphi, 4, 0), 0.25), bmax, nloc, rloc}, 1);
    nt aff_f = nt_silu(gn(conv(aff, "aff_proj.0", 64, 1, 1, 0, 1, 0), "aff_proj.1"));
    /* scene_fuse factored: the tok_proj part once for the cube */
    nt fw = P(5, (int64_t[]){DIM, DIM, 1, 1, 1}, 1 / sqrt((double)DIM), "scene_fuse.0.weight");
    nt tokf = nt_conv(e->tok_proj, sl(fw, 1, 0, DIM - 64), nullptr, nullptr, nullptr, 1);
    nt afff = nt_conv(aff_f, sl(fw, 1, DIM - 64, DIM), nullptr, nullptr, nullptr, 1);
    nt scene = nt_silu(gn(nt_add(tokf, afff), "scene_fuse.1"));   /* [M][D][g8^3] */
    nt kv = nt_transpose(rs(pool(scene, 2, 0), 3, M, (int64_t)DIM, (g8 / 2) * (g8 / 2) * (g8 / 2)), 1, 2);
    nt pinit = plane_grid(anchor, frame, GC, SPACING * (GF - 1) / (GC - 1));
    float *pe = sincos2d();
    nt q = nt_add(P(3, (int64_t[]){1, GC * GC, DIM}, 0.02, "uv_query"), fin(3, (int64_t[]){1, GC * GC, DIM}, pe));
    free(pe);
    q = nt_expand(q, 3, (int64_t[]){M, GC * GC, DIM});
    nt nn_m = rs(sl(frame, 1, 2, 3), 2, M, (int64_t)3);
    d.pts_aux = nullptr;
    for (int b = 0; b < NLAYER; b++) {
        q = cross_block(q, kv, b);
        int tap = 0;
        for (int t = 0; t < 3; t++) tap |= TAPS[t] == b;
        if (!tap) continue;
        nt pm = coarse_pts(ln(q, "coarse_norm"), pinit, frame);
        if (b == AUX_TAP) d.pts_aux = pm;
        nt pd = nt_detach(pm);
        q = deform_block(q, scene, pd, grid_normals(pd, nn_m), b);
        q = cross_sheet_block(q, pd, nt_detach(phi), b);
    }
    nt qo = ln(q, "coarse_norm");
    d.valid_c = rs(linear(qo, "coarse_valid", 1, 1), 3, M, (int64_t)GC, (int64_t)GC);
    d.pts_c = coarse_pts(qo, pinit, frame);
    /* fine */
    nt pf = nt_permute(nt_upsample_linear(nt_permute(d.pts_c, (int[]){0, 3, 1, 2}), (int64_t[]){GF, GF}, 1), (int[]){0, 2, 3, 1});
    nt q2 = rs(nt_transpose(qo, 1, 2), 4, M, (int64_t)DIM, (int64_t)GC, (int64_t)GC);
    nt qf = nt_upsample_linear(conv(q2, "q_to_fine", 64, 1, 1, 0, 1, 1), (int64_t[]){GF, GF}, 1);
    nt pinit_f = plane_grid(anchor, frame, GF, SPACING);
    float *uv = malloc(sizeof(float) * 2 * GF * GF);
    for (int i = 0; i < GF; i++)
        for (int j = 0; j < GF; j++) uv[i * GF + j] = -1.0f + 2.0f * (float)i / (GF - 1), uv[GF * GF + i * GF + j] = -1.0f + 2.0f * (float)j / (GF - 1);
    nt uvf = nt_expand(fin(4, (int64_t[]){1, 2, GF, GF}, uv), 4, (int64_t[]){M, 2, GF, GF});
    free(uv);
    const double span = 0.5 * (GF - 1) * SPACING;
    for (int r = 0; r < NREF; r++) {
        nt pd = nt_detach(pf), tu, tv, nl;
        local_frame(pd, frame, &tu, &tv, &nl);
        nt prof = profile(e, pd, nl, phi, emb, RADII[r]);
        nt disp = in_frame(frame, nt_muls(nt_sub(pd, pinit_f), 1 / span));
        nt inp = nt_concat(5, (nt[]){qf, prof, uvf, disp, in_frame(frame, nl)}, 1);
        char pre[32];
        snprintf(pre, sizeof pre, "refiners.%d", r);
        nt h = conv(inp, cat(pre, ".0"), RC, 3, 1, 1, 1, 0);
        for (int i = 0; i < 4; i++) {
            char rp[48];
            snprintf(rp, sizeof rp, "%s.%d", pre, i + 1);
            h = res2d(h, rp, RDIL[i]);
        }
        h = nt_silu(gn(h, cat(pre, ".5")));
        snprintf(pre, sizeof pre, "refine_delta.%d", r);
        nt dd = nt_permute(nt_muls(nt_tanh(conv(h, pre, 3, 1, 1, 0, 1, 1)), CAPS[r]), (int[]){0, 2, 3, 1});
        pf = nt_add(pf, nt_add(nt_mul(sl(dd, 3, 0, 1), tu), nt_add(nt_mul(sl(dd, 3, 1, 2), tv), nt_mul(sl(dd, 3, 2, 3), nl))));
        snprintf(pre, sizeof pre, "refine_valid.%d", r);
        d.valid[r] = rs(conv(h, pre, 1, 1, 1, 0, 1, 1), 3, M, (int64_t)GF, (int64_t)GF);
        d.pts[r] = pf;
    }
    return d;
}

/* ---- losses (atlas_winding/losses.py band_normal_loss; a reduced atlas_surface/losses.py surface_decoder_loss) ---- */
static nt bce_logits(nt x, nt t) { return nt_add(nt_sub(nt_relu(x), nt_mul(x, t)), nt_log(nt_adds(nt_exp(nt_neg(nt_abs(x))), 1))); }
static nt band_normal_loss(const enc_t *e, nt tband, nt wcode, nt tnorm)
{
    nt w = wcode;   /* weights [0, 1, 10, 0.05][code], on the host */
    nt lb = nt_div(nt_sum_all(nt_mul(bce_logits(e->band, tband), w)), nt_max(nt_sum_all(w), nt_const(1)));
    nt known = nt_cast(nt_gt(nt_sum(nt_square(tnorm), 2, 1), nt_const(0.25)), NT_F32);
    nt cabs = nt_clamp(nt_abs(nt_sum(nt_mul(e->normal, tnorm), 2, 1)), 0, 1);
    nt ln_ = nt_muls(nt_div(nt_sum_all(nt_mul(nt_sub(nt_const(1), cabs), known)), nt_max(nt_sum_all(known), nt_const(1))), 0.5);
    return nt_add(lb, nt_muls(ln_, 0.5));
}
static nt smooth_l1(nt x, double beta) { nt a = nt_abs(x); return nt_where(nt_lt(a, nt_const(beta)), nt_muls(nt_square(x), 0.5 / beta), nt_adds(a, -0.5 * beta)); }
static nt vertex_loss(nt pred, nt gt, nt valid, nt gtn, double beta, double tw)   /* _decomposed_vertex_loss, no weights / tail */
{
    nt v = nt_reshape(valid, 4, (int64_t[]){nt_dim(valid, 0), nt_dim(valid, 1), nt_dim(valid, 2), 1});
    nt diff = nt_mul(nt_sub(pred, gt), v), n = nt_mul(gtn, v);
    nt ne = dot3(diff, n);
    nt tvec = nt_sub(diff, nt_mul(ne, n));
    nt te = nt_sqrt(nt_adds(dot3(tvec, tvec), 1e-8));
    nt vs = nt_max(nt_sum_all(v), nt_const(1));
    nt ln_ = nt_div(nt_sum_all(nt_mul(smooth_l1(ne, beta), v)), vs), lt = nt_div(nt_sum_all(nt_mul(smooth_l1(te, 2), v)), vs);
    return nt_add(nt_muls(ln_, 2.5), nt_muls(lt, tw));
}
static nt dice_bce(nt logits, nt t)   /* _dice_bce_loss, no mask */
{
    nt bce = nt_mean_all(bce_logits(logits, t));
    nt p = nt_sigmoid(logits);
    nt inter = nt_sum(nt_mul(p, t), 6, 0), den = nt_adds(nt_add(nt_sum(p, 6, 0), nt_sum(t, 6, 0)), 1e-4);
    return nt_add(bce, nt_sub(nt_const(1), nt_mean_all(nt_div(nt_muls(inter, 2), den))));
}
/* surface_decoder_loss's vertex and validity terms with its 3-step weights (coarse 0.30 / 0.25, aux 0.075, steps 0.35 0.55 1.0 /
   0.25 0.35 0.8, betas 1 0.75 0.45, tangent 0.2): gt pts [M][GF][GF][3], valid [M][GF][GF] (0 / 1); the coarse targets are its
   even rows and columns */
static nt surface_loss(const dec_t *d, nt gtp, nt gtv, nt nfb)
{
    static const double pw[NREF] = {0.35, 0.55, 1.0}, vw[NREF] = {0.25, 0.35, 0.8}, be[NREF] = {1.0, 0.75, 0.45};
    const int64_t M = nt_dim(gtp, 0);
    nt gtn = grid_normals(gtp, nfb);
    nt sub[3];
    for (int k = 0; k < 3; k++) {
        nt t = k == 0 ? gtp : k == 1 ? gtn : rs(gtv, 4, M, (int64_t)GF, (int64_t)GF, (int64_t)1);
        t = rs(nt_pad(t, (int64_t[]){0, 0, 0, 0}, (int64_t[]){0, 1, 1, 0}), 6, M, (int64_t)GC, (int64_t)2, (int64_t)GC, (int64_t)2, nt_dim(t, 3));
        sub[k] = rs(nt_slice(t, (int64_t[]){0, 0, 0, 0, 0, 0}, (int64_t[]){M, GC, 1, GC, 1, nt_dim(t, 5)}), 4, M, (int64_t)GC, (int64_t)GC, nt_dim(t, 5));
    }
    nt vc = rs(sub[2], 3, M, (int64_t)GC, (int64_t)GC);
    nt l = nt_add(nt_muls(vertex_loss(d->pts_c, sub[0], vc, sub[1], 1.5, 0.2), 0.30), nt_muls(dice_bce(d->valid_c, vc), 0.25));
    l = nt_add(l, nt_muls(vertex_loss(d->pts_aux, sub[0], vc, sub[1], 1.5, 0.2), 0.25 * 0.30));
    for (int r = 0; r < NREF; r++)
        l = nt_add(l, nt_add(nt_muls(vertex_loss(d->pts[r], gtp, gtv, gtn, be[r], 0.2), pw[r]), nt_muls(dice_bce(d->valid[r], gtv), vw[r])));
    return l;
}

/* ---- the full surface_decoder_loss (--full-loss), with the config's options: spacing 4, curvature_weight_alpha 1.5, tail 0.35 /
   0.15, closest-point fine loss (window 7), tangent 0.2, partial-GT validity masks, overhang 0.25, grid regularisation 0.25
   (spacing dead zone 0.05), winding consistency 0.35. What depends on the targets alone (their valid-aware normals, curvature
   weights, overhang masks, 7 x 7 neighbourhoods, tail counts) is made on the host; the rest in the step. Two departures: the
   top-k tail mean is a bisection for the k-th value (the same value and gradient, ties included), and a closest point tied at
   the same distance averages the tied neighbours (torch takes the first). ---- */
typedef struct {
    float *gn_f, *gp_c, *gv_c, *gn_c, *vw_f, *vw_c, *out_f, *out_c, *nb_p, *nb_n, *nb_v, *has;
    double ws_f, ws_c, no_f, no_c;
    int k_f, k_c;
} floss_t;
enum { WIN = 7, K2 = WIN * WIN };
static void gt_normals(const float *p, const float *v, const float *fr, int M, int G, float *out)   /* grid_normals_torch(valid=) */
{
#define P_(m, i, j, c) p[(((int64_t)(m) * G + (i)) * G + (j)) * 3 + (c)]
#define V_(m, i, j) (v[((int64_t)(m) * G + (i)) * G + (j)] > 0.5f)
    for (int m = 0; m < M; m++) {
        double fb[3], s = 0;
        for (int c = 0; c < 3; c++) s += (double)fr[9 * m + 6 + c] * fr[9 * m + 6 + c];
        s = fmax(sqrt(s), 1e-6);
        for (int c = 0; c < 3; c++) fb[c] = fr[9 * m + 6 + c] / s;
        float *nu = malloc(sizeof(float) * 3 * G * G);
        char *ok = malloc((size_t)G * G);
        for (int i = 0; i < G; i++)
            for (int j = 0; j < G; j++) {
                double du[3] = {0}, dv[3] = {0};
                int hu = 0, hv = 0;
                if (i >= 1 && i < G - 1 && V_(m, i + 1, j) && V_(m, i - 1, j))
                    for (int c = 0; c < 3; c++) du[c] = 0.5 * ((double)P_(m, i + 1, j, c) - P_(m, i - 1, j, c)), hu = 1;
                if (!hu && i < G - 1 && V_(m, i, j) && V_(m, i + 1, j))
                    for (int c = 0; c < 3; c++) du[c] = (double)P_(m, i + 1, j, c) - P_(m, i, j, c), hu = 1;
                if (!hu && i >= 1 && V_(m, i, j) && V_(m, i - 1, j))
                    for (int c = 0; c < 3; c++) du[c] = (double)P_(m, i, j, c) - P_(m, i - 1, j, c), hu = 1;
                if (j >= 1 && j < G - 1 && V_(m, i, j + 1) && V_(m, i, j - 1))
                    for (int c = 0; c < 3; c++) dv[c] = 0.5 * ((double)P_(m, i, j + 1, c) - P_(m, i, j - 1, c)), hv = 1;
                if (!hv && j < G - 1 && V_(m, i, j) && V_(m, i, j + 1))
                    for (int c = 0; c < 3; c++) dv[c] = (double)P_(m, i, j + 1, c) - P_(m, i, j, c), hv = 1;
                if (!hv && j >= 1 && V_(m, i, j) && V_(m, i, j - 1))
                    for (int c = 0; c < 3; c++) dv[c] = (double)P_(m, i, j, c) - P_(m, i, j - 1, c), hv = 1;
                const double n[3] = {du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2], du[0] * dv[1] - du[1] * dv[0]};
                const double l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                const int o = i * G + j;
                ok[o] = hu && hv && l > 1e-4;
                for (int c = 0; c < 3; c++) nu[3 * o + c] = (float)(ok[o] ? n[c] / fmax(l, 1e-6) : fb[c]);
            }
        const int cg = G / 2, co = cg * G + cg;
        double ref = 0;
        if (ok[co] && V_(m, cg, cg))
            for (int c = 0; c < 3; c++) ref += nu[3 * co + c] * fb[c];
        else
            for (int o = 0; o < G * G; o++)
                if (ok[o] && V_(m, o / G, o % G))
                    for (int c = 0; c < 3; c++) ref += nu[3 * o + c] * fb[c];
        const double sg = ref >= 0 ? 1 : -1;
        for (int o = 0; o < G * G; o++)
            for (int c = 0; c < 3; c++) out[((int64_t)m * G * G + o) * 3 + c] = (float)(ok[o] ? sg * nu[3 * o + c] : fb[c]);
        free(nu), free(ok);
    }
}
static double curv_weights(const float *p, const float *v, int M, int G, double spacing, float *w)   /* _gt_curvature_weights, alpha 1.5;
                                                                                                         -> the valid ones' sum */
{
    double ws = 0;
    for (int m = 0; m < M; m++)
        for (int i = 0; i < G; i++)
            for (int j = 0; j < G; j++) {
                double cu = 0;
                for (int ax = 0; ax < 2; ax++) {
                    const int a = ax ? j : i;
                    if (a < 1 || a > G - 2) continue;
                    const int i0 = ax ? i : i - 1, j0 = ax ? j - 1 : j, i2 = ax ? i : i + 1, j2 = ax ? j + 1 : j;
                    if (!(V_(m, i0, j0) && V_(m, i, j) && V_(m, i2, j2))) continue;
                    double s = 0;
                    for (int c = 0; c < 3; c++) {
                        const double l = (double)P_(m, i2, j2, c) - 2.0 * P_(m, i, j, c) + P_(m, i0, j0, c);
                        s += l * l;
                    }
                    cu += sqrt(s + 1e-8) / spacing;
                }
                const float x = (float)(1.0 + 1.5 * fmin(fmax(cu, 0), 2));
                w[((int64_t)m * G + i) * G + j] = V_(m, i, j) ? x : 0;
                ws += V_(m, i, j) ? x : 0;
            }
    return fmax(ws, 1);
}
static double out_mask(const float *p, const float *v, int64_t n, float *o)   /* the targets' out-of-cube overhang; -> count */
{
    double c = 0;
    const float s = (float)SIDE;
    for (int64_t i = 0; i < n; i++) {
        int out = 0, near = 1;
        for (int k = 0; k < 3; k++) out |= p[3 * i + k] < -1e-3f || p[3 * i + k] > s - 1.0f + 1e-3f, near &= p[3 * i + k] > -s && p[3 * i + k] < 2.0f * s;
        o[i] = v[i] <= 0.5f && out && near;
        c += o[i];
    }
    return c;
}
static int tail_k(const float *v, int64_t n)
{
    int64_t c = 0;
    for (int64_t i = 0; i < n; i++) c += v[i] > 0.5f;
    return c >= 4 ? (int)fmax(1, nearbyint((double)c * 0.15)) : 0;
}
static floss_t floss_prep(const float *gp, const float *gv, const float *fr, int M)
{
    floss_t f = {0};
    const int64_t nf = (int64_t)M * GF * GF, nc = (int64_t)M * GC * GC;
    f.gn_f = malloc(sizeof(float) * 3 * nf), f.vw_f = malloc(sizeof(float) * nf), f.out_f = malloc(sizeof(float) * nf);
    f.gp_c = malloc(sizeof(float) * 3 * nc), f.gn_c = malloc(sizeof(float) * 3 * nc), f.gv_c = malloc(sizeof(float) * nc);
    f.vw_c = malloc(sizeof(float) * nc), f.out_c = malloc(sizeof(float) * nc);
    gt_normals(gp, gv, fr, M, GF, f.gn_f);
    for (int m = 0; m < M; m++)
        for (int i = 0; i < GC; i++)
            for (int j = 0; j < GC; j++) {
                const int64_t c = ((int64_t)m * GC + i) * GC + j, s = ((int64_t)m * GF + 2 * i) * GF + 2 * j;
                f.gv_c[c] = gv[s];
                for (int k = 0; k < 3; k++) f.gp_c[3 * c + k] = gp[3 * s + k], f.gn_c[3 * c + k] = f.gn_f[3 * s + k];
            }
    f.ws_f = curv_weights(gp, gv, M, GF, SPACING, f.vw_f), f.ws_c = curv_weights(f.gp_c, f.gv_c, M, GC, 2 * SPACING, f.vw_c);
    f.no_f = out_mask(gp, gv, nf, f.out_f), f.no_c = out_mask(f.gp_c, f.gv_c, nc, f.out_c);
    f.k_f = tail_k(gv, nf), f.k_c = tail_k(f.gv_c, nc);
    /* the 7 x 7 neighbourhoods (F.unfold, zero padding): [M][K2][GF][GF][3] points and normals, [M][K2][GF][GF] valid */
    f.nb_p = calloc((size_t)(nf * K2 * 3), sizeof(float)), f.nb_n = calloc((size_t)(nf * K2 * 3), sizeof(float));
    f.nb_v = calloc((size_t)(nf * K2), sizeof(float)), f.has = calloc((size_t)nf, sizeof(float));
    for (int m = 0; m < M; m++)
        for (int t = 0; t < K2; t++)
            for (int i = 0; i < GF; i++)
                for (int j = 0; j < GF; j++) {
                    const int a = i + t / WIN - WIN / 2, b = j + t % WIN - WIN / 2;
                    if (a < 0 || a >= GF || b < 0 || b >= GF) continue;
                    const int64_t o = (((int64_t)m * K2 + t) * GF + i) * GF + j, s = ((int64_t)m * GF + a) * GF + b;
                    for (int k = 0; k < 3; k++) f.nb_p[3 * o + k] = gp[3 * s + k], f.nb_n[3 * o + k] = f.gn_f[3 * s + k];
                    f.nb_v[o] = gv[s] > 0.5f;
                    if (gv[s] > 0.5f) f.has[((int64_t)m * GF + i) * GF + j] = 1;
                }
    return f;
#undef P_
#undef V_
}
static nt f32(nt x) { return nt_cast(x, NT_F32); }
static nt mmean(nt v, nt m) { return nt_div(nt_sum_all(nt_mul(v, m)), nt_max(nt_sum_all(m), nt_const(1))); }   /* _masked_mean */
static nt hsc(double v) { const float f = (float)v; return nt_input(NT_F32, 0, nullptr, &f); }   /* a host scalar as a step input */
static nt topk_mean(nt x, nt k)   /* the mean of x's k largest (x >= 0; -1 where left out); k a step input (>= 1) */
{
    nt xd = nt_detach(x), lo = nt_const(-0.5), hi = nt_adds(nt_amax(xd, (1u << nt_rank(x)) - 1, 0), 1);
    for (int it = 0; it < 40; it++) {   /* count(x >= lo) >= k > count(x >= hi) */
        nt mid = nt_muls(nt_add(lo, hi), 0.5), c = nt_ge(nt_sum_all(f32(nt_ge(xd, mid))), k);
        lo = nt_where(c, mid, lo), hi = nt_where(c, hi, mid);
    }
    nt sel = f32(nt_ge(xd, hi)), kth = nt_amax(nt_where(nt_lt(xd, hi), x, nt_const(-1e30)), (1u << nt_rank(x)) - 1, 0);
    return nt_div(nt_add(nt_sum_all(nt_mul(x, sel)), nt_mul(nt_sub(k, nt_sum_all(sel)), kth)), k);
}
/* _decomposed_vertex_loss / _local_closest_surface_loss (nb: the neighbourhoods) with vertex weights vw (0 off valid); the
   item's numbers are step inputs (one program for every item of M sheets): ws the weights' sum, k the tail's count (0: none) */
static nt vloss(nt pred, nt gt, nt gtn, nt v4, nt vw, double ws, double beta, double tw, double tail, int k, const nt *nb)
{
    const int64_t M = nt_dim(pred, 0), G = nt_dim(pred, 1);
    nt di = nt_mul(nt_sub(pred, gt), v4), ni = nt_mul(gtn, v4), ne;
    if (nb) {   /* nb: points [M][K2][G][G][3], normals, valid [M][K2][G][G] (U8), has [M][G][G][1] */
        nt pd = rs(nt_detach(pred), 5, M, (int64_t)1, G, G, (int64_t)3);
        nt d2 = nt_where(nb[2], nt_sum(nt_square(nt_sub(nb[0], pd)), 16, 0), nt_const(1e12));
        nt oh = f32(nt_le(d2, nt_neg(nt_amax(nt_neg(d2), 2, 1))));
        nt w = rs(nt_div(oh, nt_sum(oh, 2, 1)), 5, M, (int64_t)K2, G, G, (int64_t)1);
        nt gn = nt_sum(nt_mul(nb[0], w), 2, 0), nn = nt_sum(nt_mul(nb[1], w), 2, 0);
        gn = nt_add(nt_mul(gn, nb[3]), nt_mul(gt, nt_sub(nt_const(1), nb[3])));
        nn = nt_add(nt_mul(nn, nb[3]), nt_mul(gtn, nt_sub(nt_const(1), nb[3])));
        ne = dot3(nt_mul(nt_sub(pred, gn), v4), nt_mul(nn, v4));
    } else ne = dot3(di, ni);
    nt te = nt_sqrt(nt_adds(dot3(nt_sub(di, nt_mul(dot3(di, ni), ni)), nt_sub(di, nt_mul(dot3(di, ni), ni))), 1e-8));
    nt en = smooth_l1(ne, beta);
    nt iws = hsc(1 / ws);
    nt ln_ = nt_mul(nt_sum_all(nt_mul(en, vw)), iws), lt = nt_mul(nt_sum_all(nt_mul(smooth_l1(te, 2), vw)), iws);
    if (tail > 0) ln_ = nt_add(ln_, nt_mul(topk_mean(nt_where(nt_gt(v4, nt_const(0.5)), en, nt_const(-1)), hsc(k > 0 ? k : 1)), hsc(k > 0 ? tail : 0)));
    return nt_add(nt_muls(ln_, 2.5), nt_muls(lt, tw));
}
static nt dice_bce_sup(nt logits, nt t, nt w)   /* _dice_bce_loss with sup_mask */
{
    nt bce = mmean(bce_logits(logits, t), w);
    nt p = nt_mul(nt_sigmoid(logits), w), tw = nt_mul(t, w);
    nt inter = nt_sum(nt_mul(p, tw), 6, 0), den = nt_adds(nt_add(nt_sum(p, 6, 0), nt_sum(tw, 6, 0)), 1e-4);
    return nt_add(bce, nt_sub(nt_const(1), nt_mean_all(nt_div(nt_muls(inter, 2), den))));
}
static nt sup_mask(nt pts, nt gv, double spacing)   /* _partial_gt_valid_sup_mask: [M][G][G] 0 / 1 */
{
    const int64_t M = nt_dim(pts, 0), G = nt_dim(pts, 1);
    nt p = nt_detach(pts);
    nt outc = f32(nt_gt(nt_sum(nt_add(f32(nt_lt(p, nt_const(0))), f32(nt_gt(p, nt_const(SIDE - 1.0)))), 8, 1), nt_const(0)));
    nt bad = outc;
    for (int ax = 1; ax <= 2; ax++) {   /* _uncollapsed_grid_mask: short edges, folds */
        nt d = nt_sub(sl(p, ax, 1, G), sl(p, ax, 0, G - 1));
        nt l = nt_sqrt(dot3(d, d)), sh = f32(nt_lt(l, nt_const(0.45 * spacing)));
        int64_t z[4] = {0}, o[4] = {0};
        o[ax] = 1;
        bad = nt_max(bad, nt_max(nt_pad(sh, z, o), nt_pad(sh, o, z)));
        nt u = nt_div(d, nt_max(l, nt_const(1e-4)));
        nt fo = f32(nt_lt(dot3(sl(u, ax, 0, G - 2), sl(u, ax, 1, G - 1)), nt_const(0.25)));
        bad = nt_max(bad, nt_concat(3, (nt[]){sl(fo, ax, 0, 1), fo, sl(fo, ax, G - 3, G - 2)}, ax));
    }
    return nt_max(gv, rs(bad, 3, M, G, G));
}
static nt greg(nt pts, double spacing)   /* _grid_regularization, every vertex valid, dead zone 0.05 */
{
    const int64_t G = nt_dim(pts, 1);
    const double mp = 0.5 * spacing, dz = 0.05 * spacing;
    nt total = nt_const(0), cnt = nt_const(0), du[2], ln_[2];
    for (int ax = 1; ax <= 2; ax++) {
        nt d = du[ax - 1] = nt_sub(sl(pts, ax, 1, G), sl(pts, ax, 0, G - 1));
        nt l = ln_[ax - 1] = nt_sqrt(nt_adds(dot3(d, d), 1e-8));
        nt e = nt_relu(nt_adds(nt_abs(nt_adds(l, -spacing)), -dz));
        total = nt_add(total, nt_add(nt_mean_all(smooth_l1(e, 1)), nt_mean_all(nt_square(nt_relu(nt_sub(nt_const(mp), l))))));
        cnt = nt_adds(cnt, 2);
    }
    for (int ax = 1; ax <= 2; ax++) {
        nt lap = nt_add(nt_sub(sl(pts, ax, 2, G), nt_muls(sl(pts, ax, 1, G - 1), 2)), sl(pts, ax, 0, G - 2));
        total = nt_add(total, nt_muls(nt_mean_all(smooth_l1(lap, 0.5)), 0.5));   /* (the mean over xyz, then over the grid) */
        cnt = nt_adds(cnt, 1);
        nt d = du[ax - 1], dd = nt_detach(d), ld = nt_sqrt(dot3(dd, dd)), u = nt_div(dd, nt_max(ld, nt_const(1e-4)));
        for (int dir = 0; dir < 2; dir++) {   /* the outward anti-collapse / anti-foldback barriers */
            nt ok = f32(nt_gt(sl(ld, ax, dir, G - 2 + dir), nt_const(0.40 * spacing)));
            nt pr = dot3(sl(d, ax, 1 - dir, G - 1 - dir), sl(u, ax, dir, G - 2 + dir));
            nt has = f32(nt_gt(nt_sum_all(ok), nt_const(0)));
            total = nt_add(total, nt_mul(mmean(nt_square(nt_relu(nt_sub(nt_const(mp), pr))), ok), has));
            cnt = nt_add(cnt, has);
        }
    }
    nt dq = sl(du[0], 2, 0, G - 1), dvq = sl(du[1], 1, 0, G - 1);   /* quad orthogonality */
    nt c = nt_div(dot3(dq, dvq), nt_max(nt_mul(sl(ln_[0], 2, 0, G - 1), sl(ln_[1], 1, 0, G - 1)), nt_const(1e-4)));
    total = nt_add(total, nt_muls(nt_mean_all(nt_square(c)), 4));
    cnt = nt_adds(cnt, 1);
    return nt_div(total, cnt);
}
static nt overhang(nt pred, nt gt, nt o4, double no)
{
    nt l = nt_muls(nt_sum(smooth_l1(nt_mul(nt_sub(pred, gt), o4), 2), 8, 1), 1.0 / 3);
    return nt_mul(nt_sum_all(nt_mul(l, o4)), hsc(1 / fmax(no, 1)));
}
static nt surface_loss_full(const enc_t *e, const dec_t *d, const floss_t *f, const float *gp, const float *gv, int64_t M, nt phi, nt emb)
{
    static const double pw[NREF] = {0.35, 0.55, 1.0}, vwt[NREF] = {0.25, 0.35, 0.8}, be[NREF] = {1.0, 0.75, 0.45};
    const int64_t c4[4] = {M, GC, GC, 3}, c1[4] = {M, GC, GC, 1}, f4[4] = {M, GF, GF, 3}, f1[4] = {M, GF, GF, 1};
    nt gpc = fin(4, c4, f->gp_c), gnc = fin(4, c4, f->gn_c), vc4 = fin(4, c1, f->gv_c), vc = rs(vc4, 3, M, (int64_t)GC, (int64_t)GC);
    nt wc = fin(4, c1, f->vw_c), oc = fin(4, c1, f->out_c);
    nt gpf = fin(4, f4, gp), gnf = fin(4, f4, f->gn_f), vf4 = fin(4, f1, gv), vf = rs(vf4, 3, M, (int64_t)GF, (int64_t)GF);
    nt wf = fin(4, f1, f->vw_f), of = fin(4, f1, f->out_f);
    nt nb[4] = {fin(5, (int64_t[]){M, K2, GF, GF, 3}, f->nb_p), fin(5, (int64_t[]){M, K2, GF, GF, 3}, f->nb_n),
                nt_gt(fin(4, (int64_t[]){M, K2, GF, GF}, f->nb_v), nt_const(0.5)), fin(4, f1, f->has)};
    nt l = nt_muls(vloss(d->pts_c, gpc, gnc, vc4, wc, f->ws_c, 1.5, 0.2, 0.175, f->k_c, nullptr), 0.30);
    l = nt_add(l, nt_muls(dice_bce_sup(d->valid_c, vc, sup_mask(d->pts_c, vc, 2 * SPACING)), 0.25));
    l = nt_add(l, nt_muls(overhang(d->pts_c, gpc, oc, f->no_c), 0.30 * 0.25));
    l = nt_add(l, nt_muls(vloss(d->pts_aux, gpc, gnc, vc4, wc, f->ws_c, 1.5, 0.2, 0, 0, nullptr), 0.25 * 0.30));
    l = nt_add(l, nt_muls(overhang(d->pts_aux, gpc, oc, f->no_c), 0.25 * 0.30 * 0.25));
    nt sup = nullptr;
    for (int r = 0; r < NREF; r++) {
        l = nt_add(l, nt_muls(vloss(d->pts[r], gpf, gnf, vf4, wf, f->ws_f, be[r], 0.2, r == NREF - 1 ? 0.35 : 0.175, f->k_f, nb), pw[r]));
        sup = sup_mask(d->pts[r], vf, SPACING);
        l = nt_add(l, nt_muls(dice_bce_sup(d->valid[r], vf, sup), vwt[r]));
        l = nt_add(l, nt_muls(overhang(d->pts[r], gpf, of, f->no_f), pw[r] * 0.25));
    }
    nt reg = nt_add(nt_add(nt_muls(greg(d->pts_c, 2 * SPACING), 0.40), greg(d->pts[NREF - 1], SPACING)), nt_muls(greg(d->pts[0], SPACING), 0.30));
    /* winding consistency at the final points: band, embedding and phase of the (detached) encoder */
    nt pf = rs(d->pts[NREF - 1], 3, M, (int64_t)(GF * GF), (int64_t)3), rm = rs(nt_max(vf, nt_sub(nt_const(1), sup)), 2, M, (int64_t)(GF * GF));
    nt bp = rs(sample_vol(nt_detach(e->band_p), pf, NT_PAD_ZEROS), 2, M, (int64_t)(GF * GF));
    nt pp = rs(sample_vol(nt_detach(e->phase), pf, NT_PAD_BORDER), 2, M, (int64_t)(GF * GF));
    nt es = sample_vol(nt_detach(e->embedding), pf, NT_PAD_ZEROS);   /* (normalised by sqrt(max(|e|^2, 1e-12)): no infinite slope at 0, where the zero padding puts it) */
    nt ep = nt_div(es, nt_sqrt(nt_max(nt_sum(nt_square(es), 2, 1), nt_const(1e-12))));
    nt cs = nt_sum(nt_mul(ep, rs(emb, 3, M, (int64_t)EDIM, (int64_t)1)), 2, 0);
    nt dp = nt_abs(nt_sub(pp, rs(phi, 2, M, (int64_t)1)));
    nt wind = nt_add(nt_add(mmean(nt_sub(nt_const(1), bp), rm), mmean(nt_relu(nt_sub(nt_const(0.92), cs)), rm)), mmean(smooth_l1(dp, 0.15), rm));
    return nt_add(l, nt_add(nt_muls(reg, 0.25), nt_muls(wind, 0.35)));
}

/* ---- host side ---- */
static const char *GRADS[] = {"uv_query", "blocks.9.mlp.2.weight", "blocks.0.cross_kv.weight", "refiners.2.0.weight", "refiners.0.0.weight",
    "winding.atlas.decoder.band.weight", "winding.atlas.decoder.block0.first.weight", "winding.atlas.backbone.blocks.9.attn.qkv.weight",
    "winding.atlas.backbone.blocks.3.rope_embed.radii", "winding.atlas.backbone.blocks.3.rope_embed.angles",
    "winding.atlas.backbone.down_projection.stem.convs.0.conv.weight", "tok_proj.0.weight", "aff_proj.0.weight", "cross_sheet_blocks.5.null_kv",
    "deform_blocks.2.proj.weight", "winding.token_refine.1.net.5.weight", "coarse_delta.weight", "q_to_fine.weight"};
enum { NGRADS = sizeof GRADS / sizeof *GRADS };
static float *GSS;   /* WINDING_GRADCHECK */
/* joint_train.py's joint phase: everything but the backbone's CNN embedding, tokens and prefix norm (trainable_blocks 10: the
   EVA blocks and the final norm train) */
static bool trainable(const char *name)
{
    static const char bb[] = "winding.atlas.backbone.";
    if (strncmp(name, bb, sizeof bb - 1)) return true;
    return !strncmp(name + sizeof bb - 1, "blocks.", 7) || !strncmp(name + sizeof bb - 1, "norm.", 5);
}
static float *readf(const char *dir, const char *name, int64_t n)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) return nullptr;
    float *b = malloc(sizeof(float) * (size_t)n);
    const size_t got = fread(b, sizeof(float), (size_t)n, f);
    fclose(f);
    if ((int64_t)got != n) { free(b); return nullptr; }
    return b;
}
static int64_t fsize(const char *dir, const char *name)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    const int64_t n = ftell(f);
    fclose(f);
    return n;
}
static void writef(const char *dir, const char *name, const float *v, int64_t n)
{
    if (!dir) return;
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "wb");
    if (f) fwrite(v, sizeof(float), (size_t)n, f), fclose(f);
}
/* error of a against the reference file: max |a - r| / max |r|, rms(a - r) / rms(r), and for vectors along the last axis of
   length vd (normals, embeddings) the mean and min cosine */
static void compare(const char *ref, const char *name, const float *a, int64_t n, int vd)
{
    if (!ref) return;
    char fn[128];
    snprintf(fn, sizeof fn, "%s.f32", name);
    float *r = readf(ref, fn, n);
    if (!r) { printf("  %-12s (no reference)\n", name); return; }
    double ma = 0, mr = 0, se = 0, sr = 0;
    for (int64_t i = 0; i < n; i++) {
        const double e = fabs((double)a[i] - r[i]);
        ma = e > ma ? e : ma, mr = fabs(r[i]) > mr ? fabs(r[i]) : mr, se += e * e, sr += (double)r[i] * r[i];
    }
    printf("  %-12s max %.2e (rel %.2e)  rms rel %.2e", name, ma, ma / (mr + 1e-30), sqrt(se / (sr + 1e-30)));
    if (vd > 1) {   /* channel-first [C][V]: cosine per voxel */
        const int64_t V = n / vd;
        double cs = 0, cmin = 1;
        for (int64_t v = 0; v < V; v++) {
            double ab = 0, aa = 0, bb = 0;
            for (int c = 0; c < vd; c++) ab += (double)a[c * V + v] * r[c * V + v], aa += (double)a[c * V + v] * a[c * V + v], bb += (double)r[c * V + v] * r[c * V + v];
            const double c = ab / sqrt(aa * bb + 1e-30);
            cs += c, cmin = c < cmin ? c : cmin;
        }
        printf("  cos mean %.6f min %.4f", cs / V, cmin);
    }
    printf("\n");
    free(r);
}
/* ---- discover_windings_in_cube (atlas_surface/geometry.py), on the host: the band's voxels clustered by embedding and phase into
   sheets, each an anchor (the member nearest the members' centroid), a canonical frame from the mean normal near it, the
   members' median phase and mean embedding; then a dedup by support and the sheets in phase order. Its defaults for a cube of
   160^3 or more (band 0.5, border 0, phase tol 0.42, embedding cos 0.5, 80 voxels, 48000 candidates); torch's histc, lower
   median and first-index argmax / argmin. ---- */
static void unit3(const double *v, double *o)
{
    const double n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), d = n > 1e-6 ? n : 1e-6;
    for (int i = 0; i < 3; i++) o[i] = v[i] / d;
}
static void canonical_frame(const double *nz, float *fr)   /* canonical_frame_torch: rows t_u, t_v, n (zyx) */
{
    double n[3], tv[3], tu[3], c[3];
    unit3(nz, n);
    int mi = 0;
    for (int i = 1; i < 3; i++)
        if (fabs((float)n[i]) > fabs((float)n[mi])) mi = i;
    if (n[mi] < 0)
        for (int i = 0; i < 3; i++) n[i] = -n[i];
    const double ref[3] = {fabs(n[0]) < 0.85 ? 1 : 0, fabs(n[0]) < 0.85 ? 0 : 1, 0}, rn = ref[0] * n[0] + ref[1] * n[1] + ref[2] * n[2];
    for (int i = 0; i < 3; i++) c[i] = ref[i] - rn * n[i];
    unit3(c, tv);
    c[0] = tv[1] * n[2] - tv[2] * n[1], c[1] = tv[2] * n[0] - tv[0] * n[2], c[2] = tv[0] * n[1] - tv[1] * n[0];
    unit3(c, tu);
    for (int i = 0; i < 3; i++) fr[i] = (float)tu[i], fr[3 + i] = (float)tv[i], fr[6 + i] = (float)n[i];
}
static int cmpd(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static float median_of(const float *v, const int *idx, int n, float *tmp)   /* torch.median: the lower middle */
{
    for (int i = 0; i < n; i++) tmp[i] = v[idx[i]];
    qsort(tmp, (size_t)n, sizeof *tmp, cmpf);
    return tmp[(n - 1) / 2];
}
typedef struct { float s[45]; int64_t nvox; } wsheet;   /* anchor zyx, frame 3 x 3, phi, emb 32 (sheets.f32's row) */
static int cmp_nvox(const void *a, const void *b) { const wsheet *x = a, *y = b; return (y->nvox > x->nvox) - (y->nvox < x->nvox); }
static int cmp_phi(const void *a, const void *b) { const wsheet *x = a, *y = b; return (x->s[12] > y->s[12]) - (x->s[12] < y->s[12]); }
/* band logits [V], normal x y z [3][V], embedding [EDIM][V], phase [V] of an S^3 cube -> sheets (malloc'd rows of 45), their count */
static int discover(const float *band, const float *nxyz, const float *emb, const float *phase, int S, int max_w, float **out)
{
    const int64_t V = (int64_t)S * S * S;
    const double b_thr = 0.5, phase_tol = 0.42, ecos = 0.5;
    const int large = S >= 160, m_vox = large ? 80 : 100, m_wind = max_w > 0 ? max_w : large ? 40 : 24, m_cand = large ? 48000 : 16000;
    int64_t nc = 0;
    for (int64_t v = 0; v < V; v++) nc += (float)(1 / (1 + exp(-(double)band[v]))) > b_thr;   /* (band_p: the sigmoid as float) */
    *out = nullptr;
    if (nc < m_vox) return 0;
    const int64_t stride = nc > m_cand ? nc / m_cand : 1;
    const double scale = (double)stride;
    const int n = (int)((nc + stride - 1) / stride);
    int64_t *vox = malloc(sizeof(int64_t) * (size_t)n);
    for (int64_t v = 0, k = 0, j = 0; v < V; v++)
        if ((float)(1 / (1 + exp(-(double)band[v]))) > b_thr) {
            if (k % stride == 0 && j < n) vox[j++] = v;
            k++;
        }
    float *phi = malloc(sizeof(float) * (size_t)n), *bp = malloc(sizeof(float) * (size_t)n), *ce = malloc(sizeof(float) * (size_t)n * EDIM);
    float *cn = malloc(sizeof(float) * (size_t)n * 3), *pt = malloc(sizeof(float) * (size_t)n * 3), *tmp = malloc(sizeof(float) * (size_t)n);
    for (int i = 0; i < n; i++) {
        const int64_t v = vox[i];
        phi[i] = phase[v], bp[i] = (float)(1 / (1 + exp(-(double)band[v])));
        double s = 0, q[3];
        for (int c = 0; c < EDIM; c++) s += (double)emb[c * V + v] * emb[c * V + v];
        s = sqrt(s) > 1e-6 ? sqrt(s) : 1e-6;
        for (int c = 0; c < EDIM; c++) ce[i * EDIM + c] = (float)(emb[c * V + v] / s);
        for (int c = 0; c < 3; c++) q[c] = nxyz[(2 - c) * V + v];   /* zyx */
        double u[3];
        unit3(q, u);
        for (int c = 0; c < 3; c++) cn[i * 3 + c] = (float)u[c];
        pt[i * 3] = (float)(v / ((int64_t)S * S)), pt[i * 3 + 1] = (float)(v / S % S), pt[i * 3 + 2] = (float)(v % S);
    }
    char *alive = malloc((size_t)n);
    memset(alive, 1, (size_t)n);
    int *rem = malloc(sizeof(int) * (size_t)n), *mem = malloc(sizeof(int) * (size_t)n), *inb = malloc(sizeof(int) * (size_t)n);
    float *sim = malloc(sizeof(float) * (size_t)n), *dph = malloc(sizeof(float) * (size_t)n);
    const int min_sub = (int)fmax(6, nearbyint(m_vox / scale));
    wsheet *W = malloc(sizeof(wsheet) * (size_t)m_wind);
    int nw = 0;
    for (int it = 0; it < m_wind; it++) {
        int nr = 0;
        for (int i = 0; i < n; i++)
            if (alive[i]) rem[nr++] = i;
        if (nr < min_sub) break;
        float pmin = phi[rem[0]], pmax = phi[rem[0]];
        for (int r = 1; r < nr; r++) pmin = fminf(pmin, phi[rem[r]]), pmax = fmaxf(pmax, phi[rem[r]]);
        const int nb = (int)fmax(4, nearbyint(((double)pmax - pmin) / 0.15) + 1);
        int *hist = calloc((size_t)nb, sizeof(int));
        const float hlo = pmin, hhi = (float)((double)pmax + 1e-4);
        for (int r = 0; r < nr; r++) {   /* torch.histc */
            int b = (int)((phi[rem[r]] - hlo) * nb / (hhi - hlo));
            hist[b >= nb ? nb - 1 : b < 0 ? 0 : b]++;
        }
        int bb = 0;
        for (int b = 1; b < nb; b++)
            if (hist[b] > hist[bb]) bb = b;
        free(hist);
        const float bc = (float)(pmin + (bb + 0.5) * ((double)pmax - pmin + 1e-4) / nb);
        int ni = 0;
        for (int r = 0; r < nr; r++)
            if (fabsf(phi[rem[r]] - bc) <= 0.25f) inb[ni++] = rem[r];
        if (!ni) memcpy(inb, rem, sizeof(int) * (size_t)nr), ni = nr;
        int seed = inb[0];
        for (int r = 1; r < ni; r++)
            if (bp[inb[r]] > bp[seed]) seed = inb[r];
        const float *e0 = ce + (size_t)seed * EDIM, p0 = phi[seed];
        int nm = 0;
        for (int r = 0; r < nr; r++) {
            float d = 0;
            for (int c = 0; c < EDIM; c++) d += ce[(size_t)rem[r] * EDIM + c] * e0[c];
            if (d > ecos && fabsf(phi[rem[r]] - p0) < phase_tol) mem[nm++] = rem[r];
        }
        if (nm < min_sub) {
            for (int j = 0; j < nm; j++) alive[mem[j]] = 0;
            alive[seed] = 0;
            continue;
        }
        double em[EDIM] = {0}, s = 0;
        for (int j = 0; j < nm; j++)
            for (int c = 0; c < EDIM; c++) em[c] += ce[(size_t)mem[j] * EDIM + c];
        for (int c = 0; c < EDIM; c++) em[c] /= nm, s += em[c] * em[c];
        s = sqrt(s) > 1e-6 ? sqrt(s) : 1e-6;
        float emf[EDIM];
        for (int c = 0; c < EDIM; c++) emf[c] = (float)(em[c] / s);
        const float pmed = median_of(phi, mem, nm, tmp);
        for (int r = 0; r < nr; r++) {
            float d = 0;
            for (int c = 0; c < EDIM; c++) d += ce[(size_t)rem[r] * EDIM + c] * emf[c];
            sim[r] = d, dph[r] = fabsf(phi[rem[r]] - pmed);
        }
        nm = 0;
        for (int r = 0; r < nr; r++)
            if (sim[r] > ecos && dph[r] < phase_tol) mem[nm++] = rem[r];
        const double ab = fmax(ecos + 0.05, 0.55);
        for (int r = 0; r < nr; r++)   /* absorbed: same-winding voxels */
            if ((sim[r] > ab && dph[r] < 0.72f) || (sim[r] > 0.35f && dph[r] < 0.58f)) alive[rem[r]] = 0;
        for (int j = 0; j < nm; j++) alive[mem[j]] = 0;
        alive[seed] = 0;
        if (nm < min_sub) continue;
        double cen[3] = {0};
        for (int j = 0; j < nm; j++)
            for (int c = 0; c < 3; c++) cen[c] += pt[mem[j] * 3 + c];
        for (int c = 0; c < 3; c++) cen[c] /= nm;
        int al = 0;
        double dmin = 1e300;
        for (int j = 0; j < nm; j++) {
            double d = 0;
            for (int c = 0; c < 3; c++) d += (pt[mem[j] * 3 + c] - cen[c]) * (pt[mem[j] * 3 + c] - cen[c]);
            tmp[j] = (float)sqrt(d);
            if (tmp[j] < dmin) dmin = tmp[j], al = j;
        }
        const int ai = mem[al];
        double na[3] = {0};
        int nn = 0;
        for (int j = 0; j < nm; j++)
            if (tmp[j] <= 14.0f) {
                const float *q = cn + mem[j] * 3, *q0 = cn + ai * 3;
                const double sg = q[0] * q0[0] + q[1] * q0[1] + q[2] * q0[2] >= 0 ? 1 : -1;
                for (int c = 0; c < 3; c++) na[c] += sg * q[c];
                nn++;
            }
        if (!nn)
            for (int c = 0; c < 3; c++) na[c] = cn[ai * 3 + c], nn = 1;
        for (int c = 0; c < 3; c++) na[c] /= nn;
        wsheet *w = &W[nw++];
        for (int c = 0; c < 3; c++) w->s[c] = pt[ai * 3 + c];
        canonical_frame(na, w->s + 3);
        w->s[12] = median_of(phi, mem, nm, tmp);
        for (int c = 0; c < EDIM; c++) em[c] = 0;
        s = 0;
        for (int j = 0; j < nm; j++)
            for (int c = 0; c < EDIM; c++) em[c] += ce[(size_t)mem[j] * EDIM + c];
        for (int c = 0; c < EDIM; c++) em[c] /= nm, s += em[c] * em[c];
        s = sqrt(s) > 1e-6 ? sqrt(s) : 1e-6;
        for (int c = 0; c < EDIM; c++) w->s[13 + c] = (float)(em[c] / s);
        w->nvox = (int64_t)nearbyint(nm * scale);
    }
    /* NMS: a smaller fragment duplicating a kept winding dropped; then in phase order */
    qsort(W, (size_t)nw, sizeof *W, cmp_nvox);   /* (glibc / microc qsort: stable enough here, ties in support are rare) */
    int nk = 0;
    for (int i = 0; i < nw; i++) {
        int dup = 0;
        for (int j = 0; j < nk && !dup; j++) {
            double ec = 0;
            for (int c = 0; c < EDIM; c++) ec += (double)W[i].s[13 + c] * W[j].s[13 + c];
            const double dp = fabs((double)W[i].s[12] - W[j].s[12]);
            dup = (dp < 0.72 && ec > 0.55) || (dp < 0.58 && ec > 0.30);
        }
        if (!dup) W[nk++] = W[i];
    }
    qsort(W, (size_t)nk, sizeof *W, cmp_phi);
    *out = malloc(sizeof(float) * 45 * (size_t)(nk ? nk : 1));
    for (int i = 0; i < nk; i++) memcpy(*out + 45 * i, W[i].s, sizeof W[i].s);
    free(vox), free(phi), free(bp), free(ce), free(cn), free(pt), free(tmp), free(alive), free(rem), free(mem), free(inb), free(sim), free(dph), free(W);
    return nk;
}

void nwc_jit_reset(void);   /* (src/jit.h: drops the compiled programs and their arenas, the parameters kept) */
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* ---- volume: the encoder's dense heads over a whole scan (stage 1 of running the model on the corpus) ----
   Cubes of SIDE (192) at a stride of CORE (160): each cube's centre CORE^3 is kept (a margin of 16 voxels each side: the
   cube's standardisation and attention are its own, so its borders see less context) and is exactly one chunk of every
   output array, so a cube is written once, without reading back, and a finished chunk is never touched again. A cube is
   run when the scan's coarse level (the mask) has a nonzero voxel within its input. Outputs, an OME-zarr (v0.4, zarr v2,
   zstd) group of four images:
     band/0       u8   [Z][Y][X]          round(255 sigmoid(band logit))
     normal/0     i8   [3][Z/2][Y/2][X/2] round(127 n), n (z y x) the 2^3 mean of the unit normal, normalised
     phase/0      u8   [Z/2][Y/2][X/2]    round(16 (phi + 4)), phi the 2^3 mean of the phase head (phi = v / 16 - 4)
     embedding/0  i8   [32][Z/8][Y/8][X/8] round(127 e), e the 8^3 mean of the unit embedding, normalised
   A chunk no cube wrote reads as 0 (band 0: no sheet). OUT/cubes.txt is the run's cube list, OUT/done.txt the cubes
   written (appended after their chunks are renamed into place): a run killed and started again skips them.
     build/examples/winding volume CKPT.pt --zarr SCAN.zarr/0 --mask SCAN.zarr/5 --out OUT.zarr
       [--box Z Y X D H W] (voxels) [--limit N] [--lock FILE --hold S] [--dump DIR] [--um U] [--shard I/N] [--band-min B]
   --shard I/N: this worker takes every Nth cube of the list from the Ith (workers on other GPUs share the output: their
   chunks differ, done.txt lines are single appends). --band-min B (default 0.1; 0 keeps everything): band below B is
   stored as 0, and normal and phase as 0 (phase -4) where the band's 2^3 max is below B; values where the band reaches B
   are unchanged (sheet discovery thresholds the band at 0.5). */
enum { VCORE = 160, VQ = 4 };
typedef struct {
    int64_t c[3];   /* cube index */
    int st;         /* 0 free, 1 read, 2 computed */
    uint8_t *ct;
    float *band, *nrm, *pha, *emb;
} vslot;
static struct {
    nt_arr *a;
    int64_t (*cubes)[3];
    int64_t n, next_read, next_write;
    vslot s[VQ];
    pthread_mutex_t mu;
    pthread_cond_t cv;
    const char *out, *dump;
    FILE *done;
    int64_t bytes[4], wrote;
    int failed;
    double band_min;   /* band below it stored as 0; normal and phase 0 where the band's 2^3 max is below it */
} VV = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};

static void vwait(vslot *s, int st)
{
    pthread_mutex_lock(&VV.mu);
    while (s->st != st && !VV.failed) pthread_cond_wait(&VV.cv, &VV.mu);
    pthread_mutex_unlock(&VV.mu);
}
static void vset(vslot *s, int st)
{
    pthread_mutex_lock(&VV.mu);
    s->st = st;
    pthread_cond_broadcast(&VV.cv);
    pthread_mutex_unlock(&VV.mu);
}
static void *vreader(void *arg)
{
    (void)arg;
    const int64_t m = (SIDE - VCORE) / 2;
    for (int64_t k = 0; k < VV.n && !VV.failed; k++) {
        vslot *s = &VV.s[k % VQ];
        vwait(s, 0);
        memcpy(s->c, VV.cubes[k], sizeof s->c);
        const int64_t crop[6] = {s->c[0] * VCORE - m, s->c[1] * VCORE - m, s->c[2] * VCORE - m, SIDE, SIDE, SIDE};
        if (nt_arr_read(VV.a, crop, NT_D_U8, s->ct)) { fprintf(stderr, "winding: read: %s\n", nt_data_error()), VV.failed = 1; break; }
        vset(s, 1);
    }
    return nullptr;
}
static int mkdirs(const char *p)
{
    char b[1024];
    snprintf(b, sizeof b, "%s", p);
    for (char *q = b + 1; *q; q++)
        if (*q == '/') *q = 0, mkdir(b, 0775), *q = '/';
    return mkdir(b, 0775) && errno != EEXIST ? -1 : 0;
}
static void wfile(const char *path, const void *d, size_t n)
{
    char t[1100];
    snprintf(t, sizeof t, "%s.tmp%d", path, (int)getpid());   /* (two workers on one output) */
    FILE *f = fopen(t, "wb");
    if (!f || fwrite(d, 1, n, f) != n || fclose(f)) { fprintf(stderr, "winding: cannot write %s\n", t), VV.failed = 1; return; }
    if (rename(t, path)) fprintf(stderr, "winding: cannot rename %s\n", t), VV.failed = 1;
}
/* one chunk: quantised to 1-byte values (q(v)), zstd */
static int64_t wchunk(const char *arr, const char *key, const float *v, int64_t n, int sgn, double scale, double shift)
{
    uint8_t *q = malloc((size_t)n);
    for (int64_t i = 0; i < n; i++) {
        double x = rint((v[i] + shift) * scale);
        if (sgn) x = x < -127 ? -127 : x > 127 ? 127 : x, q[i] = (uint8_t)(int8_t)x;
        else q[i] = (uint8_t)(x < 0 ? 0 : x > 255 ? 255 : x);
    }
    const size_t cap = ZSTD_compressBound((size_t)n);
    void *z = malloc(cap);
    const size_t zn = ZSTD_compress(z, cap, q, (size_t)n, 3);
    char p[1024];
    snprintf(p, sizeof p, "%s/%s/0/%s", VV.out, arr, key);
    if (ZSTD_isError(zn)) fprintf(stderr, "winding: zstd: %s\n", ZSTD_getErrorName(zn)), VV.failed = 1;
    else wfile(p, z, zn);
    free(q), free(z);
    return (int64_t)zn;
}
static void dumpc(const vslot *s, const char *key)   /* the floats and the cube's input, for comparisons */
{
    const int64_t C = VCORE, C2 = C / 2, C8 = C / 8;
    char d[1024];
    snprintf(d, sizeof d, "%s/%s", VV.dump, key);
    mkdirs(d);
    writef(d, "band.f32", s->band, C * C * C), writef(d, "normal.f32", s->nrm, 3 * C2 * C2 * C2);
    writef(d, "phase.f32", s->pha, C2 * C2 * C2), writef(d, "embedding.f32", s->emb, EDIM * C8 * C8 * C8);
    char p[1100];
    snprintf(p, sizeof p, "%s/ct.u8", d);
    wfile(p, s->ct, (size_t)SIDE * SIDE * SIDE);
}
static void *vwriter(void *arg)
{
    (void)arg;
    const int64_t C = VCORE, C2 = C / 2, C8 = C / 8;
    for (int64_t k = 0; k < VV.n && !VV.failed; k++) {
        vslot *s = &VV.s[k % VQ];
        vwait(s, 2);
        if (VV.failed) break;
        char key[96];
        snprintf(key, sizeof key, "%lld.%lld.%lld", (long long)s->c[0], (long long)s->c[1], (long long)s->c[2]);
        if (VV.dump) dumpc(s, key);   /* (before the masking) */
        if (VV.band_min > 0) {   /* the band's 2^3 max, then the masks */
            for (int64_t z = 0; z < C2; z++)
                for (int64_t y = 0; y < C2; y++)
                    for (int64_t x = 0; x < C2; x++) {
                        float b = 0;
                        for (int d = 0; d < 8; d++) {
                            const float v = s->band[((2 * z + (d >> 2)) * C + 2 * y + (d >> 1 & 1)) * C + 2 * x + (d & 1)];
                            b = v > b ? v : b;
                        }
                        if (b < VV.band_min) {
                            const int64_t i = (z * C2 + y) * C2 + x;
                            s->pha[i] = -4;
                            for (int c = 0; c < 3; c++) s->nrm[c * C2 * C2 * C2 + i] = 0;
                        }
                    }
            for (int64_t i = 0; i < C * C * C; i++) s->band[i] = s->band[i] < VV.band_min ? 0 : s->band[i];
        }
        VV.bytes[0] += wchunk("band", key, s->band, C * C * C, 0, 255, 0);
        char ck[100];
        snprintf(ck, sizeof ck, "0.%s", key);
        VV.bytes[1] += wchunk("normal", ck, s->nrm, 3 * C2 * C2 * C2, 1, 127, 0);
        VV.bytes[2] += wchunk("phase", key, s->pha, C2 * C2 * C2, 0, 16, 4);
        VV.bytes[3] += wchunk("embedding", ck, s->emb, EDIM * C8 * C8 * C8, 1, 127, 0);
        if (!VV.failed) fprintf(VV.done, "%s\n", key), fflush(VV.done), fsync(fileno(VV.done)), VV.wrote++;
        vset(s, 0);
    }
    return nullptr;
}
static void wmeta(const char *name, const char *dtype, int ch, const int64_t *shape, int f, double um)
{
    char d[1024], p[1100], b[4096];
    snprintf(d, sizeof d, "%s/%s/0", VV.out, name);
    mkdirs(d);
    const int64_t c = VCORE / f;
    if (ch) snprintf(b, sizeof b, "{\"zarr_format\": 2, \"shape\": [%d, %lld, %lld, %lld], \"chunks\": [%d, %lld, %lld, %lld], \"dtype\": \"%s\", "
                                  "\"compressor\": {\"id\": \"zstd\", \"level\": 3}, \"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}\n",
                     ch, (long long)((shape[0] + f - 1) / f), (long long)((shape[1] + f - 1) / f), (long long)((shape[2] + f - 1) / f), ch, (long long)c, (long long)c, (long long)c, dtype);
    else snprintf(b, sizeof b, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [%lld, %lld, %lld], \"dtype\": \"%s\", "
                               "\"compressor\": {\"id\": \"zstd\", \"level\": 3}, \"fill_value\": 0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}\n",
                  (long long)((shape[0] + f - 1) / f), (long long)((shape[1] + f - 1) / f), (long long)((shape[2] + f - 1) / f), (long long)c, (long long)c, (long long)c, dtype);
    snprintf(p, sizeof p, "%s/.zarray", d), wfile(p, b, strlen(b));
    snprintf(d, sizeof d, "%s/%s", VV.out, name);
    snprintf(p, sizeof p, "%s/.zgroup", d), wfile(p, "{\"zarr_format\": 2}\n", 18);
    const double sc = um * f;
    snprintf(b, sizeof b, "{\"multiscales\": [{\"version\": \"0.4\", \"name\": \"%s\", \"axes\": [%s{\"name\": \"z\", \"type\": \"space\", \"unit\": \"micrometer\"}, "
                          "{\"name\": \"y\", \"type\": \"space\", \"unit\": \"micrometer\"}, {\"name\": \"x\", \"type\": \"space\", \"unit\": \"micrometer\"}], "
                          "\"datasets\": [{\"path\": \"0\", \"coordinateTransformations\": [{\"type\": \"scale\", \"scale\": [%s%g, %g, %g]}]}]}]}\n",
             name, ch ? "{\"name\": \"c\", \"type\": \"channel\"}, " : "", ch ? "1, " : "", sc, sc, sc);
    snprintf(p, sizeof p, "%s/.zattrs", d), wfile(p, b, strlen(b));
}

/* the GPU's gate lock (scripts/intgate-host.sh): taken only while no live gate run owns the GPU, given up every --hold s and
   whenever /tmp/intgate-wait is fresh (touched by a gate, or anything else, waiting for GPUs: flock is not fair, and a
   waiter needing several locks at once would wait for the workers' gaps to line up) */
static int vwaiting(void)
{
    struct stat st;
    return !stat("/tmp/intgate-wait", &st) && time(nullptr) - st.st_mtime < 90;
}
static int vlock_take(const char *path)
{
    for (;;) {
        while (vwaiting()) sleep(15);
        const int fd = open(path, O_WRONLY | O_CREAT, 0666);
        if (fd < 0) return -1;
        flock(fd, LOCK_EX);
        char o[256] = "", op[1100], pp[64], cmd[4096];
        snprintf(op, sizeof op, "%s.owner", path);
        FILE *f = fopen(op, "r");
        if (f) { if (!fgets(o, sizeof o, f)) o[0] = 0; fclose(f); }
        o[strcspn(o, "\n")] = 0;
        int live = 0;
        if (o[0]) {
            const char *d = strrchr(o, '-');
            snprintf(pp, sizeof pp, "/proc/%s/cmdline", d ? d + 1 : "0");
            f = fopen(pp, "r");
            if (f) {
                const size_t n = fread(cmd, 1, sizeof cmd - 1, f);
                fclose(f);
                for (size_t i = 0; i < n; i++) cmd[i] = cmd[i] ? cmd[i] : ' ';
                cmd[n] = 0;
                live = strstr(cmd, "intgate") != nullptr;
            }
        }
        if (!live) return fd;
        close(fd);
        sleep(15);
    }
}

static int volume_main(int argc, char **argv)
{
    const char *ckpt = argv[2], *zarr = nullptr, *mask = nullptr, *lock = nullptr;
    int64_t box[6] = {0, 0, 0, 0, 0, 0}, limit = -1;
    double hold = 600, um = 0;
    int shard = 0, nshard = 1;
    VV.band_min = 0.1;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--zarr") && i + 1 < argc) zarr = argv[++i];
        else if (!strcmp(argv[i], "--mask") && i + 1 < argc) mask = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) VV.out = argv[++i];
        else if (!strcmp(argv[i], "--box") && i + 6 < argc) for (int a = 0; a < 6; a++) box[a] = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--lock") && i + 1 < argc) lock = argv[++i];
        else if (!strcmp(argv[i], "--hold") && i + 1 < argc) hold = atof(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) VV.dump = argv[++i];
        else if (!strcmp(argv[i], "--um") && i + 1 < argc) um = atof(argv[++i]);
        else if (!strcmp(argv[i], "--shard") && i + 1 < argc) sscanf(argv[++i], "%d/%d", &shard, &nshard);
        else if (!strcmp(argv[i], "--band-min") && i + 1 < argc) VV.band_min = atof(argv[++i]);
        else { fprintf(stderr, "winding: unknown option %s\n", argv[i]); return 2; }
    }
    if (!zarr || !VV.out) { fprintf(stderr, "usage: winding volume CKPT.pt --zarr SCAN/0 --mask SCAN/5 --out OUT.zarr [--box Z Y X D H W] [--limit N] [--lock F --hold S] [--dump DIR] [--um U]\n"); return 2; }
    if (um <= 0) {   /* the voxel size from a name like ...-9.362um-... */
        for (const char *p = zarr; *p; p++)
            if (p[0] == 'u' && p[1] == 'm' && p > zarr && (p[-1] >= '0' && p[-1] <= '9')) {
                const char *q = p;
                while (q > zarr && ((q[-1] >= '0' && q[-1] <= '9') || q[-1] == '.')) q--;
                um = atof(q);
            }
        if (um <= 0) um = 1;
    }
    VV.a = nt_arr_open(zarr);
    if (!VV.a) { fprintf(stderr, "winding: %s: %s\n", zarr, nt_data_error()); return 1; }
    int64_t sh[3], g[3];
    nt_arr_shape(VV.a, sh);
    for (int a = 0; a < 3; a++) g[a] = (sh[a] + VCORE - 1) / VCORE;
    if (!box[3]) box[3] = sh[0], box[4] = sh[1], box[5] = sh[2];
    /* the mask: the coarse level, whole */
    uint8_t *mk = nullptr;
    int64_t ms[3] = {0, 0, 0};
    double mf[3] = {1, 1, 1};
    if (mask) {
        nt_arr *m = nt_arr_open(mask);
        if (!m) { fprintf(stderr, "winding: %s: %s\n", mask, nt_data_error()); return 1; }
        nt_arr_shape(m, ms);
        mk = malloc((size_t)(ms[0] * ms[1] * ms[2]));
        if (nt_arr_read(m, (int64_t[]){0, 0, 0, ms[0], ms[1], ms[2]}, NT_D_U8, mk)) { fprintf(stderr, "winding: %s: %s\n", mask, nt_data_error()); return 1; }
        nt_arr_close(m);
        for (int a = 0; a < 3; a++) mf[a] = (double)sh[a] / (double)ms[a];
    }
    /* the cube list: OUT/cubes.txt, else made (cubes whose core meets the box and whose input has a masked-in voxel) */
    mkdirs(VV.out);
    char p[1100];
    snprintf(p, sizeof p, "%s/cubes.txt", VV.out);
    FILE *f = fopen(p, "r");
    int64_t cap = 1024, n = 0, all = 0;
    VV.cubes = malloc(sizeof *VV.cubes * (size_t)cap);
    if (f) {
        long long z, y, x;
        while (fscanf(f, "%lld %lld %lld", &z, &y, &x) == 3) {
            if (n == cap) cap *= 2, VV.cubes = realloc(VV.cubes, sizeof *VV.cubes * (size_t)cap);
            VV.cubes[n][0] = z, VV.cubes[n][1] = y, VV.cubes[n][2] = x, n++;
        }
        fclose(f);
    } else {
        const int64_t m = (SIDE - VCORE) / 2;
        for (int64_t z = 0; z < g[0]; z++)
            for (int64_t y = 0; y < g[1]; y++)
                for (int64_t x = 0; x < g[2]; x++) {
                    const int64_t c[3] = {z, y, x};
                    int in = 1;
                    for (int a = 0; a < 3; a++) in &= c[a] * VCORE < box[a] + box[a + 3] && (c[a] + 1) * VCORE > box[a];
                    if (!in) continue;
                    all++;
                    int occ = !mk;
                    if (mk) {
                        int64_t lo[3], hi[3];
                        for (int a = 0; a < 3; a++) {
                            lo[a] = (int64_t)floor((double)(c[a] * VCORE - m) / mf[a]), hi[a] = (int64_t)ceil((double)(c[a] * VCORE - m + SIDE) / mf[a]);
                            lo[a] = lo[a] < 0 ? 0 : lo[a], hi[a] = hi[a] > ms[a] ? ms[a] : hi[a];
                        }
                        for (int64_t i = lo[0]; i < hi[0] && !occ; i++)
                            for (int64_t j = lo[1]; j < hi[1] && !occ; j++)
                                for (int64_t k = lo[2]; k < hi[2] && !occ; k++) occ = mk[(i * ms[1] + j) * ms[2] + k] != 0;
                    }
                    if (!occ) continue;
                    if (n == cap) cap *= 2, VV.cubes = realloc(VV.cubes, sizeof *VV.cubes * (size_t)cap);
                    memcpy(VV.cubes[n++], c, sizeof c);
                }
        f = fopen(p, "w");
        for (int64_t i = 0; i < n; i++) fprintf(f, "%lld %lld %lld\n", (long long)VV.cubes[i][0], (long long)VV.cubes[i][1], (long long)VV.cubes[i][2]);
        fclose(f);
        printf("winding: %lld of %lld cubes in the box are masked in\n", (long long)n, (long long)all);
    }
    /* less the done ones */
    snprintf(p, sizeof p, "%s/done.txt", VV.out);
    f = fopen(p, "r");
    int64_t ndone = 0;
    uint8_t *isdone = calloc((size_t)(g[0] * g[1] * g[2]), 1);
    if (f) {
        char line[128];
        long long z, y, x;
        while (fgets(line, sizeof line, f))
            if (sscanf(line, "%lld.%lld.%lld", &z, &y, &x) == 3 && z >= 0 && z < g[0] && y >= 0 && y < g[1] && x >= 0 && x < g[2])
                ndone += !isdone[(z * g[1] + y) * g[2] + x], isdone[(z * g[1] + y) * g[2] + x] = 1;
        fclose(f);
    }
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++)   /* (not done, and this worker's: --shard I/N takes every Nth of the list) */
        if (!isdone[(VV.cubes[i][0] * g[1] + VV.cubes[i][1]) * g[2] + VV.cubes[i][2]] && i % nshard == shard) memcpy(VV.cubes[k++], VV.cubes[i], sizeof VV.cubes[i]);
    free(isdone);
    n = k;
    VV.n = limit >= 0 && limit < n ? limit : n;
    printf("winding: %s (%lld x %lld x %lld, %g um): %lld cubes to run (%lld done before)\n", zarr, (long long)sh[0], (long long)sh[1], (long long)sh[2], um,
           (long long)VV.n, (long long)ndone);
    wmeta("band", "|u1", 0, sh, 1, um), wmeta("normal", "|i1", 3, sh, 2, um), wmeta("phase", "|u1", 0, sh, 2, um), wmeta("embedding", "|i1", EDIM, sh, 8, um);
    snprintf(p, sizeof p, "%s/.zgroup", VV.out), wfile(p, "{\"zarr_format\": 2}\n", 18);
    snprintf(p, sizeof p, "%s/done.txt", VV.out);
    VV.done = fopen(p, "a");
    if (!VV.done || !VV.n) return VV.done ? 0 : 1;

    /* the parameters (a dry build of encode and decode), the checkpoint */
    float *zero = calloc((size_t)SIDE * SIDE * SIDE, sizeof(float));
    nt_step_begin();
    {
        enc_t e = encode(fin(5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, zero));
        float sh0[45] = {96, 96, 96, 0, 1, 0, -1, 0, 0, 0, 0, 1};
        decode(&e, fin(2, (int64_t[]){1, 3}, sh0), fin(3, (int64_t[]){1, 3, 3}, sh0 + 3), fin(1, (int64_t[]){1}, sh0 + 12), fin(2, (int64_t[]){1, EDIM}, sh0 + 13));
    }
    nt_step_end();
    free(zero);
    if (nt_load_pt(ckpt, "model", nullptr) <= 0) { fprintf(stderr, "winding: cannot load %s\n", ckpt); return 1; }
    const int64_t C = VCORE, C2 = C / 2, C8 = C / 8, m = (SIDE - C) / 2;
    for (int i = 0; i < VQ; i++) {
        VV.s[i].ct = malloc((size_t)SIDE * SIDE * SIDE);
        VV.s[i].band = malloc(4 * (size_t)(C * C * C)), VV.s[i].nrm = malloc(12 * (size_t)(C2 * C2 * C2));
        VV.s[i].pha = malloc(4 * (size_t)(C2 * C2 * C2)), VV.s[i].emb = malloc(4 * (size_t)(EDIM * C8 * C8 * C8));
    }
    pthread_t rt, wt;
    pthread_create(&rt, nullptr, vreader, nullptr), pthread_create(&wt, nullptr, vwriter, nullptr);
    int lfd = -1;
    double t0 = now(), held = 0, gpu = 0, first = 0;
    /* the cubes after the first run as async steps: the next cube's graph built (and its input read) while this one computes,
       a cube's outputs delivered once the next one is launched (then to the writer); WINDING_SYNC=1: each waited for. A cube's
       outputs are cropped and pooled on the device (13 MB), so this is GPU bound: 2.68 cubes/s either way on a PRO 4500 */
    const int vasync = !getenv("WINDING_SYNC");
    vslot *ps = nullptr;   /* (the cube in flight) */
    for (int64_t k = 0; k < VV.n && !VV.failed; k++) {
        if (lock && lfd >= 0 && (now() - held > hold || vwaiting())) {   /* (the GPU free for a waiting gate: the arena too) */
            nwc_jit_reset(), close(lfd), lfd = -1, sleep(60);
        }
        if (lock && lfd < 0) lfd = vlock_take(lock), held = now();
        vslot *s = &VV.s[k % VQ];
        vwait(s, 1);
        if (VV.failed) break;
        const double ts = now();
        nt_step_begin();
        nt x = nt_cast(nt_input(NT_U8, 5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, s->ct), NT_F32);
        enc_t e = encode(x);
        nt band = sl(sl(sl(e.band_p, 2, m, m + C), 3, m, m + C), 4, m, m + C);
        nt nrm = l2norm(pool(e.normal_zyx, 2, 0), 1);
        nrm = sl(sl(sl(nrm, 2, m / 2, m / 2 + C2), 3, m / 2, m / 2 + C2), 4, m / 2, m / 2 + C2);
        nt pha = pool(e.phase, 2, 0);
        pha = sl(sl(sl(pha, 2, m / 2, m / 2 + C2), 3, m / 2, m / 2 + C2), 4, m / 2, m / 2 + C2);
        nt emb = l2norm(pool(e.embedding, 8, 0), 1);
        emb = sl(sl(sl(emb, 2, m / 8, m / 8 + C8), 3, m / 8, m / 8 + C8), 4, m / 8, m / 8 + C8);
        nt_out(band, s->band), nt_out(nrm, s->nrm), nt_out(pha, s->pha), nt_out(emb, s->emb);
        if (vasync && k > 0) nt_step_end_async();
        else nt_step_end();
        if (ps) vset(ps, 2), ps = nullptr;   /* (the cube before: delivered by this launch) */
        const double dt = now() - ts;
        if (k == 0) first = dt;
        else gpu += dt;
        if (vasync && k > 0) ps = s;
        else vset(s, 2);
        if (k % 50 == 0 || k == VV.n - 1)
            printf("winding: cube %lld / %lld (%lld %lld %lld): %.0f ms; %.2f cubes/s after the first; out %.1f MB\n", (long long)k + 1, (long long)VV.n, (long long)s->c[0],
                   (long long)s->c[1], (long long)s->c[2], 1e3 * dt, k ? (double)k / (now() - t0 - first) : 0.0,
                   (double)(VV.bytes[0] + VV.bytes[1] + VV.bytes[2] + VV.bytes[3]) / 1e6), fflush(stdout);
    }
    if (ps) nt_sync(), vset(ps, 2);
    pthread_join(rt, nullptr), pthread_join(wt, nullptr);
    if (lfd >= 0) close(lfd);
    const double wall = now() - t0;
    printf("winding: %lld cubes in %.1f s (first %.1f s): %.3f cubes/s, GPU step %.0f ms mean; written band %.1f MB, normal %.1f MB, phase %.1f MB, embedding %.1f MB "
           "(%.3f bytes per kept voxel)\n", (long long)VV.wrote, wall, first, VV.wrote > 1 ? (double)(VV.wrote - 1) / (wall - first) : 0.0,
           VV.wrote > 1 ? 1e3 * gpu / (double)(VV.wrote - 1) : 0.0, VV.bytes[0] / 1e6, VV.bytes[1] / 1e6, VV.bytes[2] / 1e6, VV.bytes[3] / 1e6,
           (double)(VV.bytes[0] + VV.bytes[1] + VV.bytes[2] + VV.bytes[3]) / ((double)(VV.wrote ? VV.wrote : 1) * C * C * C));
    fclose(VV.done);
    return VV.failed;
}

/* winding index SHEETS_CONFIG INDEX.json [--side N] [--max-val N] [--big]: the window index (villa's build_or_load_window_index;
   --big: patches over 512 cells add the cells of their vertices instead of being left out)
   winding dumpsurf F.sfc DIR [--meta]: DIR/meta.json, and the grid as xyz.f32 (rows x cols x 3) + valid.u8 + shape.txt */
static int data_main(int argc, char **argv)
{
    if (!strcmp(argv[1], "index")) {
        int side = 192, max_val = 300, flags = 0;
        for (int i = 4; i < argc; i++)
            if (!strcmp(argv[i], "--side") && i + 1 < argc) side = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--max-val") && i + 1 < argc) max_val = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--big")) flags |= NT_WDS_BIG_PATCHES;
        nt_wds_index ix;
        const double t0 = now();
        if (argc < 4 || nt_wds_index_build(argv[2], argv[3], side, max_val, flags, &ix)) { fprintf(stderr, "winding index: %s\n", nt_wds_error()); return 1; }
        int np = 0;
        for (int s = 0; s < ix.nscroll; s++) np += ix.scroll[s].npatch;
        printf("winding index: %d scrolls, %d patches, %d train / %d val windows of %d^3 (%.2f s)\n", ix.nscroll, np, ix.ntrain, ix.nval, ix.side, now() - t0);
        nt_wds_index_free(&ix);
        return 0;
    }
    if (argc < 4) return 2;
    const int meta_only = argc > 4 && !strcmp(argv[4], "--meta");
    nt_surf s;
    if ((meta_only ? nt_surf_meta : nt_surf_read)(argv[2], &s) || mkdirs(argv[3])) { fprintf(stderr, "winding dumpsurf: %s\n", nt_wds_error()); return 1; }
    char p[4096];
    snprintf(p, sizeof p, "%s/meta.json", argv[3]);
    wfile(p, s.meta, strlen(s.meta));
    if (!meta_only) {
        snprintf(p, sizeof p, "%s/xyz.f32", argv[3]), wfile(p, s.xyz, sizeof(float) * 3 * (size_t)(s.rows * s.cols));
        snprintf(p, sizeof p, "%s/valid.u8", argv[3]), wfile(p, s.valid, (size_t)(s.rows * s.cols));
        char sh[64];
        const int n = snprintf(sh, sizeof sh, "%lld %lld\n", (long long)s.rows, (long long)s.cols);
        snprintf(p, sizeof p, "%s/shape.txt", argv[3]), wfile(p, sh, (size_t)n);
    }
    nt_surf_free(&s);
    return 0;
}

/* winding item INDEX.json train|val IDX OUTDIR [--seed N] [--upsample K] [--aug FZ FY FX P0 P1 P2] [--pseudo MANIFEST FRAC]
   [--unlabeled MANIFEST FRAC]: JointAtlasDataset's item IDX as files (ct.u8, band.u8,
   code.u8, normal.i8, pts.f32, sid.i64, pvalid.u8, anchor.f32, frame.f32, gtp.f32, gtv.u8, info.txt) and, for
   scripts/wds_parity.py, each attempt's cube and surface windows (a<k>/) */
static int item_main(int argc, char **argv)
{
    if (argc < 6) return 2;
    nt_wds_cfg cfg;
    nt_wds_cfg_default(&cfg);
    uint64_t seed = 1;
    for (int i = 6; i < argc; i++)
        if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--upsample") && i + 1 < argc) cfg.upsample = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--side") && i + 1 < argc) cfg.side = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pseudo") && i + 2 < argc) cfg.pseudo_manifest = argv[++i], cfg.pseudo_fraction = atof(argv[++i]);
        else if (!strcmp(argv[i], "--unlabeled") && i + 2 < argc) cfg.unlabeled_manifest = argv[++i], cfg.unlabeled_fraction = atof(argv[++i]);
        else if (!strcmp(argv[i], "--aug") && i + 6 < argc) {   /* flips z y x, then the transpose */
            cfg.force_aug = 1;
            for (int a = 0; a < 3; a++) cfg.aug_flip[a] = atoi(argv[++i]);
            for (int a = 0; a < 3; a++) cfg.aug_perm[a] = atoi(argv[++i]);
        }
    nt_wds_index ix;
    if (nt_wds_index_load(argv[2], &ix)) { fprintf(stderr, "winding item: %s\n", nt_wds_error()); return 1; }
    nt_wds *d = nt_wds_open(&ix, !strcmp(argv[3], "val"), &cfg);
    nt_wds_item it;
    const double t0 = now();
    if (nt_wds_get(d, atoll(argv[4]), seed, 1, &it)) { fprintf(stderr, "winding item: no valid cube\n"); return 1; }
    const double dt = now() - t0;
    const char *o = argv[5];
    if (mkdirs(o)) return 1;
    char p[4096];
    const size_t S3 = (size_t)it.side * it.side * it.side, G2 = (size_t)it.grid * it.grid;
#define W(name, ptr, bytes) (snprintf(p, sizeof p, "%s/%s", o, name), wfile(p, ptr, bytes))
    W("ct.u8", it.ct, S3), W("band.u8", it.band, S3), W("code.u8", it.code, S3), W("normal.i8", it.normal, 3 * S3);
    W("pts.f32", it.pts_zyx, 12 * (size_t)it.npts), W("sid.i64", it.pts_sid, 8 * (size_t)it.npts), W("pvalid.u8", it.pts_valid, (size_t)it.npts);
    W("anchor.f32", it.anchor, 12 * (size_t)it.M), W("frame.f32", it.frame, 36 * (size_t)it.M), W("gtp.f32", it.gt_pts, 12 * G2 * (size_t)it.M);
    W("gtv.u8", it.gt_valid, G2 * (size_t)it.M);
    char info[512];
    int n = snprintf(info, sizeof info, "low %lld %lld %lld\nscroll %d\nM %d\ndominant_axis %d\nnum_sheets %d\nattempts %d\nkind %d\n", (long long)it.low[0],
                     (long long)it.low[1], (long long)it.low[2], it.scroll, it.M, it.dominant_axis, it.num_sheets, it.nattempt, it.kind);
    W("info.txt", info, (size_t)n);
    for (int a = 0; a < it.nattempt; a++) {
        const struct nt_wds_attempt *at = &it.attempt[a];
        char ad[4096];
        snprintf(ad, sizeof ad, "%s/a%d", o, a), mkdirs(ad);
        snprintf(p, sizeof p, "%s/ct.u8", ad), wfile(p, at->ct, S3);
        n = snprintf(info, sizeof info, "%lld %lld %lld\n", (long long)at->low[0], (long long)at->low[1], (long long)at->low[2]);
        snprintf(p, sizeof p, "%s/low.txt", ad), wfile(p, info, (size_t)n);
        for (int s = 0; s < at->nsurf; s++) {
            const nt_surf *g = &at->grid[s];
            snprintf(p, sizeof p, "%s/s%d", ad, s), mkdirs(p);
            snprintf(p, sizeof p, "%s/s%d/path.txt", ad, s), wfile(p, at->path[s], strlen(at->path[s]));
            snprintf(p, sizeof p, "%s/s%d/xyz.f32", ad, s), wfile(p, g->xyz, 12 * (size_t)(g->rows * g->cols));
            snprintf(p, sizeof p, "%s/s%d/valid.u8", ad, s), wfile(p, g->valid, (size_t)(g->rows * g->cols));
            n = snprintf(info, sizeof info, "%lld %lld\n", (long long)g->rows, (long long)g->cols);
            snprintf(p, sizeof p, "%s/s%d/shape.txt", ad, s), wfile(p, info, (size_t)n);
        }
    }
#undef W
    printf("winding item: %s %s: scroll %d low %lld %lld %lld, %d sheets of points, %d surface sheets, %d attempts, %.2f s\n", argv[3], argv[4], it.scroll,
           (long long)it.low[0], (long long)it.low[1], (long long)it.low[2], it.num_sheets, it.M, it.nattempt, dt);
    nt_wds_item_free(&it), nt_wds_close(d), nt_wds_index_free(&ix);
    return 0;
}

/* winding shards INDEX.json [--split train|val|all] [--first N] [--pad P] [--shard S]: the volume shards (S^3, default 1024) the
   windows' cubes can reach (pad: jitter + margin, default 40), one "VOLUME c/z/y/x" per line, for scripts/windvol.sh */
static int shards_main(int argc, char **argv)
{
    nt_wds_index ix;
    if (nt_wds_index_load(argv[2], &ix)) { fprintf(stderr, "winding shards: %s\n", nt_wds_error()); return 1; }
    const char *split = "all";
    int first = -1, pad = 40, sh = 1024;
    for (int i = 3; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--split")) split = argv[i + 1];
        else if (!strcmp(argv[i], "--first")) first = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--pad")) pad = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--shard")) sh = atoi(argv[i + 1]);
    int nk = 0, cap = 0;
    int64_t (*k)[4] = nullptr;
    for (int sp = 0; sp < 2; sp++) {
        if ((sp == 0 && !strcmp(split, "val")) || (sp == 1 && !strcmp(split, "train"))) continue;
        const nt_wds_window *w = sp ? ix.val : ix.train;
        const int n = sp ? ix.nval : ix.ntrain;
        for (int i = 0; i < n && (first < 0 || i < first); i++) {
            int64_t lo[3], hi[3];   /* z y x */
            for (int a = 0; a < 3; a++) lo[a] = (w[i].low[2 - a] - pad) / sh, hi[a] = (w[i].low[2 - a] + ix.side + pad) / sh;
            for (int64_t z = lo[0] < 0 ? 0 : lo[0]; z <= hi[0]; z++)
                for (int64_t y = lo[1] < 0 ? 0 : lo[1]; y <= hi[1]; y++)
                    for (int64_t x = lo[2] < 0 ? 0 : lo[2]; x <= hi[2]; x++) {
                        int dup = 0;
                        for (int j = 0; j < nk && !dup; j++) dup = k[j][0] == w[i].scroll && k[j][1] == z && k[j][2] == y && k[j][3] == x;
                        if (dup) continue;
                        if (nk == cap) k = realloc(k, sizeof *k * (size_t)(cap = cap ? 2 * cap : 64));
                        k[nk][0] = w[i].scroll, k[nk][1] = z, k[nk][2] = y, k[nk][3] = x, nk++;
                    }
        }
    }
    for (int j = 0; j < nk; j++) printf("%s c/%lld/%lld/%lld\n", ix.scroll[k[j][0]].volume, (long long)k[j][1], (long long)k[j][2], (long long)k[j][3]);
    free(k), nt_wds_index_free(&ix);
    return 0;
}

/* ---- winding fit: fine-tuning on published segments (villa joint_train.py's loop over nt_wds) ----
   winding fit CKPT INDEX.json OUTDIR [--steps N] [--accum K] [--warmup W] [--lr-scale S] [--ema D] [--val-every N] [--val-items N]
   [--log-every N] [--ckpt-every N] [--workers N] [--seed N] [--det 0|1] [--weights model|ema] [--side S]
   --det 1: the items in the seed's order whatever the loader threads' timing (A/Bs, tests); 0 (default): the first ready, one of
   the held program's sheet count first.
   CKPT: a villa .pt (--weights picks model or ema), an nwc .nwck (a resume: the parameters, AdamW's moments and step, the EMA), or
   none. Each step: K items (accumulation, the mean of their gradients), the gradients clipped to norm 1, AdamW (the per-group
   learning rates of `train`, times warmup then cosine to 0.05: joint_train.py's), the EMA (decay D) of the trained parameters.
   Every N steps OUTDIR/last.nwck (a resume) and the validation with the EMA weights: the loss and joint_train's err_n (the mean
   |(final points - GT) . GT normal| over valid GT vertices), its median and p90, and valid_f1. At the end OUTDIR/model.pt and
   OUTDIR/ema.pt ({"model": state dict}, CKPT's other tensors along if it is a .pt).
   The loss: `train`'s, joint_train's band / normal (x 0.5) and surface decoder (x 0.5, the full one) terms; the decoder's
   per-sheet phase and embedding are the encoder's (detached) over the GT vertices at stride 4, the phase's mean where
   joint_train takes the median. Not ported: the embedding, isophase, winding-count, unlabelled, multiview, discovered-sheet and
   repulsion losses (so unlabelled and pseudo-sheet crops are off). Step remarks (NWC_REMARKS / NWC_PERFLINT): the loader's stall,
   the host's item preparation, checkpoint and validation time, the programs (and syncs) a step and the device's idle time. */
void nwc_remark_ms(const char *layer, int tier, const char *cat, double ms, const char *fix, const char *fmt, ...);

typedef struct {
    nt_wds *d;
    int64_t n;
    uint64_t seed, next;
    int q, head, cnt, stop;
    nt_wds_item *ring;
    int det;          /* deterministic order (--det): item k in slot k % q, popped in k order whatever the workers' timing */
    int64_t want;     /* (det) the next item popped */
    int64_t *rk;      /* (det) a slot's item number, -1 empty */
    char *rok;        /* (det) its item was made (0: nt_wds_get failed, skipped) */
    pthread_mutex_t mu;
    pthread_cond_t ne, nf;
    double get_s;
    int64_t got, failed;
} feed_t;
static uint64_t mix64(uint64_t z)
{
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull, z = (z ^ z >> 27) * 0x94d049bb133111ebull;
    return z ^ z >> 31;
}
static void rss_gb(double *rss, double *hwm)   /* the process's resident and peak resident memory (GB) */
{
    char l[256];
    FILE *f = fopen("/proc/self/status", "r");
    *rss = *hwm = 0;
    while (f && fgets(l, sizeof l, f))
        if (!strncmp(l, "VmRSS:", 6)) *rss = atof(l + 6) / 1048576;
        else if (!strncmp(l, "VmHWM:", 6)) *hwm = atof(l + 6) / 1048576;
    if (f) fclose(f);
}
static volatile int MEMLOG_STOP;
/* where a fit run is (a SIGSEGV says it: no debugger on the pods) */
static volatile const char *FIT_STAGE = "start";
static volatile int FIT_M = -1;
static volatile long FIT_STEP = -1;
#include <signal.h>
static void fit_segv(int sig)
{
    char b[200];
    const char *st = (const char *)FIT_STAGE;
    int n = snprintf(b, sizeof b, "winding fit: signal %d at step %ld, stage %s, item of %d sheets\n", sig, FIT_STEP, st, FIT_M);
    if (n > 0 && write(2, b, (size_t)n) < 0) n = 0;
    signal(sig, SIG_DFL);
    raise(sig);
}
static void *memlog(void *arg)   /* every minute: the process's memory and the container's (cgroup v2), for a run killed by the OOM */
{
    const double t0 = now();
    (void)arg;
    while (!MEMLOG_STOP) {
        double rss, hwm, cur = 0, mx = 0;
        rss_gb(&rss, &hwm);
        FILE *f = fopen("/sys/fs/cgroup/memory.current", "r");
        if (f) { if (fscanf(f, "%lf", &cur) != 1) cur = 0; fclose(f); }
        f = fopen("/sys/fs/cgroup/memory.max", "r");
        if (f) { if (fscanf(f, "%lf", &mx) != 1) mx = 0; fclose(f); }
        printf("[MEM %6.0f s] host RSS %.1f GB (peak %.1f), container %.1f of %.1f GB\n", now() - t0, rss, hwm, cur / 1073741824, mx / 1073741824);
        fflush(stdout);
        for (int i = 0; i < 60 && !MEMLOG_STOP; i++) sleep(1);
    }
    return nullptr;
}
static void *feed_worker(void *arg)
{
    feed_t *f = arg;
    for (;;) {
        pthread_mutex_lock(&f->mu);
        const uint64_t k = f->next++;
        const int stop = f->stop;
        pthread_mutex_unlock(&f->mu);
        if (stop) break;
        const uint64_t sd = mix64(f->seed * 0x100000001b3ull + k);
        nt_wds_item it;
        const double t = now();
        const int r = nt_wds_get(f->d, (int64_t)(sd % (uint64_t)f->n), sd, 0, &it);
        pthread_mutex_lock(&f->mu);
        f->get_s += now() - t;
        if (f->det) {   /* (its own slot, once the consumer is within q items of it) */
            while ((int64_t)k >= f->want + f->q && !f->stop) pthread_cond_wait(&f->nf, &f->mu);
            if (f->stop) { pthread_mutex_unlock(&f->mu); if (!r) nt_wds_item_free(&it); break; }
            const int j = (int)(k % (uint64_t)f->q);
            if (r) f->failed++, f->rok[j] = 0;
            else f->ring[j] = it, f->rok[j] = 1, f->got++, f->cnt++;
            f->rk[j] = (int64_t)k;
            pthread_cond_broadcast(&f->ne);
            pthread_mutex_unlock(&f->mu);
            continue;
        }
        if (r) { f->failed++, pthread_mutex_unlock(&f->mu); continue; }
        while (f->cnt == f->q && !f->stop) pthread_cond_wait(&f->nf, &f->mu);
        if (f->stop) { pthread_mutex_unlock(&f->mu), nt_wds_item_free(&it); break; }
        f->ring[(f->head + f->cnt) % f->q] = it, f->cnt++, f->got++;
        pthread_cond_signal(&f->ne);
        pthread_mutex_unlock(&f->mu);
    }
    return nullptr;
}
static void feed_pop(feed_t *f, nt_wds_item *it, int prefer_M)   /* the oldest item, one of prefer_M sheets if the ring has one */
{
    pthread_mutex_lock(&f->mu);
    if (f->det) {   /* item want, then want+1, ...: the order the seed gives, not the workers' */
        for (;;) {
            const int j = (int)(f->want % f->q);
            while (f->rk[j] != f->want) pthread_cond_wait(&f->ne, &f->mu);
            f->rk[j] = -1, f->want++;
            pthread_cond_broadcast(&f->nf);
            if (!f->rok[j]) continue;
            *it = f->ring[j], f->cnt--;
            pthread_mutex_unlock(&f->mu);
            return;
        }
    }
    while (!f->cnt) pthread_cond_wait(&f->ne, &f->mu);
    for (int i = 0; i < f->cnt; i++) {
        const int j = (f->head + i) % f->q;
        if (f->ring[j].M != prefer_M) continue;
        const nt_wds_item t = f->ring[j];
        f->ring[j] = f->ring[f->head], f->ring[f->head] = t;
        break;
    }
    *it = f->ring[f->head], f->head = (f->head + 1) % f->q, f->cnt--;
    pthread_cond_signal(&f->nf);
    pthread_mutex_unlock(&f->mu);
}

/* an item as the step's host inputs */
typedef struct {
    int64_t M;
    float *ct, *tband, *wcode, *tnorm, *an, *fr, *gtp, *gtv, *sub, *subv;
} fitem_t;
enum { SUBS = 4, NSUB = (GF + SUBS - 1) / SUBS };   /* _sample_sheet_winding_identity's stride: 13 x 13 vertices */
static void fitem_make(const nt_wds_item *it, fitem_t *x)
{
    const int64_t V = (int64_t)SIDE * SIDE * SIDE, M = it->M;
    static const float W[4] = {0, 1, 10, 0.05f};
    x->M = M;
    x->ct = malloc(4 * (size_t)V), x->tband = malloc(4 * (size_t)V), x->wcode = malloc(4 * (size_t)V), x->tnorm = malloc(12 * (size_t)V);
    for (int64_t i = 0; i < V; i++) x->ct[i] = it->ct[i], x->tband[i] = (float)it->band[i] / 255.0f, x->wcode[i] = W[it->code[i] & 3];
    for (int64_t i = 0; i < 3 * V; i++) x->tnorm[i] = (float)it->normal[i] / 127.0f;
    const int64_t m1 = M ? M : 1;
    x->an = malloc(12 * (size_t)m1), x->fr = malloc(36 * (size_t)m1), x->gtp = malloc(12 * (size_t)(m1 * GF * GF)), x->gtv = malloc(4 * (size_t)(m1 * GF * GF));
    x->sub = malloc(12 * (size_t)(m1 * NSUB * NSUB)), x->subv = malloc(4 * (size_t)(m1 * NSUB * NSUB));
    if (M) memcpy(x->an, it->anchor, 12 * (size_t)M), memcpy(x->fr, it->frame, 36 * (size_t)M), memcpy(x->gtp, it->gt_pts, 12 * (size_t)(M * GF * GF));
    for (int64_t i = 0; i < M * GF * GF; i++) x->gtv[i] = it->gt_valid[i] ? 1.0f : 0.0f;
    for (int64_t m = 0; m < M; m++)
        for (int i = 0; i < NSUB; i++)
            for (int j = 0; j < NSUB; j++) {
                const int64_t s = (m * GF + SUBS * i) * GF + SUBS * j, o = (m * NSUB + i) * NSUB + j;
                memcpy(x->sub + 3 * o, x->gtp + 3 * s, 12), x->subv[o] = x->gtv[s];
            }
}
static void fitem_free(fitem_t *x)
{
    free(x->ct), free(x->tband), free(x->wcode), free(x->tnorm), free(x->an), free(x->fr), free(x->gtp), free(x->gtv), free(x->sub), free(x->subv);
}
static void floss_free(floss_t *f)
{
    free(f->gn_f), free(f->gp_c), free(f->gv_c), free(f->gn_c), free(f->vw_f), free(f->vw_c), free(f->out_f), free(f->out_c);
    free(f->nb_p), free(f->nb_n), free(f->nb_v), free(f->has);
}

/* the step's loss (and, for the validation, the decoder's final points and validity logits) */
static nt fit_loss(const fitem_t *x, nt *bn_out, nt *sf_out, dec_t *dout, floss_t *fl)
{
    const int64_t M = x->M;
    nt x0 = fin(5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, x->ct);
    enc_t e = encode(x0);
    nt bn = band_normal_loss(&e, fin(5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, x->tband), fin(5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, x->wcode),
                             fin(5, (int64_t[]){1, 3, SIDE, SIDE, SIDE}, x->tnorm));
    nt l = nt_muls(bn, 0.5);
    *bn_out = bn, *sf_out = nullptr;
    if (!M) return l;
    /* the sheets' phase and embedding: over the valid GT vertices at stride 4, else at the anchor */
    nt an = fin(2, (int64_t[]){M, 3}, x->an), fr = fin(3, (int64_t[]){M, 3, 3}, x->fr);
    nt sp = fin(3, (int64_t[]){M, NSUB * NSUB, 3}, x->sub), sv = fin(3, (int64_t[]){M, 1, NSUB * NSUB}, x->subv);
    nt ap = rs(an, 3, M, (int64_t)1, (int64_t)3);
    nt ph = sample_vol(nt_detach(e.phase), sp, NT_PAD_BORDER), ph0 = sample_vol(nt_detach(e.phase), ap, NT_PAD_BORDER);   /* [M][1][N] */
    nt es = sample_vol(nt_detach(e.embedding), sp, NT_PAD_BORDER), es0 = sample_vol(nt_detach(e.embedding), ap, NT_PAD_BORDER);
    es = nt_div(es, nt_max(nt_sqrt(nt_sum(nt_square(es), 2, 1)), nt_const(1e-6)));
    nt cnt = nt_sum(sv, 4, 1), has = nt_gt(cnt, nt_const(0.5));   /* [M][1][1] */
    nt phi = nt_where(has, nt_div(nt_sum(nt_mul(ph, sv), 4, 1), nt_max(cnt, nt_const(1))), ph0);
    nt em = nt_sum(nt_mul(es, sv), 4, 1);   /* [M][E][1] */
    em = nt_div(em, nt_max(nt_sqrt(nt_sum(nt_square(em), 2, 1)), nt_const(1e-6)));
    nt e0 = nt_div(es0, nt_max(nt_sqrt(nt_sum(nt_square(es0), 2, 1)), nt_const(1e-6)));
    em = nt_where(has, em, e0);
    phi = rs(phi, 1, M), em = rs(em, 2, M, (int64_t)EDIM);
    dec_t d = decode(&e, an, fr, phi, em);
    *fl = floss_prep(x->gtp, x->gtv, x->fr, (int)M);
    nt sf = surface_loss_full(&e, &d, fl, x->gtp, x->gtv, M, phi, em);
    *sf_out = sf;
    if (dout) *dout = d;
    return nt_add(l, nt_muls(sf, 0.5));
}

/* the update in the current step: the gradients g (by group, the sum over `accum` items) averaged and clipped to norm 1
   (clip_grad_norm_), AdamW at lr x sc, then the EMA (of the parameters as the step reads them: with the update in the same
   program, the values before it, one step behind joint_train's) */
static void fit_update(nt_opt *opt, nt **ema, nt **g, int accum, double sc, double decay, float *gnv)
{
    nt ss = nullptr;
    for (int k = 0; k < NGROUP; k++)
        for (int j = 0; j < opt[k].n; j++) {
            nt q = nt_sum_all(nt_square(g[k][j]));
            ss = ss ? nt_add(ss, q) : q;
        }
    nt norm = nt_muls(nt_sqrt(ss), 1.0 / accum), coef = nt_muls(nt_min(nt_const(1), nt_div(nt_const(1), nt_adds(norm, 1e-6))), 1.0 / accum);
    nt_out(norm, gnv);
    for (int k = 0; k < NGROUP; k++) {
        nt *gr = malloc(sizeof(nt) * (size_t)(opt[k].n ? opt[k].n : 1));
        for (int j = 0; j < opt[k].n; j++) gr[j] = nt_mul(g[k][j], coef);
        const double lr0 = opt[k].lr;
        opt[k].lr = lr0 * sc;
        if (opt[k].n) nt_ema(opt[k].n, opt[k].p, ema[k], decay), nt_opt_step(&opt[k], gr);
        else opt[k].t++;
        opt[k].lr = lr0;
        free(gr);
    }
}

static int fit_main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: winding fit CKPT INDEX.json OUTDIR [--steps N] [--accum K] [--warmup W] [--lr-scale S] [--ema D] [--val-every N]\n"
                        "       [--val-items N] [--log-every N] [--ckpt-every N] [--workers N] [--seed N] [--det 0|1] [--weights model|ema] [--side S]\n");
        return 2;
    }
    const char *ckpt = argv[2], *ixp = argv[3], *out = argv[4], *weights = "model";
    int steps = 1000, accum = 4, warm = 200, val_every = 250, nval = 16, log_every = 10, ckpt_every = 1000, workers = 8, det = 0;
    uint64_t seed = 1;
    double lr_scale = 1, decay = 0.999;
    for (int i = 5; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) { fprintf(stderr, "winding fit: %s needs a value\n", a); return 2; }
        if (!strcmp(a, "--steps")) steps = atoi(v);
        else if (!strcmp(a, "--accum")) accum = atoi(v);
        else if (!strcmp(a, "--warmup")) warm = atoi(v);
        else if (!strcmp(a, "--lr-scale")) lr_scale = atof(v);
        else if (!strcmp(a, "--ema")) decay = atof(v);
        else if (!strcmp(a, "--val-every")) val_every = atoi(v);
        else if (!strcmp(a, "--val-items")) nval = atoi(v);
        else if (!strcmp(a, "--log-every")) log_every = atoi(v);
        else if (!strcmp(a, "--ckpt-every")) ckpt_every = atoi(v);
        else if (!strcmp(a, "--workers")) workers = atoi(v);
        else if (!strcmp(a, "--seed")) seed = strtoull(v, nullptr, 10);
        else if (!strcmp(a, "--det")) det = atoi(v);
        else if (!strcmp(a, "--weights")) weights = v;
        else if (!strcmp(a, "--side")) SIDE = atoi(v), TOK = SIDE / 8;   /* (the crops' side: the index's windows hold their corner) */
        else { fprintf(stderr, "winding fit: unknown option %s\n", a); return 2; }
        i++;
    }
    accum = accum < 1 ? 1 : accum, workers = workers < 1 ? 1 : workers;
    signal(SIGSEGV, fit_segv), signal(SIGBUS, fit_segv), signal(SIGABRT, fit_segv);
    mkdir(out, 0755);
    nt_wds_index ix;
    if (nt_wds_index_load(ixp, &ix)) { fprintf(stderr, "winding fit: %s: %s\n", ixp, nt_wds_error()); return 1; }
    nt_wds_cfg cfg;
    nt_wds_cfg_default(&cfg);
    cfg.side = SIDE;
    nt_wds *dtr = nt_wds_open(&ix, 0, &cfg), *dva = nt_wds_open(&ix, 1, &cfg);
    if (!dtr || !dva || nt_wds_len(dtr) < 1) { fprintf(stderr, "winding fit: %s: no training windows\n", ixp); return 1; }
    nval = nval > nt_wds_len(dva) ? nt_wds_len(dva) : nval;
    printf("winding fit: %d training windows, %d validation items\n", nt_wds_len(dtr), nval);

    /* the parameters (a dry build at 32^3 with one sheet: the parameters' shapes do not depend on the cube's side, and a dry
       build at the training side held its device memory into the training step: 17 GB of a 24 GB card at 144^3), the
       checkpoint, the optimisers and the EMA */
    {
        const int side = SIDE, tok = TOK;
        SIDE = 32, TOK = 4;
        float *z = calloc((size_t)(32 * 32 * 32 + 16 + EDIM), 4);
        nt_step_begin();
        enc_t e = encode(fin(5, (int64_t[]){1, 1, 32, 32, 32}, z));
        decode(&e, fin(2, (int64_t[]){1, 3}, z), fin(3, (int64_t[]){1, 3, 3}, z), fin(1, (int64_t[]){1}, z), fin(2, (int64_t[]){1, EDIM}, z));
        nt_step_end();
        free(z);
        SIDE = side, TOK = tok;
    }
    nwc_jit_reset();   /* (each program keeps its device arena: at 192^3 one training step's fills the card) */
    const size_t cl = strlen(ckpt);
    const int nwck = cl > 5 && !strcmp(ckpt + cl - 5, ".nwck");
    nt_opt opt[NGROUP];
    nt *acc[NGROUP], *ema[NGROUP];
    int ntr = 0;
    for (int g = 0; g < NGROUP; g++) {
        nt ps[1024];
        int n = 0;
        for (int i = 0; i < NPS; i++)
            if ((int)PS[i].g == g && trainable(PS[i].name)) ps[n++] = PS[i].p;
        nt_opt_init(&opt[g], NT_ADAMW, n, ps);
        opt[g].lr = GROUP_LR[g] * lr_scale, opt[g].wd = 1e-4;
        acc[g] = malloc(sizeof(nt) * (size_t)(n ? n : 1)), ema[g] = malloc(sizeof(nt) * (size_t)(n ? n : 1));
        for (int j = 0; j < n; j++) {
            char nm[300];
            for (int i = 0; i < NPS; i++)
                if (PS[i].p == ps[j]) snprintf(nm, sizeof nm, "fit.acc.%s", PS[i].name);
            int64_t shp[8];
            for (int a = 0; a < nt_rank(ps[j]); a++) shp[a] = nt_dim(ps[j], a);
            acc[g][j] = nt_state(nm, nt_rank(ps[j]), shp);
            memcpy(nm + 4, "ema", 3);   /* fit.ema.<name> */
            ema[g][j] = nt_state(nm, nt_rank(ps[j]), shp);
        }
        ntr += n;
    }
    const double tl = now();
    int nl = 0;
    if (nwck) nl = nt_load_opt(ckpt, &opt[0]) ? -1 : 1;
    else if (strcmp(ckpt, "none")) {
        nl = nt_load_pt(ckpt, weights, nullptr);
        if (nl > 0 && !strcmp(weights, "ema")) nt_load_pt(ckpt, "model", nullptr), nt_load_pt(ckpt, "ema", nullptr);
    }
    if (nl < 0) { fprintf(stderr, "winding fit: cannot load %s\n", ckpt); return 1; }
    int64_t step0 = 0;
    if (nwck) {
        for (int g = 0; g < NGROUP; g++) opt[g].lr = GROUP_LR[g] * lr_scale, opt[g].t = opt[0].t;
        step0 = opt[0].t;
    }
    size_t maxn = 0;
    for (int g = 0; g < NGROUP; g++)
        for (int j = 0; j < opt[g].n; j++) maxn = (size_t)nt_numel(opt[g].p[j]) > maxn ? (size_t)nt_numel(opt[g].p[j]) : maxn;
    float *hb = malloc(4 * maxn);
    if (!nwck)   /* the EMA starts at the loaded weights */
        for (int g = 0; g < NGROUP; g++)
            for (int j = 0; j < opt[g].n; j++) nt_param_get(opt[g].p[j], hb), nt_param_set(ema[g][j], hb);
    printf("winding fit: %s[%s] in %.1f s, %d trained tensors%s\n", ckpt, nwck ? "nwck" : weights, now() - tl, ntr,
           nwck ? "" : ", EMA from it");
    if (nwck) printf("winding fit: resumed at step %lld\n", (long long)step0);

    /* the validation items (fixed: the val split has no randomness) */
    fitem_t *vx = calloc((size_t)(nval ? nval : 1), sizeof *vx);
    for (int i = 0; i < nval; i++) {
        nt_wds_item it;
        if (nt_wds_get(dva, i, seed, 0, &it)) { vx[i].ct = nullptr; continue; }
        fitem_make(&it, &vx[i]);
        nt_wds_item_free(&it);
    }

    int *vord = malloc(sizeof(int) * (size_t)(nval + 1));   /* the validation items by sheet count (fewer program switches) */
    for (int i = 0; i < nval; i++) vord[i] = i;
    for (int a = 1; a < nval; a++)
        for (int b = a; b > 0 && (vx[vord[b - 1]].ct ? vx[vord[b - 1]].M : -1) > (vx[vord[b]].ct ? vx[vord[b]].M : -1); b--) {
            const int t = vord[b];
            vord[b] = vord[b - 1], vord[b - 1] = t;
        }
    feed_t fd = {.d = dtr, .n = nt_wds_len(dtr), .seed = seed * 1000003u + (uint64_t)step0, .q = 2 * accum + workers};
    fd.ring = calloc((size_t)fd.q, sizeof *fd.ring);
    fd.det = det, fd.rk = malloc(sizeof(int64_t) * (size_t)fd.q), fd.rok = calloc((size_t)fd.q, 1);
    for (int i = 0; i < fd.q; i++) fd.rk[i] = -1;
    pthread_mutex_init(&fd.mu, nullptr), pthread_cond_init(&fd.ne, nullptr), pthread_cond_init(&fd.nf, nullptr);
    pthread_t *th = malloc(sizeof *th * (size_t)workers), mth;
    pthread_create(&mth, nullptr, memlog, nullptr);
    for (int w = 0; w < workers; w++) pthread_create(&th[w], nullptr, feed_worker, &fd);

    const int64_t sched = steps > 1 ? steps : 1, warmup = warm < (sched / 4 > 1 ? sched / 4 : 1) ? warm : (sched / 4 > 1 ? sched / 4 : 1);
    double t_stall = 0, t_prep = 0, t_prog = 0, t_ckpt = 0, t_val = 0, t_wall0 = now(), t_log = now();
    int64_t nprog = 0, nst = 0, crops = 0, nreplan = 0, nsw = 0, nsame = 0, nnew = 0;
    double t_sw = 0, t_same = 0, t_new = 0;   /* (t_new, nnew: the switches to a sheet count not seen before) */
    unsigned char seenM[1024] = {0};   /* the programs' time on a step that switched sheet count (replan, reload) and on one that did not */

    int curM = -2;   /* the sheet count of the last item (a program a count) */
    const int fit_reset = getenv("NWC_FIT_RESET") && !strcmp(getenv("NWC_FIT_RESET"), "1");
    double sl = 0, sbn = 0, ssf = 0;
    int nsl = 0, nsf = 0;
    char path[1200];
    /* accum 1: each step launched with nt_step_end_async (the next item's host work and graph build while the GPU runs it), its
       values landing at the next step's end, or at nt_sync before a log line, a checkpoint or a validation. NWC_FIT_SYNC=1: waited */
    const int fasync = accum == 1 && !(getenv("NWC_FIT_SYNC") && !strcmp(getenv("NWC_FIT_SYNC"), "1"));
    struct { float lv, bv, sv, gnv; int sf, on; } pd[2] = {0};
    int pc = 0;
    float gnv_last = 0;
#define FIT_TAKE(q) do { if ((q).on) { sl += (q).lv, sbn += (q).bv, nsl++; if ((q).sf) ssf += (q).sv, nsf++; gnv_last = (q).gnv, (q).on = 0; } } while (0)
#define FIT_SYNC() do { if (fasync) { nt_sync(); FIT_TAKE(pd[pc ^ 1]); FIT_TAKE(pd[pc]); } } while (0)
    for (int64_t step = step0 + 1; step <= steps; step++) {
        const int64_t gs = step - 1;
        const double sc = gs < warmup ? (double)(gs + 1) / (double)warmup
                                      : 0.05 + 0.95 * 0.5 * (1 + cos(M_PI * fmin(1.0, (double)(gs - warmup) / (double)(sched - warmup > 1 ? sched - warmup : 1))));
        float gnv = 0;
        for (int k = 0; k < accum; k++) {
            double t = now();
            nt_wds_item it;
            feed_pop(&fd, &it, curM);
            t_stall += now() - t, t = now();
            const int sw = it.M != curM, fresh = it.M >= 0 && it.M < 1024 && !seenM[it.M];
            if (fresh) seenM[it.M] = 1;
            if (sw) {   /* (the programs of every sheet count are kept, their arena the shared one; NWC_FIT_RESET=1: dropped at each switch) */
                if (curM != -2 && fit_reset) nwc_jit_reset();
                if (curM != -2) nreplan++;
                curM = it.M;
            }
            fitem_t x;
            fitem_make(&it, &x);
            nt_wds_item_free(&it);
            t_prep += now() - t, t = now();
            pd[pc].lv = pd[pc].bv = pd[pc].sv = pd[pc].gnv = 0, pd[pc].sf = x.M != 0, pd[pc].on = 1;
            floss_t fl = {0};
            FIT_STEP = step, FIT_M = (int)x.M, FIT_STAGE = "building the step";
            nt_step_begin();
            nt bn, sf;
            nt l = fit_loss(&x, &bn, &sf, nullptr, &fl);
            nt_out(l, &pd[pc].lv), nt_out(bn, &pd[pc].bv);
            if (sf) nt_out(sf, &pd[pc].sv);
            nt *pall = malloc(sizeof(nt) * (size_t)ntr), *gall = malloc(sizeof(nt) * (size_t)ntr);
            for (int g = 0, o = 0; g < NGROUP; g++) memcpy(pall + o, opt[g].p, sizeof(nt) * (size_t)opt[g].n), o += opt[g].n;
            nt_grad(l, ntr, pall, gall);
            if (accum == 1) {   /* one program a step: the update with the gradients (no second arena held beside the step's) */
                nt *gg[NGROUP];
                for (int g = 0, o = 0; g < NGROUP; g++) gg[g] = gall + o, o += opt[g].n;
                fit_update(opt, ema, gg, 1, sc, decay, &pd[pc].gnv);
            } else
                for (int g = 0, o = 0; g < NGROUP; g++)
                    for (int j = 0; j < opt[g].n; j++, o++) nt_assign(acc[g][j], k ? nt_add(acc[g][j], gall[o]) : gall[o]);
            FIT_STAGE = "compiling and running the step (nt_step_end)";
            if (fasync) {
                nt_step_end_async();
                FIT_TAKE(pd[pc ^ 1]);   /* (the step before's values, landed at this one's end) */
                pc ^= 1;
            } else {
                nt_step_end();
                FIT_TAKE(pd[pc]);
            }
            FIT_STAGE = "after the step";
            free(pall), free(gall), fitem_free(&x);
            if (fl.gn_f) floss_free(&fl);
            const double dtp = now() - t;
            t_prog += dtp, nprog++, crops++;
            if (fresh) t_new += dtp, nnew++;
            else if (sw) t_sw += dtp, nsw++;
            else t_same += dtp, nsame++;
        }
        /* the update (accum > 1: its own program over the summed gradients) */
        double t = now();
        if (accum > 1) {
            nt_step_begin();
            fit_update(opt, ema, acc, accum, sc, decay, &gnv);
            nt_step_end();
            nprog++;
            gnv_last = gnv;
        }
        const int last = step == steps, dock = step % ckpt_every == 0 || step % val_every == 0 || last;
        if (step % log_every == 0 || dock) FIT_SYNC();
        t_prog += now() - t, nst++;
        if (step % log_every == 0 || step == steps) {
            const double dt = now() - t_log;
            double rss, hwm;
            rss_gb(&rss, &hwm);
            printf("[IT %6lld] loss=%.4f band_normal=%.4f surface=%.4f (%d of %d crops with sheets) |g|=%.3f lr x%.3f | %.2f crops/s, loader stall %.0f %%, "
                   "host RSS %.1f GB (peak %.1f)\n", (long long)step, sl / nsl, sbn / nsl, nsf ? ssf / nsf : 0.0, nsf, nsl, gnv_last, sc, crops / dt,
                   100 * t_stall / fmax(now() - t_wall0, 1e-9), rss, hwm);
            fflush(stdout);
            sl = sbn = ssf = 0, nsl = nsf = 0, crops = 0, t_log = now();
        }
        if (dock) {   /* the resume point first, as joint_train (nothing lost to a failed validation) */
            t = now();
            snprintf(path, sizeof path, "%s/last.nwck", out);
            if (nt_save_opt(path, &opt[0])) fprintf(stderr, "winding fit: cannot save %s\n", path);
            t_ckpt += now() - t;
        }
        if (nval && (step % val_every == 0 || last)) {   /* with the EMA weights */
            t = now();
            if (fit_reset) nwc_jit_reset();
            nreplan++;
            int vM = -2;
            float **keep = malloc(sizeof(float *) * (size_t)ntr);
            for (int g = 0, o = 0; g < NGROUP; g++)
                for (int j = 0; j < opt[g].n; j++, o++) {
                    keep[o] = malloc(4 * (size_t)nt_numel(opt[g].p[j]));
                    nt_param_get(opt[g].p[j], keep[o]), nt_param_get(ema[g][j], hb), nt_param_set(opt[g].p[j], hb);
                }
            double vl = 0, vb = 0, vs = 0, ens = 0, tp = 0, fp = 0, fn = 0;
            int nv = 0, nvs = 0;
            int64_t nerr = 0, cap = 0;
            float *errs = nullptr;
            for (int ii = 0; ii < nval; ii++) {
                const int i = vord[ii];
                if (!vx[i].ct) continue;
                const int64_t M = vx[i].M, nf = M * GF * GF;
                if (M != vM) {
                    if (vM != -2 && fit_reset) nwc_jit_reset();
                    if (vM != -2) nreplan++;
                    vM = (int)M;
                }
                float lv = 0, bv = 0, sv = 0, *pp = malloc(12 * (size_t)(nf ? nf : 1)), *pv = malloc(4 * (size_t)(nf ? nf : 1));
                floss_t fl = {0};
                dec_t d;
                FIT_M = (int)M, FIT_STAGE = "validation";
                nt_step_begin();
                nt bn, sf;
                nt l = fit_loss(&vx[i], &bn, &sf, &d, &fl);
                nt_out(l, &lv), nt_out(bn, &bv);
                if (sf) nt_out(sf, &sv), nt_out(d.pts[NREF - 1], pp), nt_out(d.valid[NREF - 1], pv);
                nt_step_end();
                nprog++;
                vl += lv, vb += bv, nv++;
                if (M) {
                    vs += sv, nvs++;
                    float *gn = malloc(12 * (size_t)nf);
                    gt_normals(vx[i].gtp, vx[i].gtv, vx[i].fr, (int)M, GF, gn);
                    for (int64_t q = 0; q < nf; q++) {
                        const int g = vx[i].gtv[q] > 0.5f, p = pv[q] > 0;
                        tp += p && g, fp += p && !g, fn += !p && g;
                        if (!g) continue;
                        double e = 0;
                        for (int a = 0; a < 3; a++) e += (double)(pp[3 * q + a] - vx[i].gtp[3 * q + a]) * gn[3 * q + a];
                        if (nerr == cap) cap = cap ? 2 * cap : 4096, errs = realloc(errs, 4 * (size_t)cap);
                        errs[nerr++] = (float)fabs(e), ens += fabs(e);
                    }
                    free(gn);
                }
                if (fl.gn_f) floss_free(&fl);
                free(pp), free(pv);
            }
            for (int g = 0, o = 0; g < NGROUP; g++)
                for (int j = 0; j < opt[g].n; j++, o++) nt_param_set(opt[g].p[j], keep[o]), free(keep[o]);
            free(keep);
            double p50 = 0, p90 = 0;
            if (nerr) {
                for (int64_t a = 1; a < nerr; a++)   /* (insertion sort of a few 10^4) */
                    for (int64_t b = a; b > 0 && errs[b - 1] > errs[b]; b--) { const float tmp = errs[b]; errs[b] = errs[b - 1], errs[b - 1] = tmp; }
                p50 = errs[(nerr - 1) / 2], p90 = errs[(int64_t)floor(0.9 * (double)(nerr - 1))];
            }
            free(errs);
            if (fit_reset) nwc_jit_reset(), curM = -2;
            nreplan++;
            t_val += now() - t;
            printf("[VAL %6lld] ema: loss=%.4f band_normal=%.4f surface=%.4f err_n=%.3f p50=%.3f p90=%.3f f1=%.3f (%d items, %d with sheets, %lld vertices) %.1f s\n",
                   (long long)step, vl / fmax(nv, 1), vb / fmax(nv, 1), vs / fmax(nvs, 1), nerr ? ens / (double)nerr : 0.0, p50, p90,
                   2 * tp / fmax(2 * tp + fp + fn, 1), nv, nvs, (long long)nerr, now() - t);
            fflush(stdout);
        }
    }
    pthread_mutex_lock(&fd.mu);
    fd.stop = 1;
    pthread_cond_broadcast(&fd.nf);
    pthread_mutex_unlock(&fd.mu);
    for (int w = 0; w < workers; w++) pthread_join(th[w], nullptr);
    MEMLOG_STOP = 1;
    pthread_join(mth, nullptr);
    if (det)
        for (int i = 0; i < fd.q; i++) {
            if (fd.rk[i] >= 0 && fd.rok[i]) nt_wds_item_free(&fd.ring[i]);
        }
    else
        for (int i = 0; i < fd.cnt; i++) nt_wds_item_free(&fd.ring[(fd.head + i) % fd.q]);
    free(fd.rk), free(fd.rok);
    const double wall = now() - t_wall0;
    const char *base = nwck || !strcmp(ckpt, "none") ? nullptr : ckpt;
    double t = now();
    snprintf(path, sizeof path, "%s/model.pt", out);
    int bad = nt_save_pt(path, "model", base);
    for (int g = 0; g < NGROUP; g++)   /* ema.pt: the EMA as the model's weights */
        for (int j = 0; j < opt[g].n; j++) nt_param_get(ema[g][j], hb), nt_param_set(opt[g].p[j], hb);
    snprintf(path, sizeof path, "%s/ema.pt", out);
    bad |= nt_save_pt(path, "model", base);
    t_ckpt += now() - t;
    printf("winding fit: %s/model.pt, %s/ema.pt%s\n", out, out, bad ? " NOT WRITTEN" : "");
    if (nst) {   /* the step's remarks: does the dataset path starve the device? */
        const double n = (double)nst, step_ms = 1e3 * wall / n, dev_ms = 1e3 * t_prog / n;
        printf("winding fit: %lld steps, %.0f ms a step: programs %.0f ms (%.1f a step, each a sync), loader stall %.0f ms, item prep %.0f ms, "
               "checkpoints %.0f ms, validation %.0f ms; loader: %lld items, %lld windows rejected, %.0f ms an item on one worker\n",
               (long long)nst, step_ms, dev_ms, (double)nprog / n, 1e3 * t_stall / n, 1e3 * t_prep / n, 1e3 * t_ckpt / n, 1e3 * t_val / n,
               (long long)fd.got, (long long)fd.failed, 1e3 * fd.get_s / fmax((double)(fd.got + fd.failed), 1));
        printf("winding fit: %lld program switches; a step's programs: %.0f ms at a sheet count's first item (%lld), %.0f ms switching back to "
               "one seen before (%lld), %.0f ms on the held program (%lld)\n", (long long)nreplan, nnew ? 1e3 * t_new / (double)nnew : 0.0,
               (long long)nnew, nsw ? 1e3 * t_sw / (double)nsw : 0.0, (long long)nsw, nsame ? 1e3 * t_same / (double)nsame : 0.0, (long long)nsame);
        nwc_remark_ms("run", 2, "fit-loader-stall", 1e3 * t_stall / n, "more --workers (each item ~2-4 s on one core), or a faster nt_wds_get",
                      "winding fit: %.1f ms a step waiting for the loader's items (%d workers, %.0f ms an item)", 1e3 * t_stall / n, workers,
                      1e3 * fd.get_s / fmax((double)(fd.got + fd.failed), 1));
        nwc_remark_ms("run", 2, "fit-item-prep", 1e3 * t_prep / n, "convert items in the loader's threads",
                      "winding fit: %.1f ms a step making the step's inputs from the items on the main thread", 1e3 * t_prep / n);
        nwc_remark_ms("run", 2, "fit-ckpt-io", 1e3 * t_ckpt / n, "a larger --ckpt-every / --val-every",
                      "winding fit: %.1f ms a step writing checkpoints and exports", 1e3 * t_ckpt / n);
        nwc_remark_ms("run", 2, "fit-validation", 1e3 * t_val / n, "a larger --val-every or fewer --val-items",
                      "winding fit: %.1f ms a step validating (EMA swap, %d items)", 1e3 * t_val / n, nval);
        nwc_remark_ms("run", 2, "fit-replan", 0, "one program for every sheet count (sheets padded and masked), or several arenas in one budget",
                      "winding fit: %lld program switches in %lld steps (a program a sheet count; each switch replans and reloads the step)",
                      (long long)nreplan, (long long)nst);
        nwc_remark_ms("run", 2, "fit-syncs", 0, "one program a step (the accumulation, AdamW and the EMA together)",
                      "winding fit: %.1f programs a step (%d accumulated items, AdamW, the EMA), each ending in a host sync", (double)nprog / n, accum);
        nwc_remark_ms("run", 2, "fit-device-idle", step_ms - dev_ms - 1e3 * (t_val + t_ckpt) / n, "prefetch deeper; overlap the host's work with the programs",
                      "winding fit: %.1f ms a step outside the programs (the device idle): %.0f %% of the step", step_ms - dev_ms - 1e3 * (t_val + t_ckpt) / n,
                      100 * (step_ms - dev_ms - 1e3 * (t_val + t_ckpt) / n) / step_ms);
    }
    return bad ? 1 : 0;
}

/* winding subset INDEX.json OUT.json [--shards K] [--val N] [--pad P] [--shard S]: the training windows whose cube (side, plus
   P voxels of jitter and margin each way) lies inside one S^3 shard, of the K shards with the most of them, and the first N
   validation windows: a fine-tune on few fetched shards (scripts/windvol.sh OUT.json) */
static int subset_main(int argc, char **argv)
{
    if (argc < 4) return 2;
    int K = 8, N = 16;
    int64_t pad = 34, S = 1024;
    for (int i = 4; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--shards")) K = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--val")) N = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--pad")) pad = atoll(argv[i + 1]);
        else if (!strcmp(argv[i], "--shard")) S = atoll(argv[i + 1]);
        else { fprintf(stderr, "winding subset: unknown option %s\n", argv[i]); return 2; }
    nt_wds_index ix;
    if (nt_wds_index_load(argv[2], &ix)) { fprintf(stderr, "winding subset: %s: %s\n", argv[2], nt_wds_error()); return 1; }
    typedef struct { int64_t key[4], n; } shard_t;
    shard_t *sh = calloc((size_t)ix.ntrain + 1, sizeof *sh);
    int64_t *wk = malloc(sizeof(int64_t) * 4 * ((size_t)ix.ntrain + 1));
    int ns = 0;
    for (int w = 0; w < ix.ntrain; w++) {
        const nt_wds_window *t = &ix.train[w];
        int in = 1;
        int64_t k[4] = {t->scroll, 0, 0, 0};
        for (int a = 0; a < 3; a++) {
            const int64_t lo = t->low[a] - pad, hi = t->low[a] + ix.side + pad;
            k[1 + a] = lo < 0 ? -1 : lo / S;
            in &= lo >= 0 && lo / S == hi / S;
        }
        memcpy(wk + 4 * w, k, sizeof k);
        if (!in) { wk[4 * w] = -1; continue; }
        int s = 0;
        while (s < ns && memcmp(sh[s].key, k, sizeof k)) s++;
        if (s == ns) memcpy(sh[ns++].key, k, sizeof k);
        sh[s].n++;
    }
    for (int a = 1; a < ns; a++)   /* by count, most first (stable) */
        for (int b = a; b > 0 && sh[b - 1].n < sh[b].n; b--) { const shard_t t = sh[b]; sh[b] = sh[b - 1], sh[b - 1] = t; }
    K = K < ns ? K : ns;
    int nt_ = 0;
    for (int w = 0; w < ix.ntrain; w++) {
        int keep = 0;
        for (int s = 0; s < K && !keep; s++) keep = wk[4 * w] >= 0 && !memcmp(sh[s].key, wk + 4 * w, sizeof sh[s].key);
        if (keep) ix.train[nt_++] = ix.train[w];
    }
    printf("winding subset: %d of %d training windows in %d shards (of %d holding whole windows), %d validation windows\n", nt_,
           ix.ntrain, K, ns, N < ix.nval ? N : ix.nval);
    ix.ntrain = nt_, ix.nval = N < ix.nval ? N : ix.nval;
    const int r = nt_wds_index_save(argv[3], &ix);
    free(sh), free(wk);
    if (r) fprintf(stderr, "winding subset: cannot write %s\n", argv[3]);
    return r ? 1 : 0;
}

/* winding crop ZARR Z Y X D H W OUT.u8: a region of a volume as raw u8 (for scripts/wds_parity.py) */
static int crop_main(int argc, char **argv)
{
    if (argc < 10) return 2;
    int64_t c[6];
    for (int i = 0; i < 6; i++) c[i] = atoll(argv[3 + i]);
    nt_arr *a = nt_arr_open(argv[2]);
    uint8_t *b = malloc((size_t)(c[3] * c[4] * c[5]));
    if (!a || nt_arr_read(a, c, NT_D_U8, b)) { fprintf(stderr, "winding crop: %s\n", nt_data_error()); return 1; }
    FILE *f = fopen(argv[9], "wb");
    const int ok = f && fwrite(b, 1, (size_t)(c[3] * c[4] * c[5]), f) == (size_t)(c[3] * c[4] * c[5]);
    if (f) fclose(f);
    free(b), nt_arr_close(a);
    return ok ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc >= 3 && !strcmp(argv[1], "volume")) return volume_main(argc, argv);
    if (argc >= 3 && !strcmp(argv[1], "crop")) return crop_main(argc, argv);
    if (argc >= 3 && !strcmp(argv[1], "fit")) return fit_main(argc, argv);
    if (argc >= 3 && !strcmp(argv[1], "subset")) return subset_main(argc, argv);
    if (argc >= 3 && !strcmp(argv[1], "shards")) return shards_main(argc, argv);
    if (argc >= 3 && !strcmp(argv[1], "item")) return item_main(argc, argv);
    if (argc >= 3 && (!strcmp(argv[1], "index") || !strcmp(argv[1], "dumpsurf"))) return data_main(argc, argv);
    if (argc < 3) {
        fprintf(stderr, "usage: winding infer|train CKPT.pt [--ref DIR] [--zarr PATH --zyx Z Y X] [--weights model|ema] [--steps N] [--out DIR] [--bench N] [--save F.nwck] [--export F.pt]\n");
        return 2;
    }
    nt_prec_net("winding");   /* (its precision table lines: one orphaned by a graph change is reported) */
    const int train = !strcmp(argv[1], "train");
    const char *ckpt = argv[2], *ref = nullptr, *zarr = nullptr, *out = nullptr, *weights = "model", *save = nullptr, *exportp = nullptr, *ebase = nullptr;
    int64_t zyx[3] = {0, 0, 0};
    int steps = 1, bench = 0, disc = -1, full_loss = 0;
    double lr_scale = 1;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--ref") && i + 1 < argc) ref = argv[++i];
        else if (!strcmp(argv[i], "--zarr") && i + 1 < argc) zarr = argv[++i];
        else if (!strcmp(argv[i], "--zyx") && i + 3 < argc) for (int a = 0; a < 3; a++) zyx[a] = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--save") && i + 1 < argc) save = argv[++i];   /* (train: an nwc checkpoint, tagged with its precision) */
        else if (!strcmp(argv[i], "--export") && i + 1 < argc) exportp = argv[++i];   /* (a PyTorch .pt: {"model": state dict}) */
        else if (!strcmp(argv[i], "--export-base") && i + 1 < argc) ebase = argv[++i];
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--side") && i + 1 < argc) SIDE = atoi(argv[++i]), TOK = SIDE / 8;
        else if (!strcmp(argv[i], "--full-loss")) full_loss = 1;
        else if (!strcmp(argv[i], "--discover") && i + 1 < argc) disc = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lr-scale") && i + 1 < argc) lr_scale = atof(argv[++i]);
        else { fprintf(stderr, "winding: unknown option %s\n", argv[i]); return 2; }
    }
    const int64_t V = (int64_t)SIDE * SIDE * SIDE;
    float *ct = malloc(sizeof(float) * (size_t)V);
    if (zarr) {
        nt_arr *a = nt_arr_open(zarr);
        if (!a || nt_arr_read(a, (int64_t[]){zyx[0], zyx[1], zyx[2], SIDE, SIDE, SIDE}, NT_D_F32, ct)) {
            fprintf(stderr, "winding: %s: %s\n", zarr, nt_data_error());
            return 1;
        }
        nt_arr_close(a);
        if (out) {   /* (OUT/ct.u8: the cube for a reference, ref_winding.py --ct) */
            char p[1024];
            snprintf(p, sizeof p, "%s/ct.u8", out);
            FILE *f = fopen(p, "wb");
            uint8_t *u = malloc((size_t)V);
            for (int64_t i = 0; i < V; i++) u[i] = (uint8_t)(ct[i] < 0 ? 0 : ct[i] > 255 ? 255 : ct[i]);
            if (f) fwrite(u, 1, (size_t)V, f), fclose(f);
            free(u);
        }
    } else if (ref) {
        char p[1024];
        snprintf(p, sizeof p, "%s/ct.u8", ref);
        FILE *f = fopen(p, "rb");
        uint8_t *u = malloc((size_t)V);
        if (!f || fread(u, 1, (size_t)V, f) != (size_t)V) { fprintf(stderr, "winding: cannot read %s\n", p); return 1; }
        fclose(f);
        for (int64_t i = 0; i < V; i++) ct[i] = u[i];
        free(u);
    } else {
        for (int64_t i = 0; i < V; i++) ct[i] = (float)(128 + 60 * sin(0.21 * (double)(i % SIDE) + 0.05 * (double)(i / (SIDE * SIDE))));   /* sheets */
    }
    /* sheets: from the reference's discovery, else one sheet through the centre facing x */
    int64_t M = 1;
    float *sh = nullptr;
    if (ref && fsize(ref, "sheets.f32") > 0) {
        M = fsize(ref, "sheets.f32") / (45 * 4);
        sh = readf(ref, "sheets.f32", M * 45);
    } else {
        sh = calloc(45, sizeof(float));
        sh[0] = sh[1] = sh[2] = SIDE / 2.0f;
        sh[3 + 1] = 1, sh[3 + 3 + 0] = -1, sh[3 + 6 + 2] = 1;   /* t_u = y, t_v = -z, n = x */
        for (int c = 0; c < EDIM; c++) sh[13 + c] = 1.0f / sqrtf(EDIM);
    }
    float *an = malloc(sizeof(float) * 3 * M), *fr = malloc(sizeof(float) * 9 * M), *ph = malloc(sizeof(float) * M), *em = malloc(sizeof(float) * EDIM * M);
    for (int64_t m = 0; m < M; m++) {
        memcpy(an + 3 * m, sh + 45 * m, 12), memcpy(fr + 9 * m, sh + 45 * m + 3, 36);
        ph[m] = sh[45 * m + 12], memcpy(em + EDIM * m, sh + 45 * m + 13, 4 * EDIM);
    }
    printf("winding: %s, %lld sheet%s, %s\n", train ? "train" : "infer", (long long)M, M > 1 ? "s" : "", ref ? ref : zarr ? zarr : "synthetic cube");

    /* the parameters: a dry build of the graph, then the checkpoint by name */
    nt_step_begin();
    {
        nt x = fin(5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, ct);
        enc_t e = encode(x);
        decode(&e, fin(2, (int64_t[]){M, 3}, an), fin(3, (int64_t[]){M, 3, 3}, fr), fin(1, (int64_t[]){M}, ph), fin(2, (int64_t[]){M, EDIM}, em));
    }
    nt_step_end();
    int64_t np = 0;
    for (int i = 0; i < NPS; i++) np += nt_numel(PS[i].p);
    printf("winding: %d tensors, %.1fM parameters\n", NPS, (double)np / 1e6);
    const double t0 = now();
    const size_t cl = strlen(ckpt);
    const int nwck = cl > 5 && !strcmp(ckpt + cl - 5, ".nwck");   /* (nwc's own checkpoint: a --save, its precision tagged) */
    const int nl = nwck ? (nt_load(ckpt) ? -1 : 1) : strcmp(ckpt, "none") ? nt_load_pt(ckpt, weights, nullptr) : 0;   /* none: the initialisation */
    if (nl < 0) { fprintf(stderr, "winding: cannot load %s\n", ckpt); return 1; }
    if (nl > 0 && !nwck && !strcmp(weights, "ema")) nt_load_pt(ckpt, "model", nullptr), nt_load_pt(ckpt, "ema", nullptr);   /* ema over model (buffers / frozen) */
    printf("winding: %s[%s]: %d tensors in %.1f s\n", ckpt, weights, nl, now() - t0);
    if (disc >= 0) {   /* the sheets from this cube's own encoding (infer_cube_all_windings' first pass) */
        float *eb = malloc(4 * (size_t)V), *en = malloc(12 * (size_t)V), *ee = malloc(4 * EDIM * (size_t)V), *ep = malloc(4 * (size_t)V);
        const double td = now();
        nt_step_begin();
        enc_t e = encode(fin(5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, ct));
        nt_out(e.band, eb), nt_out(e.normal, en), nt_out(e.embedding, ee), nt_out(e.phase, ep);
        nt_step_end();
        const double th = now();
        float *ds = nullptr;
        const int nd = discover(eb, en, ee, ep, SIDE, disc, &ds);
        printf("winding: discovered %d sheet%s (encode %.1f s, clustering %.2f s)\n", nd, nd == 1 ? "" : "s", th - td, now() - th);
        if (ref && sh && M > 0) {   /* against the reference's (discovered from torch's encoding) */
            for (int i = 0; i < nd; i++) {
                int best = 0;
                double bd = 1e30;
                for (int j = 0; j < M; j++) {
                    double d = 0;
                    for (int c = 0; c < 3; c++) d += (ds[45 * i + c] - sh[45 * j + c]) * (ds[45 * i + c] - sh[45 * j + c]);
                    if (d < bd) bd = d, best = j;
                }
                double ec = 0, nc = 0;
                for (int c = 0; c < EDIM; c++) ec += (double)ds[45 * i + 13 + c] * sh[45 * best + 13 + c];
                for (int c = 0; c < 3; c++) nc += (double)ds[45 * i + 9 + c] * sh[45 * best + 9 + c];
                printf("  sheet %d: anchor %.0f %.0f %.0f, phi %.4f; reference %d at %.2f voxels, phi %+.2e, normal cos %.6f, embedding cos %.6f\n", i,
                       ds[45 * i], ds[45 * i + 1], ds[45 * i + 2], ds[45 * i + 12], best, sqrt(bd), ds[45 * i + 12] - sh[45 * best + 12], nc, ec);
            }
        }
        if (nd > 0) {
            free(sh), free(an), free(fr), free(ph), free(em);
            sh = ds, M = nd;
            an = malloc(sizeof(float) * 3 * M), fr = malloc(sizeof(float) * 9 * M), ph = malloc(sizeof(float) * M), em = malloc(sizeof(float) * EDIM * M);
            for (int64_t m = 0; m < M; m++) {
                memcpy(an + 3 * m, sh + 45 * m, 12), memcpy(fr + 9 * m, sh + 45 * m + 3, 36);
                ph[m] = sh[45 * m + 12], memcpy(em + EDIM * m, sh + 45 * m + 13, 4 * EDIM);
            }
            writef(out, "sheets.f32", sh, 45 * M);
        }
        free(eb), free(en), free(ee), free(ep);
        nwc_jit_reset();   /* (the encode-only program and its arena dropped: the step's own plans for the whole GPU) */
    }

    /* training targets (ref_winding.py --train), else made from the inputs */
    float *tband = nullptr, *wcode = nullptr, *tnorm = nullptr, *gtp = nullptr, *gtv = nullptr;
    if (train) {
        if (ref) tband = readf(ref, "t_band.f32", V), wcode = readf(ref, "t_w.f32", V), tnorm = readf(ref, "t_normal.f32", 3 * V),
                 gtp = readf(ref, "t_pts.f32", M * GF * GF * 3), gtv = readf(ref, "t_valid.f32", M * GF * GF);
        if (!tband || !wcode || !tnorm || !gtp || !gtv) {
            tband = calloc((size_t)V, 4), wcode = malloc(4 * (size_t)V), tnorm = calloc(3 * (size_t)V, 4);
            gtp = malloc(sizeof(float) * (size_t)(M * GF * GF * 3)), gtv = malloc(sizeof(float) * (size_t)(M * GF * GF));
            for (int64_t i = 0; i < V; i++) tband[i] = ct[i] > 140 ? 1.0f : 0.0f, wcode[i] = 1, tnorm[2 * V + i] = 1;
            for (int64_t m = 0; m < M; m++)
                for (int i = 0; i < GF; i++)
                    for (int j = 0; j < GF; j++) {
                        float *p = gtp + ((m * GF + i) * GF + j) * 3;
                        for (int a = 0; a < 3; a++) p[a] = an[3 * m + a] + (float)(5 * (i - GF / 2)) * fr[9 * m + a] + (float)(5 * (j - GF / 2)) * fr[9 * m + 3 + a];
                        gtv[(m * GF + i) * GF + j] = 1;
                    }
        }
    }
    nt_opt opt[NGROUP];
    int nopt = 0;
    if (train)
        for (int g = 0; g < NGROUP; g++) {
            nt ps[1024];
            int n = 0;
            for (int i = 0; i < NPS; i++)
                if ((int)PS[i].g == g && trainable(PS[i].name)) ps[n++] = PS[i].p;
            nt_opt_init(&opt[g], NT_ADAMW, n, ps);
            opt[g].lr = GROUP_LR[g] * lr_scale, opt[g].wd = 1e-4, opt[g].beta1 = 0.9, opt[g].beta2 = 0.999, opt[g].eps = 1e-8;
            nopt++;
        }
    if (train && out) {   /* OUT/groups.txt: each trained parameter and its learning rate (a reference's AdamW groups) */
        char p[1024];
        snprintf(p, sizeof p, "%s/groups.txt", out);
        FILE *f = fopen(p, "w");
        for (int i = 0; f && i < NPS; i++)
            if (trainable(PS[i].name)) fprintf(f, "%s %.9g\n", PS[i].name, GROUP_LR[PS[i].g] * lr_scale);
        if (f) fclose(f);
    }
    if (train && nwck) {   /* resume: the moments (their tensors exist now) and the step count (the groups step together) */
        const double lr0 = opt[0].lr;
        if (nt_load_opt(ckpt, &opt[0])) { fprintf(stderr, "winding: cannot load %s\n", ckpt); return 1; }
        opt[0].lr = lr0;
        for (int g = 1; g < nopt; g++) opt[g].t = opt[0].t;
        printf("winding: resumed at step %lld\n", (long long)opt[0].t);
    }

    /* (page-locked: each downloads straight into its buffer, on the copy stream while the next cube runs) */
    float *o_band = nt_host_alloc(4 * (size_t)V), *o_normal = nt_host_alloc(12 * (size_t)V), *o_emb = nt_host_alloc(4 * EDIM * (size_t)V),
          *o_phase = nt_host_alloc(4 * (size_t)V);
    float *o_tok = malloc(4 * (size_t)(DIM - 64) * TOK * TOK * TOK);
    float *o_pc = malloc(sizeof(float) * (size_t)(M * GC * GC * 3)), *o_vc = malloc(sizeof(float) * (size_t)(M * GC * GC));
    float *o_aux = malloc(sizeof(float) * (size_t)(M * GC * GC * 3));
    float *o_p[NREF], *o_v[NREF];
    for (int r = 0; r < NREF; r++) o_p[r] = malloc(sizeof(float) * (size_t)(M * GF * GF * 3)), o_v[r] = malloc(sizeof(float) * (size_t)(M * GF * GF));
    float loss = 0, *gdump[NGRADS] = {0};
    int64_t gn_[NGRADS] = {0};
    const int total = steps + bench;
    double tmin = 1e30, tsum = 0, tb0 = 0, *bt = calloc((size_t)bench + 1, sizeof *bt);
    const int async = !train && !getenv("WINDING_SYNC");
    /* train --bench: the timed steps launched async too (the next step's trace, gradient and graph key built on the host while
       the device runs this one: synchronous, the host's ~107 ms a step left the device idle, and a loaded host stretched it - the
       same commit 1970 ms a step quiet, 2215 at load 80). Not with --ref or the per-step debug checks, which read each step's
       values; a step's printed loss is the one before it (landed at this step's end). WINDING_SYNC=1: each step waited */
    const int tasync = train && bench && !ref && !getenv("WINDING_SYNC") && !getenv("WINDING_GRADCHECK") && !getenv("WINDING_PCHECK");
    floss_t fl = {0};
    if (train && full_loss) fl = floss_prep(gtp, gtv, fr, (int)M);
    for (int s = 0; s < total; s++) {
        if (s == steps && (async || tasync)) nt_sync(), tb0 = now();   /* (async: the bench's steps timed together, from here to the last's outputs) */
        const double ts = now();
        nt_step_begin();
        nt x = fin(5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, ct);
        enc_t e = encode(x);
        dec_t d = decode(&e, fin(2, (int64_t[]){M, 3}, an), fin(3, (int64_t[]){M, 3, 3}, fr), fin(1, (int64_t[]){M}, ph), fin(2, (int64_t[]){M, EDIM}, em));
        if (train) {
            nt l = nt_muls(band_normal_loss(&e, fin(5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, tband), fin(5, (int64_t[]){1, 1, SIDE, SIDE, SIDE}, wcode),
                                            fin(5, (int64_t[]){1, 3, SIDE, SIDE, SIDE}, tnorm)), 0.5);
            nt sl_ = full_loss ? surface_loss_full(&e, &d, &fl, gtp, gtv, M, fin(1, (int64_t[]){M}, ph), fin(2, (int64_t[]){M, EDIM}, em))
                               : surface_loss(&d, fin(4, (int64_t[]){M, GF, GF, 3}, gtp), fin(3, (int64_t[]){M, GF, GF}, gtv), rs(sl(fin(3, (int64_t[]){M, 3, 3}, fr), 1, 2, 3), 2, M, (int64_t)3));
            l = nt_add(l, nt_muls(sl_, 0.5));
            nt_out(l, &loss);
            int off = 0;
            for (int g = 0; g < nopt; g++) off += opt[g].n;
            nt *gall = malloc(sizeof(nt) * (size_t)off), *pall = malloc(sizeof(nt) * (size_t)off);
            off = 0;
            for (int g = 0; g < nopt; g++) memcpy(pall + off, opt[g].p, sizeof(nt) * (size_t)opt[g].n), off += opt[g].n;
            nt_grad(l, off, pall, gall);
            if (getenv("WINDING_GRADCHECK")) {   /* debug: every parameter's gradient sum of squares, its non-finite ones */
                GSS = GSS ? GSS : malloc(sizeof(float) * (size_t)off);
                for (int k = 0; k < off; k++) nt_out(nt_sum_all(nt_square(gall[k])), GSS + k);
            }
            if (ref)   /* the probed gradients (every step: one program), compared after step 0 with ref_winding.py --train's */
                for (int i = 0; i < NGRADS; i++)
                    for (int j = 0; j < NPS; j++)
                        if (!strcmp(PS[j].name, GRADS[i]))
                            for (int k = 0; k < off; k++)
                                if (pall[k] == PS[j].p) gdump[i] = gdump[i] ? gdump[i] : malloc(sizeof(float) * (size_t)nt_numel(pall[k])), gn_[i] = nt_numel(pall[k]), nt_out(gall[k], gdump[i]);
            off = 0;
            for (int g = 0; g < nopt && !getenv("WINDING_NOOPT"); g++) nt_opt_step(&opt[g], gall + off), off += opt[g].n;
            free(gall), free(pall);
        } else {   /* every step the same outputs: one program */
            nt_out(e.band, o_band), nt_out(e.normal, o_normal), nt_out(e.embedding, o_emb), nt_out(e.phase, o_phase), nt_out(e.tok_proj, o_tok);
            nt_out(d.pts_c, o_pc), nt_out(d.valid_c, o_vc), nt_out(d.pts_aux, o_aux);
            for (int r = 0; r < NREF; r++) nt_out(d.pts[r], o_p[r]), nt_out(d.valid[r], o_v[r]);
        }
        /* inference: each step launched and the next one built while it runs, its outputs landing during the next
           (nt_step_end_async: a cube's 1 GB of fields on the bus while the next one computes); WINDING_SYNC=1 waits for each */
        const int sa = async || (tasync && s >= steps);
        if (sa) nt_step_end_async();
        else nt_step_end();
        const double dt = now() - ts;
        if (s >= steps) tmin = dt < tmin ? dt : tmin, tsum += dt, bt[s - steps] = dt;
        if (train && sa) printf("step %d launched %.1f ms (step %d loss %.8f)\n", s, 1e3 * dt, s - 1, loss);
        else if (train) printf("step %d loss %.8f %.1f ms\n", s, loss, 1e3 * dt);
        if (getenv("WINDING_PCHECK"))   /* debug: parameters gone non-finite */
            for (int g = 0; g < nopt; g++)
                for (int j = 0; j < opt[g].n; j++) {
                    const int64_t n = nt_numel(opt[g].p[j]);
                    float *b = malloc(sizeof(float) * (size_t)n);
                    nt_param_get(opt[g].p[j], b);
                    int64_t bad = 0, first = -1;
                    for (int64_t q = 0; q < n; q++)
                        if (!isfinite(b[q])) bad++, first = first < 0 ? q : first;
                    if (bad)
                        for (int i = 0; i < NPS; i++)
                            if (PS[i].p == opt[g].p[j]) printf("  step %d: %s (group %d, %lld elements): %lld non-finite, first at %lld\n", s, PS[i].name, g, (long long)n, (long long)bad, (long long)first);
                    if (g == G_TREFINE) {   /* its Adam state */
                        int64_t mb = 0, vb = 0, vneg = 0;
                        double mmax = 0;
                        nt_param_get(opt[g].m[j], b);
                        for (int64_t q = 0; q < n; q++) mb += !isfinite(b[q]), mmax = fabs(b[q]) > mmax ? fabs(b[q]) : mmax;
                        nt_param_get(opt[g].v[j], b);
                        for (int64_t q = 0; q < n; q++) vb += !isfinite(b[q]), vneg += b[q] < 0;
                        printf("  step %d: token_refine param %d: m non-finite %lld max %g, v non-finite %lld negative %lld\n", s, j, (long long)mb, mmax, (long long)vb, (long long)vneg);
                    }
                    free(b);
                }
        if (GSS)
            for (int g = 0, k = 0; g < nopt; g++)
                for (int j = 0; j < opt[g].n; j++, k++)
                    if (!isfinite(GSS[k]))
                        for (int i = 0; i < NPS; i++)
                            if (PS[i].p == opt[g].p[j]) printf("  step %d: grad %s: sum of squares %g\n", s, PS[i].name, GSS[k]);
        if (train && ref)   /* non-finite probed gradients */
            for (int i = 0; i < NGRADS; i++) {
                int64_t bad = 0;
                for (int64_t j = 0; gdump[i] && j < gn_[i]; j++) bad += !isfinite(gdump[i][j]);
                if (bad) printf("  step %d: grad %s: %lld non-finite\n", s, GRADS[i], (long long)bad);
            }
        if (train && s == 0 && ref) {
            float *r = readf(ref, "train_loss.f32", 1);
            if (r) printf("  loss: torch %.8f, rel err %.2e\n", *r, fabs(loss - *r) / fabs(*r)), free(r);
            for (int i = 0; i < NGRADS; i++)
                if (gdump[i]) {
                    char nm[160];
                    snprintf(nm, sizeof nm, "grad_%s", GRADS[i]);
                    compare(ref, nm, gdump[i], gn_[i], 1);
                }
        }
        if (!train && s < steps) printf("step %d %.1f ms\n", s, 1e3 * dt);
    }
    nt_sync();   /* (the last step's outputs) */
    if (tasync) printf("step %d loss %.8f\n", total - 1, loss);
    if ((async || tasync) && bench) tmin = tsum / bench > 0 ? (now() - tb0) / bench : tmin, tsum = tmin * bench;   /* (a step's own time is its launch: the throughput) */
    if (bench && !async && !tasync) {   /* (WINDING_SYNC=1: each step waited for, so each has a time) */
        qsort(bt, (size_t)bench, sizeof *bt, cmpd);
        printf("winding: %s step median %.1f ms\n", train ? "train" : "infer", 1e3 * (bt[(bench - 1) / 2] + bt[bench / 2]) / 2);
    }
    free(bt);
    if (bench) printf("winding: %s step min %.1f ms, mean %.1f ms over %d\n", train ? "train" : "infer", 1e3 * tmin, 1e3 * tsum / bench, bench);
    if (!train) {
        compare(ref, "enc_band", o_band, V, 1), compare(ref, "enc_normal", o_normal, 3 * V, 3), compare(ref, "enc_embedding", o_emb, EDIM * V, EDIM);
        compare(ref, "enc_phase", o_phase, V, 1), compare(ref, "enc_tok_proj", o_tok, (DIM - 64) * TOK * TOK * TOK, 1);
        compare(ref, "pts_17", o_pc, M * GC * GC * 3, 1), compare(ref, "valid_17", o_vc, M * GC * GC, 1), compare(ref, "pts_17_aux", o_aux, M * GC * GC * 3, 1);
        for (int r = 0; r < NREF; r++) {
            char a[32], b[32];
            snprintf(a, sizeof a, "pts_r%d", r), snprintf(b, sizeof b, "valid_r%d", r);
            compare(ref, a, o_p[r], M * GF * GF * 3, 1), compare(ref, b, o_v[r], M * GF * GF, 1);
            if (out) {
                char fa[40], fb[40];
                snprintf(fa, sizeof fa, "%s.f32", a), snprintf(fb, sizeof fb, "%s.f32", b);
                writef(out, fa, o_p[r], M * GF * GF * 3), writef(out, fb, o_v[r], M * GF * GF);
            }
        }
        writef(out, "enc_band.f32", o_band, V), writef(out, "enc_phase.f32", o_phase, V), writef(out, "enc_normal.f32", o_normal, 3 * V);
    }
    if (train && save) {   /* (the optimiser's step count with it: a resume continues AdamW's bias correction) */
        if (nt_save_opt(save, nopt ? &opt[0] : nullptr)) { fprintf(stderr, "winding: cannot save %s\n", save); return 1; }
        printf("winding: saved %s (trained in %s)\n", save, nt_prec_trained());
    }
    if (exportp) {   /* torch's: {"model": state dict}, as villa's checkpoints (ref_winding.py --ckpt F.pt reads it) */
        if (nt_save_pt(exportp, "model", ebase ? ebase : nwck || !strcmp(ckpt, "none") ? nullptr : ckpt)) {   /* (a .pt's buffers, unbuilt modules) */ fprintf(stderr, "winding: cannot write %s\n", exportp); return 1; }
        printf("winding: exported %s\n", exportp);
    }
    return 0;
}
