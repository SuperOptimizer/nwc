/* sr2: SR 2.0, 9 um -> 2.4 um (4x) CT super-resolution, the deterministic mean net (mega2's input stem; mega sr2-design).
   [N][1][D][H][W] (z-scored, D H W multiples of 8) -> [N][2][4D][4H][4W]: channel 0 the HR intensity mu (a trilinear 4x base plus a
   residual), channel 1 the Laplace scale's pre-activation (b = softplus + 0.01: the per-voxel uncertainty).
   - Degradation encoder (SR2_FILM, 1): 3 stride-2 conv3 SiLU (16 32 64) over a context crop of the same scan (train / eval: the
     pair's whole 64^3 input; the harness: the input), the features' mean and std pooled, with the input voxel size ((um - 9) / 0.5),
     through a 2-layer MLP to a SR2_Z (64)-d code z; every GroupNorm of the net is FiLM'd by z (scale and shift, zero-initialised).
   - LR trunk at the input's grid: a 4-level U-Net of NAF blocks (GN+FiLM, conv3 to 2C, simple gate, simplified channel attention,
     conv1; then GN+FiLM, conv1 to 2C, gate, conv1; both residuals scaled by zero-initialised per-channel gains), widths SR2_W
     (64,96,128,192), k2 s2 conv down, conv1 + voxel shuffle up, additive skips.
   - Bottleneck at 1/8 (SR2_ATTN, 1): 2 pre-LN transformer blocks (4 heads, QK-norm, axial RoPE on the grid, 4 register tokens),
     global over the tile's tokens (4^3 at LR 32, 8^3 at 64: no windows needed at these sizes).
   - Progressive thin HR head: 2x (conv3 to 8 x 32, voxel shuffle, plus a trilinear 2x of a conv1 of the trunk, 2 NAF blocks of 32),
     then 4x the same at 16, a conv1 to the 2 outputs. The exact target grid (2.4 um from 8.64 / 9.36 um, not exactly 4x) is not in
     the net yet: the output is the 4x grid, resampled after when a 2.4 um grid is wanted.
   SR2_MEAN=scrollsr: the mean net is scrollsr's x4 net instead (scrollnet.h; r2x), its checkpoints as they are.
   Modes besides the harness': train / eval on sr pairs (srpair.h; below, before sr2_main). */
#define NET_NAME "sr2"
#define NET_MAIN_EXTRA sr2_main
#include "net.h"
#include "nt_data.h"
#include <errno.h>
#include <pthread.h>
#include <sys/stat.h>
#include "srpair.h"
#include "scrollnet.h"

static struct {
    int init, w[4], film, attn, zd, mean;   /* (mean: SR2_MEAN=scrollsr) */
} S2;
static int FM;   /* (SR2_FM=1: train / sample the residual flow model over a frozen mean net) */
static int envi(const char *k, int d) { return getenv(k) && *getenv(k) ? atoi(getenv(k)) : d; }
static double envd(const char *k, double d) { return getenv(k) && *getenv(k) ? atof(getenv(k)) : d; }
static void sr2_cfg(void)
{
    if (S2.init) return;
    S2.init = 1;
    const char *w = getenv("SR2_W") ? getenv("SR2_W") : "64,96,128,192";
    if (sscanf(w, "%d,%d,%d,%d", &S2.w[0], &S2.w[1], &S2.w[2], &S2.w[3]) != 4) fprintf(stderr, "sr2: SR2_W %s: 4 widths\n", w), exit(2);
    FM = envi("SR2_FM", 0);
    S2.film = envi("SR2_FILM", 1), S2.attn = envi("SR2_ATTN", 1), S2.zd = envi("SR2_Z", 64);
    const char *mn = getenv("SR2_MEAN");
    if (mn && *mn && strcmp(mn, "scrollsr") && strcmp(mn, "sr2")) fprintf(stderr, "sr2: SR2_MEAN %s: sr2 or scrollsr\n", mn), exit(2);
    if (mn && !strcmp(mn, "scrollsr")) setenv("SSR_SCALE", "4", 1), ssr_cfg(), S2.mean = 1;
}

static net_cfg net_main(void)
{
    sr2_cfg();
    const int64_t P = patch(getenv("NWC_SMOKE") ? 16 : 32);
    return (net_cfg){5, {1, 1, P, P, P}, 1, "32^3 LR crops (128^3 out)", 3e-4};
}

/* ---- named parameters ---- */
static nt npar(const char *pre, const char *what, int rank, const int64_t *sh, int init, double a)
{
    char n[96];
    snprintf(n, sizeof n, "%s.%s", pre, what);
    NP.name = n;
    return par(rank, sh, init, a);
}
static int ZERO_NEXT;   /* (the next conv's weights zero: the output conv, so the net starts as the trilinear base) */
static nt nconvs(nt x, const char *pre, int64_t co, int k, int s, int b)   /* k^3 conv, stride s, pad (k - s + 1) / 2 */
{
    const int64_t ci = nt_dim(x, 1);
    nt w = npar(pre, "weight", 5, (int64_t[]){co, ci, k, k, k}, ZERO_NEXT ? I_ZERO : I_NORM, 1 / sqrt((double)(ci * k * k * k)));   /* (variance-preserving) */
    ZERO_NEXT = 0;
    const int p = s == 1 ? k / 2 : (k - 1) / 2, st[3] = {s, s, s}, pp[3] = {p, p, p};
    nt y = nt_conv(x, w, st, pp, nullptr, 1);
    return b ? nt_add(y, chan(npar(pre, "bias", 1, (int64_t[]){co}, I_ZERO, 0), y)) : y;
}
static nt nconv(nt x, const char *pre, int64_t co, int k) { return nconvs(x, pre, co, k, 1, 1); }
static nt nlin(nt x, const char *pre, int64_t out, int zero)   /* x [B][in] -> [B][out] */
{
    const int64_t in = nt_dim(x, -1);
    nt w = npar(pre, "weight", 2, (int64_t[]){in, out}, zero ? I_ZERO : I_NORM, 1 / sqrt((double)in));
    return nt_add(nt_matmul(x, w), npar(pre, "bias", 1, (int64_t[]){out}, I_ZERO, 0));
}
static nt chans(nt x, int64_t lo, int64_t hi)   /* channels [lo, hi) of [N][C][...] */
{
    int64_t a[5] = {0}, b[5];
    for (int i = 0; i < 5; i++) b[i] = nt_dim(x, i);
    a[1] = lo, b[1] = hi;
    return nt_slice(x, a, b);
}
static nt Z;   /* the degradation code [B][zd] of the forward being built (null: no FiLM) */
static nt S2_HF, S2_Z;   /* (the last sr2_forward's HR head features [B][s2_hf()][..] and degradation code: the flow model's conditions) */
static int s2_hf(void) { return S2.mean ? SC.base : 16; }
static nt film_gn(nt x, const char *pre)
{
    const int64_t c = nt_dim(x, 1), B = nt_dim(x, 0);
    int g = 8 < c ? 8 : (int)c;
    while (c % g) g--;
    char n[96];
    snprintf(n, sizeof n, "%s.gn", pre);
    nt y = nt_group_norm(x, g, npar(n, "weight", 1, (int64_t[]){c}, I_ONE, 0), npar(n, "bias", 1, (int64_t[]){c}, I_ZERO, 0), 1e-5);
    if (!S2.film || !Z) return y;
    snprintf(n, sizeof n, "%s.film", pre);
    nt gb = nlin(Z, n, 2 * c, 1);
    nt ga = nt_reshape(slice_last(gb, 0, c), 5, (int64_t[]){B, c, 1, 1, 1}), be = nt_reshape(slice_last(gb, c, 2 * c), 5, (int64_t[]){B, c, 1, 1, 1});
    return nt_add(nt_mul(y, nt_adds(ga, 1)), be);
}
static nt sgate(nt x) { const int64_t c = nt_dim(x, 1) / 2; return nt_mul(chans(x, 0, c), chans(x, c, 2 * c)); }
static nt naf(nt x, const char *pre)
{
    const int64_t c = nt_dim(x, 1);
    char n[96];
    snprintf(n, sizeof n, "%s.n1", pre);
    nt y = film_gn(x, n);
    snprintf(n, sizeof n, "%s.c1", pre);
    y = sgate(nconv(y, n, 2 * c, 3));
    snprintf(n, sizeof n, "%s.sca", pre);
    y = nt_mul(y, nconv(nt_mean(y, 28u, 1), n, c, 1));
    snprintf(n, sizeof n, "%s.c2", pre);
    y = nconv(y, n, c, 1);
    x = nt_add(x, nt_mul(y, chan(npar(pre, "beta", 1, (int64_t[]){c}, I_ZERO, 0), y)));
    snprintf(n, sizeof n, "%s.n2", pre);
    y = film_gn(x, n);
    snprintf(n, sizeof n, "%s.f1", pre);
    y = sgate(nconv(y, n, 2 * c, 1));
    snprintf(n, sizeof n, "%s.f2", pre);
    y = nconv(y, n, c, 1);
    return nt_add(x, nt_mul(y, chan(npar(pre, "gamma", 1, (int64_t[]){c}, I_ZERO, 0), y)));
}
static nt down(nt x, const char *pre, int64_t co) { return nconvs(x, pre, co, 2, 2, 1); }
static nt up(nt x, const char *pre, int64_t co) { return nt_pixel_shuffle(nconv(x, pre, 8 * co, 1), (const int[]){2, 2, 2}); }
static nt tri(nt x, int f) { return nt_upsample_linear(x, (int64_t[]){f * nt_dim(x, 2), f * nt_dim(x, 3), f * nt_dim(x, 4)}, 0); }

/* the degradation code of ctx [B][1][..] (z-scored) and um [B][1] (the input's voxel size, um) */
static nt encoder(nt ctx, nt um)
{
    nt e = nt_silu(nconvs(ctx, "enc.c0", 16, 3, 2, 1));
    e = nt_silu(nconvs(e, "enc.c1", 32, 3, 2, 1));
    e = nt_silu(nconvs(e, "enc.c2", 64, 3, 2, 1));
    const int64_t B = nt_dim(e, 0);
    nt mu = nt_mean(e, 28u, 1), sd = nt_sqrt(nt_adds(nt_mean(nt_square(nt_sub(e, mu)), 28u, 0), 1e-6));
    nt f = nt_concat(3, (nt[]){nt_reshape(mu, 2, (int64_t[]){B, 64}), nt_reshape(sd, 2, (int64_t[]){B, 64}), nt_muls(nt_adds(um, -9), 2)}, 1);
    return nlin(nt_silu(nlin(f, "enc.m0", 128, 0)), "enc.m1", S2.zd, 0);
}

static const float *gpos(int64_t D, int64_t H, int64_t W)   /* (RoPE positions: 4 registers then the grid; kept per shape) */
{
    static struct { int64_t d, h, w; const float *p; } c[8];
    static int nc;
    for (int i = 0; i < nc; i++)
        if (c[i].d == D && c[i].h == H && c[i].w == W) return c[i].p;
    const float *p = grid_pos(4, D, H, W);
    if (nc < 8) c[nc].d = D, c[nc].h = H, c[nc].w = W, c[nc++].p = p;
    return p;
}

/* the forward: x [B][1][d^3] (z-scored), ctx [B][1][..] the encoder's context, um [B][1] -> [B][2][(4d)^3] */
static nt sr2_forward(nt x, nt ctx, nt um)
{
    sr2_cfg();
    if (S2.mean) {   /* (SR2_MEAN=scrollsr: scrollsr's x4 net under its own parameter names; no code, no uncertainty: channel 1 zero) */
        nt y = ssr_forward(x);
        S2_HF = SSR_HF, S2_Z = nullptr;
        const int64_t s[5] = {nt_dim(y, 0), 1, nt_dim(y, 2), nt_dim(y, 3), nt_dim(y, 4)};
        return nt_concat(2, (nt[]){y, nt_full(NT_F32, 5, s, 0)}, 1);
    }
    Z = S2.film ? encoder(ctx, um) : nullptr;
    const int *w = S2.w;
    nt e0 = naf(nconv(x, "stem", w[0], 3), "e0");
    nt e1 = naf(down(e0, "d1", w[1]), "e1");
    nt e2 = naf(down(e1, "d2", w[2]), "e2");
    nt b = naf(down(e2, "d3", w[3]), "b0");
    if (S2.attn) {
        const int64_t D = nt_dim(b, 2), H = nt_dim(b, 3), W = nt_dim(b, 4);
        nt t = prepend(tokens(b), 4);
        const vit_opt o = {.heads = 4, .mlp = 2 * w[3], .swiglu = 1, .qknorm = 1, .lscale = 1, .pos = gpos(D, H, W)};
        for (int i = 0; i < 2; i++) t = vit_block(t, &o);
        b = untokens(drop_first(t, 4), b);
    }
    b = naf(b, "b1");
    nt d2 = naf(nt_add(up(b, "u2", w[2]), e2), "dd2");
    nt d1 = naf(nt_add(up(d2, "u1", w[1]), e1), "dd1");
    nt d0 = naf(nt_add(up(d1, "u0", w[0]), e0), "dd0");
    const int two[3] = {2, 2, 2};
    nt a = nt_add(nt_pixel_shuffle(nconv(d0, "ha.exp", 8 * 32, 3), two), tri(nconv(d0, "ha.skip", 32, 1), 2));
    a = naf(naf(a, "ha.b0"), "ha.b1");
    nt h = nt_add(nt_pixel_shuffle(nconv(a, "hb.exp", 8 * 16, 3), two), tri(nconv(a, "hb.skip", 16, 1), 2));
    h = naf(naf(h, "hb.b0"), "hb.b1");
    S2_HF = h, S2_Z = Z;
    ZERO_NEXT = 1;
    nt o = nconv(h, "out", 2, 1);
    return nt_concat(2, (nt[]){nt_add(tri(x, 4), chans(o, 0, 1)), chans(o, 1, 2)}, 1);
}
static nt net_forward(nt x, int train)
{
    (void)train;
    return sr2_forward(x, x, nt_full(NT_F32, 2, (int64_t[]){nt_dim(x, 0), 1}, 9.362));
}

/* ---- the residual flow model (SR2_FM=1; design REVISION 12-19): a velocity field on r = HR - mu, rectified flow from noise
   r0 ~ N(0, SR2_FM_SIG^2) (0.5) at t = 0 to the residual at t = 1. A 3-level HR U-Net of NAF blocks (32 64 96) on [r_t, mu, the mean
   net's 16 HR head features], FiLM'd by an MLP of [sin/cos embedding of t, the mean net's degradation code]; the mean net frozen
   (SR2_MU: its checkpoint). Sampling (fmeval): SR2_FM_K (8) Euler steps, each followed by a data-consistency back-projection
   (SR2_DC, 1: the sample's degradation - mean 4^3, Gaussian (0.8, 0.6, 0.6) input voxels, degmodel-v1's - made to match the input's,
   affinely fitted to mu's) ---- */
static float FM_FREQ[16];
static int FM_P0;
static nt fm_forward(nt rt, nt mu, nt hf, nt zc, nt t)
{
    const int64_t B = nt_dim(rt, 0);
    for (int i = 0; i < 16; i++) FM_FREQ[i] = (float)(M_PI * exp(log(1000.0) * i / 15.0));
    nt a = nt_mul(t, nt_input_ref(NT_F32, 2, (int64_t[]){1, 16}, FM_FREQ));   /* [B][16] */
    nt c = nt_concat(2, (nt[]){nt_sin(a), nt_cos(a)}, 1);
    if (zc) c = nt_concat(2, (nt[]){c, nt_detach(zc)}, 1);
    Z = nlin(nt_silu(nlin(c, "fm.c0", 128, 0)), "fm.c1", 64, 0);
    (void)B;
    nt h = nt_detach(hf);
    if (S2.mean) h = nconv(h, "fm.hf", 16, 1);   /* (scrollsr's 48 channels: a conv1 to 16, trained with the flow) */
    nt in = nt_concat(3, (nt[]){rt, nt_detach(mu), h}, 1);
    nt e0 = naf(nconv(in, "fm.stem", 32, 3), "fm.e0");
    nt e1 = naf(down(e0, "fm.d1", 64), "fm.e1");
    nt e2 = naf(naf(down(e1, "fm.d2", 96), "fm.e2"), "fm.e2b");
    nt d1 = naf(nt_add(up(e2, "fm.u1", 64), e1), "fm.dd1");
    nt d0 = naf(nt_add(up(d1, "fm.u0", 32), e0), "fm.dd0");
    ZERO_NEXT = 1;
    return nconv(d0, "fm.out", 1, 1);
}

/* ---- the GAN arm (SR2_GAN=w > 0: the adversarial weight, 0.005..0.05; design REVISION 12-19): the mean net as the generator,
   initialised from SR2_INIT (a mean net checkpoint), fine-tuned on its pixel losses plus w x the relativistic-average LSGAN loss of a
   3D discriminator on [HR, trilinear 4x of the input]: 4 k4 s2 convs (32 64 128 192, LeakyReLU .2, weight-standardised: a stand-in for
   spectral norm), per-voxel logits at 1/8 (a conv1 of the 128-wide level) and a global one (mean of the last), their sum per sample
   and voxel; AdamW SR2_DLR (1e-4), betas .5 .99. No R1 (no double backward in nwc). The discriminator's parameters follow the
   generator's in the checkpoint; the step log's grad / fft columns show the generator's / discriminator's adversarial losses. ---- */
static double GANW;
static int GAN_P0, GAN_K0;   /* (the discriminator's first trainable index, and its first in NP.p) */
static nt dconv(nt x, const char *pre, int64_t co)
{
    const int64_t ci = nt_dim(x, 1);
    nt w = nt_weight_std(npar(pre, "weight", 5, (int64_t[]){co, ci, 4, 4, 4}, I_NORM, 1 / sqrt((double)(ci * 64))), npar(pre, "gain", 1, (int64_t[]){co}, I_ONE, 0), 1e-5);
    nt y = nt_conv(x, w, (const int[]){2, 2, 2}, (const int[]){1, 1, 1}, nullptr, 1);
    y = nt_add(y, chan(npar(pre, "bias", 1, (int64_t[]){co}, I_ZERO, 0), y));
    return nt_max(y, nt_muls(y, 0.2));
}
static nt disc(nt hr, nt lrup)   /* -> [B][1][n/8 ^3] logits */
{
    nt h = dconv(nt_concat(2, (nt[]){hr, lrup}, 1), "D.c0", 32);
    h = dconv(h, "D.c1", 64);
    nt h2 = dconv(h, "D.c2", 128);
    nt h3 = dconv(h2, "D.c3", 192);
    const int64_t B = nt_dim(h3, 0);
    nt g = nlin(nt_reshape(nt_mean(h3, 28u, 0), 2, (int64_t[]){B, 192}), "D.g", 1, 0);
    return nt_add(nconv(h2, "D.p", 1, 1), nt_reshape(g, 5, (int64_t[]){B, 1, 1, 1, 1}));
}
static nt lsq(nt x, double c) { return nt_mean_all(nt_square(nt_adds(x, -c))); }

/* ---- train / eval on sr pairs (srpair.h) ----
   sr2 train INDEX OUTDIR [steps=20000]: B SR2_B (4) random SR2_CROP^3 (32) input crops of the train split (the encoder's context: the
   pair's whole input), flips and axis permutations, made by SR2_WORKERS (6) threads; the target with a margin of 4 voxels a side.
   Every voxel of the target's foreground is weighted: papyrus (target > SR2_PAP, -0.5 z) 1, air SR2_AIR (0.25), times SR2_EDGEW (2)
   on its edges (the top 20% of the target's gradient magnitude). Losses (weights: SR2_NLLW .1, SR2_GRADW 0, SR2_FFTW 0):
   - Charbonnier (eps 1e-3) of mu, the weighted mean;
   - the Laplace NLL |mu - t| / b + log b (mu detached: b learns the error's scale, mu is the Charbonnier's);
   - gradient: L1 of the finite differences of mu and t along each axis, weighted;
   - FFT: L1 of log(1 + |F|) of mu and t over the crop (a separable DFT by matmuls), against the blur pixel losses reward;
   - SR2_SHIFT=s (0: off): real pairs' losses at the best of 27 target shifts {-s, 0, s}^3 (HR voxels; s <= 4; the per-crop min of
     the Charbonnier), and their mu moment-matched to the target first (an intensity affine): registration error no longer caps it.
   AdamW SR2_LR (3e-4), warm-up 500 steps, cosine to 0.05x; SR2_CKPT resume; OUTDIR/ckpt-<step>.nwc every SR2_SAVE (2000), last.nwc;
   the held split's eval (SR2_EVALN pairs, 400) every SR2_EVAL (2000) steps.
   sr2 eval INDEX [held|train] [max=400]: per kind and per scroll, on SR2_EVALCROP^3 (48) input crops at each pair's centre: the net
   (SR2_CKPT) and trilinear, PSNR and edge PSNR as scrollsr eval (comparable to its numbers), the same after the best integer target
   shift within +-2 HR voxels (fair to registration error), and the edge sharpness (1: as sharp as the target). */
enum { SC_ = 64, R4 = 4, MG = 4 };   /* (pair input side, scale, target margin) */
typedef struct {
    float *x, *ctx, *t, *m, *w, *nz;   /* (nz: N(0, 1) noise of the output's shape, the flow model's) */
    float um, real;
} s2_smp;
static void gauss(uint64_t *sd, float *o, int64_t n)   /* Box-Muller */
{
    for (int64_t i = 0; i < n; i += 2) {
        const double u1 = ((double)(rng(sd) >> 11) + 1) / 9007199254740993.0, u2 = (double)(rng(sd) >> 11) / 9007199254740992.0, r = sqrt(-2 * log(u1));
        o[i] = (float)(r * cos(2 * M_PI * u2));
        if (i + 1 < n) o[i + 1] = (float)(r * sin(2 * M_PI * u2));
    }
}
static void s2_alloc(s2_smp *s, int64_t c)
{
    const int64_t N = R4 * c + 2 * MG, N3 = N * N * N;
    s->x = malloc(sizeof(float) * (size_t)(c * c * c)), s->ctx = malloc(sizeof(float) * SC_ * SC_ * SC_);
    s->t = malloc(sizeof(float) * (size_t)N3), s->m = malloc(sizeof(float) * (size_t)N3), s->w = malloc(sizeof(float) * (size_t)N3);
    s->nz = FM ? malloc(sizeof(float) * (size_t)(R4 * c * R4 * c * R4 * c)) : nullptr;
}
static void s2_free(s2_smp *s) { free(s->x), free(s->ctx), free(s->t), free(s->m), free(s->w), free(s->nz); }
/* the crop of input side c at o (input voxels, o >= 1, o + c <= C - 1) of a pair, its context and the target with margin MG, permuted and
   flipped; weights per the header */
/* a pair's cubes (LR C^3, HR (4C)^3; nullptr both on failure), the deg LR shifted */
static int S2_REG;   /* (SR2_REG: see s2_sample) */
static int s2_read(const ssr_pair *q, uint8_t **lr, uint8_t **hr)
{
    const int64_t C = SC_;
    *lr = ssr_zread(q->dir, "lr.u8.zst", C * C * C), *hr = *lr ? ssr_zread(q->dir, "hr.u8.zst", R4 * C * R4 * C * R4 * C) : nullptr;
    if (!*hr) return free(*lr), *lr = nullptr, -1;
    if (!q->real) ssr_lrshift(*lr, C, getenv("SR2_DEGSHIFT") ? atof(getenv("SR2_DEGSHIFT")) : 0.128);
    return 0;
}
static void s2_crop(const uint8_t *lr, const uint8_t *hr, const int64_t o[3], int64_t c, const int perm[3], int flip, double ml, double sl,
                    double mh, double sh, s2_smp *s)
{
    const int64_t C = SC_, S = R4 * C, N = R4 * c + 2 * MG;
    for (int pass = 0; pass < 3; pass++) {   /* (0: the input crop, 1: the context, 2: the target) */
        const int64_t n = pass == 0 ? c : pass == 1 ? C : N, SS = pass == 2 ? S : C;
        const int64_t oo[3] = {pass == 0 ? o[0] : pass == 1 ? 0 : R4 * o[0] - MG, pass == 0 ? o[1] : pass == 1 ? 0 : R4 * o[1] - MG,
                               pass == 0 ? o[2] : pass == 1 ? 0 : R4 * o[2] - MG};
        const uint8_t *v = pass == 2 ? hr : lr;
        for (int64_t a = 0; a < n; a++)
            for (int64_t b = 0; b < n; b++)
                for (int64_t d = 0; d < n; d++) {
                    const int64_t q[3] = {a, b, d};
                    int64_t src[3];
                    for (int k = 0; k < 3; k++) src[perm[k]] = flip >> k & 1 ? n - 1 - q[k] : q[k];
                    const uint8_t u = v[((oo[0] + src[0]) * SS + oo[1] + src[1]) * SS + oo[2] + src[2]];
                    const int64_t i = (a * n + b) * n + d;
                    if (pass == 2) s->t[i] = (float)((u - mh) / sh), s->m[i] = u > 0;
                    else (pass ? s->ctx : s->x)[i] = (float)((u - ml) / sl);
                }
    }
    if (!s->w) return;   /* (the evals: no loss weights) */
    /* weights: papyrus / air, edges x SR2_EDGEW (the top 20% of |grad t|^2 over the foreground, from a strided sample) */
    const double pap = envd("SR2_PAP", -0.5), air = envd("SR2_AIR", 0.25), ew = envd("SR2_EDGEW", 2);
    const int64_t N3 = N * N * N;
    float *g = malloc(sizeof *g * (size_t)N3);
    double *smp = malloc(sizeof *smp * (size_t)((N / 3 + 1) * (N / 3 + 1) * (N / 3 + 1)));   /* (every third voxel a side: ceil(N / 3)^3) */
    int64_t ns = 0;
    for (int64_t a = 0; a < N; a++)
        for (int64_t b = 0; b < N; b++)
            for (int64_t d = 0; d < N; d++) {
                const int64_t i = (a * N + b) * N + d;
                const int64_t ip[3] = {a + 1 < N ? N * N : 0, b + 1 < N ? N : 0, d + 1 < N ? 1 : 0}, im[3] = {a ? N * N : 0, b ? N : 0, d ? 1 : 0};
                double gg = 0;
                for (int k = 0; k < 3; k++) gg += pow(s->t[i + ip[k]] - s->t[i - im[k]], 2);
                g[i] = (float)gg;
                if (s->m[i] && a % 3 == 0 && b % 3 == 0 && d % 3 == 0) smp[ns++] = gg;
            }
    double thr = INFINITY;
    if (ns > 10) qsort(smp, (size_t)ns, sizeof *smp, cmpd), thr = smp[(int64_t)(0.8 * (double)(ns - 1))];
    for (int64_t i = 0; i < N3; i++) s->w[i] = s->m[i] ? (float)((s->t[i] > pap ? 1 : air) * (g[i] >= thr ? ew : 1)) : 0;
    free(g), free(smp);
}

/* ---- the losses ---- */
static nt psum(nt x) { return nt_sum(x, 30u, 0); }   /* per sample: [B][...] -> [B] */
static nt bsh(nt v) { return nt_reshape(v, 5, (int64_t[]){nt_dim(v, 0), 1, 1, 1, 1}); }
static nt cube(nt t, int64_t off, int64_t n, const int *s)   /* the n^3 window at off + s of [B][1][N^3] */
{
    return nt_slice(t, (int64_t[]){0, 0, off + s[0], off + s[1], off + s[2]},
                    (int64_t[]){nt_dim(t, 0), 1, off + s[0] + n, off + s[1] + n, off + s[2] + n});
}
static float *DFT_C, *DFT_S;
static int64_t DFT_N;
static nt dft_mat(int sn, int64_t n)
{
    if (DFT_N != n) {
        free(DFT_C), free(DFT_S), DFT_N = n;
        DFT_C = malloc(sizeof(float) * (size_t)(n * n)), DFT_S = malloc(sizeof(float) * (size_t)(n * n));
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                const double a = 2 * M_PI * (double)((i * j) % n) / (double)n;
                DFT_C[i * n + j] = (float)(cos(a) / sqrt((double)n)), DFT_S[i * n + j] = (float)(sin(a) / sqrt((double)n));
            }
    }
    return nt_input_ref(NT_F32, 2, (int64_t[]){n, n}, sn ? DFT_S : DFT_C);
}
/* log(1 + |F x|) of x [B][1][n^3] (orthonormal 3D DFT: along the last axis, then cycling the axes) */
static nt logmag(nt x)
{
    const int64_t B = nt_dim(x, 0), n = nt_dim(x, 2);
    nt C = dft_mat(0, n), S = dft_mat(1, n), r = nt_reshape(x, 4, (int64_t[]){B, n, n, n});
    nt re = nt_matmul(r, C), im = nt_neg(nt_matmul(r, S));
    for (int ax = 0; ax < 2; ax++) {
        re = nt_permute(re, (const int[]){0, 3, 1, 2}), im = nt_permute(im, (const int[]){0, 3, 1, 2});
        nt re2 = nt_add(nt_matmul(re, C), nt_matmul(im, S)), im2 = nt_sub(nt_matmul(im, C), nt_matmul(re, S));
        re = re2, im = im2;
    }
    return nt_log(nt_adds(nt_sqrt(nt_adds(nt_add(nt_square(re), nt_square(im)), 1e-8)), 1));
}
static nt charb(nt r) { return nt_sqrt(nt_adds(nt_square(r), 1e-6)); }
/* the loss of out [B][2][n^3] against T, W (target, weights [B][1][(n + 2MG)^3]) and FG (the foreground, same), real [B] (0 / 1).
   parts[0..4]: Charbonnier, NLL, gradient, FFT (unweighted), the mean |shift| chosen (real pairs) */
static nt S2_TA, S2_WA, S2_YL;   /* (the last s2_loss's aligned target and weights (detached) and its mu, moment-matched for real pairs) */
static nt s2_loss(nt out, nt T, nt W, nt FG, nt real, int shift, nt *parts)
{
    const int64_t B = nt_dim(out, 0), n = nt_dim(out, 2);
    nt Y = chans(out, 0, 1), Sb = chans(out, 1, 2);
    const int z3[3] = {0, 0, 0};
    nt T0 = cube(T, MG, n, z3), F0 = cube(FG, MG, n, z3), rb = bsh(real);
    if (shift) {   /* real pairs: mu given the target's foreground mean and std (an intensity affine; the scale not differentiated) */
        nt k = nt_adds(psum(F0), 1);
        nt ym = nt_div(psum(nt_mul(Y, F0)), k), tm = nt_div(psum(nt_mul(T0, F0)), k);
        nt yv = nt_div(psum(nt_mul(nt_square(nt_sub(Y, bsh(ym))), F0)), k), tv = nt_div(psum(nt_mul(nt_square(nt_sub(T0, bsh(tm))), F0)), k);
        nt a = nt_detach(nt_sqrt(nt_div(nt_adds(tv, 1e-6), nt_adds(yv, 1e-6))));
        nt Ym = nt_add(nt_mul(nt_sub(Y, bsh(ym)), bsh(a)), bsh(tm));
        Y = nt_add(Y, nt_mul(nt_sub(Ym, Y), rb));
    }
    /* the Charbonnier at each shift; the chosen one per sample: the min for real pairs, shift 0 otherwise */
    const int ns = shift ? 27 : 1;
    nt Lc[27], Ts[27], Ws[27];
    for (int i = 0; i < ns; i++) {
        const int s[3] = {shift * (i / 9 - 1) * (ns > 1), shift * (i / 3 % 3 - 1) * (ns > 1), shift * (i % 3 - 1) * (ns > 1)};
        Ts[i] = cube(T, MG, n, s), Ws[i] = cube(W, MG, n, s);
        Lc[i] = nt_div(psum(nt_mul(charb(nt_sub(Y, Ts[i])), Ws[i])), nt_adds(psum(Ws[i]), 1e-3));
    }
    const int c0 = ns > 1 ? 13 : 0;
    nt Lsel = Lc[c0], Ta = Ts[c0], Wa = Ws[c0], msh = nt_const(0);
    if (ns > 1) {
        nt mn = Lc[0];
        for (int i = 1; i < ns; i++) mn = nt_min(mn, Lc[i]);
        Lsel = nt_add(nt_mul(mn, real), nt_mul(Lc[c0], nt_sub(nt_const(1), real)));
        nt dm = nt_detach(mn), taken = nt_const(0);   /* (one-hot of the first minimum, real pairs; shift 0 for the others) */
        nt TA = nullptr, WA = nullptr;
        for (int i = 0; i < ns; i++) {
            nt hit = nt_mul(nt_cast(nt_le(nt_detach(Lc[i]), dm), NT_F32), nt_sub(nt_const(1), taken));
            taken = nt_add(taken, hit);
            nt sel = nt_add(nt_mul(hit, real), i == c0 ? nt_sub(nt_const(1), real) : nt_const(0));
            const double len = sqrt((double)((i / 9 - 1) * (i / 9 - 1) + (i / 3 % 3 - 1) * (i / 3 % 3 - 1) + (i % 3 - 1) * (i % 3 - 1))) * shift;
            msh = nt_add(msh, nt_muls(nt_mul(hit, real), len));
            TA = TA ? nt_add(TA, nt_mul(Ts[i], bsh(sel))) : nt_mul(Ts[i], bsh(sel));
            WA = WA ? nt_add(WA, nt_mul(Ws[i], bsh(sel))) : nt_mul(Ws[i], bsh(sel));
        }
        Ta = nt_detach(TA), Wa = nt_detach(WA), msh = nt_div(nt_sum_all(msh), nt_adds(nt_sum_all(real), 1e-6));
    }
    nt Lch = nt_mean_all(Lsel), L = Lch;
    nt wsum = nt_adds(nt_sum_all(Wa), 1e-3);
    nt b = nt_adds(softplus(Sb), 0.01);
    nt Lnll = nt_div(nt_sum_all(nt_mul(nt_add(nt_div(nt_abs(nt_sub(nt_detach(Y), Ta)), b), nt_log(b)), Wa)), wsum);
    const double wn = envd("SR2_NLLW", 0.1), wg = envd("SR2_GRADW", 0), wf = envd("SR2_FFTW", 0);
    if (wn) L = nt_add(L, nt_muls(Lnll, wn));
    nt Lg = nt_const(0), Lf = nt_const(0);
    if (wg) {
        for (int ax = 2; ax < 5; ax++) {
            int64_t a0[5] = {0}, a1[5] = {0}, e0[5], e1[5];
            for (int i = 0; i < 5; i++) e0[i] = e1[i] = nt_dim(Y, i);
            a1[ax] = 1, e0[ax] = n - 1;
            nt dy = nt_sub(nt_slice(Y, a1, e1), nt_slice(Y, a0, e0)), dt = nt_sub(nt_slice(Ta, a1, e1), nt_slice(Ta, a0, e0));
            Lg = nt_add(Lg, nt_sum_all(nt_mul(nt_abs(nt_sub(dy, dt)), nt_slice(Wa, a1, e1))));
        }
        Lg = nt_div(Lg, nt_muls(wsum, 3));
        L = nt_add(L, nt_muls(Lg, wg));
    }
    if (wf) {
        Lf = nt_mean_all(nt_abs(nt_sub(logmag(Y), nt_detach(logmag(Ta)))));
        L = nt_add(L, nt_muls(Lf, wf));
    }
    (void)B;
    if (parts) parts[0] = Lch, parts[1] = Lnll, parts[2] = Lg, parts[3] = Lf, parts[4] = msh;
    S2_TA = Ta, S2_WA = Wa, S2_YL = Y;
    return L;
}

/* ---- eval ---- */
/* the eval's scoring runs on SR2_EVAL_THREADS (4) threads beside the forwards (the host part dominated: ~3 s a pair, one thread) */
typedef struct { const ssr_pair *q; float *y, *x, *t, *m; int64_t c; double sh; } s2_job;
static pthread_mutex_t EV_MU = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t EV_CV = PTHREAD_COND_INITIALIZER;
static int EV_RUN;
static double EV_R[2][2];   /* (kind: the residual target - mu, its RMS over the foreground in z units summed over pairs, pairs: SR2_FM_SIG) */
static void *s2_score_job(void *a)
{
    s2_job *j = a;
    const int64_t n = R4 * j->c;
    float *tr = malloc(sizeof(float) * (size_t)(n * n * n));
    ssr_tri(j->x, j->c, R4, tr);
    double v[12];
    double e2 = 0, ek = 0;
    const int64_t N = n + 2 * MG;
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++)
            for (int64_t d = 0; d < n; d++) {
                const int64_t q = ((a + MG) * N + b + MG) * N + d + MG;
                if (j->m[q]) e2 += pow(j->y[(a * n + b) * n + d] - j->t[q], 2), ek++;
            }
    sr_score(j->y, j->t, j->m, n, MG, 2, R4, j->sh, v), sr_score(tr, j->t, j->m, n, MG, 2, R4, j->sh, v + 6);
    pthread_mutex_lock(&EV_MU);
    sr_acc_add(j->q, v), EV_R[j->q->real != 0][0] += sqrt(e2 / fmax(ek, 1)), EV_R[j->q->real != 0][1]++;
    EV_RUN--;
    pthread_cond_broadcast(&EV_CV);
    pthread_mutex_unlock(&EV_MU);
    free(tr), free(j->y), free(j->x), free(j->t), free(j->m), free(j);
    return nullptr;
}
static int s2_eval_run(const ssr_pair *P, int np, int held, int max)
{
    const int64_t c = envi("SR2_EVALCROP", 48), n = R4 * c, N = n + 2 * MG, C = SC_, n3 = n * n * n, N3 = N * N * N, c3 = c * c * c;
    const int nth = envi("SR2_EVAL_THREADS", 4) < 1 ? 1 : envi("SR2_EVAL_THREADS", 4);
    s2_smp s;
    s2_alloc(&s, c);
    float *y = nt_host_alloc(sizeof(float) * (size_t)(2 * n3));
    float *xi = nt_host_alloc(sizeof(float) * (size_t)c3), *ci = nt_host_alloc(sizeof(float) * C * C * C), *um = nt_host_alloc(sizeof(float));
    int seen = 0;
    memset(EV_R, 0, sizeof EV_R);
    sr_acc_reset();
    free(s.w), s.w = nullptr;
    for (int i = 0; i < np && seen < max; i++) {
        if (P[i].held != held) continue;
        uint8_t *lr, *hr;
        if (s2_read(&P[i], &lr, &hr)) continue;
        double ml, sl, mh, sh;
        ssr_stats(lr, C * C * C, &ml, &sl), ssr_stats(hr, R4 * C * R4 * C * R4 * C, &mh, &sh);
        const int64_t o[3] = {(C - c) / 2, (C - c) / 2, (C - c) / 2};
        s2_crop(lr, hr, o, c, (const int[]){0, 1, 2}, 0, ml, sl, mh, sh, &s);
        memcpy(xi, s.x, sizeof(float) * (size_t)c3), memcpy(ci, s.ctx, sizeof(float) * C * C * C), *um = (float)P[i].um;
        nt_step_begin();
        NP.k = 0;
        nt out = sr2_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, c, c, c}, xi), nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, C, C, C}, ci),
                             nt_input_ref(NT_F32, 2, (int64_t[]){1, 1}, um));
        nt_out(out, y);
        nt_step_end();
        s2_job *jb = malloc(sizeof *jb);
        jb->q = &P[i], jb->c = c, jb->sh = sh;
        jb->y = malloc(sizeof(float) * (size_t)n3), jb->x = malloc(sizeof(float) * (size_t)c3), jb->t = malloc(sizeof(float) * (size_t)N3), jb->m = malloc(sizeof(float) * (size_t)N3);
        memcpy(jb->y, y, sizeof(float) * (size_t)n3), memcpy(jb->x, s.x, sizeof(float) * (size_t)c3);
        memcpy(jb->t, s.t, sizeof(float) * (size_t)N3), memcpy(jb->m, s.m, sizeof(float) * (size_t)N3);
        pthread_mutex_lock(&EV_MU);
        while (EV_RUN >= nth) pthread_cond_wait(&EV_CV, &EV_MU);
        EV_RUN++;
        pthread_mutex_unlock(&EV_MU);
        pthread_t th;
        pthread_create(&th, nullptr, s2_score_job, jb);
        pthread_detach(th);
        seen++;
        free(lr), free(hr);
    }
    pthread_mutex_lock(&EV_MU);
    while (EV_RUN > 0) pthread_cond_wait(&EV_CV, &EV_MU);
    pthread_mutex_unlock(&EV_MU);
    sr_acc_print("sr2", held);
    for (int k = 0; k < 2; k++)
        if (EV_R[k][1] > 0) printf("sr2 eval %s %s: residual RMS %.4f (z units, mean of %.0f pairs)\n", held ? "held" : "train", k ? "real" : "deg", EV_R[k][0] / EV_R[k][1], EV_R[k][1]);
    fflush(stdout);
    s2_free(&s), nt_host_free(y), nt_host_free(xi), nt_host_free(ci), nt_host_free(um);
    return seen ? 0 : -1;
}
static int s2_build(int64_t B, int64_t c)   /* (the parameters: one forward at the shape) */
{
    const int64_t C = SC_;
    float *x = nt_host_alloc(sizeof(float) * (size_t)(B * c * c * c)), *ci = nt_host_alloc(sizeof(float) * (size_t)(B * C * C * C)), *um = nt_host_alloc(sizeof(float) * (size_t)B);
    memset(x, 0, sizeof(float) * (size_t)(B * c * c * c)), memset(ci, 0, sizeof(float) * (size_t)(B * C * C * C));
    for (int64_t i = 0; i < B; i++) um[i] = 9.362f;
    nt_step_begin();
    NP.k = 0;
    NP.frozen = FM;
    nt o = sr2_forward(nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, c, c, c}, x), nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, C, C, C}, ci),
                       nt_input_ref(NT_F32, 2, (int64_t[]){B, 1}, um));
    NP.frozen = 0, FM_P0 = NP.n;
    if (FM) (void)fm_forward(chans(o, 0, 1), chans(o, 0, 1), S2_HF, S2_Z, nt_full(NT_F32, 2, (int64_t[]){B, 1}, 0.5));
    GAN_P0 = NP.ntr, GAN_K0 = NP.n;
    if (GANW > 0) (void)disc(chans(o, 0, 1), chans(o, 0, 1));
    nt_step_end();
    nt_host_free(x), nt_host_free(ci), nt_host_free(um);
    if (FM && getenv("SR2_MU") && *getenv("SR2_MU") && nt_load(getenv("SR2_MU"))) return fprintf(stderr, "sr2: SR2_MU %s: cannot load\n", getenv("SR2_MU")), -1;
    return 0;
}
static int s2_eval(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: SR2_CKPT=x.nwc %s eval INDEX [held|train] [max=400]\n", argv[0]), 2;
    ssr_pair *P;
    const int np = ssr_index(argv[2], &P);
    if (np <= 0) return 1;
    s2_build(1, envi("SR2_EVALCROP", 48));
    const char *ck = getenv("SR2_CKPT");
    if (!ck || !*ck || nt_load(ck)) return fprintf(stderr, "sr2 eval: SR2_CKPT %s: cannot load\n", ck ? ck : "(unset)"), 1;
    const int r = s2_eval_run(P, np, argc > 3 ? !strcmp(argv[3], "held") : 1, argc > 4 ? atoi(argv[4]) : 400);
    free(P);
    nt_free_all();
    return r ? 1 : 0;
}

/* ---- train: samples made ahead by worker threads (a ring of slots) ---- */
typedef struct {
    const ssr_pair *P;
    const int *tr;
    int ntr;
    int64_t c;
} s2_src;
static int s2_sample(const s2_src *S, uint64_t *sd, s2_smp *s)
{
    static const int PERM[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const int64_t C = SC_, c = S->c;
    uint8_t *lr = nullptr, *hr = nullptr;
    const ssr_pair *q = nullptr;
    for (int tries = 0; !hr; tries++) {
        if (tries == 20) return -1;
        q = &S->P[S->tr[rng(sd) % (uint64_t)S->ntr]];
        s2_read(q, &lr, &hr);
    }
    double ml, sl, mh, sh;
    ssr_stats(lr, C * C * C, &ml, &sl), ssr_stats(hr, R4 * C * R4 * C * R4 * C, &mh, &sh);
    const uint64_t span = (uint64_t)(C - c - 1);   /* (o in [1, C - c - 1]: the target's margin inside the pair) */
    const int64_t o3[3] = {1 + (int64_t)(rng(sd) % span), 1 + (int64_t)(rng(sd) % span), 1 + (int64_t)(rng(sd) % span)};
    s2_crop(lr, hr, o3, c, PERM[rng(sd) % 6], (int)(rng(sd) & 7), ml, sl, mh, sh, s);
    s->um = (float)q->um, s->real = (float)q->real;
    if (q->real && S2_REG > 0) {   /* (SR2_REG A: the real target registered to the input's trilinear by the best integer shift in -A..A) */
        const int64_t n = R4 * c, N = n + 2 * MG, N3 = N * N * N;
        float *y = malloc(sizeof *y * (size_t)(n * n * n)), *b = malloc(sizeof *b * (size_t)N3);
        int bs[3];
        ssr_tri(s->x, c, R4, y), sr_bestshift(y, s->t, s->m, n, MG, S2_REG, bs);
        if (bs[0] | bs[1] | bs[2])
            for (int k = 0; k < 3; k++) {
                float *v = k == 0 ? s->t : k == 1 ? s->m : s->w;
                if (!v) continue;
                for (int64_t a = 0; a < N; a++)
                    for (int64_t e = 0; e < N; e++)
                        for (int64_t d = 0; d < N; d++) {
                            const int64_t za = a + bs[0], ye = e + bs[1], xd = d + bs[2];
                            const int64_t A2 = za < 0 ? 0 : za >= N ? N - 1 : za, E2 = ye < 0 ? 0 : ye >= N ? N - 1 : ye, D2 = xd < 0 ? 0 : xd >= N ? N - 1 : xd;
                            b[(a * N + e) * N + d] = v[(A2 * N + E2) * N + D2];
                        }
                memcpy(v, b, sizeof *b * (size_t)N3);
            }
        free(y), free(b);
    }
    if (s->nz) gauss(sd, s->nz, R4 * c * R4 * c * R4 * c);
    free(lr), free(hr);
    return 0;
}
typedef struct {
    s2_smp s;
    int full, err;
} s2_slot;
typedef struct {
    const s2_src *S;
    s2_slot *sl;
    int ns, nw, head, tail, stop;
    uint64_t seed;
    pthread_t *th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} s2_q;
typedef struct { s2_q *q; int id; } s2_warg;
static void *s2_worker(void *a)
{
    s2_q *q = ((s2_warg *)a)->q;
    uint64_t sd = q->seed ^ (0x9e3779b97f4a7c15ull * (uint64_t)(((s2_warg *)a)->id + 1));
    free(a);
    for (;;) {
        pthread_mutex_lock(&q->mu);
        while (!q->stop && q->tail - q->head >= q->ns) pthread_cond_wait(&q->cv, &q->mu);
        if (q->stop) return pthread_mutex_unlock(&q->mu), nullptr;
        s2_slot *e = &q->sl[q->tail++ % q->ns];
        pthread_mutex_unlock(&q->mu);
        const int err = s2_sample(q->S, &sd, &e->s);
        pthread_mutex_lock(&q->mu);
        e->err = err, e->full = 1;
        pthread_cond_broadcast(&q->cv);
        pthread_mutex_unlock(&q->mu);
    }
}
static void s2_qstart(s2_q *q, const s2_src *S, int nw, int ns, uint64_t seed)
{
    q->S = S, q->nw = nw, q->ns = ns, q->seed = seed, q->sl = calloc((size_t)ns, sizeof *q->sl), q->th = malloc(sizeof *q->th * (size_t)nw);
    for (int i = 0; i < ns; i++) s2_alloc(&q->sl[i].s, S->c);
    pthread_mutex_init(&q->mu, nullptr), pthread_cond_init(&q->cv, nullptr);
    for (int i = 0; i < nw; i++) {
        s2_warg *a = malloc(sizeof *a);
        a->q = q, a->id = i;
        pthread_create(&q->th[i], nullptr, s2_worker, a);
    }
}
/* the next sample into the batch's buffers at b */
static int s2_pop(s2_q *q, int64_t b, float *x, float *ci, float *t, float *m, float *w, float *um, float *real, float *nz)
{
    const int64_t c = q->S->c, c3 = c * c * c, C3 = (int64_t)SC_ * SC_ * SC_, N = R4 * c + 2 * MG, N3 = N * N * N;
    pthread_mutex_lock(&q->mu);
    s2_slot *e = &q->sl[q->head % q->ns];
    while (!e->full) pthread_cond_wait(&q->cv, &q->mu);
    pthread_mutex_unlock(&q->mu);
    const int err = e->err;
    if (!err) {
        memcpy(x + b * c3, e->s.x, sizeof(float) * (size_t)c3), memcpy(ci + b * C3, e->s.ctx, sizeof(float) * (size_t)C3);
        memcpy(t + b * N3, e->s.t, sizeof(float) * (size_t)N3), memcpy(m + b * N3, e->s.m, sizeof(float) * (size_t)N3);
        memcpy(w + b * N3, e->s.w, sizeof(float) * (size_t)N3), um[b] = e->s.um, real[b] = e->s.real;
        if (nz) memcpy(nz + b * R4 * c * R4 * c * R4 * c, e->s.nz, sizeof(float) * (size_t)(R4 * c * R4 * c * R4 * c));
    }
    pthread_mutex_lock(&q->mu);
    e->full = 0, q->head++;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    return err;
}
static void s2_qstop(s2_q *q)
{
    if (!q->th) return;
    pthread_mutex_lock(&q->mu);
    q->stop = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    for (int i = 0; i < q->nw; i++) pthread_join(q->th[i], nullptr);
    for (int i = 0; i < q->ns; i++) s2_free(&q->sl[i].s);
    free(q->sl), free(q->th), q->th = nullptr;
}
static int s2_train(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: %s train INDEX OUTDIR [steps=20000]\n", argv[0]), 2;
    ssr_pair *P;
    const int np = ssr_index(argv[2], &P);
    if (np <= 0) return 1;
    int *tr = malloc(sizeof *tr * (size_t)np), ntr = 0, nheld = 0, nreal = 0;
    for (int i = 0; i < np; i++)
        if (P[i].held) nheld++;
        else tr[ntr++] = i, nreal += P[i].real;
    if (!ntr) return fprintf(stderr, "sr2 train: no train pairs in %s\n", argv[2]), 1;
    if (mkdir(argv[3], 0755) && errno != EEXIST) return fprintf(stderr, "sr2: cannot make %s\n", argv[3]), 1;
    const int steps = argc > 4 ? atoi(argv[4]) : 20000, B = envi("SR2_B", 4), shift = envi("SR2_SHIFT", 0);
    S2_REG = envi("SR2_REG", 0);
    const int64_t C = SC_, c = envi("SR2_CROP", 32), n = R4 * c, N = n + 2 * MG, c3 = c * c * c, N3 = N * N * N, C3 = C * C * C;
    const int sv = envi("SR2_SAVE", 2000), ev = envi("SR2_EVAL", 2000);
    const double lr0 = envd("SR2_LR", 3e-4);
    if (c % 8 || c > C - 2 || B < 1 || shift < 0 || shift > MG)
        return fprintf(stderr, "sr2 train: SR2_CROP %lld (a multiple of 8, at most %lld), SR2_B %d, SR2_SHIFT %d (0..%d)\n", (long long)c, (long long)C - 2, B, shift, MG), 2;
    float *x = nt_host_alloc(sizeof(float) * (size_t)(B * c3)), *ci = nt_host_alloc(sizeof(float) * (size_t)(B * C3));
    float *t = nt_host_alloc(sizeof(float) * (size_t)(B * N3)), *m = nt_host_alloc(sizeof(float) * (size_t)(B * N3)), *w = nt_host_alloc(sizeof(float) * (size_t)(B * N3));
    float *um = nt_host_alloc(sizeof(float) * (size_t)B), *real = nt_host_alloc(sizeof(float) * (size_t)B), *lv = nt_host_alloc(sizeof(float) * 6);
    if (FM && !(getenv("SR2_MU") && *getenv("SR2_MU"))) return fprintf(stderr, "sr2 train: SR2_FM=1 needs SR2_MU (the mean net)\n"), 2;
    GANW = envd("SR2_GAN", 0);
    if (s2_build(B, c)) return 1;
    nt_opt o = {0}, od = {0};
    nt_opt_init(&o, NT_ADAMW, GANW > 0 ? GAN_P0 : NP.ntr, NP.tr);
    if (GANW > 0) {
        nt_opt_init(&od, NT_ADAMW, NP.ntr - GAN_P0, NP.tr + GAN_P0);
        od.lr = envd("SR2_DLR", 1e-4), od.beta1 = 0.5, od.beta2 = 0.99;
        const char *in = getenv("SR2_INIT");
        if (!in || !*in || nt_load(in)) return fprintf(stderr, "sr2 train: SR2_GAN needs SR2_INIT, a mean net checkpoint\n"), 2;
    }
    o.lr = lr0, o.wd = 1e-4;
    if (getenv("SR2_CKPT") && *getenv("SR2_CKPT") && nt_load_opt(getenv("SR2_CKPT"), &o)) return fprintf(stderr, "sr2 train: SR2_CKPT: cannot load\n"), 1;
    printf("sr2 train: widths %d %d %d %d, film %d attn %d, shift %d reg %d, %d train (%d real) / %d held pairs, B %d crop %lld^3 -> %lld^3, lr %.3g, "
           "%d steps, %.2fM parameters; weights nll %g grad %g fft %g air %g edge %g\n",
           S2.w[0], S2.w[1], S2.w[2], S2.w[3], S2.film, S2.attn, shift, S2_REG, ntr, nreal, nheld, B, (long long)c, (long long)n, lr0, steps, (double)NP.count / 1e6,
           envd("SR2_NLLW", 0.1), envd("SR2_GRADW", 0), envd("SR2_FFTW", 0), envd("SR2_AIR", 0.25), envd("SR2_EDGEW", 2));
    fflush(stdout);
    const uint64_t seed = getenv("SR2_SEED") ? strtoull(getenv("SR2_SEED"), nullptr, 10) : 0x5eed5eedull;
    const int nw = envi("SR2_WORKERS", 6) < 1 ? 1 : envi("SR2_WORKERS", 6);
    s2_src SS = {P, tr, ntr, c};
    s2_q Q = {0};
    s2_qstart(&Q, &SS, nw, 2 * nw + B, seed ^ (uint64_t)o.t * 0x2545f4914f6cdd1dull);
    double acc[6] = {0}, t0 = now(), tio = 0;
    float *tt = nt_host_alloc(sizeof(float) * (size_t)B), *nz = FM ? nt_host_alloc(sizeof(float) * (size_t)(B * n * n * n)) : nullptr;
    uint64_t fs = seed ^ 0xf10f10f10ull ^ (uint64_t)o.t;
    int nl = 0, nrep = 0;
    char path[800];
    for (int it = (int)o.t; it < steps; it++) {
        const double ti = now();
        for (int b = 0; b < B; b++)
            if (s2_pop(&Q, b, x, ci, t, m, w, um, real, nz)) return fprintf(stderr, "sr2 train: 20 unreadable pairs in a row\n"), s2_qstop(&Q), 1;
        tio += now() - ti;
        const double wu = it < 500 ? (it + 1) / 500.0 : 1, f = (double)(it > 500 ? it - 500 : 0) / fmax(steps - 500, 1);
        o.lr = lr0 * wu * (0.05 + 0.95 * 0.5 * (1 + cos(M_PI * f)));
        nt_step_begin();
        NP.k = 0;
        nt out = sr2_forward(nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, c, c, c}, x), nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, C, C, C}, ci),
                             nt_input_ref(NT_F32, 2, (int64_t[]){B, 1}, um));
        const int64_t ts[5] = {B, 1, N, N, N};
        nt parts[5];
        nt L = s2_loss(FM ? nt_detach(out) : out, nt_input_ref(NT_F32, 5, ts, t), nt_input_ref(NT_F32, 5, ts, w), nt_input_ref(NT_F32, 5, ts, m),
                       nt_input_ref(NT_F32, 1, (int64_t[]){B}, real), shift, parts);
        if (FM) {   /* (the flow loss: the weighted MSE of the velocity at a random t, on the aligned residual) */
            for (int b = 0; b < B; b++) tt[b] = (float)((double)(rng(&fs) >> 11) / 9007199254740992.0);
            const int64_t hs[5] = {B, 1, n, n, n};
            nt r1 = nt_detach(nt_sub(S2_TA, S2_YL)), r0 = nt_muls(nt_input_ref(NT_F32, 5, hs, nz), envd("SR2_FM_SIG", 0.5));
            nt T1 = nt_input_ref(NT_F32, 2, (int64_t[]){B, 1}, tt), tb = nt_reshape(T1, 5, (int64_t[]){B, 1, 1, 1, 1});
            nt rt = nt_add(nt_mul(r0, nt_sub(nt_const(1), tb)), nt_mul(r1, tb));
            nt v = fm_forward(rt, S2_YL, S2_HF, S2_Z, T1);
            L = nt_div(nt_sum_all(nt_mul(nt_square(nt_sub(v, nt_sub(r1, r0))), S2_WA)), nt_adds(nt_sum_all(S2_WA), 1e-3));
            parts[1] = L;
        }
        if (GANW > 0) {   /* (RaLSGAN: the generator's term into L; the discriminator's own loss and step) */
            nt lu = tri(nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, c, c, c}, x), 4);   /* (real and fake through the same parameters) */
            NP.k = GAN_K0;
            nt cr = disc(S2_TA, lu);
            NP.k = GAN_K0;
            nt cf = disc(S2_YL, lu);
            nt mr = nt_mean_all(cr), mf = nt_mean_all(cf);
            nt Lg = nt_mul(nt_add(lsq(nt_sub(cr, mf), -1), lsq(nt_sub(cf, mr), 1)), nt_const(0.5));
            NP.k = GAN_K0;
            nt dr = disc(S2_TA, lu);
            NP.k = GAN_K0;
            nt df = disc(nt_detach(S2_YL), lu);
            nt dmr = nt_mean_all(dr), dmf = nt_mean_all(df);
            nt Ld = nt_mul(nt_add(lsq(nt_sub(dr, dmf), 1), lsq(nt_sub(df, dmr), -1)), nt_const(0.5));
            L = nt_add(L, nt_muls(Lg, GANW));
            parts[2] = Lg, parts[3] = Ld;
            nt *gd = malloc((size_t)(NP.ntr - GAN_P0) * sizeof *gd);
            nt_grad(Ld, NP.ntr - GAN_P0, NP.tr + GAN_P0, gd);
            nt_opt_step(&od, gd);
            free(gd);
        }
        nt *g = malloc((size_t)NP.ntr * sizeof *g);
        nt_grad(L, GANW > 0 ? GAN_P0 : NP.ntr, NP.tr, g);
        nt_opt_step(&o, g);
        free(g);
        nt_out(nt_concat(6, (nt[]){nt_reshape(L, 1, (int64_t[]){1}), nt_reshape(parts[0], 1, (int64_t[]){1}), nt_reshape(parts[1], 1, (int64_t[]){1}),
                                   nt_reshape(parts[2], 1, (int64_t[]){1}), nt_reshape(parts[3], 1, (int64_t[]){1}), nt_reshape(parts[4], 1, (int64_t[]){1})}, 0), lv);
        nt_step_end();
        if (isfinite(lv[0])) {
            for (int k = 0; k < 6; k++) acc[k] += lv[k];
            nl++;
        } else if (nrep++ < 20) fprintf(stderr, "sr2 train: step %d: loss %g\n", it + 1, (double)lv[0]);
        if ((it + 1) % 100 == 0 || it + 1 == steps) {
            printf("step %d loss %.4f (charb %.4f nll %.4f grad %.4f fft %.4f shift %.2f) lr %.3g %.0f ms/step (data %.0f)\n", it + 1, acc[0] / fmax(nl, 1),
                   acc[1] / fmax(nl, 1), acc[2] / fmax(nl, 1), acc[3] / fmax(nl, 1), acc[4] / fmax(nl, 1), acc[5] / fmax(nl, 1), o.lr, (now() - t0) * 10, tio * 10);
            fflush(stdout);
            memset(acc, 0, sizeof acc), nl = 0, t0 = now(), tio = 0;
        }
        if ((it + 1) % sv == 0 || it + 1 == steps) {
            snprintf(path, sizeof path, it + 1 == steps ? "%s/last.nwc" : "%s/ckpt-%d.nwc", argv[3], it + 1);
            if (nt_save_opt(path, &o)) return fprintf(stderr, "sr2 train: cannot save %s\n", path), s2_qstop(&Q), 1;
        }
        if (nheld && ev > 0 && ((it + 1) % ev == 0 || it + 1 == steps)) {
            printf("eval at step %d:\n", it + 1);
            s2_eval_run(P, np, 1, envi("SR2_EVALN", 400));
            t0 = now();
        }
    }
    s2_qstop(&Q);
    nt_opt_free(&o);
    free(P), free(tr);
    nt_free_all();
    return 0;
}
/* ---- fmeval: the flow model's samples on the held pairs ----
   sr2 fmeval INDEX [held|train] [max=400] (SR2_MU, SR2_CKPT the flow model's checkpoint; SR2_FM_K, SR2_FM_N (4) samples, SR2_DC):
   per kind and scroll the scores (sr_score) of mu, of one sample and of the samples' mean, the samples' std over the foreground
   (the "invented" share: 0 for mu) and its ratio to mu's error */
static void blur1(float *v, const int64_t *sh, int ax, double sg)   /* in place, edge-clamped */
{
    const int r = (int)ceil(3 * sg);
    float k[32], sum = 0;
    for (int i = -r; i <= r; i++) sum += k[i + r] = expf(-0.5f * (float)(i * i) / (float)(sg * sg));
    for (int i = 0; i <= 2 * r; i++) k[i] /= sum;
    const int64_t n = sh[ax], st = ax == 0 ? sh[1] * sh[2] : ax == 1 ? sh[2] : 1, tot = sh[0] * sh[1] * sh[2];
    float *line = malloc(sizeof *line * (size_t)n);
    for (int64_t base = 0; base < tot; base++) {
        if ((base / st) % n) continue;   /* (the line's first voxel) */
        for (int64_t i = 0; i < n; i++) line[i] = v[base + i * st];
        for (int64_t i = 0; i < n; i++) {
            float a = 0;
            for (int j = -r; j <= r; j++) a += k[j + r] * line[i + j < 0 ? 0 : i + j >= n ? n - 1 : i + j];
            v[base + i * st] = a;
        }
    }
    free(line);
}
static void degr(const float *x, int64_t c, float *o)   /* degmodel-v1's linear part: 4^3 mean, then Gaussian (0.8, 0.6, 0.6) */
{
    const int64_t n = R4 * c;
    for (int64_t a = 0; a < c; a++)
        for (int64_t b = 0; b < c; b++)
            for (int64_t d = 0; d < c; d++) {
                float s = 0;
                for (int i = 0; i < 64; i++) s += x[((R4 * a + i / 16) * n + R4 * b + i / 4 % 4) * n + R4 * d + i % 4];
                o[(a * c + b) * c + d] = s / 64;
            }
    const int64_t sh[3] = {c, c, c};
    blur1(o, sh, 0, 0.8), blur1(o, sh, 1, 0.6), blur1(o, sh, 2, 0.6);
}
/* one flow sample r (n^3, n = 4c) for the input xi (c^3) given the mean net's mu, its head features hf [16][n^3] and code zc (or null):
   noise, SR2_FM_K Euler steps, each followed (SR2_DC) by the back-projection r -= SR2_DC_L up4(blur(D(mu + r) - (a xi + b))) with
   a D(mu) + b fitted to xi. Buffers: r, v (n^3, host-allocated), xs (n^3), dl, dm (c^3) */
static void fm_sample(const float *xi, int64_t c, const float *mu, float *hf, float *zc, float *r, float *v, float *xs, float *dl, float *dm, uint64_t *sd)
{
    const int64_t n = R4 * c, n3 = n * n * n, c3 = c * c * c;
    const int K = envi("SR2_FM_K", 8), dc = envi("SR2_DC", 1);
    const double sig = envd("SR2_FM_SIG", 0.5), lam = envd("SR2_DC_L", 1);
    static float *tt;
    if (!tt) tt = nt_host_alloc(sizeof(float));
    degr(mu, c, dm);
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int64_t j = 0; j < c3; j++) sx += xi[j], sy += dm[j], sxx += (double)xi[j] * xi[j], sxy += (double)xi[j] * dm[j];
    const double ga = (sxy - sx * sy / (double)c3) / fmax(sxx - sx * sx / (double)c3, 1e-9), gb = (sy - ga * sx) / (double)c3;
    gauss(sd, r, n3);
    for (int64_t j = 0; j < n3; j++) r[j] *= (float)sig;
    for (int st = 0; st < K; st++) {
        *tt = (float)st / (float)K;
        nt_step_begin();
        NP.k = FM_P0;   /* (the flow model's parameters: after the mean net's) */
        const int64_t hs[5] = {1, 1, n, n, n};
        nt_out(fm_forward(nt_input_ref(NT_F32, 5, hs, r), nt_input_ref(NT_F32, 5, hs, mu), nt_input_ref(NT_F32, 5, (int64_t[]){1, s2_hf(), n, n, n}, hf),
                          zc ? nt_input_ref(NT_F32, 2, (int64_t[]){1, 64}, zc) : nullptr, nt_input_ref(NT_F32, 2, (int64_t[]){1, 1}, tt)), v);
        nt_step_end();
        for (int64_t j = 0; j < n3; j++) r[j] += v[j] / (float)K;
        if (!dc) continue;
        for (int64_t j = 0; j < n3; j++) xs[j] = mu[j] + r[j];
        degr(xs, c, dl);
        for (int64_t j = 0; j < c3; j++) dl[j] -= (float)(ga * xi[j] + gb);
        const int64_t sh3[3] = {c, c, c};
        blur1(dl, sh3, 0, 0.8), blur1(dl, sh3, 1, 0.6), blur1(dl, sh3, 2, 0.6);
        for (int64_t a = 0; a < n; a++)
            for (int64_t b = 0; b < n; b++)
                for (int64_t d = 0; d < n; d++) r[(a * n + b) * n + d] -= (float)lam * dl[((a / R4) * c + b / R4) * c + d / R4];
    }
}
static int s2_fm_eval(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: SR2_MU=mu.nwc SR2_CKPT=fm.nwc %s fmeval INDEX [held|train] [max=400]\n", argv[0]), 2;
    ssr_pair *P;
    const int np = ssr_index(argv[2], &P);
    if (np <= 0) return 1;
    FM = 1;
    const int64_t c = envi("SR2_EVALCROP", 48), n = R4 * c, n3 = n * n * n, c3 = c * c * c, C = SC_;
    if (s2_build(1, c)) return 1;
    const char *ck = getenv("SR2_CKPT");
    if (!ck || !*ck || nt_load(ck)) return fprintf(stderr, "sr2 fmeval: SR2_CKPT %s: cannot load\n", ck ? ck : "(unset)"), 1;
    const int held = argc > 3 ? !strcmp(argv[3], "held") : 1, max = argc > 4 ? atoi(argv[4]) : 400, K = envi("SR2_FM_K", 8), NS = envi("SR2_FM_N", 4), dc = envi("SR2_DC", 1);
    s2_smp s;
    s2_alloc(&s, c);
    float *y = nt_host_alloc(sizeof(float) * (size_t)(2 * n3)), *hf = nt_host_alloc(sizeof(float) * (size_t)(s2_hf() * n3)), *zc = nt_host_alloc(sizeof(float) * 64);
    float *xi = nt_host_alloc(sizeof(float) * (size_t)c3), *ci = nt_host_alloc(sizeof(float) * (size_t)(C * C * C)), *um = nt_host_alloc(sizeof(float) * 2);
    float *r = nt_host_alloc(sizeof(float) * (size_t)n3), *v = nt_host_alloc(sizeof(float) * (size_t)n3), *mu = malloc(sizeof(float) * (size_t)n3);
    float *xs = malloc(sizeof(float) * (size_t)n3), *sm = malloc(sizeof(float) * (size_t)n3), *sq = malloc(sizeof(float) * (size_t)n3);
    float *dl = malloc(sizeof(float) * (size_t)c3), *dm = malloc(sizeof(float) * (size_t)c3);
    double cs[3][2] = {{0}};   /* (kind: the samples' std, mu's RMS error, over the foreground) */
    int cn[2] = {0}, seen = 0;
    uint64_t sd = 0x5a5a5eedull;
    for (int pass = 0; pass < 3; pass++) {   /* (0: mu, 1: a sample, 2: the samples' mean; the accumulators printed per pass) */
        sr_acc_reset(), seen = 0;
        for (int i = 0; i < np && seen < max; i++) {
            if (P[i].held != held) continue;
            uint8_t *lr, *hr;
            if (s2_read(&P[i], &lr, &hr)) continue;
            double ml, sl, mh, sh;
            ssr_stats(lr, C * C * C, &ml, &sl), ssr_stats(hr, R4 * C * R4 * C * R4 * C, &mh, &sh);
            const int64_t o[3] = {(C - c) / 2, (C - c) / 2, (C - c) / 2};
            s2_crop(lr, hr, o, c, (const int[]){0, 1, 2}, 0, ml, sl, mh, sh, &s);
            memcpy(xi, s.x, sizeof(float) * (size_t)c3), memcpy(ci, s.ctx, sizeof(float) * (size_t)(C * C * C)), um[0] = (float)P[i].um;
            nt_step_begin();
            NP.k = 0;
            nt out = sr2_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, c, c, c}, xi), nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, C, C, C}, ci),
                                 nt_input_ref(NT_F32, 2, (int64_t[]){1, 1}, um));
            nt_out(out, y), nt_out(S2_HF, hf);
            if (S2_Z) nt_out(S2_Z, zc);
            nt_step_end();
            memcpy(mu, y, sizeof(float) * (size_t)n3);
            double a12[12];
            if (pass == 0) {
                ssr_tri(s.x, c, R4, xs);
                sr_score(mu, s.t, s.m, n, MG, 2, R4, sh, a12), sr_score(xs, s.t, s.m, n, MG, 2, R4, sh, a12 + 6);
                sr_acc_add(&P[i], a12), seen++, free(lr), free(hr);
                continue;
            }
            memset(sm, 0, sizeof(float) * (size_t)n3), memset(sq, 0, sizeof(float) * (size_t)n3);
            const int ns = pass == 1 ? 1 : NS;
            for (int k = 0; k < ns; k++) {
                fm_sample(xi, c, mu, hf, S2_Z ? zc : nullptr, r, v, xs, dl, dm, &sd);
                for (int64_t j = 0; j < n3; j++) sm[j] += r[j], sq[j] += r[j] * r[j];
            }
            for (int64_t j = 0; j < n3; j++) xs[j] = mu[j] + sm[j] / (float)ns;
            ssr_tri(s.x, c, R4, v);
            sr_score(xs, s.t, s.m, n, MG, 2, R4, sh, a12), sr_score(v, s.t, s.m, n, MG, 2, R4, sh, a12 + 6);
            sr_acc_add(&P[i], a12);
            if (pass == 2) {   /* the samples' std and mu's RMS error over the target's foreground (centre) */
                double ss = 0, ee = 0, kk = 0;
                const int64_t N = n + 2 * MG;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        for (int64_t d = 0; d < n; d++) {
                            const int64_t j = (a * n + b) * n + d, q = ((a + MG) * N + b + MG) * N + d + MG;
                            if (!s.m[q]) continue;
                            const double mm = sm[j] / ns;
                            ss += fmax(sq[j] / ns - mm * mm, 0), ee += pow(mu[j] - s.t[q], 2), kk++;
                        }
                const int kd = P[i].real;
                cs[kd][0] += sqrt(ss / fmax(kk, 1)), cs[kd][1] += sqrt(ee / fmax(kk, 1)), cn[kd]++;
            }
            seen++, free(lr), free(hr);
        }
        sr_acc_print(pass == 0 ? "sr2-mu" : pass == 1 ? "sr2-fm1" : "sr2-fmmean", held);
    }
    for (int k = 0; k < 2; k++)
        if (cn[k]) printf("sr2 fmeval %s: %d pairs: samples' std %.4f vs mu's RMS error %.4f (z units; %d samples, %d steps, dc %d)\n", k ? "real" : "deg", cn[k],
                          cs[k][0] / cn[k], cs[k][1] / cn[k], NS, K, dc);
    fflush(stdout);
    free(P), nt_free_all();
    return 0;
}

/* ---- upscale (srupscale.h, scrollsr's): sr2 upscale IN.zarr OUT.zarr [tile=64 overlap=16 [z y x d h w]] [--down ..] [--u8 | --vc Q], SR2_CKPT;
   tiles a multiple of 8 (64: the encoder's context the size it trained at, the tile itself); SR2_UM the input's voxel size (9.362) */
static int s2_weights(void)
{
    const char *c = getenv("SR2_CKPT");
    if (getenv("SR2_RANDOM") && atoi(getenv("SR2_RANDOM"))) return 0;
    return c && *c && !nt_load(c) ? 0 : (fprintf(stderr, "sr2: SR2_CKPT %s: cannot load\n", c ? c : "(unset)"), -1);
}
static nt s2_tile(nt x) { return chans(sr2_forward(x, x, nt_full(NT_F32, 2, (int64_t[]){1, 1}, envd("SR2_UM", 9.362))), 0, 1); }
/* SR2_FM=1 (SR2_CKPT the flow model's checkpoint: it holds the mean net too): the tile's output is mu plus one flow sample
   (SR2_FM_N > 1: the mean of that many) */
static void s2_tile_host(float *tin, int64_t T, float *tout)
{
    const int64_t n = R4 * T, n3 = n * n * n, c3 = T * T * T;
    if (!FM) {
        nt_step_begin();
        NP.k = 0;
        nt_out(s2_tile(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin)), tout);
        nt_step_end();
        return;
    }
    static float *y, *hf, *zc, *um, *mu, *r, *v, *xs, *dl, *dm;
    static int64_t at;
    static uint64_t sd = 0x5a5a5eedull;
    if (at != T) {   /* (the buffers, kept for the run) */
        at = T, y = nt_host_alloc(sizeof(float) * (size_t)(2 * n3)), hf = nt_host_alloc(sizeof(float) * (size_t)(s2_hf() * n3)), zc = nt_host_alloc(sizeof(float) * 64);
        um = nt_host_alloc(sizeof(float)), mu = nt_host_alloc(sizeof(float) * (size_t)n3), r = nt_host_alloc(sizeof(float) * (size_t)n3), v = nt_host_alloc(sizeof(float) * (size_t)n3);
        xs = malloc(sizeof(float) * (size_t)n3), dl = malloc(sizeof(float) * (size_t)c3), dm = malloc(sizeof(float) * (size_t)c3);
    }
    *um = (float)envd("SR2_UM", 9.362);
    nt_step_begin();
    NP.k = 0;
    nt x = nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, T, T, T}, tin);
    nt out = sr2_forward(x, x, nt_input_ref(NT_F32, 2, (int64_t[]){1, 1}, um));
    nt_out(out, y), nt_out(S2_HF, hf);
    if (S2_Z) nt_out(S2_Z, zc);
    if (!FM_P0) FM_P0 = NP.n;   /* (the first tile builds the parameters: the flow model's after the mean net's) */
    nt_step_end();
    memcpy(mu, y, sizeof(float) * (size_t)n3);
    const int ns = envi("SR2_FM_N", 1) < 1 ? 1 : envi("SR2_FM_N", 1);
    memset(tout, 0, sizeof(float) * (size_t)n3);
    for (int k = 0; k < ns; k++) {
        fm_sample(tin, T, mu, hf, S2_Z ? zc : nullptr, r, v, xs, dl, dm, &sd);
        for (int64_t j = 0; j < n3; j++) tout[j] += (mu[j] + r[j]) / (float)ns;
    }
}
#define SRU_SCALE R4
#define SRU_TILE s2_tile_host
#define SRU_WEIGHTS() s2_weights()
#define SRU_HAVE_WEIGHTS getenv("SR2_CKPT") || getenv("SR2_RANDOM")
#include "srupscale.h"

static int sr2_main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "upscale")) {
        int64_t T = argc > 4 && argv[4][0] != '-' ? atoll(argv[4]) : 64;
        if (T % 8) return fprintf(stderr, "sr2 upscale: tile %lld: a multiple of 8\n", (long long)T), 2;
        char t[24], o[24], *av[40];
        int ac = 0;   /* (srupscale.h's defaults are scrollsr's 96 / 24: sr2's 64 / 16 passed when not given) */
        for (int i = 0; i < argc && ac < 36; i++) av[ac++] = argv[i];
        if (argc <= 4 || argv[4][0] == '-') {
            snprintf(t, sizeof t, "64"), snprintf(o, sizeof o, "16");
            for (int i = ac; i > 4; i--) av[i + 1] = av[i - 1];
            av[4] = t, av[5] = o, ac += 2;
        }
        return sr2_cfg(), ssr_upscale(ac, av);
    }
    const int num = argc > 2 && argv[2][0] >= '0' && argv[2][0] <= '9';   /* (train [steps [P]]: net.h's synthetic step, the smoke's) */
    if (argc > 3 && !num && !strcmp(argv[1], "train")) return sr2_cfg(), s2_train(argc, argv);
    if (argc > 3 && !strcmp(argv[1], "pairdump")) {   /* sr2 pairdump INDEX OUTDIR [deg]: the held real (or deg) pairs' raw u8 cubes, OUTDIR/K.lr / K.hr */
        const int want = !(argc > 4 && !strcmp(argv[4], "deg"));
        ssr_pair *P = nullptr;
        const int np = ssr_index(argv[2], &P);
        for (int i = 0, k = 0; i < np; i++) {
            if (!P[i].held || P[i].real != want) continue;
            uint8_t *lr, *hr;
            if (!s2_read(&P[i], &lr, &hr)) {
                char o[700];
                snprintf(o, sizeof o, "%s/%d.lr", argv[3], k);
                FILE *f = fopen(o, "wb");
                if (f) fwrite(lr, 1, (size_t)(SC_ * SC_ * SC_), f), fclose(f);
                snprintf(o, sizeof o, "%s/%d.hr", argv[3], k);
                f = fopen(o, "wb");
                if (f) fwrite(hr, 1, (size_t)(R4 * SC_ * R4 * SC_ * R4 * SC_), f), fclose(f);
                printf("%d\t%s\t%s\n", k++, P[i].scroll, P[i].dir);
            }
            free(lr), free(hr);
        }
        return free(P), 0;
    }
    if (argc > 1 && !strcmp(argv[1], "eval")) return sr2_cfg(), s2_eval(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "fmeval")) return sr2_cfg(), s2_fm_eval(argc, argv);
    return -1;
}
