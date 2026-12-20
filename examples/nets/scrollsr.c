/* scrollsr: 2x CT super-resolution of scroll volumes, a port of Scroll-Super-Resolution's UNet3DRestorer
   (https://github.com/JasonW25/Scroll-Super-Resolution, commit 4c9eaf6, upscaler/model.py; MIT License, Copyright (c) its
   authors: the architecture, the DoG input filter and the Hann-tiled upscale_volume are theirs, and their checkpoints
   (weights/r7_clean, r10_v3_surfanom, r7_lite32, r7_lite16 .pt) load as they are: NET_PT=<file>.pt).
   A z-scored volume [N][1][D][H][W] (D H W multiples of 4) -> [N][1][2D][2H][2W]: the input and its 5-term
   difference-of-Gaussians sharpening (separable blurs, replicate padding) as 2 channels; a 3-level U-Net of ConvBlock3D
   (conv3 GN SiLU conv3 GN SiLU, GN of 8 groups; with res_block a 1^3 skip), 2^3 average pools down, trilinear 2x up and
   concatenation; the head trilinear-upsamples the features ('tri'; 'shuffle': a conv3 to 8x the channels and a voxel shuffle)
   into a ConvBlock3D (up2_skip: with the input upsampled), and adds a 1^3 conv of them to the upsampled input.
   The configuration is the checkpoint's ("config": base_ch, head, res_block, up2_blocks, up2_skip, in_ch / use_dog); without
   NET_PT: SSR_BASE (48), SSR_HEAD (tri). Real: 96^3 tiles, overlap 24.
   sr4 (scale 4: the checkpoint's config "scale", else SSR_SCALE=4): after the up2 stage a second of the same form ("expand4"
   with the shuffle head, "up4"), the base trilinear 4x; mega2's 9 um -> 2.4 um input path (mega docs/plan.md S0).
   Modes besides the harness': train / eval on sr pairs (below, before ssr_main); build/examples/nets/scrollsr upscale IN OUT [tile=96 overlap=24 [z y x d h w]] [--down 2|4] (NET_PT required;
   the output at the scale, --down a divisor of it)
   upscales the zarr array IN (or a box of it) the way upscale_volume does - z-scored by the statistics of its voxels > 0,
   tiles Hann-weighted and summed, the result z-scored and given the input's scale back - into OUT, an f32 zarr v2 array
   (zstd chunks of 128^3), streamed: memory 2 tiles deep at 2x; --down 2 mean-pools it back to the input's grid as it goes (the
   2x volume never stored); --u8: u8 values, rounded and clipped to 0..255. SSR_CMP=<another OUT> prints the difference to it. */
#define NET_NAME "scrollsr"
#define NET_PT_DICT "state_dict"
#define NET_MAIN_EXTRA ssr_main
#include "net.h"
#include "nt_data.h"
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <zstd.h>
#include "volcomp.h"

static struct {
    int init, base, in_ch, shuffle, res, up2_blocks, up2_skip, scale;
} SC;

/* a number or boolean of the JSON object text j (no nesting needed: the config is flat) */
static int jval(const char *j, const char *key, int def)
{
    char k[64];
    snprintf(k, sizeof k, "\"%s\"", key);
    const char *p = j ? strstr(j, k) : nullptr;
    if (!p || !(p = strchr(p + strlen(k), ':'))) return def;
    while (*++p == ' ') {}
    return !strncmp(p, "true", 4) ? 1 : !strncmp(p, "false", 5) ? 0 : *p == '-' || (*p >= '0' && *p <= '9') ? atoi(p) : def;
}
static void ssr_cfg(void)
{
    if (SC.init) return;
    SC.init = 1;
    const char *f = getenv("NET_PT") && *getenv("NET_PT") ? getenv("NET_PT") : getenv("SSR_INIT");   /* (SSR_INIT: train's init, its config too) */
    char *j = f && *f ? nt_pt_json(f, "config") : nullptr;
    if (f && *f && !j) fprintf(stderr, "scrollsr: %s has no config; defaults\n", f);
    SC.base = jval(j, "base_ch", getenv("SSR_BASE") ? atoi(getenv("SSR_BASE")) : 48);
    SC.in_ch = jval(j, "in_ch", jval(j, "use_dog", 1) ? 2 : 1);
    const char *h = j ? strstr(j, "\"head\"") : nullptr;
    SC.shuffle = h ? strstr(h, "\"shuffle\"") == strchr(h + 6, '"') : getenv("SSR_HEAD") && !strcmp(getenv("SSR_HEAD"), "shuffle");
    SC.res = jval(j, "res_block", 0), SC.up2_blocks = jval(j, "up2_blocks", 1), SC.up2_skip = jval(j, "up2_skip", 0);
    SC.scale = getenv("SSR_SCALE") ? atoi(getenv("SSR_SCALE")) : jval(j, "scale", 2);   /* (SSR_SCALE first: sr4 from a 2x checkpoint) */
    if (SC.scale != 2 && SC.scale != 4) fprintf(stderr, "scrollsr: scale %d (2 or 4)\n", SC.scale), exit(2);
    free(j);
}

static net_cfg net_main(void)
{
    ssr_cfg();
    const int64_t P = patch(getenv("NWC_SMOKE") ? 48 : 96);   /* (the gate's smoke: 48^3, whose training fits a 16 GB card) */
    return (net_cfg){5, {1, 1, P, P, P}, 1, "96^3 tiles", 1e-4};
}

/* ---- named parameters (the state dict's) ---- */
static nt npar(const char *pre, const char *what, int rank, const int64_t *sh, int init, double a)
{
    char n[96];
    snprintf(n, sizeof n, "%s.%s", pre, what);
    NP.name = n;
    return par(rank, sh, init, a);
}
static nt nconv(nt x, const char *pre, int64_t co, int k, int b)
{
    const int64_t ci = nt_dim(x, 1);
    nt w = npar(pre, "weight", 5, (int64_t[]){co, ci, k, k, k}, I_HE, (double)(ci * k * k * k));
    const int p = k / 2, s[3] = {1, 1, 1}, pp[3] = {p, p, p};
    nt y = nt_conv(x, w, s, pp, nullptr, 1);
    return b ? nt_add(y, chan(npar(pre, "bias", 1, (int64_t[]){co}, I_ZERO, 0), y)) : y;
}
static nt ngn(nt x, const char *pre)
{
    const int64_t c = nt_dim(x, 1);
    int g = 8 < c ? 8 : (int)c;
    while (c % g) g--;
    nt w = npar(pre, "weight", 1, (int64_t[]){c}, I_ONE, 0), b = npar(pre, "bias", 1, (int64_t[]){c}, I_ZERO, 0);
    return nt_group_norm(x, g, w, b, 1e-5);
}
/* ConvBlock3D: block.0 conv3, block.1 GN, SiLU, block.3 conv3, block.4 GN, SiLU (+ skip) */
static nt cblock(nt x, const char *pre, int64_t co, int res)
{
    char n[64];
    snprintf(n, sizeof n, "%s.block.0", pre);
    nt y = nconv(x, n, co, 3, 1);
    snprintf(n, sizeof n, "%s.block.1", pre);
    y = nt_silu(ngn(y, n));
    snprintf(n, sizeof n, "%s.block.3", pre);
    y = nconv(y, n, co, 3, 1);
    snprintf(n, sizeof n, "%s.block.4", pre);
    y = nt_silu(ngn(y, n));
    if (!res) return y;
    if (nt_dim(x, 1) == co) return nt_add(y, x);
    snprintf(n, sizeof n, "%s.skip", pre);
    return nt_add(y, nconv(x, n, co, 1, 0));
}

/* ---- the DoG input filter (DoGSharpen): 2.981 x - 3.092 G0.6 x + 0.928 G1.2 x + 0.153 G2.5 x + 0.174 G5.0 x, each G a
   separable blur along D, H, W of radius ceil(3.5 sigma), replicate-padded; elementwise (f32 in every precision mode) ---- */
static const double DOG_S[4] = {0.6, 1.2, 2.5, 5.0}, DOG_C[5] = {2.981, -3.092, 0.928, 0.153, 0.174};
static nt blur(nt v, double sigma)
{
    const int r = (int)ceil(3.5 * sigma), K = 2 * r + 1;
    float k[64], sum = 0;
    for (int i = 0; i < K; i++) {   /* (in f32, as torch computes it) */
        const float t = (float)(i - r) / (float)sigma;
        sum += k[i] = expf(-0.5f * t * t);
    }
    for (int ax = 2; ax < 5; ax++) {
        int64_t lo[5] = {0}, hi[5] = {0}, st[5] = {0}, sp[5];
        lo[ax] = hi[ax] = r;
        nt p = nt_pad_mode(v, lo, hi, NT_PAD_BORDER), acc = nullptr;
        for (int d = 0; d < 5; d++) sp[d] = nt_dim(v, d);
        for (int i = 0; i < K; i++) {
            st[ax] = i, sp[ax] = i + nt_dim(v, ax);
            nt term = nt_mul(nt_slice(p, st, sp), nt_const((double)(k[i] / sum)));
            acc = acc ? nt_add(acc, term) : term;
        }
        v = acc;
    }
    return v;
}
static nt dog(nt x)
{
    nt o = nt_mul(x, nt_const(DOG_C[0]));
    for (int i = 0; i < 4; i++) o = nt_add(o, nt_mul(blur(x, DOG_S[i]), nt_const(DOG_C[1 + i])));
    return o;
}

static nt up2(nt x)
{
    return nt_upsample_linear(x, (int64_t[]){2 * nt_dim(x, 2), 2 * nt_dim(x, 3), 2 * nt_dim(x, 4)}, 0);
}
static nt cat2(nt a, nt b) { return nt_concat(2, (nt[]){a, b}, 1); }

static nt net_forward(nt x, int train)
{
    (void)train;
    ssr_cfg();
    const int64_t c = SC.base;
    const int two[3] = {2, 2, 2};
    nt in = SC.in_ch == 2 ? cat2(x, dog(x)) : x;
    nt s1 = cblock(in, "e1", c, SC.res);
    nt s2 = cblock(nt_avg_pool(s1, two, nullptr, nullptr), "e2", 2 * c, SC.res);
    nt b = cblock(nt_avg_pool(s2, two, nullptr, nullptr), "e3", 4 * c, SC.res);
    nt u2 = cblock(cat2(up2(b), s2), "d2", 2 * c, SC.res);
    nt u1 = cblock(cat2(up2(u2), s1), "d1", c, SC.res);
    nt base = SC.scale == 4 ? nt_upsample_linear(x, (int64_t[]){4 * nt_dim(x, 2), 4 * nt_dim(x, 3), 4 * nt_dim(x, 4)}, 0) : up2(x);
    nt e = SC.shuffle ? nt_pixel_shuffle(nconv(u1, "expand", 8 * c, 3, 1), two) : up2(u1);
    if (SC.up2_skip) e = cat2(e, up2(in));
    nt u = cblock(e, "up2", c, SC.res);
    for (int i = 1; i < SC.up2_blocks; i++) {
        char n[32];
        snprintf(n, sizeof n, "up2_extra.%d", i - 1);
        u = cblock(u, n, c, 1);
    }
    if (SC.scale == 4) {   /* (sr4: a second 2x stage of the same form, "up4"; its skip the input at 4x) */
        nt e4 = SC.shuffle ? nt_pixel_shuffle(nconv(u, "expand4", 8 * c, 3, 1), two) : up2(u);
        if (SC.up2_skip) e4 = cat2(e4, up2(up2(in)));
        u = cblock(e4, "up4", c, SC.res);
    }
    return nt_add(base, nconv(u, "out", 1, 1, 1));
}

/* the weights: NET_PT (a torch checkpoint, every parameter), else SSR_CKPT (an nwc checkpoint of scrollsr train; its scale is
   SSR_SCALE's), else the init. 0, or -1 */
static int ssr_weights(void)
{
    const char *c = getenv("SSR_CKPT");
    if (getenv("NET_PT") && *getenv("NET_PT")) return net_pt();
    if (c && *c && nt_load(c)) return fprintf(stderr, "scrollsr: SSR_CKPT %s: cannot load\n", c), -1;
    return 0;
}

#define SRU_SCALE SC.scale
#define SRU_FWD(x) net_forward(x, 0)
#define SRU_WEIGHTS() ssr_weights()
#define SRU_HAVE_WEIGHTS getenv("NET_PT") || getenv("SSR_CKPT") || getenv("SSR_RANDOM")   /* (SSR_RANDOM=1: the random init, a test) */
#include "srupscale.h"

/* ---- train / eval on sr pairs (mega tools/sr4pairs.py: DIR/lr.u8.zst C^3 (64), DIR/hr.u8.zst (R C)^3, u8 z y x zstd frames;
   INDEX: name split kind scroll scan lr_um hr_um dir, '#' comments) ----
   scrollsr train INDEX OUTDIR [steps=20000]: random SSR_CROP^3 (32) input crops of the train split, B SSR_B (2), flips and axis
   permutations, made ahead of the step by SSR_WORKERS (6) threads (0: in the step's thread, one fixed order); input and target each z-scored by its own pair's foreground (voxels > 0) statistics, the way upscale's input is
   and its output is given back; loss: L1 over the target's foreground. AdamW, SSR_LR (2e-4), linear warm-up of 500 steps and
   a cosine to 0.05x; SSR_INIT=file.pt: the torch checkpoint's parameters of the same names (r7_clean: everything but expand4 /
   up4, new at scale 4); SSR_CKPT: resume (weights and optimiser); OUTDIR/ckpt-<step>.nwc every SSR_SAVE (2000) steps and
   last.nwc at the end; the held split's eval (below; SSR_EVALN pairs, 200) every SSR_EVAL (2000) steps.
   scrollsr eval INDEX [held|train] [max=400]: per kind (deg, real), the mean PSNR of the net (SSR_CKPT / NET_PT) and of trilinear
   upsampling on SSR_EVALCROP^3 (48) input crops at each pair's centre, both matched to the target's foreground mean and std,
   scored on the target's foreground with a border of R voxels left out; and on its sheet edges (the voxels of the top 20% of the
   target's gradient magnitude). SSR_TWICE=1 with a 2x net (scale 2: r7_clean) on 4x pairs: the net applied twice, its 2x
   output fed back as it is (mega2's G2 baseline "2x scrollsr^2"). */
#include "srpair.h"
/* the c^3 crop at o (input voxels) of a pair, and its (R c)^3 target, axes permuted (perm) and flipped (flip's bits); z-scored;
   m: the target's foreground; hd (or nullptr): the target read that many HR voxels further on each source axis (clamped) */
static void ssr_crop(const uint8_t *lr, const uint8_t *hr, int64_t C, int R, const int64_t o[3], int64_t c, const int perm[3], int flip,
                     double ml, double sl, double mh, double sh, float *x, float *t, float *m, const int *hd)
{
    for (int pass = 0; pass < 2; pass++) {
        const int64_t S = pass ? R * C : C, n = pass ? R * c : c, oo[3] = {pass ? R * o[0] : o[0], pass ? R * o[1] : o[1], pass ? R * o[2] : o[2]};
        const uint8_t *v = pass ? hr : lr;
        for (int64_t a = 0; a < n; a++)
            for (int64_t b = 0; b < n; b++)
                for (int64_t d = 0; d < n; d++) {
                    const int64_t q[3] = {a, b, d};
                    int64_t src[3];
                    for (int k = 0; k < 3; k++) src[perm[k]] = flip >> k & 1 ? n - 1 - q[k] : q[k];
                    if (pass && hd)
                        for (int k = 0; k < 3; k++) src[k] = oo[k] + src[k] + hd[k] < 0 ? -oo[k] : oo[k] + src[k] + hd[k] >= S ? S - 1 - oo[k] : src[k] + hd[k];
                    const uint8_t u = v[((oo[0] + src[0]) * S + oo[1] + src[1]) * S + oo[2] + src[2]];
                    const int64_t i = (a * n + b) * n + d;
                    if (pass) t[i] = (float)((u - mh) / sh), m[i] = u > 0;
                    else x[i] = (float)((u - ml) / sl);
                }
    }
}
static int ssr_eval_run(const ssr_pair *P, int np, int held, int max)
{
    const int tw = SC.scale == 2 && getenv("SSR_TWICE") && atoi(getenv("SSR_TWICE")), R = tw ? 4 : SC.scale;   /* (2x net twice on 4x pairs) */
    const int64_t C = 64, c = getenv("SSR_EVALCROP") ? atoll(getenv("SSR_EVALCROP")) : 48, n = R * c;
    float *x = nt_host_alloc((size_t)(c * c * c) * sizeof *x), *y = nt_host_alloc((size_t)(n * n * n) * sizeof *y);
    float *y1 = tw ? nt_host_alloc((size_t)(8 * c * c * c) * sizeof *y1) : nullptr;
    float *t = malloc((size_t)(n * n * n) * sizeof *t), *m = malloc((size_t)(n * n * n) * sizeof *m), *tr = malloc((size_t)(n * n * n) * sizeof *tr);
    double acc[2][4] = {{0}};
    int cnt[2] = {0}, seen = 0;
    const int sc2 = getenv("SSR_SCORE2") && atoi(getenv("SSR_SCORE2")), N2 = (int)(n + 8);
    float *tm2 = sc2 ? malloc(sizeof(float) * (size_t)N2 * N2 * N2) : nullptr, *mm2 = sc2 ? malloc(sizeof(float) * (size_t)N2 * N2 * N2) : nullptr;
    if (sc2) sr_acc_reset();
    for (int i = 0; i < np && seen < max; i++) {
        if (P[i].held != held) continue;
        uint8_t *lr = ssr_zread(P[i].dir, "lr.u8.zst", C * C * C), *hr = lr ? ssr_zread(P[i].dir, "hr.u8.zst", R * C * R * C * R * C) : nullptr;
        if (hr && !P[i].real && getenv("SSR_DEGSHIFT")) ssr_lrshift(lr, C, atof(getenv("SSR_DEGSHIFT")));
        if (!hr) { free(lr); continue; }
        double ml, sl, mh, sh;
        ssr_stats(lr, C * C * C, &ml, &sl), ssr_stats(hr, R * C * R * C * R * C, &mh, &sh);
        const int64_t o[3] = {(C - c) / 2, (C - c) / 2, (C - c) / 2};
        ssr_crop(lr, hr, C, R, o, c, (const int[]){0, 1, 2}, 0, ml, sl, mh, sh, x, t, m, nullptr);
        nt_step_begin();
        NP.k = 0;
        nt_out(net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, c, c, c}, x), 0), tw ? y1 : y);
        nt_step_end();
        if (tw) {   /* (the 2x output is in the input's z-scored units, as upscale gives it back: fed in as it is) */
            nt_step_begin();
            NP.k = 0;
            nt_out(net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, 2 * c, 2 * c, 2 * c}, y1), 0), y);
            nt_step_end();
        }
        ssr_tri(x, c, R, tr);
        double a, e, ta, te;
        ssr_psnr(y, t, m, n, R, sh, &a, &e), ssr_psnr(tr, t, m, n, R, sh, &ta, &te);
        if (sc2) {   /* (SSR_SCORE2=1: sr2's scores too, per kind and scroll: aligned, sharpness) */
            double a12[12];
            sr_target_margin(hr, C, R, o, c, 4, mh, sh, tm2, mm2);
            sr_score(y, tm2, mm2, n, 4, 2, R, sh, a12), sr_score(tr, tm2, mm2, n, 4, 2, R, sh, a12 + 6);
            sr_acc_add(&P[i], a12);
        }
        const int k = P[i].real;
        acc[k][0] += a, acc[k][1] += e, acc[k][2] += ta, acc[k][3] += te, cnt[k]++, seen++;
        free(lr), free(hr);
    }
    for (int k = 0; k < 2; k++)
        if (cnt[k])
            printf("scrollsr eval %s %s: %d pairs: PSNR %s %.2f trilinear %.2f (%+.2f dB); edges %s %.2f trilinear %.2f (%+.2f dB)\n",
                   held ? "held" : "train", k ? "real" : "deg", cnt[k], tw ? "2x^2" : "net", acc[k][0] / cnt[k], acc[k][2] / cnt[k],
                   (acc[k][0] - acc[k][2]) / cnt[k], tw ? "2x^2" : "net", acc[k][1] / cnt[k], acc[k][3] / cnt[k], (acc[k][1] - acc[k][3]) / cnt[k]);
    fflush(stdout);
    if (sc2) sr_acc_print("scrollsr", held), free(tm2), free(mm2);
    nt_host_free(x), nt_host_free(y), free(t), free(m), free(tr);
    if (y1) nt_host_free(y1);
    return cnt[0] + cnt[1] ? 0 : -1;
}
static int ssr_eval(int argc, char **argv)
{
    if (argc < 3) return fprintf(stderr, "usage: SSR_CKPT=x.nwc SSR_SCALE=4 %s eval INDEX [held|train] [max=400]\n", argv[0]), 2;
    ssr_pair *P;
    const int np = ssr_index(argv[2], &P);
    if (np <= 0) return 1;
    const int64_t c = getenv("SSR_EVALCROP") ? atoll(getenv("SSR_EVALCROP")) : 48;
    float *x = nt_host_alloc((size_t)(c * c * c) * sizeof *x);
    memset(x, 0, (size_t)(c * c * c) * sizeof *x);
    nt_step_begin();   /* (the parameters, then their values) */
    NP.k = 0;
    (void)net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, c, c, c}, x), 0);
    nt_step_end();
    nt_host_free(x);
    if (ssr_weights()) return 1;
    const int r = ssr_eval_run(P, np, argc > 3 ? !strcmp(argv[3], "held") : 1, argc > 4 ? atoi(argv[4]) : 400);
    free(P);
    nt_free_all();
    return r ? 1 : 0;
}
/* the train samples: a random train pair (20 tries at a readable one), a random crop, axis permutation and flips (ssr_crop) */
typedef struct {
    const ssr_pair *P;
    const int *tr;
    int ntr, R;
    int64_t C, c;
} ssr_src;
static int ssr_sample(const ssr_src *S, uint64_t *s, float *x, float *t, float *m, double *mfg)
{
    static const int PERM[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const int64_t C = S->C, c = S->c, R = S->R, n3 = R * c * R * c * R * c;
    uint8_t *lr = nullptr, *hr = nullptr;
    const ssr_pair *q = nullptr;
    for (int tries = 0; !hr; tries++) {
        if (tries == 20) return free(lr), -1;
        q = &S->P[S->tr[rng(s) % (uint64_t)S->ntr]];
        free(lr), lr = ssr_zread(q->dir, "lr.u8.zst", C * C * C), hr = lr ? ssr_zread(q->dir, "hr.u8.zst", R * C * R * C * R * C) : nullptr;
        if (hr && !q->real && getenv("SSR_DEGSHIFT")) ssr_lrshift(lr, C, atof(getenv("SSR_DEGSHIFT")));
    }
    double ml, sl, mh, sh;
    ssr_stats(lr, C * C * C, &ml, &sl), ssr_stats(hr, R * C * R * C * R * C, &mh, &sh);
    const int64_t o3[3] = {(int64_t)(rng(s) % (uint64_t)(C - c + 1)), (int64_t)(rng(s) % (uint64_t)(C - c + 1)), (int64_t)(rng(s) % (uint64_t)(C - c + 1))};
    /* SSR_REG A (sr2's SR2_REG): a real target registered to the input's trilinear by the best integer shift in -A..A HR voxels,
       found on the unpermuted crop, so the net never learns a pair's misregistration */
    const int A = q->real && getenv("SSR_REG") ? atoi(getenv("SSR_REG")) : 0;
    int bs[3] = {0, 0, 0};
    if (A > 0) {
        const int64_t n = R * c, N = n + 2 * A, SR = R * C;
        float *y = malloc(sizeof *y * (size_t)(n * n * n)), *tm = malloc(sizeof *tm * (size_t)(N * N * N)), *mm = malloc(sizeof *mm * (size_t)(N * N * N));
        ssr_crop(lr, hr, C, (int)R, o3, c, (const int[]){0, 1, 2}, 0, ml, sl, mh, sh, x, t, m, nullptr);
        ssr_tri(x, c, (int)R, y);
        for (int64_t a = 0; a < N; a++)
            for (int64_t b = 0; b < N; b++)
                for (int64_t d = 0; d < N; d++) {
                    const int64_t z = R * o3[0] + a - A, yy = R * o3[1] + b - A, xx = R * o3[2] + d - A, i = (a * N + b) * N + d;
                    const int in = z >= 0 && z < SR && yy >= 0 && yy < SR && xx >= 0 && xx < SR;
                    const uint8_t u = in ? hr[(z * SR + yy) * SR + xx] : 0;
                    tm[i] = (float)((u - mh) / sh), mm[i] = u > 0;
                }
        sr_bestshift(y, tm, mm, n, A, A, bs);
        if (getenv("SSR_REG_DEBUG")) fprintf(stderr, "scrollsr reg: %s shift %d %d %d\n", q->dir, bs[0], bs[1], bs[2]);
        free(y), free(tm), free(mm);
    }
    ssr_crop(lr, hr, C, (int)R, o3, c, PERM[rng(s) % 6], (int)(rng(s) & 7), ml, sl, mh, sh, x, t, m, A > 0 ? bs : nullptr);
    double f = 0;
    for (int64_t i = 0; i < n3; i++) f += m[i];
    *mfg = f;
    free(lr), free(hr);
    return 0;
}
/* the prefetch queue: nw workers fill a ring of ns slots (x, t, m, the foreground count), the step takes them in turn */
typedef struct {
    float *x, *t, *m;
    double mfg;
    int full, err;
} ssr_slot;
typedef struct {
    const ssr_src *S;
    ssr_slot *sl;
    int ns, nw, head, tail, stop;   /* (head: the next slot the step takes; tail: the next a worker claims) */
    uint64_t seed;
    pthread_t *th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} ssr_q;
typedef struct {
    ssr_q *q;
    int id;
} ssr_warg;
static void *ssr_worker(void *a)
{
    ssr_q *q = ((ssr_warg *)a)->q;
    uint64_t s = q->seed ^ (0x9e3779b97f4a7c15ull * (uint64_t)(((ssr_warg *)a)->id + 1));
    free(a);
    for (;;) {
        pthread_mutex_lock(&q->mu);
        while (!q->stop && q->tail - q->head >= q->ns) pthread_cond_wait(&q->cv, &q->mu);
        if (q->stop) return pthread_mutex_unlock(&q->mu), nullptr;
        ssr_slot *e = &q->sl[q->tail++ % q->ns];
        pthread_mutex_unlock(&q->mu);
        const int err = ssr_sample(q->S, &s, e->x, e->t, e->m, &e->mfg);
        pthread_mutex_lock(&q->mu);
        e->err = err, e->full = 1;
        pthread_cond_broadcast(&q->cv);
        pthread_mutex_unlock(&q->mu);
    }
}
static void ssr_qstart(ssr_q *q, const ssr_src *S, int nw, int ns, uint64_t seed)
{
    const int64_t c3 = S->c * S->c * S->c, n3 = c3 * S->R * S->R * S->R;
    q->S = S, q->nw = nw, q->ns = ns, q->seed = seed, q->sl = calloc((size_t)ns, sizeof *q->sl), q->th = malloc(sizeof *q->th * (size_t)nw);
    for (int i = 0; i < ns; i++)
        q->sl[i].x = malloc((size_t)c3 * sizeof(float)), q->sl[i].t = malloc((size_t)n3 * sizeof(float)), q->sl[i].m = malloc((size_t)n3 * sizeof(float));
    pthread_mutex_init(&q->mu, nullptr), pthread_cond_init(&q->cv, nullptr);
    for (int i = 0; i < nw; i++) {
        ssr_warg *a = malloc(sizeof *a);
        a->q = q, a->id = i;
        pthread_create(&q->th[i], nullptr, ssr_worker, a);
    }
}
static int ssr_pop(ssr_q *q, float *x, float *t, float *m, double *mfg)
{
    const int64_t c3 = q->S->c * q->S->c * q->S->c, n3 = c3 * q->S->R * q->S->R * q->S->R;
    pthread_mutex_lock(&q->mu);
    ssr_slot *e = &q->sl[q->head % q->ns];
    while (!e->full) pthread_cond_wait(&q->cv, &q->mu);
    pthread_mutex_unlock(&q->mu);
    const int err = e->err;
    if (!err) memcpy(x, e->x, (size_t)c3 * sizeof *x), memcpy(t, e->t, (size_t)n3 * sizeof *t), memcpy(m, e->m, (size_t)n3 * sizeof *m), *mfg = e->mfg;
    pthread_mutex_lock(&q->mu);
    e->full = 0, q->head++;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    return err;
}
static void ssr_qstop(ssr_q *q)
{
    if (!q->th) return;
    pthread_mutex_lock(&q->mu);
    q->stop = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    for (int i = 0; i < q->nw; i++) pthread_join(q->th[i], nullptr);   /* (a worker inside ssr_sample finishes its sample first) */
    for (int i = 0; i < q->ns; i++) free(q->sl[i].x), free(q->sl[i].t), free(q->sl[i].m);
    free(q->sl), free(q->th), q->th = nullptr;
}
static int ssr_train(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: SSR_SCALE=4 %s train INDEX OUTDIR [steps=20000]\n", argv[0]), 2;
    ssr_pair *P;
    const int np = ssr_index(argv[2], &P);
    if (np <= 0) return 1;
    int *tr = malloc(sizeof *tr * (size_t)np), ntr = 0, nheld = 0;
    for (int i = 0; i < np; i++)
        if (P[i].held) nheld++;
        else tr[ntr++] = i;
    if (!ntr) return fprintf(stderr, "scrollsr train: no train pairs in %s\n", argv[2]), 1;
    if (mkdir(argv[3], 0755) && errno != EEXIST) return fprintf(stderr, "scrollsr: cannot make %s\n", argv[3]), 1;
    const int steps = argc > 4 ? atoi(argv[4]) : 20000, R = SC.scale, B = getenv("SSR_B") ? atoi(getenv("SSR_B")) : 2;
    const int64_t C = 64, c = getenv("SSR_CROP") ? atoll(getenv("SSR_CROP")) : 32, n = R * c, c3 = c * c * c, n3 = n * n * n;
    const int sv = getenv("SSR_SAVE") ? atoi(getenv("SSR_SAVE")) : 2000, ev = getenv("SSR_EVAL") ? atoi(getenv("SSR_EVAL")) : 2000;
    const double lr0 = getenv("SSR_LR") ? atof(getenv("SSR_LR")) : 2e-4;
    if (c % 4 || c > C || B < 1) return fprintf(stderr, "scrollsr train: SSR_CROP %lld (a multiple of 4, at most %lld), SSR_B %d\n", (long long)c, (long long)C, B), 2;
    float *x = nt_host_alloc((size_t)(B * c3) * sizeof *x), *t = nt_host_alloc((size_t)(B * n3) * sizeof *t), *m = nt_host_alloc((size_t)(B * n3) * sizeof *m);
    float *l = nt_host_alloc(sizeof *l);
    memset(x, 0, (size_t)(B * c3) * sizeof *x);
    nt_step_begin();
    NP.k = 0;
    (void)net_forward(nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, c, c, c}, x), 1);
    nt_step_end();
    nt_opt o = {0};
    nt_opt_init(&o, NT_ADAMW, NP.ntr, NP.tr);
    o.lr = lr0, o.wd = 1e-4;
    const char *in = getenv("SSR_INIT");
    if (in && *in) {
        const int k = nt_load_pt(in, getenv("NET_PT_KEY") ? getenv("NET_PT_KEY") : NET_PT_DICT, nullptr);
        int got = 0;
        for (int i = 0; i < NP.n; i++) got += nt_pt_loaded(NP.p[i]);
        if (k < 0) return fprintf(stderr, "scrollsr train: SSR_INIT %s: not a torch checkpoint\n", in), 1;
        printf("scrollsr train: SSR_INIT %s: %d of %d parameters\n", in, got, NP.n);
    }
    if (getenv("SSR_CKPT") && *getenv("SSR_CKPT") && nt_load_opt(getenv("SSR_CKPT"), &o)) return fprintf(stderr, "scrollsr train: SSR_CKPT: cannot load\n"), 1;
    printf("scrollsr train: scale %d, base %d, %d train / %d held pairs, B %d crop %lld^3 -> %lld^3, lr %.3g, %d steps, %.2fM parameters\n", R,
           SC.base, ntr, nheld, B, (long long)c, (long long)n, lr0, steps, (double)NP.count / 1e6);
    fflush(stdout);
    uint64_t s = getenv("SSR_SEED") ? strtoull(getenv("SSR_SEED"), nullptr, 10) : 0x5eed5eedull;
    /* SSR_WORKERS (6) threads make the samples ahead of the step (0: the step's own thread makes them, the one fixed order) */
    const int nw = getenv("SSR_WORKERS") ? atoi(getenv("SSR_WORKERS")) : 6;
    ssr_src SS = {P, tr, ntr, R, C, c};
    ssr_q Q = {0};
    if (nw > 0) ssr_qstart(&Q, &SS, nw, 2 * nw + B, s);
    double tl = 0, t0 = now(), tio = 0;
    int nl = 0, nrep = 0;
    char path[800];
    for (int it = (int)o.t; it < steps; it++) {
        const double ti = now();
        double mfg = 0;
        for (int b = 0; b < B; b++) {
            double f1;
            if (nw ? ssr_pop(&Q, x + b * c3, t + b * n3, m + b * n3, &f1) : ssr_sample(&SS, &s, x + b * c3, t + b * n3, m + b * n3, &f1))
                return fprintf(stderr, "scrollsr train: 20 unreadable pairs in a row\n"), ssr_qstop(&Q), 1;
            mfg += f1;
        }
        const double sc = (double)(B * n3) / fmax(mfg, 1);   /* (the mask scaled: the loss is the foreground's mean) */
        for (int64_t i = 0; i < B * n3; i++) m[i] = (float)(m[i] * sc);
        tio += now() - ti;
        const double w = it < 500 ? (it + 1) / 500.0 : 1, f = (double)(it > 500 ? it - 500 : 0) / fmax(steps - 500, 1);
        o.lr = lr0 * w * (0.05 + 0.95 * 0.5 * (1 + cos(M_PI * f)));
        nt_step_begin();
        NP.k = 0;
        nt X = nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, c, c, c}, x), Y = net_forward(X, 1);
        nt T = nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, n, n, n}, t), M = nt_input_ref(NT_F32, 5, (int64_t[]){B, 1, n, n, n}, m);
        nt L = nt_mean_all(nt_mul(nt_abs(nt_sub(Y, T)), M));
        nt *g = malloc((size_t)NP.ntr * sizeof *g);
        nt_grad(L, NP.ntr, NP.tr, g);
        nt_opt_step(&o, g);
        free(g);
        nt_out(L, l);
        nt_step_end();
        if (isfinite(*l)) tl += *l, nl++;
        else if (nrep++ < 20) fprintf(stderr, "scrollsr train: step %d: loss %g\n", it + 1, (double)*l);
        if ((it + 1) % 100 == 0 || it + 1 == steps) {
            printf("step %d loss %.4f lr %.3g %.0f ms/step (data %.0f)\n", it + 1, nl ? tl / nl : NAN, o.lr, (now() - t0) * 10, tio * 10);
            fflush(stdout);
            tl = 0, nl = 0, t0 = now(), tio = 0;
        }
        if ((it + 1) % sv == 0 || it + 1 == steps) {
            snprintf(path, sizeof path, it + 1 == steps ? "%s/last.nwc" : "%s/ckpt-%d.nwc", argv[3], it + 1);
            if (nt_save_opt(path, &o)) return fprintf(stderr, "scrollsr train: cannot save %s\n", path), ssr_qstop(&Q), 1;
        }
        if (nheld && ((it + 1) % ev == 0 || it + 1 == steps)) {
            printf("eval at step %d:\n", it + 1);
            ssr_eval_run(P, np, 1, getenv("SSR_EVALN") ? atoi(getenv("SSR_EVALN")) : 200);
            t0 = now();
        }
    }
    ssr_qstop(&Q);
    nt_opt_free(&o);
    free(P), free(tr);
    nt_free_all();
    return 0;
}
static int ssr_main(int argc, char **argv)
{
    if (argc > 3 && !strcmp(argv[1], "train")) return ssr_cfg(), ssr_train(argc, argv);   /* (train INDEX OUTDIR; train [steps [P]]: net.h's synthetic step, the smoke's) */
    if (argc > 1 && !strcmp(argv[1], "eval")) return ssr_cfg(), ssr_eval(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "upscale")) return ssr_cfg(), ssr_upscale(argc, argv);
    return -1;
}
