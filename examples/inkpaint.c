/* inkpaint: 2.4 um ink inpainting (examples/inkpaint.h): a rectified-flow model that repaints a thin shell on the recto surface of
   real CT, conditioned on the context, the sheet geometry, a 3-state ink map (ink / no ink / unknown) and a scroll style; every
   voxel outside the shell stays real. Uses: ERASE (labelled blocks with ink set to "no ink": matched pairs), INSERT (ink masks
   placed on other scrolls' sheets), ink strength by guidance between the no-ink and the ink condition.

   Items (written by the data prep; zstd-compressed): a 64-byte header "INKP1" + int32 S, style, nch (10), then nch u8 planes of
   S^3 (z y x): ct, M (shell 0 / 1), cos phase and sin phase ((v + 1) 127.5), signed distance to the recto surface (128 + 4 d,
   clipped), unit normal x y z ((n + 1) 127.5), ink known (0 / 1), ink probability (0..255). The model reads ct / 127.5 - 1;
   a 10th conditioning plane, the CT's papyrus occupancy, is computed at load (item_occ).

     build/examples/inkpaint train --items LIST [--steps N --batch B --crop S --lr 2e-4 --save F.safetensors --init F
                                   --cond-drop 0.15 --style-drop 0.1 --seed S --log F]
       LIST: an item path a line. Random crops of S (a multiple of 8) with flips (the normal's components follow); AdamW
       (betas .9 .99), gradient norm clipped at 1, 1000 warm-up steps, EMA of the weights (min(0.9995, (1 + n) / (10 + n))),
       saved with the weights (ema.*)
     build/examples/inkpaint sample --weights F ITEM OUT.u8.zst [--ink keep|erase|none --guide W --steps K --stoch S --seed S]
       Euler sampling of the item's shell from t = 1 to 0 in K steps (the EMA weights when F has them); --ink erase sets the
       whole shell to "no ink", none to "unknown"; --guide W: v = v(no ink) + W (v(cond) - v(no ink)) (ink strength); --stoch S (0..1):
       at each step the noise estimate is part renewed (sqrt(1 - S^2) eps + S xi: DDIM's eta-like; restores fine texture).
       OUT: the item's CT with the shell repainted, u8 [S^3], zstd
     build/examples/inkpaint refgen DIR | ref DIR
       refgen writes random weights (every parameter perturbed, none at zero) and inputs; scripts' PyTorch reference
       (inkpaint_ref.py) writes the loss, its gradients and a velocity; ref compares nwc's against them
     build/examples/inkpaint bench [--batch B --crop S --steps N]   timed training steps on random items */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zstd.h>
#include "nt.h"
#include "inkpaint.h"

enum { NSTY = 32, NPL = 10 };

/* ---- parameters by name (net.*), their EMA states (ema.net.*) ---- */
static struct { nt p, ema; char *name; } PS[512];
static int NPS;
static nt P(int rank, const int64_t *sh, double init, const char *name)
{
    for (int i = 0; i < NPS; i++)
        if (!strcmp(PS[i].name, name)) return PS[i].p;
    if (NPS == 512) fprintf(stderr, "inkpaint: too many parameters\n"), exit(1);
    nt p = nt_param(name, rank, sh);
    if (init > 0) nt_init_normal(p, init, (uint64_t)NPS + 1);
    else if (init < 0) nt_init_uniform(p, -init, -init, 0);
    PS[NPS].p = p, PS[NPS].name = strdup(name);
    return PS[NPS++].p;
}
static void make_ema(void)
{
    for (int i = 0; i < NPS; i++) {
        char nm[160];
        snprintf(nm, sizeof nm, "ema.%s", PS[i].name);
        int64_t sh[NT_MAXDIM];
        for (int d = 0; d < nt_rank(PS[i].p); d++) sh[d] = nt_dim(PS[i].p, d);
        PS[i].ema = nt_state(nm, nt_rank(PS[i].p), sh);
    }
}
static void ema_to_params(void)
{
    for (int i = 0; i < NPS; i++) {
        float *v = malloc(sizeof(float) * (size_t)nt_numel(PS[i].p));
        nt_param_get(PS[i].ema, v), nt_param_set(PS[i].p, v);
        free(v);
    }
}

/* ---- rng ---- */
static uint64_t mix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return (double)(mix64(s) >> 11) / 9007199254740992.0; }
static void gauss(uint64_t *s, float *dst, int64_t n)
{
    for (int64_t i = 0; i < n; i += 2) {
        const double r = sqrt(-2 * log(unif(s) + 1e-300)), a = 2 * M_PI * unif(s);
        dst[i] = (float)(r * cos(a));
        if (i + 1 < n) dst[i + 1] = (float)(r * sin(a));
    }
}

/* ---- items ---- */
typedef struct { int S, style; uint8_t *pl; } item;   /* pl: NPL planes of S^3 and the occupancy */
/* scipy.ndimage.gaussian_filter(x, sigma) (truncate 4, mode reflect: d c b a | a b c d), in place on [Z][H][W] */
static void gauss3(double *x, int Z, int H, int W, double sigma)
{
    const int r = (int)(4 * sigma + 0.5), dims[3] = {Z, H, W};
    double *k = malloc(sizeof(double) * (size_t)(2 * r + 1)), sum = 0;
    for (int i = -r; i <= r; i++) sum += k[i + r] = exp(-0.5 * i * i / (sigma * sigma));
    for (int i = 0; i <= 2 * r; i++) k[i] /= sum;
    const int64_t n = (int64_t)Z * H * W, str[3] = {(int64_t)H * W, W, 1};
    const int m = Z > H ? (Z > W ? Z : W) : (H > W ? H : W);
    double *line = malloc(sizeof(double) * (size_t)m), *o = malloc(sizeof(double) * (size_t)m);
    for (int ax = 0; ax < 3; ax++) {
        const int len = dims[ax];
        for (int64_t base = 0; base < n; base++) {
            if ((base / str[ax]) % len) continue;
            for (int q = 0; q < len; q++) line[q] = x[base + q * str[ax]];
            for (int q = 0; q < len; q++) {
                double s = 0;
                for (int i = -r; i <= r; i++) {
                    int p = q + i;
                    while (p < 0 || p >= len) p = p < 0 ? -p - 1 : 2 * len - p - 1;
                    s += k[i + r] * line[p];
                }
                o[q] = s;
            }
            for (int q = 0; q < len; q++) x[base + q * str[ax]] = o[q];
        }
    }
    free(k), free(line), free(o);
}
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
/* the papyrus occupancy of an item's CT (plane OCC, 0 / 1): gauss OCC_SIGMA, above p10 + OCC_FRAC (p90 - p10) of the item's blurred
   CT. Its ink-vs-no-ink AUC per shell voxel on 20 held-back Paris 4 items: 0.532 (the raw CT's 0.520; sigma 3: 0.538, 4: 0.544) */
enum { OCC = NPL };
#define OCC_SIGMA 2.0
#define OCC_FRAC 0.4
static void item_occ(item *it)
{
    const int64_t S = it->S, V = S * S * S;
    double *d = malloc(sizeof(double) * (size_t)V), *srt = malloc(sizeof(double) * (size_t)V);
    for (int64_t i = 0; i < V; i++) d[i] = it->pl[i];
    gauss3(d, (int)S, (int)S, (int)S, OCC_SIGMA);
    memcpy(srt, d, sizeof(double) * (size_t)V);
    qsort(srt, (size_t)V, sizeof(double), cmpd);
    const double lo = srt[(V - 1) / 10], hi = srt[(V - 1) * 9 / 10], th = lo + OCC_FRAC * (hi - lo);
    for (int64_t i = 0; i < V; i++) it->pl[OCC * V + i] = d[i] > th;
    free(d), free(srt);
}

static int item_read(const char *path, item *it)
{
    FILE *f = fopen(path, "rb");
    if (!f) return fprintf(stderr, "inkpaint: cannot open %s\n", path), -1;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *c = malloc((size_t)n);
    const size_t got = fread(c, 1, (size_t)n, f);
    fclose(f);
    const unsigned long long raw = got == (size_t)n ? ZSTD_getFrameContentSize(c, (size_t)n) : ZSTD_CONTENTSIZE_ERROR;
    if (raw == ZSTD_CONTENTSIZE_ERROR || raw == ZSTD_CONTENTSIZE_UNKNOWN || raw < 64) return free(c), fprintf(stderr, "inkpaint: %s: not a zstd item\n", path), -1;
    uint8_t *b = malloc(raw);
    if (ZSTD_decompress(b, raw, c, (size_t)n) != raw || memcmp(b, "INKP1", 5)) return free(c), free(b), fprintf(stderr, "inkpaint: %s: bad item\n", path), -1;
    free(c);
    int32_t h[3];
    memcpy(h, b + 8, sizeof h);
    const int64_t S = h[0];
    if (S < 8 || S > 1024 || h[1] < 0 || h[1] >= NSTY || h[2] != NPL || raw != 64 + (unsigned long long)(NPL * S * S * S))
        return free(b), fprintf(stderr, "inkpaint: %s: bad header (S %d, style %d, planes %d)\n", path, h[0], h[1], h[2]), -1;
    it->S = (int)S, it->style = h[1], it->pl = malloc((size_t)((NPL + 1) * S * S * S));
    memcpy(it->pl, b + 64, (size_t)(NPL * S * S * S));
    free(b);
    item_occ(it);
    return 0;
}
/* a crop of side C at (z0, y0, x0), flipped per axis (bit a: axis z y x), into x0 [C^3] and cond [IP_NCOND][C^3] (floats) */
static void item_crop(const item *it, int C, int z0, int y0, int x0, unsigned flip, float *x, float *cond)
{
    const int64_t S = it->S, V = S * S * S, c3 = (int64_t)C * C * C;
    for (int z = 0; z < C; z++)
        for (int y = 0; y < C; y++)
            for (int xx = 0; xx < C; xx++) {
                const int sz = flip & 1 ? z0 + C - 1 - z : z0 + z, sy = flip & 2 ? y0 + C - 1 - y : y0 + y, sx = flip & 4 ? x0 + C - 1 - xx : x0 + xx;
                const int64_t s = ((int64_t)sz * S + sy) * S + sx, o = ((int64_t)z * C + y) * C + xx;
                const uint8_t *p = it->pl + s;
                x[o] = p[0] / 127.5f - 1;
                cond[o] = p[V] ? 1.f : 0.f;
                cond[c3 + o] = p[2 * V] / 127.5f - 1, cond[2 * c3 + o] = p[3 * V] / 127.5f - 1;
                cond[3 * c3 + o] = ((float)p[4 * V] - 128) / 4 / 8;
                const float nx = p[5 * V] / 127.5f - 1, ny = p[6 * V] / 127.5f - 1, nz = p[7 * V] / 127.5f - 1;
                cond[4 * c3 + o] = flip & 4 ? -nx : nx, cond[5 * c3 + o] = flip & 2 ? -ny : ny, cond[6 * c3 + o] = flip & 1 ? -nz : nz;
                const int known = p[8 * V] != 0;
                cond[7 * c3 + o] = known ? 1.f : 0.f, cond[8 * c3 + o] = known ? p[9 * V] / 255.f : 0.f;
                cond[9 * c3 + o] = p[OCC * V] ? 1.f : 0.f;
            }
}

/* ---- the training step ---- */
typedef struct {
    int B, C;
    float *x0, *eps, *t, *four, *sty, *cond;
} batch;
static void batch_alloc(batch *b, int B, int C)
{
    const size_t c3 = (size_t)C * (size_t)C * (size_t)C;
    *b = (batch){B, C, malloc(sizeof(float) * B * c3), malloc(sizeof(float) * B * c3), malloc(sizeof(float) * (size_t)B),
                 malloc(sizeof(float) * 256 * (size_t)B), calloc((size_t)B * NSTY, sizeof(float)), malloc(sizeof(float) * IP_NCOND * B * c3)};
}
static nt batch_loss(const batch *b)
{
    const int64_t B = b->B, C = b->C;
    nt x0 = nt_input(NT_F32, 5, (int64_t[]){B, 1, C, C, C}, b->x0), eps = nt_input(NT_F32, 5, (int64_t[]){B, 1, C, C, C}, b->eps);
    nt tv = nt_input(NT_F32, 5, (int64_t[]){B, 1, 1, 1, 1}, b->t);
    return ip_loss(P, x0, eps, tv, nt_input(NT_F32, 2, (int64_t[]){B, 256}, b->four), nt_input(NT_F32, 2, (int64_t[]){B, NSTY}, b->sty),
                   nt_input(NT_F32, 5, (int64_t[]){B, IP_NCOND, C, C, C}, b->cond));
}
/* fill b from items: crops, flips, t ~ logit-normal(0, 1), noise; ink condition dropped to unknown with p cd, style to 0 with p sd */
static void batch_fill(batch *b, const item *its, int nit, uint64_t *s, double cd, double sd)
{
    const int64_t c3 = (int64_t)b->C * b->C * b->C;
    for (int i = 0; i < b->B; i++) {
        const item *it = its + (int)(unif(s) * nit) % nit;
        const int m = it->S - b->C;
        const int z0 = (int)(unif(s) * (m + 1)), y0 = (int)(unif(s) * (m + 1)), x0 = (int)(unif(s) * (m + 1));
        float *cond = b->cond + IP_NCOND * c3 * i;
        item_crop(it, b->C, z0, y0, x0, (unsigned)(mix64(s) & 7), b->x0 + c3 * i, cond);
        if (unif(s) < cd) memset(cond + 7 * c3, 0, sizeof(float) * (size_t)(2 * c3));
        memset(b->sty + NSTY * i, 0, NSTY * sizeof(float));
        b->sty[NSTY * i + (unif(s) < sd ? 0 : it->style)] = 1;
        float g;
        gauss(s, &g, 1);
        b->t[i] = (float)(1 / (1 + exp(-g)));
        ip_four(b->t[i], b->four + 256 * i);
        gauss(s, b->eps + c3 * i, c3);
    }
}
static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
/* one optimiser step: AdamW on the clipped gradients, the EMA; returns the loss (read at the step's end) */
static float train_step(const batch *b, nt_opt *o, double decay)
{
    float loss = 0;
    nt *ps = malloc(sizeof(nt) * (size_t)NPS), *g = malloc(sizeof(nt) * (size_t)NPS);
    for (int i = 0; i < NPS; i++) ps[i] = PS[i].p;
    nt_step_begin();
    nt l = batch_loss(b);
    nt_grad(l, NPS, ps, g);
    nt ss = nt_const(0);
    for (int i = 0; i < NPS; i++) ss = nt_add(ss, nt_sum_all(nt_square(g[i])));
    nt sc = nt_min(nt_const(1), nt_div(nt_const(1), nt_adds(nt_sqrt(ss), 1e-6)));   /* clip_grad_norm_(1.0) */
    for (int i = 0; i < NPS; i++) g[i] = nt_mul(g[i], sc);
    nt_opt_step(o, g);
    const float k = (float)decay;
    nt kd = nt_input(NT_F32, 0, nullptr, &k);
    for (int i = 0; i < NPS; i++) nt_assign(PS[i].ema, nt_add(PS[i].ema, nt_mul(nt_sub(ps[i], PS[i].ema), nt_sub(nt_const(1), kd))));
    nt_out(l, &loss);
    nt_step_end();
    free(ps), free(g);
    return loss;
}
static void build_once(int C)   /* every parameter, then their EMA states */
{
    batch b;
    batch_alloc(&b, 1, C);
    memset(b.x0, 0, sizeof(float) * (size_t)C * C * C), memset(b.eps, 0, sizeof(float) * (size_t)C * C * C), memset(b.cond, 0, sizeof(float) * IP_NCOND * (size_t)C * C * C);
    b.t[0] = 0.5f, ip_four(0.5, b.four), b.sty[0] = 1;
    nt_step_begin();
    (void)batch_loss(&b);
    nt_step_end();
    make_ema();
    free(b.x0), free(b.eps), free(b.t), free(b.four), free(b.sty), free(b.cond);
}
static const char *opt(int argc, char **argv, const char *f, const char *d)
{
    for (int i = 2; i + 1 < argc; i++)
        if (!strcmp(argv[i], f)) return argv[i + 1];
    return d;
}

static int train_main(int argc, char **argv)
{
    const char *list = opt(argc, argv, "--items", nullptr), *save = opt(argc, argv, "--save", "inkpaint.safetensors"), *init = opt(argc, argv, "--init", nullptr),
               *logp = opt(argc, argv, "--log", nullptr);
    const int steps = atoi(opt(argc, argv, "--steps", "1000")), B = atoi(opt(argc, argv, "--batch", "4")), C = atoi(opt(argc, argv, "--crop", "64"));
    const double lr = atof(opt(argc, argv, "--lr", "2e-4")), cd = atof(opt(argc, argv, "--cond-drop", "0.15")), sd = atof(opt(argc, argv, "--style-drop", "0.1"));
    uint64_t seed = strtoull(opt(argc, argv, "--seed", "1"), nullptr, 10);
    if (!list || B < 1 || C < 8 || C % 8 || steps < 0) return fprintf(stderr, "inkpaint train: --items LIST, --crop a multiple of 8\n"), 2;
    FILE *f = fopen(list, "r");
    if (!f) return fprintf(stderr, "inkpaint: cannot open %s\n", list), 1;
    item *its = nullptr;
    int nit = 0;
    char ln[4096];
    while (fgets(ln, sizeof ln, f)) {
        ln[strcspn(ln, "\r\n")] = 0;
        if (!ln[0] || ln[0] == '#') continue;
        its = realloc(its, sizeof(item) * (size_t)(nit + 1));
        if (item_read(ln, its + nit)) return 1;
        if (its[nit].S < C) return fprintf(stderr, "inkpaint: %s: side %d under the crop %d\n", ln, its[nit].S, C), 1;
        nit++;
    }
    fclose(f);
    if (!nit) return fprintf(stderr, "inkpaint: no items in %s\n", list), 1;
    build_once(C);
    nt *ps = malloc(sizeof(nt) * (size_t)NPS);
    for (int i = 0; i < NPS; i++) ps[i] = PS[i].p;
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, NPS, ps);
    o.beta2 = 0.99, o.wd = 0;
    if (init && nt_load_safetensors_opt(init, &o)) return fprintf(stderr, "inkpaint: cannot load %s\n", init), 1;
    if (!init) {   /* the EMA starts at the initial weights */
        nt_step_begin();
        for (int i = 0; i < NPS; i++) nt_assign(PS[i].ema, nt_add(PS[i].p, nt_const(0)));
        nt_step_end();
    }
    FILE *lg = logp ? fopen(logp, "a") : nullptr;
    batch b;
    batch_alloc(&b, B, C);
    double t0 = now(), acc = 0;
    for (int s = 0; s < steps; s++) {
        const int64_t n = o.t + 1;
        o.lr = lr * fmin(1.0, (double)n / 1000);
        batch_fill(&b, its, nit, &seed, cd, sd);
        const float l = train_step(&b, &o, fmin(0.9995, (1.0 + (double)n) / (10.0 + (double)n)));
        acc += l;
        if ((s + 1) % 50 == 0 || s + 1 == steps) {
            const int k = (s + 1) % 50 ? (s + 1) % 50 : 50;
            printf("inkpaint train: step %lld loss %.4f (%d-step mean) %.1f s\n", (long long)o.t, acc / k, k, now() - t0);
            if (lg) fprintf(lg, "%lld %.6f %.2f\n", (long long)o.t, acc / k, now() - t0), fflush(lg);
            acc = 0;
            fflush(stdout);
        }
    }
    if (nt_save_safetensors_opt(save, &o)) return fprintf(stderr, "inkpaint: cannot write %s\n", save), 1;
    printf("inkpaint train: %d items, %d steps of %d x %d^3, saved %s\n", nit, steps, B, C, save);
    return 0;
}

/* ---- sampling ---- */
static void velocity(int C, const float *x, const float *x0, const float *cond, double t, const float *sty, float *v)
{
    float four[256];
    ip_four(t, four);
    nt_step_begin();
    nt xt = nt_input(NT_F32, 5, (int64_t[]){1, 1, C, C, C}, x), xx = nt_input(NT_F32, 5, (int64_t[]){1, 1, C, C, C}, x0);
    nt in = ip_input(xt, xx, nt_input(NT_F32, 5, (int64_t[]){1, IP_NCOND, C, C, C}, cond));
    nt_out(ip_net(P, in, nt_input(NT_F32, 2, (int64_t[]){1, 256}, four), nt_input(NT_F32, 2, (int64_t[]){1, NSTY}, sty)), v);
    nt_step_end();
}
static int sample_main(int argc, char **argv)
{
    const char *w = opt(argc, argv, "--weights", nullptr), *ink = opt(argc, argv, "--ink", "keep");
    const int K = atoi(opt(argc, argv, "--steps", "16"));
    const double guide = atof(opt(argc, argv, "--guide", "1")), stoch = atof(opt(argc, argv, "--stoch", "0"));
    uint64_t seed = strtoull(opt(argc, argv, "--seed", "1"), nullptr, 10);
    const char *ipath = nullptr, *out = nullptr;
    for (int i = 2; i < argc; i++) {
        if (argv[i][0] == '-' && argv[i][1] == '-') { i++; continue; }
        if (!ipath) ipath = argv[i];
        else if (!out) out = argv[i];
    }
    item it;
    if (!w || !ipath || !out || K < 1 || item_read(ipath, &it)) return fprintf(stderr, "inkpaint sample: --weights F ITEM OUT [options]\n"), 2;
    const int C = it.S;
    if (C % 8) return fprintf(stderr, "inkpaint: the item's side %d is not a multiple of 8\n", C), 2;
    build_once(C);
    if (nt_load_safetensors(w)) return fprintf(stderr, "inkpaint: cannot load %s\n", w), 1;
    ema_to_params();
    const int64_t c3 = (int64_t)C * C * C;
    float *x0 = malloc(sizeof(float) * (size_t)c3), *cond = malloc(sizeof(float) * IP_NCOND * (size_t)c3), *cno = malloc(sizeof(float) * IP_NCOND * (size_t)c3),
          *x = malloc(sizeof(float) * (size_t)c3), *v = malloc(sizeof(float) * (size_t)c3), *vu = malloc(sizeof(float) * (size_t)c3), sty[NSTY] = {0};
    item_crop(&it, C, 0, 0, 0, 0, x0, cond);
    sty[it.style] = 1;
    if (!strcmp(ink, "erase")) for (int64_t i = 0; i < c3; i++) cond[7 * c3 + i] = 1, cond[8 * c3 + i] = 0;
    else if (!strcmp(ink, "none")) memset(cond + 7 * c3, 0, sizeof(float) * (size_t)(2 * c3));
    else if (strcmp(ink, "keep")) return fprintf(stderr, "inkpaint: --ink keep|erase|none\n"), 2;
    memcpy(cno, cond, sizeof(float) * IP_NCOND * (size_t)c3);
    for (int64_t i = 0; i < c3; i++) cno[7 * c3 + i] = 1, cno[8 * c3 + i] = 0;   /* (the guidance's reference: no ink) */
    gauss(&seed, x, c3);
    for (int k = 0; k < K; k++) {
        const double t = 1 - (double)k / K, tn = 1 - (double)(k + 1) / K;
        velocity(C, x, x0, cond, t, sty, v);
        if (guide != 1) {
            velocity(C, x, x0, cno, t, sty, vu);
            for (int64_t i = 0; i < c3; i++) v[i] = vu[i] + (float)guide * (v[i] - vu[i]);
        }
        if (stoch > 0 && k + 1 < K) {   /* x0 and eps from v, eps partly renewed: x(tn) = (1 - tn) x0 + tn (sqrt(1 - s^2) eps + s xi) */
            gauss(&seed, vu, c3);
            const double a = sqrt(1 - stoch * stoch);
            for (int64_t i = 0; i < c3; i++) {
                const double x0h = x[i] - t * v[i], eh = x[i] + (1 - t) * v[i];
                x[i] = (float)((1 - tn) * x0h + tn * (a * eh + stoch * vu[i]));
            }
        } else
            for (int64_t i = 0; i < c3; i++) x[i] += (float)(tn - t) * v[i];
    }
    uint8_t *o = malloc((size_t)c3);
    for (int64_t i = 0; i < c3; i++) {
        const float y = cond[i] > 0 ? x[i] : x0[i];
        o[i] = (uint8_t)lrintf(fminf(fmaxf(y, -1), 1) * 127.5f + 127.5f);
    }
    const size_t cap = ZSTD_compressBound((size_t)c3);
    void *z = malloc(cap);
    const size_t zn = ZSTD_compress(z, cap, o, (size_t)c3, 9);
    FILE *f = fopen(out, "wb");
    if (ZSTD_isError(zn) || !f || fwrite(z, 1, zn, f) != zn || fclose(f)) return fprintf(stderr, "inkpaint: cannot write %s\n", out), 1;
    printf("inkpaint sample: %s, %d^3, ink %s, guide %.3g, %d steps -> %s\n", ipath, C, ink, guide, K, out);
    return 0;
}

/* ---- the reference check ---- */
enum { RB = 2, RC = 16 };
static void wfile(const char *dir, const char *name, const float *v, int64_t n)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(v, sizeof(float), (size_t)n, f) != (size_t)n || fclose(f)) fprintf(stderr, "inkpaint: cannot write %s\n", p), exit(1);
}
static float *rfile(const char *dir, const char *name, int64_t n)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    float *v = malloc(sizeof(float) * (size_t)n);
    if (!f || fread(v, sizeof(float), (size_t)n, f) != (size_t)n) fprintf(stderr, "inkpaint: cannot read %s\n", p), exit(1);
    fclose(f);
    return v;
}
static void ref_batch(batch *b, uint64_t *s)
{
    const int64_t c3 = RC * RC * RC;
    batch_alloc(b, RB, RC);
    gauss(s, b->x0, RB * c3), gauss(s, b->eps, RB * c3);
    for (int i = 0; i < RB; i++) {
        b->t[i] = (float)(0.2 + 0.6 * i), ip_four(b->t[i], b->four + 256 * i), b->sty[NSTY * i + 3 * i + 1] = 1;
        float *c = b->cond + IP_NCOND * c3 * i;
        for (int64_t j = 0; j < c3; j++) {
            c[j] = unif(s) < 0.4 ? 1.f : 0.f;
            for (int k = 1; k < IP_NCOND; k++) c[k * c3 + j] = (float)(unif(s) * 2 - 1);
            c[7 * c3 + j] = unif(s) < 0.5 ? 1.f : 0.f, c[9 * c3 + j] = unif(s) < 0.5 ? 1.f : 0.f;
        }
    }
}
static int refgen_main(const char *dir)
{
    build_once(RC);
    uint64_t s = 99;
    for (int i = 0; i < NPS; i++) {   /* every parameter perturbed: no zero-initialised layer hides a gradient */
        const int64_t n = nt_numel(PS[i].p);
        float *v = malloc(sizeof(float) * (size_t)n);
        gauss(&s, v, n);
        int64_t fan = 1;
        for (int d = 1; d < nt_rank(PS[i].p); d++) fan *= nt_dim(PS[i].p, d);
        const int gnw = strstr(PS[i].name, ".n") && strstr(PS[i].name, ".weight") && nt_rank(PS[i].p) == 1;
        for (int64_t j = 0; j < n; j++) v[j] = gnw ? 1 + 0.1f * v[j] : nt_rank(PS[i].p) == 1 ? 0.1f * v[j] : v[j] / sqrtf((float)fan);
        nt_param_set(PS[i].p, v);
        free(v);
    }
    char p[1024];
    snprintf(p, sizeof p, "%s/weights.safetensors", dir);
    if (nt_save_safetensors(p)) return fprintf(stderr, "inkpaint: cannot write %s\n", p), 1;
    batch b;
    ref_batch(&b, &s);
    const int64_t c3 = RC * RC * RC;
    wfile(dir, "x0.f32", b.x0, RB * c3), wfile(dir, "eps.f32", b.eps, RB * c3), wfile(dir, "t.f32", b.t, RB), wfile(dir, "sty.f32", b.sty, RB * NSTY);
    wfile(dir, "cond.f32", b.cond, IP_NCOND * RB * c3);
    printf("inkpaint refgen: %d parameters, inputs %d x %d^3 -> %s\n", NPS, RB, RC, dir);
    return 0;
}
static int cmp(const char *what, const float *a, const float *b, int64_t n, double tol)
{
    double e = 0, r = 0;
    for (int64_t i = 0; i < n; i++) e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]), r += (double)b[i] * b[i];
    const double rel = sqrt(e / (r > 0 ? r : 1));
    printf("inkpaint ref: %-26s rel rms err %.3g  ref rms %.4g  %s\n", what, rel, sqrt(r / (double)n), rel <= tol ? "ok" : "FAIL");
    return !(rel <= tol);
}
static int ref_main(const char *dir)
{
    build_once(RC);
    char p[1024];
    snprintf(p, sizeof p, "%s/weights.safetensors", dir);
    if (nt_load_safetensors(p)) return fprintf(stderr, "inkpaint: cannot load %s\n", p), 1;
    const int64_t c3 = RC * RC * RC;
    batch b = {RB, RC, rfile(dir, "x0.f32", RB * c3), rfile(dir, "eps.f32", RB * c3), rfile(dir, "t.f32", RB), nullptr, rfile(dir, "sty.f32", RB * NSTY),
               rfile(dir, "cond.f32", IP_NCOND * RB * c3)};
    b.four = malloc(sizeof(float) * 256 * RB);
    for (int i = 0; i < RB; i++) ip_four(b.t[i], b.four + 256 * i);
    static const char *GN[] = {"net.cin.weight", "net.t.0.weight", "net.sty.weight", "net.enc0.0.film.weight", "net.enc3.1.c2.weight", "net.down2.weight",
                               "net.dec1.0.sk.weight", "net.up0.weight", "net.dec0.1.n2.weight", "net.out.c.weight"};
    enum { NG = sizeof GN / sizeof *GN };
    nt wrt[NG], g[NG];
    float *gv[NG], loss = 0, *vel = malloc(sizeof(float) * (size_t)(RB * c3));
    for (int i = 0; i < NG; i++) {
        wrt[i] = nullptr;
        for (int k = 0; k < NPS; k++)
            if (!strcmp(PS[k].name, GN[i])) wrt[i] = PS[k].p;
        if (!wrt[i]) return fprintf(stderr, "inkpaint: no parameter %s\n", GN[i]), 1;
    }
    nt_step_begin();
    nt l = batch_loss(&b);
    nt_grad(l, NG, wrt, g);
    nt_out(l, &loss);
    for (int i = 0; i < NG; i++) gv[i] = malloc(sizeof(float) * (size_t)nt_numel(wrt[i])), nt_out(g[i], gv[i]);
    nt x0 = nt_input(NT_F32, 5, (int64_t[]){RB, 1, RC, RC, RC}, b.x0), cd = nt_input(NT_F32, 5, (int64_t[]){RB, IP_NCOND, RC, RC, RC}, b.cond);
    nt_out(ip_net(P, ip_input(nt_input(NT_F32, 5, (int64_t[]){RB, 1, RC, RC, RC}, b.eps), x0, cd), nt_input(NT_F32, 2, (int64_t[]){RB, 256}, b.four),
                  nt_input(NT_F32, 2, (int64_t[]){RB, NSTY}, b.sty)),
           vel);
    nt_step_end();
    int bad = cmp("loss", &loss, rfile(dir, "loss.f32", 1), 1, 1e-4);
    bad |= cmp("velocity (x_t = eps)", vel, rfile(dir, "vel.f32", RB * c3), RB * c3, 1e-4);
    for (int i = 0; i < NG; i++) {
        snprintf(p, sizeof p, "g_%s.f32", GN[i]);
        char w[96];
        snprintf(w, sizeof w, "grad %s", GN[i]);
        bad |= cmp(w, gv[i], rfile(dir, p, nt_numel(wrt[i])), nt_numel(wrt[i]), 1e-3);
    }
    printf("inkpaint ref: %s\n", bad ? "FAILED" : "all match");
    return bad;
}

static int bench_main(int argc, char **argv)
{
    const int B = atoi(opt(argc, argv, "--batch", "4")), C = atoi(opt(argc, argv, "--crop", "64")), steps = atoi(opt(argc, argv, "--steps", "10"));
    if (B < 1 || C < 8 || C % 8 || steps < 1) return 2;
    const int64_t S = C + 16, V = S * S * S;
    item it = {(int)S, 1, malloc((size_t)((NPL + 1) * V))};
    uint64_t s = 5;
    for (int64_t i = 0; i < NPL * V; i++) it.pl[i] = (uint8_t)(mix64(&s) & 255);
    for (int64_t i = 0; i < V; i++) it.pl[V + i] = (uint8_t)(i % 5 == 0);
    item_occ(&it);
    build_once(C);
    nt *ps = malloc(sizeof(nt) * (size_t)NPS);
    for (int i = 0; i < NPS; i++) ps[i] = PS[i].p;
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, NPS, ps);
    o.beta2 = 0.99, o.lr = 2e-4;
    batch b;
    batch_alloc(&b, B, C);
    double tmin = 1e30, t0 = now();
    for (int k = 0; k < steps + 2; k++) {
        batch_fill(&b, &it, 1, &s, 0.15, 0.1);
        const double a = now();
        const float l = train_step(&b, &o, 0.999);
        const double d = now() - a;
        if (k >= 2) tmin = fmin(tmin, d);
        printf("inkpaint bench: step %d loss %.4f %.1f ms\n", k, l, 1e3 * d);
    }
    printf("inkpaint bench: %d x %d^3, best step %.1f ms (%.2f Mvox/s), %.1f s in all\n", B, C, 1e3 * tmin, B * (double)C * C * C / tmin / 1e6, now() - t0);
    return 0;
}

int main(int argc, char **argv)
{
    nt_prec_net("inkpaint");
    if (argc >= 2 && !strcmp(argv[1], "train")) return train_main(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "sample")) return sample_main(argc, argv);
    if (argc >= 3 && !strcmp(argv[1], "refgen")) return refgen_main(argv[2]);
    if (argc >= 3 && !strcmp(argv[1], "ref")) return ref_main(argv[2]);
    if (argc >= 2 && !strcmp(argv[1], "bench")) return bench_main(argc, argv);
    fprintf(stderr, "usage: inkpaint train|sample|refgen DIR|ref DIR|bench [options] (see the file's head)\n");
    return 2;
}
