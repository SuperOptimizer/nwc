/* inksdk: the ink models of LimeGS/ink-sdk (include/nt_ink.h, lib/ink*.c) on a surface volume, matched against the SDK.

     build/examples/inksdk list
     build/examples/inksdk run PROFILE [options]
       --models DIR        the SDK's models directory (`ink-sdk fetch --models-dir DIR`); the profile's checkpoint in it
       --ckpt PATH         a checkpoint instead (none: random weights)
       --weights FILE      safetensors over it (examples/cropread's output: the same net and configuration)
       --vol FILE D H W    the surface volume, raw uint8 [D][H][W] at the profile's scale
       --zarr PATH --box Z0 Y0 X0 D H W   or a box of a zarr array (local, uint8)
       --dir f|r|b|auto    directions (default the profile's; canonical_2um and gambiarra: f only); auto (reader5): the one its
                           autofocus nets take for the right one, both when they are not sure
       --offsets           reader5: with --out, also the focus offsets (forward_offset.f32 / reverse_offset.f32), in layers
       --batch N           tiles a step (default the profile's; run on a studio profile: 16, the faster)
       --prec mixed|16bit  studio's number formats on the GPU (docs/nets.md, "Studio: mixed or 16-bit"): mixed (the default of
                           studio@softloss-20261023 on an RTX 50) runs all but the first layers and the head in 8 bits; 16bit (the
                           default of every other checkpoint, and on an RTX 30 or 40, where it is the faster) for faint marks and
                           final pages. reader5: 16bit, mixed (its default:
                           8 bits where they do not show) or fast (docs/nets.md, "reader-v5")
                           the ink_9um nets and ink2d: 16bit keeps the maps between the layers in bf16 (Reader V3's
                           and ink2d's default: a sixth to a fifth less time), 32bit in f32 (the others' default)
       --tile N            another tile than the profile's (a multiple of 32, of 64 for dino3d and reader5; the ink_9um nets, canonical_2um,
                           hecate@2.4um, gambiarra, dino3d, reader5 and ink2d, which are convolutional), at the same ratio of stride to tile
       --stride N          another stride than the profile's (those nets - the ink_9um ones: from half the tile, their own, on - and studio:
                           96 is its crop, one window a pixel); fewer windows a pixel, the same blend
       --shift N           the volume from its row N and column N on: the same surface under another window grid (how far a map
                           depends on the grid is what a longer stride's difference is judged against)
       --ask FILE          studio: the volume holds pieces side by side, rectangles with a row or column of 0 or more between them.
                           FILE is u8 [H][W]: 0 between pieces, 1 a piece's pixel, 2 a pixel that is wanted. Each piece gets
                           windows of its own, whole inside it; those whose crop holds no 2 are not run. valid.u8: what was read
       --out DIR           forward.f32 / reverse.f32 / mean.f32 / valid.u8 ([H][W])
       --u8                with --out: forward.u8 / reverse.u8 / mean.u8 in place of all those: 1 + 254 p rounded, 0 not read
       --jobs FILE         volumes one after another, the net loaded and built once: a line each, "FILE D H W OUT [ASK]" (-: stdin,
                           as they come); a line each on stdout, "inksdk: done OUT .." or "inksdk: failed OUT: why"
       --ref DIR           compare with DIR's forward.f32 / reverse.f32 (the SDK's maps, tools: inksdk_ref.py)
       --tiles DIR         instead of the pipeline: the net on DIR/tiles_x.f32 ([n][depth][tile][tile], prepared) against
                           DIR/tiles_y.f32 ([n][tile][tile] probabilities)
       --bench N           run the pipeline N more times, report the fastest and the median
       --float             the maps before the SDK's 8-bit write (precision comparisons: scripts/mapcmp.py)
       --tta N             test-time augmentation: the pipeline on N of the 8 in-plane dihedral transforms of the volume
                           (identity, flip x, flip y, rotate 180, transpose, rotate 90, rotate 270, anti-transpose; N = 1, 2,
                           4 or 8 takes the first N), each map transformed back; the maps the mean of the N, valid the union.
                           ink2d: each window's N views in one batch, the mean of the logits (ink_set_views)
       --crop C            one-crop test: the net sees one C x C crop of the volume at a time, centred in its tile, nothing else;
       --cstride S         crops every S px (default C / 2), blended with a Hann window over the crop
       --cfill z|m         the tile outside the crop: 0 (as past a volume's edge), or the crop mirrored about its edges
     build/examples/inksdk train PROFILE [--models DIR | --ckpt PATH] (--vol F D H W | --zarr ..) --labels F [options]
       the checkpoint config's training recipe (families with one: ink9um), forward-direction tiles of the volume at random
       positions (seed 1), prepared as the pipeline prepares them:
       --labels FILE       uint8 [H][W]: ink where > 127
       --mask FILE         uint8 [H][W]: supervised where nonzero (default everywhere)
       --steps N           optimiser steps (default 100), --batch N tiles a step
       --lr X --warmup N   peak learning rate (default the config's), warmup steps then cosine to 0 over the steps
                           (train.py's diffusers_cosine_warmup; default warmup steps / 10)
       --save PATH         the trained tensors as safetensors (state-dict names) */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt.h"
#include "nt_data.h"
#include "nt_ink.h"

static int cmp_dbl(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static void *readall(const char *path, int64_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { fclose(f), free(p); return nullptr; }
    fclose(f);
    *len = n;
    return p;
}
/* the in-plane dihedral transform t (0..7) of pixel (y, x) of an h x w image: its position in the transformed image (whose
   size is w x h when t >= 4); bit 0 flips x, bit 1 flips y, bit 2 transposes first */
static void dih(int t, int64_t h, int64_t w, int64_t y, int64_t x, int64_t *ty, int64_t *tx)
{
    if (t & 4) { const int64_t a = y; y = x, x = a, h ^= w, w ^= h, h ^= w; }
    *ty = t & 2 ? h - 1 - y : y, *tx = t & 1 ? w - 1 - x : x;
}
/* ink_infer averaged over the first n dihedral transforms of the volume (n = 1: ink_infer itself) */
static int64_t infer_tta(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev,
                         uint8_t *valid, int n)
{
    static const int ORD[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    if (!ink_set_views(m, n)) n = 1;
    if (n <= 1) return ink_infer(m, vol, D, H, W, dir, fwd, rev, valid);
    const int64_t P = H * W;
    uint8_t *tv = malloc((size_t)(D * P)), *tval = malloc((size_t)P);
    float *tf = calloc((size_t)P, sizeof(float)), *tr = calloc((size_t)P, sizeof(float));
    memset(fwd, 0, sizeof(float) * (size_t)P), memset(rev, 0, sizeof(float) * (size_t)P);
    if (valid) memset(valid, 0, (size_t)P);
    int64_t tiles = 0;
    ink_stats tot = {0};
    for (int k = 0; k < n; k++) {
        const int t = ORD[k];
        const int64_t h = t & 4 ? W : H, w = t & 4 ? H : W;
        for (int64_t z = 0; z < D; z++)
            for (int64_t y = 0; y < H; y++)
                for (int64_t x = 0; x < W; x++) {
                    int64_t a, b;
                    dih(t, H, W, y, x, &a, &b);
                    tv[z * P + a * w + b] = vol[z * P + y * W + x];
                }
        const int64_t r = ink_infer(m, tv, D, h, w, dir, tf, tr, tval);
        if (r < 0) return r;
        tiles += r;
        const ink_stats s = ink_last_stats();
        tot.step_s += s.step_s, tot.host_s += s.host_s, tot.tiles += s.tiles, tot.steps += s.steps;
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) {
                int64_t a, b;
                dih(t, H, W, y, x, &a, &b);
                fwd[y * W + x] += tf[a * w + b] / (float)n, rev[y * W + x] += tr[a * w + b] / (float)n;
                if (valid) valid[y * W + x] |= tval[a * w + b];
            }
    }
    printf("inksdk: tta %d: %lld tiles, steps %.2f s, host %.2f s\n", n, (long long)tot.tiles, tot.step_s, tot.host_s);
    free(tv), free(tval), free(tf), free(tr);
    return tiles;
}
/* infer_crops' batches in flight: a thread cuts and prepares the crops, the calling thread runs the net, another blends, each in the crops'
   order, so the map is the one-thread loop's to the bit */
enum { CROP_SLOTS = 4 };
typedef struct {
    int st;   /* 0 free, 1 prepared, 2 run */
    int64_t k, *cy, *cx;   /* k 0: the end */
    float *x, *y;
} crop_slot;
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    crop_slot s[CROP_SLOTS];
    ink_model *m;
    const uint8_t *vol;
    int64_t D, H, W, C, S, T, B, tv;
    int dir, mirror;
    float *out, *w;
} crop_run;
static void crop_wait(crop_run *r, const crop_slot *s, int st)
{
    pthread_mutex_lock(&r->mu);
    while (s->st != st) pthread_cond_wait(&r->cv, &r->mu);
    pthread_mutex_unlock(&r->mu);
}
static void crop_set(crop_run *r, crop_slot *s, int st)
{
    pthread_mutex_lock(&r->mu);
    s->st = st;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
}
/* the crop's row or column a tile's reads: -1 outside it (mirrored about its edge voxels with mirror) */
static int64_t crop_at(int64_t i, int64_t o0, int64_t C, int mirror)
{
    int64_t a = i - o0;
    if ((a < 0 || a >= C) && mirror) a = a < 0 ? -a : 2 * (C - 1) - a;
    return a >= 0 && a < C ? a : -1;
}
static void *crop_read(void *v)
{
    crop_run *r = v;
    const int64_t T = r->T, C = r->C, H = r->H, W = r->W, S = r->S, o0 = (T - C) / 2;
    uint8_t *t = malloc((size_t)(r->D * T * T));
    int64_t *at = malloc(sizeof(int64_t) * (size_t)T);
    for (int64_t i = 0; i < T; i++) at[i] = crop_at(i, o0, C, r->mirror);
    const int64_t ny = H <= C ? 1 : (H - C + S - 1) / S + 1, nx = W <= C ? 1 : (W - C + S - 1) / S + 1;
    int si = 0;
    crop_slot *s = &r->s[0];
    crop_wait(r, s, 0), s->k = 0;
    for (int64_t q = 0; q < ny * nx; q++) {
        int64_t y0 = q / nx * S, x0 = q % nx * S;
        if (y0 > H - C) y0 = H > C ? H - C : 0;
        if (x0 > W - C) x0 = W > C ? W - C : 0;
        for (int64_t z = 0; z < r->D; z++)
            for (int64_t i = 0; i < T; i++) {
                uint8_t *d = t + (z * T + i) * T;
                if (at[i] < 0 || y0 + at[i] >= H) { memset(d, 0, (size_t)T); continue; }
                const uint8_t *u = r->vol + (z * H + y0 + at[i]) * W + x0;
                for (int64_t j = 0; j < T; j++) d[j] = at[j] >= 0 && x0 + at[j] < W ? u[at[j]] : 0;
            }
        if (ink_prepare_tile(r->m, t, r->D, T, T, r->dir, 0, 0, s->x + s->k * r->tv) != 1) continue;   /* empty */
        s->cy[s->k] = y0, s->cx[s->k] = x0;
        if (++s->k < r->B) continue;
        crop_set(r, s, 1), si = (si + 1) % CROP_SLOTS, s = &r->s[si];
        crop_wait(r, s, 0), s->k = 0;
    }
    if (s->k) crop_set(r, s, 1), si = (si + 1) % CROP_SLOTS, s = &r->s[si], crop_wait(r, s, 0), s->k = 0;
    crop_set(r, s, 1);
    free(t), free(at);
    return nullptr;
}
static void *crop_blend(void *v)
{
    crop_run *r = v;
    const int64_t T = r->T, C = r->C, H = r->H, W = r->W, o0 = (T - C) / 2;
    float *g = malloc(sizeof(float) * (size_t)(C * C));
    for (int64_t i = 0; i < C; i++)
        for (int64_t j = 0; j < C; j++) {
            const double hy = 0.5 - 0.5 * cos(2 * M_PI * ((double)i + 0.5) / (double)C), hx = 0.5 - 0.5 * cos(2 * M_PI * ((double)j + 0.5) / (double)C);
            g[i * C + j] = (float)fmax(hy * hx, 1e-3);
        }
    for (int si = 0;; si = (si + 1) % CROP_SLOTS) {
        crop_slot *s = &r->s[si];
        crop_wait(r, s, 2);
        if (!s->k) break;
        for (int64_t c = 0; c < s->k; c++)
            for (int64_t i = 0; i < C && s->cy[c] + i < H; i++)
                for (int64_t j = 0; j < C && s->cx[c] + j < W; j++) {
                    const int64_t o = (s->cy[c] + i) * W + s->cx[c] + j;
                    r->out[o] += g[i * C + j] * s->y[(c * T + o0 + i) * T + o0 + j], r->w[o] += g[i * C + j];
                }
        crop_set(r, s, 0);
    }
    free(g);
    return nullptr;
}
/* The map when every crop of C x C px is inferred alone: the tile holds the crop in its middle and zeros or the crop's own
   mirror image around it, so no value from outside the crop reaches the net or its normalisation. Returns the crops run. */
static int64_t infer_crops(ink_model *m, const ink_profile *p, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t C,
                           int64_t S, int mirror, float *out, uint8_t *valid)
{
    const int64_t T = p->tile, tv = (int64_t)p->depth * T * T, P = H * W, B = ink_model_batch(m);
    crop_run r = {.m = m, .vol = vol, .D = D, .H = H, .W = W, .C = C, .S = S, .T = T, .B = B, .tv = tv, .dir = dir, .mirror = mirror, .out = out,
                  .w = calloc((size_t)P, sizeof(float))};
    pthread_mutex_init(&r.mu, nullptr), pthread_cond_init(&r.cv, nullptr);
    for (int i = 0; i < CROP_SLOTS; i++)
        r.s[i].x = malloc(sizeof(float) * (size_t)(B * tv)), r.s[i].y = malloc(sizeof(float) * (size_t)(B * T * T)),
        r.s[i].cy = malloc(sizeof(int64_t) * (size_t)B), r.s[i].cx = malloc(sizeof(int64_t) * (size_t)B);
    memset(out, 0, sizeof(float) * (size_t)P);
    pthread_t rt, bt;
    if (pthread_create(&rt, nullptr, crop_read, &r) || pthread_create(&bt, nullptr, crop_blend, &r)) { fprintf(stderr, "inksdk: no thread\n"); exit(1); }
    double tnet = 0, t1 = 0;
    int64_t nst = 0, n1 = 0, n = 0;
    for (int si = 0;; si = (si + 1) % CROP_SLOTS) {
        crop_slot *s = &r.s[si];
        crop_wait(&r, s, 1);
        const int64_t k = s->k;
        if (k) {
            const double tn = ink_now();
            ink_run_tiles(m, s->x, k, s->y);
            tnet += ink_now() - tn, nst++, n += k;
            if (nst == 1) t1 = ink_now(), n1 = k, tnet = 0;
        }
        crop_set(&r, s, 2);
        if (!k) break;
    }
    pthread_join(rt, nullptr), pthread_join(bt, nullptr);
    for (int64_t i = 0; i < P; i++) out[i] = r.w[i] > 0 ? out[i] / r.w[i] : 0, valid[i] |= r.w[i] > 0;
    if (nst > 1) printf("inksdk: after the first step: %.2f ms a crop (net %.2f), %lld steps\n", (ink_now() - t1) * 1e3 / (double)(n - n1), tnet * 1e3 / (double)(n - n1), (long long)nst);
    for (int i = 0; i < CROP_SLOTS; i++) free(r.s[i].x), free(r.s[i].y), free(r.s[i].cy), free(r.s[i].cx);
    free(r.w);
    return n;
}
static void writef(const char *dir, const char *name, const void *p, size_t n)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n) fprintf(stderr, "inksdk: cannot write %s\n", path);
    if (f) fclose(f);
}
/* max / mean |a - b| and the Pearson correlation over the pixels where either is nonzero */
static void compare(const char *what, const float *a, const float *b, int64_t n)
{
    double mx = 0, sum = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    int64_t k = 0, bad = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - b[i]);
        if (!(d == d)) { bad++; continue; }
        mx = fmax(mx, d), sum += d;
        if (a[i] == 0 && b[i] == 0) continue;
        sa += a[i], sb += b[i], saa += (double)a[i] * a[i], sbb += (double)b[i] * b[i], sab += (double)a[i] * b[i], k++;
    }
    const double c = k ? (sab - sa * sb / k) / sqrt(fmax(saa - sa * sa / k, 1e-30) * fmax(sbb - sb * sb / k, 1e-30)) : 0;
    printf("inksdk: %-8s max |d| %.3g  mean |d| %.3g  corr %.6f  (%lld px%s)\n", what, mx, sum / (double)n, c, (long long)n,
           bad ? ", NaN" : "");
}

/* the maps of one volume, as --out and --u8 say */
static void put_maps(const char *out, int u8, int dir, int64_t H, int64_t W, const float *fwd, const float *rev, const uint8_t *valid)
{
    const size_t n = (size_t)(H * W);
    float *mean = dir == INK_BOTH ? malloc(sizeof(float) * n) : nullptr;
    for (size_t i = 0; mean && i < n; i++) mean[i] = (fwd[i] + rev[i]) / 2;
    const float *f[3] = {dir & 1 ? fwd : nullptr, dir & 2 ? rev : nullptr, mean};
    static const char *const nm[2][3] = {{"forward.f32", "reverse.f32", "mean.f32"}, {"forward.u8", "reverse.u8", "mean.u8"}};
    uint8_t *q = u8 ? malloc(n) : nullptr;
    for (int d = 0; d < 3; d++) {
        if (!f[d]) continue;
        if (!u8) { writef(out, nm[0][d], f[d], sizeof(float) * n); continue; }
        for (size_t i = 0; i < n; i++) q[i] = valid[i] ? (uint8_t)nearbyintf(fminf(fmaxf(1 + 254 * f[d][i], 1), 255)) : 0;
        writef(out, nm[1][d], q, n);
    }
    if (!u8) writef(out, "valid.u8", valid, n);
    free(mean), free(q);
}
/* --jobs: volumes one after another with one loaded net and one built program. A line a volume, "FILE D H W OUT [ASK]"; a line of
   answer each, on stdout: "inksdk: done OUT ..." or "inksdk: failed OUT: why", and on with the next */
typedef struct { int64_t C, S; int mirror; } crop_opt;   /* --crop, --cstride, --cfill; C 0: whole */
static int run_jobs(ink_model *m, const ink_profile *p, const char *list, int dir, int u8, crop_opt cr)
{
    FILE *f = strcmp(list, "-") ? fopen(list, "r") : stdin;
    if (!f) return fprintf(stderr, "inksdk: cannot read %s\n", list), 1;
    char l[4096], volf[1024], out[1024], askf[1024];
    int bad = 0;
    while (fgets(l, sizeof l, f)) {
        long long D = 0, H = 0, W = 0;
        const int k = sscanf(l, "%1023s %lld %lld %lld %1023s %1023s", volf, &D, &H, &W, out, askf);
        if (k < 1 || volf[0] == '#') continue;
        const double t0 = ink_now();
        const char *why = nullptr;
        int64_t len = 0, la = 0, nc = 0;
        uint8_t *vol = nullptr, *ask = nullptr, *valid = nullptr;
        float *fwd = nullptr, *rev = nullptr;
        if (k < 5 || D < 1 || H < 1 || W < 1) why = "not FILE D H W OUT [ASK]", k < 5 ? (void)snprintf(out, sizeof out, "?") : (void)0;
        else if (vol = readall(volf, &len), !vol || len != D * H * W) why = "the volume's file does not hold D H W bytes";
        else if (k > 5 && (ask = readall(askf, &la), !ask || la != H * W || p->fam != INK_STUDIO || cr.C)) why = "ASK: u8 [H][W], studio, without --crop";
        else {
            const size_t n = (size_t)(H * W);
            fwd = calloc(n, sizeof(float)), rev = calloc(n, sizeof(float)), valid = calloc(n, 1);
            if (p->fam == INK_STUDIO) ink_studio_ask(ask);
            for (int d = 1; d <= 2 && cr.C; d++)
                if (dir & d) nc += infer_crops(m, p, vol, D, H, W, d, cr.C, cr.S, cr.mirror, d == 1 ? fwd : rev, valid);
            if (!cr.C && ink_infer(m, vol, D, H, W, dir, fwd, rev, valid) < 0) why = "the net failed";
            else put_maps(out, u8, dir, H, W, fwd, rev, valid);
        }
        const ink_stats s = ink_last_stats();
        if (why) printf("inksdk: failed %s: %s\n", out, why), bad = 1;
        else if (cr.C) printf("inksdk: done %s %lld crops: %.2f with the files\n", out, (long long)nc, ink_now() - t0);
        else printf("inksdk: done %s %lld tiles in %lld steps: %.2f s, %.2f with the files\n", out, (long long)s.tiles, (long long)s.steps, s.step_s + s.host_s, ink_now() - t0);
        fflush(stdout);
        free(vol), free(ask), free(fwd), free(rev), free(valid);
    }
    if (f != stdin) fclose(f);
    return bad;
}
int main(int argc, char **argv)
{
    if (argc < 2 || ((!strcmp(argv[1], "run") || !strcmp(argv[1], "train")) && argc < 3)) {
        fprintf(stderr, "usage: inksdk list | run PROFILE [--models DIR | --ckpt PATH] (--vol F D H W | --zarr P --box z y x d h w)\n"
                        "       [--dir f|r|b] [--batch N] [--out DIR] [--ref DIR] [--tiles DIR] [--bench N] [--float] [--tta N] [--prec mixed|16bit] [--ask FILE] [--u8] [--jobs FILE|-]\n");
        return 2;
    }
    if (!strcmp(argv[1], "list")) {
        for (int i = 0; i < ink_nprofiles; i++) {
            const ink_profile *p = &ink_profiles[i];
            printf("%-40s %-12s %5.2f um  depth %2d  tile %3d  stride %3d  %s\n", p->id, ink_family_name(p->fam), p->um, p->depth, p->tile,
                   p->stride, p->ckpt);
        }
        return 0;
    }
    const ink_profile *p = ink_profile_find(argv[2]);
    if (!p) { fprintf(stderr, "inksdk: unknown profile %s (inksdk list)\n", argv[2]); return 2; }
    ink_profile pt = *p;   /* --tile N, --stride N */
    const int r3d = p->fam == INK_CANONICAL || p->fam == INK_HECATE || p->fam == INK_GAMBIARRA || p->fam == INK_DINO3D || p->fam == INK_READER5 || p->fam == INK_INK2D;
    for (int i = 3; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--tile")) {
            pt.tile = atoi(argv[i + 1]), pt.stride = (int)((int64_t)p->stride * pt.tile / p->tile);
            if (p->fam == INK_STUDIO && pt.tile > 128 && pt.tile % 32 == 0) { pt.stride = pt.tile - 64; continue; }   /* (its crop less 32 px of overlap) */
            if ((p->fam != INK_INK9UM && !r3d && p->fam != INK_STUDIO) || pt.tile < 64 || (p->fam == INK_STUDIO && pt.tile != 128) || pt.tile % (p->fam == INK_DINO3D || p->fam == INK_READER5 ? 64 : 32))
                return fprintf(stderr, "inksdk: --tile: a multiple of 32 (dino3d, reader5: 64), the ink_9um, 2.4 um, gambiarra, reader5 and ink2d nets, studio from 128\n"), 2;
        }
    for (int i = 3; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--stride")) {
            pt.stride = atoi(argv[i + 1]);
            if ((!r3d && p->fam != INK_STUDIO && p->fam != INK_INK9UM) || pt.stride < (p->fam == INK_INK9UM ? pt.tile / 2 : 1) || pt.stride > (p->fam == INK_STUDIO ? pt.tile - 32 : pt.tile))
                return fprintf(stderr, "inksdk: --stride: 1 to the tile (studio: its crop, tile - 32; the ink_9um nets: from half the tile)\n"), 2;
        }
    p = &pt;
    const char *models = nullptr, *ckpt = nullptr, *volf = nullptr, *zarr = nullptr, *out = nullptr, *ref = nullptr, *tiles = nullptr;
    int64_t D = 0, H = 0, W = 0, box[6] = {0};
    int dir = p->direction, batch = 0, bench = 0, steps = 100, warmup = -1, tta = 1, mirror = 0, autodir = 0, offsets = 0, u8 = 0;
    int64_t crop = 0, cstride = 0, shift = 0;
    const char *labf = nullptr, *over = nullptr, *maskf = nullptr, *save = nullptr, *prec = nullptr, *askf = nullptr, *jobs = nullptr;
    double lr = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--models") && i + 1 < argc) models = argv[++i];
        else if (!strcmp(argv[i], "--ckpt") && i + 1 < argc) ckpt = argv[++i];
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) over = argv[++i];
        else if (!strcmp(argv[i], "--vol") && i + 4 < argc) volf = argv[++i], D = atoll(argv[++i]), H = atoll(argv[++i]), W = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--zarr") && i + 1 < argc) zarr = argv[++i];
        else if (!strcmp(argv[i], "--box") && i + 6 < argc)
            for (int k = 0; k < 6; k++) box[k] = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--dir") && i + 1 < argc) {
            const char c = argv[++i][0];
            autodir = c == 'a';
            dir = c == 'f' ? INK_FORWARD : c == 'r' ? INK_REVERSE : INK_BOTH;
        } else if ((!strcmp(argv[i], "--tile") || !strcmp(argv[i], "--stride")) && i + 1 < argc) i++;
        else if (!strcmp(argv[i], "--shift") && i + 1 < argc) shift = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prec") && i + 1 < argc) prec = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--ref") && i + 1 < argc) ref = argv[++i];
        else if (!strcmp(argv[i], "--tiles") && i + 1 < argc) tiles = argv[++i];
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--offsets")) offsets = 1;
        else if (!strcmp(argv[i], "--float")) ink_set_float_maps(1);
        else if (!strcmp(argv[i], "--tta") && i + 1 < argc) tta = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--crop") && i + 1 < argc) crop = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--ask") && i + 1 < argc) askf = argv[++i];
        else if (!strcmp(argv[i], "--u8")) u8 = 1;
        else if (!strcmp(argv[i], "--jobs") && i + 1 < argc) jobs = argv[++i];
        else if (!strcmp(argv[i], "--cstride") && i + 1 < argc) cstride = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--cfill") && i + 1 < argc) mirror = argv[++i][0] == 'm';
        else if (!strcmp(argv[i], "--labels") && i + 1 < argc) labf = argv[++i];
        else if (!strcmp(argv[i], "--mask") && i + 1 < argc) maskf = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = atof(argv[++i]);
        else if (!strcmp(argv[i], "--save") && i + 1 < argc) save = argv[++i];
        else { fprintf(stderr, "inksdk: unknown option %s\n", argv[i]); return 2; }
    }
    if (prec && (p->fam == INK_INK9UM || p->fam == INK_INK2D) && strcmp(prec, "16bit") && strcmp(prec, "32bit")) return fprintf(stderr, "inksdk: --prec: 16bit or 32bit for the ink_9um nets and ink2d\n"), 2;
    if (prec && p->fam != INK_INK9UM && p->fam != INK_INK2D && ((p->fam != INK_STUDIO && p->fam != INK_READER5) || (strcmp(prec, "mixed") && strcmp(prec, "16bit") && (p->fam != INK_READER5 || strcmp(prec, "fast")))))
        return fprintf(stderr, "inksdk: --prec: mixed or 16bit, the studio profiles and reader5 only (reader5: fast too)\n"), 2;
    if (crop < 0 || crop > p->tile) return fprintf(stderr, "inksdk: --crop %lld: 1 to the tile (%d)\n", (long long)crop, p->tile), 2;
    if (crop && cstride <= 0) cstride = crop > 1 ? crop / 2 : 1;
    if ((autodir || offsets) && p->fam != INK_READER5) return fprintf(stderr, "inksdk: --dir auto, --offsets: reader5 only\n"), 2;
    /* (canonical_2um and gambiarra read forward only: their library pipelines fill the reversed map with zeros, which scored as AUC .500) */
    if ((p->fam == INK_CANONICAL || p->fam == INK_GAMBIARRA) && !strcmp(argv[1], "run") && dir & INK_REVERSE) {
        const char *how = "for the other direction stack the layers the other way round and run --dir f";
        if (dir == INK_REVERSE) return fprintf(stderr, "inksdk: %s reads forward only: %s\n", p->id, how), 2;
        fprintf(stderr, "inksdk: %s reads forward only: no reverse.f32 or mean.f32; %s\n", p->id, how);
        dir = INK_FORWARD;
    }
    if (p->fam == INK_STUDIO && !strcmp(argv[1], "run")) {
        if (!batch) batch = pt.tile <= 128 ? 16 : pt.tile <= 256 ? 4 : pt.tile <= 384 ? 2 : 1;
        /* (src/prectab.inc's studio line is keyed by the graph, which every studio checkpoint shares, and judged on one of them:
           the others, and --ckpt, run it only when asked) */
        if (!prec) prec = ckpt ? "16bit" : "auto";
    }
    char cpath[1024];
    if (!ckpt && models) snprintf(cpath, sizeof cpath, "%s/%s", models, p->ckpt), ckpt = cpath;
    if (ckpt && !strcmp(ckpt, "none")) ckpt = nullptr;
    const double t0 = ink_now();
    ink_model *m = ink_model_open(p, ckpt, batch);
    if (!m) return 1;
    if (over && nt_load_safetensors(over)) { fprintf(stderr, "inksdk: cannot load %s\n", over); return 1; }
    if ((p->fam == INK_INK9UM || p->fam == INK_INK2D) && !strcmp(argv[1], "run")) printf("inksdk: maps between the layers in %s\n", !strcmp(ink_formats(m, prec), "16bit") ? "16 bits (--prec 16bit)" : "f32 (--prec 32bit)");
    if (p->fam == INK_READER5) printf("inksdk: reader5, --prec %s\n", ink_formats(m, prec));
    if (p->fam == INK_STUDIO && prec) printf("inksdk: studio in %s\n", !strcmp(ink_formats(m, prec), "16bit") ? "16 bits (--prec 16bit)" : "8 and 16 bits (--prec mixed)");
    printf("inksdk: %s (%s), %.1fM parameters, batch %d, %s in %.1f s\n", p->id, ink_family_name(p->fam), (double)ink_model_nparams(m) / 1e6,
           ink_model_batch(m), ckpt ? ckpt : "random weights", ink_now() - t0);

    if (tiles) {   /* the net alone on the reference's prepared tiles */
        char px[1024], py[1024];
        snprintf(px, sizeof px, "%s/tiles_x.f32", tiles), snprintf(py, sizeof py, "%s/tiles_y.f32", tiles);
        int64_t lx = 0, ly = 0;
        float *x = readall(px, &lx), *y = readall(py, &ly);
        if (!x || !y) { fprintf(stderr, "inksdk: cannot read %s / %s\n", px, py); return 1; }
        const int64_t tv = (int64_t)p->depth * p->tile * p->tile, to = (int64_t)p->tile * p->tile, n = lx / 4 / tv;
        if (ly / 4 != n * to) { fprintf(stderr, "inksdk: %lld tiles in, %lld out\n", (long long)n, (long long)(ly / 4 / to)); return 1; }
        float *o = malloc(sizeof(float) * (size_t)(n * to));
        ink_run_tiles(m, x, n, o);
        compare("tiles", o, y, n * to);
        if (out) writef(out, "tiles_nwc.f32", o, sizeof(float) * (size_t)(n * to));
        ink_model_free(m);
        return 0;
    }

    if (jobs) {
        if (strcmp(argv[1], "run") || tta != 1 || autodir || offsets || shift || bench) return fprintf(stderr, "inksdk: --jobs: run, with --dir f, r or b, --u8, --float and --crop alone\n"), 2;
        setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
        printf("inksdk: ready\n"), fflush(stdout);
        const int r = run_jobs(m, p, jobs, dir, u8, (crop_opt){crop, cstride, mirror});
        ink_model_free(m);
        return r;
    }
    uint8_t *vol = nullptr;
    if (volf) {
        int64_t len = 0;
        vol = readall(volf, &len);
        if (!vol || len != D * H * W) { fprintf(stderr, "inksdk: %s: %lld bytes, not %lld x %lld x %lld\n", volf, (long long)len, (long long)D, (long long)H, (long long)W); return 1; }
    } else if (zarr) {
        nt_arr *a = nt_arr_open(zarr);
        if (!a) { fprintf(stderr, "inksdk: cannot open %s\n", zarr); return 1; }
        D = box[3], H = box[4], W = box[5];
        vol = malloc((size_t)(D * H * W));
        if (nt_arr_read(a, box, NT_D_U8, vol)) { fprintf(stderr, "inksdk: cannot read the box of %s\n", zarr); return 1; }
        nt_arr_close(a);
    } else {
        fprintf(stderr, "inksdk: no volume (--vol or --zarr)\n");
        return 2;
    }
    if (shift > 0 && shift < H && shift < W) {
        const int64_t h = H - shift, w = W - shift;
        for (int64_t z = 0; z < D; z++)
            for (int64_t y = 0; y < h; y++) memmove(vol + (z * h + y) * w, vol + (z * H + y + shift) * W + shift, (size_t)w);
        H = h, W = w;
    }
    if (!strcmp(argv[1], "train")) {
        int64_t ll = 0, lm = 0;
        uint8_t *lab = labf ? readall(labf, &ll) : nullptr, *msk = maskf ? readall(maskf, &lm) : nullptr;
        if (!lab || ll != H * W || (maskf && (!msk || lm != H * W))) { fprintf(stderr, "inksdk: --labels / --mask: uint8 [%lld][%lld]\n", (long long)H, (long long)W); return 2; }
        const int64_t B = ink_model_batch(m), T = p->tile, tv = (int64_t)p->depth * T * T;
        float *x = malloc(sizeof(float) * (size_t)(B * tv)), *y = malloc(sizeof(float) * (size_t)(B * T * T)), *mk = malloc(sizeof(float) * (size_t)(B * T * T));
        uint64_t rng = 1;
        if (warmup < 0) warmup = steps / 10;
        const double t1 = ink_now();
        double first = NAN, last = NAN;
        for (int st = 0; st < steps; st++) {
            for (int64_t b = 0; b < B; b++) {
                int64_t y0 = 0, x0 = 0;
                for (int tries = 0; tries < 1000; tries++) {
                    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
                    y0 = H > T ? (int64_t)(rng % (uint64_t)(H - T + 1)) : 0, x0 = W > T ? (int64_t)((rng >> 32) % (uint64_t)(W - T + 1)) : 0;
                    const int r = ink_prepare_tile(m, vol, D, H, W, INK_FORWARD, y0, x0, x + b * tv);
                    if (r < 0) { fprintf(stderr, "inksdk: %s: no tile preparation for training\n", p->id); return 1; }
                    if (r) break;
                }
                for (int64_t i = 0; i < T; i++)
                    for (int64_t j = 0; j < T; j++) {
                        const int64_t o = b * T * T + i * T + j, yy = y0 + i, xx = x0 + j, in = yy < H && xx < W;
                        y[o] = in && lab[yy * W + xx] > 127;
                        mk[o] = in && (!msk || msk[yy * W + xx]);
                    }
            }
            const double f = st < warmup ? (double)st / (warmup > 1 ? warmup : 1)
                                         : 0.5 * (1 + cos(M_PI * (double)(st - warmup) / (double)(steps - warmup > 1 ? steps - warmup : 1)));
            const double l = ink_train_step(m, x, y, msk || p->fam == INK_INK9UM ? mk : nullptr, lr > 0 ? f * lr : -f);
            if (isnan(l)) return 1;
            if (st == 0) first = l;
            last = l;
            if (st % 10 == 0 || st == steps - 1) printf("inksdk: step %d loss %.5f\n", st, l);
        }
        printf("inksdk: train %s: %d steps of %lld tiles, loss %.5f -> %.5f, %.2f s (%.1f tiles/s)\n", p->id, steps, (long long)B, first, last,
               ink_now() - t1, (double)(steps * B) / (ink_now() - t1));
        if (save && nt_save_safetensors(save)) { fprintf(stderr, "inksdk: cannot write %s\n", save); return 1; }
        ink_model_free(m);
        return 0;
    }
    float *fwd = calloc((size_t)(H * W), sizeof(float)), *rev = calloc((size_t)(H * W), sizeof(float));
    uint8_t *valid = calloc((size_t)(H * W), 1);
    if (crop) {
        const double tc = ink_now();
        int64_t n = 0;
        for (int d = 1; d <= 2; d++)
            if (dir & d) n += infer_crops(m, p, vol, D, H, W, d, crop, cstride, mirror, d == 1 ? fwd : rev, valid);
        printf("inksdk: %lld crops of %lld px, every %lld, fill %s: %.2f s\n", (long long)n, (long long)crop, (long long)cstride,
               mirror ? "mirror" : "0", ink_now() - tc);
        if (out) put_maps(out, u8, dir, H, W, fwd, rev, valid);
        ink_model_free(m);
        return n > 0 ? 0 : 1;
    }
    uint8_t *askv = nullptr;
    if (askf) {
        int64_t len = 0;
        askv = readall(askf, &len);
        if (!askv || len != H * W || p->fam != INK_STUDIO || tta != 1) { fprintf(stderr, "inksdk: --ask: u8 [%lld][%lld], studio, without --tta\n", (long long)H, (long long)W); return 2; }
        ink_studio_ask(askv);
    }
    if (tta != 1 && tta != 2 && tta != 4 && tta != 8) { fprintf(stderr, "inksdk: --tta 1, 2, 4 or 8\n"); return 2; }
    if (autodir) {
        double sc[2];
        ink_find_direction(m, vol, D, H, W, sc);
        dir = fabs(sc[0] - sc[1]) < 0.12 ? INK_BOTH : sc[1] > sc[0] ? INK_REVERSE : INK_FORWARD;
        printf("inksdk: layer order: forward %.2f, reverse %.2f: %s\n", sc[0], sc[1], dir == INK_BOTH ? "not sure, both" : dir == INK_FORWARD ? "forward" : "reverse");
    }
    float *off[2] = {nullptr, nullptr};
    if (offsets && tta == 1) {
        for (int d = 0; d < 2; d++) off[d] = calloc((size_t)(H * W), sizeof(float));
        ink_set_offsets(off[0], off[1]);
    }
    const double tt0 = ink_now();
    int64_t n = infer_tta(m, vol, D, H, W, dir, fwd, rev, valid, tta);
    if (n < 0) return 1;
    ink_stats s = ink_last_stats();
    if (tta > 1) s.tiles = n, s.step_s = ink_now() - tt0, s.host_s = 0;
    const nt_mem_info mi = nt_mem_last();
    printf("inksdk: %lld x %lld x %lld, %lld tiles in %lld steps: %.2f s (steps %.2f s, host %.2f s); arena %.2f GB, parameters %.2f\n", (long long)D, (long long)H, (long long)W,
           (long long)s.tiles, (long long)s.steps, s.step_s + s.host_s, s.step_s, s.host_s, (double)mi.arena / 1e9, (double)mi.params / 1e9);
    double best = 1e30, *bt = calloc((size_t)bench + 1, sizeof *bt);
    for (int b = 0; b < bench; b++) {
        ink_infer(m, vol, D, H, W, dir, fwd, rev, valid);
        s = ink_last_stats();
        best = fmin(best, bt[b] = s.step_s + s.host_s);
    }
    qsort(bt, (size_t)bench, sizeof *bt, cmp_dbl);
    if (bench) printf("inksdk: bench %s: fastest of %d %.3f s (%.1f tiles/s), median %.3f s\n", p->id, bench, best, (double)s.tiles / best, (bt[(bench - 1) / 2] + bt[bench / 2]) / 2);
    free(bt);
    if (out) put_maps(out, u8, dir, H, W, fwd, rev, valid);
    for (int d = 0; d < 2 && out && !u8; d++)
        if (off[d] && dir & 1 << d) writef(out, d ? "reverse_offset.f32" : "forward_offset.f32", off[d], sizeof(float) * (size_t)(H * W));
    if (ref)
        for (int d = 1; d <= 2; d++) {
            if (!(dir & d)) continue;
            char path[1024];
            snprintf(path, sizeof path, "%s/%s.f32", ref, d == 1 ? "forward" : "reverse");
            int64_t len = 0;
            float *r = readall(path, &len);
            if (!r || len != 4 * H * W) { fprintf(stderr, "inksdk: no reference %s\n", path); continue; }
            compare(d == 1 ? "forward" : "reverse", d == 1 ? fwd : rev, r, H * W);
            free(r);
        }
    ink_model_free(m);
    return 0;
}
