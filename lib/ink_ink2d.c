/* The small 2D ink net: Reader V3's kind of net (lib/ink_ink9um.c: a 3D stem that mixes the layers, then a flat U-Net) at 2.81 M
   parameters, taught on the mean of the maps of Reader V3, Reader V4 and Studio. For a quick look at a strip, not in place of those
   three. Its training is not here.

   Net: twice Conv3d 3^3 (no bias), InstanceNorm3d(affine), LeakyReLU(0.01), S channels; one attention logit a voxel (1^3 conv with
   a bias), softmax over the layers; the sum over the layers of features x weights, and their maximum: 2 S channels. Conv 3^2 to F0;
   stages of BasicBlockD (two convs 3^2, the skip an average pool and a 1^2 conv with its norm where the width changes), each but
   the first at half the resolution; up: a 1^2 conv to 4 F and a pixel shuffle, beside the skip, one conv 3^2; the head a 1^2 conv
   with a bias. Every other conv is without a bias and before an InstanceNorm2d(affine, eps 1e-5).
   The shape stands in the safetensors file's metadata: "net" S/F0,F1,../B0,B1,.. (blocks a stage), "tile", "depth".

   Pipeline: the central `depth` layers (D / 2 - depth / 2 on), reversed for the reverse map; windows of the tile every half a tile
   (the last flush with the edge, 0 past it), those without scan under every 8th pixel of the middle layer not run; a window's
   values clipped to its 1st and 99th percentiles, minus the median, over 1.4826 MAD (at least 2 grey levels); the logits, not the
   probabilities, averaged: over a window's views (ink_set_views) and, by a Hann window + .001, over the windows; the sigmoid last.
   Pixels without scan in the middle layer are 0. */
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ink_int.h"

enum { MAXS = 8 };
typedef struct { int stem, ns, feat[MAXS], blocks[MAXS], views, logits; } cfg2;
static const cfg2 SMALL = {12, 6, {18, 36, 72, 108, 144, 144}, {1, 2, 2, 3, 2, 1}, 1, 0};

/* the string under key in a safetensors file's metadata (values without escapes: ours); 0 if there is none */
static int meta(const char *path, const char *key, char *out, size_t cap)
{
    FILE *f = fopen(path, "rb");
    uint64_t n = 0;
    char *h = nullptr;
    int ok = 0;
    if (f && fread(&n, 8, 1, f) == 1 && n < (64u << 20) && (h = malloc((size_t)n + 1)) && fread(h, 1, (size_t)n, f) == n) {
        h[n] = 0;
        char k[64];
        snprintf(k, sizeof k, "\"%s\"", key);
        char *m = strstr(h, "\"__metadata__\""), *e = m ? strchr(m, '}') : nullptr, *v;
        if (e) *e = 0;
        if (e && (v = strstr(m, k))) {
            for (v += strlen(k); isspace((unsigned char)*v) || *v == ':'; v++) {}
            const char *q = *v == '"' ? strchr(v + 1, '"') : nullptr;
            if (q && (size_t)(q - v) <= cap) memcpy(out, v + 1, (size_t)(q - v - 1)), out[q - v - 1] = 0, ok = 1;
        }
    }
    free(h);
    if (f) fclose(f);
    return ok;
}
static int list(const char **s, int *v, int max)   /* numbers with commas between them */
{
    int n = 0;
    for (;; (*s)++) {
        char *e;
        const long a = strtol(*s, &e, 10);
        if (e == *s || a < 1 || a > 4096 || n == max) return 0;
        v[n++] = (int)a, *s = e;
        if (**s != ',') return n;
    }
}
static int open2(ink_model *m, const char *ckpt)
{
    cfg2 *c = malloc(sizeof *c);
    *c = SMALL, m->cfg = c;
    if (m->p->arch) {   /* (tests) {S, stages n, features x n, blocks x n} */
        const int *a = m->p->arch;
        c->stem = a[0], c->ns = a[1];
        for (int s = 0; s < c->ns; s++) c->feat[s] = a[2 + s], c->blocks[s] = a[2 + c->ns + s];
    }
    if (ckpt) {
        char b[256];
        if (!meta(ckpt, "net", b, sizeof b)) { fprintf(stderr, "ink: %s: no \"net\" in a safetensors file's metadata\n", ckpt); return -1; }
        const char *s = b;
        int n = list(&s, &c->stem, 1) && *s == '/' ? (s++, list(&s, c->feat, MAXS)) : 0;
        if (!n || *s++ != '/' || list(&s, c->blocks, MAXS) != n || *s) { fprintf(stderr, "ink: %s: net \"%s\"\n", ckpt, b); return -1; }
        c->ns = n;
        if (!meta(ckpt, "depth", b, sizeof b) || atoi(b) != m->p->depth) { fprintf(stderr, "ink: %s: not %d layers\n", ckpt, m->p->depth); return -1; }
    }
    if (m->p->tile % (1 << (c->ns - 1))) { fprintf(stderr, "ink: %s: the tile, %d, is no multiple of %d\n", m->p->id, m->p->tile, 1 << (c->ns - 1)); return -1; }
    return 0;
}
int ink_set_views(ink_model *m, int n)
{
    if (m->p->fam != INK_INK2D || (n != 1 && n != 2 && n != 4 && n != 8)) return -1;
    ((cfg2 *)m->cfg)->views = n;
    return 0;
}

/* ---- the net ---- */
static nt lrelu(nt x) { return nt_max(x, nt_muls(x, 0.01)); }
static nt cn(nt x, const char *pre, const char *k, int64_t co, int ks, int s)   /* conv ks^2, instance norm: pre.conv<k>, pre.norm<k> */
{
    char a[96], b[96];
    snprintf(a, sizeof a, "%s.conv%s", pre, k), snprintf(b, sizeof b, "%s.norm%s", pre, k);
    return ink_gn(ink_conv(x, a, co, (int[]){ks, ks}, (int[]){s, s}, (int[]){ks / 2, ks / 2}, 0), b, (int)co, 1e-5);
}
static nt block(nt x, const char *pre, int64_t co, int s)
{
    nt o = cn(lrelu(cn(x, pre, "1", co, 3, s)), pre, "2", co, 3, 1), r = x;
    if (s > 1) r = nt_avg_pool(r, (int[]){s, s}, (int[]){s, s}, nullptr);
    if (nt_dim(x, 1) != co) r = cn(r, pre, "_skip", co, 1, 1);
    return lrelu(nt_add(o, r));
}
static nt net(const cfg2 *c, nt x)   /* [B][1][depth][T][T] -> logits [B][1][T][T] */
{
    char nm[64];
    nt f = x, sk[MAXS];
    for (int i = 0; i < 2; i++) {
        snprintf(nm, sizeof nm, "stem.%d.conv", i);
        f = ink_conv(f, nm, c->stem, (int[]){3, 3, 3}, nullptr, (int[]){1, 1, 1}, 0);
        snprintf(nm, sizeof nm, "stem.%d.norm", i);
        f = lrelu(ink_gn(f, nm, c->stem, 1e-5));
    }
    nt w = nt_softmax(ink_conv(f, "depth", 1, (int[]){1, 1, 1}, nullptr, nullptr, 1), 2);
    nt y = ink_cat2(nt_sum(nt_mul(f, w), 1u << 2, 0), nt_amax(f, 1u << 2, 0), 1);
    y = lrelu(cn(y, "flat", "", c->feat[0], 3, 1));
    for (int s = 0; s < c->ns; s++) {
        for (int b = 0; b < c->blocks[s]; b++) snprintf(nm, sizeof nm, "down.%d.%d", s, b), y = block(y, nm, c->feat[s], s && !b ? 2 : 1);
        sk[s] = y;
    }
    for (int s = c->ns - 2; s >= 0; s--) {
        snprintf(nm, sizeof nm, "up.%d.shuffle", s);
        nt u = nt_pixel_shuffle(ink_conv(y, nm, 4 * c->feat[s], (int[]){1, 1}, nullptr, nullptr, 0), (int[]){2, 2});
        snprintf(nm, sizeof nm, "up.%d", s);
        y = lrelu(cn(ink_cat2(u, sk[s], 1), nm, "", c->feat[s], 3, 1));
    }
    return ink_conv(y, "head", 1, (int[]){1, 1}, nullptr, nullptr, 1);
}
/* view v of a tile, and back: bit 0 flips the columns, bit 1 the rows, bit 2 exchanges the two first */
static nt view(nt x, int v, int back)
{
    const int r = nt_rank(x);
    const unsigned ax = (v & 1 ? 1u << (r - 1) : 0) | (v & 2 ? 1u << (r - 2) : 0);
    if (v & 4 && !back) x = nt_transpose(x, r - 2, r - 1);
    if (ax) x = nt_flip(x, ax);
    if (v & 4 && back) x = nt_transpose(x, r - 2, r - 1);
    return x;
}
static nt forward(ink_model *m, nt x)
{
    const cfg2 *c = m->cfg;
    const int64_t B = nt_dim(x, 0), T = nt_dim(x, -1);
    const int V = c->views;
    nt e[8], z;
    if (V == 1) z = net(c, x);
    else {   /* the views side by side in the batch, the mean of their logits */
        for (int v = 0; v < V; v++) e[v] = view(x, v, 0);
        nt a = net(c, nt_concat(V, e, 0));
        z = ink_sl(a, 0, 0, B);
        for (int v = 1; v < V; v++) z = nt_add(z, view(ink_sl(a, 0, v * B, (v + 1) * B), v, 1));
        z = nt_muls(z, 1.0 / V);
    }
    return ink_rs(c->logits ? z : nt_sigmoid(z), 3, B, T, T);
}

/* ---- the pipeline ---- */
typedef struct {
    const uint8_t *vol;
    int64_t D, H, W;
    int d, T, ND;
    const int64_t *by, *bx;
    const float *wm;
    float *num, *den;
} job;
static void prep(const job *j, int64_t y0, int64_t x0, float *out)
{
    const int T = j->T, ND = j->ND;
    const int64_t z0 = j->D / 2 - ND / 2, vh = j->H - y0 < T ? j->H - y0 : T, vw = j->W - x0 < T ? j->W - x0 : T, n = (int64_t)ND * T * T;
    int64_t h[256] = {0};
    for (int z = 0; z < ND; z++) {
        const int64_t zz = j->d == 2 ? z0 + ND - 1 - z : z0 + z;
        for (int64_t y = 0; y < vh; y++) {
            const uint8_t *a = j->vol + (zz * j->H + y0 + y) * j->W + x0;
            for (int64_t x = 0; x < vw; x++) h[a[x]]++;
        }
    }
    h[0] += n - ND * vh * vw;
    float lo, hi, med, mad, lut[256];
    ink_robust_stats(h, n, &lo, &hi, &med, &mad);
    const float s = 1 / fmaxf(1.4826f * mad, 2);
    for (int v = 0; v < 256; v++) lut[v] = (fminf(fmaxf((float)v, lo), hi) - med) * s;
    for (int z = 0; z < ND; z++) {
        const int64_t zz = j->d == 2 ? z0 + ND - 1 - z : z0 + z;
        for (int64_t y = 0; y < T; y++) {
            float *o = out + ((int64_t)z * T + y) * T;
            const int64_t k = y < vh ? vw : 0;
            const uint8_t *a = k ? j->vol + (zz * j->H + y0 + y) * j->W + x0 : nullptr;
            for (int64_t x = 0; x < k; x++) o[x] = lut[a[x]];
            for (int64_t x = k; x < T; x++) o[x] = lut[0];
        }
    }
}
static void prep_tile(void *v, int64_t i, float *x) { const job *j = v; prep(j, j->by[i], j->bx[i], x); }
static void blend_tile(void *v, int64_t i, const float *z)
{
    const job *j = v;
    const int T = j->T;
    const int64_t vh = j->H - j->by[i] < T ? j->H - j->by[i] : T, vw = j->W - j->bx[i] < T ? j->W - j->bx[i] : T;
    for (int64_t y = 0; y < vh; y++) {
        float *n = j->num + (j->by[i] + y) * j->W + j->bx[i], *d = j->den + (j->by[i] + y) * j->W + j->bx[i];
        const float *w = j->wm + y * T, *a = z + y * T;
        for (int64_t x = 0; x < vw; x++) n[x] += a[x] * w[x], d[x] += w[x];
    }
}
static int seen(const uint8_t *mid, int64_t H, int64_t W, int64_t y0, int64_t x0, int T)   /* scan under every 8th pixel of the middle layer */
{
    for (int64_t y = y0; y < y0 + T && y < H; y += 8)
        for (int64_t x = x0; x < x0 + T && x < W; x += 8)
            if (mid[y * W + x]) return 1;
    return 0;
}
static int starts(int64_t len, int tile, int stride, int64_t *pos) { return len <= tile ? pos[0] = 0, 1 : ink_grid(len, tile, stride, pos); }
static int64_t infer(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, float *fwd, float *rev, uint8_t *valid)
{
    cfg2 *c = m->cfg;
    const int T = m->p->tile, ND = m->p->depth, st = m->p->stride;
    const size_t P = (size_t)(H * W);
    if (D < ND) { fprintf(stderr, "ink: %s needs %d layers, the volume has %lld\n", m->p->id, ND, (long long)D); return -1; }
    int64_t *py = malloc(sizeof(int64_t) * (size_t)(H / st + 3)), *px = malloc(sizeof(int64_t) * (size_t)(W / st + 3));
    const int ny = starts(H, T, st, py), nx = starts(W, T, st, px);
    int64_t *by = malloc(sizeof(int64_t) * (size_t)ny * (size_t)nx), *bx = malloc(sizeof(int64_t) * (size_t)ny * (size_t)nx), n = 0, ran = 0;
    const uint8_t *mid = vol + (D / 2) * H * W;
    for (int b = 0; b < ny * nx; b++)
        if (seen(mid, H, W, py[b / nx], px[b % nx], T)) by[n] = py[b / nx], bx[n++] = px[b % nx];
    float *hw = malloc(sizeof(float) * (size_t)T), *wm = malloc(sizeof(float) * (size_t)T * (size_t)T);
    for (int i = 0; i < T; i++) hw[i] = (float)(.5 - .5 * cos(2 * M_PI * (i + .5) / T));
    for (int i = 0; i < T * T; i++) wm[i] = hw[i / T] * hw[i % T] + 1e-3f;
    float *num = malloc(sizeof(float) * P), *den = malloc(sizeof(float) * P);
    c->logits = 1;
    for (int d = 1; d <= 2; d++) {
        float *out = d == 1 ? fwd : rev;
        if (!(dir & d) || !out) continue;
        memset(num, 0, sizeof(float) * P), memset(den, 0, sizeof(float) * P);
        ink_run_piped(m, n, prep_tile, blend_tile, &(job){vol, D, H, W, d, T, ND, by, bx, wm, num, den});
        ran += n;
        if (d == 1) ink_add_sums(num, den, H * W);
        for (size_t i = 0; i < P; i++) out[i] = mid[i] && den[i] > 0 ? 1 / (1 + expf(-num[i] / den[i])) : 0;
    }
    c->logits = 0;
    for (size_t i = 0; valid && i < P; i++) valid[i] = mid[i] > 0;
    free(py), free(px), free(by), free(bx), free(hw), free(wm), free(num), free(den);
    return ran;
}
static int prepare2(ink_model *m, const uint8_t *vol, int64_t D, int64_t H, int64_t W, int dir, int64_t y0, int64_t x0, float *out)
{
    const int ND = m->p->depth;
    if (D < ND) return -1;
    prep(&(job){.vol = vol, .D = D, .H = H, .W = W, .d = dir == INK_REVERSE ? 2 : 1, .T = m->p->tile, .ND = ND}, y0, x0, out);
    return seen(vol + (D / 2) * H * W, H, W, y0, x0, m->p->tile);
}

const ink_ops ink_ink2d_ops = {open2, forward, nullptr, infer, nullptr, prepare2};
