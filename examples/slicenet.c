/* slicenet: trains and runs the whole-slice net of include/nt_slice.h (sheet lines at full size, turn numbers at a quarter).
     slicenet train OUT data=LIST[,LIST..] [steps=4000 lr=4e-4 aug=1 seed=1 warm=200 every=500 val=LIST workers=6 maxmin=0 resume=CKPT wt=1,.05,.05,.01,.2
                         crop=1024 cropsteps=0 mix=0]   (windows of crop pixels with sheet lines: for the first cropsteps steps, then a share mix of them)
     slicenet eval CKPT data=LIST [dump=DIR]       scores each slice whole; dump: the outputs, for other scorers
     slicenet bench H W [C=1 steps=5 infer=0]      random data: seconds a step and the memory plan
     slicenet field CKPT|random data=LIST [n=3 points=4]   how far from an output the picture still moves it (include/nt_field.h)
     slicenet spirals DIR N H W C TURNS SEED      made-up slices of C neighbours: DIR/sNNN.slc, DIR/LIST
     slicenet check data=LIST [aug=1 dump=DIR]     builds the samples only (no net), prints them
   LIST: a text file, a slice file a line ('#': skipped). train draws a list at random, then a slice of it: name one list a source.
   Slice files (.slc): the text line "SLC1 C H W cy cx hand real phoff oy ox name\n" (centre in pixels; hand +1: on a sheet U - angle /
   2 pi is whole, angle = atan2(y - cy, x - cx); real 1: labels traced by hand, forgiven .3 turns; phoff: the phase at whole numbers;
   oy ox: where the slice was cut from), then three zstd frames, each after its length (int64): the picture u8 [C][H][W] (0 outside), the turns
   i16 [H/2][W/2] (x 128) and flags u8 [H/2][W/2] (1 turns known, 2 the phase follows from them, 4 tightly packed).
   A slice is cut to its papyrus, never shrunk; its canvas is rounded up to a multiple of 256 (512 past 3072) so few shapes compile. */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <zstd.h>
#include "nt.h"
#include "nt_field.h"
#include "nt_slice.h"

enum { NPT = 2048, MARGIN = 24, NGAUSS = 1 << 16 };
static const double PI = 3.14159265358979323846;
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
[[noreturn]] static void die(const char *a, const char *b) { fprintf(stderr, "slicenet: %s: %s\n", a, b), exit(1); }
static void *xm(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory", "malloc");
    return p;
}
typedef uint64_t rng;
static uint64_t rn(rng *s)   /* splitmix64 */
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull, z = (z ^ z >> 27) * 0x94d049bb133111ebull;
    return z ^ z >> 31;
}
static double ru(rng *s) { return (double)(rn(s) >> 11) * 0x1p-53; }
static double rr(rng *s, double a, double b) { return a + (b - a) * ru(s); }

/* ---- slice files ---- */
typedef struct { int64_t C, H, W; double cy, cx, phoff; int hand, real; char name[96]; uint8_t *ct, *v; int16_t *U; } slc;
static void *frame_of(FILE *f, size_t want, const char *path)
{
    int64_t n;
    if (fread(&n, 8, 1, f) != 1 || n <= 0 || n > (int64_t)ZSTD_compressBound(want)) die(path, "damaged");
    void *c = xm((size_t)n), *o = xm(want);
    if (fread(c, 1, (size_t)n, f) != (size_t)n || ZSTD_decompress(o, want, c, (size_t)n) != want) die(path, "damaged");
    free(c);
    return o;
}
static slc slc_read(const char *path)
{
    slc s = {0};
    long long C, H, W;
    double oy, ox;
    char ln[512];
    FILE *f = fopen(path, "rb");
    if (!f) die(path, "cannot open");
    if (!fgets(ln, sizeof ln, f) || sscanf(ln, "SLC1 %lld %lld %lld %lf %lf %d %d %lf %lf %lf %95s", &C, &H, &W, &s.cy, &s.cx, &s.hand, &s.real, &s.phoff, &oy, &ox, s.name) != 11 ||
        C < 1 || C > 64 || H < 2 || W < 2 || H % 2 || W % 2 || H > 1 << 16 || W > 1 << 16)
        die(path, "not a slice file");
    s.C = C, s.H = H, s.W = W;
    s.ct = frame_of(f, (size_t)(C * H * W), path), s.U = frame_of(f, (size_t)(H / 2 * (W / 2)) * 2, path), s.v = frame_of(f, (size_t)(H / 2 * (W / 2)), path);
    fclose(f);
    return s;
}
static void slc_free(slc *s) { free(s->ct), free(s->U), free(s->v); }
typedef struct { char **p; int n; } list;
static list list_read(const char *path)
{
    list l = {0};
    FILE *f = fopen(path, "r");
    if (!f) die(path, "cannot open");
    char ln[1024];
    while (fgets(ln, sizeof ln, f)) {
        ln[strcspn(ln, "\r\n")] = 0;
        if (!ln[0] || ln[0] == '#') continue;
        l.p = realloc(l.p, (size_t)(l.n + 1) * sizeof *l.p), l.p[l.n++] = strdup(ln);
    }
    fclose(f);
    if (!l.n) die(path, "empty list");
    return l;
}

/* ---- samples ---- */
typedef struct {
    int64_t k, C, H, W;
    uint8_t *x, *ph;            /* [C][H][W], [H][W] */
    float *t, *w;               /* [H/4][W/4] */
    float geo[3], lagw[NT_SL_LAGS], dz, jw[NPT];
    int32_t i[NPT], j[NPT];
    int real, ok;
    char name[96];
    double make_s;
} sample;
static void sample_free(sample *s) { nt_host_free(s->x), nt_host_free(s->ph), nt_host_free(s->t), nt_host_free(s->w), free(s); }
static float Gauss[NGAUSS];
static void gauss_init(void)
{
    rng s = 77;
    for (int i = 0; i < NGAUSS; i++) Gauss[i] = (float)(sqrt(-2 * log(1 - ru(&s))) * cos(2 * PI * ru(&s)));
}
static int64_t canvas(double v, int step)
{
    int64_t q = v <= 3072 ? 256 : 512;
    if (q < step) q = step;
    int64_t n = (int64_t)ceil(v / (double)q) * q;
    return n < q ? q : n;
}
/* the turn number at half-resolution position (y, x), bilinear, where all four cells carry flag bit */
static inline int turn_at(const slc *s, double y, double x, int bit, float *u)
{
    const int64_t h = s->H / 2, w = s->W / 2, a = (int64_t)floor(y), b = (int64_t)floor(x);
    if (a < 0 || b < 0 || a + 1 >= h || b + 1 >= w) return 0;
    const int64_t i = a * w + b;
    if (!(s->v[i] & s->v[i + 1] & s->v[i + w] & s->v[i + w + 1] & bit)) return 0;
    const float fy = (float)(y - (double)a), fx = (float)(x - (double)b);
    *u = ((float)s->U[i] * (1 - fy) * (1 - fx) + (float)s->U[i + 1] * (1 - fy) * fx + (float)s->U[i + w] * fy * (1 - fx) + (float)s->U[i + w + 1] * fy * fx) * (1.0f / 128);
    return 1;
}
/* the slice whole, turned by any angle, mirrored and scaled .9 to 1.1 (aug), its grey values changed a little; aug 0: cut to the papyrus */
/* crop: a window of crop x crop pixels at a random place with sheet lines instead (null if the slice has none) */
static sample *sample_make(const slc *s, rng r, int aug, int step, int crop)
{
    const double t0 = now();
    sample *o = calloc(1, sizeof *o);
    if (!o) die("out of memory", "sample");
    const double th = aug ? rr(&r, 0, 2 * PI) : 0, mir = aug && rn(&r) & 1 ? -1 : 1, sc = aug ? exp(rr(&r, log(0.9), log(1.1))) : 1;
    const double R[2][2] = {{sc * cos(th), -sc * sin(th) * mir}, {sc * sin(th), sc * cos(th) * mir}};   /* out = R (in - centre of box) + middle */
    double lo[2] = {1e18, 1e18}, hi[2] = {-1e18, -1e18};
    for (int64_t y = 0; y < s->H; y += 8)
        for (int64_t x = 0; x < s->W; x += 8)
            if (s->ct[(s->C / 2 * s->H + y) * s->W + x]) {   /* (the middle slice's: the one answered) */
                const double p[2] = {R[0][0] * (double)y + R[0][1] * (double)x, R[1][0] * (double)y + R[1][1] * (double)x};
                for (int d = 0; d < 2; d++) lo[d] = fmin(lo[d], p[d]), hi[d] = fmax(hi[d], p[d] + 1);
            }
    if (lo[0] > hi[0]) die(s->name, "an empty slice");
    const int64_t C = o->C = s->C, H = o->H = crop ? crop : canvas(hi[0] - lo[0] + 2 * MARGIN, step), W = o->W = crop ? crop : canvas(hi[1] - lo[1] + 2 * MARGIN, step), h4 = H / 4, w4 = W / 4;
    double sh[2] = {(double)H / 2 - (lo[0] + hi[0]) / 2, (double)W / 2 - (lo[1] + hi[1]) / 2};
    if (crop) {
        int t = 0;
        for (; t < 400; t++) {
            const int64_t i = (int64_t)(rn(&r) % (uint64_t)(s->H / 2 * (s->W / 2)));
            if (!(s->v[i] & 2)) continue;
            const double y = (double)(i / (s->W / 2)) * 2, x = (double)(i % (s->W / 2)) * 2;
            sh[0] = (double)H * rr(&r, 0.25, 0.75) - (R[0][0] * y + R[0][1] * x), sh[1] = (double)W * rr(&r, 0.25, 0.75) - (R[1][0] * y + R[1][1] * x);
            break;
        }
        if (t == 400) return free(o), nullptr;
    }
    if (!aug) sh[0] = floor(sh[0]), sh[1] = floor(sh[1]);   /* (whole pixels: the slice's own bytes) */
    const double det = R[0][0] * R[1][1] - R[0][1] * R[1][0], I[2][2] = {{R[1][1] / det, -R[0][1] / det}, {-R[1][0] / det, R[0][0] / det}};
    o->x = nt_host_alloc((size_t)(C * H * W)), o->ph = nt_host_alloc((size_t)(H * W));
    o->t = nt_host_alloc((size_t)(h4 * w4) * 4), o->w = nt_host_alloc((size_t)(h4 * w4) * 4);
    snprintf(o->name, sizeof o->name, "%s", s->name);
    o->geo[0] = (float)(R[0][0] * s->cy + R[0][1] * s->cx + sh[0]), o->geo[1] = (float)(R[1][0] * s->cy + R[1][1] * s->cx + sh[1]);
    o->geo[2] = (float)(aug && ru(&r) < 0.3 ? 0 : s->hand * mir);
    o->real = s->real, o->dz = s->real ? 0.3f : 0, o->lagw[0] = s->real ? 0 : 1, o->lagw[1] = 1, o->lagw[2] = s->real ? 0.5f : 0;
    if (aug) o->geo[0] += (float)(12 * Gauss[rn(&r) % NGAUSS]), o->geo[1] += (float)(12 * Gauss[rn(&r) % NGAUSS]);   /* (at use the centre is only roughly known) */
    float lut[257];
    const double gam = aug ? rr(&r, 0.75, 1.3) : 1, gain = aug ? rr(&r, 0.7, 1.35) : 1, add = aug ? rr(&r, -0.05, 0.08) : 0;
    const float ns = aug ? (float)(255 * rr(&r, 0, 0.07)) : 0;
    for (int i = 0; i < 257; i++) lut[i] = (float)(255 * (pow((i < 256 ? i : 255) / 255.0, gam) * gain + add));
    const int64_t SH = s->H, SW = s->W;
    for (int64_t y = 0; y < H; y++) {
        const double py = (double)y + 0.5 - sh[0];
        for (int64_t c = 0; c < C; c++) {
            const uint8_t *src = s->ct + (size_t)(c * SH * SW);
            uint8_t *dst = o->x + (size_t)((c * H + y) * W);
            const uint32_t g0 = ns > 0 ? (uint32_t)rn(&r) : 0, gs = ns > 0 ? (uint32_t)rn(&r) | 1 : 0;
            for (int64_t x = 0; x < W; x++) {
                const double px = (double)x + 0.5 - sh[1], qy = I[0][0] * py + I[0][1] * px - 0.5, qx = I[1][0] * py + I[1][1] * px - 0.5;
                const int64_t a = (int64_t)floor(qy), b = (int64_t)floor(qx);
                dst[x] = 0;
                if (a < -1 || b < -1 || a >= SH || b >= SW) continue;
                const float fy = (float)(qy - (double)a), fx = (float)(qx - (double)b);
                const int64_t ny = fy >= 0.5f ? a + 1 : a, nx = fx >= 0.5f ? b + 1 : b;
                if (ny < 0 || nx < 0 || ny >= SH || nx >= SW || !src[ny * SW + nx]) continue;   /* (outside stays outside) */
                const int64_t y0 = a < 0 ? 0 : a, y1 = a + 1 < SH ? a + 1 : a, x0 = b < 0 ? 0 : b, x1 = b + 1 < SW ? b + 1 : b;
                const uint8_t *p0 = src + y0 * SW, *p1 = src + y1 * SW;
                float v = (float)p0[x0] * (1 - fy) * (1 - fx) + (float)p0[x1] * (1 - fy) * fx + (float)p1[x0] * fy * (1 - fx) + (float)p1[x1] * fy * fx;
                if (aug) {
                    const int q = (int)v;
                    v = lut[q] + (lut[q + 1] - lut[q]) * (v - (float)q) + ns * Gauss[(g0 + gs * (uint32_t)x) >> 16];
                }
                dst[x] = v < 1 ? 1 : v > 254.5f ? 255 : (uint8_t)(v + 0.5f);
            }
        }
        uint8_t *ph = o->ph + (size_t)(y * W);
        for (int64_t x = 0; x < W; x++) {
            const double px = (double)x + 0.5 - sh[1], qy = I[0][0] * py + I[0][1] * px, qx = I[1][0] * py + I[1][1] * px;
            float u;
            ph[x] = 255;
            if (!turn_at(s, qy / 2 - 0.5, qx / 2 - 0.5, 2, &u)) continue;
            const float f = u - (float)s->hand * atan2f((float)(qy - s->cy), (float)(qx - s->cx)) * (float)(0.5 / PI) - (float)s->phoff;
            const int c = (int)((f - floorf(f)) * 252 + 0.5f);
            ph[x] = (uint8_t)(c >= 252 ? 0 : c);
        }
    }
    int64_t nk = 0, np = 0;
    int32_t *kn = xm((size_t)(h4 * w4) * 4), *pk = xm((size_t)(h4 * w4) * 4);
    for (int64_t y = 0; y < h4; y++)
        for (int64_t x = 0; x < w4; x++) {
            const double py = ((double)y + 0.5) * 4 - sh[0], px = ((double)x + 0.5) * 4 - sh[1], qy = (I[0][0] * py + I[0][1] * px) / 2 - 0.5, qx = (I[1][0] * py + I[1][1] * px) / 2 - 0.5;
            const int64_t i = y * w4 + x;
            float u = 0;
            const int k = turn_at(s, qy, qx, 1, &u), p = k && s->v[(int64_t)(qy + 0.5) * (SW / 2) + (int64_t)(qx + 0.5)] & 4;
            o->t[i] = u, o->w[i] = (float)(k + p);
            if (k) kn[nk++] = (int32_t)i;
            if (p) pk[np++] = (int32_t)i;
        }
    o->ok = nk >= 3000;
    for (int n = 0; n < NPT && o->ok; n++) {   /* half of the points where the sheets are tight */
        const int32_t i = np >= 500 && n >= NPT / 2 ? pk[rn(&r) % (uint64_t)np] : kn[rn(&r) % (uint64_t)nk];
        o->i[n] = o->j[n] = i, o->jw[n] = 0;
        const double y = (double)(i / w4) + 0.5, x = (double)(i % w4) + 0.5, dy = y - o->geo[0] / 4, dx = x - o->geo[1] / 4, l = fmax(1, hypot(dy, dx));
        for (int k = 1; k < 120; k++) {   /* the first known cell a full turn further out */
            const int64_t a = (int64_t)floor(y + dy / l * k), b = (int64_t)floor(x + dx / l * k);
            if (a < 0 || b < 0 || a >= h4 || b >= w4) break;
            const int64_t j = a * w4 + b;
            if (o->w[j] <= 0 || o->t[j] < o->t[i] + 1) continue;
            if (o->t[j] < o->t[i] + 1.5f) o->j[n] = (int32_t)j, o->jw[n] = 1;
            break;
        }
    }
    free(kn), free(pk);
    o->make_s = now() - t0;
    return o;
}

/* samples made ahead by threads: sample k is a function of (seed, k) alone, handed out in order */
enum { QN = 32 };
static struct { list *l; int nl, aug, step, n, stop, crop; double mix; uint64_t seed; int64_t next, out, ncrop; sample *q[QN]; pthread_mutex_t m; pthread_cond_t c; pthread_t th[32]; } F;
static sample *draw(int64_t k)
{
    for (int t = 0;; t++) {
        rng r = F.seed * 0x9e3779b97f4a7c15ull ^ (uint64_t)k * 0xd1b54a32d192ed03ull ^ (uint64_t)t << 48;
        const list *l = &F.l[rn(&r) % (uint64_t)F.nl];
        slc s = slc_read(l->p[rn(&r) % (uint64_t)l->n]);
        rng q = F.seed + (uint64_t)k * 0x8cb92ba72f3d8dd7ull;
        sample *o = sample_make(&s, r, F.aug, F.step, k < F.ncrop || ru(&q) < F.mix ? F.crop : 0);
        slc_free(&s);
        if (!o) { if (t > 50) die("train", "no slice with sheet lines in 50 draws"); continue; }
        o->k = k;
        if (o->ok) return o;
        if (t > 50) die(o->name, "no usable slice in 50 draws");
        sample_free(o);
    }
}
static void *feeder(void *)
{
    for (;;) {
        pthread_mutex_lock(&F.m);
        while (!F.stop && F.next >= F.out + F.n + 2) pthread_cond_wait(&F.c, &F.m);
        if (F.stop) return pthread_mutex_unlock(&F.m), nullptr;
        const int64_t k = F.next++;
        pthread_mutex_unlock(&F.m);
        sample *s = draw(k);
        pthread_mutex_lock(&F.m);
        F.q[k % QN] = s;
        pthread_cond_broadcast(&F.c);
        pthread_mutex_unlock(&F.m);
    }
}
static void feed_start(list *l, int nl, int aug, int step, uint64_t seed, int64_t k0, int n)
{
    F.l = l, F.nl = nl, F.aug = aug, F.step = step, F.seed = seed, F.next = F.out = k0, F.n = n < 1 ? 1 : n > QN - 4 ? QN - 4 : n;
    pthread_mutex_init(&F.m, nullptr), pthread_cond_init(&F.c, nullptr);
    for (int i = 0; i < F.n; i++)
        if (pthread_create(&F.th[i], nullptr, feeder, nullptr)) die("pthread_create", "failed");
}
static sample *feed_next(void)
{
    pthread_mutex_lock(&F.m);
    const int s = (int)(F.out % QN);
    while (!F.q[s]) pthread_cond_wait(&F.c, &F.m);
    sample *o = F.q[s];
    F.q[s] = nullptr, F.out++;
    pthread_cond_broadcast(&F.c);
    pthread_mutex_unlock(&F.m);
    return o;
}
static void feed_stop(void)
{
    pthread_mutex_lock(&F.m), F.stop = 1, pthread_cond_broadcast(&F.c), pthread_mutex_unlock(&F.m);
    for (int i = 0; i < F.n; i++) pthread_join(F.th[i], nullptr);
    for (int i = 0; i < QN; i++)
        if (F.q[i]) sample_free(F.q[i]);
}

/* ---- the net's parameters ---- */
enum { MAXP = 1024 };
static struct { nt p[MAXP], avg[MAXP]; int n, k, use_avg; uint64_t seed; int64_t count; } NP;
static nt par(void *, const char *name, int rank, const int64_t *shape, int init, double a)
{
    if (NP.k < NP.n) return NP.k++, NP.use_avg ? NP.avg[NP.k - 1] : NP.p[NP.k - 1];
    if (NP.n == MAXP) die(name, "too many parameters");
    nt p = nt_param(name, rank, shape);
    if (init == NT_SL_ONE) nt_init_uniform(p, 1, 1, 0);
    else if (init == NT_SL_HE) nt_init_he(p, (int64_t)a, NP.seed * 4096 + (uint64_t)NP.n + 1);
    else if (init == NT_SL_NORMAL) nt_init_normal(p, a, NP.seed * 4096 + (uint64_t)NP.n + 1);
    NP.count += nt_numel(p);
    NP.p[NP.n++] = p, NP.k++;
    return p;
}
static nt_slice_cfg CFG;
static void forward(int64_t C, int64_t H, int64_t W, const uint8_t *x, const float *geo, nt_slice_out *o, int avg)
{
    NP.k = 0, NP.use_avg = avg;
    nt_slice_forward(&CFG, nt_input_ref(NT_U8, 4, (int64_t[]){1, C, H, W}, x), nt_input(NT_F32, 1, (int64_t[]){3}, geo), o, par, nullptr);
    NP.use_avg = 0;
}
/* every parameter (and its running mean) and the optimiser's state exist before the first real step: one program a shape */
static void make_params(int64_t C, uint64_t seed, nt_opt *opt, double lr)
{
    const int64_t n = nt_slice_step(&CFG);
    uint8_t *x = calloc((size_t)(C * n * n), 1);
    NP.seed = seed;
    nt_step_begin();
    nt_slice_out o;
    forward(C, n, n, x, (float[3]){1, 1, 1}, &o, 0);
    for (int i = 0; i < NP.n; i++) {
        char nm[128];
        int64_t sh[NT_MAXDIM];
        for (int d = 0; d < nt_rank(NP.p[i]); d++) sh[d] = nt_dim(NP.p[i], d);
        snprintf(nm, sizeof nm, "ema.%d", i);
        NP.avg[i] = nt_state(nm, nt_rank(NP.p[i]), sh);
    }
    nt_step_end();
    free(x);
    nt_opt_init(opt, NT_ADAMW, NP.n, NP.p);
    opt->lr = lr, opt->wd = 0.01, opt->beta2 = 0.99;
}

/* ---- scores: the errors of turn differences between points of one ray, and the sheet lines ---- */
enum { ND = 6 };
static const int DIST[ND] = {1, 2, 5, 10, 20, 40};
typedef struct { double se[ND], bad[ND], n[ND], cosw[4], nw[4]; } score;   /* cosw: by pixels a turn: under 8, 8-16, over 16; [3] all */
typedef struct { int b; float t; int32_t i; } rpt;
static int rpt_cmp(const void *a, const void *b)
{
    const rpt *p = a, *q = b;
    return p->b != q->b ? (p->b > q->b) - (p->b < q->b) : (p->t > q->t) - (p->t < q->t);
}
static void score_add(score *a, const score *b)
{
    for (int d = 0; d < ND; d++) a->se[d] += b->se[d], a->bad[d] += b->bad[d], a->n[d] += b->n[d];
    for (int d = 0; d < 4; d++) a->cosw[d] += b->cosw[d], a->nw[d] += b->nw[d];
}
static void score_print(const char *name, const score *s)
{
    printf("  %-28s lines %.3f (<8 px a turn %.3f, 8-16 %.3f, >16 %.3f) | turns rms", name, s->cosw[3] / fmax(1, s->nw[3]), s->cosw[0] / fmax(1, s->nw[0]), s->cosw[1] / fmax(1, s->nw[1]), s->cosw[2] / fmax(1, s->nw[2]));
    for (int d = 0; d < ND; d++) printf(" %d:%.2f", DIST[d], sqrt(s->se[d] / fmax(1, s->n[d])));
    printf(" | over half off");
    for (int d = 0; d < ND; d++) printf(" %d:%.0f%%", DIST[d], 100 * s->bad[d] / fmax(1, s->n[d]));
    printf("\n");
}
static score score_of(const sample *s, const float *u, const float *ln)
{
    score z = {0};
    const int64_t H = s->H, W = s->W, h4 = H / 4, w4 = W / 4;
    int64_t nk = 0;
    rpt *p = xm((size_t)(h4 * w4) * sizeof *p);
    for (int64_t i = 0; i < h4 * w4; i++)
        if (s->w[i] > 0) {
            const double a = atan2(((double)(i / w4) + 0.5) * 4 - s->geo[0], ((double)(i % w4) + 0.5) * 4 - s->geo[1]) / (2 * PI) + 0.5;
            p[nk++] = (rpt){(int)(a * 360) % 360, s->t[i], (int32_t)i};
        }
    qsort(p, (size_t)nk, sizeof *p, rpt_cmp);
    rng r = 5;
    for (int d = 0; d < ND && nk; d++)
        for (int q = 0, got = 0; q < 60000 && got < 4000; q++) {   /* two points of one 1 degree ray, DIST turns apart */
            const rpt *a = &p[rn(&r) % (uint64_t)nk], key = {a->b, a->t + (float)DIST[d], 0};
            int64_t lo = 0, hi = nk;
            while (lo < hi) {
                const int64_t m = (lo + hi) / 2;
                if (rpt_cmp(&p[m], &key) < 0) lo = m + 1;
                else hi = m;
            }
            if (lo == nk || p[lo].b != a->b || p[lo].t - key.t > 0.03f * (float)DIST[d] + 0.1f) continue;
            const double e = (double)(u[p[lo].i] - u[a->i]) - (double)(p[lo].t - a->t);
            z.se[d] += e * e, z.bad[d] += fabs(e) > 0.5, z.n[d]++, got++;
        }
    free(p);
    for (int64_t y = 0; y < H; y++)
        for (int64_t x = 0; x < W; x++) {
            const int64_t i = y * W + x;
            if (s->ph[i] >= 252) continue;
            const double a = atan2(ln[H * W + i], ln[i]), c = cos(a - 2 * PI * s->ph[i] / 252);
            z.cosw[3] += c, z.nw[3]++;
            const int64_t Y = y / 4, X = x / 4;
            if (Y < 1 || X < 1 || Y >= h4 - 1 || X >= w4 - 1) continue;
            const int64_t k = Y * w4 + X;
            if (s->w[k - 1] <= 0 || s->w[k + 1] <= 0 || s->w[k - w4] <= 0 || s->w[k + w4] <= 0) continue;
            const double g = hypot(s->t[k + 1] - s->t[k - 1], s->t[k + w4] - s->t[k - w4]) / 8, px = 1 / fmax(g, 1e-6);
            const int b = px < 8 ? 0 : px < 16 ? 1 : 2;
            z.cosw[b] += c, z.nw[b]++;
        }
    return z;
}
static void put(const char *dir, const char *name, const char *ext, const void *d, size_t n)
{
    char path[1200];
    snprintf(path, sizeof path, "%s/%s.%s.zst", dir, name, ext);
    const size_t cap = ZSTD_compressBound(n);
    void *c = xm(cap);
    const size_t m = ZSTD_compress(c, cap, d, n, 3);
    FILE *f = fopen(path, "wb");
    if (ZSTD_isError(m) || !f || fwrite(c, 1, m, f) != m || fclose(f)) die(path, "cannot write");
    free(c);
}
static void evaluate(const list *l, int avg, const char *dump)
{
    score all = {0};
    for (int i = 0; i < l->n; i++) {
        slc f = slc_read(l->p[i]);
        sample *s = sample_make(&f, 1, 0, nt_slice_step(&CFG), 0);
        slc_free(&f);
        const size_t n4 = (size_t)(s->H / 4 * (s->W / 4)), n1 = (size_t)(s->H * s->W);
        float *u = nt_host_alloc(n4 * 4), *ln = nt_host_alloc(n1 * 8), *e = nt_host_alloc(n4 * 4), *sl = nt_host_alloc(n4 * 4);
        nt_step_begin();
        nt_slice_out o;
        forward(s->C, s->H, s->W, s->x, s->geo, &o, avg);
        nt_out(o.u, u), nt_out(o.lines, ln), nt_out(o.err, e), nt_out(nt_sigmoid(o.slip), sl);
        nt_step_end();
        const score z = score_of(s, u, ln);
        score_print(s->name, &z), score_add(&all, &z);
        if (dump) {   /* u, err, slip f32 [H/4][W/4]; lines i8 [2][H][W] (x 127, clipped); the sample's own picture and truth on the same canvas */
            int8_t *q = xm(n1 * 2);
            for (size_t k = 0; k < n1 * 2; k++) q[k] = (int8_t)lrintf(127 * fminf(1, fmaxf(-1, ln[k])));
            put(dump, s->name, "u", u, n4 * 4), put(dump, s->name, "err", e, n4 * 4), put(dump, s->name, "slip", sl, n4 * 4), put(dump, s->name, "lines", q, n1 * 2);
            put(dump, s->name, "ct", s->x, n1), put(dump, s->name, "t", s->t, n4 * 4), put(dump, s->name, "w", s->w, n4 * 4), put(dump, s->name, "phase", s->ph, n1);
            char path[1200];
            snprintf(path, sizeof path, "%s/%s.txt", dump, s->name);
            FILE *g = fopen(path, "w");
            if (!g || fprintf(g, "%lld %lld %g %g %g\n", (long long)s->H, (long long)s->W, (double)s->geo[0], (double)s->geo[1], (double)s->geo[2]) < 0 || fclose(g)) die(path, "cannot write");
            free(q);
        }
        nt_host_free(u), nt_host_free(ln), nt_host_free(e), nt_host_free(sl), sample_free(s);
    }
    score_print("ALL", &all);
    fflush(stdout);
}

/* ---- a training step ---- */
enum { NL = 8 };
static const char *const LN[NL] = {"loss", "phase", "pair", "slope", "conf", "slip", "cut", "gnorm"};
static nt_slice_wt Wt;   /* (wt=phase,pair,slope,conf,slip) */
static void train_step(const sample *s, nt_opt *opt, double decay, float *l)
{
    const int64_t H = s->H, W = s->W, h4 = H / 4, w4 = W / 4;
    nt_step_begin();
    nt_slice_out o;
    forward(s->C, H, W, s->x, s->geo, &o, 0);
    const int64_t n[1] = {NPT}, nl[1] = {NT_SL_LAGS}, one[1] = {1};
    nt_slice_truth t = {nt_input_ref(NT_U8, 2, (int64_t[]){H, W}, s->ph), nt_input_ref(NT_F32, 2, (int64_t[]){h4, w4}, s->t), nt_input_ref(NT_F32, 2, (int64_t[]){h4, w4}, s->w),
                        nt_input_ref(NT_I32, 1, n, s->i), nt_input_ref(NT_I32, 1, n, s->j), nt_input_ref(NT_F32, 1, n, s->jw), nt_input_ref(NT_F32, 1, nl, s->lagw), nt_input_ref(NT_F32, 1, one, &s->dz)};
    nt_slice_loss q;
    nt L = nt_slice_losses(&o, &t, &Wt, &q), g[MAXP], ss = nt_const(0);
    nt_grad(L, NP.n, NP.p, g);
    for (int i = 0; i < NP.n; i++) ss = nt_add(ss, nt_sum_all(nt_square(g[i])));
    nt gn = nt_sqrt(ss), c = nt_min(nt_const(1), nt_div(nt_const(1), nt_adds(gn, 1e-6)));
    for (int i = 0; i < NP.n; i++) g[i] = nt_mul(g[i], c);
    nt_opt_step(opt, g);
    const float d = (float)decay;   /* (an input: it moves every step at first) */
    nt D = nt_reshape(nt_input(NT_F32, 1, one, &d), 0, nullptr);
    for (int i = 0; i < NP.n; i++) nt_assign(NP.avg[i], nt_add(nt_mul(NP.avg[i], D), nt_mul(NP.p[i], nt_sub(nt_const(1), D))));
    const nt a[NL] = {L, q.phase, q.pair, q.slope, q.conf, q.slip, q.far, gn};
    for (int i = 0; i < NL; i++) nt_out(a[i], &l[i]);
    float ds[4];   /* (SLICE_INCHECK=1: the inputs' means as the device sees them against the host's: a stale upload shows) */
    static int ic = -1;
    if (ic < 0) ic = getenv("SLICE_INCHECK") && atoi(getenv("SLICE_INCHECK"));
    if (ic) {
        nt X = nt_cast(nt_input_ref(NT_U8, 4, (int64_t[]){1, s->C, H, W}, s->x), NT_F32);
        nt_out(nt_mean_all(X), &ds[0]), nt_out(nt_mean_all(nt_cast(t.phase, NT_F32)), &ds[1]), nt_out(nt_mean_all(t.t), &ds[2]), nt_out(nt_mean_all(nt_cast(t.i, NT_F32)), &ds[3]);
    }
    nt_step_end();
    if (ic) {
        double h[4] = {0};
        for (int64_t i = 0; i < s->C * H * W; i++) h[0] += s->x[i];
        for (int64_t i = 0; i < H * W; i++) h[1] += s->ph[i];
        for (int64_t i = 0; i < h4 * w4; i++) h[2] += (double)s->t[i];
        for (int i = 0; i < NPT; i++) h[3] += s->i[i];
        h[0] /= (double)(s->C * H * W), h[1] /= (double)(H * W), h[2] /= (double)(h4 * w4), h[3] /= NPT;
        int bad = 0;
        for (int i = 0; i < 4; i++) bad |= fabs(h[i] - (double)ds[i]) > 1e-3 * (1 + fabs(h[i]));
        printf("  inputs %s %s: device %.3f %.3f %.4f %.1f, host %.3f %.3f %.4f %.1f\n", bad ? "WRONG" : "right", s->name, (double)ds[0], (double)ds[1], (double)ds[2], (double)ds[3], h[0], h[1], h[2], h[3]);
    }
}
static void mem_print(int64_t H, int64_t W)
{
    const nt_mem_info m = nt_mem_last();
    printf("  %lld x %lld: %d kernels, budget %.2f GB, live peak %.2f, arena %.2f, parameters %.2f, host %.2f; %d recomputed, %d offloaded, +%.0f ms, roofline %.0f ms\n", (long long)H,
           (long long)W, m.kernels, (double)m.budget / 1e9, (double)m.live / 1e9, (double)m.arena / 1e9, (double)m.params / 1e9, (double)m.host / 1e9, m.recompute, m.offload,
           m.extra_s * 1e3, m.step_s * 1e3);
    fflush(stdout);
}
static const char *opt_of(int argc, char **argv, const char *key, const char *dflt)
{
    const size_t n = strlen(key);
    for (int i = 2; i < argc; i++)
        if (!strncmp(argv[i], key, n) && argv[i][n] == '=') return argv[i] + n + 1;
    return dflt;
}
static double num_of(int argc, char **argv, const char *key, double d)
{
    const char *v = opt_of(argc, argv, key, nullptr);
    return v ? atof(v) : d;
}
static int lists_of(const char *v, list *l, int max)
{
    char *b = strdup(v), *sv = nullptr;
    int n = 0;
    for (char *p = strtok_r(b, ",", &sv); p && n < max; p = strtok_r(nullptr, ",", &sv)) l[n++] = list_read(p);
    free(b);
    return n;
}
static int64_t channels_of(const list *l)
{
    slc s = slc_read(l->p[0]);
    slc_free(&s);
    return s.C;
}

static int train(int argc, char **argv)
{
    const char *out = argv[2], *data = opt_of(argc, argv, "data", nullptr), *val = opt_of(argc, argv, "val", nullptr), *res = opt_of(argc, argv, "resume", nullptr);
    if (!data) die("train", "data=LIST needed");
    const int64_t steps = (int64_t)num_of(argc, argv, "steps", 4000), every = (int64_t)num_of(argc, argv, "every", 500), warm = (int64_t)num_of(argc, argv, "warm", 200);
    const double lr = num_of(argc, argv, "lr", 4e-4), maxmin = num_of(argc, argv, "maxmin", 0);
    const uint64_t seed = (uint64_t)num_of(argc, argv, "seed", 1);
    mkdir(out, 0775);
    list l[16], vl = {0};
    const int nl = lists_of(data, l, 16);
    if (val) vl = list_read(val);
    nt_opt opt;
    make_params(channels_of(&l[0]), seed, &opt, lr);
    char ck[1100], tmp[1110];
    snprintf(ck, sizeof ck, "%s/ck.nt", out), snprintf(tmp, sizeof tmp, "%s.tmp", ck);
    struct stat st;
    if (!res && !stat(ck, &st)) res = ck;   /* (an interrupted run goes on) */
    if (res && nt_load_opt(res, &opt)) die(res, "cannot load");
    printf("slicenet: %.2fM parameters, %d lists, from step %lld to %lld\n", (double)NP.count / 1e6, nl, (long long)opt.t, (long long)steps), fflush(stdout);
    F.crop = (int)num_of(argc, argv, "crop", 1024), F.ncrop = (int64_t)num_of(argc, argv, "cropsteps", 0), F.mix = num_of(argc, argv, "mix", 0);
    feed_start(l, nl, (int)num_of(argc, argv, "aug", 1), nt_slice_step(&CFG), seed, opt.t, (int)num_of(argc, argv, "workers", 6));
    double av[NL] = {0}, t0 = now(), tl = t0, tw = 0, tm = 0;
    int64_t shapes[64][2], na = 0, bad = 0;
    int ns = 0;
    for (int64_t i = opt.t; i < steps;) {
        double t1 = now();
        sample *s = feed_next();
        tw += now() - t1, tm += s->make_s;
        opt.lr = i < warm ? lr * (double)(i + 1) / (double)warm : lr * (0.02 + 0.98 * 0.5 * (1 + cos(PI * (double)(i - warm) / (double)(steps - warm))));
        float q[NL];
        train_step(s, &opt, fmin(0.998, (1 + (double)i) / (10 + (double)i)), q);
        int seen = 0;
        for (int k = 0; k < ns; k++) seen |= shapes[k][0] == s->H && shapes[k][1] == s->W;
        if (!seen && ns < 64) shapes[ns][0] = s->H, shapes[ns++][1] = s->W, printf("  first %s: %.1f s\n", s->name, now() - t1), mem_print(s->H, s->W);
        i++;
        if (!isfinite(q[0]) && ++bad > 3) die(s->name, "the loss is not finite");
        for (int k = 0; k < NL; k++) av[k] += q[k];
        na++;
        sample_free(s);
        const int last = i == steps || (maxmin > 0 && now() - t0 > maxmin * 60);
        if (i % 50 == 0 || last) {
            printf("step %lld", (long long)i);
            for (int k = 0; k < NL; k++) printf(" %s %.4f", LN[k], av[k] / (double)na), av[k] = 0;
            printf(" | lr %.2e, %.3f s a step (%.3f waiting, a sample %.2f s), %d shapes, %.1f min\n", opt.lr, (now() - tl) / (double)na, tw / (double)na, tm / (double)na, ns, (now() - t0) / 60);
            fflush(stdout), na = 0, tl = now(), tw = tm = 0;
        }
        if (i % every == 0 || last) {
            if (nt_save_opt(tmp, &opt) || rename(tmp, ck)) die(ck, "cannot save");
            if (val) printf("== step %lld, %s\n", (long long)i, val), evaluate(&vl, 1, nullptr);
            tl = now();
        }
        if (last) break;
    }
    feed_stop(), nt_opt_free(&opt), nt_free_all();
    printf("TRAINDONE\n");
    return 0;
}
static void zput(FILE *f, const void *p, size_t n)
{
    void *c = xm(ZSTD_compressBound(n));
    const int64_t z = (int64_t)ZSTD_compress(c, ZSTD_compressBound(n), p, n, 3);
    fwrite(&z, 8, 1, f), fwrite(c, 1, (size_t)z, f), free(c);
}
/* made-up spirals: oval, dented, of uneven spacing, with patches where the sheets touch, and noise; easy ones: for a first look at a net, not a stand-in for scrolls */
static int spirals(char **v)
{
    const int N = atoi(v[3]);
    const int64_t H = atoll(v[4]), W = atoll(v[5]), C = atoll(v[6]);
    const double T = atof(v[7]);
    mkdir(v[2], 0775);
    char p[1200];
    snprintf(p, sizeof p, "%s/LIST", v[2]);
    FILE *l = fopen(p, "w");
    if (!l) die(p, "cannot write");
    for (int s = 0; s < N; s++) {
        rng r = (uint64_t)atoll(v[8]) * 7919 + (uint64_t)s;
        const double R = 0.46 * (double)(H < W ? H : W), t = T * rr(&r, .7, 1.3), pit = R / t, cy = (double)H / 2 + rr(&r, -.02, .02) * (double)H, cx = (double)W / 2 + rr(&r, -.02, .02) * (double)W, r0 = pit * rr(&r, 1, 3);
        const int hand = rn(&r) & 1 ? 1 : -1;
        double a[4], ph[4], dz[4], ky[6], kx[6], kp[6], kz[6], b = rr(&r, 0, .5), L = rr(&r, 3, 9), bp = rr(&r, 0, 2 * PI), qy[24], qx[24], qr[24];
        for (int k = 0; k < 4; k++) a[k] = rr(&r, 0, k ? .06 : .18) / (k + 1), ph[k] = rr(&r, 0, 2 * PI), dz[k] = rr(&r, -.002, .002);
        for (int k = 0; k < 6; k++) { const double lam = rr(&r, 6, 30) * pit, th = rr(&r, 0, 2 * PI); ky[k] = 2 * PI * cos(th) / lam, kx[k] = 2 * PI * sin(th) / lam, kp[k] = rr(&r, 0, 2 * PI), kz[k] = rr(&r, -.02, .02); }
        for (int k = 0; k < 24; k++) { const double th = rr(&r, 0, 2 * PI), q = R * sqrt(ru(&r)); qy[k] = cy + q * cos(th), qx[k] = cx + q * sin(th), qr[k] = pit * rr(&r, 1.5, 5); }
        const double wd = rr(&r, .22, .34), ns = rr(&r, 6, 18), pap = rr(&r, 120, 170), gap = rr(&r, 30, 60);
        uint8_t *ct = xm((size_t)(C * H * W)), *fl = xm((size_t)(H / 2 * (W / 2)));
        int16_t *U = xm((size_t)(H / 2 * (W / 2)) * 2);
        for (int64_t z = 0; z < C; z++) for (int64_t i = 0; i < H * W; i++) {
            const double y = (double)(i / W) - cy, x = (double)(i % W) - cx, th = atan2(y, x), rd = hypot(y, x), dzc = (double)(z - C / 2);
            double e = 1;
            for (int k = 0; k < 4; k++) e += a[k] * cos((k + 2) * th + ph[k] + dz[k] * dzc);
            const double q = rd * e / pit;
            double u = q + b * L / (2 * PI) * sin(2 * PI * q / L + bp);
            for (int k = 0; k < 6; k++) u += .05 * 6 / (1 + k) * sin(ky[k] * y + kx[k] * x + kp[k] + kz[k] * dzc) * fmin(1, q / 4);
            const int in = rd * e > r0 && q < t * .95;
            int tight = 0;
            for (int k = 0; k < 24; k++) tight |= hypot((double)(i / W) - qy[k], (double)(i % W) - qx[k]) < qr[k];
            double f = u - hand * th / (2 * PI); f -= floor(f + .5);
            const double m = 1 / (1 + exp((fabs(f) - (tight ? .47 : wd)) * pit / .8));
            const double g = gap + (pap - gap) * m + (m > .5 ? 14 * sin(9 * th + 40 * u) : 0) + ns * Gauss[rn(&r) % NGAUSS];
            ct[z * H * W + i] = !in ? (q < t * .95 ? (uint8_t)(20 + rn(&r) % 12) : 0) : g < 6 ? 6 : g > 255 ? 255 : (uint8_t)g;
            if (z == C / 2 && !(i / W & 1) && !(i % W & 1) && i / W / 2 < H / 2 && i % W / 2 < W / 2) { const int64_t j = i / W / 2 * (W / 2) + i % W / 2; U[j] = (int16_t)lround(u * 128), fl[j] = in ? (uint8_t)(tight ? 7 : 3) : 0; }
        }
        snprintf(p, sizeof p, "%s/s%03d.slc", v[2], s);
        FILE *f = fopen(p, "wb");
        if (!f) die(p, "cannot write");
        fprintf(f, "SLC1 %lld %lld %lld %f %f %d 0 0 0 0 s%03d\n", (long long)C, (long long)H, (long long)W, cy, cx, hand, s);
        zput(f, ct, (size_t)(C * H * W)), zput(f, U, (size_t)(H / 2 * (W / 2)) * 2), zput(f, fl, (size_t)(H / 2 * (W / 2))), fclose(f), fprintf(l, "%s\n", p);
        free(ct), free(U), free(fl);
    }
    fclose(l);
    return 0;
}
/* ---- the effective field: how far from an output the picture moves it (nt_field.h), at points half way out on whole slices ---- */
static int field(const char *ck, const char *data, int n, int np)
{
    enum { NK = 4 };
    static const char *const K[NK] = {"sheet line, a pixel", "slope, a cell", "turns over 60 px", "turns over 480 px"};
    static nt_field F4[NK];
    list l = list_read(data);
    nt_opt opt;
    make_params(channels_of(&l), 1, &opt, 1e-4);
    const int own = strcmp(ck, "random");
    if (own && nt_load_opt(ck, &opt)) die(ck, "cannot load");
    printf("effective field of %s, step %lld, %s\n", ck, (long long)opt.t, data);
    for (int q = 0; q < n && q < l.n; q++) {
        slc f = slc_read(l.p[q]);
        sample *s = sample_make(&f, 1, 0, nt_slice_step(&CFG), 0);
        const int64_t H = s->H, W = s->W, h4 = H / 4, w4 = W / 4, M = s->C * H * W, one[1] = {1};
        float *x = nt_host_alloc((size_t)M * 4), *g[NK];
        for (int64_t i = 0; i < M; i++) x[i] = s->x[i];
        for (int k = 0; k < NK; k++) g[k] = nt_host_alloc((size_t)M * 4);
        for (int a = 0; a < np; a++) {
            const double th = 2 * PI * (a + 0.3) / np, rad = 0.25 * (double)(H < W ? H : W), ry = sin(th), rx = cos(th), y = (double)s->geo[0] + rad * ry, xx = (double)s->geo[1] + rad * rx, zm = (double)(s->C / 2);
            int32_t c0 = (int32_t)((int64_t)(y / 4) * w4 + (int64_t)(xx / 4)), ln = (int32_t)((int64_t)y * W + (int64_t)xx), c[2][2];
            double at[NK][2][3] = {{{zm, floor(y), floor(xx)}}, {{zm, y, xx}}};
            for (int k = 0; k < 2; k++)
                for (int e = 0; e < 2; e++) {
                    const double d = (e ? 1 : -1) * (k ? 240 : 30);
                    const int64_t cy = (int64_t)fmin(fmax((y + d * ry) / 4, 0), (double)(h4 - 1)), cx = (int64_t)fmin(fmax((xx + d * rx) / 4, 0), (double)(w4 - 1));
                    c[k][e] = (int32_t)(cy * w4 + cx), at[2 + k][e][0] = zm, at[2 + k][e][1] = (double)cy * 4 + 1.5, at[2 + k][e][2] = (double)cx * 4 + 1.5;
                }
            nt_step_begin();
            NP.k = 0, NP.use_avg = own;
            nt X = nt_input_ref(NT_F32, 4, (int64_t[]){1, s->C, H, W}, x), Y[NK], i0 = nt_input(NT_I32, 1, one, &c0);
            nt_slice_out o;
            nt_slice_forward(&CFG, X, nt_input(NT_F32, 1, (int64_t[]){3}, s->geo), &o, par, nullptr);
            NP.use_avg = 0;
            Y[0] = nt_gather(nt_reshape(o.lines, 1, (int64_t[]){2 * H * W}), nt_input(NT_I32, 1, one, &ln));
            Y[1] = nt_add(nt_muls(nt_gather(o.gy, i0), ry), nt_muls(nt_gather(o.gx, i0), rx));
            for (int k = 0; k < 2; k++) Y[2 + k] = nt_sub(nt_gather(o.u, nt_input(NT_I32, 1, one, &c[k][1])), nt_gather(o.u, nt_input(NT_I32, 1, one, &c[k][0])));
            for (int k = 0; k < NK; k++) {
                nt G;
                nt_grad(nt_sum_all(Y[k]), 1, &X, &G), nt_out(G, g[k]);
            }
            nt_step_end();
            for (int k = 0; k < NK; k++) nt_field_add(&F4[k], g[k], s->C, H, W, k < 2 ? 1 : 2, at[k]);
        }
        printf("  %s: %lld x %lld x %lld\n", s->name, (long long)s->C, (long long)H, (long long)W);
        for (int k = 0; k < NK; k++) nt_host_free(g[k]);
        nt_host_free(x), sample_free(s), slc_free(&f);
    }
    for (int k = 0; k < NK; k++) nt_field_print(&F4[k], K[k], stdout);
    nt_opt_free(&opt), nt_free_all();
    return 0;
}
static int bench(int argc, char **argv)
{
    const int64_t H = atoll(argv[2]), W = atoll(argv[3]), C = (int64_t)num_of(argc, argv, "C", 1), h4 = H / 4, w4 = W / 4;
    const int steps = (int)num_of(argc, argv, "steps", 5), infer = (int)num_of(argc, argv, "infer", 0);
    sample *s = calloc(1, sizeof *s);
    s->C = C, s->H = H, s->W = W, s->geo[0] = (float)H / 2, s->geo[1] = (float)W / 2, s->geo[2] = 1, s->lagw[0] = s->lagw[1] = 1;
    s->x = nt_host_alloc((size_t)(C * H * W)), s->ph = nt_host_alloc((size_t)(H * W)), s->t = nt_host_alloc((size_t)(h4 * w4) * 4), s->w = nt_host_alloc((size_t)(h4 * w4) * 4);
    rng r = 1;
    for (int64_t i = 0; i < H * W; i++) {
        const double d = hypot((double)(i / W) - (double)H / 2, (double)(i % W) - (double)W / 2) / 20;
        s->ph[i] = (uint8_t)((d - floor(d)) * 251), s->x[i] = (uint8_t)(120 + 90 * cos(2 * PI * d));
        for (int64_t c = 1; c < C; c++) s->x[c * H * W + i] = s->x[i];
    }
    for (int64_t i = 0; i < h4 * w4; i++) s->t[i] = (float)(hypot(((double)(i / w4) + 0.5) * 4 - (double)H / 2, ((double)(i % w4) + 0.5) * 4 - (double)W / 2) / 20), s->w[i] = 1;
    for (int i = 0; i < NPT; i++) s->i[i] = (int32_t)(rn(&r) % (uint64_t)(h4 * w4)), s->j[i] = (int32_t)(rn(&r) % (uint64_t)(h4 * w4)), s->jw[i] = 1;
    nt_opt opt;
    make_params(C, 1, &opt, 1e-4);
    printf("slicenet: %.2fM parameters\n", (double)NP.count / 1e6);
    float q[NL] = {0}, *u = nt_host_alloc((size_t)(h4 * w4) * 4), *ln = nt_host_alloc((size_t)(H * W) * 8);
    for (int i = 0; i < steps; i++) {
        const double t = now();
        if (infer) {
            nt_step_begin();
            nt_slice_out o;
            forward(C, H, W, s->x, s->geo, &o, 0);
            nt_out(o.u, u), nt_out(o.lines, ln);
            nt_step_end();
        } else train_step(s, &opt, 0.9, q);
        printf("bench %s %lld x %lld x %lld step %d: %.3f s, loss %.4f\n", infer ? "infer" : "train", (long long)C, (long long)H, (long long)W, i, now() - t, (double)q[0]);
        if (!i) mem_print(H, W);
        fflush(stdout);
    }
    nt_host_free(u), nt_host_free(ln), sample_free(s), nt_opt_free(&opt), nt_free_all();
    return 0;
}
int main(int argc, char **argv)
{
    nt_slice_defaults(&CFG);
    nt_slice_wt_defaults(&Wt);
    const char *wt = opt_of(argc, argv, "wt", nullptr);
    if (wt && sscanf(wt, "%lf,%lf,%lf,%lf,%lf", &Wt.phase, &Wt.pair, &Wt.slope, &Wt.conf, &Wt.slip) != 5) die(wt, "wt=phase,pair,slope,conf,slip");
    gauss_init();
    nt_prec_net("slicenet");
    if (argc > 2 && !strcmp(argv[1], "train")) return train(argc, argv);
    if (argc > 3 && !strcmp(argv[1], "bench")) return bench(argc, argv);
    const char *data = opt_of(argc, argv, "data", nullptr), *dump = opt_of(argc, argv, "dump", nullptr);
    if (dump) mkdir(dump, 0775);
    if (argc > 2 && !strcmp(argv[1], "eval") && data) {
        list l = list_read(data);
        nt_opt opt;
        make_params(channels_of(&l), 1, &opt, 1e-4);
        if (nt_load_opt(argv[2], &opt)) die(argv[2], "cannot load");
        printf("%s: step %lld, running mean of the weights\n", argv[2], (long long)opt.t);
        evaluate(&l, 1, dump);
        nt_opt_free(&opt), nt_free_all();
        return 0;
    }
    if (argc > 2 && !strcmp(argv[1], "field") && data) return field(argv[2], data, (int)num_of(argc, argv, "n", 3), (int)num_of(argc, argv, "points", 4));
    if (argc > 8 && !strcmp(argv[1], "spirals")) return spirals(argv);
    if (argc > 2 && !strcmp(argv[1], "check") && data) {
        list l = list_read(data);
        for (int i = 0; i < l.n; i++) {
            slc f = slc_read(l.p[i]);
            sample *s = sample_make(&f, (uint64_t)i + 1, (int)num_of(argc, argv, "aug", 1), nt_slice_step(&CFG), (int)num_of(argc, argv, "crop", 0));
            if (!s) { printf("%s: no sheet lines\n", f.name), slc_free(&f); continue; }
            int64_t k = 0, p = 0, j = 0, a = 0;
            for (int64_t q = 0; q < s->H / 4 * (s->W / 4); q++) k += s->w[q] > 0;
            for (int64_t q = 0; q < s->H * s->W; q++) p += s->ph[q] < 252, a += s->x[q] > 0;
            for (int q = 0; q < NPT; q++) j += s->jw[q] > 0;
            printf("%s: %lld x %lld -> %lld x %lld, papyrus %.0f%%, turns known %.0f%%, phase known %.0f%%, next turn found %.0f%%, centre %.0f %.0f hand %g, %.2f s%s\n", s->name, (long long)f.H, (long long)f.W,
                   (long long)s->H, (long long)s->W, 100.0 * (double)a / (double)(s->H * s->W), 1600.0 * (double)k / (double)(s->H * s->W), 100.0 * (double)p / (double)(s->H * s->W),
                   100.0 * (double)j / NPT, (double)s->geo[0], (double)s->geo[1], (double)s->geo[2], s->make_s, s->ok ? "" : " TOO LITTLE KNOWN");
            float *ln = xm((size_t)(s->H * s->W) * 8);   /* (the ruler: the truth scored against itself: lines 1, turns 0) */
            for (int64_t q = 0; q < s->H * s->W; q++) ln[q] = (float)cos(2 * PI * s->ph[q] / 252), ln[s->H * s->W + q] = (float)sin(2 * PI * s->ph[q] / 252);
            const score z = score_of(s, s->t, ln);
            score_print("the truth itself", &z), free(ln);
            if (dump) {
                char n[128];
                snprintf(n, sizeof n, "%s.%lldx%lld", s->name, (long long)s->H, (long long)s->W);
                put(dump, n, "ct", s->x, (size_t)(s->H * s->W)), put(dump, n, "phase", s->ph, (size_t)(s->H * s->W));
            }
            slc_free(&f), sample_free(s);
        }
        return 0;
    }
    fprintf(stderr, "usage: slicenet train OUT data=LIST.. | eval CKPT data=LIST | bench H W | field CKPT|random data=LIST | spirals DIR N H W C TURNS SEED | check data=LIST (the head of examples/slicenet.c)\n");
    return 2;
}
