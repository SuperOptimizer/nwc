/* cropread: a 9 um ink reader (the ink_9um nets, include/nt_ink.h) taught to read one small crop of a sheet as it reads the whole
   flat surface. The teacher is the same reader's own map of the full surface, so no ink label is used; the student starts from
   its weights and sees what a crop pipeline would give it: a piece at most C voxels wide, turned in its plane, at a slightly wrong
   depth, mirrored past its edge.

     build/examples/cropread pack DIR VOL.u8 D H W MASK.u8 F.f32 R.f32
         a flat surface volume [D][H][W] (surfrender render) and the teacher's two maps of it (inksdk run --dir b --float) ->
         DIR/flat.bin (header; u8 [H][W][D]; u8 [H][W] both maps, 1 + 254 p, 0 off the surface)
     build/examples/cropread train CKPT BANKS OUT [options]
     build/examples/cropread val CKPT BANKS [--weights F] [options]
         BANKS: a text file, a line a bank: "DIR DIRECTION WEIGHT ROLE": DIRECTION f or r, the layer order the ink reads in
         (as inksdk's --dir); ROLE train, hard or val. hard: a training bank whose pieces are made harder than what its labels were
         read from: a depth error of sd 3 (found sheets keep their own) and, half of them, a blur of sd .5 to 1.2 voxels. A header with `tile` set is a bank of sheets that a sheet finder cut from crops, tiles
         [tile][tile] one above another: its maps are the teacher's (0 unknown) and the tiles' masks; shown turned, not moved in depth
       --steps N --batch N --lr X --wd X --warmup N --seed N   (4000, 8, 1e-4, 1e-4, 200, 1)
       --tile N        the net's tile, a multiple of 32 (288); pieces are 264 to N wide
       --every N       the held-out banks' scores and OUT/step-NNNNN.safetensors (1000)
       --nval N        held-out pieces a condition (128)
       --show FILE     val: the first batch of each condition as f32 [conditions][batch][3][tile][tile]: the centre layer as
                       the net gets it, the teacher's map, the weights; and no scores
       --rev X         share of pieces shown in the other layer order, towards the teacher's map of that order (.15)
       --depth X       standard deviation of a piece's constant depth error, voxels, cut off where the bank's layers end (1.5; no error on found sheets)
       --sharp X       each piece but the flat ones: its finest detail times a random 1/X to X, less at coarser detail (1: off)
       --flat X        share shown as they are: no turn, no depth error, the whole tile (.2)
       --jobs N        sampling threads (8)

   Sample i is a function of the seed and i alone, whatever the threads. */
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "nt.h"
#include "nt_ink.h"

enum { ND = 17, NC = ND + 3, MAXB = 256, MAGIC = 0x46524331 };
typedef struct { int32_t magic, D, H, W, tile, labels, r[10]; } hdr;
typedef struct {
    char name[256];
    int rev, val, hard, D, tile, labels;   /* labels: a flat bank whose first map is ink labels (0 unknown), its second the surface's mask; no ink in the other order */
    /* tile: a bank of found sheets, tiles of this side one above another; its second map is the tiles' mask */
    double w;
    int64_t H, W, nink, nsurf;
    const uint8_t *v, *map[2];   /* [H][W][D]; the maps: 0 forward, 1 reverse */
    int32_t *ink, *surf;         /* pixels to centre a piece on: teacher > .5, any of the surface */
} bank;
typedef struct { uint64_t s; } rng;
static uint64_t mix(uint64_t x) { x ^= x >> 30, x *= 0xbf58476d1ce4e5b9u, x ^= x >> 27, x *= 0x94d049bb133111ebu; return x ^ x >> 31; }
static double u01(rng *r) { r->s += 0x9e3779b97f4a7c15u; return (double)(mix(r->s) >> 11) * 0x1p-53; }
static double uab(rng *r, double a, double b) { return a + (b - a) * u01(r); }
static double gau(rng *r) { return sqrt(-2 * log(1 - u01(r))) * cos(2 * M_PI * u01(r)); }

typedef struct {   /* what is done to a piece */
    double quarter;      /* share turned by 90, 180 or 270 degrees */
    double turn;         /* share turned by up to 45 more degrees; the others by a few */
    double fixturn;      /* >= 0: exactly this many degrees and no other turn */
    double depth, warp;  /* standard deviations: the constant depth error, the smooth one (voxels) */
    double slant;        /* share of pieces cut by the crop cube at an angle */
    double noise;
    int flat;            /* the whole tile as it is */
    int found;           /* validation on the banks of found sheets */
} aug;
static aug TRAIN = {.4, .5, -1, 1.5, .8, .7, .3, 0};   /* --depth sets its depth */
static const aug FLAT = {0, 0, 0, 0, 0, 0, 0, 1};
static const struct { const char *name; aug a; } CONDS[] = {
    {"flat tile", {0, 0, 0, 0, 0, 0, 0, 1}},
    {"264 crop", {0, 0, 0, 0, 0, 0, 0, 0}},
    {"264 turned 45", {0, 0, 45, 0, 0, 0, 0, 0}},
    {"264 depth error", {0, 0, 0, 2, .8, 0, 0, 0}},
    {"all", {.4, .5, -1, 1.5, .8, .7, 0, 0}},
    {"found", {.found = 1}},
};
enum { NCOND = sizeof CONDS / sizeof *CONDS };

static void die(const char *a, const char *b) { fprintf(stderr, "cropread: %s%s\n", a, b), exit(1); }
static void *xm(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory", "");
    return p;
}
static void *slurp(const char *path, size_t n)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open ", path);
    void *p = xm(n);
    if (fread(p, 1, n, f) != n || fgetc(f) != EOF) die("wrong size: ", path);
    fclose(f);
    return p;
}

static int pack(char **a)
{
    const int64_t D = atoll(a[2]), H = atoll(a[3]), W = atoll(a[4]), P = H * W;
    char path[1024];
    snprintf(path, sizeof path, "%s/flat.bin", a[0]);
    FILE *o = fopen(path, "wb");
    if (!o) die("cannot write ", path);
    const int fd = open(a[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size != D * P) die("wrong size: ", a[1]);
    const uint8_t *v = mmap(nullptr, (size_t)(D * P), PROT_READ, MAP_SHARED, fd, 0);
    if (v == MAP_FAILED) die("cannot map ", a[1]);
    uint8_t *mask = slurp(a[5], (size_t)P), *row = xm((size_t)(D * W));
    const hdr h = {.magic = MAGIC, .D = (int32_t)D, .H = (int32_t)H, .W = (int32_t)W};
    size_t bad = fwrite(&h, sizeof h, 1, o) != 1;
    for (int64_t y = 0; y < H; y++) {
        for (int64_t z = 0; z < D; z++) {
            const uint8_t *u = v + (z * H + y) * W;
            for (int64_t x = 0; x < W; x++) row[x * D + z] = u[x];
        }
        bad |= fwrite(row, (size_t)(D * W), 1, o) != 1;
    }
    for (int k = 0; k < 2; k++) {
        float *m = slurp(a[6 + k], sizeof(float) * (size_t)P);
        for (int64_t i = 0; i < P; i++) mask[i] = mask[i] ? (uint8_t)(1 + lroundf(254 * fminf(fmaxf(m[i], 0), 1))) : 0;
        bad |= fwrite(mask, (size_t)P, 1, o) != 1;
        free(m);
    }
    if (bad | (fclose(o) != 0)) die("cannot write ", path);
    printf("cropread: %s: %lld x %lld x %lld\n", path, (long long)D, (long long)H, (long long)W);
    return 0;
}

static bank BK[MAXB];
static int NB;
static void banks(const char *list)
{
    FILE *f = fopen(list, "r");
    if (!f) die("cannot open ", list);
    char dir[256], d, role[16], path[1024];
    double w;
    while (NB < MAXB && fscanf(f, " %255s %c %lf %15s", dir, &d, &w, role) == 4) {
        bank *b = &BK[NB++];
        snprintf(b->name, sizeof b->name, "%s", dir), b->rev = d == 'r', b->w = w, b->val = !strcmp(role, "val"), b->hard = !strcmp(role, "hard");
        snprintf(path, sizeof path, "%s/flat.bin", dir);
        const int fd = open(path, O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st)) die("cannot open ", path);
        const uint8_t *p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        const hdr *h = (const hdr *)p;
        if (p == MAP_FAILED || h->magic != MAGIC || h->D < NC || st.st_size != (int64_t)sizeof *h + (int64_t)(h->D + 2) * h->H * h->W) die("not a bank: ", path);
        const int64_t P = (int64_t)h->H * h->W;
        b->D = h->D, b->H = h->H, b->W = h->W, b->v = p + sizeof *h, b->map[0] = b->v + h->D * P, b->map[1] = b->map[0] + P, b->tile = h->tile, b->labels = h->labels;
        if (b->tile && (h->H % h->tile || h->W != h->tile || !b->rev)) die("a bank of found sheets: tiles one above another, order r: ", path);
        const uint8_t *m = b->map[b->tile || b->labels ? 0 : b->rev];
        for (int pass = 0; pass < 2; pass++) {   /* every 8th pixel both ways */
            b->nink = b->nsurf = 0;
            for (int64_t y = 0; y < b->H; y += 8)
                for (int64_t x = 0; x < b->W; x += 8) {
                    const int64_t i = y * b->W + x;
                    if (!m[i]) continue;
                    if (pass) b->surf[b->nsurf] = (int32_t)i;
                    b->nsurf++;
                    if (m[i] <= 128) continue;
                    if (pass) b->ink[b->nink] = (int32_t)i;
                    b->nink++;
                }
            if (!pass) b->surf = xm(sizeof(int32_t) * (size_t)b->nsurf), b->ink = xm(sizeof(int32_t) * (size_t)b->nink);
        }
        printf("cropread: bank %s: %lld x %lld, %.1f Mpx on the surface, teacher ink %.2f %%, order %c, weight %g, %s\n", dir, (long long)b->H,
               (long long)b->W, (double)b->nsurf * 64e-6, 100. * (double)b->nink / (double)(b->nsurf ? b->nsurf : 1), d, w, role);
        if (!b->nsurf) die("no surface: ", path);
    }
    fclose(f);
    if (!NB) die("no banks in ", list);
}

/* ---- a piece ---- */
static double SHARP = 1;   /* training only: the finest detail's gain, log-uniform between 1 / SHARP and SHARP */
static void cubic(double f, float w[4])
{
    const double a = f, b = a * a, c = b * a;
    w[0] = (float)(-.5 * a + b - .5 * c), w[1] = (float)(1 - 2.5 * b + 1.5 * c), w[2] = (float)(.5 * a + 2 * b - 1.5 * c), w[3] = (float)(.5 * (c - b));
}
/* the fine detail of a piece changed as another scan would show it: along each axis the gain 1 + (G - 1) (1 - cos w)^2 / 4, G at the finest
   (w = pi), (3 + G) / 4 at half of it, nothing at the coarse end. t [ND][T*T] inside m; past the piece's edge the voxel itself */
static void sharpen(uint8_t *t, const uint8_t *m, int T, double G)
{
    const size_t n = (size_t)T * (size_t)T;
    const float b = (float)((G - 1) / 16);
    float *a = xm(4 * ND * n), *o = xm(4 * ND * n);
    for (size_t i = 0; i < ND * n; i++) a[i] = (float)t[i];
    for (int ax = 0; ax < 3; ax++) {
        const int64_t st = ax == 0 ? (int64_t)n : ax == 1 ? T : 1;
        for (int k = 0; k < ND; k++)
            for (int y = 0; y < T; y++)
                for (int x = 0; x < T; x++) {
                    const int64_t q = (int64_t)y * T + x, i = k * (int64_t)n + q;
                    if (!m[q]) continue;
                    const int at = ax == 0 ? k : ax == 1 ? y : x, len = ax == 0 ? ND : T;
                    float v[5];
                    for (int e = -2; e <= 2; e++) {
                        const bool in = at + e >= 0 && at + e < len && (ax == 0 || m[q + e * st]);
                        v[e + 2] = in ? a[i + e * st] : a[i];
                    }
                    o[i] = v[2] + b * (v[0] - 4 * v[1] + 6 * v[2] - 4 * v[3] + v[4]);
                }
        float *z = a;
        a = o, o = z;
    }
    for (int k = 0; k < ND; k++)
        for (size_t q = 0; q < n; q++)
            if (m[q]) {
                const float v = a[(size_t)k * n + q] + .5f;
                t[(size_t)k * n + q] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
            }
    free(a), free(o);
}
/* t [ND][T*T] inside m blurred along each axis by a normal of standard deviation sd; past the piece's edge the voxel itself */
static void blur(uint8_t *t, const uint8_t *m, int T, double sd)
{
    enum { R = 4 };
    const size_t n = (size_t)T * (size_t)T;
    float g[R + 1], sum = 0, *a = xm(4 * ND * n), *o = xm(4 * ND * n);
    for (int e = 0; e <= R; e++) g[e] = (float)exp(-e * e / (2 * sd * sd)), sum += e ? 2 * g[e] : g[e];
    for (int e = 0; e <= R; e++) g[e] /= sum;
    for (size_t i = 0; i < ND * n; i++) a[i] = o[i] = (float)t[i];
    for (int ax = 0; ax < 3; ax++) {
        const int64_t st = ax == 0 ? (int64_t)n : ax == 1 ? T : 1;
        for (int k = 0; k < ND; k++)
            for (int y = 0; y < T; y++)
                for (int x = 0; x < T; x++) {
                    const int64_t q = (int64_t)y * T + x, i = k * (int64_t)n + q;
                    if (!m[q]) continue;
                    const int at = ax == 0 ? k : ax == 1 ? y : x, len = ax == 0 ? ND : T;
                    float v = g[0] * a[i];
                    for (int e = 1; e <= R; e++)
                        for (int d = -e; d <= e; d += 2 * e) {
                            const bool in = at + d >= 0 && at + d < len && (ax == 0 || m[q + d * st]);
                            v += g[e] * (in ? a[i + d * st] : a[i]);
                        }
                    o[i] = v;
                }
        float *z = a;
        a = o, o = z;
    }
    for (int k = 0; k < ND; k++)
        for (size_t q = 0; q < n; q++)
            if (m[q]) t[(size_t)k * n + q] = (uint8_t)(a[(size_t)k * n + q] + .5f);
    free(a), free(o);
}
/* a smooth random field on [T][T], standard deviation 1: cubic between normals every `cell` pixels */
static void field(rng *r, int T, int cell, float *o)
{
    const int n = T / cell + 5;
    float *g = xm(sizeof(float) * (size_t)(n * n));
    for (int i = 0; i < n * n; i++) g[i] = (float)gau(r);
    const double oy = u01(r), ox = u01(r);
    for (int y = 0; y < T; y++)
        for (int x = 0; x < T; x++) {
            const double fy = y / (double)cell + oy, fx = x / (double)cell + ox;
            const int iy = (int)fy, ix = (int)fx;
            float wy[4], wx[4], s = 0;
            cubic(fy - iy, wy), cubic(fx - ix, wx);
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++) s += wy[a] * wx[b] * g[(iy + a) * n + ix + b];
            o[y * T + x] = s * 1.3f;
        }
    free(g);
}
typedef struct { int T; float *d, *wy, *wx, *g; uint8_t *raw, *m, *ny, *t; int32_t *near; } scratch;
static scratch *scratch_new(int T)
{
    scratch *s = xm(sizeof *s);
    const size_t n = (size_t)T * (size_t)T;
    *s = (scratch){.T = T, .d = xm(4 * n), .wy = xm(4 * n), .wx = xm(4 * n), .g = xm(4 * n), .raw = xm(ND * n), .t = xm(ND * n), .m = xm(n), .near = xm(4 * n)};
    return s;
}
/* near[i]: the nearest pixel of m to i (exact; ties to the first) */
static void nearest(scratch *s)
{
    const int T = s->T;
    int32_t *c = xm(sizeof(int32_t) * (size_t)(T * T));   /* the nearest row of m in the column, -1 none */
    for (int x = 0; x < T; x++) {
        int l = -1;
        for (int y = 0; y < T; y++) l = s->m[y * T + x] ? y : l, c[y * T + x] = l;
        l = -1;
        for (int y = T - 1; y >= 0; y--) {
            l = s->m[y * T + x] ? y : l;
            int32_t *q = &c[y * T + x];
            if (l >= 0 && (*q < 0 || l - y < y - *q)) *q = l;
        }
    }
    for (int y = 0; y < T; y++)
        for (int x = 0; x < T; x++) {
            int best = 1 << 30, at = -1;
            for (int e = 0; e < T && e * e < best; e++)
                for (int k = 0; k < 2; k++) {
                    const int xx = k ? x + e : x - e;
                    if (xx < 0 || xx >= T || (k && !e)) continue;
                    const int r = c[y * T + xx];
                    if (r < 0) continue;
                    const int d = (r - y) * (r - y) + e * e;
                    if (d < best) best = d, at = r * T + xx;
                }
            s->near[y * T + x] = at;
        }
    free(c);
}
/* one piece of bank b into the prepared tile x [ND][T][T], the teacher's map y and the weights w [T][T]; 0: too little surface there */
static int piece(ink_model *m, const bank *b, rng *r, const aug *a, int other, scratch *s, float *x, float *y, float *w)
{
    const int T = s->T, C = a->flat ? T : 264, ord = b->rev ^ (other && !b->tile);
    const int64_t at = u01(r) < .6 && b->nink ? b->ink[(int64_t)(u01(r) * (double)b->nink)] : b->surf[(int64_t)(u01(r) * (double)b->nsurf)];
    double cy = (double)(at / b->W) + uab(r, -90, 90), cx = (double)(at % b->W) + uab(r, -90, 90);
    const int64_t t0 = b->tile ? at / b->W / b->tile * b->tile : 0, t1 = b->tile ? t0 + b->tile : b->H;   /* a found sheet: its own tile, where it lies */
    if (b->tile) cy = (double)t0 + b->tile / 2 - .5, cx = b->tile / 2 - .5;
    /* the turn and the scale: tile (v, u) from its centre -> the surface */
    double th = 0, sc = 1, sh = 0;
    if (a->fixturn > 0) th = a->fixturn * (u01(r) < .5 ? -1 : 1);
    else if (a->fixturn < 0) {
        th = u01(r) < a->turn ? uab(r, -45, 45) : 6 * gau(r);
        if (u01(r) < a->quarter) th += 90 * (1 + floor(3 * u01(r)));
        sc = uab(r, .94, 1.06), sh = .02 * gau(r);
    }
    th *= M_PI / 180;
    const double c = cos(th) * sc, si = sin(th) * sc;
    /* the crop's cube: the sheet's plane at a distance from its centre, its normal n (z y x), the tile's axes along z and across */
    double n[3] = {0, 1, 0}, ev[3] = {1, 0, 0}, eu[3] = {0, 0, 1}, off = 0;
    if (u01(r) < a->slant && !b->tile) {
        const double el = .25 * gau(r), az = uab(r, 0, 2 * M_PI);
        n[0] = sin(el), n[1] = cos(el) * cos(az), n[2] = cos(el) * sin(az);
        ev[0] = cos(el), ev[1] = -sin(el) * cos(az), ev[2] = -sin(el) * sin(az);
        eu[0] = 0, eu[1] = sin(az), eu[2] = -cos(az);
        off = uab(r, -.62, .62) * C;
    }
    /* depth: a constant, a slope, a smooth part; the layers' centre stays inside the bank */
    const double lim = (b->D - NC) / 2.0;
    const double ds = b->hard && !a->flat ? fmax(3, a->depth) : a->depth, d0 = ds * gau(r), dy = ds * .5 * gau(r) / T, dx = ds * .5 * gau(r) / T;
    if (a->warp > 0 && !b->tile) field(r, T, 40, s->d);
    else memset(s->d, 0, sizeof(float) * (size_t)(T * T));
    if (a->fixturn < 0) field(r, T, 72, s->wy), field(r, T, 72, s->wx);
    else memset(s->wy, 0, sizeof(float) * (size_t)(T * T)), memset(s->wx, 0, sizeof(float) * (size_t)(T * T));
    int64_t nm = 0;
    const uint8_t *map = b->map[b->tile || b->labels ? 0 : ord], *msk = b->tile || b->labels ? b->map[1] : map;
    const int z0 = b->D / 2 - NC / 2;
    for (int i = 0; i < T; i++)
        for (int j = 0; j < T; j++) {
            const int q = i * T + j;
            const double v = i - T / 2 + .5, u = j - T / 2 + .5;
            const double sy = cy + c * v + si * u + sh * u + 1.5 * s->wy[q], sx = cx - si * v + c * u + 1.5 * s->wx[q];
            int in = fabs(v) <= C / 2 && fabs(u) <= C / 2;
            for (int k = 0; k < 3 && in; k++) in = fabs(n[k] * off + ev[k] * v + eu[k] * u) <= C / 2 - (a->flat ? 0 : 4);
            const int64_t iy = (int64_t)floor(sy), ix = (int64_t)floor(sx);
            s->m[q] = 0, y[q] = 0;
            if (!in || iy < t0 + 1 || ix < 1 || iy + 2 >= t1 || ix + 2 >= b->W) continue;
            const float gy = (float)(sy - (double)iy), gx = (float)(sx - (double)ix);
            const uint8_t *p0 = map + iy * b->W + ix, *p1 = p0 + b->W, *k0 = msk + iy * b->W + ix, *k1 = k0 + b->W;
            if (!k0[0] || !k0[1] || !k1[0] || !k1[1]) continue;
            const int known = p0[0] && p0[1] && p1[0] && p1[1];
            y[q] = !known ? -1 : (((float)p0[0] * (1 - gx) + (float)p0[1] * gx) * (1 - gy) + ((float)p1[0] * (1 - gx) + (float)p1[1] * gx) * gy - 1) / 254;
            if (b->labels && known && ord != b->rev) y[q] = 0;
            float wy[4], wx[4], wz[4], col[NC] = {0};
            cubic(gy, wy), cubic(gx, wx);
            double dz = b->tile ? 0 : d0 + dy * v + dx * u + a->warp * s->d[q];
            dz = dz < -lim ? -lim : dz > lim ? lim : dz;
            const int iz = (int)floor(dz);
            cubic(dz - iz, wz);
            for (int e = 0; e < 4; e++) {
                const uint8_t *f = b->v + ((iy - 1 + e) * b->W + ix - 1) * b->D + z0 + iz;
                for (int g = 0; g < 4; g++, f += b->D) {
                    const float ww = wy[e] * wx[g];
                    for (int k = 0; k < NC; k++) col[k] += ww * (float)f[k];
                }
            }
            for (int k = 0; k < ND; k++) {
                float t = wz[0] * col[k] + wz[1] * col[k + 1] + wz[2] * col[k + 2] + wz[3] * col[k + 3];
                t = t < 0 ? 0 : t > 255 ? 255 : t;
                s->t[(ord ? ND - 1 - k : k) * T * T + q] = (uint8_t)(t + .5f);
            }
            s->m[q] = 1, nm++;
        }
    if (nm < 5000) return 0;
    if (SHARP > 1 && !a->flat) sharpen(s->t, s->m, T, exp(uab(r, -1, 1) * log(SHARP)));
    if (b->hard && u01(r) < .5) blur(s->t, s->m, T, uab(r, .5, 1.2));
    /* noise: a gain, a shift and grain */
    if (u01(r) < a->noise) {
        const float g = (float)uab(r, .85, 1.15), o = (float)(6 * gau(r)), sd = (float)uab(r, 0, 4);
        for (int k = 0; k < ND; k++)
            for (int q = 0; q < T * T; q++)
                if (s->m[q]) {
                    const float t = g * (float)s->t[k * T * T + q] + o + sd * (float)gau(r);
                    s->t[k * T * T + q] = (uint8_t)((t < 1 ? 1 : t > 255 ? 255 : t) + .0f);
                }
    }
    /* off the piece: mirrored about its edge, else the nearest pixel of it (as the crop pipeline fills a sheet's tile) */
    nearest(s);
    for (int i = 0; i < T; i++)
        for (int j = 0; j < T; j++) {
            const int q = i * T + j;
            int f = q;
            if (!s->m[q]) {
                const int e = s->near[q], my = 2 * (e / T) - i, mx = 2 * (e % T) - j;
                f = my >= 0 && mx >= 0 && my < T && mx < T && s->m[my * T + mx] ? my * T + mx : e;
            }
            for (int k = 0; k < ND; k++) s->raw[k * T * T + q] = s->t[k * T * T + f];
            const float hy = .5f - .5f * cosf((float)(2 * M_PI) * ((float)i + .5f) / (float)T), hx = .5f - .5f * cosf((float)(2 * M_PI) * ((float)j + .5f) / (float)T);
            w[q] = s->m[q] && y[q] >= 0 ? .25f + .75f * hy * hx : 0;
            if (y[q] < 0) y[q] = 0;
        }
    return ink_prepare_tile(m, s->raw, ND, T, T, INK_FORWARD, 0, 0, x) == 1;
}
static int kind(const bank *b, int val, int found) { return b->val == val && (!val || found == (b->tile > 0)); }
static int any(int val, int found)
{
    for (int i = 0; i < NB; i++)
        if (kind(&BK[i], val, found)) return 1;
    return 0;
}
static const bank *pick(rng *r, int val, int found)
{
    double t = 0, u;
    for (int i = 0; i < NB; i++) t += kind(&BK[i], val, found) ? BK[i].w : 0;
    if (t <= 0) die(val ? "no val bank" : "no train bank", "");
    u = u01(r) * t;
    const bank *l = nullptr;
    for (int i = 0; i < NB; i++)
        if (kind(&BK[i], val, found)) {
            l = &BK[i];
            if ((u -= BK[i].w) < 0) break;
        }
    return l;
}

/* ---- batches made ahead ---- */
enum { SLOTS = 12 };
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    ink_model *m;
    int T, B, val, stop;
    const aug *a;
    double rev, flat;
    uint64_t seed;
    int64_t next, want, taken;   /* the next sample to make, samples in all, batches taken */
    int left[SLOTS];             /* samples a slot still waits for */
    float *x[SLOTS], *y[SLOTS], *w[SLOTS];
} feed;
static void *feeder(void *v)
{
    feed *f = v;
    scratch *s = scratch_new(f->T);
    const int64_t t2 = (int64_t)f->T * f->T;
    for (;;) {
        pthread_mutex_lock(&f->mu);
        while (!f->stop && f->next < f->want && f->next / f->B >= f->taken + SLOTS) pthread_cond_wait(&f->cv, &f->mu);
        if (f->stop || f->next >= f->want) { pthread_mutex_unlock(&f->mu); break; }
        const int64_t i = f->next++;
        pthread_mutex_unlock(&f->mu);
        rng r = {mix(f->seed * 0x100000001b3u + (uint64_t)i)};
        const int k = (int)(i / f->B % SLOTS), j = (int)(i % f->B);
        for (;;) {
            const int other = u01(&r) < f->rev;
            const aug *a = u01(&r) < f->flat ? &FLAT : f->a;
            if (piece(f->m, pick(&r, f->val, a->found), &r, a, other, s, f->x[k] + j * ND * t2, f->y[k] + j * t2, f->w[k] + j * t2)) break;
        }
        pthread_mutex_lock(&f->mu);
        if (--f->left[k] == 0) pthread_cond_broadcast(&f->cv);
        pthread_mutex_unlock(&f->mu);
    }
    free(s->d), free(s->wy), free(s->wx), free(s->g), free(s->raw), free(s->t), free(s->m), free(s->near), free(s);
    return nullptr;
}
static const char *SHOW;
static int cmpf(const void *a, const void *b) { return (*(const float *)a > *(const float *)b) - (*(const float *)a < *(const float *)b); }
static int JOBS = 8;
static void feed_open(feed *f, pthread_t *t)
{
    const size_t t2 = (size_t)f->T * (size_t)f->T * (size_t)f->B * sizeof(float);
    pthread_mutex_init(&f->mu, nullptr), pthread_cond_init(&f->cv, nullptr);
    for (int k = 0; k < SLOTS; k++) f->left[k] = f->B, f->x[k] = xm(t2 * ND), f->y[k] = xm(t2), f->w[k] = xm(t2);
    for (int i = 0; i < JOBS; i++) pthread_create(&t[i], nullptr, feeder, f);
}
static int feed_take(feed *f, int64_t b)   /* batch b's slot, once full; give it back with feed_give */
{
    const int k = (int)(b % SLOTS);
    pthread_mutex_lock(&f->mu);
    while (f->left[k]) pthread_cond_wait(&f->cv, &f->mu);
    pthread_mutex_unlock(&f->mu);
    return k;
}
static void feed_give(feed *f, int k)
{
    pthread_mutex_lock(&f->mu);
    f->left[k] = f->B, f->taken++;
    pthread_cond_broadcast(&f->cv), pthread_mutex_unlock(&f->mu);
}
static void feed_close(feed *f, pthread_t *t)
{
    pthread_mutex_lock(&f->mu), f->stop = 1, pthread_cond_broadcast(&f->cv), pthread_mutex_unlock(&f->mu);
    for (int i = 0; i < JOBS; i++) pthread_join(t[i], nullptr);
    for (int k = 0; k < SLOTS; k++) free(f->x[k]), free(f->y[k]), free(f->w[k]);
}

/* the held-out banks, the same pieces every time: correlation with the teacher over all pixels, and "kept": the share of the
   teacher's ink (> .5) above the 95th percentile of the student's own map where the teacher sees none (< .35; the readers' maps rest near .25), over the condition */
static void validate(ink_model *m, int T, int B, int nval, const char *tag)
{
    const int64_t t2 = (int64_t)T * T;
    const int nb = (nval + B - 1) / B;
    float *p = xm(sizeof(float) * (size_t)(B * t2)), *hi = xm(sizeof(float) * (size_t)(nb * B * t2 / 4)), *lo = xm(sizeof(float) * (size_t)(nb * B * t2 / 4));
    if (SHOW) {
        FILE *o = fopen(SHOW, "wb");
        if (!o) die("cannot write ", SHOW);
        size_t ok = 1;
        for (int c = 0; c <= NCOND; c++) {   /* the last: training's */
            if (c < NCOND && !any(1, CONDS[c].a.found)) continue;
            feed f = {.m = m, .T = T, .B = B, .val = c < NCOND, .a = c < NCOND ? &CONDS[c].a : &TRAIN, .seed = 7777 + (uint64_t)c, .want = B};
            pthread_t t[64];
            feed_open(&f, t);
            const int k = feed_take(&f, 0);
            for (int64_t b = 0; b < B; b++)
                ok &= fwrite(f.x[k] + (b * ND + ND / 2) * t2, 4, (size_t)t2, o) == (size_t)t2 && fwrite(f.y[k] + b * t2, 4, (size_t)t2, o) == (size_t)t2 &&
                      fwrite(f.w[k] + b * t2, 4, (size_t)t2, o) == (size_t)t2;
            feed_give(&f, k), feed_close(&f, t);
        }
        if (!ok | (fclose(o) != 0)) die("cannot write ", SHOW);
        free(p), free(hi), free(lo);
        return;
    }
    printf("cropread: %s", tag);
    for (int c = 0; c < NCOND; c++) {
        if (!any(1, CONDS[c].a.found)) continue;
        feed f = {.m = m, .T = T, .B = B, .val = 1, .a = &CONDS[c].a, .seed = 7777 + (uint64_t)c, .want = (int64_t)nb * B};
        pthread_t t[64];
        feed_open(&f, t);
        double s[6] = {0};
        int64_t nh = 0, nl = 0;
        for (int b = 0; b < nb; b++) {
            const int k = feed_take(&f, b);
            ink_run_tiles(m, f.x[k], B, p);
            for (int64_t i = 0; i < B * t2; i++) {
                if (f.w[k][i] <= 0) continue;
                const double a = p[i], y = f.y[k][i];
                s[0]++, s[1] += a, s[2] += y, s[3] += a * a, s[4] += y * y, s[5] += a * y;
                if (i % 4 == (i / T) % 4) { if (y > .5) hi[nh++] = p[i]; else if (y < .35) lo[nl++] = p[i]; }
            }
            feed_give(&f, k);
        }
        feed_close(&f, t);
        qsort(lo, (size_t)nl, sizeof *lo, cmpf);
        const float th = nl ? lo[(int64_t)(.95 * (double)(nl - 1))] : 0;
        int64_t kp = 0;
        for (int64_t i = 0; i < nh; i++) kp += hi[i] > th;
        const double r = (s[5] - s[1] * s[2] / s[0]) / sqrt((s[3] - s[1] * s[1] / s[0]) * (s[4] - s[2] * s[2] / s[0]) + 1e-30);
        printf(" | %s r %.3f kept %.3f", CONDS[c].name, r, nh ? (double)kp / (double)nh : 0);
    }
    printf("\n"), fflush(stdout);
    free(p), free(hi), free(lo);
}

int main(int argc, char **argv)
{
    if (argc == 10 && !strcmp(argv[1], "pack")) return pack(argv + 2);
    const int tr = argc > 4 && !strcmp(argv[1], "train");
    if (!tr && (argc < 4 || strcmp(argv[1], "val"))) {
        fprintf(stderr, "usage: cropread pack DIR VOL D H W MASK F.f32 R.f32 | train CKPT BANKS OUT [options] | val CKPT BANKS [options]\n");
        return 2;
    }
    int steps = 4000, B = 8, warm = 200, T = 288, every = 1000, nval = 128;
    double lr = 1e-4, wd = 1e-4, rev = .15, flat = .2;
    uint64_t seed = 1;
    const char *over = nullptr;
    for (int i = tr ? 5 : 4; i < argc; i += 2) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) die("no value for ", k);
        if (!strcmp(k, "--steps")) steps = atoi(v);
        else if (!strcmp(k, "--batch")) B = atoi(v);
        else if (!strcmp(k, "--lr")) lr = atof(v);
        else if (!strcmp(k, "--wd")) wd = atof(v);
        else if (!strcmp(k, "--warmup")) warm = atoi(v);
        else if (!strcmp(k, "--seed")) seed = strtoull(v, nullptr, 10);
        else if (!strcmp(k, "--tile")) T = atoi(v);
        else if (!strcmp(k, "--every")) every = atoi(v);
        else if (!strcmp(k, "--nval")) nval = atoi(v);
        else if (!strcmp(k, "--rev")) rev = atof(v);
        else if (!strcmp(k, "--flat")) flat = atof(v);
        else if (!strcmp(k, "--depth")) TRAIN.depth = atof(v);
        else if (!strcmp(k, "--sharp")) SHARP = atof(v);
        else if (!strcmp(k, "--jobs")) JOBS = atoi(v);
        else if (!strcmp(k, "--weights")) over = v;
        else if (!strcmp(k, "--show")) SHOW = v;
        else die("unknown option ", k);
    }
    if (SHARP < 1 || (!tr && SHARP > 1)) die("--sharp: 1 or more, and only to train", "");
    if (T < 264 || T % 32 || B < 1 || JOBS < 1 || JOBS > 64 || steps < 1 || every < 1) die("bad options", "");
    setvbuf(stdout, nullptr, _IOLBF, 0);
    banks(argv[3]);
    ink_profile p = *ink_profile_find("ink_9um@reader-v4");
    p.tile = T, p.stride = T / 2;
    ink_model *m = ink_model_open(&p, argv[2], B);
    if (!m) return 1;
    if (over && nt_load_safetensors(over)) die("cannot load ", over);
    printf("cropread: %.1fM parameters, tile %d, batch %d%s%s\n", (double)ink_model_nparams(m) / 1e6, T, B, over ? ", " : "", over ? over : "");
    if (!tr) return validate(m, T, B, nval, "val"), 0;
    printf("cropread: train %d steps, lr %g, wd %g, warmup %d, seed %llu, reversed %g, flat %g, sharp %g, depth %g\n", steps, lr, wd, warm, (unsigned long long)seed, rev, flat, SHARP, TRAIN.depth);
    if (nval) validate(m, T, B, nval, "step 0");
    feed f = {.m = m, .T = T, .B = B, .a = &TRAIN, .rev = rev, .flat = flat, .seed = seed, .want = (int64_t)steps * B};
    pthread_t t[64];
    feed_open(&f, t);
    double t0 = ink_now(), wait = 0, sum = 0;
    int ns = 0;
    for (int st = 0; st < steps; st++) {
        const double a = ink_now();
        const int k = feed_take(&f, st);
        wait += ink_now() - a;
        const double g = st < warm ? (double)(st + 1) / warm : .5 * (1 + cos(M_PI * (double)(st - warm) / (double)(steps - warm)));
        const double l = ink_distill_step(m, f.x[k], f.y[k], f.w[k], fmax(lr * g, 1e-9), wd);
        feed_give(&f, k);
        if (!isfinite(l)) die("the loss is not finite", "");
        sum += l, ns++;
        if ((st + 1) % 50 == 0 || st + 1 == steps)
            printf("cropread: step %d loss %.4f  %.3f s a step, waiting for data %.3f s\n", st + 1, sum / ns, (ink_now() - t0) / ns, wait / ns), sum = wait = 0, ns = 0, t0 = ink_now();
        if ((st + 1) % every == 0 || st + 1 == steps) {
            char path[1024], tag[64];
            snprintf(path, sizeof path, "%s/step-%05d.safetensors", argv[4], st + 1), snprintf(tag, sizeof tag, "step %d", st + 1);
            if (nt_save_safetensors(path)) die("cannot write ", path);
            if (nval) validate(m, T, B, nval, tag);
            t0 = ink_now();
        }
    }
    feed_close(&f, t);
    ink_model_free(m);
    return 0;
}
