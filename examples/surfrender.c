/* surfrender: a surface volume from a tifxyz segment over a zarr scan (ink inference input for inksdk run --vol), and 8-bit PNGs
   of the maps. No flattening: the output grid is the mesh's own grid, upsampled to one pixel a voxel.

     build/examples/surfrender render ZARR SEGDIR OUTDIR [--half N] [--res R] [--uv F] [--shift S] [--rows A B] [--geom] [--map A B] [--toward SEGDIR2 [--away]] [--threads N]
       SEGDIR: x.tif y.tif z.tif (float32, absolute L0 x y z, -1 = no vertex; strip TIFF, raw or deflate) and meta.json's scale
       (vertex spacing 1 / scale voxels: [0.25, 0.25] = every 4 voxels). Each output pixel is a point of the mesh, bilinear
       inside the cells whose 4 vertices exist; its normal the bilinear mix of the vertex normals (central differences, cross
       product of the column and row tangents). Layer k (0 .. 2N) samples the scan trilinearly at point + (k - N) * normal.
       --toward: the normals' sign chosen to point toward that segment's mesh (--away: away from it); otherwise as the cross
       product gives it. --res R: R voxels a pixel and a layer (default 1; 4.8 um on an 8.139 um scan: 0.5898).
       --uv FILE: render on a chart instead of the mesh grid: float32 [2][mesh h][mesh w], each vertex's u (column) and v (row)
       in output pixels (-1: none), the cells split top right - bottom left; pixel (i, j)'s centre is (j + 0.5, i + 0.5).
       --rows A B: only output rows A .. B - 1 (a band; the output's row 0 is row A). --geom: also OUTDIR/pos.f32 and
       OUTDIR/nrm.f32, [H][W][3] (x y z) each pixel's point and unit normal (0 off the surface).
       --shift S: every layer S voxels further along the normal (the surface volume centred off the mesh).
       --map A B: each sample v becomes A v + B, clamped to 1..255 (0, no scan, stays 0): a model's intensity domain.
       Writes OUTDIR/vol.u8 [2N+1][H][W], OUTDIR/mask.u8 [H][W] (255 on the surface), OUTDIR/surface.png (the mean of the 5
       central layers, 8-bit: a presentation image) and prints
       "surfrender: D H W ..." with the share of surface pixels whose centre sample reads 0 (masked or outside the scan).
     build/examples/surfrender png MAP.f32 MASK.u8 H W OUT.png [--down F]
       a [H][W] map in [0, 1] as 8-bit grayscale (0 off the mask); --down F: block-averaged by F (a preview). */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zlib.h>
#include "nt.h"
#include "nt_data.h"

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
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

/* ---- a float32 strip TIFF (little endian, one sample, no predictor; raw or deflate) ---- */
static uint32_t rd16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
static uint32_t rd32(const uint8_t *p) { return rd16(p) | rd16(p + 2) << 16; }
static float *tiff_f32(const char *path, int64_t *h, int64_t *w)
{
    int64_t n = 0;
    uint8_t *b = readall(path, &n);
    if (!b || n < 8 || b[0] != 'I' || b[1] != 'I' || rd16(b + 2) != 42) { fprintf(stderr, "surfrender: %s: not a little-endian TIFF\n", path); return nullptr; }
    const uint8_t *ifd = b + rd32(b + 4);
    const uint32_t ne = rd16(ifd);
    uint32_t W = 0, H = 0, bps = 0, comp = 1, spp = 1, rps = 0, fmt = 1, pred = 1, nso = 0, nsc = 0, so = 0, sc = 0, sot = 0, sct = 0;
    for (uint32_t i = 0; i < ne; i++) {
        const uint8_t *e = ifd + 2 + 12 * i;
        const uint32_t tag = rd16(e), typ = rd16(e + 2), cnt = rd32(e + 4), v = typ == 3 ? rd16(e + 8) : rd32(e + 8);
        switch (tag) {
        case 256: W = v; break;
        case 257: H = v; break;
        case 258: bps = v; break;
        case 259: comp = v; break;
        case 277: spp = v; break;
        case 278: rps = v; break;
        case 317: pred = v; break;
        case 339: fmt = v; break;
        case 273: nso = cnt, so = rd32(e + 8), sot = typ; break;
        case 279: nsc = cnt, sc = rd32(e + 8), sct = typ; break;
        case 322: fprintf(stderr, "surfrender: %s: tiled TIFF not supported\n", path); return nullptr;
        }
    }
    if (bps != 32 || fmt != 3 || spp != 1 || pred != 1 || (comp != 1 && comp != 8 && comp != 32946) || !nso || nso != nsc) {
        fprintf(stderr, "surfrender: %s: unsupported TIFF (bps %u fmt %u spp %u predictor %u compression %u)\n", path, bps, fmt, spp, pred, comp);
        return nullptr;
    }
    if (!rps || rps > H) rps = H;
    float *out = malloc(sizeof(float) * (size_t)W * H);
    for (uint32_t s = 0; s < nso; s++) {
        /* one strip: its offset and byte count inline when single, else in the arrays they point to */
        const uint32_t off = nso == 1 ? so : (sot == 3 ? rd16(b + so + 2 * s) : rd32(b + so + 4 * s));
        const uint32_t len = nsc == 1 ? sc : (sct == 3 ? rd16(b + sc + 2 * s) : rd32(b + sc + 4 * s));
        const uint32_t r0 = s * rps, rows = r0 + rps > H ? H - r0 : rps;
        const size_t want = (size_t)rows * W * 4;
        uint8_t *dst = (uint8_t *)(out + (size_t)r0 * W);
        if (off + (int64_t)len > n) { fprintf(stderr, "surfrender: %s: strip %u past the end\n", path, s); return nullptr; }
        if (comp == 1) {
            if (len < want) { fprintf(stderr, "surfrender: %s: short strip\n", path); return nullptr; }
            memcpy(dst, b + off, want);
        } else {
            uLongf got = want;
            if (uncompress(dst, &got, b + off, len) != Z_OK || got != want) { fprintf(stderr, "surfrender: %s: strip %u inflate failed\n", path, s); return nullptr; }
        }
    }
    free(b);
    *h = H, *w = W;
    return out;
}

/* ---- the mesh ---- */
typedef struct { float x, y, z; } v3;
static v3 sub(v3 a, v3 b) { return (v3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static v3 cross(v3 a, v3 b) { return (v3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static float dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static v3 unit(v3 a)
{
    const float l = sqrtf(dot(a, a));
    return l > 0 ? (v3){a.x / l, a.y / l, a.z / l} : (v3){0, 0, 0};
}

typedef struct {
    int64_t h, w;
    v3 *p, *n;   /* [h][w] position (x < 0: none) and unit normal */
} mesh;
static int ok(const mesh *m, int64_t r, int64_t c) { return r >= 0 && c >= 0 && r < m->h && c < m->w && m->p[r * m->w + c].x >= 0; }

static int mesh_load(const char *dir, mesh *m)
{
    char path[1024];
    float *a[3];
    int64_t h = 0, w = 0;
    for (int k = 0; k < 3; k++) {
        int64_t hh = 0, ww = 0;
        snprintf(path, sizeof path, "%s/%c.tif", dir, "xyz"[k]);
        if (!(a[k] = tiff_f32(path, &hh, &ww))) return -1;
        if (k && (hh != h || ww != w)) { fprintf(stderr, "surfrender: %s: x y z shapes differ\n", dir); return -1; }
        h = hh, w = ww;
    }
    m->h = h, m->w = w;
    m->p = malloc(sizeof(v3) * (size_t)(h * w)), m->n = malloc(sizeof(v3) * (size_t)(h * w));
    for (int64_t i = 0; i < h * w; i++) {
        const int none = a[0][i] < 0 || a[1][i] < 0 || a[2][i] < 0 || !(a[0][i] == a[0][i]);
        m->p[i] = none ? (v3){-1, -1, -1} : (v3){a[0][i], a[1][i], a[2][i]};
    }
    for (int k = 0; k < 3; k++) free(a[k]);
    for (int64_t r = 0; r < h; r++)
        for (int64_t c = 0; c < w; c++) {
            v3 nn = {0, 0, 0};
            if (ok(m, r, c)) {
                const int64_t c0 = ok(m, r, c - 1) ? c - 1 : c, c1 = ok(m, r, c + 1) ? c + 1 : c;
                const int64_t r0 = ok(m, r - 1, c) ? r - 1 : r, r1 = ok(m, r + 1, c) ? r + 1 : r;
                if (c0 != c1 && r0 != r1) nn = unit(cross(sub(m->p[r * w + c1], m->p[r * w + c0]), sub(m->p[r1 * w + c], m->p[r0 * w + c])));
            }
            m->n[r * w + c] = nn;
        }
    return 0;
}

/* +1 if the normals point toward mesh o on the whole (nearest vertex of a subsample), else -1 */
static int mesh_side(const mesh *m, const mesh *o)
{
    int64_t no = 0;
    v3 *q = malloc(sizeof(v3) * (size_t)(o->h * o->w / 9 + o->w + o->h + 1));
    for (int64_t r = 0; r < o->h; r += 3)
        for (int64_t c = 0; c < o->w; c += 3)
            if (ok(o, r, c)) q[no++] = o->p[r * o->w + c];
    double s = 0;
    int64_t used = 0;
    const int64_t step = m->h * m->w / 2000 + 1;
    for (int64_t i = 0; i < m->h * m->w && no; i += step) {
        if (m->p[i].x < 0 || dot(m->n[i], m->n[i]) == 0) continue;
        float best = 1e30f;
        v3 bq = {0, 0, 0};
        for (int64_t j = 0; j < no; j++) {
            const v3 d = sub(q[j], m->p[i]);
            const float dd = dot(d, d);
            if (dd < best) best = dd, bq = d;
        }
        if (best < 200.0f * 200.0f) s += dot(bq, m->n[i]) > 0 ? 1 : -1, used++;
    }
    free(q);
    printf("surfrender: side: %lld of %lld samples toward the other mesh\n", (long long)((used + (int64_t)s) / 2), (long long)used);
    return s >= 0 ? 1 : -1;
}

/* ---- rendering ---- */
typedef struct {
    const mesh *m;
    nt_arr *a;
    int64_t half, H, W, D;
    double f;      /* mesh cells a pixel: res / step */
    int64_t row0;   /* --rows: output row 0 is this row of the full grid */
    float sign, res, ga, gb, shift;   /* shift: voxels added to every layer's offset along the normal */   /* ga, gb: the intensity map v -> ga v + gb (clamped to 0..255; 0 stays 0) */
    uint8_t *vol, *mask;
    int32_t *tri;   /* --uv: each pixel's mesh vertices (3, -1: none) and barycentric weights of the first two */
    float *bw;
    int64_t next, nband, surf, zero;
    pthread_mutex_t mu;
} job;
enum { TILE = 128 };

/* point and normal of output pixel (i, j); 0 off the mesh */
static int pix(const job *J, int64_t i, int64_t j, v3 *p, v3 *n)
{
    const mesh *m = J->m;
    i += J->row0;
    if (J->tri) {   /* a chart: the triangle under the pixel */
        const int64_t q = i * J->W + j;   /* (the chart's table covers the full grid: W the same) */
        const int32_t a = J->tri[3 * q], b = J->tri[3 * q + 1], c = J->tri[3 * q + 2];
        if (a < 0) return 0;
        const float wa = J->bw[2 * q], wb = J->bw[2 * q + 1], wc = 1 - wa - wb;
        const v3 *P = m->p, *N = m->n;
        *p = (v3){wa * P[a].x + wb * P[b].x + wc * P[c].x, wa * P[a].y + wb * P[b].y + wc * P[c].y, wa * P[a].z + wb * P[b].z + wc * P[c].z};
        *n = unit((v3){wa * N[a].x + wb * N[b].x + wc * N[c].x, wa * N[a].y + wb * N[b].y + wc * N[c].y, wa * N[a].z + wb * N[b].z + wc * N[c].z});
        if (dot(*n, *n) == 0) return 0;
        n->x *= J->sign, n->y *= J->sign, n->z *= J->sign;
        return 1;
    }
    const double u = (double)i * J->f, v = (double)j * J->f;
    const int64_t r = (int64_t)floor(u + 1e-9), c = (int64_t)floor(v + 1e-9);
    const float fr = u - (double)r < 1e-6 ? 0.0f : (float)(u - (double)r), fc = v - (double)c < 1e-6 ? 0.0f : (float)(v - (double)c);
    const int64_t r1 = fr > 0 ? r + 1 : r, c1 = fc > 0 ? c + 1 : c;
    if (!ok(m, r, c) || !ok(m, r1, c) || !ok(m, r, c1) || !ok(m, r1, c1)) return 0;
    const float w00 = (1 - fr) * (1 - fc), w01 = (1 - fr) * fc, w10 = fr * (1 - fc), w11 = fr * fc;
    const v3 *P = m->p, *N = m->n;
    const int64_t a = r * m->w + c, b = r * m->w + c1, d = r1 * m->w + c, e = r1 * m->w + c1;
    *p = (v3){w00 * P[a].x + w01 * P[b].x + w10 * P[d].x + w11 * P[e].x, w00 * P[a].y + w01 * P[b].y + w10 * P[d].y + w11 * P[e].y,
              w00 * P[a].z + w01 * P[b].z + w10 * P[d].z + w11 * P[e].z};
    *n = unit((v3){w00 * N[a].x + w01 * N[b].x + w10 * N[d].x + w11 * N[e].x, w00 * N[a].y + w01 * N[b].y + w10 * N[d].y + w11 * N[e].y,
                   w00 * N[a].z + w01 * N[b].z + w10 * N[d].z + w11 * N[e].z});
    if (dot(*n, *n) == 0) return 0;
    n->x *= J->sign, n->y *= J->sign, n->z *= J->sign;
    return 1;
}

/* render pixels [i0, i0 + th) x [j0, j0 + tw): one crop of the scan around all their samples (split while it is too large) */
static void tile(job *J, int64_t i0, int64_t j0, int64_t th, int64_t tw, uint8_t *crop, int64_t cap, int64_t *surf, int64_t *zero)
{
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    int any = 0;
    for (int64_t i = i0; i < i0 + th; i++)
        for (int64_t j = j0; j < j0 + tw; j++) {
            v3 p, n;
            if (!pix(J, i, j, &p, &n)) continue;
            any = 1;
            const float h = (float)J->half * J->res + fabsf(J->shift);
            const float q[2][3] = {{p.x - h * n.x, p.y - h * n.y, p.z - h * n.z}, {p.x + h * n.x, p.y + h * n.y, p.z + h * n.z}};
            for (int s = 0; s < 2; s++)
                for (int k = 0; k < 3; k++) lo[k] = fminf(lo[k], q[s][k]), hi[k] = fmaxf(hi[k], q[s][k]);
        }
    if (!any) return;
    /* crop box in z y x */
    const int64_t z0 = (int64_t)floorf(lo[2]) - 1, y0 = (int64_t)floorf(lo[1]) - 1, x0 = (int64_t)floorf(lo[0]) - 1;
    const int64_t d = (int64_t)ceilf(hi[2]) + 2 - z0, h = (int64_t)ceilf(hi[1]) + 2 - y0, w = (int64_t)ceilf(hi[0]) + 2 - x0;
    if (d * h * w > cap && (th > 8 || tw > 8)) {
        const int64_t a = th / 2, b = tw / 2;
        tile(J, i0, j0, a, b, crop, cap, surf, zero), tile(J, i0, j0 + b, a, tw - b, crop, cap, surf, zero);
        tile(J, i0 + a, j0, th - a, b, crop, cap, surf, zero), tile(J, i0 + a, j0 + b, th - a, tw - b, crop, cap, surf, zero);
        return;
    }
    if (d * h * w > cap) { fprintf(stderr, "surfrender: a %lld x %lld x %lld crop at pixel %lld %lld: skipped\n", (long long)d, (long long)h, (long long)w, (long long)i0, (long long)j0); return; }
    const int64_t box[6] = {z0, y0, x0, d, h, w};
    if (nt_arr_read(J->a, box, NT_D_U8, crop)) { fprintf(stderr, "surfrender: read failed: %s\n", nt_data_error()); exit(1); }
    const int64_t HW = J->H * J->W;
    for (int64_t i = i0; i < i0 + th; i++)
        for (int64_t j = j0; j < j0 + tw; j++) {
            v3 p, n;
            if (!pix(J, i, j, &p, &n)) continue;
            J->mask[i * J->W + j] = 255, (*surf)++;
            for (int64_t k = 0; k < J->D; k++) {
                const float t = (float)(k - J->half) * J->res + J->shift;
                const float fx = p.x + t * n.x - (float)x0, fy = p.y + t * n.y - (float)y0, fz = p.z + t * n.z - (float)z0;
                const int64_t ix = (int64_t)floorf(fx), iy = (int64_t)floorf(fy), iz = (int64_t)floorf(fz);
                const float ax = fx - (float)ix, ay = fy - (float)iy, az = fz - (float)iz;
                const uint8_t *c = crop + (iz * h + iy) * w + ix;
                const float v = (1 - az) * ((1 - ay) * ((1 - ax) * c[0] + ax * c[1]) + ay * ((1 - ax) * c[w] + ax * c[w + 1])) +
                                az * ((1 - ay) * ((1 - ax) * c[h * w] + ax * c[h * w + 1]) + ay * ((1 - ax) * c[h * w + w] + ax * c[h * w + w + 1]));
                J->vol[k * HW + i * J->W + j] = v == 0 ? 0 : (uint8_t)fminf(255.0f, fmaxf(1.0f, J->ga * v + J->gb + 0.5f));
                if (k == J->half && v == 0) (*zero)++;
            }
        }
}

static void *worker(void *arg)
{
    job *J = arg;
    const int64_t cap = 48ll << 20;
    uint8_t *crop = malloc((size_t)cap);
    const int64_t tj = (J->W + TILE - 1) / TILE;
    int64_t surf = 0, zero = 0;
    for (;;) {
        pthread_mutex_lock(&J->mu);
        const int64_t t = J->next++;
        pthread_mutex_unlock(&J->mu);
        if (t >= J->nband) break;
        const int64_t i0 = t / tj * TILE, j0 = t % tj * TILE;
        tile(J, i0, j0, i0 + TILE > J->H ? J->H - i0 : TILE, j0 + TILE > J->W ? J->W - j0 : TILE, crop, cap, &surf, &zero);
    }
    pthread_mutex_lock(&J->mu);
    J->surf += surf, J->zero += zero;
    pthread_mutex_unlock(&J->mu);
    free(crop);
    return nullptr;
}

/* --uv: the mesh's triangles (each cell split top right - bottom left) rasterised in the chart: pixel (i, j)'s centre is
   chart point (j + 0.5, i + 0.5); J->tri, J->bw, J->H, J->W set; 0 or -1 */
static int raster(job *J, const float *uv)
{
    const mesh *m = J->m;
    const int64_t n = m->h * m->w;
    float mu = 0, mv = 0;
    for (int64_t k = 0; k < n; k++)
        if (m->p[k].x >= 0 && uv[k] >= 0 && uv[n + k] >= 0) mu = fmaxf(mu, uv[k]), mv = fmaxf(mv, uv[n + k]);
    J->W = (int64_t)ceilf(mu) + 2, J->H = (int64_t)ceilf(mv) + 2;
    J->tri = malloc(sizeof(int32_t) * 3 * (size_t)(J->H * J->W)), J->bw = calloc((size_t)(2 * J->H * J->W), sizeof(float));
    if (!J->tri || !J->bw) return -1;
    memset(J->tri, 0xff, sizeof(int32_t) * 3 * (size_t)(J->H * J->W));
    for (int64_t r = 0; r + 1 < m->h; r++)
        for (int64_t c = 0; c + 1 < m->w; c++) {
            const int64_t tl = r * m->w + c, tr = tl + 1, bl = tl + m->w, br = bl + 1;
            const int64_t T[2][3] = {{tl, bl, tr}, {tr, bl, br}};
            for (int t = 0; t < 2; t++) {
                const int64_t a = T[t][0], b = T[t][1], d = T[t][2];
                if (m->p[a].x < 0 || m->p[b].x < 0 || m->p[d].x < 0 || uv[a] < 0 || uv[b] < 0 || uv[d] < 0 || uv[n + a] < 0 || uv[n + b] < 0 || uv[n + d] < 0) continue;
                const double ax = uv[a], ay = uv[n + a], bx = uv[b], by = uv[n + b], dx = uv[d], dy = uv[n + d];
                const double den = (by - dy) * (ax - dx) + (dx - bx) * (ay - dy);
                if (fabs(den) < 1e-12) continue;
                const int64_t j0 = (int64_t)floor(fmin(ax, fmin(bx, dx)) - 0.5), j1 = (int64_t)ceil(fmax(ax, fmax(bx, dx)) - 0.5);
                const int64_t i0 = (int64_t)floor(fmin(ay, fmin(by, dy)) - 0.5), i1 = (int64_t)ceil(fmax(ay, fmax(by, dy)) - 0.5);
                for (int64_t i = i0 < 0 ? 0 : i0; i <= i1 && i < J->H; i++)
                    for (int64_t j = j0 < 0 ? 0 : j0; j <= j1 && j < J->W; j++) {
                        const double px = (double)j + 0.5, py = (double)i + 0.5;
                        const double wa = ((by - dy) * (px - dx) + (dx - bx) * (py - dy)) / den, wb = ((dy - ay) * (px - dx) + (ax - dx) * (py - dy)) / den;
                        if (wa < -1e-6 || wb < -1e-6 || wa + wb > 1 + 1e-6) continue;
                        const int64_t q = i * J->W + j;
                        J->tri[3 * q] = (int32_t)a, J->tri[3 * q + 1] = (int32_t)b, J->tri[3 * q + 2] = (int32_t)d;
                        J->bw[2 * q] = (float)wa, J->bw[2 * q + 1] = (float)wb;
                    }
            }
        }
    return 0;
}

static int png_gray(const char *path, const uint8_t *img, int64_t h, int64_t w);
static double meta_scale(const char *dir)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/meta.json", dir);
    int64_t n = 0;
    char *s = readall(path, &n);
    if (!s) return 0.25;
    s[n] = 0;
    const char *p = strstr(s, "\"scale\"");
    double v = 0.25;
    if (p && (p = strchr(p, '['))) v = atof(p + 1);
    free(s);
    return v > 0 ? v : 0.25;
}

static int render(int argc, char **argv)
{
    if (argc < 5) return 2;
    const char *zarr = argv[2], *seg = argv[3], *out = argv[4], *toward = nullptr, *uvf = nullptr;
    int64_t half = 16;
    int away = 0, threads = 0;
    double res = 1, ga = 1, gb = 0, shift = 0;
    int64_t row0 = 0, row1 = 0;
    int geom = 0;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--half") && i + 1 < argc) half = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--toward") && i + 1 < argc) toward = argv[++i];
        else if (!strcmp(argv[i], "--away")) away = 1;
        else if (!strcmp(argv[i], "--res") && i + 1 < argc) res = atof(argv[++i]);
        else if (!strcmp(argv[i], "--uv") && i + 1 < argc) uvf = argv[++i];
        else if (!strcmp(argv[i], "--shift") && i + 1 < argc) shift = atof(argv[++i]);
        else if (!strcmp(argv[i], "--rows") && i + 2 < argc) row0 = atoll(argv[++i]), row1 = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--geom")) geom = 1;
        else if (!strcmp(argv[i], "--map") && i + 2 < argc) ga = atof(argv[++i]), gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else { fprintf(stderr, "surfrender: unknown option %s\n", argv[i]); return 2; }
    }
    const double t0 = now_s();
    mesh m, o;
    if (mesh_load(seg, &m)) return 1;
    float sign = 1;
    if (toward) {
        if (mesh_load(toward, &o)) return 1;
        sign = (float)(mesh_side(&m, &o) * (away ? -1 : 1));
    }
    nt_arr *a = nt_arr_open(zarr);
    if (!a) { fprintf(stderr, "surfrender: cannot open %s: %s\n", zarr, nt_data_error()); return 1; }
    nt_arr_cache(a, 4096ll << 20);
    const int64_t S = (int64_t)llround(1.0 / meta_scale(seg));
    const double fc = res / (double)S;
    job J = {.m = &m, .a = a, .f = fc, .res = (float)res, .half = half, .H = (int64_t)floor((double)(m.h - 1) / fc + 1e-6) + 1,
             .W = (int64_t)floor((double)(m.w - 1) / fc + 1e-6) + 1, .D = 2 * half + 1, .sign = sign, .ga = (float)ga, .gb = (float)gb, .shift = (float)shift};
    if (uvf) {
        int64_t len = 0;
        float *uv = readall(uvf, &len);
        if (!uv || len != (int64_t)(8 * m.h * m.w)) { fprintf(stderr, "surfrender: %s is not float32 [2][%lld][%lld]\n", uvf, (long long)m.h, (long long)m.w); return 1; }
        if (res != 1) fprintf(stderr, "surfrender: --uv: the chart's units are the pixels (--res sets the layer spacing only)\n");
        if (raster(&J, uv)) return 1;
        free(uv);
    }
    if (row1 > row0) {
        if (row0 < 0 || row1 > J.H) { fprintf(stderr, "surfrender: --rows %lld %lld outside 0 .. %lld\n", (long long)row0, (long long)row1, (long long)J.H); return 1; }
        J.row0 = row0, J.H = row1 - row0;
    }
    J.vol = calloc((size_t)(J.D * J.H * J.W), 1), J.mask = calloc((size_t)(J.H * J.W), 1);
    J.nband = ((J.H + TILE - 1) / TILE) * ((J.W + TILE - 1) / TILE);
    pthread_mutex_init(&J.mu, nullptr);
    if (threads <= 0) threads = 16;
    pthread_t th[64];
    if (threads > 64) threads = 64;
    for (int i = 0; i < threads; i++) pthread_create(&th[i], nullptr, worker, &J);
    for (int i = 0; i < threads; i++) pthread_join(th[i], nullptr);
    char path[1024];
    snprintf(path, sizeof path, "%s/vol.u8", out);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(J.vol, 1, (size_t)(J.D * J.H * J.W), f) != (size_t)(J.D * J.H * J.W)) { fprintf(stderr, "surfrender: cannot write %s\n", path); return 1; }
    fclose(f);
    {   /* the CT on the surface: the mean of the 5 central layers */
        uint8_t *sf = malloc((size_t)(J.H * J.W));
        const int64_t HW = J.H * J.W, k0 = half >= 2 ? half - 2 : 0, k1 = half + 2 < J.D ? half + 2 : J.D - 1;
        for (int64_t i = 0; i < HW; i++) {
            int t = 0;
            for (int64_t k = k0; k <= k1; k++) t += J.vol[k * HW + i];
            sf[i] = (uint8_t)(t / (int)(k1 - k0 + 1));
        }
        snprintf(path, sizeof path, "%s/surface.png", out);
        if (png_gray(path, sf, J.H, J.W)) { fprintf(stderr, "surfrender: cannot write %s\n", path); return 1; }
        free(sf);
    }
    if (geom) {
        float *g = calloc((size_t)(6 * J.H * J.W), sizeof(float));
        for (int64_t i = 0; i < J.H; i++)
            for (int64_t j = 0; j < J.W; j++) {
                v3 p, n;
                if (!pix(&J, i, j, &p, &n)) continue;
                float *a = g + 3 * (i * J.W + j), *b = g + 3 * (J.H * J.W + i * J.W + j);
                a[0] = p.x, a[1] = p.y, a[2] = p.z, b[0] = n.x, b[1] = n.y, b[2] = n.z;
            }
        snprintf(path, sizeof path, "%s/pos.f32", out);
        FILE *gf = fopen(path, "wb");
        if (!gf || fwrite(g, sizeof(float), (size_t)(3 * J.H * J.W), gf) != (size_t)(3 * J.H * J.W)) return 1;
        fclose(gf);
        snprintf(path, sizeof path, "%s/nrm.f32", out);
        gf = fopen(path, "wb");
        if (!gf || fwrite(g + 3 * J.H * J.W, sizeof(float), (size_t)(3 * J.H * J.W), gf) != (size_t)(3 * J.H * J.W)) return 1;
        fclose(gf);
        free(g);
    }
    snprintf(path, sizeof path, "%s/mask.u8", out);
    f = fopen(path, "wb");
    if (!f || fwrite(J.mask, 1, (size_t)(J.H * J.W), f) != (size_t)(J.H * J.W)) { fprintf(stderr, "surfrender: cannot write %s\n", path); return 1; }
    fclose(f);
    printf("surfrender: %lld %lld %lld  mesh %lld x %lld step %lld res %.4g, sign %+.0f, %lld surface px, %.4f of them 0 at the centre, %.1f s\n",
           (long long)J.D, (long long)J.H, (long long)J.W, (long long)m.h, (long long)m.w, (long long)S, res, sign, (long long)J.surf,
           J.surf ? (double)J.zero / (double)J.surf : 0.0, now_s() - t0);
    nt_arr_close(a);
    return 0;
}

/* ---- 8-bit grayscale PNG ---- */
static void be32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 24), p[1] = (uint8_t)(v >> 16), p[2] = (uint8_t)(v >> 8), p[3] = (uint8_t)v; }
static void chunk(FILE *f, const char *type, const uint8_t *data, uint32_t n)
{
    uint8_t h[8];
    be32(h, n), memcpy(h + 4, type, 4);
    fwrite(h, 1, 8, f);
    if (n) fwrite(data, 1, n, f);
    uLong c = crc32(0, (const Bytef *)type, 4);
    if (n) c = crc32(c, data, n);
    be32(h, (uint32_t)c);
    fwrite(h, 1, 4, f);
}
static int png_gray(const char *path, const uint8_t *img, int64_t h, int64_t w)
{
    const size_t raw = (size_t)h * (size_t)(w + 1);
    uint8_t *r = malloc(raw);
    for (int64_t i = 0; i < h; i++) r[i * (w + 1)] = 0, memcpy(r + i * (w + 1) + 1, img + i * w, (size_t)w);
    uLongf zn = compressBound(raw);
    uint8_t *z = malloc(zn);
    if (compress2(z, &zn, r, raw, 6) != Z_OK) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
    uint8_t ih[13];
    be32(ih, (uint32_t)w), be32(ih + 4, (uint32_t)h), ih[8] = 8, ih[9] = 0, ih[10] = ih[11] = ih[12] = 0;
    chunk(f, "IHDR", ih, 13), chunk(f, "IDAT", z, (uint32_t)zn), chunk(f, "IEND", nullptr, 0);
    fclose(f);
    free(r), free(z);
    return 0;
}

static int png(int argc, char **argv)
{
    if (argc < 7) return 2;
    const int64_t H = atoll(argv[4]), W = atoll(argv[5]);
    int64_t F = 1, lm = 0, lk = 0;
    for (int i = 7; i < argc; i++)
        if (!strcmp(argv[i], "--down") && i + 1 < argc) F = atoll(argv[++i]);
    float *m = readall(argv[2], &lm);
    uint8_t *k = readall(argv[3], &lk);
    if (!m || !k || lm != 4 * H * W || lk != H * W) { fprintf(stderr, "surfrender: png: %s / %s are not [%lld][%lld]\n", argv[2], argv[3], (long long)H, (long long)W); return 1; }
    if (F < 1) F = 1;
    const int64_t h = H / F, w = W / F;
    uint8_t *img = malloc((size_t)(h * w));
    for (int64_t i = 0; i < h; i++)
        for (int64_t j = 0; j < w; j++) {
            double s = 0;
            for (int64_t a = 0; a < F; a++)
                for (int64_t b = 0; b < F; b++) {
                    const int64_t o = (i * F + a) * W + j * F + b;
                    s += k[o] ? fmin(1.0, fmax(0.0, m[o])) : 0.0;
                }
            img[i * w + j] = (uint8_t)lround(255.0 * s / (double)(F * F));
        }
    return png_gray(argv[6], img, h, w) ? 1 : 0;
}

int main(int argc, char **argv)
{
    int r = 2;
    if (argc >= 2 && !strcmp(argv[1], "render")) r = render(argc, argv);
    else if (argc >= 2 && !strcmp(argv[1], "png")) r = png(argc, argv);
    if (r == 2)
        fprintf(stderr, "usage: surfrender render ZARR SEGDIR OUTDIR [--half N] [--res R] [--uv F] [--shift S] [--rows A B] [--geom] [--map A B] [--toward SEGDIR2 [--away]] [--threads N]\n"
                        "       surfrender png MAP.f32 MASK.u8 H W OUT.png [--down F]\n");
    return r;
}
