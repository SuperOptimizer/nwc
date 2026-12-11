/* nt_wds: JointAtlasDataset's cubes and targets (include/nt_wds.h), ported from villa 514d256b8 atlas_winding/dataset.py
   (_draw_surface_in_box, _merge_physical_sheets, _build_crop_targets), atlas_surface/dataset.py (_extract_canonical_sheets,
   JointAtlasDataset.__getitem__) and atlas_surface/geometry.py (canonical_normal_np, canonical_frame_np,
   resample_tifxyz_to_canonical_grid). Floats are computed as numpy does (float32 where it is, the same order: the val split is
   compared bit for bit), so no fast math here. */
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#include "nt_data.h"
#include "nt_wds.h"

enum { MARGIN = 8, SUB = 4 };
static const float JUMP = 6.0f;
static const double HALF = 3.0, SHELL = 4.5, LATERAL = 1.2, NEAR_NORMAL = 2.5;

void nt_wds_cfg_default(nt_wds_cfg *c)
{
    *c = (nt_wds_cfg){.side = 192, .grid = 49, .max_wsheets = 10, .pts_per_sheet = 64, .max_ssheets = 7, .min_valid_verts = 60, .upsample = 0,
                      .spacing = 5.0, .anchor_jitter_vx = 1.5, .normal_jitter_deg = 8.0, .anchor_center_frac = 0.75};
}

/* ---- the train split's randomness (villa's numpy default_rng is unseeded there: any good generator) ---- */
typedef struct { uint64_t s[4]; } rng_t;
static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t rnext(rng_t *r)
{
    const uint64_t res = rotl(r->s[1] * 5, 7) * 9, t = r->s[1] << 17;
    r->s[2] ^= r->s[0], r->s[3] ^= r->s[1], r->s[1] ^= r->s[2], r->s[0] ^= r->s[3], r->s[2] ^= t, r->s[3] = rotl(r->s[3], 45);
    return res;
}
static void rseed(rng_t *r, uint64_t seed)
{
    for (int i = 0; i < 4; i++) {
        uint64_t z = (seed += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull, z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        r->s[i] = z ^ (z >> 31);
    }
}
static double runif(rng_t *r) { return (double)(rnext(r) >> 11) * 0x1.0p-53; }
static int64_t rint_(rng_t *r, int64_t lo, int64_t hi) { return lo + (int64_t)(runif(r) * (double)(hi - lo)); }   /* [lo, hi) */
static double rnorm(rng_t *r)
{
    double u = runif(r);
    while (u <= 0) u = runif(r);
    return sqrt(-2 * log(u)) * cos(2 * M_PI * runif(r));
}

/* ---- small vector helpers in numpy's orders ---- */
static float norm3f(const float *v) { return sqrtf((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]); }   /* float32, axis=-1 */
static double norm3d(const double *v)   /* a 1-D float64 norm: numpy's dot, an fma chain */
{
    double d = v[0] * v[0];
    d = fma(v[1], v[1], d);
    return sqrt(fma(v[2], v[2], d));
}
static void cross3d(const double *a, const double *b, double *o) { o[0] = a[1] * b[2] - a[2] * b[1], o[1] = a[2] * b[0] - a[0] * b[2], o[2] = a[0] * b[1] - a[1] * b[0]; }

/* canonical_normal_np: float32 out */
static void canonical_normal(const double *nz, float *o)
{
    const double nn = norm3d(nz);
    if (nn < 1e-8) { o[0] = 0, o[1] = 0, o[2] = 1; return; }
    double n[3] = {nz[0] / nn, nz[1] / nn, nz[2] / nn};
    int idx = 0;
    for (int a = 1; a < 3; a++)
        if (fabs(n[a]) > fabs(n[idx])) idx = a;
    if (n[idx] < 0) n[0] = -n[0], n[1] = -n[1], n[2] = -n[2];
    for (int a = 0; a < 3; a++) o[a] = (float)n[a];
}
static void canonical_frame(const double *nz, float *fr)   /* rows t_u, t_v, n */
{
    float nf[3];
    canonical_normal(nz, nf);
    const double n[3] = {nf[0], nf[1], nf[2]};
    const double ref[3] = {fabs(n[0]) < 0.85 ? 1.0 : 0.0, fabs(n[0]) < 0.85 ? 0.0 : 1.0, 0.0};
    const double dt = fma(ref[2], n[2], fma(ref[1], n[1], ref[0] * n[0]));
    double tv[3], tu[3];
    for (int a = 0; a < 3; a++) tv[a] = ref[a] - dt * n[a];
    double l = norm3d(tv);
    l = l > 1e-8 ? l : 1e-8;
    for (int a = 0; a < 3; a++) tv[a] /= l;
    cross3d(tv, n, tu);
    l = norm3d(tu);
    l = l > 1e-8 ? l : 1e-8;
    for (int a = 0; a < 3; a++) tu[a] /= l;
    for (int a = 0; a < 3; a++) fr[a] = (float)tu[a], fr[3 + a] = (float)tv[a], fr[6 + a] = nf[a];
}

/* ---- scipy's Euclidean feature transform (ni_morphology.c _ComputeFT / _VoronoiFT): passes along z, then y, then x ---- */
static void voronoi_line(int32_t *ft, int64_t stride, int n, const int64_t *coor, int d, int64_t (*f)[3], int64_t *g)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 3; j++) f[i][j] = ft[3 * (i * stride) + j];
    int64_t l = -1;
    for (int i = 0; i < n; i++) {
        if (ft[3 * (i * stride)] < 0) continue;
        const double fd = (double)f[i][d];
        double wR = 0;
        for (int j = 0; j < 3; j++)
            if (j != d) { const double tw = (double)(f[i][j] - coor[j]); wR += tw * tw; }
        while (l >= 1) {
            const int64_t i1 = g[l], i2 = g[l - 1];
            const double f1 = (double)f[i1][d], a = f1 - (double)f[i2][d], b = fd - f1, c = a + b;
            double uR = 0, vR = 0;
            for (int j = 0; j < 3; j++)
                if (j != d) {
                    const double cc = (double)coor[j], tu = (double)f[i2][j] - cc, tv = (double)f[i1][j] - cc;
                    uR += tu * tu, vR += tv * tv;
                }
            if (c * vR - b * uR - a * wR - a * b * c <= 0.0) break;
            --l;
        }
        g[++l] = i;
    }
    const int64_t maxl = l;
    if (maxl < 0) return;
    l = 0;
    for (int i = 0; i < n; i++) {
        double d1 = 0;
        for (int j = 0; j < 3; j++) { const double t = (double)(j == d ? f[g[l]][j] - i : f[g[l]][j] - coor[j]); d1 += t * t; }
        while (l < maxl) {
            double d2 = 0;
            for (int j = 0; j < 3; j++) { const double t = (double)(j == d ? f[g[l + 1]][j] - i : f[g[l + 1]][j] - coor[j]); d2 += t * t; }
            if (d1 <= d2) break;
            d1 = d2, ++l;
        }
        for (int j = 0; j < 3; j++) ft[3 * (i * stride) + j] = (int32_t)f[g[l]][j];
    }
}
void nt_wds_feature_transform(const uint8_t *mask, int D, int H, int W, int32_t *ft)
{
    const int mx = D > H ? (D > W ? D : W) : (H > W ? H : W);
    int64_t (*f)[3] = malloc(sizeof *f * (size_t)mx), *g = malloc(sizeof(int64_t) * (size_t)mx);
    for (int64_t z = 0; z < D; z++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) {
                int32_t *p = ft + 3 * ((z * H + y) * W + x);
                if (mask[(z * H + y) * W + x]) p[0] = (int32_t)z, p[1] = (int32_t)y, p[2] = (int32_t)x;
                else p[0] = p[1] = p[2] = -1;
            }
    for (int64_t y = 0; y < H; y++)
        for (int64_t x = 0; x < W; x++) voronoi_line(ft + 3 * (y * W + x), (int64_t)H * W, D, (int64_t[]){0, y, x}, 0, f, g);
    for (int64_t z = 0; z < D; z++)
        for (int64_t x = 0; x < W; x++) voronoi_line(ft + 3 * (z * H * W + x), W, H, (int64_t[]){z, 0, x}, 1, f, g);
    for (int64_t z = 0; z < D; z++)
        for (int64_t y = 0; y < H; y++) voronoi_line(ft + 3 * ((z * H + y) * W), 1, W, (int64_t[]){z, y, 0}, 2, f, g);
    free(f), free(g);
}

/* exact squared distances (capped at cap) to the set voxels of occ within the box [b0, b1) of a D x H x W grid (Felzenszwalb's
   lower envelope per line, integers) */
static void sqdist_box(const uint8_t *occ, int D, int H, int W, const int *b0, const int *b1, int32_t cap, int32_t *out)
{
    const int n[3] = {b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]};
    const int64_t vol = (int64_t)n[0] * n[1] * n[2];
    const int32_t INF = 1 << 29;
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) out[((int64_t)z * n[1] + y) * n[2] + x] = occ[((int64_t)(z + b0[0]) * H + y + b0[1]) * W + x + b0[2]] ? 0 : INF;
    const int mx = n[0] > n[1] ? (n[0] > n[2] ? n[0] : n[2]) : (n[1] > n[2] ? n[1] : n[2]);
    int64_t *fv = malloc(sizeof(int64_t) * (size_t)mx), *v = malloc(sizeof(int64_t) * (size_t)mx);
    double *zb = malloc(sizeof(double) * (size_t)(mx + 1));
    const int64_t st[3] = {(int64_t)n[1] * n[2], n[2], 1};
    for (int ax = 0; ax < 3; ax++) {
        const int a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
        for (int64_t i = 0; i < n[a1]; i++)
            for (int64_t j = 0; j < n[a2]; j++) {
                int32_t *L = out + i * st[a1] + j * st[a2];
                const int len = n[ax];
                for (int q = 0; q < len; q++) fv[q] = L[q * st[ax]];
                int k = -1;
                for (int q = 0; q < len; q++) {
                    if (fv[q] >= INF) continue;
                    double s = 0;
                    while (k >= 0 && (s = ((double)(fv[q] + (int64_t)q * q) - (double)(fv[v[k]] + v[k] * v[k])) / (2.0 * (double)(q - v[k]))) <= zb[k]) k--;
                    k++, v[k] = q, zb[k] = k ? s : -1e30, zb[k + 1] = 1e30;
                }
                if (k < 0) continue;
                int kk = 0;
                for (int q = 0; q < len; q++) {
                    while (zb[kk + 1] < q) kk++;
                    const int64_t dq = (int64_t)(q - v[kk]) * (q - v[kk]) + fv[v[kk]];
                    L[q * st[ax]] = (int32_t)(dq < INF ? dq : INF);
                }
            }
    }
    for (int64_t i = 0; i < vol; i++) out[i] = out[i] > cap ? cap + 1 : out[i];
    free(fv), free(v), free(zb);
}

/* ---- _draw_surface_in_box: points (rint(p - lower), kept inside the padded box) and their quads' normals ---- */
typedef struct { int64_t n, cap; int32_t *p; float *nrm; } drawn_t;   /* p: x y z (padded-box local) */
static void dpush(drawn_t *d, const int32_t *p, const float *nrm)
{
    if (d->n == d->cap) d->cap = d->cap ? 2 * d->cap : 4096, d->p = realloc(d->p, sizeof(int32_t) * 3 * (size_t)d->cap), d->nrm = realloc(d->nrm, sizeof(float) * 3 * (size_t)d->cap);
    memcpy(d->p + 3 * d->n, p, 12), memcpy(d->nrm + 3 * d->n, nrm, 12), d->n++;
}
static void draw_surface(const nt_surf *s, const float *lower, const float *upper, int lim, drawn_t *d)
{
    float t[SUB];
    for (int i = 0; i < SUB; i++) t[i] = ((float)i + 0.5f) / (float)SUB;
    const int64_t R = s->rows, C = s->cols;
    float lo2[3], hi2[3];
    for (int a = 0; a < 3; a++) lo2[a] = lower[a] - 2.0f, hi2[a] = upper[a] + 2.0f;
    for (int64_t r = 0; r + 1 < R; r++)
        for (int64_t c = 0; c + 1 < C; c++) {
            const int64_t ia = r * C + c, ib = ia + C, ic = ia + 1, id = ib + 1;
            if (!(s->valid[ia] && s->valid[ib] && s->valid[ic] && s->valid[id])) continue;
            const float *A = s->xyz + 3 * ia, *B = s->xyz + 3 * ib, *Cc = s->xyz + 3 * ic, *Dd = s->xyz + 3 * id;
            const float *pr[4][2] = {{A, B}, {B, Dd}, {Dd, Cc}, {Cc, A}};
            int ok = 1;
            for (int e = 0; e < 4 && ok; e++) {
                const float df[3] = {pr[e][0][0] - pr[e][1][0], pr[e][0][1] - pr[e][1][1], pr[e][0][2] - pr[e][1][2]};
                ok = norm3f(df) < JUMP;
            }
            for (int a = 0; a < 3 && ok; a++) ok = A[a] >= lo2[a] && A[a] < hi2[a];
            if (!ok) continue;
            float e1[3], e2[3], nr[3];
            for (int a = 0; a < 3; a++) e1[a] = ((B[a] - A[a]) + Dd[a]) - Cc[a], e2[a] = ((Cc[a] - A[a]) + Dd[a]) - B[a];
            nr[0] = e1[1] * e2[2] - e1[2] * e2[1], nr[1] = e1[2] * e2[0] - e1[0] * e2[2], nr[2] = e1[0] * e2[1] - e1[1] * e2[0];
            float nl = norm3f(nr);
            nl = nl > 1e-6f ? nl : 1e-6f;
            for (int a = 0; a < 3; a++) nr[a] /= nl;
            for (int k = 0; k < SUB * SUB; k++) {
                const float u = t[k / SUB], v = t[k % SUB];
                int32_t q[3];
                int in = 1;
                for (int a = 0; a < 3; a++) {
                    const float pt = A[a] * (1.0f - u) * (1.0f - v) + B[a] * u * (1.0f - v) + Cc[a] * (1.0f - u) * v + Dd[a] * u * v;
                    const float l = rintf(pt - lower[a]);
                    q[a] = (int32_t)l, in &= l >= 0 && l < (float)lim;
                }
                if (in) dpush(d, q, nr);
            }
        }
}

/* ---- resample_tifxyz_to_canonical_grid: a sheet (zyx, local) onto a canonical grid around vertex (r0, c0) ---- */
static int resample(const float *zyx, const uint8_t *valid, int64_t R, int64_t C, int64_t r0, int64_t c0, int G, double spacing, int side,
                    const float *n_override, float *pts, uint8_t *vout, float *anc, float *frame)
{
    const double MQE = 35.0;
    if (!(r0 >= 0 && r0 < R && c0 >= 0 && c0 < C && valid[r0 * C + c0])) return -1;
    double dr[9][3], dc[9][3];
    int ndr = 0, ndc = 0;
    for (int64_t rr = r0 - 1 > 0 ? r0 - 1 : 0; rr < (R < r0 + 2 ? R : r0 + 2); rr++)
        for (int64_t cc = c0 - 1 > 0 ? c0 - 1 : 0; cc < (C < c0 + 2 ? C : c0 + 2); cc++) {
            if (!valid[rr * C + cc]) continue;
            for (int dir = 0; dir < 2; dir++) {   /* rows, then columns */
                const int64_t st = dir ? 1 : C, pos = dir ? cc : rr, lim = dir ? C : R, i = rr * C + cc;
                float v[3];
                int have = 1;
                if (pos > 0 && pos + 1 < lim && valid[i - st] && valid[i + st])
                    for (int a = 0; a < 3; a++) v[a] = 0.5f * (zyx[3 * (i + st) + a] - zyx[3 * (i - st) + a]);
                else if (pos + 1 < lim && valid[i + st])
                    for (int a = 0; a < 3; a++) v[a] = zyx[3 * (i + st) + a] - zyx[3 * i + a];
                else if (pos > 0 && valid[i - st])
                    for (int a = 0; a < 3; a++) v[a] = zyx[3 * i + a] - zyx[3 * (i - st) + a];
                else have = 0;
                if (!have) continue;
                const float nv = norm3f(v);
                if (nv >= 0.25f && nv <= (float)MQE) {
                    double *o = dir ? dc[ndc++] : dr[ndr++];
                    for (int a = 0; a < 3; a++) o[a] = v[a];
                }
            }
        }
    if (!ndr || !ndc) return -1;
    double drv[3], dcv[3];
    for (int dir = 0; dir < 2; dir++)   /* np.median per component */
        for (int a = 0; a < 3; a++) {
            const int n = dir ? ndc : ndr;
            double s[9];
            for (int i = 0; i < n; i++) s[i] = dir ? dc[i][a] : dr[i][a];
            for (int i = 1; i < n; i++)
                for (int j = i; j > 0 && s[j] < s[j - 1]; j--) { const double t = s[j]; s[j] = s[j - 1], s[j - 1] = t; }
            (dir ? dcv : drv)[a] = n % 2 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
        }
    const double nr = norm3d(drv), nc = norm3d(dcv);
    if (nr < 0.25 || nc < 0.25 || nr > MQE || nc > MQE) return -1;
    double nraw[3];
    cross3d(drv, dcv, nraw);
    if (norm3d(nraw) < 0.1 * nr * nc) return -1;
    if (n_override) {
        const double no[3] = {n_override[0], n_override[1], n_override[2]};
        canonical_frame(no, frame);
    } else canonical_frame(nraw, frame);
    const double tu[3] = {frame[0], frame[1], frame[2]}, tv[3] = {frame[3], frame[4], frame[5]};
    /* J = [dr dc] (3 x 2); pinv = inv(J^T J) J^T */
    /* (numpy's matmul is BLAS: fma chains; its inv is LAPACK's LU, which this closed form matches to rounding) */
    const double a11 = fma(drv[2], drv[2], fma(drv[1], drv[1], drv[0] * drv[0])), a12 = fma(drv[2], dcv[2], fma(drv[1], dcv[1], drv[0] * dcv[0])),
                 a22 = fma(dcv[2], dcv[2], fma(dcv[1], dcv[1], dcv[0] * dcv[0])), det = a11 * a22 - a12 * a12;
    if (fabs(det) < 1e-8) return -1;
    const double i11 = a22 / det, i12 = -a12 / det, i22 = a11 / det;
    double rcu[2] = {0, 0}, rcv[2] = {0, 0};
    for (int a = 0; a < 3; a++) {
        const double p0 = i11 * drv[a] + i12 * dcv[a], p1 = i12 * drv[a] + i22 * dcv[a];
        rcu[0] += p0 * tu[a], rcu[1] += p1 * tu[a], rcv[0] += p0 * tv[a], rcv[1] += p1 * tv[a];
    }
    const double half = 0.5 * (G - 1) * spacing, step = (half - -half) / (double)(G - 1);
    int any = 0;
    memset(pts, 0, sizeof(float) * 3 * (size_t)G * G), memset(vout, 0, (size_t)G * G);
    for (int i = 0; i < G; i++)
        for (int j = 0; j < G; j++) {
            const double uu = i == G - 1 ? half : (double)i * step + -half, vv = j == G - 1 ? half : (double)j * step + -half;
            const double rr = ((double)r0 + uu * rcu[0]) + vv * rcv[0], cc = ((double)c0 + uu * rcu[1]) + vv * rcv[1];
            const int64_t ri = (int64_t)floor(rr), ci = (int64_t)floor(cc);
            const int in_rc = ri >= 0 && ri < R - 1 && ci >= 0 && ci < C - 1;
            any |= in_rc;
            const int64_t ric = ri < 0 ? 0 : ri > R - 2 ? R - 2 : ri, cic = ci < 0 ? 0 : ci > C - 2 ? C - 2 : ci;
            const float fr = (float)(rr - (double)ric), fc = (float)(cc - (double)cic);
            const int64_t i00 = ric * C + cic, i10 = i00 + C, i01 = i00 + 1, i11 = i10 + 1;
            const float *p00 = zyx + 3 * i00, *p10 = zyx + 3 * i10, *p01 = zyx + 3 * i01, *p11 = zyx + 3 * i11;
            int q = in_rc && valid[i00] && valid[i10] && valid[i01] && valid[i11];
            if (q) {
                float e[3];
                const float *E[4][2] = {{p10, p00}, {p01, p00}, {p11, p10}, {p11, p01}};
                for (int k = 0; k < 4 && q; k++) {
                    for (int a = 0; a < 3; a++) e[a] = E[k][0][a] - E[k][1][a];
                    q = norm3f(e) < (float)MQE;
                }
            }
            if (!q) continue;
            float ip[3];
            int cube = 1;
            for (int a = 0; a < 3; a++) {
                ip[a] = (1.0f - fr) * (1.0f - fc) * p00[a] + fr * (1.0f - fc) * p10[a] + (1.0f - fr) * fc * p01[a] + fr * fc * p11[a];
                cube &= ip[a] >= 0.0f && ip[a] <= (float)side - 1.0f;
            }
            memcpy(pts + 3 * (i * G + j), ip, 12), vout[i * G + j] = (uint8_t)cube;
        }
    if (!any) return -1;
    memcpy(anc, zyx + 3 * (r0 * C + c0), 12);
    return 0;
}

/* ---- .npy / .npz ---- */
static void *npy_parse(const uint8_t *b, size_t n, char descr[16], int64_t shape[8], int *rank)
{
    if (n < 10 || memcmp(b, "\x93NUMPY", 6)) return nullptr;
    const size_t hl = b[6] == 1 ? (size_t)(b[8] | b[9] << 8) : (size_t)(b[8] | b[9] << 8 | b[10] << 16 | (uint32_t)b[11] << 24), ho = b[6] == 1 ? 10 : 12;
    if (ho + hl > n) return nullptr;
    char *h = strndup((const char *)b + ho, hl);
    const char *d = strstr(h, "'descr'"), *f = strstr(h, "'fortran_order'"), *sp = strstr(h, "'shape'");
    if (!d || !sp || (f && strstr(f, "True") == f + 17)) return free(h), nullptr;
    d = strchr(d + 7, '\'');
    const char *de = d ? strchr(d + 1, '\'') : nullptr;
    if (!d || !de || de - d - 1 >= 16) return free(h), nullptr;
    memcpy(descr, d + 1, (size_t)(de - d - 1)), descr[de - d - 1] = 0;
    *rank = 0;
    for (const char *q = strchr(sp, '(') + 1; *q && *q != ')' && *rank < 8;) {
        while (*q == ' ' || *q == ',') q++;
        if (*q == ')') break;
        shape[(*rank)++] = strtoll(q, (char **)&q, 10);
    }
    free(h);
    int64_t cnt = 1;
    for (int i = 0; i < *rank; i++) cnt *= shape[i];
    const int es = atoi(descr + 2) > 0 ? atoi(descr + 2) : 1;
    if (ho + hl + (size_t)(cnt * es) > n) return nullptr;
    void *o = malloc((size_t)(cnt * es) + 1);
    memcpy(o, b + ho + hl, (size_t)(cnt * es));
    return o;
}
void *nt_npy_read(const char *path, const char *member, char descr[16], int64_t shape[8], int *rank)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)n + 1);
    const size_t got = fread(b, 1, (size_t)n, f);
    fclose(f);
    void *o = nullptr;
    if (!member) o = npy_parse(b, got, descr, shape, rank);
    else   /* zip local headers: the member NAME (or NAME.npy) */
        for (size_t at = 0; at + 30 <= got && !o;) {
            const uint8_t *L = b + at;
            if (L[0] != 'P' || L[1] != 'K' || L[2] != 3 || L[3] != 4) break;
            const int method = L[8] | L[9] << 8;
            const size_t cs = (size_t)(L[18] | L[19] << 8 | L[20] << 16 | (uint32_t)L[21] << 24), us = (size_t)(L[22] | L[23] << 8 | L[24] << 16 | (uint32_t)L[25] << 24);
            const size_t nl = (size_t)(L[26] | L[27] << 8), xl = (size_t)(L[28] | L[29] << 8), data = at + 30 + nl + xl;
            const size_t ml = strlen(member);
            const int hit = (nl == ml && !memcmp(L + 30, member, ml)) || (nl == ml + 4 && !memcmp(L + 30, member, ml) && !memcmp(L + 30 + ml, ".npy", 4));
            if (data + cs > got) break;
            if (hit && method == 0) o = npy_parse(b + data, cs, descr, shape, rank);
            else if (hit && method == 8) {
                uint8_t *u = malloc(us + 1);
                z_stream zs = {0};
                zs.next_in = b + data, zs.avail_in = (uInt)cs, zs.next_out = u, zs.avail_out = (uInt)us;
                if (inflateInit2(&zs, -MAX_WBITS) == Z_OK && inflate(&zs, Z_FINISH) == Z_STREAM_END) o = npy_parse(u, us, descr, shape, rank);
                inflateEnd(&zs), free(u);
            }
            at = data + cs;
        }
    free(b);
    return o;
}
static float half2f(uint16_t h)
{
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = h >> 10 & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (!m) u = s;
        else { float f = ldexpf((float)m, -24); memcpy(&u, &f, 4), u |= s; }
    } else if (e == 31) u = s | 0x7f800000u | m << 13;
    else u = s | (e + 112) << 23 | m << 13;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* ---- _apply_3d_aug: flips (axes z y x), then out = transpose(in, perm), on cubes, the normal field (zyx order inside: flipped
   components negated, components permuted) and points; a sheet's grid points likewise ---- */
static void aug_cube(uint8_t *v, int S, const int *fl, const int *pm, uint8_t *tmp)
{
    memcpy(tmp, v, (size_t)S * S * S);
    for (int i0 = 0; i0 < S; i0++)
        for (int i1 = 0; i1 < S; i1++)
            for (int i2 = 0; i2 < S; i2++) {
                int o[3] = {i0, i1, i2}, c[3];   /* out index o; in index along axis pm[k] is o[k], then the flip */
                for (int k = 0; k < 3; k++) c[pm[k]] = o[k];
                for (int a = 0; a < 3; a++) c[a] = fl[a] ? S - 1 - c[a] : c[a];
                v[((int64_t)i0 * S + i1) * S + i2] = tmp[((int64_t)c[0] * S + c[1]) * S + c[2]];
            }
}
static void aug_points(float *p, int64_t n, const uint8_t *valid, int S, const int *fl, const int *pm)
{
    for (int64_t i = 0; i < n; i++) {
        float q[3];
        for (int a = 0; a < 3; a++) q[a] = fl[a] && (!valid || valid[i]) ? ((float)S - 1.0f) - p[3 * i + a] : p[3 * i + a];
        for (int k = 0; k < 3; k++) p[3 * i + k] = q[pm[k]];
    }
}
static void aug_item(nt_wds_item *it, const int *fl, const int *pm)
{
    const int S = it->side;
    const int64_t S3 = (int64_t)S * S * S;
    uint8_t *tmp = malloc((size_t)S3);
    aug_cube(it->ct, S, fl, pm, tmp), aug_cube(it->band, S, fl, pm, tmp), aug_cube(it->code, S, fl, pm, tmp);
    int8_t *nz[3];   /* zyx components */
    for (int a = 0; a < 3; a++) nz[a] = it->normal + (int64_t)(2 - a) * S3, aug_cube((uint8_t *)nz[a], S, fl, pm, tmp);
    for (int a = 0; a < 3; a++)
        if (fl[a])
            for (int64_t i = 0; i < S3; i++) nz[a][i] = (int8_t)-nz[a][i];
    int8_t *cp = malloc(3 * (size_t)S3);   /* component k of the result: component pm[k]; back to x y z */
    for (int k = 0; k < 3; k++) memcpy(cp + (int64_t)(2 - k) * S3, nz[pm[k]], (size_t)S3);
    memcpy(it->normal, cp, 3 * (size_t)S3), free(cp), free(tmp);
    aug_points(it->pts_zyx, it->npts, it->pts_valid, S, fl, pm);
    for (int k = 0; k < 3; k++)
        if (pm[k] == it->dominant_axis) { it->dominant_axis = k; break; }
}
static void rperm3(rng_t *r, int *pm)
{
    pm[0] = 0, pm[1] = 1, pm[2] = 2;
    for (int i = 2; i > 0; i--) { const int j = (int)rint_(r, 0, i + 1), t = pm[i]; pm[i] = pm[j], pm[j] = t; }
}

/* ---- the dataset ---- */
typedef struct { char *path; nt_surf s; uint64_t used; } scache_t;
struct nt_wds {
    nt_wds_cfg cfg;
    const nt_wds_index *ix;
    int split;
    nt_wds_window *win, *multi, *single;
    int nwin, nmulti, nsingle;
    nt_arr **vol;
    float (*blo)[3], (*bhi)[3];   /* per scroll's patches, float32 as villa's scroll_boxes */
    int *boff;
    pthread_mutex_t mu;
    scache_t *sc;
    int nsc, scap;   /* scap: NWC_WDS_SURF_CACHE surfaces (default 256, villa's) */
    uint64_t clock;
    char **unl, **pse;   /* the train split's unlabelled cubes, pseudo-sheet (cube, sheets) pairs */
    int nunl, npse;
};
enum { SCACHE = 256 };

nt_wds *nt_wds_open(const nt_wds_index *ix, int split, const nt_wds_cfg *cfg)
{
    nt_wds *d = calloc(1, sizeof *d);
    d->cfg = *cfg, d->ix = ix, d->split = split;
    d->win = split ? ix->val : ix->train, d->nwin = split ? ix->nval : ix->ntrain;
    d->multi = malloc(sizeof *d->multi * (size_t)(d->nwin + 1)), d->single = malloc(sizeof *d->single * (size_t)(d->nwin + 1));
    for (int i = 0; i < d->nwin; i++)
        if (d->win[i].n >= 2) d->multi[d->nmulti++] = d->win[i];
        else d->single[d->nsingle++] = d->win[i];
    d->vol = calloc((size_t)ix->nscroll + 1, sizeof *d->vol);
    d->boff = malloc(sizeof(int) * ((size_t)ix->nscroll + 1));
    int np = 0;
    for (int s = 0; s < ix->nscroll; s++) d->boff[s] = np, np += ix->scroll[s].npatch;
    d->boff[ix->nscroll] = np;
    d->blo = malloc(sizeof *d->blo * (size_t)(np + 1)), d->bhi = malloc(sizeof *d->bhi * (size_t)(np + 1));
    for (int s = 0; s < ix->nscroll; s++)
        for (int p = 0; p < ix->scroll[s].npatch; p++)
            for (int a = 0; a < 3; a++) d->blo[d->boff[s] + p][a] = (float)ix->scroll[s].patch[p].lo[a], d->bhi[d->boff[s] + p][a] = (float)ix->scroll[s].patch[p].hi[a];
    const char *sce = getenv("NWC_WDS_SURF_CACHE");
    d->scap = sce && atoi(sce) > 0 ? atoi(sce) : SCACHE;
    d->sc = calloc((size_t)d->scap, sizeof *d->sc);
    pthread_mutex_init(&d->mu, nullptr);
    if (!split && cfg->unlabeled_manifest && cfg->unlabeled_fraction > 0) d->unl = nt_wds_manifest(cfg->unlabeled_manifest, "path", nullptr, &d->nunl);
    if (!split && cfg->pseudo_manifest && cfg->pseudo_fraction > 0) d->pse = nt_wds_manifest(cfg->pseudo_manifest, "ct_path", "sheets_path", &d->npse);
    return d;
}
int nt_wds_len(const nt_wds *d) { return d->nwin; }
void nt_wds_close(nt_wds *d)
{
    if (!d) return;
    for (int s = 0; s < d->ix->nscroll; s++)
        if (d->vol[s]) nt_arr_close(d->vol[s]);
    for (int i = 0; i < d->nsc; i++) free(d->sc[i].path), nt_surf_free(&d->sc[i].s);
    for (int i = 0; i < 2 * d->nunl; i++) free(d->unl[i]);
    for (int i = 0; i < 2 * d->npse; i++) free(d->pse[i]);
    free(d->unl), free(d->pse);
    free(d->sc), free(d->vol), free(d->boff), free(d->blo), free(d->bhi), free(d->multi), free(d->single);
    pthread_mutex_destroy(&d->mu);
    free(d);
}
/* the surface as stored (an LRU of 256, as villa's), copied out: the caller upsamples its window */
static int get_surface(nt_wds *d, const char *path, nt_surf *out)
{
    pthread_mutex_lock(&d->mu);
    int at = -1;
    for (int i = 0; i < d->nsc; i++)
        if (!strcmp(d->sc[i].path, path)) at = i;
    if (at < 0) {
        pthread_mutex_unlock(&d->mu);
        nt_surf s;
        if (nt_surf_read(path, &s)) return -1;
        pthread_mutex_lock(&d->mu);
        if (d->nsc < d->scap) at = d->nsc++;
        else {
            at = 0;
            for (int i = 1; i < d->nsc; i++)
                if (d->sc[i].used < d->sc[at].used) at = i;
            free(d->sc[at].path), nt_surf_free(&d->sc[at].s);
        }
        d->sc[at].path = strdup(path), d->sc[at].s = s;
    }
    d->sc[at].used = ++d->clock;
    const nt_surf *s = &d->sc[at].s;
    *out = *s;   /* (shallow: the grid is read only; the window below copies what it needs) */
    out->xyz = malloc(sizeof(float) * 3 * (size_t)(s->rows * s->cols)), out->valid = malloc((size_t)(s->rows * s->cols)), out->meta = nullptr;
    memcpy(out->xyz, s->xyz, sizeof(float) * 3 * (size_t)(s->rows * s->cols)), memcpy(out->valid, s->valid, (size_t)(s->rows * s->cols));
    pthread_mutex_unlock(&d->mu);
    return 0;
}
/* the window of a surface a cube can use: its vertices within reach (the canonical grid spans 0.5 (G - 1) spacing from an anchor
   inside the cube) of the box, refined; with _get_patch_xyz's validity (finite, every coordinate >= 0) */
static int surface_window(nt_wds *d, const char *path, const float *lower, const float *upper, nt_surf *w)
{
    nt_surf s;
    memset(w, 0, sizeof *w);
    if (get_surface(d, path, &s)) return -1;
    const double reach = 0.5 * (d->cfg.grid - 1) * d->cfg.spacing * 1.5 + 2 * MARGIN;
    int64_t r0 = INT64_MAX, r1 = -1, c0 = INT64_MAX, c1 = -1;
    for (int64_t r = 0; r < s.rows; r++)
        for (int64_t c = 0; c < s.cols; c++) {
            const int64_t i = r * s.cols + c;
            const float *p = s.xyz + 3 * i;
            s.valid[i] &= isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]) && p[0] >= 0 && p[1] >= 0 && p[2] >= 0;
            if (!s.valid[i]) continue;
            int in = 1;
            for (int a = 0; a < 3; a++) in &= p[a] >= lower[a] - reach && p[a] <= upper[a] + reach;
            if (in) r0 = r < r0 ? r : r0, r1 = r > r1 ? r : r1, c0 = c < c0 ? c : c0, c1 = c > c1 ? c : c1;
        }
    if (r1 >= 0) {
        const int k = d->cfg.upsample > 0 ? d->cfg.upsample : nt_surf_upsample_for(s.scale[0]);
        nt_surf_upsample(&s, k, r0 - 1, r1 + 1, c0 - 1, c1 + 1, w);
    }
    nt_surf_free(&s);
    return 0;
}

/* ---- _merge_physical_sheets: union-find over drawn patches with >= 30 of the smaller's every 4th point within 1.5 of the other ---- */
static int merge_sheets(const drawn_t *dr, int n, int P, int *ids)
{
    const int64_t P3 = (int64_t)P * P * P;
    uint8_t **bits = malloc(sizeof *bits * (size_t)n);
    for (int i = 0; i < n; i++) {
        bits[i] = calloc((size_t)(P3 + 7) / 8, 1);
        for (int64_t k = 0; k < dr[i].n; k++) {
            const int32_t *p = dr[i].p + 3 * k;
            const int64_t v = ((int64_t)p[2] * P + p[1]) * P + p[0];
            bits[i][v >> 3] |= (uint8_t)(1 << (v & 7));
        }
    }
    int *root = malloc(sizeof(int) * (size_t)(n + 1));
    for (int i = 0; i < n; i++) root[i] = i;
#define FIND(x) ({ int _i = (x); while (root[_i] != _i) root[_i] = root[root[_i]], _i = root[_i]; _i; })
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            const int ri = FIND(i), rj = FIND(j);
            if (ri == rj) continue;
            const int sm = dr[i].n <= dr[j].n ? i : j, bg = sm == i ? j : i;
            int64_t close = 0;
            for (int64_t k = 0; k < dr[sm].n; k += 4) {
                const int32_t *p = dr[sm].p + 3 * k;
                int hit = 0;
                for (int dz = -1; dz <= 1 && !hit; dz++)
                    for (int dy = -1; dy <= 1 && !hit; dy++)
                        for (int dx = -1; dx <= 1 && !hit; dx++) {
                            if (dz * dz + dy * dy + dx * dx > 2) continue;
                            const int64_t x = p[0] + dx, y = p[1] + dy, z = p[2] + dz;
                            if (x < 0 || y < 0 || z < 0 || x >= P || y >= P || z >= P) continue;
                            const int64_t v = (z * P + y) * P + x;
                            hit = bits[bg][v >> 3] >> (v & 7) & 1;
                        }
                close += hit;
            }
            if (close >= 30) root[ri] = rj;
        }
    int nid = 0, *map = malloc(sizeof(int) * (size_t)(n + 1));
    for (int i = 0; i < n; i++) map[i] = -1;
    for (int i = 0; i < n; i++) ids[i] = FIND(i);
#undef FIND
    for (int r = 0; r < n; r++)   /* sorted(set(raw)) */
        for (int i = 0; i < n; i++)
            if (ids[i] == r) { map[r] = nid++; break; }
    for (int i = 0; i < n; i++) ids[i] = map[ids[i]];
    for (int i = 0; i < n; i++) free(bits[i]);
    free(bits), free(root), free(map);
    return nid;
}

/* ---- _build_crop_targets ---- */
static int cmp_u8(const void *a, const void *b) { return *(const uint8_t *)a - *(const uint8_t *)b; }
static int build_targets(const nt_wds_cfg *cfg, const uint8_t *ct, const drawn_t *dr, int ndr, rng_t *rng, nt_wds_item *it)
{
    const int S = cfg->side, P = S + 2 * MARGIN;
    const int64_t S3 = (int64_t)S * S * S, P3 = (int64_t)P * P * P;
    int *ids = malloc(sizeof(int) * (size_t)(ndr + 1));
    const int nsid = merge_sheets(dr, ndr, P, ids);
    uint8_t *mask = calloc((size_t)P3, 1);
    int16_t *owner = malloc(sizeof(int16_t) * (size_t)P3);
    float *seed = calloc((size_t)P3 * 3, sizeof(float));
    for (int64_t i = 0; i < P3; i++) owner[i] = -1;
    uint8_t **mem = calloc((size_t)nsid + 1, sizeof *mem);   /* each sheet's voxels (a bitset) */
    int *order = malloc(sizeof(int) * (size_t)(nsid + 1)), nord = 0;   /* sids in first-seen order (voxels_zyx's keys) */
    for (int k = 0; k < ndr; k++) {
        const int sid = ids[k];
        if (!mem[sid]) mem[sid] = calloc((size_t)(P3 + 7) / 8, 1), order[nord++] = sid;
        for (int64_t q = 0; q < dr[k].n; q++) {
            const int32_t *p = dr[k].p + 3 * q;
            const int64_t v = ((int64_t)p[2] * P + p[1]) * P + p[0];
            mask[v] = 1, owner[v] = (int16_t)sid, memcpy(seed + 3 * v, dr[k].nrm + 3 * q, 12);
            mem[sid][v >> 3] |= (uint8_t)(1 << (v & 7));
        }
    }
    int32_t *ft = malloc(sizeof(int32_t) * 3 * (size_t)P3);
    nt_wds_feature_transform(mask, P, P, P, ft);
    float *d1 = malloc(sizeof(float) * (size_t)S3), *d2 = malloc(sizeof(float) * (size_t)S3);
    int16_t *nid = malloc(sizeof(int16_t) * (size_t)S3);
    uint8_t *facing = malloc((size_t)S3);
    float *nearest = malloc(sizeof(float) * 3 * (size_t)S3);
    for (int z = 0; z < S; z++)
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++) {
                const int64_t i = ((int64_t)z * S + y) * S + x, pv = ((int64_t)(z + MARGIN) * P + y + MARGIN) * P + x + MARGIN;
                const int32_t *f = ft + 3 * pv;
                const int64_t oz = z + MARGIN - f[0], oy = y + MARGIN - f[1], ox = x + MARGIN - f[2];
                const double dsq = ((double)(oz * oz) + (double)(oy * oy)) + (double)(ox * ox);
                const float dd = (float)sqrt(dsq);
                const int64_t fv = ((int64_t)f[0] * P + f[1]) * P + f[2];
                const float *nr = seed + 3 * fv;
                memcpy(nearest + 3 * i, nr, 12);
                d1[i] = dd, nid[i] = owner[fv], d2[i] = INFINITY;
                const double along = ((double)ox * nr[0] + (double)oy * nr[1]) + (double)oz * nr[2];
                const int known = (nr[0] * nr[0] + nr[1] * nr[1]) + nr[2] * nr[2] > 0.25f;
                facing[i] = (uint8_t)(known ? (double)(dd * dd) - along * along <= LATERAL * LATERAL : dd <= 1.5f);
            }
    free(ft);
    /* d2: per sheet, the distance from its shell (d1 <= SHELL, nearest it) to the other sheets' voxels, up to SHELL + HALF */
    uint8_t *others = malloc((size_t)P3), *cnt = calloc((size_t)P3, 1);   /* cnt: how many sheets hold the voxel */
    for (int oi = 0; oi < nord && nord > 1; oi++)
        for (int64_t v = 0; v < P3; v++) cnt[v] += mem[order[oi]][v >> 3] >> (v & 7) & 1;
    int32_t *sq = nullptr;
    for (int oi = 0; oi < nord && nord > 1; oi++) {
        const int sid = order[oi];
        int b0[3] = {P, P, P}, b1[3] = {0, 0, 0}, anyw = 0;
        for (int z = 0; z < S; z++)
            for (int y = 0; y < S; y++)
                for (int x = 0; x < S; x++) {
                    const int64_t i = ((int64_t)z * S + y) * S + x;
                    if (!(d1[i] <= (float)SHELL && nid[i] == sid)) continue;
                    const int c[3] = {z + MARGIN, y + MARGIN, x + MARGIN};
                    for (int a = 0; a < 3; a++) b0[a] = c[a] < b0[a] ? c[a] : b0[a], b1[a] = c[a] + 1 > b1[a] ? c[a] + 1 : b1[a];
                    anyw = 1;
                }
        if (!anyw) continue;
        for (int a = 0; a < 3; a++) b0[a] = b0[a] - 8 > 0 ? b0[a] - 8 : 0, b1[a] = b1[a] + 8 < P ? b1[a] + 8 : P;
        for (int64_t v = 0; v < P3; v++) others[v] = (uint8_t)(cnt[v] - (mem[sid][v >> 3] >> (v & 7) & 1) > 0);
        const int64_t bv = (int64_t)(b1[0] - b0[0]) * (b1[1] - b0[1]) * (b1[2] - b0[2]);
        sq = realloc(sq, sizeof(int32_t) * (size_t)bv);
        const int32_t cap = 56;   /* (SHELL + HALF)^2 = 56.25: integer squared distances <= 56 */
        sqdist_box(others, P, P, P, b0, b1, cap, sq);
        for (int z = 0; z < S; z++)
            for (int y = 0; y < S; y++)
                for (int x = 0; x < S; x++) {
                    const int64_t i = ((int64_t)z * S + y) * S + x;
                    if (!(d1[i] <= (float)SHELL && nid[i] == sid)) continue;
                    const int32_t q = sq[((int64_t)(z + MARGIN - b0[0]) * (b1[1] - b0[1]) + y + MARGIN - b0[1]) * (b1[2] - b0[2]) + x + MARGIN - b0[2]];
                    d2[i] = q <= cap ? (float)sqrt((double)q) : INFINITY;
                }
    }
    free(sq), free(others), free(cnt);
    /* band, code, normal */
    int64_t ns = 0, hist[256] = {0};
    for (int64_t i = 0; i < S3; i++)
        if (d1[i] <= 1.0f) hist[ct[i]]++, ns++;
    double med = 0;
    if (ns) {
        int64_t acc = 0;
        int a = -1, b = -1;
        for (int v = 0; v < 256; v++) {
            acc += hist[v];
            if (a < 0 && acc > (ns - 1) / 2) a = v;
            if (b < 0 && acc > ns / 2) b = v;
        }
        med = ns % 2 ? (double)b : ((double)a + (double)b) / 2;
    }
    for (int64_t i = 0; i < S3; i++) {
        const float t1 = 1.0f - d1[i] / (float)HALF, t2 = (d2[i] - d1[i]) / (float)HALF;
        float t = t1 < t2 ? t1 : t2;
        t = t < 0.0f ? 0.0f : t > 1.0f ? 1.0f : t;
        it->band[i] = (uint8_t)rintf(255.0f * t);
        const int dark = ns && (double)ct[i] < 0.5 * med, region = d1[i] <= (float)SHELL;
        const int in_band = d1[i] <= (float)HALF && facing[i], in_sep = region && facing[i] && d2[i] - d1[i] < (float)HALF,
                  in_dark = region && facing[i] && d1[i] > (float)HALF && dark;
        uint8_t c = 0;
        if (in_band || in_dark) c = 1;
        if (in_sep) c = 2;
        if (!c && d1[i] > (float)SHELL && dark) c = 3;
        it->code[i] = c;
        const int nn = d1[i] <= (float)NEAR_NORMAL && facing[i];
        for (int a = 0; a < 3; a++) it->normal[a * S3 + i] = (int8_t)(nn ? rintf(127.0f * nearest[3 * i + a]) : 0.0f);
    }
    /* the dominant normal axis (z y x) of all drawn normals */
    float sabs[3] = {0, 0, 0};
    int64_t ntot = 0;
    for (int k = 0; k < ndr; k++)
        for (int64_t q = 0; q < dr[k].n; q++, ntot++)
            for (int a = 0; a < 3; a++) sabs[a] += fabsf(dr[k].nrm[3 * q + a]);
    const float mz = sabs[2] / (float)ntot, my = sabs[1] / (float)ntot, mx = sabs[0] / (float)ntot;
    it->dominant_axis = mz >= my && mz >= mx ? 0 : my >= mx ? 1 : 2;
    /* stratified points per sheet: its unique voxels inside the core (z y x sorted), the largest max_wsheets */
    int64_t *ncore = calloc((size_t)nord + 1, sizeof(int64_t));
    float **core = calloc((size_t)nord + 1, sizeof *core);
    for (int oi = 0; oi < nord; oi++) {
        const uint8_t *m = mem[order[oi]];
        int64_t cap = 0;
        for (int64_t v = 0; v < P3; v++) {
            if (!(m[v >> 3] >> (v & 7) & 1)) continue;
            const int z = (int)(v / ((int64_t)P * P)), y = (int)(v / P % P), x = (int)(v % P);
            if (!(z >= MARGIN + 2 && z < S + MARGIN - 2 && y >= MARGIN + 2 && y < S + MARGIN - 2 && x >= MARGIN + 2 && x < S + MARGIN - 2)) continue;
            if (ncore[oi] == cap) cap = cap ? 2 * cap : 4096, core[oi] = realloc(core[oi], sizeof(float) * 3 * (size_t)cap);
            float *o = core[oi] + 3 * ncore[oi]++;
            o[0] = (float)(z - MARGIN), o[1] = (float)(y - MARGIN), o[2] = (float)(x - MARGIN);
        }
    }
    int *srt = malloc(sizeof(int) * (size_t)(nord + 1)), nsrt = 0;   /* voxels_core's keys by size, descending, stable */
    for (int oi = 0; oi < nord; oi++)
        if (ncore[oi]) srt[nsrt++] = oi;
    for (int i = 1; i < nsrt; i++)
        for (int j = i; j > 0 && ncore[srt[j]] > ncore[srt[j - 1]]; j--) { const int t = srt[j]; srt[j] = srt[j - 1], srt[j - 1] = t; }
    nsrt = nsrt < cfg->max_wsheets ? nsrt : cfg->max_wsheets;
    int cur = 0;
    int64_t *pick = malloc(sizeof(int64_t) * (size_t)cfg->pts_per_sheet);
    for (int ns_ = 0; ns_ < nsrt; ns_++) {
        const int oi = srt[ns_];
        const int64_t n = ncore[oi];
        if (n < 16) continue;
        const int k = n < cfg->pts_per_sheet ? (int)n : cfg->pts_per_sheet;
        if (rng) {   /* rng.choice(n, k, replace=False) */
            int64_t *perm = malloc(sizeof(int64_t) * (size_t)n);
            for (int64_t i = 0; i < n; i++) perm[i] = i;
            for (int i = 0; i < k; i++) { const int64_t j = rint_(rng, i, n), t = perm[i]; perm[i] = perm[j], perm[j] = t, pick[i] = perm[i]; }
            free(perm);
        } else {   /* np.linspace(0, n - 1, k, dtype=int64) */
            const double st = (double)(n - 1) / (double)(k - 1);
            for (int i = 0; i < k; i++) pick[i] = k == 1 ? 0 : i == k - 1 ? n - 1 : (int64_t)((double)i * st);
        }
        for (int i = 0; i < k; i++) memcpy(it->pts_zyx + 3 * (cur + i), core[oi] + 3 * pick[i], 12), it->pts_sid[cur + i] = ns_, it->pts_valid[cur + i] = 1;
        cur += k;
    }
    it->num_sheets = nsrt;
    free(pick), free(srt);
    for (int oi = 0; oi < nord; oi++) free(core[oi]);
    for (int s = 0; s < nsid; s++) free(mem[s]);
    free(core), free(ncore), free(mem), free(order), free(ids), free(mask), free(owner), free(seed), free(d1), free(d2), free(nid), free(facing), free(nearest);
    return cur;
}

/* ---- _extract_canonical_sheets ---- */
typedef struct lsheet_t { float *zyx; uint8_t *valid; int64_t R, C; } lsheet_t;
static int extract_sheets(const nt_wds_cfg *cfg, int augment, const struct lsheet_t *ls, int nls, rng_t *rng, nt_wds_item *it)
{
    const int S = cfg->side, G = cfg->grid;
    float(*used)[3] = malloc(sizeof *used * (size_t)(nls + 1));
    int M = 0;
    const double ajit = augment ? cfg->anchor_jitter_vx : 0, njit = augment ? cfg->normal_jitter_deg : 0;
    float *pts = malloc(sizeof(float) * 3 * (size_t)G * G), *pj = malloc(sizeof(float) * 3 * (size_t)G * G);
    uint8_t *vg = malloc((size_t)G * G), *vj = malloc((size_t)G * G);
    for (int k = 0; k < nls && M < cfg->max_ssheets; k++) {
        const lsheet_t *L = &ls[k];
        const int64_t N = L->R * L->C;
        int64_t nin = 0, *rc = malloc(sizeof(int64_t) * (size_t)(N + 1));
        float cen[3] = {0, 0, 0};
        for (int64_t i = 0; i < N; i++) {
            const float *p = L->zyx + 3 * i;
            if (L->valid[i] && p[0] >= 10.0f && p[0] <= (float)S - 11.0f && p[1] >= 10.0f && p[1] <= (float)S - 11.0f && p[2] >= 10.0f && p[2] <= (float)S - 11.0f) {
                rc[nin++] = i;
                for (int a = 0; a < 3; a++) cen[a] += p[a];
            }
        }
        if (nin < 4) { free(rc); continue; }
        for (int a = 0; a < 3; a++) cen[a] /= (float)nin;
        int dup = 0;
        for (int u = 0; u < M && !dup; u++) {
            const float df[3] = {cen[0] - used[u][0], cen[1] - used[u][1], cen[2] - used[u][2]};
            dup = norm3f(df) < 1.8f;
        }
        if (dup) { free(rc); continue; }
        float *dist = malloc(sizeof(float) * (size_t)nin);
        for (int64_t i = 0; i < nin; i++) {
            const float *p = L->zyx + 3 * rc[i];
            const float df[3] = {p[0] - cen[0], p[1] - cen[1], p[2] - cen[2]};
            dist[i] = norm3f(df);
        }
        int64_t pick = 0;
        if (augment && nin >= 6) {   /* a random one of the k_cand nearest the centroid (ties by position: np.argsort's) */
            int64_t kc = (int64_t)llround((double)nin * cfg->anchor_center_frac);
            kc = kc > nin ? nin : kc, kc = kc < 4 ? 4 : kc;
            const int64_t want = rint_(rng, 0, kc);   /* the want-th nearest */
            int64_t *ord = malloc(sizeof(int64_t) * (size_t)nin);
            for (int64_t i = 0; i < nin; i++) ord[i] = i;
            for (int64_t i = 0; i <= want; i++) {   /* partial selection */
                int64_t b = i;
                for (int64_t j = i + 1; j < nin; j++)
                    if (dist[ord[j]] < dist[ord[b]] || (dist[ord[j]] == dist[ord[b]] && ord[j] < ord[b])) b = j;
                const int64_t t = ord[i]; ord[i] = ord[b], ord[b] = t;
            }
            pick = ord[want];
            free(ord);
        } else
            for (int64_t i = 1; i < nin; i++)
                if (dist[i] < dist[pick]) pick = i;
        free(dist);
        const int64_t r0 = rc[pick] / L->C, c0 = rc[pick] % L->C;
        free(rc);
        float anc[3], fr[9], aj[3], fj[9];
        if (resample(L->zyx, L->valid, L->R, L->C, r0, c0, G, cfg->spacing, S, nullptr, pts, vg, anc, fr)) continue;
        int nv = 0;
        for (int i = 0; i < G * G; i++) nv += vg[i];
        if (nv < cfg->min_valid_verts) continue;
        if (njit > 0) {   /* _jitter_unit_normal, then the grid again about it */
            float nc[3];
            const double nfr[3] = {fr[6], fr[7], fr[8]};
            canonical_normal(nfr, nc);
            const double n[3] = {nc[0], nc[1], nc[2]}, ang = runif(rng) * njit * M_PI / 180;
            double rv[3] = {rnorm(rng), rnorm(rng), rnorm(rng)};
            const double dt = rv[0] * n[0] + rv[1] * n[1] + rv[2] * n[2];
            for (int a = 0; a < 3; a++) rv[a] -= dt * n[a];
            const double rn = norm3d(rv);
            float nj[3] = {nc[0], nc[1], nc[2]};
            if (rn >= 1e-6) {
                double v[3];
                for (int a = 0; a < 3; a++) v[a] = n[a] * cos(ang) + rv[a] / rn * sin(ang);
                canonical_normal(v, nj);
            }
            if (!resample(L->zyx, L->valid, L->R, L->C, r0, c0, G, cfg->spacing, S, nj, pj, vj, aj, fj)) {
                int nvj = 0;
                for (int i = 0; i < G * G; i++) nvj += vj[i];
                if (nvj >= cfg->min_valid_verts) memcpy(pts, pj, sizeof(float) * 3 * (size_t)G * G), memcpy(vg, vj, (size_t)G * G), memcpy(anc, aj, 12), memcpy(fr, fj, 36);
            }
        }
        if (ajit > 0) {   /* along the normal only, clipped to [-1, 1] and the cube */
            double jn = rnorm(rng) * 0.4 * ajit;
            jn = jn < -1 ? -1 : jn > 1 ? 1 : jn;
            for (int a = 0; a < 3; a++) {
                const float v = anc[a] + (float)(jn * fr[6 + a]);
                anc[a] = v < 4.0f ? 4.0f : v > (float)S - 5.0f ? (float)S - 5.0f : v;
            }
        }
        it->anchor = realloc(it->anchor, sizeof(float) * 3 * (size_t)(M + 1)), it->frame = realloc(it->frame, sizeof(float) * 9 * (size_t)(M + 1));
        it->gt_pts = realloc(it->gt_pts, sizeof(float) * 3 * (size_t)G * G * (size_t)(M + 1)), it->gt_valid = realloc(it->gt_valid, (size_t)G * G * (size_t)(M + 1));
        memcpy(it->anchor + 3 * M, anc, 12), memcpy(it->frame + 9 * M, fr, 36);
        memcpy(it->gt_pts + (size_t)3 * G * G * M, pts, sizeof(float) * 3 * (size_t)G * G), memcpy(it->gt_valid + (size_t)G * G * M, vg, (size_t)G * G);
        memcpy(used[M], cen, 12);
        M++;
    }
    free(used), free(pts), free(pj), free(vg), free(vj);
    return M;
}

void nt_wds_item_free(nt_wds_item *it)
{
    free(it->ct), free(it->band), free(it->code), free(it->normal), free(it->pts_zyx), free(it->pts_sid), free(it->pts_valid);
    free(it->anchor), free(it->frame), free(it->gt_pts), free(it->gt_valid);
    for (int a = 0; a < it->nattempt; a++) {
        for (int s = 0; s < it->attempt[a].nsurf; s++) free(it->attempt[a].path[s]), nt_surf_free(&it->attempt[a].grid[s]);
        free(it->attempt[a].path), free(it->attempt[a].grid), free(it->attempt[a].ct);
    }
    free(it->attempt);
    memset(it, 0, sizeof *it);
}

static nt_arr *volume(nt_wds *d, int s)
{
    pthread_mutex_lock(&d->mu);
    if (!d->vol[s]) d->vol[s] = nt_arr_open(d->ix->scroll[s].volume);
    nt_arr *a = d->vol[s];
    pthread_mutex_unlock(&d->mu);
    return a;
}

/* a u8 cube's S^3 crop at (z0, y0, x0) */
static uint8_t *npy_cube(const char *path, int *bs)
{
    char de[16];
    int64_t sh[8];
    int rk;
    uint8_t *b = nt_npy_read(path, nullptr, de, sh, &rk);
    if (b && (rk != 3 || sh[0] != sh[1] || sh[1] != sh[2] || strcmp(de + 1, "u1"))) free(b), b = nullptr;
    *bs = b ? (int)sh[0] : 0;
    return b;
}
static void crop(const uint8_t *b, int bs, int z0, int y0, int x0, int S, uint8_t *o)
{
    for (int z = 0; z < S; z++)
        for (int y = 0; y < S; y++) memcpy(o + ((int64_t)z * S + y) * S, b + ((int64_t)(z + z0) * bs + y + y0) * bs + x0, (size_t)S);
}
static void blank_targets(nt_wds_item *it)
{
    const int64_t S3 = (int64_t)it->side * it->side * it->side;
    memset(it->band, 0, (size_t)S3), memset(it->code, 0, (size_t)S3), memset(it->normal, 0, 3 * (size_t)S3);
    memset(it->pts_zyx, 0, sizeof(float) * 3 * (size_t)it->npts), memset(it->pts_valid, 0, (size_t)it->npts);
    for (int i = 0; i < it->npts; i++) it->pts_sid[i] = -1;
    it->dominant_axis = 0, it->num_sheets = 0, it->M = 0;
}
/* _sample_unlabeled: a random crop of a random cube, flipped and transposed; nothing supervised */
static int sample_unlabeled(nt_wds *d, rng_t *rng, nt_wds_item *it)
{
    const int S = d->cfg.side;
    int bs;
    uint8_t *b = npy_cube(d->unl[2 * rint_(rng, 0, d->nunl)], &bs);
    if (!b || bs < S) return free(b), -1;
    const int mo = bs - S, z0 = mo > 0 ? (int)rint_(rng, 0, mo + 1) : 0, y0 = mo > 0 ? (int)rint_(rng, 0, mo + 1) : 0, x0 = mo > 0 ? (int)rint_(rng, 0, mo + 1) : 0;
    crop(b, bs, z0, y0, x0, S, it->ct), free(b);
    blank_targets(it);
    int fl[3], pm[3];
    for (int a = 0; a < 3; a++) fl[a] = (int)rint_(rng, 0, 2);
    rperm3(rng, pm);
    uint8_t *tmp = malloc((size_t)S * S * S);
    aug_cube(it->ct, S, fl, pm, tmp), free(tmp);
    it->kind = 2, it->scroll = -1;
    return 0;
}
static int extract_sheets(const nt_wds_cfg *cfg, int augment, const struct lsheet_t *ls, int nls, rng_t *rng, nt_wds_item *it);
/* _sample_pseudo: a crop of a pseudo-labelled cube near its centre, its verified sheets as points and canonical grids */
static int sample_pseudo(nt_wds *d, rng_t *rng, nt_wds_item *it)
{
    const nt_wds_cfg *cfg = &d->cfg;
    const int S = cfg->side;
    for (int t = 0; t < 8; t++) {
        const int64_t k = rint_(rng, 0, d->npse);
        int bs;
        uint8_t *b = npy_cube(d->pse[2 * k], &bs);
        if (!b || bs < S) { free(b); continue; }
        const int co = (bs - S) / 2 > 0 ? (bs - S) / 2 : 0, lo = co - 8 > 0 ? co - 8 : 0, hi = co + 8 < bs - S ? co + 8 : bs - S;
        const int z0 = hi > lo ? (int)rint_(rng, lo, hi + 1) : lo, y0 = hi > lo ? (int)rint_(rng, lo, hi + 1) : lo, x0 = hi > lo ? (int)rint_(rng, lo, hi + 1) : lo;
        crop(b, bs, z0, y0, x0, S, it->ct), free(b);
        char de[16], dv[16];
        int64_t sp[8], sv[8];
        int rp, rv;
        uint16_t *ph = nt_npy_read(d->pse[2 * k + 1], "pts_zyx", de, sp, &rp);
        uint8_t *vb = nt_npy_read(d->pse[2 * k + 1], "valid", dv, sv, &rv);
        if (!ph || !vb || rp != 4 || sp[3] != 3 || rv != 3 || sv[0] != sp[0] || sv[1] != sp[1] || sv[2] != sp[2] || strcmp(de + 1, "f2") || !sp[0]) {
            free(ph), free(vb);
            continue;
        }
        const int K = (int)sp[0];
        const int64_t RC = sp[1] * sp[2];
        struct lsheet_t *ls = calloc((size_t)K, sizeof *ls);
        const float off[3] = {(float)z0, (float)y0, (float)x0};
        for (int s = 0; s < K; s++) {
            ls[s].R = sp[1], ls[s].C = sp[2], ls[s].zyx = malloc(sizeof(float) * 3 * (size_t)RC), ls[s].valid = malloc((size_t)RC);
            for (int64_t i = 0; i < RC; i++) {
                for (int a = 0; a < 3; a++) ls[s].zyx[3 * i + a] = half2f(ph[(s * RC + i) * 3 + a]) - off[a];
                ls[s].valid[i] = vb[s * RC + i] != 0;
            }
        }
        free(ph), free(vb);
        int fl[3], pm[3];
        for (int a = 0; a < 3; a++) fl[a] = (int)rint_(rng, 0, 2);
        rperm3(rng, pm);
        uint8_t *tmp = malloc((size_t)S * S * S);
        aug_cube(it->ct, S, fl, pm, tmp), free(tmp);
        for (int s = 0; s < K; s++) aug_points(ls[s].zyx, RC, nullptr, S, fl, pm);
        for (int i = K - 1; i > 0; i--) { const int j = (int)rint_(rng, 0, i + 1); struct lsheet_t x = ls[i]; ls[i] = ls[j], ls[j] = x; }
        blank_targets(it);
        int cur = 0, nw = 0;
        for (int s = 0; s < K && nw < cfg->max_wsheets; s++) {
            int64_t n = 0, *in = malloc(sizeof(int64_t) * (size_t)RC);
            for (int64_t i = 0; i < RC; i++) {
                const float *p = ls[s].zyx + 3 * i;
                int ok = ls[s].valid[i];
                for (int a = 0; a < 3; a++) ok &= p[a] >= 1.0f && p[a] <= (float)S - 2.0f;
                if (ok) in[n++] = i;
            }
            if (n >= 16) {
                const int kk = n < cfg->pts_per_sheet ? (int)n : cfg->pts_per_sheet;
                for (int i = 0; i < kk; i++) {   /* rng.choice(n, kk, replace=False) */
                    const int64_t j = rint_(rng, i, n), x = in[i];
                    in[i] = in[j], in[j] = x;
                    memcpy(it->pts_zyx + 3 * (cur + i), ls[s].zyx + 3 * in[i], 12), it->pts_sid[cur + i] = s, it->pts_valid[cur + i] = 1;
                }
                cur += kk, nw++;
            }
            free(in);
        }
        it->num_sheets = nw;
        free(it->anchor), free(it->frame), free(it->gt_pts), free(it->gt_valid);
        it->anchor = it->frame = it->gt_pts = nullptr, it->gt_valid = nullptr;
        it->M = extract_sheets(cfg, 1, ls, K, rng, it);
        for (int s = 0; s < K; s++) free(ls[s].zyx), free(ls[s].valid);
        free(ls);
        if (cur < 16 || !it->M) continue;
        it->kind = 1, it->scroll = -1;
        return 0;
    }
    return -1;
}

int nt_wds_get(nt_wds *d, int64_t idx, uint64_t seed, int keep, nt_wds_item *it)
{
    const nt_wds_cfg *cfg = &d->cfg;
    const int S = cfg->side, P = S + 2 * MARGIN, augment = d->split == 0, maxp = cfg->max_wsheets * cfg->pts_per_sheet;
    const int64_t S3 = (int64_t)S * S * S;
    rng_t rng;
    rseed(&rng, seed ^ (uint64_t)idx * 0x9E3779B97F4A7C15ull);
    memset(it, 0, sizeof *it);
    it->side = S, it->grid = cfg->grid, it->npts = maxp;
    it->ct = malloc((size_t)S3), it->band = malloc((size_t)S3), it->code = malloc((size_t)S3), it->normal = malloc(3 * (size_t)S3);
    it->pts_zyx = calloc((size_t)maxp * 3, sizeof(float)), it->pts_sid = malloc(sizeof(int64_t) * (size_t)maxp), it->pts_valid = malloc((size_t)maxp);
    if (augment && (d->npse || d->nunl)) {   /* a pseudo-sheet crop, else an unlabelled one, by their shares */
        const double u = runif(&rng);
        if (d->npse && u < cfg->pseudo_fraction) {
            if (!sample_pseudo(d, &rng, it)) return 0;
        } else if (d->nunl && u < cfg->pseudo_fraction + cfg->unlabeled_fraction && !sample_unlabeled(d, &rng, it))
            return 0;
    }
    if (!d->nwin) return -1;
    for (int attempt = 0; attempt < 20; attempt++) {
        const nt_wds_window *w;
        if (augment) {
            const int use_multi = d->nmulti && (!d->nsingle || runif(&rng) < 0.85);
            w = use_multi ? &d->multi[rint_(&rng, 0, d->nmulti)] : &d->single[rint_(&rng, 0, d->nsingle)];
        } else w = &d->win[(idx + attempt) % d->nwin];
        int64_t low[3] = {w->low[0], w->low[1], w->low[2]};
        if (augment)
            for (int a = 0; a < 3; a++) low[a] += rint_(&rng, -24, 25);
        nt_arr *vol = volume(d, w->scroll);
        if (!vol) return -1;
        int64_t sh[3];
        nt_arr_shape(vol, sh);   /* z y x */
        if (low[0] < 0 || low[1] < 0 || low[2] < 0 || low[0] + S > sh[2] || low[1] + S > sh[1] || low[2] + S > sh[0]) continue;
        if (nt_arr_read(vol, (int64_t[]){low[2], low[1], low[0], S, S, S}, NT_D_U8, it->ct)) return -1;
        int64_t zeros = 0;
        for (int64_t i = 0; i < S3; i++) zeros += !it->ct[i];
        struct nt_wds_attempt *at = nullptr;
        if (keep) {
            it->attempt = realloc(it->attempt, sizeof *it->attempt * (size_t)(it->nattempt + 1));
            at = &it->attempt[it->nattempt++];
            memset(at, 0, sizeof *at), memcpy(at->low, low, sizeof low), at->ct = malloc((size_t)S3), memcpy(at->ct, it->ct, (size_t)S3);
        }
        if ((double)zeros / (double)S3 > 0.65) continue;
        float lower[3], upper[3];
        for (int a = 0; a < 3; a++) lower[a] = (float)(low[a] - MARGIN), upper[a] = (float)(low[a] + S + MARGIN);
        const nt_wds_scroll *sc = &d->ix->scroll[w->scroll];
        const float lo_zyx[3] = {(float)low[2], (float)low[1], (float)low[0]};
        drawn_t *dr = calloc((size_t)sc->npatch + 1, sizeof *dr);
        lsheet_t *ls = calloc((size_t)sc->npatch + 1, sizeof *ls);
        int ndr = 0, nls = 0;
        for (int p = 0; p < sc->npatch; p++) {
            const float *bl = d->blo[d->boff[w->scroll] + p], *bh = d->bhi[d->boff[w->scroll] + p];
            int near = 1;
            for (int a = 0; a < 3; a++) near &= bl[a] < upper[a] && bh[a] + 1.0f > lower[a];
            if (!near) continue;
            nt_surf g;
            if (surface_window(d, sc->patch[p].path, lower, upper, &g)) continue;
            if (keep) {
                at->path = realloc(at->path, sizeof *at->path * (size_t)(at->nsurf + 1)), at->grid = realloc(at->grid, sizeof *at->grid * (size_t)(at->nsurf + 1));
                at->path[at->nsurf] = strdup(sc->patch[p].path), at->grid[at->nsurf] = g, at->nsurf++;
                nt_surf c = g;   /* (the drawing below uses its own copy) */
                c.xyz = malloc(sizeof(float) * 3 * (size_t)(g.rows * g.cols)), c.valid = malloc((size_t)(g.rows * g.cols)), c.meta = nullptr;
                memcpy(c.xyz, g.xyz, sizeof(float) * 3 * (size_t)(g.rows * g.cols)), memcpy(c.valid, g.valid, (size_t)(g.rows * g.cols));
                g = c;
            }
            drawn_t one = {0};
            draw_surface(&g, lower, upper, P, &one);
            if (one.n >= 50) dr[ndr++] = one;
            else free(one.p), free(one.nrm);
            lsheet_t *L = &ls[nls++];   /* xyz[..., ::-1] - lo_zyx */
            L->R = g.rows, L->C = g.cols, L->valid = g.valid, L->zyx = malloc(sizeof(float) * 3 * (size_t)(g.rows * g.cols));
            for (int64_t i = 0; i < g.rows * g.cols; i++)
                for (int a = 0; a < 3; a++) L->zyx[3 * i + a] = g.xyz[3 * i + 2 - a] - lo_zyx[a];
            free(g.xyz), free(g.meta);
        }
        int ok = ndr > 0;
        if (ok) {
            memset(it->pts_zyx, 0, sizeof(float) * 3 * (size_t)maxp), memset(it->pts_valid, 0, (size_t)maxp);
            for (int i = 0; i < maxp; i++) it->pts_sid[i] = -1;
            ok = build_targets(cfg, it->ct, dr, ndr, augment ? &rng : nullptr, it) >= 8;
        }
        if (ok && (augment || cfg->force_aug)) {   /* the cube, its targets and points, and the sheets alike; then the sheets' order */
            int fl[3], pm[3];
            if (cfg->force_aug) memcpy(fl, cfg->aug_flip, sizeof fl), memcpy(pm, cfg->aug_perm, sizeof pm);
            else {
                for (int a = 0; a < 3; a++) fl[a] = (int)rint_(&rng, 0, 2);
                rperm3(&rng, pm);
            }
            aug_item(it, fl, pm);
            for (int i = 0; i < nls; i++) aug_points(ls[i].zyx, ls[i].R * ls[i].C, nullptr, S, fl, pm);
            for (int i = nls - 1; i > 0 && augment; i--) { const int j = (int)rint_(&rng, 0, i + 1); lsheet_t x = ls[i]; ls[i] = ls[j], ls[j] = x; }
        }
        if (ok) {
            free(it->anchor), free(it->frame), free(it->gt_pts), free(it->gt_valid);
            it->anchor = it->frame = it->gt_pts = nullptr, it->gt_valid = nullptr;
            it->M = extract_sheets(cfg, augment, ls, nls, &rng, it);
            ok = it->M > 0 || !augment;
        }
        for (int i = 0; i < ndr; i++) free(dr[i].p), free(dr[i].nrm);
        for (int i = 0; i < nls; i++) free(ls[i].zyx), free(ls[i].valid);
        free(dr), free(ls);
        if (!ok) continue;
        memcpy(it->low, low, sizeof low), it->scroll = w->scroll, it->window = (int)(w - (augment ? (w >= d->multi && w < d->multi + d->nmulti ? d->multi : d->single) : d->win));
        return 0;
    }
    return -1;
}
