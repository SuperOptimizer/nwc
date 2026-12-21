/* volwarp: a scan resampled through a deformation given by a stack of sheet surfaces in one shared chart frame: the volumetric
   flattening of a stacked fragment (each sheet a plane, sheet k at depth k * DZ) and its per-voxel strain, thickness and tear maps.

     build/examples/volwarp render ZARR STACK OUT [--dz DZ] [--margin M] [--q Q] [--threads N] [--z A B]
       STACK: STACK/stack.txt "K H W STEP" and STACK/pos.f32, STACK/nrm.f32: float32 [K][H][W][3] (x y z), sheet k's point and
       unit normal (pointing toward sheet k + 1) at chart pixel (i, j) of a grid STEP voxels a pixel; NaN = no surface there.
       STACK/gapf.f32, gapb.f32 ([K][H][W], gaps.py): each pixel's distance along +normal to sheet k + 1 / -normal to k - 1.
       The output (canonical, flat) volume is [Z][H*STEP][W*STEP], Z = (K - 1) * DZ + 2 M + 1. Output voxel (z, y, x) reads
       the scan at phi^-1: w = (z - M) / DZ, k = floor(w), f = w - k. The half gap next to a sheet belongs to that sheet and is
       read along its own normal ray, scaled so the real gap fills DZ: f <= 1/2: X_k + f gapf_k n_k; else X_{k+1} - (1 - f)
       gapb_{k+1} n_{k+1} (X bilinear in the chart grid). So each sheet's papyrus is never blended with another sheet's; the
       two rays are cross-faded only within +-SEAM gaps of mid-gap (--seam, default 0.25; 0: a hard seam). No ray hit (a tear or the stack's edge): extruded at the ideal spacing, flagged. Before sheet
       0 / after sheet K - 1: extruded along the normal for at most min(M, DZ / 2) (flagged). Where the owning sheet is
       missing: 0 and no flag (a tear). --blend: the old equal-chart-pixel blend (1 - f) X_k + f X_{k+1} (shears where charts
       disagree).
       Writes zarr v2 arrays with 128^3 chunks: OUT/ct (volcomp q Q, default 1), and losslessly (volcomp q 0):
         OUT/flags: bit 0 between two sheets, 1 one side missing (tear edge, extruded), 2 margin extrusion, 3 compressed
                    (sheet gap < DZ / 2), 4 dilated (gap > 2 DZ), 6 det J < 0 (the frame's handedness: where the majority
                    of voxels has it, the minority without it is folded); 0 = no data
         OUT/detj:  |det| of d(phi^-1)/d(z, y, x) (scan voxels per output voxel): 128 + 64 log2 |det| clamped to 2..255, 1 = det 0,
                    0 = none (128 = volume preserved)
         OUT/thick: the local sheet gap |X_{k+1} - X_k| / DZ * 64 (1..255; 64 = the ideal spacing), 0 = none
       --z A B: only output slices A .. B - 1 (multiples of 128 for A), for splitting a run.
     build/examples/volwarp map ZARR MAPDIR OUT [--q Q] [--threads N] [--z A B]: any deformation given as a coarse map:
       MAPDIR/map.txt "D H W STEP", MAPDIR/src.f32 float32 [D][H][W][4]: each node's source x y z (scan voxels; NaN: none) and an
       aux value in 0..1 (NaN: 0); output [(D-1) STEP + 1][(H-1) STEP + 1][(W-1) STEP + 1], the map trilinear; OUT/ct, flags (1
       data, 64 det < 0), detj (as render), thick = 1 + 254 aux (e.g. a confidence). The spiral target of a whole scroll.
     build/examples/volwarp dump ARRAY Z0 Y0 X0 D H W OUT.u8: a box of a u8 array, raw (C order z y x).
     build/examples/volwarp slice ARRAY z|y|x I OUT.pgm [--down F]: one plane of a u8 zarr as a PGM (block-averaged by F).
     build/examples/volwarp planes CTARRAY DZ M K STRIDE OUT.f32: per sheet, where its papyrus (the CT maximum within +-DZ/2 of
       plane M + k DZ) lands, minus that plane, on a STRIDE grid of columns (a flatness check). [gap]: instead the gaps between
       sheets: the minimum near mid-plane M + (k + 1/2) DZ where it is a real gap (< 70% of the window's maximum). */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "nt.h"
#include "nt_data.h"
#include "volcomp.h"

#define CZ 128
typedef struct { float x, y, z; } v3;
static int K, H, W, STEP, M = 6, BLEND = 0;
static float SEAM = 0.25f;
static float *MAP;   /* map mode: [MD][MH][MW][4] source x y z and an aux value per node (NaN: none) */
static int64_t MD, MH, MW, MSTEP;   /* half width (in gaps) of the mid-gap blend between the two sheets' rays */
static float DZ = 12.0f, Q = 1.0f;
static float *POS, *NRM, *GF, *GB;   /* GF / GB: per pixel distance along +normal to sheet k + 1 / along -normal to k - 1 (NaN: none) */
static int64_t OZ, OY, OX, ZA, ZB;
static nt_arr *A;
static const char *OUT;
static _Atomic int64_t NEXT, DONE, NDATA, NFOLD;
static int64_t NCH;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static int put(const char *dir, const char *name, const void *d, size_t n)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    char *slash = strrchr(p, '/');
    for (char *q = p + strlen(dir) + 1; q <= slash; q++)
        if (*q == '/') *q = 0, mkdir(p, 0775), *q = '/';
    FILE *f = fopen(p, "wb");
    return !f || fwrite(d, 1, n, f) != n || fclose(f) ? -1 : 0;
}
static int zarray(const char *name, float q)
{
    char d[1200], z[640];
    snprintf(d, sizeof d, "%s/%s", OUT, name);
    mkdir(d, 0775);
    snprintf(z, sizeof z, "{\"chunks\": [%d, %d, %d], \"compressor\": {\"id\": \"volcomp\", \"q\": %g}, \"dimension_separator\": \"/\", "
                          "\"dtype\": \"|u1\", \"fill_value\": 0, \"filters\": null, \"order\": \"C\", \"shape\": [%lld, %lld, %lld], \"zarr_format\": 2}\n",
             CZ, CZ, CZ, (double)q, (long long)OZ, (long long)OY, (long long)OX);
    return put(d, ".zarray", z, strlen(z));
}

/* sheet k at output (y, x): bilinear point, normal and the point's derivatives along y and x (per output voxel); 0 if any of the
   4 grid corners is missing */
static int at(int k, float y, float x, v3 *p, v3 *n, v3 *dy, v3 *dx, float *gf, float *gb)
{
    const float gy = (y + 0.5f) / (float)STEP - 0.5f, gx = (x + 0.5f) / (float)STEP - 0.5f;
    int i = (int)floorf(gy), j = (int)floorf(gx);
    if (i < 0) i = 0;
    if (j < 0) j = 0;
    if (i > H - 2) i = H - 2;
    if (j > W - 2) j = W - 2;
    const float a = fminf(fmaxf(gy - (float)i, 0), 1), b = fminf(fmaxf(gx - (float)j, 0), 1);
    const size_t o = ((size_t)k * H + i) * W + j;
    const float *P[4] = {POS + o * 3, POS + (o + 1) * 3, POS + (o + W) * 3, POS + (o + W + 1) * 3};
    const float *N[4] = {NRM + o * 3, NRM + (o + 1) * 3, NRM + (o + W) * 3, NRM + (o + W + 1) * 3};
    for (int c = 0; c < 4; c++)
        if (isnan(P[c][0])) return 0;
    const float w[4] = {(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b};
    float r[3], nn[3], ry[3], rx[3];
    for (int d = 0; d < 3; d++) {
        r[d] = w[0] * P[0][d] + w[1] * P[1][d] + w[2] * P[2][d] + w[3] * P[3][d];
        nn[d] = w[0] * N[0][d] + w[1] * N[1][d] + w[2] * N[2][d] + w[3] * N[3][d];
        ry[d] = ((1 - b) * (P[2][d] - P[0][d]) + b * (P[3][d] - P[1][d])) / (float)STEP;
        rx[d] = ((1 - a) * (P[1][d] - P[0][d]) + a * (P[3][d] - P[2][d])) / (float)STEP;
    }
    const float l = sqrtf(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
    if (!(l > 0)) return 0;
    *p = (v3){r[0], r[1], r[2]}, *n = (v3){nn[0] / l, nn[1] / l, nn[2] / l};
    *dy = (v3){ry[0], ry[1], ry[2]}, *dx = (v3){rx[0], rx[1], rx[2]};
    *gf = *gb = NAN;
    if (GF) {
        const size_t g = (size_t)k * H * W + (size_t)i * W + j;
        const float f4[4] = {GF[g], GF[g + 1], GF[g + W], GF[g + W + 1]}, b4[4] = {GB[g], GB[g + 1], GB[g + W], GB[g + W + 1]};
        float sf = 0, wf = 0, sb = 0, wb = 0;   /* bilinear over the corners that have a gap */
        for (int c = 0; c < 4; c++) {
            if (f4[c] == f4[c]) sf += w[c] * f4[c], wf += w[c];
            if (b4[c] == b4[c]) sb += w[c] * b4[c], wb += w[c];
        }
        if (wf > 0.5f) *gf = sf / wf;
        if (wb > 0.5f) *gb = sb / wb;
    }
    return 1;
}
static float det3(v3 a, v3 b, v3 c)   /* columns a b c */
{
    return a.x * (b.y * c.z - b.z * c.y) - b.x * (a.y * c.z - a.z * c.y) + c.x * (a.y * b.z - a.z * b.y);
}

/* map mode: the chunk's source points by trilinear interpolation of the coarse map, |det J| from its analytic derivatives;
   aux (the 4th channel, 0..1) into the thick array as 1 + 254 aux */
static int64_t map_fill(int64_t cz, int64_t cy, int64_t cx, float *pt, uint8_t *fl, uint8_t *dj, uint8_t *th)
{
    int64_t n = 0;
    for (int64_t s = 0; s < CZ; s++)
        for (int64_t r = 0; r < CZ; r++)
            for (int64_t c = 0; c < CZ; c++) {
                const int64_t z = cz + s, y = cy + r, x = cx + c;
                if (z >= OZ || y >= OY || x >= OX) continue;
                const float gz = (float)z / (float)MSTEP, gy = (float)y / (float)MSTEP, gx = (float)x / (float)MSTEP;
                int64_t i = (int64_t)gz, j = (int64_t)gy, k = (int64_t)gx;
                if (i > MD - 2) i = MD - 2;
                if (j > MH - 2) j = MH - 2;
                if (k > MW - 2) k = MW - 2;
                const float a = gz - (float)i, b = gy - (float)j, e = gx - (float)k;
                float v[4] = {0, 0, 0, 0}, dz[3] = {0, 0, 0}, dy[3] = {0, 0, 0}, dx[3] = {0, 0, 0};
                int bad = 0;
                for (int q = 0; q < 8 && !bad; q++) {
                    const int qa = q >> 2, qb = (q >> 1) & 1, qe = q & 1;
                    const float *m = MAP + (((size_t)(i + qa) * MH + (size_t)(j + qb)) * MW + (size_t)(k + qe)) * 4;
                    if (m[0] != m[0]) { bad = 1; break; }
                    const float wa = qa ? a : 1 - a, wb = qb ? b : 1 - b, we = qe ? e : 1 - e;
                    for (int d = 0; d < 4; d++) v[d] += wa * wb * we * (d < 3 || m[3] == m[3] ? m[d] : 0);
                    for (int d = 0; d < 3; d++) {
                        dz[d] += (qa ? 1.0f : -1.0f) * wb * we * m[d] / (float)MSTEP;
                        dy[d] += wa * (qb ? 1.0f : -1.0f) * we * m[d] / (float)MSTEP;
                        dx[d] += wa * wb * (qe ? 1.0f : -1.0f) * m[d] / (float)MSTEP;
                    }
                }
                if (bad) continue;
                const size_t o = ((size_t)s * CZ + r) * CZ + c;
                pt[o * 3] = v[0], pt[o * 3 + 1] = v[1], pt[o * 3 + 2] = v[2];
                const float dt = det3((v3){dz[2], dz[1], dz[0]}, (v3){dy[2], dy[1], dy[0]}, (v3){dx[2], dx[1], dx[0]});   /* z y x order: identity +1 */
                dj[o] = dt == 0 ? 1 : (uint8_t)fminf(255, fmaxf(2, 128 + 64 * log2f(fabsf(dt)) + 0.5f));
                fl[o] = 1 | (dt < 0 ? 64 : 0);
                th[o] = (uint8_t)(1 + 254 * fminf(1, fmaxf(0, v[3])));
                n++;
            }
    return n;
}

static void *worker(void *arg)
{
    (void)arg;
    const size_t cn = (size_t)CZ * CZ * CZ;
    float *pt = malloc(cn * 3 * sizeof(float));
    uint8_t *ct = malloc(cn), *fl = malloc(cn), *dj = malloc(cn), *th = malloc(cn), *enc = malloc(VOLCOMP_ENCODE_BOUND);
    const int64_t cap = 96ll << 20;
    uint8_t *crop = malloc((size_t)cap);
    const int64_t gy = (OY + CZ - 1) / CZ, gx = (OX + CZ - 1) / CZ;
    for (int64_t t; (t = NEXT++) < NCH;) {
        const int64_t cz = ZA + t / (gy * gx) * CZ, cy = t / gx % gy * CZ, cx = t % gx * CZ;
        memset(ct, 0, cn), memset(fl, 0, cn), memset(dj, 0, cn), memset(th, 0, cn);
        for (size_t i = 0; i < cn * 3; i++) pt[i] = NAN;
        int64_t ndata = 0, nfold = 0;
        if (MAP) { ndata = map_fill(cz, cy, cx, pt, fl, dj, th); goto sample; }
        /* the sheets this chunk's slices touch */
        const int k0 = (int)floorf(((float)cz - (float)M) / DZ) - 1, k1 = (int)floorf(((float)(cz + CZ) - (float)M) / DZ) + 2;
        for (int64_t r = 0; r < CZ; r++)
            for (int64_t c = 0; c < CZ; c++) {
                const int64_t y = cy + r, x = cx + c;
                if (y >= OY || x >= OX) continue;
                v3 P[64], Nn[64], Dy[64], Dx[64];
                float Gf[64], Gb[64];
                int ok[64];
                const int ka = k0 < 0 ? 0 : k0, kb = k1 > K - 1 ? K - 1 : k1;
                if (kb - ka + 1 > 64) { fprintf(stderr, "volwarp: too many sheets in a chunk (DZ too small)\n"); exit(1); }
                int any = 0;
                for (int k = ka; k <= kb; k++) any |= ok[k - ka] = at(k, (float)y, (float)x, &P[k - ka], &Nn[k - ka], &Dy[k - ka], &Dx[k - ka], &Gf[k - ka], &Gb[k - ka]);
                if (!any) continue;
                for (int64_t s = 0; s < CZ; s++) {
                    const int64_t z = cz + s;
                    if (z >= OZ) break;
                    const float w = ((float)z - (float)M) / DZ;
                    int k = (int)floorf(w);
                    float f = w - (float)k;
                    v3 p, dz, dyv, dxv;
                    uint8_t flag = 0;
                    float gap = -1;
                    if (k < 0 || k >= K - 1) {   /* outside the stack: the first / last sheet extruded along its normal, at most DZ / 2 */
                        const int e = k < 0 ? 0 : K - 1;
                        if (e < ka || e > kb || !ok[e - ka]) continue;
                        const float d = k < 0 ? w * DZ : (w - (float)(K - 1)) * DZ;
                        if (fabsf(d) > 0.5f * DZ) continue;
                        const int i = e - ka;
                        p = (v3){P[i].x + d * Nn[i].x, P[i].y + d * Nn[i].y, P[i].z + d * Nn[i].z};
                        dz = Nn[i], dyv = Dy[i], dxv = Dx[i], flag = 4;
                    } else if (!BLEND && GF) {   /* each half gap belongs to its nearer sheet: along that sheet's own normal ray */
                        if (k < ka || k + 1 > kb) continue;
                        const int i = k - ka, j = i + 1;
                        /* the two rays: from sheet k at f, from sheet k + 1 at f - 1 (each scaled so its real gap fills DZ) */
                        v3 pr[2], dzr[2];
                        float gr[2];
                        int okr[2];
                        for (int e = 0; e < 2; e++) {
                            const int o2 = e ? j : i;
                            okr[e] = ok[o2];
                            if (!okr[e]) continue;
                            const float g = e ? Gb[o2] : Gf[o2], d = e ? -(1 - f) * (g == g ? g : DZ) : f * (g == g ? g : DZ);
                            pr[e] = (v3){P[o2].x + d * Nn[o2].x, P[o2].y + d * Nn[o2].y, P[o2].z + d * Nn[o2].z};
                            const float sc = g == g ? g / DZ : 1.0f;
                            dzr[e] = (v3){Nn[o2].x * sc, Nn[o2].y * sc, Nn[o2].z * sc}, gr[e] = g == g ? sc : NAN;
                        }
                        /* weight of sheet k + 1's ray: 0 below mid-gap - SEAM, 1 above + SEAM, smoothstep between */
                        float t = SEAM > 0 ? (f - 0.5f + SEAM) / (2 * SEAM) : (f > 0.5f ? 1.0f : 0.0f);
                        t = t < 0 ? 0 : t > 1 ? 1 : t * t * (3 - 2 * t);
                        if (!okr[0] && !okr[1]) continue;
                        if (!okr[1]) { if (f > 0.5f) continue; t = 0; }
                        if (!okr[0]) { if (f <= 0.5f) continue; t = 1; }
                        p = (v3){(1 - t) * pr[0].x + t * pr[1].x, (1 - t) * pr[0].y + t * pr[1].y, (1 - t) * pr[0].z + t * pr[1].z};
                        const int own = t < 0.5f ? 0 : 1;
                        dz = dzr[own], dyv = Dy[own ? j : i], dxv = Dx[own ? j : i];
                        const float sc = gr[own];
                        if (sc == sc) gap = sc, flag = 1 | (sc < 0.5f ? 8 : 0) | (sc > 2.0f ? 16 : 0);
                        else flag = 2;
                    } else {   /* --blend: equal chart pixel of sheets k and k + 1 (shears where the charts disagree) */
                        if (k < ka || k + 1 > kb) continue;
                        const int i = k - ka, j = i + 1;
                        if (ok[i] && ok[j]) {
                            p = (v3){(1 - f) * P[i].x + f * P[j].x, (1 - f) * P[i].y + f * P[j].y, (1 - f) * P[i].z + f * P[j].z};
                            dz = (v3){(P[j].x - P[i].x) / DZ, (P[j].y - P[i].y) / DZ, (P[j].z - P[i].z) / DZ};
                            dyv = (v3){(1 - f) * Dy[i].x + f * Dy[j].x, (1 - f) * Dy[i].y + f * Dy[j].y, (1 - f) * Dy[i].z + f * Dy[j].z};
                            dxv = (v3){(1 - f) * Dx[i].x + f * Dx[j].x, (1 - f) * Dx[i].y + f * Dx[j].y, (1 - f) * Dx[i].z + f * Dx[j].z};
                            gap = sqrtf(dz.x * dz.x + dz.y * dz.y + dz.z * dz.z);
                            flag = 1 | (gap < 0.5f ? 8 : 0) | (gap > 2.0f ? 16 : 0);
                        } else if (ok[i] && f <= 0.5f) {
                            const float d = f * DZ;
                            p = (v3){P[i].x + d * Nn[i].x, P[i].y + d * Nn[i].y, P[i].z + d * Nn[i].z};
                            dz = Nn[i], dyv = Dy[i], dxv = Dx[i], flag = 2;
                        } else if (ok[j] && f > 0.5f) {
                            const float d = (f - 1) * DZ;
                            p = (v3){P[j].x + d * Nn[j].x, P[j].y + d * Nn[j].y, P[j].z + d * Nn[j].z};
                            dz = Nn[j], dyv = Dy[j], dxv = Dx[j], flag = 2;
                        } else continue;
                    }
                    const size_t o = ((size_t)s * CZ + r) * CZ + c;
                    const float dt = det3(dz, dyv, dxv);
                    dj[o] = dt == 0 ? 1 : (uint8_t)fminf(255, fmaxf(2, 128 + 64 * log2f(fabsf(dt)) + 0.5f));
                    if (dt != dt) dj[o] = 0;
                    pt[o * 3] = p.x, pt[o * 3 + 1] = p.y, pt[o * 3 + 2] = p.z;
                    fl[o] = flag;
                    if (gap >= 0) th[o] = (uint8_t)fminf(255, fmaxf(1, gap * 64 + 0.5f));
                    if (dt < 0) fl[o] |= 64;
                    ndata++;
                }
            }
    sample:   /* CT: z sub-slabs whose source box fits the crop buffer */
        for (int64_t s0 = 0; s0 < CZ;) {
            int64_t sn = CZ - s0;
            for (;;) {
                float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
                int any = 0;
                for (size_t o = (size_t)s0 * CZ * CZ; o < (size_t)(s0 + sn) * CZ * CZ; o++) {
                    if (pt[o * 3] != pt[o * 3]) continue;
                    any = 1;
                    for (int d = 0; d < 3; d++) lo[d] = fminf(lo[d], pt[o * 3 + d]), hi[d] = fmaxf(hi[d], pt[o * 3 + d]);
                }
                if (!any) break;
                const int64_t x0 = (int64_t)floorf(lo[0]) - 1, y0 = (int64_t)floorf(lo[1]) - 1, z0 = (int64_t)floorf(lo[2]) - 1;
                const int64_t w = (int64_t)ceilf(hi[0]) + 2 - x0, h = (int64_t)ceilf(hi[1]) + 2 - y0, d = (int64_t)ceilf(hi[2]) + 2 - z0;
                if (d * h * w > cap && sn > 1) { sn = (sn + 1) / 2; continue; }
                if (d * h * w > cap) { fprintf(stderr, "volwarp: slice %lld of chunk %lld: source box too large, skipped\n", (long long)(cz + s0), (long long)t); break; }
                if (nt_arr_read(A, (int64_t[]){z0, y0, x0, d, h, w}, NT_D_U8, crop)) { fprintf(stderr, "volwarp: read failed: %s\n", nt_data_error()); exit(1); }
                for (size_t o = (size_t)s0 * CZ * CZ; o < (size_t)(s0 + sn) * CZ * CZ; o++) {
                    if (pt[o * 3] != pt[o * 3]) continue;
                    const float fx = pt[o * 3] - (float)x0, fy = pt[o * 3 + 1] - (float)y0, fz = pt[o * 3 + 2] - (float)z0;
                    const int64_t ix = (int64_t)floorf(fx), iy = (int64_t)floorf(fy), iz = (int64_t)floorf(fz);
                    const float ax = fx - (float)ix, ay = fy - (float)iy, az = fz - (float)iz;
                    const uint8_t *cc = crop + (iz * h + iy) * w + ix;
                    const float v = (1 - az) * ((1 - ay) * ((1 - ax) * cc[0] + ax * cc[1]) + ay * ((1 - ax) * cc[w] + ax * cc[w + 1])) +
                                    az * ((1 - ay) * ((1 - ax) * cc[h * w] + ax * cc[h * w + 1]) + ay * ((1 - ax) * cc[h * w + w] + ax * cc[h * w + w + 1]));
                    ct[o] = v <= 0 ? 0 : (uint8_t)fminf(255.0f, fmaxf(1.0f, v + 0.5f));
                }
                break;
            }
            s0 += sn;
        }
        /* write the chunk's arrays (all-zero chunks are skipped: fill value) */
        if (ndata) {
            const char *nm[4] = {"ct", "flags", "detj", "thick"};
            uint8_t *bf[4] = {ct, fl, dj, th};
            for (int a = 0; a < 4; a++) {
                size_t en = 0;
                if (volcomp_encode(bf[a], a == 0 ? Q : VOLCOMP_Q_LOSSLESS, enc, VOLCOMP_ENCODE_BOUND, &en) != VOLCOMP_OK) { fprintf(stderr, "volwarp: encode failed\n"); exit(1); }
                char p[256];
                snprintf(p, sizeof p, "%s/%lld/%lld/%lld", nm[a], (long long)(cz / CZ), (long long)(cy / CZ), (long long)(cx / CZ));
                if (put(OUT, p, enc, en)) { fprintf(stderr, "volwarp: cannot write %s\n", p); exit(1); }
            }
            for (size_t o = 0; o < cn; o++) nfold += (fl[o] & 64) != 0;
        }
        NDATA += ndata;
        NFOLD += nfold;
        const int64_t dn = ++DONE;
        if (dn % 200 == 0) fprintf(stderr, "volwarp: %lld / %lld chunks\n", (long long)dn, (long long)NCH);
    }
    free(pt), free(ct), free(fl), free(dj), free(th), free(enc), free(crop);
    return nullptr;
}

static float *loadf(const char *dir, const char *name, size_t n)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    float *d = f ? malloc(n * sizeof(float)) : nullptr;
    if (!f || !d || fread(d, sizeof(float), n, f) != n) { fprintf(stderr, "volwarp: cannot read %s\n", p); exit(1); }
    fclose(f);
    return d;
}

/* volwarp slice ARRAY AXIS I OUT.pgm [--down F]: one plane of a u8 zarr (AXIS z, y or x at index I) as an 8-bit PGM, block-averaged by F */
static int slice(int argc, char **argv)
{
    nt_arr *a = nt_arr_open(argv[2]);
    if (!a) return fprintf(stderr, "volwarp: %s: %s\n", argv[2], nt_data_error()), 1;
    int64_t sh[3];
    nt_arr_shape(a, sh);
    const int ax = argv[3][0] == 'z' ? 0 : argv[3][0] == 'y' ? 1 : 2;
    const int64_t idx = atoll(argv[4]);
    int dn = 1;
    for (int i = 6; i < argc; i++)
        if (!strcmp(argv[i], "--down") && i + 1 < argc) dn = atoi(argv[++i]);
    int64_t box[6] = {0, 0, 0, sh[0], sh[1], sh[2]};
    box[ax] = idx, box[3 + ax] = 1;
    const int64_t r = ax == 0 ? sh[1] : sh[0], c = ax == 2 ? sh[1] : sh[2];
    uint8_t *b = malloc((size_t)(r * c));
    if (nt_arr_read(a, box, NT_D_U8, b)) return fprintf(stderr, "volwarp: read: %s\n", nt_data_error()), 1;
    const int64_t R = r / dn, C = c / dn;
    FILE *f = fopen(argv[5], "wb");
    fprintf(f, "P5\n%lld %lld\n255\n", (long long)C, (long long)R);
    for (int64_t i = 0; i < R; i++)
        for (int64_t j = 0; j < C; j++) {
            int s = 0;
            for (int u = 0; u < dn; u++)
                for (int v = 0; v < dn; v++) s += b[(i * dn + u) * c + j * dn + v];
            fputc(s / (dn * dn), f);
        }
    fclose(f);
    return 0;
}

/* volwarp planes CTARRAY DZ M K STRIDE OUT.f32: where each sheet's papyrus lands: on a STRIDE grid of (y, x) columns, the
   argmax (parabolic sub-voxel) of the CT averaged over a 4 x 4 column bundle and [1 2 1]-smoothed in z within +-DZ/2 of plane M + k DZ, minus that plane; NaN where the
   window has no data. Writes float32 [K][ceil(Y / STRIDE)][ceil(X / STRIDE)]. */
static int planes(int argc, char **argv)
{
    const int gapm = argc > 8 && !strcmp(argv[8], "gap");
    nt_arr *a = nt_arr_open(argv[2]);
    if (!a) return fprintf(stderr, "volwarp: %s: %s\n", argv[2], nt_data_error()), 1;
    const float dz = (float)atof(argv[3]);
    const int m = atoi(argv[4]), nk = atoi(argv[5]), st = atoi(argv[6]);
    int64_t sh[3];
    nt_arr_shape(a, sh);
    const int64_t hs = (sh[1] + st - 1) / st, ws = (sh[2] + st - 1) / st;
    float *out = malloc(sizeof(float) * (size_t)(nk * hs * ws));
    enum { AV = 4 };
    uint8_t *pl = malloc((size_t)(sh[0] * AV * sh[2]));
    float *c = malloc(sizeof(float) * (size_t)sh[0]), *c2 = malloc(sizeof(float) * (size_t)sh[0]);
    for (int64_t i = 0; i < hs; i++) {
        if (nt_arr_read(a, (int64_t[]){0, i * st, 0, sh[0], AV, sh[2]}, NT_D_U8, pl)) return fprintf(stderr, "volwarp: read: %s\n", nt_data_error()), 1;
        for (int64_t j = 0; j < ws; j++) {
            const int64_t x = j * st;
            for (int64_t z = 0; z < sh[0]; z++) {   /* the AV x AV column bundle's mean (0 if any voxel lacks data) */
                float sum = 0;
                int miss = 0;
                for (int u = 0; u < AV; u++)
                    for (int v = 0; v < AV && x + v < sh[2]; v++) {
                        const uint8_t q = pl[(z * AV + u) * sh[2] + x + v];
                        miss |= q == 0, sum += q;
                    }
                c[z] = miss ? 0 : sum;
            }
            for (int64_t z = 1; z + 1 < sh[0]; z++) c2[z] = c[z - 1] && c[z] && c[z + 1] ? c[z - 1] + 2 * c[z] + c[z + 1] : 0;
            c2[0] = c2[sh[0] - 1] = 0;
            memcpy(c, c2, sizeof(float) * (size_t)sh[0]);
            for (int k = 0; k < nk; k++) {
                /* sheets: the maximum within +-DZ/2 of plane k; GAP mode: the minimum within +-DZ/2 of mid-plane k + 1/2,
                   kept only where it is a real gap (below 70% of the window's maximum) */
                const float z0 = (float)m + ((float)k + (gapm ? 0.5f : 0.0f)) * dz;
                int64_t lo = (int64_t)ceilf(z0 - dz / 2), hi = (int64_t)floorf(z0 + dz / 2), b = -1;
                if (lo < 1) lo = 1;
                if (hi > sh[0] - 2) hi = sh[0] - 2;
                float mx = 0;
                int hole = 0;
                for (int64_t z = lo; z <= hi; z++) {
                    hole |= c[z] == 0, mx = fmaxf(mx, c[z]);
                    if (c[z] > 0 && (b < 0 || (gapm ? c[z] < c[b] : c[z] > c[b]))) b = z;
                }
                float r = NAN;
                if (b >= 0 && !hole && c[b - 1] > 0 && c[b + 1] > 0 && (!gapm || c[b] < 0.7f * mx)) {
                    const float den = c[b - 1] - 2 * c[b] + c[b + 1];
                    r = (float)b + ((gapm ? den > 0 : den < 0) ? 0.5f * (c[b - 1] - c[b + 1]) / den : 0) - z0;
                }
                out[((size_t)k * hs + i) * ws + j] = r;
            }
        }
    }
    FILE *f = fopen(argv[7], "wb");
    fwrite(out, sizeof(float), (size_t)(nk * hs * ws), f), fclose(f);
    printf("volwarp planes: %d sheets x %lld x %lld\n", nk, (long long)hs, (long long)ws);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 8 && !strcmp(argv[1], "planes")) return planes(argc, argv);
    if (argc >= 6 && !strcmp(argv[1], "slice")) return slice(argc, argv);
    if (argc >= 10 && !strcmp(argv[1], "dump")) {   /* volwarp dump ARRAY Z0 Y0 X0 D H W OUT.u8: a box of a u8 array, raw C order */
        nt_arr *a = nt_arr_open(argv[2]);
        if (!a) return fprintf(stderr, "volwarp: %s: %s\n", argv[2], nt_data_error()), 1;
        int64_t b[6];
        for (int k = 0; k < 6; k++) b[k] = atoll(argv[3 + k]);
        if (b[3] < 1 || b[4] < 1 || b[5] < 1) return fprintf(stderr, "volwarp: dump: D H W must be positive\n"), 1;
        uint8_t *u = malloc((size_t)(b[3] * b[4] * b[5]));
        if (!u || nt_arr_read(a, b, NT_D_U8, u)) return fprintf(stderr, "volwarp: read failed: %s\n", nt_data_error()), 1;
        FILE *f = fopen(argv[9], "wb");
        if (!f || fwrite(u, 1, (size_t)(b[3] * b[4] * b[5]), f) != (size_t)(b[3] * b[4] * b[5]) || fclose(f)) return fprintf(stderr, "volwarp: cannot write %s\n", argv[9]), 1;
        return 0;
    }
    const int mapm = argc >= 5 && !strcmp(argv[1], "map");
    if (argc < 5 || (strcmp(argv[1], "render") && !mapm)) {
        fprintf(stderr, "usage: volwarp render ZARR STACK OUT [--dz DZ] [--margin M] [--q Q] [--threads N] [--z A B] [--blend] [--seam S]\n"
                        "       volwarp map ZARR MAPDIR OUT [--q Q] [--threads N] [--z A B]\n"
                        "       volwarp slice ARRAY z|y|x I OUT.pgm [--down F]\n"
                        "       volwarp planes CTARRAY DZ M K STRIDE OUT.f32 [gap]\n");
        return 1;
    }
    const char *zarr = argv[2], *stack = argv[3];
    OUT = argv[4];
    int threads = 8;
    int64_t za = 0, zb = -1;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--dz") && i + 1 < argc) DZ = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--margin") && i + 1 < argc) M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--blend")) BLEND = 1;
        else if (!strcmp(argv[i], "--seam") && i + 1 < argc) SEAM = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--q") && i + 1 < argc) Q = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--z") && i + 2 < argc) za = atoll(argv[++i]), zb = atoll(argv[++i]);
        else { fprintf(stderr, "volwarp: unknown argument %s\n", argv[i]); return 1; }
    }
    char p[1200];
    if (mapm) {
        snprintf(p, sizeof p, "%s/map.txt", stack);
        FILE *f = fopen(p, "r");
        long long d_, h_, w_, s_;
        if (!f || fscanf(f, "%lld %lld %lld %lld", &d_, &h_, &w_, &s_) != 4) { fprintf(stderr, "volwarp: cannot read %s\n", p); return 1; }
        fclose(f);
        MD = d_, MH = h_, MW = w_, MSTEP = s_;
        MAP = loadf(stack, "src.f32", (size_t)(MD * MH * MW * 4));
    } else {
    snprintf(p, sizeof p, "%s/stack.txt", stack);
    FILE *f = fopen(p, "r");
    if (!f || fscanf(f, "%d %d %d %d", &K, &H, &W, &STEP) != 4) { fprintf(stderr, "volwarp: cannot read %s\n", p); return 1; }
    fclose(f);
    const size_t n = (size_t)K * H * W * 3;
    POS = loadf(stack, "pos.f32", n), NRM = loadf(stack, "nrm.f32", n);
    snprintf(p, sizeof p, "%s/gapf.f32", stack);
    if (!BLEND && (f = fopen(p, "rb"))) fclose(f), GF = loadf(stack, "gapf.f32", n / 3), GB = loadf(stack, "gapb.f32", n / 3);
    else if (!BLEND) { fprintf(stderr, "volwarp: no %s (gaps.py): use --blend\n", p); return 1; }
    }
    A = nt_arr_open(zarr);
    if (!A) { fprintf(stderr, "volwarp: %s: %s\n", zarr, nt_data_error()); return 1; }
    if (mapm) OZ = (MD - 1) * MSTEP + 1, OY = (MH - 1) * MSTEP + 1, OX = (MW - 1) * MSTEP + 1;
    else OZ = (int64_t)((float)(K - 1) * DZ) + 2 * M + 1, OY = (int64_t)H * STEP, OX = (int64_t)W * STEP;
    ZA = za, ZB = zb < 0 || zb > OZ ? OZ : zb;
    if (ZA % CZ || ZA >= ZB) { fprintf(stderr, "volwarp: --z A B: A a multiple of %d below the volume's %lld slices\n", CZ, (long long)OZ); return 1; }
    mkdir(OUT, 0775);
    if (zarray("ct", Q) || zarray("flags", 0) || zarray("detj", 0) || zarray("thick", 0)) { fprintf(stderr, "volwarp: cannot write %s\n", OUT); return 1; }
    NCH = (ZB - ZA + CZ - 1) / CZ * ((OY + CZ - 1) / CZ) * ((OX + CZ - 1) / CZ);
    fprintf(stderr, "volwarp: %d sheets, output %lld x %lld x %lld (slices %lld..%lld: %lld chunks), DZ %g, margin %d\n", K, (long long)OZ,
            (long long)OY, (long long)OX, (long long)ZA, (long long)ZB, (long long)NCH, (double)DZ, M);
    const double t0 = now();
    pthread_t th[256];
    if (threads < 1) threads = 1;
    if (threads > 256) threads = 256;
    for (int i = 0; i < threads; i++) pthread_create(&th[i], nullptr, worker, nullptr);
    for (int i = 0; i < threads; i++) pthread_join(th[i], nullptr);
    printf("volwarp: %lld %lld %lld voxels with data %lld, negative orientation %lld (%.4f), %.1f s\n", (long long)OZ, (long long)OY,
           (long long)OX, (long long)NDATA, (long long)NFOLD, NDATA ? (double)NFOLD / (double)NDATA : 0.0, now() - t0);
    return 0;
}
