/* srpair.h: the sr pair sets shared by scrollsr and sr2 (mega tools/sr4pairs.py: DIR/lr.u8.zst C^3 (64), DIR/hr.u8.zst (R C)^3,
   u8 z y x zstd frames, or their volcomp .zarr forms; INDEX: name split kind scroll scan lr_um hr_um dir, '#' comments): the index,
   a pair's volumes, foreground statistics, trilinear upsampling and the PSNR the evals print. Included after net.h. */
#include <zstd.h>
typedef struct { char dir[600], scroll[40]; int held, real; double um; } ssr_pair;   /* (um: the input's voxel size, lr_um) */
static int ssr_index(const char *path, ssr_pair **out)
{
    FILE *f = fopen(path, "r");
    if (!f) return fprintf(stderr, "scrollsr: cannot open %s\n", path), -1;
    char ln[2048];
    int n = 0, cap = 0;
    ssr_pair *P = nullptr;
    while (fgets(ln, sizeof ln, f)) {
        if (ln[0] == '#' || ln[0] == '\n') continue;
        char *fld[8] = {0}, *sv = nullptr;
        int k = 0;
        for (char *t = strtok_r(ln, "\t\n", &sv); t && k < 8; t = strtok_r(nullptr, "\t\n", &sv)) fld[k++] = t;
        if (k < 8) continue;
        if (n == cap) P = realloc(P, (size_t)(cap = cap ? 2 * cap : 1024) * sizeof *P);
        snprintf(P[n].dir, sizeof P[n].dir, "%s", fld[7]);
        snprintf(P[n].scroll, sizeof P[n].scroll, "%s", fld[3]);
        P[n].held = !strcmp(fld[1], "held"), P[n].real = !strcmp(fld[2], "real"), P[n].um = atof(fld[5]), n++;
    }
    fclose(f);
    *out = P;
    return n;
}
/* a pair's volume: DIR/NAME (x.u8.zst: n bytes of zstd), else DIR/x.zarr (the same n voxels as a u8 zarr: the volcomp form the pair
   sets move to, one cube of side cbrt(n)) */
static uint8_t *ssr_zread(const char *dir, const char *name, int64_t n)
{
    char p[700];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) {
        const char *e = strstr(name, ".u8.zst");
        snprintf(p, sizeof p, "%s/%.*s.zarr", dir, e ? (int)(e - name) : (int)strlen(name), name);
        nt_arr *a = nt_arr_open(p);
        if (!a) return fprintf(stderr, "scrollsr: cannot open %s/%s or %s\n", dir, name, p), nullptr;
        int64_t sh[3];
        nt_arr_shape(a, sh);
        uint8_t *o = sh[0] * sh[1] * sh[2] == n ? malloc((size_t)n) : nullptr;
        nt_arr_cache(a, 0);
        const int bad = !o || nt_arr_read(a, (int64_t[]){0, 0, 0, sh[0], sh[1], sh[2]}, NT_D_U8, o);
        nt_arr_close(a);
        if (bad) return fprintf(stderr, "scrollsr: %s: not %lld voxels of u8\n", p, (long long)n), free(o), nullptr;
        return o;
    }
    fseek(f, 0, SEEK_END);
    const long L = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *z = malloc((size_t)L);
    uint8_t *o = malloc((size_t)n);
    const int ok = fread(z, 1, (size_t)L, f) == (size_t)L && ZSTD_decompress(o, (size_t)n, z, (size_t)L) == (size_t)n;
    fclose(f), free(z);
    if (!ok) return fprintf(stderr, "scrollsr: %s: not %lld bytes of zstd\n", p, (long long)n), free(o), nullptr;
    return o;
}
static void ssr_stats(const uint8_t *v, int64_t n, double *mu, double *sd)   /* (the foreground's; all voxels if 1000 or fewer) */
{
    double s = 0, q = 0, sa = 0, qa = 0;
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++) {
        const double x = v[i];
        sa += x, qa += x * x;
        if (v[i]) s += x, q += x * x, k++;
    }
    const int fg = k > 1000;
    const double nn = fg ? (double)k : (double)n;
    *mu = (fg ? s : sa) / nn, *sd = fmax(sqrt(fmax((fg ? q : qa) / nn - *mu * *mu, 0)), 1e-6);
}
/* degmodel-v1's deg inputs sit half a source voxel off their targets (degrade.py plain(): an even-width uniform_filter, centred at
   i - 1/2): LR content labelled k is at k - 0.5 / s (s = 9.362 / 2.401: 0.128 LR voxel) on every axis, so a net trained on them shifts
   real inputs by ~0.5 HR voxel. SR2_DEGSHIFT / SSR_DEGSHIFT (0.128 in sr2, 0 in scrollsr: r2 as trained): the deg LR resampled at k + shift (Keys cubic, separable, clamped; voxels
   0 in the input stay 0: the mask), measured to bring the deg pairs' best subvoxel shift from ~+0.5 to ~0 HR voxel. */
static void ssr_lrshift(uint8_t *v, int64_t n, double t)
{
    if (t == 0) return;
    const int64_t n3 = n * n * n;
    float *a = malloc(sizeof *a * (size_t)n3), *b = malloc(sizeof *b * (size_t)n3);
    for (int64_t i = 0; i < n3; i++) a[i] = v[i];
    const int64_t fl = (int64_t)floor(t);
    const double f = t - (double)fl, A = -0.5;
    double w[4];
    for (int j = 0; j < 4; j++) {   /* (taps at fl - 1 .. fl + 2) */
        const double x = fabs((double)(j - 1) - f);
        w[j] = x <= 1 ? ((A + 2) * x - (A + 3)) * x * x + 1 : ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
    }
    const int64_t st[3] = {n * n, n, 1};
    for (int ax = 0; ax < 3; ax++) {
        for (int64_t i = 0; i < n3; i++) {
            const int64_t k = i / st[ax] % n, base = i - k * st[ax];
            double acc = 0;
            for (int j = 0; j < 4; j++) {
                int64_t m = k + fl - 1 + j;
                m = m < 0 ? 0 : m >= n ? n - 1 : m;
                acc += w[j] * a[base + m * st[ax]];
            }
            b[i] = (float)acc;
        }
        float *t2 = a;
        a = b, b = t2;
    }
    for (int64_t i = 0; i < n3; i++) v[i] = v[i] ? (uint8_t)fmin(fmax(rint(a[i]), 1), 255) : 0;
    free(a), free(b);
}
/* trilinear upsampling by R (align_corners false, edge-clamped: nt_upsample_linear's) of a c^3 cube */
static void ssr_tri(const float *x, int64_t c, int R, float *y)
{
    const int64_t n = R * c;
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++)
            for (int64_t d = 0; d < n; d++) {
                double w[3];
                int64_t i0[3], i1[3];
                const int64_t q[3] = {a, b, d};
                for (int k = 0; k < 3; k++) {
                    double s = ((double)q[k] + 0.5) / R - 0.5;
                    if (s < 0) s = 0;
                    i0[k] = (int64_t)s, i1[k] = i0[k] + 1 < c ? i0[k] + 1 : c - 1, w[k] = s - (double)i0[k];
                }
                double v = 0;
                for (int k = 0; k < 8; k++) {
                    const int64_t z = k & 1 ? i1[0] : i0[0], yy = k & 2 ? i1[1] : i0[1], xx = k & 4 ? i1[2] : i0[2];
                    v += (k & 1 ? w[0] : 1 - w[0]) * (k & 2 ? w[1] : 1 - w[1]) * (k & 4 ? w[2] : 1 - w[2]) * x[(z * c + yy) * c + xx];
                }
                y[(a * n + b) * n + d] = (float)v;
            }
}
/* the k-th smallest of a[0..n) (a reordered; Hoare quickselect): the value sorting would put at index k */
static double sr_kth(double *a, int64_t n, int64_t k)
{
    int64_t lo = 0, hi = n - 1;
    while (lo < hi) {
        const double pv = a[lo + (hi - lo) / 2];
        int64_t i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pv) i++;
            while (a[j] > pv) j--;
            if (i <= j) { const double t = a[i]; a[i] = a[j], a[j] = t, i++, j--; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else return a[k];
    }
    return a[k];
}
/* PSNR (u8 units: the target's std sh) of p against t (both z-scored; p matched to t's foreground mean and std first) over the
   foreground m inside a border bd; e: on the edge voxels (the top 20% of t's gradient magnitude) */
static void ssr_psnr(const float *p, const float *t, const float *m, int64_t n, int64_t bd, double sh, double *all, double *e)
{
    double s = 0, q = 0, k = 0, ts = 0, tq = 0;
    for (int64_t i = 0; i < n * n * n; i++)
        if (m[i]) s += p[i], q += (double)p[i] * p[i], ts += t[i], tq += (double)t[i] * t[i], k++;
    const double pm = k ? s / k : 0, ps = k ? fmax(sqrt(fmax(q / k - pm * pm, 0)), 1e-6) : 1;
    const double tm = k ? ts / k : 0, tsd = k ? fmax(sqrt(fmax(tq / k - tm * tm, 0)), 1e-6) : 1;
    double *g = malloc(sizeof *g * (size_t)(n * n * n)), *gs;
    int64_t ng = 0;
    for (int64_t a = bd; a < n - bd; a++)
        for (int64_t b = bd; b < n - bd; b++)
            for (int64_t d = bd; d < n - bd; d++) {
                const int64_t i = (a * n + b) * n + d;
                if (!m[i]) continue;
                const double gz = t[i + n * n] - t[i - n * n], gy = t[i + n] - t[i - n], gx = t[i + 1] - t[i - 1];
                g[ng++] = gz * gz + gy * gy + gx * gx;
            }
    gs = malloc(sizeof *gs * (size_t)(ng ? ng : 1));
    memcpy(gs, g, sizeof *g * (size_t)ng);
    const double thr = ng ? sr_kth(gs, ng, (int64_t)(0.8 * (double)(ng - 1))) : 0;
    double se = 0, see = 0;
    int64_t j = 0, ne = 0;
    for (int64_t a = bd; a < n - bd; a++)
        for (int64_t b = bd; b < n - bd; b++)
            for (int64_t d = bd; d < n - bd; d++) {
                const int64_t i = (a * n + b) * n + d;
                if (!m[i]) continue;
                const double r = ((p[i] - pm) / ps * tsd + tm - t[i]) * sh, r2 = r * r;
                se += r2;
                if (g[j++] >= thr) see += r2, ne++;
            }
    *all = ng ? 10 * log10(255.0 * 255.0 / fmax(se / (double)ng, 1e-12)) : 0;
    *e = ne ? 10 * log10(255.0 * 255.0 / fmax(see / (double)ne, 1e-12)) : 0;
    free(g), free(gs);
}
/* the evals' scores of a prediction p (n^3, z-scored) against a target given with a margin of M voxels a side (tm, mm: (n + 2M)^3,
   z-scored, its foreground), sh the target's std in u8 units. o[0..1]: ssr_psnr's PSNR and edge PSNR on the unshifted target;
   o[2..3]: the same at the best integer shift of the target within +-A (A <= M; chosen by the moment-matched foreground MSE on every
   other voxel), fair to the pair's registration error; o[4]: the edge sharpness, mean |grad p| / mean |grad t| (p moment-matched)
   over the aligned target's edge voxels (1: as sharp as the target; < 1 blurred); o[5]: the chosen shift's length (voxels) */
static void sr_shift(const float *tm, const float *mm, int64_t n, int64_t M, const int *s, float *t, float *m)   /* (the target at shift s) */
{
    const int64_t N = n + 2 * M;
    for (int64_t a = 0; a < n; a++)
        for (int64_t b = 0; b < n; b++)
            for (int64_t d = 0; d < n; d++) {
                const int64_t j = ((a + M + s[0]) * N + b + M + s[1]) * N + d + M + s[2], i = (a * n + b) * n + d;
                t[i] = tm[j], m[i] = mm[j];
            }
}
/* the integer shift (each axis in -A..A) that best registers the target with margin M (tm, mm: (n + 2M)^3) to p (n^3), by the
   moment-matched MSE on every other voxel; ties to the shorter shift */
static void sr_bestshift(const float *p, const float *tm, const float *mm, int64_t n, int64_t M, int A, int bs[3])
{
    const int64_t N = n + 2 * M;
    double best = INFINITY;
    bs[0] = bs[1] = bs[2] = 0;
    for (int dz = -A; dz <= A; dz++)
        for (int dy = -A; dy <= A; dy++)
            for (int dx = -A; dx <= A; dx++) {
                double s0 = 0, q0 = 0, k = 0, ts = 0, tq = 0, pt = 0;
                for (int64_t a = 0; a < n; a += 2)
                    for (int64_t b = 0; b < n; b += 2)
                        for (int64_t d = 0; d < n; d += 2) {
                            const int64_t i = (a * n + b) * n + d, j = ((a + M + dz) * N + b + M + dy) * N + d + M + dx;
                            if (!mm[j]) continue;
                            const double tj = tm[j];
                            s0 += p[i], q0 += (double)p[i] * p[i], ts += tj, tq += tj * tj, pt += (double)p[i] * tj, k++;
                        }
                if (k < 100) continue;
                const double pm = s0 / k, pv = fmax(q0 / k - pm * pm, 1e-12), tmn = ts / k, tv = fmax(tq / k - tmn * tmn, 1e-12);
                const double mse = 2 * tv - 2 * (pt / k - pm * tmn) * sqrt(tv / pv) - 1e-9 * (abs(dz) + abs(dy) + abs(dx));
                if (mse < best - 1e-12 * fabs(best) || (mse <= best && abs(dz) + abs(dy) + abs(dx) < abs(bs[0]) + abs(bs[1]) + abs(bs[2])))
                    best = mse, bs[0] = dz, bs[1] = dy, bs[2] = dx;
            }
}
static void sr_score(const float *p, const float *tm, const float *mm, int64_t n, int64_t M, int A, int64_t bd, double sh, double *o)
{
    const int64_t n3 = n * n * n;
    float *t = malloc(sizeof *t * (size_t)n3), *m = malloc(sizeof *m * (size_t)n3);
    int bs[3] = {0, 0, 0};
    double best = INFINITY;
    sr_shift(tm, mm, n, M, bs, t, m);
    ssr_psnr(p, t, m, n, bd, sh, &o[0], &o[1]);
    for (int dz = -A; dz <= A; dz++)
        for (int dy = -A; dy <= A; dy++)
            for (int dx = -A; dx <= A; dx++) {
                const int64_t N = n + 2 * M;
                double s0 = 0, q0 = 0, k = 0, ts = 0, tq = 0, pt = 0;
                for (int64_t a = bd; a < n - bd; a += 2)
                    for (int64_t b = bd; b < n - bd; b += 2)
                        for (int64_t d = bd; d < n - bd; d += 2) {
                            const int64_t i = (a * n + b) * n + d, j = ((a + M + dz) * N + b + M + dy) * N + d + M + dx;
                            if (!mm[j]) continue;
                            const double tj = tm[j];
                            s0 += p[i], q0 += (double)p[i] * p[i], ts += tj, tq += tj * tj, pt += (double)p[i] * tj, k++;
                        }
                if (k < 100) continue;
                const double pm = s0 / k, pv = fmax(q0 / k - pm * pm, 1e-12), tmn = ts / k, tv = fmax(tq / k - tmn * tmn, 1e-12);
                const double mse = 2 * tv - 2 * (pt / k - pm * tmn) * sqrt(tv / pv);   /* (E[(p' - t)^2], p' = (p - pm) sd_t / sd_p + tm) */
                const int l = abs(dz) + abs(dy) + abs(dx), lb = abs(bs[0]) + abs(bs[1]) + abs(bs[2]);
                if (mse < best * (1 - 1e-9) || (mse <= best * (1 + 1e-9) && l < lb)) best = mse, bs[0] = dz, bs[1] = dy, bs[2] = dx;
            }
    sr_shift(tm, mm, n, M, bs, t, m);
    ssr_psnr(p, t, m, n, bd, sh, &o[2], &o[3]);

    /* the sharpness on the aligned target (t, m hold it now): edge voxels as ssr_psnr's (top 20% of |grad t|^2) */
    double s0 = 0, q0 = 0, k = 0, ts = 0, tq = 0;
    for (int64_t i = 0; i < n3; i++)
        if (m[i]) s0 += p[i], q0 += (double)p[i] * p[i], ts += t[i], tq += (double)t[i] * t[i], k++;
    const double pm = k ? s0 / k : 0, ps = k ? fmax(sqrt(fmax(q0 / k - pm * pm, 0)), 1e-6) : 1, tsd = k ? fmax(sqrt(fmax(tq / k - ts / k * ts / k, 0)), 1e-6) : 1;
    double *g = malloc(sizeof *g * (size_t)n3);
    int64_t ng = 0;
    for (int64_t a = bd; a < n - bd; a++)
        for (int64_t b = bd; b < n - bd; b++)
            for (int64_t d = bd; d < n - bd; d++) {
                const int64_t i = (a * n + b) * n + d;
                if (m[i]) g[ng++] = pow(t[i + n * n] - t[i - n * n], 2) + pow(t[i + n] - t[i - n], 2) + pow(t[i + 1] - t[i - 1], 2);
            }
    double *gs = malloc(sizeof *gs * (size_t)(ng ? ng : 1));
    memcpy(gs, g, sizeof *g * (size_t)ng);
    const double thr = ng ? sr_kth(gs, ng, (int64_t)(0.8 * (double)(ng - 1))) : 0, f = tsd / ps;
    double gp = 0, gt = 0;
    int64_t j = 0;
    for (int64_t a = bd; a < n - bd; a++)
        for (int64_t b = bd; b < n - bd; b++)
            for (int64_t d = bd; d < n - bd; d++) {
                const int64_t i = (a * n + b) * n + d;
                if (!m[i] || g[j++] < thr) continue;
                gt += sqrt(g[j - 1]);
                gp += f * sqrt(pow(p[i + n * n] - p[i - n * n], 2) + pow(p[i + n] - p[i - n], 2) + pow(p[i + 1] - p[i - 1], 2));
            }
    o[4] = gt > 0 ? gp / gt : 0, o[5] = sqrt((double)(bs[0] * bs[0] + bs[1] * bs[1] + bs[2] * bs[2]));
    free(g), free(gs), free(t), free(m);
}
/* the evals' per kind and per scroll means of sr_score's values for the net (a[0..5]) and trilinear (a[6..11]) */
typedef struct { char key[64]; double a[12]; int n; } sr_acc;
static sr_acc SR_A[160];
static int SR_NA;
static void sr_acc_reset(void) { memset(SR_A, 0, sizeof SR_A), SR_NA = 0; }
static void sr_acc_add(const ssr_pair *q, const double *a)
{
    for (int k = 0; k < 2; k++) {
        char key[64];
        snprintf(key, sizeof key, "%s %s", q->real ? "real" : "deg", k ? q->scroll : "all");
        int i = 0;
        while (i < SR_NA && strcmp(SR_A[i].key, key)) i++;
        if (i == SR_NA) {
            if (SR_NA == 160) return;
            snprintf(SR_A[SR_NA++].key, sizeof SR_A[0].key, "%s", key);
        }
        for (int j = 0; j < 12; j++) SR_A[i].a[j] += a[j];
        SR_A[i].n++;
    }
}
static void sr_acc_print(const char *who, int held)
{
    for (int k = 0; k < SR_NA; k++) {
        const double *a = SR_A[k].a, m = SR_A[k].n;
        printf("%s eval %s %-22s %3d pairs: PSNR net %.2f tri %.2f (%+.2f); edges %.2f %.2f (%+.2f); aligned %.2f %.2f (%+.2f), edges %.2f %.2f (%+.2f); "
               "sharp %.3f %.3f; shift %.2f %.2f\n",
               who, held ? "held" : "train", SR_A[k].key, SR_A[k].n, a[0] / m, a[6] / m, (a[0] - a[6]) / m, a[1] / m, a[7] / m, (a[1] - a[7]) / m, a[2] / m,
               a[8] / m, (a[2] - a[8]) / m, a[3] / m, a[9] / m, (a[3] - a[9]) / m, a[4] / m, a[10] / m, a[5] / m, a[11] / m);
    }
    fflush(stdout);
}
/* the (R c)^3 target of the c^3 input crop at o with a margin of M voxels a side ((R c + 2M)^3; R o >= M, R (o + c) + M <= R C),
   z-scored by (mh, sh), and its foreground */
static void sr_target_margin(const uint8_t *hr, int64_t C, int R, const int64_t o[3], int64_t c, int64_t M, double mh, double sh, float *tm, float *mm)
{
    const int64_t S = R * C, N = R * c + 2 * M;
    for (int64_t a = 0; a < N; a++)
        for (int64_t b = 0; b < N; b++)
            for (int64_t d = 0; d < N; d++) {
                const uint8_t u = hr[((R * o[0] - M + a) * S + R * o[1] - M + b) * S + R * o[2] - M + d];
                tm[(a * N + b) * N + d] = (float)((u - mh) / sh), mm[(a * N + b) * N + d] = u > 0;
            }
}
