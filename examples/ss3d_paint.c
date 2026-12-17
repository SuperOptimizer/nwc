/* ss3d_paint: the SS3D painter (huggingface.co/vincentl065/ss3d-painter; examples/ss3d_painter.h) with its sampler, ported from
   github.com/vincentl065/synthetic-scrolls-3d painter/paint_blocks.py: EDM Heun sampling (Karras et al. 2022, algorithm 2) of a
   volume of Zt slices, each network evaluation over overlapping windows of zwin slices (stride zwin / 2, the last one flush with
   the end) blended with a Hann window (+ 1e-3). The released weights are a test and benchmark net here, CC BY-NC 4.0, and not
   prize-clean training data (their sheet maps came from a model the 3D Ink Prize entry does not use).

     build/examples/ss3d_paint paint WEIGHTS.safetensors COND.u8 OUT.u8 --shape N Zt H W [options]
       COND.u8: N volumes [N][3][Zt][H][W]: sheet centre lines (0 / 1), distance to the nearest line in px x 4 (255 far), air map
                (1 = material); the network sees [1, 2 line - 1, min(d, 32) / 16 - 1, 2 mat - 1] (common.py condition)
       OUT.u8:  [N][Zt][H][W], round((clamp(x, -1, 1) + 1) 127.5)
       --style S (0..10, paint_blocks's STYLES index; 10 none), --steps 24, --churn 30, --zwin 32, --bvol 4 (volumes a
       network evaluation), --seed 0
     build/examples/ss3d_paint cond TRAITS.u8 REF.u8 COND.u8 --shape N Zt H W
       an SS3D block's COND from its traits (np.packbits of the sheet lines along x) and ref (material map 150 / 30) arrays:
       the lines, their 3D distance map (exact EDT x 4, cond3d.py dist3) and the air map (gaussian_filter(ref > 70, 3) > 0.5)
     build/examples/ss3d_paint ref WEIGHTS.safetensors DIR
       compares the denoiser, a 3-step sampling and the training loss with its gradients against DIR's files (a PyTorch
       reference of the published network: the denoiser D on two 8 x 32^2 volumes, sampling 12 x 32^2 in windows of 8, the
       EDM loss of train_painter.py); exit 1 when one is off */
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt.h"
#include "ss3d_painter.h"

enum { NSTY = 11 };

/* ---- parameters by name ---- */
static struct { nt p; char *name; } PS[1024];
static int NPS;
static nt P(int rank, const int64_t *sh, double init, const char *name)
{
    for (int i = 0; i < NPS; i++)
        if (!strcmp(PS[i].name, name)) return PS[i].p;
    if (NPS == 1024) fprintf(stderr, "ss3d_paint: too many parameters\n"), exit(1);
    nt p = nt_param(name, rank, sh);
    if (init > 0) nt_init_normal(p, init, (uint64_t)NPS + 1);
    else if (init < 0) nt_init_uniform(p, -init, -init, 0);
    PS[NPS].p = p, PS[NPS].name = strdup(name);
    return PS[NPS++].p;
}
static nt find(const char *name)
{
    for (int i = 0; i < NPS; i++)
        if (!strcmp(PS[i].name, name)) return PS[i].p;
    return nullptr;
}

/* ---- one network evaluation: D(x; sigma) of nv volumes of z slices ---- */
typedef struct {
    int nv, z, C;              /* volumes, slices a volume, conditioning channels */
    int64_t H, W;
    float *s4, *four, *sty, *axe;
} dctx;
static void dctx_init(dctx *d, int nv, int z, int C, int64_t H, int64_t W)
{
    const size_t BZ = (size_t)nv * (size_t)z;
    *d = (dctx){nv, z, C, H, W, malloc(BZ * 4 * sizeof(float)), malloc(BZ * 256 * sizeof(float)), calloc(BZ * NSTY, sizeof(float)),
                calloc(BZ * 3, sizeof(float))};
}
static void dctx_set(dctx *d, const double *sig, const int *sty)   /* per volume */
{
    for (int v = 0; v < d->nv; v++)
        for (int k = 0; k < d->z; k++) {
            const size_t r = (size_t)v * (size_t)d->z + (size_t)k;
            ss3d_precond(sig[v], d->s4 + 4 * r), ss3d_four(sig[v], d->four + 256 * r);
            memset(d->sty + NSTY * r, 0, NSTY * sizeof(float)), d->sty[NSTY * r + (size_t)sty[v]] = 1;
            d->axe[3 * r] = 1;   /* (axis 0: the slices are z planes) */
        }
}
/* the graph of D: x [nv z][1][H][W], cond [nv z][C][H][W] host data */
static nt dgraph(const dctx *d, const float *x, const float *cond)
{
    const int64_t BZ = (int64_t)d->nv * d->z;
    nt xs = nt_input(NT_F32, 4, (int64_t[]){BZ, 1, d->H, d->W}, x);
    nt cs = nt_input(NT_F32, 4, (int64_t[]){BZ, d->C, d->H, d->W}, cond);
    return ss3d_denoise(P, d->z, xs, cs, nt_input(NT_F32, 2, (int64_t[]){BZ, 4}, d->s4), nt_input(NT_F32, 2, (int64_t[]){BZ, 256}, d->four),
                        nt_input(NT_F32, 2, (int64_t[]){BZ, NSTY}, d->sty), nt_input(NT_F32, 2, (int64_t[]){BZ, 3}, d->axe));
}
static void deval(const dctx *d, const float *x, const float *cond, float *out)
{
    nt_step_begin();
    nt_out(dgraph(d, x, cond), out);
    nt_step_end();
}

/* ---- the sampler (paint_blocks.py volumes) ---- */
typedef struct {
    int steps, zwin, bvol;
    double churn;
} scfg;
typedef void (*noise_fn)(void *u, int step, float *dst, int64_t n);   /* step -1: the initial noise */
/* x [nv][Zt][H][W] (written), cond [nv][Zt][C][H][W] (C channels a slice, as the network sees them) */
static void sample(const scfg *c, int nv, int Zt, int C, int64_t H, int64_t W, const float *cond, const int *sty, float *x, noise_fn nz, void *u)
{
    const int Zw = c->zwin < Zt ? c->zwin : Zt;
    int z0s[4096], nz0 = 0;
    for (int z = 0; z <= (Zt - Zw > 0 ? Zt - Zw : 0); z += Zw / 2 > 0 ? Zw / 2 : 1) z0s[nz0++] = z;
    if (z0s[nz0 - 1] + Zw < Zt) z0s[nz0++] = Zt - Zw;
    double *hz = malloc(sizeof(double) * (size_t)Zw), *wz = calloc((size_t)Zt, sizeof(double));
    for (int k = 0; k < Zw; k++) hz[k] = 0.5 - 0.5 * cos(2 * M_PI * (k + 1) / (Zw + 1)) + 1e-3;   /* hann_window(Zw + 2, periodic=False)[1:-1] */
    for (int i = 0; i < nz0; i++)
        for (int k = 0; k < Zw; k++) wz[z0s[i] + k] += hz[k];
    double *sg = malloc(sizeof(double) * (size_t)(c->steps + 1));
    const double smx = 80, smn = 0.002, rho = 7;
    for (int i = 0; i < c->steps; i++)
        sg[i] = pow(pow(smx, 1 / rho) + (c->steps > 1 ? (double)i / (c->steps - 1) : 0) * (pow(smn, 1 / rho) - pow(smx, 1 / rho)), rho);
    sg[c->steps] = 0;
    const int64_t sl = H * W, vol = (int64_t)Zt * sl, n = (int64_t)nv * vol;
    const int bv = c->bvol < nv ? c->bvol : nv;
    dctx d;
    dctx_init(&d, bv, Zw, C, H, W);
    float *xb = malloc(sizeof(float) * (size_t)(bv * Zw * sl)), *cb = malloc(sizeof(float) * (size_t)(bv * Zw * sl * C)),
          *ob = malloc(sizeof(float) * (size_t)(bv * Zw * sl)), *nb = malloc(sizeof(float) * (size_t)n);
    double *acc = malloc(sizeof(double) * (size_t)n), *dd = malloc(sizeof(double) * (size_t)n), *xn = malloc(sizeof(double) * (size_t)n),
           *xc = malloc(sizeof(double) * (size_t)n);
    nz(u, -1, nb, n);
    for (int64_t i = 0; i < n; i++) xc[i] = nb[i] * sg[0];
    /* Dv: the blended denoiser at sigma s of the volumes' current values xv into acc */
#define DV(xv, s)                                                                                                                              \
    do {                                                                                                                                       \
        memset(acc, 0, sizeof(double) * (size_t)n);                                                                                            \
        double sv[64];                                                                                                                          \
        int st[64];                                                                                                                             \
        for (int b0 = 0; b0 < nv; b0 += bv) {                                                                                                  \
            const int m = nv - b0 < bv ? nv - b0 : bv;                                                                                         \
            for (int v = 0; v < bv; v++) sv[v] = (s), st[v] = sty[b0 + (v < m ? v : 0)];                                                       \
            dctx_set(&d, sv, st);                                                                                                              \
            for (int w = 0; w < nz0; w++) {                                                                                                    \
                for (int v = 0; v < bv; v++) {                                                                                                 \
                    const int vv = b0 + (v < m ? v : 0);                                                                                       \
                    for (int k = 0; k < Zw; k++) {                                                                                             \
                        const int64_t src = (int64_t)vv * vol + (int64_t)(z0s[w] + k) * sl, r = (int64_t)v * Zw + k;                          \
                        for (int64_t j = 0; j < sl; j++) xb[r * sl + j] = (float)(xv)[src + j];                                                \
                        memcpy(cb + r * sl * C, cond + ((int64_t)vv * Zt + z0s[w] + k) * sl * C, sizeof(float) * (size_t)(sl * C));          \
                    }                                                                                                                          \
                }                                                                                                                              \
                deval(&d, xb, cb, ob);                                                                                                         \
                for (int v = 0; v < m; v++)                                                                                                    \
                    for (int k = 0; k < Zw; k++) {                                                                                             \
                        const int64_t dst = (int64_t)(b0 + v) * vol + (int64_t)(z0s[w] + k) * sl, r = (int64_t)v * Zw + k;                    \
                        for (int64_t j = 0; j < sl; j++) acc[dst + j] += ob[r * sl + j] * hz[k];                                              \
                    }                                                                                                                          \
            }                                                                                                                                  \
        }                                                                                                                                      \
        for (int64_t i = 0; i < n; i++) acc[i] /= wz[(i % vol) / sl];                                                                          \
    } while (0)
    for (int i = 0; i < c->steps; i++) {
        const double sc = sg[i], sn = sg[i + 1];
        const double gm = sc >= 0.05 && sc <= 50 ? fmin(c->churn / c->steps, sqrt(2) - 1) : 0, sh = sc * (1 + gm);
        if (gm > 0) {
            nz(u, i, nb, n);
            const double a = sqrt(sh * sh - sc * sc) * 1.003;
            for (int64_t j = 0; j < n; j++) xc[j] += a * nb[j];
        }
        DV(xc, sh);
        for (int64_t j = 0; j < n; j++) dd[j] = (xc[j] - acc[j]) / sh, xn[j] = xc[j] + (sn - sh) * dd[j];
        if (sn > 0) {
            DV(xn, sn);
            for (int64_t j = 0; j < n; j++) xn[j] = xc[j] + (sn - sh) * (0.5 * dd[j] + 0.5 * (xn[j] - acc[j]) / sn);
        }
        memcpy(xc, xn, sizeof(double) * (size_t)n);
        fprintf(stderr, "ss3d_paint: step %d / %d, sigma %.4g\n", i + 1, c->steps, sc);
    }
#undef DV
    for (int64_t i = 0; i < n; i++) x[i] = (float)xc[i];
    free(hz), free(wz), free(sg), free(xb), free(cb), free(ob), free(nb), free(acc), free(dd), free(xn), free(xc);
    free(d.s4), free(d.four), free(d.sty), free(d.axe);
}

/* ---- noise: a splitmix64 Box-Muller stream ---- */
static uint64_t mix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static void rng_noise(void *u, int step, float *dst, int64_t n)
{
    (void)step;
    uint64_t *s = u;
    for (int64_t i = 0; i < n; i += 2) {
        const double a = ((double)(mix64(s) >> 11) + 0.5) / 9007199254740992.0, b = (double)(mix64(s) >> 11) / 9007199254740992.0;
        const double r = sqrt(-2 * log(a));
        dst[i] = (float)(r * cos(2 * M_PI * b));
        if (i + 1 < n) dst[i + 1] = (float)(r * sin(2 * M_PI * b));
    }
}

/* ---- files ---- */
static float *readf(const char *dir, const char *name, int64_t n)
{
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    float *v = malloc(sizeof(float) * (size_t)n);
    if (!f || fread(v, sizeof(float), (size_t)n, f) != (size_t)n) fprintf(stderr, "ss3d_paint: cannot read %lld floats of %s\n", (long long)n, p), exit(1);
    fclose(f);
    return v;
}
static int compare(const char *what, const float *a, const float *b, int64_t n, double tol)   /* rel rms error against b */
{
    double e = 0, r = 0, mx = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = (double)a[i] - b[i];
        e += d * d, r += (double)b[i] * b[i], mx = fmax(mx, fabs(d));
    }
    const double rel = sqrt(e / (r > 0 ? r : 1));
    const int bad = !(rel <= tol);
    printf("ss3d_paint ref: %-28s rel rms err %.3g  max abs err %.3g  ref rms %.4g  %s\n", what, rel, mx, sqrt(r / (double)n), bad ? "FAIL" : "ok");
    return bad;
}
typedef struct { const float *n0, *ns; int64_t n; } fnoise;
static void file_noise(void *u, int step, float *dst, int64_t n)
{
    const fnoise *f = u;
    memcpy(dst, step < 0 ? f->n0 : f->ns + (int64_t)step * f->n, sizeof(float) * (size_t)n);
}
static void load_weights(const char *path, int C, int64_t H, int64_t W)
{
    dctx d;
    dctx_init(&d, 1, 2, C, H, W);   /* (one build: every parameter exists before the load) */
    const int sty[1] = {0};
    const double sg[1] = {1};
    dctx_set(&d, sg, sty);
    float *z = calloc((size_t)(2 * C * H * W), sizeof(float));
    nt_step_begin();
    (void)dgraph(&d, z, z);
    nt_step_end();
    free(z), free(d.s4), free(d.four), free(d.sty), free(d.axe);
    if (nt_load_safetensors(path)) fprintf(stderr, "ss3d_paint: cannot load %s\n", path), exit(1);
}

static int ref_main(const char *wpath, const char *dir)
{
    enum { B = 2, Z = 8, H = 32, W = 32, C = 4 };
    load_weights(wpath, C, H, W);
    const int64_t n = (int64_t)B * Z * H * W;
    int bad = 0;
    /* 1: the denoiser */
    {
        float *x = readf(dir, "d_x.f32", n), *cond = readf(dir, "d_cond.f32", n * C), *sg = readf(dir, "d_sig.f32", B), *st = readf(dir, "d_sty.f32", B),
              *ref = readf(dir, "d_out.f32", n), *out = malloc(sizeof(float) * (size_t)n);
        dctx d;
        dctx_init(&d, B, Z, C, H, W);
        dctx_set(&d, (double[]){sg[0], sg[1]}, (int[]){(int)st[0], (int)st[1]});
        deval(&d, x, cond, out);
        bad |= compare("denoiser D(x; sigma)", out, ref, n, 1e-4);
        bad |= compare("  volume 1 (unconditioned)", out + n / 2, ref + n / 2, n / 2, 1e-4);
        free(x), free(cond), free(sg), free(st), free(ref), free(out), free(d.s4), free(d.four), free(d.sty), free(d.axe);
    }
    /* 2: sampling, 3 Heun steps, churn 30, 12 slices in windows of 8 */
    {
        enum { ZT = 12, STEPS = 3 };
        const int64_t m = (int64_t)ZT * H * W;
        float *cond = readf(dir, "s_cond.f32", m * C), *n0 = readf(dir, "s_n0.f32", m), *ns = readf(dir, "s_ns.f32", m * STEPS), *ref = readf(dir, "s_out.f32", m),
              *x = malloc(sizeof(float) * (size_t)m);
        fnoise f = {n0, ns, m};
        const scfg c = {STEPS, 8, 1, 30};
        sample(&c, 1, ZT, C, H, W, cond, (const int[]){1}, x, file_noise, &f);
        bad |= compare("sampler (3 Heun steps)", x, ref, m, 1e-3);
        free(cond), free(n0), free(ns), free(ref), free(x);
    }
    /* 3: the EDM training loss and gradients */
    {
        float *x0 = readf(dir, "t_x0.f32", n), *eps = readf(dir, "t_eps.f32", n), *sg = readf(dir, "t_sig.f32", B), *cond = readf(dir, "t_cond.f32", n * C),
              *st = readf(dir, "t_sty.f32", B), *lref = readf(dir, "t_loss.f32", 1), *xn = malloc(sizeof(float) * (size_t)n), wv[B * Z], loss = 0;
        for (int64_t i = 0; i < n; i++) xn[i] = x0[i] + eps[i] * sg[i / (n / B)];
        for (int v = 0; v < B; v++)
            for (int k = 0; k < Z; k++) wv[v * Z + k] = (float)((sg[v] * sg[v] + SS3D_SD * SS3D_SD) / (sg[v] * sg[v] * SS3D_SD * SS3D_SD));
        dctx d;
        dctx_init(&d, B, Z, C, H, W);
        dctx_set(&d, (double[]){sg[0], sg[1]}, (int[]){(int)st[0], (int)st[1]});
        static const char *GN[] = {"net.cin.weight", "net.f.0.weight", "net.sty.weight", "net.down.9.qkv.weight", "net.up.20.c1.weight",
                                   "zm.0.c1.weight", "zm.26.c2.weight", "net.out.2.weight"};
        enum { NG = sizeof GN / sizeof *GN };
        nt wrt[NG], g[NG];
        float *gv[NG];
        nt_step_begin();
        nt D = dgraph(&d, xn, cond);
        nt t = nt_input(NT_F32, 4, (int64_t[]){B * Z, 1, H, W}, x0);
        nt l = nt_mean_all(nt_mul(nt_input(NT_F32, 4, (int64_t[]){B * Z, 1, 1, 1}, wv), nt_square(nt_sub(D, t))));
        for (int i = 0; i < NG; i++) wrt[i] = find(GN[i]);
        nt_grad(l, NG, wrt, g);
        nt_out(l, &loss);
        for (int i = 0; i < NG; i++) gv[i] = malloc(sizeof(float) * (size_t)nt_numel(wrt[i])), nt_out(g[i], gv[i]);
        nt_step_end();
        bad |= compare("EDM training loss", &loss, lref, 1, 1e-4);
        for (int i = 0; i < NG; i++) {
            char nm[160];
            snprintf(nm, sizeof nm, "g_%s.f32", GN[i]);
            float *r = readf(dir, nm, nt_numel(wrt[i]));
            snprintf(nm, sizeof nm, "  grad %s", GN[i]);
            bad |= compare(nm, gv[i], r, nt_numel(wrt[i]), 1e-3);
            free(r), free(gv[i]);
        }
        free(x0), free(eps), free(sg), free(cond), free(st), free(lref), free(xn), free(d.s4), free(d.four), free(d.sty), free(d.axe);
    }
    printf("ss3d_paint ref: %s\n", bad ? "FAILED" : "all match");
    return bad;
}

static int paint_main(int argc, char **argv)
{
    if (argc < 5) return fprintf(stderr, "usage: ss3d_paint paint WEIGHTS COND.u8 OUT.u8 --shape N Zt H W [--style S --steps K --churn C --zwin Z --bvol B --seed S]\n"), 2;
    int N = 0, Zt = 0, H = 0, W = 0, style = 1;
    scfg c = {24, 32, 4, 30};
    uint64_t seed = 0;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--shape") && i + 4 < argc) N = atoi(argv[i + 1]), Zt = atoi(argv[i + 2]), H = atoi(argv[i + 3]), W = atoi(argv[i + 4]), i += 4;
        else if (!strcmp(argv[i], "--style") && i + 1 < argc) style = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) c.steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--churn") && i + 1 < argc) c.churn = atof(argv[++i]);
        else if (!strcmp(argv[i], "--zwin") && i + 1 < argc) c.zwin = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bvol") && i + 1 < argc) c.bvol = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else return fprintf(stderr, "ss3d_paint: unknown option %s\n", argv[i]), 2;
    }
    if (N < 1 || Zt < 1 || H < 16 || W < 16 || H % 16 || W % 16 || style < 0 || style >= NSTY || c.steps < 1 || c.zwin < 2 || c.bvol < 1 || c.bvol > 64)
        return fprintf(stderr, "ss3d_paint: bad --shape (H, W multiples of 16) or option\n"), 2;
    enum { C = 4 };
    const int64_t sl = (int64_t)H * W, vol = (int64_t)Zt * sl;
    uint8_t *in = malloc((size_t)(N * 3 * vol));
    FILE *f = fopen(argv[3], "rb");
    if (!f || fread(in, 1, (size_t)(N * 3 * vol), f) != (size_t)(N * 3 * vol)) return fprintf(stderr, "ss3d_paint: cannot read %s as [%d][3][%d][%d][%d] u8\n", argv[3], N, Zt, H, W), 1;
    fclose(f);
    float *cond = malloc(sizeof(float) * (size_t)(N * vol * C)), *x = malloc(sizeof(float) * (size_t)(N * vol));
    for (int v = 0; v < N; v++)
        for (int z = 0; z < Zt; z++)
            for (int64_t j = 0; j < sl; j++) {
                const uint8_t *s = in + (int64_t)v * 3 * vol + (int64_t)z * sl + j;
                float *o = cond + (((int64_t)v * Zt + z) * C) * sl + j;
                o[0] = 1, o[sl] = s[0] ? 1.f : -1.f, o[2 * sl] = fminf(s[vol] / 4.f, 32) / 16 - 1, o[3 * sl] = s[2 * vol] ? 1.f : -1.f;
            }
    load_weights(argv[2], C, H, W);
    int *sty = malloc(sizeof(int) * (size_t)N);
    for (int v = 0; v < N; v++) sty[v] = style;
    sample(&c, N, Zt, C, H, W, cond, sty, x, rng_noise, &seed);
    uint8_t *o = malloc((size_t)(N * vol));
    for (int64_t i = 0; i < N * vol; i++) o[i] = (uint8_t)lrint((fminf(fmaxf(x[i], -1), 1) + 1) * 127.5f);
    f = fopen(argv[4], "wb");
    if (!f || fwrite(o, 1, (size_t)(N * vol), f) != (size_t)(N * vol) || fclose(f)) return fprintf(stderr, "ss3d_paint: cannot write %s\n", argv[4]), 1;
    printf("ss3d_paint: %d volumes of %d x %d x %d, %d steps, style %d -> %s\n", N, Zt, H, W, c.steps, style, argv[4]);
    return 0;
}

/* ---- conditioning maps of SS3D blocks (painter/cond3d.py dist3, material) ---- */
/* squared distance along one line to the nearest zero of f (f: 0 at a feature, a large value elsewhere), Felzenszwalb-Huttenlocher */
static void edt1(const double *f, double *d, int n, int *v, double *z)
{
    int k = 0;
    v[0] = 0, z[0] = -HUGE_VAL, z[1] = HUGE_VAL;
    for (int q = 1; q < n; q++) {
        double s;
        while ((s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * q - 2.0 * v[k])) <= z[k]) k--;
        k++, v[k] = q, z[k] = s, z[k + 1] = HUGE_VAL;
    }
    k = 0;
    for (int q = 0; q < n; q++) {
        while (z[k + 1] < q) k++;
        d[q] = (double)(q - v[k]) * (q - v[k]) + f[v[k]];
    }
}
/* the exact Euclidean distance of every voxel of [Z][H][W] to the nearest set voxel of L (scipy distance_transform_edt(~L)) */
static void edt3(const uint8_t *L, int Z, int H, int W, double *out)
{
    const int64_t n = (int64_t)Z * H * W;
    const int m = Z > H ? (Z > W ? Z : W) : (H > W ? H : W);
    double *f = malloc(sizeof(double) * (size_t)m), *d = malloc(sizeof(double) * (size_t)m), *zz = malloc(sizeof(double) * (size_t)(m + 1));
    int *v = malloc(sizeof(int) * (size_t)m);
    for (int64_t i = 0; i < n; i++) out[i] = L[i] ? 0 : 1e20;
    const int dims[3] = {Z, H, W};
    const int64_t str[3] = {(int64_t)H * W, W, 1};
    for (int ax = 2; ax >= 0; ax--) {
        const int len = dims[ax];
        for (int64_t base = 0; base < n; base++) {
            if ((base / str[ax]) % len) continue;   /* (the first voxel of each line along ax) */
            for (int q = 0; q < len; q++) f[q] = out[base + q * str[ax]];
            edt1(f, d, len, v, zz);
            for (int q = 0; q < len; q++) out[base + q * str[ax]] = d[q];
        }
    }
    for (int64_t i = 0; i < n; i++) out[i] = sqrt(out[i]);
    free(f), free(d), free(zz), free(v);
}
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
/* TRAITS (np.packbits of the sheet lines along x), REF (the material map, 150 / 30) -> COND [N][3][Z][H][W] as paint reads it */
static int cond_main(int argc, char **argv)
{
    int N = 0, Z = 0, H = 0, W = 0;
    if (argc == 10 && !strcmp(argv[5], "--shape")) N = atoi(argv[6]), Z = atoi(argv[7]), H = atoi(argv[8]), W = atoi(argv[9]);
    if ( N < 1 || Z < 1 || H < 1 || W < 8 || W % 8) return fprintf(stderr, "usage: ss3d_paint cond TRAITS.u8 REF.u8 COND.u8 --shape N Z H W (W a multiple of 8)\n"), 2;
    const int64_t vol = (int64_t)Z * H * W;
    uint8_t *tr = malloc((size_t)(N * vol / 8)), *ref = malloc((size_t)(N * vol)), *out = malloc((size_t)(N * 3 * vol)), *L = malloc((size_t)vol);
    FILE *f = fopen(argv[2], "rb");
    if (!f || fread(tr, 1, (size_t)(N * vol / 8), f) != (size_t)(N * vol / 8)) return fprintf(stderr, "ss3d_paint: cannot read %s\n", argv[2]), 1;
    fclose(f);
    if (!(f = fopen(argv[3], "rb")) || fread(ref, 1, (size_t)(N * vol), f) != (size_t)(N * vol)) return fprintf(stderr, "ss3d_paint: cannot read %s\n", argv[3]), 1;
    fclose(f);
    double *d = malloc(sizeof(double) * (size_t)vol);
    for (int b = 0; b < N; b++) {
        uint8_t *o = out + (int64_t)b * 3 * vol;
        int any = 0;
        for (int64_t i = 0; i < vol; i++) any |= L[i] = (uint8_t)((tr[((int64_t)b * vol + i) / 8] >> (7 - i % 8)) & 1);
        if (any) edt3(L, Z, H, W, d);
        for (int64_t i = 0; i < vol; i++) {
            const double v = rint((any ? d[i] : 64.0) * 4);
            o[i] = L[i], o[vol + i] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
        }
        for (int64_t i = 0; i < vol; i++) d[i] = ref[(int64_t)b * vol + i] > 70;
        gauss3(d, Z, H, W, 3.0);
        for (int64_t i = 0; i < vol; i++) o[2 * vol + i] = d[i] > 0.5;
    }
    if (!(f = fopen(argv[4], "wb")) || fwrite(out, 1, (size_t)(N * 3 * vol), f) != (size_t)(N * 3 * vol) || fclose(f)) return fprintf(stderr, "ss3d_paint: cannot write %s\n", argv[4]), 1;
    free(tr), free(ref), free(out), free(L), free(d);
    return 0;
}

int main(int argc, char **argv)
{
    nt_prec_net("ss3d_paint");
    if (argc >= 2 && !strcmp(argv[1], "cond")) return cond_main(argc, argv);
    if (argc >= 4 && !strcmp(argv[1], "ref")) return ref_main(argv[2], argv[3]);
    if (argc >= 2 && !strcmp(argv[1], "paint")) return paint_main(argc, argv);
    fprintf(stderr, "usage: ss3d_paint ref WEIGHTS DIR | cond TRAITS REF COND --shape N Z H W | paint WEIGHTS COND.u8 OUT.u8 --shape N Zt H W [options]\n");
    return 2;
}
